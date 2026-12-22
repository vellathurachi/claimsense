import asyncio
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.app.agent.graph import build_graph, create_async_checkpointer
from api.app.routes.claims import router as claims_router

load_dotenv()


def _new_metrics() -> dict[str, Any]:
    return {
        "runs": 0,
        "tokens": 0,
        "cost_usd": 0.0,
        "guard_hits": 0,
        "errors": 0,
        "latencies_ms": [],
        "usage_by_thread": {},
        "guards_by_thread": {},
    }


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.metrics = _new_metrics()
    app.state.metrics_lock = asyncio.Lock()
    app.state.evaluation_threads = set()
    async with create_async_checkpointer() as checkpointer:
        app.state.graph = build_graph(checkpointer)
        app.state.evaluation_graph = build_graph(
            checkpointer, allow_actions=False
        )
        yield


app = FastAPI(title="ClaimSense API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "*",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(claims_router)


async def _mcp_reachable() -> bool:
    mcp_url = os.environ.get("MCP_URL", "http://claims-mcp:8001/mcp").strip()
    if not mcp_url:
        return False
    headers: dict[str, str] = {}
    token = os.environ.get("MCP_READ_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            async with client.stream("GET", mcp_url, headers=headers) as response:
                return response.status_code < 500
    except (httpx.HTTPError, ValueError):
        return False


def _data_dir_loaded() -> bool:
    data_dir = Path(os.environ.get("DATA_DIR", "./data")).expanduser()
    if not data_dir.is_dir():
        return False
    required_files = ("claims.json", "policies.json", "claim_history.json")
    if any(not (data_dir / filename).is_file() for filename in required_files):
        return False
    policy_dir = data_dir / "policy_wordings"
    return policy_dir.is_dir() and any(policy_dir.glob("*.md"))


@app.get("/health")
async def health() -> dict[str, Any]:
    checks = {
        "mcp_reachable": await _mcp_reachable(),
        "data_dir_loaded": _data_dir_loaded(),
        "openai_api_key_present": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
    }
    return {
        "status": "ok" if all(checks.values()) else "degraded",
        "checks": checks,
    }


def _latency_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min_ms": None,
            "max_ms": None,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
        }
    ordered = sorted(values)
    percentile = lambda fraction: ordered[
        min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)
    ]
    return {
        "count": len(ordered),
        "min_ms": round(ordered[0], 2),
        "max_ms": round(ordered[-1], 2),
        "mean_ms": round(sum(ordered) / len(ordered), 2),
        "p50_ms": round(percentile(0.50), 2),
        "p95_ms": round(percentile(0.95), 2),
    }


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    state = app.state
    lock = state.metrics_lock
    async with lock:
        current = state.metrics
        latencies = list(current["latencies_ms"])
        return {
            "runs": current["runs"],
            "tokens": current["tokens"],
            "cost_usd": round(current["cost_usd"], 8),
            "guard_hits": current["guard_hits"],
            "errors": current["errors"],
            "latencies": _latency_stats(latencies),
        }
