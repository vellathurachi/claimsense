import json
import logging
import os
import time
import uuid
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from mcp import ClientSession
from mcp.client.streamable_http import httpx2, streamable_http_client
from pydantic import ValidationError

from api.app.agent.graph import _call_mcp_tool
from api.app.contracts import (
    ApprovalIn,
    ClaimDetail,
    ClaimSummary,
    TriageResult,
)

_LOGGER = logging.getLogger(__name__)
from api.app.guards.guards import redact_pii

router = APIRouter()

_NODE_MESSAGES = {
    "load_claim": "Loading claim and policy data.",
    "screen_input": "Screening the claimant statement.",
    "fraud_check": "Checking deterministic fraud indicators.",
    "retrieve_clauses": "Retrieving relevant policy clauses.",
    "assess": "Assessing the claim against policy wording.",
    "settle": "Calculating the deterministic settlement.",
    "validate_output": "Validating the triage result.",
    "approval_gate": "Waiting for human approval.",
    "act": "Applying the approved claim action.",
    "halt": "The triage workflow halted safely.",
}

_GUARD_DETAILS = {
    "pii_redacted": "Personal information was redacted.",
    "injection_flagged": "Instruction-like claimant content was flagged.",
    "invalid_citation": "A cited clause was not among the retrieved clauses.",
    "pii_in_rationale": "The rationale contained personal information.",
    "payout_mismatch": "The payout did not match the deterministic calculation.",
}


async def _read_mcp_tools(
    calls: list[tuple[str, dict[str, Any]]],
) -> list[Any]:
    token = os.environ.get("MCP_READ_TOKEN", "").strip()
    if not token:
        raise HTTPException(status_code=503, detail="MCP_READ_TOKEN is not configured.")
    mcp_url = os.environ.get("MCP_URL", "http://claims-mcp:8001/mcp").strip()
    if not mcp_url:
        raise HTTPException(status_code=503, detail="MCP_URL is not configured.")

    try:
        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {token}"}
        ) as http_client:
            async with streamable_http_client(
                mcp_url, http_client=http_client
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    results = []
                    for name, arguments in calls:
                        results.append(
                            await _call_mcp_tool(session, name, arguments)
                        )
                    return results
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail="MCP read request failed.") from error


@router.get("/claims", response_model=list[ClaimSummary])
async def list_claims() -> list[ClaimSummary]:
    results = await _read_mcp_tools([("list_open_claims", {})])
    claims = results[0]
    if not isinstance(claims, list) or any(
        not isinstance(claim, dict) for claim in claims
    ):
        raise HTTPException(status_code=502, detail="MCP returned invalid claim summaries.")
    try:
        return [ClaimSummary.model_validate(claim) for claim in claims]
    except ValidationError as error:
        raise HTTPException(
            status_code=502, detail="MCP returned invalid claim summaries."
        ) from error


@router.get("/claims/{claim_id}", response_model=ClaimDetail)
async def get_claim_detail(claim_id: str) -> ClaimDetail:
    claim_results = await _read_mcp_tools([("get_claim", {"claim_id": claim_id})])
    claim = claim_results[0]
    if not isinstance(claim, dict):
        raise HTTPException(status_code=502, detail="MCP returned an invalid claim.")

    policy_number = claim.get("policy_number")
    if not isinstance(policy_number, str) or not policy_number:
        raise HTTPException(status_code=502, detail="Claim is missing its policy number.")
    policy_results = await _read_mcp_tools(
        [("get_policy", {"policy_number": policy_number})]
    )
    policy = policy_results[0]
    if not isinstance(policy, dict):
        raise HTTPException(status_code=502, detail="MCP returned an invalid policy.")

    statement = claim.get("claimant_statement")
    if not isinstance(statement, str):
        raise HTTPException(
            status_code=502, detail="Claim is missing its claimant statement."
        )
    safe_claim = {
        **claim,
        "claimant_statement": redact_pii(statement).text,
        "policy": policy,
    }
    try:
        return ClaimDetail.model_validate(safe_claim)
    except ValidationError as error:
        raise HTTPException(status_code=502, detail="MCP returned an invalid claim.") from error


def _event(event_name: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_name}\ndata: {data}\n\n"


def _triage_result(state: dict[str, Any], thread_id: str) -> TriageResult:
    try:
        return TriageResult.model_validate(
            {
                "claim_id": state.get("claim_id"),
                "decision": state.get("decision"),
                "payout_amount": state.get("payout_amount", 0),
                "cited_clauses": state.get("cited_clauses", []),
                "primary_clause": state.get("primary_clause"),
                "missing_documents": state.get("missing_documents", []),
                "fraud_indicators": state.get("fraud_indicators", []),
                "rationale": state.get("rationale", ""),
                "status": state.get("status", "halted"),
                "stop_reason": state.get("stop_reason"),
                "thread_id": state.get("thread_id", thread_id),
                "tokens": state.get("tokens", 0),
                "cost_usd": state.get("cost_usd", 0.0),
                "latency_ms": state.get("latency_ms", 0),
            }
        )
    except ValidationError as error:
        raise HTTPException(
            status_code=502, detail="The agent did not produce a valid triage result."
        ) from error


def _snapshot_interrupts(snapshot: Any) -> list[Any]:
    interrupts: list[Any] = []
    for task in getattr(snapshot, "tasks", ()):
        for interruption in getattr(task, "interrupts", ()):
            payload = getattr(interruption, "value", None)
            if isinstance(payload, dict):
                interrupts.append(payload)
    return interrupts


async def _graph_snapshot(graph: Any, config: dict[str, Any]) -> Any | None:
    return await graph.aget_state(config)


async def _record_start(request: Request) -> None:
    metrics = request.app.state.metrics
    lock = request.app.state.metrics_lock
    async with lock:
        metrics["runs"] += 1


async def _record_completion(
    request: Request,
    thread_id: str,
    state: dict[str, Any],
    elapsed_ms: float,
    *,
    error: bool = False,
) -> None:
    metrics = request.app.state.metrics
    lock = request.app.state.metrics_lock
    async with lock:
        previous_usage = metrics["usage_by_thread"].get(
            thread_id, {"tokens": 0, "cost_usd": 0.0}
        )
        tokens = state.get("tokens", 0)
        cost_usd = state.get("cost_usd", 0.0)
        metrics["tokens"] += max(0, tokens - previous_usage["tokens"])
        metrics["cost_usd"] += max(0.0, cost_usd - previous_usage["cost_usd"])
        metrics["usage_by_thread"][thread_id] = {
            "tokens": tokens,
            "cost_usd": cost_usd,
        }

        guard_codes = set(state.get("guard_codes", []))
        previously_seen = metrics["guards_by_thread"].get(thread_id, set())
        metrics["guard_hits"] += len(guard_codes - previously_seen)
        metrics["guards_by_thread"][thread_id] = previously_seen | guard_codes
        if error:
            metrics["errors"] += 1
        metrics["latencies_ms"].append(round(elapsed_ms, 2))


def _interrupt_payload_from_chunk(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    values: list[Any] = []
    direct_interrupts = chunk.get("__interrupt__", [])
    if isinstance(direct_interrupts, (list, tuple)):
        values.extend(direct_interrupts)
    for update in chunk.values():
        if isinstance(update, dict):
            nested_interrupts = update.get("__interrupt__", [])
            if isinstance(nested_interrupts, (list, tuple)):
                values.extend(nested_interrupts)
    return [
        value.value
        for value in values
        if isinstance(getattr(value, "value", None), dict)
    ]


async def _stream_graph(
    request: Request,
    thread_id: str,
    graph_input: Any,
) -> AsyncIterator[str]:
    graph = request.app.state.graph
    config = {"configurable": {"thread_id": thread_id}}
    started_at = time.perf_counter()
    initial_claim_id = (
        graph_input.get("claim_id")
        if isinstance(graph_input, dict)
        else None
    )
    state: dict[str, Any] = {
        "claim_id": initial_claim_id or thread_id,
        "thread_id": thread_id,
    }
    emitted_guards: set[str] = set()
    emitted_evidence: set[str] = set()
    interrupt_payloads: list[dict[str, Any]] = []
    error_payload: dict[str, Any] | None = None

    try:
        async for chunk in graph.astream(
            graph_input,
            config,
            stream_mode="updates",
        ):
            if not isinstance(chunk, dict):
                continue
            interrupt_payloads.extend(_interrupt_payload_from_chunk(chunk))
            for node, update in chunk.items():
                if node == "__interrupt__" or not isinstance(update, dict):
                    continue
                state.update(update)
                yield _event(
                    "status",
                    {
                        "node": node,
                        "message": _NODE_MESSAGES.get(node, "Triage is in progress."),
                    },
                )
                for clause in update.get("retrieved_clauses", []):
                    clause_id = getattr(clause, "clause_id", None)
                    if clause_id is None and isinstance(clause, dict):
                        clause_id = clause.get("clause_id")
                    if not isinstance(clause_id, str) or clause_id in emitted_evidence:
                        continue
                    title = getattr(clause, "title", None)
                    score = getattr(clause, "score", None)
                    if isinstance(clause, dict):
                        title = clause.get("title")
                        score = clause.get("score")
                    yield _event(
                        "evidence",
                        {
                            "clause_id": clause_id,
                            "title": title or "",
                            "score": score or 0.0,
                        },
                    )
                    emitted_evidence.add(clause_id)

                for code in update.get("guard_codes", []):
                    if not isinstance(code, str) or code in emitted_guards:
                        continue
                    yield _event(
                        "guard",
                        {
                            "code": code,
                            "detail": _GUARD_DETAILS.get(
                                code, "A guard check reported a condition."
                            ),
                        },
                    )
                    emitted_guards.add(code)

        snapshot = await _graph_snapshot(graph, config)
        if isinstance(getattr(snapshot, "values", None), dict):
            state = snapshot.values
        interrupt_payloads.extend(_snapshot_interrupts(snapshot))

        if state.get("decision") is not None and state.get("primary_clause"):
            state["latency_ms"] = round(
                (time.perf_counter() - started_at) * 1000
            )
            result = _triage_result(state, thread_id)
            yield _event("decision", result.model_dump(mode="json"))

        if not interrupt_payloads and "approval_gate" in getattr(snapshot, "next", ()):
            interrupt_payloads.append(
                {
                    "action": "approval_required",
                    "claim_id": state.get("claim_id"),
                    "decision": state.get("decision"),
                    "primary_clause": state.get("primary_clause"),
                    "cited_clauses": state.get("cited_clauses", []),
                    "payout_amount": state.get("payout_amount", 0),
                    "rationale": state.get("rationale", ""),
                }
            )
        emitted_interrupts: set[str] = set()
        for payload in interrupt_payloads:
            serialized_payload = json.dumps(
                payload, sort_keys=True, separators=(",", ":")
            )
            if serialized_payload in emitted_interrupts:
                continue
            emitted_interrupts.add(serialized_payload)
            yield _event(
                "approval_required",
                {
                    "thread_id": thread_id,
                    "action": payload.get("action", "approval_required"),
                    "payload": payload,
                },
            )

        stop_reason = state.get("stop_reason")
        if state.get("status") == "halted" and isinstance(stop_reason, str):
            if "failed (" in stop_reason or "Invalid" in stop_reason:
                error_payload = {
                    "message": stop_reason,
                    "retryable": any(
                        name in stop_reason
                        for name in ("TimeoutError", "ConnectionError")
                    ),
                }
    except Exception as error:
        _LOGGER.exception("Triage execution failed")
        error_message = "Triage execution failed."
        if isinstance(error, RuntimeError):
            known_configuration_errors = (
                "OPENAI_API_KEY is not configured.",
                "LLM_MODEL is not configured.",
            )
            if str(error) in known_configuration_errors:
                error_message = f"Triage execution failed: {error}"
        error_payload = {
            "message": error_message,
            "retryable": isinstance(
                error,
                (
                    httpx.TimeoutException,
                    httpx.TransportError,
                    TimeoutError,
                    ConnectionError,
                ),
            ),
        }
        state["status"] = "halted"
        state["stop_reason"] = error_message

    if error_payload is not None:
        yield _event("error", error_payload)

    elapsed_ms = (time.perf_counter() - started_at) * 1000
    await _record_completion(
        request,
        thread_id,
        state,
        elapsed_ms,
        error=error_payload is not None,
    )
    yield _event(
        "done",
        {
            "status": state.get("status", "halted"),
            "stop_reason": state.get("stop_reason"),
            "tokens": state.get("tokens", 0),
            "cost_usd": state.get("cost_usd", 0.0),
        },
    )


def _streaming_response(
    request: Request, thread_id: str, graph_input: Any
) -> StreamingResponse:
    return StreamingResponse(
        _stream_graph(request, thread_id, graph_input),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/claims/{claim_id}/triage")
async def triage_stream(claim_id: str, request: Request) -> StreamingResponse:
    thread_id = str(uuid.uuid4())
    await _record_start(request)
    return _streaming_response(
        request,
        thread_id,
        {"claim_id": claim_id, "thread_id": thread_id},
    )


@router.post("/claims/{claim_id}/triage/run", response_model=TriageResult)
async def triage_run(claim_id: str, request: Request) -> TriageResult:
    graph = request.app.state.evaluation_graph
    thread_id = f"eval-{uuid.uuid4()}"
    config = {"configurable": {"thread_id": thread_id}}
    await _record_start(request)
    request.app.state.evaluation_threads.add(thread_id)
    started_at = time.perf_counter()
    try:
        state = await graph.ainvoke(
            {"claim_id": claim_id, "thread_id": thread_id},
            config,
        )
    except Exception as error:
        await _record_completion(
            request,
            thread_id,
            {},
            (time.perf_counter() - started_at) * 1000,
            error=True,
        )
        raise HTTPException(status_code=502, detail="Triage execution failed.") from error

    if not isinstance(state, dict):
        raise HTTPException(status_code=502, detail="Agent returned an invalid state.")
    elapsed_ms = (time.perf_counter() - started_at) * 1000
    state["latency_ms"] = round(elapsed_ms)
    await _record_completion(
        request,
        thread_id,
        state,
        elapsed_ms,
        error=state.get("status") == "halted"
        and isinstance(state.get("stop_reason"), str)
        and "failed (" in state["stop_reason"],
    )
    return _triage_result(state, thread_id)


@router.post("/approvals/{thread_id}")
async def resume_approval(
    thread_id: str, approval: ApprovalIn, request: Request
) -> StreamingResponse:
    if approval.payout_override is not None and not approval.note.strip():
        raise HTTPException(
            status_code=422,
            detail="A non-empty note is required with payout_override.",
        )

    graph = request.app.state.graph
    if thread_id.startswith("eval-") or thread_id in request.app.state.evaluation_threads:
        raise HTTPException(
            status_code=409,
            detail="Evaluation threads cannot be resumed for approval.",
        )
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await _graph_snapshot(graph, config)
    if "approval_gate" not in getattr(snapshot, "next", ()):
        raise HTTPException(
            status_code=409, detail="This thread is not waiting for approval."
        )

    resume_value: dict[str, Any] = {
        "approve": approval.approve,
        "reviewer": approval.reviewer,
        "note": approval.note,
    }
    if approval.payout_override is not None:
        resume_value["payout_override"] = approval.payout_override
    return _streaming_response(
        request,
        thread_id,
        Command(resume=resume_value),
    )
