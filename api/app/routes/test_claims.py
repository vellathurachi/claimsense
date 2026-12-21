import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langgraph.types import Command
import pytest

import api.app.main as main
import api.app.routes.claims as claims_routes
from api.app.contracts import ClauseHit


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHECKPOINT_DB", ":memory:")
    with TestClient(main.app) as test_client:
        yield test_client


def test_list_claims_returns_validated_summaries(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_read(calls):
        assert calls == [("list_open_claims", {})]
        return [
            [
                {
                    "claim_id": "C-1",
                    "product": "MOTOR",
                    "claim_type": "collision",
                    "incident_date": "2026-01-05",
                    "reported_date": "2026-01-06",
                    "status": "open",
                    "claimed_amount": 12000,
                }
            ]
        ]

    monkeypatch.setattr(claims_routes, "_read_mcp_tools", fake_read)

    response = client.get("/claims")

    assert response.status_code == 200
    assert response.json()[0]["claim_id"] == "C-1"
    assert response.json()[0]["incident_date"] == "2026-01-05"


def test_claim_detail_redacts_pii_and_includes_policy(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_read(calls):
        if calls[0][0] == "get_claim":
            return [
                {
                    "claim_id": "C-2",
                    "product": "MOTOR",
                    "claim_type": "collision",
                    "incident_date": "2026-01-05",
                    "reported_date": "2026-01-06",
                    "status": "open",
                    "claimed_amount": 12000,
                    "policy_number": "P-2",
                    "claimant_statement": "Call 9876543210 or email c@example.com.",
                }
            ]
        assert calls == [("get_policy", {"policy_number": "P-2"})]
        return [
            {
                "policy_number": "P-2",
                "inception_date": "2025-01-01",
                "expiry_date": "2026-12-31",
                "sum_insured": 50000,
                "deductible": 2500,
            }
        ]

    monkeypatch.setattr(claims_routes, "_read_mcp_tools", fake_read)

    response = client.get("/claims/C-2")

    assert response.status_code == 200
    payload = response.json()
    assert payload["claimant_statement"] == "Call [PHONE] or email [EMAIL]."
    assert payload["policy"]["policy_number"] == "P-2"
    assert "9876543210" not in response.text
    assert "c@example.com" not in response.text


def _triage_state(status: str = "awaiting_approval") -> dict:
    return {
        "claim_id": "C-3",
        "thread_id": "thread-3",
        "decision": "COVERED",
        "primary_clause": "MOTOR-2.1",
        "cited_clauses": ["MOTOR-2.1"],
        "missing_documents": [],
        "fraud_indicators": [],
        "payout_amount": 5000,
        "rationale": "The policy covers the reported collision.",
        "status": status,
        "stop_reason": None,
        "tokens": 10,
        "cost_usd": 0.001,
        "latency_ms": 25,
        "guard_codes": ["pii_redacted"],
    }


class InterruptingGraph:
    def __init__(self) -> None:
        self.payload = {
            "action": "approval_required",
            "claim_id": "C-3",
            "decision": "COVERED",
            "primary_clause": "MOTOR-2.1",
            "cited_clauses": ["MOTOR-2.1"],
            "payout_amount": 5000,
            "rationale": "The policy covers the reported collision.",
        }

    async def astream(self, graph_input, config, *, stream_mode):
        assert stream_mode == "updates"
        yield {
            "load_claim": {
                "claim": {"claimant_statement": "Secret 9876543210"},
                "steps": 1,
            }
        }
        yield {
            "retrieve_clauses": {
                "retrieved_clauses": [
                    ClauseHit(
                        clause_id="MOTOR-2.1",
                        title="Accidental damage",
                        text="Policy text.",
                        score=0.9,
                    )
                ]
            }
        }
        yield {"screen_input": {"guard_codes": ["pii_redacted"]}}
        yield {"__interrupt__": [SimpleNamespace(value=self.payload)]}

    async def aget_state(self, config):
        state = _triage_state()
        state["thread_id"] = config["configurable"]["thread_id"]
        return SimpleNamespace(
            values=state,
            tasks=[
                SimpleNamespace(
                    interrupts=[SimpleNamespace(value=self.payload)]
                )
            ],
            next=("approval_gate",),
        )


def test_triage_stream_emits_events_and_finishes_with_done(
    client: TestClient,
) -> None:
    client.app.state.graph = InterruptingGraph()

    response = client.post("/claims/C-3/triage")
    text = response.text
    event_names = [
        block.splitlines()[0].removeprefix("event: ")
        for block in text.strip().split("\n\n")
    ]

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert event_names[-1] == "done"
    assert "status" in event_names
    assert "evidence" in event_names
    assert "guard" in event_names
    assert "decision" in event_names
    assert "approval_required" in event_names
    assert "Secret 9876543210" not in text
    blocks = text.strip().split("\n\n")
    approval_data = next(
        json.loads(block.split("data: ", 1)[1])
        for block in blocks
        if block.startswith("event: approval_required")
    )
    decision_data = next(
        json.loads(block.split("data: ", 1)[1])
        for block in blocks
        if block.startswith("event: decision")
    )
    assert approval_data["thread_id"] == decision_data["thread_id"]


def test_non_streaming_triage_returns_result_at_approval_pause(
    client: TestClient,
) -> None:
    class PausedGraph:
        async def ainvoke(self, graph_input, config):
            assert graph_input["claim_id"] == "C-3"
            assert graph_input["thread_id"] == config["configurable"]["thread_id"]
            return {**_triage_state(), "thread_id": graph_input["thread_id"]}

    client.app.state.evaluation_graph = PausedGraph()

    response = client.post("/claims/C-3/triage/run")

    assert response.status_code == 200
    assert response.json()["status"] == "awaiting_approval"
    assert response.json()["decision"] == "COVERED"
    assert response.json()["thread_id"].startswith("eval-")

    approval_response = client.post(
        f"/approvals/{response.json()['thread_id']}",
        json={"approve": True, "reviewer": "reviewer-1", "note": "Reviewed."},
    )
    assert approval_response.status_code == 409


def test_streaming_failure_emits_error_and_done_last(client: TestClient) -> None:
    class FailingGraph:
        async def astream(self, graph_input, config, *, stream_mode):
            raise RuntimeError("private internal details")
            yield {}

    client.app.state.graph = FailingGraph()

    response = client.post("/claims/C-9/triage")
    event_names = [
        block.splitlines()[0].removeprefix("event: ")
        for block in response.text.strip().split("\n\n")
    ]

    assert event_names == ["error", "done"]
    assert "private internal details" not in response.text


def test_approval_resume_streams_remaining_events(
    client: TestClient,
) -> None:
    class ResumedGraph:
        def __init__(self) -> None:
            self.awaiting_snapshot = True

        async def aget_state(self, config):
            if self.awaiting_snapshot:
                self.awaiting_snapshot = False
                return SimpleNamespace(
                    values=_triage_state(), tasks=(), next=("approval_gate",)
                )
            return SimpleNamespace(
                values=_triage_state("recorded"), tasks=(), next=()
            )

        async def astream(self, graph_input, config, *, stream_mode):
            assert isinstance(graph_input, Command)
            assert graph_input.resume == {
                "approve": True,
                "reviewer": "reviewer-1",
                "note": "Reviewed.",
                "payout_override": 4500,
            }
            yield {"act": {"status": "recorded", "steps": 1}}

    client.app.state.graph = ResumedGraph()

    response = client.post(
        "/approvals/thread-3",
        json={
            "approve": True,
            "reviewer": "reviewer-1",
            "note": "Reviewed.",
            "payout_override": 4500,
        },
    )

    assert response.status_code == 200
    assert "event: decision" in response.text
    assert response.text.rstrip().endswith("event: done\ndata: {\"status\":\"recorded\",\"stop_reason\":null,\"tokens\":10,\"cost_usd\":0.001}")


def test_payout_override_requires_non_empty_note(
    client: TestClient,
) -> None:
    response = client.post(
        "/approvals/thread-3",
        json={
            "approve": True,
            "reviewer": "reviewer-1",
            "note": "  ",
            "payout_override": 4500,
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "A non-empty note is required with payout_override."


def test_health_and_metrics_endpoints(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def mcp_reachable() -> bool:
        return True

    monkeypatch.setattr(main, "_mcp_reachable", mcp_reachable)
    monkeypatch.setattr(main, "_data_dir_loaded", lambda: True)
    monkeypatch.setenv("OPENAI_API_KEY", "configured")

    health = client.get("/health")
    metrics = client.get("/metrics")

    assert health.json() == {
        "status": "ok",
        "checks": {
            "mcp_reachable": True,
            "data_dir_loaded": True,
            "openai_api_key_present": True,
        },
    }
    assert metrics.json() == {
        "runs": 0,
        "tokens": 0,
        "cost_usd": 0.0,
        "guard_hits": 0,
        "errors": 0,
        "latencies": {
            "count": 0,
            "min_ms": None,
            "max_ms": None,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
        },
    }
