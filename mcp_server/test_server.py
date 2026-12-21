import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Generator

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from starlette.testclient import TestClient

from mcp_server import server


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MCP_READ_TOKEN", "read-test-token")
    monkeypatch.setenv("MCP_DECIDE_TOKEN", "decide-test-token")

    (tmp_path / "claims.json").write_text(
        json.dumps(
            [
                {
                    "claim_id": "C-1",
                    "policy_number": "P-1",
                    "customer_id": "customer-private",
                    "product": "MOTOR",
                    "claim_type": "collision",
                    "incident_date": "2025-03-01",
                    "reported_date": "2025-03-02",
                    "status": "open",
                    "claimed_amount": 1200,
                    "claimant_statement": "statement-private",
                },
                {
                    "claim_id": "C-2",
                    "product": "HOME",
                    "claim_type": "fire",
                    "incident_date": "2025-03-01",
                    "reported_date": "2025-03-02",
                    "status": "closed",
                    "claimed_amount": 2000,
                },
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "policies.json").write_text(
        json.dumps(
            [
                {
                    "policy_number": "P-1",
                    "customer_id": "customer-private",
                    "inception_date": "2025-01-01",
                    "expiry_date": "2025-12-31",
                    "sum_insured": 50000,
                    "deductible": 1000,
                }
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "claim_history.json").write_text(
        json.dumps(
            [
                {
                    "customer_id": "customer-private",
                    "claim_id": "H-1",
                    "date": "2025-01-01",
                    "type": "collision",
                    "amount": 1000,
                    "status": "settled",
                },
                {
                    "customer_id": "customer-private",
                    "claim_id": "H-2",
                    "date": "2025-03-01",
                    "type": "collision",
                    "amount": 2000,
                    "status": "settled",
                },
            ]
        ),
        encoding="utf-8",
    )
    return tmp_path


@contextmanager
def _using_token(token: str) -> Generator[None, None, None]:
    scopes = server.BearerTokenMiddleware._configured_scopes(token)
    assert scopes is not None
    context_token = server._request_scopes.set(scopes)
    try:
        yield
    finally:
        server._request_scopes.reset(context_token)


def _tool_error_code(error: ToolError) -> dict[str, str]:
    return json.loads(str(error))["error"]


def test_all_read_tools_use_data_dir_and_no_customer_tool_is_registered(
    data_dir: Path,
) -> None:
    with _using_token(os.environ["MCP_READ_TOKEN"]):
        open_claims = server.list_open_claims()
        claim = server.get_claim("C-1")
        policy = server.get_policy("P-1")
        history = server.get_claim_history("customer-private", "2025-03-01")

    assert len(open_claims) == 1
    assert open_claims[0]["claim_id"] == "C-1"
    assert "customer_id" not in open_claims[0]
    assert "claimant_statement" not in open_claims[0]

    assert claim["customer_id"] == "customer-private"
    assert claim["claimant_statement"] == "statement-private"
    assert policy == {
        "policy_number": "P-1",
        "inception_date": "2025-01-01",
        "expiry_date": "2025-12-31",
        "sum_insured": 50000,
        "deductible": 1000,
    }
    assert [record["claim_id"] for record in history] == ["H-1"]
    assert "customer_id" not in history[0]

    tool_names = {tool.name for tool in server.server._tool_manager.list_tools()}
    assert tool_names == {
        "list_open_claims",
        "get_claim",
        "get_policy",
        "get_claim_history",
        "request_documents",
        "refer_to_siu",
        "record_decision",
        "issue_payout",
    }
    assert data_dir == Path(os.environ["DATA_DIR"])


def test_each_write_tool_is_idempotent(data_dir: Path) -> None:
    write_cases = (
        (
            "request_documents",
            server.request_documents,
            ("C-1", ["invoice"], "request-key"),
            "claims:write",
        ),
        (
            "refer_to_siu",
            server.refer_to_siu,
            ("C-1", ["b"], "referral-key"),
            "claims:write",
        ),
        (
            "record_decision",
            server.record_decision,
            ("C-1", "COVERED", "MOTOR-1", 100, "reviewer", "decision-key"),
            "claims:decide",
        ),
        (
            "issue_payout",
            server.issue_payout,
            ("C-1", 100, "reviewer", "payout-key"),
            "payments:write",
        ),
    )
    tokens = {
        "claims:write": os.environ["MCP_READ_TOKEN"],
        "claims:decide": os.environ["MCP_DECIDE_TOKEN"],
        "payments:write": os.environ["MCP_DECIDE_TOKEN"],
    }

    for tool_name, write_tool, args, required_scope in write_cases:
        with _using_token(tokens[required_scope]):
            first = write_tool(*args)
            repeated = write_tool(*args)

        assert repeated == first
        outbox_file = data_dir / "outbox" / f"{tool_name}.jsonl"
        assert len(outbox_file.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize(
    ("tool", "arguments", "required_scope"),
    [
        (
            server.record_decision,
            ("C-1", "COVERED", "MOTOR-1", 100, "reviewer", "denied-decision"),
            "claims:decide",
        ),
        (
            server.issue_payout,
            ("C-1", 100, "reviewer", "denied-payout"),
            "payments:write",
        ),
    ],
)
def test_read_token_cannot_write_decisions_or_payments(
    data_dir: Path,
    tool: Callable[..., dict[str, Any]],
    arguments: tuple[Any, ...],
    required_scope: str,
) -> None:
    with _using_token(os.environ["MCP_READ_TOKEN"]):
        with pytest.raises(ToolError) as raised:
            tool(*arguments)

    error = _tool_error_code(raised.value)
    assert error["code"] == "INSUFFICIENT_SCOPE"
    assert error["required_scope"] == required_scope
    assert not (data_dir / "outbox").exists()


def test_missing_and_invalid_bearer_tokens_return_typed_errors(
    data_dir: Path,
) -> None:
    assert data_dir.exists()
    with TestClient(server.app) as client:
        missing = client.post("/mcp", json={})
        invalid = client.post(
            "/mcp",
            headers={"Authorization": "Bearer invalid-token"},
            json={},
        )

    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "AUTHENTICATION_REQUIRED"
    assert invalid.status_code == 401
    assert invalid.json()["error"]["code"] == "INVALID_TOKEN"
