from __future__ import annotations

import hmac
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Generator

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel
from starlette.types import ASGIApp, Receive, Scope, Send

READ_SCOPES = frozenset({"claims:read", "policies:read", "claims:write"})
DECIDE_SCOPES = frozenset({"claims:decide", "payments:write"})
_request_scopes: ContextVar[frozenset[str]] = ContextVar(
    "mcp_request_scopes", default=frozenset()
)

JsonObject = dict[str, Any]


class ErrorDetail(BaseModel):
    code: str
    message: str
    required_scope: str | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorDetail


def _data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "./data")).expanduser()


def _error_json(code: str, message: str, required_scope: str | None = None) -> str:
    return ErrorEnvelope(
        error=ErrorDetail(
            code=code, message=message, required_scope=required_scope
        )
    ).model_dump_json(exclude_none=True)


def _raise_tool_error(
    code: str, message: str, required_scope: str | None = None
) -> None:
    raise ToolError(_error_json(code, message, required_scope))


def _require_scope(required_scope: str) -> None:
    if required_scope not in _request_scopes.get():
        _raise_tool_error(
            "INSUFFICIENT_SCOPE",
            "The bearer token does not grant the required scope.",
            required_scope,
        )


def _load_rows(filename: str) -> list[JsonObject]:
    path = _data_dir() / filename
    try:
        with path.open(encoding="utf-8") as data_file:
            rows = json.load(data_file)
    except FileNotFoundError:
        _raise_tool_error("DATA_FILE_NOT_FOUND", f"Required data file {filename} was not found.")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _raise_tool_error("INVALID_DATA_FILE", f"Could not read valid JSON from {filename}.")

    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        _raise_tool_error("INVALID_DATA_FILE", f"{filename} must contain a JSON array of objects.")
    return rows


def _select_fields(row: JsonObject, fields: tuple[str, ...], filename: str) -> JsonObject:
    missing = [field for field in fields if field not in row]
    if missing:
        _raise_tool_error(
            "INVALID_DATA_FILE",
            f"{filename} contains a record missing required fields: {', '.join(missing)}.",
        )
    return {field: row[field] for field in fields}


def _non_empty(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _raise_tool_error("INVALID_ARGUMENT", f"{field} must be a non-empty string.")
    return value


@contextmanager
def _exclusive_outbox_lock(lock_path: Path) -> Generator[None, None, None]:
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _existing_outbox_record(outbox_dir: Path, idempotency_key: str) -> JsonObject | None:
    for path in sorted(outbox_dir.glob("*.jsonl")):
        try:
            with path.open(encoding="utf-8") as records_file:
                for line_number, line in enumerate(records_file, start=1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        _raise_tool_error(
                            "INVALID_OUTBOX",
                            f"{path.name} line {line_number} is not a JSON object.",
                        )
                    if record.get("idempotency_key") == idempotency_key:
                        return record
        except FileNotFoundError:
            continue
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            _raise_tool_error("INVALID_OUTBOX", f"Could not read valid JSONL from {path.name}.")
    return None


def _append_audit_record(
    tool_name: str, payload: JsonObject, idempotency_key: str
) -> JsonObject:
    key = _non_empty(idempotency_key, "idempotency_key")
    outbox_dir = _data_dir() / "outbox"
    try:
        outbox_dir.mkdir(parents=True, exist_ok=True)
        with _exclusive_outbox_lock(outbox_dir / ".idempotency.lock"):
            existing = _existing_outbox_record(outbox_dir, key)
            if existing is not None:
                return existing

            record: JsonObject = {
                "tool": tool_name,
                "idempotency_key": key,
                "created_at": datetime.now(timezone.utc).isoformat(),
                **payload,
            }
            output_path = outbox_dir / f"{tool_name}.jsonl"
            with output_path.open("a", encoding="utf-8") as output_file:
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()
                os.fsync(output_file.fileno())
            return record
    except OSError:
        _raise_tool_error("OUTBOX_IO_ERROR", "Could not safely append the audit record.")


def list_open_claims() -> list[JsonObject]:
    """List open claims using only non-PII summary fields."""
    _require_scope("claims:read")
    fields = (
        "claim_id",
        "product",
        "claim_type",
        "incident_date",
        "reported_date",
        "status",
        "claimed_amount",
    )
    claims = _load_rows("claims.json")
    return [
        _select_fields(claim, fields, "claims.json")
        for claim in claims
        if claim.get("status") == "open"
    ]


def get_claim(claim_id: str) -> JsonObject:
    """Return a full claim, including its claimant statement, for authorized readers."""
    _require_scope("claims:read")
    claim_id = _non_empty(claim_id, "claim_id")
    for claim in _load_rows("claims.json"):
        if claim.get("claim_id") == claim_id:
            return claim
    _raise_tool_error("CLAIM_NOT_FOUND", "No claim was found for the supplied claim_id.")


def get_policy(policy_number: str) -> JsonObject:
    """Return policy dates, sum insured, and deductible without customer details."""
    _require_scope("policies:read")
    policy_number = _non_empty(policy_number, "policy_number")
    fields = (
        "policy_number",
        "inception_date",
        "expiry_date",
        "sum_insured",
        "deductible",
    )
    for policy in _load_rows("policies.json"):
        if policy.get("policy_number") == policy_number:
            return _select_fields(policy, fields, "policies.json")
    _raise_tool_error("POLICY_NOT_FOUND", "No policy was found for the supplied policy_number.")


def get_claim_history(customer_id: str, before_date: str) -> list[JsonObject]:
    """Return claims for a customer dated strictly before the supplied ISO date."""
    _require_scope("claims:read")
    customer_id = _non_empty(customer_id, "customer_id")
    before_date = _non_empty(before_date, "before_date")
    try:
        cutoff = date.fromisoformat(before_date)
    except ValueError:
        _raise_tool_error("INVALID_ARGUMENT", "before_date must be an ISO-8601 date.")

    fields = ("claim_id", "date", "type", "amount", "status")
    history = _load_rows("claim_history.json")
    matches: list[JsonObject] = []
    for record in history:
        if record.get("customer_id") != customer_id:
            continue
        record_date = record.get("date")
        if not isinstance(record_date, str):
            _raise_tool_error("INVALID_DATA_FILE", "claim_history.json contains an invalid date.")
        try:
            prior_date = date.fromisoformat(record_date)
        except ValueError:
            _raise_tool_error("INVALID_DATA_FILE", "claim_history.json contains an invalid date.")
        if prior_date < cutoff:
            matches.append(_select_fields(record, fields, "claim_history.json"))
    return matches


def request_documents(
    claim_id: str, documents: list[str], idempotency_key: str
) -> JsonObject:
    """Record a request for additional claim documents."""
    _require_scope("claims:write")
    claim_id = _non_empty(claim_id, "claim_id")
    if any(not isinstance(document, str) or not document.strip() for document in documents):
        _raise_tool_error("INVALID_ARGUMENT", "documents must contain non-empty strings.")
    return _append_audit_record(
        "request_documents",
        {"claim_id": claim_id, "documents": documents},
        idempotency_key,
    )


def refer_to_siu(
    claim_id: str, indicators: list[str], idempotency_key: str
) -> JsonObject:
    """Record a referral to the Special Investigation Unit."""
    _require_scope("claims:write")
    claim_id = _non_empty(claim_id, "claim_id")
    if any(not isinstance(indicator, str) or not indicator.strip() for indicator in indicators):
        _raise_tool_error("INVALID_ARGUMENT", "indicators must contain non-empty strings.")
    return _append_audit_record(
        "refer_to_siu",
        {"claim_id": claim_id, "indicators": indicators},
        idempotency_key,
    )


def record_decision(
    claim_id: str,
    decision: str,
    primary_clause: str,
    payout_amount: int,
    approved_by: str,
    idempotency_key: str,
) -> JsonObject:
    """Append an approved claim decision to the audit outbox."""
    _require_scope("claims:decide")
    claim_id = _non_empty(claim_id, "claim_id")
    decision = _non_empty(decision, "decision")
    primary_clause = _non_empty(primary_clause, "primary_clause")
    approved_by = _non_empty(approved_by, "approved_by")
    if decision not in {"COVERED", "NOT_COVERED", "NEEDS_INFO", "REFER_SIU"}:
        _raise_tool_error("INVALID_ARGUMENT", "decision is not a supported claim decision.")
    if type(payout_amount) is not int or payout_amount < 0:
        _raise_tool_error("INVALID_ARGUMENT", "payout_amount must be a non-negative integer.")
    return _append_audit_record(
        "record_decision",
        {
            "claim_id": claim_id,
            "decision": decision,
            "primary_clause": primary_clause,
            "payout_amount": payout_amount,
            "approved_by": approved_by,
        },
        idempotency_key,
    )


def issue_payout(
    claim_id: str, amount: int, approved_by: str, idempotency_key: str
) -> JsonObject:
    """Append an approved payment instruction to the audit outbox."""
    _require_scope("payments:write")
    claim_id = _non_empty(claim_id, "claim_id")
    approved_by = _non_empty(approved_by, "approved_by")
    if type(amount) is not int or amount <= 0:
        _raise_tool_error("INVALID_ARGUMENT", "amount must be a positive integer.")
    return _append_audit_record(
        "issue_payout",
        {"claim_id": claim_id, "amount": amount, "approved_by": approved_by},
        idempotency_key,
    )


class BearerTokenMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    @staticmethod
    def _configured_scopes(token: str) -> frozenset[str] | None:
        read_token = os.environ.get("MCP_READ_TOKEN", "").strip()
        decide_token = os.environ.get("MCP_DECIDE_TOKEN", "").strip()
        if read_token and decide_token and hmac.compare_digest(
            read_token.encode("utf-8"), decide_token.encode("utf-8")
        ):
            raise RuntimeError("MCP_READ_TOKEN and MCP_DECIDE_TOKEN must be distinct.")
        supplied_bytes = token.encode("utf-8")
        if read_token and hmac.compare_digest(supplied_bytes, read_token.encode("utf-8")):
            return READ_SCOPES
        if decide_token and hmac.compare_digest(
            supplied_bytes, decide_token.encode("utf-8")
        ):
            return DECIDE_SCOPES
        return None

    @staticmethod
    async def _respond(
        send: Send, status_code: int, code: str, message: str
    ) -> None:
        body = _error_json(code, message).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        if scope["type"] != "http" or scope.get("path") not in {"/mcp", "/mcp/"}:
            await self.app(scope, receive, send)
            return

        configured_tokens = (
            os.environ.get("MCP_READ_TOKEN", "").strip(),
            os.environ.get("MCP_DECIDE_TOKEN", "").strip(),
        )
        if not any(configured_tokens):
            await self._respond(
                send,
                503,
                "AUTH_NOT_CONFIGURED",
                "No MCP bearer tokens are configured.",
            )
            return

        authorization = next(
            (
                value.decode("latin-1")
                for key, value in scope.get("headers", [])
                if key.lower() == b"authorization"
            ),
            "",
        )
        scheme, separator, supplied_token = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer" or not supplied_token.strip():
            await self._respond(
                send,
                401,
                "AUTHENTICATION_REQUIRED",
                "A valid bearer token is required.",
            )
            return

        try:
            scopes = self._configured_scopes(supplied_token.strip())
        except RuntimeError:
            await self._respond(
                send,
                503,
                "AUTH_CONFIGURATION_ERROR",
                "MCP bearer tokens are not configured safely.",
            )
            return
        if scopes is None:
            await self._respond(
                send, 401, "INVALID_TOKEN", "The bearer token is invalid."
            )
            return

        context_token: Token[frozenset[str]] = _request_scopes.set(scopes)
        try:
            await self.app(scope, receive, send)
        finally:
            _request_scopes.reset(context_token)


server = MCPServer(
    name="claims-mcp",
    version="1.0.0",
    instructions="Claims and policy tools with scoped bearer-token access.",
)
server.tool()(list_open_claims)
server.tool()(get_claim)
server.tool()(get_policy)
server.tool()(get_claim_history)
server.tool()(request_documents)
server.tool()(refer_to_siu)
server.tool()(record_decision)
server.tool()(issue_payout)

app = BearerTokenMiddleware(
    server.streamable_http_app(
        streamable_http_path="/mcp",
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[
                "claims-mcp:8001",
                "localhost:*",
                "127.0.0.1:*",
                "[::1]:*",
            ],
            allowed_origins=[
                "http://claims-mcp:8001",
                "http://localhost:*",
                "http://127.0.0.1:*",
                "http://[::1]:*",
            ],
        ),
    )
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
