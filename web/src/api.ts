import type {
  ApprovalIn,
  ClaimDetail,
  ClaimSummary,
  Decision,
  FraudIndicator,
  TriageResult,
  TriageStatus,
} from "./types";

export interface TriageStatusEvent {
  node: string;
  message: string;
}

export interface TriageEvidenceEvent {
  clause_id: string;
  title: string;
  score: number;
}

export interface TriageGuardEvent {
  code: string;
  detail: string;
}

export interface ApprovalRequiredEvent {
  thread_id: string;
  action: string;
  payload: Record<string, unknown>;
}

export interface TriageErrorEvent {
  message: string;
  retryable: boolean;
}

export interface TriageDoneEvent {
  status: TriageStatus;
  stop_reason: string | null;
  tokens: number;
  cost_usd: number;
}

export type TriageEvent =
  | { type: "status"; data: TriageStatusEvent }
  | { type: "evidence"; data: TriageEvidenceEvent }
  | { type: "guard"; data: TriageGuardEvent }
  | { type: "decision"; data: TriageResult }
  | { type: "approval_required"; data: ApprovalRequiredEvent }
  | { type: "error"; data: TriageErrorEvent }
  | { type: "done"; data: TriageDoneEvent };

export type TriageEventHandler = (event: TriageEvent) => void;

const API_URL = (
  import.meta.env.VITE_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isString(value: unknown): value is string {
  return typeof value === "string";
}

function isNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(isString);
}

function isDecision(value: unknown): value is Decision {
  return (
    value === "COVERED" ||
    value === "NOT_COVERED" ||
    value === "NEEDS_INFO" ||
    value === "REFER_SIU"
  );
}

function isFraudIndicator(value: unknown): value is FraudIndicator {
  return value === "a" || value === "b" || value === "c";
}

function isFraudIndicatorArray(value: unknown): value is FraudIndicator[] {
  return Array.isArray(value) && value.every(isFraudIndicator);
}

function isTriageStatus(value: unknown): value is TriageStatus {
  return (
    value === "awaiting_approval" ||
    value === "recorded" ||
    value === "rejected" ||
    value === "referred" ||
    value === "info_requested" ||
    value === "halted"
  );
}

function parseTriageResult(value: unknown): TriageResult | null {
  if (
    !isRecord(value) ||
    !isString(value.claim_id) ||
    !isDecision(value.decision) ||
    !isNumber(value.payout_amount) ||
    !isStringArray(value.cited_clauses) ||
    !isString(value.primary_clause) ||
    !isStringArray(value.missing_documents) ||
    !isFraudIndicatorArray(value.fraud_indicators) ||
    !isString(value.rationale) ||
    !isTriageStatus(value.status) ||
    !(value.stop_reason === null || isString(value.stop_reason)) ||
    !isString(value.thread_id) ||
    !isNumber(value.tokens) ||
    !isNumber(value.cost_usd) ||
    !isNumber(value.latency_ms)
  ) {
    return null;
  }
  return {
    claim_id: value.claim_id,
    decision: value.decision,
    payout_amount: value.payout_amount,
    cited_clauses: value.cited_clauses,
    primary_clause: value.primary_clause,
    missing_documents: value.missing_documents,
    fraud_indicators: value.fraud_indicators,
    rationale: value.rationale,
    status: value.status,
    stop_reason: value.stop_reason,
    thread_id: value.thread_id,
    tokens: value.tokens,
    cost_usd: value.cost_usd,
    latency_ms: value.latency_ms,
  };
}

function parseTriageEvent(eventName: string, value: unknown): TriageEvent | null {
  if (!isRecord(value)) {
    throw new Error(`Invalid ${eventName} event payload.`);
  }

  switch (eventName) {
    case "status":
      if (isString(value.node) && isString(value.message)) {
        return {
          type: "status",
          data: { node: value.node, message: value.message },
        };
      }
      break;
    case "evidence":
      if (
        isString(value.clause_id) &&
        isString(value.title) &&
        isNumber(value.score)
      ) {
        return {
          type: "evidence",
          data: {
            clause_id: value.clause_id,
            title: value.title,
            score: value.score,
          },
        };
      }
      break;
    case "guard":
      if (isString(value.code) && isString(value.detail)) {
        return {
          type: "guard",
          data: { code: value.code, detail: value.detail },
        };
      }
      break;
    case "decision": {
      const result = parseTriageResult(value);
      if (result) {
        return { type: "decision", data: result };
      }
      break;
    }
    case "approval_required":
      if (
        isString(value.thread_id) &&
        isString(value.action) &&
        isRecord(value.payload)
      ) {
        return {
          type: "approval_required",
          data: {
            thread_id: value.thread_id,
            action: value.action,
            payload: value.payload,
          },
        };
      }
      break;
    case "error":
      if (isString(value.message) && typeof value.retryable === "boolean") {
        return {
          type: "error",
          data: { message: value.message, retryable: value.retryable },
        };
      }
      break;
    case "done":
      if (
        isTriageStatus(value.status) &&
        (value.stop_reason === null || isString(value.stop_reason)) &&
        isNumber(value.tokens) &&
        isNumber(value.cost_usd)
      ) {
        return {
          type: "done",
          data: {
            status: value.status,
            stop_reason: value.stop_reason,
            tokens: value.tokens,
            cost_usd: value.cost_usd,
          },
        };
      }
      break;
    default:
      return null;
  }

  throw new Error(`Invalid ${eventName} event payload.`);
}

function parseSseBlock(block: string): TriageEvent | null {
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of block.split("\n")) {
    if (!line || line.startsWith(":")) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).replace(/^ /, ""));
    }
  }

  if (dataLines.length === 0) {
    return null;
  }
  const payload: unknown = JSON.parse(dataLines.join("\n"));
  return parseTriageEvent(eventName, payload);
}

async function consumeEventStream(
  response: Response,
  onEvent: TriageEventHandler,
): Promise<void> {
  if (!response.body) {
    throw new Error("The server returned an empty event stream.");
  }
  if (!response.headers.get("content-type")?.includes("text/event-stream")) {
    throw new Error("The server response was not an event stream.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let receivedDone = false;

  const dispatch = (block: string): void => {
    const event = parseSseBlock(block);
    if (!event) {
      return;
    }
    onEvent(event);
    if (event.type === "done") {
      receivedDone = true;
    }
  };

  try {
    while (!receivedDone) {
      const { value, done } = await reader.read();
      if (value) {
        buffer += decoder.decode(value, { stream: true });
      }
      if (done) {
        buffer += decoder.decode();
      }
      buffer = buffer.replace(/\r\n/g, "\n");

      let separatorIndex = buffer.indexOf("\n\n");
      while (separatorIndex !== -1 && !receivedDone) {
        dispatch(buffer.slice(0, separatorIndex));
        buffer = buffer.slice(separatorIndex + 2);
        separatorIndex = buffer.indexOf("\n\n");
      }
      if (done) {
        if (buffer.trim()) {
          dispatch(buffer);
        }
        break;
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }

  if (!receivedDone) {
    throw new Error("The event stream ended before its done event.");
  }
}

async function throwForResponseError(response: Response): Promise<void> {
  if (response.ok) {
    return;
  }
  const body = await response.text();
  let detail = "";
  if (body) {
    try {
      const payload: unknown = JSON.parse(body);
      if (isRecord(payload) && isString(payload.detail)) {
        detail = payload.detail;
      }
    } catch {
      detail = "";
    }
  }
  throw new Error(detail || `Request failed with status ${response.status}.`);
}

export async function fetchClaims(
  signal?: AbortSignal,
): Promise<ClaimSummary[]> {
  const response = await fetch(`${API_URL}/claims`, { signal });
  await throwForResponseError(response);
  return (await response.json()) as ClaimSummary[];
}

export async function fetchClaim(
  claimId: string,
  signal?: AbortSignal,
): Promise<ClaimDetail> {
  const response = await fetch(
    `${API_URL}/claims/${encodeURIComponent(claimId)}`,
    { signal },
  );
  await throwForResponseError(response);
  return (await response.json()) as ClaimDetail;
}

export async function streamTriage(
  claimId: string,
  onEvent: TriageEventHandler,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(
    `${API_URL}/claims/${encodeURIComponent(claimId)}/triage`,
    {
      method: "POST",
      headers: { Accept: "text/event-stream" },
      signal,
    },
  );
  await throwForResponseError(response);
  await consumeEventStream(response, onEvent);
}

export async function submitApproval(
  threadId: string,
  payload: ApprovalIn,
  onEvent: TriageEventHandler,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(
    `${API_URL}/approvals/${encodeURIComponent(threadId)}`,
    {
      method: "POST",
      headers: {
        Accept: "text/event-stream",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
      signal,
    },
  );
  await throwForResponseError(response);
  await consumeEventStream(response, onEvent);
}
