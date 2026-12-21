from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

Decision = Literal["COVERED", "NOT_COVERED", "NEEDS_INFO", "REFER_SIU"]
Product = Literal["MOTOR", "HOME", "TRAVEL"]


class ClauseHit(BaseModel):
    clause_id: str
    title: str
    text: str
    score: float


class TriageResult(BaseModel):
    claim_id: str
    decision: Decision
    payout_amount: int
    cited_clauses: list[str]
    primary_clause: str
    missing_documents: list[str] = Field(default_factory=list)
    fraud_indicators: list[Literal["a", "b", "c"]] = Field(default_factory=list)
    rationale: str
    status: Literal[
        "awaiting_approval",
        "recorded",
        "rejected",
        "referred",
        "info_requested",
        "halted",
    ]
    stop_reason: str | None = None
    thread_id: str
    tokens: int
    cost_usd: float
    latency_ms: int


class ApprovalIn(BaseModel):
    approve: bool
    reviewer: str
    note: str
    payout_override: int | None = None


class GuardResult(BaseModel):
    allowed: bool
    text: str
    codes: list[str]


class ClaimSummary(BaseModel):
    claim_id: str
    product: Product
    claim_type: str
    incident_date: date
    reported_date: date
    status: str
    claimed_amount: int


class VehicleDetails(BaseModel):
    make_model: str
    registration: str
    age_years: float


class EstimateDetails(BaseModel):
    parts: int
    labour: int


class HomeItem(BaseModel):
    item: str
    category: str
    amount: int


class TripDetails(BaseModel):
    destination: str
    baggage_delay_hours: int | None = None


class ClaimDetail(ClaimSummary):
    policy_number: str
    policy: dict[str, Any]
    documents_received: list[str] = Field(default_factory=list)
    claimant_statement: str
    vehicle: VehicleDetails | None = None
    estimate: EstimateDetails | None = None
    items: list[HomeItem] = Field(default_factory=list)
    trip: TripDetails | None = None


def search_clauses(
    query: str, product: str | None = None, k: int = 5
) -> list[ClauseHit]:
    from api.app.retrieval.search import search_clauses as retrieve_clauses

    return retrieve_clauses(query, product=product, k=k)