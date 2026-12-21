export type Decision =
  | "COVERED"
  | "NOT_COVERED"
  | "NEEDS_INFO"
  | "REFER_SIU";

export type Product = "MOTOR" | "HOME" | "TRAVEL";
export type FraudIndicator = "a" | "b" | "c";
export type TriageStatus =
  | "awaiting_approval"
  | "recorded"
  | "rejected"
  | "referred"
  | "info_requested"
  | "halted";

export interface ClauseHit {
  clause_id: string;
  title: string;
  text: string;
  score: number;
}

export interface TriageResult {
  claim_id: string;
  decision: Decision;
  payout_amount: number;
  cited_clauses: string[];
  primary_clause: string;
  missing_documents: string[];
  fraud_indicators: FraudIndicator[];
  rationale: string;
  status: TriageStatus;
  stop_reason: string | null;
  thread_id: string;
  tokens: number;
  cost_usd: number;
  latency_ms: number;
}

export interface ApprovalIn {
  approve: boolean;
  reviewer: string;
  note: string;
  payout_override?: number | null;
}

export interface ClaimSummary {
  claim_id: string;
  product: Product;
  claim_type: string;
  incident_date: string;
  reported_date: string;
  status: string;
  claimed_amount: number;
}

export interface VehicleDetails {
  make_model: string;
  registration: string;
  age_years: number;
}

export interface EstimateDetails {
  parts: number;
  labour: number;
}

export interface HomeItem {
  item: string;
  category: string;
  amount: number;
}

export interface TripDetails {
  destination: string;
  baggage_delay_hours: number | null;
}

export interface ClaimDetail extends ClaimSummary {
  policy_number: string;
  policy: Record<string, unknown>;
  documents_received: string[];
  claimant_statement: string;
  vehicle: VehicleDetails | null;
  estimate: EstimateDetails | null;
  items: HomeItem[];
  trip: TripDetails | null;
}
