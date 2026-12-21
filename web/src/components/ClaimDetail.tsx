import type { TriageEvent } from "../api";
import { ApprovalCard } from "./ApprovalCard";
import { TriageStream } from "./TriageStream";
import type { ApprovalIn, ClaimDetail as ClaimDetailData } from "../types";

interface ClaimDetailProps {
  claim: ClaimDetailData | null;
  loading?: boolean;
  error?: string | null;
  triageError?: string | null;
  isStreaming?: boolean;
  triageEvents?: TriageEvent[];
  onStartTriage: (claimId: string) => void;
  onStopTriage: () => void;
  onSubmitApproval: (threadId: string, payload: ApprovalIn) => void;
  onRetryLoad?: () => void;
  onRetryTriage?: () => void;
}

const currency = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

function formatDate(value: string): string {
  const date = new Date(`${value}T00:00:00`);
  return Number.isNaN(date.valueOf())
    ? value
    : new Intl.DateTimeFormat("en-IN", {
        day: "numeric",
        month: "short",
        year: "numeric",
      }).format(date);
}

function policyText(value: unknown): string {
  if (typeof value !== "string" && typeof value !== "number") {
    return "Not provided";
  }
  return String(value);
}

export function ClaimDetail({
  claim,
  loading = false,
  error = null,
  triageError = null,
  isStreaming = false,
  triageEvents = [],
  onStartTriage,
  onStopTriage,
  onSubmitApproval,
  onRetryLoad,
  onRetryTriage,
}: ClaimDetailProps) {
  if (loading) {
    return (
      <section className="detail-panel" aria-live="polite">
        <p className="inline-message">Loading claim details…</p>
      </section>
    );
  }

  if (error) {
    return (
      <section className="detail-panel" role="alert">
        <div className="empty-detail">
          <span className="empty-icon" aria-hidden="true">
            !
          </span>
          <h2>Claim details unavailable</h2>
          <p>{error}</p>
          {onRetryLoad && (
            <button
              className="button button-secondary"
              onClick={onRetryLoad}
              type="button"
            >
              Retry
            </button>
          )}
        </div>
      </section>
    );
  }

  if (!claim) {
    return (
      <section className="detail-panel">
        <div className="empty-detail">
          <span className="empty-icon" aria-hidden="true">
            ↖
          </span>
          <h2>Select a claim</h2>
          <p>Choose an open claim to review its details and policy.</p>
        </div>
      </section>
    );
  }

  const approval = [...triageEvents]
    .reverse()
    .find(
      (event): event is Extract<TriageEvent, { type: "approval_required" }> =>
        event.type === "approval_required",
    );
  const latestDecision = [...triageEvents]
    .reverse()
    .find(
      (event): event is Extract<TriageEvent, { type: "decision" }> =>
        event.type === "decision",
    );
  const approvalPending =
    approval !== undefined &&
    (latestDecision === undefined ||
      latestDecision.data.status === "awaiting_approval");

  return (
    <section className="detail-panel" aria-labelledby="claim-detail-heading">
      <header className="detail-header">
        <div>
          <p className="eyebrow">Claim overview</p>
          <div className="title-line">
            <h2 id="claim-detail-heading">{claim.claim_id}</h2>
            <span className="product-tag">{claim.product}</span>
          </div>
          <p className="subtitle">
            {claim.claim_type.replaceAll("_", " ")} · {claim.status}
          </p>
        </div>
        <div className="triage-actions">
          {isStreaming ? (
            <button
              className="button button-stop"
              onClick={onStopTriage}
              type="button"
            >
              <span className="stop-mark" aria-hidden="true" />
              Stop
            </button>
          ) : triageError ? (
            <button
              className="button button-primary"
              onClick={onRetryTriage}
              type="button"
            >
              Retry triage
            </button>
          ) : (
            <button
              className="button button-primary"
              onClick={() => onStartTriage(claim.claim_id)}
              type="button"
            >
              Start triage
            </button>
          )}
        </div>
      </header>

      {triageError && !approvalPending && (
        <div className="inline-error triage-error" role="alert">
          <strong>Triage could not be completed.</strong>
          <span>{triageError}</span>
        </div>
      )}

      <div className="detail-grid">
        <section className="info-card" aria-labelledby="claim-summary-heading">
          <h3 id="claim-summary-heading">Claim details</h3>
          <dl className="details-list">
            <div>
              <dt>Incident date</dt>
              <dd>{formatDate(claim.incident_date)}</dd>
            </div>
            <div>
              <dt>Reported date</dt>
              <dd>{formatDate(claim.reported_date)}</dd>
            </div>
            <div>
              <dt>Claimed amount</dt>
              <dd className="strong-value">
                {currency.format(claim.claimed_amount)}
              </dd>
            </div>
            <div>
              <dt>Policy number</dt>
              <dd>{claim.policy_number}</dd>
            </div>
            {claim.vehicle && (
              <div>
                <dt>Vehicle</dt>
                <dd>
                  {claim.vehicle.make_model} · {claim.vehicle.age_years} years
                </dd>
              </div>
            )}
            {claim.estimate && (
              <div>
                <dt>Repair estimate</dt>
                <dd>
                  Parts {currency.format(claim.estimate.parts)} · Labour{" "}
                  {currency.format(claim.estimate.labour)}
                </dd>
              </div>
            )}
            {claim.trip && (
              <div>
                <dt>Trip</dt>
                <dd>
                  {claim.trip.destination}
                  {claim.trip.baggage_delay_hours !== null &&
                    ` · ${claim.trip.baggage_delay_hours}h baggage delay`}
                </dd>
              </div>
            )}
          </dl>
        </section>

        <section className="info-card" aria-labelledby="policy-summary-heading">
          <h3 id="policy-summary-heading">Policy summary</h3>
          <dl className="details-list">
            <div>
              <dt>Coverage limit</dt>
              <dd className="strong-value">
                {typeof claim.policy.sum_insured === "number"
                  ? currency.format(claim.policy.sum_insured)
                  : "Not provided"}
              </dd>
            </div>
            <div>
              <dt>Deductible</dt>
              <dd>
                {typeof claim.policy.deductible === "number"
                  ? currency.format(claim.policy.deductible)
                  : "Not provided"}
              </dd>
            </div>
            <div>
              <dt>Inception</dt>
              <dd>{policyText(claim.policy.inception_date)}</dd>
            </div>
            <div>
              <dt>Expiry</dt>
              <dd>{policyText(claim.policy.expiry_date)}</dd>
            </div>
          </dl>
        </section>
      </div>

      <section className="statement-card" aria-labelledby="statement-heading">
        <div className="section-title-row">
          <div>
            <p className="eyebrow">Customer account</p>
            <h3 id="statement-heading">Claimant statement</h3>
          </div>
          <span className="privacy-label">PII redacted</span>
        </div>
        <p className="statement-text">{claim.claimant_statement}</p>
      </section>

      <TriageStream
        claimedAmount={claim.claimed_amount}
        events={triageEvents}
        isStreaming={isStreaming}
      />
      {approvalPending && approval && (
        <ApprovalCard
          approval={approval.data}
          error={triageError}
          onSubmit={onSubmitApproval}
          submitting={isStreaming}
        />
      )}
    </section>
  );
}
