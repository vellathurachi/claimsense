import type { TriageEvent } from "../api";

interface TriageStreamProps {
  events: TriageEvent[];
  isStreaming: boolean;
  claimedAmount: number;
}

const currency = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

function isAlertGuard(code: string): boolean {
  return (
    code === "injection_flagged" ||
    code === "invalid_citation" ||
    code === "pii_in_rationale" ||
    code === "budget_exceeded"
  );
}

function budgetGuard(events: TriageEvent[]): string | null {
  const done = [...events]
    .reverse()
    .find((event) => event.type === "done");
  if (
    done?.type === "done" &&
    done.data.status === "halted" &&
    done.data.stop_reason &&
    /maximum (agent steps|per-claim cost)/i.test(done.data.stop_reason)
  ) {
    return done.data.stop_reason;
  }
  return null;
}

export function TriageStream({
  events,
  isStreaming,
  claimedAmount,
}: TriageStreamProps) {
  const statuses = events.filter((event) => event.type === "status");
  const guards = events.filter((event) => event.type === "guard");
  const evidence = events.filter((event) => event.type === "evidence");
  const decision = [...events]
    .reverse()
    .find((event) => event.type === "decision");
  const budgetStop = budgetGuard(events);
  const hasProgress = isStreaming || events.length > 0;

  if (!hasProgress) {
    return null;
  }

  return (
    <section
      className="triage-stream"
      aria-labelledby="triage-progress-heading"
      aria-live="polite"
    >
      <header className="triage-stream__header">
        <div>
          <p className="eyebrow">Automated review</p>
          <h3 id="triage-progress-heading">Triage progress</h3>
        </div>
        {isStreaming && <span className="live-indicator">In progress</span>}
      </header>

      {statuses.length > 0 ? (
        <ol className="triage-steps">
          {statuses.map((event, index) =>
            event.type === "status" ? (
              <li
                className={
                  index === statuses.length - 1 && isStreaming
                    ? "triage-step triage-step--current"
                    : "triage-step"
                }
                key={`${event.data.node}-${index}`}
              >
                <span className="triage-step__marker" aria-hidden="true">
                  {index === statuses.length - 1 && isStreaming ? "…" : "✓"}
                </span>
                <span>
                  <strong>{event.data.node.replaceAll("_", " ")}</strong>
                  <small>{event.data.message}</small>
                </span>
              </li>
            ) : null,
          )}
        </ol>
      ) : (
        <p className="progress-message">
          {isStreaming ? "Preparing the claim review…" : "No triage steps reported."}
        </p>
      )}

      {(guards.length > 0 || budgetStop) && (
        <section className="guard-panel" aria-label="Guardrail flags">
          <h4>Guardrails</h4>
          <div className="guard-badges">
            {guards.map((event, index) =>
              event.type === "guard" ? (
                <span
                  className={
                    isAlertGuard(event.data.code)
                      ? "guard-badge guard-badge--alert"
                      : "guard-badge guard-badge--info"
                  }
                  key={`${event.data.code}-${index}`}
                  title={event.data.detail}
                >
                  {event.data.code.replaceAll("_", " ")}
                </span>
              ) : null,
            )}
            {budgetStop && (
              <span
                className="guard-badge guard-badge--alert"
                title={budgetStop}
              >
                budget exceeded
              </span>
            )}
          </div>
        </section>
      )}

      {evidence.length > 0 && (
        <section className="triage-evidence" aria-label="Retrieved policy clauses">
          <h4>Policy evidence</h4>
          {evidence.map((event, index) =>
            event.type === "evidence" ? (
              <details
                className="evidence-disclosure"
                key={`${event.data.clause_id}-${index}`}
              >
                <summary>
                  <span className="evidence-disclosure__title">
                    <strong>{event.data.clause_id}</strong>
                    <span>{event.data.title}</span>
                  </span>
                  <small>{Math.round(event.data.score * 100)}% match</small>
                </summary>
                <p>
                  This clause was retrieved as supporting policy evidence.
                  Refer to the policy wording for the full clause text.
                </p>
              </details>
            ) : null,
          )}
        </section>
      )}

      {decision?.type === "decision" && (
        <section className="triage-outcome" aria-label="Triage decision">
          <div className="triage-outcome__heading">
            <div>
              <p className="eyebrow">Decision</p>
              <h4>{decision.data.decision.replaceAll("_", " ")}</h4>
            </div>
            <span className="triage-outcome__status">
              {decision.data.status.replaceAll("_", " ")}
            </span>
          </div>

          <div className="payout-breakdown">
            <h5>Payout breakdown</h5>
            <div>
              <span>Claimed amount</span>
              <strong>{currency.format(claimedAmount)}</strong>
            </div>
            <div>
              <span>Proposed payout</span>
              <strong>{currency.format(decision.data.payout_amount)}</strong>
            </div>
          </div>

          <div className="rationale-block">
            <h5>Rationale</h5>
            <p>{decision.data.rationale}</p>
          </div>
        </section>
      )}
    </section>
  );
}
