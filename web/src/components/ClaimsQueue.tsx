import type { ClaimSummary } from "../types";

interface ClaimsQueueProps {
  claims: ClaimSummary[];
  selectedClaimId: string | null;
  loading?: boolean;
  error?: string | null;
  onSelectClaim: (claimId: string) => void;
  onRetry?: () => void;
}

const currency = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

function claimAge(incidentDate: string): string {
  const timestamp = Date.parse(`${incidentDate}T00:00:00Z`);
  if (!Number.isFinite(timestamp)) {
    return "Unknown";
  }
  const days = Math.max(
    0,
    Math.floor((Date.now() - timestamp) / (24 * 60 * 60 * 1000)),
  );
  return `${days} ${days === 1 ? "day" : "days"}`;
}

export function ClaimsQueue({
  claims,
  selectedClaimId,
  loading = false,
  error = null,
  onSelectClaim,
  onRetry,
}: ClaimsQueueProps) {
  return (
    <section className="queue-panel" aria-labelledby="claims-queue-heading">
      <header className="panel-heading">
        <div>
          <p className="eyebrow">Claims workspace</p>
          <h2 id="claims-queue-heading">Open claims</h2>
        </div>
        <span className="count-pill" aria-label={`${claims.length} claims`}>
          {claims.length}
        </span>
      </header>

      {loading && (
        <p className="inline-message" role="status">
          Loading claims…
        </p>
      )}
      {error && (
        <div className="inline-error" role="alert">
          <p>{error}</p>
          {onRetry && (
            <button className="text-button" type="button" onClick={onRetry}>
              Retry
            </button>
          )}
        </div>
      )}
      {!loading && !error && claims.length === 0 && (
        <p className="empty-state">There are no open claims right now.</p>
      )}

      {!loading && !error && claims.length > 0 && (
        <div className="queue-table-wrap">
          <table className="queue-table">
            <thead>
              <tr>
                <th scope="col">Claim</th>
                <th scope="col">Product</th>
                <th scope="col">Type</th>
                <th scope="col">Amount</th>
                <th scope="col">Age</th>
              </tr>
            </thead>
            <tbody>
              {claims.map((claim) => (
                <tr
                  className={
                    claim.claim_id === selectedClaimId ? "is-selected" : undefined
                  }
                  key={claim.claim_id}
                >
                  <td data-label="Claim">
                    <button
                      aria-current={
                        claim.claim_id === selectedClaimId ? "true" : undefined
                      }
                      className="claim-link"
                      onClick={() => onSelectClaim(claim.claim_id)}
                      type="button"
                    >
                      {claim.claim_id}
                    </button>
                  </td>
                  <td data-label="Product">
                    <span className="product-tag">{claim.product}</span>
                  </td>
                  <td className="claim-type" data-label="Type">
                    {claim.claim_type.replaceAll("_", " ")}
                  </td>
                  <td className="claim-amount" data-label="Amount">
                    {currency.format(claim.claimed_amount)}
                  </td>
                  <td className="muted-cell" data-label="Age">
                    {claimAge(claim.incident_date)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
