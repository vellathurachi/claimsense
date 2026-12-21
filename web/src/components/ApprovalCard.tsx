import { useEffect, useState } from "react";

import type { ApprovalRequiredEvent } from "../api";
import type { ApprovalIn, Decision } from "../types";

interface ApprovalCardProps {
  approval: ApprovalRequiredEvent;
  submitting?: boolean;
  error?: string | null;
  onSubmit: (threadId: string, payload: ApprovalIn) => void;
}

function payloadDecision(payload: Record<string, unknown>): Decision | null {
  const decision = payload.decision;
  if (
    decision === "COVERED" ||
    decision === "NOT_COVERED" ||
    decision === "NEEDS_INFO" ||
    decision === "REFER_SIU"
  ) {
    return decision;
  }
  return null;
}

function payloadAmount(payload: Record<string, unknown>): number {
  const amount = payload.payout_amount;
  return typeof amount === "number" && Number.isSafeInteger(amount) && amount >= 0
    ? amount
    : 0;
}

export function ApprovalCard({
  approval,
  submitting = false,
  error = null,
  onSubmit,
}: ApprovalCardProps) {
  const decision = payloadDecision(approval.payload);
  const originalPayout = payloadAmount(approval.payload);
  const [reviewer, setReviewer] = useState("");
  const [note, setNote] = useState("");
  const [editedPayout, setEditedPayout] = useState(String(originalPayout));
  const payoutValue = Number(editedPayout);
  const validPayout =
    editedPayout.trim() !== "" &&
    Number.isSafeInteger(payoutValue) &&
    payoutValue >= 0;
  const canReview = reviewer.trim().length > 0;
  const canEditPayout =
    canReview &&
    note.trim().length > 0 &&
    validPayout &&
    payoutValue !== originalPayout;
  const canReject = canReview && note.trim().length > 0;

  useEffect(() => {
    setReviewer("");
    setNote("");
    setEditedPayout(String(originalPayout));
  }, [approval.thread_id, originalPayout]);

  if (decision !== "COVERED" && decision !== "NOT_COVERED") {
    return null;
  }

  const submit = (payload: ApprovalIn) => {
    onSubmit(approval.thread_id, payload);
  };

  return (
    <section
      className="approval-card"
      aria-labelledby="approval-card-heading"
      aria-live="polite"
    >
      <header className="approval-card__header">
        <div>
          <p className="eyebrow">Human review required</p>
          <h3 id="approval-card-heading">
            {decision === "COVERED" ? "Approve claim decision" : "Review denial"}
          </h3>
        </div>
        <span className="approval-card__decision">
          {decision.replaceAll("_", " ")}
        </span>
      </header>

      <p className="approval-card__summary">
        Proposed payout: <strong>₹{originalPayout.toLocaleString("en-IN")}</strong>
      </p>

      <label className="form-field">
        <span>Reviewer name</span>
        <input
          autoComplete="name"
          disabled={submitting}
          onChange={(event) => setReviewer(event.target.value)}
          placeholder="Enter your name"
          value={reviewer}
        />
      </label>

      {decision === "COVERED" && (
        <label className="form-field">
          <span>Edit payout amount (INR)</span>
          <input
            disabled={submitting}
            inputMode="numeric"
            min="0"
            onChange={(event) => setEditedPayout(event.target.value)}
            type="number"
            value={editedPayout}
          />
        </label>
      )}

      <label className="form-field">
        <span>
          Reviewer note
          {decision === "NOT_COVERED" && " / rejection reason"}
        </span>
        <textarea
          disabled={submitting}
          onChange={(event) => setNote(event.target.value)}
          placeholder={
            decision === "NOT_COVERED"
              ? "Explain why this decision is being rejected or confirmed."
              : "Required when editing the payout amount."
          }
          rows={3}
          value={note}
        />
      </label>

      {error && (
        <p className="approval-card__error" role="alert">
          {error}
        </p>
      )}

      <div className="approval-card__actions">
        <button
          className="button button-primary"
          disabled={!canReview || submitting}
          onClick={() =>
            submit({
              approve: true,
              reviewer: reviewer.trim(),
              note: note.trim(),
            })
          }
          type="button"
        >
          Approve
        </button>
        {decision === "COVERED" && (
          <button
            className="button button-secondary"
            disabled={!canEditPayout || submitting}
            onClick={() =>
              submit({
                approve: true,
                reviewer: reviewer.trim(),
                note: note.trim(),
                payout_override: payoutValue,
              })
            }
            type="button"
          >
            Approve edited payout
          </button>
        )}
        <button
          className="button button-reject"
          disabled={!canReject || submitting}
          onClick={() =>
            submit({
              approve: false,
              reviewer: reviewer.trim(),
              note: note.trim(),
            })
          }
          type="button"
        >
          Reject
        </button>
      </div>
      {submitting && (
        <p className="approval-card__sending" role="status">
          Sending your review…
        </p>
      )}
    </section>
  );
}
