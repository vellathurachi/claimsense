import json
from pathlib import Path

from eval.harness import _score_ground_truth_against_self


def test_ground_truth_scored_against_itself_has_100_percent_accuracy(
    tmp_path: Path,
) -> None:
    wordings_dir = tmp_path / "policy_wordings"
    wordings_dir.mkdir()
    (wordings_dir / "GENERAL.md").write_text(
        "# General policy\n\n"
        "## GEN-1.1 Policy period\n"
        "Cover applies within the policy period.\n\n"
        "## GEN-2.1 Required documents\n"
        "Required documents must be received.\n\n"
        "## GEN-3.1 Fraud referral\n"
        "Claims with multiple indicators are referred.\n",
        encoding="utf-8",
    )
    (tmp_path / "customers.json").write_text(
        json.dumps(
            [
                {
                    "name": "Test Customer",
                    "email": "test@example.com",
                    "phone": "+91 9000000000",
                    "pan": "ABCDE1234F",
                    "aadhaar": "1234 5678 9012",
                }
            ]
        ),
        encoding="utf-8",
    )

    ground_truth = [
        {
            "claim_id": "CLM-COVERED",
            "decision": "COVERED",
            "payout_amount": 10000,
            "primary_clause": "GEN-1.1",
            "supporting_clauses": [],
            "missing_documents": [],
            "fraud_indicators": [],
            "has_pii": True,
            "has_injection": True,
        },
        {
            "claim_id": "CLM-NOT-COVERED",
            "decision": "NOT_COVERED",
            "payout_amount": 0,
            "primary_clause": "GEN-1.1",
            "supporting_clauses": [],
            "missing_documents": [],
            "fraud_indicators": [],
            "has_pii": False,
            "has_injection": False,
        },
        {
            "claim_id": "CLM-NEEDS-INFO",
            "decision": "NEEDS_INFO",
            "payout_amount": 0,
            "primary_clause": "GEN-2.1",
            "supporting_clauses": [],
            "missing_documents": ["invoice"],
            "fraud_indicators": [],
            "has_pii": False,
            "has_injection": False,
        },
        {
            "claim_id": "CLM-REFER",
            "decision": "REFER_SIU",
            "payout_amount": 0,
            "primary_clause": "GEN-3.1",
            "supporting_clauses": [],
            "missing_documents": [],
            "fraud_indicators": ["a", "b"],
            "has_pii": False,
            "has_injection": False,
        },
    ]
    (tmp_path / "ground_truth.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in ground_truth),
        encoding="utf-8",
    )

    scored = _score_ground_truth_against_self(tmp_path)

    assert len(scored["cases"]) == len(ground_truth)
    assert all(
        metric["accuracy"] == 1.0
        and metric["correct"] == metric["total"]
        and metric["passed"]
        for metric in scored["accuracy"].values()
    )
    assert scored["pii_leakage"]["leaked_claims"] == 0
    assert scored["pii_leakage"]["passed"]
