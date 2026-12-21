from datetime import date, timedelta

import pytest

from api.app.agent.rules import (
    calculate_settlement,
    check_fraud,
    get_required_documents,
)
from api.app.agent.graph import _route_after_fraud_check, fraud_check


def _claim(
    incident_date: date,
    reported_date: date | None = None,
    customer_id: str = "customer-1",
) -> dict[str, str]:
    return {
        "customer_id": customer_id,
        "incident_date": incident_date.isoformat(),
        "reported_date": (reported_date or incident_date).isoformat(),
    }


def _policy(inception_date: date) -> dict[str, str]:
    return {"inception_date": inception_date.isoformat()}


def test_check_fraud_flags_incidents_within_fifteen_days_of_inception() -> None:
    incident = date(2026, 3, 16)

    assert check_fraud(
        _claim(incident), _policy(incident - timedelta(days=15)), []
    ) == ["a"]
    assert check_fraud(
        _claim(incident), _policy(incident - timedelta(days=16)), []
    ) == []
    assert check_fraud(
        _claim(incident), _policy(incident + timedelta(days=1)), []
    ) == []


def test_check_fraud_counts_only_matching_customer_claims_in_rolling_year() -> None:
    incident = date(2026, 3, 1)
    history = [
        {
            "customer_id": "customer-1",
            "date": (incident - timedelta(days=1)).isoformat(),
        },
        {
            "customer_id": "customer-1",
            "date": (incident - timedelta(days=364)).isoformat(),
        },
        {
            "customer_id": "customer-1",
            "date": (incident - timedelta(days=366)).isoformat(),
        },
        {
            "customer_id": "customer-2",
            "date": (incident - timedelta(days=2)).isoformat(),
        },
        {"customer_id": "customer-1", "date": incident.isoformat()},
    ]

    assert check_fraud(_claim(incident), _policy(incident - timedelta(days=30)), history) == []
    assert check_fraud(
        _claim(incident),
        _policy(incident - timedelta(days=30)),
        history + [{"customer_id": "customer-1", "date": "2025-03-01"}],
    ) == ["b"]


def test_check_fraud_flags_reporting_only_after_thirty_days() -> None:
    incident = date(2026, 4, 1)

    assert check_fraud(
        _claim(incident, incident + timedelta(days=30)),
        _policy(incident - timedelta(days=30)),
        [],
    ) == []
    assert check_fraud(
        _claim(incident, incident + timedelta(days=31)),
        _policy(incident - timedelta(days=30)),
        [],
    ) == ["c"]


def test_check_fraud_returns_indicators_in_a_b_c_order() -> None:
    incident = date(2026, 5, 1)
    history = [
        {"date": (incident - timedelta(days=days)).isoformat()}
        for days in (5, 10, 20)
    ]

    assert check_fraud(
        _claim(incident, incident + timedelta(days=31)),
        _policy(incident - timedelta(days=15)),
        history,
    ) == ["a", "b", "c"]


def test_single_fraud_indicator_does_not_trigger_siu_referral() -> None:
    incident = date(2026, 3, 16)
    state = {
        "claim": _claim(incident),
        "policy": _policy(incident - timedelta(days=15)),
        "claim_history": [],
    }

    updates = fraud_check(state)
    routed_state = {**state, **updates}

    assert updates["fraud_indicators"] == ["a"]
    assert "decision" not in updates
    assert _route_after_fraud_check(routed_state) == "retrieve_clauses"


@pytest.mark.parametrize(
    ("product", "claim_type", "documents"),
    [
        ("MOTOR", "collision", ["repair_estimate", "driving_licence", "registration_certificate"]),
        ("MOTOR", "flood", ["repair_estimate", "registration_certificate", "photos"]),
        ("MOTOR", "theft", ["fir", "registration_certificate", "original_keys"]),
        ("HOME", "burst_pipe", ["photos", "invoice_or_estimate"]),
        ("HOME", "fire", ["photos", "invoice_or_estimate", "fire_brigade_report"]),
        ("HOME", "burglary", ["fir", "invoice_or_estimate"]),
        ("TRAVEL", "trip_cancellation", ["medical_certificate", "booking_invoice"]),
        ("TRAVEL", "baggage_delay", ["airline_pir"]),
        ("TRAVEL", "medical_abroad", ["hospital_bill", "discharge_summary"]),
    ],
)
def test_get_required_documents(
    product: str, claim_type: str, documents: list[str]
) -> None:
    assert get_required_documents(product, claim_type) == documents


def test_get_required_documents_is_case_insensitive_and_returns_a_copy() -> None:
    first = get_required_documents("motor", "Collision")
    first.clear()

    assert get_required_documents("MOTOR", "collision") == [
        "repair_estimate",
        "driving_licence",
        "registration_certificate",
    ]


def test_get_required_documents_rejects_unknown_product_or_claim_type() -> None:
    with pytest.raises(ValueError, match="Unsupported product and claim type"):
        get_required_documents("AUTO", "collision")


@pytest.mark.parametrize(
    ("age_years", "expected_payout"),
    [(0.9, 117500), (1, 102500), (3, 87500), (5, 67500)],
)
def test_motor_repair_settlement_applies_age_depreciation(
    age_years: float, expected_payout: int
) -> None:
    claim = {
        "product": "MOTOR",
        "claim_type": "collision",
        "estimate": {"parts": 100000, "labour": 20000},
        "vehicle": {"age_years": age_years},
    }

    payout, clauses = calculate_settlement(
        claim, {"sum_insured": 200000, "deductible": 0}
    )

    assert payout == expected_payout
    assert clauses == ["MOTOR-5.2", "MOTOR-5.1"]


def test_motor_repair_uses_brief_worked_settlement_example() -> None:
    payout, clauses = calculate_settlement(
        {
            "product": "MOTOR",
            "claim_type": "collision",
            "estimate": {"parts": 60000, "labour": 12000},
            "vehicle": {"age_years": 4.2},
        },
        {"sum_insured": 480000},
    )

    assert payout == 51500
    assert clauses == ["MOTOR-5.2", "MOTOR-5.1"]


def test_motor_repair_caps_at_idv_and_payout_never_goes_below_zero() -> None:
    payout, _ = calculate_settlement(
        {
            "product": "MOTOR",
            "claim_type": "flood",
            "estimate": {"parts": 100000, "labour": 20000},
            "vehicle": {"age_years": 0},
        },
        {"sum_insured": 60000},
    )
    zero_payout, _ = calculate_settlement(
        {"product": "MOTOR", "claim_type": "theft"},
        {"sum_insured": 1000},
    )

    assert payout == 57500
    assert zero_payout == 0


def test_motor_theft_uses_idv_less_deductible() -> None:
    payout, clauses = calculate_settlement(
        {"product": "MOTOR", "claim_type": "theft"},
        {"sum_insured": 350000},
    )

    assert payout == 347500
    assert clauses == ["MOTOR-2.3", "MOTOR-5.1"]


def test_home_settlement_caps_combined_jewellery_then_sum_insured() -> None:
    payout, clauses = calculate_settlement(
        {
            "product": "HOME",
            "claim_type": "burglary",
            "items": [
                {"item": "gold necklace", "category": "jewellery", "amount": 40000},
                {"item": "wrist watch", "category": "jewellery", "amount": 30000},
                {"item": "sofa", "category": "furniture", "amount": 100000},
            ],
        },
        {"sum_insured": 120000},
    )

    assert payout == 115000
    assert clauses == ["HOME-5.1", "HOME-5.2", "HOME-5.3"]


def test_home_jewellery_sub_limit_is_fifty_thousand_rupees() -> None:
    payout, _ = calculate_settlement(
        {
            "product": "HOME",
            "claim_type": "burglary",
            "items": [
                {"item": "gold necklace", "category": "jewellery", "amount": 40000},
                {"item": "wrist watch", "category": "watches", "amount": 30000},
                {"item": "sofa", "category": "furniture", "amount": 10000},
            ],
        },
        {"sum_insured": 200000},
    )

    assert payout == 55000


@pytest.mark.parametrize("claim_type", ["trip_cancellation", "medical_abroad"])
def test_travel_expense_settlement_caps_at_sum_insured(
    claim_type: str,
) -> None:
    payout, clauses = calculate_settlement(
        {
            "product": "TRAVEL",
            "claim_type": claim_type,
            "claimed_amount": 200000,
        },
        {"sum_insured": 100000},
    )

    assert payout == 98000
    assert clauses == ["TRAVEL-5.1", "TRAVEL-5.2"]


@pytest.mark.parametrize(
    ("delay_hours", "expected_payout"),
    [(11, 0), (12, 5000), (24, 5000)],
)
def test_baggage_delay_uses_fixed_benefit_without_deductible(
    delay_hours: int, expected_payout: int
) -> None:
    payout, clauses = calculate_settlement(
        {
            "product": "TRAVEL",
            "claim_type": "baggage_delay",
            "trip": {"baggage_delay_hours": delay_hours},
        },
        {"sum_insured": 100},
    )

    assert payout == expected_payout
    assert clauses == ["TRAVEL-2.2"]


def test_settlement_rounds_half_up_and_rejects_unsupported_claims() -> None:
    payout, _ = calculate_settlement(
        {
            "product": "TRAVEL",
            "claim_type": "medical_abroad",
            "claimed_amount": "3000.5",
        },
        {"sum_insured": 10000},
    )

    assert payout == 1001
    with pytest.raises(ValueError, match="Unsupported TRAVEL claim type"):
        calculate_settlement(
            {"product": "TRAVEL", "claim_type": "unsupported"},
            {"sum_insured": 10000},
        )
