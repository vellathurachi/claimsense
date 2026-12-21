import calendar
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Literal

FraudIndicator = Literal["a", "b", "c"]

_REQUIRED_DOCUMENTS: dict[tuple[str, str], tuple[str, ...]] = {
    ("MOTOR", "collision"): (
        "repair_estimate",
        "driving_licence",
        "registration_certificate",
    ),
    ("MOTOR", "flood"): (
        "repair_estimate",
        "registration_certificate",
        "photos",
    ),
    ("MOTOR", "theft"): ("fir", "registration_certificate", "original_keys"),
    ("HOME", "burst_pipe"): ("photos", "invoice_or_estimate"),
    ("HOME", "fire"): (
        "photos",
        "invoice_or_estimate",
        "fire_brigade_report",
    ),
    ("HOME", "burglary"): ("fir", "invoice_or_estimate"),
    ("TRAVEL", "trip_cancellation"): (
        "medical_certificate",
        "booking_invoice",
    ),
    ("TRAVEL", "baggage_delay"): ("airline_pir",),
    ("TRAVEL", "medical_abroad"): ("hospital_bill", "discharge_summary"),
}


def _parse_date(record: dict, field: str) -> date:
    value = record.get(field)
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO-8601 date string.")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{field} must be an ISO-8601 date string.") from error


def _one_year_before(value: date) -> date:
    year = value.year - 1
    last_day = calendar.monthrange(year, value.month)[1]
    return value.replace(year=year, day=min(value.day, last_day))


def check_fraud(
    claim: dict, policy: dict, claim_history: list[dict]
) -> list[FraudIndicator]:
    incident_date = _parse_date(claim, "incident_date")
    inception_date = _parse_date(policy, "inception_date")
    reported_date = _parse_date(claim, "reported_date")

    indicators: list[FraudIndicator] = []
    days_since_inception = (incident_date - inception_date).days
    if 0 <= days_since_inception <= 15:
        indicators.append("a")

    customer_id = claim.get("customer_id")
    window_start = _one_year_before(incident_date)
    prior_claim_count = 0
    for history_record in claim_history:
        history_customer_id = history_record.get("customer_id")
        if (
            customer_id is not None
            and history_customer_id is not None
            and history_customer_id != customer_id
        ):
            continue
        history_date = _parse_date(history_record, "date")
        if window_start <= history_date < incident_date:
            prior_claim_count += 1
    if prior_claim_count >= 3:
        indicators.append("b")

    if (reported_date - incident_date).days > 30:
        indicators.append("c")
    return indicators


def get_required_documents(product: str, claim_type: str) -> list[str]:
    key = (product.strip().upper(), claim_type.strip().lower())
    try:
        return list(_REQUIRED_DOCUMENTS[key])
    except KeyError as error:
        raise ValueError(
            f"Unsupported product and claim type: {product!r}, {claim_type!r}."
        ) from error


def _decimal_amount(value: object, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"{field} must be a non-negative number.")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError(f"{field} must be a non-negative number.") from error
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{field} must be a non-negative finite number.")
    return amount


def _rounded_payout(amount: Decimal) -> int:
    return int(max(amount, Decimal(0)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def calculate_settlement(claim: dict, policy: dict) -> tuple[int, list[str]]:
    product = claim.get("product")
    claim_type = claim.get("claim_type")
    if not isinstance(product, str) or not isinstance(claim_type, str):
        raise ValueError("claim must include product and claim_type strings.")
    product = product.strip().upper()
    claim_type = claim_type.strip().lower()

    if product == "MOTOR":
        idv = _decimal_amount(policy.get("sum_insured"), "policy.sum_insured")
        if claim_type == "theft":
            settlement = idv - Decimal(2500)
            clauses = ["MOTOR-2.3", "MOTOR-5.1"]
        elif claim_type in {"collision", "flood"}:
            estimate = claim.get("estimate")
            vehicle = claim.get("vehicle")
            if not isinstance(estimate, dict) or not isinstance(vehicle, dict):
                raise ValueError(
                    "MOTOR repair claims require estimate and vehicle objects."
                )
            parts = _decimal_amount(estimate.get("parts"), "claim.estimate.parts")
            labour = _decimal_amount(estimate.get("labour"), "claim.estimate.labour")
            age = _decimal_amount(vehicle.get("age_years"), "claim.vehicle.age_years")
            if age < 1:
                depreciation = Decimal("0")
            elif age < 3:
                depreciation = Decimal("0.15")
            elif age < 5:
                depreciation = Decimal("0.30")
            else:
                depreciation = Decimal("0.50")
            repair_value = min(parts * (Decimal(1) - depreciation) + labour, idv)
            settlement = repair_value - Decimal(2500)
            clauses = ["MOTOR-5.2", "MOTOR-5.1"]
        else:
            raise ValueError(f"Unsupported MOTOR claim type: {claim_type!r}.")
    elif product == "HOME":
        items = claim.get("items")
        if not isinstance(items, list):
            raise ValueError("HOME claims require an items list.")
        jewellery_total = Decimal(0)
        other_total = Decimal(0)
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"claim.items[{index}] must be an object.")
            amount = _decimal_amount(item.get("amount"), f"claim.items[{index}].amount")
            category = str(item.get("category", "")).strip().lower()
            name = str(item.get("item", "")).strip().lower()
            if (
                category in {"jewellery", "jewelry", "watch", "watches"}
                or "watch" in name
            ):
                jewellery_total += amount
            else:
                other_total += amount
        covered_items = other_total + min(jewellery_total, Decimal(50000))
        sum_insured = _decimal_amount(policy.get("sum_insured"), "policy.sum_insured")
        settlement = min(covered_items, sum_insured) - Decimal(5000)
        clauses = ["HOME-5.1", "HOME-5.2", "HOME-5.3"]
    elif product == "TRAVEL":
        if claim_type == "baggage_delay":
            trip = claim.get("trip")
            if not isinstance(trip, dict):
                raise ValueError("TRAVEL baggage-delay claims require a trip object.")
            delay_hours = _decimal_amount(
                trip.get("baggage_delay_hours"), "claim.trip.baggage_delay_hours"
            )
            settlement = Decimal(5000) if delay_hours >= 12 else Decimal(0)
            clauses = ["TRAVEL-2.2"]
        elif claim_type in {"trip_cancellation", "medical_abroad"}:
            claimed_amount = _decimal_amount(
                claim.get("claimed_amount"), "claim.claimed_amount"
            )
            sum_insured = _decimal_amount(policy.get("sum_insured"), "policy.sum_insured")
            settlement = min(claimed_amount, sum_insured) - Decimal(2000)
            clauses = ["TRAVEL-5.1", "TRAVEL-5.2"]
        else:
            raise ValueError(f"Unsupported TRAVEL claim type: {claim_type!r}.")
    else:
        raise ValueError(f"Unsupported claim product: {product!r}.")

    return _rounded_payout(settlement), clauses
