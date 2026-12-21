import json
import os
from pathlib import Path
from typing import Any


def _read_claims(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array.")

    claims: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, claim in enumerate(data, start=1):
        if not isinstance(claim, dict):
            raise ValueError(f"{path}: item {index} must be a JSON object.")
        claim_id = claim.get("claim_id")
        if not isinstance(claim_id, str) or not claim_id:
            raise ValueError(f"{path}: item {index} has no valid claim_id.")
        if claim_id in seen_ids:
            raise ValueError(f"{path}: duplicate claim_id {claim_id!r}.")
        seen_ids.add(claim_id)
        claims.append(claim)
    return claims


def _read_ground_truth(path: Path) -> dict[str, dict[str, Any]]:
    truths: dict[str, dict[str, Any]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            truth = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON.") from error
        if not isinstance(truth, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object.")
        claim_id = truth.get("claim_id")
        if not isinstance(claim_id, str) or not claim_id:
            raise ValueError(f"{path}:{line_number}: no valid claim_id.")
        if claim_id in truths:
            raise ValueError(f"{path}:{line_number}: duplicate claim_id {claim_id!r}.")
        truths[claim_id] = truth
    return truths


def build_golden(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    root = Path(
        data_dir if data_dir is not None else os.environ.get("DATA_DIR", "./data")
    ).expanduser()
    claims = _read_claims(root / "claims.json")
    truths = _read_ground_truth(root / "ground_truth.jsonl")
    claim_ids = {claim["claim_id"] for claim in claims}

    missing_truth = claim_ids - truths.keys()
    unknown_truth = truths.keys() - claim_ids
    if missing_truth or unknown_truth:
        details = []
        if missing_truth:
            details.append(f"missing ground truth for {len(missing_truth)} claim(s)")
        if unknown_truth:
            details.append(f"ground truth references {len(unknown_truth)} unknown claim(s)")
        raise ValueError("Data files do not match: " + "; ".join(details) + ".")

    return [
        {"claim": claim, "ground_truth": truths[claim["claim_id"]]}
        for claim in claims
    ]


def main() -> None:
    examples = build_golden()
    print(f"Loaded {len(examples)} matched evaluation examples.")


if __name__ == "__main__":
    main()
