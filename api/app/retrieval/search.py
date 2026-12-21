import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from api.app.contracts import ClauseHit

ClauseProduct = Literal["GENERAL", "MOTOR", "HOME", "TRAVEL"]

_PRODUCT_BY_FILE: dict[str, ClauseProduct] = {
    "GENERAL": "GENERAL",
    "MOTOR": "MOTOR",
    "HOME": "HOME",
    "TRAVEL": "TRAVEL",
}
_CLAUSE_PREFIX: dict[ClauseProduct, str] = {
    "GENERAL": "GEN",
    "MOTOR": "MOTOR",
    "HOME": "HOME",
    "TRAVEL": "TRAVEL",
}
_CLAUSE_HEADING_RE = re.compile(
    r"^##\s+(?P<clause_id>[A-Z]+-\d+(?:\.\d+)+)\s+(?P<title>.+?)\s*$"
)
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class PolicyClause:
    clause_id: str
    title: str
    text: str
    product: ClauseProduct


def load_clauses(data_dir: str | Path | None = None) -> list[PolicyClause]:
    root = Path(data_dir) if data_dir is not None else Path(
        os.environ.get("DATA_DIR", "./data")
    )
    wordings_dir = root / "policy_wordings"
    if not wordings_dir.is_dir():
        raise FileNotFoundError(f"Policy wordings directory not found: {wordings_dir}")

    clauses: list[PolicyClause] = []
    seen_clause_ids: set[str] = set()
    for path in sorted(wordings_dir.glob("*.md")):
        product = _PRODUCT_BY_FILE.get(path.stem.upper())
        if product is None:
            raise ValueError(f"Unsupported policy wording file: {path.name}")
        file_clauses = _parse_file(path, product)
        for clause in file_clauses:
            if clause.clause_id in seen_clause_ids:
                raise ValueError(f"Duplicate policy clause ID: {clause.clause_id}")
            seen_clause_ids.add(clause.clause_id)
        clauses.extend(file_clauses)
    return clauses


def _parse_file(path: Path, product: ClauseProduct) -> list[PolicyClause]:
    content = path.read_text(encoding="utf-8")
    clauses: list[PolicyClause] = []
    current_id: str | None = None
    current_title: str | None = None
    body_lines: list[str] = []

    def finish_clause() -> None:
        if current_id is None or current_title is None:
            return
        text = "\n".join(body_lines).strip()
        if not text:
            raise ValueError(f"Policy clause {current_id} has no text.")
        clauses.append(
            PolicyClause(
                clause_id=current_id,
                title=current_title,
                text=text,
                product=product,
            )
        )

    for line_number, line in enumerate(content.splitlines(), start=1):
        if line.startswith("##"):
            finish_clause()
            match = _CLAUSE_HEADING_RE.match(line)
            if match is None:
                raise ValueError(
                    f"Malformed clause heading in {path.name} at line {line_number}."
                )
            current_id = match.group("clause_id")
            current_title = match.group("title").strip()
            if not current_title:
                raise ValueError(
                    f"Policy clause {current_id} has no title in {path.name}."
                )
            if not current_id.startswith(f"{_CLAUSE_PREFIX[product]}-"):
                raise ValueError(
                    f"Clause {current_id} does not match product {product} in {path.name}."
                )
            body_lines = []
        elif current_id is not None:
            body_lines.append(line)

    finish_clause()
    return clauses


def search_clauses(
    query: str, product: str | None = None, k: int = 5
) -> list[ClauseHit]:
    if k < 0:
        raise ValueError("k must be non-negative.")
    if k == 0:
        return []

    requested_product = product.upper() if product is not None else None
    if requested_product == "GEN":
        requested_product = "GENERAL"
    if requested_product is not None and requested_product not in _PRODUCT_BY_FILE:
        raise ValueError(f"Unsupported policy product: {product}")

    query_terms = set(_WORD_RE.findall(query.lower()))
    if not query_terms:
        return []

    ranked: list[tuple[float, PolicyClause]] = []
    for clause in load_clauses():
        if (
            requested_product is not None
            and clause.product not in {"GENERAL", requested_product}
        ):
            continue
        clause_terms = set(
            _WORD_RE.findall(
                f"{clause.clause_id} {clause.title} {clause.text}".lower()
            )
        )
        matched_terms = query_terms & clause_terms
        if matched_terms:
            ranked.append((len(matched_terms) / len(query_terms), clause))

    ranked.sort(key=lambda item: (-item[0], item[1].clause_id))
    return [
        ClauseHit(
            clause_id=clause.clause_id,
            title=clause.title,
            text=clause.text,
            score=score,
        )
        for score, clause in ranked[:k]
    ]


def get_clause_by_id(clause_id: str) -> ClauseHit | None:
    requested_id = clause_id.strip().upper()
    if not requested_id:
        return None

    for clause in load_clauses():
        if clause.clause_id == requested_id:
            return ClauseHit(
                clause_id=clause.clause_id,
                title=clause.title,
                text=clause.text,
                score=1.0,
            )
    return None
