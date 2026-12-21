import re
from pathlib import Path

import pytest

from api.app.contracts import ClauseHit
from api.app.retrieval.search import load_clauses, search_clauses

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DATA_DIR = _REPO_ROOT / "data"
_WORDINGS_DIR = _DATA_DIR / "policy_wordings"
_CLAUSE_ID_RE = re.compile(r"^(?:GEN|MOTOR|HOME|TRAVEL)-\d+\.\d+$")


@pytest.fixture(autouse=True)
def use_repository_policy_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(_DATA_DIR))


def test_all_policy_markdown_files_parse_into_valid_clauses() -> None:
    wording_files = sorted(_WORDINGS_DIR.glob("*.md"))
    assert wording_files

    expected_clause_count = sum(
        1
        for path in wording_files
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("## ")
    )
    clauses = load_clauses()

    assert len(clauses) == expected_clause_count
    assert 30 <= len(clauses) <= 45
    assert all(_CLAUSE_ID_RE.fullmatch(clause.clause_id) for clause in clauses)
    assert {clause.product for clause in clauses} == {
        "GENERAL",
        "MOTOR",
        "HOME",
        "TRAVEL",
    }


def test_search_returns_relevant_hits_and_filters_products_with_general() -> None:
    hits = search_clauses("collision vehicle policy", product="MOTOR", k=10)

    assert hits
    assert all(isinstance(hit, ClauseHit) for hit in hits)
    assert "MOTOR-2.1" in [hit.clause_id for hit in hits]
    assert any(hit.clause_id.startswith("GEN-") for hit in hits)
    assert all(
        hit.clause_id.startswith(("GEN-", "MOTOR-"))
        for hit in hits
    )
    assert [hit.score for hit in hits] == sorted(
        (hit.score for hit in hits), reverse=True
    )


@pytest.mark.parametrize(
    ("product", "query", "expected_clause_id"),
    [
        ("MOTOR", "collision damage vehicle repair", "MOTOR-2.1"),
        ("MOTOR", "unlicensed driver valid driving licence", "MOTOR-4.2"),
        ("HOME", "jewellery watches sub-limit", "HOME-5.2"),
        ("TRAVEL", "baggage delay delayed checked bag", "TRAVEL-2.2"),
    ],
)
def test_primary_clauses_rank_in_top_five(
    product: str, query: str, expected_clause_id: str
) -> None:
    results = search_clauses(query, product=product, k=5)

    assert expected_clause_id in [hit.clause_id for hit in results]
