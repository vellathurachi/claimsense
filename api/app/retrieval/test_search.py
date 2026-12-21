from pathlib import Path

import pytest

from api.app.contracts import ClauseHit, search_clauses as contract_search_clauses
from api.app.retrieval.search import get_clause_by_id, load_clauses


@pytest.fixture(autouse=True)
def policy_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    wordings_dir = tmp_path / "policy_wordings"
    wordings_dir.mkdir()
    files = {
        "GENERAL.md": (
            "# General conditions\n\n"
            "## GEN-1.1 Policy period\n"
            "Cover applies during the policy period.\n\n"
            "## GEN-2.1 Required documents\n"
            "Required documents for damage claims must be received.\n"
        ),
        "MOTOR.md": (
            "# Motor policy\n\n"
            "## MOTOR-2.1 Accidental damage\n"
            "We pay for accidental flood damage to the insured vehicle.\n"
        ),
        "HOME.md": (
            "# Home policy\n\n"
            "## HOME-2.1 Escape of water\n"
            "We pay for sudden water damage to contents.\n"
        ),
        "TRAVEL.md": (
            "# Travel policy\n\n"
            "## TRAVEL-2.2 Baggage delay\n"
            "A fixed benefit applies after a covered baggage delay.\n"
        ),
    }
    for filename, content in files.items():
        (wordings_dir / filename).write_text(content, encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


def test_load_clauses_extracts_ids_titles_text_and_products() -> None:
    clauses = load_clauses()

    assert [(clause.clause_id, clause.product) for clause in clauses] == [
        ("GEN-1.1", "GENERAL"),
        ("GEN-2.1", "GENERAL"),
        ("HOME-2.1", "HOME"),
        ("MOTOR-2.1", "MOTOR"),
        ("TRAVEL-2.2", "TRAVEL"),
    ]
    first_clause = clauses[0]
    assert first_clause.title == "Policy period"
    assert first_clause.text == "Cover applies during the policy period."


def test_search_returns_clause_hits_filtered_by_product() -> None:
    hits = contract_search_clauses("flood damage", product="motor", k=1)

    assert len(hits) == 1
    assert isinstance(hits[0], ClauseHit)
    assert hits[0].clause_id == "MOTOR-2.1"
    assert hits[0].title == "Accidental damage"
    assert hits[0].score > 0


def test_product_search_includes_general_clauses_and_sorts_by_score() -> None:
    hits = contract_search_clauses("damage flood", product="MOTOR", k=5)

    assert {hit.clause_id for hit in hits} == {"GEN-2.1", "MOTOR-2.1"}
    assert {hit.clause_id.split("-")[0] for hit in hits} == {"GEN", "MOTOR"}
    assert [hit.score for hit in hits] == sorted(
        (hit.score for hit in hits), reverse=True
    )


def test_get_clause_by_id_returns_exact_clause_text() -> None:
    hit = get_clause_by_id(" motor-2.1 ")

    assert isinstance(hit, ClauseHit)
    assert hit.clause_id == "MOTOR-2.1"
    assert hit.text == "We pay for accidental flood damage to the insured vehicle."
    assert hit.score == 1.0
    assert get_clause_by_id("UNKNOWN-1.1") is None


def test_load_clauses_requires_wordings_directory(tmp_path: Path) -> None:
    empty_data_dir = tmp_path / "empty"
    empty_data_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Policy wordings directory"):
        load_clauses(empty_data_dir)
