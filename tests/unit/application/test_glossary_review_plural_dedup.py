"""Unit tests for safe singular/plural deduplication in `glossary_review.py` (WS-4.2)."""

from __future__ import annotations

from linguary.application.glossary_review import build_glossary_review, glossary_snapshot
from linguary.domain import (
    ChapterAnalysis,
    ConceptType,
    CoverageStatus,
    GlossaryCandidate,
    TermConcept,
    TermStatus,
    TermVariant,
    TreatmentPlan,
)


def _candidate(
    cid: str,
    analysis_id: str,
    source_text: str,
    translation: str,
    *,
    concept_type: ConceptType = ConceptType.FICTIONAL_CONCEPT,
    confidence: float = 0.95,
) -> GlossaryCandidate:
    return GlossaryCandidate(
        id=cid,
        analysis_id=analysis_id,
        source_text=source_text,
        type=concept_type,
        suggested_translation=translation,
        confidence=confidence,
        model_flagged_review=False,
        requires_review=True,
    )


def _analysis(aid: str, section_id: str, *candidates: GlossaryCandidate) -> ChapterAnalysis:
    return ChapterAnalysis(
        id=aid,
        section_id=section_id,
        coverage_status=CoverageStatus.COMPLETE,
        treatment_plan=TreatmentPlan(section_id=section_id),
        translation_instructions="",
        chapter_summary="Summary.",
        glossary_candidates=candidates,
    )


def _decision(
    concept_id: str,
    source_text: str,
    translation: str,
    *,
    concept_type: ConceptType = ConceptType.FICTIONAL_CONCEPT,
    status: TermStatus = TermStatus.APPROVED,
    note: str = "",
) -> TermConcept:
    return TermConcept(
        id=concept_id,
        book_id="book-1",
        type=concept_type,
        canonical_source_text=source_text,
        status=status,
        variants=(
            TermVariant(concept_id=concept_id, language="ru", text=translation, status=status),
        ),
        note=note,
    )


def test_merges_chocolate_frog_and_frogs_without_false_translation_conflict() -> None:
    a1 = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Chocolate Frog", "шоколадная лягушка"),
    )
    a2 = _analysis(
        "a2",
        "sec-2",
        _candidate("c2", "a2", "Chocolate Frogs", "Шоколадные лягушки"),
    )

    review = build_glossary_review(
        book_id="book-1",
        analyses=(a1, a2),
        confidence_threshold=0.8,
    )
    assert len(review.items) == 1
    item = review.items[0]
    assert item.source_text == "Chocolate Frog"
    assert item.suggested_translation == "шоколадная лягушка"
    assert "Chocolate Frogs" in item.other_spellings
    assert item.has_translation_conflict is False

    snapshot = glossary_snapshot(review, language="ru")
    assert len(snapshot.entries) == 1
    assert snapshot.entries[0].source_text == "Chocolate Frog"
    assert "Chocolate Frogs" in snapshot.entries[0].aliases

    # Real translation disagreement inside the singular subgroup STILL raises conflict.
    a_conflict_singular = _analysis(
        "a3",
        "sec-3",
        _candidate("c3", "a3", "Chocolate Frog", "шоколадная жаба"),
    )
    review_conflict = build_glossary_review(
        book_id="book-1",
        analyses=(a1, a2, a_conflict_singular),
        confidence_threshold=0.8,
    )
    assert len(review_conflict.items) == 1
    assert review_conflict.items[0].has_translation_conflict is True

    # Real translation disagreement inside the plural subgroup ALSO raises conflict.
    a_conflict_plural = _analysis(
        "a4",
        "sec-4",
        _candidate("c4", "a4", "Chocolate Frogs", "Шоколадные жабы"),
    )
    review_plural_conflict = build_glossary_review(
        book_id="book-1",
        analyses=(a1, a2, a_conflict_plural),
        confidence_threshold=0.8,
    )
    assert len(review_plural_conflict.items) == 1
    assert review_plural_conflict.items[0].has_translation_conflict is True


def test_preserves_pluralia_tantum_and_legacy_plural_only_decision() -> None:
    # 1. Non-equivalent pluralia tantum must NOT merge.
    a_pluralia = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Glass", "стекло", concept_type=ConceptType.TERM),
        _candidate("c2", "a1", "Glasses", "очки", concept_type=ConceptType.TERM),
        _candidate("c3", "a1", "Wood", "дерево", concept_type=ConceptType.TERM),
        _candidate("c4", "a1", "Woods", "лес", concept_type=ConceptType.TERM),
        _candidate("c5", "a1", "Ground", "земля", concept_type=ConceptType.TERM),
        _candidate("c6", "a1", "Grounds", "угодья", concept_type=ConceptType.TERM),
    )
    review_pluralia = build_glossary_review(
        book_id="book-1",
        analyses=(a_pluralia,),
        confidence_threshold=0.8,
    )
    assert {item.source_text for item in review_pluralia.items} == {
        "Glass",
        "Glasses",
        "Wood",
        "Woods",
        "Ground",
        "Grounds",
    }

    # 2. Legacy DB protection: manual TermConcept ONLY on plural_key blocks merge.
    a_frogs = _analysis(
        "a2",
        "sec-2",
        _candidate("c7", "a2", "Chocolate Frog", "шоколадная лягушка"),
        _candidate("c8", "a2", "Chocolate Frogs", "Шоколадные лягушки"),
    )
    plural_only = _decision("tc-plural", "Chocolate Frogs", "Шоколадные лягушки")
    review_legacy = build_glossary_review(
        book_id="book-1",
        analyses=(a_frogs,),
        confidence_threshold=0.8,
        decisions=(plural_only,),
    )
    assert {item.source_text for item in review_legacy.items} == {
        "Chocolate Frog",
        "Chocolate Frogs",
    }

    # 3. Conflicting decisions on singular and plural block merge.
    d_sing = _decision("tc-sing", "Chocolate Frog", "Шоколадная лягушка")
    d_plur_diff = _decision("tc-plur-diff", "Chocolate Frogs", "Волшебные лягушки")
    review_conflicting = build_glossary_review(
        book_id="book-1",
        analyses=(a_frogs,),
        confidence_threshold=0.8,
        decisions=(d_sing, d_plur_diff),
    )
    assert {item.source_text for item in review_conflicting.items} == {
        "Chocolate Frog",
        "Chocolate Frogs",
    }

    # 4. Compatible decision on singular + plural merges and records superseded_concept_ids.
    d_plur_same = _decision("tc-plur-same", "Chocolate Frogs", "Шоколадная лягушка")
    review_superseded = build_glossary_review(
        book_id="book-1",
        analyses=(a_frogs,),
        confidence_threshold=0.8,
        decisions=(d_sing, d_plur_same),
    )
    assert len(review_superseded.items) == 1
    merged = review_superseded.items[0]
    assert merged.source_text == "Chocolate Frog"
    assert merged.decision == d_sing
    assert [c.id for c in merged.superseded_decisions] == ["tc-plur-same"]
    assert merged.superseded_concept_ids == ("tc-plur-same",)
