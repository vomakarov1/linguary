"""Tests for GlossarySnapshotEntry.aliases, mapping round-trip, conservative PERSON merging, and alias matching."""

from __future__ import annotations

from datetime import UTC, datetime

from linguary.adapters.db.mapping import to_run, to_run_row
from linguary.application.context_builder import (
    ContextBuilder,
    _extract_word_stems,
    _matches_chapter_text,
)
from linguary.application.correction import matches_glossary_entry_in_text
from linguary.application.glossary_review import build_glossary_review, glossary_snapshot
from linguary.application.validators.language import translation_quality_warnings
from linguary.domain import (
    BlockTreatment,
    BlockType,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    GlossaryCandidate,
    GlossarySnapshot,
    GlossarySnapshotEntry,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    SourceReference,
    TermConcept,
    TermStatus,
    TermVariant,
    TranslationUnit,
    TreatmentPlan,
)
from linguary.domain.glossary import glossary_key


def _candidate(
    cid: str,
    analysis_id: str,
    source_text: str,
    translation: str,
    *,
    concept_type: ConceptType = ConceptType.PERSON,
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
    status: TermStatus = TermStatus.APPROVED,
    concept_type: ConceptType = ConceptType.PERSON,
    note: str = "",
) -> TermConcept:
    return TermConcept(
        id=concept_id,
        book_id="book-1",
        type=concept_type,
        canonical_source_text=source_text,
        status=status,
        variants=(TermVariant(concept_id=concept_id, language="ru", text=translation, status=status),),
        note=note,
    )


def test_glossary_snapshot_entry_aliases_db_round_trip_and_backward_compat() -> None:
    """Empty aliases keep legacy JSON shape; non-empty aliases survive mapping round-trip."""
    plain = GlossarySnapshotEntry(
        source_text="Hogwarts",
        translation="Хогвартс",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
    )
    aliased = GlossarySnapshotEntry(
        source_text="Severus Snape",
        translation="Северус Снегг",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        aliases=("Professor Snape", "Snape"),
    )
    run = ProcessingRun(
        id="run-1",
        book_id="book-1",
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(entries=(plain, aliased)),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai", model="gpt-test"),
    )

    row = to_run_row(run, datetime(2026, 11, 29, tzinfo=UTC))
    assert "aliases" not in row.glossary_snapshot_json[0]
    assert row.glossary_snapshot_json[1]["aliases"] == ["Professor Snape", "Snape"]

    restored = to_run(row)
    assert restored.glossary_snapshot.entries[0].aliases == ()
    assert restored.glossary_snapshot.entries[1].aliases == ("Professor Snape", "Snape")


def test_person_alias_merge_combines_title_and_full_name_and_preserves_aliases() -> None:
    """Professor Snape + Severus Snape merge cleanly with Professor Snape stored in aliases."""
    a1 = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Professor Snape", "профессор Снегг"),
    )
    a2 = _analysis(
        "a2",
        "sec-2",
        _candidate("c2", "a2", "Severus Snape", "Северус Снегг"),
        _candidate("c3", "a2", "Snape", "Снегг"),
    )

    review = build_glossary_review(
        book_id="book-1",
        analyses=(a1, a2),
        confidence_threshold=0.8,
    )
    assert len(review.items) == 1
    item = review.items[0]
    assert item.source_text == "Severus Snape"
    assert item.suggested_translation == "Северус Снегг"
    assert item.chapter_count == 2
    assert set(item.spellings) == {"Severus Snape", "Professor Snape", "Snape"}
    assert review.item_for("Professor Snape") == item

    snapshot = glossary_snapshot(review, language="ru")
    assert len(snapshot.entries) == 1
    entry = snapshot.entries[0]
    assert entry.source_text == "Severus Snape"
    assert set(entry.aliases) == {"Professor Snape", "Snape"}
    assert "Severus Snape" not in entry.aliases


def test_person_alias_merge_blocked_on_two_first_names_for_same_surname() -> None:
    """Harry Potter + James Potter + Potter must NOT merge because surname has 2 distinct first names."""
    a1 = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Harry Potter", "Гарри Поттер"),
        _candidate("c2", "a1", "James Potter", "Джеймс Поттер"),
        _candidate("c3", "a1", "Potter", "Поттер"),
    )
    review = build_glossary_review(book_id="book-1", analyses=(a1,), confidence_threshold=0.8)
    assert {item.source_text for item in review.items} == {
        "Harry Potter",
        "James Potter",
        "Potter",
    }


def test_person_alias_merge_blocked_on_conflicting_title_genders() -> None:
    """Mr Dursley + Mrs Dursley must NOT merge because male and female titles conflict."""
    a1 = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Mr Dursley", "мистер Дурсль"),
        _candidate("c2", "a1", "Mrs Dursley", "миссис Дурсль"),
    )
    review = build_glossary_review(book_id="book-1", analyses=(a1,), confidence_threshold=0.8)
    assert {item.source_text for item in review.items} == {"Mr Dursley", "Mrs Dursley"}


def test_person_alias_merge_respects_manual_term_concepts() -> None:
    """Single manual TermConcept transfers to merged group; conflicting TermConcepts block merge."""
    a1 = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Professor Snape", "профессор Снегг"),
        _candidate("c2", "a1", "Severus Snape", "Северус Снегг"),
    )

    # Single manual decision on Professor Snape -> transferred to merged item.
    single_decision = _decision("tc-1", "Professor Snape", "Северус Снегг", note="мужской род")
    review_single = build_glossary_review(
        book_id="book-1",
        analyses=(a1,),
        confidence_threshold=0.8,
        decisions=(single_decision,),
    )
    assert len(review_single.items) == 1
    assert review_single.items[0].decision == single_decision
    snap_single = glossary_snapshot(review_single, language="ru")
    assert snap_single.entries[0].source_text == "Professor Snape"
    assert snap_single.entries[0].aliases == ("Severus Snape",)

    # Conflicting manual decisions on Professor Snape vs Severus Snape -> merge blocked!
    d1 = _decision("tc-1", "Professor Snape", "профессор Снегг")
    d2 = _decision("tc-2", "Severus Snape", "Северус Снейп")
    review_conflict = build_glossary_review(
        book_id="book-1",
        analyses=(a1,),
        confidence_threshold=0.8,
        decisions=(d1, d2),
    )
    assert {item.source_text for item in review_conflict.items} == {
        "Professor Snape",
        "Severus Snape",
    }


def test_alias_matching_in_context_builder_correction_and_language_validator() -> None:
    """Merged entry matches chapters mentioning only its alias across context, correction, and validator."""
    entry = GlossarySnapshotEntry(
        source_text="Severus Snape",
        translation="Северус Снегг",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        aliases=("Professor Snape",),
    )
    chapter_text = "Professor Snape swept into the dungeon."
    stems = _extract_word_stems(chapter_text)
    norm = glossary_key(chapter_text)

    assert _matches_chapter_text(
        entry.source_text,
        chapter_text,
        stems,
        normalized_blocks_text=norm,
        aliases=entry.aliases,
    )
    assert matches_glossary_entry_in_text(entry, chapter_text, stems, normalized_text=norm)

    block = DocumentBlock(
        id="b1",
        section_id="sec-1",
        order=0,
        type=BlockType.PARAGRAPH,
        text=chapter_text,
        source_reference=SourceReference("ch1.xhtml", "/html/body/p[1]"),
    )
    section = DocumentSection(
        id="sec-1",
        document_id="book-1",
        order=0,
        title="Chapter 1",
        source_resource_path="ch1.xhtml",
        blocks=(block,),
    )
    from linguary.domain import BookMetadata, TreatmentPlanItem

    document = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Test"),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )

    plan = TreatmentPlan(
        section_id="sec-1",
        items=(TreatmentPlanItem(block_id="b1", treatment=BlockTreatment.TRANSLATE),),
    )
    analysis = ChapterAnalysis(
        id="a1",
        section_id="sec-1",
        coverage_status=CoverageStatus.COMPLETE,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="Snape arrives.",
    )
    unit = TranslationUnit.of_blocks(
        id="u1",
        blocks=(block,),
        plan=plan,
    )
    context = ContextBuilder().for_translation_unit(
        document=document,
        section=section,
        unit=unit,
        analysis=analysis,
        glossary=GlossarySnapshot(entries=(entry,)),
    )
    assert "Severus Snape" in context.request.input_text

    # Validator: alias match accepts surname translation, rejects wrong surname.
    from linguary.application.llm_dto import BlockResultResponse, TranslationResultResponse

    ok_payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                source_block_id="b1",
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Профессор Снегг ворвался в подземелье.",
            ),
        ),
    )
    bad_payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                source_block_id="b1",
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Профессор Снейп ворвался в подземелье.",
            ),
        ),
    )
    ok_warnings = translation_quality_warnings(
        ok_payload,
        unit=unit,
        target_language="ru",
        mandatory_glossary=(entry,),
    )
    assert ok_warnings == ()
    bad_warnings = translation_quality_warnings(
        bad_payload,
        unit=unit,
        target_language="ru",
        mandatory_glossary=(entry,),
    )
    assert len(bad_warnings) == 1
    assert "Снегг" in bad_warnings[0]


def test_person_alias_merge_unique_first_name_and_blocks_ambiguous_first_name() -> None:
    """Single-word first name (`Neville`) merges into unique `Neville Longbottom` without false conflict."""
    a1 = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Neville", "Невилл"),
        _candidate("c2", "a1", "Neville Longbottom", "Невилл Долгопупс"),
        _candidate("c3", "a1", "Tom", "Том"),
        _candidate("c4", "a1", "Tom Riddle", "Том Реддл"),
        _candidate("c5", "a1", "Tom Smith", "Том Смит"),
    )
    review = build_glossary_review(book_id="book-1", analyses=(a1,), confidence_threshold=0.8)
    by_source = {item.source_text: item for item in review.items}
    assert "Neville Longbottom" in by_source
    assert "Neville" not in by_source
    neville = by_source["Neville Longbottom"]
    assert set(neville.spellings) == {"Neville Longbottom", "Neville"}
    assert neville.has_translation_conflict is False
    assert {"Tom", "Tom Riddle", "Tom Smith"} <= set(by_source)

    # Real first-name translation disagreement STILL raises has_translation_conflict.
    a_conflict = _analysis(
        "a2",
        "sec-1",
        _candidate("c6", "a2", "Neville", "Нэвил"),
        _candidate("c7", "a2", "Neville Longbottom", "Невилл Долгопупс"),
    )
    review_conflict = build_glossary_review(
        book_id="book-1", analyses=(a_conflict,), confidence_threshold=0.8
    )
    assert review_conflict.items[0].has_translation_conflict is True


def test_person_alias_merge_title_first_and_gender_disambiguated_title_last() -> None:
    """`Uncle Vernon`/`Mr Dursley` merge into `Vernon Dursley`, and `Aunt Petunia`/`Mrs Dursley` into `Petunia Dursley`."""
    a1 = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Vernon Dursley", "Вернон Дёрсли"),
        _candidate("c2", "a1", "Uncle Vernon", "дядя Вернон"),
        _candidate("c3", "a1", "Mr Dursley", "мистер Дёрсли"),
        _candidate("c4", "a1", "Petunia Dursley", "Петуния Дёрсли"),
        _candidate("c5", "a1", "Aunt Petunia", "тётя Петуния"),
        _candidate("c6", "a1", "Mrs Dursley", "миссис Дёрсли"),
    )
    review = build_glossary_review(book_id="book-1", analyses=(a1,), confidence_threshold=0.8)
    by_source = {item.source_text: item for item in review.items}
    assert set(by_source) == {"Vernon Dursley", "Petunia Dursley"}
    assert by_source["Vernon Dursley"].has_translation_conflict is False
    assert by_source["Petunia Dursley"].has_translation_conflict is False
    assert set(by_source["Vernon Dursley"].spellings) == {
        "Vernon Dursley",
        "Uncle Vernon",
        "Mr Dursley",
    }
    assert set(by_source["Petunia Dursley"].spellings) == {
        "Petunia Dursley",
        "Aunt Petunia",
        "Mrs Dursley",
    }
    snap = glossary_snapshot(review, language="ru")
    snap_by_source = {entry.source_text: entry for entry in snap.entries}
    assert set(snap_by_source["Vernon Dursley"].aliases) == {"Uncle Vernon", "Mr Dursley"}
    assert set(snap_by_source["Petunia Dursley"].aliases) == {"Aunt Petunia", "Mrs Dursley"}

    # With an untitled third family member (`Dudley Dursley`), `Uncle Vernon`/`Aunt Petunia` still merge
    # safely by unique first name, while `Mr Dursley` stays conservatively separate (unknown gender of Dudley).
    a2 = _analysis(
        "a2",
        "sec-1",
        _candidate("d1", "a2", "Vernon Dursley", "Вернон Дёрсли"),
        _candidate("d2", "a2", "Uncle Vernon", "дядя Вернон"),
        _candidate("d3", "a2", "Mr Dursley", "мистер Дёрсли"),
        _candidate("d4", "a2", "Petunia Dursley", "Петуния Дёрсли"),
        _candidate("d5", "a2", "Aunt Petunia", "тётя Петуния"),
        _candidate("d6", "a2", "Dudley Dursley", "Дадли Дёрсли"),
    )
    review_with_dudley = build_glossary_review(
        book_id="book-1", analyses=(a2,), confidence_threshold=0.8
    )
    by_source_dudley = {item.source_text: item for item in review_with_dudley.items}
    assert set(by_source_dudley) == {
        "Vernon Dursley",
        "Petunia Dursley",
        "Dudley Dursley",
        "Mr Dursley",
    }
    assert by_source_dudley["Vernon Dursley"].has_translation_conflict is False
    assert by_source_dudley["Petunia Dursley"].has_translation_conflict is False
    assert set(by_source_dudley["Vernon Dursley"].spellings) == {"Vernon Dursley", "Uncle Vernon"}
    assert set(by_source_dudley["Petunia Dursley"].spellings) == {"Petunia Dursley", "Aunt Petunia"}


def test_person_alias_pass2_rejects_surname_titles_ambiguous_surnames_conflicts_and_legacy_alias_decision() -> None:
    """Pass 2 never merges surname titles (`Mr Lee`, `Mrs George`, `Mr Thomas`), gender/decision conflicts, or legacy alias-only decisions."""
    # 1. Surname titles (`Mr Lee`, `Mrs George`, `Mr Thomas`/`Mrs Thomas`) must stay separate.
    a1 = _analysis(
        "a1",
        "sec-1",
        _candidate("c1", "a1", "Lee Jordan", "Ли Джордан"),
        _candidate("c2", "a1", "Mr Lee", "мистер Ли"),
        _candidate("c3", "a1", "George Weasley", "Джордж Уизли"),
        _candidate("c4", "a1", "Mrs George", "миссис Джордж"),
        _candidate("c5", "a1", "Thomas Hardy", "Томас Харди"),
        _candidate("c6", "a1", "Mr Thomas", "мистер Томас"),
        _candidate("c7", "a1", "Mrs Thomas", "миссис Томас"),
    )
    review1 = build_glossary_review(book_id="book-1", analyses=(a1,), confidence_threshold=0.8)
    assert {item.source_text for item in review1.items} == {
        "Lee Jordan",
        "Mr Lee",
        "George Weasley",
        "Mrs George",
        "Thomas Hardy",
        "Mr Thomas",
        "Mrs Thomas",
    }

    # 2. Conflicting genders in Pass 2 are rejected atomically regardless of input order.
    for order in (
        ("Vernon Dursley", "Uncle Vernon", "Aunt Vernon"),
        ("Vernon Dursley", "Aunt Vernon", "Uncle Vernon"),
    ):
        a_ord = _analysis(
            "a-ord",
            "sec-1",
            *(_candidate(f"k{i}", "a-ord", name, name) for i, name in enumerate(order)),
        )
        rev_ord = build_glossary_review(book_id="book-1", analyses=(a_ord,), confidence_threshold=0.8)
        assert {item.source_text for item in rev_ord.items} == set(order)

    # 3. Legacy DB manual decision ONLY on short first-name alias blocks absorption into undecided First Last.
    a_legacy = _analysis(
        "a-leg",
        "sec-1",
        _candidate("l1", "a-leg", "Vernon Dursley", "Вернон Дёрсли"),
        _candidate("l2", "a-leg", "Uncle Vernon", "дядя Вернон"),
    )
    legacy_decision = _decision("tc-u", "Uncle Vernon", "дядя Вернон")
    rev_legacy = build_glossary_review(
        book_id="book-1",
        analyses=(a_legacy,),
        confidence_threshold=0.8,
        decisions=(legacy_decision,),
    )
    assert {item.source_text for item in rev_legacy.items} == {"Vernon Dursley", "Uncle Vernon"}

    # 4. Legacy DB manual decision ONLY on `Title Last` (`Mr Dursley`) blocks Pass 3 absorption into undecided `Vernon Dursley`.
    a_legacy_p3 = _analysis(
        "a-leg3",
        "sec-1",
        _candidate("p1", "a-leg3", "Vernon Dursley", "Вернон Дёрсли"),
        _candidate("p2", "a-leg3", "Uncle Vernon", "дядя Вернон"),
        _candidate("p3", "a-leg3", "Mr Dursley", "мистер Дёрсли"),
        _candidate("p4", "a-leg3", "Petunia Dursley", "Петуния Дёрсли"),
        _candidate("p5", "a-leg3", "Aunt Petunia", "тётя Петуния"),
    )
    mr_decision = _decision("tc-mr", "Mr Dursley", "мистер Дёрсли")
    rev_legacy_p3 = build_glossary_review(
        book_id="book-1",
        analyses=(a_legacy_p3,),
        confidence_threshold=0.8,
        decisions=(mr_decision,),
    )
    assert {item.source_text for item in rev_legacy_p3.items} == {
        "Vernon Dursley",
        "Mr Dursley",
        "Petunia Dursley",
    }


def test_merged_person_group_still_flags_first_name_conflict_in_observations_and_full_names() -> None:
    """First-name disagreement in `NameTranslationEvidence.observations` or `Title First Last` is not masked after alias merge."""
    from linguary.domain.name_translation import (
        NameTranslationEvidence,
        NameTranslationObservation,
        NameTranslationPolicy,
        NameTranslationStrategy,
    )

    policy = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    ev_neville_full = NameTranslationEvidence(
        version=1,
        conditions_id="cond-1",
        policy_version=1,
        strategy=NameTranslationStrategy.SOUND,
        observations=(
            NameTranslationObservation(
                suggested_translation="Невилл Долгопупс",
                confidence=0.95,
                model_flagged_review=False,
                assessment=None,
            ),
            NameTranslationObservation(
                suggested_translation="Нэвил Долгопупс",
                confidence=0.95,
                model_flagged_review=False,
                assessment=None,
            ),
        ),
    )
    ev_neville_short = NameTranslationEvidence(
        version=1,
        conditions_id="cond-1",
        policy_version=1,
        strategy=NameTranslationStrategy.SOUND,
        observations=(
            NameTranslationObservation(
                suggested_translation="Невилл",
                confidence=0.95,
                model_flagged_review=False,
                assessment=None,
            ),
        ),
    )
    c_full = GlossaryCandidate(
        id="nf-1",
        analysis_id="a1",
        source_text="Neville Longbottom",
        type=ConceptType.PERSON,
        suggested_translation="Невилл Долгопупс",
        confidence=0.95,
        model_flagged_review=False,
        requires_review=False,
        name_translation_evidence=ev_neville_full,
    )
    c_short = GlossaryCandidate(
        id="nf-2",
        analysis_id="a1",
        source_text="Neville",
        type=ConceptType.PERSON,
        suggested_translation="Невилл",
        confidence=0.95,
        model_flagged_review=False,
        requires_review=False,
        name_translation_evidence=ev_neville_short,
    )
    review = build_glossary_review(
        book_id="book-1",
        analyses=(_analysis("a1", "sec-1", c_full, c_short),),
        confidence_threshold=0.8,
        name_translation_policy=policy,
        conditions_id="cond-1",
    )
    assert len(review.items) == 1
    item = review.items[0]
    assert item.has_translation_conflict is True
    assert item.exempt_type_review is False
    assert item.is_auto_mandatory is False

    # Also verify a `Title First Last` variant (`Professor Severus Snape`) with conflicting first name flags conflict.
    a_title_full = _analysis(
        "a2",
        "sec-1",
        _candidate("s1", "a2", "Severus Snape", "Северус Снегг"),
        _candidate("s2", "a2", "Professor Severus Snape", "профессор Северий Снегг"),
    )
    rev_title_full = build_glossary_review(
        book_id="book-1", analyses=(a_title_full,), confidence_threshold=0.8
    )
    assert len(rev_title_full.items) == 1
    assert rev_title_full.items[0].has_translation_conflict is True


def test_language_validator_expects_first_name_for_first_name_person_aliases() -> None:
    """First-name aliases (`Neville`, `Uncle Vernon`) match first-name Russian translation, not surname."""
    from linguary.application.llm_dto import BlockResultResponse, TranslationResultResponse
    from linguary.domain import TreatmentPlanItem

    neville_entry = GlossarySnapshotEntry(
        source_text="Neville Longbottom",
        translation="Невилл Долгопупс",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        aliases=("Neville",),
    )
    vernon_entry = GlossarySnapshotEntry(
        source_text="Vernon Dursley",
        translation="Вернон Дёрсли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        aliases=("Uncle Vernon", "Mr Dursley"),
    )
    b1 = DocumentBlock(
        id="b1",
        section_id="sec-1",
        order=0,
        type=BlockType.PARAGRAPH,
        text="Neville dropped his toad while Uncle Vernon shouted at Mr Dursley.",
        source_reference=SourceReference("ch1.xhtml", "/html/body/p[1]"),
    )
    plan = TreatmentPlan(
        section_id="sec-1",
        items=(TreatmentPlanItem(block_id="b1", treatment=BlockTreatment.TRANSLATE),),
    )
    unit = TranslationUnit.of_blocks(id="u1", blocks=(b1,), plan=plan)

    ok_payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                source_block_id="b1",
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Невилл уронил свою жабу, пока дядя Вернон кричал на мистера Дёрсли.",
            ),
        )
    )
    assert (
        translation_quality_warnings(
            ok_payload,
            unit=unit,
            target_language="ru",
            mandatory_glossary=(neville_entry, vernon_entry),
        )
        == ()
    )

    bad_payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                source_block_id="b1",
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Нэвил уронил свою жабу, пока дядя Вернон кричал на мистера Дёрсли.",
            ),
        )
    )
    bad_warnings = translation_quality_warnings(
        bad_payload,
        unit=unit,
        target_language="ru",
        mandatory_glossary=(neville_entry, vernon_entry),
    )
    assert len(bad_warnings) == 1
    assert "'Neville'" in bad_warnings[0]
