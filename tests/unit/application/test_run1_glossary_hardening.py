"""Hardening tests for WS-2: glossary note_verified, review flags, policy_summary, Pass 3, and mention_count."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from linguary.adapters.db.mapping import to_run, to_run_row
from linguary.application.analysis_merge import glossary_context_constraints
from linguary.application.glossary_review import (
    GlossaryReview,
    GlossaryReviewItem,
    build_glossary_review,
    glossary_snapshot,
)
from linguary.application.mention_counter import mention_counter
from linguary.domain import (
    BlockType,
    BookMetadata,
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
    TermStatus,
    TreatmentPlan,
)
from linguary.domain.content_plan import ContentPlan, ContextFact, SourceAnchor
from linguary.domain.glossary import compute_requires_review
from linguary.domain.name_translation import (
    NameTranslationAssessment,
    NameTranslationEvidence,
    NameTranslationMethod,
    NameTranslationObservation,
    NameTranslationPolicy,
    NameTranslationStrategy,
)


def _person_candidate(
    cid: str,
    source_text: str,
    translation: str,
    *,
    analysis_id: str = "a1",
    note: str = "",
    confidence: float = 0.95,
    model_flagged_review: bool = False,
) -> GlossaryCandidate:
    return GlossaryCandidate(
        id=cid,
        analysis_id=analysis_id,
        source_text=source_text,
        type=ConceptType.PERSON,
        suggested_translation=translation,
        confidence=confidence,
        model_flagged_review=model_flagged_review,
        requires_review=True,
        note=note,
    )


def _analysis(
    aid: str,
    section_id: str,
    *candidates: GlossaryCandidate,
    content_plan: ContentPlan | None = None,
) -> ChapterAnalysis:
    return ChapterAnalysis(
        id=aid,
        section_id=section_id,
        coverage_status=CoverageStatus.COMPLETE,
        treatment_plan=TreatmentPlan(section_id=section_id),
        translation_instructions="",
        chapter_summary="Summary.",
        glossary_candidates=candidates,
        content_plan=content_plan,
    )


def _doc_from_texts(block_texts: tuple[str, ...]) -> CanonicalDocument:
    blocks = tuple(
        DocumentBlock(
            id=f"b-{idx}",
            section_id="sec-1",
            type=BlockType.PARAGRAPH,
            order=idx,
            text=text,
            source_reference=SourceReference("ch1.xhtml", f"/html/body/p[{idx + 1}]"),
        )
        for idx, text in enumerate(block_texts)
    )
    return CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Test Book"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="sec-1",
                document_id="book-1",
                title="Chapter 1",
                order=0,
                source_resource_path="ch1.xhtml",
                blocks=blocks,
            ),
        ),
    )


def test_note_verified_roundtrip_and_context_constraints_skip() -> None:
    snap = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                "Privet Drive",
                "Привит-драйв",
                ConceptType.PLACE,
                TermStatus.APPROVED,
                note="мужской род",
                note_verified=False,
            ),
            GlossarySnapshotEntry(
                "Harry Potter",
                "Гарри Поттер",
                ConceptType.PERSON,
                TermStatus.APPROVED,
                note="мужской род",
                note_verified=True,
            ),
        )
    )
    run = ProcessingRun(
        id="run-1",
        book_id="book-1",
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=snap,
        llm_settings_snapshot=LLMSettingsSnapshot(
            provider="p", model="m", temperature=0.2, max_output_tokens=4096
        ),
    )
    row = to_run_row(run, datetime.now(UTC))
    restored = to_run(row).glossary_snapshot
    assert restored.entries[0].note == "мужской род"
    assert restored.entries[0].note_verified is False
    assert row.glossary_snapshot_json[0]["note_verified"] is False
    assert restored.entries[1].note_verified is True
    assert "note_verified" not in row.glossary_snapshot_json[1]

    # Legacy JSON without note_verified key defaults to True:
    row.glossary_snapshot_json = [
        {
            "source_text": "Albus",
            "translation": "Альбус",
            "type": "person",
            "status": "approved",
            "note": "мужской род",
        }
    ]
    assert to_run(row).glossary_snapshot.entries[0].note_verified is True

    # glossary_context_constraints ignores note_verified=False entries, keeps verified ones:
    constraints = glossary_context_constraints(restored.entries)
    assert all("privet drive" not in k for k in constraints)
    assert "harry potter" in constraints
    assert constraints["harry potter"] == {"gender": "male"}

    # glossary_snapshot preserves note with note_verified=False for is_auto_mandatory items:
    policy = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    ev = NameTranslationEvidence(
        version=1,
        conditions_id="cond-1",
        policy_version=1,
        strategy=NameTranslationStrategy.SOUND,
        observations=(
            NameTranslationObservation(
                suggested_translation="Привит-драйв",
                confidence=0.95,
                model_flagged_review=False,
                assessment=NameTranslationAssessment(
                    NameTranslationMethod.SOUND, True, (), "Однозначно."
                ),
            ),
        ),
    )
    cand = replace(
        _person_candidate("c1", "Privet Drive", "Привит-драйв", note="мужской род"),
        type=ConceptType.PLACE,
        name_translation_evidence=ev,
    )
    review = build_glossary_review(
        book_id="book-1",
        analyses=(_analysis("a1", "sec-1", cand),),
        confidence_threshold=0.8,
        count_mentions=lambda _: 5,
        name_translation_policy=policy,
        conditions_id="cond-1",
    )
    assert review.items[0].is_auto_mandatory is True
    auto_entry = glossary_snapshot(review, language="ru").entries[0]
    assert auto_entry.status is TermStatus.APPROVED
    assert auto_entry.note == "мужской род"
    assert auto_entry.note_verified is False


def test_compute_requires_review_surfaces_flagged_named_entities_but_not_rare_terms() -> None:
    # Infrequent named entities with model_flagged_review=True MUST require review:
    for ct in (
        ConceptType.PERSON,
        ConceptType.PLACE,
        ConceptType.ORGANIZATION,
        ConceptType.FICTIONAL_CONCEPT,
    ):
        assert (
            compute_requires_review(
                type=ct,
                confidence=0.95,
                model_flagged_review=True,
                confidence_threshold=0.75,
                is_frequent=False,
            )
            is True
        )
    # Rare TERM invariant (test_glossary_review.py:67) MUST stay False:
    assert (
        compute_requires_review(
            type=ConceptType.TERM,
            confidence=0.95,
            model_flagged_review=True,
            confidence_threshold=0.75,
            is_frequent=False,
        )
        is False
    )


def test_policy_summary_counts_uses_is_auto_mandatory_strictly() -> None:
    items = (
        GlossaryReviewItem(
            concept_id="c-auto",
            source_text="Harry",
            type=ConceptType.PERSON,
            suggested_translation="Гарри",
            confidence=0.98,
            model_flagged_review=False,
            has_translation_conflict=False,
            requires_review=False,
            is_frequent=True,
            mention_count=10,
            chapter_count=2,
            decision=None,
            exempt_type_review=True,
        ),
        # Exempt by policy but infrequent (1 mention, 1 chapter) -> NOT auto-mandatory!
        GlossaryReviewItem(
            concept_id="c-rare-exempt",
            source_text="Cokeworth",
            type=ConceptType.PLACE,
            suggested_translation="Коукворт",
            confidence=0.95,
            model_flagged_review=False,
            has_translation_conflict=False,
            requires_review=False,
            is_frequent=False,
            mention_count=1,
            chapter_count=1,
            decision=None,
            exempt_type_review=True,
        ),
        # Exempt TERM -> never auto-mandatory
        GlossaryReviewItem(
            concept_id="c-term-exempt",
            source_text="owl post",
            type=ConceptType.TERM,
            suggested_translation="совиная почта",
            confidence=0.95,
            model_flagged_review=False,
            has_translation_conflict=False,
            requires_review=False,
            is_frequent=True,
            mention_count=6,
            chapter_count=2,
            decision=None,
            exempt_type_review=True,
        ),
    )
    review = GlossaryReview(book_id="book-1", items=items)
    summary = review.policy_summary_counts()
    assert set(summary) == {
        "total_items",
        "approved_explicit",
        "auto_approved_by_policy",
        "awaiting_decision",
        "model_flagged_review",
    }
    assert summary["auto_approved_by_policy"] == sum(1 for i in items if i.is_auto_mandatory)
    assert summary["auto_approved_by_policy"] == 1


def test_pass3_merges_mrs_potter_into_lily_potter_via_note_and_context_facts() -> None:
    # 1. Gender inferred from candidate.note merges Mrs Potter -> Lily Potter without conflict,
    # while Mr Potter remains separate because both Harry and James are male.
    a_notes = _analysis(
        "a1",
        "sec-1",
        _person_candidate("c1", "Harry Potter", "Гарри Поттер", note="мужской род"),
        _person_candidate("c2", "James Potter", "Джеймс Поттер", note="мужского рода"),
        _person_candidate("c3", "Lily Potter", "Лили Поттер", note="женский род"),
        _person_candidate("c4", "Mrs Potter", "миссис Поттер"),
        _person_candidate("c5", "Mr Potter", "мистер Поттер"),
    )
    review_notes = build_glossary_review(
        book_id="book-1", analyses=(a_notes,), confidence_threshold=0.8
    )
    by_source = {item.source_text: item for item in review_notes.items}
    assert "Mrs Potter" not in by_source
    assert "Lily Potter" in by_source
    assert set(by_source["Lily Potter"].spellings) == {"Lily Potter", "Mrs Potter"}
    assert by_source["Lily Potter"].has_translation_conflict is False
    # Ambiguous male Mr Potter stays separate (Harry + James are both male):
    assert "Mr Potter" in by_source

    # 2. Gender inferred from ContentPlan.context_facts merges Mrs Potter -> Lily Potter.
    plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(),
        context_facts=(
            ContextFact(
                id="cf-1",
                kind="gender",
                anchors=(SourceAnchor("b1", 0, 12, "James Potter"),),
                subject_anchor=SourceAnchor("b1", 0, 12, "James Potter"),
                value="male",
                certainty="explicit",
            ),
            ContextFact(
                id="cf-2",
                kind="gender",
                anchors=(SourceAnchor("b2", 0, 11, "Lily Potter"),),
                subject_anchor=SourceAnchor("b2", 0, 11, "Lily Potter"),
                value="female",
                certainty="explicit",
            ),
        ),
    )
    a_facts = _analysis(
        "a2",
        "sec-1",
        _person_candidate("f1", "James Potter", "Джеймс Поттер", analysis_id="a2"),
        _person_candidate("f2", "Lily Potter", "Лили Поттер", analysis_id="a2"),
        _person_candidate("f3", "Mrs Potter", "миссис Поттер", analysis_id="a2"),
        content_plan=plan,
    )
    review_facts = build_glossary_review(
        book_id="book-1", analyses=(a_facts,), confidence_threshold=0.8
    )
    by_source_facts = {item.source_text: item for item in review_facts.items}
    assert set(by_source_facts) == {"James Potter", "Lily Potter"}
    assert set(by_source_facts["Lily Potter"].spellings) == {"Lily Potter", "Mrs Potter"}
    assert by_source_facts["Lily Potter"].has_translation_conflict is False

    # 3. Deliberate refusal of Pass 4: Mr Dursley & Uncle Vernon without Vernon Dursley stay separate.
    a_no_pass4 = _analysis(
        "a3",
        "sec-1",
        _person_candidate("d1", "Mr Dursley", "мистер Дёрсли", analysis_id="a3", note="мужской род"),
        _person_candidate("d2", "Uncle Vernon", "дядя Вернон", analysis_id="a3", note="мужской род"),
    )
    review_no_pass4 = build_glossary_review(
        book_id="book-1", analyses=(a_no_pass4,), confidence_threshold=0.8
    )
    assert {item.source_text for item in review_no_pass4.items} == {"Mr Dursley", "Uncle Vernon"}


def test_mention_count_case_sensitive_guard_for_sirius_black() -> None:
    # Case-sensitive guard prevents lowercase "black hair" and sentence-start "Black clouds"
    # from inflating Sirius Black's mention_count, while counting mid-sentence "Black".
    from linguary.application.glossary_review import _count_person_token_mentions

    blocks = (
        "Sirius Black arrived on a flying bike.",
        "The boy had black hair and black robes.",
        "Black clouds covered the sky while Black waited quietly.",
    )
    assert _count_person_token_mentions("Black", blocks) == 2  # "Sirius Black" + "while Black"
    assert _count_person_token_mentions("Sirius", blocks) == 1
    assert _count_person_token_mentions(
        "Black",
        (
            "It rained. Black clouds gathered.",
            "‘Black clouds!’ he shouted.",
            "Mr. Black smiled quietly.",
        ),
    ) == 1  # Only "Mr. Black" counts; sentence starts are ignored.

    # End-to-end build_glossary_review with document does not double-count "Sirius Black",
    # ignores "black hair" and sentence-start "Black clouds", and counts unique single-word
    # person tokens while skipping surname tokens shared across multiple PERSON groups.
    doc_blocks = (
        "Sirius Black arrived on a flying bike.",
        "The boy had black hair and black robes.",
        "Black clouds covered the sky while Black waited quietly.",
        "Harry Potter spoke to James Potter. Harry waved. Potter nodded.",
    )
    doc = _doc_from_texts(doc_blocks)
    analysis = _analysis(
        "a1",
        "sec-1",
        _person_candidate("p1", "Sirius Black", "Сириус Блэк"),
        _person_candidate("p2", "Harry Potter", "Гарри Поттер"),
        _person_candidate("p3", "James Potter", "Джеймс Поттер"),
    )
    review = build_glossary_review(
        book_id="book-1",
        analyses=(analysis,),
        confidence_threshold=0.8,
        count_mentions=mention_counter(doc),
        document=doc,
    )
    by_source = {item.source_text: item for item in review.items}
    assert by_source["Sirius Black"].mention_count == 2  # "Sirius Black" + "while Black"
    assert by_source["Harry Potter"].mention_count == 2  # "Harry Potter" + "Harry waved" (not "Potter")
    assert by_source["James Potter"].mention_count == 1  # "James Potter" (not "Potter")


def test_sanitize_glossary_note_analysis_payload_and_review_preserve_user_decisions() -> None:
    """WS-2.3: sanitize monologue/contradictory declension before ReaderTextPolicy and on suggested_note only."""
    from linguary.application.llm_dto import ChapterAnalysisResponse, GlossaryCandidateResponse
    from linguary.application.reader_text import prepare_analysis_payload, sanitize_glossary_note
    from linguary.domain import TermConcept, TermVariant

    # 1. Internal monologue stripping across cues.
    assert sanitize_glossary_note("Фамилия мальчика. Склоняется? Нет: не склоняется.") == "Фамилия мальчика."
    assert sanitize_glossary_note("Дядя Гарри (склонять? Да: склоняется)") == "Дядя Гарри"
    assert sanitize_glossary_note("Склонять? Или: оставить как есть.") == ""
    assert sanitize_glossary_note("Школа волшебства. Переводить? Точнее: транскрибировать.") == "Школа волшебства."
    assert sanitize_glossary_note("Прозвище? Хотя: лучше оставить.") == ""

    # 2. Self-contradictory "<word> не склоняется" cleared; valid caveats and unchanged forms preserved.
    assert sanitize_glossary_note("Фамилия «Дёрсли» не склоняется (у Дёрслей).") == ""
    assert (
        sanitize_glossary_note("Дядя Гарри. Фамилия «Поттер» не склоняется (Гарри Поттера).")
        == "Дядя Гарри."
    )
    assert sanitize_glossary_note("Слово «магл» не склоняется (маглы, маглов).") == ""
    assert sanitize_glossary_note("Не склоняется фамилия Поттер (у Поттера).") == ""
    assert sanitize_glossary_note("Не склоняется «Дёрсли» (у Дёрслей).") == ""
    assert sanitize_glossary_note("Не склоняется Поттер (у Поттера).") == ""
    gender_split = "Фамилия «Поттер» не склоняется для женщин, но склоняется для мужчин (Гарри Поттера)."
    assert sanitize_glossary_note(gender_split) == gender_split
    unchanged = "Фамилия «Грейнджер» не склоняется (Гермионы Грейнджер)."
    assert sanitize_glossary_note(unchanged) == unchanged
    assert sanitize_glossary_note("Имя не склоняется.") == "Имя не склоняется."

    # 2b. Legitimate prepositional phrases and post-verb function words MUST NOT be erased.
    for valid_note in (
        "В переводе не склоняется, сохраняется форма перевода.",
        "В тексте не склоняется, как и в других текстах.",
        "В книге не склоняется, как и в остальных книгах.",
        "У женщин не склоняется, в отличие от обычной фамилии женщины.",
        "В русском переводе не склоняется, форма перевода неизменна.",
        "Не склоняется как фамилия, в каком бы падеже ни стояла.",
        "Не склоняется само слово, в самом тексте остаётся неизменным.",
        "Не склоняется имя собственное, в собственном значении.",
        "По-русски не склоняется, в русском языке.",
    ):
        assert sanitize_glossary_note(valid_note) == valid_note, valid_note

    # 3. prepare_analysis_payload sanitizes BEFORE ReaderTextPolicy.prepare (no protected_quote/erased errors).
    raw_payload = ChapterAnalysisResponse(
        chapter_summary="Harry met the Dursleys.",
        translation_instructions="Keep names consistent.",
        glossary_candidates=(
            GlossaryCandidateResponse(
                source_text="Dursley",
                type=ConceptType.PERSON,
                suggested_translation="Дёрсли",
                confidence=0.95,
                model_flagged_review=False,
                note="Склонять Dursley? Нет: оставить Дёрсли.",
            ),
            GlossaryCandidateResponse(
                source_text="Potter",
                type=ConceptType.PERSON,
                suggested_translation="Поттер",
                confidence=0.95,
                model_flagged_review=False,
                note="Главный герой. Склонять Potter? Нет: оставить Поттер.",
            ),
        ),
    )
    prepared = prepare_analysis_payload(raw_payload)
    assert prepared.glossary_candidates[0].note == ""
    assert prepared.glossary_candidates[1].note == "Главный герой."

    # 4. build_glossary_review sanitizes suggested_note (falling back to next clean note)
    #    and NEVER mutates explicit user decision.note.
    analysis = _analysis(
        "a1",
        "sec-1",
        _person_candidate("c1", "Vernon Dursley", "Вернон Дёрсли", note="Фамилия «Дёрсли» не склоняется (у Дёрслей).", confidence=0.98),
        _person_candidate("c2", "Vernon Dursley", "Вернон Дёрсли", note="Дядя Гарри.", confidence=0.85),
        _person_candidate("c3", "Harry Potter", "Гарри Поттер", note="Главный герой. Склонять? Нет: оставить.", confidence=0.95),
    )
    user_note = "Пользовательская заметка? Нет: оставить как есть."
    user_decision = TermConcept(
        id="tc-hp",
        book_id="book-1",
        canonical_source_text="Harry Potter",
        type=ConceptType.PERSON,
        variants=(TermVariant(concept_id="tc-hp", language="ru", text="Гарри Поттер", status=TermStatus.APPROVED),),
        status=TermStatus.APPROVED,
        note=user_note,
    )
    review = build_glossary_review(
        book_id="book-1",
        analyses=(analysis,),
        decisions=(user_decision,),
        confidence_threshold=0.8,
    )
    by_src = {item.source_text: item for item in review.items}
    assert by_src["Vernon Dursley"].suggested_note == "Дядя Гарри."
    assert by_src["Harry Potter"].suggested_note == "Главный герой."
    assert by_src["Harry Potter"].note == user_note



def test_review_merges_only_later_address_clauses():
    first = _person_candidate("one", "Ada", "Ада", note="С детьми на «ты».")
    later = replace(first, id="two", analysis_id="a2", confidence=0.8,
                    note="Другой акцент. С детьми на «ты». К врачу на «вы».")
    review = build_glossary_review(
        book_id="book-1", analyses=(_analysis("a1", "s1", first), _analysis("a2", "s2", later)),
        confidence_threshold=0.75,
    )
    assert review.items[0].note == "С детьми на «ты». К врачу на «вы»."
