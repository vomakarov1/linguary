"""Chapter analysis scenario: request, response validation, and persistence (P3.T3, PRD § 14)."""

from __future__ import annotations

import pytest
from analysis_fakes import (
    BOOK_ID,
    CONFIDENCE_THRESHOLD,
    TARGET_LANGUAGE,
    FakeTaskQueue,
    FakeUnitOfWork,
    analysis_reply,
    make_analysis_block,
    make_analysis_candidate,
    make_analysis_document,
    make_analysis_section,
    make_analyze_chapter,
    make_book_record,
    make_chapter_analysis,
)

from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.application.context_builder import ContextBuilder
from linguary.application.ports.llm import LLMResponseFormatError, LLMTransportError
from types import SimpleNamespace

from linguary.application.use_cases.analyze_chapter import (
    AnalyzeChapterCommand,
    AnalyzeChapterError,
    ChapterAnalysisSequence,
)
from linguary.domain import (
    BlockTreatment,
    BlockType,
    BookStatus,
    ConceptType,
    CoverageStatus,
    ProcessingTask,
    TaskStatus,
    TaskType,
    TermConcept,
    TermStatus,
    TermVariant,
    TokenUsage,
)
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy


def two_block_book() -> FakeUnitOfWork:
    """A book with one chapter of two paragraphs."""
    section = make_analysis_section(texts=("First paragraph.", "Second paragraph."))
    return FakeUnitOfWork(document=make_analysis_document((section,)))


def command() -> AnalyzeChapterCommand:
    """Command to analyze the single chapter of the book."""
    return AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-1")


async def test_saved_analysis_keeps_chapter_summary_and_materials() -> None:
    """Saved analysis preserves chapter summary, instructions, and `Before You Read`."""
    unit_of_work = two_block_book()
    reply = analysis_reply(
        before_you_read=[
            {
                "expression": "entailed estate",
                "explanation": "имение с ограничением наследования",
            }
        ]
    )
    scenario, _ = make_analyze_chapter(unit_of_work, FakeLLMClient.always(reply))

    result = await scenario(command())

    stored = unit_of_work.analyses.get_for_section(BOOK_ID, "section-1")
    assert stored == result.analysis
    assert stored is not None
    assert stored.chapter_summary == "Mr. Bennet visits the new neighbour."
    assert stored.translation_instructions == "Сохранять иронию рассказчика."
    assert stored.before_you_read[0].expression == "entailed estate"


async def test_saved_plan_covers_chapter_blocks_in_document_order() -> None:
    """The processing plan covers chapter blocks and stores their stable identifiers."""
    unit_of_work = two_block_book()
    section = unit_of_work.documents.get(BOOK_ID).section("section-1")  # type: ignore[union-attr]
    scenario, _ = make_analyze_chapter(
        unit_of_work,
        FakeLLMClient.always(analysis_reply(aliases=("b2", "b1"))),
    )

    analysis = (await scenario(command())).analysis

    assert analysis.coverage_status is CoverageStatus.COMPLETE
    assert analysis.treatment_plan.block_ids == tuple(
        block.id for block in section.ordered_blocks
    )
    assert all(
        analysis.treatment_plan.treatment_for(block.id) is BlockTreatment.TRANSLATE
        for block in section.ordered_blocks
    )


async def test_requires_review_is_computed_by_application() -> None:
    """`requires_review` is computed by the application, not the model (DTO-01, PRD § 12)."""
    unit_of_work = two_block_book()
    scenario, _ = make_analyze_chapter(
        unit_of_work,
        FakeLLMClient.always(
            analysis_reply(
                candidates=[
                    {
                        "source_text": "Mr. Bennet",
                        "type": "person",
                        "suggested_translation": "мистер Беннет",
                        "confidence": 1.0,
                        "model_flagged_review": False,
                        "note": None,
                    },
                    {
                        "source_text": "entail",
                        "type": "term",
                        "suggested_translation": "майорат",
                        "confidence": 0.95,
                        "model_flagged_review": False,
                        "note": None,
                    },
                ]
            )
        ),
    )

    candidates = (await scenario(command())).analysis.glossary_candidates

    by_text = {candidate.source_text: candidate for candidate in candidates}
    assert by_text["Mr. Bennet"].type is ConceptType.PERSON
    assert by_text["Mr. Bennet"].requires_review is True
    assert by_text["entail"].requires_review is False
    assert all(candidate.analysis_id == "id-1" for candidate in candidates)


async def test_low_confidence_candidate_requires_review() -> None:
    """Confidence below the configured threshold marks the candidate as requiring attention."""
    unit_of_work = two_block_book()
    scenario, _ = make_analyze_chapter(
        unit_of_work,
        FakeLLMClient.always(
            analysis_reply(
                candidates=[
                    {
                        "source_text": "entail",
                        "type": "term",
                        "suggested_translation": "майорат",
                        "confidence": CONFIDENCE_THRESHOLD - 0.1,
                        "model_flagged_review": False,
                        "note": None,
                    }
                ]
            )
        ),
    )

    candidate = (await scenario(command())).analysis.glossary_candidates[0]

    assert candidate.requires_review is True


async def test_request_carries_previous_chapter_candidates_only() -> None:
    """The chapter request includes decisions from previous chapters, but not their text (PRD § 13)."""
    first = make_analysis_section(
        section_id="section-1", title="Chapter 1", order=0, texts=("First chapter text.",)
    )
    second = make_analysis_section(
        section_id="section-2", title="Chapter 2", order=1, texts=("Second chapter text with Mr. Bennet.",)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document((first, second)))
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-1"))
    await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-2"))

    second_request = client.requests[1].input_text
    assert "Mr. Bennet" in second_request
    assert "First chapter text." not in second_request
    assert "Second chapter text with Mr. Bennet." in second_request


async def test_repeated_analysis_skips_candidates_of_following_chapters() -> None:
    """Repeated analysis of a middle chapter does not see decisions of subsequent chapters."""
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{number}",
            title=f"Chapter {number}",
            order=number - 1,
            texts=(f"Chapter {number} text with Mr. Bennet, Selene Row, gatehouse, and Lady Grey.",),
        )
        for number in (1, 2, 3)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    for section_id, analysis_id, source_text in (
        ("section-1", "analysis-1", "Mr. Bennet"),
        ("section-3", "analysis-3", "Mr. Darcy"),
    ):
        unit_of_work.analyses.save(
            BOOK_ID,
            make_chapter_analysis(
                id=analysis_id,
                section_id=section_id,
                candidates=(
                    make_analysis_candidate(
                        analysis_id=analysis_id, source_text=source_text
                    ),
                ),
            ),
        )
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-2"))

    request = client.requests[0].input_text
    assert "Mr. Bennet" in request
    assert "Mr. Darcy" not in request


@pytest.mark.parametrize(
    ("status", "expected", "absent"),
    [
        pytest.param(
            TermStatus.APPROVED,
            "- Duskmere [place] -> Даскмер (несклоняемое)",
            "Даскмир",
            id="corrected",
        ),
        pytest.param(
            TermStatus.LOCKED,
            "- Duskmere [place] -> Даскмер (несклоняемое)",
            "Даскмир",
            id="locked",
        ),
        pytest.param(
            TermStatus.SUGGESTED,
            "- Duskmere [place] -> Даскмир",
            "Даскмер",
            id="skipped",
        ),
    ],
)
async def test_user_decision_outranks_model_candidate_in_next_chapter(
    status: TermStatus, expected: str, absent: str
) -> None:
    """Next chapter analysis sees user decisions rather than model candidates (D-1).

    A skipped item is not considered a decision: the chapter gets the model candidate.
    """
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{number}",
            title=f"Chapter {number}",
            order=number - 1,
            texts=(f"Chapter {number} text with Duskmere, the marsh gate, and boardwalk.",),
        )
        for number in (1, 2)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    unit_of_work.analyses.save(
        BOOK_ID,
        make_chapter_analysis(
            candidates=(
                make_analysis_candidate(
                    source_text="Duskmere",
                    suggested_translation="Даскмир",
                    type=ConceptType.PLACE,
                ),
            ),
        ),
    )
    unit_of_work.glossary.save(
        TermConcept(
            id="concept-1",
            book_id=BOOK_ID,
            type=ConceptType.PLACE,
            canonical_source_text="DUSKMERE",
            status=status,
            note="несклоняемое",
            variants=(
                TermVariant(
                    concept_id="concept-1",
                    language=TARGET_LANGUAGE,
                    text="Даскмер",
                    status=status,
                ),
            ),
        )
    )
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-2"))

    request = client.requests[0].input_text
    assert expected in request
    assert absent not in request


def _decision(
    concept_id: str, source_text: str, translation: str, status: TermStatus
) -> TermConcept:
    """User decision on a book glossary item."""
    return TermConcept(
        id=concept_id,
        book_id=BOOK_ID,
        type=ConceptType.PERSON,
        canonical_source_text=source_text,
        status=status,
        variants=(
            TermVariant(
                concept_id=concept_id,
                language=TARGET_LANGUAGE,
                text=translation,
                status=status,
            ),
        ),
    )


async def test_first_request_after_reanalysis_contains_saved_decisions() -> None:
    section = make_analysis_section(texts=("First paragraph with Duskmere.", "Second paragraph with Ravenwood."))
    unit_of_work = FakeUnitOfWork(document=make_analysis_document((section,)))
    unit_of_work.glossary.save(_decision('approved-1', 'Duskmere', 'Даскмер', TermStatus.APPROVED))
    unit_of_work.glossary.save(_decision('suggested-1', 'Ravenwood', 'Рейвенвуд', TermStatus.SUGGESTED))
    client = FakeLLMClient.always(analysis_reply())
    scenario, _ = make_analyze_chapter(unit_of_work, client)
    scenario._context_builder = ContextBuilder(name_translation_policy=NameTranslationPolicy(1, NameTranslationStrategy.MEANING))

    await scenario(command())

    request = client.requests[0]
    assert request.name_translation_policy_version == 1
    assert 'name_translation_assessment' in request.instructions
    assert 'Даскмер' in request.input_text
    assert 'Принятые решения пользователя' in request.input_text
    assert 'Рейвенвуд' in request.input_text
    assert 'Необязательные подсказки' in request.input_text
    assert request.input_text.index('Даскмер') < request.input_text.index('Рейвенвуд')


async def test_suggested_and_model_candidates_are_not_accepted() -> None:
    sections = (
        make_analysis_section(section_id='section-1', order=0, texts=('First chapter.',)),
        make_analysis_section(section_id='section-2', order=1, texts=('Second chapter with Ravenwood and Stonebridge.',)),
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    unit_of_work.analyses.save(BOOK_ID, make_chapter_analysis(section_id='section-1', candidates=(
        make_analysis_candidate(source_text='Ravenwood', suggested_translation='Рейвенвуд'),
    )))
    unit_of_work.glossary.save(_decision('approved-1', 'Ravenwood', 'Воронолесье', TermStatus.APPROVED))
    unit_of_work.glossary.save(_decision('suggested-1', 'Stonebridge', 'Стоунбридж', TermStatus.SUGGESTED))
    client = FakeLLMClient.always(analysis_reply(aliases=('b1',)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)
    scenario._context_builder = ContextBuilder(name_translation_policy=NameTranslationPolicy(1, NameTranslationStrategy.MEANING))

    await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id='section-2'))

    request = client.requests[0].input_text
    accepted, optional = request.split('Необязательные подсказки', 1)
    assert 'Воронолесье' in accepted
    assert 'Рейвенвуд' not in request
    assert 'Стоунбридж' in optional


async def test_repeated_analysis_sees_user_decisions_of_whole_book() -> None:
    """Repeated chapter analysis sees user decisions across the whole book (N-3).

    Decisions for concepts in this and subsequent chapters enter the analysis just like decisions
    from previous chapters; candidates of subsequent chapters without decisions and skipped items
    do not: the model variant of a subsequent chapter contributes nothing to this chapter.
    """
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{number}",
            title=f"Chapter {number}",
            order=number - 1,
            texts=(f"Chapter {number} text with Mr. Bennet, Selene Row, gatehouse, and Lady Grey.",),
        )
        for number in (1, 2, 3)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    for number, candidates in (
        (1, (("Mr. Bennet", "мистер Беннет"),)),
        (2, (("Selene Row", "Селин Роу"), ("gatehouse", "привратный домик"))),
        (3, (("Mr. Darcy", "мистер Дарси"), ("Lady Grey", "леди Грэй"))),
    ):
        analysis_id = f"analysis-{number}"
        unit_of_work.analyses.save(
            BOOK_ID,
            make_chapter_analysis(
                id=analysis_id,
                section_id=f"section-{number}",
                candidates=tuple(
                    make_analysis_candidate(
                        analysis_id=analysis_id,
                        source_text=source_text,
                        suggested_translation=translation,
                    )
                    for source_text, translation in candidates
                ),
            ),
        )
    for concept in (
        _decision("concept-1", "Selene Row", "Селена Роу", TermStatus.LOCKED),
        _decision("concept-2", "gatehouse", "дом привратника", TermStatus.APPROVED),
        _decision("concept-3", "Lady Grey", "леди Грей", TermStatus.APPROVED),
        _decision("concept-4", "Mr. Darcy", "мистер Дарси", TermStatus.SUGGESTED),
    ):
        unit_of_work.glossary.save(concept)
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-2"))

    request = client.requests[0].input_text
    assert "Mr. Bennet" in request
    assert "Селена Роу" in request
    assert "дом привратника" in request
    assert "леди Грей" in request
    assert "Селин Роу" not in request
    assert "привратный домик" not in request
    assert "Mr. Darcy" not in request
    assert request.index("Селена Роу") < request.index("Mr. Bennet")


async def test_glossary_note_in_analysis_context_drops_rejected_variant() -> None:
    """A glossary item note in the analysis context drops a rejected variant.

    Third live run: in the context of chapter 2 analysis, the note for `the marsh gate`
    referred to the rejected form ("Daskmir"), even though the user decision for Duskmere was "Daskmer".
    The decision for another concept and its inflections are preserved.
    """
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{number}",
            title=f"Chapter {number}",
            order=number - 1,
            texts=(f"Chapter {number} text with Duskmere, the marsh gate, and boardwalk.",),
        )
        for number in (1, 2)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    unit_of_work.analyses.save(
        BOOK_ID,
        make_chapter_analysis(
            candidates=(
                make_analysis_candidate(
                    source_text="Duskmere",
                    suggested_translation="Даскмир",
                    type=ConceptType.PLACE,
                ),
                make_analysis_candidate(
                    source_text="the marsh gate",
                    suggested_translation="болотные ворота",
                    type=ConceptType.PLACE,
                ),
                make_analysis_candidate(
                    source_text="boardwalk",
                    suggested_translation="деревянный настил",
                    type=ConceptType.TERM,
                    note="Настил ведёт к Даскмиру. Держать одно слово.",
                ),
            ),
        ),
    )
    unit_of_work.glossary.save(
        _decision("concept-1", "Duskmere", "Даскмер", TermStatus.APPROVED)
    )
    unit_of_work.glossary.save(
        TermConcept(
            id="concept-2",
            book_id=BOOK_ID,
            type=ConceptType.PLACE,
            canonical_source_text="the marsh gate",
            status=TermStatus.APPROVED,
            note=(
                "Сторожевой пост при въезде в Даскмир. Множественное число, "
                "склоняется. Стоит у стен Даскмера."
            ),
            variants=(
                TermVariant(
                    concept_id="concept-2",
                    language=TARGET_LANGUAGE,
                    text="болотные ворота",
                    status=TermStatus.APPROVED,
                ),
            ),
        )
    )
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-2"))

    request = client.requests[0].input_text
    assert "Даскмир" not in request
    assert (
        "- the marsh gate [place] -> болотные ворота "
        "(Множественное число, склоняется. Стоит у стен Даскмера.)"
    ) in request
    assert "- boardwalk [term] -> деревянный настил (Держать одно слово.)" in request
    assert "- Duskmere [person] -> Даскмер" in request


async def test_chapter_without_text_is_analysed_without_the_model() -> None:
    """A chapter without text blocks does not call the model, but receives a complete analysis."""
    section = make_analysis_section(
        blocks=(
            make_analysis_block(
                section_id="section-1", order=0, text="", type=BlockType.IMAGE
            ),
        )
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document((section,)))
    client = FakeLLMClient.always(analysis_reply())
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    result = await scenario(command())

    assert client.call_count == 0
    assert result.attempts == 0
    assert result.analysis.coverage_status is CoverageStatus.COMPLETE
    assert result.analysis.treatment_plan.items == ()
    assert unit_of_work.analyses.get_for_section(BOOK_ID, "section-1") is not None


async def test_missing_block_in_plan_is_retried_with_repair_instruction() -> None:
    """An incomplete plan is rejected and retried with a clarifying repair instruction (ALG-05)."""
    unit_of_work = two_block_book()
    client = FakeLLMClient.replying(
        (analysis_reply(aliases=("b1",)), analysis_reply(aliases=("b1", "b2")))
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    result = await scenario(command())

    assert result.attempts == 2
    assert client.call_count == 2
    assert client.requests[1].instructions == client.requests[0].instructions
    assert any("b2" in instr for instr in client.requests[1].repair_instructions)
    assert result.analysis.coverage_status is CoverageStatus.COMPLETE


async def test_a2_analysis_retries_when_summary_contains_russian_translation_paragraph() -> None:
    unit_of_work = two_block_book()
    client = FakeLLMClient.replying(
        (
            analysis_reply(chapter_summary="The story continued.\n\nИстория продолжалась."),
            analysis_reply(chapter_summary="The story continued."),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client, reader_level="a2")

    result = await scenario(command())

    assert result.attempts == 2
    assert client.call_count == 2
    assert result.analysis.chapter_summary == "The story continued."


async def test_a2_analysis_retries_when_summary_is_in_another_latin_language() -> None:
    unit_of_work = two_block_book()
    client = FakeLLMClient.replying(
        (
            analysis_reply(chapter_summary="La historia continúa."),
            analysis_reply(chapter_summary="The story continued."),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client, reader_level="a2")

    result = await scenario(command())

    assert result.attempts == 2
    assert client.call_count == 2
    assert result.analysis.chapter_summary == "The story continued."


async def test_a2_analysis_rejects_two_paragraph_summary_even_with_old_prompt_text() -> None:
    unit_of_work = two_block_book()
    legacy_summary = "The story continued.\n\nИстория продолжалась."
    client = FakeLLMClient.replying(
        (
            analysis_reply(chapter_summary=legacy_summary),
            analysis_reply(chapter_summary="The story continued."),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client, reader_level="a2")
    scenario._context_builder._prompt_templates = {"analysis": "Верни ровно два абзаца."}

    result = await scenario(command())

    assert result.attempts == 2
    assert result.analysis.chapter_summary == "The story continued."


async def test_unknown_block_in_plan_is_rejected() -> None:
    """A plan with an unknown block is rejected and triggers a retry."""
    unit_of_work = two_block_book()
    client = FakeLLMClient.replying(
        (
            analysis_reply(aliases=("b1", "b2", "b3")),
            analysis_reply(aliases=("b1", "b2")),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    result = await scenario(command())

    assert result.attempts == 2
    assert client.requests[1].instructions == client.requests[0].instructions
    assert any("b3" in instr for instr in client.requests[1].repair_instructions)


async def test_duplicated_block_in_plan_is_rejected() -> None:
    """Duplicate treatment for a block is an invalid plan and is also retried."""
    unit_of_work = two_block_book()
    client = FakeLLMClient.replying(
        (
            analysis_reply(aliases=("b1", "b1", "b2")),
            analysis_reply(aliases=("b1", "b2")),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    assert (await scenario(command())).attempts == 2


async def test_mixed_script_glossary_variant_is_rejected() -> None:
    """A glossary variant with mixed scripts is rejected and retried (ALG-04)."""
    unit_of_work = two_block_book()
    mixed = {
        "source_text": "PGLAF",
        "type": "organization",
        "suggested_translation": "PГЛАФ",
        "confidence": 0.9,
        "model_flagged_review": False,
        "note": None,
    }
    client = FakeLLMClient.replying(
        (
            analysis_reply(candidates=[mixed]),
            analysis_reply(candidates=[{**mixed, "suggested_translation": "PGLAF"}]),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    result = await scenario(command())

    assert result.attempts == 2
    assert client.requests[1].instructions == client.requests[0].instructions
    assert any("PГЛАФ" in instr for instr in client.requests[1].repair_instructions)


async def test_transient_error_is_retried_after_backoff() -> None:
    """A transient error is retried, respecting the policy backoff delay (ALG-05)."""
    unit_of_work = two_block_book()
    client = FakeLLMClient.replying(
        (LLMTransportError("429 Too Many Requests"), analysis_reply())
    )
    scenario, delays = make_analyze_chapter(unit_of_work, client)

    result = await scenario(command())

    assert result.attempts == 2
    assert delays == [1.0]


async def test_exhausted_attempts_leave_no_saved_analysis() -> None:
    """When attempts are exhausted, the scenario raises an error without saving an analysis."""
    unit_of_work = two_block_book()
    client = FakeLLMClient.always(LLMTransportError("провайдер недоступен"))
    scenario, _ = make_analyze_chapter(unit_of_work, client, max_attempts=2)

    with pytest.raises(LLMTransportError):
        await scenario(command())

    assert client.call_count == 2
    assert unit_of_work.analyses.get_for_section(BOOK_ID, "section-1") is None


async def test_result_reports_token_usage_of_successful_call() -> None:
    """The result reports call token usage for cost estimation (PRD § 29.1)."""
    unit_of_work = two_block_book()
    usage = TokenUsage(prompt_tokens=1200, completion_tokens=300)
    scenario, _ = make_analyze_chapter(
        unit_of_work, FakeLLMClient.always(analysis_reply(usage=usage))
    )

    assert (await scenario(command())).usage == usage


async def test_unknown_book_is_rejected() -> None:
    """Analyzing a book not present in storage is rejected."""
    scenario, _ = make_analyze_chapter(FakeUnitOfWork(), FakeLLMClient.always(analysis_reply()))

    with pytest.raises(AnalyzeChapterError):
        await scenario(command())


async def test_unknown_section_is_rejected() -> None:
    """Analyzing a chapter not present in the book is rejected."""
    scenario, _ = make_analyze_chapter(two_block_book(), FakeLLMClient.always(analysis_reply()))

    with pytest.raises(AnalyzeChapterError):
        await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-9"))


async def test_front_matter_section_analyzed_locally_without_llm() -> None:
    """Front matter sections receive local analysis with READ_AS_IS without invoking LLM (P1.T1, AC-003, AC-004)."""
    front_sec = make_analysis_section(
        section_id="section-title",
        title="Title Page",
        order=0,
        texts=("Pride and Prejudice", "Jane Austen"),
    )
    story_sec = make_analysis_section(
        section_id="section-ch1",
        title="Chapter 1",
        order=1,
        texts=("It is a truth universally acknowledged...",),
    )
    doc = make_analysis_document((front_sec, story_sec))
    unit_of_work = FakeUnitOfWork(document=doc)
    client = FakeLLMClient.always(analysis_reply())
    scenario, _ = make_analyze_chapter(
        unit_of_work, client,
    )
    # Inject context_builder with content-plan-v3
    scenario._context_builder = ContextBuilder(content_plan_profile="content-plan-v3")

    result = await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-title"))

    assert client.call_count == 0
    assert result.analysis is not None
    assert result.analysis.chapter_summary == ""
    assert result.analysis.before_you_read == ()
    assert result.analysis.glossary_candidates == ()
    assert result.analysis.translation_instructions == ""
    for item in result.analysis.treatment_plan.items:
        assert item.treatment is BlockTreatment.READ_AS_IS
    assert result.analysis.content_plan is not None
    assert result.analysis.content_plan.profile == "content-plan-v3"
    assert result.analysis.content_plan.difficulties == ()


async def test_chapter_analysis_sequence_enqueues_all_chapters_in_parallel() -> None:
    """Starting sequence queues tasks for all unanalyzed chapters at once (P1.T2, AC-001)."""
    front_sec = make_analysis_section(section_id="section-title", title="Title Page", order=0, texts=("Title",))
    ch1 = make_analysis_section(section_id="section-1", title="Chapter 1", order=1, texts=("Ch 1 text",))
    ch2 = make_analysis_section(section_id="section-2", title="Chapter 2", order=2, texts=("Ch 2 text",))
    doc = make_analysis_document((front_sec, ch1, ch2))
    unit_of_work = FakeUnitOfWork(document=doc, book=make_book_record(BookStatus.IMPORTED))
    queue = FakeTaskQueue()
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    analyze_chapter, _ = make_analyze_chapter(unit_of_work, client)
    sequence = ChapterAnalysisSequence(
        unit_of_work=unit_of_work,  # type: ignore[arg-type]
        queue=queue,  # type: ignore[arg-type]
        analyze_chapter=analyze_chapter,
        sequential_analysis=False,
    )

    first_task = await sequence.start(BOOK_ID)

    assert first_task is not None
    assert first_task.scope_id == "section-title"
    assert len(queue.tasks) == 3
    assert [t.scope_id for t in queue.tasks] == ["section-title", "section-1", "section-2"]
    book = unit_of_work.books.get(BOOK_ID)
    assert book is not None and book.status is BookStatus.ANALYZING


async def test_chapter_analysis_sequence_auto_approve_glossary_success() -> None:
    """Clean glossary candidates are auto-approved, transitioning book to READY_TO_PROCESS (P1.T2)."""
    ch1 = make_analysis_section(section_id="section-1", title="Chapter 1", order=0, texts=("Ch 1",))
    ch2 = make_analysis_section(section_id="section-2", title="Chapter 2", order=1, texts=("Ch 2",))
    doc = make_analysis_document((ch1, ch2))
    unit_of_work = FakeUnitOfWork(document=doc, book=make_book_record(BookStatus.ANALYZING))
    conditions = SimpleNamespace(
        id="cond-1",
        payload={
            "checks": {
                "auto_approve_glossary": True,
                "glossary_confidence_threshold": 0.7,
                "glossary_review_min_mentions": 1,
                "glossary_review_min_chapters": 1,
            }
        },
    )
    unit_of_work.work = SimpleNamespace(latest_conditions=lambda _: conditions)  # type: ignore[attr-defined]
    queue = FakeTaskQueue()
    base_note = "Название города. С незнакомцами на «вы»."
    client = FakeLLMClient([
        analysis_reply(aliases=("b1",), candidates=[{
            "source_text": "Duskmere",
            "type": "place",
            "suggested_translation": "Даскмер",
            "confidence": confidence,
            "model_flagged_review": False,
            "note": note,
        }])
        for confidence, note in (
            (0.95, base_note),
            (0.9, 'с незнакомцами на "вы". С друзьями на «ты».'),
        )
    ])
    analyze_chapter, _ = make_analyze_chapter(unit_of_work, client)
    sequence = ChapterAnalysisSequence(
        unit_of_work=unit_of_work,  # type: ignore[arg-type]
        queue=queue,  # type: ignore[arg-type]
        analyze_chapter=analyze_chapter,
    )

    tasks = await sequence._enqueue_all(BOOK_ID)
    assert len(tasks) == 1
    assert tasks[0].scope_id == "section-1"
    await sequence.run_task(tasks[0].start())
    assert unit_of_work.books.get(BOOK_ID).status is BookStatus.ANALYZING
    assert len(queue.tasks) == 2
    assert queue.tasks[1].scope_id == "section-2"

    await sequence.run_task(queue.tasks[1].start())
    assert unit_of_work.books.get(BOOK_ID).status is BookStatus.READY_TO_PROCESS
    glossary_items = unit_of_work.glossary.list_for_book(BOOK_ID)
    assert len(glossary_items) == 1
    assert glossary_items[0].canonical_source_text == "Duskmere"
    assert glossary_items[0].status == TermStatus.APPROVED
    assert glossary_items[0].note == base_note + " С друзьями на «ты»."


async def test_chapter_analysis_sequence_auto_approve_glossary_skips_conflicts() -> None:
    """Conflicting candidates flagged for review remain unapproved in GLOSSARY_REVIEW (P1.T2, P2.T1)."""
    ch1 = make_analysis_section(section_id="section-1", title="Chapter 1", order=0, texts=("Ch 1",))
    ch2 = make_analysis_section(section_id="section-2", title="Chapter 2", order=1, texts=("Ch 2",))
    doc = make_analysis_document((ch1, ch2))
    unit_of_work = FakeUnitOfWork(document=doc, book=make_book_record(BookStatus.ANALYZING))
    conditions = SimpleNamespace(
        id="cond-1",
        payload={
            "checks": {
                "auto_approve_glossary": True,
                "glossary_confidence_threshold": 0.7,
                "glossary_review_min_mentions": 1,
                "glossary_review_min_chapters": 1,
            }
        },
    )
    unit_of_work.work = SimpleNamespace(latest_conditions=lambda _: conditions)  # type: ignore[attr-defined]
    queue = FakeTaskQueue()
    reply1 = analysis_reply(
        aliases=("b1",),
        candidates=[
            {
                "source_text": "Duskmere",
                "type": "place",
                "suggested_translation": "Даскмер",
                "confidence": 0.9,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    reply2 = analysis_reply(
        aliases=("b1",),
        candidates=[
            {
                "source_text": "Duskmere",
                "type": "place",
                "suggested_translation": "Сумеречье",
                "confidence": 0.9,
                "model_flagged_review": True,
                "note": None,
            }
        ],
    )
    client = FakeLLMClient.replying((reply1, reply2))
    analyze_chapter, _ = make_analyze_chapter(unit_of_work, client)
    sequence = ChapterAnalysisSequence(
        unit_of_work=unit_of_work,  # type: ignore[arg-type]
        queue=queue,  # type: ignore[arg-type]
        analyze_chapter=analyze_chapter,
    )

    tasks = await sequence._enqueue_all(BOOK_ID)
    assert len(tasks) == 1
    await sequence.run_task(tasks[0].start())
    assert len(queue.tasks) == 2
    await sequence.run_task(queue.tasks[1].start())

    assert unit_of_work.books.get(BOOK_ID).status is BookStatus.GLOSSARY_REVIEW
    glossary_items = unit_of_work.glossary.list_for_book(BOOK_ID)
    assert len(glossary_items) == 0


async def test_chapter_analysis_sequence_auto_approve_disabled_leaves_in_glossary_review() -> None:
    """When auto_approve_glossary is disabled, book remains in GLOSSARY_REVIEW (P1.T2)."""
    ch1 = make_analysis_section(section_id="section-1", title="Chapter 1", order=0, texts=("Ch 1",))
    doc = make_analysis_document((ch1,))
    unit_of_work = FakeUnitOfWork(document=doc, book=make_book_record(BookStatus.ANALYZING))
    conditions = SimpleNamespace(
        id="cond-1",
        payload={
            "checks": {
                "auto_approve_glossary": False,
            }
        },
    )
    unit_of_work.work = SimpleNamespace(latest_conditions=lambda _: conditions)  # type: ignore[attr-defined]
    queue = FakeTaskQueue()
    reply = analysis_reply(
        aliases=("b1",),
        candidates=[
            {
                "source_text": "Duskmere",
                "type": "place",
                "suggested_translation": "Даскмер",
                "confidence": 0.9,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    client = FakeLLMClient.always(reply)
    analyze_chapter, _ = make_analyze_chapter(unit_of_work, client)
    sequence = ChapterAnalysisSequence(
        unit_of_work=unit_of_work,  # type: ignore[arg-type]
        queue=queue,  # type: ignore[arg-type]
        analyze_chapter=analyze_chapter,
    )

    tasks = await sequence._enqueue_all(BOOK_ID)
    await sequence.run_task(tasks[0].start())

    assert unit_of_work.books.get(BOOK_ID).status is BookStatus.GLOSSARY_REVIEW
    assert len(unit_of_work.glossary.list_for_book(BOOK_ID)) == 0


async def test_truncated_chapter_analysis_splits_blocks_dynamically() -> None:
    """When analysis response is truncated, blocks are dynamically split into fragments (AC-005)."""
    section = make_analysis_section(
        texts=("Paragraph 1.", "Paragraph 2.", "Paragraph 3.", "Paragraph 4.")
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document((section,)))
    client = FakeLLMClient.replying(
        (
            FakeReply(content="truncated json...", truncated=True),
            analysis_reply(aliases=("b1", "b2")),
            FakeReply(content="truncated json fragment...", truncated=True),
            analysis_reply(aliases=("b1",)),
            analysis_reply(aliases=("b1",)),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    result = await scenario(command())

    assert result.analysis.coverage_status is CoverageStatus.COMPLETE
    assert len(result.analysis.treatment_plan.block_ids) == 4
    stored = unit_of_work.analyses.get_for_section(BOOK_ID, "section-1")
    assert stored is not None
    assert stored.coverage_status is CoverageStatus.COMPLETE
    assert len(stored.treatment_plan.block_ids) == 4


async def test_truncated_single_block_analysis_raises_give_up() -> None:
    """When a single-block fragment is truncated, splitting is impossible and an error is raised (AC-005)."""
    section = make_analysis_section(texts=("Single paragraph.",))
    unit_of_work = FakeUnitOfWork(document=make_analysis_document((section,)))
    client = FakeLLMClient.always(FakeReply(content="truncated json...", truncated=True))
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    with pytest.raises(LLMResponseFormatError) as exc_info:
        await scenario(command())

    assert exc_info.value.truncated is True


async def test_parallel_batch_analysis_ignores_unfinished_peer_chapter_candidates() -> None:
    """Parallel batch analysis ignores unconfirmed model candidates when peer chapter tasks are active, keeping user decisions."""
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{number}",
            title=f"Chapter {number}",
            order=number - 1,
            texts=(f"Chapter {number} text with Mr. Bennet and Duskmere.",),
        )
        for number in (1, 2, 3)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    unit_of_work.analyses.save(
        BOOK_ID,
        make_chapter_analysis(
            id="analysis-1",
            section_id="section-1",
            candidates=(
                make_analysis_candidate(
                    analysis_id="analysis-1",
                    source_text="Mr. Bennet",
                    suggested_translation="мистер Беннет",
                ),
                make_analysis_candidate(
                    analysis_id="analysis-1",
                    source_text="Duskmere",
                    suggested_translation="Даскмир",
                    type=ConceptType.PLACE,
                ),
            ),
        ),
    )
    unit_of_work.glossary.save(
        _decision("concept-1", "Duskmere", "Даскмер", TermStatus.APPROVED)
    )
    tasks = (
        ProcessingTask(
            id="task-1",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-1",
            status=TaskStatus.SUCCEEDED,
            attempts=1,
        ),
        ProcessingTask(
            id="task-2",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-2",
            status=TaskStatus.RUNNING,
            attempts=1,
        ),
        ProcessingTask(
            id="task-3",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-3",
            status=TaskStatus.RUNNING,
            attempts=1,
        ),
    )
    unit_of_work.tasks = SimpleNamespace(list_for_book=lambda _: tasks)  # type: ignore[attr-defined]
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)
    scenario._sequential_analysis = False

    await scenario(
        AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-2", task_id="task-2")
    )

    request_text = client.requests[0].input_text
    assert "мистер Беннет" not in request_text
    assert "Даскмер" in request_text


async def test_sequential_analysis_retains_previous_chapter_candidates() -> None:
    """When no other ANALYZE_CHAPTER tasks are pending or running, previous chapter candidates are retained."""
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{number}",
            title=f"Chapter {number}",
            order=number - 1,
            texts=(f"Chapter {number} text with Mr. Bennet.",),
        )
        for number in (1, 2)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    unit_of_work.analyses.save(
        BOOK_ID,
        make_chapter_analysis(
            id="analysis-1",
            section_id="section-1",
            candidates=(
                make_analysis_candidate(
                    analysis_id="analysis-1",
                    source_text="Mr. Bennet",
                    suggested_translation="мистер Беннет",
                ),
            ),
        ),
    )
    tasks = (
        ProcessingTask(
            id="task-1",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-1",
            status=TaskStatus.SUCCEEDED,
            attempts=1,
        ),
        ProcessingTask(
            id="task-2",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-2",
            status=TaskStatus.RUNNING,
            attempts=1,
        ),
    )
    unit_of_work.tasks = SimpleNamespace(list_for_book=lambda _: tasks)  # type: ignore[attr-defined]
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    await scenario(
        AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-2", task_id="task-2")
    )

    request_text = client.requests[0].input_text
    assert "мистер Беннет" in request_text


async def test_auto_approve_glossary_computes_mention_counter_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-approving glossary computes mention_counter and loads analyses once across both review passes (P1.T2)."""
    import linguary.application.mention_counter as mention_counter_module

    original_mention_counter = mention_counter_module.mention_counter
    mention_counter_calls = 0

    def counting_mention_counter(document):
        nonlocal mention_counter_calls
        mention_counter_calls += 1
        return original_mention_counter(document)

    monkeypatch.setattr(
        mention_counter_module, "mention_counter", counting_mention_counter
    )

    ch1 = make_analysis_section(
        section_id="section-1", title="Chapter 1", order=0, texts=("Ch 1 Duskmere",)
    )
    ch2 = make_analysis_section(
        section_id="section-2", title="Chapter 2", order=1, texts=("Ch 2 Duskmere",)
    )
    doc = make_analysis_document((ch1, ch2))
    unit_of_work = FakeUnitOfWork(
        document=doc, book=make_book_record(BookStatus.ANALYZING)
    )
    conditions = SimpleNamespace(
        id="cond-1",
        payload={
            "checks": {
                "auto_approve_glossary": True,
                "glossary_confidence_threshold": 0.7,
                "glossary_review_min_mentions": 1,
                "glossary_review_min_chapters": 1,
            }
        },
    )
    unit_of_work.work = SimpleNamespace(latest_conditions=lambda _: conditions)  # type: ignore[attr-defined]
    queue = FakeTaskQueue()
    reply = analysis_reply(
        aliases=("b1",),
        candidates=[
            {
                "source_text": "Duskmere",
                "type": "place",
                "suggested_translation": "Даскмер",
                "confidence": 0.9,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    client = FakeLLMClient.always(reply)
    analyze_chapter, _ = make_analyze_chapter(unit_of_work, client)
    sequence = ChapterAnalysisSequence(
        unit_of_work=unit_of_work,  # type: ignore[arg-type]
        queue=queue,  # type: ignore[arg-type]
        analyze_chapter=analyze_chapter,
        sequential_analysis=False,
    )

    tasks = await sequence._enqueue_all(BOOK_ID)
    await sequence.run_task(tasks[0].start())

    list_for_book_calls = 0
    original_list_for_book = type(unit_of_work.analyses).list_for_book

    def counting_list_for_book(self, book_id: str):
        nonlocal list_for_book_calls
        list_for_book_calls += 1
        return original_list_for_book(self, book_id)

    monkeypatch.setattr(
        type(unit_of_work.analyses), "list_for_book", counting_list_for_book
    )

    await sequence.run_task(tasks[1].start())

    assert unit_of_work.books.get(BOOK_ID).status is BookStatus.READY_TO_PROCESS
    assert mention_counter_calls == 1
    # 1 call inside AnalyzeChapter(command) and 1 shared call in _try_complete_analysis
    # reused across deduplicate_book_before_you_read and auto_approve.
    assert list_for_book_calls == 2


async def test_process_chapter_reuses_source_texts_and_defers_reconcile_until_completion() -> None:
    """ProcessChapter caches source_texts and pronunciation_help_enabled in _load and passes reconcile=False per unit (P1.T2)."""
    from linguary.application.translation_policy import CURRENT_TRANSLATION_POLICY
    from linguary.application.use_cases.process_chapter import (
        ProcessChapter,
        ProcessChapterCommand,
        ProcessChapterResult,
    )
    from linguary.domain import GlossarySnapshot, TranslationUnit, TreatmentPlan
    from processing_fakes import make_validator

    ch1 = make_analysis_section(
        section_id="section-1",
        title="Chapter 1",
        order=0,
        texts=("Read as is paragraph.", "Paragraph to translate."),
    )
    ch2 = make_analysis_section(
        section_id="section-2",
        title="Chapter 2",
        order=1,
        texts=("Another chapter paragraph.",),
    )
    doc = make_analysis_document((ch1, ch2))
    b1, b2 = ch1.ordered_blocks

    plan = TreatmentPlan.of_treatments(
        ch1.id,
        (
            (b1.id, BlockTreatment.READ_AS_IS),
            (b2.id, BlockTreatment.TRANSLATE),
        ),
    )
    analysis = make_chapter_analysis(id="analysis-1", section_id=ch1.id)
    analysis = SimpleNamespace(
        id=analysis.id,
        section_id=ch1.id,
        treatment_plan=plan,
        content_plan=None,
        scenes=(),
        translation_instructions="",
        chapter_summary="",
        before_you_read=(),
        glossary_candidates=(),
        ensure_ready_for_processing=lambda: None,
    )

    unit_of_work = FakeUnitOfWork(
        document=doc, book=make_book_record(BookStatus.PROCESSING)
    )
    unit_of_work.analyses.analyses[(BOOK_ID, ch1.id)] = analysis  # type: ignore[assignment]
    run = SimpleNamespace(
        id="run-1",
        book_id=BOOK_ID,
        glossary_snapshot=GlossarySnapshot(),
        is_active=True,
    )
    unit_of_work.runs.runs["run-1"] = run  # type: ignore[assignment]
    unit_of_work.results = SimpleNamespace(  # type: ignore[attr-defined]
        list_for_section=lambda _run_id, _sec_id: (),
    )

    latest_conditions_calls = 0
    conditions = SimpleNamespace(
        id="cond-1",
        payload={
            "pronunciation_help_enabled": False,
            "models": {"processing": "gpt-test"},
        },
    )
    root = SimpleNamespace(
        id="root-1",
        conditions_id="cond-1",
        policy_version=CURRENT_TRANSLATION_POLICY,
        manifest={"ordered_blocks": (b1.id, b2.id)},
    )

    class FakeWork:
        def latest_conditions(self, book_id: str):
            nonlocal latest_conditions_calls
            latest_conditions_calls += 1
            return conditions

        def get_root(self, root_id: str):
            return root

        def get_conditions(self, conditions_id: str):
            return conditions

        def begin_recovery_attempt(self, root_id: str, scope_id: str, **kwargs):
            return SimpleNamespace(
                attempt_id="att-1",
                root_id=root_id,
                scope_id=scope_id,
                conditions_id="cond-1",
                policy_version=root.policy_version,
                prompt_hash="hash",
            )

        def begin_local_acceptance(
            self,
            root_id: str,
            scope_id: str,
            *,
            task_id: str,
            run_id: str,
            stage: str,
            assigned_model: str,
            prompt_hash: str,
            policy_version: str,
        ):
            from linguary.domain.llm_log import CallContext

            if root_id != root.id:
                raise AssertionError(root_id)
            return CallContext(
                conditions_id="00000000-0000-4000-8000-000000000001",
                stage=stage,
                scope_id=scope_id,
                ordered_block_ids=tuple(root.manifest["ordered_blocks"]),
                attempt_id="00000000-0000-4000-8000-000000000002",
                generation=1,
                assigned_model=assigned_model,
                prompt_hash=prompt_hash,
                run_id=run_id,
                task_id=task_id,
                root_id="00000000-0000-4000-8000-000000000003",
                policy_version=policy_version,
            )

        def transition_attempt(self, attempt_id: str, state: str, **kwargs) -> None:
            return None

        def get_binding(self, kind: str, entity_id: str):
            return None

    unit_of_work.work = FakeWork()  # type: ignore[attr-defined]

    process_chapter = ProcessChapter(
        unit_of_work=unit_of_work,  # type: ignore[arg-type]
        llm_client=SimpleNamespace(),  # type: ignore[arg-type]
        retry_policy= SimpleNamespace(),  # type: ignore[arg-type]
        validator=make_validator(),
    )

    work = process_chapter._load(
        ProcessChapterCommand(book_id=BOOK_ID, section_id=ch1.id, task_id="task-1")
    )

    assert latest_conditions_calls == 1
    assert work.pronunciation_help_enabled is False
    assert dict(work.source_texts) == {
        b1.id: b1.text,
        b2.id: b2.text,
    }

    save_calls: list[dict[str, object]] = []
    request_source_texts: list[object] = []

    async def fake_request(context, **kwargs):
        request_source_texts.append(kwargs.get("source_texts"))
        return SimpleNamespace(
            results=(
                SimpleNamespace(block_id=b2.id),
            ),
            attempts=1,
            usage=None,
        )

    def fake_save(**kwargs) -> bool:
        save_calls.append(kwargs)
        return True

    process_chapter._call.request = fake_request  # type: ignore[method-assign]
    process_chapter._call.save = fake_save  # type: ignore[method-assign]

    unit_read_as_is = TranslationUnit.of_blocks(
        id="scope-1", blocks=(b1,), plan=plan
    )
    unit_translate = TranslationUnit.of_blocks(
        id="scope-2", blocks=(b2,), plan=plan
    )

    initial = ProcessChapterResult(section_id=ch1.id, run_id="run-1", units=2)
    after_first = await process_chapter._process_unit(
        unit_read_as_is,
        work=work,
        note_ids=lambda: "ln-ch01-001",
        result=initial,
        recovery=("root-1", "scope-1"),
    )
    after_second = await process_chapter._process_unit(
        unit_translate,
        work=work,
        note_ids=lambda: "ln-ch01-002",
        result=after_first,
        recovery=("root-1", "scope-2"),
    )

    # _process_unit must not call latest_conditions on each unit.
    assert latest_conditions_calls == 1
    assert after_second.processed_units == 2
    assert len(save_calls) == 2
    assert save_calls[0]["reconcile"] is False
    assert save_calls[1]["reconcile"] is False
    assert len(request_source_texts) == 1
    assert request_source_texts[0] is work.source_texts


async def test_sequential_analysis_accumulates_candidates_when_pending_tasks_exist() -> None:
    """At concurrency == 1, queued PENDING peer tasks do not disable candidate accumulation (P2.T1)."""
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{number}",
            title=f"Chapter {number}",
            order=number - 1,
            texts=(f"Chapter {number} text with Mr. Bennet and Duskmere.",),
        )
        for number in (1, 2, 3)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    unit_of_work.analyses.save(
        BOOK_ID,
        make_chapter_analysis(
            id="analysis-1",
            section_id="section-1",
            candidates=(
                make_analysis_candidate(
                    analysis_id="analysis-1",
                    source_text="Mr. Bennet",
                    suggested_translation="мистер Беннет",
                ),
            ),
        ),
    )
    tasks = (
        ProcessingTask(
            id="task-1",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-1",
            status=TaskStatus.SUCCEEDED,
            attempts=1,
        ),
        ProcessingTask(
            id="task-2",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-2",
            status=TaskStatus.RUNNING,
            attempts=1,
        ),
        ProcessingTask(
            id="task-3",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-3",
            status=TaskStatus.PENDING,
            attempts=0,
        ),
    )
    unit_of_work.tasks = SimpleNamespace(list_for_book=lambda _: tasks)  # type: ignore[attr-defined]
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)
    scenario._max_concurrency = 1

    await scenario(
        AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-2", task_id="task-2")
    )

    request_text = client.requests[0].input_text
    assert "мистер Беннет" in request_text


async def test_parallel_analysis_keeps_last_chapter_in_parallel_batch_when_concurrency_gt_1() -> None:
    """When max_concurrency > 1, even the last chapter runs in parallel_batch mode without unconfirmed peer candidates (P2.T1)."""
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{number}",
            title=f"Chapter {number}",
            order=number - 1,
            texts=(f"Chapter {number} text with Mr. Bennet and Duskmere.",),
        )
        for number in (1, 2, 3)
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document(sections))
    unit_of_work.analyses.save(
        BOOK_ID,
        make_chapter_analysis(
            id="analysis-1",
            section_id="section-1",
            candidates=(
                make_analysis_candidate(
                    analysis_id="analysis-1",
                    source_text="Mr. Bennet",
                    suggested_translation="мистер Беннет",
                ),
                make_analysis_candidate(
                    analysis_id="analysis-1",
                    source_text="Duskmere",
                    suggested_translation="Даскмир",
                    type=ConceptType.PLACE,
                ),
            ),
        ),
    )
    unit_of_work.glossary.save(
        _decision("concept-1", "Duskmere", "Даскмер", TermStatus.APPROVED)
    )
    tasks = (
        ProcessingTask(
            id="task-1",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-1",
            status=TaskStatus.SUCCEEDED,
            attempts=1,
        ),
        ProcessingTask(
            id="task-2",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-2",
            status=TaskStatus.SUCCEEDED,
            attempts=1,
        ),
        ProcessingTask(
            id="task-3",
            book_id=BOOK_ID,
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="section-3",
            status=TaskStatus.RUNNING,
            attempts=1,
        ),
    )
    unit_of_work.tasks = SimpleNamespace(list_for_book=lambda _: tasks)  # type: ignore[attr-defined]
    client = FakeLLMClient.always(analysis_reply(aliases=("b1",)))
    scenario, _ = make_analyze_chapter(unit_of_work, client)
    scenario._max_concurrency = 2
    scenario._sequential_analysis = False

    await scenario(
        AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-3", task_id="task-3")
    )

    request_text = client.requests[0].input_text
    assert "мистер Беннет" not in request_text
    assert "Даскмер" in request_text


async def test_analysis_post_validation_errors_use_block_aliases_and_expectation() -> None:
    """Post-validation errors in AnalyzeChapter replace internal block UUIDs with b1..bN aliases and attach expectation (P2.T1)."""
    unit_of_work = two_block_book()
    section = unit_of_work.documents.get(BOOK_ID).section("section-1")  # type: ignore[union-attr]
    block_1, block_2 = section.ordered_blocks
    client = FakeLLMClient.replying(
        (
            analysis_reply(
                aliases=("b1",),
                chapter_summary=f"Ошибочная сводка с внутренним ID {block_1.id}.",
            ),
            analysis_reply(
                aliases=("b1", "b2"),
                chapter_summary="The story continues.\n\nИстория продолжается.",
            ),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    result = await scenario(command())

    assert result.attempts == 2
    repair_text = "\n".join(client.requests[1].repair_instructions)
    assert "['b2']" in repair_text
    assert block_1.id not in repair_text
    assert block_2.id not in repair_text
    assert "- b1" in repair_text
    assert "- b2" in repair_text
    assert "Целевой язык результата — ru." in repair_text


async def test_request_analysis_reuses_validated_content_plan_without_triple_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_content_plan returns ContentPlan and AnalyzeChapter reuses it in whole-chapter and fragment paths without triple parsing (P2.T1)."""
    import linguary.application.analysis_merge as analysis_merge_mod
    import linguary.application.use_cases.analyze_chapter as analyze_chapter_mod

    original_parse = analysis_merge_mod.content_plan_from_response
    parse_calls = 0

    def counting_parse(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return original_parse(*args, **kwargs)

    monkeypatch.setattr(
        analysis_merge_mod, "content_plan_from_response", counting_parse
    )
    monkeypatch.setattr(
        analyze_chapter_mod, "content_plan_from_response", counting_parse
    )

    content_plan_payload = {
        "version": 3,
        "profile": "content-plan-v3",
        "difficulties": [],
        "before_you_read_evidence": [],
        "context_facts": [],
    }

    # 1. Whole-chapter analysis (1 LLM call -> 1 content_plan_from_response call)
    unit_of_work = two_block_book()
    reply_whole = analysis_reply(
        aliases=("b1", "b2"),
        before_you_read=[],
        content_plan=content_plan_payload,
    )
    client_whole = FakeLLMClient.always(reply_whole)
    scenario_whole, _ = make_analyze_chapter(unit_of_work, client_whole)
    scenario_whole._context_builder = ContextBuilder(
        content_plan_profile="content-plan-v3"
    )

    result_whole = await scenario_whole(command())
    assert result_whole.analysis.content_plan is not None
    assert result_whole.analysis.content_plan.version == 3
    assert parse_calls == 1

    # 2. Fragment-based analysis (2 fragments -> 2 content_plan_from_response calls)
    parse_calls = 0
    unit_of_work_frag = two_block_book()
    reply_frag = analysis_reply(
        aliases=("b1",),
        before_you_read=[],
        content_plan=content_plan_payload,
    )
    client_frag = FakeLLMClient.always(reply_frag)
    scenario_frag, _ = make_analyze_chapter(
        unit_of_work_frag, client_frag, max_fragment_blocks=1
    )
    scenario_frag._context_builder = ContextBuilder(
        content_plan_profile="content-plan-v3"
    )

    result_frag = await scenario_frag(command())
    assert result_frag.analysis.content_plan is not None
    assert result_frag.analysis.content_plan.version == 3
    assert parse_calls == 2


async def test_analyze_chapter_preserves_attempts_and_usage_on_truncated_fallback_and_split() -> None:
    """Truncated whole-chapter fallback and recursive fragment split preserve attempts and token usage, and _to_aliases replaces IDs in a single pass (P3.T1)."""
    from linguary.application.use_cases.analyze_chapter import _to_aliases

    section = make_analysis_section(
        texts=("Paragraph 1.", "Paragraph 2.", "Paragraph 3.", "Paragraph 4.")
    )
    unit_of_work = FakeUnitOfWork(document=make_analysis_document((section,)))
    client = FakeLLMClient.replying(
        (
            LLMResponseFormatError(
                "truncated whole chapter",
                truncated=True,
                usage=TokenUsage(prompt_tokens=100, completion_tokens=50),
            ),
            analysis_reply(
                aliases=("b1", "b2"),
                usage=TokenUsage(prompt_tokens=60, completion_tokens=30),
            ),
            LLMResponseFormatError(
                "truncated second fragment",
                truncated=True,
                usage=TokenUsage(prompt_tokens=70, completion_tokens=40),
            ),
            analysis_reply(
                aliases=("b1",),
                usage=TokenUsage(prompt_tokens=40, completion_tokens=20),
            ),
            analysis_reply(
                aliases=("b1",),
                usage=TokenUsage(prompt_tokens=45, completion_tokens=25),
            ),
        )
    )
    scenario, _ = make_analyze_chapter(unit_of_work, client)

    result = await scenario(command())

    assert client.call_count == 5
    assert result.attempts == 5
    assert result.usage == TokenUsage(prompt_tokens=315, completion_tokens=165)

    fake_context = SimpleNamespace(
        block_ids_by_alias={"b1": "block-1", "b2": "block-10"}
    )
    aliased = _to_aliases(
        fake_context,  # type: ignore[arg-type]
        "не покрывает блоки: ['block-10', 'block-1']",
    )
    assert aliased == "не покрывает блоки: ['b2', 'b1']"


def _staged_uow(tmp_path, document):
    from linguary.adapters.db.engine import create_database_engine
    from linguary.adapters.db.models import Base
    from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork

    engine = create_database_engine(tmp_path / "staged.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    with uow.transaction() as tx:
        tx.books.add(make_book_record())
        tx.documents.save(document)
    return engine, uow


def _staged_narrative_reply(
    aliases: tuple[str, ...] = ("b1",),
    *,
    participants: list[str] | None = None,
    facts: list[dict[str, object]] | None = None,
    summary: str = "Harry talks to Hermione.",
    scene_summary: str = "Гарри разговаривает с Гермионой.",
) -> FakeReply:
    return FakeReply.of_payload(
        {
            "translation_instructions": "Сохранять естественный тон.",
            "chapter_summary": summary,
            "glossary_candidates": [],
            "context_facts": list(facts or ()),
            "scenes": [
                {
                    "start_block_id": aliases[0],
                    "end_block_id": aliases[-1],
                    "summary": scene_summary,
                    "location": "Hallway",
                    "participants": participants or ["Harry"],
                    "visual_facts": [],
                    "visual_assumptions": [],
                }
            ],
        }
    )


def _staged_pedagogical_reply(
    aliases: tuple[str, ...] = ("b1",),
    *,
    summary: str = "Harry walked down the hall.",
    treatment: str = "TRANSLATE",
    before_you_read: list[dict[str, object]] | None = None,
    difficulties: list[dict[str, object]] | None = None,
    before_you_read_evidence: list[dict[str, object]] | None = None,
) -> FakeReply:
    return FakeReply.of_payload(
        {
            "treatment_plan": [
                {"source_block_id": alias, "treatment": treatment} for alias in aliases
            ],
            "before_you_read": list(before_you_read or ()),
            "difficulties": list(difficulties or ()),
            "before_you_read_evidence": list(before_you_read_evidence or ()),
            "reader_chapter_summary": summary,
        }
    )


async def test_staged_fragments_pass_prior_explained_topics_to_next_fragment(
    tmp_path,
) -> None:
    """Staged pedagogical fragments accumulate prior lemmas/grammar topics across both fresh and cached fragments."""
    from linguary.application.context_builder import snapshot_prompt_templates
    from linguary.application.retry_policy import RetryPolicy
    from linguary.application.use_cases.analyze_chapter import AnalyzeChapter
    from linguary.domain import LLMCallStage
    from analysis_fakes import FakeLanguageDetector

    section = make_analysis_section(
        section_id="section-1",
        title="Chapter 1",
        order=0,
        texts=(
            "Harry squinted at the sign because he used to put up with noise.",
            "Ron muttered softly near the door.",
            "Hermione nodded and walked inside.",
        ),
    )
    document = make_analysis_document((section,))
    engine, uow = _staged_uow(tmp_path, document)
    try:
        context_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            reader_level="a2",
            prompt_templates=snapshot_prompt_templates(
                source_language="en",
                target_language="ru",
                reader_level="a2",
                profile="content-plan-v3",
            ),
        )
        frag1_ped = _staged_pedagogical_reply(
            aliases=("b1",),
            treatment="GLOSSARY_ONLY",
            before_you_read=[
                {"expression": "put up with", "explanation": "мириться с чем-то"}
            ],
            before_you_read_evidence=[
                {
                    "difficulty_id": "d0",
                    "point_id": "p1",
                    "artifact_kind": "before_you_read.explanation",
                    "source_block_id": "b1",
                    "artifact_index": 0,
                    "body_excerpt": "мириться с чем-то",
                }
            ],
            difficulties=[
                {
                    "id": "d0",
                    "anchors": [{"block_id": "b1", "quote": "put up with"}],
                    "owner_block_id": "b1",
                    "kind": "idiom",
                    "priority": "useful",
                    "help_kind": "lexical_hint",
                    "required_points": [
                        {"id": "p1", "description": "Фразовый глагол put up with — мириться"}
                    ],
                },
                {
                    "id": "d1",
                    "anchors": [{"block_id": "b1", "quote": "squinted"}],
                    "owner_block_id": "b1",
                    "kind": "vocabulary",
                    "priority": "useful",
                    "help_kind": "lexical_hint",
                    "required_points": [
                        {"id": "p1", "description": "Значение глагола squinted — прищурился"}
                    ],
                },
                {
                    "id": "d2",
                    "anchors": [{"block_id": "b1", "quote": "used to"}],
                    "owner_block_id": "b1",
                    "kind": "grammar",
                    "priority": "critical",
                    "help_kind": "explanation",
                    "required_points": [
                        {
                            "id": "p1",
                            "description": "Конструкция used to для прошлых привычек",
                        }
                    ],
                },
            ],
        )
        frag2_ped = _staged_pedagogical_reply(
            aliases=("b1",),
            treatment="GLOSSARY_ONLY",
            difficulties=[
                {
                    "id": "d3",
                    "anchors": [{"block_id": "b1", "quote": "muttered"}],
                    "owner_block_id": "b1",
                    "kind": "vocabulary",
                    "priority": "useful",
                    "help_kind": "lexical_hint",
                    "required_points": [
                        {"id": "p1", "description": "Значение muttered — пробормотал"}
                    ],
                }
            ],
        )
        frag3_ped = _staged_pedagogical_reply(aliases=("b1",))

        # Run 1: narrative succeeds (3 fragments), pedagogical frag 1 succeeds and caches, frag 2 fails.
        first_client = FakeLLMClient(
            [
                _staged_narrative_reply(aliases=("b1",)),
                _staged_narrative_reply(aliases=("b1",)),
                _staged_narrative_reply(aliases=("b1",)),
                frag1_ped,
                LLMTransportError("temporary outage on fragment 2"),
            ]
        )
        first_scenario = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=first_client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            max_fragment_blocks=1,
            context_builder=context_builder,
            staged_analysis=True,
        )
        with pytest.raises(LLMTransportError, match="temporary outage"):
            await first_scenario(command())

        first_ped_requests = [
            req
            for req in first_client.requests
            if req.stage is LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL
        ]
        assert len(first_ped_requests) == 2
        assert "Уже объяснено в предыдущих фрагментах этой главы" not in first_ped_requests[0].input_text
        assert "Уже объяснено в предыдущих фрагментах этой главы" in first_ped_requests[1].input_text
        assert "put up with" in first_ped_requests[1].input_text
        assert "squinted" in first_ped_requests[1].input_text
        assert "used to" in first_ped_requests[1].input_text
        assert "Конструкция used to для прошлых привычек" in first_ped_requests[1].input_text

        # Run 2: narrative and pedagogical fragment 1 are reused from cache;
        # fragment 2 must STILL receive fragment 1's topics, and fragment 3 receives both 1 and 2.
        second_client = FakeLLMClient([frag2_ped, frag3_ped])
        second_scenario = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=second_client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            max_fragment_blocks=1,
            context_builder=context_builder,
            staged_analysis=True,
        )
        result = await second_scenario(command())
        assert result.analysis.is_complete
        assert len(second_client.requests) == 2
        assert all(
            req.stage is LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL
            for req in second_client.requests
        )
        frag2_input = second_client.requests[0].input_text
        assert "Уже объяснено в предыдущих фрагментах этой главы" in frag2_input
        assert "put up with" in frag2_input
        assert "squinted" in frag2_input
        assert "used to" in frag2_input

        frag3_input = second_client.requests[1].input_text
        assert "put up with" in frag3_input
        assert "squinted" in frag3_input
        assert "used to" in frag3_input
        assert "muttered" in frag3_input
    finally:
        engine.dispose()


async def test_analyze_chapter_passes_cumulative_words_to_sha_and_pedagogical_pass(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cumulative_words_before counts story words strictly before the chapter and flows to sha, fragments, and assemble."""
    from linguary.application.context_builder import snapshot_prompt_templates
    from linguary.application.retry_policy import RetryPolicy
    from linguary.application.use_cases.analyze_chapter import AnalyzeChapter
    from linguary.domain import LLMCallStage
    from analysis_fakes import FakeLanguageDetector

    front = make_analysis_section(
        section_id="section-title",
        title="Title Page",
        order=0,
        texts=("Harry Potter", "Rowling Edition"),
    )
    ch1_words = " ".join(["story"] * 12_000)
    ch1 = make_analysis_section(
        section_id="section-ch1",
        title="Chapter 1",
        order=1,
        texts=(ch1_words,),
    )
    ch2 = make_analysis_section(
        section_id="section-ch2",
        title="Chapter 2",
        order=2,
        texts=("Harry walked down the quiet street.",),
    )
    ch3 = make_analysis_section(
        section_id="section-ch3",
        title="Chapter 3",
        order=3,
        texts=(" ".join(["later"] * 20_000),),
    )
    document = make_analysis_document((front, ch1, ch2, ch3))
    engine, uow = _staged_uow(tmp_path, document)
    try:
        context_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            reader_level="a2",
            prompt_templates=snapshot_prompt_templates(
                source_language="en",
                target_language="ru",
                reader_level="a2",
                profile="content-plan-v3",
            ),
        )
        sha_words_seen: list[int] = []
        ped_words_seen: list[int] = []
        original_sha = context_builder.pedagogical_input_sha256
        original_ped = context_builder.for_chapter_pedagogical_analysis

        def spy_sha(*args, **kwargs):
            sha_words_seen.append(kwargs.get("cumulative_words_before", -1))
            return original_sha(*args, **kwargs)

        def spy_ped(*args, **kwargs):
            ped_words_seen.append(kwargs.get("cumulative_words_before", -1))
            return original_ped(*args, **kwargs)

        monkeypatch.setattr(context_builder, "pedagogical_input_sha256", spy_sha)
        monkeypatch.setattr(context_builder, "for_chapter_pedagogical_analysis", spy_ped)

        # Chapter 1: front matter is excluded -> cumulative_words_before == 0 (78–85%).
        ch1_client = FakeLLMClient(
            [_staged_narrative_reply(("b1",)), _staged_pedagogical_reply(("b1",))]
        )
        scenario = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=ch1_client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=context_builder,
            staged_analysis=True,
        )
        await scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-ch1"))
        assert sha_words_seen == [0]
        # 1 call inside pedagogical_input_sha256 + 1 in _run_staged_fragments + 1 in _assemble_staged
        assert ped_words_seen == [0, 0, 0]
        ch1_ped_req = next(
            r for r in ch1_client.requests if r.stage is LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL
        )
        assert "прочитано до этой главы: 0 слов" in ch1_ped_req.input_text
        assert "76–84%" in ch1_ped_req.input_text

        # Chapter 2: strictly before = 12,000 words from Chapter 1 (neither front matter nor Chapter 3).
        sha_words_seen.clear()
        ped_words_seen.clear()
        ch2_client = FakeLLMClient(
            [_staged_narrative_reply(("b1",)), _staged_pedagogical_reply(("b1",))]
        )
        scenario_ch2 = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=ch2_client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=context_builder,
            staged_analysis=True,
        )
        await scenario_ch2(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-ch2"))
        assert sha_words_seen == [12_000]
        assert ped_words_seen == [12_000, 12_000, 12_000]
        ch2_ped_req = next(
            r for r in ch2_client.requests if r.stage is LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL
        )
        assert "прочитано до этой главы: 12000 слов" in ch2_ped_req.input_text
        assert "68–76%" in ch2_ped_req.input_text

        # Growing Chapter 1 to 40,000 words changes pedagogical_input_sha256 -> recomputes only pedagogical pass.
        from linguary.adapters.db.models import DocumentBlockRow

        with uow.transaction() as tx:
            row = tx.documents._session.get(DocumentBlockRow, ch1.ordered_blocks[0].id)
            assert row is not None
            row.text = " ".join(["story"] * 40_000)
        sha_words_seen.clear()
        ped_words_seen.clear()
        ch2_recompute_client = FakeLLMClient([_staged_pedagogical_reply(("b1",))])
        scenario_ch2_recompute = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=ch2_recompute_client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=context_builder,
            staged_analysis=True,
        )
        await scenario_ch2_recompute(
            AnalyzeChapterCommand(book_id=BOOK_ID, section_id="section-ch2")
        )
        assert [r.stage for r in ch2_recompute_client.requests] == [
            LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL
        ]
        assert sha_words_seen == [40_000]
        assert ped_words_seen == [40_000, 40_000, 40_000]
        assert "58–66%" in ch2_recompute_client.requests[0].input_text
    finally:
        engine.dispose()


async def test_assemble_staged_passes_resolved_blocks_and_mandatory_facts_for_pronoun_speaker(
    tmp_path,
) -> None:
    """_assemble_staged passes resolved_blocks and mandatory_facts so unambiguous pronoun remarks resolve to explicit."""
    from linguary.application.context_builder import snapshot_prompt_templates
    from linguary.application.retry_policy import RetryPolicy
    from linguary.application.use_cases.analyze_chapter import AnalyzeChapter
    from linguary.domain.content_plan import Scene
    from linguary.application.llm_dto import (
        NarrativeAnalysisResponse,
        PedagogicalAnalysisResponse,
        QuotedContextFactResponse,
        QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from analysis_fakes import FakeLanguageDetector

    section = make_analysis_section(
        section_id="section-1",
        title="Chapter 1",
        order=0,
        texts=('"Don\'t go!" he said.',),
    )
    document = make_analysis_document((section,))
    block = section.ordered_blocks[0]
    engine, uow = _staged_uow(tmp_path, document)
    try:
        harry_decision = TermConcept(
            id="concept-harry",
            book_id=BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Harry",
            status=TermStatus.APPROVED,
            note="мужской род",
            variants=(
                TermVariant(
                    concept_id="concept-harry",
                    language=TARGET_LANGUAGE,
                    text="Гарри",
                    status=TermStatus.APPROVED,
                ),
            ),
        )
        hermione_decision = TermConcept(
            id="concept-hermione",
            book_id=BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Hermione",
            status=TermStatus.APPROVED,
            note="женский род",
            variants=(
                TermVariant(
                    concept_id="concept-hermione",
                    language=TARGET_LANGUAGE,
                    text="Гермиона",
                    status=TermStatus.APPROVED,
                ),
            ),
        )
        with uow.transaction() as tx:
            tx.glossary.save(harry_decision)
            tx.glossary.save(hermione_decision)

        context_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            reader_level="a2",
            prompt_templates=snapshot_prompt_templates(
                source_language="en",
                target_language="ru",
                reader_level="a2",
                profile="content-plan-v3",
            ),
        )
        scenario = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=FakeLLMClient([]),
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=context_builder,
            staged_analysis=True,
        )

        # Simulate a saved narrative pass whose pronoun speaker fact was stored as inferred.
        narrative = NarrativeAnalysisResponse(
            translation_instructions="Keep a natural tone.",
            chapter_summary="Harry tells Hermione not to go.",
            glossary_candidates=(),
            context_facts=(
                QuotedContextFactResponse(
                    id="f1",
                    kind="speaker",
                    anchors=(
                        QuotedSourceAnchorResponse(
                            block_id=block.id, quote="he said", start=12, end=19
                        ),
                    ),
                    subject_anchor=QuotedSourceAnchorResponse(
                        block_id=block.id, quote="Don't go!", start=1, end=10
                    ),
                    value="Harry",
                    certainty="inferred",
                ),
            ),
            scenes=(),
        )
        pedagogical = PedagogicalAnalysisResponse(
            treatment_plan=(
                TreatmentPlanItemResponse(
                    source_block_id=block.id, treatment=BlockTreatment.TRANSLATE
                ),
            ),
            before_you_read=(),
            difficulties=(),
            before_you_read_evidence=(),
            reader_chapter_summary="Harry spoke to Hermione.",
        )
        scene = Scene(
            id="s1",
            order=0,
            start_block_id=block.id,
            end_block_id=block.id,
            summary="Harry speaks to Hermione.",
            location="Hallway",
            participants=("Harry", "Hermione"),
        )

        analysis = scenario._assemble_staged(
            narrative,
            pedagogical,
            (scene,),
            document,
            section,
            (),
            (harry_decision, hermione_decision),
        )
        assert analysis.content_plan is not None
        speaker_facts = [
            f for f in analysis.content_plan.context_facts if f.kind == "speaker"
        ]
        assert len(speaker_facts) == 1
        assert speaker_facts[0].value == "Harry"
        assert speaker_facts[0].certainty == "explicit"
    finally:
        engine.dispose()


async def test_meaningful_part_divider_extracts_candidates_in_prewave_and_mid_book_leaving_bare_dividers_zero_call(
    tmp_path,
) -> None:
    """Meaningful part dividers extract glossary candidates in staged/single-pass, prewave, and mid-book, while bare dividers stay zero-call."""
    import json
    from linguary.application.context_builder import snapshot_prompt_templates
    from linguary.application.retry_policy import RetryPolicy
    from linguary.application.use_cases.analyze_chapter import AnalyzeChapter
    from linguary.domain import AnalysisPassKind, LLMCallStage
    from analysis_fakes import FakeLanguageDetector

    titlepage = make_analysis_section(
        section_id="titlepage",
        title="Title Page",
        order=0,
        texts=("Everlost",),
    )
    bare_divider = make_analysis_section(
        section_id="part-bare",
        title="PART I",
        order=1,
        blocks=(
            make_analysis_block(
                section_id="part-bare", order=0, text="PART I", type=BlockType.HEADING
            ),
        ),
    )
    part1 = make_analysis_section(
        section_id="part-1",
        title="PART ONE",
        order=2,
        blocks=(
            make_analysis_block(
                section_id="part-1", order=0, text="PART ONE", type=BlockType.HEADING
            ),
            make_analysis_block(
                section_id="part-1", order=1, text="Afterlights", type=BlockType.HEADING
            ),
        ),
    )
    ch1 = make_analysis_section(
        section_id="section-1",
        title="Chapter 1",
        order=3,
        texts=("Nick met the Afterlights near Duskmere.",),
    )
    part2 = make_analysis_section(
        section_id="part-2",
        title="PART TWO",
        order=4,
        blocks=(
            make_analysis_block(
                section_id="part-2", order=0, text="PART TWO", type=BlockType.PARAGRAPH
            ),
            make_analysis_block(
                section_id="part-2", order=1, text="Skinjackers", type=BlockType.PARAGRAPH
            ),
        ),
    )
    ch2 = make_analysis_section(
        section_id="section-2",
        title="Chapter 2",
        order=5,
        texts=("Afterlights feared the Skinjackers outside Duskmere.",),
    )
    document = make_analysis_document((titlepage, bare_divider, part1, ch1, part2, ch2))
    assert document.is_front_matter(bare_divider) is True
    assert document.has_meaningful_part_title(bare_divider) is False
    assert document.is_front_matter(part1) is True
    assert document.has_meaningful_part_title(part1) is True
    assert document.is_front_matter(part2) is True
    assert document.has_meaningful_part_title(part2) is True

    # 1. Staged mode: bare divider = 0 calls; meaningful divider = NARRATIVE only, cached, READ_AS_IS, clean fields
    engine, uow = _staged_uow(tmp_path, document)
    try:
        context_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            reader_level="a2",
            prompt_templates=snapshot_prompt_templates(
                source_language="en",
                target_language="ru",
                reader_level="a2",
                profile="content-plan-v3",
            ),
        )
        part1_narrative_reply = FakeReply(
            content=json.dumps(
                {
                    "translation_instructions": "Part divider note that should be cleared.",
                    "chapter_summary": "PART ONE: Afterlights.",
                    "glossary_candidates": [
                        {
                            "source_text": "Afterlights",
                            "type": "term",
                            "suggested_translation": "Послесветы",
                            "confidence": 0.93,
                            "model_flagged_review": True,
                            "note": "неологизм",
                            "description": "Дети, застрявшие между мирами.",
                        }
                    ],
                    "context_facts": [],
                    "scenes": [],
                },
                ensure_ascii=False,
            )
        )
        staged_client = FakeLLMClient([part1_narrative_reply])
        staged_scenario = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=staged_client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=context_builder,
            staged_analysis=True,
        )

        bare_res = await staged_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-bare"))
        assert bare_res.attempts == 0
        assert staged_client.call_count == 0
        assert bare_res.analysis.glossary_candidates == ()

        part1_res = await staged_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-1"))
        assert part1_res.attempts == 1
        assert [r.stage for r in staged_client.requests] == [LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE]
        assert [c.source_text for c in part1_res.analysis.glossary_candidates] == ["Afterlights"]
        assert part1_res.analysis.glossary_candidates[0].suggested_translation == "Послесветы"
        assert part1_res.analysis.scenes == ()
        assert part1_res.analysis.chapter_summary == ""
        assert part1_res.analysis.translation_instructions == ""
        assert part1_res.analysis.before_you_read == ()
        assert [
            item.treatment for item in part1_res.analysis.treatment_plan.items
        ] == [BlockTreatment.READ_AS_IS, BlockTreatment.GLOSSARY_ONLY]
        with uow.transaction() as tx:
            assert tx.analyses.get_pass(BOOK_ID, "part-1", AnalysisPassKind.NARRATIVE) is not None
            assert tx.analyses.get_pass(BOOK_ID, "part-1", AnalysisPassKind.PEDAGOGICAL) is None

        # Cached re-run of meaningful part divider makes 0 LLM calls.
        rerun_client = FakeLLMClient([])
        rerun_scenario = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=rerun_client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=context_builder,
            staged_analysis=True,
        )
        cached_res = await rerun_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-1"))
        assert cached_res.attempts == 0
        assert rerun_client.call_count == 0
        assert [c.source_text for c in cached_res.analysis.glossary_candidates] == ["Afterlights"]
    finally:
        engine.dispose()

    # 2. Single-pass mode (A2): skips validate_a2_summary & BYR/note quotas, keeps glossary_candidates, clears narrative/BYR fields.
    uow_single = FakeUnitOfWork(document=document, book=make_book_record())
    single_reply = analysis_reply(
        aliases=("b1", "b2"),
        chapter_summary="Недопустимый русский пересказ для A2.",
        candidates=[
            {
                "source_text": "Afterlights",
                "type": "term",
                "suggested_translation": "Послесветы",
                "confidence": 0.92,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    single_client = FakeLLMClient([single_reply])
    single_scenario, _ = make_analyze_chapter(uow_single, single_client, reader_level="a2")
    single_res = await single_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-1"))
    assert single_res.attempts == 1
    assert [c.source_text for c in single_res.analysis.glossary_candidates] == ["Afterlights"]
    assert single_res.analysis.chapter_summary == ""
    assert single_res.analysis.translation_instructions == ""
    assert single_res.analysis.before_you_read == ()
    assert [
        item.treatment for item in single_res.analysis.treatment_plan.items
    ] == [BlockTreatment.READ_AS_IS, BlockTreatment.GLOSSARY_ONLY]

    # 3. Prewave under seed_first_chapter=True + parallel_batch:
    # Wave 0 = [part-1]; Wave 1 = [titlepage, part-bare, section-1]; Wave 2 = [part-2, section-2].
    uow_wave = FakeUnitOfWork(document=document, book=make_book_record())
    conditions = SimpleNamespace(
        id="cond-prewave",
        payload={"checks": {"seed_first_chapter": True, "sequential_analysis": False}},
    )
    uow_wave.work = SimpleNamespace(latest_conditions=lambda _: conditions)  # type: ignore[attr-defined]
    reply_part1 = analysis_reply(
        aliases=("b1", "b2"),
        before_you_read=[],
        candidates=[
            {
                "source_text": "Afterlights",
                "type": "term",
                "suggested_translation": "Послесветы",
                "confidence": 0.92,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    reply_ch1 = analysis_reply(
        aliases=("b1",),
        before_you_read=[],
        candidates=[
            {
                "source_text": "Duskmere",
                "type": "place",
                "suggested_translation": "Даскмер",
                "confidence": 0.91,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    reply_part2 = analysis_reply(
        aliases=("b1", "b2"),
        before_you_read=[],
        candidates=[
            {
                "source_text": "Skinjackers",
                "type": "term",
                "suggested_translation": "Оборотни",
                "confidence": 0.9,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    reply_ch2 = analysis_reply(aliases=("b1",), before_you_read=[], candidates=[])
    wave_client = FakeLLMClient([reply_part1, reply_ch1, reply_part2, reply_ch2])
    wave_analyze, _ = make_analyze_chapter(uow_wave, wave_client)
    wave_analyze._max_concurrency = 2
    wave_queue = FakeTaskQueue()
    sequence = ChapterAnalysisSequence(
        unit_of_work=uow_wave,  # type: ignore[arg-type]
        queue=wave_queue,  # type: ignore[arg-type]
        analyze_chapter=wave_analyze,
        seed_first_chapter=True,
        sequential_analysis=False,
    )

    await sequence.start(BOOK_ID)
    assert [t.scope_id for t in wave_queue.tasks] == ["part-1"]

    t_part1 = await wave_queue.claim_next_pending()
    assert t_part1 is not None and t_part1.scope_id == "part-1"
    await sequence.run_task(t_part1)
    await wave_queue.save(t_part1.succeed())
    assert [t.scope_id for t in wave_queue.tasks] == ["part-1", "titlepage", "part-bare", "section-1"]

    for expected in ("titlepage", "part-bare"):
        t_fm = await wave_queue.claim_next_pending()
        assert t_fm is not None and t_fm.scope_id == expected
        await sequence.run_task(t_fm)
        await wave_queue.save(t_fm.succeed())
    # Neither bare front matter nor bare part divider releases Wave 2 or calls LLM.
    assert wave_client.call_count == 1
    assert [t.scope_id for t in wave_queue.tasks] == ["part-1", "titlepage", "part-bare", "section-1"]

    t_ch1 = await wave_queue.claim_next_pending()
    assert t_ch1 is not None and t_ch1.scope_id == "section-1"
    await sequence.run_task(t_ch1)
    await wave_queue.save(t_ch1.succeed())
    assert [t.scope_id for t in wave_queue.tasks] == [
        "part-1",
        "titlepage",
        "part-bare",
        "section-1",
        "part-2",
        "section-2",
    ]
    # Chapter 1 received Afterlights from prewave part-1.
    assert "Послесветы" in wave_client.requests[1].input_text

    for expected in ("part-2", "section-2"):
        t_next = await wave_queue.claim_next_pending()
        assert t_next is not None and t_next.scope_id == expected
        await sequence.run_task(t_next)
        await wave_queue.save(t_next.succeed())
    # Wave 2 chapter 2 received both prewave Afterlights and seed chapter Duskmere.
    assert "Послесветы" in wave_client.requests[3].input_text
    assert "Даскмер" in wave_client.requests[3].input_text

    # 4. Sequential run: mid-book part-2 candidates flow into section-2.
    uow_seq = FakeUnitOfWork(document=document, book=make_book_record())
    seq_client = FakeLLMClient([reply_part1, reply_ch1, reply_part2, reply_ch2])
    seq_analyze, _ = make_analyze_chapter(uow_seq, seq_client)
    for sec_id in ("titlepage", "part-bare", "part-1", "section-1", "part-2", "section-2"):
        await seq_analyze(AnalyzeChapterCommand(book_id=BOOK_ID, section_id=sec_id))
    assert seq_client.call_count == 4
    assert "Послесветы" in seq_client.requests[1].input_text
    assert "Оборотни" in seq_client.requests[3].input_text


async def test_part_divider_treatments_matrix_for_a2_b2_and_english_help() -> None:
    """_analyze_part_divider assigns READ_AS_IS/GLOSSARY_ONLY/TRANSLATE per english_help, reader_level, word count, and candidates (P7.T2)."""
    short_part = make_analysis_section(
        section_id="part-short",
        title="PART ONE",
        order=0,
        texts=("PART ONE", "Afterlights"),
    )
    long_part = make_analysis_section(
        section_id="part-long",
        title="PART TWO",
        order=1,
        texts=("PART TWO", "Mary, Queen of Snots"),
    )
    ch1 = make_analysis_section(
        section_id="section-1",
        title="Chapter 1",
        order=2,
        texts=("Story text.",),
    )
    document = make_analysis_document((short_part, long_part, ch1))

    cand_reply = analysis_reply(
        aliases=("b1", "b2"),
        candidates=[
            {
                "source_text": "Afterlights",
                "type": "term",
                "suggested_translation": "Послесветы",
                "confidence": 0.9,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    empty_reply = analysis_reply(aliases=("b1", "b2"), candidates=[])

    # 1. english_help=True -> all READ_AS_IS even for A2 + candidates + >3 words.
    from analysis_fakes import FakeLanguageDetector
    from linguary.application.context_builder import snapshot_prompt_templates
    from linguary.application.retry_policy import RetryPolicy
    from linguary.application.use_cases.analyze_chapter import AnalyzeChapter

    cand_reply_v3 = analysis_reply(
        aliases=("b1", "b2"),
        candidates=[
            {
                "source_text": "Afterlights",
                "type": "term",
                "suggested_translation": "Послесветы",
                "confidence": 0.9,
                "model_flagged_review": False,
                "note": None,
            }
        ],
        content_plan={"difficulties": [], "context_facts": [], "before_you_read_evidence": []},
    )
    uow_en = FakeUnitOfWork(document=document, book=make_book_record())
    en_scenario = AnalyzeChapter(
        unit_of_work=uow_en,  # type: ignore[arg-type]
        llm_client=FakeLLMClient([cand_reply_v3, cand_reply_v3]),
        language_detector=FakeLanguageDetector(),
        retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
        context_builder=ContextBuilder(
            content_plan_profile="content-plan-v3",
            reader_level="a2",
            prompt_templates=snapshot_prompt_templates(
                source_language="en",
                target_language="ru",
                reader_level="a2",
                profile="content-plan-v3",
                english_help=True,
            ),
        ),
    )
    en_short = await en_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-short"))
    en_long = await en_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-long"))
    assert [i.treatment for i in en_short.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
    ]
    assert [i.treatment for i in en_long.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
    ]

    # 2. A2 without english_help: <=3 words -> GLOSSARY_ONLY (even without candidates); >3 words -> TRANSLATE.
    uow_a2 = FakeUnitOfWork(document=document, book=make_book_record())
    a2_scenario, _ = make_analyze_chapter(
        uow_a2, FakeLLMClient([empty_reply, empty_reply]), reader_level="a2"
    )
    a2_short = await a2_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-short"))
    a2_long = await a2_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-long"))
    assert [i.treatment for i in a2_short.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.GLOSSARY_ONLY,
    ]
    assert [i.treatment for i in a2_long.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.TRANSLATE,
    ]

    # 3. B2 without english_help: candidates -> GLOSSARY_ONLY; no candidates -> READ_AS_IS.
    uow_b2 = FakeUnitOfWork(document=document, book=make_book_record())
    b2_scenario, _ = make_analyze_chapter(
        uow_b2, FakeLLMClient([cand_reply, empty_reply]), reader_level="b2"
    )
    b2_with_cand = await b2_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-short"))
    b2_no_cand = await b2_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-long"))
    assert [i.treatment for i in b2_with_cand.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.GLOSSARY_ONLY,
    ]
    assert [i.treatment for i in b2_no_cand.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
    ]


async def test_single_pass_fragment_findings_merges_candidates_deterministically() -> None:
    """_merge_fragment_candidates merges deterministically and _analyze_by_fragments passes candidates to later fragments."""
    from linguary.application.llm_dto import GlossaryCandidateResponse
    from linguary.application.use_cases.analyze_chapter import _merge_fragment_candidates
    from linguary.domain.name_translation import NameTranslationAssessment, NameTranslationMethod

    a_sound = NameTranslationAssessment(
        opaque_name=True,
        applied_method=NameTranslationMethod.SOUND,
        eligible_without_review=True,
        review_reasons=(),
        rationale="Звуковая передача.",
    )
    a_meaning = NameTranslationAssessment(
        opaque_name=False,
        applied_method=NameTranslationMethod.MEANING,
        eligible_without_review=True,
        review_reasons=(),
        rationale="Смысловая передача.",
    )
    part1_cands = (
        GlossaryCandidateResponse(
            source_text="Everlost",
            type=ConceptType.PLACE,
            suggested_translation="Эверлост",
            confidence=0.8,
            model_flagged_review=False,
            note="короткая заметка",
            description="Мир между жизнью и смертью.",
            name_translation_assessment=a_sound,
        ),
        GlossaryCandidateResponse(
            source_text="Nick",
            type=ConceptType.PERSON,
            suggested_translation="Ник",
            confidence=0.95,
            model_flagged_review=False,
            note="мальчик",
            description="Главный герой.",
        ),
    )
    part2_cands = (
        GlossaryCandidateResponse(
            source_text="everlost",
            type=ConceptType.PLACE,
            suggested_translation="Вечноземье",
            confidence=0.8,  # tie -> later fragment wins for translation & assessment
            model_flagged_review=False,
            note="",  # empty must not erase filled note
            description="",  # empty must not erase filled description
            name_translation_assessment=a_meaning,
        ),
        GlossaryCandidateResponse(
            source_text="Nick",
            type=ConceptType.PERSON,
            suggested_translation="Николай",
            confidence=0.6,  # lower confidence -> keeps Ник, but longer note survives
            model_flagged_review=False,
            note="мальчик с шоколадом на лице",
            description="",
        ),
        GlossaryCandidateResponse(
            source_text="Allie",
            type=ConceptType.PERSON,
            suggested_translation="Элли",
            confidence=0.9,
            model_flagged_review=False,
        ),
    )
    merged = _merge_fragment_candidates((part1_cands, part2_cands))
    assert [c.source_text.casefold() for c in merged] == ["everlost", "nick", "allie"]
    assert merged[0].suggested_translation == "Вечноземье"
    assert merged[0].name_translation_assessment == a_meaning
    assert merged[0].note == "короткая заметка"
    assert merged[0].description == "Мир между жизнью и смертью."
    assert merged[1].suggested_translation == "Ник"
    assert merged[1].note == "мальчик с шоколадом на лице"
    assert merged[1].description == "Главный герой."

    # End-to-end _analyze_by_fragments passes fragment 1 candidates to fragment 2 input.
    section = make_analysis_section(texts=("Everlost appears here.", "Everlost returns here."))
    uow = FakeUnitOfWork(document=make_analysis_document((section,)))
    client = FakeLLMClient.replying(
        (
            analysis_reply(
                aliases=("b1",),
                candidates=[
                    {
                        "source_text": "Everlost",
                        "type": "place",
                        "suggested_translation": "Вечноземье",
                        "confidence": 0.9,
                        "model_flagged_review": False,
                        "note": "мир между мирами",
                    }
                ],
            ),
            analysis_reply(aliases=("b1",), candidates=[]),
        )
    )
    scenario, _ = make_analyze_chapter(uow, client, max_fragment_blocks=1)
    await scenario(command())
    assert len(client.requests) == 2
    assert "Кандидаты глоссария из предыдущих частей этой главы:" in client.requests[1].input_text
    assert "Everlost [place] -> Вечноземье" in client.requests[1].input_text


async def test_part_divider_a2_simple_subtitle_without_candidates_stays_read_as_is() -> None:
    """On A2, a <=3 word part subtitle without candidates gets GLOSSARY_ONLY only if it has non-core A2 words."""
    part_one = make_analysis_section(
        section_id="part-one",
        title="PART ONE",
        order=0,
        texts=("PART ONE", "Afterlights"),
    )
    part_two = make_analysis_section(
        section_id="part-two",
        title="PART TWO",
        order=1,
        texts=("PART TWO", "In the Forest"),
    )
    ch1 = make_analysis_section(
        section_id="section-1",
        title="Chapter 1",
        order=2,
        texts=("Story text.",),
    )
    document = make_analysis_document((part_one, part_two, ch1))

    empty_reply = analysis_reply(aliases=("b1", "b2"), candidates=[])
    cand_reply = analysis_reply(
        aliases=("b1", "b2"),
        candidates=[
            {
                "source_text": "Forest",
                "type": "place",
                "suggested_translation": "Лес",
                "confidence": 0.9,
                "model_flagged_review": False,
                "note": None,
            }
        ],
    )
    uow = FakeUnitOfWork(document=document, book=make_book_record())
    a2_scenario, _ = make_analyze_chapter(
        uow, FakeLLMClient([empty_reply, empty_reply, cand_reply]), reader_level="a2"
    )

    res_one = await a2_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-one"))
    assert [i.treatment for i in res_one.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.GLOSSARY_ONLY,
    ]

    res_two_no_cand = await a2_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-two"))
    assert [i.treatment for i in res_two_no_cand.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
    ]

    res_two_with_cand = await a2_scenario(AnalyzeChapterCommand(book_id=BOOK_ID, section_id="part-two"))
    assert [i.treatment for i in res_two_with_cand.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.GLOSSARY_ONLY,
    ]



