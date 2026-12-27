"""Unit tests for stable fragment cache keys, prompt bounds, A2 summary reuse, and source_dialect wiring."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from analysis_fakes import (
    BOOK_ID,
    FakeLanguageDetector,
    make_analysis_document,
    make_analysis_section,
    make_book_record,
)

from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.models import Base
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.application.analysis_merge import FragmentAnalysis, select_staged_a2_summary
from linguary.application.book_conditions import BookConditionsService
from linguary.application.context_builder import (
    ContextBuilder,
    _fragment_findings_candidates,
    snapshot_prompt_templates,
)
from linguary.application.llm_dto import GlossaryCandidateResponse
from linguary.application.ports.llm import LLMTransportError
from linguary.application.retry_policy import RetryPolicy
from linguary.application.use_cases.analyze_chapter import (
    AnalyzeChapter,
    AnalyzeChapterCommand,
    DEFAULT_MAX_FINDINGS_CANDIDATES_BYTES,
    DEFAULT_MAX_PRIOR_FRAGMENT_TOPICS,
    DEFAULT_MAX_PRIOR_TOPICS_BYTES,
    _compact_fragment_candidates,
    _fragment_input_sha,
    _prior_explained_topics,
)
from linguary.composition.book_runtime import conditions_payload
from linguary.composition.container import _context_builder
from linguary.domain import (
    AnalysisPassKind,
    BlockTreatment,
    ChapterAnalysis,
    ConceptType,
    GlossaryCandidate,
    GlossarySnapshot,
    LLMCallStage,
    TranslationUnit,
    TranslationUnitItem,
    TreatmentPlan,
    TreatmentPlanItem,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import (
    ContentPlan,
    Difficulty,
    RequiredPoint,
    SourceAnchor,
)

NARRATIVE = LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE
PEDAGOGICAL = LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL
COMMAND = AnalyzeChapterCommand(BOOK_ID, "section-1")


def _nar_reply(
    aliases: tuple[str, ...] = ("b1",),
    *,
    summary: str = "Holmes opens the door.",
    candidates: list[dict[str, object]] | None = None,
) -> FakeReply:
    return FakeReply.of_payload(
        dict(
            translation_instructions="Сохранять голос автора.",
            chapter_summary=summary,
            glossary_candidates=candidates or [],
            context_facts=[],
            scenes=[
                dict(
                    start_block_id=aliases[0],
                    end_block_id=aliases[-1],
                    summary="Холмс входит в комнату.",
                    location="Baker Street",
                    participants=["Holmes"],
                    visual_facts=[],
                    visual_assumptions=[],
                )
            ],
        )
    )


def _ped_reply(
    aliases: tuple[str, ...] = ("b1",),
    *,
    summary: str | None = None,
) -> FakeReply:
    payload: dict[str, object] = dict(
        treatment_plan=[
            dict(source_block_id=alias, treatment="READ_AS_IS") for alias in aliases
        ],
        before_you_read=[],
        difficulties=[],
        before_you_read_evidence=[],
    )
    if summary is not None:
        payload["reader_chapter_summary"] = summary
    return FakeReply.of_payload(payload)


def _builder(level: str = "b2", *, english_help: bool = False, **kwargs) -> ContextBuilder:
    return ContextBuilder(
        content_plan_profile="content-plan-v3",
        reader_level=level,
        prompt_templates=snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level=level,
            profile="content-plan-v3",
            english_help=english_help,
        ),
        **kwargs,
    )


def _scenario(uow, client, *, context=None, max_fragment_blocks: int = 1, **kwargs) -> AnalyzeChapter:
    return AnalyzeChapter(
        unit_of_work=uow,
        llm_client=client,
        language_detector=FakeLanguageDetector(),
        retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=0.8,
        max_fragment_blocks=max_fragment_blocks,
        context_builder=context or _builder(),
        staged_analysis=True,
        **kwargs,
    )


async def test_fragment_1_cache_hit_when_fragment_2_candidates_change(tmp_path) -> None:
    """Fragment 1 stays cached when a new accumulated candidate only affects fragment 2."""
    engine = create_database_engine(tmp_path / "frag_cache.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        ch1 = make_analysis_section(
            section_id="section-0",
            title="Chapter 1",
            order=0,
            texts=("Opening chapter text.",),
        )
        ch2 = make_analysis_section(
            section_id="section-1",
            title="Chapter 2",
            order=1,
            texts=(
                "Holmes examined the dusty letter by the fire.",
                "Lestrade walked into the Quiet Clocktower hall.",
            ),
        )
        document = make_analysis_document((ch1, ch2))
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(document)

        # Run 1: fragment 1 narrative succeeds and is cached; fragment 2 fails with transport error.
        first_client = FakeLLMClient(
            [
                _nar_reply(("b1",), summary="Holmes examined the dusty letter."),
                LLMTransportError("temporary outage on fragment 2"),
            ]
        )
        with pytest.raises(LLMTransportError, match="temporary outage"):
            await _scenario(uow, first_client, max_fragment_blocks=1)(COMMAND)
        assert len(first_client.requests) == 2

        # Between retries, an earlier chapter completes and adds a glossary candidate matching ONLY fragment 2.
        ch1_analysis = ChapterAnalysis.create(
            id="analysis-ch1",
            section_id=ch1.id,
            glossary_candidates=(
                GlossaryCandidate.create(
                    id="cand-clocktower",
                    analysis_id="analysis-ch1",
                    source_text="Clocktower",
                    type=ConceptType.PLACE,
                    suggested_translation="Часовая башня",
                    confidence=0.95,
                    model_flagged_review=False,
                    confidence_threshold=0.8,
                    note="башня в центре города",
                ),
            ),
            translation_instructions="Сохранять голос автора.",
            chapter_summary="Opening summary.",
            treatment_plan=TreatmentPlan(
                section_id=ch1.id,
                items=(
                    TreatmentPlanItem(
                        block_id=ch1.blocks[0].id,
                        treatment=BlockTreatment.READ_AS_IS,
                    ),
                ),
            ),
            expected_block_ids=(ch1.blocks[0].id,),
        )
        with uow.transaction() as tx:
            tx.analyses.save(BOOK_ID, ch1_analysis)

        # Run 2: chapter_input_sha256 changed, but fragment 1 prompt did NOT change -> 0 LLM calls for fragment 1!
        second_client = FakeLLMClient(
            [
                _nar_reply(("b1",), summary="Holmes examined the letter and met Lestrade."),
                _ped_reply(("b1",)),
                _ped_reply(("b1",)),
            ]
        )
        result = await _scenario(uow, second_client, max_fragment_blocks=1)(COMMAND)
        assert result.analysis.is_complete
        nar_requests = [r for r in second_client.requests if r.stage is NARRATIVE]
        assert len(nar_requests) == 1
        assert "Фрагмент главы: 2-й из 2." in nar_requests[0].input_text
        assert "Clocktower" in nar_requests[0].input_text
        assert "Lestrade" in nar_requests[0].input_text
        assert "Holmes examined the dusty letter by the fire." not in nar_requests[0].input_text
    finally:
        engine.dispose()


async def test_fragment_cache_invalidates_when_model_dependencies_change(tmp_path) -> None:
    """Changing model_dependencies invalidates _fragment_input_sha and cached fragment passes."""
    sha_a = _fragment_input_sha(
        pass_kind=AnalysisPassKind.NARRATIVE,
        scope_key="b1:b1",
        source_language="en",
        target_language="ru",
        name_translation_policy=None,
        model_dependencies={"model": "model-a"},
        instructions="inst",
        input_text="Фрагмент главы: 1-й из 2. Остальные фрагменты главы тебе не показаны.\ntext",
        contract_version=1,
        before_you_read_limit=0,
        language_notes_per_chapter=0,
    )
    sha_b = _fragment_input_sha(
        pass_kind=AnalysisPassKind.NARRATIVE,
        scope_key="b1:b1",
        source_language="en",
        target_language="ru",
        name_translation_policy=None,
        model_dependencies={"model": "model-b"},
        instructions="inst",
        input_text="Фрагмент главы: 1-й из 2. Остальные фрагменты главы тебе не показаны.\ntext",
        contract_version=1,
        before_you_read_limit=0,
        language_notes_per_chapter=0,
    )
    assert sha_a != sha_b

    engine = create_database_engine(tmp_path / "frag_model_dep.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        section = make_analysis_section(
            section_id="section-1",
            title="Chapter 1",
            order=0,
            texts=("Holmes opens the door.", "Watson pours the tea."),
        )
        document = make_analysis_document((section,))
        cond_a = BookConditions(
            id=str(uuid4()),
            book_id=BOOK_ID,
            revision=1,
            payload={
                "schema_version": 1,
                "versions": {"runtime": 1, "context_builder": 7, "validators": 3, "schemas": 5, "prompts": 9},
                "models": {"analysis": "model-a"},
                "llm_parameters": {"model": "model-a"},
                "route": {"provider": "fake", "base_url": ""},
            },
            created_at=datetime.now(UTC),
        )
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(document)
            tx.work.add_conditions(cond_a)

        first_client = FakeLLMClient(
            [
                _nar_reply(("b1",)),
                LLMTransportError("fail frag 2"),
            ]
        )
        with pytest.raises(LLMTransportError):
            await _scenario(uow, first_client, max_fragment_blocks=1, conditions_id=cond_a.id)(COMMAND)
        assert len(first_client.requests) == 2

        cond_b = BookConditions(
            id=str(uuid4()),
            book_id=BOOK_ID,
            revision=2,
            payload={
                "schema_version": 1,
                "versions": {"runtime": 1, "context_builder": 7, "validators": 3, "schemas": 5, "prompts": 9},
                "models": {"analysis": "model-b"},
                "llm_parameters": {"model": "model-b"},
                "route": {"provider": "fake", "base_url": ""},
            },
            created_at=datetime.now(UTC),
        )
        with uow.transaction() as tx:
            tx.work.add_conditions(cond_b)

        second_client = FakeLLMClient(
            [
                _nar_reply(("b1",)),
                _nar_reply(("b1",)),
                _ped_reply(("b1",)),
                _ped_reply(("b1",)),
            ]
        )
        result = await _scenario(
            uow, second_client, max_fragment_blocks=1, conditions_id=cond_b.id
        )(COMMAND)
        assert result.analysis.is_complete
        nar_requests = [r for r in second_client.requests if r.stage is NARRATIVE]
        # Model changed -> fragment 1 cache MUST miss and both fragments run.
        assert len(nar_requests) == 2
    finally:
        engine.dispose()


def test_prior_explained_topics_bounded_and_prioritizes_current_fragment() -> None:
    """_prior_explained_topics enforces <= 60 topics, <= 4000 bytes, <= 20 grammar, and puts matching lemmas first."""
    difficulties: list[Difficulty] = []
    # 220 lexical difficulties + 30 grammar difficulties = 250 topics total.
    for idx in range(220):
        quote = f"wordterm{idx:03d}" if idx not in (5, 17, 42) else {
            5: "squinted",
            17: "burnished",
            42: "muttered",
        }[idx]
        difficulties.append(
            Difficulty(
                id=f"d-lex-{idx}",
                anchors=(SourceAnchor(block_id="b1", quote=quote, start=0, end=len(quote)),),
                owner_block_id="b1",
                kind="vocabulary",
                priority="useful",
                help_kind="lexical_hint",
                required_points=(RequiredPoint(id="p1", description="значение слова"),),
            )
        )
    for idx in range(30):
        gram_quote = f"gramquote{idx:02d}"
        difficulties.append(
            Difficulty(
                id=f"d-gr-{idx}",
                anchors=(SourceAnchor(block_id="b1", quote=gram_quote, start=0, end=len(gram_quote)),),
                owner_block_id="b1",
                kind="grammar",
                priority="useful",
                help_kind="explanation",
                required_points=(
                    RequiredPoint(
                        id="p1",
                        description=f"Грамматический оборот номер {idx:02d} для проверки лимита байтов и тем.",
                    ),
                ),
            )
        )
    part = FragmentAnalysis(
        order=0,
        glossary_candidates=(),
        translation_instructions="",
        chapter_summary="",
        before_you_read=(),
        treatments=(),
        content_plan=ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=tuple(difficulties),
            before_you_read_evidence=(),
            context_facts=(),
        ),
    )

    fragment_text = "He was squinting at the burnished brass lantern and muttering quietly."
    topics = _prior_explained_topics((part,), fragment_text=fragment_text)

    assert len(topics) <= DEFAULT_MAX_PRIOR_FRAGMENT_TOPICS
    rendered = "\n".join(f"- {topic}" for topic in topics)
    assert len(rendered.encode("utf-8")) <= DEFAULT_MAX_PRIOR_TOPICS_BYTES

    # Matching lemmas from fragment_text MUST appear first.
    assert set(topics[:3]) == {"squinted", "burnished", "muttered"}

    # Grammar topics capped at <= 20 unique most recent items.
    grammar_topics = [topic for topic in topics if topic.startswith("grammar:")]
    assert len(grammar_topics) <= 20
    assert any("gramquote29" in topic for topic in grammar_topics)
    assert not any("gramquote00" in topic for topic in grammar_topics)


def test_compact_fragment_candidates_respects_byte_budget() -> None:
    """_compact_fragment_candidates keeps serialized FragmentFindings.candidates <= 6000 bytes."""
    long_note = "Длинная заметка про персонажа и его грамматический род " * 6
    long_desc = "Очень подробное энциклопедическое описание из прошлой части главы " * 6
    candidates = tuple(
        GlossaryCandidateResponse(
            source_text=f"EntityName{idx:02d}" if idx not in (3, 19) else {
                3: "Rubeus Hagrid",
                19: "Diagon Alley",
            }[idx],
            type=ConceptType.PERSON if idx % 2 == 0 else ConceptType.PLACE,
            suggested_translation=f"ПереводТермина{idx:02d}",
            confidence=0.9,
            model_flagged_review=False,
            note=long_note,
            description=long_desc,
        )
        for idx in range(80)
    )
    fragment_text = "Hagrid led the boy through Diagon Alley past the bright shop windows."
    compacted = _compact_fragment_candidates(candidates, fragment_text=fragment_text)

    rendered = _fragment_findings_candidates(compacted)
    assert len(rendered.encode("utf-8")) <= DEFAULT_MAX_FINDINGS_CANDIDATES_BYTES

    by_source = {candidate.source_text: candidate for candidate in compacted}
    assert "Rubeus Hagrid" in by_source
    assert "Diagon Alley" in by_source
    for matched_key in ("Rubeus Hagrid", "Diagon Alley"):
        matched = by_source[matched_key]
        assert matched.suggested_translation.startswith("ПереводТермина")
        assert 0 < len(matched.note) <= 120
        assert matched.description == ""

    unmatched = [
        candidate
        for candidate in compacted
        if candidate.source_text not in ("Rubeus Hagrid", "Diagon Alley")
    ]
    assert unmatched
    for item in unmatched:
        assert item.note == ""
        assert item.description == ""


async def test_pedagogical_fragment_2_substitutes_accepted_a2_summary_without_spurious_rejection(
    tmp_path,
) -> None:
    """On A2 fragments 2..N, accepted fragment 1 summary is substituted without triggering false validation errors."""
    engine = create_database_engine(tmp_path / "a2_summary_sub.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        section = make_analysis_section(
            section_id="section-1",
            title="Chapter 1",
            order=0,
            texts=(
                "Nick woke up in Everlost.",
                "Allie met Lief in the green forest.",
                "They walked to the tall towers where Mary lived.",
            ),
        )
        document = make_analysis_document((section,))
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(document)

        nar_full = (
            "Nick wakes up in Everlost, Allie meets Lief in the green forest, "
            "and they walk to the tall towers where Mary lives."
        )
        accepted_a2 = (
            "Nick woke up in Everlost. Allie met Lief in the green forest, "
            "and they walked to the tall towers where Mary lived."
        )
        # Deliberately malformed summaries on fragments 2 and 3 (semicolon / non-A2 wording)
        # that would normally fail validate_a2_summary if not substituted with accepted_a2.
        mutated_frag2 = "Nick had awakened in Everlost; Allie encountered Lief!"
        mutated_frag3 = "Short bad tail;"

        client = FakeLLMClient(
            [
                _nar_reply(("b1",), summary="Nick wakes up in Everlost."),
                _nar_reply(("b1",), summary="Allie meets Lief in the forest."),
                _nar_reply(("b1",), summary=nar_full),
                _ped_reply(("b1",), summary=accepted_a2),
                _ped_reply(("b1",), summary=mutated_frag2),
                _ped_reply(("b1",), summary=mutated_frag3),
            ]
        )
        result = await _scenario(
            uow, client, context=_builder("a2"), max_fragment_blocks=1
        )(COMMAND)
        assert result.analysis.is_complete
        assert result.analysis.chapter_summary == accepted_a2

        ped_requests = [r for r in client.requests if r.stage is PEDAGOGICAL]
        assert len(ped_requests) == 3
        for follow_req in ped_requests[1:]:
            assert "верни его дословно в reader_chapter_summary без изменений" in follow_req.input_text
            assert f"Пересказ: {accepted_a2}" in follow_req.input_text

        # select_staged_a2_summary contract remains intact.
        incomplete_first = FragmentAnalysis(
            order=0,
            glossary_candidates=(),
            translation_instructions="",
            chapter_summary="Nick woke up.",
            before_you_read=(),
            treatments=(),
        )
        full_second = FragmentAnalysis(
            order=1,
            glossary_candidates=(),
            translation_instructions="",
            chapter_summary=accepted_a2,
            before_you_read=(),
            treatments=(),
        )
        assert (
            select_staged_a2_summary((incomplete_first, full_second), narrative_summary=nar_full)
            == accepted_a2
        )
    finally:
        engine.dispose()


def test_pedagogical_max_fragment_blocks_reduced_for_english_help(tmp_path) -> None:
    """_pedagogical_max_fragment_blocks is <= 100 for english_help=True and <= 150 for standard mode."""
    engine = create_database_engine(tmp_path / "frag_size.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        eh_ctx = _builder("a2", english_help=True)
        std_ctx = _builder("a2", english_help=False)

        ac_eh_default = _scenario(
            uow, FakeLLMClient(), context=eh_ctx, max_fragment_blocks=160, max_output_tokens=32_768
        )
        ac_eh_small = _scenario(
            uow, FakeLLMClient(), context=eh_ctx, max_fragment_blocks=160, max_output_tokens=10_000
        )
        ac_eh_capped = _scenario(
            uow, FakeLLMClient(), context=eh_ctx, max_fragment_blocks=20, max_output_tokens=32_768
        )
        assert ac_eh_default._pedagogical_max_fragment_blocks() == 99
        assert ac_eh_small._pedagogical_max_fragment_blocks() == 30
        assert ac_eh_capped._pedagogical_max_fragment_blocks() == 20

        ac_std_default = _scenario(
            uow, FakeLLMClient(), context=std_ctx, max_fragment_blocks=160, max_output_tokens=32_768
        )
        assert ac_std_default._pedagogical_max_fragment_blocks() == 150
    finally:
        engine.dispose()


def test_book_conditions_create_freezes_uk_dialect_into_english_help_prompt_template(
    tmp_path,
) -> None:
    """BookConditionsService.create freezes UK dialect rules into prompt_templates, and ContextBuilder fallback honors pronunciation_variant."""
    engine = create_database_engine(tmp_path / "dialect.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        source_epub = tmp_path / "book.epub"
        source_epub.write_bytes(b"synthetic epub bytes")
        section = make_analysis_section(
            section_id="section-1",
            title="Chapter 1",
            order=0,
            texts=("He ate crisps and admired the bright colour.",),
        )
        document = make_analysis_document((section,))
        book = replace(make_book_record(), source_epub_path=str(source_epub))
        with uow.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(document)

        settings = AppSettings(
            llm=LLMSettings(model="test-model", api_key="secret", proxy_mode="direct"),
            storage=StorageSettings(data_root=str(tmp_path / "data")),
        )
        service = BookConditionsService(
            uow,
            lambda b, rev: conditions_payload(b, settings, rev, "content-plan-v3"),
            lambda: 1,
            lambda _path: "fixed-source-sha",
        )
        with uow.transaction() as tx:
            conditions = service.create(
                tx,
                book,
                1,
                reader_level="a2",
                english_help=True,
                pronunciation_help_enabled=True,
                pronunciation_variant="uk",
            )

        frozen_prompt = conditions.payload["prompt_templates"]["english_help_processing"]
        assert "en-GB" in frozen_prompt
        assert "colour" in frozen_prompt
        assert "crisps" in frozen_prompt

        analysis = ChapterAnalysis.create(
            id="analysis-1",
            section_id=section.id,
            glossary_candidates=(),
            translation_instructions="Keep tone.",
            chapter_summary="Summary.",
            treatment_plan=TreatmentPlan(
                section_id=section.id,
                items=(
                    TreatmentPlanItem(
                        block_id=section.blocks[0].id,
                        treatment=BlockTreatment.READ_AS_IS,
                    ),
                ),
            ),
            expected_block_ids=(section.blocks[0].id,),
            content_plan=ContentPlan(
                version=3,
                profile="content-plan-v3",
                difficulties=(),
                before_you_read_evidence=(),
                context_facts=(),
            ),
        )
        unit = TranslationUnit(
            id="unit-1",
            section_id=section.id,
            items=(
                TranslationUnitItem(
                    block=section.blocks[0],
                    treatment=BlockTreatment.READ_AS_IS,
                ),
            ),
        )
        glossary = GlossarySnapshot(entries=())

        # 1. ContextBuilder with frozen templates uses UK rules from prompt_templates.
        ctx_frozen = _context_builder(
            settings,
            prompt_templates=conditions.payload["prompt_templates"],
            pronunciation_variant=conditions.payload["pronunciation_variant"],
        )
        tr_frozen = ctx_frozen.for_translation_unit(
            document=document,
            section=section,
            unit=unit,
            analysis=analysis,
            glossary=glossary,
            book_candidates=(),
        )
        assert "colour" in tr_frozen.request.instructions
        assert "crisps" in tr_frozen.request.instructions

        # 2. Fallback when english_help_processing is absent in prompt_templates uses pronunciation_variant="uk".
        minimal_templates = {
            "prompt_pack_version": 2,
            "english_help": "enabled for A2",
        }
        ctx_fallback = _context_builder(
            settings,
            prompt_templates=minimal_templates,
            pronunciation_variant="uk",
        )
        tr_fallback = ctx_fallback.for_translation_unit(
            document=document,
            section=section,
            unit=unit,
            analysis=analysis,
            glossary=glossary,
            book_candidates=(),
        )
        assert "en-GB" in tr_fallback.request.instructions
        assert "colour" in tr_fallback.request.instructions
        assert "crisps" in tr_fallback.request.instructions

        # 3. Neutral when pronunciation_help_enabled=False -> pronunciation_variant is None.
        with uow.transaction() as tx:
            neutral_conditions = service.create(
                tx,
                book,
                1,
                reader_level="a2",
                english_help=True,
                pronunciation_help_enabled=False,
                pronunciation_variant=None,
            )
        neutral_prompt = neutral_conditions.payload["prompt_templates"]["english_help_processing"]
        assert "en-GB" not in neutral_prompt
        assert "en-US" not in neutral_prompt
    finally:
        engine.dispose()
