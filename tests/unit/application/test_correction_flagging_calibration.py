"""Unit tests for recalibrated `is_flagged_for_correction`, `flagged_correction_stats`, and legacy `english_help`."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
import logging
from types import SimpleNamespace
from uuid import uuid4

import pytest

from analysis_fakes import make_analysis_document, make_analysis_section
from processing_fakes import make_validator

from linguary.application.correction import (
    CorrectionInputs,
    _is_pure_read_as_is,
    flagged_correction_stats,
    is_flagged_for_correction,
    unchecked_blocks,
)
from linguary.application.correction_dto import (
    CORRECTION_VERSIONS,
    CORRECTION_VERSIONS_V2,
    CorrectionSnapshot,
    CorrectionSnapshotV2,
)
from linguary.application.use_cases.correct_chapter import (
    CorrectChapter,
    CorrectChapterCommand,
    CorrectChapterV2,
)
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    ChapterAnalysis,
    ConceptType,
    GlossaryHint,
    GlossarySnapshot,
    GlossarySnapshotEntry,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    ResultWarning,
    ResultWarningKind,
    TaskStatus,
    TaskType,
    TermStatus,
    TreatmentPlan,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import (
    ContentPlan,
    Difficulty,
    RequiredPoint,
    SourceAnchor,
)
from linguary.domain.correction import CORRECTION_POLICY_VERSION
from linguary.domain.learning import FragmentAssistance


def _uid() -> str:
    return str(uuid4())


def _v2_snapshot() -> CorrectionSnapshotV2:
    return CorrectionSnapshotV2(
        model="gpt-test",
        route={
            "provider": "openai_compatible",
            "base_url": "https://example.test/v1",
            "proxy": "",
            "route_id": "route-1",
        },
        parameters={
            "temperature": 0.0,
            "max_output_tokens": 1000,
            "timeout_seconds": 30,
            "max_attempts": 1,
            "max_unit_source_chars": 8000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt="Propose.",
        review_prompt="Review.",
        versions=CORRECTION_VERSIONS_V2,
    )


def _v1_snapshot() -> CorrectionSnapshot:
    return CorrectionSnapshot(
        model="gpt-test",
        route={
            "provider": "openai_compatible",
            "base_url": "https://example.test/v1",
            "proxy": "",
            "route_id": "route-1",
        },
        parameters={
            "temperature": 0.0,
            "max_output_tokens": 1000,
            "timeout_seconds": 30,
            "max_attempts": 1,
            "max_unit_source_chars": 8000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt="Legacy.",
        versions=CORRECTION_VERSIONS,
        policy_version=CORRECTION_POLICY_VERSION,
    )


def _make_inputs(
    texts: tuple[str, ...],
    *,
    treatments: dict[int, BlockTreatment] | None = None,
    difficulties: tuple[Difficulty, ...] = (),
    glossary_entries: tuple[GlossarySnapshotEntry, ...] = (),
    results_override: dict[int, BlockProcessingResult] | None = None,
    reader_level: str = "a2",
    english_help: bool = False,
    correction_mode: str = "flagged_only",
    retried_indices: frozenset[int] = frozenset(),
) -> tuple[CorrectionInputs, tuple]:
    section = make_analysis_section(texts=texts)
    doc = make_analysis_document((section,))
    blocks = section.blocks
    treatment_map = treatments or {}
    plan = TreatmentPlan.of_treatments(
        section.id,
        tuple(
            (blk.id, treatment_map.get(idx, BlockTreatment.TRANSLATE))
            for idx, blk in enumerate(blocks)
        ),
    )
    content_plan = (
        ContentPlan(version=3, profile="content-plan-v3", difficulties=difficulties)
        if difficulties
        else None
    )
    analysis = ChapterAnalysis.create(
        id=f"an-{_uid()}",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(blk.id for blk in blocks),
        content_plan=content_plan,
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={
            "schema_version": 1,
            "reader_level": reader_level,
            "english_help": english_help,
            "profile": "standard",
            "versions": {"validators": 3},
        },
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(entries=glossary_entries),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    results: dict[str, BlockProcessingResult] = {}
    overrides = results_override or {}
    for idx, blk in enumerate(blocks):
        if idx in overrides:
            results[blk.id] = overrides[idx]
        else:
            tr = treatment_map.get(idx, BlockTreatment.TRANSLATE)
            if tr is BlockTreatment.READ_AS_IS:
                results[blk.id] = BlockProcessingResult(
                    block_id=blk.id,
                    treatment=BlockTreatment.READ_AS_IS,
                    translated_text=None,
                )
            elif tr is BlockTreatment.GLOSSARY_ONLY:
                results[blk.id] = BlockProcessingResult(
                    block_id=blk.id,
                    treatment=BlockTreatment.GLOSSARY_ONLY,
                    translated_text=None,
                    glossary_hints=(GlossaryHint(original="word", translation="слово"),),
                )
            else:
                results[blk.id] = BlockProcessingResult(
                    block_id=blk.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text=f"Перевод {idx}.",
                )
    bindings = {
        blk.id: {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "attempt_id": _uid(),
            "artifact_revision_id": _uid(),
        }
        for blk in blocks
    }
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=_v2_snapshot(),
        blocks=blocks,
        results=results,
        bindings=bindings,
        input_generations={blk.id: 1 for blk in blocks},
        correction_mode=correction_mode,
        retried_block_ids=frozenset(blocks[i].id for i in retried_indices),
    )
    return inputs, blocks


def test_idiom_useful_and_context_anchors_do_not_flag():
    section = make_analysis_section(
        texts=(
            "He spilled the beans before dinner.",  # b0: idiom + useful -> NOT flagged
            "She bit the bullet and entered.",  # b1: idiom + critical + explanation -> flagged
            "The owl pun made everyone laugh.",  # b2: wordplay owner -> flagged
            "Earlier they had talked about owls.",  # b3: context anchor of wordplay only -> NOT flagged
            "He spoke in a thick local accent.",  # b4: speech_style owner -> flagged
        )
    )
    b = section.blocks
    difficulties = (
        Difficulty(
            id="d-idiom-useful",
            anchors=(SourceAnchor(block_id=b[0].id, start=3, end=20, quote="spilled the beans"),),
            owner_block_id=b[0].id,
            kind="idiom",
            priority="useful",
            help_kind="explanation",
            required_points=(RequiredPoint(id="p1", description="Проболтался"),),
        ),
        Difficulty(
            id="d-idiom-crit",
            anchors=(SourceAnchor(block_id=b[1].id, start=4, end=18, quote="bit the bullet"),),
            owner_block_id=b[1].id,
            kind="idiom",
            priority="critical",
            help_kind="explanation",
            required_points=(RequiredPoint(id="p1", description="Собраться с духом"),),
        ),
        Difficulty(
            id="d-wordplay",
            anchors=(
                SourceAnchor(block_id=b[2].id, start=4, end=11, quote="owl pun"),
                SourceAnchor(block_id=b[3].id, start=29, end=33, quote="owls"),
            ),
            owner_block_id=b[2].id,
            kind="wordplay",
            priority="useful",
            help_kind="explanation",
            required_points=(RequiredPoint(id="p1", description="Каламбур"),),
        ),
        Difficulty(
            id="d-speech",
            anchors=(SourceAnchor(block_id=b[4].id, start=14, end=32, quote="thick local accent"),),
            owner_block_id=b[4].id,
            kind="speech_style",
            priority="useful",
            help_kind="explanation",
            required_points=(RequiredPoint(id="p1", description="Диалект"),),
        ),
    )
    # Build inputs using the exact same section/blocks
    doc = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(
        section.id, tuple((blk.id, BlockTreatment.TRANSLATE) for blk in b)
    )
    analysis = ChapterAnalysis.create(
        id="an-idiom",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(blk.id for blk in b),
        content_plan=ContentPlan(version=3, profile="content-plan-v3", difficulties=difficulties),
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={"schema_version": 1, "reader_level": "a2", "english_help": False, "versions": {"validators": 3}},
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    results = {
        blk.id: BlockProcessingResult(
            block_id=blk.id, treatment=BlockTreatment.TRANSLATE, translated_text=f"Перевод {i}."
        )
        for i, blk in enumerate(b)
    }
    bindings = {blk.id: {"book_id": doc.id, "conditions_id": conditions.id} for blk in b}
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=_v2_snapshot(),
        blocks=b,
        results=results,
        bindings=bindings,
        input_generations={blk.id: 1 for blk in b},
        correction_mode="flagged_only",
    )

    assert is_flagged_for_correction(b[0], inputs) is False
    assert is_flagged_for_correction(b[1], inputs) is True
    assert is_flagged_for_correction(b[2], inputs) is True
    assert is_flagged_for_correction(b[3], inputs) is False
    assert is_flagged_for_correction(b[4], inputs) is True


def test_critical_lexical_hint_does_not_flag_while_critical_explanation_flags():
    section = make_analysis_section(
        texts=(
            "A curious cauldron sat on the stove.",  # b0: critical + lexical_hint -> False
            "Had he known the truth, he would have fled.",  # b1: critical + explanation -> True
            "Context line referencing the previous clause.",  # b2: non-owner anchor of b1 -> False
        )
    )
    b = section.blocks
    difficulties = (
        Difficulty(
            id="d-lex",
            anchors=(SourceAnchor(block_id=b[0].id, start=10, end=18, quote="cauldron"),),
            owner_block_id=b[0].id,
            kind="vocabulary",
            priority="critical",
            help_kind="lexical_hint",
            required_points=(RequiredPoint(id="p1", description="Котёл"),),
        ),
        Difficulty(
            id="d-exp",
            anchors=(
                SourceAnchor(block_id=b[1].id, start=0, end=12, quote="Had he known"),
                SourceAnchor(block_id=b[2].id, start=0, end=12, quote="Context line"),
            ),
            owner_block_id=b[1].id,
            kind="grammar",
            priority="critical",
            help_kind="explanation",
            required_points=(RequiredPoint(id="p1", description="Инверсия условия"),),
        ),
    )
    doc = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(
        section.id, tuple((blk.id, BlockTreatment.TRANSLATE) for blk in b)
    )
    analysis = ChapterAnalysis.create(
        id="an-crit",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(blk.id for blk in b),
        content_plan=ContentPlan(version=3, profile="content-plan-v3", difficulties=difficulties),
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={"schema_version": 1, "reader_level": "a2", "english_help": False, "versions": {"validators": 3}},
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    results = {
        blk.id: BlockProcessingResult(
            block_id=blk.id, treatment=BlockTreatment.TRANSLATE, translated_text=f"Перевод {i}."
        )
        for i, blk in enumerate(b)
    }
    bindings = {blk.id: {"book_id": doc.id, "conditions_id": conditions.id} for blk in b}
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=_v2_snapshot(),
        blocks=b,
        results=results,
        bindings=bindings,
        input_generations={blk.id: 1 for blk in b},
        correction_mode="flagged_only",
    )

    assert is_flagged_for_correction(b[0], inputs) is False
    assert is_flagged_for_correction(b[1], inputs) is True
    assert is_flagged_for_correction(b[2], inputs) is False


def test_fragment_assistances_flags_only_high_risk_or_dense():
    section = make_analysis_section(
        texts=(
            "One two three four five six.",  # b0: 1 lexical_hint -> False
            "One two three four five six.",  # b1: 4 lexical_hint / sentence_rephrase -> False
            "One two three four five six.",  # b2: 1 unresolved -> True
            "One two three four five six.",  # b3: 1 russian_explanation -> True
            "One two three four five six.",  # b4: 5 lexical_hint -> True
        )
    )
    b = section.blocks

    def _fa(blk_id: str, idx: int, kind: str) -> FragmentAssistance:
        return FragmentAssistance(
            difficulty_id=f"d-{idx}",
            point_ids=(f"p-{idx}",),
            anchors=(SourceAnchor(block_id=blk_id, start=0, end=3, quote="One"),),
            kind=kind,
            text=None if kind == "unresolved" else "simple note",
        )

    doc = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(
        section.id, tuple((blk.id, BlockTreatment.TRANSLATE) for blk in b)
    )
    analysis = ChapterAnalysis.create(
        id="an-fa",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(blk.id for blk in b),
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={"schema_version": 1, "reader_level": "a2", "english_help": False, "versions": {"validators": 3}},
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    results = {
        b[0].id: BlockProcessingResult(
            block_id=b[0].id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Раз.",
            fragment_assistances=(_fa(b[0].id, 1, "lexical_hint"),),
        ),
        b[1].id: BlockProcessingResult(
            block_id=b[1].id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Два.",
            fragment_assistances=(
                _fa(b[1].id, 1, "lexical_hint"),
                _fa(b[1].id, 2, "sentence_rephrase"),
                _fa(b[1].id, 3, "lexical_hint"),
                _fa(b[1].id, 4, "sentence_rephrase"),
            ),
        ),
        b[2].id: BlockProcessingResult(
            block_id=b[2].id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Три.",
            fragment_assistances=(_fa(b[2].id, 1, "unresolved"),),
        ),
        b[3].id: BlockProcessingResult(
            block_id=b[3].id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Четыре.",
            fragment_assistances=(_fa(b[3].id, 1, "russian_explanation"),),
        ),
        b[4].id: BlockProcessingResult(
            block_id=b[4].id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Пять.",
            fragment_assistances=tuple(_fa(b[4].id, i, "lexical_hint") for i in range(1, 6)),
        ),
    }
    bindings = {blk.id: {"book_id": doc.id, "conditions_id": conditions.id} for blk in b}
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=_v2_snapshot(),
        blocks=b,
        results=results,
        bindings=bindings,
        input_generations={blk.id: 1 for blk in b},
        correction_mode="flagged_only",
    )

    assert is_flagged_for_correction(b[0], inputs) is False
    assert is_flagged_for_correction(b[1], inputs) is False
    assert is_flagged_for_correction(b[2], inputs) is True
    assert is_flagged_for_correction(b[3], inputs) is True
    assert is_flagged_for_correction(b[4], inputs) is True


def test_glossary_only_a2_threshold_is_5_non_core_words():
    inputs, blocks = _make_inputs(
        texts=(
            "He bewildered reluctantly consequently.",  # 3 non-core -> False
            "He bewildered reluctantly consequently grimaced.",  # 4 non-core -> False
            "He bewildered reluctantly consequently grimaced vehemently.",  # 5 non-core -> True
        ),
        treatments={
            0: BlockTreatment.GLOSSARY_ONLY,
            1: BlockTreatment.GLOSSARY_ONLY,
            2: BlockTreatment.GLOSSARY_ONLY,
        },
        reader_level="a2",
    )

    assert is_flagged_for_correction(blocks[0], inputs) is False
    assert is_flagged_for_correction(blocks[1], inputs) is False
    assert is_flagged_for_correction(blocks[2], inputs) is True


def test_non_person_glossary_disables_head_noun_alias():
    inputs, blocks = _make_inputs(
        texts=(
            "The Sorting Hat sang a long song.",  # exact match -> True
            "He put on the Hat before leaving.",  # head-noun alias only -> False
            "He put on his hat before leaving.",  # common lowercase noun -> False
            "Harry smiled politely.",  # PERSON with note -> False
        ),
        glossary_entries=(
            GlossarySnapshotEntry(
                source_text="Sorting Hat",
                translation="Распределяющая шляпа",
                type=ConceptType.FICTIONAL_CONCEPT,
                status=TermStatus.APPROVED,
                note="пишется с заглавной буквы",
            ),
            GlossarySnapshotEntry(
                source_text="Harry",
                translation="Гарри",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
                note="мужской род",
            ),
        ),
    )

    assert is_flagged_for_correction(blocks[0], inputs) is True
    assert is_flagged_for_correction(blocks[1], inputs) is False
    assert is_flagged_for_correction(blocks[2], inputs) is False
    assert is_flagged_for_correction(blocks[3], inputs) is False


def test_context_sha256_unchanged_and_stats_computed():
    inputs_flagged, blocks = _make_inputs(
        texts=(
            "Simple read as is sentence.",  # b0: pure READ_AS_IS -> excluded from eligible
            "Clean translated sentence.",  # b1: eligible, not flagged
            "Warned translated sentence.",  # b2: eligible, flagged (warning)
            "Retried translated sentence.",  # b3: eligible, flagged (retried)
            "Another clean sentence.",  # b4: eligible, not flagged
        ),
        treatments={0: BlockTreatment.READ_AS_IS},
        retried_indices=frozenset({3}),
        correction_mode="flagged_only",
    )
    warned_result = BlockProcessingResult(
        block_id=blocks[2].id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Перевод с предупреждением.",
        warnings=(ResultWarning(kind=ResultWarningKind.QUALITY, message="Потерян курсив"),),
    )
    inputs_flagged = inputs_flagged.with_updated_state(updated_results={blocks[2].id: warned_result})
    inputs_full = CorrectionInputs(
        document=inputs_flagged.document,
        section=inputs_flagged.section,
        analysis=inputs_flagged.analysis,
        run=inputs_flagged.run,
        conditions=inputs_flagged.conditions,
        snapshot=inputs_flagged.snapshot,
        blocks=inputs_flagged.blocks,
        results=inputs_flagged.results,
        bindings=inputs_flagged.bindings,
        input_generations=inputs_flagged.input_generations,
        correction_mode="full",
        retried_block_ids=frozenset(),
    )

    assert inputs_flagged.context_sha256 == inputs_full.context_sha256
    assert inputs_flagged.checksums == inputs_full.checksums
    assert flagged_correction_stats(inputs_flagged) == (2, 4)


def test_legacy_english_help_db_still_skips_in_is_pure_read_as_is():
    section = make_analysis_section(texts=("A dense paragraph with english_help notes.",))
    b = section.blocks
    doc = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(section.id, ((b[0].id, BlockTreatment.READ_AS_IS),))
    content_plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(
            Difficulty(
                id="d-eh",
                anchors=(SourceAnchor(block_id=b[0].id, start=0, end=7, quote="A dense"),),
                owner_block_id=b[0].id,
                kind="wordplay",
                priority="critical",
                help_kind="explanation",
                required_points=(RequiredPoint(id="p1", description="Объяснить"),),
            ),
        ),
    )
    analysis = ChapterAnalysis.create(
        id="an-legacy-eh",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b[0].id,),
        content_plan=content_plan,
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={
            "schema_version": 1,
            "reader_level": "a2",
            "english_help": True,
            "versions": {"validators": 3},
        },
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    result = BlockProcessingResult(
        block_id=b[0].id,
        treatment=BlockTreatment.READ_AS_IS,
        translated_text=None,
        fragment_assistances=(
            FragmentAssistance(
                difficulty_id="d-eh",
                point_ids=("p1",),
                anchors=(SourceAnchor(block_id=b[0].id, start=0, end=7, quote="A dense"),),
                kind="russian_explanation",
                text="Пояснение.",
            ),
        ),
    )
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=_v2_snapshot(),
        blocks=b,
        results={b[0].id: result},
        bindings={b[0].id: {"book_id": doc.id, "conditions_id": conditions.id}},
        input_generations={b[0].id: 1},
        correction_mode="flagged_only",
    )

    assert _is_pure_read_as_is(b[0], inputs) is True
    assert flagged_correction_stats(inputs) == (0, 0)
    fake_tx = SimpleNamespace(work=SimpleNamespace(correction_checks=lambda _rid, _sid: ()))
    assert unchecked_blocks(fake_tx, inputs) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_v2", [False, True])
async def test_correct_chapter_logs_flagged_correction_selectivity(caplog, use_v2: bool):
    inputs, _ = _make_inputs(
        texts=(
            "Simple read as is.",  # pure READ_AS_IS -> excluded
            "Clean translated line.",  # eligible, not flagged
            "Retried translated line.",  # eligible, flagged
            "Another clean line.",  # eligible, not flagged
            "Fourth clean line.",  # eligible, not flagged
        ),
        treatments={0: BlockTreatment.READ_AS_IS},
        retried_indices=frozenset({2}),
        correction_mode="flagged_only",
    )
    snapshot = _v2_snapshot() if use_v2 else _v1_snapshot()
    if not use_v2:
        inputs = CorrectionInputs(
            document=inputs.document,
            section=inputs.section,
            analysis=inputs.analysis,
            run=inputs.run,
            conditions=inputs.conditions,
            snapshot=snapshot,
            blocks=inputs.blocks,
            results=inputs.results,
            bindings=inputs.bindings,
            input_generations=inputs.input_generations,
            correction_mode="flagged_only",
            retried_block_ids=inputs.retried_block_ids,
        )

    class _FakeUoW:
        @contextmanager
        def transaction(self):
            yield SimpleNamespace(
                work=SimpleNamespace(
                    correction_checks=lambda _rid, _sid: (),
                    list_correction_candidates=lambda *_a, **_kw: (),
                    get_binding=lambda *_a, **_kw: None,
                )
            )

    handler_cls = CorrectChapterV2 if use_v2 else CorrectChapter
    handler = handler_cls(
        unit_of_work=_FakeUoW(),
        llm_client=SimpleNamespace(),
        snapshot=snapshot,
        validator=make_validator(),
    )
    task = SimpleNamespace(
        id="task-1",
        book_id=inputs.document.id,
        scope_id=inputs.section.id,
        task_type=TaskType.CHAPTER_CORRECTION,
        status=TaskStatus.RUNNING,
        attempts=1,
    )
    loads = {"count": 0}
    inputs_done = CorrectionInputs(
        document=inputs.document,
        section=inputs.section,
        analysis=inputs.analysis,
        run=inputs.run,
        conditions=inputs.conditions,
        snapshot=snapshot,
        blocks=inputs.blocks,
        results=inputs.results,
        bindings=inputs.bindings,
        input_generations=inputs.input_generations,
        correction_mode="flagged_only",
        retried_block_ids=frozenset(),
    )

    def _load(_tx, _cmd, **_kw):
        loads["count"] += 1
        return (inputs if loads["count"] == 1 else inputs_done), task, {"input_generation": "gen-1"}

    handler._load = _load  # type: ignore[method-assign]

    async def _noop_group(_cmd, block_ids):
        return len(block_ids)

    if use_v2:
        handler._propose_group = _noop_group  # type: ignore[method-assign]
    else:
        handler._group = _noop_group  # type: ignore[method-assign]

    with caplog.at_level(logging.INFO, logger="linguary.application.use_cases.correct_chapter"):
        result = await handler(
            CorrectChapterCommand(inputs.document.id, inputs.section.id, task.id)
        )

    assert result.checked_blocks == 1
    records = [
        rec
        for rec in caplog.records
        if "flagged_only" in rec.getMessage() and "selectivity" in rec.getMessage()
    ]
    assert len(records) == 1
    rec = records[0]
    assert getattr(rec, "flagged", None) == 1
    assert getattr(rec, "eligible", None) == 4
    assert getattr(rec, "ratio", None) == pytest.approx(0.25)
    assert "flagged=1" in rec.getMessage()
    assert "eligible=4" in rec.getMessage()
    assert "ratio=0.250" in rec.getMessage()


@pytest.mark.asyncio
async def test_correct_chapter_does_not_log_flagged_selectivity_in_full_mode(caplog):
    inputs, _ = _make_inputs(
        texts=("Clean translated line.",),
        correction_mode="full",
    )

    class _FakeUoW:
        @contextmanager
        def transaction(self):
            yield SimpleNamespace(
                work=SimpleNamespace(
                    correction_checks=lambda _rid, _sid: (),
                    list_correction_candidates=lambda *_a, **_kw: (),
                    get_binding=lambda *_a, **_kw: None,
                )
            )

    handler = CorrectChapterV2(
        unit_of_work=_FakeUoW(),
        llm_client=SimpleNamespace(),
        snapshot=_v2_snapshot(),
        validator=make_validator(),
    )
    task = SimpleNamespace(
        id="task-full",
        book_id=inputs.document.id,
        scope_id=inputs.section.id,
        task_type=TaskType.CHAPTER_CORRECTION,
        status=TaskStatus.RUNNING,
        attempts=1,
    )
    inputs_empty = CorrectionInputs(
        document=inputs.document,
        section=inputs.section,
        analysis=inputs.analysis,
        run=inputs.run,
        conditions=inputs.conditions,
        snapshot=inputs.snapshot,
        blocks=(),
        results={},
        bindings={},
        input_generations={},
        correction_mode="full",
    )
    handler._load = lambda _tx, _cmd, **_kw: (inputs_empty, task, {"input_generation": "gen-1"})  # type: ignore[method-assign]

    with caplog.at_level(logging.INFO, logger="linguary.application.use_cases.correct_chapter"):
        result = await handler(
            CorrectChapterCommand(inputs.document.id, inputs.section.id, task.id)
        )

    assert result.checked_blocks == 0
    assert not [
        rec
        for rec in caplog.records
        if "flagged_only" in rec.getMessage() and "selectivity" in rec.getMessage()
    ]
