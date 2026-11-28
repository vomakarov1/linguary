"""Comprehensive tests for Prompt Pack v9 (WP1–WP5): versioning, budgets, isolation, prefix caching, universality, and illustrations."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import pytest
from analysis_fakes import (
    make_analysis_block,
    make_analysis_document,
    make_analysis_section,
)

from linguary.adapters.llm.illustration_payloads import (
    IllustrationCandidateEventSchema,
    IllustrationPromptSchema,
    IllustrationSelectionSchema,
)
from linguary.adapters.llm.json_schema import strict_json_schema
from linguary.application.analysis_merge import ChapterFragment
from linguary.application.book_conditions import (
    A2_CONTENT_PLAN_V8_VERSIONS,
    A2_CONTENT_PLAN_V9_VERSIONS,
    payload_digest,
    supported_condition_versions,
    validate_prompt_pack_version,
)
from linguary.application.context_builder import (
    _GLOSSARY_ONLY_HINTS_RULE,
    _POEM_TRANSLATION_RULE,
    _SEGMENT_TRANSLATION_RULE,
    _TRANSLATION_INSTRUCTIONS,
    ContextBuildError,
    ContextBuilder,
    FragmentFindings,
    snapshot_prompt_templates,
)
from linguary.application.illustration_context import _STAGE_INSTRUCTIONS
from linguary.application.prompts import (
    compact_treatment_guidance,
    english_help_translation_prompt,
    monolithic_v5_prompt,
    name_policy_rules,
    narrative_prompt,
    pedagogical_english_help_prompt,
    pedagogical_prompt,
    translation_prompt,
)
from linguary.application.recovery import RecoveryError
from linguary.application.translation_compatibility import _verify_conditions
from linguary.application.translation_policy import CURRENT_TRANSLATION_POLICY
from linguary.domain import (
    BlockSegment,
    BlockTreatment,
    BlockType,
    CanonicalDocument,
    ChapterAnalysis,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    GlossarySnapshot,
    ProcessingTask,
    TaskStatus,
    TaskType,
    TranslationUnit,
    TreatmentPlan,
    TreatmentPlanItem,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import ContentPlan
from linguary.domain.illustrations import IllustrationScopeStage
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

_BOOK_SPECIFIC_FORBIDDEN_TOKENS = (
    "Petunia",
    "Dursley",
    "Dursleys",
    "Potters",
    "Гринготтс",
    "Квиррелл",
    "Невилл",
    "Макгонагалл",
    "магл",
    "Волан-де-Морт",
    "Дурсль",
    "Дёрсли",
    "Гарри",
    "Альбус",
    "Хогвартс",
    "Everlost",
    "Hightower",
    "McGuffin",
    "Tibbles",
    "Snowy",
    "Mr Paws",
    "Tufty",
    "no boy with a scar",
    "not saying the spell isn’t brilliant",
    "португальский для Бразилии",
    "Прайвет-драйв",
    "said Harry",
)


def _sample_doc(
    *,
    source_language: str = "en",
    target_language: str = "ru",
    source_resource_path: str = "chapter1.xhtml",
    section_title: str = "Chapter 1",
    texts: tuple[str, ...] = ("Arthur walked in. Clara waved back.", "“Hello,” said Nora."),
    block_types: tuple[BlockType, ...] | None = None,
    segments_on_first: bool = False,
) -> tuple[CanonicalDocument, DocumentSection]:
    types = block_types or (BlockType.PARAGRAPH,) * len(texts)
    blocks: list[DocumentBlock] = []
    for idx, (text, btype) in enumerate(zip(texts, types, strict=True)):
        segs: tuple[BlockSegment, ...] = ()
        if segments_on_first and idx == 0 and ". " in text:
            cut = text.index(". ") + 2
            segs = (BlockSegment(0, cut, 0), BlockSegment(cut, len(text), 1))
        blk = make_analysis_block(section_id="sec-1", order=idx, text=text, type=btype)
        blocks.append(replace(blk, segments=segs))
    section = replace(
        make_analysis_section(
            section_id="sec-1",
            title=section_title,
            order=0,
            blocks=tuple(blocks),
        ),
        source_resource_path=source_resource_path,
    )
    doc = replace(
        make_analysis_document((section,)),
        source_language=source_language,
        target_language=target_language,
    )
    return doc, section


def _sample_analysis(section: DocumentSection, items: tuple[TreatmentPlanItem, ...]) -> ChapterAnalysis:
    return ChapterAnalysis(
        id="an-1",
        section_id=section.id,
        coverage_status=CoverageStatus.COMPLETE,
        treatment_plan=TreatmentPlan(section.id, items),
        glossary_candidates=(),
        translation_instructions="- Keep dialogue crisp.",
        before_you_read=(),
        chapter_summary="Arthur arrives and greets Nora.",
        content_plan=ContentPlan(version=3, profile="content-plan-v3"),
    )


# ---------------------------------------------------------------------------
# WP1: Versioning v9, fail-closed validation, shared.py & frozen baseline
# ---------------------------------------------------------------------------


def test_wp1_v9_versions_and_supported_condition_versions() -> None:
    assert A2_CONTENT_PLAN_V8_VERSIONS == {
        "runtime": 1,
        "context_builder": 6,
        "validators": 4,
        "schemas": 5,
        "prompts": 8,
    }
    assert A2_CONTENT_PLAN_V9_VERSIONS == {
        "runtime": 1,
        "context_builder": 7,
        "validators": 4,
        "schemas": 5,
        "prompts": 9,
    }
    v3_b2 = supported_condition_versions(
        "content-plan-v3",
        reader_level="b2",
        english_help=False,
        analysis_contract_version=5,
    )
    assert len(v3_b2) == 5
    assert v3_b2[-1] == {
        "runtime": 1,
        "context_builder": 7,
        "validators": 3,
        "schemas": 5,
        "prompts": 9,
    }
    legacy_a2 = supported_condition_versions(
        "legacy-v1",
        reader_level="a2",
        english_help=False,
        analysis_contract_version=5,
    )
    assert A2_CONTENT_PLAN_V8_VERSIONS in legacy_a2
    assert legacy_a2[-1] == A2_CONTENT_PLAN_V9_VERSIONS


@pytest.mark.parametrize("bad_pack", [3, True, False, "2", 0, -1, 1])
def test_wp1_validate_prompt_pack_version_rejects_invalid_values(bad_pack: object) -> None:
    with pytest.raises(ValueError, match="неизвестная версия пакета промптов"):
        validate_prompt_pack_version(
            {"prompt_pack_version": bad_pack},
            effective_profile="content-plan-v3",
        )


def test_wp1_validate_prompt_pack_version_requires_v3_profile() -> None:
    assert validate_prompt_pack_version({}, effective_profile="legacy-v1") == 1
    assert (
        validate_prompt_pack_version(
            {"prompt_pack_version": 2, "analysis_contract_version": 5},
            effective_profile="content-plan-v3",
        )
        == 2
    )
    with pytest.raises(ValueError, match="пакет промптов v2 требует план v3"):
        validate_prompt_pack_version(
            {"prompt_pack_version": 2, "analysis_contract_version": 5},
            effective_profile="legacy-v1",
        )
    with pytest.raises(ValueError, match="пакет промптов v2 требует контракт анализа v5"):
        validate_prompt_pack_version(
            {"prompt_pack_version": 2},
            effective_profile="content-plan-v3",
        )


@pytest.mark.parametrize("bad_pack", [3, True, "2"])
def test_wp1_context_builder_and_snapshot_fail_closed_on_bad_pack(bad_pack: object) -> None:
    with pytest.raises(ContextBuildError, match="неизвестная версия пакета промптов"):
        ContextBuilder(
            content_plan_profile="content-plan-v3",
            prompt_templates={"prompt_pack_version": bad_pack},
        )
    with pytest.raises(ContextBuildError, match="неизвестная версия пакета промптов"):
        snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level="b2",
            profile="content-plan-v3",
            prompt_pack_version=bad_pack,  # type: ignore[arg-type]
        )


def test_wp1_context_builder_and_snapshot_reject_v2_on_legacy_b2() -> None:
    with pytest.raises(ContextBuildError, match="пакет промптов v2 требует план v3"):
        ContextBuilder(
            content_plan_profile="legacy-v1",
            prompt_templates={"prompt_pack_version": 2},
        )
    with pytest.raises(ContextBuildError, match="пакет промптов v2 требует план v3"):
        snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level="b2",
            profile="legacy-v1",
            prompt_pack_version=2,
        )


@pytest.mark.parametrize("bad_pack", [3, True, "2"])
def test_wp1_translation_compatibility_rejects_bad_prompt_pack_version(bad_pack: object) -> None:
    templates = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="b2",
        profile="content-plan-v3",
    )
    bad_templates = {**templates, "prompt_pack_version": bad_pack}
    payload = {
        "schema_version": 1,
        "profile": "content-plan-v3",
        "reader_level": "b2",
        "english_help": False,
        "versions": {
            "runtime": 1,
            "context_builder": 7,
            "validators": 3,
            "schemas": 5,
            "prompts": 9,
        },
        "prompt_templates": bad_templates,
        "prompt_sha256": payload_digest(bad_templates),
    }
    cond = BookConditions(
        id=str(uuid4()),
        book_id="book-1",
        revision=1,
        payload=payload,
        created_at=datetime.now(UTC),
    )
    task = ProcessingTask(
        id="task-1",
        book_id="book-1",
        task_type=TaskType.PROCESS_TRANSLATION_UNIT,
        scope_id="unit-1",
        status=TaskStatus.PENDING,
    )
    tx = SimpleNamespace(
        work=SimpleNamespace(
            get_conditions=lambda cid: cond if cid == cond.id else None,
            get_binding=lambda kind, tid: {"book_id": "book-1", "conditions_id": cond.id},
            latest_conditions=lambda bid: cond,
        ),
        tasks=SimpleNamespace(get=lambda tid: task),
    )
    with pytest.raises(RecoveryError, match="conditions_unavailable"):
        _verify_conditions(tx, task, cond)


def test_wp1_shared_name_policy_phonetics_and_language_parametrization() -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    ru_rules = name_policy_rules(sound, source_language="en", target_language="ru", with_assessment=True)
    assert "«Dawson» → «Досон»" in ru_rules
    assert "«Lawson» → «Лосон»" in ru_rules
    assert "«Hawkins» → «Хокинс»" in ru_rules
    assert "«McAllister» → «Макаллистер»" in ru_rules
    assert "«Carroll» → «Кэрролл»" in ru_rules
    assert "«Oakwood Lane» → «Оквуд-лейн»" in ru_rules
    assert "applied_method" in ru_rules

    de_rules = name_policy_rules(sound, source_language="en", target_language="de", with_assessment=False)
    assert "Ермоловича" not in de_rules
    assert "Оквуд-лейн" not in de_rules
    assert "(de)" in de_rules
    assert "name_translation_assessment" not in de_rules


def test_wp1_frozen_b2_baseline_sha256_preserved() -> None:
    assert (
        sha256(_TRANSLATION_INSTRUCTIONS.encode("utf-8")).hexdigest()
        == "8c39d00a516d9db9a8a0079602c48bcfb6d9fc02714338d5d444be6304acbafa"
    )
    with_pron = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="b2",
        pronunciation_help_enabled=True,
    )
    without_pron = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="b2",
    )
    assert "prompt_pack_version" not in with_pron
    assert "prompt_pack_version" not in without_pron
    assert payload_digest(with_pron) == "3bcf968fbeb3eea72bc191df4360d50ec62f005d45a670b54dbd738ef2fb069a"
    assert payload_digest(without_pron) == "d6e4b0b6dfa1227f6ab86b34ce7d9cb05b465c4e2ba71a5f322dec1f9125d470"


# ---------------------------------------------------------------------------
# WP2: Translation v9 budgets, dedup, EH isolation, prefix stability, _LazyTranslationInput
# ---------------------------------------------------------------------------


def test_wp2_translation_v9_budgets_and_single_occurrence() -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    doc, section = _sample_doc()
    unit = TranslationUnit.of_blocks(
        id="u1",
        blocks=(section.blocks[0],),
        plan=TreatmentPlan(section.id, (TreatmentPlanItem(section.blocks[0].id, BlockTreatment.TRANSLATE),)),
    )
    analysis = _sample_analysis(section, (TreatmentPlanItem(section.blocks[0].id, BlockTreatment.TRANSLATE),))
    glossary = GlossarySnapshot()

    for level, budget in (("a2", 14_500), ("b1", 13_500), ("b2", 13_500), ("c1", 13_500)):
        templates = snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level=level,
            profile="content-plan-v3",
            name_translation_policy=sound,
            pronunciation_help_enabled=True,
        )
        builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            reader_level=level,
            prompt_templates=templates,
            name_translation_policy=sound,
        )
        ctx = builder.for_translation_unit(
            document=doc,
            section=section,
            unit=unit,
            analysis=analysis,
            glossary=glossary,
            policy_version=CURRENT_TRANSLATION_POLICY,
        )
        instr = ctx.request.instructions
        assert len(instr) <= budget, f"{level} translation instructions too large: {len(instr)}"
        assert instr.count("Оформление русской прямой речи и стиль перевода:") == 1
        assert instr.count("Дисциплина словарных подсказок (glossary_hints) и языковых заметок (language_notes):") == 1
        assert instr.count("Политика имён (по звучанию):") == 1
        assert instr.count("Политика надёжности translation-context-v2:") == 1
        assert instr.count("Независимый канал произношения") == 1
        assert "Previously in" not in instr
        assert "reader_chapter_summary" not in instr
        assert "content_evidence" not in instr
        if level == "a2":
            assert "инфинитиву с «to»" in instr
        else:
            assert "инфинитиву с «to»" not in instr
            assert "с «to»" not in instr
        assert "translated_excerpt" in instr
        assert "GLOSSARY_ONLY" in instr
        assert "[^1]" in instr


@pytest.mark.parametrize("pack_version", [1, 2])
@pytest.mark.parametrize("level", ["a2", "b2"])
def test_wp2_english_help_translation_isolation_for_v1_and_v2(pack_version: int, level: str) -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    doc, section = _sample_doc(
        texts=("First sentence. Second sentence.", "Roses are red\nViolets are blue"),
        block_types=(BlockType.PARAGRAPH, BlockType.POEM),
        segments_on_first=True,
    )
    items = (
        TreatmentPlanItem(section.blocks[0].id, BlockTreatment.READ_AS_IS),
        TreatmentPlanItem(section.blocks[1].id, BlockTreatment.READ_AS_IS),
    )
    unit = TranslationUnit.of_blocks(id="u-eh", blocks=section.blocks, plan=TreatmentPlan(section.id, items))
    analysis = _sample_analysis(section, items)
    templates = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level=level,
        profile="content-plan-v3",
        english_help=True,
        name_translation_policy=sound,
        pronunciation_help_enabled=True,
        prompt_pack_version=pack_version,
    )
    builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        reader_level=level,
        prompt_templates=templates,
        name_translation_policy=sound,
    )
    ctx = builder.for_translation_unit(
        document=doc,
        section=section,
        unit=unit,
        analysis=analysis,
        glossary=GlossarySnapshot(),
        policy_version=CURRENT_TRANSLATION_POLICY,
    )
    instr = ctx.request.instructions
    if pack_version == 2:
        assert len(instr) <= 4_000, f"EH {level} too large: {len(instr)}"
        assert "Дисциплина словарных подсказок" not in instr
        assert "Ермоловича" not in instr
        assert "segments=[]" in instr
        assert "(только для контекста, в blocks не возвращать)" in instr
    assert "Оформление русской прямой речи" not in instr
    assert "Ставь «ё»" not in instr
    assert "content_evidence" not in instr
    assert _SEGMENT_TRANSLATION_RULE not in instr
    assert _POEM_TRANSLATION_RULE not in instr
    assert _GLOSSARY_ONLY_HINTS_RULE not in instr
    assert "Политика надёжности translation-context-v2 (English Help):" in instr
    assert "Требования к форме блоков этого запроса:" not in ctx.request.input_text


def test_wp2_translation_v9_target_language_non_ru_omits_russian_rules() -> None:
    prompt = translation_prompt("en", "de-DE", "b2", scope="unit")
    assert "Ставь «ё»" not in prompt
    assert "«— »" not in prompt
    assert "кавычки-ёлочки" not in prompt
    assert "Стиль перевода (de-DE):" in prompt


def test_wp2_translation_v9_prefix_stability_and_lazy_input_preserves_shape() -> None:
    doc, section = _sample_doc(
        texts=(
            "Before paragraph.",
            "Alpha went home. Beta stayed.",
            "Roses are red\nViolets are blue",
            "After paragraph.",
        ),
        block_types=(BlockType.PARAGRAPH, BlockType.PARAGRAPH, BlockType.POEM, BlockType.PARAGRAPH),
    )
    seg_block = replace(
        section.blocks[1],
        segments=(
            BlockSegment(0, len("Alpha went home. "), 0),
            BlockSegment(len("Alpha went home. "), len(section.blocks[1].text), 1),
        ),
    )
    section = replace(section, blocks=(section.blocks[0], seg_block, section.blocks[2], section.blocks[3]))
    doc = replace(doc, sections=(section,))
    plan_items = (
        TreatmentPlanItem(section.blocks[0].id, BlockTreatment.TRANSLATE),
        TreatmentPlanItem(
            seg_block.id,
            BlockTreatment.TRANSLATE,
            (BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE),
            (0, 1),
        ),
        TreatmentPlanItem(section.blocks[2].id, BlockTreatment.TRANSLATE),
        TreatmentPlanItem(section.blocks[3].id, BlockTreatment.GLOSSARY_ONLY),
    )
    analysis = _sample_analysis(section, plan_items)
    glossary = GlossarySnapshot()
    templates = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        profile="content-plan-v3",
    )
    builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        reader_level="a2",
        prompt_templates=templates,
    )

    u_plain = TranslationUnit.of_blocks(
        id="u-plain",
        blocks=(section.blocks[0],),
        plan=TreatmentPlan(section.id, (plan_items[0],)),
    )
    u_mixed = TranslationUnit.of_blocks(
        id="u-mixed",
        blocks=(seg_block, section.blocks[3]),
        plan=TreatmentPlan(section.id, (plan_items[1], plan_items[3])),
    )
    u_poem = TranslationUnit.of_blocks(
        id="u-poem",
        blocks=(section.blocks[2],),
        plan=TreatmentPlan(section.id, (plan_items[2],)),
    )

    c_plain = builder.for_translation_unit(
        document=doc, section=section, unit=u_plain, analysis=analysis, glossary=glossary,
        policy_version=CURRENT_TRANSLATION_POLICY,
    )
    c_mixed = builder.for_translation_unit(
        document=doc, section=section, unit=u_mixed, analysis=analysis, glossary=glossary,
        policy_version=CURRENT_TRANSLATION_POLICY,
    )
    c_poem = builder.for_translation_unit(
        document=doc, section=section, unit=u_poem, analysis=analysis, glossary=glossary,
        policy_version=CURRENT_TRANSLATION_POLICY,
    )

    assert c_plain.request.instructions == c_mixed.request.instructions == c_poem.request.instructions
    assert "Требования к форме блоков этого запроса:" not in c_plain.request.input_text
    assert "Требования к форме блоков этого запроса:" in c_mixed.request.input_text
    assert _SEGMENT_TRANSLATION_RULE in c_mixed.request.input_text
    assert _GLOSSARY_ONLY_HINTS_RULE in c_mixed.request.input_text
    assert _POEM_TRANSLATION_RULE in c_poem.request.input_text

    # without_optional_neighbours() must preserve shape_instructions via _LazyTranslationInput
    assert c_mixed.has_optional_neighbours
    stripped = c_mixed.without_optional_neighbours()
    assert "До блока:" not in stripped.request.input_text
    assert "Требования к форме блоков этого запроса:" in stripped.request.input_text
    assert _SEGMENT_TRANSLATION_RULE in stripped.request.input_text


# ---------------------------------------------------------------------------
# WP3: Analysis v9 budgets, rules, no leaks, stable prefix
# ---------------------------------------------------------------------------


def test_wp3_analysis_v9_budgets_and_invariants() -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    narr = narrative_prompt("en", "ru", sound)
    ped_a2 = pedagogical_prompt("en", "ru", "a2")
    ped_b1 = pedagogical_prompt("en", "ru", "b1")
    ped_b2 = pedagogical_prompt("en", "ru", "b2")
    ped_c1 = pedagogical_prompt("en", "ru", "c1")
    ped_eh_a2 = pedagogical_english_help_prompt("en", "a2")
    ped_eh_b2 = pedagogical_english_help_prompt("en", "b2")
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter", name_policy=sound)
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)
    mono_eh = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", english_help=True, name_policy=sound)

    assert len(narr) <= 9_800, f"Narrative too large: {len(narr)}"
    assert len(ped_a2) <= 9_500, f"Pedagogical A2 too large: {len(ped_a2)}"
    assert len(ped_b1) <= 7_000, f"Pedagogical B1 too large: {len(ped_b1)}"
    assert len(ped_b2) <= 7_000, f"Pedagogical B2 too large: {len(ped_b2)}"
    assert len(ped_c1) <= 7_000, f"Pedagogical C1 too large: {len(ped_c1)}"
    assert len(ped_eh_a2) <= 3_800, f"Pedagogical EH A2 too large: {len(ped_eh_a2)}"
    assert len(ped_eh_b2) <= 3_800, f"Pedagogical EH B2 too large: {len(ped_eh_b2)}"
    assert len(mono_a2) <= 15_000, f"Monolithic v5 A2 chapter too large: {len(mono_a2)}"
    assert len(mono_a2_frag) <= 15_000, f"Monolithic v5 A2 fragment too large: {len(mono_a2_frag)}"

    # No omitted strict properties or leaked rules in Pedagogical
    for ped in (ped_a2, ped_b1, ped_b2, ped_c1, ped_eh_a2, ped_eh_b2):
        assert "Ермоловича" not in ped
        assert "Дисциплина словарных подсказок" not in ped
        assert "before_you_read_evidence" not in ped
        assert "owner_block_id" in ped
        assert "bN.M" in ped

    # Narrative validations
    assert "не группу через «and»" in narr
    assert "[start_block_id..end_block_id]" in narr
    assert "anchor {block_id, quote}" in narr

    # A2 reader_chapter_summary fixed tense rule & no BYR leak
    assert "reader_chapter_summary" in ped_a2
    assert "события, случившиеся до текущей сцены, передавай в прошедшем времени" in ped_a2
    assert "без переносов строк (\\n)" in ped_a2
    assert "before_you_read: []" in ped_a2
    assert "BYR" not in ped_a2

    # B1-C1 must not mention reader_chapter_summary
    for ped in (ped_b1, ped_b2, ped_c1, ped_eh_b2):
        assert "reader_chapter_summary" not in ped

    # Monolithic EH & fragment
    assert 'treatment="READ_AS_IS"' in mono_eh
    assert "Не добавляй русские объяснения" in mono_eh
    assert "переданный фрагмент главы" in mono_eh


def test_wp3_analysis_v9_prefix_stability_across_fragments_and_sections() -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    doc_normal, sec_normal = _sample_doc(section_title="Chapter 1")
    doc_front, sec_front = _sample_doc(section_title="Title page", source_resource_path="titlepage.xhtml")
    templates = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        profile="content-plan-v3",
        name_translation_policy=sound,
    )
    builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        reader_level="a2",
        prompt_templates=templates,
        name_translation_policy=sound,
    )
    frag0 = ChapterFragment(order=0, blocks=(sec_normal.blocks[0],))
    frag1 = ChapterFragment(order=1, blocks=(sec_normal.blocks[1],))
    findings = FragmentFindings(summary="Arthur walked in.", instructions="- Crisp.", expressions=())

    n_whole = builder.for_chapter_narrative_analysis(doc_normal, sec_normal)
    n_front = builder.for_chapter_narrative_analysis(doc_front, sec_front)
    n_frag0 = builder.for_chapter_narrative_analysis(doc_normal, sec_normal, fragment=frag0, fragment_count=2)
    n_frag1 = builder.for_chapter_narrative_analysis(
        doc_normal, sec_normal, fragment=frag1, fragment_count=2, findings=findings
    )
    assert (
        n_whole.request.instructions
        == n_front.request.instructions
        == n_frag0.request.instructions
        == n_frag1.request.instructions
    )
    assert "Особенности этого раздела/фрагмента:" in n_front.request.input_text
    assert "служебный раздел" in n_front.request.input_text
    assert "Особенности этого раздела/фрагмента:" in n_frag1.request.input_text
    assert "равномерно с первого до последнего диалогового блока" in n_frag1.request.input_text
    assert "добавляй только новые указания" in n_frag1.request.input_text

    p_whole = builder.for_chapter_pedagogical_analysis(
        doc_normal, sec_normal, narrative_summary="Arthur walked in."
    )
    p_frag1 = builder.for_chapter_pedagogical_analysis(
        doc_normal, sec_normal, narrative_summary="Arthur walked in.", fragment=frag1, fragment_count=2
    )
    assert p_whole.request.instructions == p_frag1.request.instructions
    assert "Фрагментная проверка:" in p_frag1.request.input_text
    assert "Фрагментная проверка:" not in p_frag1.request.instructions

    # B2 pedagogical retains BYR limit line in input_text
    b2_templates = snapshot_prompt_templates(
        source_language="en", target_language="ru", reader_level="b2", profile="content-plan-v3"
    )
    b2_builder = ContextBuilder(
        content_plan_profile="content-plan-v3", reader_level="b2", prompt_templates=b2_templates
    )
    p_b2 = b2_builder.for_chapter_pedagogical_analysis(
        doc_normal, sec_normal, narrative_summary="Arthur walked in."
    )
    assert "В этом ответе не больше 10 BYR." in p_b2.request.input_text


# ---------------------------------------------------------------------------
# WP4: Universality invariant & v9 snapshot contract & v8 narrative_input_sha256 compat
# ---------------------------------------------------------------------------


def test_wp4_v9_snapshot_keys_and_universality_invariant() -> None:
    for level in ("a2", "b1", "b2", "c1"):
        for strategy in (NameTranslationStrategy.SOUND, NameTranslationStrategy.MEANING):
            policy = NameTranslationPolicy(version=1, strategy=strategy)
            for english_help in (False, True):
                snap = snapshot_prompt_templates(
                    source_language="en",
                    target_language="ru",
                    reader_level=level,
                    profile="content-plan-v3",
                    english_help=english_help,
                    name_translation_policy=policy,
                    pronunciation_help_enabled=True,
                )
                assert snap["prompt_pack_version"] == 2
                assert snap["analysis_contract_version"] == 5
                assert "content_analysis" not in snap
                assert "content_processing" not in snap
                assert "learner_quality" not in snap
                if english_help:
                    assert snap["english_help"] == f"enabled for {level.upper()}"
                    assert "english_help_processing" in snap
                else:
                    assert "english_help" not in snap
                    assert "english_help_processing" not in snap

                combined = "\n".join(v for v in snap.values() if isinstance(v, str))
                for token in _BOOK_SPECIFIC_FORBIDDEN_TOKENS:
                    assert token not in combined, (
                        f"Forbidden book-specific token {token!r} found in v9 snapshot "
                        f"({level}, {strategy.value}, eh={english_help})"
                    )


def test_wp4_frozen_v8_templates_reproduce_legacy_narrative_sha256() -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    doc, section = _sample_doc()
    v8_snap = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        profile="content-plan-v3",
        name_translation_policy=sound,
        prompt_pack_version=1,
    )
    assert "prompt_pack_version" not in v8_snap
    b_v8 = ContextBuilder(
        content_plan_profile="content-plan-v3",
        reader_level="a2",
        prompt_templates=v8_snap,
        name_translation_policy=sound,
    )
    b_v9 = ContextBuilder(
        content_plan_profile="content-plan-v3",
        reader_level="a2",
        prompt_templates=snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level="a2",
            profile="content-plan-v3",
            name_translation_policy=sound,
            prompt_pack_version=2,
        ),
        name_translation_policy=sound,
    )
    # v8 and v9 produce distinct deterministic hashes while v8 keeps legacy behavior
    h_v8_a = b_v8.narrative_input_sha256(doc, section)
    h_v8_b = b_v8.narrative_input_sha256(doc, section)
    h_v9 = b_v9.narrative_input_sha256(doc, section)
    assert h_v8_a == h_v8_b
    assert h_v8_a != h_v9


# ---------------------------------------------------------------------------
# WP5: Illustrations 7-stage prompt hygiene & Field(description=...) contracts
# ---------------------------------------------------------------------------


def test_wp5_illustrations_stage_instructions_budget_universality_and_rules() -> None:
    total_chars = sum(len(text) for text in _STAGE_INSTRUCTIONS.values())
    assert total_chars <= 9_200, f"Total illustration instructions too large: {total_chars}"
    combined = "\n".join(_STAGE_INSTRUCTIONS.values())
    for forbidden in (*_BOOK_SPECIFIC_FORBIDDEN_TOKENS, "локализации"):
        assert forbidden not in combined

    assert "reveals_future_spoiler" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    assert "без кириллицы" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]
    assert "evidence_fact_ids" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.ALIAS]
    assert "Локации" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.ALIAS]
    assert "без кириллицы" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.DESIGN]
    assert "compact_description_en" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.FACT_SCOPE]
    assert "assumptions_ru=[]" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.FACT_SCOPE]
    assert "не раньше последней цитатной опоры" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.CANDIDATES]
    assert "rejected_reasons_ru" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.SELECTION]
    assert "balloon" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    assert "assumptions_ru=[]" in _STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]

    sel_strict = strict_json_schema(IllustrationSelectionSchema)
    assert "selected_candidate_ids" in sel_strict["properties"]["selection_reasons_ru"]["description"]
    cand_strict = strict_json_schema(IllustrationCandidateEventSchema)
    assert "при совпадении" in cand_strict["properties"]["participant_names"]["description"]
    assert "при совпадении" in cand_strict["properties"]["location_names"]["description"]
    prompt_strict = strict_json_schema(IllustrationPromptSchema)
    assert "used_design_keys" in prompt_strict["properties"]["depicted_entity_ids"]["description"]


def test_wp5_compact_treatment_guidance_and_eh_prompt_smoke() -> None:
    for level in ("a2", "b1", "b2", "c1"):
        assert compact_treatment_guidance(level)
        eh = english_help_translation_prompt(level)
        assert "fragment_assistances" in eh
        assert "READ_AS_IS" in eh


def test_wp1_book_runtime_and_illustration_source_reject_bad_prompt_pack_version() -> None:
    from linguary.adapters.config.settings import (
        AppSettings,
        LLMSettings,
        ReadingSettings,
        StorageSettings,
    )
    from linguary.application.book_conditions import ConditionsError
    from linguary.application.illustration_source import IllustrationSource
    from linguary.composition.book_runtime import BookRuntimeResolver, conditions_payload
    from linguary.domain.illustrations import IllustrationReasonCode

    settings = AppSettings(
        llm=LLMSettings(api_key="test-key", proxy_mode="direct"),
        reading=ReadingSettings(reader_level="b2"),
        storage=StorageSettings(data_root="/tmp/linguary-test"),
    )
    book = SimpleNamespace(
        id="book-1",
        source_language="en",
        target_language="ru",
        source_epub_path="/tmp/book.epub",
    )
    runtime = SimpleNamespace(current=SimpleNamespace(settings=settings))
    resolver = BookRuntimeResolver(service=SimpleNamespace(uow=None), runtime=runtime, factory=lambda s, conditions=None: None)

    for bad_pack in (3, True, "2"):
        payload = conditions_payload(book, settings, 1, "content-plan-v3")
        payload["prompt_templates"] = {**payload["prompt_templates"], "prompt_pack_version": bad_pack}
        payload["prompt_sha256"] = payload_digest(payload["prompt_templates"])
        cond = BookConditions(id=str(uuid4()), book_id="book-1", revision=1, payload=payload, created_at=datetime.now(UTC))
        with pytest.raises(ConditionsError, match="conditions_unavailable"):
            resolver.settings_for(cond)

    # legacy-v1 B2 with prompt_pack_version=2 must fail closed
    legacy_payload = conditions_payload(book, settings, 1, "legacy-v1")
    legacy_payload["prompt_templates"] = {**legacy_payload["prompt_templates"], "prompt_pack_version": 2}
    legacy_payload["prompt_sha256"] = payload_digest(legacy_payload["prompt_templates"])
    legacy_cond = BookConditions(
        id=str(uuid4()), book_id="book-1", revision=1, payload=legacy_payload, created_at=datetime.now(UTC)
    )
    with pytest.raises(ConditionsError, match="conditions_unavailable"):
        resolver.settings_for(legacy_cond)

    # illustration_source fails closed with SOURCE_INCOMPATIBLE on bad prompt_pack_version or missing contract v5
    ill_source = IllustrationSource(
        language_detector=SimpleNamespace(),  # type: ignore[arg-type]
        source_digest_fn=lambda _path: "src-sha",
    )
    for bad_templates_patch in (
        {"prompt_pack_version": 3},
        {"prompt_pack_version": True},
        {"prompt_pack_version": "2"},
    ):
        bad_ill_payload = conditions_payload(book, settings, 1, "content-plan-v3")
        bad_ill_payload["staged_analysis"] = True
        bad_ill_payload["source_sha256"] = "src-sha"
        bad_ill_payload["prompt_templates"] = {**bad_ill_payload["prompt_templates"], **bad_templates_patch}
        bad_ill_payload["prompt_sha256"] = payload_digest(bad_ill_payload["prompt_templates"])
        bad_ill_cond = BookConditions(
            id=str(uuid4()), book_id="book-1", revision=1, payload=bad_ill_payload, created_at=datetime.now(UTC)
        )
        tx = SimpleNamespace(
            books=SimpleNamespace(get=lambda bid: book),
            work=SimpleNamespace(latest_conditions=lambda bid, c=bad_ill_cond: c),
        )
        snap = ill_source.snapshot(tx, "book-1")  # type: ignore[arg-type]
        assert snap.compatible is False
        assert snap.reason_code == IllustrationReasonCode.SOURCE_INCOMPATIBLE.value


def test_v9_ab_finding_safeguards_present_in_prompts() -> None:
    from linguary.application.prompts.shared import pronunciation_candidates_rule

    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    tr_a2 = translation_prompt("en", "ru", "a2", scope="unit", name_policy=sound)
    narr = narrative_prompt("en", "ru", sound)
    pron = pronunciation_candidates_rule("a2")

    # Russian quote punctuation, broken thoughts, ellipsis, lowercase continuation
    assert "ЗА закрывающей кавычкой" in tr_a2
    assert "типографское многоточие" in tr_a2
    assert "не закрывай кавычки перед ремаркой" in tr_a2
    assert "продолжение авторского текста со строчной буквы" in tr_a2
    # A2 glossary_hints to-infinitive & no clauses
    assert "придаточные предложения и целые клаузы" in tr_a2
    assert "ровно одно точное контекстное значение" in tr_a2
    # A1 pronunciation spam exclusion & restraint
    assert "базовую высокочастотную лексику уровня A1" in pron
    assert "0–3 действительно трудных слова на абзац" in pron
    # Analysis glossary lowercase titles, no open dilemmas, setting details
    assert "Титулы перед именем пиши со строчной" in narr
    assert "без открытых дилемм" in narr
    assert "сквозные предметы и реалии сеттинга главы" in narr

    # Non-Russian target language must not receive Russian-specific punctuation/title rules
    narr_de = narrative_prompt("en", "de", sound)
    tr_de = translation_prompt("en", "de", "a2", scope="unit", name_policy=sound)
    assert "Титулы перед именем пиши со строчной" not in narr_de
    assert "мистера" not in narr_de
    assert "ЗА закрывающей кавычкой" not in tr_de
    assert "типографское многоточие" not in tr_de
    assert "не закрывай кавычки перед ремаркой" not in tr_de


