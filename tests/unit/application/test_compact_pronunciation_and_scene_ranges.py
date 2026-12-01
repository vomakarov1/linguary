"""Tests for Task 2.5: compact pronunciation v2 wiring and scene block ranges in _scene_context."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from processing_fakes import BOOK_ID, SECTION_ID, make_blocks, make_unit

from linguary.adapters.config.settings import AppSettings, CheckSettings, LLMSettings
from linguary.application.book_conditions import (
    BookConditionsService,
    ConditionsError,
    payload_digest,
)
from linguary.application.context_builder import (
    ContextBuilder,
    ContextBuildError,
    _scene_context,
    snapshot_prompt_templates,
)
from linguary.application.prompts.shared import (
    pronunciation_candidates_compact_rule,
    pronunciation_candidates_rule,
)
from linguary.composition.book_runtime import (
    BookRuntimeResolver,
    check_settings_from_mapping,
    conditions_payload,
)
from linguary.domain import (
    BlockTreatment,
    BookMetadata,
    CanonicalDocument,
    ChapterAnalysis,
    DocumentBlock,
    DocumentSection,
    GlossarySnapshot,
    TranslationUnit,
    TreatmentPlan,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import Scene


def _make_settings(*, compact_pronunciation: bool = False) -> AppSettings:
    return AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.example.com/v1",
            model="gpt-test",
            api_key="sk-test-1",
            proxy_mode="direct",
        ),
        checks=CheckSettings(
            compact_pronunciation_candidates=compact_pronunciation,
        ),
    )


def _make_section(blocks: tuple[DocumentBlock, ...]) -> DocumentSection:
    return DocumentSection(
        id=SECTION_ID,
        document_id=BOOK_ID,
        title="Chapter 1",
        order=0,
        source_resource_path=f"{SECTION_ID}.xhtml",
        blocks=blocks,
    )


def _make_document(section: DocumentSection) -> CanonicalDocument:
    return CanonicalDocument(
        id=BOOK_ID,
        metadata=BookMetadata(title="Test Book", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )


def _make_analysis(
    unit: TranslationUnit,
    *,
    scenes: tuple[Scene, ...] = (),
) -> ChapterAnalysis:
    plan = TreatmentPlan.of_treatments(
        unit.section_id,
        ((item.block.id, item.treatment) for item in unit.items),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=unit.section_id,
        treatment_plan=plan,
        translation_instructions="Keep it natural.",
        chapter_summary="A test chapter.",
        expected_block_ids=unit.block_ids,
    )
    return replace(analysis, scenes=scenes)


def _make_book_conditions_service(
    settings: AppSettings,
    *,
    omit_compact_key: bool = False,
) -> tuple[BookConditionsService, Any, Any]:
    book = SimpleNamespace(
        id="book-1",
        source_language="en",
        target_language="ru",
        source_epub_path="/tmp/test.epub",
    )
    saved: list[BookConditions] = []

    class _Work:
        def latest_conditions(self, book_id: str) -> BookConditions | None:
            return saved[-1] if saved else None

        def add_conditions(self, conditions: BookConditions) -> None:
            saved.append(conditions)

    tx = SimpleNamespace(work=_Work())

    def snapshot_factory(current_book: Any, revision: int) -> dict[str, Any]:
        payload = conditions_payload(current_book, settings, revision, "content-plan-v3")
        if omit_compact_key:
            payload["checks"].pop("compact_pronunciation_candidates", None)
        return payload

    service = BookConditionsService(
        unit_of_work=SimpleNamespace(),
        snapshot_factory=snapshot_factory,
        settings_revision=lambda: 1,
        source_digest=lambda _: "digest-sha256",
    )
    return service, tx, book


# ---------------------------------------------------------------------------
# 1. BookConditionsService.create + compact_pronunciation_candidates
# ---------------------------------------------------------------------------


def test_book_conditions_compact_pronunciation_true_writes_v2_and_compact_rule() -> None:
    service, tx, book = _make_book_conditions_service(
        _make_settings(compact_pronunciation=True),
    )

    conditions = service.create(
        tx,
        book,
        1,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )

    assert conditions.payload["checks"]["compact_pronunciation_candidates"] is True
    templates = conditions.payload["prompt_templates"]
    assert templates["pronunciation_candidates_version"] == 2
    assert templates["pronunciation_processing"] == pronunciation_candidates_compact_rule("b2")
    assert conditions.payload["prompt_sha256"] == payload_digest(templates)


def test_book_conditions_compact_pronunciation_false_writes_v1_and_standard_rule() -> None:
    service, tx, book = _make_book_conditions_service(
        _make_settings(compact_pronunciation=False),
    )

    conditions = service.create(
        tx,
        book,
        1,
        pronunciation_help_enabled=True,
        pronunciation_variant="us",
    )

    assert conditions.payload["checks"]["compact_pronunciation_candidates"] is False
    templates = conditions.payload["prompt_templates"]
    assert templates["pronunciation_candidates_version"] == 1
    assert templates["pronunciation_processing"] == pronunciation_candidates_rule("b2")
    assert conditions.payload["prompt_sha256"] == payload_digest(templates)


def test_book_conditions_partial_checks_defaults_compact_pronunciation_to_false() -> None:
    service, tx, book = _make_book_conditions_service(
        _make_settings(compact_pronunciation=False),
        omit_compact_key=True,
    )

    conditions = service.create(
        tx,
        book,
        1,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )

    assert conditions.payload["checks"]["compact_pronunciation_candidates"] is False
    assert conditions.payload["prompt_templates"]["pronunciation_candidates_version"] == 1


def test_book_conditions_pronunciation_disabled_omits_version_even_when_compact_true() -> None:
    service, tx, book = _make_book_conditions_service(
        _make_settings(compact_pronunciation=True),
    )

    conditions = service.create(
        tx,
        book,
        1,
        reader_level="a2",
        pronunciation_help_enabled=False,
    )

    assert conditions.payload["checks"]["compact_pronunciation_candidates"] is True
    assert "pronunciation_candidates_version" not in conditions.payload["prompt_templates"]
    assert "pronunciation_processing" not in conditions.payload["prompt_templates"]


# ---------------------------------------------------------------------------
# 2. snapshot_prompt_templates + ContextBuilder validation & _unit_blocks
# ---------------------------------------------------------------------------


def test_snapshot_prompt_templates_forwards_pronunciation_candidates_version() -> None:
    v2 = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        pronunciation_help_enabled=True,
        pronunciation_candidates_version=2,
    )
    assert v2["pronunciation_candidates_version"] == 2
    assert v2["pronunciation_processing"] == pronunciation_candidates_compact_rule("a2")

    v1 = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        pronunciation_help_enabled=True,
        pronunciation_candidates_version=1,
    )
    assert v1["pronunciation_candidates_version"] == 1
    assert v1["pronunciation_processing"] == pronunciation_candidates_rule("a2")

    disabled = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        pronunciation_help_enabled=False,
        pronunciation_candidates_version=2,
    )
    assert "pronunciation_candidates_version" not in disabled
    assert "pronunciation_processing" not in disabled


@pytest.mark.parametrize("bad_version", [0, 3, -1, True, False, "2"])
def test_snapshot_prompt_templates_rejects_invalid_pronunciation_version(
    bad_version: Any,
) -> None:
    with pytest.raises(ContextBuildError):
        snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level="b2",
            pronunciation_help_enabled=True,
            pronunciation_candidates_version=bad_version,
        )


@pytest.mark.parametrize("version", [1, 2])
def test_context_builder_accepts_pronunciation_versions_and_formats_unit_blocks(
    version: int,
) -> None:
    from linguary.application.translation_policy import CURRENT_TRANSLATION_POLICY

    templates = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="b2",
        pronunciation_help_enabled=True,
        pronunciation_candidates_version=version,
    )
    blocks = make_blocks(3, text="A thoroughly curious sentence.")
    section = _make_section(blocks)
    full_unit = make_unit(
        blocks,
        treatments=(
            BlockTreatment.TRANSLATE,
            BlockTreatment.READ_AS_IS,
            BlockTreatment.READ_AS_IS,
        ),
    )
    unit = make_unit(
        blocks[:2],
        treatments=(BlockTreatment.TRANSLATE, BlockTreatment.READ_AS_IS),
    )
    analysis = _make_analysis(full_unit)
    builder = ContextBuilder(reader_level="b2", prompt_templates=templates)

    ctx = builder.for_translation_unit(
        document=_make_document(section),
        section=section,
        unit=unit,
        analysis=analysis,
        glossary=GlossarySnapshot(entries=()),
        policy_version=CURRENT_TRANSLATION_POLICY,
    )

    assert ctx.request.pronunciation_candidates_version == version
    without_neighbours_text = ctx.without_optional_neighbours().request.input_text
    expected_phrase = (
        "ссылайся на b2 в block_id."
        if version == 2
        else "ссылайся на b2 в anchor.block_id."
    )
    for rendered in (ctx.request.input_text, without_neighbours_text):
        assert expected_phrase in rendered
        if version == 2:
            assert "anchor.block_id" not in rendered


@pytest.mark.parametrize("bad_version", [0, 3, -1, True, False, "2"])
def test_context_builder_rejects_invalid_pronunciation_version(bad_version: Any) -> None:
    templates = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="b2",
        pronunciation_help_enabled=True,
        pronunciation_candidates_version=1,
    )
    with pytest.raises(ContextBuildError):
        ContextBuilder(
            reader_level="b2",
            prompt_templates=templates | {"pronunciation_candidates_version": bad_version},
        )


def test_context_builder_rejects_v2_without_pronunciation_processing() -> None:
    templates = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="b2",
        pronunciation_help_enabled=True,
        pronunciation_candidates_version=2,
    )
    templates.pop("pronunciation_processing")
    with pytest.raises(ContextBuildError):
        ContextBuilder(reader_level="b2", prompt_templates=templates)


# ---------------------------------------------------------------------------
# 3. BookRuntimeResolver.settings_for & check_settings_from_mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compact", [False, True])
def test_book_runtime_settings_for_accepts_pronunciation_v1_and_v2_and_roundtrips_checks(
    compact: bool,
) -> None:
    settings = _make_settings(compact_pronunciation=compact)
    service, tx, book = _make_book_conditions_service(settings)
    conditions = service.create(
        tx,
        book,
        1,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )
    runtime = SimpleNamespace(current=SimpleNamespace(settings=settings))
    resolver = BookRuntimeResolver(service, runtime, lambda *a, **kw: None)

    resolved = resolver.settings_for(conditions)

    expected_version = 2 if compact else 1
    assert conditions.payload["prompt_templates"]["pronunciation_candidates_version"] == expected_version
    assert resolved.checks.compact_pronunciation_candidates is compact


@pytest.mark.parametrize("bad_version", [0, 3, -1, True, False, "2"])
def test_book_runtime_settings_for_rejects_invalid_pronunciation_version(
    bad_version: Any,
) -> None:
    settings = _make_settings(compact_pronunciation=True)
    service, tx, book = _make_book_conditions_service(settings)
    conditions = service.create(
        tx,
        book,
        1,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )
    bad_templates = {
        **conditions.payload["prompt_templates"],
        "pronunciation_candidates_version": bad_version,
    }
    tampered = replace(
        conditions,
        payload={
            **conditions.payload,
            "prompt_templates": bad_templates,
            "prompt_sha256": payload_digest(bad_templates),
        },
    )
    runtime = SimpleNamespace(current=SimpleNamespace(settings=settings))
    resolver = BookRuntimeResolver(service, runtime, lambda *a, **kw: None)

    with pytest.raises(ConditionsError, match="conditions_unavailable"):
        resolver.settings_for(tampered)


def test_book_runtime_settings_for_rejects_v2_when_pronunciation_disabled() -> None:
    settings = _make_settings(compact_pronunciation=True)
    service, tx, book = _make_book_conditions_service(settings)
    conditions = service.create(
        tx,
        book,
        1,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )
    tampered = replace(
        conditions,
        payload={
            **conditions.payload,
            "pronunciation_help_enabled": False,
            "pronunciation_variant": None,
        },
    )
    runtime = SimpleNamespace(current=SimpleNamespace(settings=settings))
    resolver = BookRuntimeResolver(service, runtime, lambda *a, **kw: None)

    with pytest.raises(ConditionsError, match="conditions_unavailable"):
        resolver.settings_for(tampered)


def test_check_settings_from_mapping_handles_compact_pronunciation_and_legacy_missing_key() -> None:
    legacy = check_settings_from_mapping({"glossary_confidence_threshold": 0.75})
    assert legacy.compact_pronunciation_candidates is False

    enabled = check_settings_from_mapping({"compact_pronunciation_candidates": True})
    assert enabled.compact_pronunciation_candidates is True

    disabled = check_settings_from_mapping({"compact_pronunciation_candidates": False})
    assert disabled.compact_pronunciation_candidates is False


# ---------------------------------------------------------------------------
# 4. _scene_context block ranges
# ---------------------------------------------------------------------------


def test_scene_context_single_scene_keeps_header_unchanged_without_block_range_line() -> None:
    blocks = make_blocks(4, text="Paragraph text.")
    section = _make_section(blocks)
    unit = make_unit(blocks)
    scenes = (
        Scene(
            "s1",
            0,
            blocks[0].id,
            blocks[3].id,
            "A quiet breakfast.",
            location="Kitchen",
            participants=("Harry", "Petunia"),
        ),
    )
    analysis = _make_analysis(unit, scenes=scenes)

    rendered = _scene_context(analysis, section, unit)

    assert rendered == (
        "Текущая сцена главы:\n"
        "Место: Kitchen\n"
        "Участники: Harry, Petunia\n"
        "A quiet breakfast."
    )
    assert "Блоки сцены:" not in rendered
    assert "Блок сцены:" not in rendered


def test_scene_context_multiple_scenes_adds_block_range_and_single_block_lines() -> None:
    blocks = make_blocks(16, text="Paragraph text.")
    section = _make_section(blocks)
    unit = make_unit(blocks)
    scenes = (
        Scene(
            "s1",
            0,
            blocks[0].id,
            blocks[13].id,
            "Long hallway walk.",
            location="Corridor",
            participants=("Harry", "Ron"),
        ),
        Scene(
            "s2",
            1,
            blocks[14].id,
            blocks[14].id,
            "Brief knock on the door.",
            location="Doorway",
            participants=("Hagrid",),
        ),
        Scene(
            "s3",
            2,
            blocks[15].id,
            blocks[15].id,
            "Entering the cabin.",
        ),
    )
    analysis = _make_analysis(unit, scenes=scenes)

    rendered = _scene_context(analysis, section, unit)
    parts = rendered.split("\n\n")
    assert len(parts) == 3

    assert parts[0] == (
        "Текущая сцена главы:\n"
        "Блоки сцены: b1..b14\n"
        "Место: Corridor\n"
        "Участники: Harry, Ron\n"
        "Long hallway walk."
    )
    assert parts[1] == (
        "Текущая сцена главы:\n"
        "Блок сцены: b15\n"
        "Место: Doorway\n"
        "Участники: Hagrid\n"
        "Brief knock on the door."
    )
    assert parts[2] == (
        "Текущая сцена главы:\n"
        "Блок сцены: b16\n"
        "Entering the cabin."
    )


def test_scene_context_multiple_scenes_handles_non_contiguous_unit_aliases() -> None:
    blocks = make_blocks(6, text="Paragraph text.")
    section = _make_section(blocks)
    full_unit = make_unit(blocks)
    scenes = (
        Scene("s1", 0, blocks[0].id, blocks[2].id, "First scene."),
        Scene("s2", 1, blocks[3].id, blocks[5].id, "Second scene."),
    )
    analysis = _make_analysis(full_unit, scenes=scenes)
    # Non-contiguous alias positions for s1 (b1, b2, b4) and s2 (b3, b5).
    sparse_unit: Any = SimpleNamespace(
        block_ids=(blocks[0].id, blocks[1].id, blocks[4].id, blocks[2].id, blocks[5].id),
    )

    rendered = _scene_context(analysis, section, sparse_unit)
    parts = rendered.split("\n\n")
    assert len(parts) == 2
    assert parts[0] == (
        "Текущая сцена главы:\n"
        "Блоки сцены: b1..b2, b4\n"
        "First scene."
    )
    assert parts[1] == (
        "Текущая сцена главы:\n"
        "Блоки сцены: b3, b5\n"
        "Second scene."
    )


def test_analysis_note_groups_keeps_weight_one_for_read_as_is_plan() -> None:
    blocks = make_blocks(6, text="Short sentence.")
    section = _make_section(blocks)
    builder = ContextBuilder(max_unit_blocks=2, max_unit_source_chars=10_000)

    groups = builder._analysis_note_groups(section, blocks)

    assert len(groups) == 3
    assert all(len(group_blocks) == 2 for group_blocks, _ in groups)


def test_context_builder_for_block_regeneration_supports_pronunciation_v2() -> None:
    from linguary.application.translation_policy import CURRENT_TRANSLATION_POLICY

    templates = snapshot_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="b2",
        pronunciation_help_enabled=True,
        pronunciation_candidates_version=2,
    )
    blocks = make_blocks(3, text="A thoroughly curious sentence.")
    section = _make_section(blocks)
    full_unit = make_unit(
        blocks,
        treatments=(
            BlockTreatment.TRANSLATE,
            BlockTreatment.READ_AS_IS,
            BlockTreatment.TRANSLATE,
        ),
    )
    regen_unit = make_unit(
        (blocks[1],),
        treatments=(BlockTreatment.READ_AS_IS,),
    )
    analysis = _make_analysis(full_unit)
    builder = ContextBuilder(reader_level="b2", prompt_templates=templates)

    ctx = builder.for_block_regeneration(
        document=_make_document(section),
        section=section,
        unit=regen_unit,
        analysis=analysis,
        glossary=GlossarySnapshot(entries=()),
        policy_version=CURRENT_TRANSLATION_POLICY,
    )

    assert ctx.request.pronunciation_candidates_version == 2
    assert pronunciation_candidates_compact_rule("b2") in ctx.request.instructions
    assert pronunciation_candidates_rule("b2") not in ctx.request.instructions
    assert ctx.without_optional_neighbours().request.pronunciation_candidates_version == 2
    assert "anchor.block_id" not in ctx.request.input_text
    assert "[b1] режим READ_AS_IS" in ctx.request.input_text


def test_book_runtime_settings_for_pins_packing_ratios_for_legacy_and_explicit_snapshots() -> None:
    live_settings = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.example.com/v1",
            model="gpt-test",
            api_key="sk-test-1",
            proxy_mode="direct",
            scene_boundary_min_fill=0.6,
            read_as_is_block_weight=0.5,
        ),
        checks=CheckSettings(compact_pronunciation_candidates=False),
    )
    service, tx, book = _make_book_conditions_service(live_settings)
    explicit_conditions = service.create(
        tx,
        book,
        1,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )

    legacy_llm_params = dict(explicit_conditions.payload["llm_parameters"])
    legacy_llm_params.pop("scene_boundary_min_fill", None)
    legacy_llm_params.pop("read_as_is_block_weight", None)
    legacy_conditions = replace(
        explicit_conditions,
        payload={
            **explicit_conditions.payload,
            "llm_parameters": legacy_llm_params,
        },
    )

    runtime = SimpleNamespace(current=SimpleNamespace(settings=live_settings))
    resolver = BookRuntimeResolver(service, runtime, lambda *a, **kw: None)

    resolved_legacy = resolver.settings_for(legacy_conditions)
    assert resolved_legacy.llm.scene_boundary_min_fill == pytest.approx(0.4)
    assert resolved_legacy.llm.read_as_is_block_weight == pytest.approx(1.0)

    resolved_explicit = resolver.settings_for(explicit_conditions)
    assert resolved_explicit.llm.scene_boundary_min_fill == pytest.approx(0.6)
    assert resolved_explicit.llm.read_as_is_block_weight == pytest.approx(0.5)
