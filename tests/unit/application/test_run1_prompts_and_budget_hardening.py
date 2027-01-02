"""TDD tests for Task 2.1 (WS-8): A2 methodology, prompts, correction checklist, and all 14 CI prompt budgets."""

from __future__ import annotations

from pathlib import Path

import pytest

from linguary.application.context_builder import (
    ContextBuilder,
    _a2_progression_guidance,
    _a2_word_share_corridor,
    chapter_note_limit,
    snapshot_prompt_templates,
)
from linguary.application.prompts.analysis import (
    compact_treatment_guidance,
    monolithic_v5_prompt,
    narrative_prompt,
    pedagogical_english_help_prompt,
    pedagogical_prompt,
)
from linguary.application.prompts.shared import (
    dialogue_and_style_rules,
    note_discipline_rules,
)
from linguary.application.translation_policy import CURRENT_TRANSLATION_POLICY
from linguary.composition.correction_runtime import (
    CORRECTION_PROMPT_V2,
    CORRECTION_REVIEW_PROMPT,
)
from linguary.domain import (
    BlockTreatment,
    BlockType,
    BookMetadata,
    CanonicalDocument,
    ChapterAnalysis,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    GlossarySnapshot,
    SourceReference,
    TranslationUnit,
    TreatmentPlan,
    TreatmentPlanItem,
)
from linguary.domain.content_plan import ContentPlan
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

_HP1_FORBIDDEN_TOKENS = (
    "GRINGOTTS",
    "Gringotts",
    "Dursley",
    "Petunia",
    "Hogwarts",
    "Hagrid",
    "Dumbledore",
    "Voldemort",
    "Гринготтс",
    "Дурсль",
    "Дёрсли",
    "Хогвартс",
    "Хагрид",
)


@pytest.mark.parametrize("candidate_version", [1, 2])
def test_all_14_prompt_budgets_and_book_neutrality(candidate_version) -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)

    # 1..10: Analysis prompts
    narr = narrative_prompt("en", "ru", sound)
    narr_visual = narrative_prompt("en", "ru", sound, extract_scene_visual_facts=True)
    ped_a2 = pedagogical_prompt("en", "ru", "a2")
    ped_b1 = pedagogical_prompt("en", "ru", "b1")
    ped_b2 = pedagogical_prompt("en", "ru", "b2")
    ped_c1 = pedagogical_prompt("en", "ru", "c1")
    ped_eh_a2 = pedagogical_english_help_prompt("en", "a2")
    ped_eh_b2 = pedagogical_english_help_prompt("en", "b2")
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter", name_policy=sound)
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)

    assert len(narr) <= 9_800, f"narr exceeded budget: {len(narr)}"
    assert len(narr_visual) <= 9_800, f"narr_visual exceeded budget: {len(narr_visual)}"
    assert len(ped_a2) <= 9_500, f"ped_a2 exceeded budget: {len(ped_a2)}"
    assert len(ped_b1) <= 7_000, f"ped_b1 exceeded budget: {len(ped_b1)}"
    assert len(ped_b2) <= 7_000, f"ped_b2 exceeded budget: {len(ped_b2)}"
    assert len(ped_c1) <= 7_000, f"ped_c1 exceeded budget: {len(ped_c1)}"
    assert len(ped_eh_a2) <= 3_800, f"ped_eh_a2 exceeded budget: {len(ped_eh_a2)}"
    assert len(ped_eh_b2) <= 3_800, f"ped_eh_b2 exceeded budget: {len(ped_eh_b2)}"
    assert len(mono_a2) <= 14_700, f"mono_a2 exceeded budget: {len(mono_a2)}"
    assert len(mono_a2_frag) <= 14_700, f"mono_a2_frag exceeded budget: {len(mono_a2_frag)}"

    contextual_examples = ("accurate measurements", "novel approach", "intelligent answer")
    assert all(example in ped_a2.casefold() for example in contextual_examples)
    for instructions in (
        ped_b1, ped_b2, ped_c1, ped_eh_a2, mono_a2, mono_a2_frag,
        pedagogical_prompt("en", "uk", "a2"),
        pedagogical_prompt("de", "ru", "a2"),
    ):
        assert all(example not in instructions.casefold() for example in contextual_examples)

    # 11..14: Full translation unit instructions via ContextBuilder with pronunciation enabled
    blk = DocumentBlock(
        "b1",
        "s1",
        BlockType.PARAGRAPH,
        0,
        "Arthur walked in and looked around.",
        SourceReference("ch1.xhtml", "p[1]"),
    )
    sec = DocumentSection("s1", "book-1", "Chapter 1", 0, "ch1.xhtml", (blk,))
    doc = CanonicalDocument(
        "book-1",
        BookMetadata(title="Test Book", authors=("Author",)),
        "en",
        "ru",
        (sec,),
    )
    plan = TreatmentPlan("s1", (TreatmentPlanItem("b1", BlockTreatment.TRANSLATE),))
    unit = TranslationUnit.of_blocks(id="u1", blocks=(blk,), plan=plan)
    analysis = ChapterAnalysis(
        id="an-1",
        section_id="s1",
        coverage_status=CoverageStatus.COMPLETE,
        treatment_plan=plan,
        glossary_candidates=(),
        translation_instructions="- Keep dialogue crisp.",
        before_you_read=(),
        chapter_summary="Arthur walked in.",
        content_plan=ContentPlan(version=3, profile="content-plan-v3"),
    )
    for lvl, budget in (("a2", 14_500), ("b1", 13_500), ("b2", 13_500), ("c1", 13_500)):
        tpl = snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level=lvl,
            profile="content-plan-v3",
            name_translation_policy=sound,
            pronunciation_help_enabled=True,
            pronunciation_candidates_version=candidate_version,
        )
        cb = ContextBuilder(
            content_plan_profile="content-plan-v3",
            reader_level=lvl,
            prompt_templates=tpl,
            name_translation_policy=sound,
        )
        ctx = cb.for_translation_unit(
            document=doc,
            section=sec,
            unit=unit,
            analysis=analysis,
            glossary=GlossarySnapshot(),
            policy_version=CURRENT_TRANSLATION_POLICY,
        )
        if candidate_version == 2 and lvl != "a2":
            assert len(ctx.request.instructions) <= 13_221 + 200
        assert len(ctx.request.instructions) <= budget, (
            f"tr_unit_{lvl} exceeded budget: {len(ctx.request.instructions)} > {budget}"
        )

    # Book neutrality in owned source files
    for rel_path in (
        "src/linguary/application/context_builder.py",
        "src/linguary/application/prompts/analysis.py",
        "src/linguary/application/prompts/shared.py",
        "src/linguary/composition/correction_runtime.py",
    ):
        src_text = Path(rel_path).read_text(encoding="utf-8")
        for token in _HP1_FORBIDDEN_TOKENS:
            assert token not in src_text, f"Forbidden HP1 token {token!r} found in {rel_path}"

    # WS-8.3: shared.py rules (family "ты", translation/note consistency, contractions "а не", gapped "…")
    rules_ru = dialogue_and_style_rules(target_language="ru")
    assert "семь" in rules_ru and "родител" in rules_ru
    assert "не противореч" in rules_ru or "совпадать по смыслу" in rules_ru or "противоречить" in rules_ru

    notes_a2 = note_discipline_rules("a2", source_language="en", target_language="ru")
    assert "2–4" in notes_a2 and "«…»" in notes_a2
    assert "’s" in notes_a2 and "’d" in notes_a2 and "а не" in notes_a2

    # WS-8.2: analysis.py rules (A2 READ_AS_IS stop-list & growth, family "ты", no forward-only speaker)
    a2_guidance = compact_treatment_guidance("a2")
    assert "1–10" in a2_guidance and "1–12" in a2_guidance
    assert "≤15 слов" in a2_guidance
    assert "GLOSSARY_ONLY" in a2_guidance
    assert "без подлежащего" in a2_guidance
    assert "'d" in a2_guidance or "’d" in a2_guidance
    assert "семь" in narr and "фрагмент" in narr
    assert "позже" in narr or "после реплики" in narr

    # WS-8.3: correction_runtime.py checklist updates
    for prompt in (CORRECTION_PROMPT_V2, CORRECTION_REVIEW_PROMPT):
        assert ". — " in prompt
        assert "it/he/she" in prompt
        assert "противореч" in prompt or "непротивореч" in prompt


def test_short_chapter_note_limit_and_a2_corridors() -> None:
    # 16 blocks / 288 words (~Run 1 Ch4 shape) -> capped to 2 notes
    short_blocks = tuple(
        DocumentBlock(
            f"b{i}",
            "s4",
            BlockType.PARAGRAPH,
            i,
            " ".join(["word"] * 18),
            SourceReference("ch4.xhtml", f"p[{i + 1}]"),
        )
        for i in range(16)
    )
    sec_short = DocumentSection("s4", "book-1", "Ch 4", 3, "ch4.xhtml", short_blocks)
    assert chapter_note_limit(sec_short, per_chapter=8) == 2

    # 16 blocks / 297 words (exact Run 1 Ch4 word count) -> ceil(297 / 250) == 2
    ch4_blocks = tuple(
        DocumentBlock(
            f"c{i}",
            "s4b",
            BlockType.PARAGRAPH,
            i,
            " ".join(["word"] * (27 if i == 0 else 18)),
            SourceReference("ch4b.xhtml", f"p[{i + 1}]"),
        )
        for i in range(16)
    )
    sec_ch4 = DocumentSection("s4b", "book-1", "Ch 4b", 3, "ch4b.xhtml", ch4_blocks)
    assert chapter_note_limit(sec_ch4, per_chapter=8) == 2

    # 45 short dialogue blocks (450 words) MUST NOT be capped down (effective_blocks > 35)
    dlg_blocks = tuple(
        DocumentBlock(
            f"d{i}",
            "s5",
            BlockType.PARAGRAPH,
            i,
            " ".join(["hi"] * 10),
            SourceReference("ch5.xhtml", f"p[{i + 1}]"),
        )
        for i in range(45)
    )
    sec_dlg = DocumentSection("s5", "book-1", "Ch 5", 4, "ch5.xhtml", dlg_blocks)
    assert chapter_note_limit(sec_dlg, per_chapter=8) >= 8

    # 20 long blocks (2400 words >= 2200) MUST NOT be capped down
    long_20_blocks = tuple(
        DocumentBlock(
            f"l{i}",
            "s6",
            BlockType.PARAGRAPH,
            i,
            " ".join(["story"] * 120),
            SourceReference("ch6.xhtml", f"p[{i + 1}]"),
        )
        for i in range(20)
    )
    sec_long_20 = DocumentSection("s6", "book-1", "Ch 6", 5, "ch6.xhtml", long_20_blocks)
    assert chapter_note_limit(sec_long_20, per_chapter=8) == 8

    # Calibrated A2 corridors
    assert _a2_word_share_corridor(0, total_story_words=60_000) == (76, 84)
    assert _a2_word_share_corridor(25_000, total_story_words=60_000) == (68, 76)
    assert _a2_word_share_corridor(50_000, total_story_words=60_000) == (58, 66)
    assert _a2_word_share_corridor(0) == (76, 84)
    assert _a2_word_share_corridor(20_000) == (68, 76)
    assert _a2_word_share_corridor(50_000) == (58, 66)

    guidance_early = _a2_progression_guidance(0, total_story_words=60_000)
    guidance_mid = _a2_progression_guidance(25_000, total_story_words=60_000)
    guidance_late = _a2_progression_guidance(50_000, total_story_words=60_000)
    assert "76–84%" in guidance_early
    assert "1–10 слов" in guidance_early and "1–12 слов" not in guidance_early
    assert "250" in guidance_early
    assert "BANK VAULT BREAK-IN LATEST" in guidance_early
    assert "GRINGOTTS" not in guidance_early
    assert "68–76%" in guidance_mid and "1–12 слов" in guidance_mid
    assert "58–66%" in guidance_late and "1–12 слов" in guidance_late


def test_chapter_note_limit_is_monotonic_in_words_and_per_chapter() -> None:
    """MAJ-3 regression: chapter_note_limit has no downward jumps in word count or per_chapter."""

    def _section_with_words(block_count: int, total_words: int) -> DocumentSection:
        base, rem = divmod(total_words, block_count)
        blocks = tuple(
            DocumentBlock(
                f"m{i}",
                "sec-mono",
                BlockType.PARAGRAPH,
                i,
                " ".join(["word"] * (base + (1 if i < rem else 0))),
                SourceReference("mono.xhtml", f"p[{i + 1}]"),
            )
            for i in range(block_count)
        )
        return DocumentSection("sec-mono", "book-1", "Ch", 0, "mono.xhtml", blocks)

    # 1. Exact MAJ-3 counterexamples: 70 vs 80 words (10 blocks, per_chapter=8) must both be 2 (never 8 -> 2).
    assert chapter_note_limit(_section_with_words(10, 70), per_chapter=8) == 2
    assert chapter_note_limit(_section_with_words(10, 80), per_chapter=8) == 2

    # 2. Exact MAJ-3 counterexample: 16 blocks / 288 words, per_chapter=5 vs 8 must both be 2 (never 5 -> 2).
    sec_288 = _section_with_words(16, 288)
    assert chapter_note_limit(sec_288, per_chapter=5) == 2
    assert chapter_note_limit(sec_288, per_chapter=8) == 2

    # 3. Monotonicity across word counts for fixed block counts and per_chapter values.
    word_samples = (10, 40, 70, 80, 120, 250, 297, 500, 501, 750, 1000, 1500, 2000, 2199, 2200, 2600)
    for block_count in (4, 10, 16, 35):
        for per_chapter in (2, 5, 8, 12):
            limits = [
                chapter_note_limit(_section_with_words(block_count, words), per_chapter=per_chapter)
                for words in word_samples
            ]
            assert limits == sorted(limits), (
                f"Non-monotonic in words for blocks={block_count}, per_chapter={per_chapter}: {limits}"
            )

    # 4. Monotonicity across per_chapter for short, medium, and long chapters.
    per_chapter_samples = (0, 1, 2, 3, 4, 5, 6, 8, 12, 20)
    for sec in (
        _section_with_words(10, 70),
        sec_288,
        _section_with_words(16, 297),
        _section_with_words(16, 1500),
        _section_with_words(60, 2500),
    ):
        limits = [chapter_note_limit(sec, per_chapter=pc) for pc in per_chapter_samples]
        assert limits == sorted(limits), f"Non-monotonic in per_chapter: {limits}"
