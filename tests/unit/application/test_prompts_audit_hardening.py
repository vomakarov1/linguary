"""Tests for WS-1.4, WS-5.5, and WS-6 prompt, context_builder, and correction_runtime hardening."""

from __future__ import annotations

from analysis_fakes import make_analysis_document, make_analysis_section

from linguary.application.analysis_merge import ChapterFragment
from linguary.application.context_builder import ContextBuilder
from linguary.application.prompts import (
    compact_treatment_guidance,
    dialogue_and_style_rules,
    monolithic_v5_prompt,
    narrative_prompt,
    note_discipline_rules,
    pedagogical_prompt,
    translation_prompt,
)
from linguary.composition.correction_runtime import (
    CORRECTION_PROMPT_V2,
    CORRECTION_REVIEW_PROMPT,
)
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

_AUDIT_BOOK_SPECIFIC_FORBIDDEN_TOKENS = (
    "said Harry",
    "Dumbledore",
    "Chocolate Frog",
    "House points",
    "wand",
    "Quidditch",
    "Hogwarts",
    "Petunia",
    "Dursley",
    "Гринготтс",
    "Квиррелл",
    "Невилл",
    "Макгонагалл",
    "магл",
    "Волан-де-Морт",
    "Гарри",
    "Альбус",
    "Хогвартс",
)


def test_zero_literal_backslash_n_across_translation_and_both_correction_prompts() -> None:
    dialogue_rules = dialogue_and_style_rules(target_language="ru")
    for text in (
        dialogue_rules,
        CORRECTION_PROMPT_V2,
        CORRECTION_REVIEW_PROMPT,
    ):
        assert "\\n" not in text
        assert "в ту же строку" in text
        assert "самостоятельное авторское предложение с прописной буквы" in text

    assert "продолжение авторского текста со строчной буквы" in dialogue_rules
    assert "Вы/вы" in dialogue_rules
    assert "рифм" in dialogue_rules

    for prompt in (CORRECTION_PROMPT_V2, CORRECTION_REVIEW_PROMPT):
        assert "причаст" in prompt
        assert "тавтолог" in prompt
        assert "«…»" in prompt

    assert "видимые переносы строк" in CORRECTION_REVIEW_PROMPT
    assert "видимые переносы \\n" not in CORRECTION_REVIEW_PROMPT


def test_note_discipline_typographic_ellipsis_and_full_anchor_rule() -> None:
    text = note_discipline_rules("a2", source_language="en", target_language="ru")
    assert "«...»" not in text
    assert "«…»" in text
    assert "Ложный друг переводчика:" in text
    assert "original_excerpt" in text
    assert "6–12" in text
    assert "британской/американской" in text


def test_analysis_prompts_stay_under_budget_with_margin_and_book_neutral() -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    narr = narrative_prompt("en", "ru", sound)
    narr_vis = narrative_prompt("en", "ru", sound, extract_scene_visual_facts=True)
    ped_a2 = pedagogical_prompt("en", "ru", "a2")
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter", name_policy=sound)
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)
    trans_a2 = translation_prompt("en", "ru", "a2", scope="unit", name_policy=sound)
    dialogue_ru = dialogue_and_style_rules(target_language="ru")
    note_a2 = note_discipline_rules("a2", source_language="en", target_language="ru")

    # 1) Hard budget margins (SPEC § 1)
    assert len(mono_a2) <= 14_700, f"mono_a2 exceeded margin: {len(mono_a2)}"
    assert len(mono_a2_frag) <= 14_700, f"mono_a2_frag exceeded margin: {len(mono_a2_frag)}"
    assert len(narr) <= 9_800, f"narr exceeded budget: {len(narr)}"
    assert len(narr_vis) <= 9_800, f"narr_vis exceeded budget: {len(narr_vis)}"
    assert len(ped_a2) <= 9_500, f"ped_a2 exceeded budget: {len(ped_a2)}"
    assert len(trans_a2) <= 14_500, f"trans_a2 exceeded budget: {len(trans_a2)}"

    # 2) Strict book neutrality across all prompts
    for label, text in (
        ("narr", narr),
        ("ped_a2", ped_a2),
        ("mono_a2", mono_a2),
        ("mono_a2_frag", mono_a2_frag),
        ("dialogue_ru", dialogue_ru),
        ("note_a2", note_a2),
        ("CORRECTION_PROMPT_V2", CORRECTION_PROMPT_V2),
        ("CORRECTION_REVIEW_PROMPT", CORRECTION_REVIEW_PROMPT),
    ):
        for token in _AUDIT_BOOK_SPECIFIC_FORBIDDEN_TOKENS:
            assert token not in text, f"Forbidden book token {token!r} found in {label}"

    # 3) Preserved anchor substrings
    for text in (ped_a2, mono_a2, mono_a2_frag):
        assert "small old house" in text
        assert "без переносов строк (\\n)" in text

    # 4) Both Previously in… places (pedagogical_prompt & monolithic_v5_prompt) are synchronized
    for text in (ped_a2, mono_a2, mono_a2_frag):
        assert "термины мира/глоссария и заголовка главы" in text

    # 5) Compact context_facts rules: no explicit speaker for explicitly named attribution,
    #    pronoun attributions use certainty="inferred", ambiguous pronoun_referent & once-per-chapter gender.
    for text in (narr, mono_a2, mono_a2_frag):
        assert "said Nora" in text
        assert "asked Arthur" in text
        assert "he said" in text
        assert 'certainty="inferred"' in text
        assert "НЕ добавляй speaker" in text
        assert "один раз на главу" in text

    # 6) WS-6 A2 pedagogy rules: READ_AS_IS stop-list, mixed segments, language_notes balance, glossary hygiene.
    a2_guidance = compact_treatment_guidance("a2")
    assert "size up" in a2_guidance
    assert "in a small voice" in a2_guidance
    assert "Shaking," in a2_guidance
    assert "Lucky this" in a2_guidance
    assert "≤10 слов" in a2_guidance
    assert "How wrong he was" not in a2_guidance
    assert "восклицательная инверсия" not in a2_guidance
    assert "глагольная инверсия (Never had he..., On went...)" in a2_guidance
    assert "восклицания ≤15 слов" in a2_guidance
    assert "каждое B1-слово покрывай lexical_hint" in a2_guidance

    for text in (ped_a2, mono_a2_frag):
        assert "≥2 сегментов" in text
        assert "не более 1 заметки на главу" in text
        assert "pretend" in text and "realise" in text and "nervous" in text
        assert "portrait" in text
        assert "обманчивым идиомам и бытовым культурным реалиям" in text

    assert "обманчивые идиомы и бытовые культурные реалии" in note_a2
    assert "разговорно-просторечное звучание диалектных реплик без сглаживания" in dialogue_ru

    for text in (narr, mono_a2):
        assert "дубл" in text.lower()
        assert "единый регистр" in text


def test_context_builder_fragment_dynamic_note_matches_compact_context_facts() -> None:
    section = make_analysis_section(
        section_id="sec-compact-cf",
        title="Chapter 2",
        order=1,
        texts=("First line.", "Second line.", "Third line.", "Fourth line."),
    )
    doc = make_analysis_document((section,))
    builder = ContextBuilder(content_plan_profile="content-plan-v3", reader_level="a2")
    frag = ChapterFragment(order=1, blocks=section.blocks[2:])

    ctx = builder.for_chapter_narrative_analysis(doc, section, fragment=frag, fragment_count=2)
    text = ctx.request.input_text
    assert "равномерно с первого до последнего диалогового блока" in text
    assert "не пропуская начало нового фрагмента" in text
    assert "неатрибутированных" in text or "неоднозначных" in text
