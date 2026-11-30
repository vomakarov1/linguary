"""Stage 3 (WP3.3-Prompts) tests for visual_facts toggle, dialect primer, conventions, and A2 scaffolding."""

from __future__ import annotations

import pytest

from linguary.application.prompts import (
    build_v9_prompt_templates,
    compact_treatment_guidance,
    dialogue_and_style_rules,
    narrative_prompt,
    note_discipline_rules,
    pedagogical_prompt,
    translation_prompt,
)
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy


def test_narrative_prompt_and_v9_templates_visual_facts_toggle() -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)

    default_narr = narrative_prompt("en", "ru", sound)
    disabled_narr = narrative_prompt("en", "ru", sound, extract_scene_visual_facts=False)
    enabled_narr = narrative_prompt("en", "ru", sound, extract_scene_visual_facts=True)

    assert default_narr == disabled_narr
    for text in (default_narr, disabled_narr):
        assert "5. scenes (summary, location, visual_facts.detail, visual_assumptions — на языке ru" in text
        assert "visual_facts=[]" in text
        assert "visual_assumptions=[]" in text
        assert "никогда не subject_anchor" not in text

    assert "5. scenes (summary, location, visual_facts.detail, visual_assumptions — на языке ru" in enabled_narr
    assert "visual_facts=[]" not in enabled_narr
    assert "anchor {block_id, quote}" in enabled_narr
    assert "[start_block_id..end_block_id]" in enabled_narr
    assert "никогда не subject_anchor" in enabled_narr
    assert "subject, detail" in enabled_narr

    default_templates = build_v9_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        name_policy=sound,
    )
    disabled_templates = build_v9_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        name_policy=sound,
        extract_scene_visual_facts=False,
    )
    enabled_templates = build_v9_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        name_policy=sound,
        extract_scene_visual_facts=True,
    )
    assert default_templates["narrative_analysis"] == disabled_templates["narrative_analysis"]
    assert "visual_facts=[]" in disabled_templates["narrative_analysis"]
    assert "visual_assumptions=[]" in disabled_templates["narrative_analysis"]
    assert "anchor {block_id, quote}" in enabled_templates["narrative_analysis"]
    assert "никогда не subject_anchor" in enabled_templates["narrative_analysis"]


def test_pedagogical_a2_prompt_has_dialect_primer_wordplay_bare_stoplist_and_preserves_1_8_window() -> None:
    ped = pedagogical_prompt("en", "ru", "a2")
    guidance = compact_treatment_guidance("a2")

    # Preserve static 1-8 word dialogue phrasing for backward compatibility
    assert "1–8-словные реплики без придаточных" in ped
    assert "1–8-словные реплики без придаточных" in guidance

    # Dialect primer rule on first substantial appearance
    assert "Речь персонажа." in ped
    assert "первом развёрнутом появлении" in ped
    assert "3–5" in ped

    # Reinforced wordplay rule for speaking names, puns, anagrams
    assert "говорящие названия" in ped
    assert "Игра слов." in ped
    assert 'help_kind="explanation"' in ped

    # Explicit non-bare criteria in A2 stoplist
    for marker in (
        "пассивный залог",
        "Past Perfect",
        "фразовые глаголы B1",
        "round on",
        "out of the question",
        "телеграфные заголовки",
    ):
        assert marker in guidance, f"Missing A2 non-bare criterion {marker!r}"
        assert marker in ped, f"Missing A2 non-bare criterion {marker!r} in pedagogical_prompt"


def test_floor_numbering_and_artifact_lowercase_conventions_are_book_neutral() -> None:
    narr_ru = narrative_prompt("en", "ru")
    narr_de = narrative_prompt("en", "de")
    dialogue_ru = dialogue_and_style_rules(target_language="ru")

    for text in (narr_ru, dialogue_ru):
        assert "ground/first/second/third floor" in text
        assert "«the Ring» → «кольцо»" in text
        assert "со строчной" in text

    # Floor numbering is cross-lingual; Russian-specific lowercase artifact example stays RU-only
    assert "ground/first/second/third floor" in narr_de
    assert "«the Ring» → «кольцо»" not in narr_de


def test_note_discipline_reinforces_wordplay_and_dialect_primer() -> None:
    notes_a2 = note_discipline_rules("a2", source_language="en", target_language="ru")
    assert "говорящие названия" in notes_a2
    assert "Игра слов." in notes_a2
    assert "speech_style («Речь персонажа.»)" in notes_a2
    assert "сводную памятку" in notes_a2
    assert "3–5" in notes_a2


@pytest.mark.parametrize("scope", ["unit", "regeneration"])
@pytest.mark.parametrize("level", ["a2", "b1", "b2", "c1"])
def test_translation_prompt_references_prior_glossed_lemmas_and_inline_italics(scope: str, level: str) -> None:
    prompt = translation_prompt("en", "ru", level, scope=scope)
    assert "объяснённой лексики прошлых глав" in prompt
    assert "GLOSSARY_ONLY" in prompt
    assert "<i>…</i>" in prompt
    assert "без атрибутов" in prompt
    assert "HTML-теги запрещены" in prompt
