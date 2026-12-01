"""Modular prompt builders (v9 / prompt_pack_version=2)."""

from __future__ import annotations

from typing import Any

from linguary.application.prompts.analysis import (
    compact_treatment_guidance,
    monolithic_v5_prompt,
    narrative_prompt,
    pedagogical_english_help_prompt,
    pedagogical_prompt,
)
from linguary.application.prompts.illustrations import _STAGE_INSTRUCTIONS
from linguary.application.prompts.shared import (
    base_language_code,
    dialogue_and_style_rules,
    english_help_level_guidance,
    english_help_reliability_v2,
    name_policy_rules,
    note_discipline_rules,
    pronunciation_candidates_compact_rule,
    pronunciation_candidates_rule,
    quote_anchor_v5_rule,
    translation_reliability_v2_core,
    validate_prompt_pack_version,
)
from linguary.application.prompts.translation import (
    english_help_translation_prompt,
    translation_prompt,
)
from linguary.domain.name_translation import NameTranslationPolicy


_UNSET: Any = object()


def build_v9_prompt_templates(
    *,
    source_language: str,
    target_language: str,
    reader_level: str,
    english_help: bool = False,
    name_policy: NameTranslationPolicy | None = None,
    pronunciation_help_enabled: bool = False,
    pronunciation_level: Any = _UNSET,
    pronunciation_candidates_version: int = 1,
    analysis_contract_version: int | None = 5,
    extract_scene_visual_facts: bool = False,
    source_dialect: str | None = None,
) -> dict[str, Any]:
    """Build the immutable prompt_templates snapshot for v9 (`prompt_pack_version=2`)."""
    if type(pronunciation_candidates_version) is not int or pronunciation_candidates_version not in {1, 2}:
        raise ValueError("неизвестный режим кандидатов произношения")
    level = (reader_level or "b2").strip().lower()
    result: dict[str, Any] = {
        "prompt_pack_version": 2,
        "narrative_analysis": narrative_prompt(
            source_language,
            target_language,
            name_policy,
            extract_scene_visual_facts=extract_scene_visual_facts,
        ),
        "pedagogical_analysis": pedagogical_prompt(
            source_language,
            target_language,
            level,
            english_help=english_help,
        ),
        "analysis": monolithic_v5_prompt(
            source_language,
            target_language,
            level,
            scope="chapter",
            english_help=english_help,
            name_policy=name_policy,
        ),
        "fragment": monolithic_v5_prompt(
            source_language,
            target_language,
            level,
            scope="fragment",
            english_help=english_help,
            name_policy=name_policy,
        ),
        "translation": translation_prompt(
            source_language,
            target_language,
            level,
            scope="unit",
            name_policy=name_policy,
        ),
        "regeneration": translation_prompt(
            source_language,
            target_language,
            level,
            scope="regeneration",
            name_policy=name_policy,
        ),
    }
    if analysis_contract_version is not None:
        result["analysis_contract_version"] = analysis_contract_version
    if english_help:
        result["english_help"] = f"enabled for {level.upper()}"
        result["english_help_processing"] = english_help_translation_prompt(
            level,
            target_language=target_language,
            source_dialect=source_dialect,
        )
    if name_policy is not None:
        result["name_translation_policy"] = {
            "version": name_policy.version,
            "strategy": name_policy.strategy.value,
        }
    if pronunciation_help_enabled:
        result["pronunciation_candidates_version"] = pronunciation_candidates_version
        level_for_pron = reader_level if pronunciation_level is _UNSET else pronunciation_level
        result["pronunciation_processing"] = (
            pronunciation_candidates_compact_rule(level_for_pron)
            if pronunciation_candidates_version == 2
            else pronunciation_candidates_rule(level_for_pron)
        )
    return result


__all__ = [
    "_STAGE_INSTRUCTIONS",
    "base_language_code",
    "build_v9_prompt_templates",
    "compact_treatment_guidance",
    "dialogue_and_style_rules",
    "english_help_level_guidance",
    "english_help_reliability_v2",
    "english_help_translation_prompt",
    "monolithic_v5_prompt",
    "name_policy_rules",
    "narrative_prompt",
    "note_discipline_rules",
    "pedagogical_english_help_prompt",
    "pedagogical_prompt",
    "pronunciation_candidates_compact_rule",
    "pronunciation_candidates_rule",
    "quote_anchor_v5_rule",
    "translation_prompt",
    "translation_reliability_v2_core",
    "validate_prompt_pack_version",
]
