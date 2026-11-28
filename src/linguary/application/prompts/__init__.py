"""Modular prompt builders (v9 / prompt_pack_version=2) and frozen legacy-v1 constants."""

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
from linguary.application.prompts.legacy_frozen import (
    _ANALYSIS_INSTRUCTIONS,
    _BEFORE_YOU_READ_GUIDANCE,
    _CONTENT_PLAN_ANALYSIS,
    _CONTENT_PLAN_PROCESSING,
    _FRAGMENT_SCOPE,
    _FRAGMENT_SUMMARY,
    _LEGACY_B2_TREATMENT_GUIDANCE,
    _REGENERATION_SCOPE,
    _TRANSLATION_INSTRUCTIONS,
    _UNIT_SCOPE,
    _WHOLE_CHAPTER_SCOPE,
    _WHOLE_CHAPTER_SUMMARY,
    legacy_pronunciation_processing,
)
from linguary.application.prompts.shared import (
    base_language_code,
    dialogue_and_style_rules,
    english_help_level_guidance,
    english_help_reliability_v2,
    name_policy_rules,
    note_discipline_rules,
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


def build_v9_prompt_templates(
    *,
    source_language: str,
    target_language: str,
    reader_level: str,
    english_help: bool = False,
    name_policy: NameTranslationPolicy | None = None,
    pronunciation_help_enabled: bool = False,
    pronunciation_level: str | None = None,
) -> dict[str, Any]:
    """Build the immutable prompt_templates snapshot for v9 (`prompt_pack_version=2`)."""
    level = (reader_level or "b2").strip().lower()
    result: dict[str, Any] = {
        "prompt_pack_version": 2,
        "analysis_contract_version": 5,
        "narrative_analysis": narrative_prompt(
            source_language,
            target_language,
            name_policy,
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
    if english_help:
        result["english_help"] = f"enabled for {level.upper()}"
        result["english_help_processing"] = english_help_translation_prompt(
            level,
            target_language=target_language,
        )
    if name_policy is not None:
        result["name_translation_policy"] = {
            "version": name_policy.version,
            "strategy": name_policy.strategy.value,
        }
    if pronunciation_help_enabled:
        result["pronunciation_candidates_version"] = 1
        result["pronunciation_processing"] = pronunciation_candidates_rule(
            pronunciation_level if pronunciation_level is not None else reader_level
        )
    return result


__all__ = [
    "_ANALYSIS_INSTRUCTIONS",
    "_BEFORE_YOU_READ_GUIDANCE",
    "_CONTENT_PLAN_ANALYSIS",
    "_CONTENT_PLAN_PROCESSING",
    "_FRAGMENT_SCOPE",
    "_FRAGMENT_SUMMARY",
    "_LEGACY_B2_TREATMENT_GUIDANCE",
    "_REGENERATION_SCOPE",
    "_STAGE_INSTRUCTIONS",
    "_TRANSLATION_INSTRUCTIONS",
    "_UNIT_SCOPE",
    "_WHOLE_CHAPTER_SCOPE",
    "_WHOLE_CHAPTER_SUMMARY",
    "base_language_code",
    "build_v9_prompt_templates",
    "compact_treatment_guidance",
    "dialogue_and_style_rules",
    "english_help_level_guidance",
    "english_help_reliability_v2",
    "english_help_translation_prompt",
    "legacy_pronunciation_processing",
    "monolithic_v5_prompt",
    "name_policy_rules",
    "narrative_prompt",
    "note_discipline_rules",
    "pedagogical_english_help_prompt",
    "pedagogical_prompt",
    "pronunciation_candidates_rule",
    "quote_anchor_v5_rule",
    "translation_prompt",
    "translation_reliability_v2_core",
    "validate_prompt_pack_version",
]
