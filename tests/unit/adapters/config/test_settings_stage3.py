"""Stage 3 configuration settings: max_unit_blocks, correction budget, correction_mode, visual_facts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from linguary.adapters.config import CheckSettings, LLMSettings, SettingsError, load_settings
from linguary.adapters.config.settings import SUPPORTED_CORRECTION_MODES
from linguary.application.translation_units import DEFAULT_MAX_UNIT_BLOCKS
from linguary.domain.correction import DEFAULT_CORRECTION_MAX_REQUEST_BYTES


def _write_config(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(content, encoding="utf-8")
    return path


def test_default_correction_max_request_bytes_is_exported_from_domain() -> None:
    assert DEFAULT_CORRECTION_MAX_REQUEST_BYTES == 95_000


def test_llm_settings_stage3_defaults_and_custom_values() -> None:
    defaults = LLMSettings()
    assert defaults.max_unit_blocks == 16
    assert defaults.max_unit_blocks == DEFAULT_MAX_UNIT_BLOCKS
    assert defaults.max_correction_request_bytes == 95_000
    assert defaults.max_correction_request_bytes == DEFAULT_CORRECTION_MAX_REQUEST_BYTES

    custom = LLMSettings(max_unit_blocks=36, max_correction_request_bytes=16_384)
    assert custom.max_unit_blocks == 36
    assert custom.max_correction_request_bytes == 16_384


@pytest.mark.parametrize("bad_value", [0, -1, True, False, "36", 1.5, None])
def test_llm_settings_rejects_invalid_max_unit_blocks(bad_value: object) -> None:
    with pytest.raises(SettingsError):
        LLMSettings(max_unit_blocks=cast(Any, bad_value))


@pytest.mark.parametrize("bad_value", [16_383, 0, -1, True, False, "95000", 95_000.0, None])
def test_llm_settings_rejects_invalid_max_correction_request_bytes(bad_value: object) -> None:
    with pytest.raises(SettingsError):
        LLMSettings(max_correction_request_bytes=cast(Any, bad_value))


def test_check_settings_stage3_defaults_and_normalization() -> None:
    assert SUPPORTED_CORRECTION_MODES == frozenset({"full", "flagged_only", "off"})

    defaults = CheckSettings()
    assert defaults.correction_mode == "full"
    assert defaults.extract_scene_visual_facts is False

    assert CheckSettings(correction_mode=cast(Any, " FULL ")).correction_mode == "full"
    assert CheckSettings(correction_mode=cast(Any, "Flagged_Only")).correction_mode == "flagged_only"
    assert CheckSettings(correction_mode=cast(Any, " OFF ")).correction_mode == "off"
    assert CheckSettings(extract_scene_visual_facts=True).extract_scene_visual_facts is True


@pytest.mark.parametrize("bad_mode", ["partial", "", "   ", 123, None])
def test_check_settings_rejects_invalid_correction_mode(bad_mode: object) -> None:
    with pytest.raises(SettingsError):
        CheckSettings(correction_mode=cast(Any, bad_mode))


@pytest.mark.parametrize("bad_flag", ["false", "true", 1, 0, None])
def test_check_settings_rejects_non_bool_extract_scene_visual_facts(bad_flag: object) -> None:
    with pytest.raises(SettingsError):
        CheckSettings(extract_scene_visual_facts=cast(Any, bad_flag))


def test_load_settings_reads_stage3_fields_from_toml_and_env(tmp_path: Path) -> None:
    config_file = _write_config(
        tmp_path,
        """
[llm]
max_unit_blocks = 36
max_correction_request_bytes = 80000

[checks]
correction_mode = "Flagged_Only"
extract_scene_visual_facts = true
""",
    )

    from_toml = load_settings(environ={}, config_path=config_file)
    assert from_toml.llm.max_unit_blocks == 36
    assert from_toml.llm.max_correction_request_bytes == 80_000
    assert from_toml.checks.correction_mode == "flagged_only"
    assert from_toml.checks.extract_scene_visual_facts is True

    from_env = load_settings(
        environ={
            "LINGUARY_LLM_MAX_UNIT_BLOCKS": "28",
            "LINGUARY_LLM_MAX_CORRECTION_REQUEST_BYTES": "105000",
            "LINGUARY_CHECKS_CORRECTION_MODE": "OFF",
            "LINGUARY_CHECKS_EXTRACT_SCENE_VISUAL_FACTS": "false",
        },
        config_path=config_file,
    )
    assert from_env.llm.max_unit_blocks == 28
    assert from_env.llm.max_correction_request_bytes == 105_000
    assert from_env.checks.correction_mode == "off"
    assert from_env.checks.extract_scene_visual_facts is False
