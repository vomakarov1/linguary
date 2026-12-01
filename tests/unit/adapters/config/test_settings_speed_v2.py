"""Speed v2 configuration settings: scene_boundary_min_fill, read_as_is_block_weight, compact_pronunciation_candidates."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from linguary.adapters.config import CheckSettings, LLMSettings, SettingsError, load_settings


def _write_config(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(content, encoding="utf-8")
    return path


def test_llm_settings_speed_v2_defaults_and_valid_values() -> None:
    defaults = LLMSettings()
    assert defaults.scene_boundary_min_fill == 0.4
    assert isinstance(defaults.scene_boundary_min_fill, float)
    assert defaults.read_as_is_block_weight == 1.0
    assert isinstance(defaults.read_as_is_block_weight, float)

    custom = LLMSettings(scene_boundary_min_fill=0.6, read_as_is_block_weight=0.5)
    assert custom.scene_boundary_min_fill == 0.6
    assert custom.read_as_is_block_weight == 0.5

    at_bounds = LLMSettings(scene_boundary_min_fill=1, read_as_is_block_weight=0.001)
    assert at_bounds.scene_boundary_min_fill == 1.0
    assert isinstance(at_bounds.scene_boundary_min_fill, float)
    assert at_bounds.read_as_is_block_weight == 0.001

    updated = replace(custom, scene_boundary_min_fill=0.75, read_as_is_block_weight=1)
    assert updated.scene_boundary_min_fill == 0.75
    assert updated.read_as_is_block_weight == 1.0
    assert isinstance(updated.read_as_is_block_weight, float)

    with_secret = LLMSettings(
        api_key="super-secret-key",
        scene_boundary_min_fill=0.6,
        read_as_is_block_weight=0.5,
    )
    assert "super-secret-key" not in repr(with_secret)


@pytest.mark.parametrize(
    "bad_value",
    [
        0.0,
        0,
        -0.0,
        -0.1,
        1.01,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "0.5",
        None,
    ],
)
@pytest.mark.parametrize("field_name", ["scene_boundary_min_fill", "read_as_is_block_weight"])
def test_llm_settings_rejects_invalid_unit_packing_floats(
    field_name: str, bad_value: object
) -> None:
    with pytest.raises(SettingsError):
        LLMSettings(**cast(dict[str, Any], {field_name: bad_value}))


def test_check_settings_compact_pronunciation_candidates_default_and_valid() -> None:
    defaults = CheckSettings()
    assert defaults.compact_pronunciation_candidates is False

    enabled = CheckSettings(compact_pronunciation_candidates=True)
    assert enabled.compact_pronunciation_candidates is True


@pytest.mark.parametrize("bad_flag", ["false", "true", 1, 0, 0.0, None])
def test_check_settings_rejects_non_bool_compact_pronunciation_candidates(
    bad_flag: object,
) -> None:
    with pytest.raises(SettingsError):
        CheckSettings(compact_pronunciation_candidates=cast(Any, bad_flag))


def test_load_settings_speed_v2_defaults_toml_and_env_precedence(tmp_path: Path) -> None:
    empty = load_settings(environ={}, config_path=_write_config(tmp_path, ""))
    assert empty.llm.scene_boundary_min_fill == 0.4
    assert empty.llm.read_as_is_block_weight == 1.0
    assert empty.checks.compact_pronunciation_candidates is False

    config_file = _write_config(
        tmp_path,
        """
[llm]
scene_boundary_min_fill = 0.6
read_as_is_block_weight = 0.5

[checks]
compact_pronunciation_candidates = true
""",
    )

    from_toml = load_settings(environ={}, config_path=config_file)
    assert from_toml.llm.scene_boundary_min_fill == 0.6
    assert from_toml.llm.read_as_is_block_weight == 0.5
    assert from_toml.checks.compact_pronunciation_candidates is True

    blank_env = load_settings(
        environ={
            "LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "   ",
            "LINGUARY_LLM_READ_AS_IS_BLOCK_WEIGHT": "",
            "LINGUARY_CHECKS_COMPACT_PRONUNCIATION_CANDIDATES": "  ",
        },
        config_path=config_file,
    )
    assert blank_env.llm.scene_boundary_min_fill == 0.6
    assert blank_env.llm.read_as_is_block_weight == 0.5
    assert blank_env.checks.compact_pronunciation_candidates is True

    from_env = load_settings(
        environ={
            "LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "0.75",
            "LINGUARY_LLM_READ_AS_IS_BLOCK_WEIGHT": "1",
            "LINGUARY_CHECKS_COMPACT_PRONUNCIATION_CANDIDATES": "false",
        },
        config_path=config_file,
    )
    assert from_env.llm.scene_boundary_min_fill == 0.75
    assert from_env.llm.read_as_is_block_weight == 1.0
    assert isinstance(from_env.llm.read_as_is_block_weight, float)
    assert from_env.checks.compact_pronunciation_candidates is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("1", True), ("yes", True), ("false", False), ("0", False), ("no", False)],
)
def test_load_settings_parses_compact_pronunciation_env_booleans(
    tmp_path: Path, raw: str, expected: bool
) -> None:
    settings = load_settings(
        environ={"LINGUARY_CHECKS_COMPACT_PRONUNCIATION_CANDIDATES": raw},
        config_path=_write_config(tmp_path, ""),
    )
    assert settings.checks.compact_pronunciation_candidates is expected


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("[llm]\nscene_boundary_min_fill = 0.0\n", id="fill-zero"),
        pytest.param("[llm]\nscene_boundary_min_fill = -0.2\n", id="fill-negative"),
        pytest.param("[llm]\nscene_boundary_min_fill = 1.1\n", id="fill-above-one"),
        pytest.param("[llm]\nscene_boundary_min_fill = nan\n", id="fill-nan"),
        pytest.param("[llm]\nscene_boundary_min_fill = inf\n", id="fill-inf"),
        pytest.param("[llm]\nscene_boundary_min_fill = -inf\n", id="fill-neg-inf"),
        pytest.param("[llm]\nscene_boundary_min_fill = true\n", id="fill-bool"),
        pytest.param("[llm]\nread_as_is_block_weight = 0.0\n", id="weight-zero"),
        pytest.param("[llm]\nread_as_is_block_weight = 1.5\n", id="weight-above-one"),
        pytest.param("[llm]\nread_as_is_block_weight = nan\n", id="weight-nan"),
        pytest.param("[llm]\nread_as_is_block_weight = inf\n", id="weight-inf"),
        pytest.param("[llm]\nread_as_is_block_weight = false\n", id="weight-bool"),
        pytest.param("[checks]\ncompact_pronunciation_candidates = 'maybe'\n", id="compact-invalid"),
        pytest.param("[checks]\ncompact_pronunciation_candidates = 1\n", id="compact-int"),
    ],
)
def test_load_settings_rejects_invalid_speed_v2_toml(tmp_path: Path, content: str) -> None:
    with pytest.raises(SettingsError) as error:
        load_settings(environ={}, config_path=_write_config(tmp_path, content))
    assert "неизвестные настройки" not in str(error.value)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("[llm]\nscene_boundary_min_fil = 0.5\n", id="unknown-llm-key"),
        pytest.param("[checks]\ncompact_pronunciation_candidate = true\n", id="unknown-checks-key"),
    ],
)
def test_load_settings_still_rejects_unknown_keys(tmp_path: Path, content: str) -> None:
    with pytest.raises(SettingsError, match="неизвестные настройки"):
        load_settings(environ={}, config_path=_write_config(tmp_path, content))


@pytest.mark.parametrize(
    "environ",
    [
        {"LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "0"},
        {"LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "-0.1"},
        {"LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "1.1"},
        {"LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "nan"},
        {"LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "inf"},
        {"LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "-inf"},
        {"LINGUARY_LLM_SCENE_BOUNDARY_MIN_FILL": "not-a-number"},
        {"LINGUARY_LLM_READ_AS_IS_BLOCK_WEIGHT": "0.0"},
        {"LINGUARY_LLM_READ_AS_IS_BLOCK_WEIGHT": "1.2"},
        {"LINGUARY_LLM_READ_AS_IS_BLOCK_WEIGHT": "nan"},
        {"LINGUARY_LLM_READ_AS_IS_BLOCK_WEIGHT": "inf"},
        {"LINGUARY_CHECKS_COMPACT_PRONUNCIATION_CANDIDATES": "maybe"},
    ],
)
def test_load_settings_rejects_invalid_speed_v2_env(
    tmp_path: Path, environ: dict[str, str]
) -> None:
    with pytest.raises(SettingsError):
        load_settings(environ=environ, config_path=_write_config(tmp_path, ""))
