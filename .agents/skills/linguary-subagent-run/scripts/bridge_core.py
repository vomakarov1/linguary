"""Pure-stdlib core facade, presets, configuration, and orchestration for the Linguary subagent bridge.

Intercepts OpenAI-compatible HTTP requests (`GET /v1/models`, `POST /v1/chat/completions`)
from Linguary CLI commands, validates structured JSON Schema responses recursively, and
dispatches completions to stateless `linguary-llm` subagents routed by model tier.

This module intentionally uses Python 3 standard library modules only, contains no
top-level `await`, and takes all `run_workflow` primitives (`agent_fn`, `log_fn`,
`phase_fn`, `args`, `workspaces`) as explicit arguments so it can be unit-tested directly.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import sqlite3
import stat
import sys
import tempfile
import time
import tomllib
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def _load_sibling_module(
    module_name: str,
    mod_name: str | None = None,
    label: str | None = None,
) -> Any:
    """Dynamically load a sibling pure-stdlib helper script via `importlib.util` with `sys.modules` caching."""
    stem = module_name[:-3] if module_name.endswith(".py") else module_name
    filename = f"{stem}.py"
    resolved_mod_name = mod_name or f"linguary_subagent_{stem}"
    resolved_label = label or stem
    script_path = Path(__file__).resolve().with_name(filename)
    cached = sys.modules.get(resolved_mod_name)
    if cached is not None:
        cached_file = getattr(cached, "__file__", None)
        if cached_file is not None and Path(cached_file).resolve() == script_path:
            return cached
    if not script_path.is_file():
        raise FileNotFoundError(f"{resolved_label} script not found: {script_path}")
    spec = importlib.util.spec_from_file_location(resolved_mod_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {filename} from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[resolved_mod_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get(resolved_mod_name) is module:
            sys.modules.pop(resolved_mod_name, None)
        raise
    return module


_bridge_schema = _load_sibling_module("bridge_schema")
_FENCED_JSON_RE = _bridge_schema._FENCED_JSON_RE
_BLOCKS_SECTION_MARKER = _bridge_schema._BLOCKS_SECTION_MARKER
_ASPECTS_SECTION_HEADER = _bridge_schema._ASPECTS_SECTION_HEADER
_SHAPE_REQUIREMENTS_MARKER = _bridge_schema._SHAPE_REQUIREMENTS_MARKER
_BLOCK_MODE_HEADER_RE = _bridge_schema._BLOCK_MODE_HEADER_RE
_PRO_REQUIRED_DIFFICULTY_KINDS = _bridge_schema._PRO_REQUIRED_DIFFICULTY_KINDS
_PRO_PAIR_DIFFICULTY_KINDS = _bridge_schema._PRO_PAIR_DIFFICULTY_KINDS
_DIALECT_PATTERNS = _bridge_schema._DIALECT_PATTERNS
_MIXED_SEGMENT_RE = _bridge_schema._MIXED_SEGMENT_RE
_CYRILLIC_RE = _bridge_schema._CYRILLIC_RE
_REPAIR_GUARD_TOKENS = _bridge_schema._REPAIR_GUARD_TOKENS
_SCHEMA_MAPPING_KEYS = _bridge_schema._SCHEMA_MAPPING_KEYS
_SCHEMA_LITERAL_KEYS = _bridge_schema._SCHEMA_LITERAL_KEYS
_SCHEMA_STRIP_META_KEYS = _bridge_schema._SCHEMA_STRIP_META_KEYS
_TRUNCATED_PROMPT_REFUSAL_PATTERNS = _bridge_schema._TRUNCATED_PROMPT_REFUSAL_PATTERNS
_REFUSAL_JSON_KEYS = _bridge_schema._REFUSAL_JSON_KEYS
_is_truncated_prompt_refusal = _bridge_schema._is_truncated_prompt_refusal
format_json_decode_error = _bridge_schema.format_json_decode_error
extract_json_object = _bridge_schema.extract_json_object
_repair_json_object_candidate = _bridge_schema._repair_json_object_candidate
auto_fix_json_syntax = _bridge_schema.auto_fix_json_syntax
passes_repair_text_guard = _bridge_schema.passes_repair_text_guard
_looks_like_truncated_json = _bridge_schema._looks_like_truncated_json
_resolve_ref = _bridge_schema._resolve_ref
_json_equals = _bridge_schema._json_equals
_matches_type = _bridge_schema._matches_type
validate_json_schema = _bridge_schema.validate_json_schema
format_message_content = _bridge_schema.format_message_content
compact_schema_for_prompt = _bridge_schema.compact_schema_for_prompt
_json_type_for_const = _bridge_schema._json_type_for_const
inline_schema_for_native_finish = _bridge_schema.inline_schema_for_native_finish
_extract_blocks_slice = _bridge_schema._extract_blocks_slice
_decode_aspects_payload = _bridge_schema._decode_aspects_payload
is_ipa_only_translation_unit = _bridge_schema.is_ipa_only_translation_unit
unit_requires_pro_tier = _bridge_schema.unit_requires_pro_tier
_extract_response_schema_info = _bridge_schema._extract_response_schema_info
build_agent_prompt = _bridge_schema.build_agent_prompt
_serialized_schema_bytes = _bridge_schema._serialized_schema_bytes

_bridge_http = _load_sibling_module("bridge_http")
continuous_monotonic = _bridge_http.continuous_monotonic
MODEL_TIER_MAP = _bridge_http.MODEL_TIER_MAP
VALID_TIERS = _bridge_http.VALID_TIERS
VALID_REPAIR_TIERS = _bridge_http.VALID_REPAIR_TIERS
PROMPT_WARN_BYTES = _bridge_http.PROMPT_WARN_BYTES
PROMPT_TRUNCATION_RISK_BYTES = _bridge_http.PROMPT_TRUNCATION_RISK_BYTES
PROMPT_HARD_LIMIT_BYTES = _bridge_http.PROMPT_HARD_LIMIT_BYTES
BadRequestError = _bridge_http.BadRequestError
NativeSchemaRejectedError = _bridge_http.NativeSchemaRejectedError
ContextLengthExceededError = _bridge_http.ContextLengthExceededError
SubagentTimeoutError = _bridge_http.SubagentTimeoutError
_EmptyConnectionError = _bridge_http._EmptyConnectionError
parse_bool = _bridge_http.parse_bool
tier_to_model_name = _bridge_http.tier_to_model_name
parse_repair_tier = _bridge_http.parse_repair_tier
compute_max_in_flight = _bridge_http.compute_max_in_flight
compute_stage_summary = _bridge_http.compute_stage_summary
write_json_atomic = _bridge_http.write_json_atomic
append_jsonl_line = _bridge_http.append_jsonl_line
load_existing_metrics = _bridge_http.load_existing_metrics
read_http_request = _bridge_http.read_http_request
send_http_json = _bridge_http.send_http_json
SubagentBridgeServer = _bridge_http.SubagentBridgeServer

_bridge_state = _load_sibling_module("bridge_state")
EXPORTABLE_STATUSES = _bridge_state.EXPORTABLE_STATUSES
OPTIONAL_ILLUSTRATION_TASK_TYPES = _bridge_state.OPTIONAL_ILLUSTRATION_TASK_TYPES
FailedTaskInfo = _bridge_state.FailedTaskInfo
BookDbState = _bridge_state.BookDbState
EpubCheckSummary = _bridge_state.EpubCheckSummary
read_book_state = _bridge_state.read_book_state
inspect_epubcheck_report = _bridge_state.inspect_epubcheck_report
_PROCESSING_PHASE_TASK_TYPES = _bridge_state._PROCESSING_PHASE_TASK_TYPES
_ILLUSTRATION_SCOPE_STAGE_ORDER = _bridge_state._ILLUSTRATION_SCOPE_STAGE_ORDER
_EPUB_NON_CHAPTER_FILES = _bridge_state._EPUB_NON_CHAPTER_FILES
_IPA_SPAN_RE = _bridge_state._IPA_SPAN_RE
_is_illustration_task_type = _bridge_state._is_illustration_task_type
_read_illustration_progress = _bridge_state._read_illustration_progress
_read_progress_snapshot = _bridge_state._read_progress_snapshot
_count_epub_ipa_breakdown = _bridge_state._count_epub_ipa_breakdown
_count_epub_ipa_notes = _bridge_state._count_epub_ipa_notes
fetch_diagnostics_summary = _bridge_state.fetch_diagnostics_summary
read_quality_summary = _bridge_state.read_quality_summary
read_awaiting_human_candidates = _bridge_state.read_awaiting_human_candidates
_read_rooted_task_recovery_roots = _bridge_state._read_rooted_task_recovery_roots

_bridge_illustrations = _load_sibling_module("bridge_illustrations")
VALID_ILLUSTRATION_STYLES = _bridge_illustrations.VALID_ILLUSTRATION_STYLES
DEFAULT_ILLUSTRATION_STYLE = _bridge_illustrations.DEFAULT_ILLUSTRATION_STYLE
ILLUSTRATION_POLL_INTERVAL_SECONDS = _bridge_illustrations.ILLUSTRATION_POLL_INTERVAL_SECONDS
_ILLUSTRATION_STAGE_MODEL_SPEC = _bridge_illustrations._ILLUSTRATION_STAGE_MODEL_SPEC
_ILLUSTRATION_REFERENCE_STAGE_FIELDS = _bridge_illustrations._ILLUSTRATION_REFERENCE_STAGE_FIELDS
_ILLUSTRATION_CACHE_META_FILENAME = _bridge_illustrations._ILLUSTRATION_CACHE_META_FILENAME
_ILLUSTRATION_IMAGE_SUFFIXES = _bridge_illustrations._ILLUSTRATION_IMAGE_SUFFIXES
MAX_ILLUSTRATION_BYTES = _bridge_illustrations.MAX_ILLUSTRATION_BYTES
ImageReplyError = _bridge_illustrations.ImageReplyError
MissingImageOutputError = _bridge_illustrations.MissingImageOutputError
_TRANSIENT_CAPACITY_ERROR_RE = _bridge_illustrations._TRANSIENT_CAPACITY_ERROR_RE
_classify_illustration_error = _bridge_illustrations._classify_illustration_error
parse_illustration_style = _bridge_illustrations.parse_illustration_style
_IMAGE_MARKDOWN_RE = _bridge_illustrations._IMAGE_MARKDOWN_RE
_IMAGE_BACKTICK_RE = _bridge_illustrations._IMAGE_BACKTICK_RE
_IMAGE_QUOTED_PATH_RE = _bridge_illustrations._IMAGE_QUOTED_PATH_RE
_IMAGE_FILE_URI_RE = _bridge_illustrations._IMAGE_FILE_URI_RE
_IMAGE_ABS_PATH_RE = _bridge_illustrations._IMAGE_ABS_PATH_RE
_IMAGE_EXT_END_RE = _bridge_illustrations._IMAGE_EXT_END_RE
_ABS_PATH_START_RE = _bridge_illustrations._ABS_PATH_START_RE
_UNQUOTED_PATH_FORBIDDEN_CHARS = _bridge_illustrations._UNQUOTED_PATH_FORBIDDEN_CHARS
_MOMENT_FILENAME_UNSAFE_RE = _bridge_illustrations._MOMENT_FILENAME_UNSAFE_RE
_load_embed_illustrations_module = _bridge_illustrations._load_embed_illustrations_module
_safe_moment_filename_stem = _bridge_illustrations._safe_moment_filename_stem
_moment_filename_stem = _bridge_illustrations._moment_filename_stem
_default_allowed_image_roots = _bridge_illustrations._default_allowed_image_roots
_resolve_allowed_image_roots = _bridge_illustrations._resolve_allowed_image_roots
_copy_file_atomic = _bridge_illustrations._copy_file_atomic
_normalize_candidate_path_str = _bridge_illustrations._normalize_candidate_path_str
_collect_image_path_candidates = _bridge_illustrations._collect_image_path_candidates
_extract_and_validate_image_path = _bridge_illustrations._extract_and_validate_image_path
_find_existing_moment_image = _bridge_illustrations._find_existing_moment_image
_parse_cli_json_stdout = _bridge_illustrations._parse_cli_json_stdout
_fetch_illustrations_status = _bridge_illustrations._fetch_illustrations_status
_extract_generation_id_from_stdout = _bridge_illustrations._extract_generation_id_from_stdout
_read_accepted_chapter_moments_from_db = _bridge_illustrations._read_accepted_chapter_moments_from_db
_read_illustration_cache_identity = _bridge_illustrations._read_illustration_cache_identity
_invalidate_illustration_cache = _bridge_illustrations._invalidate_illustration_cache
_prepare_illustration_cache = _bridge_illustrations._prepare_illustration_cache
_build_illustration_image_prompt = _bridge_illustrations._build_illustration_image_prompt
compute_image_generation_summary = _bridge_illustrations.compute_image_generation_summary
_parse_regenerate_moments_args = _bridge_illustrations._parse_regenerate_moments_args
_cleanup_stale_moment_images = _bridge_illustrations._cleanup_stale_moment_images
_evaluate_illustrations_status = _bridge_illustrations._evaluate_illustrations_status
_run_illustrations_phase = _bridge_illustrations._run_illustrations_phase
_resolve_export_illustrations = _bridge_illustrations._resolve_export_illustrations
_load_cached_illustrations_summary = _bridge_illustrations._load_cached_illustrations_summary
_embed_illustrations_if_ready = _bridge_illustrations._embed_illustrations_if_ready


VALID_CORRECTION_MODES: frozenset[str] = frozenset({"full", "flagged_only", "off"})
VALID_RESUME_MODES: frozenset[str] = frozenset(
    {"", "analyze", "process", "worker", "retry_failed", "illustrations", "export"}
)
MAX_ILLUSTRATIONS_PER_CHAPTER = 5
BRIDGE_OPTIONS_FILENAME = "bridge_options.json"
_COMPLETE_RELEASE_OPTIONS = ("export_html", "run_epubcheck", "fail_on_epubcheck_warnings")
BRIDGE_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "preset",
        "correction_review_tier",
        "repair_tier",
        "native_schema",
        "smart_processing_tier",
        "seed_first_chapter",
        "route_ipa_only_to_flash",
        "generate_illustrations",
        "illustration_source",
        "require_complete_illustrations",
        *_COMPLETE_RELEASE_OPTIONS,
        "illustrations_per_chapter",
        "illustration_style",
        "illustration_reference_tier",
        "illustration_prompts_tier",
        "illustration_extract_tier",
        "illustration_alias_tier",
        "illustration_design_tier",
        "illustration_candidates_tier",
        "illustration_selection_tier",
        "illustration_prompt_tier",
        "illustration_concurrency",
        "pause_on_awaiting_human",
        "output_epub",
        "html_output_dir",
    }
)
# Public workflow arguments outside the sidecar allowlist and preset defaults.
RUNTIME_ARG_KEYS: tuple[str, ...] = (
    "acknowledge_unknown_outcome",
    "allow_missing_illustrations",
    "auto_accept_glossary",
    "book_id",
    "english_help",
    "epub_path",
    "illustration_files",
    "hard_prompt_limit_bytes",
    "moment_prompt_hints",
    "port",
    "progress_interval_seconds",
    "pronunciation_help",
    "pronunciation_variant",
    "reader_level",
    "regenerate_moments",
    "resume_from",
    "smoke_test",
    "strict_corrections",
    "work_dir",
)
GLOSSARY_READY_STATUSES: frozenset[str] = frozenset({"GLOSSARY_REVIEW", "READY_TO_PROCESS"})
ROOTED_TASK_TYPES: frozenset[str] = frozenset({"process_translation_unit", "regenerate_block"})
_RESTART_UNKNOWN_REASONS: frozenset[str] = frozenset({"unknown_outcome", "interrupted"})
DEFAULT_PORT = 18787
BRIDGE_PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {
        "concurrency": 6,
        "sequential_analysis": True,
        "seed_first_chapter": None,
        "narrative_tier": "flash",
        "pedagogical_tier": "pro",
        "processing_tier": "pro",
        "correction_tier": "pro",
        "correction_review_tier": "pro",
        "default_tier": "pro",
        "repair_tier": "flash",
        "native_schema": True,
        "smart_processing_tier": False,
        "route_ipa_only_to_flash": True,
        "max_unit_blocks": 36,
        "max_unit_source_chars": 8000,
        "scene_boundary_min_fill": 0.6,
        "read_as_is_block_weight": 0.5,
        "max_correction_request_bytes": 95000,
        "correction_mode": "flagged_only",
        "extract_scene_visual_facts": False,
        "compact_pronunciation_candidates": True,
        "generate_illustrations": False,
        "illustrations_per_chapter": 3,
        "illustration_style": DEFAULT_ILLUSTRATION_STYLE,
        "illustration_reference_tier": "pro",
        "illustration_prompts_tier": "pro",
        "illustration_extract_tier": "flash",
        "illustration_alias_tier": "flash",
        "illustration_design_tier": "pro",
        "illustration_candidates_tier": "flash",
        "illustration_selection_tier": "flash",
        "illustration_prompt_tier": "pro",
        "illustration_concurrency": 3,
        "export_html": False,
        "pause_on_awaiting_human": False,
        "debug_llm_payloads": False,
        "max_attempts": 2,
        "timeout_seconds": 720,
    },
    "fast_parallel": {
        "concurrency": 10,
        "sequential_analysis": False,
        "seed_first_chapter": True,
        "narrative_tier": "flash",
        "pedagogical_tier": "flash",
        "processing_tier": "pro",
        "correction_tier": "pro",
        "correction_review_tier": "flash",
        "default_tier": "pro",
        "repair_tier": "flash",
        "native_schema": True,
        "smart_processing_tier": False,
        "route_ipa_only_to_flash": True,
        "max_unit_blocks": 38,
        "max_unit_source_chars": 9500,
        "scene_boundary_min_fill": 0.6,
        "read_as_is_block_weight": 0.5,
        "max_correction_request_bytes": 95000,
        "correction_mode": "flagged_only",
        "extract_scene_visual_facts": False,
        "compact_pronunciation_candidates": True,
        "generate_illustrations": False,
        "illustrations_per_chapter": 3,
        "illustration_style": DEFAULT_ILLUSTRATION_STYLE,
        "illustration_reference_tier": "pro",
        "illustration_prompts_tier": "pro",
        "illustration_extract_tier": "flash",
        "illustration_alias_tier": "flash",
        "illustration_design_tier": "pro",
        "illustration_candidates_tier": "flash",
        "illustration_selection_tier": "flash",
        "illustration_prompt_tier": "pro",
        "illustration_concurrency": 3,
        "export_html": False,
        "pause_on_awaiting_human": False,
        "debug_llm_payloads": False,
        "max_attempts": 2,
        "timeout_seconds": 720,
    },
    "turbo": {
        "concurrency": 12,
        "sequential_analysis": False,
        "seed_first_chapter": True,
        "narrative_tier": "flash",
        "pedagogical_tier": "flash",
        "processing_tier": "pro",
        "correction_tier": "pro",
        "correction_review_tier": "flash",
        "default_tier": "pro",
        "repair_tier": "flash",
        "native_schema": True,
        "smart_processing_tier": True,
        "route_ipa_only_to_flash": True,
        "max_unit_blocks": 26,
        "max_unit_source_chars": 6500,
        "scene_boundary_min_fill": 0.6,
        "read_as_is_block_weight": 0.5,
        "max_correction_request_bytes": 95000,
        "correction_mode": "flagged_only",
        "extract_scene_visual_facts": False,
        "compact_pronunciation_candidates": True,
        "generate_illustrations": False,
        "illustrations_per_chapter": 3,
        "illustration_style": DEFAULT_ILLUSTRATION_STYLE,
        "illustration_reference_tier": "pro",
        "illustration_prompts_tier": "pro",
        "illustration_extract_tier": "flash",
        "illustration_alias_tier": "flash",
        "illustration_design_tier": "pro",
        "illustration_candidates_tier": "flash",
        "illustration_selection_tier": "flash",
        "illustration_prompt_tier": "pro",
        "illustration_concurrency": 3,
        "export_html": False,
        "pause_on_awaiting_human": False,
        "debug_llm_payloads": False,
        "max_attempts": 2,
        "timeout_seconds": 720,
    },
    "max_quality": {
        "concurrency": 6,
        "sequential_analysis": True,
        "seed_first_chapter": None,
        "narrative_tier": "flash",
        "pedagogical_tier": "pro",
        "processing_tier": "pro",
        "correction_tier": "pro",
        "correction_review_tier": "pro",
        "default_tier": "pro",
        "repair_tier": "flash",
        "native_schema": True,
        "smart_processing_tier": False,
        "route_ipa_only_to_flash": False,
        "max_unit_blocks": 28,
        "max_unit_source_chars": 8000,
        "scene_boundary_min_fill": 0.4,
        "read_as_is_block_weight": 1.0,
        "max_correction_request_bytes": 95000,
        "correction_mode": "full",
        "extract_scene_visual_facts": False,
        "compact_pronunciation_candidates": True,
        "generate_illustrations": False,
        "illustrations_per_chapter": 3,
        "illustration_style": DEFAULT_ILLUSTRATION_STYLE,
        "illustration_reference_tier": "pro",
        "illustration_prompts_tier": "pro",
        "illustration_extract_tier": "pro",
        "illustration_alias_tier": "flash",
        "illustration_design_tier": "pro",
        "illustration_candidates_tier": "pro",
        "illustration_selection_tier": "pro",
        "illustration_prompt_tier": "pro",
        "illustration_concurrency": 3,
        "export_html": False,
        "pause_on_awaiting_human": False,
        "debug_llm_payloads": False,
        "max_attempts": 3,
        "timeout_seconds": 720,
    },
    "debug": {
        "concurrency": 4,
        "sequential_analysis": False,
        "seed_first_chapter": False,
        "narrative_tier": "flash",
        "pedagogical_tier": "flash",
        "processing_tier": "flash",
        "correction_tier": "flash",
        "correction_review_tier": "flash",
        "default_tier": "flash",
        "repair_tier": "flash",
        "native_schema": True,
        "smart_processing_tier": False,
        "route_ipa_only_to_flash": True,
        "max_unit_blocks": 36,
        "max_unit_source_chars": 8000,
        "scene_boundary_min_fill": 0.6,
        "read_as_is_block_weight": 0.5,
        "max_correction_request_bytes": 95000,
        "correction_mode": "off",
        "extract_scene_visual_facts": False,
        "compact_pronunciation_candidates": True,
        "generate_illustrations": False,
        "illustrations_per_chapter": 3,
        "illustration_style": DEFAULT_ILLUSTRATION_STYLE,
        "illustration_reference_tier": "pro",
        "illustration_prompts_tier": "pro",
        "illustration_extract_tier": "flash",
        "illustration_alias_tier": "flash",
        "illustration_design_tier": "pro",
        "illustration_candidates_tier": "flash",
        "illustration_selection_tier": "flash",
        "illustration_prompt_tier": "pro",
        "illustration_concurrency": 3,
        "export_html": False,
        "pause_on_awaiting_human": False,
        "debug_llm_payloads": True,
        "max_attempts": 2,
        "timeout_seconds": 600,
    },
}


def parse_optional_bool(value: Any) -> bool | None:
    """Parse an optional boolean where `None` stays `None`."""
    if value is None:
        return None
    return parse_bool(value)


def _parse_int_option(value: Any, *, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum}, got bool {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _parse_float_option(value: Any, *, name: str, minimum: float = 0.01) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number >= {minimum}, got bool {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number >= {minimum}, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}, got {parsed}")
    return parsed


def _parse_unit_fraction_option(value: Any, *, name: str) -> float:
    """Validate a finite number in `(0.0, 1.0]` excluding booleans, NaN, and Inf."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number in (0, 1], got bool {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number in (0, 1], got {value!r}") from exc
    if not math.isfinite(parsed) or not (0.0 < parsed <= 1.0):
        raise ValueError(f"{name} must be a finite number in (0, 1], got {parsed!r}")
    return parsed


def _parse_strict_bool_option(value: Any, *, name: str) -> bool:
    """Validate a boolean option strictly (accepting `bool` or explicit boolean strings only)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "on", "y"}:
            return True
        if norm in {"false", "0", "no", "off", "n"}:
            return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def parse_correction_mode(value: Any, default: str = "full") -> str:
    """Validate and normalize `correction_mode` (`full`, `flagged_only`, `off`)."""
    raw = default if value is None else value
    norm = str(raw).strip().lower()
    if norm not in VALID_CORRECTION_MODES:
        raise ValueError(
            f"Unsupported correction_mode={value!r}; expected one of {sorted(VALID_CORRECTION_MODES)}"
        )
    return norm


def resolve_preset_options(
    args: Mapping[str, Any],
    *,
    base_overrides: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve bridge preset defaults and apply any explicit overrides from `args`."""
    raw_preset = args.get("preset")
    if raw_preset is None or str(raw_preset).strip() == "":
        saved_preset = base_overrides.get("preset") if base_overrides else None
        if saved_preset is not None and str(saved_preset).strip() != "":
            preset_name = str(saved_preset).strip().lower()
        else:
            preset_name = "balanced"
    else:
        preset_name = str(raw_preset).strip().lower()
    if preset_name not in BRIDGE_PRESETS:
        raise ValueError(
            f"Unsupported preset={raw_preset or preset_name!r}; expected one of {sorted(BRIDGE_PRESETS)}"
        )

    base = BRIDGE_PRESETS[preset_name]

    def _pick(key: str) -> Any:
        if key in args and args[key] is not None:
            return args[key]
        if base_overrides and key in base_overrides and base_overrides[key] is not None:
            return base_overrides[key]
        return base[key]

    generate_illustrations = parse_bool(
        _pick("generate_illustrations"), bool(base["generate_illustrations"])
    )
    illustrations_per_chapter = _parse_int_option(
        _pick("illustrations_per_chapter"), name="illustrations_per_chapter", minimum=1
    )
    if illustrations_per_chapter > MAX_ILLUSTRATIONS_PER_CHAPTER:
        raise ValueError(
            f"illustrations_per_chapter must be in 1..{MAX_ILLUSTRATIONS_PER_CHAPTER}, "
            f"got {illustrations_per_chapter}"
        )
    illustration_style = parse_illustration_style(
        _pick("illustration_style"), str(base["illustration_style"])
    )
    illustration_concurrency = _parse_int_option(
        _pick("illustration_concurrency"), name="illustration_concurrency", minimum=1
    )

    extract_scene_visual_facts = parse_bool(
        _pick("extract_scene_visual_facts"), bool(base["extract_scene_visual_facts"])
    )

    resolved: dict[str, Any] = {
        "concurrency": _parse_int_option(_pick("concurrency"), name="concurrency", minimum=1),
        "sequential_analysis": parse_bool(_pick("sequential_analysis"), bool(base["sequential_analysis"])),
        "seed_first_chapter": parse_optional_bool(_pick("seed_first_chapter")),
        "narrative_tier": str(_pick("narrative_tier")).strip().lower(),
        "pedagogical_tier": str(_pick("pedagogical_tier")).strip().lower(),
        "processing_tier": str(_pick("processing_tier")).strip().lower(),
        "correction_tier": str(_pick("correction_tier")).strip().lower(),
        "correction_review_tier": str(_pick("correction_review_tier")).strip().lower(),
        "default_tier": str(_pick("default_tier")).strip().lower(),
        "repair_tier": parse_repair_tier(_pick("repair_tier"), str(base["repair_tier"])),
        "native_schema": parse_bool(_pick("native_schema"), bool(base["native_schema"])),
        "smart_processing_tier": parse_bool(
            _pick("smart_processing_tier"), bool(base["smart_processing_tier"])
        ),
        "route_ipa_only_to_flash": parse_bool(
            _pick("route_ipa_only_to_flash"), bool(base["route_ipa_only_to_flash"])
        ),
        "max_unit_blocks": _parse_int_option(
            _pick("max_unit_blocks"), name="max_unit_blocks", minimum=1
        ),
        "max_unit_source_chars": _parse_int_option(
            _pick("max_unit_source_chars"), name="max_unit_source_chars", minimum=1
        ),
        "scene_boundary_min_fill": _parse_unit_fraction_option(
            _pick("scene_boundary_min_fill"), name="scene_boundary_min_fill"
        ),
        "read_as_is_block_weight": _parse_unit_fraction_option(
            _pick("read_as_is_block_weight"), name="read_as_is_block_weight"
        ),
        "max_correction_request_bytes": _parse_int_option(
            _pick("max_correction_request_bytes"),
            name="max_correction_request_bytes",
            minimum=16_384,
        ),
        "correction_mode": parse_correction_mode(
            _pick("correction_mode"), str(base["correction_mode"])
        ),
        "extract_scene_visual_facts": extract_scene_visual_facts,
        "compact_pronunciation_candidates": _parse_strict_bool_option(
            _pick("compact_pronunciation_candidates"),
            name="compact_pronunciation_candidates",
        ),
        "generate_illustrations": generate_illustrations,
        "illustrations_per_chapter": illustrations_per_chapter,
        "illustration_style": illustration_style,
        "illustration_reference_tier": str(_pick("illustration_reference_tier")).strip().lower(),
        "illustration_prompts_tier": str(_pick("illustration_prompts_tier")).strip().lower(),
        "illustration_extract_tier": str(_pick("illustration_extract_tier")).strip().lower(),
        "illustration_alias_tier": str(_pick("illustration_alias_tier")).strip().lower(),
        "illustration_design_tier": str(_pick("illustration_design_tier")).strip().lower(),
        "illustration_candidates_tier": str(_pick("illustration_candidates_tier")).strip().lower(),
        "illustration_selection_tier": str(_pick("illustration_selection_tier")).strip().lower(),
        "illustration_prompt_tier": str(_pick("illustration_prompt_tier")).strip().lower(),
        "illustration_concurrency": illustration_concurrency,
        "export_html": parse_bool(_pick("export_html"), bool(base["export_html"])),
        "pause_on_awaiting_human": parse_bool(
            _pick("pause_on_awaiting_human"), bool(base["pause_on_awaiting_human"])
        ),
        "debug_llm_payloads": parse_bool(
            _pick("debug_llm_payloads"), bool(base["debug_llm_payloads"])
        ),
        "max_attempts": _parse_int_option(
            _pick("max_attempts"), name="max_attempts", minimum=1
        ),
        "timeout_seconds": _parse_float_option(
            _pick("timeout_seconds"), name="timeout_seconds", minimum=0.01
        ),
    }

    for tier_key in (
        "narrative_tier",
        "pedagogical_tier",
        "processing_tier",
        "correction_tier",
        "correction_review_tier",
        "default_tier",
        "illustration_reference_tier",
        "illustration_prompts_tier",
        "illustration_extract_tier",
        "illustration_alias_tier",
        "illustration_design_tier",
        "illustration_candidates_tier",
        "illustration_selection_tier",
        "illustration_prompt_tier",
    ):
        tier_to_model_name(resolved[tier_key])

    return preset_name, resolved


def derive_book_id(epub_path: Path | None, explicit_book_id: str | None = None) -> str:
    """Derive a non-empty book identifier, falling back to a hash for non-ASCII stems."""
    if explicit_book_id is not None and str(explicit_book_id).strip():
        return str(explicit_book_id).strip()
    if epub_path is None:
        raise ValueError("epub_path is required when book_id is not explicitly provided")
    cleaned = re.sub(r"[^a-z0-9-]+", "-", epub_path.stem.lower()).strip("-")
    if cleaned:
        return cleaned
    digest = hashlib.sha256(epub_path.stem.encode("utf-8")).hexdigest()[:8]
    return f"book-{digest}"


def clean_subprocess_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment stripped of all `LINGUARY_*` overrides."""
    source = os.environ if base_env is None else base_env
    return {k: v for k, v in source.items() if not k.startswith("LINGUARY_")}


def write_config(
    config_path: Path,
    *,
    port: int,
    data_root: Path,
    default_model: str,
    narrative_model: str,
    pedagogical_model: str,
    processing_model: str,
    correction_model: str,
    timeout_seconds: float,
    max_attempts: int,
    auto_accept_glossary: bool,
    sequential_analysis: bool,
    concurrency: int,
    reader_level: str,
    correction_review_model: str | None = None,
    max_unit_blocks: int | None = None,
    max_unit_source_chars: int | None = None,
    scene_boundary_min_fill: float | None = None,
    read_as_is_block_weight: float | None = None,
    max_correction_request_bytes: int | None = None,
    correction_mode: str = "full",
    extract_scene_visual_facts: bool = False,
    compact_pronunciation_candidates: bool = False,
    debug_llm_payloads: bool = False,
) -> None:
    """Write isolated Linguary TOML configuration with proper string escaping."""
    data_root.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{port}/v1"
    normalized_correction_mode = parse_correction_mode(correction_mode)
    if not isinstance(compact_pronunciation_candidates, bool):
        raise ValueError(
            "compact_pronunciation_candidates must be a boolean, "
            f"got {compact_pronunciation_candidates!r}"
        )

    llm_lines = [
        "[llm]",
        'provider = "subagent-bridge"',
        f"base_url = {json.dumps(base_url)}",
        f"model = {json.dumps(default_model)}",
        f"narrative_analysis_model = {json.dumps(narrative_model)}",
        f"pedagogical_analysis_model = {json.dumps(pedagogical_model)}",
        "staged_analysis = true",
        f"processing_model = {json.dumps(processing_model)}",
        f"correction_model = {json.dumps(correction_model)}",
    ]
    if correction_review_model is not None and str(correction_review_model).strip():
        llm_lines.append(
            f"correction_review_model = {json.dumps(str(correction_review_model).strip())}"
        )
    llm_lines.extend(
        [
            'api_key = "local-subagent-bridge-key"',
            'proxy_mode = "direct"',
            f"timeout_seconds = {timeout_seconds:g}",
            f"max_attempts = {max_attempts}",
        ]
    )
    if max_unit_blocks is not None:
        llm_lines.append(
            f"max_unit_blocks = {_parse_int_option(max_unit_blocks, name='max_unit_blocks', minimum=1)}"
        )
    if max_unit_source_chars is not None:
        llm_lines.append(
            f"max_unit_source_chars = {_parse_int_option(max_unit_source_chars, name='max_unit_source_chars', minimum=1)}"
        )
    if scene_boundary_min_fill is not None:
        validated_fill = _parse_unit_fraction_option(
            scene_boundary_min_fill, name="scene_boundary_min_fill"
        )
        llm_lines.append(f"scene_boundary_min_fill = {validated_fill}")
    if read_as_is_block_weight is not None:
        validated_weight = _parse_unit_fraction_option(
            read_as_is_block_weight, name="read_as_is_block_weight"
        )
        llm_lines.append(f"read_as_is_block_weight = {validated_weight}")
    if max_correction_request_bytes is not None:
        llm_lines.append(
            "max_correction_request_bytes = "
            f"{_parse_int_option(max_correction_request_bytes, name='max_correction_request_bytes', minimum=16_384)}"
        )
    llm_lines.append(
        f"debug_llm_payloads = {'true' if debug_llm_payloads else 'false'}"
    )

    checks_lines = [
        "[checks]",
        f"auto_approve_glossary = {'true' if auto_accept_glossary else 'false'}",
        "auto_start_processing = false",
        f"sequential_analysis = {'true' if sequential_analysis else 'false'}",
        f"correction_mode = {json.dumps(normalized_correction_mode)}",
        f"extract_scene_visual_facts = {'true' if extract_scene_visual_facts else 'false'}",
        f"compact_pronunciation_candidates = {'true' if compact_pronunciation_candidates else 'false'}",
    ]

    toml = (
        "\n".join(
            [
                *llm_lines,
                "",
                *checks_lines,
                "",
                "[storage]",
                f"data_root = {json.dumps(str(data_root))}",
                "",
                "[worker]",
                f"concurrency = {concurrency}",
                "",
                "[reading]",
                f"reader_level = {json.dumps(reader_level)}",
            ]
        )
        + "\n"
    )
    config_path.write_text(toml, encoding="utf-8")


def read_port_from_config(config_path: Path) -> int | None:
    """Read the pinned bridge port from an existing `linguary_bridge.toml` file."""
    if not config_path.is_file():
        return None
    try:
        parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    llm = parsed.get("llm")
    if not isinstance(llm, dict):
        return None
    base_url = llm.get("base_url")
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    try:
        port = urlsplit(base_url).port
    except ValueError:
        return None
    return int(port) if port and port > 0 else None


def read_config_defaults(config_path: Path) -> dict[str, Any]:
    """Read persisted bridge run parameters from an existing `linguary_bridge.toml` file."""
    if not config_path.is_file():
        return {}
    try:
        parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    if not isinstance(parsed, dict):
        return {}

    defaults: dict[str, Any] = {}

    llm = parsed.get("llm")
    if isinstance(llm, dict):
        base_url = llm.get("base_url")
        if isinstance(base_url, str) and base_url.strip():
            with contextlib.suppress(ValueError):
                port = urlsplit(base_url).port
                if port and port > 0:
                    defaults["port"] = int(port)

        for toml_key, model_key, tier_key in (
            ("model", "default_model", "default_tier"),
            ("narrative_analysis_model", "narrative_model", "narrative_tier"),
            ("pedagogical_analysis_model", "pedagogical_model", "pedagogical_tier"),
            ("processing_model", "processing_model", "processing_tier"),
            ("correction_model", "correction_model", "correction_tier"),
            ("correction_review_model", "correction_review_model", "correction_review_tier"),
        ):
            raw_model = llm.get(toml_key)
            if isinstance(raw_model, str) and raw_model.strip():
                model_name = raw_model.strip()
                defaults[model_key] = model_name
                if model_name in MODEL_TIER_MAP:
                    defaults[tier_key] = MODEL_TIER_MAP[model_name]

        raw_timeout = llm.get("timeout_seconds")
        if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool):
            if math.isfinite(float(raw_timeout)) and float(raw_timeout) > 0:
                defaults["timeout_seconds"] = float(raw_timeout)

        for int_key, minimum in (
            ("max_attempts", 1),
            ("max_unit_blocks", 1),
            ("max_unit_source_chars", 1),
            ("max_correction_request_bytes", 16_384),
        ):
            raw_int = llm.get(int_key)
            if isinstance(raw_int, int) and not isinstance(raw_int, bool) and raw_int >= minimum:
                defaults[int_key] = raw_int

        for fraction_key in ("scene_boundary_min_fill", "read_as_is_block_weight"):
            raw_fraction = llm.get(fraction_key)
            if isinstance(raw_fraction, (int, float)) and not isinstance(raw_fraction, bool):
                val = float(raw_fraction)
                if math.isfinite(val) and 0.0 < val <= 1.0:
                    defaults[fraction_key] = val

        if isinstance(llm.get("debug_llm_payloads"), bool):
            defaults["debug_llm_payloads"] = llm["debug_llm_payloads"]

    checks = parsed.get("checks")
    if isinstance(checks, dict):
        if isinstance(checks.get("auto_approve_glossary"), bool):
            defaults["auto_accept_glossary"] = checks["auto_approve_glossary"]
        if isinstance(checks.get("sequential_analysis"), bool):
            defaults["sequential_analysis"] = checks["sequential_analysis"]
        raw_cm = checks.get("correction_mode")
        if isinstance(raw_cm, str) and raw_cm.strip().lower() in VALID_CORRECTION_MODES:
            defaults["correction_mode"] = raw_cm.strip().lower()
        if isinstance(checks.get("extract_scene_visual_facts"), bool):
            defaults["extract_scene_visual_facts"] = checks["extract_scene_visual_facts"]
        if isinstance(checks.get("compact_pronunciation_candidates"), bool):
            defaults["compact_pronunciation_candidates"] = checks[
                "compact_pronunciation_candidates"
            ]

    worker = parsed.get("worker")
    if isinstance(worker, dict):
        raw_conc = worker.get("concurrency")
        if isinstance(raw_conc, int) and not isinstance(raw_conc, bool) and raw_conc >= 1:
            defaults["concurrency"] = raw_conc

    reading = parsed.get("reading")
    if isinstance(reading, dict):
        raw_level = reading.get("reader_level")
        if isinstance(raw_level, str) and raw_level.strip():
            defaults["reader_level"] = raw_level.strip().lower()

    return defaults


def write_bridge_options(options_path: Path, options: Mapping[str, Any]) -> None:
    """Atomically persist allowlisted bridge-only options to `bridge_options.json`."""
    payload = {key: options[key] for key in sorted(BRIDGE_OPTION_KEYS) if key in options}
    write_json_atomic(options_path, payload)


def read_bridge_options(options_path: Path) -> dict[str, Any]:
    """Read validated allowlisted bridge-only options from `bridge_options.json` (never TOML keys)."""
    if not options_path.is_file():
        return {}
    try:
        loaded = json.loads(options_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(loaded, dict):
        return {}

    validated: dict[str, Any] = {}
    preset = loaded.get("preset")
    if isinstance(preset, str) and preset in BRIDGE_PRESETS:
        validated["preset"] = preset

    correction_review_tier = loaded.get("correction_review_tier")
    if isinstance(correction_review_tier, str) and correction_review_tier in VALID_TIERS:
        validated["correction_review_tier"] = correction_review_tier

    repair_tier = loaded.get("repair_tier")
    if isinstance(repair_tier, str) and repair_tier in VALID_REPAIR_TIERS:
        validated["repair_tier"] = repair_tier

    for bool_key in (
        "native_schema",
        "smart_processing_tier",
        "route_ipa_only_to_flash",
        "generate_illustrations",
        "require_complete_illustrations",
        *_COMPLETE_RELEASE_OPTIONS,
        "pause_on_awaiting_human",
    ):
        if bool_key in loaded and isinstance(loaded[bool_key], bool):
            validated[bool_key] = loaded[bool_key]
    if loaded.get("illustration_source") in ("antigravity", "local_files"):
        validated["illustration_source"] = loaded["illustration_source"]

    if "seed_first_chapter" in loaded:
        seed_val = loaded["seed_first_chapter"]
        if seed_val is None or isinstance(seed_val, bool):
            validated["seed_first_chapter"] = seed_val

    raw_per_ch = loaded.get("illustrations_per_chapter")
    if (
        isinstance(raw_per_ch, int)
        and not isinstance(raw_per_ch, bool)
        and 1 <= raw_per_ch <= MAX_ILLUSTRATIONS_PER_CHAPTER
    ):
        validated["illustrations_per_chapter"] = raw_per_ch

    raw_ill_style = loaded.get("illustration_style")
    if isinstance(raw_ill_style, str) and raw_ill_style in VALID_ILLUSTRATION_STYLES:
        validated["illustration_style"] = raw_ill_style

    for ill_tier_key in (
        "illustration_reference_tier",
        "illustration_prompts_tier",
        "illustration_extract_tier",
        "illustration_alias_tier",
        "illustration_design_tier",
        "illustration_candidates_tier",
        "illustration_selection_tier",
        "illustration_prompt_tier",
    ):
        raw_tier = loaded.get(ill_tier_key)
        if isinstance(raw_tier, str) and raw_tier in VALID_TIERS:
            validated[ill_tier_key] = raw_tier

    raw_ill_conc = loaded.get("illustration_concurrency")
    if (
        isinstance(raw_ill_conc, int)
        and not isinstance(raw_ill_conc, bool)
        and raw_ill_conc >= 1
    ):
        validated["illustration_concurrency"] = raw_ill_conc

    for path_key in ("output_epub", "html_output_dir"):
        raw_path = loaded.get(path_key)
        if isinstance(raw_path, str) and raw_path.strip() and "\x00" not in raw_path:
            validated[path_key] = raw_path

    return validated


async def run_cmd(
    cmd: Sequence[str],
    label: str,
    *,
    cwd: Path,
    log_fn: Callable[[str], None] = print,
    env: Mapping[str, str] | None = None,
    check: bool = True,
    db_path: Path | None = None,
    mono_clock: Callable[[], float] = time.monotonic,
    wall_clock: Callable[[], float] = continuous_monotonic,
    poll_interval: float | None = None,
    progress_interval_seconds: float = 90.0,
    bridge: SubagentBridgeServer | None = None,
    book_id: str | None = None,
) -> tuple[int, str, str]:
    """Execute a subprocess with cleaned env, optional read-only progress monitor, and clean cancel."""
    log_fn(f"Running {label}: {' '.join(cmd)}")
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(cwd),
        env=dict(clean_subprocess_env() if env is None else env),
        start_new_session=True,
    ))
    try:
        proc = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        proc = await spawn
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await proc.communicate()
        raise

    async def _progress_monitor() -> None:
        assert db_path is not None
        started = prev_mono = mono_clock()
        started_wall = prev_wall = last_change = wall_clock()
        last_snapshot = _read_progress_snapshot(db_path, bridge, book_id=book_id)
        try:
            while True:
                await asyncio.sleep(progress_interval_seconds if poll_interval is None else poll_interval)
                now, wall = mono_clock(), wall_clock()
                mono_step, wall_step = now - prev_mono, wall - prev_wall
                prev_mono, prev_wall = now, wall
                active = getattr(bridge, "in_flight_calls", {})
                gap = wall_step - mono_step
                if gap >= 30:
                    log_fn(f"[progress {label}] WARNING: detected system sleep / suspension gap of +{int(gap)}s "
                           f"(mono_step={int(mono_step)}s, wall_step={int(wall_step)}s, in_flight={len(active)})")
                snapshot = _read_progress_snapshot(db_path, bridge, book_id=book_id)
                if snapshot != last_snapshot:
                    last_snapshot, last_change = snapshot, wall
                if snapshot is not None:
                    log_fn(f"[progress {label} +{int(now - started)}s wall=+{int(wall - started_wall)}s] {snapshot}")
                running = active or "running=[" in (snapshot or "") or ":running=" in (snapshot or "")
                if running and wall - last_change >= max(2 * progress_interval_seconds, 180):
                    oldest = "none"
                    if active:
                        cid = min(active, key=lambda key: active[key]["start_wall"])
                        call = active[cid]
                        oldest = f"#{cid} {call['schema']} ({int(wall - call['start_wall'])}s wall)"
                    log_fn(f"[progress {label}] WARNING: no progress for {int(wall - last_change)}s wall; "
                           f"oldest_in_flight={oldest}")
        except asyncio.CancelledError:
            return

    monitor_task: asyncio.Task[None] | None = None
    if db_path is not None and progress_interval_seconds > 0:
        monitor_task = asyncio.create_task(_progress_monitor())

    communication = asyncio.create_task(proc.communicate())
    try:
        out_b, err_b = await asyncio.shield(communication)
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await communication
        raise
    finally:
        if monitor_task is not None:
            monitor_task.cancel()
            await asyncio.gather(monitor_task, return_exceptions=True)

    out = out_b.decode("utf-8", errors="replace")
    err = err_b.decode("utf-8", errors="replace")
    rc = proc.returncode if proc.returncode is not None else -1
    log_fn(f"[{label}] exit={rc}")
    if out.strip():
        log_fn(f"[{label} stdout]\n{out.strip()[:3000]}")
    if err.strip():
        log_fn(f"[{label} stderr]\n{err.strip()[:3000]}")
    if check and rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}:\n{err or out}")
    return rc, out, err


def _parse_glossary_summary(stdout: str) -> dict[str, int] | None:
    """Best-effort parse summary counters from `glossary list <book_id> --json` stdout."""
    try:
        data = json.loads((stdout or "").strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, Mapping):
        return None
    nested = data.get("summary") if isinstance(data.get("summary"), Mapping) else {}
    summary: dict[str, int] = {}
    for key in ("total", "pending", "auto_mandatory", "suggested", "awaiting_review"):
        val = data.get(key) if key in ("total", "pending") else nested.get(key, data.get(key))
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            summary[key] = val
    policy_summary = data.get("policy_summary")
    if isinstance(policy_summary, Mapping):
        flagged = policy_summary.get("model_flagged_review")
        if isinstance(flagged, int) and not isinstance(flagged, bool) and flagged >= 0:
            summary["model_flagged_review"] = flagged
    return summary or None


def _awaiting_glossary_payload(
    *,
    book_id: str,
    reader_level: str,
    config_path: Path,
    data_root: Path,
    metrics_path: Path,
    total_llm_calls: int,
    preset: str = "balanced",
    max_in_flight: int = 0,
    stage_summary: Mapping[str, Any] | None = None,
    glossary_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    quoted_cfg = shlex.quote(str(config_path))
    quoted_book = shlex.quote(book_id)
    inspect_cmd = (
        f"uv run python -m linguary.cli --config {quoted_cfg} "
        f"glossary list {quoted_book} --pending-only"
    )
    inspect_full_cmd = (
        f"uv run python -m linguary.cli --config {quoted_cfg} "
        f"glossary list {quoted_book} --full"
    )
    inspect_flagged_cmd = (
        f"uv run python -m linguary.cli --config {quoted_cfg} "
        f"glossary list {quoted_book} --flagged"
    )
    decide_cmd = (
        f"uv run python -m linguary.cli --config {quoted_cfg} "
        f"glossary decide {quoted_book} <concept_id> --action correct --translation <text>"
    )
    payload: dict[str, Any] = {
        "status": "awaiting_glossary_review",
        "preset": preset,
        "book_id": book_id,
        "reader_level": reader_level,
        "total_llm_calls": total_llm_calls,
        "max_in_flight": max_in_flight,
        "stage_summary": dict(stage_summary or {}),
        "metrics_path": str(metrics_path),
        "config_path": str(config_path),
        "data_root": str(data_root),
        "inspect_command": inspect_cmd,
        "inspect_full_command": inspect_full_cmd,
        "inspect_flagged_command": inspect_flagged_cmd,
        "next_step": (
            f"Inspect pending glossary items with `{inspect_cmd}`. "
            f"Use `{inspect_full_cmd}` for the full glossary or `{inspect_flagged_cmd}` for flagged items. "
            "Add `--json` for structured output. Approve/edit them "
            f"(e.g. `{decide_cmd}`), "
            'then continue the workflow with `resume_from="process"`.'
        ),
    }
    if glossary_summary is not None:
        payload["glossary_summary"] = dict(glossary_summary)
    return payload


def _corrections_inspect_command(config_path: Path, book_id: str) -> str:
    return (
        f"uv run python -m linguary.cli --config {shlex.quote(str(config_path))} "
        f"corrections list {shlex.quote(book_id)} --awaiting-only"
    )


def _awaiting_correction_payload(
    *,
    book_id: str,
    reader_level: str,
    config_path: Path,
    data_root: Path,
    metrics_path: Path,
    total_llm_calls: int,
    awaiting_human_candidates: Sequence[Mapping[str, Any]],
    generate_illustrations: bool = False,
    preset: str = "balanced",
    max_in_flight: int = 0,
    stage_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    quoted_cfg = shlex.quote(str(config_path))
    quoted_book = shlex.quote(book_id)
    inspect_cmd = _corrections_inspect_command(config_path, book_id)
    resolve_cmd = (
        f"uv run python -m linguary.cli --config {quoted_cfg} "
        f"corrections resolve {quoted_book} <candidate_id> --action {{accept|keep}}"
    )
    apply_cmd = f"uv run python -m linguary.cli --config {quoted_cfg} corrections apply {quoted_book} --file PATH"
    next_resume = "illustrations" if generate_illustrations else "export"
    return {
        "status": "awaiting_correction_review",
        "preset": preset,
        "book_id": book_id,
        "reader_level": reader_level,
        "total_llm_calls": total_llm_calls,
        "max_in_flight": max_in_flight,
        "stage_summary": dict(stage_summary or {}),
        "metrics_path": str(metrics_path),
        "config_path": str(config_path),
        "data_root": str(data_root),
        "awaiting_human_candidates": [dict(c) for c in awaiting_human_candidates],
        "inspect_command": inspect_cmd,
        "next_step": (
            f"Inspect awaiting correction candidates with `{inspect_cmd} [--full] [--json]`, "
            "prepare a JSON array with candidate_id, proposal_sha256, input_sha256 and action, "
            f"apply it with `{apply_cmd}` "
            f"or resolve them individually with `{resolve_cmd}`, "
            f'then continue the workflow with `resume_from="{next_resume}"`.'
        ),
    }


def _hint_for_non_processable_status(book_status: str | None, is_paused: bool) -> str:
    if is_paused:
        return (
            "Book queue is currently paused in `work_bindings`. "
            'Use `resume_from="worker"` or `resume_from="retry_failed"` instead of `resume_from="process"`.'
        )
    if book_status == "PROCESSING":
        return (
            'Book is already in status `PROCESSING`. Use `resume_from="worker"` '
            'or `resume_from="retry_failed"` instead of `resume_from="process"`.'
        )
    if book_status in EXPORTABLE_STATUSES:
        return (
            f'Book is already in status `{book_status}`. Use `resume_from="export"` '
            'instead of `resume_from="process"`.'
        )
    if book_status == "FAILED":
        return (
            'Book is in status `FAILED`. Inspect failed tasks and use `resume_from="retry_failed"` '
            'instead of `resume_from="process"`.'
        )
    if book_status in {"IMPORTED", "ANALYZING"}:
        return (
            f'Book is in status `{book_status}` (analysis not complete). '
            'Use `resume_from="analyze"` or `resume_from="retry_failed"`.'
        )
    return (
        f"Book status `{book_status}` is not ready for `linguary process` "
        "(expected `GLOSSARY_REVIEW` or `READY_TO_PROCESS`)."
    )


def _expand_path(raw: str | Path) -> Path:
    return Path(str(raw)).expanduser()


_EPUBCHECK_JAR_NAME = "epubcheck.jar"
_EPUBCHECK_JAR_SEARCH_DIRS: tuple[str, ...] = (
    "~/.linguary/epubcheck",
    "/opt/homebrew/opt/epubcheck/libexec",
    "/usr/local/opt/epubcheck/libexec",
    "/usr/share/java/epubcheck",
)


def _resolve_epubcheck_command(
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    jar_search_dirs: Sequence[str | Path] | None = None,
) -> list[str] | None:
    """Resolve EPUBCheck command prefix: `epubcheck` in PATH or `java -jar <epubcheck.jar>`."""
    epubcheck_bin = which_fn("epubcheck")
    if epubcheck_bin:
        return [epubcheck_bin]
    java_bin = which_fn("java")
    if not java_bin:
        return None
    search_dirs = _EPUBCHECK_JAR_SEARCH_DIRS if jar_search_dirs is None else jar_search_dirs
    for directory in search_dirs:
        root = Path(directory).expanduser()
        direct = root / _EPUBCHECK_JAR_NAME
        if direct.is_file():
            return [java_bin, "-jar", str(direct)]
        for nested in sorted(root.glob(f"*/{_EPUBCHECK_JAR_NAME}")):
            if nested.is_file():
                return [java_bin, "-jar", str(nested)]
    return None


def _load_export_html_module() -> Any:
    """Dynamically load sibling pure-stdlib `export_html.py`."""
    return _load_sibling_module("export_html.py", "linguary_subagent_export_html", "HTML export")


def _resolve_output_epub(
    args: Mapping[str, Any], *, work_dir: Path, book_id: str, reader_level: str, fallback: str | None
) -> Path:
    raw = args.get("output_epub")
    if raw is not None:
        if not isinstance(raw, (str, Path)) or "\x00" in str(raw):
            raise ValueError(f"Invalid output_epub: {raw!r}")
        if str(raw).strip():
            return _expand_path(raw).resolve()
    if fallback:
        return _expand_path(fallback).resolve()
    return (work_dir / f"{book_id}-{reader_level}-adapted.epub").resolve()


def _resolve_html_output_dir(
    args: Mapping[str, Any],
    *,
    work_dir: Path,
    output_epub: Path,
    fallback_dir: str | Path | None = None,
) -> Path:
    """Validate and resolve `html_output_dir` early when `export_html=True`."""
    if "html_output_dir" not in args or args["html_output_dir"] is None:
        html_dir = (
            _expand_path(fallback_dir) if fallback_dir is not None else (work_dir / "html")
        )
    else:
        raw_html_dir = args["html_output_dir"]
        if not isinstance(raw_html_dir, (str, Path)):
            raise ValueError(
                f"html_output_dir must be a path string or Path, got {type(raw_html_dir).__name__}"
            )
        raw_str = str(raw_html_dir)
        if not raw_str.strip() or "\x00" in raw_str:
            raise ValueError(f"Invalid html_output_dir: {raw_html_dir!r}")
        html_dir = _expand_path(raw_html_dir)
    if html_dir.exists() and not html_dir.is_dir():
        raise ValueError(f"html_output_dir exists and is not a directory: {html_dir}")
    if html_dir.resolve() == output_epub.resolve():
        raise ValueError(f"html_output_dir must not point to output_epub: {html_dir}")
    return html_dir.resolve()


def _strict_smoke_json(raw: str) -> Any:
    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj

    def reject_constant(value: str) -> Any:
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=reject_constant)


async def _smoke_test(port: int, repo_root: Path, env: Mapping[str, str]) -> str:
    schema = {
        "type": "object",
        "$defs": {"Inner": {
            "type": "object", "properties": {"greeting": {"type": "string"}},
            "required": ["greeting"], "additionalProperties": False,
        }},
        "properties": {"result": {"$ref": "#/$defs/Inner"}},
        "required": ["result"], "additionalProperties": False,
    }
    body = json.dumps({
        "model": "subagent-flash",
        "messages": [
            {"role": "system", "content": "Return JSON with nested item."},
            {"role": "user", "content": "Say hello in Russian inside result.greeting."},
        ],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "smoke_test", "strict": True, "schema": schema,
        }},
    }).encode()
    client = f"""
import os, urllib.error, urllib.request
request = urllib.request.Request(
    "http://127.0.0.1:{port}/v1/chat/completions", {body!r},
    {{"Content-Type": "application/json",
      "Authorization": "Bearer " + os.environ["LINGUARY_BRIDGE_API_KEY"]}},
)
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open(request, timeout=120) as reply:
        print(reply.read().decode("utf-8"))
except urllib.error.HTTPError as error:
    raise SystemExit(f"HTTP {{error.code}}") from None
except (OSError, UnicodeError) as error:
    raise SystemExit(type(error).__name__) from None
"""
    rc, out, err = await run_cmd(
        ["uv", "run", "python", "-c", client], "smoke_test",
        cwd=repo_root, env=env, log_fn=lambda _: None, check=False,
    )
    if rc:
        last_line = (err.strip().splitlines() or [""])[-1]
        reason = last_line if re.fullmatch(r"HTTP [0-9]{3}|[A-Za-z]+Error", last_line) else f"client exit {rc}"
        raise RuntimeError(f"Smoke test HTTP request failed: {reason}")
    try:
        response = _strict_smoke_json(out)
        content = _strict_smoke_json(response["choices"][0]["message"]["content"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError("Smoke test response is not a valid JSON completion") from None
    if validate_json_schema(content, schema) or not content["result"]["greeting"].strip():
        raise RuntimeError("Smoke test response must contain only result.greeting with a non-empty string")
    return out


_CODEX_MODELS_FILENAME = "codex_models.json"


@dataclass(slots=True)
class CodexModels:
    """Codex CLI model assignments for one workflow."""

    flash_model: str | None
    pro_model: str | None

    def __post_init__(self) -> None:
        for tier, model in (("flash", self.flash_model), ("pro", self.pro_model)):
            if model is None:
                continue
            if not isinstance(model, str) or not model.strip() or "\x00" in model or model.startswith("-"):
                raise ValueError(f"Invalid Codex {tier} model assignment")
            try:
                model.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError(f"Invalid Codex {tier} model assignment") from None

    def for_tier(self, tier: str) -> str | None:
        if tier in {"flash", "flash_lite"}:
            return self.flash_model
        return self.pro_model if tier == "pro" else None

    def restore(self, path: Path, book_id: str, log_fn: Callable[[str], None]) -> None:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            log_fn(f"Previous Codex model assignments are unavailable: {path}")
            return
        except OSError as exc:
            raise RuntimeError(f"Cannot open Codex model assignments in {path}: {exc.strerror}") from exc
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("expected a regular file")
            with os.fdopen(fd, encoding="utf-8", closefd=False) as handle:
                stored = json.load(handle)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot read Codex model assignments in {path}: {exc}") from exc
        finally:
            os.close(fd)
        if not isinstance(stored, dict) or type(stored.get("version")) is not int or stored["version"] != 1:
            raise ValueError(f"Unsupported Codex model assignments version in {path}")
        if stored.get("book_id") != book_id:
            raise ValueError(f"Codex model assignments in {path} belong to a different book")
        try:
            previous = CodexModels(stored["flash_model"], stored["pro_model"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid Codex model assignments in {path}: {exc}") from exc
        for key in ("flash_model", "pro_model"):
            old_model = getattr(previous, key)
            explicit_model = getattr(self, key)
            if explicit_model is None:
                setattr(self, key, old_model)
            elif explicit_model != old_model:
                log_fn(f"Changing Codex {key} from {old_model!r} to {explicit_model!r}")

    def save(self, path: Path, book_id: str) -> None:
        try:
            write_json_atomic(path, {
                "version": 1, "book_id": book_id,
                "flash_model": self.flash_model, "pro_model": self.pro_model,
            })
        except OSError as exc:
            raise RuntimeError(f"Cannot save Codex model assignments in {path}: {exc}") from exc


_LOCK_FILENAME = ".linguary-bridge.lock"


@contextlib.contextmanager
def _lock_work_dir(work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / _LOCK_FILENAME
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise RuntimeError(f"Cannot open bridge lock {path}: {exc.strerror}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError(f"Bridge lock is not a regular file: {path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {path}: {exc.strerror}") from exc
        yield
    finally:
        os.close(fd)


def _same_export_path(left: Path, right: Path) -> bool:
    if left == right:
        return True
    if left.exists() and right.exists():
        return left.samefile(right)
    if left == left.parent or right == right.parent:
        return False
    left_dir = next(parent for parent in left.parents if parent.is_dir())
    right_dir = next(parent for parent in right.parents if parent.is_dir())
    left_relative = left.relative_to(left_dir)
    right_relative = right.relative_to(right_dir)
    left_name = unicodedata.normalize("NFC", str(left_relative).casefold())
    right_name = unicodedata.normalize("NFC", str(right_relative).casefold())
    if left_name != right_name or not left_dir.samefile(right_dir):
        return False
    # Probe the two spellings in the destination filesystem, including nonexistent parents.
    with tempfile.TemporaryDirectory(dir=left_dir, prefix=".linguary-case-") as scratch:
        probe = Path(scratch) / left_relative
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.touch()
        return (Path(scratch) / right_relative).exists()


def _validate_export_paths(
    output_epub: Path, html_dir: Path | None, reserved: Sequence[Path],
) -> None:
    targets = [output_epub]
    if html_dir is not None:
        html_index = (html_dir / "index.html").resolve()
        if not html_index.is_relative_to(html_dir):
            raise ValueError(f"HTML export target escapes its output directory: {html_index}")
        targets.append(html_index)
    for i, target in enumerate(targets):
        if target.is_dir() or any(parent.exists() and not parent.is_dir() for parent in target.parents):
            raise ValueError(f"Invalid export file or parent directory: {target}")
        for other in [*targets[i + 1:], *reserved]:
            if (
                any(_same_export_path(target, candidate) for candidate in (other, *other.parents))
                or any(_same_export_path(other, parent) for parent in target.parents)
            ):
                raise ValueError(f"Conflicting export paths: {target} and {other}")


async def run_workflow_main(
    *,
    args: Mapping[str, Any],
    agent_fn: Callable[..., Any],
    log_fn: Callable[[str], None],
    phase_fn: Callable[[str], None],
    workspaces: Sequence[str | Path] = (),
    run_cmd_fn: Callable[..., Awaitable[tuple[int, str, str]]] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    allowed_image_roots: Sequence[str | Path] | None = None,
    supports_image_generation: bool = True,
    codex_models: CodexModels | None = None,
) -> dict[str, Any]:
    """Execute the end-to-end Linguary subagent bridge workflow."""
    repo_root = Path(workspaces[0]) if workspaces else Path.cwd()
    work_dir = _expand_path(args.get("work_dir") or (repo_root / ".linguary_subagent_work")).resolve()
    with _lock_work_dir(work_dir), contextlib.ExitStack() as stack:
        metrics_dir = work_dir
        if parse_bool(args.get("smoke_test"), False):
            metrics_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="linguary-smoke-")))
        return await _run_locked_workflow(
            args=args, agent_fn=agent_fn, log_fn=log_fn, phase_fn=phase_fn,
            repo_root=repo_root, work_dir=work_dir, metrics_path=metrics_dir / "bridge_metrics.json",
            run_cmd_fn=run_cmd_fn, which_fn=which_fn, allowed_image_roots=allowed_image_roots,
            supports_image_generation=supports_image_generation,
            codex_models=codex_models,
        )


async def _run_locked_workflow(
    *,
    args: Mapping[str, Any],
    agent_fn: Callable[..., Any],
    log_fn: Callable[[str], None],
    phase_fn: Callable[[str], None],
    repo_root: Path,
    work_dir: Path,
    metrics_path: Path,
    run_cmd_fn: Callable[..., Awaitable[tuple[int, str, str]]] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    allowed_image_roots: Sequence[str | Path] | None = None,
    supports_image_generation: bool = True,
    codex_models: CodexModels | None = None,
) -> dict[str, Any]:
    cmd_runner = run_cmd_fn or run_cmd
    progress_interval_seconds = float(args.get("progress_interval_seconds", 90.0))

    raw_hard_limit = args.get("hard_prompt_limit_bytes", PROMPT_HARD_LIMIT_BYTES)
    if raw_hard_limit is None or str(raw_hard_limit).strip().lower() in {"", "none", "null", "0", "false"}:
        hard_prompt_limit_bytes: int | None = None
    else:
        parsed_limit = int(raw_hard_limit)
        hard_prompt_limit_bytes = parsed_limit if parsed_limit > 0 else None

    smoke_test = parse_bool(args.get("smoke_test"), False)
    resume_from = str(args.get("resume_from", "") or "").strip().lower()
    if not smoke_test and resume_from not in VALID_RESUME_MODES:
        raise ValueError(
            f"Unsupported resume_from={resume_from!r}; expected one of {sorted(VALID_RESUME_MODES)}"
        )

    raw_regen_moments, raw_regen_hints = args.get("regenerate_moments"), args.get("moment_prompt_hints")
    if not smoke_test and (raw_regen_moments is not None or raw_regen_hints is not None):
        if resume_from != "illustrations":
            raise ValueError(
                'regenerate_moments and moment_prompt_hints require resume_from="illustrations", '
                f"got resume_from={resume_from!r}"
            )
        regenerate_moments, moment_prompt_hints = _parse_regenerate_moments_args(raw_regen_moments, raw_regen_hints)
    else:
        regenerate_moments, moment_prompt_hints = (), {}

    data_root = work_dir / "linguary_data"
    db_path = data_root / "linguary.db"
    config_path = work_dir / "linguary_bridge.toml"
    options_path = work_dir / BRIDGE_OPTIONS_FILENAME

    existing_cfg: dict[str, Any] = (
        read_config_defaults(config_path) if (resume_from and config_path.is_file()) else {}
    )
    if resume_from and options_path.is_file():
        existing_bridge_opts = read_bridge_options(options_path)
        for key in BRIDGE_OPTION_KEYS:
            if key == "correction_review_tier" and "correction_review_model" in existing_cfg:
                continue
            if key in existing_bridge_opts:
                existing_cfg[key] = existing_bridge_opts[key]

    explicit_port = args.get("port")
    if explicit_port is not None and str(explicit_port).strip() != "":
        bind_port = int(explicit_port)
    elif resume_from and config_path.is_file():
        pinned_port = existing_cfg.get("port")
        if pinned_port is None:
            pinned_port = read_port_from_config(config_path)
        bind_port = int(pinned_port) if pinned_port is not None else DEFAULT_PORT
    else:
        bind_port = DEFAULT_PORT

    if bind_port <= 0 and not smoke_test:
        raise ValueError(
            "Use a fixed non-zero `port` (e.g. 18787) for Linguary runs so resumes match pinned BookConditions."
        )

    saved_complete = existing_cfg.get("require_complete_illustrations", False)
    require_complete = parse_bool(args.get("require_complete_illustrations"), saved_complete)
    illustration_source = args.get("illustration_source") or existing_cfg.get("illustration_source")
    illustration_files = args.get("illustration_files")
    if illustration_source not in (None, "antigravity", "local_files"):
        raise ValueError("illustration_source must be antigravity or local_files")
    if illustration_files is not None and (
        not isinstance(illustration_files, Mapping) or resume_from != "illustrations" or illustration_source != "local_files"
    ):
        raise ValueError('illustration_files requires resume_from="illustrations" and illustration_source="local_files"')
    if illustration_source == "local_files" and regenerate_moments:
        raise ValueError("Use illustration_files to replace images when illustration_source=local_files")
    allow_missing_illustrations = parse_bool(args.get("allow_missing_illustrations"), False)
    if require_complete and (allow_missing_illustrations or parse_optional_bool(args.get("generate_illustrations")) is False):
        raise ValueError("Set require_complete_illustrations=false before requesting an export with missing or disabled illustrations")

    has_explicit_preset = args.get("preset") is not None and str(args.get("preset")).strip() != ""
    plan_options = _bridge_illustrations.ILLUSTRATION_PLAN_OPTIONS
    sticky_keys = (*plan_options, "generate_illustrations") if require_complete or illustration_source or saved_complete or regenerate_moments else ()
    if require_complete:
        sticky_keys += _COMPLETE_RELEASE_OPTIONS
    preset_name, preset_opts = resolve_preset_options(
        args,
        base_overrides={k: existing_cfg[k] for k in sticky_keys if k in existing_cfg} if has_explicit_preset else existing_cfg,
    )
    requested_plan = {key: preset_opts[key] for key in plan_options if args.get(key) is not None}
    pinned_illustrations = require_complete or illustration_source == "local_files"

    if resume_from == "illustrations":
        if (
            "generate_illustrations" in args
            and args["generate_illustrations"] is not None
            and parse_bool(args["generate_illustrations"], True) is False
        ):
            raise ValueError(
                'Cannot use resume_from="illustrations" with generate_illustrations=False'
            )
        generate_illustrations = True
    else:
        generate_illustrations = require_complete or bool(preset_opts["generate_illustrations"])

    if (
        generate_illustrations
        and not supports_image_generation
        and illustration_source != "local_files"
        and not smoke_test
        and resume_from != "export"
    ):
        raise ValueError(
            "This launcher requires Antigravity for illustration generation."
        )

    illustrations_per_chapter = int(preset_opts["illustrations_per_chapter"])
    illustration_style = str(preset_opts["illustration_style"])
    illustration_reference_tier = str(preset_opts["illustration_reference_tier"])
    illustration_prompts_tier = str(preset_opts["illustration_prompts_tier"])
    illustration_extract_tier = str(preset_opts["illustration_extract_tier"])
    illustration_alias_tier = str(preset_opts["illustration_alias_tier"])
    illustration_design_tier = str(preset_opts["illustration_design_tier"])
    illustration_candidates_tier = str(preset_opts["illustration_candidates_tier"])
    illustration_selection_tier = str(preset_opts["illustration_selection_tier"])
    illustration_prompt_tier = str(preset_opts["illustration_prompt_tier"])
    illustration_concurrency = int(preset_opts["illustration_concurrency"])
    export_html = bool(preset_opts["export_html"])
    pause_on_awaiting_human = bool(preset_opts["pause_on_awaiting_human"])
    debug_llm_payloads = bool(preset_opts["debug_llm_payloads"])

    raw_reader_level = args.get("reader_level")
    if raw_reader_level is not None and str(raw_reader_level).strip() != "":
        reader_level = str(raw_reader_level).strip().lower()
    else:
        reader_level = str(existing_cfg.get("reader_level") or "a2").strip().lower()

    concurrency = int(preset_opts["concurrency"])
    timeout_seconds = float(preset_opts["timeout_seconds"])
    max_attempts = int(preset_opts["max_attempts"])

    sequential_analysis = bool(preset_opts["sequential_analysis"])
    if "auto_accept_glossary" in args and args["auto_accept_glossary"] is not None:
        auto_accept_glossary = parse_bool(args["auto_accept_glossary"], True)
    elif "auto_accept_glossary" in existing_cfg:
        auto_accept_glossary = bool(existing_cfg["auto_accept_glossary"])
    else:
        auto_accept_glossary = True
    saved_release = existing_cfg if require_complete else {}
    run_epubcheck = parse_bool(args.get("run_epubcheck"), saved_release.get("run_epubcheck", True))
    fail_on_epubcheck_warnings = parse_bool(args.get("fail_on_epubcheck_warnings"), saved_release.get("fail_on_epubcheck_warnings", False))
    strict_corrections = parse_bool(args.get("strict_corrections"), False)
    acknowledge_unknown_outcome = parse_bool(args.get("acknowledge_unknown_outcome"), False)
    english_help = parse_optional_bool(args.get("english_help"))
    pronunciation_help = parse_optional_bool(args.get("pronunciation_help"))
    seed_first_chapter = preset_opts["seed_first_chapter"]
    max_unit_blocks = int(preset_opts["max_unit_blocks"])
    max_unit_source_chars = int(preset_opts["max_unit_source_chars"])
    scene_boundary_min_fill = float(preset_opts["scene_boundary_min_fill"])
    read_as_is_block_weight = float(preset_opts["read_as_is_block_weight"])
    max_correction_request_bytes = int(preset_opts["max_correction_request_bytes"])
    correction_mode = str(preset_opts["correction_mode"])
    if (
        resume_from not in ("", "analyze")
        and (
            "extract_scene_visual_facts" not in args
            or args["extract_scene_visual_facts"] is None
        )
        and "extract_scene_visual_facts" in existing_cfg
    ):
        extract_scene_visual_facts = bool(existing_cfg["extract_scene_visual_facts"])
    else:
        extract_scene_visual_facts = bool(preset_opts["extract_scene_visual_facts"])
    compact_pronunciation_candidates = bool(preset_opts["compact_pronunciation_candidates"])
    correction_review_tier = str(preset_opts["correction_review_tier"])
    repair_tier = str(preset_opts["repair_tier"])
    native_schema = bool(preset_opts["native_schema"])
    smart_processing_tier = bool(preset_opts["smart_processing_tier"])
    route_ipa_only_to_flash = bool(preset_opts["route_ipa_only_to_flash"])

    def _resolve_stage_model(tier_key: str, model_key: str) -> str:
        if (
            not has_explicit_preset
            and (tier_key not in args or args[tier_key] is None)
            and model_key in existing_cfg
            and tier_key not in existing_cfg
        ):
            return str(existing_cfg[model_key])
        return tier_to_model_name(preset_opts[tier_key])

    narrative_model = _resolve_stage_model("narrative_tier", "narrative_model")
    pedagogical_model = _resolve_stage_model("pedagogical_tier", "pedagogical_model")
    processing_model = _resolve_stage_model("processing_tier", "processing_model")
    correction_model = _resolve_stage_model("correction_tier", "correction_model")
    correction_review_model = _resolve_stage_model(
        "correction_review_tier", "correction_review_model"
    )
    default_model = _resolve_stage_model("default_tier", "default_model")

    initial_metrics = load_existing_metrics(metrics_path) if resume_from and not smoke_test else []
    api_key = secrets.token_urlsafe(32)
    worker_env = {**clean_subprocess_env(), "LINGUARY_BRIDGE_API_KEY": api_key}

    bridge = SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=(lambda _: None) if smoke_test else log_fn,
        metrics_path=metrics_path,
        api_key=api_key,
        default_model=default_model,
        timeout_seconds=timeout_seconds,
        initial_metrics=initial_metrics,
        hard_prompt_limit_bytes=hard_prompt_limit_bytes,
        correction_review_tier=correction_review_tier,
        **{
            option: preset_opts[option]
            for option, _, _ in _ILLUSTRATION_STAGE_MODEL_SPEC if not pinned_illustrations
        },
        repair_tier=repair_tier,
        native_schema=native_schema,
        smart_processing_tier=smart_processing_tier,
        route_ipa_only_to_flash=route_ipa_only_to_flash,
        codex_model_for_tier=codex_models.for_tier if codex_models is not None else None,
    )

    current_book_id: str | None = None

    async def exec_cmd(
        cmd: Sequence[str],
        label: str,
        *,
        check: bool = True,
    ) -> tuple[int, str, str]:
        if run_cmd_fn is None and tuple(cmd[-2:]) == ("worker", "--once"):
            return await run_cmd(
                cmd,
                label,
                cwd=repo_root,
                log_fn=log_fn,
                check=check,
                env=worker_env,
                db_path=db_path,
                progress_interval_seconds=progress_interval_seconds,
                bridge=bridge,
                book_id=current_book_id,
            )
        return await cmd_runner(cmd, label, cwd=repo_root, log_fn=log_fn, check=check)

    async def start_bridge() -> int:
        phase_fn("Start Local OpenAI Bridge")
        return await bridge.start(bind_port)

    persist_metrics = False
    illustration_release = False
    intermediate_epub = None
    try:
        if smoke_test:
            actual_port = await start_bridge()
            persist_metrics = True
            phase_fn("Smoke Test")
            out = await _smoke_test(actual_port, repo_root, worker_env)
            print("SMOKE_OK")
            return {"status": "smoke_ok", "output": out, "port": actual_port}

        raw_epub = args.get("epub_path")
        epub_path = _expand_path(raw_epub) if raw_epub else None
        explicit_book_id = str(args.get("book_id") or "").strip() or None

        if not resume_from:
            if epub_path is None or not epub_path.is_file():
                raise FileNotFoundError(f"Input EPUB not found: {epub_path}")
            book_id = derive_book_id(epub_path, explicit_book_id)
        else:
            if epub_path is not None:
                if not db_path.is_file() and not epub_path.is_file():
                    raise FileNotFoundError(f"Input EPUB not found: {epub_path}")
                book_id = derive_book_id(epub_path, explicit_book_id)
            else:
                if not explicit_book_id:
                    raise ValueError(
                        "Provide `book_id` (with an existing database) or `epub_path` when using `resume_from`."
                    )
                if not db_path.is_file():
                    raise FileNotFoundError(
                        f"Existing database not found at {db_path}; cannot resume without `epub_path`."
                    )
                book_id = explicit_book_id

        current_book_id = book_id

        output_epub = _resolve_output_epub(
            args, work_dir=work_dir, book_id=book_id, reader_level=reader_level,
            fallback=existing_cfg.get("output_epub") if resume_from else None,
        )
        html_output_dir = (
            _resolve_html_output_dir(
                args, work_dir=work_dir, output_epub=output_epub,
                fallback_dir=existing_cfg.get("html_output_dir") if resume_from else None,
            )
            if export_html
            else None
        )

        if resume_from == "illustrations" and db_path.is_file():
            state = read_book_state(db_path, book_id)
            if state.book_status is None:
                raise RuntimeError(f"Book {book_id!r} was not found in {db_path}")
            if state.book_status not in EXPORTABLE_STATUSES:
                raise RuntimeError(
                    f"Book {book_id!r} is in status `{state.book_status}`; "
                    'resume_from="illustrations" requires a processed book in '
                    f"{sorted(EXPORTABLE_STATUSES)}."
                )

        models_path = work_dir / _CODEX_MODELS_FILENAME
        _validate_export_paths(output_epub, html_output_dir, (work_dir / _LOCK_FILENAME, models_path))
        models_for_book = codex_models if resume_from != "export" else None
        if models_for_book is not None and resume_from:
            models_for_book.restore(models_path, book_id, log_fn)
            db_uri = f"{db_path.resolve().as_uri()}?mode=ro"
            with contextlib.closing(sqlite3.connect(db_uri, uri=True)) as connection:
                if connection.execute("SELECT 1 FROM books WHERE id = ?", (book_id,)).fetchone() is None:
                    raise RuntimeError(f"Book {book_id!r} was not found in {db_path}")
        if not resume_from and models_path.is_dir() and not models_path.is_symlink():
            raise RuntimeError(f"Expected a file for Codex model assignments in {models_path}")
        actual_port = await start_bridge()
        if not resume_from:
            with contextlib.ExitStack() as staging:
                staged_models = None
                if models_for_book is not None:
                    stage_dir = staging.enter_context(
                        tempfile.TemporaryDirectory(dir=work_dir, prefix=".linguary-models-")
                    )
                    staged_models = Path(stage_dir) / models_path.name
                    models_for_book.save(staged_models, book_id)
                for directory in (data_root, work_dir / "illustrations", work_dir / "html"):
                    if directory.exists():
                        shutil.rmtree(directory)
                options_path.unlink(missing_ok=True)
                if staged_models is not None:
                    staged_models.replace(models_path)
                else:
                    models_path.unlink(missing_ok=True)
            bridge.reset_metrics()
        elif models_for_book is not None:
            models_for_book.save(models_path, book_id)
        persist_metrics = True

        def _persist_config() -> None:
            write_config(
                config_path,
                port=actual_port,
                data_root=data_root,
                default_model=default_model,
                narrative_model=narrative_model,
                pedagogical_model=pedagogical_model,
                processing_model=processing_model,
                correction_model=correction_model,
                correction_review_model=correction_review_model,
                timeout_seconds=timeout_seconds,
                max_attempts=max_attempts,
                auto_accept_glossary=auto_accept_glossary,
                sequential_analysis=sequential_analysis,
                concurrency=concurrency,
                reader_level=reader_level,
                max_unit_blocks=max_unit_blocks,
                max_unit_source_chars=max_unit_source_chars,
                scene_boundary_min_fill=scene_boundary_min_fill,
                read_as_is_block_weight=read_as_is_block_weight,
                max_correction_request_bytes=max_correction_request_bytes,
                correction_mode=correction_mode,
                extract_scene_visual_facts=extract_scene_visual_facts,
                compact_pronunciation_candidates=compact_pronunciation_candidates,
                debug_llm_payloads=debug_llm_payloads,
            )

        defer_config_write = bool(regenerate_moments) and config_path.is_file()
        if not defer_config_write:
            _persist_config()
        bridge_options_payload: dict[str, Any] = {
            "preset": preset_name,
            "correction_review_tier": correction_review_tier,
            "repair_tier": repair_tier,
            "native_schema": native_schema,
            "smart_processing_tier": smart_processing_tier,
            "seed_first_chapter": seed_first_chapter,
            "route_ipa_only_to_flash": route_ipa_only_to_flash,
            "generate_illustrations": generate_illustrations,
            "require_complete_illustrations": require_complete,
            "run_epubcheck": run_epubcheck,
            "fail_on_epubcheck_warnings": fail_on_epubcheck_warnings,
            "illustrations_per_chapter": illustrations_per_chapter,
            "illustration_style": illustration_style,
            "illustration_reference_tier": illustration_reference_tier,
            "illustration_prompts_tier": illustration_prompts_tier,
            "illustration_extract_tier": illustration_extract_tier,
            "illustration_alias_tier": illustration_alias_tier,
            "illustration_design_tier": illustration_design_tier,
            "illustration_candidates_tier": illustration_candidates_tier,
            "illustration_selection_tier": illustration_selection_tier,
            "illustration_prompt_tier": illustration_prompt_tier,
            "illustration_concurrency": illustration_concurrency,
            "export_html": export_html,
            "pause_on_awaiting_human": pause_on_awaiting_human,
            "output_epub": str(output_epub.resolve()),
        }
        if html_output_dir is not None:
            bridge_options_payload["html_output_dir"] = str(html_output_dir.resolve())
        if illustration_source:
            bridge_options_payload["illustration_source"] = illustration_source
        defer_options = generate_illustrations and (resume_from == "export" or regenerate_moments or (resume_from == "illustrations" and pinned_illustrations))
        if not defer_options:
            write_bridge_options(options_path, bridge_options_payload)

        base_cmd = [
            "uv",
            "run",
            "python",
            "-m",
            "linguary.cli",
            "--config",
            str(config_path),
            "--reader-level",
            reader_level,
        ]

        def _log_near_timeout_warning(summary: Mapping[str, Mapping[str, Any]]) -> None:
            near_stages = [
                f"{name}={int(stats.get('near_timeout_calls', 0) or 0)}"
                for name, stats in summary.items()
                if int(stats.get("near_timeout_calls", 0) or 0) > 0
            ]
            if near_stages:
                total_near = sum(
                    int(stats.get("near_timeout_calls", 0) or 0) for stats in summary.values()
                )
                log_fn(
                    f"[bridge] WARNING: {total_near} near_timeout call(s) exceeded 75% of "
                    f"timeout_seconds ({timeout_seconds:g}s): {', '.join(near_stages)}"
                )

        async def _finish_awaiting_glossary() -> dict[str, Any]:
            glossary_summary: dict[str, int] | None = None
            try:
                rc, out, _ = await exec_cmd([*base_cmd, "glossary", "list", book_id, "--json"], "glossary-list-summary", check=False)
                if rc == 0:
                    glossary_summary = _parse_glossary_summary(out)
            except Exception as exc:
                log_fn(f"[glossary] WARNING: failed to fetch glossary summary: {exc}")
            stage_summary = bridge.stage_summary()
            _log_near_timeout_warning(stage_summary)
            payload = _awaiting_glossary_payload(
                book_id=book_id,
                reader_level=reader_level,
                config_path=config_path,
                data_root=data_root,
                metrics_path=metrics_path,
                total_llm_calls=len(bridge.metrics),
                preset=preset_name,
                max_in_flight=bridge.max_in_flight,
                stage_summary=stage_summary,
                glossary_summary=glossary_summary,
            )
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return payload

        async def _approve_and_process(*, require_ready_check: bool) -> None:
            if require_ready_check and db_path.is_file():
                state = read_book_state(db_path, book_id)
                if state.book_status is None:
                    raise RuntimeError(f"Book {book_id!r} was not found in {db_path}")
                if state.is_paused or state.book_status not in GLOSSARY_READY_STATUSES:
                    raise RuntimeError(
                        _hint_for_non_processable_status(state.book_status, state.is_paused)
                    )
                if auto_accept_glossary:
                    phase_fn("Approve Flagged Glossary Items")
                    await exec_cmd(
                        [*base_cmd, "glossary", "accept-all", book_id, "--json"],
                        "approve-glossary",
                    )
                phase_fn("Process, Translate & Correct")
                await exec_cmd([*base_cmd, "process", book_id], "process")
                await exec_cmd([*base_cmd, "worker", "--once"], "worker-process")
                return

            if auto_accept_glossary:
                phase_fn("Approve Flagged Glossary Items")
                await exec_cmd(
                    [*base_cmd, "glossary", "accept-all", book_id, "--json"],
                    "approve-glossary",
                )
            phase_fn("Process, Translate & Correct")
            await exec_cmd([*base_cmd, "process", book_id], "process")
            await exec_cmd([*base_cmd, "worker", "--once"], "worker-process")

        # --- Stage 1: Doctor & Import ---
        if not resume_from:
            phase_fn("Doctor & Import")
            await exec_cmd([*base_cmd, "doctor"], "doctor")
            assert epub_path is not None
            await exec_cmd(
                [*base_cmd, "import", str(epub_path), "--book-id", book_id], "import"
            )
            await exec_cmd([*base_cmd, "worker", "--once"], "worker-import")

        # --- Stage 2: Analyze ---
        if resume_from in ("", "analyze"):
            phase_fn("Analyze Chapters")
            analyze_cmd = [*base_cmd, "analyze", book_id]
            if english_help is True:
                analyze_cmd.append("--english-help")
            elif english_help is False:
                analyze_cmd.append("--no-english-help")
            if pronunciation_help is True:
                analyze_cmd.append("--pronunciation-help")
            elif pronunciation_help is False:
                analyze_cmd.append("--no-pronunciation-help")
            if args.get("pronunciation_variant"):
                analyze_cmd.extend(
                    ["--pronunciation-variant", str(args["pronunciation_variant"])]
                )
            if seed_first_chapter is True:
                analyze_cmd.append("--seed-first-chapter")
            elif seed_first_chapter is False:
                analyze_cmd.append("--no-seed-first-chapter")
            await exec_cmd(analyze_cmd, "analyze")
            await exec_cmd([*base_cmd, "worker", "--once"], "worker-analyze")

            if not auto_accept_glossary:
                return await _finish_awaiting_glossary()

            await _approve_and_process(require_ready_check=db_path.is_file())

        # --- Stage 3: Resume from process ---
        elif resume_from == "process":
            await _approve_and_process(require_ready_check=True)

        # --- Stage 4: Resume from worker ---
        elif resume_from == "worker":
            phase_fn("Resume Worker")
            await exec_cmd([*base_cmd, "resume", book_id], "resume")
            rc, out, err = await exec_cmd(
                [*base_cmd, "worker", "--once"], "worker-process", check=False
            )
            if db_path.is_file():
                post_state = read_book_state(db_path, book_id)
                blocking_failed = [
                    t
                    for t in post_state.failed_tasks
                    if t.task_type not in OPTIONAL_ILLUSTRATION_TASK_TYPES
                ]
                skipped_optional = [
                    t
                    for t in post_state.failed_tasks
                    if t.task_type in OPTIONAL_ILLUSTRATION_TASK_TYPES
                ]
                if skipped_optional:
                    skipped_summary = ", ".join(
                        f"{t.task_id} ({t.task_type})" for t in skipped_optional
                    )
                    log_fn(f"[worker] Ignoring optional failed illustration task(s): {skipped_summary}")
                if blocking_failed:
                    summary = ", ".join(f"{t.task_id} ({t.task_type})" for t in blocking_failed)
                    raise RuntimeError(
                        f"Worker finished with remaining failed task(s): {summary}. "
                        'Inspect errors and run with `resume_from="retry_failed"`.'
                    )
                if rc != 0:
                    raise RuntimeError(f"worker-process failed with exit code {rc}:\n{err or out}")
                if post_state.book_status in GLOSSARY_READY_STATUSES:
                    if not auto_accept_glossary:
                        return await _finish_awaiting_glossary()
                    await _approve_and_process(require_ready_check=True)
                elif post_state.book_status not in EXPORTABLE_STATUSES:
                    raise RuntimeError(
                        f"Worker completed with no failed tasks, but book {book_id!r} is in status "
                        f"`{post_state.book_status}` (not ready for export)."
                    )
            elif rc != 0:
                raise RuntimeError(f"worker-process failed with exit code {rc}:\n{err or out}")

        # --- Stage 5: Retry failed ---
        elif resume_from == "retry_failed":
            phase_fn("Recover & Retry Failed Tasks")
            state = read_book_state(db_path, book_id)
            if state.book_status is None:
                raise RuntimeError(f"Book {book_id!r} was not found in {db_path}")

            if state.is_paused:
                await exec_cmd([*base_cmd, "resume", book_id], "resume")

            if state.running_task_ids:
                log_fn(
                    f"[retry_failed] Found {len(state.running_task_ids)} running task(s); "
                    "running `worker --once` to recover interrupted work."
                )
                await exec_cmd(
                    [*base_cmd, "worker", "--once"],
                    "worker-recover-interrupted",
                    check=False,
                )
                state = read_book_state(db_path, book_id)

            for failed in state.failed_tasks:
                if failed.task_type in OPTIONAL_ILLUSTRATION_TASK_TYPES:
                    log_fn(
                        f"[retry_failed] Skipping optional illustration task {failed.task_id} "
                        f"(`{failed.task_type}`) — use illustration CLI commands to regenerate it."
                    )
                    continue
                if (
                    failed.task_type == "chapter_correction"
                    and failed.unacknowledged_unknown_attempts > 0
                ):
                    if not acknowledge_unknown_outcome:
                        manual_cmd = (
                            f"uv run python -m linguary.cli --config {config_path} "
                            f"retry {failed.task_id} --acknowledge-unknown-outcome"
                        )
                        raise RuntimeError(
                            f"Task {failed.task_id} (`chapter_correction`) has "
                            f"{failed.unacknowledged_unknown_attempts} unacknowledged `unknown` "
                            "LLM attempt(s) with potential duplicate-billing risk. "
                            "Re-run with `acknowledge_unknown_outcome=true` or run:\n"
                            f"  {manual_cmd}"
                        )
                    await exec_cmd(
                        [*base_cmd, "retry", failed.task_id, "--acknowledge-unknown-outcome"],
                        f"retry-{failed.task_id[:8]}",
                    )
                else:
                    rc, out, err = await exec_cmd(
                        [*base_cmd, "retry", failed.task_id],
                        f"retry-{failed.task_id[:8]}",
                        check=False,
                    )
                    if rc != 0:
                        detail = (err or out).strip()
                        if failed.task_type in ROOTED_TASK_TYPES:
                            roots = _read_rooted_task_recovery_roots(
                                db_path,
                                book_id,
                                failed.task_id,
                                config_path=config_path,
                                cwd=repo_root,
                            )
                            if roots:
                                restart_lines: list[str] = []
                                regen_lines: list[str] = []
                                has_limit_reason = False
                                for root_info in roots:
                                    r_reason = root_info["reason"]
                                    op_kind = root_info["operation_kind"]
                                    if r_reason == "limit":
                                        has_limit_reason = True
                                    meta = [f"status={root_info['status']}"]
                                    if r_reason:
                                        meta.append(f"reason={r_reason}")
                                    if op_kind:
                                        meta.append(f"operation_kind={op_kind}")
                                    is_regeneration = (
                                        failed.task_type == "regenerate_block"
                                        or (op_kind is not None and op_kind != "translation")
                                    )
                                    if is_regeneration:
                                        regen_lines.append(
                                            f"  root_id={root_info['root_id']} "
                                            f"generation={root_info['generation']} "
                                            f"({', '.join(meta)})"
                                        )
                                    else:
                                        ack_flag = (
                                            " --acknowledge-unknown-outcome"
                                            if (
                                                r_reason in _RESTART_UNKNOWN_REASONS
                                                or root_info["has_unknown_or_sent_attempts"]
                                            )
                                            else ""
                                        )
                                        cmd_str = (
                                            f"uv run python -m linguary.cli --config "
                                            f"{shlex.quote(str(config_path))} restart-translation "
                                            f"{shlex.quote(book_id)} "
                                            f"{shlex.quote(root_info['root_id'])} "
                                            f"--expected-generation {root_info['generation']}"
                                            f"{ack_flag}"
                                        )
                                        restart_lines.append(f"  {cmd_str} ({', '.join(meta)})")
                                limit_note = (
                                    "\nCall limit reached (`reason=limit`): you can also extend "
                                    "the call budget via the Linguary Web API/UI before retrying."
                                    if has_limit_reason
                                    else ""
                                )
                                hint_sections: list[str] = []
                                if restart_lines:
                                    hint_sections.append(
                                        "Hint: run explicit `restart-translation` for the bound "
                                        "translation recovery root(s):\n"
                                        + "\n".join(restart_lines)
                                    )
                                if regen_lines:
                                    hint_sections.append(
                                        "Hint: block regeneration root(s) cannot be restarted via "
                                        "`restart-translation`; inspect the root(s) below and "
                                        "submit a new block regeneration request:\n"
                                        + "\n".join(regen_lines)
                                    )
                                raise RuntimeError(
                                    f"Cannot retry rooted task {failed.task_id} "
                                    f"(`{failed.task_type}`): {detail}\n"
                                    + "\n".join(hint_sections)
                                    + limit_note
                                )
                            if failed.task_type == "regenerate_block":
                                raise RuntimeError(
                                    f"Cannot retry rooted task {failed.task_id} "
                                    f"(`{failed.task_type}`): {detail}\n"
                                    "Hint: `regenerate_block` cannot use `restart-translation`; "
                                    "submit a new block regeneration request."
                                )
                            raise RuntimeError(
                                f"Cannot retry rooted task {failed.task_id} (`{failed.task_type}`): "
                                f"{detail}\n"
                                "Hint: rooted translation tasks require explicit "
                                "`restart-translation` (e.g. `uv run python -m linguary.cli --config "
                                f"{shlex.quote(str(config_path))} restart-translation "
                                f"{shlex.quote(book_id)} <root_id> "
                                "--expected-generation <N> [--acknowledge-unknown-outcome]`)."
                            )
                        raise RuntimeError(
                            f"retry-{failed.task_id[:8]} failed with exit code {rc}:\n{detail}"
                        )

            rc, out, err = await exec_cmd(
                [*base_cmd, "worker", "--once"], "worker-retry", check=False
            )
            post_state = read_book_state(db_path, book_id)
            blocking_failed = [
                t
                for t in post_state.failed_tasks
                if t.task_type not in OPTIONAL_ILLUSTRATION_TASK_TYPES
            ]
            skipped_optional = [
                t
                for t in post_state.failed_tasks
                if t.task_type in OPTIONAL_ILLUSTRATION_TASK_TYPES
            ]
            if skipped_optional:
                skipped_summary = ", ".join(f"{t.task_id} ({t.task_type})" for t in skipped_optional)
                log_fn(
                    f"[retry_failed] Ignoring optional failed illustration task(s): {skipped_summary}"
                )
            if blocking_failed:
                summary = ", ".join(f"{t.task_id} ({t.task_type})" for t in blocking_failed)
                raise RuntimeError(
                    f"Retry worker finished with remaining failed task(s): {summary}. "
                    "Fix the underlying error before exporting."
                )
            if rc != 0:
                raise RuntimeError(f"worker-retry failed with exit code {rc}:\n{err or out}")

            if post_state.book_status in GLOSSARY_READY_STATUSES:
                if not auto_accept_glossary:
                    return await _finish_awaiting_glossary()
                await _approve_and_process(require_ready_check=True)
            elif post_state.book_status in EXPORTABLE_STATUSES:
                pass
            else:
                raise RuntimeError(
                    f"Retry worker completed with no failed tasks, but book {book_id!r} is in status "
                    f"`{post_state.book_status}` (not ready for export). "
                    "Inspect pending tasks, paused queue bindings, or stopped recovery roots."
                )

        if pause_on_awaiting_human and resume_from not in ("illustrations", "export"):
            early_awaiting = read_awaiting_human_candidates(
                db_path,
                book_id,
                config_path=config_path,
                cwd=repo_root,
            )
            if early_awaiting:
                stage_summary = bridge.stage_summary()
                _log_near_timeout_warning(stage_summary)
                pause_payload = _awaiting_correction_payload(
                    book_id=book_id,
                    reader_level=reader_level,
                    config_path=config_path,
                    data_root=data_root,
                    metrics_path=metrics_path,
                    total_llm_calls=len(bridge.metrics),
                    awaiting_human_candidates=early_awaiting,
                    generate_illustrations=generate_illustrations,
                    preset=preset_name,
                    max_in_flight=bridge.max_in_flight,
                    stage_summary=stage_summary,
                )
                print(json.dumps(pause_payload, ensure_ascii=False, indent=2))
                return pause_payload

        illustrations_summary: dict[str, Any] | None = None
        illustration_release = generate_illustrations and pinned_illustrations
        if generate_illustrations and resume_from != "export":
            illustrations_summary = await _run_illustrations_phase(
                exec_cmd=exec_cmd,
                base_cmd=base_cmd,
                book_id=book_id,
                work_dir=work_dir,
                illustrations_per_chapter=illustrations_per_chapter,
                illustration_reference_tier=illustration_reference_tier,
                illustration_prompts_tier=illustration_prompts_tier,
                illustration_extract_tier=illustration_extract_tier,
                illustration_alias_tier=illustration_alias_tier,
                illustration_design_tier=illustration_design_tier,
                illustration_candidates_tier=illustration_candidates_tier,
                illustration_selection_tier=illustration_selection_tier,
                illustration_prompt_tier=illustration_prompt_tier,
                illustration_concurrency=illustration_concurrency,
                illustration_style=illustration_style,
                db_path=db_path,
                timeout_seconds=timeout_seconds,
                agent_fn=agent_fn,
                log_fn=log_fn,
                phase_fn=phase_fn,
                allowed_image_roots=allowed_image_roots,
                allow_missing_illustrations=allow_missing_illustrations,
                regenerate_moments=regenerate_moments or None,
                moment_prompt_hints=moment_prompt_hints or None,
                illustration_source=illustration_source or "antigravity",
                require_complete=require_complete,
                accepted_settings=requested_plan if regenerate_moments or (resume_from == "illustrations" and illustration_release) else None,
                illustration_files=illustration_files,
            )
            if defer_options and (not illustrations_summary.get("incomplete") or illustrations_summary.get("awaiting_files")):
                if defer_config_write:
                    _persist_config()
                write_bridge_options(options_path, bridge_options_payload)
        elif generate_illustrations and resume_from == "export":
            requested_style = parse_illustration_style(args["illustration_style"]) if args.get("illustration_style") is not None else None
            illustrations_summary = await _resolve_export_illustrations(
                exec_cmd=exec_cmd, base_cmd=base_cmd, book_id=book_id, work_dir=work_dir,
                log_fn=log_fn, requested_style=requested_style, allow_missing_illustrations=allow_missing_illustrations,
                accepted_settings=requested_plan if require_complete else None,
            )
            if not illustrations_summary.get("incomplete"):
                write_bridge_options(options_path, bridge_options_payload)

        expected_pairs = None
        if illustrations_summary is not None:
            illustrations_summary["illustration_source"] = illustration_source or "antigravity"
            expected_pairs = illustrations_summary.pop("_expected_pairs", None)
            if illustrations_summary.get("awaiting_files") and not allow_missing_illustrations:
                result = {"status": "awaiting_illustration_files", "book_id": book_id, "illustrations_summary": illustrations_summary}
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return result

        async def confirm_generation() -> None:
            if expected_pairs is not None:
                await _fetch_illustrations_status(
                    exec_cmd, base_cmd, book_id, illustrations_summary["generation_id"], first_page_only=True,
                )

        if expected_pairs is not None:
            manifest = illustrations_summary.get("manifest_path")
            _bridge_illustrations._check_illustration_pairs(
                expected_pairs, Path(manifest) if manifest else [], "Illustration manifest",
            )
            await confirm_generation()

        # --- Stage 6: Export & Validate ---
        phase_fn("Export & Validate")
        output_epub.parent.mkdir(parents=True, exist_ok=True)
        report_path = output_epub.with_suffix(".epubcheck.json")
        report_path.unlink(missing_ok=True)

        export_cmd = [*base_cmd, "export", book_id, "--output", str(output_epub)]
        if strict_corrections:
            export_cmd.append("--strict-corrections")
        await exec_cmd(export_cmd, "export")
        intermediate_epub = str(output_epub)

        embedded_illustrations = (
            _embed_illustrations_if_ready(
                illustrations_summary=illustrations_summary,
                output_epub=output_epub,
                db_path=db_path,
                report_path=report_path,
                log_fn=log_fn,
                book_id=book_id,
                config_path=config_path,
                cwd=repo_root,
                expected_pairs=expected_pairs,
            )
            if generate_illustrations
            else False
        )
        if expected_pairs and not embedded_illustrations:
            _bridge_illustrations._check_illustration_pairs(expected_pairs, (), "EPUB did not embed the planned illustrations")

        epubcheck_summary: EpubCheckSummary | None = None
        if run_epubcheck:
            if embedded_illustrations or require_complete:
                if require_complete:
                    report_path.unlink(missing_ok=True)
                epubcheck_prefix = _resolve_epubcheck_command(which_fn=which_fn)
                if epubcheck_prefix:
                    epubcheck_cmd = [
                        *epubcheck_prefix,
                        str(output_epub),
                        "--json",
                        str(report_path),
                    ]
                    if require_complete and fail_on_epubcheck_warnings:
                        epubcheck_cmd.append("--failonwarnings")
                    rc, out, err = await exec_cmd(
                        epubcheck_cmd,
                        "epubcheck-post-illustrations",
                        check=False,
                    )
                    if report_path.is_file() and (not require_complete or rc == 0):
                        epubcheck_summary = inspect_epubcheck_report(
                            report_path,
                            fail_on_warnings=fail_on_epubcheck_warnings,
                            log_fn=log_fn,
                            require_results=require_complete,
                        )
                    elif rc != 0:
                        raise RuntimeError(
                            f"epubcheck-post-illustrations failed with exit code {rc}:\n"
                            f"{err or out}"
                        )
                    else:
                        epubcheck_summary = EpubCheckSummary(status="passed_cli")
                else:
                    if require_complete:
                        raise RuntimeError("EPUBCheck unavailable: install epubcheck or set run_epubcheck=false")
                    log_fn(
                        "[epubcheck] WARNING: neither `epubcheck` in PATH nor `java` + "
                        "`epubcheck.jar` was found after embedding illustrations; "
                        "skipping post-embed validation."
                    )
                    epubcheck_summary = EpubCheckSummary(status="unavailable")
            elif report_path.is_file():
                epubcheck_summary = inspect_epubcheck_report(
                    report_path,
                    fail_on_warnings=fail_on_epubcheck_warnings,
                    log_fn=log_fn,
                )
            else:
                epubcheck_prefix = _resolve_epubcheck_command(which_fn=which_fn)
                if epubcheck_prefix:
                    epubcheck_cmd = [*epubcheck_prefix]
                    if fail_on_epubcheck_warnings:
                        epubcheck_cmd.append("--failonwarnings")
                    epubcheck_cmd.append(str(output_epub))
                    await exec_cmd(epubcheck_cmd, "epubcheck")
                    epubcheck_summary = EpubCheckSummary(status="passed_cli")
                else:
                    log_fn(
                        "[epubcheck] WARNING: export did not produce "
                        f"{report_path.name} and neither `epubcheck` in PATH nor `java` + "
                        "`epubcheck.jar` was found; skipping external check."
                    )
                    epubcheck_summary = EpubCheckSummary(status="unavailable")

        html_export_info: dict[str, Any] | None = None
        if export_html and html_output_dir is not None:
            await confirm_generation()
            export_html_mod = _load_export_html_module()
            html_export_info = export_html_mod.export_epub_to_html(
                output_epub,
                html_output_dir,
            )
            log_fn(
                f"[export_html] wrote {html_export_info['index_path']} "
                f"({html_export_info['sections_count']} sections, "
                f"{html_export_info['assets_count']} assets)"
            )

        diagnostics_summary = fetch_diagnostics_summary(
            book_id, config_path, db_path=db_path, cwd=repo_root
        )
        quality_summary = read_quality_summary(
            db_path,
            book_id,
            output_epub=output_epub,
            bridge_metrics=bridge.metrics,
            epubcheck_summary=epubcheck_summary,
            config_path=config_path,
            diagnostics_summary=diagnostics_summary,
            cwd=repo_root,
        )
        log_fn(
            "[quality_summary] "
            f"warnings={quality_summary['warnings_total']} "
            f"(import={quality_summary['import_warnings']}, result={quality_summary['result_warnings']}) | "
            f"retries={quality_summary['llm_retries']} "
            f"validation_rejections={quality_summary['llm_validation_rejections']} "
            f"bridge_repairs={quality_summary['bridge_repairs']} | "
            f"corrections(applied={quality_summary['auto_applied']}, "
            f"rejected={quality_summary['auto_rejected']}, awaiting={quality_summary['awaiting_human']}) | "
            f"ipa(epub={quality_summary['ipa_epub_rendered']}, "
            f"standalone={quality_summary['ipa_epub_standalone']}, "
            f"in_notes={quality_summary['ipa_epub_in_notes']}, "
            f"db={quality_summary['ipa_db_total']}) | "
            f"epubcheck={quality_summary['epubcheck_status']}"
        )

        awaiting_human_candidates = read_awaiting_human_candidates(
            db_path,
            book_id,
            config_path=config_path,
            diagnostics_summary=diagnostics_summary,
            cwd=repo_root,
        )
        if awaiting_human_candidates:
            log_fn(
                f"[WARNING] {len(awaiting_human_candidates)} correction candidate(s) are "
                "awaiting human review — inspect review_reason before choosing "
                "--action keep or --action accept. "
                f"Run `{_corrections_inspect_command(config_path, book_id)}` to list candidates."
            )
            for cand in awaiting_human_candidates:
                reason_part = f" — {cand['review_reason']}" if cand["review_reason"] else ""
                log_fn(
                    f"[WARNING]   {cand['candidate_id']} ({cand['section_id']}/{cand['block_id']})"
                    f"{reason_part}\n"
                    f"    keep:   {cand['resolve_keep_command']}\n"
                    f"    accept: {cand['resolve_accept_command']}"
                )

        stage_summary = bridge.stage_summary()
        _log_near_timeout_warning(stage_summary)
        result_payload: dict[str, Any] = {
            "status": "completed",
            "preset": preset_name,
            "book_id": book_id,
            "reader_level": reader_level,
            "exported_epub": str(output_epub),
            "total_llm_calls": len(bridge.metrics),
            "max_in_flight": bridge.max_in_flight,
            "stage_summary": stage_summary,
            "metrics_path": str(metrics_path),
            "config_path": str(config_path),
            "data_root": str(data_root),
            "quality_summary": quality_summary,
        }
        if awaiting_human_candidates:
            result_payload["awaiting_human_candidates"] = awaiting_human_candidates
        if illustrations_summary is not None:
            result_payload["illustrations_summary"] = illustrations_summary
        if html_export_info is not None:
            result_payload["html_output_dir"] = str(html_export_info["output_dir"])
            result_payload["html_index_path"] = str(html_export_info["index_path"])
        if epubcheck_summary is not None:
            result_payload["epubcheck"] = {
                "status": epubcheck_summary.status,
                "report_path": epubcheck_summary.report_path,
                "fatals": epubcheck_summary.fatals,
                "errors": epubcheck_summary.errors,
                "warnings": epubcheck_summary.warnings,
            }

        await confirm_generation()
        print(json.dumps(result_payload, ensure_ascii=False, indent=2))
        return result_payload
    except (RuntimeError, ValueError, OSError) as exc:
        if not illustration_release:
            raise
        result = {"status": "illustrations_incomplete", "book_id": book_id, "reason": str(exc)}
        if illustrations_summary is not None:
            illustrations_summary.pop("_expected_pairs", None)
            result["illustrations_summary"] = illustrations_summary
        if intermediate_epub is not None:
            result["intermediate_epub"] = intermediate_epub
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    finally:
        await bridge.stop(persist_metrics=persist_metrics)
