"""Pydantic HTTP schemas and strict input parsers for optional illustrations (`API-01/02/04`, `DTO-01/02`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any
from urllib.parse import quote, urlencode

from linguary.composition.view_schemas import (
    IllustrationAnchorResponse,
    IllustrationAppearanceResponse,
    IllustrationChapterHeaderResponse,
    IllustrationCostBucketResponse,
    IllustrationCostsResponse,
    IllustrationDefaultsHintResponse,
    IllustrationHistoryItemResponse,
    IllustrationMomentResponse,
    IllustrationPaginationResponse,
    IllustrationRegistryItemResponse,
    IllustrationRegistryProgressResponse,
    IllustrationRegistryResponse,
    IllustrationSelectedChapterResponse,
    IllustrationSettingsResponse,
    IllustrationSourceProgressResponse,
    IllustrationViewResponse,
    IllustrationVisualPartResponse,
    IllustrationVisualPartSourceResponse,
    _format_source_url,
    _visual_parts_response,
    block_anchor,
)
from linguary.domain.illustrations import (
    DEFAULT_ILLUSTRATION_POLICY,
    ILLUSTRATION_DEFAULT_PER_CHAPTER,
    ILLUSTRATION_MAX_PER_CHAPTER,
    ILLUSTRATION_MIN_PER_CHAPTER,
    ILLUSTRATION_STAGE_MODEL_FIELDS,
    ILLUSTRATION_STYLE_MONOCHROME_INK,
    ILLUSTRATION_SUPPORTED_STYLES,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationSettings,
    IllustrationValidationError,
    normalize_model_name,
)

_MAX_RETURN_STR_LENGTH = 200
_VALID_REGISTRY_KINDS = frozenset(member.value for member in IllustrationRegistryKind)


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _invalid(message: str = "некорректные параметры запроса") -> IllustrationValidationError:
    return IllustrationValidationError(IllustrationReasonCode.INVALID_REQUEST, message)


_STRICT_INT_RE = re.compile(r"-?[0-9]{1,18}")


def _strict_int(
    value: Any, *, min_value: int, max_value: int | None = None, from_str: bool = False
) -> int:
    if isinstance(value, bool):
        raise _invalid("логическое значение недопустимо там, где ожидается целое число")
    if isinstance(value, int):
        parsed = value
    elif from_str and isinstance(value, str):
        raw = value.strip()
        if not _STRICT_INT_RE.fullmatch(raw):
            raise _invalid("ожидалось целое число")
        parsed = int(raw)
    else:
        raise _invalid("ожидалось целое число")
    if parsed < min_value or (max_value is not None and parsed > max_value):
        raise _invalid("числовое значение вне допустимого диапазона")
    return parsed


def _optional_clean_str(value: Any, *, max_len: int = _MAX_RETURN_STR_LENGTH) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _invalid("ожидалась строка")
    if _has_control_chars(value):
        raise _invalid("строка содержит управляющие символы")
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) > max_len:
        raise _invalid("строка превышает допустимую длину")
    return stripped


def _parse_form_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if not isinstance(value, str):
        raise _invalid("некорректное логическое значение формы")
    lowered = value.strip().lower()
    if lowered in {"true", "1", "on"}:
        return True
    if lowered in {"false", "0", ""}:
        return False
    raise _invalid("некорректное логическое значение формы")


def _extract_unique_query_params(
    multi_items: Sequence[tuple[str, str]],
    *,
    allowed: frozenset[str],
) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for key, val in multi_items:
        if key not in allowed or key in parsed:
            raise _invalid(f"неизвестный или повторяющийся параметр {key!r}")
        parsed[key] = val
    return parsed


@dataclass(frozen=True, slots=True)
class IllustrationGetQuery:
    offset: int = 0
    limit: int = 10
    section_id: str | None = None
    generation_id: str | None = None
    registry_offset: int = 0
    registry_limit: int = 20
    registry_kind: IllustrationRegistryKind | None = None


@dataclass(frozen=True, slots=True)
class IllustrationRegistryQuery:
    generation_id: str | None = None
    entity_id: str | None = None
    kind: IllustrationRegistryKind | None = None
    offset: int = 0
    limit: int = 50


@dataclass(frozen=True, slots=True)
class IllustrationReturnParams:
    offset: int | None = None
    limit: int | None = None
    section_id: str | None = None
    generation_id: str | None = None

    def redirect_location(self, book_id: str) -> str:
        base = f"/books/{quote(book_id, safe='')}/illustrations"
        params: list[tuple[str, str]] = []
        if self.offset is not None:
            params.append(("offset", str(self.offset)))
        if self.limit is not None:
            params.append(("limit", str(self.limit)))
        if self.section_id is not None:
            params.append(("section_id", self.section_id))
        if self.generation_id is not None:
            params.append(("generation_id", self.generation_id))
        if not params:
            return base
        return f"{base}?{urlencode(params)}"


@dataclass(frozen=True, slots=True)
class ParsedSettingsInput:
    expected_revision: int
    settings: IllustrationSettings
    return_params: IllustrationReturnParams


@dataclass(frozen=True, slots=True)
class ParsedCommandInput:
    expected_revision: int
    expected_generation_id: str | None
    section_id: str | None
    force_new_generation: bool
    return_params: IllustrationReturnParams


_API01_ALLOWED_QUERY = frozenset(
    {
        "offset",
        "limit",
        "section_id",
        "generation_id",
        "registry_offset",
        "registry_limit",
        "registry_kind",
    }
)
_API04_ALLOWED_QUERY = frozenset(
    {
        "generation_id",
        "entity_id",
        "kind",
        "offset",
        "limit",
    }
)
_SETTINGS_JSON_KEYS = frozenset(
    {
        "expected_revision",
        "enabled",
        "max_per_chapter",
        "style",
        "model_reference",
        "model_prompts",
        *ILLUSTRATION_STAGE_MODEL_FIELDS,
    }
)
_RETURN_FORM_KEYS = frozenset(
    {
        "return_offset",
        "return_limit",
        "return_section_id",
        "return_generation_id",
    }
)
_SETTINGS_FORM_KEYS = _SETTINGS_JSON_KEYS | _RETURN_FORM_KEYS
_PREPARE_JSON_KEYS = frozenset(
    {
        "expected_revision",
        "expected_generation_id",
        "section_id",
        "force_new_generation",
    }
)
_PREPARE_FORM_KEYS = _PREPARE_JSON_KEYS | _RETURN_FORM_KEYS
_RETRY_JSON_KEYS = frozenset(
    {
        "expected_revision",
        "expected_generation_id",
        "section_id",
    }
)
_RETRY_FORM_KEYS = _RETRY_JSON_KEYS | _RETURN_FORM_KEYS


def parse_api01_query(multi_items: Sequence[tuple[str, str]]) -> IllustrationGetQuery:
    raw = _extract_unique_query_params(multi_items, allowed=_API01_ALLOWED_QUERY)
    offset = _strict_int(raw["offset"], min_value=0, from_str=True) if "offset" in raw else 0
    limit = (
        _strict_int(raw["limit"], min_value=1, max_value=50, from_str=True)
        if "limit" in raw
        else 10
    )
    registry_offset = (
        _strict_int(raw["registry_offset"], min_value=0, from_str=True)
        if "registry_offset" in raw
        else 0
    )
    registry_limit = (
        _strict_int(raw["registry_limit"], min_value=1, max_value=100, from_str=True)
        if "registry_limit" in raw
        else 20
    )
    section_id = _optional_clean_str(raw.get("section_id"))
    generation_id = _optional_clean_str(raw.get("generation_id"))
    kind_raw = _optional_clean_str(raw.get("registry_kind"))
    registry_kind: IllustrationRegistryKind | None = None
    if kind_raw is not None:
        if kind_raw not in _VALID_REGISTRY_KINDS:
            raise _invalid("неизвестный вид записи справочника")
        registry_kind = IllustrationRegistryKind(kind_raw)
    return IllustrationGetQuery(
        offset=offset,
        limit=limit,
        section_id=section_id,
        generation_id=generation_id,
        registry_offset=registry_offset,
        registry_limit=registry_limit,
        registry_kind=registry_kind,
    )


def parse_api04_query(multi_items: Sequence[tuple[str, str]]) -> IllustrationRegistryQuery:
    raw = _extract_unique_query_params(multi_items, allowed=_API04_ALLOWED_QUERY)
    offset = _strict_int(raw["offset"], min_value=0, from_str=True) if "offset" in raw else 0
    limit = (
        _strict_int(raw["limit"], min_value=1, max_value=100, from_str=True)
        if "limit" in raw
        else 50
    )
    generation_id = _optional_clean_str(raw.get("generation_id"))
    entity_id = _optional_clean_str(raw.get("entity_id"))
    kind_raw = _optional_clean_str(raw.get("kind"))
    kind: IllustrationRegistryKind | None = None
    if kind_raw is not None:
        if kind_raw not in _VALID_REGISTRY_KINDS:
            raise _invalid("неизвестный вид записи справочника")
        kind = IllustrationRegistryKind(kind_raw)
    return IllustrationRegistryQuery(
        generation_id=generation_id,
        entity_id=entity_id,
        kind=kind,
        offset=offset,
        limit=limit,
    )


def parse_return_params_from_form(raw: Mapping[str, Any]) -> IllustrationReturnParams:
    offset_raw = _optional_clean_str(raw.get("return_offset"))
    limit_raw = _optional_clean_str(raw.get("return_limit"))
    return IllustrationReturnParams(
        offset=(
            _strict_int(offset_raw, min_value=0, from_str=True)
            if offset_raw is not None
            else None
        ),
        limit=(
            _strict_int(limit_raw, min_value=1, max_value=50, from_str=True)
            if limit_raw is not None
            else None
        ),
        section_id=_optional_clean_str(raw.get("return_section_id")),
        generation_id=_optional_clean_str(raw.get("return_generation_id")),
    )


def _parse_style(value: Any, *, allow_empty_default: bool = False) -> str:
    if value is None and allow_empty_default:
        return ILLUSTRATION_STYLE_MONOCHROME_INK
    if not isinstance(value, str) or _has_control_chars(value):
        raise _invalid("поле style должно быть допустимой строкой")
    cleaned = value.strip()
    if not cleaned and allow_empty_default:
        return ILLUSTRATION_STYLE_MONOCHROME_INK
    if cleaned not in ILLUSTRATION_SUPPORTED_STYLES:
        raise _invalid("неподдерживаемый стиль иллюстраций")
    return cleaned


def parse_settings_json(raw: Any) -> ParsedSettingsInput:
    if not isinstance(raw, Mapping):
        raise _invalid("ожидался JSON-объект")
    unknown = set(raw.keys()) - _SETTINGS_JSON_KEYS
    if unknown:
        raise _invalid("запрос содержит неизвестные или запрещённые поля")
    if "expected_revision" not in raw or "enabled" not in raw:
        raise _invalid("обязательные поля expected_revision и enabled отсутствуют")
    expected_revision = _strict_int(raw["expected_revision"], min_value=0)
    enabled = raw["enabled"]
    if type(enabled) is not bool:
        raise _invalid("поле enabled должно быть логическим")
    max_per_chapter = (
        _strict_int(
            raw["max_per_chapter"],
            min_value=ILLUSTRATION_MIN_PER_CHAPTER,
            max_value=ILLUSTRATION_MAX_PER_CHAPTER,
        )
        if "max_per_chapter" in raw
        else ILLUSTRATION_DEFAULT_PER_CHAPTER
    )
    style = (
        _parse_style(raw["style"])
        if "style" in raw
        else ILLUSTRATION_STYLE_MONOCHROME_INK
    )
    model_reference = normalize_model_name(raw.get("model_reference"))
    model_prompts = normalize_model_name(raw.get("model_prompts"))
    stage_models = {
        field_name: normalize_model_name(raw.get(field_name))
        for field_name in ILLUSTRATION_STAGE_MODEL_FIELDS
    }
    settings = IllustrationSettings(
        enabled=enabled,
        max_per_chapter=max_per_chapter,
        style=style,
        model_reference=model_reference,
        model_prompts=model_prompts,
        policy=DEFAULT_ILLUSTRATION_POLICY,
        **stage_models,
    )
    return ParsedSettingsInput(
        expected_revision=expected_revision,
        settings=settings,
        return_params=IllustrationReturnParams(),
    )


def parse_settings_form(multi_items: Sequence[tuple[str, Any]]) -> ParsedSettingsInput:
    raw: dict[str, Any] = {}
    for key, value in multi_items:
        if key not in _SETTINGS_FORM_KEYS or key in raw:
            raise _invalid(f"неизвестное или повторяющееся поле формы {key!r}")
        if not isinstance(value, str):
            raise _invalid(f"поле формы {key!r} должно быть строкой")
        raw[key] = value

    # Validate return_* before any DB mutation.
    return_params = parse_return_params_from_form(raw)

    if "expected_revision" not in raw:
        raise _invalid("отсутствует expected_revision")
    expected_revision = _strict_int(raw["expected_revision"], min_value=0, from_str=True)
    enabled = _parse_form_bool(raw.get("enabled"), default=False)
    max_per_chapter = (
        _strict_int(
            raw["max_per_chapter"],
            min_value=ILLUSTRATION_MIN_PER_CHAPTER,
            max_value=ILLUSTRATION_MAX_PER_CHAPTER,
            from_str=True,
        )
        if "max_per_chapter" in raw and raw["max_per_chapter"].strip() != ""
        else ILLUSTRATION_DEFAULT_PER_CHAPTER
    )
    style = _parse_style(raw.get("style"), allow_empty_default=True)
    model_reference = normalize_model_name(raw.get("model_reference"))
    model_prompts = normalize_model_name(raw.get("model_prompts"))
    stage_models = {
        field_name: normalize_model_name(raw.get(field_name))
        for field_name in ILLUSTRATION_STAGE_MODEL_FIELDS
    }
    settings = IllustrationSettings(
        enabled=enabled,
        max_per_chapter=max_per_chapter,
        style=style,
        model_reference=model_reference,
        model_prompts=model_prompts,
        policy=DEFAULT_ILLUSTRATION_POLICY,
        **stage_models,
    )
    return ParsedSettingsInput(
        expected_revision=expected_revision,
        settings=settings,
        return_params=return_params,
    )


def parse_command_json(
    raw: Any, *, allow_force_new: bool, require_generation: bool
) -> ParsedCommandInput:
    if not isinstance(raw, Mapping):
        raise _invalid("ожидался JSON-объект")
    allowed = _PREPARE_JSON_KEYS if allow_force_new else _RETRY_JSON_KEYS
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise _invalid("запрос содержит неизвестные или запрещённые поля")
    if "expected_revision" not in raw:
        raise _invalid("отсутствует обязательное поле expected_revision")
    expected_revision = _strict_int(raw["expected_revision"], min_value=0)
    expected_generation_id = _optional_clean_str(raw.get("expected_generation_id"))
    if require_generation and expected_generation_id is None:
        raise _invalid("отсутствует обязательное поле expected_generation_id")
    section_id = _optional_clean_str(raw.get("section_id"))
    force_new = False
    if allow_force_new and "force_new_generation" in raw:
        raw_force = raw["force_new_generation"]
        if type(raw_force) is not bool:
            raise _invalid("поле force_new_generation должно быть логическим")
        force_new = raw_force
    return ParsedCommandInput(
        expected_revision=expected_revision,
        expected_generation_id=expected_generation_id,
        section_id=section_id,
        force_new_generation=force_new,
        return_params=IllustrationReturnParams(),
    )


def parse_command_form(
    multi_items: Sequence[tuple[str, Any]],
    *,
    allow_force_new: bool,
    require_generation: bool,
) -> ParsedCommandInput:
    allowed = _PREPARE_FORM_KEYS if allow_force_new else _RETRY_FORM_KEYS
    raw: dict[str, Any] = {}
    for key, value in multi_items:
        if key not in allowed or key in raw:
            raise _invalid(f"неизвестное или повторяющееся поле формы {key!r}")
        if not isinstance(value, str):
            raise _invalid(f"поле формы {key!r} должно быть строкой")
        raw[key] = value

    # Syntactically validate return_* before any DB mutation!
    return_params = parse_return_params_from_form(raw)

    if "expected_revision" not in raw:
        raise _invalid("отсутствует expected_revision")
    expected_revision = _strict_int(raw["expected_revision"], min_value=0, from_str=True)
    expected_generation_id = _optional_clean_str(raw.get("expected_generation_id"))
    if require_generation and expected_generation_id is None:
        raise _invalid("отсутствует обязательное поле expected_generation_id")
    section_id = _optional_clean_str(raw.get("section_id"))
    force_new = (
        _parse_form_bool(raw.get("force_new_generation"), default=False)
        if allow_force_new
        else False
    )
    return ParsedCommandInput(
        expected_revision=expected_revision,
        expected_generation_id=expected_generation_id,
        section_id=section_id,
        force_new_generation=force_new,
        return_params=return_params,
    )


__all__ = [
    "IllustrationAnchorResponse",
    "IllustrationAppearanceResponse",
    "IllustrationChapterHeaderResponse",
    "IllustrationCostBucketResponse",
    "IllustrationCostsResponse",
    "IllustrationDefaultsHintResponse",
    "IllustrationGetQuery",
    "IllustrationHistoryItemResponse",
    "IllustrationMomentResponse",
    "IllustrationPaginationResponse",
    "IllustrationRegistryItemResponse",
    "IllustrationRegistryProgressResponse",
    "IllustrationRegistryQuery",
    "IllustrationRegistryResponse",
    "IllustrationReturnParams",
    "IllustrationSelectedChapterResponse",
    "IllustrationSettingsResponse",
    "IllustrationSourceProgressResponse",
    "IllustrationViewResponse",
    "IllustrationVisualPartResponse",
    "IllustrationVisualPartSourceResponse",
    "ParsedCommandInput",
    "ParsedSettingsInput",
    "_format_source_url",
    "_visual_parts_response",
    "block_anchor",
    "parse_api01_query",
    "parse_api04_query",
    "parse_command_form",
    "parse_command_json",
    "parse_return_params_from_form",
    "parse_settings_form",
    "parse_settings_json",
]
