"""Pure-stdlib JSON extraction, repair, schema validation, and routing helpers for the subagent bridge."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_BLOCKS_SECTION_MARKER = "Блоки для обработки:"
_ASPECTS_SECTION_HEADER = "Обязательные аспекты и точные связанные привязки:"
_SHAPE_REQUIREMENTS_MARKER = "Требования к форме блоков этого запроса:"
_BLOCK_MODE_HEADER_RE = re.compile(
    r"^\[b\d+(?:\.\d+)?\] режим (TRANSLATE|GLOSSARY_ONLY|READ_AS_IS)\b",
    re.MULTILINE,
)
_PRO_REQUIRED_DIFFICULTY_KINDS: frozenset[str] = frozenset(
    {"wordplay", "parody", "speech_style", "cultural_reference"}
)
_PRO_PAIR_DIFFICULTY_KINDS: frozenset[str] = frozenset({"idiom", "false_friend"})
_DIALECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:ain['’]t|dunno|yer|yeh|gonna|wanna)\b", re.IGNORECASE),
    re.compile(r"(?<!\w)['’]em\b", re.IGNORECASE),
    re.compile(r"\b\w+in['’](?!\w)", re.IGNORECASE),
)
_MIXED_SEGMENT_RE = re.compile(r"\[b\d+\.\d+\]")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_REPAIR_GUARD_TOKENS: tuple[str, ...] = ("<i>", "</i>", "[^", "«", "»")
_SCHEMA_MAPPING_KEYS: frozenset[str] = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)
_SCHEMA_LITERAL_KEYS: frozenset[str] = frozenset(
    {"const", "enum", "default", "examples", "required"}
)
_SCHEMA_STRIP_META_KEYS: frozenset[str] = frozenset({"title", "description"})
_TRUNCATED_PROMPT_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:prompt|input(?:\s+text)?|source\s+text|message|context|request|schema|payload|"
        r"instructions?|blocks?|json)\b.{0,45}\b(?:truncat(?:ed|ion)|cut\s+off|clipped|"
        r"chopped\s+off|cut\s+short|incomplete|omitted\s+(?:in\s+the\s+middle|due\s+to))\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:truncat(?:ed|ion)|cut\s+off|incomplete)\s+"
        r"(?:prompt|input(?:\s+text)?|message|context|request|schema|payload|json)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:cannot|can't|unable\s+to)\s+(?:complete|process|fulfill|generate|produce|validate|parse)\b"
        r".{0,65}\b(?:truncat(?:ed|ion)|cut\s+off|missing\s+(?:blocks?|input|schema|text|prompt))\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"(?:промпт\w*|запрос\w*|входн(?:ой|ые|ого|ых)\s+(?:текст\w*|данн\w*|сообщени\w*|промпт\w*|контекст\w*)|"
        r"контекст\w*|схем[ауы]|блок(?:и|ов)?)\b.{0,45}"
        r"\b(?:обрезан\w*|усеч[её]н\w*|оборван\w*|неполн\w*|отсутству\w*)",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:обрезан\w*|усеч[её]н\w*|оборван\w*|неполн\w*)\s+"
        r"(?:промпт\w*|запрос\w*|входн\w*|контекст\w*|схем\w*|текст\w*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:не\s+могу|невозможно)\s+(?:выполнить|завершить|обработать|сформировать|вернуть)\b"
        r".{0,65}\b(?:обрезан\w*|усеч[её]н\w*|оборван\w*|неполн\w*|отсутству\w*)",
        re.IGNORECASE | re.DOTALL,
    ),
)
_REFUSAL_JSON_KEYS: frozenset[str] = frozenset({"error", "message", "reason", "detail"})


def _is_truncated_prompt_refusal(raw: Any) -> bool:
    """Detect when a subagent refuses because the runtime truncated the prompt."""
    if not isinstance(raw, str):
        return False
    text = raw.strip()
    if not text:
        return False
    if text.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            if not (isinstance(parsed, dict) and parsed and set(parsed.keys()) <= _REFUSAL_JSON_KEYS):
                return False
    return any(pattern.search(text) is not None for pattern in _TRUNCATED_PROMPT_REFUSAL_PATTERNS)


def format_json_decode_error(
    raw: str,
    exc: json.JSONDecodeError,
    *,
    context_chars: int = 120,
) -> str:
    """Format a `JSONDecodeError` with line/column and a diagnostic snippet around `exc.pos`."""
    doc = exc.doc if isinstance(exc.doc, str) else (raw or "")
    pos = max(0, min(exc.pos, len(doc)))
    start = max(0, pos - context_chars)
    end = min(len(doc), pos + context_chars)
    before = doc[start:pos]
    after = doc[pos:end]
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(doc) else ""
    snippet = f"{prefix}{before}<<< ERROR HERE >>>{after}{suffix}"
    return (
        f"JSON parse error: {exc.msg} (line {exc.lineno}, column {exc.colno}, pos {exc.pos})\n"
        f"Context around error:\n{snippet}"
    )


def extract_json_object(raw: str) -> Any:
    """Parse JSON from raw agent string, handling fenced JSON blocks anywhere in the response."""
    text = (raw or "").strip()
    primary_exc: json.JSONDecodeError | None = None

    if text.startswith(("{", "[")):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            primary_exc = exc

    fenced_exc: json.JSONDecodeError | None = None
    for match in _FENCED_JSON_RE.finditer(text):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            if fenced_exc is None:
                fenced_exc = exc

    if primary_exc is None:
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            primary_exc = exc

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            if fenced_exc is not None:
                raise fenced_exc from exc
            raise exc

    if fenced_exc is not None:
        raise fenced_exc
    raise primary_exc


def _repair_json_object_candidate(candidate: str) -> str | None:
    """Repair unescaped control chars and trailing commas in a single `{...}` candidate."""
    # Pass 1: escape unescaped control characters inside JSON string literals.
    escaped_chars: list[str] = []
    in_string = False
    escaped = False
    for ch in candidate:
        if in_string:
            if escaped:
                escaped_chars.append(ch)
                escaped = False
            elif ch == "\\":
                escaped_chars.append(ch)
                escaped = True
            elif ch == '"':
                escaped_chars.append(ch)
                in_string = False
            elif ch == "\n":
                escaped_chars.append("\\n")
            elif ch == "\r":
                escaped_chars.append("\\r")
            elif ch == "\t":
                escaped_chars.append("\\t")
            elif ord(ch) < 0x20:
                escaped_chars.append(f"\\u{ord(ch):04x}")
            else:
                escaped_chars.append(ch)
        else:
            if ch == '"':
                in_string = True
            escaped_chars.append(ch)
    pass1 = "".join(escaped_chars)

    # Pass 2: remove trailing commas before `}` or `]` outside JSON string literals.
    cleaned_chars: list[str] = []
    in_string = False
    escaped = False
    n = len(pass1)
    for idx, ch in enumerate(pass1):
        if in_string:
            cleaned_chars.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
                cleaned_chars.append(ch)
            elif ch == ",":
                look = idx + 1
                while look < n and pass1[look] in " \t\r\n":
                    look += 1
                if look < n and pass1[look] in "}]":
                    continue
                cleaned_chars.append(ch)
            else:
                cleaned_chars.append(ch)
    fixed = "".join(cleaned_chars)

    try:
        parsed = json.loads(fixed)
        json.dumps(parsed, ensure_ascii=False, allow_nan=False)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    return fixed


def auto_fix_json_syntax(raw: str) -> str | None:
    """Deterministically fix common LLM JSON syntax errors in pure stdlib (<1 ms, 0 LLM calls).

    Handles markdown fences, leading/trailing commentary outside first `{` .. last `}`,
    unescaped control characters inside JSON string literals, and trailing commas `,}` / `,]`
    outside string literals. Returns fixed JSON text only if it parses and contains no NaN/Inf.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    candidates: list[str] = []
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for fence_match in _FENCED_JSON_RE.finditer(text):
        fenced = fence_match.group(1).strip()
        if not fenced:
            continue
        f_start = fenced.find("{")
        f_end = fenced.rfind("}")
        if f_start != -1 and f_end > f_start:
            fenced_candidate = fenced[f_start : f_end + 1]
            if fenced_candidate not in candidates:
                candidates.append(fenced_candidate)

    for candidate in candidates:
        fixed = _repair_json_object_candidate(candidate)
        if fixed is not None:
            return fixed
    return None


def passes_repair_text_guard(before: str, after: str) -> bool:
    """Guard against lightweight JSON syntax repair altering prose or dropping markup tokens."""
    if not isinstance(before, str) or not isinstance(after, str):
        return False
    before_cyr = len(_CYRILLIC_RE.findall(before))
    if before_cyr >= 50:
        after_cyr = len(_CYRILLIC_RE.findall(after))
        if abs(after_cyr - before_cyr) / before_cyr > 0.02:
            return False
    for token in _REPAIR_GUARD_TOKENS:
        if after.count(token) < before.count(token):
            return False
    return True


def _looks_like_truncated_json(
    raw: str,
    exc: json.JSONDecodeError,
    schema_obj: Mapping[str, Any] | None,
) -> bool:
    """Detect truncated JSON or missing required `blocks[]` so repair stays on original worker."""
    doc = exc.doc if isinstance(exc.doc, str) else (raw or "")
    if exc.pos >= len(doc) - 32:
        return True
    if "unterminated string" in exc.msg.lower():
        return True
    stripped = doc.rstrip()
    if not stripped.endswith(("}", "]")):
        return True
    if isinstance(schema_obj, Mapping):
        required = schema_obj.get("required")
        if isinstance(required, Sequence) and "blocks" in required and '"blocks"' not in raw:
            return True
    return False


def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    node: Any = root_schema
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node if isinstance(node, dict) else None


def _json_equals(a: Any, b: Any) -> bool:
    """JSON-semantic equality that strictly distinguishes `bool` from `int`/`float`."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return len(a) == len(b) and all(k in b and _json_equals(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equals(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def validate_json_schema(
    value: Any,
    schema: dict[str, Any] | None,
    root_schema: dict[str, Any] | None = None,
    path: str = "$",
    errors: list[str] | None = None,
    max_errors: int = 12,
    seen_refs: frozenset[str] | None = None,
) -> list[str]:
    """Pure-stdlib recursive validator for OpenAI strict JSON Schema subset."""
    if errors is None:
        errors = []
    if not isinstance(schema, dict) or len(errors) >= max_errors:
        return errors
    if root_schema is None:
        root_schema = schema
    active_refs = frozenset() if seen_refs is None else seen_refs

    if "$ref" in schema:
        ref = schema["$ref"]
        if isinstance(ref, str):
            if ref in active_refs:
                return errors
            resolved = _resolve_ref(ref, root_schema)
            if resolved is not None:
                return validate_json_schema(
                    value,
                    resolved,
                    root_schema,
                    path,
                    errors,
                    max_errors,
                    active_refs | {ref},
                )

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        branch_errors = []
        for branch in schema["anyOf"]:
            sub = validate_json_schema(
                value, branch, root_schema, path, [], max_errors=4, seen_refs=active_refs
            )
            if not sub:
                return errors
            branch_errors.append(sub[0])
        errors.append(f"{path}: failed all anyOf branches ({'; '.join(branch_errors[:3])})")
        return errors

    if "const" in schema and not _json_equals(value, schema["const"]):
        errors.append(f"{path}: expected constant {schema['const']!r}, got {value!r}")
        return errors

    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(_json_equals(value, item) for item in schema["enum"]):
            errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")
            return errors

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_type(value, expected_type):
            errors.append(f"{path}: expected {expected_type}, got {type(value).__name__}")
            return errors
    elif isinstance(expected_type, list):
        if not any(_matches_type(value, t) for t in expected_type):
            errors.append(f"{path}: expected one of {expected_type}, got {type(value).__name__}")
            return errors

    if isinstance(value, dict):
        required = schema.get("required") or []
        for req_key in required:
            if req_key not in value:
                errors.append(f"{path}.{req_key}: missing required field")
                if len(errors) >= max_errors:
                    return errors
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        if schema.get("additionalProperties") is False:
            for k in value:
                if k not in props:
                    errors.append(f"{path}.{k}: unexpected additional property")
                    if len(errors) >= max_errors:
                        return errors
        for k, v in value.items():
            if k in props:
                validate_json_schema(
                    v,
                    props[k],
                    root_schema,
                    f"{path}.{k}",
                    errors,
                    max_errors,
                    seen_refs=frozenset(),
                )
                if len(errors) >= max_errors:
                    return errors

    elif isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value):
                validate_json_schema(
                    item,
                    items_schema,
                    root_schema,
                    f"{path}[{idx}]",
                    errors,
                    max_errors,
                    seen_refs=frozenset(),
                )
                if len(errors) >= max_errors:
                    return errors

    return errors


def format_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append("" if item.get("text") is None else str(item.get("text")))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    return str(content)


def compact_schema_for_prompt(schema: Any) -> Any:
    """Recursively strip schema-node `title`/`description` metadata without removing `properties` keys."""
    if isinstance(schema, list):
        return [compact_schema_for_prompt(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    compacted: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _SCHEMA_STRIP_META_KEYS:
            continue
        if key in _SCHEMA_LITERAL_KEYS:
            compacted[key] = value
        elif key in _SCHEMA_MAPPING_KEYS and isinstance(value, dict):
            compacted[key] = {
                prop_name: compact_schema_for_prompt(prop_schema)
                for prop_name, prop_schema in value.items()
            }
        elif isinstance(value, (dict, list)):
            compacted[key] = compact_schema_for_prompt(value)
        else:
            compacted[key] = value
    return compacted


def _json_type_for_const(value: Any) -> str:
    """Infer JSON Schema type string for a `const` literal, checking `bool` before `int`."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def inline_schema_for_native_finish(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Inline `$defs`/`$ref` for native `agent(..., schema=...)` with cycle detection.

    - Recursively resolves local JSON Pointer `$ref` entries and strips `$defs`/`definitions`.
    - Raises `ValueError` on cyclic or unresolvable `$ref` (so callers can fall back cleanly).
    - Strips `title`/`description` ONLY as schema-node metadata while preserving identically
      named payload keys inside `properties` (and other schema mapping keywords).
    - Converts `const` into `enum: [v]` (checking `isinstance(v, bool)` before `int`).
    """
    if not isinstance(schema, Mapping):
        raise ValueError(f"Expected schema mapping, got {type(schema).__name__}")
    root_schema = dict(schema)

    def _transform(node: Any, active_refs: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [_transform(item, active_refs) for item in node]
        if not isinstance(node, Mapping):
            return node

        if "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str):
                raise ValueError(f"Invalid non-string $ref: {ref!r}")
            if ref in active_refs:
                raise ValueError(f"Cyclic $ref detected: {ref}")
            resolved = _resolve_ref(ref, root_schema)
            if resolved is None:
                raise ValueError(f"Unresolvable $ref: {ref}")
            inlined_target = _transform(resolved, active_refs | {ref})
            if not isinstance(inlined_target, dict):
                return inlined_target
            # Merge any non-stripped sibling keywords (JSON Schema 2020-12).
            merged = dict(inlined_target)
            for key, value in node.items():
                if key == "$ref" or key in _SCHEMA_STRIP_META_KEYS or key in {"$defs", "definitions"}:
                    continue
                if key == "const":
                    merged["enum"] = [value]
                    if "type" not in merged:
                        merged["type"] = _json_type_for_const(value)
                elif key in _SCHEMA_LITERAL_KEYS:
                    merged[key] = value
                elif key in _SCHEMA_MAPPING_KEYS and isinstance(value, Mapping):
                    merged[key] = {
                        prop_name: _transform(prop_schema, active_refs)
                        for prop_name, prop_schema in value.items()
                    }
                elif isinstance(value, (Mapping, list)):
                    merged[key] = _transform(value, active_refs)
                else:
                    merged[key] = value
            return merged

        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _SCHEMA_STRIP_META_KEYS or key in {"$defs", "definitions"}:
                continue
            if key == "const":
                out["enum"] = [value]
                if "type" not in node and "type" not in out:
                    out["type"] = _json_type_for_const(value)
            elif key in _SCHEMA_LITERAL_KEYS:
                out[key] = value
            elif key in _SCHEMA_MAPPING_KEYS and isinstance(value, Mapping):
                out[key] = {
                    prop_name: _transform(prop_schema, active_refs)
                    for prop_name, prop_schema in value.items()
                }
            elif isinstance(value, (Mapping, list)):
                out[key] = _transform(value, active_refs)
            else:
                out[key] = value
        return out

    result = _transform(root_schema, frozenset())
    if not isinstance(result, dict):
        raise ValueError("Inlined schema must be a JSON object")
    return result


def _extract_blocks_slice(user_text: str) -> str | None:
    """Return the `Блоки для обработки:` section slice up to `Обязательные аспекты...`."""
    blocks_idx = user_text.find(_BLOCKS_SECTION_MARKER)
    if blocks_idx == -1:
        return None
    after_blocks = user_text[blocks_idx + len(_BLOCKS_SECTION_MARKER) :]
    aspects_idx = after_blocks.find(_ASPECTS_SECTION_HEADER)
    return after_blocks[:aspects_idx] if aspects_idx != -1 else after_blocks


def _decode_aspects_payload(user_text: str) -> tuple[bool, dict[str, Any] | None]:
    """Locate and decode the JSON object after `Обязательные аспекты и точные связанные привязки:`.

    Returns `(marker_present, decoded_dict_or_none)`. When `marker_present` is True and
    `decoded_dict_or_none` is None, callers must fail closed.
    """
    aspects_idx = user_text.find(_ASPECTS_SECTION_HEADER)
    if aspects_idx == -1:
        return False, None
    json_tail = user_text[aspects_idx + len(_ASPECTS_SECTION_HEADER) :].lstrip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(json_tail)
    except json.JSONDecodeError:
        return True, None
    if not isinstance(obj, dict):
        return True, None
    return True, obj


def is_ipa_only_translation_unit(
    body: Mapping[str, Any],
    schema_obj: Mapping[str, Any] | None,
) -> bool:
    """Return True iff the request is a pure `READ_AS_IS` (IPA-only) translation unit."""
    if not isinstance(schema_obj, Mapping):
        return False
    props = schema_obj.get("properties")
    if not isinstance(props, Mapping) or "pronunciation_candidates" not in props:
        return False

    messages = body.get("messages")
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return False
    if len(messages) > 2:
        return False

    user_texts = [
        format_message_content(msg.get("content"))
        for msg in messages
        if isinstance(msg, Mapping) and str(msg.get("role", "")).lower() == "user"
    ]
    if len(user_texts) != 1:
        return False
    user_text = user_texts[0]

    blocks_slice = _extract_blocks_slice(user_text)
    if blocks_slice is None:
        return False
    modes = _BLOCK_MODE_HEADER_RE.findall(blocks_slice)
    if not modes or any(mode != "READ_AS_IS" for mode in modes):
        return False

    has_aspects, aspects_obj = _decode_aspects_payload(user_text)
    if has_aspects:
        if aspects_obj is None:
            return False  # fail-closed on parse error or non-dict
        difficulties = aspects_obj.get("difficulties")
        if difficulties is None:
            difficulties = []
        if not isinstance(difficulties, list) or len(difficulties) != 0:
            return False

    return True


def unit_requires_pro_tier(body: Mapping[str, Any]) -> bool:
    """Determine whether a `translation_result` unit needs `pro` under `smart_processing_tier`.

    Inspects strictly `user` messages (never `messages[0]` system prompt) and slices
    `Блоки для обработки:` before `Обязательные аспекты...` so instruction rules like
    `_ITALIC_TRANSLATION_RULE` do not cause false positives.
    """
    messages = body.get("messages")
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return True
    if len(messages) > 2:
        return True

    user_texts = [
        format_message_content(msg.get("content"))
        for msg in messages
        if isinstance(msg, Mapping) and str(msg.get("role", "")).lower() == "user"
    ]
    if not user_texts:
        return True
    user_text = "\n\n".join(user_texts)

    # 1. Poems / verse shape requirements in user message
    shape_idx = user_text.find(_SHAPE_REQUIREMENTS_MARKER)
    if shape_idx != -1:
        after_shape = user_text[shape_idx + len(_SHAPE_REQUIREMENTS_MARKER) :]
        next_blocks = after_shape.find(_BLOCKS_SECTION_MARKER)
        shape_slice = after_shape[:next_blocks] if next_blocks != -1 else after_shape
        if "Стихотворный блок" in shape_slice or "Стихотворные строки" in shape_slice:
            return True

    # 2. Complex pedagogical difficulties in aspects JSON payload (fail-closed on parse error)
    has_aspects, aspects_obj = _decode_aspects_payload(user_text)
    if has_aspects:
        if aspects_obj is None:
            return True
        difficulties = aspects_obj.get("difficulties")
        if difficulties is not None:
            if not isinstance(difficulties, list):
                return True
            pair_kind_count = 0
            for item in difficulties:
                if not isinstance(item, Mapping):
                    continue
                kind = str(item.get("kind") or "").strip().lower()
                if kind in _PRO_REQUIRED_DIFFICULTY_KINDS:
                    return True
                if kind in _PRO_PAIR_DIFFICULTY_KINDS:
                    pair_kind_count += 1
                    if pair_kind_count >= 2:
                        return True

    # 3. Independent text heuristics strictly inside `Блоки для обработки:` slice
    blocks_slice = _extract_blocks_slice(user_text)
    if blocks_slice is not None:
        if blocks_slice.lower().count("<i>") >= 2:
            return True
        if _MIXED_SEGMENT_RE.search(blocks_slice) is not None:
            return True
        if any(pattern.search(blocks_slice) is not None for pattern in _DIALECT_PATTERNS):
            return True

    return False


def _extract_response_schema_info(
    body: Mapping[str, Any],
) -> tuple[str, dict[str, Any] | None, bool]:
    rf = body.get("response_format")
    is_json_schema = isinstance(rf, Mapping) and rf.get("type") == "json_schema"
    if not is_json_schema:
        return "plain_text", None, False
    js = rf.get("json_schema")
    schema_name = (js.get("name") if isinstance(js, Mapping) else None) or "completion"
    schema_obj = js.get("schema") if isinstance(js, Mapping) else None
    return str(schema_name), schema_obj if isinstance(schema_obj, dict) else None, True


def build_agent_prompt(
    body: Mapping[str, Any],
    *,
    include_schema_in_prompt: bool = True,
) -> tuple[str, str, dict[str, Any] | None, bool]:
    """Build subagent prompt and detect whether structured JSON Schema output is required."""
    messages = body.get("messages", [])
    schema_name, schema_obj, is_json_schema = _extract_response_schema_info(body)

    if is_json_schema:
        if include_schema_in_prompt:
            format_rule = "- Return ONLY a single valid JSON object (no markdown fences, no commentary) as a string to `finish`."
        else:
            format_rule = "- Return ONLY a single valid JSON object matching the output schema via `finish`."
        parts = [
            f"TASK: Execute the OpenAI-compatible structured completion `{schema_name}`.",
            "CRITICAL RULES:",
            "- Do NOT call any file, search, or codebase tools. All input data is below.",
            format_rule,
            "- Strictly follow every instruction, constraint, exact block ID, enum value, and EVERY required key (including nested objects and list elements) from the JSON schema.",
            "",
        ]
    else:
        parts = [
            "TASK: Execute the OpenAI-compatible plain-text completion.",
            "CRITICAL RULES:",
            "- Do NOT call any file, search, or codebase tools. All input data is below.",
            "- Return ONLY the plain-text assistant response directly as a string to `finish`.",
            "",
        ]

    for idx, msg in enumerate(messages, 1):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role", "user")).upper()
        content = format_message_content(msg.get("content"))
        parts.append(f"=== MESSAGE {idx} ({role}) ===")
        parts.append(content)
        parts.append("")

    if is_json_schema and include_schema_in_prompt and isinstance(schema_obj, dict):
        compact_schema = compact_schema_for_prompt(schema_obj)
        parts.append("=== REQUIRED JSON SCHEMA ===")
        parts.append(json.dumps(compact_schema, ensure_ascii=False, separators=(",", ":")))
        parts.append("")

    if is_json_schema:
        if include_schema_in_prompt:
            parts.append(
                "Now produce ONLY the raw JSON object matching the schema and submit it via `finish`."
            )
        else:
            parts.append(
                "Now produce the structured JSON object matching the output schema and submit it via `finish`."
            )
    else:
        parts.append("Now produce the assistant reply and submit it via `finish`.")

    return "\n".join(parts), schema_name, schema_obj, is_json_schema


def _serialized_schema_bytes(schema: Any) -> int:
    """Return compact UTF-8 byte length of a JSON schema dict, or 0 if absent."""
    if not isinstance(schema, dict):
        return 0
    return len(json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
