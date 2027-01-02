"""Pure-stdlib illustration error classification, image validation, caching, polling, and embedding."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

_REAL_SUBPROCESS_RUN = subprocess.run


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
extract_json_object = _bridge_schema.extract_json_object

_bridge_http = _load_sibling_module("bridge_http")
SubagentTimeoutError = _bridge_http.SubagentTimeoutError
tier_to_model_name = _bridge_http.tier_to_model_name
write_json_atomic = _bridge_http.write_json_atomic

_bridge_state = _load_sibling_module("bridge_state")
_linguary_cli_prefix = _bridge_state._linguary_cli_prefix


VALID_ILLUSTRATION_STYLES: frozenset[str] = frozenset({"monochrome_ink", "ink_watercolor"})
DEFAULT_ILLUSTRATION_STYLE = "monochrome_ink"
ILLUSTRATION_POLL_INTERVAL_SECONDS: float = 5.0
_ILLUSTRATION_STAGE_MODEL_SPEC: tuple[tuple[str, str, str], ...] = (
    ("illustration_extract_tier", "model_extract", "--model-extract"),
    ("illustration_alias_tier", "model_alias", "--model-alias"),
    ("illustration_design_tier", "model_design", "--model-design"),
    ("illustration_candidates_tier", "model_candidates", "--model-candidates"),
    ("illustration_selection_tier", "model_selection", "--model-selection"),
    ("illustration_prompt_tier", "model_prompt", "--model-prompt"),
)
_ILLUSTRATION_REFERENCE_STAGE_FIELDS: frozenset[str] = frozenset(
    {"model_extract", "model_alias", "model_design"}
)
ILLUSTRATION_PLAN_OPTIONS = {
    "illustrations_per_chapter": "max_per_chapter",
    "illustration_style": "style",
    "illustration_reference_tier": "model_reference",
    "illustration_prompts_tier": "model_prompts",
    **{option: field for option, field, _ in _ILLUSTRATION_STAGE_MODEL_SPEC},
}
_ILLUSTRATION_CACHE_META_FILENAME = ".cache_meta.json"
_ILLUSTRATION_IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MAX_ILLUSTRATION_BYTES: int = 25 * 1024 * 1024  # 25 MiB


class ImageReplyError(ValueError):
    """Raised when `image-generator` fails to return a valid image path."""

    def __init__(self, message: str, *, error_kind: str = "invalid_reply_format") -> None:
        super().__init__(message)
        self.error_kind = error_kind


class MissingImageOutputError(FileNotFoundError):
    """Raised when `image-generator` returns an allowed image path that does not exist on disk."""

    error_kind: str = "missing_output_file"


_TRANSIENT_CAPACITY_ERROR_RE = re.compile(
    r"(?:"
    r"\b(?:http\s*)?(?:429|502|503|504)\b"
    r"|\b(?:service\s+unavailable|temporarily\s+unavailable|unavailable)\b"
    r"|\b(?:resource_exhausted|deadline_exceeded|overloaded|capacity)\b"
    r"|\b(?:high\s+demand|rate\s+limit(?:ed|s)?|too\s+many\s+requests|try\s+again\s+later|server\s+busy)\b"
    r"|\b(?:timed?\s*out|timeout)\b"
    r"|высокая\s+нагрузка|временно\s+недоступ|попробуйте\s+позже|превышен\s+лимит"
    r")",
    re.IGNORECASE,
)


_QUOTA_RESET_RE = re.compile(
    r"\bquota\s+(?:(?:will\s+)?(?:be\s+)?resets?|reset\s+is)\s+(?:after|in)\s+"
    r"(?P<duration>(?P<hours>\d{1,4})\s*(?:hours?|hrs?|h)"
    r"(?:\s*,?\s*(?:and\s+)?\d+\s*(?:minutes?|mins?|m))?"
    r"(?:\s*,?\s*(?:and\s+)?\d+\s*(?:seconds?|secs?|s))?)\b",
    re.IGNORECASE,
)


def _long_quota_reset(response: Any) -> str | None:
    if isinstance(response, str) and response.lstrip().startswith(("{", "[")):
        with contextlib.suppress(json.JSONDecodeError):
            response = json.loads(response)
    if isinstance(response, Mapping):
        parts = response.values()
    elif isinstance(response, (list, tuple)):
        parts = response
    else:
        for match in _QUOTA_RESET_RE.finditer(str(response)):
            if int(match["hours"]) >= 2:
                return " ".join(match["duration"].split())
        return None
    for part in parts:
        if reset := _long_quota_reset(part):
            return reset
    return None


def _quota_reply_error(reset: str) -> ImageReplyError:
    return ImageReplyError(f"Image-generator quota resets after {reset}", error_kind="quota_exhausted")


def _classify_illustration_error(exc_or_text: Any) -> str:
    """Classify a generator failure for diagnostics and retry eligibility."""
    if isinstance(exc_or_text, (ImageReplyError, MissingImageOutputError)):
        return exc_or_text.error_kind
    if _long_quota_reset(exc_or_text):
        return "quota_exhausted"
    if isinstance(
        exc_or_text,
        (TimeoutError, asyncio.TimeoutError, SubagentTimeoutError, ConnectionError),
    ):
        return "transient_capacity_error"
    text = str(exc_or_text or "")
    if _TRANSIENT_CAPACITY_ERROR_RE.search(text):
        return "transient_capacity_error"
    if isinstance(exc_or_text, BaseException):
        return "generation_error"
    return "invalid_reply_format"


def parse_illustration_style(value: Any, default: str = DEFAULT_ILLUSTRATION_STYLE) -> str:
    """Validate and normalize `illustration_style` (`monochrome_ink` or `ink_watercolor`)."""
    raw = default if value is None else value
    if not isinstance(raw, str):
        raise ValueError(
            f"Unsupported illustration_style={value!r}; expected one of {sorted(VALID_ILLUSTRATION_STYLES)}"
        )
    norm = raw.strip().lower()
    if norm not in VALID_ILLUSTRATION_STYLES:
        raise ValueError(
            f"Unsupported illustration_style={value!r}; expected one of {sorted(VALID_ILLUSTRATION_STYLES)}"
        )
    return norm


_IMAGE_MARKDOWN_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]*\]\(([^)]+)\)")
_IMAGE_BACKTICK_RE = re.compile(r"`([^`]+)`")
_IMAGE_QUOTED_PATH_RE = re.compile(
    r"""["']((?:file://)?/[^"'\r\n]+?\.(?:png|jpe?g|webp))["']""",
    re.IGNORECASE,
)
_IMAGE_FILE_URI_RE = re.compile(r"file://[^\s\"'<>`)\]]+", re.IGNORECASE)
_IMAGE_ABS_PATH_RE = re.compile(
    r"(?:^|(?<=[\s:=(\[{]))(/[^\s\"'`<>()\[\]{}]+?\.(?:png|jpe?g|webp))",
    re.IGNORECASE,
)
_IMAGE_EXT_END_RE = re.compile(
    r"\.(?:png|jpe?g|webp)(?=$|[\s.,;:!?)}\]'\"`>])",
    re.IGNORECASE,
)
_ABS_PATH_START_RE = re.compile(r"(?:^|(?<=[\s:=(\[{]))/")
_UNQUOTED_PATH_FORBIDDEN_CHARS = frozenset("\"'`<>")
_MOMENT_FILENAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _load_embed_illustrations_module() -> Any:
    """Dynamically load sibling pure-stdlib `embed_illustrations.py`."""
    return _load_sibling_module(
        "embed_illustrations.py", "linguary_subagent_embed_illustrations", "Illustration embedder"
    )


def _safe_moment_filename_stem(moment_id: str) -> str:
    cleaned = _MOMENT_FILENAME_UNSAFE_RE.sub("_", str(moment_id or "").strip()).strip("._-")
    return cleaned or "moment"


def _moment_filename_stem(section_id: str, moment_id: str) -> str:
    """Build a collision-safe filename stem with a short sha256 suffix of `(section_id, moment_id)`."""
    base = _safe_moment_filename_stem(moment_id)[:80].rstrip("._-") or "moment"
    digest = hashlib.sha256(f"{section_id}\x00{moment_id}".encode("utf-8")).hexdigest()[:8]
    return f"{base}_{digest}"


def _default_allowed_image_roots(work_dir: Path | None = None) -> tuple[Path, ...]:
    """Return trusted root directories from which `image-generator` outputs may be read."""
    candidates: list[Path] = []
    if work_dir is not None:
        candidates.append(Path(work_dir).expanduser().resolve())
    candidates.append(Path(tempfile.gettempdir()).resolve())
    home = Path.home()
    candidates.append((home / ".gemini" / "antigravity-cli" / "brain").resolve())
    candidates.append((home / ".gemini" / "antigravity" / "brain").resolve())
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in candidates:
        if root not in seen:
            seen.add(root)
            unique.append(root)
    return tuple(unique)


def _resolve_allowed_image_roots(
    *,
    work_dir: Path | None = None,
    allowed_image_roots: Sequence[str | Path] | None = None,
) -> tuple[Path, ...]:
    if allowed_image_roots is not None:
        roots = tuple(Path(root).expanduser().resolve() for root in allowed_image_roots)
        if not roots:
            raise ValueError("allowed_image_roots must not be empty")
        return roots
    return _default_allowed_image_roots(work_dir=work_dir)


def _copy_file_atomic(
    src: Path,
    dst: Path,
    *,
    max_bytes: int = MAX_ILLUSTRATION_BYTES,
) -> None:
    """Atomically copy `src` to `dst` using a temp file in `dst.parent` and `os.replace`."""
    if src.resolve() == dst.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent),
        prefix=f".{dst.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        total_written = 0
        with src.open("rb") as src_fh, os.fdopen(fd, "wb") as dst_fh:
            while True:
                chunk = src_fh.read(65536)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise ValueError(
                        f"Image file exceeds maximum allowed size (>{max_bytes} bytes): {src}"
                    )
                dst_fh.write(chunk)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _normalize_candidate_path_str(raw_candidate: str) -> str:
    text = raw_candidate.strip().strip("`\"'<>")
    if text.lower().startswith("file://"):
        parsed = urlsplit(text)
        text = unquote(parsed.path)
    return text.strip()


def _collect_image_path_candidates(raw: Any) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        norm = _normalize_candidate_path_str(val)
        if norm and norm not in seen:
            seen.add(norm)
            candidates.append(norm)

    def _from_obj(obj: Any) -> None:
        if isinstance(obj, Mapping):
            for key in ("path", "image_path", "file_path", "output_path", "file"):
                val = obj.get(key)
                if isinstance(val, str):
                    _add(val)
            for list_key in ("paths", "images", "files"):
                vals = obj.get(list_key)
                if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                    for item in vals:
                        _from_obj(item)
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            for item in obj:
                _from_obj(item)
        elif isinstance(obj, str):
            _add(obj)

    if isinstance(raw, (Mapping, list, tuple)):
        _from_obj(raw)
        return candidates

    if not isinstance(raw, str):
        return candidates

    stripped = raw.strip()
    if not stripped:
        return candidates

    if stripped.startswith(("{", "[")):
        with contextlib.suppress(json.JSONDecodeError):
            _from_obj(json.loads(stripped))

    # High-priority explicit formats: markdown, backticks, quoted strings, file:// URIs.
    for match in _IMAGE_MARKDOWN_RE.finditer(stripped):
        _add(match.group(1) or match.group(2) or "")
    for match in _IMAGE_BACKTICK_RE.finditer(stripped):
        _add(match.group(1))
    for match in _IMAGE_QUOTED_PATH_RE.finditer(stripped):
        _add(match.group(1))
    for match in _IMAGE_FILE_URI_RE.finditer(stripped):
        _add(match.group(0))

    # Standalone line-by-line paths (preserves paths with spaces on their own line).
    for raw_line in stripped.splitlines():
        line = raw_line.strip().strip("`\"'<>")
        if not line:
            continue
        lower_line = line.lower()
        if (
            line.startswith(("/", "~")) or lower_line.startswith("file://")
        ) and lower_line.endswith((".png", ".jpg", ".jpeg", ".webp")):
            _add(line)

    # Unquoted absolute paths without spaces.
    for match in _IMAGE_ABS_PATH_RE.finditer(stripped):
        _add(match.group(1))

    # Fallback: unquoted absolute paths containing spaces on a single line.
    for line in stripped.splitlines():
        for ext_match in _IMAGE_EXT_END_RE.finditer(line):
            end_pos = ext_match.end()
            starts = [m.start() for m in _ABS_PATH_START_RE.finditer(line, 0, end_pos)]
            for start_pos in reversed(starts):
                snippet = line[start_pos:end_pos].strip()
                if snippet and not (set(snippet) & _UNQUOTED_PATH_FORBIDDEN_CHARS):
                    _add(snippet)

    _add(stripped)
    return candidates


def _extract_and_validate_image_path(
    raw: Any,
    *,
    work_dir: Path | None = None,
    allowed_image_roots: Sequence[str | Path] | None = None,
    max_bytes: int = MAX_ILLUSTRATION_BYTES,
) -> tuple[Path, str, str]:
    """Extract an image file path from `image-generator` reply and verify containment, size, and magic bytes."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")

    candidates = _collect_image_path_candidates(raw)
    if not candidates:
        if reset := _long_quota_reset(raw):
            raise _quota_reply_error(reset)
        raise ImageReplyError(
            f"No image path found in image-generator reply: {raw!r}",
            error_kind=_classify_illustration_error(raw),
        )

    roots = _resolve_allowed_image_roots(
        work_dir=work_dir,
        allowed_image_roots=allowed_image_roots,
    )
    embed_mod = _load_embed_illustrations_module()

    security_error: str | None = None
    first_missing_path: Path | None = None

    for cand_str in candidates:
        if cand_str.startswith("~"):
            if security_error is None:
                security_error = (
                    f"Refusing tilde/home image path outside allowed roots: {cand_str!r}"
                )
            continue

        cand_path = Path(cand_str)
        if not cand_path.is_absolute():
            continue

        if cand_path.is_symlink():
            if security_error is None:
                security_error = f"Refusing symlink image path from image-generator: {cand_path}"
            continue

        if not cand_path.exists():
            try:
                resolved_missing = cand_path.resolve(strict=False)
            except OSError as exc:
                security_error = security_error or f"Failed to resolve image path {cand_path}: {exc}"
                continue
            if not any(resolved_missing.is_relative_to(root) for root in roots):
                security_error = security_error or f"Refusing image path outside allowed roots: {resolved_missing}"
                continue
            if first_missing_path is None and resolved_missing.suffix.lower() in _ILLUSTRATION_IMAGE_SUFFIXES:
                first_missing_path = resolved_missing
            continue

        try:
            resolved_path = cand_path.resolve(strict=True)
        except OSError as exc:
            if security_error is None:
                security_error = f"Failed to resolve image path {cand_path}: {exc}"
            continue

        if not any(resolved_path.is_relative_to(root) for root in roots):
            if security_error is None:
                security_error = (
                    f"Refusing image path outside allowed roots: {resolved_path}"
                )
            continue

        st = resolved_path.stat()
        if not stat.S_ISREG(st.st_mode) or not resolved_path.is_file():
            if security_error is None:
                security_error = f"Image path is not a regular file: {resolved_path}"
            continue

        if st.st_size <= 0:
            raise ValueError(f"Invalid image signature (empty file): {resolved_path}")
        if st.st_size > max_bytes:
            raise ValueError(
                f"Image file exceeds maximum allowed size ({st.st_size} > {max_bytes} bytes): "
                f"{resolved_path}"
            )

        with resolved_path.open("rb") as fh:
            head = fh.read(64)

        try:
            ext, media_type = embed_mod.detect_image_format(head)
        except ValueError as exc:
            raise ValueError(f"Invalid image signature for {resolved_path}: {exc}") from exc

        return resolved_path, ext, media_type

    if security_error is not None:
        raise ValueError(security_error)
    if reset := _long_quota_reset(raw):
        raise _quota_reply_error(reset)
    if first_missing_path is not None:
        if _classify_illustration_error(raw) == "transient_capacity_error":
            raise ImageReplyError(
                f"Transient capacity error in image-generator reply "
                f"(missing {first_missing_path}): {str(raw)[:200]!r}",
                error_kind="transient_capacity_error",
            )
        raise MissingImageOutputError(f"Generated image file not found: {first_missing_path}")
    raise ImageReplyError(
        f"No valid image path found in image-generator reply: {str(raw)[:200]!r}",
        error_kind=_classify_illustration_error(raw),
    )


def _find_existing_moment_image(
    illustrations_dir: Path,
    safe_stem: str,
    *,
    max_bytes: int = MAX_ILLUSTRATION_BYTES,
) -> tuple[Path, str, str] | None:
    """Return `(path, ext, media_type)` if a valid cached illustration already exists on disk."""
    embed_mod = _load_embed_illustrations_module()
    resolved_dir = illustrations_dir.resolve()
    for ext_candidate in (".png", ".jpg", ".jpeg", ".webp"):
        cand = illustrations_dir / f"{safe_stem}{ext_candidate}"
        if cand.is_symlink() or not cand.exists():
            continue
        try:
            resolved_cand = cand.resolve(strict=True)
            if not resolved_cand.is_relative_to(resolved_dir):
                continue
            st = resolved_cand.stat()
            if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > max_bytes:
                continue
            with resolved_cand.open("rb") as fh:
                head = fh.read(64)
            detected_ext, media_type = embed_mod.detect_image_format(head)
            return resolved_cand, detected_ext, media_type
        except (OSError, ValueError):
            continue
    return None


def _parse_cli_json_stdout(stdout: str, label: str) -> dict[str, Any]:
    text = (stdout or "").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = extract_json_object(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{label} did not return valid JSON stdout: {text[:300]!r}"
            ) from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"{label} returned JSON {type(parsed).__name__} instead of object: {text[:300]!r}"
        )
    return parsed


def _check_current_generation(view: Mapping[str, Any], generation_id: str) -> None:
    if view.get("is_current") is not True or generation_id != view.get("active_generation_id") or generation_id != view.get("viewed_generation_id"):
        raise RuntimeError(f"Illustration generation {generation_id!r} is no longer current (active={view.get('active_generation_id')!r})")


async def _fetch_illustrations_status(
    exec_cmd: Callable[..., Awaitable[tuple[int, str, str]]],
    base_cmd: Sequence[str],
    book_id: str,
    generation_id: str | None = None,
    *,
    first_page_only: bool = False,
) -> dict[str, Any]:
    """Fetch complete book illustration status using paginated `--limit 50 --offset ...` CLI calls."""
    offset = 0
    seen_offsets: set[int] = set()
    aggregated_headers: list[dict[str, Any]] = []
    seen_section_ids: set[str] = set()
    first_page: dict[str, Any] | None = None

    while offset not in seen_offsets:
        seen_offsets.add(offset)
        _, out, _ = await exec_cmd(
            [
                *base_cmd,
                "illustrations",
                "status",
                book_id,
                "--limit",
                "50",
                "--offset",
                str(offset),
                *(["--generation-id", generation_id] if generation_id else []),
                "--json",
            ],
            f"illustrations-status-{offset}",
        )
        page = _parse_cli_json_stdout(out, f"illustrations-status-{offset}")
        if generation_id:
            _check_current_generation(page, generation_id)
        if first_page_only:
            if generation_id and page.get("state") not in {"ready", "skipped"}:
                raise RuntimeError(f"Illustration generation {generation_id!r} is {page.get('state')}, expected ready or skipped")
            return page
        if first_page is None:
            first_page = dict(page)
        for header in page.get("chapter_headers") or ():
            if not isinstance(header, Mapping):
                continue
            sid = str(header.get("section_id") or "")
            if sid and sid not in seen_section_ids:
                seen_section_ids.add(sid)
                aggregated_headers.append(dict(header))
        pagination = page.get("pagination") if isinstance(page.get("pagination"), Mapping) else {}
        next_offset = pagination.get("next_offset")
        if generation_id and (
            pagination.get("offset") != offset or type(pagination.get("total")) is not int
            or pagination["total"] != first_page["pagination"]["total"]
            or (next_offset is not None and (type(next_offset) is not int or next_offset <= offset))
        ):
            raise RuntimeError(f"Inconsistent illustration status page at offset {offset} for generation {generation_id}")
        if next_offset is None:
            break
        offset = int(next_offset)

    result = first_page if first_page is not None else {}
    if generation_id and len(aggregated_headers) != result["pagination"]["total"]:
        raise RuntimeError(f"Incomplete illustration status pages for generation {generation_id}")
    result["chapter_headers"] = aggregated_headers
    return result


def _extract_generation_id_from_stdout(stdout: str) -> str | None:
    """Best-effort extract `active_generation_id` from CLI JSON stdout."""
    raw = (stdout or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, Mapping):
        val = parsed.get("active_generation_id") or parsed.get("viewed_generation_id")
        if val:
            return str(val)
    return None


def _read_accepted_chapter_moments_from_db(
    db_path: Path,
    book_id: str,
    generation_id: str | None,
) -> list[dict[str, Any]]:
    """Read accepted chapter illustration moments from SQLite (read-only) for pipelining."""
    if not db_path.is_file():
        return []
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
        eff_gen_id = generation_id
        if not eff_gen_id:
            try:
                head_row = con.execute(
                    "SELECT active_generation_id FROM illustration_heads WHERE book_id = ?",
                    (book_id,),
                ).fetchone()
                if head_row is not None and head_row[0]:
                    eff_gen_id = str(head_row[0])
            except sqlite3.OperationalError:
                eff_gen_id = None
        if not eff_gen_id:
            return []

        try:
            scope_rows = con.execute(
                "SELECT section_id, payload_json "
                "FROM illustration_scopes "
                "WHERE generation_id = ? AND stage = 'chapter' AND state = 'accepted' "
                "ORDER BY COALESCE(section_order, 0), section_id",
                (eff_gen_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            scope_rows = con.execute(
                "SELECT section_id, payload_json "
                "FROM illustration_scopes "
                "WHERE generation_id = ? AND stage = 'chapter' AND state = 'accepted' "
                "ORDER BY section_id",
                (eff_gen_id,),
            ).fetchall()

        extracted: list[dict[str, Any]] = []
        for row_section_id, raw_payload in scope_rows:
            if raw_payload is None:
                continue
            if isinstance(raw_payload, str):
                if not raw_payload.strip():
                    continue
                try:
                    payload = json.loads(raw_payload)
                except json.JSONDecodeError:
                    continue
            elif isinstance(raw_payload, Mapping):
                payload = raw_payload
            else:
                continue
            if not isinstance(payload, Mapping):
                continue
            section_id = str(row_section_id or payload.get("section_id") or "").strip()
            if not section_id:
                continue
            raw_moments = payload.get("moments")
            if not isinstance(raw_moments, list):
                continue
            for raw_m in raw_moments:
                if not isinstance(raw_m, Mapping):
                    continue
                moment_id = str(raw_m.get("id") or raw_m.get("moment_id") or "").strip()
                if not moment_id:
                    continue
                extracted.append(
                    {
                        "moment_id": moment_id,
                        "section_id": section_id,
                        "title_ru": str(raw_m.get("title_ru") or ""),
                        "event_ru": str(raw_m.get("event_ru") or ""),
                        "caption_en": str(raw_m.get("caption_en") or ""),
                        "prompt_en": str(raw_m.get("prompt_en") or ""),
                        "insert_after_block_id": str(raw_m.get("insert_after_block_id") or ""),
                    }
                )
        return extracted
    except (sqlite3.Error, OSError):
        return []
    finally:
        if con is not None:
            con.close()


def _read_illustration_cache_identity(
    illustrations_dir: Path,
    *,
    require_style: bool = False,
) -> tuple[str | None, str] | None:
    """Return `(generation_id, style)` for cached images in `illustrations_dir`, if recorded."""
    for name in (_ILLUSTRATION_CACHE_META_FILENAME, "illustrations_manifest.json"):
        meta_path = illustrations_dir / name
        if not meta_path.is_file():
            continue
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, Mapping):
            gen_val = data.get("generation_id")
            style_val = data.get("style")
            if require_style and (not isinstance(style_val, str) or style_val not in VALID_ILLUSTRATION_STYLES):
                continue
            return (
                str(gen_val) if gen_val else None,
                str(style_val).strip().lower() if style_val else DEFAULT_ILLUSTRATION_STYLE,
            )
    return None


def _invalidate_illustration_cache(illustrations_dir: Path) -> int:
    """Delete stale cached illustration images and manifest files in `illustrations_dir`."""
    removed = 0
    for child in illustrations_dir.iterdir():
        if child.is_file() and (
            child.suffix.lower() in _ILLUSTRATION_IMAGE_SUFFIXES
            or child.name == "illustrations_manifest.json"
        ):
            child.unlink(missing_ok=True)
            removed += 1
    return removed


def _prepare_illustration_cache(
    illustrations_dir: Path,
    *,
    generation_id: str | None,
    style: str,
    settings_changed: bool,
    log_fn: Callable[[str], None],
    require_identity: bool = False,
) -> bool:
    """Validate local image cache against `(generation_id, style)` and wipe stale files on mismatch."""
    prev_identity = _read_illustration_cache_identity(illustrations_dir, require_style=require_identity)
    if prev_identity is not None:
        prev_gen_id, prev_style = prev_identity
        cache_valid = prev_style == style and (
            (generation_id is not None and prev_gen_id == generation_id)
            or (generation_id is None and prev_gen_id is None and not settings_changed)
        )
    else:
        cache_valid = not (require_identity or settings_changed) and style == DEFAULT_ILLUSTRATION_STYLE

    if not cache_valid:
        removed = _invalidate_illustration_cache(illustrations_dir)
        if removed:
            log_fn(
                f"[illustrations] Invalidated {removed} stale cached file(s) "
                f"(prev={prev_identity}, target=({generation_id!r}, {style!r}))."
            )

    write_json_atomic(
        illustrations_dir / _ILLUSTRATION_CACHE_META_FILENAME,
        {"generation_id": generation_id, "style": style},
    )
    return cache_valid


def _build_illustration_image_prompt(
    prompt_en: str,
    illustration_style: str,
    *,
    prompt_hint: str | None = None,
) -> str:
    """Build the `image-generator` subagent prompt matching the configured illustration style."""
    composition_rules = (
        "4:3 landscape composition, edge-to-edge or soft vignette with no black border, "
        "rectangular frame, or thick margins; no captions, no speech bubbles, no watermarks, "
        "and no extraneous background text (except a short quoted in-scene diegetic inscription "
        "explicitly requested in the scene brief)"
    )
    if illustration_style == "ink_watercolor":
        lead = (
            "Generate a color book illustration (classic literary ink linework with soft "
            f"watercolor washes, cohesive storybook palette, {composition_rules})."
        )
    else:
        lead = (
            "Generate a book illustration (classic editorial monochrome ink / detailed literary "
            f"engraving style, {composition_rules})."
        )
    cleaned_hint = str(prompt_hint).strip() if prompt_hint is not None else ""
    hint_section = f"\nAdditional regeneration guidance:\n{cleaned_hint}\n" if cleaned_hint else ""
    return (
        f"{lead}\n"
        "Scene brief:\n"
        f"{prompt_en}\n"
        f"{hint_section}\n"
        "Save the generated image as PNG or JPEG and return ONLY the absolute path to the "
        "saved image file."
    )


def compute_image_generation_summary(
    calls: Sequence[Mapping[str, Any]],
    *,
    cached_reused: int = 0,
) -> dict[str, Any]:
    """Aggregate count, status, retries, cache hits, and avg/p95/max latency for image generation calls."""
    durations: list[float] = []
    total_calls = 0
    ok_count = 0
    failed_count = 0
    retry_calls = 0
    for row in calls:
        if not isinstance(row, Mapping):
            continue
        total_calls += 1
        if row.get("status") == "ok":
            ok_count += 1
        else:
            failed_count += 1
        raw_wave = row.get("wave", 0)
        if isinstance(raw_wave, int) and not isinstance(raw_wave, bool) and raw_wave > 0:
            retry_calls += 1
        raw_elapsed = row.get("elapsed_seconds")
        if isinstance(raw_elapsed, (int, float)) and not isinstance(raw_elapsed, bool):
            val = float(raw_elapsed)
            if math.isfinite(val) and val >= 0.0:
                durations.append(val)

    if durations:
        durations.sort()
        total_elapsed = round(sum(durations), 2)
        avg_elapsed = round(sum(durations) / len(durations), 2)
        p95_idx = min(len(durations) - 1, max(0, math.ceil(0.95 * len(durations)) - 1))
        p95_elapsed = round(durations[p95_idx], 2)
        max_elapsed = round(durations[-1], 2)
    else:
        total_elapsed = 0.0
        avg_elapsed = 0.0
        p95_elapsed = 0.0
        max_elapsed = 0.0

    return {
        "calls": total_calls,
        "ok": ok_count,
        "failed": failed_count,
        "retry_calls": retry_calls,
        "cached_reused": int(cached_reused),
        "total_elapsed_seconds": total_elapsed,
        "avg_elapsed_seconds": avg_elapsed,
        "p95_elapsed_seconds": p95_elapsed,
        "max_elapsed_seconds": max_elapsed,
    }


def _parse_regenerate_moments_args(raw_moments: Any, raw_hints: Any) -> tuple[tuple[str, ...], dict[str, str]]:
    """Validate one-off `regenerate_moments` and `moment_prompt_hints` arguments."""
    if raw_moments is None and raw_hints is None:
        return (), {}
    if not isinstance(raw_moments, (list, tuple)):
        raise ValueError(f"regenerate_moments must be a list of unique moment_id strings, got {type(raw_moments).__name__}")
    moments: list[str] = []
    seen: set[str] = set()
    for item in raw_moments:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"regenerate_moments entries must be non-empty strings, got {item!r}")
        mid = item.strip()
        if mid in seen:
            raise ValueError(f"Duplicate moment_id in regenerate_moments: {mid!r}")
        seen.add(mid)
        moments.append(mid)
    if not moments:
        raise ValueError("regenerate_moments must be a non-empty list of unique moment_id strings")
    hints: dict[str, str] = {}
    if raw_hints is not None:
        if not isinstance(raw_hints, Mapping):
            raise ValueError(f"moment_prompt_hints must be a mapping, got {type(raw_hints).__name__}")
        for raw_key, raw_val in raw_hints.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ValueError(f"moment_prompt_hints keys must be non-empty strings, got {raw_key!r}")
            if not isinstance(raw_val, str) or not raw_val.strip():
                raise ValueError(f"moment_prompt_hints[{raw_key!r}] must be a non-empty string, got {raw_val!r}")
            key = raw_key.strip()
            if key in hints:
                raise ValueError(f"Duplicate moment_id in moment_prompt_hints: {key!r}")
            hints[key] = raw_val.strip()
        if extra := sorted(set(hints) - seen):
            raise ValueError(f"moment_prompt_hints keys must be in regenerate_moments; unexpected: {extra}")
    return tuple(moments), hints


def _cleanup_stale_moment_images(
    illustrations_dir: Path, *, dest_path: Path, unique_stem: str, legacy_stem: str | None = None
) -> None:
    """Remove stale alternative extensions for `<safe_stem>_<hash>` and `legacy_stem` after write."""
    stems = (unique_stem, legacy_stem) if (legacy_stem and legacy_stem != unique_stem) else (unique_stem,)
    for stem in stems:
        for suffix in _ILLUSTRATION_IMAGE_SUFFIXES:
            cand = illustrations_dir / f"{stem}{suffix}"
            if cand != dest_path and not cand.is_symlink():
                cand.unlink(missing_ok=True)


async def _fetch_planned_moments(
    exec_cmd: Callable[..., Awaitable[tuple[int, str, str]]],
    base_cmd: Sequence[str], book_id: str, headers: Sequence[Mapping[str, Any]],
    generation_id: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch planned moments from `illustrations show` for all ready chapters."""
    planned: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for header in headers:
        section_id = str(header.get("section_id") or "")
        state = str(header.get("state") or "").strip().lower()
        count = header.get("moment_count")
        chapter = f"{header.get('title') or section_id} ({section_id})"
        if generation_id and state != "skipped" and (
            state != "ready" or type(count) is not int or count < 0
        ):
            raise RuntimeError(f"Illustration chapter {chapter} is incomplete (state={state}, moment_count={count})")
        if state != "ready" or int(count or 0) <= 0 or not section_id:
            continue
        selection = ["--generation-id", generation_id] if generation_id else []
        _, show_out, _ = await exec_cmd(
            [*base_cmd, "illustrations", "show", book_id, section_id, *selection, "--json"],
            f"illustrations-show-{section_id}",
        )
        view = _parse_cli_json_stdout(show_out, f"illustrations-show-{section_id}")
        if generation_id:
            _check_current_generation(view, generation_id)
        selected = view.get("selected_chapter")
        moments_list = selected.get("moments") if isinstance(selected, Mapping) and isinstance(selected.get("moments"), list) else []
        before = len(planned)
        for raw_m in moments_list:
            if not isinstance(raw_m, Mapping):
                continue
            mid = str(raw_m.get("id") or raw_m.get("moment_id") or "").strip()
            if not mid or (section_id, mid) in seen:
                continue
            seen.add((section_id, mid))
            planned.append({
                "moment_id": mid, "section_id": section_id,
                "chapter_title": str(header.get("title") or section_id),
                "title_ru": str(raw_m.get("title_ru") or ""), "event_ru": str(raw_m.get("event_ru") or ""),
                "caption_en": str(raw_m.get("caption_en") or ""), "prompt_en": str(raw_m.get("prompt_en") or ""),
                "insert_after_block_id": str(raw_m.get("insert_after_block_id") or ""),
            })
        if generation_id and (len(planned) - before != count or selected.get("section_id") != section_id):
            raise RuntimeError(f"Illustration chapter {chapter} did not return its {count} planned moments")
    return planned


def _check_requested_illustration_settings(settings: Mapping[str, Any], requested: Mapping[str, Any]) -> None:
    for option, value in requested.items():
        field = ILLUSTRATION_PLAN_OPTIONS[option]
        fallback_model = "model_reference" if field in _ILLUSTRATION_REFERENCE_STAGE_FIELDS else "model_prompts"
        actual = settings.get(field)
        if option.endswith("_tier"):
            actual = actual or settings.get(fallback_model)
            value = tier_to_model_name(value)
        if actual != value:
            raise ValueError(f"Illustration settings changed: {option} conflicts with the active generation ({actual!r}); use its accepted setting")


def _illustration_pair(item: Mapping[str, Any]) -> tuple[str, str]:
    return str(item.get("section_id") or ""), str(item.get("moment_id") or "")


def _check_illustration_pairs(expected: set[tuple[str, str]], items: Sequence[Mapping[str, Any]] | Path, label: str) -> None:
    if isinstance(items, Path):
        manifest = json.loads(items.read_text(encoding="utf-8"))
        items = manifest.get("moments") if isinstance(manifest, Mapping) else None
    if not isinstance(items, (tuple, list)):
        raise RuntimeError(f"{label} has no illustration entries")
    remaining = expected.copy()
    for item in items:
        key = _illustration_pair(item) if isinstance(item, Mapping) else ("", "")
        if key not in remaining:
            reason = "duplicate" if key in expected else "unexpected"
            raise RuntimeError(f"{label}: {reason} illustration pair {key[0]}/{key[1]}")
        remaining.remove(key)
    if remaining:
        missing = ", ".join(f"{section}/{moment}" for section, moment in sorted(remaining))
        raise RuntimeError(f"{label}: missing illustrations {missing}")


_DECODE_EXTERNAL_IMAGES = """\
import sys
from pathlib import Path
from PIL import Image, ImageSequence

for path in sorted(Path(sys.argv[1]).iterdir(), key=lambda entry: int(entry.stem)):
    try:
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
            for frame in ImageSequence.Iterator(image):
                frame.load()
    except Exception as exc:
        print(path.stem, str(exc), sep="\\n")
        raise SystemExit(1) from None
"""


async def _external_illustration_files(
    payload: Any, planned: Sequence[Mapping[str, Any]], work_dir: Path,
    allowed_roots: Sequence[str | Path] | None,
    staging_dir: Path,
    exec_cmd: Callable[..., Awaitable[tuple[int, str, str]]],
) -> dict[tuple[str, str], tuple[Path, str, str]]:
    entries = payload.get("files")
    if not isinstance(entries, list):
        raise ValueError("illustration_files.files must be a list")
    chapters = {_illustration_pair(moment): moment["chapter_title"] for moment in planned}
    files = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Entries in illustration_files.files must be objects")
        key = _illustration_pair(entry)
        try:
            if key not in chapters or key in files:
                raise ValueError("unknown or duplicate pair")
            path = entry.get("path")
            if not isinstance(path, str) or Path(path).suffix.lower() not in _ILLUSTRATION_IMAGE_SUFFIXES:
                raise ValueError("expected a PNG, JPEG or WebP path")
            source, ext, _ = _extract_and_validate_image_path(
                {"path": str(work_dir / path)}, work_dir=work_dir, allowed_image_roots=allowed_roots,
            )
            # Preserve the entire batch before replacing any cache files used as sources.
            snapshot = staging_dir / f"{len(files)}{ext}"
            _copy_file_atomic(source, snapshot)
            files[key] = _extract_and_validate_image_path(
                {"path": str(snapshot)}, allowed_image_roots=[staging_dir],
            )
        except (ValueError, OSError) as exc:
            raise ValueError(f"Illustration file for {chapters.get(key, key[0])}, {key[0]}/{key[1]}: {exc}") from exc
    if files:
        rc, out, err = await exec_cmd(
            ["uv", "run", "python", "-c", _DECODE_EXTERNAL_IMAGES, str(staging_dir)],
            "illustration-files-decode",
            check=False,
        )
        if rc:
            index, _, detail = out.partition("\n")
            if index.isdecimal() and int(index) < len(files):
                section, moment = list(files)[int(index)]
                raise ValueError(f"Illustration file for {chapters[section, moment]}, {section}/{moment} could not decode pixels: {detail.strip()}")
            raise RuntimeError(f"Could not validate external illustration files: {(err or out).strip()}")
    return files


def _evaluate_illustrations_status(status_view: Mapping[str, Any]) -> dict[str, Any]:
    """Inspect `illustrations status` for registry/generation failure vs legitimate empty result."""
    raw_gen = status_view.get("active_generation_id") or status_view.get("viewed_generation_id")
    generation_id = str(raw_gen).strip() or None if raw_gen is not None else None
    gen_state = str(status_view.get("state") or "").strip().lower()
    gen_reason = str(status_view.get("reason_code") or "").strip() or None
    settings = status_view.get("settings") if isinstance(status_view.get("settings"), Mapping) else {}
    style = str(settings.get("style") or DEFAULT_ILLUSTRATION_STYLE).strip().lower()

    reg = status_view.get("registry_progress") if isinstance(status_view.get("registry_progress"), Mapping) else None
    reg_state = str(reg.get("state") or "").strip().lower() or None if reg else None
    reg_reason = str(reg.get("reason_code") or "").strip() or None if reg else None
    registry_progress = dict(reg) if reg else {"state": "unknown", "reason_code": gen_reason}

    headers = [h for h in (status_view.get("chapter_headers") or ()) if isinstance(h, Mapping)]
    h_states = [str(h.get("state") or "").strip().lower() for h in headers]
    ready, skipped, failed = h_states.count("ready"), h_states.count("skipped"), h_states.count("failed")
    incomplete = len(headers) - ready - skipped - failed
    ready_moments = sum(int(h.get("moment_count") or 0) for h, st in zip(headers, h_states, strict=True) if st == "ready")

    src = status_view.get("source_progress")
    raw_exp = src.get("expected_chapters") if isinstance(src, Mapping) else None
    expected = raw_exp if isinstance(raw_exp, int) and not isinstance(raw_exp, bool) and raw_exp >= 0 else (len(headers) - skipped)
    is_current = status_view.get("is_current") if isinstance(status_view.get("is_current"), bool) else None

    blocking_reason: str | None = None
    if reg_state is not None and reg_state not in {"ready", "skipped"}:
        blocking_reason = f"Illustration registry {reg_state} (reason={reg_reason or gen_reason or 'unknown'}, generation_state={gen_state or 'unknown'})"
    elif gen_state == "stale" or is_current is False:
        blocking_reason = f"Illustration generation is stale (state={gen_state or 'stale'}, reason={gen_reason or 'unknown'})"
    elif gen_state != "skipped" and ready == 0 and (gen_state != "ready" or failed > 0 or incomplete > 0 or expected > 0):
        blocking_reason = (
            f"Illustration generation incomplete (state={gen_state or 'unknown'}, "
            f"reason={gen_reason or reg_reason or 'none'}, registry_state={reg_state or 'unknown'}, "
            f"expected_chapters={expected}, chapters_ready=0, chapters_failed={failed})"
        )

    return {
        "generation_id": generation_id, "generation_state": gen_state, "style": style,
        "registry_state": reg_state, "registry_progress": registry_progress,
        "chapters_ready": ready, "chapters_failed": failed,
        "total_ready_moments": ready_moments, "blocking_reason": blocking_reason,
    }


def _summary_from_eval(
    status_eval: Mapping[str, Any], *, style: str, moments_planned: int = 0,
    images_generated: int = 0, failed_moments: list[dict[str, Any]] | None = None,
    manifest_path: str | None = None, warning: str | None = None,
    image_generation_calls: Sequence[Mapping[str, Any]] | None = None,
    image_generation_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    calls_list = [dict(c) for c in (image_generation_calls or ())]
    gen_summary = (
        dict(image_generation_summary)
        if isinstance(image_generation_summary, Mapping)
        else compute_image_generation_summary(calls_list)
    )
    summary: dict[str, Any] = {
        "enabled": True, "generation_id": status_eval["generation_id"], "style": style,
        "generation_state": status_eval["generation_state"],
        "registry_progress": dict(status_eval["registry_progress"]),
        "chapters_ready": int(status_eval["chapters_ready"]), "chapters_failed": int(status_eval["chapters_failed"]),
        "moments_planned": moments_planned, "images_generated": images_generated,
        "images_embedded": 0, "failed_moments": list(failed_moments or ()), "manifest_path": manifest_path,
        "image_generation_calls": calls_list,
        "image_generation_summary": gen_summary,
    }
    if warning is not None:
        summary.update(incomplete=True, allow_missing_illustrations=True, warning=warning)
    return summary


def _handle_illustration_blocker(
    reason: str, status_eval: Mapping[str, Any], *, style: str,
    allow_missing: bool, log_fn: Callable[[str], None],
) -> dict[str, Any]:
    """Raise on blocking illustration failure/mismatch, or return warning summary if allowed."""
    if not allow_missing:
        raise RuntimeError(
            f'{reason}. Run with `resume_from="illustrations"` to retry, or pass '
            "`allow_missing_illustrations=true` to export anyway."
        )
    warning = f"Proceeding with incomplete export (allow_missing_illustrations=true): {reason}"
    log_fn(f"[illustrations] WARNING: {warning}")
    return _summary_from_eval(status_eval, style=style, moments_planned=int(status_eval["total_ready_moments"]), warning=warning)


async def _run_illustrations_phase(
    *,
    exec_cmd: Callable[..., Awaitable[tuple[int, str, str]]],
    base_cmd: Sequence[str],
    book_id: str,
    work_dir: Path,
    illustrations_per_chapter: int,
    illustration_reference_tier: str,
    illustration_prompts_tier: str,
    illustration_concurrency: int,
    timeout_seconds: float,
    agent_fn: Callable[..., Any],
    log_fn: Callable[[str], None],
    phase_fn: Callable[[str], None],
    illustration_style: str = DEFAULT_ILLUSTRATION_STYLE,
    illustration_extract_tier: str | None = None,
    illustration_alias_tier: str | None = None,
    illustration_design_tier: str | None = None,
    illustration_candidates_tier: str | None = None,
    illustration_selection_tier: str | None = None,
    illustration_prompt_tier: str | None = None,
    db_path: Path | None = None,
    allowed_image_roots: Sequence[str | Path] | None = None,
    mono_clock: Callable[[], float] = time.monotonic,
    wall_clock: Callable[[], float] = _bridge_http.continuous_monotonic,
    wake_grace_seconds: float | None = None,
    poll_interval: float | None = None,
    illustration_poll_interval_seconds: float | None = None,
    retry_wave_delays: Sequence[float] = (30.0, 90.0),
    allow_missing_illustrations: bool = False,
    regenerate_moments: Sequence[str] | None = None,
    moment_prompt_hints: Mapping[str, str] | None = None,
    illustration_source: str = "antigravity",
    require_complete: bool = False,
    accepted_settings: Mapping[str, Any] | None = None,
    illustration_files: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Linguary illustration prompt preparation and pipelined `image-generator` synthesis."""
    regen_tuple, regen_hints = _parse_regenerate_moments_args(
        regenerate_moments, moment_prompt_hints
    )
    regen_set = frozenset(regen_tuple)
    phase_fn("Generate Illustrations")
    style = parse_illustration_style(illustration_style, DEFAULT_ILLUSTRATION_STYLE)
    effective_db_path = db_path if db_path is not None else (work_dir / "linguary_data" / "linguary.db")
    registry_poll_interval = (
        ILLUSTRATION_POLL_INTERVAL_SECONDS
        if illustration_poll_interval_seconds is None
        else max(0.01, float(illustration_poll_interval_seconds))
    )

    local_files = illustration_source == "local_files"
    pin_generation = local_files or require_complete
    status_view = await _fetch_illustrations_status(exec_cmd, base_cmd, book_id, first_page_only=pin_generation)
    active_id = status_view.get("active_generation_id")
    if pin_generation and active_id and status_view.get("is_current"):
        status_view = await _fetch_illustrations_status(exec_cmd, base_cmd, book_id, active_id)
    if illustration_files is not None and (
        not active_id or illustration_files.get("generation_id") != active_id
        or status_view.get("state") != "ready" or status_view.get("is_current") is not True
    ):
        raise ValueError(f"illustration_files.generation_id must match the active, ready generation ({active_id!r})")
    rev = int(status_view.get("settings_revision", 0) or 0)
    raw_settings = status_view.get("settings")
    current_settings: Mapping[str, Any] = (
        raw_settings if isinstance(raw_settings, Mapping) else {}
    )
    target_model_reference = tier_to_model_name(illustration_reference_tier)
    target_model_prompts = tier_to_model_name(illustration_prompts_tier)
    current_style = str(current_settings.get("style") or DEFAULT_ILLUSTRATION_STYLE).strip().lower()

    stage_tier_by_field: dict[str, str | None] = {
        "model_extract": illustration_extract_tier,
        "model_alias": illustration_alias_tier,
        "model_design": illustration_design_tier,
        "model_candidates": illustration_candidates_tier,
        "model_selection": illustration_selection_tier,
        "model_prompt": illustration_prompt_tier,
    }
    supports_stage_models = any(
        setting_field in current_settings
        for _, setting_field, _ in _ILLUSTRATION_STAGE_MODEL_SPEC
    )
    target_stage_models: dict[str, str] = {}
    stage_models_changed = False
    if supports_stage_models:
        for _tier_key, setting_field, _cli_flag in _ILLUSTRATION_STAGE_MODEL_SPEC:
            raw_stage_tier = stage_tier_by_field[setting_field]
            if raw_stage_tier is None:
                continue
            target_stage_model = tier_to_model_name(raw_stage_tier)
            target_stage_models[setting_field] = target_stage_model
            fallback_current = (
                current_settings.get("model_reference")
                if setting_field in _ILLUSTRATION_REFERENCE_STAGE_FIELDS
                else current_settings.get("model_prompts")
            )
            effective_current = current_settings.get(setting_field) or fallback_current
            if effective_current != target_stage_model:
                stage_models_changed = True

    settings_changed = (
        current_settings.get("enabled") is not True
        or current_settings.get("max_per_chapter") != illustrations_per_chapter
        or current_settings.get("model_reference") != target_model_reference
        or current_settings.get("model_prompts") != target_model_prompts
        or current_style != style
        or stage_models_changed
    )
    if accepted_settings is not None and active_id and status_view.get("is_current") is not False:
        _check_requested_illustration_settings(current_settings, accepted_settings)
        settings_changed, style = False, current_style
    if regen_set and settings_changed:
        raise ValueError(
            "Cannot use regenerate_moments when illustration settings changed; "
            "keep existing illustration settings or run without regenerate_moments first."
        )
    if settings_changed:
        settings_cmd = [
            *base_cmd,
            "illustrations",
            "settings",
            book_id,
            "--expected-revision",
            str(rev),
            "--enable",
            "--max-per-chapter",
            str(illustrations_per_chapter),
            "--model-reference",
            target_model_reference,
            "--model-prompts",
            target_model_prompts,
        ]
        # Only pass `--style` when non-default (or switching away from a non-default style)
        # so default `monochrome_ink` stays compatible with Linguary CLI pre-MR 3b.
        if style != DEFAULT_ILLUSTRATION_STYLE or current_style != DEFAULT_ILLUSTRATION_STYLE:
            settings_cmd.extend(["--style", style])
        if supports_stage_models:
            for _tier_key, setting_field, cli_flag in _ILLUSTRATION_STAGE_MODEL_SPEC:
                target_stage_model = target_stage_models.get(setting_field)
                if target_stage_model is not None:
                    settings_cmd.extend([cli_flag, target_stage_model])
        settings_cmd.append("--json")
        _, settings_out, _ = await exec_cmd(settings_cmd, "illustrations-settings")
        updated_view = _parse_cli_json_stdout(settings_out, "illustrations-settings")
        rev = int(updated_view.get("settings_revision", rev) or rev)
        status_view = updated_view

    active_generation_id = status_view.get("active_generation_id")
    initial_eval = _evaluate_illustrations_status(status_view)
    gen_state = initial_eval["generation_state"]
    initial_headers = [
        h for h in (status_view.get("chapter_headers") or ()) if isinstance(h, Mapping)
    ]
    all_chapters_terminal_ok = bool(initial_headers) and all(
        str(h.get("state") or "").strip().lower() in {"ready", "skipped"}
        for h in initial_headers
    )
    if illustration_files is not None and (not all_chapters_terminal_ok or initial_eval["blocking_reason"]):
        raise ValueError(f"Illustration files require ready or skipped chapters: {initial_eval['blocking_reason'] or initial_headers}")
    any_chapter_failed = initial_eval["chapters_failed"] > 0

    prefetched_planned_moments: list[dict[str, Any]] | None = None
    if regen_set:
        if (
            not active_generation_id
            or gen_state != "ready"
            or initial_eval["blocking_reason"] is not None
            or not all_chapters_terminal_ok
        ):
            raise ValueError(
                "Cannot use regenerate_moments unless active illustration generation is ready "
                "with all chapters ready/skipped "
                f"(generation_id={active_generation_id!r}, state={gen_state!r}, "
                f"blocking_reason={initial_eval['blocking_reason']!r})."
            )
        prefetched_planned_moments = await _fetch_planned_moments(
            exec_cmd, base_cmd, book_id, initial_headers, active_id if pin_generation else None,
        )
        available_ids = [str(m["moment_id"]) for m in prefetched_planned_moments]
        missing_ids = [mid for mid in regen_tuple if mid not in set(available_ids)]
        if missing_ids:
            raise ValueError(
                f"Unknown moment_id(s) in regenerate_moments: {missing_ids}; "
                f"available moment_id(s): {available_ids}"
            )

    illustrations_dir = work_dir / "illustrations"
    illustrations_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = illustrations_dir / "illustrations_manifest.json"
    sem = asyncio.Semaphore(illustration_concurrency)
    claimed_legacy_stems: set[str] = set()
    reuse_local_cache = False
    cache_meta_ready = False
    image_generation_calls: list[dict[str, Any]] = []
    cached_reused_keys: set[tuple[str, str]] = set()
    supplied: dict[tuple[str, str], tuple[Path, str, str]] = {}

    async def _generate_one(
        moment: Mapping[str, Any],
        *,
        allow_legacy_stem: bool = False,
        semaphore: asyncio.Semaphore | None = None,
        force_regenerate: bool = False,
        prompt_hint: str | None = None,
        wave: int = 0,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        moment_id = str(moment["moment_id"])
        section_id = str(moment["section_id"])
        title_ru = str(moment["title_ru"])
        event_ru = str(moment["event_ru"])
        caption_en = str(moment.get("caption_en") or "")
        prompt_en = str(moment["prompt_en"])
        insert_after_block_id = str(moment["insert_after_block_id"])
        unique_stem = _moment_filename_stem(section_id, moment_id)
        legacy_stem = _safe_moment_filename_stem(moment_id)
        use_cache = reuse_local_cache and not force_regenerate

        existing = (
            _find_existing_moment_image(illustrations_dir, unique_stem)
            if use_cache
            else None
        )
        if (
            use_cache
            and existing is None
            and allow_legacy_stem
            and legacy_stem == moment_id
            and legacy_stem not in claimed_legacy_stems
        ):
            existing = _find_existing_moment_image(illustrations_dir, legacy_stem)
            if existing is not None:
                claimed_legacy_stems.add(legacy_stem)
        if existing is not None:
            existing_path, _ext, media_type = existing
            cached_reused_keys.add((section_id, moment_id))
            log_fn(
                f"[illustrations] Reusing existing image for moment {moment_id}: {existing_path.name}"
            )
            return (
                {
                    "moment_id": moment_id,
                    "section_id": section_id,
                    "title_ru": title_ru,
                    "event_ru": event_ru,
                    "caption_en": caption_en,
                    "insert_after_block_id": insert_after_block_id,
                    "image_path": str(existing_path),
                    "media_type": media_type,
                    "filename": existing_path.name,
                },
                None,
            )

        img_prompt = _build_illustration_image_prompt(
            prompt_en, style, prompt_hint=prompt_hint
        )
        incoming = supplied.get((section_id, moment_id))
        if local_files and incoming is None:
            return None, None
        active_sem = sem if semaphore is None else semaphore

        async with active_sem:
            started_at = datetime.now(timezone.utc).isoformat()
            t0 = mono_clock()
            t0_wall = wall_clock()
            try:
                raw_reply = await _bridge_http.await_with_wall_clock_timeout(
                    agent_fn(
                        prompt=img_prompt,
                        schema={"type": "string"},
                        role=f"Illustration: {title_ru[:40]}",
                        type_name="image-generator",
                    ),
                    mono_timeout=timeout_seconds, wall_timeout=timeout_seconds,
                    _started_at=(t0, t0_wall),
                    wake_grace=min(60.0, timeout_seconds * .25) if wake_grace_seconds is None else wake_grace_seconds,
                    mono_clock=mono_clock, wall_clock=wall_clock, poll_interval=poll_interval,
                ) if incoming is None else None
                src_path, ext, media_type = incoming or _extract_and_validate_image_path(
                    raw_reply,
                    work_dir=work_dir,
                    allowed_image_roots=allowed_image_roots,
                )
                dest_filename = f"{unique_stem}{ext}"
                dest_path = illustrations_dir / dest_filename
                _copy_file_atomic(src_path, dest_path)
                if force_regenerate:
                    _cleanup_stale_moment_images(
                        illustrations_dir,
                        dest_path=dest_path,
                        unique_stem=unique_stem,
                        legacy_stem=legacy_stem if allow_legacy_stem else None,
                    )
                elapsed = round(mono_clock() - t0, 2)
                output_bytes = dest_path.stat().st_size if dest_path.is_file() else 0
                image_generation_calls.append(
                    {
                        "moment_id": moment_id,
                        "section_id": section_id,
                        "wave": wave,
                        "started_at": started_at,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "elapsed_seconds": elapsed,
                        "wall_elapsed_seconds": round(wall_clock() - t0_wall, 2),
                        "status": "ok",
                        "error_kind": None,
                        "media_type": media_type,
                        "output_bytes": int(output_bytes),
                        "force_regenerate": bool(force_regenerate),
                    }
                )
                return (
                    {
                        "moment_id": moment_id,
                        "section_id": section_id,
                        "title_ru": title_ru,
                        "event_ru": event_ru,
                        "caption_en": caption_en,
                        "insert_after_block_id": insert_after_block_id,
                        "image_path": str(dest_path),
                        "media_type": media_type,
                        "filename": dest_filename,
                    },
                    None,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                elapsed = round(mono_clock() - t0, 2)
                err_msg = str(exc).strip() or f"{type(exc).__name__} (no message)"
                error_kind = _classify_illustration_error(exc)
                status = (
                    "timeout"
                    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, SubagentTimeoutError))
                    else "error"
                )
                image_generation_calls.append(
                    {
                        "moment_id": moment_id,
                        "section_id": section_id,
                        "wave": wave,
                        "started_at": started_at,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "elapsed_seconds": elapsed,
                        "wall_elapsed_seconds": round(wall_clock() - t0_wall, 2),
                        "status": status,
                        "error_kind": error_kind,
                        "media_type": None,
                        "output_bytes": 0,
                        "force_regenerate": bool(force_regenerate),
                    }
                )
                log_fn(
                    f"[illustrations] WARNING: failed to generate image for moment "
                    f"{moment_id} ({section_id}) [{error_kind}]: {err_msg}"
                )
                return (
                    None,
                    {
                        "moment_id": moment_id,
                        "section_id": section_id,
                        "title_ru": title_ru,
                        "error": err_msg,
                        "error_kind": error_kind,
                    },
                )

    generation_tasks: dict[
        tuple[str, str], asyncio.Task[tuple[dict[str, Any] | None, dict[str, Any] | None]]
    ] = {}
    retry_tasks: list[asyncio.Task[tuple[dict[str, Any] | None, dict[str, Any] | None]]] = []
    stop_poll_event = asyncio.Event()
    poller_task: asyncio.Task[None] | None = None

    def _schedule_moment(
        moment: Mapping[str, Any],
        *,
        allow_legacy_stem: bool,
        force_regenerate: bool = False,
        prompt_hint: str | None = None,
    ) -> bool:
        key = (str(moment["section_id"]), str(moment["moment_id"]))
        if key in generation_tasks:
            return False
        generation_tasks[key] = asyncio.create_task(
            _generate_one(
                moment,
                allow_legacy_stem=allow_legacy_stem,
                force_regenerate=force_regenerate,
                prompt_hint=prompt_hint,
            )
        )
        return True

    async def _poll_accepted_chapters(gen_id: str | None) -> None:
        while not stop_poll_event.is_set():
            ready_moments = _read_accepted_chapter_moments_from_db(
                effective_db_path, book_id, gen_id
            )
            if ready_moments:
                newly_scheduled = 0
                for m in ready_moments:
                    section_id = str(m["section_id"])
                    moment_id = str(m["moment_id"])
                    unique_stem = _moment_filename_stem(section_id, moment_id)
                    legacy_stem = _safe_moment_filename_stem(moment_id)
                    # Defer moments with a potential legacy-stem file until post-worker
                    # reconciliation, when all chapters and exact `legacy_stem_counts` are known.
                    if (
                        reuse_local_cache
                        and legacy_stem == moment_id
                        and _find_existing_moment_image(illustrations_dir, unique_stem) is None
                        and _find_existing_moment_image(illustrations_dir, legacy_stem) is not None
                    ):
                        continue
                    if _schedule_moment(m, allow_legacy_stem=False):
                        newly_scheduled += 1
                if newly_scheduled:
                    log_fn(
                        f"[illustrations] Pipelining {newly_scheduled} moment(s) from "
                        "accepted chapter(s) while worker-illustrations runs."
                    )
            try:
                await asyncio.wait_for(stop_poll_event.wait(), timeout=registry_poll_interval)
            except TimeoutError:
                pass

    staged_inputs = contextlib.ExitStack()
    try:
        if (
            not settings_changed
            and active_generation_id
            and gen_state in {"ready", "skipped"}
            and initial_eval["blocking_reason"] is None
            and (all_chapters_terminal_ok or not initial_headers)
        ):
            log_fn(
                f"[illustrations] Generation {active_generation_id} is already {gen_state}; "
                "skipping prepare/worker."
            )
            if pin_generation:
                running_gen_id = active_generation_id
            elif (
                regen_set
                and (illustrations_dir / _ILLUSTRATION_CACHE_META_FILENAME).is_file()
                and _read_illustration_cache_identity(illustrations_dir) == (str(active_generation_id), style)
            ):
                reuse_local_cache = True
            else:
                reuse_local_cache = _prepare_illustration_cache(
                    illustrations_dir,
                    generation_id=str(active_generation_id),
                    style=style,
                    settings_changed=False,
                    log_fn=log_fn,
                )
            cache_meta_ready = not pin_generation
            final_status_view = status_view
        else:
            if (
                active_generation_id
                and gen_state != "stale"
                and status_view.get("is_current") is not False
                and (
                    gen_state == "failed"
                    or any_chapter_failed
                    or initial_eval["registry_state"] == "failed"
                )
            ):
                _, retry_out, _ = await exec_cmd(
                    [
                        *base_cmd,
                        "illustrations",
                        "retry",
                        book_id,
                        "--expected-generation",
                        str(active_generation_id),
                        "--expected-revision",
                        str(rev),
                        "--json",
                    ],
                    "illustrations-retry",
                )
                running_gen_id = _extract_generation_id_from_stdout(retry_out)
            else:
                _, prepare_out, _ = await exec_cmd(
                    [
                        *base_cmd,
                        "illustrations",
                        "prepare",
                        book_id,
                        "--expected-revision",
                        str(rev),
                        "--json",
                    ],
                    "illustrations-prepare",
                )
                running_gen_id = _extract_generation_id_from_stdout(prepare_out)

            if pin_generation and not running_gen_id:
                raise RuntimeError("Illustration prepare/retry did not return a generation ID")
            running_gen_id = running_gen_id or active_generation_id
            reuse_local_cache = not local_files and _prepare_illustration_cache(
                illustrations_dir,
                generation_id=running_gen_id,
                style=style,
                settings_changed=settings_changed,
                log_fn=log_fn,
                require_identity=pin_generation,
            )

            cache_meta_ready = pin_generation and not local_files
            poller_task = None if local_files else asyncio.create_task(_poll_accepted_chapters(running_gen_id))
            try:
                await exec_cmd(
                    [*base_cmd, "worker", "--once"],
                    "worker-illustrations",
                    check=False,
                )
            finally:
                stop_poll_event.set()
                if poller_task is not None:
                    with contextlib.suppress(asyncio.CancelledError):
                        await poller_task
                poller_task = None

            final_status_view = await _fetch_illustrations_status(
                exec_cmd, base_cmd, book_id, running_gen_id if pin_generation else None,
            )

        final_eval = _evaluate_illustrations_status(final_status_view)
        if final_eval["blocking_reason"] is not None:
            if require_complete:
                raise RuntimeError(final_eval["blocking_reason"])
            for task in generation_tasks.values():
                task.cancel()
            if generation_tasks:
                await asyncio.gather(*generation_tasks.values(), return_exceptions=True)
            return _handle_illustration_blocker(
                final_eval["blocking_reason"], final_eval, style=style,
                allow_missing=allow_missing_illustrations, log_fn=log_fn,
            )

        final_generation_id = final_eval["generation_id"]
        if final_generation_id and not cache_meta_ready and not pin_generation:
            if not generation_tasks:
                reuse_local_cache = _prepare_illustration_cache(
                    illustrations_dir,
                    generation_id=str(final_generation_id),
                    style=style,
                    settings_changed=settings_changed,
                    log_fn=log_fn,
                )
            else:
                write_json_atomic(
                    illustrations_dir / _ILLUSTRATION_CACHE_META_FILENAME,
                    {"generation_id": str(final_generation_id), "style": style},
                )
        final_headers = [
            h for h in (final_status_view.get("chapter_headers") or ()) if isinstance(h, Mapping)
        ]

        planned_moments = (
            prefetched_planned_moments
            if prefetched_planned_moments is not None
            else await _fetch_planned_moments(exec_cmd, base_cmd, book_id, final_headers, running_gen_id if pin_generation else None)
        )
        if pin_generation:
            if final_eval["generation_state"] not in {"ready", "skipped"}:
                raise RuntimeError(f"Illustration generation {running_gen_id} is {final_eval['generation_state']}")
            if illustration_files is not None:
                staging_dir = Path(staged_inputs.enter_context(tempfile.TemporaryDirectory(prefix="linguary-illustrations-")))
                supplied = await _external_illustration_files(
                    illustration_files, planned_moments, work_dir, allowed_image_roots, staging_dir, exec_cmd,
                )
            await _fetch_illustrations_status(exec_cmd, base_cmd, book_id, running_gen_id, first_page_only=True)
            if not cache_meta_ready:
                reuse_local_cache = _prepare_illustration_cache(
                    illustrations_dir, generation_id=running_gen_id, style=style,
                    settings_changed=settings_changed, log_fn=log_fn, require_identity=True,
                )

        legacy_stem_counts: dict[str, int] = {}
        for planned in planned_moments:
            legacy_stem = _safe_moment_filename_stem(str(planned["moment_id"]))
            legacy_stem_counts[legacy_stem] = legacy_stem_counts.get(legacy_stem, 0) + 1

        planned_keys: list[tuple[str, str]] = []
        planned_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for planned in planned_moments:
            mid = str(planned["moment_id"])
            ls = _safe_moment_filename_stem(mid)
            _schedule_moment(
                planned,
                allow_legacy_stem=(legacy_stem_counts.get(ls, 0) == 1),
                force_regenerate=(mid in regen_set or _illustration_pair(planned) in supplied),
                prompt_hint=regen_hints.get(mid),
            )
            key = (str(planned["section_id"]), mid)
            planned_keys.append(key)
            planned_by_key[key] = planned

        # Cancel any stray pipelined tasks not present in the authoritative final plan.
        planned_key_set = set(planned_keys)
        stray_tasks = [
            task for key, task in generation_tasks.items() if key not in planned_key_set
        ]
        for stray in stray_tasks:
            if not stray.done():
                stray.cancel()
        if stray_tasks:
            await asyncio.gather(*stray_tasks, return_exceptions=True)

        ok_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        fail_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        if planned_keys:
            outcomes = await asyncio.gather(*(generation_tasks[key] for key in planned_keys))
            for key, (ok_item, fail_item) in zip(planned_keys, outcomes, strict=True):
                if ok_item is not None:
                    ok_by_key[key] = ok_item
                if fail_item is not None:
                    fail_by_key[key] = fail_item

            for wave_idx, raw_delay in enumerate(retry_wave_delays):
                retryable = {"transient_capacity_error", "missing_output_file"} if wave_idx == 0 else {"transient_capacity_error"}
                retry_keys = [k for k in planned_keys if k in fail_by_key and fail_by_key[k].get("error_kind") in retryable]
                if not retry_keys:
                    break
                delay = max(0.0, float(raw_delay))
                wave_concurrency = min(2, illustration_concurrency) if wave_idx == 0 else 1
                kinds_desc = "/".join(sorted({str(fail_by_key[k].get("error_kind") or "") for k in retry_keys}))
                log_fn(
                    f"[illustrations] Retry wave {wave_idx + 1}/{len(retry_wave_delays)}: "
                    f"retrying {len(retry_keys)} {kinds_desc} moment(s) "
                    f"after {delay:g}s delay (concurrency={wave_concurrency})."
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                wave_sem = asyncio.Semaphore(wave_concurrency)
                wave_tasks = [
                    asyncio.create_task(
                        _generate_one(
                            planned_by_key[key],
                            allow_legacy_stem=(
                                legacy_stem_counts.get(
                                    _safe_moment_filename_stem(str(planned_by_key[key]["moment_id"])),
                                    0,
                                )
                                == 1
                            ),
                            semaphore=wave_sem,
                            force_regenerate=(str(planned_by_key[key]["moment_id"]) in regen_set),
                            prompt_hint=regen_hints.get(str(planned_by_key[key]["moment_id"])),
                            wave=wave_idx + 1,
                        )
                    )
                    for key in retry_keys
                ]
                retry_tasks.extend(wave_tasks)
                wave_outcomes = await asyncio.gather(*wave_tasks)
                for key, (ok_item, fail_item) in zip(retry_keys, wave_outcomes, strict=True):
                    if ok_item is not None:
                        ok_by_key[key] = ok_item
                        fail_by_key.pop(key, None)
                    elif fail_item is not None:
                        fail_by_key[key] = fail_item

        generated_moments = [ok_by_key[key] for key in planned_keys if key in ok_by_key]
        failed_moments = [fail_by_key[key] for key in planned_keys if key in fail_by_key]
        planned_calls = [
            rec
            for rec in image_generation_calls
            if (str(rec.get("section_id") or ""), str(rec.get("moment_id") or "")) in planned_key_set
        ]
        cached_reused_count = len(cached_reused_keys & planned_key_set)
        image_generation_summary = compute_image_generation_summary(
            planned_calls, cached_reused=cached_reused_count
        )
    except BaseException:
        stop_poll_event.set()
        cleanup: list[asyncio.Task[Any]] = []
        if poller_task is not None and not poller_task.done():
            poller_task.cancel()
            cleanup.append(poller_task)
        for task in (*generation_tasks.values(), *retry_tasks):
            if not task.done():
                task.cancel()
                cleanup.append(task)
        if cleanup:
            await asyncio.gather(*cleanup, return_exceptions=True)
        raise
    finally:
        staged_inputs.close()

    if pin_generation:
        await _fetch_illustrations_status(exec_cmd, base_cmd, book_id, running_gen_id, first_page_only=True)
    write_json_atomic(
        manifest_path,
        {
            "schema_version": 1,
            "book_id": book_id,
            "generation_id": final_generation_id,
            "style": style,
            "moments": generated_moments,
            "failed_moments": failed_moments,
            "image_generation_calls": planned_calls,
            "image_generation_summary": image_generation_summary,
        },
    )

    summary = _summary_from_eval(
        final_eval, style=style, moments_planned=len(planned_moments),
        images_generated=len(generated_moments), failed_moments=failed_moments,
        manifest_path=str(manifest_path),
        image_generation_calls=planned_calls,
        image_generation_summary=image_generation_summary,
    )
    if local_files:
        summary["awaiting_files"] = [
            {"section_id": section, "moment_id": moment, "chapter_title": planned_by_key[section, moment]["chapter_title"],
             "prompt": _build_illustration_image_prompt(planned_by_key[section, moment]["prompt_en"], style)}
            for section, moment in planned_keys if (section, moment) not in ok_by_key
        ]
        if summary["awaiting_files"] and allow_missing_illustrations:
            summary.update(incomplete=True, allow_missing_illustrations=True)
    if require_complete:
        summary["_expected_pairs"] = planned_key_set
    return summary


async def _resolve_export_illustrations(
    *, exec_cmd: Callable[..., Awaitable[tuple[int, str, str]]], base_cmd: Sequence[str],
    book_id: str, work_dir: Path, log_fn: Callable[[str], None],
    requested_style: str | None = None, allow_missing_illustrations: bool = False,
    accepted_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate fresh illustration status and cached manifest identity before `resume_from='export'`."""
    view = await _fetch_illustrations_status(exec_cmd, base_cmd, book_id, first_page_only=accepted_settings is not None)
    if accepted_settings is not None:
        generation_id = view.get("active_generation_id")
        if not generation_id:
            raise RuntimeError("No active illustration generation to export")
        view = await _fetch_illustrations_status(exec_cmd, base_cmd, book_id, generation_id)
        _check_requested_illustration_settings(view["settings"], accepted_settings)
        planned = await _fetch_planned_moments(exec_cmd, base_cmd, book_id, view["chapter_headers"], generation_id)
        if view.get("state") not in {"ready", "skipped"}:
            raise RuntimeError(f"Illustration generation {generation_id} is {view.get('state')} ({view.get('reason_code')})")
    status_eval = _evaluate_illustrations_status(view)
    active_gen_id, status_style = status_eval["generation_id"], status_eval["style"]
    expected_style = requested_style or status_style

    reason: str | None = status_eval["blocking_reason"]
    if reason is None and requested_style is not None and requested_style != status_style:
        reason = f"Requested illustration_style={requested_style!r} != active style={status_style!r}"

    manifest_path = work_dir / "illustrations" / "illustrations_manifest.json"
    cached: dict[str, Any] | None = None
    if reason is None and manifest_path.is_file():
        cached = _load_cached_illustrations_summary(work_dir)
        if cached is None:
            reason = f"Cached illustrations manifest is unreadable: {manifest_path}"
        elif (str(cached.get("generation_id") or "").strip() or None) != active_gen_id:
            reason = f"Cached manifest generation_id={cached.get('generation_id')!r} != active {active_gen_id!r}"
        elif str(cached.get("style") or DEFAULT_ILLUSTRATION_STYLE).strip().lower() != expected_style:
            reason = f"Cached manifest style={cached.get('style')!r} != active style={expected_style!r}"
        elif accepted_settings is not None and _read_illustration_cache_identity(manifest_path.parent, require_style=True) != (active_gen_id, expected_style):
            reason = f"Cached illustrations have no confirmed generation/style identity for {active_gen_id!r}"
        elif accepted_settings is None and status_eval["total_ready_moments"] > 0 and int(cached.get("moments_planned") or 0) == 0:
            reason = f"Cached manifest has 0 planned moments while status reports {status_eval['total_ready_moments']}"
    elif reason is None and accepted_settings is None and status_eval["total_ready_moments"] > 0:
        reason = f"Cached illustrations manifest not found at {manifest_path} for generation {active_gen_id!r}"

    if reason is not None:
        if accepted_settings is not None:
            raise RuntimeError(reason)
        return _handle_illustration_blocker(
            reason, status_eval, style=expected_style, allow_missing=allow_missing_illustrations, log_fn=log_fn
        )
    summary = _summary_from_eval(
        status_eval, style=expected_style,
        moments_planned=int(cached.get("moments_planned") or 0) if cached else 0,
        images_generated=int(cached.get("images_generated") or 0) if cached else 0,
        failed_moments=list(cached.get("failed_moments") or ()) if cached else None,
        manifest_path=cached.get("manifest_path") if cached else None,
        image_generation_calls=cached.get("image_generation_calls") if cached else None,
        image_generation_summary=cached.get("image_generation_summary") if cached else None,
    )
    if accepted_settings is not None:
        summary["_expected_pairs"] = {_illustration_pair(moment) for moment in planned}
        summary["moments_planned"] = len(planned)
    return summary


def _load_cached_illustrations_summary(work_dir: Path) -> dict[str, Any] | None:
    """Load an existing `illustrations_manifest.json` summary for `resume_from='export'`."""
    manifest_path = work_dir / "illustrations" / "illustrations_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(existing_manifest, dict):
        return None
    moments_cached = existing_manifest.get("moments")
    failed_cached = existing_manifest.get("failed_moments")
    if not isinstance(moments_cached, list):
        return None
    raw_calls = existing_manifest.get("image_generation_calls")
    calls_cached = [dict(c) for c in raw_calls if isinstance(c, Mapping)] if isinstance(raw_calls, list) else []
    raw_gen_summary = existing_manifest.get("image_generation_summary")
    gen_summary_cached = (
        dict(raw_gen_summary)
        if isinstance(raw_gen_summary, Mapping)
        else compute_image_generation_summary(calls_cached)
    )
    return {
        "enabled": True,
        "generation_id": existing_manifest.get("generation_id"),
        "style": str(existing_manifest.get("style") or DEFAULT_ILLUSTRATION_STYLE),
        "chapters_ready": len(
            {
                str(m.get("section_id") or "")
                for m in moments_cached
                if isinstance(m, Mapping) and m.get("section_id")
            }
        ),
        "chapters_failed": 0,
        "moments_planned": len(moments_cached)
        + (len(failed_cached) if isinstance(failed_cached, list) else 0),
        "images_generated": len(moments_cached),
        "images_embedded": 0,
        "failed_moments": list(failed_cached) if isinstance(failed_cached, list) else [],
        "manifest_path": str(manifest_path),
        "image_generation_calls": calls_cached,
        "image_generation_summary": gen_summary_cached,
    }


def _has_full_linguary_schema(db_path: Path) -> bool:
    if not db_path.is_file():
        return False
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
        cols = {str(row[1]) for row in con.execute("PRAGMA table_info(books)").fetchall()}
        return "source_language" in cols
    except (sqlite3.Error, OSError):
        return False
    finally:
        if con is not None:
            con.close()


def _embed_via_cli(
    *,
    book_id: str,
    config_path: Path,
    output_epub: Path,
    manifest_path: Path,
    style: str | None,
    cwd: Path | None = None,
) -> dict[str, Any] | None:
    """Invoke `linguary illustrations embed <book_id> ... --json` when available."""
    cli_prefix = _linguary_cli_prefix()
    cmd = [
        *cli_prefix,
        "--config",
        str(config_path),
        "illustrations",
        "embed",
        book_id,
        "--epub",
        str(output_epub),
        "--manifest",
        str(manifest_path),
        "--output",
        str(output_epub),
        "--allowed-root",
        str(manifest_path.resolve().parent),
    ]
    if style:
        cmd.extend(["--style", str(style)])
    cmd.append("--json")
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("LINGUARY_")}
    proc = subprocess.run(  # noqa: S603
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr_lower = (proc.stderr or "").lower()
        if "invalid choice" in stderr_lower and "embed" in stderr_lower:
            return None
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"linguary illustrations embed failed with exit code {proc.returncode}:\n{detail}"
        )
    if not proc.stdout.strip():
        return None
    parsed = json.loads(proc.stdout)
    if not isinstance(parsed, dict) or "images_embedded" not in parsed:
        raise RuntimeError(
            f"Unexpected JSON output from linguary illustrations embed: {proc.stdout[:300]!r}"
        )
    return parsed


def _embed_illustrations_if_ready(
    *,
    illustrations_summary: dict[str, Any] | None,
    output_epub: Path,
    db_path: Path,
    report_path: Path,
    log_fn: Callable[[str], None],
    book_id: str | None = None,
    config_path: Path | None = None,
    cwd: Path | None = None,
    expected_pairs: set[tuple[str, str]] | None = None,
) -> bool:
    """Embed generated illustrations into `output_epub` via `linguary illustrations embed` (or shim fallback) and invalidate stale EPUBCheck report."""
    if illustrations_summary is None:
        return False
    if int(illustrations_summary.get("images_generated", 0) or 0) <= 0:
        return False
    if not (raw_manifest_path := illustrations_summary.get("manifest_path")):
        return False
    manifest_path = Path(str(raw_manifest_path))
    if not manifest_path.is_file():
        return False

    embed_result: dict[str, Any] | None = None
    can_try_cli = (
        bool(book_id and str(book_id).strip())
        and config_path is not None
        and Path(config_path).is_file()
        and (subprocess.run is not _REAL_SUBPROCESS_RUN or _has_full_linguary_schema(db_path))
    )
    if can_try_cli:
        assert book_id is not None and config_path is not None
        embed_result = _embed_via_cli(
            book_id=str(book_id),
            config_path=Path(config_path),
            output_epub=output_epub,
            manifest_path=manifest_path,
            style=illustrations_summary.get("style"),
            cwd=cwd,
        )

    if embed_result is None:
        embed_mod = _load_embed_illustrations_module()
        embed_result = embed_mod.embed_illustrations_into_epub(
            epub_path=output_epub,
            db_path=db_path,
            manifest_path=manifest_path,
            output_path=output_epub,
            allowed_root=manifest_path.resolve().parent,
            style=illustrations_summary.get("style"),
        )
    for warn_msg in embed_result.get("optimization_warnings") or ():
        log_fn(str(warn_msg))
    images_embedded = int(embed_result.get("images_embedded", 0) or 0)
    illustrations_summary["images_embedded"] = images_embedded
    for fail_emb in embed_result.get("failed_embeds") or ():
        if isinstance(fail_emb, Mapping):
            log_fn(
                f"[illustrations] WARNING: failed to embed moment "
                f"{fail_emb.get('moment_id')}: {fail_emb.get('error')}"
            )
            illustrations_summary["failed_moments"].append(dict(fail_emb))
    if expected_pairs is not None:
        if embed_result.get("failed_embeds"):
            raise RuntimeError(f"Illustration embedding failed: {embed_result['failed_embeds']}")
        _check_illustration_pairs(expected_pairs, embed_result.get("embedded") or (), "Embedding report")
    if images_embedded > 0:
        report_path.unlink(missing_ok=True)
        return True
    return False
