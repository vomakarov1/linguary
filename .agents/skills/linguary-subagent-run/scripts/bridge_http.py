"""Pure-stdlib OpenAI-compatible HTTP bridge server, metrics I/O, and stage summaries."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import secrets
import math
import os
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def continuous_monotonic() -> float:
    """Elapsed time including system suspension where the platform supports it."""
    if hasattr(time, "CLOCK_BOOTTIME"):
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    if sys.platform == "darwin" and hasattr(time, "CLOCK_MONOTONIC"):
        return time.clock_gettime(time.CLOCK_MONOTONIC)
    return time.time()


class WallClockTimeoutError(TimeoutError):
    """The suspend-aware deadline expired."""


async def await_with_wall_clock_timeout(
    coro: Coroutine[Any, Any, Any], *,
    mono_timeout: float, wall_timeout: float, wake_grace: float,
    mono_clock: Callable[[], float], wall_clock: Callable[[], float],
    poll_interval: float | None = None, on_wall_exceeded: Callable[[], None] | None = None,
    _started_at: tuple[float, float] | None = None,
) -> Any:
    """Bound one stage by the remaining request budget, including suspension."""
    if mono_timeout <= 0 or wall_timeout <= 0:
        coro.close()
        if mono_timeout <= 0:
            raise TimeoutError
        raise WallClockTimeoutError

    start_mono, start_wall = (mono_clock(), wall_clock()) if _started_at is None else _started_at
    deadline = start_mono + mono_timeout
    interval = 1.0 if poll_interval is None else poll_interval
    grace_active = False
    task = asyncio.ensure_future(coro)
    try:
        while not task.done():
            now = mono_clock()
            remaining = deadline - now
            if remaining <= 0:
                if grace_active:
                    raise WallClockTimeoutError
                raise TimeoutError
            wall_elapsed = wall_clock() - start_wall
            if not grace_active and wall_elapsed >= wall_timeout:
                gap = wall_elapsed - (now - start_mono)
                if gap >= 1 or mono_timeout - wall_timeout >= 1:
                    grace_active = True
                    if on_wall_exceeded:
                        on_wall_exceeded()
                    remaining = min(remaining, wake_grace)
                    deadline = now + remaining
                    if remaining <= 0:
                        raise WallClockTimeoutError
            until_poll = min(interval, remaining)
            if not grace_active and wall_elapsed < wall_timeout:
                until_poll = min(until_poll, wall_timeout - wall_elapsed)
            await asyncio.wait({task}, timeout=until_poll)
        return task.result()
    except BaseException:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise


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
_extract_response_schema_info = _bridge_schema._extract_response_schema_info
_is_truncated_prompt_refusal = _bridge_schema._is_truncated_prompt_refusal
_looks_like_truncated_json = _bridge_schema._looks_like_truncated_json
_serialized_schema_bytes = _bridge_schema._serialized_schema_bytes
auto_fix_json_syntax = _bridge_schema.auto_fix_json_syntax
build_agent_prompt = _bridge_schema.build_agent_prompt
extract_json_object = _bridge_schema.extract_json_object
format_json_decode_error = _bridge_schema.format_json_decode_error
inline_schema_for_native_finish = _bridge_schema.inline_schema_for_native_finish
is_ipa_only_translation_unit = _bridge_schema.is_ipa_only_translation_unit
passes_repair_text_guard = _bridge_schema.passes_repair_text_guard
unit_requires_pro_tier = _bridge_schema.unit_requires_pro_tier
validate_json_schema = _bridge_schema.validate_json_schema


MODEL_TIER_MAP: dict[str, str] = {
    "subagent-flash-lite": "flash_lite",
    "subagent-flash": "flash",
    "subagent-pro": "pro",
    "subagent-inherit": "inherit",
}
_MODEL_PATHS = ("/models", "/v1/models")
_COMPLETION_PATHS = ("/chat/completions", "/v1/chat/completions")
VALID_TIERS: frozenset[str] = frozenset({"flash_lite", "flash", "pro", "inherit"})
VALID_REPAIR_TIERS: frozenset[str] = VALID_TIERS | frozenset({"same"})
PROMPT_WARN_BYTES = 105_000
PROMPT_TRUNCATION_RISK_BYTES = 112_000
PROMPT_HARD_LIMIT_BYTES = 118_000


class BadRequestError(Exception):
    """Raised when an incoming HTTP request or JSON payload is invalid (HTTP 400)."""


class ContextLengthExceededError(BadRequestError):
    """Raised when a prompt exceeds the byte limit or is truncated by the runtime (HTTP 400)."""

    error_code: str = "context_length_exceeded"


class SubagentTimeoutError(Exception):
    """Raised when a subagent call exceeds the configured timeout budget (HTTP 503)."""

    error_code: str = "subagent_timeout"


class NativeSchemaRejectedError(Exception):
    """The Codex provider explicitly rejected the native schema."""


class _UnauthorizedError(Exception):
    """Missing or invalid bridge credentials."""


class _EmptyConnectionError(Exception):
    """Raised when a client disconnects before sending any HTTP bytes."""


def parse_bool(value: Any, default: bool = False) -> bool:
    """Parse booleans strictly from bool/int/string values."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "on", "y"}:
            return True
        if norm in {"false", "0", "no", "off", "n", ""}:
            return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def tier_to_model_name(tier: Any) -> str:
    norm = str(tier or "pro").strip().lower()
    if norm not in VALID_TIERS:
        raise ValueError(f"Unsupported agent tier {tier!r}; expected one of {sorted(VALID_TIERS)}")
    return f"subagent-{norm.replace('_', '-')}"


def parse_repair_tier(value: Any, default: str = "flash") -> str:
    """Validate and normalize `repair_tier` (valid agent tier or `'same'`)."""
    raw = default if value is None else value
    norm = str(raw).strip().lower()
    if norm not in VALID_REPAIR_TIERS:
        raise ValueError(
            f"Unsupported repair_tier={value!r}; expected one of {sorted(VALID_REPAIR_TIERS)}"
        )
    return norm


def compute_max_in_flight(metrics: Sequence[Mapping[str, Any]]) -> int:
    """Restore peak concurrent in-flight calls from persisted `in_flight_at_start` records."""
    peak = 0
    for entry in metrics:
        if not isinstance(entry, Mapping):
            continue
        raw = entry.get("in_flight_at_start")
        if isinstance(raw, int) and not isinstance(raw, bool):
            peak = max(peak, raw)
        elif isinstance(raw, str):
            raw_s = raw.strip()
            if raw_s.isascii() and raw_s.isdigit():
                peak = max(peak, int(raw_s))
    return peak


def compute_stage_summary(
    metrics: Sequence[Mapping[str, Any]],
    *,
    timeout_seconds: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate call count, avg/p95/max latency, ok count, repairs, and near-timeouts by `schema_name`."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for entry in metrics:
        if not isinstance(entry, Mapping):
            continue
        stage = str(entry.get("schema_name") or "unknown")
        grouped.setdefault(stage, []).append(entry)

    near_timeout_threshold: float | None = None
    if timeout_seconds is not None and math.isfinite(timeout_seconds) and timeout_seconds > 0:
        near_timeout_threshold = 0.75 * float(timeout_seconds)

    summary: dict[str, dict[str, Any]] = {}
    for stage in sorted(grouped):
        rows = grouped[stage]
        durations: list[float] = []
        ok_count = 0
        repairs_total = 0
        near_timeout_calls = 0
        for row in rows:
            if row.get("status") == "ok":
                ok_count += 1
            repairs_total += int(row.get("bridge_repairs", 0) or 0)
            raw_elapsed = row.get("elapsed_seconds")
            if isinstance(raw_elapsed, (int, float)) and not isinstance(raw_elapsed, bool):
                val = float(raw_elapsed)
                if math.isfinite(val) and val >= 0.0:
                    durations.append(val)
                    if near_timeout_threshold is not None and val > near_timeout_threshold:
                        near_timeout_calls += 1

        if durations:
            durations.sort()
            avg_elapsed = round(sum(durations) / len(durations), 2)
            p95_idx = min(len(durations) - 1, max(0, math.ceil(0.95 * len(durations)) - 1))
            p95_elapsed = round(durations[p95_idx], 2)
            max_elapsed = round(durations[-1], 2)
        else:
            avg_elapsed = 0.0
            p95_elapsed = 0.0
            max_elapsed = 0.0

        summary[stage] = {
            "calls": len(rows),
            "ok": ok_count,
            "repairs": repairs_total,
            "near_timeout_calls": near_timeout_calls,
            "avg_elapsed_seconds": avg_elapsed,
            "p95_elapsed_seconds": p95_elapsed,
            "max_elapsed_seconds": max_elapsed,
        }
    return summary


def write_json_atomic(path: Path, data: Any) -> None:
    """Atomically write JSON to `path` via a temp file in the same directory and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def append_jsonl_line(path: Path, record: Mapping[str, Any]) -> None:
    """Append a single compact JSON line to `path` in O(1) time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()


def load_existing_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    """Load finalized `.json` metrics and merge any uncommitted `.jsonl` rows by `call_id`."""
    merged: list[dict[str, Any]] = []
    index_by_call_id: dict[int, int] = {}

    def _ingest(item: Any) -> None:
        if not isinstance(item, dict):
            return
        raw_cid = item.get("call_id")
        cid: int | None = None
        if isinstance(raw_cid, int) and not isinstance(raw_cid, bool):
            cid = raw_cid
        elif isinstance(raw_cid, str) and raw_cid.isdigit():
            cid = int(raw_cid)
        if cid is not None:
            if cid in index_by_call_id:
                merged[index_by_call_id[cid]] = item
            else:
                index_by_call_id[cid] = len(merged)
                merged.append(item)
        else:
            merged.append(item)

    if metrics_path.is_file():
        try:
            loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                for entry in loaded:
                    _ingest(entry)
        except (OSError, json.JSONDecodeError):
            pass

    jsonl_path = metrics_path.with_suffix(".jsonl")
    if jsonl_path.is_file():
        try:
            with jsonl_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        entry = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    _ingest(entry)
        except OSError:
            pass

    return merged


async def read_http_request(
    reader: asyncio.StreamReader,
    *,
    api_key: str | None = None,
) -> tuple[str, str, dict[str, str], bytes]:
    """Read and parse a single HTTP/1.1 request, raising `BadRequestError` on malformed input."""
    try:
        header_bytes = await reader.readuntil(b"\r\n\r\n")
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            raise _EmptyConnectionError() from exc
        raise BadRequestError("Incomplete HTTP headers") from exc
    except asyncio.LimitOverrunError as exc:
        raise BadRequestError("HTTP headers exceed buffer limit") from exc

    header_text = header_bytes.decode("iso-8859-1")
    lines = header_text.split("\r\n")
    request_line = lines[0].strip()
    parts = request_line.split(" ")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise BadRequestError("Malformed HTTP request line")
    method = parts[0].upper()
    path = urlsplit(parts[1]).path.rstrip("/")

    headers: dict[str, str] = {}
    authorization: list[str] = []
    for line in lines[1:]:
        if not line:
            continue
        if ":" not in line:
            raise BadRequestError("Malformed HTTP header line")
        k, v = line.split(":", 1)
        name = k.strip().lower()
        if name == "authorization":
            authorization.append(v)
        else:
            headers[name] = v.strip()

    if not ((method == "GET" and path in _MODEL_PATHS)
            or (method == "POST" and path in _COMPLETION_PATHS)):
        return method, path, headers, b""
    if api_key is not None:
        parts = authorization[0].split() if len(authorization) == 1 and authorization[0].isascii() else []
        if len(parts) != 2 or parts[0].lower() != "bearer" or not secrets.compare_digest(parts[1], api_key):
            raise _UnauthorizedError

    if headers.get("transfer-encoding", "").lower() == "chunked":
        chunks: list[bytes] = []
        while True:
            size_line = await reader.readline()
            if not size_line:
                raise BadRequestError("Unexpected EOF in chunked request body")
            try:
                size = int(size_line.strip().split(b";", 1)[0], 16)
            except ValueError as exc:
                raise BadRequestError("Invalid chunk size in chunked request body") from exc
            if size < 0:
                raise BadRequestError("Negative chunk size in chunked request body")
            if size == 0:
                await reader.readline()
                break
            try:
                chunk = await reader.readexactly(size)
                await reader.readexactly(2)
            except asyncio.IncompleteReadError as exc:
                raise BadRequestError("Truncated chunked request body") from exc
            chunks.append(chunk)
        body_bytes = b"".join(chunks)
    else:
        raw_length = headers.get("content-length", "0")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise BadRequestError("Invalid Content-Length") from exc
        if length < 0:
            raise BadRequestError(f"Negative Content-Length: {length}")
        try:
            body_bytes = await reader.readexactly(length) if length > 0 else b""
        except asyncio.IncompleteReadError as exc:
            raise BadRequestError("Truncated HTTP request body") from exc

    return method, path, headers, body_bytes


async def send_http_json(
    writer: asyncio.StreamWriter,
    status_code: int,
    reason: str,
    payload: Mapping[str, Any],
    *,
    authenticate: bool = False,
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    challenge = "WWW-Authenticate: Bearer\r\n" if authenticate else ""
    header = (
        f"HTTP/1.1 {status_code} {reason}\r\n"
        f"Content-Type: application/json; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n"
        f"{challenge}"
        f"\r\n"
    ).encode("ascii")
    writer.write(header + body)
    await writer.drain()


class SubagentBridgeServer:
    """In-process OpenAI-compatible HTTP bridge backed by workflow subagents."""

    def __init__(
        self,
        *,
        agent_fn: Callable[..., Any],
        log_fn: Callable[[str], None],
        metrics_path: Path,
        api_key: str | None = None,
        default_model: str = "subagent-pro",
        timeout_seconds: float = 600.0,
        mono_clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = continuous_monotonic,
        wake_grace_seconds: float | None = None,
        poll_interval: float | None = None,
        initial_metrics: list[dict[str, Any]] | None = None,
        hard_prompt_limit_bytes: int | None = PROMPT_HARD_LIMIT_BYTES,
        correction_review_tier: str | None = None,
        illustration_extract_tier: str | None = None,
        illustration_alias_tier: str | None = None,
        illustration_design_tier: str | None = None,
        illustration_candidates_tier: str | None = None,
        illustration_selection_tier: str | None = None,
        illustration_prompt_tier: str | None = None,
        repair_tier: str = "flash",
        native_schema: bool = True,
        smart_processing_tier: bool = False,
        route_ipa_only_to_flash: bool = True,
        codex_model_for_tier: Callable[[str], str | None] | None = None,
    ) -> None:
        self.timeout_seconds = float(timeout_seconds)
        self.agent_fn = agent_fn
        self.api_key = api_key
        self.mono_clock = mono_clock
        self.wall_clock = wall_clock
        self.wake_grace = (
            min(60.0, self.timeout_seconds * 0.25)
            if wake_grace_seconds is None else wake_grace_seconds
        )
        self.poll_interval = poll_interval
        self.in_flight_calls: dict[int, dict[str, Any]] = {}
        self.log_fn = log_fn
        self.metrics_path = metrics_path
        self.metrics_jsonl_path = metrics_path.with_suffix(".jsonl")
        self.default_model = default_model
        parsed_hard_limit = None if hard_prompt_limit_bytes is None else int(hard_prompt_limit_bytes)
        self.hard_prompt_limit_bytes = (
            parsed_hard_limit if parsed_hard_limit is not None and parsed_hard_limit > 0 else None
        )

        def _parse_override_tier(value: str | None) -> str | None:
            if value is not None and str(value).strip() != "":
                norm = str(value).strip().lower()
                tier_to_model_name(norm)
                return norm
            return None

        self.correction_review_tier: str | None = _parse_override_tier(correction_review_tier)
        self.illustration_extract_tier: str | None = _parse_override_tier(
            illustration_extract_tier
        )
        self.illustration_alias_tier: str | None = _parse_override_tier(illustration_alias_tier)
        self.illustration_design_tier: str | None = _parse_override_tier(illustration_design_tier)
        self.illustration_candidates_tier: str | None = _parse_override_tier(
            illustration_candidates_tier
        )
        self.illustration_selection_tier: str | None = _parse_override_tier(
            illustration_selection_tier
        )
        self.illustration_prompt_tier: str | None = _parse_override_tier(illustration_prompt_tier)
        self.repair_tier: str = parse_repair_tier(repair_tier)
        self.native_schema: bool = parse_bool(native_schema, True)
        self.smart_processing_tier: bool = parse_bool(smart_processing_tier, False)
        self.route_ipa_only_to_flash: bool = parse_bool(route_ipa_only_to_flash, True)
        self.codex_model_for_tier = codex_model_for_tier
        self._disabled_native_schemas: set[str | tuple[str, str | None]] = set()
        self.metrics: list[dict[str, Any]] = list(initial_metrics or [])
        self.call_counter: int = max(
            (int(m.get("call_id", 0)) for m in self.metrics if isinstance(m, dict)),
            default=0,
        )
        self.active_tasks: set[asyncio.Task[Any]] = set()
        self.in_flight: int = 0
        self.max_in_flight: int = compute_max_in_flight(self.metrics)
        self.server: asyncio.AbstractServer | None = None
        self.actual_port: int | None = None

    def reset_metrics(self) -> None:
        self.metrics.clear()
        self.call_counter = 0
        self.max_in_flight = self.in_flight
        self.metrics_path.unlink(missing_ok=True)
        self.metrics_jsonl_path.unlink(missing_ok=True)

    def stage_summary(self) -> dict[str, dict[str, Any]]:
        """Return per-`schema_name` call counts, near-timeout counts, and avg/p95/max latencies."""
        return compute_stage_summary(self.metrics, timeout_seconds=self.timeout_seconds)

    def flush_metrics(self) -> None:
        """Atomically write the finalized `bridge_metrics.json` snapshot."""
        write_json_atomic(self.metrics_path, self.metrics)

    def _compute_repair_budget(self, t0: float) -> tuple[float, float, float]:
        """Compute `(safety_margin, min_repair_budget, deadline)` relative to `timeout_seconds`."""
        safety_margin = min(15.0, self.timeout_seconds * 0.1)
        min_repair_budget = min(30.0, self.timeout_seconds * 0.25)
        if self.timeout_seconds >= 1.0:
            effective_budget = max(1.0, self.timeout_seconds - safety_margin)
        else:
            effective_budget = max(0.01, self.timeout_seconds - safety_margin)
        deadline = t0 + effective_budget
        return safety_margin, min_repair_budget, deadline

    async def _await_deadline(
        self, coro: Coroutine[Any, Any, Any], deadline: float, wall_deadline: float,
    ) -> Any:
        # Anchor both remaining budgets to the readings used to calculate them.
        start_mono, start_wall = self.mono_clock(), self.wall_clock()
        return await await_with_wall_clock_timeout(
            coro, mono_timeout=deadline - start_mono, wall_timeout=wall_deadline - start_wall,
            _started_at=(start_mono, start_wall),
            wake_grace=self.wake_grace, mono_clock=self.mono_clock, wall_clock=self.wall_clock,
            poll_interval=self.poll_interval,
        )

    def _record_metric(
        self,
        *,
        cid: int,
        schema_name: str,
        req_model: str,
        tier: str,
        prompt_chars: int,
        prompt_bytes: int,
        truncation_risk: bool,
        response_chars: int,
        repairs: int,
        repair_errors: Sequence[str],
        elapsed: float,
        status: str,
        t0_wall: float | None = None,
        timeout_reason: str | None = None,
        correlation: Mapping[str, str] | None = None,
        auto_fixed_json: bool = False,
        started_at: str | None = None,
        completed_at: str | None = None,
        in_flight_at_start: int = 0,
        native_schema_used: bool = False,
        schema_bytes: int = 0,
    ) -> None:
        record: dict[str, Any] = {
            "call_id": cid,
            "schema_name": schema_name,
            "requested_model": req_model,
            "agent_tier": tier,
            "prompt_chars": prompt_chars,
            "prompt_bytes": prompt_bytes,
            "truncation_risk": truncation_risk,
            "response_chars": response_chars,
            "bridge_repairs": repairs,
            "repair_errors": list(repair_errors),
            "auto_fixed_json": bool(auto_fixed_json),
            "elapsed_seconds": elapsed,
            "wall_elapsed_seconds": elapsed if t0_wall is None else round(self.wall_clock() - t0_wall, 2),
            "status": status,
            "started_at": started_at,
            "completed_at": completed_at,
            "in_flight_at_start": int(in_flight_at_start),
            "native_schema_used": bool(native_schema_used),
            "schema_bytes": int(schema_bytes),
        }
        if self.codex_model_for_tier is not None:
            record["backend"] = "codex"
            record["codex_model"] = self.codex_model_for_tier(tier)
        if timeout_reason:
            record["timeout_reason"] = timeout_reason
        if correlation:
            for key, value in correlation.items():
                if value:
                    record[key] = value
        self.metrics.append(record)
        append_jsonl_line(self.metrics_jsonl_path, record)

    @staticmethod
    def _build_completion_response(
        cid: int,
        req_model: str,
        prompt: str,
        content_str: str,
    ) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-subagent-{cid}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content_str},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": max(1, len(prompt) // 4),
                "completion_tokens": max(1, len(content_str) // 4),
                "total_tokens": max(2, (len(prompt) + len(content_str)) // 4),
            },
        }

    async def handle_completion(
        self,
        body: Mapping[str, Any],
        *,
        request_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        self.in_flight += 1
        in_flight_at_start = self.in_flight
        if self.in_flight > self.max_in_flight:
            self.max_in_flight = self.in_flight

        cid: int | None = None
        worker: Any = None
        try:
            self.call_counter += 1
            cid = self.call_counter

            correlation: dict[str, str] = {}
            if request_headers:
                for hdr, key in (
                    ("x-linguary-attempt-id", "attempt_id"),
                    ("x-linguary-scope-id", "scope_id"),
                    ("x-linguary-stage", "stage"),
                ):
                    val = request_headers.get(hdr)
                    if val:
                        correlation[key] = str(val)

            req_model = str(body.get("model") or self.default_model)
            if req_model in MODEL_TIER_MAP:
                tier = MODEL_TIER_MAP[req_model]
            else:
                self.log_fn(
                    f"[bridge #{cid}] WARNING: unknown model {req_model!r}; falling back to tier 'pro'"
                )
                tier = "pro"

            schema_name, schema_obj, expect_json = _extract_response_schema_info(body)

            # Tier routing overrides (backward-compatible proxy fallback when Linguary
            # sends a coarse model; response["model"] stays req_model for provenance).
            stage_override = {
                "chapter_correction_review": self.correction_review_tier,
                "illustration_extract": self.illustration_extract_tier,
                "illustration_alias": self.illustration_alias_tier,
                "illustration_design": self.illustration_design_tier,
                "illustration_candidates": self.illustration_candidates_tier,
                "illustration_selection": self.illustration_selection_tier,
                "illustration_prompt": self.illustration_prompt_tier,
            }.get(schema_name)
            if stage_override:
                tier = stage_override
            elif expect_json and tier == "pro":
                if self.route_ipa_only_to_flash and is_ipa_only_translation_unit(body, schema_obj):
                    tier = "flash"
                elif (
                    self.smart_processing_tier
                    and schema_name == "translation_result"
                    and not unit_requires_pro_tier(body)
                ):
                    tier = "flash"

            schema_key: str | tuple[str, str | None] = schema_name
            if self.codex_model_for_tier is not None:
                schema_key = (schema_name, self.codex_model_for_tier(tier))
            inlined_schema: dict[str, Any] | None = None
            if (
                self.native_schema
                and expect_json
                and isinstance(schema_obj, dict)
                and schema_key not in self._disabled_native_schemas
            ):
                try:
                    inlined_schema = inline_schema_for_native_finish(schema_obj)
                except ValueError as exc:
                    self.log_fn(
                        f"[bridge #{cid}] using text schema for {schema_name} "
                        f"(inline failed: {exc})"
                    )
                    if self.codex_model_for_tier is None:
                        self._disabled_native_schemas.add(schema_key)
            use_native = inlined_schema is not None
            schema_bytes = (
                _serialized_schema_bytes(inlined_schema)
                if use_native
                else (_serialized_schema_bytes(schema_obj) if expect_json else 0)
            )

            prompt, schema_name, schema_obj, expect_json = build_agent_prompt(
                body, include_schema_in_prompt=not use_native
            )
            prompt_bytes = len(prompt.encode("utf-8"))
            truncation_risk = prompt_bytes >= PROMPT_TRUNCATION_RISK_BYTES
            started_at = datetime.now(timezone.utc).isoformat()
            t0 = self.mono_clock()
            _, min_repair_budget, deadline = self._compute_repair_budget(t0)
            t0_wall = self.wall_clock()
            wall_deadline = t0_wall + (deadline - t0)
            self.in_flight_calls[cid] = {"schema": schema_name, "start_wall": t0_wall}

            def wall_suffix(elapsed: float) -> str:
                wall = round(self.wall_clock() - t0_wall, 2)
                return f" (wall={wall}s)" if wall - elapsed >= 5 else ""

            repairs = 0
            repair_errors: list[str] = []
            auto_fixed_json = False

            self.log_fn(
                f"[bridge #{cid}] -> {schema_name} model={req_model} (tier={tier}) "
                f"expect_json={expect_json} native_schema={use_native} "
                f"prompt_chars={len(prompt)} prompt_bytes={prompt_bytes}"
            )
            if prompt_bytes >= PROMPT_WARN_BYTES:
                self.log_fn(
                    f"[bridge #{cid}] WARNING: large prompt ({prompt_bytes} bytes UTF-8, "
                    f"warn={PROMPT_WARN_BYTES}, truncation_risk={truncation_risk})"
                )

            try:
                if (
                    self.hard_prompt_limit_bytes is not None
                    and prompt_bytes > self.hard_prompt_limit_bytes
                ):
                    raise ContextLengthExceededError(
                        f"prompt_bytes={prompt_bytes} exceeds hard limit {self.hard_prompt_limit_bytes}"
                    )

                worker = self.agent_fn(
                    role=f"LLM #{cid}: {schema_name} ({tier})",
                    type_name="linguary-llm",
                    model=tier,
                )

                if use_native:
                    try:
                        raw = await self._await_deadline(
                            worker(prompt, schema=inlined_schema),
                            deadline, wall_deadline,
                        )
                    except (
                        TimeoutError,
                        asyncio.TimeoutError,
                        asyncio.CancelledError,
                        ContextLengthExceededError,
                    ):
                        raise
                    except Exception as native_exc:
                        if self.codex_model_for_tier is not None and not isinstance(
                            native_exc, NativeSchemaRejectedError
                        ):
                            raise
                        self.log_fn(
                            f"[bridge #{cid}] native_schema rejected for {schema_name} "
                            f"({type(native_exc).__name__}: {native_exc}); "
                            "falling back to string schema"
                        )
                        self._disabled_native_schemas.add(schema_key)
                        use_native = False
                        inlined_schema = None
                        del worker
                        worker = None

                        prompt, schema_name, schema_obj, expect_json = build_agent_prompt(
                            body, include_schema_in_prompt=True
                        )
                        schema_bytes = _serialized_schema_bytes(schema_obj) if expect_json else 0
                        prompt_bytes = len(prompt.encode("utf-8"))
                        truncation_risk = prompt_bytes >= PROMPT_TRUNCATION_RISK_BYTES
                        if (
                            self.hard_prompt_limit_bytes is not None
                            and prompt_bytes > self.hard_prompt_limit_bytes
                        ):
                            raise ContextLengthExceededError(
                                f"prompt_bytes={prompt_bytes} exceeds hard limit "
                                f"{self.hard_prompt_limit_bytes}"
                            ) from native_exc
                        if deadline - self.mono_clock() <= 0.01:
                            raise TimeoutError(
                                "Deadline exhausted during native_schema fallback"
                            ) from native_exc
                        if wall_deadline - self.wall_clock() <= 0.01:
                            raise WallClockTimeoutError from native_exc
                        worker = self.agent_fn(
                            role=f"LLM #{cid}: {schema_name} ({tier})",
                            type_name="linguary-llm",
                            model=tier,
                        )
                        raw = await self._await_deadline(
                            worker(prompt, schema={"type": "string"}),
                            deadline, wall_deadline,
                        )
                else:
                    raw = await self._await_deadline(
                        worker(prompt, schema={"type": "string"}),
                        deadline, wall_deadline,
                    )

                if _is_truncated_prompt_refusal(raw):
                    raise ContextLengthExceededError(
                        f"Subagent reported truncated prompt (prompt_bytes={prompt_bytes}): "
                        f"{str(raw).strip()[:200]}"
                    )

                if not expect_json:
                    content_str = "" if raw is None else str(raw)
                    elapsed = round(self.mono_clock() - t0, 2)
                    self._record_metric(
                        t0_wall=t0_wall,
                        cid=cid,
                        schema_name=schema_name,
                        req_model=req_model,
                        tier=tier,
                        prompt_chars=len(prompt),
                        prompt_bytes=prompt_bytes,
                        truncation_risk=truncation_risk,
                        response_chars=len(content_str),
                        repairs=0,
                        repair_errors=repair_errors,
                        elapsed=elapsed,
                        status="ok",
                        correlation=correlation,
                        started_at=started_at,
                        completed_at=datetime.now(timezone.utc).isoformat(),
                        in_flight_at_start=in_flight_at_start,
                        native_schema_used=use_native,
                        schema_bytes=schema_bytes,
                    )
                    self.log_fn(
                        f"[bridge #{cid}] <- OK (plain) in {elapsed}s{wall_suffix(elapsed)} resp_chars={len(content_str)}"
                    )
                    return self._build_completion_response(cid, req_model, prompt, content_str)

                content_str: str | None = None
                last_err: str | None = None
                tried_lightweight_repair = False
                for attempt in range(3):
                    if attempt > 0 and _is_truncated_prompt_refusal(raw):
                        raise ContextLengthExceededError(
                            f"Subagent reported truncated prompt on repair #{attempt} "
                            f"(prompt_bytes={prompt_bytes}): {str(raw).strip()[:200]}"
                        )
                    decode_exc: json.JSONDecodeError | None = None
                    try:
                        syntax_auto_fixed = False
                        if isinstance(raw, dict):
                            parsed = raw
                        elif isinstance(raw, str):
                            try:
                                parsed = extract_json_object(raw)
                            except json.JSONDecodeError:
                                # Stage 1: Deterministic stdlib auto-fixer (<1 ms, 0 LLM calls)
                                fixed_text = auto_fix_json_syntax(raw)
                                if fixed_text is None:
                                    raise
                                parsed = json.loads(fixed_text)
                                raw = fixed_text
                                syntax_auto_fixed = True
                        else:
                            raise TypeError(
                                f"Expected dict or string response from subagent, got {type(raw).__name__}"
                            )
                        schema_errors = (
                            validate_json_schema(parsed, schema_obj, schema_obj)
                            if isinstance(schema_obj, dict)
                            else []
                        )
                        if not schema_errors:
                            content_str = json.dumps(parsed, ensure_ascii=False, allow_nan=False)
                            last_err = None
                            if syntax_auto_fixed:
                                auto_fixed_json = True
                            break
                        last_err = "; ".join(schema_errors)
                    except json.JSONDecodeError as exc:
                        decode_exc = exc
                        last_err = format_json_decode_error(raw if isinstance(raw, str) else "", exc)
                    except Exception as exc:
                        last_err = f"JSON validation error: {exc}"

                    if last_err is not None:
                        repair_errors.append(last_err[:500])

                    if attempt < 2:
                        remaining = min(deadline - self.mono_clock(), wall_deadline - self.wall_clock())
                        if remaining < min_repair_budget:
                            self.log_fn(
                                f"[bridge #{cid}] skipping local schema repair #{repairs + 1}: "
                                f"remaining={remaining:.2f}s < min_repair_budget={min_repair_budget:.2f}s"
                            )
                            break

                        # Stage 2: Lightweight JSON syntax repair on `repair_tier` with diff-guard
                        if (
                            not tried_lightweight_repair
                            and decode_exc is not None
                            and isinstance(raw, str)
                            and tier == "pro"
                            and self.repair_tier != "same"
                            and self.repair_tier != tier
                            and not _looks_like_truncated_json(raw, decode_exc, schema_obj)
                        ):
                            tried_lightweight_repair = True
                            repairs += 1
                            self.log_fn(
                                f"[bridge #{cid}] lightweight JSON syntax repair #{repairs} "
                                f"on tier={self.repair_tier}: {last_err[:300]}"
                            )
                            repair_worker = self.agent_fn(
                                role=f"LLM #{cid}: {schema_name} repair ({self.repair_tier})",
                                type_name="linguary-llm",
                                model=self.repair_tier,
                            )
                            repaired_raw: Any = None
                            try:
                                flash_prompt = (
                                    "Fix ONLY the JSON syntax error in the JSON object below.\n"
                                    "CRITICAL RULES:\n"
                                    "- Do NOT rewrite, shorten, translate, or alter any prose text, "
                                    "HTML tags (<i>, </i>), footnote markers ([^...]), or guillemets (« »).\n"
                                    "- Return ONLY a single valid raw JSON object matching the schema, "
                                    "with no markdown fences or extra text.\n\n"
                                    f"{last_err}\n\n"
                                    "=== BROKEN JSON ===\n"
                                    f"{raw}"
                                )
                                repaired_raw = await self._await_deadline(
                                    repair_worker(flash_prompt, schema={"type": "string"}),
                                    deadline, wall_deadline,
                                )
                            except (TimeoutError, asyncio.TimeoutError, asyncio.CancelledError):
                                raise
                            except Exception as repair_exc:
                                self.log_fn(
                                    f"[bridge #{cid}] lightweight repair worker failed "
                                    f"({type(repair_exc).__name__}: {repair_exc}); falling back"
                                )
                                repaired_raw = None
                            finally:
                                del repair_worker

                            candidate_str: str | None = None
                            if isinstance(repaired_raw, dict):
                                cand_errors = (
                                    validate_json_schema(repaired_raw, schema_obj, schema_obj)
                                    if isinstance(schema_obj, dict)
                                    else []
                                )
                                if not cand_errors:
                                    with contextlib.suppress(ValueError, TypeError):
                                        candidate_str = json.dumps(
                                            repaired_raw, ensure_ascii=False, allow_nan=False
                                        )
                            elif isinstance(repaired_raw, str):
                                cand_parsed: Any = None
                                try:
                                    cand_parsed = extract_json_object(repaired_raw)
                                except json.JSONDecodeError:
                                    cand_fixed = auto_fix_json_syntax(repaired_raw)
                                    if cand_fixed is not None:
                                        cand_parsed = json.loads(cand_fixed)
                                if cand_parsed is not None:
                                    cand_errors = (
                                        validate_json_schema(cand_parsed, schema_obj, schema_obj)
                                        if isinstance(schema_obj, dict)
                                        else []
                                    )
                                    if not cand_errors:
                                        with contextlib.suppress(ValueError, TypeError):
                                            candidate_str = json.dumps(
                                                cand_parsed, ensure_ascii=False, allow_nan=False
                                            )

                            if candidate_str is not None and passes_repair_text_guard(
                                raw, candidate_str
                            ):
                                content_str = candidate_str
                                last_err = None
                                break

                            self.log_fn(
                                f"[bridge #{cid}] lightweight repair on tier={self.repair_tier} "
                                f"rejected (diff-guard or invalid); falling back to original worker ({tier})"
                            )
                            repair_errors.append(
                                f"lightweight repair ({self.repair_tier}) rejected by diff-guard or schema"
                            )
                            remaining = min(deadline - self.mono_clock(), wall_deadline - self.wall_clock())
                            if remaining < min_repair_budget:
                                self.log_fn(
                                    f"[bridge #{cid}] skipping fallback repair on {tier}: "
                                    f"remaining={remaining:.2f}s < min_repair_budget={min_repair_budget:.2f}s"
                                )
                                break

                        # Stage 3: Stateful repair in original `worker`
                        repairs += 1
                        self.log_fn(
                            f"[bridge #{cid}] local schema repair #{repairs}: {last_err[:300]}"
                        )
                        raw_context = (
                            json.dumps(raw, ensure_ascii=False)
                            if isinstance(raw, dict)
                            else None
                        )
                        repair_prompt = (
                            f"Your previous JSON response failed validation:\n{last_err}\n\n"
                            + (
                                f"Previous response JSON:\n{raw_context}\n\n"
                                if raw_context is not None
                                else ""
                            )
                            + "Fix EVERY listed error and return ONLY a single valid raw JSON object matching "
                            "the required JSON schema, with no markdown fences or extra text."
                        )
                        repair_schema = (
                            inlined_schema
                            if (use_native and inlined_schema is not None)
                            else {"type": "string"}
                        )
                        try:
                            raw = await self._await_deadline(
                                worker(repair_prompt, schema=repair_schema),
                                deadline, wall_deadline,
                            )
                        except NativeSchemaRejectedError as exc:
                            self._disabled_native_schemas.add(schema_key)
                            self.log_fn(f"[bridge #{cid}] native schema repair rejected: {exc}")
                            repair_errors.append(str(exc))
                            break

                if last_err is not None:
                    passthrough_str: str | None = None
                    if isinstance(raw, dict):
                        passthrough_str = json.dumps(raw, ensure_ascii=False)
                    elif isinstance(raw, str) and bool(raw.strip()):
                        passthrough_str = raw
                    if passthrough_str is not None:
                        elapsed = round(self.mono_clock() - t0, 2)
                        self._record_metric(
                            t0_wall=t0_wall,
                            cid=cid,
                            schema_name=schema_name,
                            req_model=req_model,
                            tier=tier,
                            prompt_chars=len(prompt),
                            prompt_bytes=prompt_bytes,
                            truncation_risk=truncation_risk,
                            response_chars=len(passthrough_str),
                            repairs=repairs,
                            repair_errors=repair_errors,
                            elapsed=elapsed,
                            status="raw_passthrough",
                            correlation=correlation,
                            started_at=started_at,
                            completed_at=datetime.now(timezone.utc).isoformat(),
                            in_flight_at_start=in_flight_at_start,
                            native_schema_used=use_native,
                            schema_bytes=schema_bytes,
                        )
                        self.log_fn(
                            f"[bridge #{cid}] <- RAW_PASSTHROUGH in {elapsed}s "
                            f"resp_chars={len(passthrough_str)} repairs={repairs}: {last_err[:200]}"
                        )
                        return self._build_completion_response(cid, req_model, prompt, passthrough_str)
                    raise ValueError(
                        f"Bridge failed to obtain schema-valid JSON after repairs: {last_err}"
                    )

                assert content_str is not None
                elapsed = round(self.mono_clock() - t0, 2)
                self._record_metric(
                    t0_wall=t0_wall,
                    cid=cid,
                    schema_name=schema_name,
                    req_model=req_model,
                    tier=tier,
                    prompt_chars=len(prompt),
                    prompt_bytes=prompt_bytes,
                    truncation_risk=truncation_risk,
                    response_chars=len(content_str),
                    repairs=repairs,
                    repair_errors=repair_errors,
                    elapsed=elapsed,
                    status="ok",
                    correlation=correlation,
                    auto_fixed_json=auto_fixed_json,
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    in_flight_at_start=in_flight_at_start,
                    native_schema_used=use_native,
                    schema_bytes=schema_bytes,
                )
                self.log_fn(
                    f"[bridge #{cid}] <- OK in {elapsed}s{wall_suffix(elapsed)} resp_chars={len(content_str)} "
                    f"repairs={repairs}" + (" (auto_fixed_json)" if auto_fixed_json else "")
                )
                return self._build_completion_response(cid, req_model, prompt, content_str)
            except ContextLengthExceededError as exc:
                elapsed = round(self.mono_clock() - t0, 2)
                self._record_metric(
                    t0_wall=t0_wall,
                    cid=cid,
                    schema_name=schema_name,
                    req_model=req_model,
                    tier=tier,
                    prompt_chars=len(prompt),
                    prompt_bytes=prompt_bytes,
                    truncation_risk=True,
                    response_chars=0,
                    repairs=repairs,
                    repair_errors=repair_errors,
                    elapsed=elapsed,
                    status="context_length_exceeded",
                    correlation=correlation,
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    in_flight_at_start=in_flight_at_start,
                    native_schema_used=use_native,
                    schema_bytes=schema_bytes,
                )
                self.log_fn(f"[bridge #{cid}] <- 400 CONTEXT_LENGTH_EXCEEDED in {elapsed}s: {exc}")
                raise
            except (TimeoutError, asyncio.TimeoutError) as exc:
                elapsed = round(self.mono_clock() - t0, 2)
                msg = (
                    f"Subagent call timed out after {elapsed:.1f}s "
                    f"(budget={self.timeout_seconds:.0f}s, schema={schema_name}, "
                    f"tier={tier}, prompt_bytes={prompt_bytes}, repairs={repairs})"
                )
                self._record_metric(
                    t0_wall=t0_wall,
                    cid=cid,
                    schema_name=schema_name,
                    req_model=req_model,
                    tier=tier,
                    prompt_chars=len(prompt),
                    prompt_bytes=prompt_bytes,
                    truncation_risk=truncation_risk,
                    response_chars=0,
                    repairs=repairs,
                    repair_errors=repair_errors,
                    elapsed=elapsed,
                    status="timeout",
                    timeout_reason="wall_clock_timeout" if isinstance(exc, WallClockTimeoutError) else "mono_timeout",
                    correlation=correlation,
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    in_flight_at_start=in_flight_at_start,
                    native_schema_used=use_native,
                    schema_bytes=schema_bytes,
                )
                self.log_fn(f"[bridge #{cid}] <- 503 TIMEOUT in {elapsed}s{wall_suffix(elapsed)}: {msg}")
                raise SubagentTimeoutError(msg) from exc
            except Exception as exc:
                elapsed = round(self.mono_clock() - t0, 2)
                err_msg = str(exc).strip() or f"{type(exc).__name__} (no message)"
                self._record_metric(
                    t0_wall=t0_wall,
                    cid=cid,
                    schema_name=schema_name,
                    req_model=req_model,
                    tier=tier,
                    prompt_chars=len(prompt),
                    prompt_bytes=prompt_bytes,
                    truncation_risk=truncation_risk,
                    response_chars=0,
                    repairs=repairs,
                    repair_errors=repair_errors,
                    elapsed=elapsed,
                    status=f"error: {err_msg}",
                    correlation=correlation,
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    in_flight_at_start=in_flight_at_start,
                    native_schema_used=use_native,
                    schema_bytes=schema_bytes,
                )
                self.log_fn(f"[bridge #{cid}] <- ERROR in {elapsed}s: {err_msg}")
                raise
        finally:
            self.in_flight_calls.pop(cid, None)
            self.in_flight -= 1
            if worker is not None:
                del worker

    async def handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        current = asyncio.current_task()
        if current is not None:
            self.active_tasks.add(current)
        try:
            method, path, headers, body_bytes = await read_http_request(reader, api_key=self.api_key)

            if method == "GET" and path in _MODEL_PATHS:
                await send_http_json(
                    writer,
                    200,
                    "OK",
                    {
                        "object": "list",
                        "data": [{"id": m, "object": "model"} for m in MODEL_TIER_MAP],
                    },
                )
                return

            if method == "POST" and path in _COMPLETION_PATHS:
                try:
                    body = json.loads(body_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise BadRequestError(f"Invalid JSON request body: {exc}") from exc
                if not isinstance(body, dict):
                    raise BadRequestError("Request body must be a JSON object")
                if body.get("stream") is True:
                    raise BadRequestError(
                        "Streaming completions (stream=true) are not supported by subagent-bridge"
                    )
                result = await self.handle_completion(body, request_headers=headers)
                await send_http_json(writer, 200, "OK", result)
                return

            await send_http_json(
                writer,
                404,
                "Not Found",
                {"error": {"message": f"Unknown route: {method} {path or '/'}"}},
            )
        except _EmptyConnectionError:
            pass
        except _UnauthorizedError:
            await send_http_json(
                writer, 401, "Unauthorized", {"error": {"message": "Unauthorized"}}, authenticate=True,
            )
        except ContextLengthExceededError as exc:
            self.log_fn(f"[bridge] 400 Context Length Exceeded: {exc}")
            with contextlib.suppress(Exception):
                await send_http_json(
                    writer,
                    400,
                    "Bad Request",
                    {
                        "error": {
                            "message": str(exc),
                            "type": "invalid_request_error",
                            "code": exc.error_code,
                        }
                    },
                )
        except BadRequestError as exc:
            self.log_fn(f"[bridge] 400 Bad Request: {exc}")
            with contextlib.suppress(Exception):
                await send_http_json(
                    writer,
                    400,
                    "Bad Request",
                    {"error": {"message": str(exc), "type": "invalid_request_error"}},
                )
        except SubagentTimeoutError as exc:
            self.log_fn(f"[bridge] 503 Service Unavailable (timeout): {exc}")
            with contextlib.suppress(Exception):
                await send_http_json(
                    writer,
                    503,
                    "Service Unavailable",
                    {
                        "error": {
                            "message": str(exc),
                            "type": "timeout_error",
                            "code": exc.error_code,
                        }
                    },
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            msg = str(exc).strip() or f"{type(exc).__name__} (no message)"
            self.log_fn(f"[bridge] HTTP handler error: {msg}\n{traceback.format_exc()[-600:]}")
            with contextlib.suppress(Exception):
                await send_http_json(
                    writer,
                    500,
                    "Internal Server Error",
                    {"error": {"message": msg}},
                )
        finally:
            if current is not None:
                self.active_tasks.discard(current)
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def start(self, port: int) -> int:
        self.server = await asyncio.start_server(
            self.handle_client, "127.0.0.1", port, limit=256 * 1024
        )
        self.actual_port = self.server.sockets[0].getsockname()[1]
        self.log_fn(f"Bridge listening on http://127.0.0.1:{self.actual_port}/v1")
        return self.actual_port

    async def stop(self, *, persist_metrics: bool = True) -> None:
        if self.server is None:
            return
        try:
            self.server.close()
            pending = [t for t in list(self.active_tasks) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            close_clients = getattr(self.server, "close_clients", None)
            if callable(close_clients):
                close_clients()
            await self.server.wait_closed()
            self.server = None
        finally:
            if persist_metrics:
                self.flush_metrics()
        self.log_fn("Bridge stopped.")
