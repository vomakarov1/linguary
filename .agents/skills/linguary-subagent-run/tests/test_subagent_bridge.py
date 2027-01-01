"""Unit tests for the local Linguary subagent bridge (`bridge_core.py`)."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import sqlite3
import sys
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = SKILL_DIR / "scripts"
BRIDGE_CORE_PATH = SCRIPTS_DIR / "bridge_core.py"
WORKFLOW_ENTRY_PATH = SCRIPTS_DIR / "subagent_bridge_workflow.py"


def _load_bridge_core():
    spec = importlib.util.spec_from_file_location("test_linguary_bridge_core", BRIDGE_CORE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bridge_core = _load_bridge_core()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_test_db(
    db_path: Path,
    *,
    book_id: str,
    book_status: str,
    paused: bool | None = None,
    tasks: list[dict[str, Any]] | None = None,
    attempts: list[dict[str, Any]] | None = None,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS books (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS work_bindings (
                entity_kind TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                book_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (entity_kind, entity_id)
            );
            CREATE TABLE IF NOT EXISTS processing_tasks (
                id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                task_type TEXT NOT NULL,
                scope_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                error_type TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z'
            );
            CREATE TABLE IF NOT EXISTS llm_attempts (
                id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                task_id TEXT,
                state TEXT NOT NULL,
                outcome_json TEXT NOT NULL DEFAULT '{}'
            );
            """
        )
        con.execute("INSERT OR REPLACE INTO books (id, status) VALUES (?, ?)", (book_id, book_status))
        if paused is not None:
            con.execute(
                "INSERT OR REPLACE INTO work_bindings (entity_kind, entity_id, book_id, payload_json) "
                "VALUES ('book_queue', ?, ?, ?)",
                (book_id, book_id, json.dumps({"schema_version": 1, "paused": paused})),
            )
        for idx, t in enumerate(tasks or ()):
            con.execute(
                "INSERT OR REPLACE INTO processing_tasks "
                "(id, book_id, task_type, scope_id, status, error_type, error_message, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    t["id"],
                    t.get("book_id", book_id),
                    t["task_type"],
                    t.get("scope_id", ""),
                    t["status"],
                    t.get("error_type"),
                    t.get("error_message"),
                    t.get("created_at", f"2026-01-01T00:00:{idx:02d}Z"),
                ),
            )
        for a in attempts or ():
            con.execute(
                "INSERT OR REPLACE INTO llm_attempts (id, book_id, task_id, state, outcome_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    a["id"],
                    a.get("book_id", book_id),
                    a["task_id"],
                    a["state"],
                    json.dumps(a.get("outcome", {})),
                ),
            )
        con.commit()
    finally:
        con.close()


async def _raw_http_exchange(port: int, raw_request: bytes) -> tuple[int, dict[str, Any]]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(raw_request)
        await writer.drain()
        response_bytes = await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()
    head, _, body = response_bytes.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii")
    status_code = int(status_line.split(" ")[1])
    return status_code, json.loads(body.decode("utf-8"))


def _http_post_json(path: str, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    return (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"\r\n"
    ).encode("ascii") + body


@pytest.mark.parametrize("flagged", [0, 3, True, -1, "3"])
def test_parse_glossary_summary_adds_valid_policy_counter(flagged: object) -> None:
    legacy = {"total": 5, "pending": 2}
    assert bridge_core._parse_glossary_summary(
        json.dumps({**legacy, "model_flagged_review": 2})
    ) == legacy
    expected = {**legacy, "model_flagged_review": flagged} if type(flagged) is int and flagged >= 0 else legacy
    assert bridge_core._parse_glossary_summary(
        json.dumps({**legacy, "policy_summary": {"model_flagged_review": flagged}})
    ) == expected


def test_runtime_args_match_reference() -> None:
    preset_and_sidecar_keys = bridge_core.BRIDGE_OPTION_KEYS | set(
        bridge_core.BRIDGE_PRESETS["balanced"]
    )
    source = ast.parse(BRIDGE_CORE_PATH.read_text(encoding="utf-8"))
    literal_keys = set()

    def is_args(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id == "args"

    for node in ast.walk(source):
        candidates = []
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and is_args(node.func.value)
            and node.func.attr == "get"
        ):
            candidates.extend(node.args[:1])
        elif isinstance(node, ast.Subscript) and is_args(node.value):
            candidates.append(node.slice)
        elif isinstance(node, ast.Compare):
            left_operands = [node.left, *node.comparators[:-1]]
            for left, op, right in zip(left_operands, node.ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)) and is_args(right):
                    candidates.append(left)
        literal_keys.update(
            key.value for key in candidates
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        )

    runtime_keys = set(bridge_core.RUNTIME_ARG_KEYS)
    assert runtime_keys == literal_keys - preset_and_sidecar_keys
    reference = (SKILL_DIR / "references" / "reference.md").read_text(encoding="utf-8")
    args_table = reference.split("## Full Workflow Arguments", 1)[1].split("\n## ", 1)[0]
    documented = {
        token
        for line in args_table.splitlines()
        if line.startswith("|")
        for token in line.split("|")[1].split("`")[1::2]
    }
    assert not (missing := (preset_and_sidecar_keys | runtime_keys) - documented), sorted(missing)
    skill = (SKILL_DIR / "SKILL.md").read_bytes()
    assert len(skill) <= 9_000
    assert len(skill.splitlines()) <= 130


@pytest.mark.asyncio
async def test_live_ok_and_timeout_metrics_match_reference(tmp_path: Path) -> None:
    async def timeout_worker(_prompt: str) -> str:
        await asyncio.Future()
        raise AssertionError("pending worker unexpectedly resumed")

    metrics_path = tmp_path / "bridge_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=_make_fake_agent(["answer", timeout_worker])[0],
        log_fn=lambda _message: None,
        metrics_path=metrics_path,
        timeout_seconds=0.1,
        wake_grace_seconds=0,
    )
    port = await server.start(0)
    request = _http_post_json(
        "/v1/chat/completions",
        {"model": "subagent-flash", "messages": [{"role": "user", "content": "ping"}]},
    ).replace(
        b"\r\n\r\n",
        b"\r\nX-Linguary-Attempt-Id: attempt\r\nX-Linguary-Scope-Id: scope"
        b"\r\nX-Linguary-Stage: processing\r\n\r\n",
        1,
    )
    try:
        assert (await _raw_http_exchange(port, request))[0] == 200
        code, timeout = await _raw_http_exchange(port, request)
        assert code == 503
        assert timeout["error"]["code"] == "subagent_timeout"
        ok_row, timeout_row = _read_jsonl(metrics_path.with_suffix(".jsonl"))
        assert ok_row["status"] == "ok"
        assert timeout_row["status"] == "timeout"
        assert "timeout_reason" not in ok_row
        assert timeout_row["timeout_reason"] == "mono_timeout"
        for row in (ok_row, timeout_row):
            assert row["attempt_id"] == "attempt"
            assert row["scope_id"] == "scope"
            assert row["stage"] == "processing"
    finally:
        await server.stop()

    assert json.loads(metrics_path.read_text(encoding="utf-8")) == [ok_row, timeout_row]
    reference = (SKILL_DIR / "references" / "reference.md").read_text(encoding="utf-8")
    telemetry = next(line for line in reference.splitlines() if line.startswith("- **Per-call telemetry"))
    actual_keys = set(ok_row) | set(timeout_row)
    assert not (missing := actual_keys - set(telemetry.split("`")[1::2])), sorted(missing)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_fake_agent(responses: list[Any]):
    """Build a fake `agent_fn` returning successive responses (or raising exceptions)."""
    prompts_seen: list[str] = []
    calls_meta: list[dict[str, Any]] = []
    queue = list(responses)

    def agent_fn(*, role: str, type_name: str, model: str):
        calls_meta.append({"role": role, "type_name": type_name, "model": model})

        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            prompts_seen.append(prompt)
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return await item(prompt)
            return item

        return worker

    return agent_fn, prompts_seen, calls_meta


# ---------------------------------------------------------------------------
# Entrypoint & stdlib-only checks
# ---------------------------------------------------------------------------


def test_workflow_entrypoint_compiles_with_top_level_await() -> None:
    source = WORKFLOW_ENTRY_PATH.read_text(encoding="utf-8")
    compiled = compile(
        source,
        str(WORKFLOW_ENTRY_PATH),
        "exec",
        flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
    )
    assert compiled is not None
    assert 'globals().get("__file__")' in source
    assert "sys.modules[" in source


def test_bridge_core_uses_stdlib_only() -> None:
    expected_modules = {
        "bridge_core.py",
        "bridge_schema.py",
        "bridge_http.py",
        "bridge_state.py",
        "bridge_illustrations.py",
    }
    bridge_files = sorted(SCRIPTS_DIR.glob("bridge_*.py"))
    found_names = {p.name for p in bridge_files}
    missing = expected_modules - found_names
    assert not missing, f"Missing expected bridge modules: {sorted(missing)}"

    for bridge_file in bridge_files:
        tree = ast.parse(bridge_file.read_text(encoding="utf-8"))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"Relative import in {bridge_file.name}: level={node.level}"
                if node.module:
                    imported_roots.add(node.module.split(".", 1)[0])
        non_stdlib = imported_roots - sys.stdlib_module_names
        assert not non_stdlib, f"Non-stdlib imports in {bridge_file.name}: {sorted(non_stdlib)}"


def test_bridge_sibling_modules_share_cached_identity() -> None:
    assert bridge_core._bridge_schema is bridge_core._bridge_http._bridge_schema
    assert bridge_core._bridge_schema is bridge_core._bridge_illustrations._bridge_schema
    assert bridge_core._bridge_http is bridge_core._bridge_illustrations._bridge_http
    assert bridge_core.ImageReplyError is bridge_core._bridge_illustrations.ImageReplyError
    assert (
        bridge_core.MissingImageOutputError
        is bridge_core._bridge_illustrations.MissingImageOutputError
    )
    assert bridge_core.compute_max_in_flight is bridge_core._bridge_http.compute_max_in_flight
    assert bridge_core.SubagentTimeoutError is bridge_core._bridge_http.SubagentTimeoutError
    assert (
        bridge_core.SubagentTimeoutError
        is bridge_core._bridge_illustrations.SubagentTimeoutError
    )


# ---------------------------------------------------------------------------
# Requirement 7: Parsing, TOML, book_id, validation, env, atomic JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "default", "expected"),
    [
        (None, True, True),
        (None, False, False),
        (True, False, True),
        (False, True, False),
        ("true", False, True),
        ("TRUE", False, True),
        ("1", False, True),
        ("yes", False, True),
        ("on", False, True),
        ("false", True, False),
        ("FALSE", True, False),
        ("0", True, False),
        ("no", True, False),
        ("off", True, False),
        ("", True, False),
    ],
)
def test_parse_bool(raw: Any, default: bool, expected: bool) -> None:
    assert bridge_core.parse_bool(raw, default) is expected


def test_parse_bool_rejects_invalid_string() -> None:
    with pytest.raises(ValueError):
        bridge_core.parse_bool("maybe", False)


def test_derive_book_id_ascii_and_non_ascii() -> None:
    assert bridge_core.derive_book_id(Path("My Book 01.epub")) == "my-book-01"
    assert bridge_core.derive_book_id(Path("My Book.epub"), "custom-id") == "custom-id"
    cyrillic_id = bridge_core.derive_book_id(Path("Война и мир.epub"))
    assert cyrillic_id.startswith("book-")
    assert len(cyrillic_id) == len("book-") + 8
    assert bridge_core.derive_book_id(Path("Война и мир.epub")) == cyrillic_id


def test_write_config_and_read_port_from_config(tmp_path: Path) -> None:
    config_path = tmp_path / "linguary_bridge.toml"
    tricky_data_root = tmp_path / 'data "quoted" \\ path'
    bridge_core.write_config(
        config_path,
        port=19876,
        data_root=tricky_data_root,
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-pro",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        timeout_seconds=450,
        max_attempts=3,
        auto_accept_glossary=False,
        sequential_analysis=True,
        concurrency=2,
        reader_level="b1",
    )
    parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert parsed["llm"]["base_url"] == "http://127.0.0.1:19876/v1"
    assert parsed["checks"]["auto_approve_glossary"] is False
    assert parsed["checks"]["sequential_analysis"] is True
    assert parsed["storage"]["data_root"] == str(tricky_data_root)
    assert parsed["reading"]["reader_level"] == "b1"
    assert bridge_core.read_port_from_config(config_path) == 19876


def test_clean_subprocess_env_strips_linguary_vars() -> None:
    cleaned = bridge_core.clean_subprocess_env(
        {
            "PATH": "/usr/bin",
            "HOME": "/home/tester",
            "LINGUARY_CONFIG": "/etc/other.toml",
            "LINGUARY_LLM_API_KEY": "secret",
            "LINGUARY_CHECKS_AUTO_APPROVE_GLOSSARY": "true",
            "OTHER_LINGUARY_VAR": "keep",
        }
    )
    assert cleaned == {"PATH": "/usr/bin", "HOME": "/home/tester", "OTHER_LINGUARY_VAR": "keep"}


def test_extract_json_object_fenced_anywhere_in_response() -> None:
    raw = 'Sure! Here is the structured output:\n\n```json\n{"a": 1, "b": "ok"}\n```\n\nDone.'
    assert bridge_core.extract_json_object(raw) == {"a": 1, "b": "ok"}

    plain_fence = 'Prefix text ```\n{"x": true}\n``` trailing'
    assert bridge_core.extract_json_object(plain_fence) == {"x": True}


def test_format_json_decode_error_includes_context_and_position() -> None:
    bad = '{"items": [' + ("1, " * 50) + '"broken": 2]}'
    with pytest.raises(json.JSONDecodeError) as exc_info:
        bridge_core.extract_json_object(bad)
    msg = bridge_core.format_json_decode_error(bad, exc_info.value)
    assert "<<< ERROR HERE >>>" in msg
    assert f"line {exc_info.value.lineno}" in msg
    assert f"column {exc_info.value.colno}" in msg


def test_validate_json_schema_bool_vs_int_and_cyclic_ref() -> None:
    assert bridge_core.validate_json_schema(True, {"const": 1})
    assert bridge_core.validate_json_schema(False, {"const": 0})
    assert bridge_core.validate_json_schema(1, {"const": True})
    assert not bridge_core.validate_json_schema(1, {"const": 1})
    assert not bridge_core.validate_json_schema(True, {"const": True})

    assert bridge_core.validate_json_schema(True, {"enum": [0, 1]})
    assert bridge_core.validate_json_schema(0, {"enum": [False]})
    assert not bridge_core.validate_json_schema(0, {"enum": [0, 1]})

    assert bridge_core.validate_json_schema(float("nan"), {"type": "number"})
    assert bridge_core.validate_json_schema(float("inf"), {"type": "number"})

    # Direct cyclic $ref must terminate without RecursionError
    cyclic_schema = {
        "$defs": {
            "A": {"$ref": "#/$defs/B"},
            "B": {"$ref": "#/$defs/A"},
        },
        "$ref": "#/$defs/A",
    }
    assert bridge_core.validate_json_schema({"anything": 1}, cyclic_schema) == []

    # Valid recursive tree schema still validates nested nodes
    tree_schema = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "child": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
                },
                "required": ["name", "child"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/Node",
    }
    assert bridge_core.validate_json_schema(
        {"name": "root", "child": {"name": "leaf", "child": None}},
        tree_schema,
    ) == []
    errs = bridge_core.validate_json_schema(
        {"name": "root", "child": {"name": 123, "child": None}},
        tree_schema,
    )
    assert errs


def test_format_message_content_handles_none() -> None:
    assert bridge_core.format_message_content(None) == ""
    assert bridge_core.format_message_content("hello") == "hello"
    assert (
        bridge_core.format_message_content([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
        == "a\nb"
    )


def test_write_json_atomic(tmp_path: Path) -> None:
    target = tmp_path / "bridge_metrics.json"
    bridge_core.write_json_atomic(target, [{"call_id": 1, "status": "ok"}])
    assert json.loads(target.read_text(encoding="utf-8")) == [{"call_id": 1, "status": "ok"}]
    assert [p.name for p in tmp_path.iterdir()] == ["bridge_metrics.json"]


# ---------------------------------------------------------------------------
# Requirements 1, 3, 6: HTTP Bridge Server behavior, repairs, passthrough, shutdown
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bridge_http_routes_validation_and_plain_text(tmp_path: Path) -> None:
    logs: list[str] = []
    agent_fn, prompts, metas = _make_fake_agent(["pong", '{"ok": true}'])
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=logs.append,
        metrics_path=tmp_path / "metrics.json",
        timeout_seconds=10.0,
    )
    port = await server.start(0)
    try:
        # 1. GET /v1/models with query string
        code, data = await _raw_http_exchange(
            port, b"GET /v1/models?verbose=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        )
        assert code == 200
        assert data["object"] == "list"

        # 2. Unknown route -> 404
        code, data = await _raw_http_exchange(
            port, b"POST /v1/unknown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}"
        )
        assert code == 404

        # 3. Malformed HTTP -> 400
        code, _ = await _raw_http_exchange(port, b"BROKEN_REQUEST_LINE\r\n\r\n")
        assert code == 400

        # 4. Invalid JSON body -> 400
        code, _ = await _raw_http_exchange(
            port,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 5\r\n\r\n{bad!",
        )
        assert code == 400

        # 5. stream: true -> 400
        code, data = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {"model": "subagent-flash", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            ),
        )
        assert code == 400
        assert "stream" in data["error"]["message"].lower()

        # 6. Plain-text request without response_format (test_llm_connection) + query string
        code, data = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions?foo=bar",
                {"model": "unknown-custom-model", "messages": [{"role": "user", "content": "ping"}]},
            ),
        )
        assert code == 200
        assert data["choices"][0]["message"]["content"] == "pong"
        assert data["choices"][0]["finish_reason"] == "stop"
        # Unknown model logged warning and fell back to "pro"
        assert metas[0]["model"] == "pro"
        assert any("WARNING: unknown model" in line for line in logs)
        assert "plain-text" in prompts[0].lower()

        # 7. Structured json_schema completion
        code, data = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {
                    "model": "subagent-flash",
                    "messages": [{"role": "user", "content": None}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "check_ok",
                            "schema": {
                                "type": "object",
                                "properties": {"ok": {"type": "boolean"}},
                                "required": ["ok"],
                                "additionalProperties": False,
                            },
                        },
                    },
                },
            ),
        )
        assert code == 200
        assert json.loads(data["choices"][0]["message"]["content"]) == {"ok": True}
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_bridge_local_repair_context_and_raw_passthrough(tmp_path: Path) -> None:
    logs: list[str] = []
    # Call 1: fails parse once, then succeeds after receiving <<< ERROR HERE >>> snippet.
    # Call 2: fails all 3 attempts with non-empty raw -> HTTP 200 raw_passthrough.
    # Call 3: fails all 3 attempts with empty string -> HTTP 500.
    agent_fn, prompts, _ = _make_fake_agent(
        [
            '{"ok": tru}',  # broken JSON
            '{"ok": true}',  # fixed on repair #1
            '{"wrong": 1}',  # attempt 0
            '{"wrong": 2}',  # repair 1
            '{"wrong": 3}',  # repair 2 -> raw_passthrough!
            '{"bad": 1}',
            '{"bad": 2}',
            "   ",  # empty after repair 2 -> HTTP 500
        ]
    )
    metrics_path = tmp_path / "bridge_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=logs.append,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
    )
    port = await server.start(0)
    schema_req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Return ok"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_schema",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            },
        },
    }
    try:
        # Call 1: repair succeeds and repair prompt had error context marker
        code, data = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", schema_req))
        assert code == 200
        assert json.loads(data["choices"][0]["message"]["content"]) == {"ok": True}
        assert "<<< ERROR HERE >>>" in prompts[1]
        assert "line 1" in prompts[1]

        # Call 2: repair exhaustion with non-empty string -> 200 OK raw_passthrough
        code, data = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", schema_req))
        assert code == 200
        assert data["choices"][0]["message"]["content"] == '{"wrong": 3}'
        assert data["choices"][0]["finish_reason"] == "stop"

        # Call 3: repair exhaustion with whitespace-only string -> 500
        code, data = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", schema_req))
        assert code == 500
        assert "error" in data

        live_metrics = _read_jsonl(metrics_path.with_suffix(".jsonl"))
        assert [m["status"] for m in live_metrics[:2]] == ["ok", "raw_passthrough"]
        assert live_metrics[2]["status"].startswith("error:")
    finally:
        await server.stop()

    final_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert [m["status"] for m in final_metrics[:2]] == ["ok", "raw_passthrough"]
    assert final_metrics[2]["status"].startswith("error:")


@pytest.mark.asyncio
async def test_bridge_timeout_and_graceful_shutdown_cancels_active_tasks(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def slow_worker(_prompt: str):
        started.set()
        await asyncio.sleep(30)
        return "never"

    # 1. Timeout returns 503 Service Unavailable with subagent_timeout & status="timeout"
    timeout_logs: list[str] = []
    timeout_metrics_path = tmp_path / "metrics_timeout.json"
    agent_fn_timeout, _, _ = _make_fake_agent([slow_worker])
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn_timeout,
        log_fn=timeout_logs.append,
        metrics_path=timeout_metrics_path,
        wake_grace_seconds=0,
        timeout_seconds=0.1,
    )
    port = await server.start(0)
    try:
        code, body = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {"model": "subagent-flash", "messages": [{"role": "user", "content": "ping"}]},
            ),
        )
        assert code == 503
        assert body["error"]["type"] == "timeout_error"
        assert body["error"]["code"] == "subagent_timeout"
        assert isinstance(body["error"]["message"], str)
        assert body["error"]["message"].strip() != ""
        assert "timed out" in body["error"]["message"].lower()
        assert any("<- 503 TIMEOUT" in line for line in timeout_logs)
    finally:
        await server.stop()

    timeout_metrics = json.loads(timeout_metrics_path.read_text(encoding="utf-8"))
    assert len(timeout_metrics) == 1
    assert timeout_metrics[0]["status"] == "timeout"
    assert timeout_metrics[0]["timeout_reason"] == "mono_timeout"

    # 2. Shutdown cancels an in-flight client request cleanly without hanging
    started.clear()
    agent_fn_inflight, _, _ = _make_fake_agent([slow_worker])
    server2 = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn_inflight,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "metrics_shutdown.json",
        timeout_seconds=30.0,
    )
    port2 = await server2.start(0)
    _reader, writer = await asyncio.open_connection("127.0.0.1", port2)
    try:
        writer.write(
            _http_post_json(
                "/v1/chat/completions",
                {"model": "subagent-flash", "messages": [{"role": "user", "content": "ping"}]},
            )
        )
        await writer.drain()
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert len(server2.active_tasks) >= 1
        await asyncio.wait_for(server2.stop(), timeout=2.0)
        assert len(server2.active_tasks) == 0
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
async def test_run_cmd_terminates_subprocess_on_cancel(tmp_path: Path) -> None:
    task = asyncio.create_task(
        bridge_core.run_cmd(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            "sleep",
            cwd=tmp_path,
            log_fn=lambda _m: None,
        )
    )
    await asyncio.sleep(0.15)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=3.0)


# ---------------------------------------------------------------------------
# Requirement 7: EPUBCheck report handling
# ---------------------------------------------------------------------------


def test_inspect_epubcheck_report_statuses(tmp_path: Path) -> None:
    logs: list[str] = []
    ok_report = tmp_path / "book.epubcheck.json"
    ok_report.write_text(
        json.dumps(
            {
                "checker": {"nFatal": 0, "nError": 0, "nWarning": 1},
                "messages": [{"ID": "RSC-017", "severity": "WARNING", "message": "minor warning"}],
            }
        ),
        encoding="utf-8",
    )
    summary = bridge_core.inspect_epubcheck_report(ok_report, fail_on_warnings=False, log_fn=logs.append)
    assert summary.status == "passed_with_warnings"
    assert summary.warnings == 1
    assert any("RSC-017" in line for line in logs)

    with pytest.raises(RuntimeError, match="warning"):
        bridge_core.inspect_epubcheck_report(ok_report, fail_on_warnings=True, log_fn=logs.append)

    bad_report = tmp_path / "bad.epubcheck.json"
    bad_report.write_text(
        json.dumps(
            {
                "checker": {"nFatal": 0, "nError": 1, "nWarning": 0},
                "messages": [{"ID": "RSC-005", "severity": "ERROR", "message": "invalid xhtml"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="RSC-005"):
        bridge_core.inspect_epubcheck_report(bad_report, log_fn=logs.append)


# ---------------------------------------------------------------------------
# Requirements 4, 5, 7: Workflow orchestration, glossary stop, resume_from, retry_failed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_accept_glossary_false_stops_after_analyze(tmp_path: Path) -> None:
    epub = tmp_path / "sample.epub"
    epub.write_bytes(b"fake-epub")
    work_dir = tmp_path / "work"
    commands: list[tuple[str, list[str]]] = []

    async def fake_run_cmd(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir),
            "book_id": "sample-book",
            "port": 18801,
            "auto_accept_glossary": "false",
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_run_cmd,
    )

    assert result["status"] == "awaiting_glossary_review"
    assert "--config" in result["inspect_command"]
    assert "glossary list sample-book --pending-only" in result["inspect_command"]
    assert "glossary list sample-book --full" in result["inspect_full_command"]
    assert 'resume_from="process"' in result["next_step"]
    labels = [lbl for lbl, _ in commands]
    assert labels == [
        "doctor",
        "import",
        "worker-import",
        "analyze",
        "worker-analyze",
        "glossary-list-summary",
    ]
    parsed_cfg = tomllib.loads((work_dir / "linguary_bridge.toml").read_text(encoding="utf-8"))
    assert parsed_cfg["checks"]["auto_approve_glossary"] is False


@pytest.mark.asyncio
async def test_resume_from_process_checks_status_pause_and_reuses_pinned_port(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    config_path = work_dir / "linguary_bridge.toml"
    bridge_core.write_config(
        config_path,
        port=18802,
        data_root=work_dir / "linguary_data",
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-pro",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        timeout_seconds=60,
        max_attempts=2,
        auto_accept_glossary=False,
        sequential_analysis=True,
        concurrency=2,
        reader_level="a2",
    )

    # 1. Book in PROCESSING -> rejected with hint, without requiring epub_path
    _create_test_db(db_path, book_id="book-1", book_status="PROCESSING", paused=False)
    with pytest.raises(RuntimeError, match='resume_from="worker"'):
        await bridge_core.run_workflow_main(
            args={
                "work_dir": str(work_dir),
                "book_id": "book-1",
                "resume_from": "process",
                "auto_accept_glossary": False,
            },
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=lambda *a, **kw: None,
        )

    # 2. Book paused in work_bindings -> rejected with hint
    _create_test_db(db_path, book_id="book-1", book_status="GLOSSARY_REVIEW", paused=True)
    with pytest.raises(RuntimeError, match="paused"):
        await bridge_core.run_workflow_main(
            args={
                "work_dir": str(work_dir),
                "book_id": "book-1",
                "resume_from": "process",
                "auto_accept_glossary": False,
            },
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=lambda *a, **kw: None,
        )

    # 3. Book in READY_TO_PROCESS, not paused, no epub_path, port omitted -> reuses 18802!
    _create_test_db(db_path, book_id="book-1", book_status="READY_TO_PROCESS", paused=False)
    output_epub = work_dir / "out.epub"
    stale_report = output_epub.with_suffix(".epubcheck.json")
    stale_report.write_text('{"checker": {"nError": 99}}', encoding="utf-8")

    commands: list[tuple[str, list[str]]] = []

    async def fake_run_cmd(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        if label == "export":
            # Stale report must already have been removed before export runs!
            assert not stale_report.exists()
            output_epub.write_bytes(b"new-epub")
            stale_report.write_text(
                json.dumps({"checker": {"nFatal": 0, "nError": 0, "nWarning": 0}, "messages": []}),
                encoding="utf-8",
            )
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "book-1",
            "output_epub": str(output_epub),
            "resume_from": "process",
            "auto_accept_glossary": False,
            "strict_corrections": True,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_run_cmd,
    )

    assert result["status"] == "completed"
    assert result["epubcheck"]["status"] == "passed"
    assert [lbl for lbl, _ in commands] == ["process", "worker-process", "export"]
    assert "--strict-corrections" in commands[-1][1]
    assert bridge_core.read_port_from_config(config_path) == 18802


@pytest.mark.asyncio
async def test_retry_failed_unpause_recover_unknown_attempts_and_routing(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    db_path = work_dir / "linguary_data" / "linguary.db"

    # Case 1: chapter_correction with unacknowledged unknown attempt + acknowledge_unknown_outcome=False
    _create_test_db(
        db_path,
        book_id="b-corr",
        book_status="PROCESSING",
        paused=True,
        tasks=[
            {"id": "t-running", "task_type": "process_translation_unit", "status": "running"},
            {"id": "t-corr", "task_type": "chapter_correction", "status": "failed"},
        ],
        attempts=[
            {"id": "att-1", "task_id": "t-corr", "state": "unknown", "outcome": {}},
        ],
    )
    commands: list[tuple[str, list[str]]] = []

    async def fake_recover_only(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        if label == "worker-recover-interrupted":
            con = sqlite3.connect(str(db_path))
            con.execute("UPDATE processing_tasks SET status='succeeded' WHERE id='t-running'")
            con.commit()
            con.close()
        return 0, "", ""

    with pytest.raises(RuntimeError, match="acknowledge_unknown_outcome"):
        await bridge_core.run_workflow_main(
            args={
                "work_dir": str(work_dir),
                "book_id": "b-corr",
                "port": 18803,
                "resume_from": "retry_failed",
                "acknowledge_unknown_outcome": False,
            },
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_recover_only,
        )
    assert [lbl for lbl, _ in commands] == ["resume", "worker-recover-interrupted"]

    # Case 2: acknowledge_unknown_outcome=True -> passes --acknowledge-unknown-outcome and exports
    commands.clear()
    _create_test_db(
        db_path,
        book_id="b-corr",
        book_status="PROCESSING",
        paused=False,
        tasks=[
            {"id": "t-corr", "task_type": "chapter_correction", "status": "failed"},
        ],
        attempts=[
            {"id": "att-1", "task_id": "t-corr", "state": "unknown", "outcome": {}},
        ],
    )

    async def fake_ack_success(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        if label == "worker-retry":
            con = sqlite3.connect(str(db_path))
            con.execute("UPDATE processing_tasks SET status='succeeded' WHERE id='t-corr'")
            con.execute("UPDATE books SET status='READY_TO_EXPORT' WHERE id='b-corr'")
            con.commit()
            con.close()
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-corr",
            "port": 18804,
            "resume_from": "retry_failed",
            "acknowledge_unknown_outcome": True,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_ack_success,
        which_fn=lambda _name: None,
    )
    assert result["status"] == "completed"
    assert result["epubcheck"]["status"] == "unavailable"
    assert "--acknowledge-unknown-outcome" in commands[0][1]
    assert [lbl for lbl, _ in commands] == ["retry-t-corr", "worker-retry", "export"]

    # Case 3: chapter_correction with ALREADY acknowledged unknown attempt retries without flag
    commands.clear()
    _create_test_db(
        db_path,
        book_id="b-acked",
        book_status="PROCESSING",
        paused=False,
        tasks=[{"id": "t-corr2", "task_type": "chapter_correction", "status": "failed"}],
        attempts=[
            {
                "id": "att-2",
                "task_id": "t-corr2",
                "state": "unknown",
                "outcome": {"acknowledged_duplicate_billing_risk": True},
            }
        ],
    )

    async def fake_acked_to_glossary(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        if label == "worker-retry":
            con = sqlite3.connect(str(db_path))
            con.execute("UPDATE processing_tasks SET status='succeeded' WHERE id='t-corr2'")
            con.execute("UPDATE books SET status='GLOSSARY_REVIEW' WHERE id='b-acked'")
            con.commit()
            con.close()
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-acked",
            "port": 18805,
            "resume_from": "retry_failed",
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_acked_to_glossary,
    )
    assert result["status"] == "awaiting_glossary_review"
    assert "--acknowledge-unknown-outcome" not in commands[0][1]
    assert [lbl for lbl, _ in commands] == [
        "retry-t-corr2",
        "worker-retry",
        "glossary-list-summary",
    ]


@pytest.mark.asyncio
async def test_retry_failed_rooted_error_hint_and_non_exportable_status(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    db_path = work_dir / "linguary_data" / "linguary.db"

    # 1. Rooted task retry failure -> diagnostic with restart-translation hint and NO extend-limit
    _create_test_db(
        db_path,
        book_id="b-root",
        book_status="PROCESSING",
        paused=False,
        tasks=[{"id": "t-tu", "task_type": "process_translation_unit", "status": "failed"}],
    )

    async def fake_retry_refused(cmd, label, *, cwd, log_fn, check=True):
        if label.startswith("retry-"):
            return 1, "", "задача не может быть повторена: нужен явный перезапуск"
        return 0, "", ""

    with pytest.raises(RuntimeError, match="restart-translation") as exc_info:
        await bridge_core.run_workflow_main(
            args={
                "work_dir": str(work_dir),
                "book_id": "b-root",
                "port": 18806,
                "resume_from": "retry_failed",
            },
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_retry_refused,
        )
    assert "extend-limit" not in str(exc_info.value)

    # 2. Worker finishes with 0 failed tasks, but book still in PROCESSING -> no export!
    _create_test_db(
        db_path,
        book_id="b-stuck",
        book_status="PROCESSING",
        paused=False,
        tasks=[],
    )

    async def fake_noop_worker(cmd, label, *, cwd, log_fn, check=True):
        assert label != "export"
        return 0, "", ""

    with pytest.raises(RuntimeError, match="PROCESSING"):
        await bridge_core.run_workflow_main(
            args={
                "work_dir": str(work_dir),
                "book_id": "b-stuck",
                "port": 18807,
                "resume_from": "retry_failed",
            },
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_noop_worker,
        )


@pytest.mark.asyncio
async def test_retry_failed_rooted_hint_uses_real_root_id_generation_and_reason(
    tmp_path: Path,
) -> None:
    """MR 4: Rooted retry error matches RestartTranslation contract (operation_kind, interrupted/sent, regenerate_block)."""
    work_dir = tmp_path / "work_real_roots"
    db_path = work_dir / "linguary_data" / "linguary.db"

    async def fake_retry_refused(cmd, label, *, cwd, log_fn, check=True):
        if label.startswith("retry-"):
            return 1, "", "нужен явный перезапуск"
        return 0, "", ""

    def _seed_rooted_db(
        book_id: str,
        task_id: str,
        task_type: str,
        root_id: str,
        generation: int,
        reason: str | None,
        *,
        operation_kind: str = "translation",
        via_operation_id: bool = False,
        attempt_state: str | None = None,
        attempt_outcome_json: str = "{}",
    ) -> None:
        _create_test_db(
            db_path,
            book_id=book_id,
            book_status="PROCESSING",
            paused=False,
            tasks=[{"id": task_id, "task_type": task_type, "status": "failed"}],
        )
        con = sqlite3.connect(str(db_path))
        try:
            con.executescript(
                """
                DROP TABLE IF EXISTS recovery_roots;
                CREATE TABLE recovery_roots (
                    id TEXT PRIMARY KEY,
                    book_id TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT,
                    operation_kind TEXT NOT NULL DEFAULT 'translation',
                    superseded_by TEXT
                );
                """
            )
            con.execute("DELETE FROM work_bindings WHERE entity_kind = 'task'")
            con.execute(
                "INSERT INTO recovery_roots "
                "(id, book_id, generation, status, reason, operation_kind, superseded_by) "
                "VALUES (?, ?, ?, 'stopped', ?, ?, NULL)",
                (root_id, book_id, generation, reason, operation_kind),
            )
            if attempt_state is not None:
                try:
                    con.execute("ALTER TABLE llm_attempts ADD COLUMN root_id TEXT")
                except sqlite3.OperationalError:
                    pass
                con.execute("DELETE FROM llm_attempts")
                con.execute(
                    "INSERT INTO llm_attempts (id, book_id, task_id, root_id, state, outcome_json) "
                    "VALUES ('att-1', ?, ?, ?, ?, ?)",
                    (book_id, task_id, root_id, attempt_state, attempt_outcome_json),
                )
            if via_operation_id:
                try:
                    con.execute("ALTER TABLE processing_tasks ADD COLUMN operation_id TEXT DEFAULT ''")
                except sqlite3.OperationalError:
                    pass
                con.execute(
                    "UPDATE processing_tasks SET operation_id = ? WHERE id = ?",
                    (root_id, task_id),
                )
            else:
                con.execute(
                    "INSERT INTO work_bindings (entity_kind, entity_id, book_id, payload_json) "
                    "VALUES ('task', ?, ?, ?)",
                    (
                        task_id,
                        book_id,
                        json.dumps({"schema_version": 1, "operation_refs": [{"root_id": root_id}]}),
                    ),
                )
            con.commit()
        finally:
            con.close()

    # 1. reason='unknown_outcome' -> ready command with --acknowledge-unknown-outcome, NO Web API/UI
    _seed_rooted_db("b-unk", "t-unk", "process_translation_unit", "root-real-abc", 4, "unknown_outcome")
    with pytest.raises(RuntimeError) as exc_unk:
        await bridge_core.run_workflow_main(
            args={"work_dir": str(work_dir), "book_id": "b-unk", "port": 18821, "resume_from": "retry_failed"},
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_retry_refused,
        )
    msg_unk = str(exc_unk.value)
    assert "restart-translation b-unk root-real-abc --expected-generation 4 --acknowledge-unknown-outcome" in msg_unk
    assert "<root_id>" not in msg_unk
    assert "extend-limit" not in msg_unk
    assert "Web API/UI" not in msg_unk

    # 2. reason='interrupted' -> MUST also include --acknowledge-unknown-outcome per RestartTranslation
    _seed_rooted_db("b-int", "t-int", "process_translation_unit", "root-int-3", 3, "interrupted")
    with pytest.raises(RuntimeError) as exc_int:
        await bridge_core.run_workflow_main(
            args={"work_dir": str(work_dir), "book_id": "b-int", "port": 18822, "resume_from": "retry_failed"},
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_retry_refused,
        )
    msg_int = str(exc_int.value)
    assert "restart-translation b-int root-int-3 --expected-generation 3 --acknowledge-unknown-outcome" in msg_int
    assert "Web API/UI" not in msg_int

    # 3. llm_attempts.state='sent' (even with acknowledged_duplicate_billing_risk=True) -> MUST include --acknowledge-unknown-outcome
    _seed_rooted_db(
        "b-sent",
        "t-sent",
        "process_translation_unit",
        "root-sent-5",
        5,
        "stopped",
        attempt_state="sent",
        attempt_outcome_json=json.dumps({"acknowledged_duplicate_billing_risk": True}),
    )
    with pytest.raises(RuntimeError) as exc_sent:
        await bridge_core.run_workflow_main(
            args={"work_dir": str(work_dir), "book_id": "b-sent", "port": 18823, "resume_from": "retry_failed"},
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_retry_refused,
        )
    msg_sent = str(exc_sent.value)
    assert "restart-translation b-sent root-sent-5 --expected-generation 5 --acknowledge-unknown-outcome" in msg_sent

    # 4. reason='limit' -> ready command without --acknowledge-unknown-outcome AND mentions Web API/UI
    _seed_rooted_db("b-lim", "t-lim", "process_translation_unit", "root-lim-9", 2, "limit")
    with pytest.raises(RuntimeError) as exc_lim:
        await bridge_core.run_workflow_main(
            args={"work_dir": str(work_dir), "book_id": "b-lim", "port": 18824, "resume_from": "retry_failed"},
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_retry_refused,
        )
    msg_lim = str(exc_lim.value)
    assert "restart-translation b-lim root-lim-9 --expected-generation 2" in msg_lim
    assert "--acknowledge-unknown-outcome" not in msg_lim
    assert "Web API/UI" in msg_lim
    assert "extend-limit" not in msg_lim

    # 5. regenerate_block (operation_kind='regeneration') -> MUST NOT suggest running restart-translation!
    _seed_rooted_db(
        "b-reg",
        "t-reg",
        "regenerate_block",
        "root-regen-7",
        1,
        "limit",
        operation_kind="regeneration",
        via_operation_id=True,
    )
    with pytest.raises(RuntimeError) as exc_reg:
        await bridge_core.run_workflow_main(
            args={"work_dir": str(work_dir), "book_id": "b-reg", "port": 18825, "resume_from": "retry_failed"},
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_retry_refused,
        )
    msg_reg = str(exc_reg.value)
    assert "root-regen-7" in msg_reg
    assert "generation=1" in msg_reg
    assert "reason=limit" in msg_reg
    assert "regeneration request" in msg_reg
    assert "Web API/UI" in msg_reg
    assert "restart-translation b-reg" not in msg_reg
    assert "extend-limit" not in msg_reg


@pytest.mark.asyncio
async def test_epubcheck_fallback_runs_external_binary_only_when_report_missing(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    _create_test_db(db_path, book_id="b-exp", book_status="READY_TO_EXPORT", paused=False)
    commands: list[tuple[str, list[str]]] = []

    async def fake_export_no_report(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-exp",
            "port": 18808,
            "resume_from": "export",
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export_no_report,
        which_fn=lambda name: "/usr/local/bin/epubcheck" if name == "epubcheck" else None,
    )
    assert result["status"] == "completed"
    assert result["epubcheck"]["status"] == "passed_cli"
    assert [lbl for lbl, _ in commands] == ["export", "epubcheck"]
    assert commands[1][1][0] == "/usr/local/bin/epubcheck"


@pytest.mark.asyncio
async def test_retry_failed_remaining_failed_and_glossary_auto_continue(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    db_path = work_dir / "linguary_data" / "linguary.db"

    # 1. Remaining failed tasks after worker-retry -> raises and never exports
    _create_test_db(
        db_path,
        book_id="b-rem",
        book_status="PROCESSING",
        paused=False,
        tasks=[{"id": "t-1", "task_type": "analyze_chapter", "status": "failed"}],
    )

    async def fake_still_failed(cmd, label, *, cwd, log_fn, check=True):
        assert label != "export"
        return (1 if label == "worker-retry" else 0), "", ""

    with pytest.raises(RuntimeError, match="remaining failed task"):
        await bridge_core.run_workflow_main(
            args={
                "work_dir": str(work_dir),
                "book_id": "b-rem",
                "port": 18809,
                "resume_from": "retry_failed",
            },
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=fake_still_failed,
        )

    # 2. Retry succeeds into GLOSSARY_REVIEW with auto_accept_glossary=True -> approves, processes, exports
    _create_test_db(
        db_path,
        book_id="b-auto",
        book_status="ANALYZING",
        paused=False,
        tasks=[{"id": "t-an", "task_type": "analyze_chapter", "status": "failed"}],
    )
    commands: list[tuple[str, list[str]]] = []

    async def fake_to_glossary_and_process(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        if label == "worker-retry":
            con = sqlite3.connect(str(db_path))
            con.execute("UPDATE processing_tasks SET status='succeeded' WHERE id='t-an'")
            con.execute("UPDATE books SET status='GLOSSARY_REVIEW' WHERE id='b-auto'")
            con.commit()
            con.close()
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-auto",
            "port": 18810,
            "resume_from": "retry_failed",
            "auto_accept_glossary": True,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_to_glossary_and_process,
        which_fn=lambda _name: None,
    )
    assert result["status"] == "completed"
    assert [lbl for lbl, _ in commands] == [
        "retry-t-an",
        "worker-retry",
        "approve-glossary",
        "process",
        "worker-process",
        "export",
    ]


@pytest.mark.asyncio
async def test_bridge_rejects_nan_and_triggers_repair(tmp_path: Path) -> None:
    agent_fn, prompts, _ = _make_fake_agent(['{"val": NaN}', '{"val": 1.5}'])
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "metrics_nan.json",
        timeout_seconds=10.0,
    )
    port = await server.start(0)
    try:
        code, data = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {
                    "model": "subagent-flash",
                    "messages": [{"role": "user", "content": "Return number"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "num_test", "schema": {"type": "object"}},
                    },
                },
            ),
        )
        assert code == 200
        assert json.loads(data["choices"][0]["message"]["content"]) == {"val": 1.5}
        assert len(prompts) == 2
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_retry_failed_ignores_optional_illustration_tasks_before_export(
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    _create_test_db(
        db_path,
        book_id="b-ill",
        book_status="READY_TO_EXPORT",
        paused=False,
        tasks=[{"id": "t-ill-1", "task_type": "prepare_chapter_illustrations", "status": "failed"}],
    )
    commands: list[tuple[str, list[str]]] = []

    async def fake_cmd(
        cmd: list[str], label: str, *, cwd: Path, log_fn, check: bool = True
    ) -> tuple[int, str, str]:
        commands.append((label, cmd))
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-ill",
            "port": 18812,
            "resume_from": "retry_failed",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
        which_fn=lambda _name: None,
    )
    assert result["status"] == "completed"
    assert [lbl for lbl, _ in commands] == ["worker-retry", "export"]


# ---------------------------------------------------------------------------
# WP8-local: Schema compaction, UTF-8 byte ceiling, truncation refusal, metrics, progress monitor
# ---------------------------------------------------------------------------


def test_compact_schema_for_prompt_strips_metadata_but_preserves_property_names() -> None:
    original_schema: dict[str, Any] = {
        "title": "GlossaryCandidateSchema",
        "description": "Root schema metadata to strip",
        "type": "object",
        "$defs": {
            "Item": {
                "title": "ItemModel",
                "description": "Definition metadata to strip",
                "type": "object",
                "properties": {
                    "title": {
                        "title": "TitleFieldMeta",
                        "description": "Metadata on title property",
                        "type": "string",
                    },
                    "description": {
                        "title": "DescriptionFieldMeta",
                        "description": "Metadata on description property",
                        "anyOf": [
                            {"type": "string", "title": "StrBranch"},
                            {"type": "null", "description": "NullBranch"},
                        ],
                    },
                },
                "required": ["title", "description"],
                "additionalProperties": False,
            }
        },
        "properties": {
            "title": {"title": "RootTitleMeta", "type": "string"},
            "description": {"description": "RootDescMeta", "type": "string"},
            "items": {
                "title": "ItemsListMeta",
                "type": "array",
                "items": {"$ref": "#/$defs/Item"},
            },
        },
        "required": ["title", "description", "items"],
        "additionalProperties": False,
    }
    snapshot_before = json.dumps(original_schema, sort_keys=True)

    compacted = bridge_core.compact_schema_for_prompt(original_schema)

    # Original schema must not be mutated
    assert json.dumps(original_schema, sort_keys=True) == snapshot_before
    # Metadata stripped from root and $defs nodes
    assert "title" not in compacted
    assert "description" not in compacted
    assert "title" not in compacted["$defs"]["Item"]
    assert "description" not in compacted["$defs"]["Item"]
    # Real model fields named "title" and "description" inside "properties" are preserved
    assert compacted["properties"]["title"] == {"type": "string"}
    assert compacted["properties"]["description"] == {"type": "string"}
    assert compacted["$defs"]["Item"]["properties"]["title"] == {"type": "string"}
    assert compacted["$defs"]["Item"]["properties"]["description"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}]
    }

    # build_agent_prompt embeds compacted schema in prompt but returns original schema_obj
    prompt, schema_name, returned_schema, expect_json = bridge_core.build_agent_prompt(
        {
            "messages": [{"role": "user", "content": "Extract glossary"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "glossary_test", "schema": original_schema},
            },
        }
    )
    assert schema_name == "glossary_test"
    assert expect_json is True
    assert returned_schema == original_schema
    assert "Root schema metadata to strip" not in prompt
    assert "Definition metadata to strip" not in prompt
    assert '"title":{"type":"string"}' in prompt
    assert '"description":{"type":"string"}' in prompt


@pytest.mark.asyncio
async def test_bridge_hard_prompt_limit_rejects_before_worker_with_single_metric(
    tmp_path: Path,
) -> None:
    assert bridge_core.PROMPT_WARN_BYTES == 105_000
    assert bridge_core.PROMPT_TRUNCATION_RISK_BYTES == 112_000
    assert bridge_core.PROMPT_HARD_LIMIT_BYTES == 118_000

    logs: list[str] = []
    agent_fn, prompts, metas = _make_fake_agent(['{"ok": true}'])
    metrics_path = tmp_path / "bridge_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=logs.append,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
        hard_prompt_limit_bytes=600,
    )
    port = await server.start(0)
    try:
        # 250 Cyrillic characters = 500 UTF-8 bytes + prompt wrapper > 600 bytes (while chars < 600)
        cyrillic_text = "Приветмир" * 30
        code, data = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {
                    "model": "subagent-flash",
                    "messages": [{"role": "user", "content": cyrillic_text}],
                },
            ),
        )
        assert code == 400
        assert data["error"]["type"] == "invalid_request_error"
        assert data["error"]["code"] == "context_length_exceeded"
        assert "prompt_bytes=" in data["error"]["message"]
        # Worker must NOT have been invoked at all
        assert prompts == []
        assert metas == []

        live_metrics = _read_jsonl(metrics_path.with_suffix(".jsonl"))
        assert len(live_metrics) == 1
        entry = live_metrics[0]
        assert entry["status"] == "context_length_exceeded"
        assert entry["truncation_risk"] is True
        assert entry["prompt_bytes"] > 600
        assert entry["prompt_bytes"] > entry["prompt_chars"]
        assert entry["repair_errors"] == []
    finally:
        await server.stop()

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == live_metrics


@pytest.mark.asyncio
async def test_bridge_truncated_prompt_refusal_all_paths_single_metric(tmp_path: Path) -> None:
    # Negative sanity check: valid JSON mentioning truncation in a regular field is not a refusal
    assert (
        bridge_core._is_truncated_prompt_refusal(
            '{"note": "The prompt was truncated in the character dialogue."}'
        )
        is False
    )

    schema_req = {
        "model": "subagent-flash",
        "messages": [{"role": "user", "content": "Process chapter"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "chapter_schema",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            },
        },
    }
    plain_req = {
        "model": "subagent-flash",
        "messages": [{"role": "user", "content": "Say hello"}],
    }

    agent_fn, prompts, _ = _make_fake_agent(
        [
            # Call 1 (JSON schema, attempt 0): immediate truncation refusal -> no repair wasted
            "I cannot complete this request because the prompt was truncated in the middle.",
            # Call 2 (plain_text, expect_json=False): Russian truncation refusal
            "Промпт был обрезан посередине, невозможно выполнить запрос.",
            # Call 3 (JSON schema): attempt 0 invalid JSON, repair #1 returns truncation refusal
            '{"wrong": 1}',
            "The input prompt appears cut off and incomplete, missing required blocks.",
            # Call 4 (JSON schema): attempt 0 invalid, repair #1 invalid, repair #2 truncation refusal
            '{"wrong": 1}',
            '{"wrong": 2}',
            "Unable to process: the prompt was truncated before the schema.",
        ]
    )
    metrics_path = tmp_path / "bridge_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
    )
    port = await server.start(0)
    try:
        # Call 1: JSON schema first-response refusal
        code, data = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", schema_req))
        assert code == 400
        assert data["error"]["code"] == "context_length_exceeded"
        assert len(prompts) == 1

        # Call 2: plain_text refusal (detected BEFORE `if not expect_json:`)
        code, data = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", plain_req))
        assert code == 400
        assert data["error"]["code"] == "context_length_exceeded"
        assert len(prompts) == 2

        # Call 3: refusal on repair #1 (stops immediately without repair #2)
        code, data = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", schema_req))
        assert code == 400
        assert data["error"]["code"] == "context_length_exceeded"
        assert len(prompts) == 4

        # Call 4: refusal on repair #2
        code, data = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", schema_req))
        assert code == 400
        assert data["error"]["code"] == "context_length_exceeded"
        assert len(prompts) == 7

        # Exactly 1 metric record per HTTP call (no duplicate from outer `except Exception`)
        live_metrics = _read_jsonl(metrics_path.with_suffix(".jsonl"))
        assert len(live_metrics) == 4
        assert [m["status"] for m in live_metrics] == ["context_length_exceeded"] * 4
        assert all(m["truncation_risk"] is True for m in live_metrics)
        assert [m["bridge_repairs"] for m in live_metrics] == [0, 0, 1, 2]
        assert len(live_metrics[0]["repair_errors"]) == 0
        assert len(live_metrics[1]["repair_errors"]) == 0
        assert len(live_metrics[2]["repair_errors"]) == 1
        assert len(live_metrics[3]["repair_errors"]) == 2
    finally:
        await server.stop()

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == live_metrics


@pytest.mark.asyncio
async def test_bridge_metrics_record_prompt_bytes_truncation_risk_and_repair_errors(
    tmp_path: Path,
) -> None:
    logs: list[str] = []
    agent_fn, prompts, _ = _make_fake_agent(['{"wrong": 1}', '{"ok": true}', "ok-large"])
    metrics_path = tmp_path / "bridge_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=logs.append,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
        hard_prompt_limit_bytes=None,  # allow testing high-byte warning & truncation_risk
    )
    port = await server.start(0)
    try:
        # Call 1: small Cyrillic prompt with 1 local schema repair
        code, data = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {
                    "model": "subagent-pro",
                    "messages": [{"role": "user", "content": "Переведи фразу"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "ok_schema",
                            "schema": {
                                "type": "object",
                                "properties": {"ok": {"type": "boolean"}},
                                "required": ["ok"],
                                "additionalProperties": False,
                            },
                        },
                    },
                },
            ),
        )
        assert code == 200
        assert json.loads(data["choices"][0]["message"]["content"]) == {"ok": True}

        # Call 2: large Cyrillic prompt (>= PROMPT_TRUNCATION_RISK_BYTES) with hard limit disabled
        large_cyrillic = "А" * 60_000  # 120,000 UTF-8 bytes
        code, data = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {
                    "model": "subagent-flash",
                    "messages": [{"role": "user", "content": large_cyrillic}],
                },
            ),
        )
        assert code == 200
        assert data["choices"][0]["message"]["content"] == "ok-large"

        live_metrics = _read_jsonl(metrics_path.with_suffix(".jsonl"))
        assert len(live_metrics) == 2

        m0 = live_metrics[0]
        assert m0["prompt_bytes"] == len(prompts[0].encode("utf-8"))
        assert m0["prompt_bytes"] > m0["prompt_chars"]
        assert m0["truncation_risk"] is False
        assert m0["bridge_repairs"] == 1
        assert len(m0["repair_errors"]) == 1
        assert "missing required field" in m0["repair_errors"][0]

        m1 = live_metrics[1]
        assert m1["prompt_bytes"] >= bridge_core.PROMPT_TRUNCATION_RISK_BYTES
        assert m1["truncation_risk"] is True
        assert m1["repair_errors"] == []
        assert any("WARNING: large prompt" in line for line in logs)
    finally:
        await server.stop()

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == live_metrics


@pytest.mark.asyncio
async def test_run_cmd_progress_monitor_readonly_missing_db_and_clean_cancel(
    tmp_path: Path,
) -> None:
    # 1. Existing DB (read-only permissions) + bridge metrics -> periodic progress line logged
    db_path = tmp_path / "linguary.db"
    _create_test_db(
        db_path,
        book_id="b-prog",
        book_status="PROCESSING",
        tasks=[
            {"id": "t1", "task_type": "analyze_chapter", "status": "succeeded"},
            {"id": "t2", "task_type": "process_translation_unit", "status": "running"},
            {"id": "t3", "task_type": "process_translation_unit", "status": "pending"},
        ],
    )
    db_path.chmod(0o444)
    try:
        bridge = bridge_core.SubagentBridgeServer(
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            metrics_path=tmp_path / "metrics.json",
            initial_metrics=[
                {"call_id": 1, "status": "ok", "bridge_repairs": 1},
                {"call_id": 2, "status": "context_length_exceeded", "bridge_repairs": 0},
            ],
        )
        logs: list[str] = []
        rc, _, _ = await bridge_core.run_cmd(
            [sys.executable, "-c", "import time; time.sleep(0.2)"],
            "worker-test",
            cwd=tmp_path,
            log_fn=logs.append,
            db_path=db_path,
            progress_interval_seconds=0.05,
            bridge=bridge,
        )
        assert rc == 0
        progress_lines = [line for line in logs if line.startswith("[progress worker-test")]
        assert progress_lines
        assert "analyze_chapter:succeeded=1" in progress_lines[0]
        assert "process_translation_unit:running=1" in progress_lines[0]
        assert "llm_calls=2" in progress_lines[0]
        assert "ctx_exceeded=1" in progress_lines[0]
    finally:
        db_path.chmod(0o644)

    # 2. Missing DB -> ticks silently skipped, command still succeeds
    missing_db = tmp_path / "does_not_exist.db"
    logs_missing: list[str] = []
    rc, _, _ = await bridge_core.run_cmd(
        [sys.executable, "-c", "import time; time.sleep(0.15)"],
        "worker-missing",
        cwd=tmp_path,
        log_fn=logs_missing.append,
        db_path=missing_db,
        progress_interval_seconds=0.04,
    )
    assert rc == 0
    assert not any(line.startswith("[progress ") for line in logs_missing)

    # 3. DB without `processing_tasks` table -> OperationalError suppressed cleanly
    empty_db = tmp_path / "empty.db"
    con = sqlite3.connect(str(empty_db))
    con.execute("CREATE TABLE other (id INTEGER)")
    con.commit()
    con.close()
    assert bridge_core._read_progress_snapshot(empty_db) is None

    # 4. Cancellation cancels both subprocess and progress monitor cleanly
    task = asyncio.create_task(
        bridge_core.run_cmd(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            "worker-cancel",
            cwd=tmp_path,
            log_fn=lambda _m: None,
            db_path=db_path,
            progress_interval_seconds=0.05,
        )
    )
    await asyncio.sleep(0.12)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=3.0)


@pytest.mark.asyncio
async def test_bridge_relative_repair_budget_scales_and_skips_when_exhausted(
    tmp_path: Path,
) -> None:
    # 1. Verify relative budget scaling for production (600s) and test (10s) timeouts
    prod_server = bridge_core.SubagentBridgeServer(
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "prod_metrics.json",
        timeout_seconds=600.0,
    )
    sm_prod, min_prod, dl_prod = prod_server._compute_repair_budget(1000.0)
    assert sm_prod == 15.0
    assert min_prod == 30.0
    assert dl_prod == 1585.0

    test_server = bridge_core.SubagentBridgeServer(
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "test_metrics.json",
        timeout_seconds=10.0,
    )
    sm_test, min_test, dl_test = test_server._compute_repair_budget(100.0)
    assert sm_test == 1.0
    assert min_test == 2.5
    assert dl_test == 109.0

    # 2. When remaining budget < min_repair_budget, repair is skipped cleanly -> raw_passthrough
    async def slow_invalid(_prompt: str) -> str:
        await asyncio.sleep(0.42)
        return '{"wrong": 1}'

    logs: list[str] = []
    agent_fn, prompts, _ = _make_fake_agent([slow_invalid, '{"ok": true}'])
    metrics_path = tmp_path / "budget_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=logs.append,
        metrics_path=metrics_path,
        timeout_seconds=0.6,  # safety_margin=0.06, min_repair_budget=0.15, deadline=t0+0.54
    )
    port = await server.start(0)
    schema_req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Return ok"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_schema",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            },
        },
    }
    try:
        code, data = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", schema_req))
        assert code == 200
        assert data["choices"][0]["message"]["content"] == '{"wrong": 1}'
        assert len(prompts) == 1  # repair was NOT attempted
        assert any("skipping local schema repair" in line for line in logs)
    finally:
        await server.stop()

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(saved) == 1
    assert saved[0]["status"] == "raw_passthrough"
    assert saved[0]["bridge_repairs"] == 0


@pytest.mark.asyncio
async def test_bridge_metrics_append_only_jsonl_finalize_and_resume_merge(
    tmp_path: Path,
) -> None:
    metrics_path = tmp_path / "bridge_metrics.json"
    jsonl_path = metrics_path.with_suffix(".jsonl")
    agent_fn, _, _ = _make_fake_agent(["first", "second"])
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
    )
    port = await server.start(0)
    try:
        for text in ("one", "two"):
            code, _ = await _raw_http_exchange(
                port,
                _http_post_json(
                    "/v1/chat/completions",
                    {"model": "subagent-flash", "messages": [{"role": "user", "content": text}]},
                ),
            )
            assert code == 200

        # Live calls write append-only .jsonl without rewriting .json on every call
        assert jsonl_path.is_file()
        assert not metrics_path.exists()
        live = _read_jsonl(jsonl_path)
        assert [m["call_id"] for m in live] == [1, 2]
    finally:
        await server.stop()

    # stop() atomically finalizes bridge_metrics.json
    assert metrics_path.is_file()
    finalized = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert [m["call_id"] for m in finalized] == [1, 2]

    # Simulate an uncommitted crash call #3 + duplicate #2 + partial corrupt line in .jsonl
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"call_id": 2, "status": "ok", "bridge_repairs": 0}) + "\n")
        handle.write(json.dumps({"call_id": 3, "status": "ok", "bridge_repairs": 1}) + "\n")
        handle.write('{"call_id": 4, "truncated\n')

    merged = bridge_core.load_existing_metrics(metrics_path)
    assert [m["call_id"] for m in merged] == [1, 2, 3]
    assert merged[2]["bridge_repairs"] == 1

    # Verify resume_from merges existing .json + .jsonl and preserves them after stop()
    work_dir = tmp_path / "resume_work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    _create_test_db(db_path, book_id="b-res", book_status="READY_TO_EXPORT", paused=False)
    res_metrics = work_dir / "bridge_metrics.json"
    res_metrics.write_text(json.dumps([{"call_id": 1, "status": "ok", "bridge_repairs": 0}]), encoding="utf-8")
    res_metrics.with_suffix(".jsonl").write_text(
        json.dumps({"call_id": 2, "status": "ok", "bridge_repairs": 2}) + "\n",
        encoding="utf-8",
    )

    async def fake_cmd(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-res",
            "port": 18820,
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    assert result["total_llm_calls"] == 2
    assert result["quality_summary"]["bridge_repairs"] == 2
    merged_saved = json.loads(res_metrics.read_text(encoding="utf-8"))
    assert [m["call_id"] for m in merged_saved] == [1, 2]


def test_progress_snapshot_book_filter_phase_sections_and_running_fallback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "progress.db"
    _create_test_db(
        db_path,
        book_id="book-a",
        book_status="ANALYZING",
        tasks=[
            {"id": "a1", "book_id": "book-a", "task_type": "analyze_chapter", "scope_id": "sec-1", "status": "succeeded"},
            {"id": "a2", "book_id": "book-a", "task_type": "analyze_chapter", "scope_id": "sec-2", "status": "running"},
            {"id": "a3", "book_id": "book-a", "task_type": "analyze_chapter", "scope_id": "sec-3", "status": "pending"},
            # Noise from another book must be excluded when book_id="book-a"
            {"id": "b1", "book_id": "book-b", "task_type": "analyze_chapter", "scope_id": "b-sec-1", "status": "failed"},
        ],
    )
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(
            """
            CREATE TABLE sections (
                id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                title TEXT NOT NULL,
                "order" INTEGER NOT NULL
            );
            CREATE TABLE chapter_analyses (
                id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                section_id TEXT NOT NULL
            );
            """
        )
        con.executemany(
            'INSERT INTO sections (id, book_id, title, "order") VALUES (?, ?, ?, ?)',
            [
                ("sec-1", "book-a", "Chapter One", 1),
                ("sec-2", "book-a", "Chapter Two", 2),
                ("sec-3", "book-a", "Chapter Three", 3),
                ("b-sec-1", "book-b", "Other Book Ch1", 1),
            ],
        )
        con.execute(
            "INSERT INTO chapter_analyses (id, book_id, section_id) VALUES ('ca-1', 'book-a', 'sec-1')"
        )
        con.execute(
            "INSERT INTO chapter_analyses (id, book_id, section_id) VALUES ('ca-b1', 'book-b', 'b-sec-1')"
        )
        con.commit()
    finally:
        con.close()

    # 1. Analysis phase with book_id filter: sections=1/3, running=[Chapter Two], no book-b leak
    snap_analyze = bridge_core._read_progress_snapshot(db_path, book_id="book-a")
    assert snap_analyze is not None
    assert "sections=1/3" in snap_analyze
    assert "running=[Chapter Two]" in snap_analyze
    assert "failed=" not in snap_analyze
    assert "Other Book" not in snap_analyze

    # 2. Processing phase with unit-level scope_id (process_translation_unit) -> fallback to task_type + count
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("UPDATE books SET status = 'PROCESSING' WHERE id = 'book-a'")
        con.execute("DELETE FROM processing_tasks WHERE book_id = 'book-a'")
        con.executemany(
            "INSERT INTO processing_tasks (id, book_id, task_type, scope_id, status) VALUES (?, ?, ?, ?, ?)",
            [
                ("p1", "book-a", "chapter_correction", "sec-1", "succeeded"),
                ("p2", "book-a", "process_translation_unit", "unit-42", "running"),
                ("p3", "book-a", "process_translation_unit", "unit-43", "running"),
            ],
        )
        con.commit()
    finally:
        con.close()

    snap_proc = bridge_core._read_progress_snapshot(db_path, book_id="book-a")
    assert snap_proc is not None
    assert "translated=1/3, corrected=1/3" in snap_proc
    assert "running=[process_translation_unit (2 running)]" in snap_proc

    # 3. Processing phase with section-level scope_id (chapter_correction) -> chapter title
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("DELETE FROM processing_tasks WHERE book_id = 'book-a'")
        con.executemany(
            "INSERT INTO processing_tasks (id, book_id, task_type, scope_id, status) VALUES (?, ?, ?, ?, ?)",
            [
                ("c1", "book-a", "chapter_correction", "sec-1", "succeeded"),
                ("c2", "book-a", "chapter_correction", "sec-2", "succeeded"),
                ("c3", "book-a", "chapter_correction", "sec-3", "running"),
            ],
        )
        con.commit()
    finally:
        con.close()

    snap_corr = bridge_core._read_progress_snapshot(db_path, book_id="book-a")
    assert snap_corr is not None
    assert "translated=3/3, corrected=2/3" in snap_corr
    assert "running=[Chapter Three]" in snap_corr

    # 4. Graceful fallback when DB has no `sections` or `chapter_analyses` table (_create_test_db)
    minimal_db = tmp_path / "minimal.db"
    _create_test_db(
        minimal_db,
        book_id="b-min",
        book_status="PROCESSING",
        tasks=[
            {"id": "m1", "task_type": "process_translation_unit", "scope_id": "unit-1", "status": "running"},
        ],
    )
    snap_min = bridge_core._read_progress_snapshot(minimal_db, book_id="b-min")
    assert snap_min is not None
    assert "sections=" not in snap_min
    assert "translated=" not in snap_min
    assert "running=[process_translation_unit (1 running)]" in snap_min
    assert "process_translation_unit:running=1" in snap_min


@pytest.mark.asyncio
async def test_quality_summary_and_seed_first_chapter_forwarding(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    epub = tmp_path / "sample.epub"
    epub.write_bytes(b"fake-input-epub")
    output_epub = work_dir / "sample-out.epub"

    # Populate rich SQLite tables to verify quality_summary aggregation
    _create_test_db(db_path, book_id="b-qual", book_status="READY_TO_EXPORT", paused=False)
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(
            """
            CREATE TABLE import_warnings (id INTEGER PRIMARY KEY, book_id TEXT NOT NULL, kind TEXT, message TEXT);
            CREATE TABLE processing_runs (id TEXT PRIMARY KEY, book_id TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE result_warnings (id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, block_id TEXT, kind TEXT, message TEXT);
            CREATE TABLE llm_call_logs (id TEXT PRIMARY KEY, book_id TEXT NOT NULL, attempt INTEGER NOT NULL, success INTEGER NOT NULL);
            CREATE TABLE correction_candidates (
                candidate_id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                state TEXT NOT NULL
            );
            CREATE TABLE block_results (
                id INTEGER PRIMARY KEY,
                run_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                pronunciation_assistances_json TEXT
            );
            """
        )
        con.execute("INSERT INTO import_warnings (book_id, kind, message) VALUES ('b-qual', 'empty_decoration', 'agg')")
        con.execute("INSERT INTO processing_runs (id, book_id, status, created_at) VALUES ('run-1', 'b-qual', 'active', '2026-01-01T00:00:00Z')")
        con.executemany(
            "INSERT INTO result_warnings (run_id, block_id, kind, message) VALUES (?, ?, ?, ?)",
            [("run-1", "blk-1", "glossary", "w1"), ("run-1", "blk-2", "style", "w2")],
        )
        con.executemany(
            "INSERT INTO llm_call_logs (id, book_id, attempt, success) VALUES (?, ?, ?, ?)",
            [
                ("c1", "b-qual", 1, 1),
                ("c2", "b-qual", 1, 0),
                ("c3", "b-qual", 2, 1),  # retry #1
                ("c4", "b-qual", 3, 1),  # retry #2
            ],
        )
        con.executemany(
            "INSERT INTO correction_candidates (candidate_id, book_id, run_id, state) VALUES (?, ?, ?, ?)",
            [
                ("cand-1", "b-qual", "run-1", "auto_applied"),
                ("cand-2", "b-qual", "run-1", "auto_rejected"),
                ("cand-3", "b-qual", "run-1", "auto_rejected"),
                ("cand-4", "b-qual", "run-1", "awaiting_human"),
            ],
        )
        con.execute(
            "INSERT INTO block_results (run_id, block_id, pronunciation_assistances_json) VALUES (?, ?, ?)",
            ("run-1", "blk-1", json.dumps([{"form": "colonel"}, {"form": "though"}])),
        )
        con.commit()
    finally:
        con.close()

    # 1. Direct read_quality_summary does NOT silently substitute DB IPA count when EPUB is absent
    summary_db = bridge_core.read_quality_summary(
        db_path,
        "b-qual",
        bridge_metrics=[{"call_id": 1, "bridge_repairs": 3}],
        epubcheck_summary=bridge_core.EpubCheckSummary(status="passed"),
    )
    assert summary_db == {
        "import_warnings": 1,
        "result_warnings": 2,
        "warnings_total": 3,
        "llm_retries": 2,
        "llm_validation_rejections": 1,
        "bridge_repairs": 3,
        "auto_applied": 1,
        "auto_rejected": 2,
        "awaiting_human": 1,
        "ipa_notes_count": None,
        "ipa_db_total": 2,
        "ipa_epub_rendered": None,
        "ipa_epub_standalone": None,
        "ipa_epub_in_notes": None,
        "epubcheck_status": "passed",
    }

    # 2. When exported EPUB zip exists with chapter XHTML, IPA counts split standalone vs in-notes
    #    (including multi-class and single-quoted attributes) and ignore lg-ipa-form, data-class, and ipa-key.xhtml.
    with zipfile.ZipFile(output_epub, "w") as zf:
        zf.writestr(
            "OEBPS/ch1.xhtml",
            '<html><body><ol class="lg-notes">'
            '<li><span class="lg-ipa-form">yawned</span> <span class="foo lg-ipa bar">/jɔːnd/</span></li>'
            "<li><span class='lg-ipa'>/ðəʊ/</span></li>"
            '<li><span data-class="lg-ipa">/fake/</span><span class="lg-ipa">/θruː/</span></li>'
            '<li class="lg-note-plain lg-ipa-group">'
            '<span class="lg-ipa-item" id="n-ipa-1"><span class="lg-term">mysterious</span> '
            '<span class="lg-ipa">/mɪˈstɪərɪəs/</span></span>'
            "</li>"
            "</ol></body></html>",
        )
        zf.writestr("OEBPS/ipa-key.xhtml", '<html><body><span class="lg-ipa">/iː/</span></body></html>')

    summary_epub = bridge_core.read_quality_summary(
        db_path,
        "b-qual",
        output_epub=output_epub,
        bridge_metrics=[],
        epubcheck_summary=bridge_core.EpubCheckSummary(status="passed_with_warnings", warnings=1),
    )
    assert summary_epub["ipa_db_total"] == 2
    assert summary_epub["ipa_epub_rendered"] == 4  # excludes ipa-key.xhtml
    assert summary_epub["ipa_epub_standalone"] == 1
    assert summary_epub["ipa_epub_in_notes"] == 3
    assert summary_epub["ipa_notes_count"] == 4
    assert summary_epub["llm_validation_rejections"] == 1
    assert summary_epub["epubcheck_status"] == "passed_with_warnings"

    # 3. Verify --seed-first-chapter forwarding and quality_summary in run_workflow_main output
    commands: list[tuple[str, list[str]]] = []

    async def fake_cmd(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        if label == "worker-analyze":
            c = sqlite3.connect(str(db_path))
            c.execute("UPDATE books SET status = 'GLOSSARY_REVIEW' WHERE id = 'b-qual'")
            c.commit()
            c.close()
        if label == "export":
            report = output_epub.with_suffix(".epubcheck.json")
            report.write_text(
                json.dumps({"checker": {"nFatal": 0, "nError": 0, "nWarning": 0}, "messages": []}),
                encoding="utf-8",
            )
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "output_epub": str(output_epub),
            "work_dir": str(work_dir),
            "book_id": "b-qual",
            "port": 18821,
            "resume_from": "analyze",
            "sequential_analysis": False,
            "seed_first_chapter": True,
            "auto_accept_glossary": True,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    analyze_cmds = [cmd for lbl, cmd in commands if lbl == "analyze"]
    assert len(analyze_cmds) == 1
    assert "--seed-first-chapter" in analyze_cmds[0]
    assert "quality_summary" in result
    assert result["quality_summary"]["auto_rejected"] == 2
    assert result["quality_summary"]["awaiting_human"] == 1
    assert result["quality_summary"]["warnings_total"] == 3
    assert result["quality_summary"]["llm_retries"] == 2
    assert result["quality_summary"]["epubcheck_status"] == "passed"

    # Also verify seed_first_chapter=False forwards --no-seed-first-chapter
    commands.clear()
    await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "output_epub": str(output_epub),
            "work_dir": str(work_dir),
            "book_id": "b-qual",
            "port": 18822,
            "resume_from": "analyze",
            "seed_first_chapter": False,
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    analyze_cmds_false = [cmd for lbl, cmd in commands if lbl == "analyze"]
    assert len(analyze_cmds_false) == 1
    assert "--no-seed-first-chapter" in analyze_cmds_false[0]


# ---------------------------------------------------------------------------
# WP3.2-local: Presets, Stage 3 TOML config, concurrency=8, telemetry
# ---------------------------------------------------------------------------


def test_bridge_presets_and_explicit_arg_overrides() -> None:
    # Default (omitted preset) resolves to "balanced"
    preset_name, balanced = bridge_core.resolve_preset_options({})
    assert preset_name == "balanced"
    assert balanced["concurrency"] == 6
    assert balanced["sequential_analysis"] is True
    assert balanced["seed_first_chapter"] is None
    assert balanced["narrative_tier"] == "flash"
    assert balanced["pedagogical_tier"] == "pro"
    assert balanced["processing_tier"] == "pro"
    assert balanced["correction_tier"] == "pro"
    assert balanced["default_tier"] == "pro"
    assert balanced["max_unit_blocks"] == 36
    assert balanced["max_unit_source_chars"] == 8000
    assert balanced["max_correction_request_bytes"] == 95000
    assert balanced["correction_mode"] == "flagged_only"
    assert balanced["extract_scene_visual_facts"] is False

    # fast_parallel preset
    preset_name, fast = bridge_core.resolve_preset_options({"preset": "fast_parallel"})
    assert preset_name == "fast_parallel"
    assert fast["concurrency"] == 10
    assert fast["sequential_analysis"] is False
    assert fast["seed_first_chapter"] is True
    assert fast["narrative_tier"] == "flash"
    assert fast["pedagogical_tier"] == "flash"
    assert fast["processing_tier"] == "pro"
    assert fast["correction_tier"] == "pro"
    assert fast["correction_review_tier"] == "flash"
    assert fast["default_tier"] == "pro"
    assert fast["max_unit_blocks"] == 38
    assert fast["max_unit_source_chars"] == 9500
    assert fast["max_correction_request_bytes"] == 95000
    assert fast["correction_mode"] == "flagged_only"
    assert fast["extract_scene_visual_facts"] is False

    # max_quality preset
    preset_name, quality = bridge_core.resolve_preset_options({"preset": "max_quality"})
    assert preset_name == "max_quality"
    assert quality["concurrency"] == 6
    assert quality["sequential_analysis"] is True
    assert quality["seed_first_chapter"] is None
    assert quality["pedagogical_tier"] == "pro"
    assert quality["max_unit_blocks"] == 28
    assert quality["max_unit_source_chars"] == 8000
    assert quality["max_correction_request_bytes"] == 95000
    assert quality["correction_mode"] == "full"
    assert quality["extract_scene_visual_facts"] is False

    # debug preset
    preset_name, debug = bridge_core.resolve_preset_options({"preset": "debug"})
    assert preset_name == "debug"
    assert debug["concurrency"] == 4
    assert debug["sequential_analysis"] is False
    assert debug["seed_first_chapter"] is False
    assert debug["narrative_tier"] == "flash"
    assert debug["pedagogical_tier"] == "flash"
    assert debug["processing_tier"] == "flash"
    assert debug["correction_tier"] == "flash"
    assert debug["default_tier"] == "flash"
    assert debug["max_unit_blocks"] == 36
    assert debug["max_unit_source_chars"] == 8000
    assert debug["max_correction_request_bytes"] == 95000
    assert debug["correction_mode"] == "off"
    assert debug["extract_scene_visual_facts"] is False

    # Explicit args override preset values while preserving other preset defaults
    preset_name, overridden = bridge_core.resolve_preset_options(
        {
            "preset": "fast_parallel",
            "concurrency": 12,
            "correction_mode": "off",
            "max_unit_blocks": 24,
            "extract_scene_visual_facts": "true",
        }
    )
    assert preset_name == "fast_parallel"
    assert overridden["concurrency"] == 12
    assert overridden["correction_mode"] == "off"
    assert overridden["max_unit_blocks"] == 24
    assert overridden["extract_scene_visual_facts"] is True
    # Preserved from fast_parallel
    assert overridden["max_unit_source_chars"] == 9500
    assert overridden["pedagogical_tier"] == "flash"
    assert overridden["sequential_analysis"] is False
    assert overridden["seed_first_chapter"] is True

    # Unknown preset is rejected
    with pytest.raises(ValueError, match="preset"):
        bridge_core.resolve_preset_options({"preset": "turbo_invalid"})

    # Invalid correction_mode is rejected
    with pytest.raises(ValueError, match="correction_mode"):
        bridge_core.resolve_preset_options({"preset": "balanced", "correction_mode": "partial"})

    # Invalid max_unit_blocks and max_correction_request_bytes are rejected
    for bad_blocks in (0, -2, True, False):
        with pytest.raises(ValueError, match="max_unit_blocks"):
            bridge_core.resolve_preset_options({"preset": "balanced", "max_unit_blocks": bad_blocks})
    for bad_bytes in (0, 1024, 16_383, False):
        with pytest.raises(ValueError, match="max_correction_request_bytes"):
            bridge_core.resolve_preset_options(
                {"preset": "balanced", "max_correction_request_bytes": bad_bytes}
            )


def test_write_config_stage3_fields_in_valid_toml(tmp_path: Path) -> None:
    from linguary.adapters.config import load_settings

    config_path = tmp_path / "stage3_bridge.toml"
    bridge_core.write_config(
        config_path,
        port=18787,
        data_root=tmp_path / "data",
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-flash",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        timeout_seconds=600,
        max_attempts=2,
        auto_accept_glossary=True,
        sequential_analysis=False,
        concurrency=8,
        reader_level="a2",
        max_unit_blocks=36,
        max_unit_source_chars=10000,
        max_correction_request_bytes=95000,
        correction_mode="flagged_only",
        extract_scene_visual_facts=False,
    )
    parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert parsed["llm"]["max_unit_blocks"] == 36
    assert parsed["llm"]["max_unit_source_chars"] == 10000
    assert parsed["llm"]["max_correction_request_bytes"] == 95000
    assert parsed["checks"]["correction_mode"] == "flagged_only"
    assert parsed["checks"]["extract_scene_visual_facts"] is False
    assert parsed["checks"]["sequential_analysis"] is False
    assert parsed["worker"]["concurrency"] == 8

    # Generated TOML must load cleanly through Linguary's real AppSettings loader!
    loaded = load_settings(environ={}, config_path=config_path)
    assert loaded.llm.max_unit_blocks == 36
    assert loaded.llm.max_unit_source_chars == 10000
    assert loaded.llm.max_correction_request_bytes == 95000
    assert loaded.checks.correction_mode == "flagged_only"
    assert loaded.checks.extract_scene_visual_facts is False
    assert loaded.checks.sequential_analysis is False
    assert loaded.worker.concurrency == 8
    assert loaded.reading.normalized_level == "a2"

    # write_config also rejects invalid max_unit_blocks / max_correction_request_bytes
    with pytest.raises(ValueError, match="max_unit_blocks"):
        bridge_core.write_config(
            tmp_path / "bad_blocks.toml",
            port=18787,
            data_root=tmp_path / "data",
            default_model="subagent-pro",
            narrative_model="subagent-flash",
            pedagogical_model="subagent-flash",
            processing_model="subagent-pro",
            correction_model="subagent-pro",
            timeout_seconds=600,
            max_attempts=2,
            auto_accept_glossary=True,
            sequential_analysis=False,
            concurrency=8,
            reader_level="a2",
            max_unit_blocks=0,
        )
    with pytest.raises(ValueError, match="max_correction_request_bytes"):
        bridge_core.write_config(
            tmp_path / "bad_bytes.toml",
            port=18787,
            data_root=tmp_path / "data",
            default_model="subagent-pro",
            narrative_model="subagent-flash",
            pedagogical_model="subagent-flash",
            processing_model="subagent-pro",
            correction_model="subagent-pro",
            timeout_seconds=600,
            max_attempts=2,
            auto_accept_glossary=True,
            sequential_analysis=False,
            concurrency=8,
            reader_level="a2",
            max_correction_request_bytes=16_383,
        )


@pytest.mark.asyncio
async def test_run_workflow_main_applies_preset_and_overrides_to_toml_and_rejects_unknown(
    tmp_path: Path,
) -> None:
    epub = tmp_path / "book.epub"
    epub.write_bytes(b"fake-epub")
    work_dir = tmp_path / "work"

    # Unknown preset fails fast
    with pytest.raises(ValueError, match="preset"):
        await bridge_core.run_workflow_main(
            args={
                "epub_path": str(epub),
                "work_dir": str(work_dir),
                "book_id": "b-bad",
                "port": 18830,
                "preset": "nonexistent",
            },
            agent_fn=_make_fake_agent([])[0],
            log_fn=lambda _m: None,
            phase_fn=lambda _p: None,
            workspaces=[tmp_path],
            run_cmd_fn=lambda *a, **kw: None,
        )

    # fast_parallel with explicit concurrency=10 and correction_mode="off"
    commands: list[tuple[str, list[str]]] = []

    async def fake_cmd(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir),
            "book_id": "b-fast",
            "port": 18831,
            "preset": "fast_parallel",
            "concurrency": 10,
            "correction_mode": "off",
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    assert result["status"] == "awaiting_glossary_review"
    parsed_cfg = tomllib.loads((work_dir / "linguary_bridge.toml").read_text(encoding="utf-8"))
    assert parsed_cfg["worker"]["concurrency"] == 10
    assert parsed_cfg["llm"]["pedagogical_analysis_model"] == "subagent-flash"
    assert parsed_cfg["llm"]["processing_model"] == "subagent-pro"
    assert parsed_cfg["llm"]["max_unit_blocks"] == 38
    assert parsed_cfg["llm"]["max_unit_source_chars"] == 9500
    assert parsed_cfg["llm"]["max_correction_request_bytes"] == 95000
    assert parsed_cfg["checks"]["sequential_analysis"] is False
    assert parsed_cfg["checks"]["correction_mode"] == "off"
    assert parsed_cfg["checks"]["extract_scene_visual_facts"] is False
    analyze_cmds = [cmd for lbl, cmd in commands if lbl == "analyze"]
    assert len(analyze_cmds) == 1
    assert "--seed-first-chapter" in analyze_cmds[0]


@pytest.mark.asyncio
async def test_bridge_handles_8_concurrent_requests_and_reports_max_in_flight_and_stage_summary(
    tmp_path: Path,
) -> None:
    in_flight_reached_8 = asyncio.Event()
    release_all = asyncio.Event()
    currently_active = 0

    async def barrier_worker(_prompt: str) -> str:
        nonlocal currently_active
        currently_active += 1
        if currently_active >= 8:
            in_flight_reached_8.set()
        await asyncio.wait_for(release_all.wait(), timeout=5.0)
        currently_active -= 1
        return '{"ok": true}'

    agent_fn, _, _ = _make_fake_agent([barrier_worker] * 8)
    metrics_path = tmp_path / "concurrent_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
    )
    port = await server.start(0)
    try:
        def _req(schema_name: str) -> bytes:
            return _http_post_json(
                "/v1/chat/completions",
                {
                    "model": "subagent-pro",
                    "messages": [{"role": "user", "content": f"run {schema_name}"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "schema": {
                                "type": "object",
                                "properties": {"ok": {"type": "boolean"}},
                                "required": ["ok"],
                                "additionalProperties": False,
                            },
                        },
                    },
                },
            )

        schemas = ["translate_unit"] * 6 + ["chapter_correction"] * 2
        tasks = [asyncio.create_task(_raw_http_exchange(port, _req(name))) for name in schemas]
        await asyncio.wait_for(in_flight_reached_8.wait(), timeout=3.0)
        assert server.in_flight == 8
        assert server.max_in_flight >= 8
        release_all.set()
        responses = await asyncio.gather(*tasks)
        assert all(code == 200 for code, _ in responses)
        assert server.in_flight == 0
        assert server.max_in_flight == 8

        summary = server.stage_summary()
        assert set(summary.keys()) == {"translate_unit", "chapter_correction"}
        assert summary["translate_unit"]["calls"] == 6
        assert summary["chapter_correction"]["calls"] == 2
        assert "avg_elapsed_seconds" in summary["translate_unit"]
        assert "p95_elapsed_seconds" in summary["translate_unit"]
        assert summary["translate_unit"]["p95_elapsed_seconds"] >= 0.0
    finally:
        await server.stop()

    # Verify final workflow report includes max_in_flight and stage_summary
    work_dir = tmp_path / "report_work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    _create_test_db(db_path, book_id="b-rep", book_status="READY_TO_EXPORT", paused=False)
    res_metrics = work_dir / "bridge_metrics.json"
    res_metrics.write_text(
        json.dumps(
            [
                {"call_id": 1, "schema_name": "translate_unit", "status": "ok", "elapsed_seconds": 1.0, "bridge_repairs": 0},
                {"call_id": 2, "schema_name": "translate_unit", "status": "ok", "elapsed_seconds": 2.0, "bridge_repairs": 1},
                {"call_id": 3, "schema_name": "translate_unit", "status": "ok", "elapsed_seconds": 10.0, "bridge_repairs": 0},
                {"call_id": 4, "schema_name": "narrative_analysis", "status": "ok", "elapsed_seconds": 4.0, "bridge_repairs": 0},
            ]
        ),
        encoding="utf-8",
    )

    async def fake_export(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-rep",
            "port": 18832,
            "preset": "max_quality",
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export,
    )
    assert result["status"] == "completed"
    assert result["preset"] == "max_quality"
    assert "max_in_flight" in result
    assert isinstance(result["max_in_flight"], int)
    assert "stage_summary" in result
    assert result["stage_summary"]["translate_unit"]["calls"] == 3
    assert result["stage_summary"]["translate_unit"]["avg_elapsed_seconds"] == pytest.approx(4.33, abs=0.01)
    assert result["stage_summary"]["translate_unit"]["p95_elapsed_seconds"] == 10.0
    assert result["stage_summary"]["narrative_analysis"]["calls"] == 1
    assert result["stage_summary"]["narrative_analysis"]["avg_elapsed_seconds"] == 4.0
    assert result["stage_summary"]["narrative_analysis"]["p95_elapsed_seconds"] == 4.0


# ---------------------------------------------------------------------------
# Task 7: Non-empty 500 errors, 720s pro timeout & near_timeout_calls, safe resume_from
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generic_exception_with_empty_message_returns_non_empty_500(tmp_path: Path) -> None:
    logs: list[str] = []
    metrics_path = tmp_path / "metrics_empty_err.json"
    agent_fn, _, _ = _make_fake_agent([RuntimeError("")])
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=logs.append,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
    )
    port = await server.start(0)
    try:
        code, body = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {"model": "subagent-flash", "messages": [{"role": "user", "content": "ping"}]},
            ),
        )
        assert code == 500
        err_msg = body["error"]["message"]
        assert isinstance(err_msg, str) and err_msg.strip() != ""
        assert "RuntimeError" in err_msg
    finally:
        await server.stop()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(metrics) == 1
    assert metrics[0]["status"] != "error: "
    assert "RuntimeError" in metrics[0]["status"]


@pytest.mark.asyncio
async def test_pro_presets_default_timeout_720_and_near_timeout_calls(tmp_path: Path) -> None:
    for preset in ("balanced", "max_quality", "fast_parallel"):
        _, resolved = bridge_core.resolve_preset_options({"preset": preset})
        assert resolved["timeout_seconds"] == 720

    _, debug_resolved = bridge_core.resolve_preset_options({"preset": "debug"})
    assert debug_resolved["timeout_seconds"] == 600

    _, explicit = bridge_core.resolve_preset_options({"preset": "balanced", "timeout_seconds": 900})
    assert explicit["timeout_seconds"] == 900

    # stage_summary counts near_timeout_calls strictly above 0.75 * timeout_seconds
    server = bridge_core.SubagentBridgeServer(
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "near_timeout_metrics.json",
        timeout_seconds=100.0,
        initial_metrics=[
            {"call_id": 1, "schema_name": "pedagogical", "status": "ok", "elapsed_seconds": 75.0},
            {"call_id": 2, "schema_name": "pedagogical", "status": "ok", "elapsed_seconds": 75.1},
            {"call_id": 3, "schema_name": "pedagogical", "status": "timeout", "elapsed_seconds": 100.0},
            {"call_id": 4, "schema_name": "narrative", "status": "ok", "elapsed_seconds": 12.0},
        ],
    )
    summary = server.stage_summary()
    assert summary["pedagogical"]["near_timeout_calls"] == 2
    assert summary["narrative"]["near_timeout_calls"] == 0

    # Workflow logs warning when near_timeout_calls > 0 on report finalization
    work_dir = tmp_path / "near_timeout_work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    _create_test_db(db_path, book_id="b-nt", book_status="READY_TO_EXPORT", paused=False)
    (work_dir / "bridge_metrics.json").write_text(
        json.dumps(
            [
                {
                    "call_id": 1,
                    "schema_name": "pedagogical",
                    "status": "ok",
                    "elapsed_seconds": 600.0,
                    "bridge_repairs": 0,
                }
            ]
        ),
        encoding="utf-8",
    )
    wf_logs: list[str] = []

    async def fake_export(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-nt",
            "port": 18841,
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=wf_logs.append,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export,
    )
    assert result["stage_summary"]["pedagogical"]["near_timeout_calls"] == 1
    assert any("near_timeout" in line.lower() or "75%" in line for line in wf_logs)


@pytest.mark.asyncio
async def test_resume_from_preserves_existing_config_including_reader_level_and_auto_accept(
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "resume_cfg_work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    config_path = work_dir / "linguary_bridge.toml"

    bridge_core.write_config(
        config_path,
        port=18845,
        data_root=work_dir / "linguary_data",
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-flash",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        timeout_seconds=840,
        max_attempts=4,
        auto_accept_glossary=False,
        sequential_analysis=False,
        concurrency=8,
        reader_level="b1",
        max_unit_blocks=20,
        max_unit_source_chars=6000,
        max_correction_request_bytes=80000,
        correction_mode="off",
        extract_scene_visual_facts=True,
    )
    _create_test_db(
        db_path,
        book_id="b-keep",
        book_status="ANALYZING",
        paused=False,
        tasks=[{"id": "t-an1", "task_type": "analyze_chapter", "status": "failed"}],
    )

    commands: list[tuple[str, list[str]]] = []

    async def fake_retry_to_glossary(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        if label == "worker-retry":
            con = sqlite3.connect(str(db_path))
            con.execute("UPDATE processing_tasks SET status='succeeded' WHERE id='t-an1'")
            con.execute("UPDATE books SET status='GLOSSARY_REVIEW' WHERE id='b-keep'")
            con.commit()
            con.close()
        return 0, "", ""

    # 1. Resume without repeating reader_level, auto_accept_glossary, concurrency, correction_mode, etc.
    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-keep",
            "resume_from": "retry_failed",
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_retry_to_glossary,
    )
    # Preserved auto_accept_glossary=False stops at awaiting_glossary_review!
    assert result["status"] == "awaiting_glossary_review"
    assert result["reader_level"] == "b1"
    assert "--reader-level" in commands[0][1]
    level_idx = commands[0][1].index("--reader-level")
    assert commands[0][1][level_idx + 1] == "b1"

    parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert parsed["reading"]["reader_level"] == "b1"
    assert parsed["checks"]["auto_approve_glossary"] is False
    assert parsed["worker"]["concurrency"] == 8
    assert parsed["checks"]["correction_mode"] == "off"
    assert parsed["checks"]["sequential_analysis"] is False
    assert parsed["checks"]["extract_scene_visual_facts"] is True
    assert parsed["llm"]["timeout_seconds"] == 840
    assert parsed["llm"]["max_attempts"] == 4
    assert parsed["llm"]["max_unit_blocks"] == 20
    assert parsed["llm"]["max_unit_source_chars"] == 6000
    assert parsed["llm"]["max_correction_request_bytes"] == 80000
    assert parsed["llm"]["pedagogical_analysis_model"] == "subagent-flash"
    assert bridge_core.read_port_from_config(config_path) == 18845

    # 2. Explicit concurrency=4 updates ONLY concurrency, keeping all other existing TOML settings intact
    _create_test_db(db_path, book_id="b-keep", book_status="READY_TO_EXPORT", paused=False)
    commands.clear()

    async def fake_export_only(cmd, label, *, cwd, log_fn, check=True):
        commands.append((label, list(cmd)))
        return 0, "", ""

    result2 = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-keep",
            "resume_from": "retry_failed",
            "concurrency": 4,
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export_only,
    )
    assert result2["status"] == "completed"
    parsed2 = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert parsed2["worker"]["concurrency"] == 4
    assert parsed2["reading"]["reader_level"] == "b1"
    assert parsed2["checks"]["auto_approve_glossary"] is False
    assert parsed2["checks"]["correction_mode"] == "off"
    assert parsed2["llm"]["timeout_seconds"] == 840
    assert parsed2["llm"]["max_attempts"] == 4
    assert parsed2["llm"]["max_unit_blocks"] == 20
    assert bridge_core.read_port_from_config(config_path) == 18845


# ---------------------------------------------------------------------------
# Stage 1 (Task 1.1): bridge_options.json, tier routing, auto-fixer + repair_tier,
#                     smart_processing_tier + turbo, native_schema + scoped fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bridge_options_sidecar_persists_across_resume_without_polluting_toml(
    tmp_path: Path,
) -> None:
    from linguary.adapters.config import load_settings

    epub = tmp_path / "book.epub"
    epub.write_bytes(b"fake-epub")
    work_dir = tmp_path / "turbo_work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    config_path = work_dir / "linguary_bridge.toml"
    options_path = work_dir / "bridge_options.json"

    async def fake_analyze_stop(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    # 1. Fresh run with preset="turbo" saves bridge-only options in bridge_options.json
    #    and keeps linguary_bridge.toml strictly clean for load_settings().
    res = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir),
            "book_id": "b-turbo",
            "port": 18861,
            "preset": "turbo",
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_analyze_stop,
    )
    assert res["status"] == "awaiting_glossary_review"
    assert res["preset"] == "turbo"
    assert options_path.is_file()

    saved_opts = json.loads(options_path.read_text(encoding="utf-8"))
    assert saved_opts["preset"] == "turbo"
    assert saved_opts["smart_processing_tier"] is True
    assert saved_opts["correction_review_tier"] == "flash"
    assert saved_opts["repair_tier"] == "flash"
    assert saved_opts["native_schema"] is True
    assert saved_opts["seed_first_chapter"] is True
    assert saved_opts["route_ipa_only_to_flash"] is True

    # linguary_bridge.toml MUST pass real Linguary Settings loader with 0 unknown keys
    loaded = load_settings(environ={}, config_path=config_path)
    assert loaded.worker.concurrency == 12
    assert loaded.llm.max_unit_blocks == 26
    assert loaded.llm.max_unit_source_chars == 6500

    # Tamper bridge_options.json with non-allowlisted keys ("port", "processing_model")
    # to prove resume_from NEVER overwrites TOML port or models from sidecar.
    saved_opts["port"] = 19999
    saved_opts["processing_model"] = "subagent-flash"
    saved_opts["processing_tier"] = "flash"
    options_path.write_text(json.dumps(saved_opts), encoding="utf-8")

    # 2. Resume with resume_from="worker" WITHOUT passing preset: must restore "turbo" (not "balanced")
    _create_test_db(db_path, book_id="b-turbo", book_status="READY_TO_EXPORT", paused=False)

    async def fake_worker_export(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    res_resume = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-turbo",
            "resume_from": "worker",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_worker_export,
    )
    assert res_resume["status"] == "completed"
    assert res_resume["preset"] == "turbo"
    assert bridge_core.read_port_from_config(config_path) == 18861
    parsed_resumed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert parsed_resumed["llm"]["processing_model"] == "subagent-pro"
    assert parsed_resumed["worker"]["concurrency"] == 12
    reloaded_opts = json.loads(options_path.read_text(encoding="utf-8"))
    assert reloaded_opts["preset"] == "turbo"
    assert reloaded_opts["smart_processing_tier"] is True
    assert "port" not in reloaded_opts
    assert "processing_model" not in reloaded_opts

    # 3. max_quality persists correction_review_tier="pro" and route_ipa_only_to_flash=False
    work_dir_q = tmp_path / "maxq_work"
    res_q = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir_q),
            "book_id": "b-maxq",
            "port": 18862,
            "preset": "max_quality",
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_analyze_stop,
    )
    assert res_q["preset"] == "max_quality"
    q_opts = json.loads((work_dir_q / "bridge_options.json").read_text(encoding="utf-8"))
    assert q_opts["preset"] == "max_quality"
    assert q_opts["correction_review_tier"] == "pro"
    assert q_opts["route_ipa_only_to_flash"] is False
    load_settings(environ={}, config_path=work_dir_q / "linguary_bridge.toml")

    # 4. Fresh run in same work_dir wipes stale bridge_options.json before writing new preset
    res_fresh = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir_q),
            "book_id": "b-fresh",
            "port": 18863,
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_analyze_stop,
    )
    assert res_fresh["preset"] == "balanced"
    fresh_opts = json.loads((work_dir_q / "bridge_options.json").read_text(encoding="utf-8"))
    assert fresh_opts["preset"] == "balanced"
    assert fresh_opts["route_ipa_only_to_flash"] is True


@pytest.mark.asyncio
async def test_correction_review_tier_pro_in_balanced_and_flash_in_fast_parallel(
    tmp_path: Path,
) -> None:
    # Preset defaults check
    for preset_name, expected_tier in (
        ("balanced", "pro"),
        ("max_quality", "pro"),
        ("fast_parallel", "flash"),
        ("turbo", "flash"),
        ("debug", "flash"),
    ):
        _, opts = bridge_core.resolve_preset_options({"preset": preset_name})
        assert opts["correction_review_tier"] == expected_tier

    review_req = {
        "model": "subagent-pro",
        "messages": [
            {"role": "system", "content": "Review correction candidates."},
            {"role": "user", "content": "Candidate c1: check diff."},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "chapter_correction_review",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            },
        },
    }

    # 1. balanced -> correction_review_tier="pro"
    agent_pro, _, metas_pro = _make_fake_agent(['{"ok": true}'])
    server_pro = bridge_core.SubagentBridgeServer(
        agent_fn=agent_pro,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "m_pro.json",
        timeout_seconds=10.0,
        correction_review_tier="pro",
    )
    port_pro = await server_pro.start(0)
    try:
        code, body = await _raw_http_exchange(
            port_pro, _http_post_json("/v1/chat/completions", review_req)
        )
        assert code == 200
        assert body["model"] == "subagent-pro"
        assert metas_pro[0]["model"] == "pro"
    finally:
        await server_pro.stop()
    m_pro = json.loads((tmp_path / "m_pro.json").read_text(encoding="utf-8"))
    assert m_pro[0]["agent_tier"] == "pro"
    assert m_pro[0]["requested_model"] == "subagent-pro"

    # 2. fast_parallel / turbo -> correction_review_tier="flash", but response["model"] stays req_model!
    agent_flash, _, metas_flash = _make_fake_agent(['{"ok": true}'])
    server_flash = bridge_core.SubagentBridgeServer(
        agent_fn=agent_flash,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "m_flash.json",
        timeout_seconds=10.0,
        correction_review_tier="flash",
    )
    port_flash = await server_flash.start(0)
    try:
        code, body = await _raw_http_exchange(
            port_flash, _http_post_json("/v1/chat/completions", review_req)
        )
        assert code == 200
        assert body["model"] == "subagent-pro"  # provenance invariant
        assert metas_flash[0]["model"] == "flash"
    finally:
        await server_flash.stop()
    m_flash = json.loads((tmp_path / "m_flash.json").read_text(encoding="utf-8"))
    assert m_flash[0]["agent_tier"] == "flash"
    assert m_flash[0]["requested_model"] == "subagent-pro"


@pytest.mark.asyncio
async def test_ipa_only_read_as_is_unit_routed_to_flash(tmp_path: Path) -> None:
    schema_with_ipa = {
        "type": "object",
        "properties": {
            "blocks": {"type": "array", "items": {"type": "object"}},
            "pronunciation_candidates": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["blocks", "pronunciation_candidates"],
        "additionalProperties": False,
    }
    schema_without_ipa = {
        "type": "object",
        "properties": {"blocks": {"type": "array", "items": {"type": "object"}}},
        "required": ["blocks"],
        "additionalProperties": False,
    }

    def _make_body(user_text: str, *, extra_messages: list[dict[str, str]] | None = None) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": "Translate blocks. [b1] режим TRANSLATE"},
            {"role": "user", "content": user_text},
        ]
        if extra_messages:
            msgs.extend(extra_messages)
        return {"model": "subagent-pro", "messages": msgs}

    # Pure READ_AS_IS without aspects -> True
    pure_no_aspects = _make_body(
        "Контекст.\n\n"
        "Блоки для обработки:\n\n"
        "[b1] режим READ_AS_IS (только для контекста, в blocks не возвращать)\n"
        "He walked thoroughly through the corridor.\n\n"
        "[b2] режим READ_AS_IS (только для контекста, в blocks не возвращать)\n"
        "The colonel yawned."
    )
    assert bridge_core.is_ipa_only_translation_unit(pure_no_aspects, schema_with_ipa) is True
    assert bridge_core.is_ipa_only_translation_unit(pure_no_aspects, schema_without_ipa) is False

    # Pure READ_AS_IS with empty difficulties and non-empty context_facts -> True
    pure_with_context_facts = _make_body(
        "Блоки для обработки:\n\n"
        "[b1] режим READ_AS_IS\n"
        "He walked thoroughly.\n\n"
        "Обязательные аспекты и точные связанные привязки:\n"
        '{"version":3,"difficulties":[],"context_facts":[{"id":"f1","note":"fact"}]}'
    )
    assert bridge_core.is_ipa_only_translation_unit(pure_with_context_facts, schema_with_ipa) is True

    # english_help unit with non-empty difficulties -> False (must stay on pro)
    english_help_with_diff = _make_body(
        "Блоки для обработки:\n\n"
        "[b1] режим READ_AS_IS\n"
        "He walked thoroughly.\n\n"
        "Обязательные аспекты и точные связанные привязки:\n"
        '{"version":3,"difficulties":[{"id":"d1","kind":"idiom"}]}'
    )
    assert bridge_core.is_ipa_only_translation_unit(english_help_with_diff, schema_with_ipa) is False

    # Broken JSON after aspects marker -> fail-closed False
    broken_aspects = _make_body(
        "Блоки для обработки:\n\n"
        "[b1] режим READ_AS_IS\n"
        "Hello.\n\n"
        "Обязательные аспекты и точные связанные привязки:\n"
        "{broken json"
    )
    assert bridge_core.is_ipa_only_translation_unit(broken_aspects, schema_with_ipa) is False

    # Non-dict JSON after aspects marker -> fail-closed False
    list_aspects = _make_body(
        "Блоки для обработки:\n\n"
        "[b1] режим READ_AS_IS\n"
        "Hello.\n\n"
        "Обязательные аспекты и точные связанные привязки:\n"
        "[]"
    )
    assert bridge_core.is_ipa_only_translation_unit(list_aspects, schema_with_ipa) is False

    # Has TRANSLATE or GLOSSARY_ONLY block -> False
    has_translate = _make_body(
        "Блоки для обработки:\n\n"
        "[b1] режим READ_AS_IS\nText one.\n\n"
        "[b2] режим TRANSLATE\nText two."
    )
    assert bridge_core.is_ipa_only_translation_unit(has_translate, schema_with_ipa) is False

    has_glossary_only = _make_body(
        "Блоки для обработки:\n\n"
        "[b1] режим GLOSSARY_ONLY\nText one."
    )
    assert bridge_core.is_ipa_only_translation_unit(has_glossary_only, schema_with_ipa) is False

    # Retry (len(messages) > 2) -> False
    retry_body = _make_body(
        "Блоки для обработки:\n\n[b1] режим READ_AS_IS\nHello.",
        extra_messages=[{"role": "assistant", "content": "{}"}, {"role": "user", "content": "Retry"}],
    )
    assert bridge_core.is_ipa_only_translation_unit(retry_body, schema_with_ipa) is False

    # End-to-end HTTP check: routes to flash when route_ipa_only_to_flash=True, preserves model in response
    agent_fn, _, metas = _make_fake_agent(
        [
            '{"blocks": [], "pronunciation_candidates": []}',
            '{"blocks": [], "pronunciation_candidates": []}',
        ]
    )
    metrics_path = tmp_path / "ipa_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
        route_ipa_only_to_flash=True,
    )
    port = await server.start(0)
    try:
        req1 = {
            **pure_with_context_facts,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "translation_result", "schema": schema_with_ipa},
            },
        }
        req2 = {
            **english_help_with_diff,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "translation_result", "schema": schema_with_ipa},
            },
        }
        code1, resp1 = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", req1))
        code2, resp2 = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", req2))
        assert code1 == 200 and code2 == 200
        assert resp1["model"] == "subagent-pro"
        assert resp2["model"] == "subagent-pro"
        assert metas[0]["model"] == "flash"
        assert metas[1]["model"] == "pro"
    finally:
        await server.stop()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics[0]["agent_tier"] == "flash"
    assert metrics[1]["agent_tier"] == "pro"


@pytest.mark.asyncio
async def test_auto_fix_json_syntax_fixes_fences_trailing_commas_and_unescaped_newlines_without_llm(
    tmp_path: Path,
) -> None:
    raw_broken = (
        "Вот готовый JSON:\n"
        "```json\n"
        '{"blocks": [{"id": "b1", "text": "Первая строка\nВторая\tстрока,]",},],}\n'
        "```\n"
        "Готово."
    )
    fixed = bridge_core.auto_fix_json_syntax(raw_broken)
    assert fixed is not None
    parsed = json.loads(fixed)
    assert parsed == {"blocks": [{"id": "b1", "text": "Первая строка\nВторая\tстрока,]"}]}

    # Unfixable syntax error returns None
    assert bridge_core.auto_fix_json_syntax('{"ok": tru}') is None
    # NaN is rejected by auto-fixer
    assert bridge_core.auto_fix_json_syntax('{"val": NaN}') is None

    # End-to-end: bridge fixes via stdlib with 0 LLM repair calls and records auto_fixed_json=True
    agent_fn, prompts, _ = _make_fake_agent([raw_broken])
    metrics_path = tmp_path / "autofix_metrics.json"
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
        native_schema=False,
    )
    port = await server.start(0)
    try:
        req = {
            "model": "subagent-pro",
            "messages": [{"role": "user", "content": "Translate"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "translation_result",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "blocks": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "text": {"type": "string"},
                                    },
                                    "required": ["id", "text"],
                                    "additionalProperties": False,
                                },
                            }
                        },
                        "required": ["blocks"],
                        "additionalProperties": False,
                    },
                },
            },
        }
        code, body = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", req))
        assert code == 200
        assert json.loads(body["choices"][0]["message"]["content"]) == parsed
        assert len(prompts) == 1  # ZERO LLM repair calls!
    finally:
        await server.stop()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics[0]["status"] == "ok"
    assert metrics[0]["bridge_repairs"] == 0
    assert metrics[0]["auto_fixed_json"] is True


@pytest.mark.asyncio
async def test_repair_tier_flash_uses_diff_guard_and_skips_truncation(tmp_path: Path) -> None:
    # 1. Unit tests for passes_repair_text_guard
    base_prose = (
        '{"blocks": [{"id": "b1", "text": "Он тихо сказал: «Не <i>думай</i> об этом»[^1] '
        'и медленно пошёл по длинному тёмному коридору старого каменного замка."}]}'
    )
    assert bridge_core.passes_repair_text_guard(base_prose, base_prose) is True
    # Dropping <i> fails guard
    assert (
        bridge_core.passes_repair_text_guard(base_prose, base_prose.replace("<i>", "").replace("</i>", ""))
        is False
    )
    # Dropping [^ fails guard
    assert bridge_core.passes_repair_text_guard(base_prose, base_prose.replace("[^1]", "")) is False
    # Dropping « fails guard
    assert bridge_core.passes_repair_text_guard(base_prose, base_prose.replace("«", '"')) is False
    # Changing Cyrillic > 2% fails guard
    shortened = (
        '{"blocks": [{"id": "b1", "text": "Он сказал: «Не <i>думай</i>»[^1] и пошёл."}]}'
    )
    assert bridge_core.passes_repair_text_guard(base_prose, shortened) is False

    schema = {
        "type": "object",
        "properties": {
            "blocks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["id", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["blocks"],
        "additionalProperties": False,
    }
    req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Translate"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "translation_result", "schema": schema},
        },
    }

    # Long broken JSON (unescaped quote in middle, pos << len - 32, ends with "}") -> NOT truncated
    broken_middle = (
        '{"blocks": [{"id": "b1", "text": "Он сказал "привет" и тихо произнёс: '
        '«Не <i>думай</i> об этом»[^1], а затем медленно пошёл по длинному коридору старого замка."}]}'
    )
    fixed_valid = (
        '{"blocks": [{"id": "b1", "text": "Он сказал \\"привет\\" и тихо произнёс: '
        '«Не <i>думай</i> об этом»[^1], а затем медленно пошёл по длинному коридору старого замка."}]}'
    )
    flash_bad_guard = (
        '{"blocks": [{"id": "b1", "text": "Он сказал привет и пошёл по коридору."}]}'
    )
    # Truncated JSON (Unterminated string at end)
    truncated_json = (
        '{"blocks": [{"id": "b1", "text": "Очень длинный перевод абзаца который оборвался на полуслове '
        'и так и не был закрыт кавычкой и скобкой'
    )
    # Missing required blocks[] (valid JSON syntax, schema error -> must NOT invoke flash)
    missing_blocks_json = '{"wrong_key": "value"}'

    def _make_worker_tracker(per_worker_responses: list[list[str]]):
        worker_events: list[tuple[int, str, str]] = []
        workers_created: list[dict[str, Any]] = []
        queue = [list(r) for r in per_worker_responses]

        def agent_fn(*, role: str, type_name: str, model: str):
            wid = len(workers_created)
            workers_created.append({"id": wid, "role": role, "model": model})
            my_responses = queue.pop(0)

            async def worker(prompt: str, schema: dict[str, Any] | None = None):
                worker_events.append((wid, model, prompt))
                return my_responses.pop(0)

            return worker

        return agent_fn, workers_created, worker_events

    # Case A: Non-truncated JSONDecodeError -> flash repair_worker fixes it, original pro worker NOT called again
    agent_a, workers_a, events_a = _make_worker_tracker([[broken_middle], [fixed_valid]])
    srv_a = bridge_core.SubagentBridgeServer(
        agent_fn=agent_a,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "rep_a.json",
        timeout_seconds=10.0,
        repair_tier="flash",
        native_schema=False,
    )
    port_a = await srv_a.start(0)
    try:
        code, body = await _raw_http_exchange(port_a, _http_post_json("/v1/chat/completions", req))
        assert code == 200
        assert json.loads(body["choices"][0]["message"]["content"]) == json.loads(fixed_valid)
        assert [w["model"] for w in workers_a] == ["pro", "flash"]
        assert [wid for wid, _, _ in events_a] == [0, 1]
    finally:
        await srv_a.stop()

    # Case B: flash breaks diff-guard -> discarded, falls back to ORIGINAL pro worker (wid=0, NOT new pro worker!)
    agent_b, workers_b, events_b = _make_worker_tracker(
        [[broken_middle, fixed_valid], [flash_bad_guard]]
    )
    srv_b = bridge_core.SubagentBridgeServer(
        agent_fn=agent_b,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "rep_b.json",
        timeout_seconds=10.0,
        repair_tier="flash",
        native_schema=False,
    )
    port_b = await srv_b.start(0)
    try:
        code, body = await _raw_http_exchange(port_b, _http_post_json("/v1/chat/completions", req))
        assert code == 200
        assert json.loads(body["choices"][0]["message"]["content"]) == json.loads(fixed_valid)
        assert [w["model"] for w in workers_b] == ["pro", "flash"]
        # Turn 0 on pro worker 0, Turn 1 on flash repair_worker 1 (rejected!), Turn 2 fallback on ORIGINAL pro worker 0
        assert [(wid, m) for wid, m, _ in events_b] == [(0, "pro"), (1, "flash"), (0, "pro")]
    finally:
        await srv_b.stop()

    # Case C: Truncated JSON and missing blocks[] -> flash is NEVER called, repair goes straight to pro worker
    agent_c, workers_c, events_c = _make_worker_tracker(
        [[truncated_json, fixed_valid], [missing_blocks_json, fixed_valid]]
    )
    srv_c = bridge_core.SubagentBridgeServer(
        agent_fn=agent_c,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "rep_c.json",
        timeout_seconds=10.0,
        repair_tier="flash",
        native_schema=False,
    )
    port_c = await srv_c.start(0)
    try:
        code1, _ = await _raw_http_exchange(port_c, _http_post_json("/v1/chat/completions", req))
        code2, _ = await _raw_http_exchange(port_c, _http_post_json("/v1/chat/completions", req))
        assert code1 == 200 and code2 == 200
        assert all(w["model"] == "pro" for w in workers_c)
        assert [(wid, m) for wid, m, _ in events_c] == [
            (0, "pro"),
            (0, "pro"),
            (1, "pro"),
            (1, "pro"),
        ]
    finally:
        await srv_c.stop()


@pytest.mark.asyncio
async def test_unit_requires_pro_tier_ignores_system_prompt_and_uses_real_user_markers(
    tmp_path: Path,
) -> None:
    noisy_system = (
        "System rules: POEM, speech_style, Стихотворный блок, wordplay, ain't, dunno, "
        "<i>one</i> <i>two</i> <i>three</i> [b1.1]"
    )
    italic_rule = (
        "Требования к форме блоков этого запроса:\n"
        "Курсив: фрагменты оригинала в тегах <i>…</i> передавай курсивом <i>…</i>. "
        "Используй только парные <i> и </i> без атрибутов."
    )

    def _body(user_text: str, *, extra: list[dict[str, str]] | None = None) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": noisy_system},
            {"role": "user", "content": user_text},
        ]
        if extra:
            msgs.extend(extra)
        return {"model": "subagent-pro", "messages": msgs}

    # 1. Clean prose + noisy system prompt + 3 <i> tags inside _ITALIC_TRANSLATION_RULE -> False (flash)
    clean_prose = _body(
        f"{italic_rule}\n\n"
        "Блоки для обработки:\n\n"
        "[b1] режим TRANSLATE\n"
        "He opened the <i>wooden</i> door and walked into the room.\n\n"
        "[b2] режим TRANSLATE\n"
        "The room was warm and quiet.\n\n"
        "Обязательные аспекты и точные связанные привязки:\n"
        '{"version":3,"difficulties":[{"id":"d1","kind":"idiom"}]}'
    )
    assert bridge_core.unit_requires_pro_tier(clean_prose) is False

    # 2. Poem / verse shape rules in user message -> True (pro)
    poem_body = _body(
        "Требования к форме блоков этого запроса:\n"
        "Стихотворный блок переводи живым ритмичным языком.\n\n"
        "Блоки для обработки:\n\n[b1] режим TRANSLATE\nRoses are red."
    )
    assert bridge_core.unit_requires_pro_tier(poem_body) is True

    verse_body = _body(
        "Требования к форме блоков этого запроса:\n"
        "Стихотворные строки и строфы в этом фрагменте переводи ритмично.\n\n"
        "Блоки для обработки:\n\n[b1] режим TRANSLATE\nTwinkle twinkle."
    )
    assert bridge_core.unit_requires_pro_tier(verse_body) is True

    # 3. Difficult kinds (wordplay, parody, speech_style, cultural_reference) -> True
    for kind in ("wordplay", "parody", "speech_style", "cultural_reference"):
        diff_body = _body(
            "Блоки для обработки:\n\n[b1] режим TRANSLATE\nSimple text.\n\n"
            "Обязательные аспекты и точные связанные привязки:\n"
            + json.dumps({"version": 3, "difficulties": [{"id": "d1", "kind": kind}]})
        )
        assert bridge_core.unit_requires_pro_tier(diff_body) is True

    # 4. >= 2 idiom / false_friend -> True
    two_idioms = _body(
        "Блоки для обработки:\n\n[b1] режим TRANSLATE\nSimple text.\n\n"
        "Обязательные аспекты и точные связанные привязки:\n"
        '{"version":3,"difficulties":[{"id":"d1","kind":"idiom"},{"id":"d2","kind":"false_friend"}]}'
    )
    assert bridge_core.unit_requires_pro_tier(two_idioms) is True

    # Malformed aspects JSON -> fail-closed True
    broken_aspects = _body(
        "Блоки для обработки:\n\n[b1] режим TRANSLATE\nSimple text.\n\n"
        "Обязательные аспекты и точные связанные привязки:\n{broken"
    )
    assert bridge_core.unit_requires_pro_tier(broken_aspects) is True

    # 5. Dialect markers (ASCII and typographic apostrophe) strictly inside Блоки для обработки -> True
    for dialect_line in (
        "I ain't going there.",
        "I ain’t going there.",
        "I dunno what happened.",
        "Tell 'em to wait.",
        "Tell ’em to wait.",
        "I'm tellin' you the truth.",
        "I’m tellin’ you the truth.",
    ):
        assert (
            bridge_core.unit_requires_pro_tier(
                _body(f"Блоки для обработки:\n\n[b1] режим TRANSLATE\n{dialect_line}")
            )
            is True
        ), f"Expected pro for dialect line: {dialect_line}"

    # 6. >= 2 <i> tags inside Блоки для обработки -> True
    two_italics = _body(
        "Блоки для обработки:\n\n[b1] режим TRANSLATE\nHe said <i>no</i>, really <i>never</i>!"
    )
    assert bridge_core.unit_requires_pro_tier(two_italics) is True

    # 7. Mixed segment marker [b1.1] inside Блоки для обработки -> True
    mixed_seg = _body(
        "Блоки для обработки:\n\n[b1] режим TRANSLATE\n[b1.1] режим TRANSLATE\nHello."
    )
    assert bridge_core.unit_requires_pro_tier(mixed_seg) is True

    # 8. Retry (len(messages) > 2) -> True
    retry_clean = _body(
        "Блоки для обработки:\n\n[b1] режим TRANSLATE\nSimple sentence.",
        extra=[{"role": "assistant", "content": "{}"}, {"role": "user", "content": "Fix it."}],
    )
    assert bridge_core.unit_requires_pro_tier(retry_clean) is True

    # 9. End-to-end routing via SubagentBridgeServer(smart_processing_tier=True)
    agent_fn, _, metas = _make_fake_agent(['{"ok": true}', '{"ok": true}'])
    srv = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "smart_metrics.json",
        timeout_seconds=10.0,
        smart_processing_tier=True,
    )
    port = await srv.start(0)
    rf = {
        "type": "json_schema",
        "json_schema": {
            "name": "translation_result",
            "schema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
        },
    }
    try:
        c1, r1 = await _raw_http_exchange(
            port, _http_post_json("/v1/chat/completions", {**clean_prose, "response_format": rf})
        )
        c2, r2 = await _raw_http_exchange(
            port, _http_post_json("/v1/chat/completions", {**poem_body, "response_format": rf})
        )
        assert c1 == 200 and c2 == 200
        assert r1["model"] == "subagent-pro"
        assert r2["model"] == "subagent-pro"
        assert metas[0]["model"] == "flash"
        assert metas[1]["model"] == "pro"
    finally:
        await srv.stop()


def test_turbo_preset_uses_compact_units_for_selectivity() -> None:
    preset_name, turbo = bridge_core.resolve_preset_options({"preset": "turbo"})
    assert preset_name == "turbo"
    assert turbo["concurrency"] == 12
    assert turbo["sequential_analysis"] is False
    assert turbo["seed_first_chapter"] is True
    assert turbo["narrative_tier"] == "flash"
    assert turbo["pedagogical_tier"] == "flash"
    assert turbo["processing_tier"] == "pro"
    assert turbo["correction_tier"] == "pro"
    assert turbo["correction_review_tier"] == "flash"
    assert turbo["smart_processing_tier"] is True
    assert turbo["max_unit_blocks"] == 26
    assert turbo["max_unit_source_chars"] == 6500
    assert turbo["correction_mode"] == "flagged_only"
    assert turbo["repair_tier"] == "flash"
    assert turbo["native_schema"] is True
    assert turbo["route_ipa_only_to_flash"] is True
    assert turbo["timeout_seconds"] == 720


def test_inline_schema_for_native_finish_preserves_property_names_const_bool_and_detects_cycles() -> None:
    schema: dict[str, Any] = {
        "title": "RootMeta",
        "description": "Root description to strip",
        "type": "object",
        "$defs": {
            "Item": {
                "title": "ItemMeta",
                "description": "Def description to strip",
                "type": "object",
                "properties": {
                    "description": {
                        "title": "DescFieldMeta",
                        "description": "Metadata on description field",
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                    },
                    "flag": {"const": True, "title": "FlagMeta"},
                    "version": {"const": 2},
                },
                "required": ["description", "flag", "version"],
                "additionalProperties": False,
            }
        },
        "properties": {
            "first": {"$ref": "#/$defs/Item"},
            "second": {"$ref": "#/$defs/Item"},
        },
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    snapshot = json.dumps(schema, sort_keys=True)

    inlined = bridge_core.inline_schema_for_native_finish(schema)

    # Original schema not mutated
    assert json.dumps(schema, sort_keys=True) == snapshot
    # $defs and schema metadata stripped
    assert "$defs" not in inlined
    assert "title" not in inlined
    assert "description" not in inlined
    # Sibling $refs both inlined without false cycle detection
    for prop_name in ("first", "second"):
        node = inlined["properties"][prop_name]
        assert "$ref" not in node
        assert "title" not in node
        assert "description" not in node
        # Payload property named "description" MUST be preserved!
        assert node["properties"]["description"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
        # const -> enum: [v], with bool checked before int!
        assert node["properties"]["flag"] == {"enum": [True], "type": "boolean"}
        assert isinstance(node["properties"]["flag"]["enum"][0], bool)
        assert node["properties"]["version"] == {"enum": [2], "type": "integer"}
        assert type(node["properties"]["version"]["enum"][0]) is int

    # Cyclic $ref MUST raise ValueError
    cyclic = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
                },
                "required": ["next"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/Node",
    }
    with pytest.raises(ValueError, match=r"Cyclic|cycle|ref"):
        bridge_core.inline_schema_for_native_finish(cyclic)


@pytest.mark.asyncio
async def test_native_schema_dispatch_scoped_fallback_and_dict_raw_passthrough(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    outcomes: list[Any] = [
        # Call 1 (schema_ok): native_schema returns valid dict directly
        {"ok": True},
        # Call 2 (schema_bad): native_schema call raises runtime schema rejection ->
        # fallback recreates worker with schema={"type": "string"} and include_schema_in_prompt=True
        RuntimeError("Unsupported JSON schema keyword: anyOf"),
        '{"ok": true}',
        # Call 3 (schema_bad again): already in _disabled_native_schemas -> goes straight to string schema!
        '{"ok": false}',
        # Call 4 (schema_other): NOT disabled (scoped!) -> still uses native_schema!
        {"ok": True},
        # Call 5 (schema_passthrough): native_schema returns invalid dict on all 3 attempts ->
        # raw_passthrough serializes dict via json.dumps(raw, ensure_ascii=False)
        {"wrong": "кириллица"},
        {"wrong": "кириллица2"},
        {"wrong": "кириллица3"},
    ]

    def spy_agent(*, role: str, type_name: str, model: str):
        wid = len(calls)

        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            calls.append({"wid": wid, "role": role, "model": model, "prompt": prompt, "schema": schema})
            item = outcomes.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        return worker

    metrics_path = tmp_path / "native_metrics.json"
    srv = bridge_core.SubagentBridgeServer(
        agent_fn=spy_agent,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
        native_schema=True,
    )
    port = await srv.start(0)

    def _req(name: str) -> bytes:
        return _http_post_json(
            "/v1/chat/completions",
            {
                "model": "subagent-flash",
                "messages": [{"role": "user", "content": "Check"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": name,
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                            "additionalProperties": False,
                        },
                    },
                },
            },
        )

    try:
        # Call 1: native dict succeeds, prompt omits REQUIRED JSON SCHEMA block
        c1, b1 = await _raw_http_exchange(port, _req("schema_ok"))
        assert c1 == 200
        assert json.loads(b1["choices"][0]["message"]["content"]) == {"ok": True}
        assert calls[0]["schema"]["type"] == "object"
        assert "=== REQUIRED JSON SCHEMA ===" not in calls[0]["prompt"]

        # Call 2: native rejected -> scoped fallback to new worker with string schema + schema in prompt
        c2, b2 = await _raw_http_exchange(port, _req("schema_bad"))
        assert c2 == 200
        assert json.loads(b2["choices"][0]["message"]["content"]) == {"ok": True}
        assert calls[1]["schema"]["type"] == "object"
        assert calls[2]["schema"] == {"type": "string"}
        assert "=== REQUIRED JSON SCHEMA ===" in calls[2]["prompt"]
        assert calls[2]["wid"] != calls[1]["wid"]  # old worker destroyed, new worker created
        assert "schema_bad" in srv._disabled_native_schemas

        # Call 3: schema_bad skips native immediately
        c3, b3 = await _raw_http_exchange(port, _req("schema_bad"))
        assert c3 == 200
        assert json.loads(b3["choices"][0]["message"]["content"]) == {"ok": False}
        assert calls[3]["schema"] == {"type": "string"}

        # Call 4: schema_other still uses native schema (scoped!)
        c4, _ = await _raw_http_exchange(port, _req("schema_other"))
        assert c4 == 200
        assert calls[4]["schema"]["type"] == "object"

        # Call 5: invalid dict after repairs -> raw_passthrough serializes dict as JSON string
        c5, b5 = await _raw_http_exchange(port, _req("schema_passthrough"))
        assert c5 == 200
        assert json.loads(b5["choices"][0]["message"]["content"]) == {"wrong": "кириллица3"}
        assert "кириллица3" in b5["choices"][0]["message"]["content"]
    finally:
        await srv.stop()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    # Exactly 1 metric per HTTP call (fallback did NOT double-record!)
    assert len(metrics) == 5
    assert [m["status"] for m in metrics] == ["ok", "ok", "ok", "ok", "raw_passthrough"]


@pytest.mark.asyncio
async def test_native_schema_fallback_rechecks_hard_limit_and_does_not_swallow_timeout(
    tmp_path: Path,
) -> None:
    # 1. TimeoutError during native_schema call must NOT trigger fallback or disable schema_name
    async def slow_native(_prompt: str, schema: dict[str, Any] | None = None):
        await asyncio.sleep(5.0)
        return {"ok": True}

    timeout_calls: list[dict[str, Any]] = []

    def timeout_agent(*, role: str, type_name: str, model: str):
        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            timeout_calls.append({"prompt": prompt, "schema": schema})
            return await slow_native(prompt, schema)

        return worker

    srv_t = bridge_core.SubagentBridgeServer(
        agent_fn=timeout_agent,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "native_timeout.json",
        timeout_seconds=0.08,
        native_schema=True,
    )
    port_t = await srv_t.start(0)
    big_schema = {
        "type": "object",
        "properties": {
            f"field_{i}": {"type": "string"} for i in range(12)
        },
        "required": [f"field_{i}" for i in range(12)],
        "additionalProperties": False,
    }
    req_body = {
        "model": "subagent-flash",
        "messages": [{"role": "user", "content": "Hello"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "wide_schema", "schema": big_schema},
        },
    }
    try:
        code, body = await _raw_http_exchange(
            port_t, _http_post_json("/v1/chat/completions", req_body)
        )
        assert code == 503
        assert body["error"]["code"] == "subagent_timeout"
        assert len(timeout_calls) == 1
        assert "wide_schema" not in srv_t._disabled_native_schemas
    finally:
        await srv_t.stop()

    # 2. Fallback prompt with embedded schema exceeding hard_prompt_limit_bytes -> 400 (1 metric)
    prompt_without_schema, _, _, _ = bridge_core.build_agent_prompt(
        req_body, include_schema_in_prompt=False
    )
    prompt_with_schema, _, _, _ = bridge_core.build_agent_prompt(
        req_body, include_schema_in_prompt=True
    )
    bytes_without = len(prompt_without_schema.encode("utf-8"))
    bytes_with = len(prompt_with_schema.encode("utf-8"))
    assert bytes_with > bytes_without + 50
    mid_limit = (bytes_without + bytes_with) // 2

    fallback_calls: list[dict[str, Any]] = []

    def reject_native_agent(*, role: str, type_name: str, model: str):
        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            fallback_calls.append({"prompt": prompt, "schema": schema})
            raise RuntimeError("Schema rejected by runtime")

        return worker

    limit_metrics_path = tmp_path / "native_limit.json"
    srv_l = bridge_core.SubagentBridgeServer(
        agent_fn=reject_native_agent,
        log_fn=lambda _m: None,
        metrics_path=limit_metrics_path,
        timeout_seconds=10.0,
        hard_prompt_limit_bytes=mid_limit,
        native_schema=True,
    )
    port_l = await srv_l.start(0)
    try:
        code, body = await _raw_http_exchange(
            port_l, _http_post_json("/v1/chat/completions", req_body)
        )
        assert code == 400
        assert body["error"]["code"] == "context_length_exceeded"
        assert len(fallback_calls) == 1  # second worker never spawned after limit failure!
        assert "wide_schema" in srv_l._disabled_native_schemas
    finally:
        await srv_l.stop()

    limit_metrics = json.loads(limit_metrics_path.read_text(encoding="utf-8"))
    assert len(limit_metrics) == 1
    assert limit_metrics[0]["status"] == "context_length_exceeded"


# ---------------------------------------------------------------------------
# Stage 2 (Task 2.8): scene_boundary_min_fill, read_as_is_block_weight,
#                     compact_pronunciation_candidates in presets, TOML, resume
# ---------------------------------------------------------------------------


def test_stage2_preset_defaults_and_validation() -> None:
    expected_by_preset = {
        "balanced": (0.6, 0.5, True),
        "fast_parallel": (0.6, 0.5, True),
        "turbo": (0.6, 0.5, True),
        "max_quality": (0.4, 1.0, True),
        "debug": (0.6, 0.5, True),
    }
    assert set(bridge_core.BRIDGE_PRESETS.keys()) == set(expected_by_preset.keys())

    for preset_name, (exp_fill, exp_weight, exp_compact) in expected_by_preset.items():
        resolved_name, opts = bridge_core.resolve_preset_options({"preset": preset_name})
        assert resolved_name == preset_name
        assert opts["scene_boundary_min_fill"] == exp_fill
        assert type(opts["scene_boundary_min_fill"]) is float
        assert opts["read_as_is_block_weight"] == exp_weight
        assert type(opts["read_as_is_block_weight"]) is float
        assert opts["compact_pronunciation_candidates"] is exp_compact

    # Stage 2 Linguary settings live in TOML, NOT bridge_options.json
    for key in (
        "scene_boundary_min_fill",
        "read_as_is_block_weight",
        "compact_pronunciation_candidates",
    ):
        assert key not in bridge_core.BRIDGE_OPTION_KEYS

    # Explicit overrides (including integer 1 -> float 1.0 and string bool)
    _, overridden = bridge_core.resolve_preset_options(
        {
            "preset": "balanced",
            "scene_boundary_min_fill": "0.75",
            "read_as_is_block_weight": 1,
            "compact_pronunciation_candidates": "false",
        }
    )
    assert overridden["scene_boundary_min_fill"] == 0.75
    assert type(overridden["scene_boundary_min_fill"]) is float
    assert overridden["read_as_is_block_weight"] == 1.0
    assert type(overridden["read_as_is_block_weight"]) is float
    assert overridden["compact_pronunciation_candidates"] is False

    # Strict validation matching LLMSettings: finite float in (0.0, 1.0], no bool/NaN/inf
    bad_fractions: tuple[Any, ...] = (
        0,
        0.0,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "nan",
        "inf",
        "not-a-number",
    )
    for field_name in ("scene_boundary_min_fill", "read_as_is_block_weight"):
        for bad_val in bad_fractions:
            with pytest.raises(ValueError, match=field_name):
                bridge_core.resolve_preset_options({"preset": "balanced", field_name: bad_val})

    # Strict bool validation matching CheckSettings
    for bad_bool in (1, 0, 2, 0.5, "maybe", "", []):
        with pytest.raises(ValueError, match="compact_pronunciation_candidates"):
            bridge_core.resolve_preset_options(
                {"preset": "balanced", "compact_pronunciation_candidates": bad_bool}
            )


def test_write_config_stage2_settings_and_real_loader_for_all_presets(tmp_path: Path) -> None:
    from linguary.adapters.config import load_settings

    for preset_name in bridge_core.BRIDGE_PRESETS:
        _, opts = bridge_core.resolve_preset_options({"preset": preset_name})
        cfg_path = tmp_path / f"{preset_name}.toml"
        bridge_core.write_config(
            cfg_path,
            port=18787,
            data_root=tmp_path / f"data_{preset_name}",
            default_model=bridge_core.tier_to_model_name(opts["default_tier"]),
            narrative_model=bridge_core.tier_to_model_name(opts["narrative_tier"]),
            pedagogical_model=bridge_core.tier_to_model_name(opts["pedagogical_tier"]),
            processing_model=bridge_core.tier_to_model_name(opts["processing_tier"]),
            correction_model=bridge_core.tier_to_model_name(opts["correction_tier"]),
            timeout_seconds=opts["timeout_seconds"],
            max_attempts=2,
            auto_accept_glossary=True,
            sequential_analysis=opts["sequential_analysis"],
            concurrency=opts["concurrency"],
            reader_level="a2",
            max_unit_blocks=opts["max_unit_blocks"],
            max_unit_source_chars=opts["max_unit_source_chars"],
            scene_boundary_min_fill=opts["scene_boundary_min_fill"],
            read_as_is_block_weight=opts["read_as_is_block_weight"],
            max_correction_request_bytes=opts["max_correction_request_bytes"],
            correction_mode=opts["correction_mode"],
            extract_scene_visual_facts=opts["extract_scene_visual_facts"],
            compact_pronunciation_candidates=opts["compact_pronunciation_candidates"],
        )
        parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        assert parsed["llm"]["scene_boundary_min_fill"] == opts["scene_boundary_min_fill"]
        assert parsed["llm"]["read_as_is_block_weight"] == opts["read_as_is_block_weight"]
        assert (
            parsed["checks"]["compact_pronunciation_candidates"]
            is opts["compact_pronunciation_candidates"]
        )

        loaded = load_settings(environ={}, config_path=cfg_path)
        assert loaded.llm.scene_boundary_min_fill == opts["scene_boundary_min_fill"]
        assert loaded.llm.read_as_is_block_weight == opts["read_as_is_block_weight"]
        assert (
            loaded.checks.compact_pronunciation_candidates
            is opts["compact_pronunciation_candidates"]
        )

    # write_config rejects invalid values directly
    base_kwargs: dict[str, Any] = {
        "port": 18787,
        "data_root": tmp_path / "bad_data",
        "default_model": "subagent-pro",
        "narrative_model": "subagent-flash",
        "pedagogical_model": "subagent-pro",
        "processing_model": "subagent-pro",
        "correction_model": "subagent-pro",
        "timeout_seconds": 600,
        "max_attempts": 2,
        "auto_accept_glossary": True,
        "sequential_analysis": True,
        "concurrency": 6,
        "reader_level": "a2",
    }
    with pytest.raises(ValueError, match="scene_boundary_min_fill"):
        bridge_core.write_config(
            tmp_path / "bad_fill.toml", **base_kwargs, scene_boundary_min_fill=0.0
        )
    with pytest.raises(ValueError, match="read_as_is_block_weight"):
        bridge_core.write_config(
            tmp_path / "bad_weight.toml", **base_kwargs, read_as_is_block_weight=True
        )
    with pytest.raises(ValueError, match="compact_pronunciation_candidates"):
        bridge_core.write_config(
            tmp_path / "bad_compact.toml", **base_kwargs, compact_pronunciation_candidates=1  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_read_config_defaults_and_resume_from_preserves_and_overrides_stage2_settings(
    tmp_path: Path,
) -> None:
    from linguary.adapters.config import load_settings

    # Invalid TOML values are ignored cleanly by read_config_defaults
    bad_toml = tmp_path / "bad_vals.toml"
    bad_toml.write_text(
        "[llm]\n"
        "scene_boundary_min_fill = 0.0\n"
        "read_as_is_block_weight = 1.5\n"
        "[checks]\n"
        'compact_pronunciation_candidates = "true"\n',
        encoding="utf-8",
    )
    bad_defaults = bridge_core.read_config_defaults(bad_toml)
    assert "scene_boundary_min_fill" not in bad_defaults
    assert "read_as_is_block_weight" not in bad_defaults
    assert "compact_pronunciation_candidates" not in bad_defaults

    epub = tmp_path / "book.epub"
    epub.write_bytes(b"fake-epub")
    work_dir = tmp_path / "stage2_work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    config_path = work_dir / "linguary_bridge.toml"
    options_path = work_dir / "bridge_options.json"

    async def fake_cmd(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    # 1. Fresh run with explicit Stage 2 overrides writes them to TOML only (not bridge_options.json)
    res1 = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir),
            "book_id": "b-s2",
            "port": 18871,
            "preset": "balanced",
            "scene_boundary_min_fill": 0.75,
            "read_as_is_block_weight": 0.25,
            "compact_pronunciation_candidates": False,
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    assert res1["status"] == "awaiting_glossary_review"

    parsed1 = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert parsed1["llm"]["scene_boundary_min_fill"] == 0.75
    assert parsed1["llm"]["read_as_is_block_weight"] == 0.25
    assert parsed1["checks"]["compact_pronunciation_candidates"] is False

    loaded1 = load_settings(environ={}, config_path=config_path)
    assert loaded1.llm.scene_boundary_min_fill == 0.75
    assert loaded1.llm.read_as_is_block_weight == 0.25
    assert loaded1.checks.compact_pronunciation_candidates is False

    opts_json = json.loads(options_path.read_text(encoding="utf-8"))
    assert "scene_boundary_min_fill" not in opts_json
    assert "read_as_is_block_weight" not in opts_json
    assert "compact_pronunciation_candidates" not in opts_json

    # read_config_defaults reads all three back accurately
    read_back = bridge_core.read_config_defaults(config_path)
    assert read_back["scene_boundary_min_fill"] == 0.75
    assert read_back["read_as_is_block_weight"] == 0.25
    assert read_back["compact_pronunciation_candidates"] is False

    # Tamper bridge_options.json to prove sidecar never overrides TOML Stage 2 keys
    opts_json["scene_boundary_min_fill"] = 0.99
    opts_json["read_as_is_block_weight"] = 0.99
    opts_json["compact_pronunciation_candidates"] = True
    options_path.write_text(json.dumps(opts_json), encoding="utf-8")

    # 2. resume_from="worker" without overrides preserves TOML Stage 2 values
    _create_test_db(db_path, book_id="b-s2", book_status="READY_TO_EXPORT", paused=False)
    res2 = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-s2",
            "resume_from": "worker",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    assert res2["status"] == "completed"
    loaded2 = load_settings(environ={}, config_path=config_path)
    assert loaded2.llm.scene_boundary_min_fill == 0.75
    assert loaded2.llm.read_as_is_block_weight == 0.25
    assert loaded2.checks.compact_pronunciation_candidates is False
    reloaded_opts = json.loads(options_path.read_text(encoding="utf-8"))
    assert "scene_boundary_min_fill" not in reloaded_opts
    assert "read_as_is_block_weight" not in reloaded_opts
    assert "compact_pronunciation_candidates" not in reloaded_opts

    # 3. resume_from="process" with explicit Args overrides updates ONLY overridden keys
    _create_test_db(db_path, book_id="b-s2", book_status="READY_TO_PROCESS", paused=False)
    res3 = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-s2",
            "resume_from": "process",
            "scene_boundary_min_fill": 0.85,
            "compact_pronunciation_candidates": True,
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    assert res3["status"] == "completed"
    loaded3 = load_settings(environ={}, config_path=config_path)
    assert loaded3.llm.scene_boundary_min_fill == 0.85
    assert loaded3.llm.read_as_is_block_weight == 0.25  # preserved from TOML
    assert loaded3.checks.compact_pronunciation_candidates is True

    # 4. Fresh run with max_quality writes 0.4 / 1.0 / True and passes load_settings
    work_dir_mq = tmp_path / "stage2_maxq"
    res4 = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir_mq),
            "book_id": "b-mq",
            "port": 18872,
            "preset": "max_quality",
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    assert res4["preset"] == "max_quality"
    loaded4 = load_settings(environ={}, config_path=work_dir_mq / "linguary_bridge.toml")
    assert loaded4.llm.scene_boundary_min_fill == 0.4
    assert loaded4.llm.read_as_is_block_weight == 1.0
    assert loaded4.checks.compact_pronunciation_candidates is True


# ---------------------------------------------------------------------------
# Review fixes: inner-fence auto-fix, Stage 1 schema errors, bridge_options validation,
#               repair_tier="same", Stage 2 exception fallback, native_schema Stage 3 repair
# ---------------------------------------------------------------------------


def test_auto_fix_json_syntax_preserves_outer_object_with_inner_markdown_fence() -> None:
    raw_with_inner_fence = (
        '{\n'
        '  "note": "Example:\n```json\n{}\n```",\n'
        '  "text": "Привет",\n'
        '}'
    )
    fixed = bridge_core.auto_fix_json_syntax(raw_with_inner_fence)
    assert fixed is not None
    parsed = json.loads(fixed)
    assert parsed == {
        "note": "Example:\n```json\n{}\n```",
        "text": "Привет",
    }

    # Commentary containing braces before a fenced JSON block still falls back to the fence.
    commentary_with_braces = 'Note {ignore me}:\n```json\n{"ok": true,}\n```'
    fixed_fenced = bridge_core.auto_fix_json_syntax(commentary_with_braces)
    assert fixed_fenced is not None
    assert json.loads(fixed_fenced) == {"ok": True}


@pytest.mark.asyncio
async def test_stage1_auto_fix_keeps_schema_errors_skips_flash_and_repairs_on_pro(
    tmp_path: Path,
) -> None:
    schema = {
        "type": "object",
        "properties": {
            "blocks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["id", "text"],
                    "additionalProperties": False,
                },
            },
            "summary": {"type": "string"},
        },
        "required": ["blocks", "summary"],
        "additionalProperties": False,
    }
    req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Translate"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "translation_result", "schema": schema},
        },
    }

    # Syntax broken (trailing comma + unescaped newline) AND missing required "summary" field.
    broken_syntax_and_missing_field = (
        '{\n'
        '  "blocks": [{"id": "b1", "text": "Строка 1\nСтрока 2",}],\n'
        '}'
    )
    fixed_complete = json.dumps(
        {"blocks": [{"id": "b1", "text": "Строка 1\nСтрока 2"}], "summary": "Готово"},
        ensure_ascii=False,
    )

    events: list[tuple[int, str, str]] = []
    workers_created: list[dict[str, Any]] = []
    pro_responses = [broken_syntax_and_missing_field, fixed_complete]

    def spy_agent(*, role: str, type_name: str, model: str):
        wid = len(workers_created)
        workers_created.append({"id": wid, "role": role, "model": model})

        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            events.append((wid, model, prompt))
            return pro_responses.pop(0)

        return worker

    metrics_path = tmp_path / "stage1_schema_err.json"
    srv = bridge_core.SubagentBridgeServer(
        agent_fn=spy_agent,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
        repair_tier="flash",
        native_schema=False,
    )
    port = await srv.start(0)
    try:
        code, body = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", req))
        assert code == 200
        assert json.loads(body["choices"][0]["message"]["content"]) == json.loads(fixed_complete)
        # Stage 2 flash worker was NEVER created; Stage 3 ran directly on original pro worker!
        assert [w["model"] for w in workers_created] == ["pro"]
        assert [(wid, m) for wid, m, _ in events] == [(0, "pro"), (0, "pro")]
        repair_prompt = events[1][2]
        assert "summary" in repair_prompt
        assert "JSON parse error" not in repair_prompt
    finally:
        await srv.stop()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics[0]["status"] == "ok"
    assert metrics[0]["bridge_repairs"] == 1
    assert metrics[0]["auto_fixed_json"] is False

    # When budget is exhausted right after Stage 1 syntax fix, raw_passthrough returns valid JSON.
    async def slow_then_broken(_prompt: str, schema: dict[str, Any] | None = None):
        await asyncio.sleep(0.30)
        return broken_syntax_and_missing_field

    def slow_agent(*, role: str, type_name: str, model: str):
        return slow_then_broken

    pt_metrics_path = tmp_path / "stage1_passthrough.json"
    srv_pt = bridge_core.SubagentBridgeServer(
        agent_fn=slow_agent,
        log_fn=lambda _m: None,
        metrics_path=pt_metrics_path,
        timeout_seconds=0.4,
        repair_tier="flash",
        native_schema=False,
    )
    port_pt = await srv_pt.start(0)
    try:
        code_pt, body_pt = await _raw_http_exchange(
            port_pt, _http_post_json("/v1/chat/completions", req)
        )
        assert code_pt == 200
        passthrough_content = body_pt["choices"][0]["message"]["content"]
        assert json.loads(passthrough_content) == {
            "blocks": [{"id": "b1", "text": "Строка 1\nСтрока 2"}]
        }
    finally:
        await srv_pt.stop()

    pt_metrics = json.loads(pt_metrics_path.read_text(encoding="utf-8"))
    assert pt_metrics[0]["status"] == "raw_passthrough"
    assert pt_metrics[0]["bridge_repairs"] == 0


@pytest.mark.asyncio
async def test_read_bridge_options_and_resume_from_ignore_corrupt_option_values(
    tmp_path: Path,
) -> None:
    opts_file = tmp_path / "corrupt_bridge_options.json"
    opts_file.write_text(
        json.dumps(
            {
                "preset": "deleted",
                "repair_tier": 123,
                "native_schema": "bogus",
                "correction_review_tier": "flash",
                "smart_processing_tier": True,
                "route_ipa_only_to_flash": 1,
                "seed_first_chapter": "yes",
                "unknown_extra_key": "ignored",
            }
        ),
        encoding="utf-8",
    )
    parsed = bridge_core.read_bridge_options(opts_file)
    assert parsed == {
        "correction_review_tier": "flash",
        "smart_processing_tier": True,
    }

    # seed_first_chapter allows None and bool, rejects non-bools
    opts_seed_none = tmp_path / "seed_none.json"
    opts_seed_none.write_text(
        json.dumps(
            {
                "preset": "turbo",
                "repair_tier": "same",
                "native_schema": False,
                "route_ipa_only_to_flash": False,
                "seed_first_chapter": None,
            }
        ),
        encoding="utf-8",
    )
    assert bridge_core.read_bridge_options(opts_seed_none) == {
        "preset": "turbo",
        "repair_tier": "same",
        "native_schema": False,
        "route_ipa_only_to_flash": False,
        "seed_first_chapter": None,
    }

    # End-to-end resume_from does NOT crash with ValueError on corrupt bridge_options.json
    work_dir = tmp_path / "corrupt_resume_work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    config_path = work_dir / "linguary_bridge.toml"
    options_path = work_dir / bridge_core.BRIDGE_OPTIONS_FILENAME

    bridge_core.write_config(
        config_path,
        port=18879,
        data_root=work_dir / "linguary_data",
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-pro",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        timeout_seconds=720,
        max_attempts=2,
        auto_accept_glossary=True,
        sequential_analysis=True,
        concurrency=6,
        reader_level="a2",
    )
    options_path.write_text(
        json.dumps(
            {
                "preset": "deleted",
                "repair_tier": 123,
                "native_schema": "bogus",
                "correction_review_tier": "flash",
                "smart_processing_tier": True,
                "route_ipa_only_to_flash": False,
                "seed_first_chapter": False,
            }
        ),
        encoding="utf-8",
    )
    _create_test_db(db_path, book_id="b-corrupt", book_status="READY_TO_EXPORT", paused=False)

    async def fake_cmd(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-corrupt",
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd,
    )
    assert result["status"] == "completed"
    # Dropped corrupt preset fell back to balanced; valid allowlisted entries survived.
    assert result["preset"] == "balanced"
    persisted = json.loads(options_path.read_text(encoding="utf-8"))
    assert persisted["preset"] == "balanced"
    assert persisted["repair_tier"] == "flash"
    assert persisted["native_schema"] is True
    assert persisted["correction_review_tier"] == "flash"
    assert persisted["smart_processing_tier"] is True
    assert persisted["route_ipa_only_to_flash"] is False
    assert persisted["seed_first_chapter"] is False


@pytest.mark.asyncio
async def test_repair_tier_same_bypasses_flash_and_repairs_on_original_pro_worker(
    tmp_path: Path,
) -> None:
    schema = {
        "type": "object",
        "properties": {
            "blocks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["id", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["blocks"],
        "additionalProperties": False,
    }
    req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Translate"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "translation_result", "schema": schema},
        },
    }
    broken_middle = (
        '{"blocks": [{"id": "b1", "text": "Он сказал "привет" и тихо произнёс: '
        '«Не <i>думай</i> об этом»[^1], а затем медленно пошёл по длинному коридору старого замка."}]}'
    )
    fixed_valid = (
        '{"blocks": [{"id": "b1", "text": "Он сказал \\"привет\\" и тихо произнёс: '
        '«Не <i>думай</i> об этом»[^1], а затем медленно пошёл по длинному коридору старого замка."}]}'
    )

    events: list[tuple[int, str, str]] = []
    workers_created: list[dict[str, Any]] = []
    responses = [broken_middle, fixed_valid]

    def spy_agent(*, role: str, type_name: str, model: str):
        wid = len(workers_created)
        workers_created.append({"id": wid, "role": role, "model": model})

        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            events.append((wid, model, prompt))
            return responses.pop(0)

        return worker

    srv = bridge_core.SubagentBridgeServer(
        agent_fn=spy_agent,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "repair_same.json",
        timeout_seconds=10.0,
        repair_tier="same",
        native_schema=False,
    )
    port = await srv.start(0)
    try:
        code, body = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", req))
        assert code == 200
        assert json.loads(body["choices"][0]["message"]["content"]) == json.loads(fixed_valid)
        assert [w["model"] for w in workers_created] == ["pro"]
        assert [(wid, m) for wid, m, _ in events] == [(0, "pro"), (0, "pro")]
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_stage2_repair_worker_non_timeout_exception_falls_back_to_original_pro_worker(
    tmp_path: Path,
) -> None:
    schema = {
        "type": "object",
        "properties": {
            "blocks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["id", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["blocks"],
        "additionalProperties": False,
    }
    req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Translate"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "translation_result", "schema": schema},
        },
    }
    broken_middle = (
        '{"blocks": [{"id": "b1", "text": "Он сказал "привет" и тихо произнёс: '
        '«Не <i>думай</i> об этом»[^1], а затем медленно пошёл по длинному коридору старого замка."}]}'
    )
    fixed_valid = (
        '{"blocks": [{"id": "b1", "text": "Он сказал \\"привет\\" и тихо произнёс: '
        '«Не <i>думай</i> об этом»[^1], а затем медленно пошёл по длинному коридору старого замка."}]}'
    )

    events: list[tuple[int, str]] = []
    workers_created: list[dict[str, Any]] = []
    queues: list[list[Any]] = [
        [broken_middle, fixed_valid],
        [RuntimeError("transient flash repair failure")],
    ]

    def spy_agent(*, role: str, type_name: str, model: str):
        wid = len(workers_created)
        workers_created.append({"id": wid, "role": role, "model": model})
        my_queue = queues.pop(0)

        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            events.append((wid, model))
            item = my_queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        return worker

    logs: list[str] = []
    srv = bridge_core.SubagentBridgeServer(
        agent_fn=spy_agent,
        log_fn=logs.append,
        metrics_path=tmp_path / "stage2_exc_fallback.json",
        timeout_seconds=10.0,
        repair_tier="flash",
        native_schema=False,
    )
    port = await srv.start(0)
    try:
        code, body = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", req))
        assert code == 200
        assert json.loads(body["choices"][0]["message"]["content"]) == json.loads(fixed_valid)
        assert [w["model"] for w in workers_created] == ["pro", "flash"]
        assert events == [(0, "pro"), (1, "flash"), (0, "pro")]
        assert any("lightweight repair worker failed" in line for line in logs)
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_native_schema_stage3_repair_on_invalid_dict_passes_previous_json_and_inlined_schema(
    tmp_path: Path,
) -> None:
    schema = {
        "title": "RootSchema",
        "type": "object",
        "$defs": {
            "Item": {
                "title": "Item",
                "type": "object",
                "properties": {"greeting": {"type": "string"}},
                "required": ["greeting"],
                "additionalProperties": False,
            }
        },
        "properties": {"result": {"$ref": "#/$defs/Item"}},
        "required": ["result"],
        "additionalProperties": False,
    }
    expected_inlined = bridge_core.inline_schema_for_native_finish(schema)

    calls: list[dict[str, Any]] = []
    workers_created: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = [
        {"wrong": "значение"},
        {"result": {"greeting": "Привет"}},
    ]

    def spy_agent(*, role: str, type_name: str, model: str):
        wid = len(workers_created)
        workers_created.append({"id": wid, "role": role, "model": model})

        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            calls.append({"wid": wid, "model": model, "prompt": prompt, "schema": schema})
            return outcomes.pop(0)

        return worker

    metrics_path = tmp_path / "native_stage3_repair.json"
    srv = bridge_core.SubagentBridgeServer(
        agent_fn=spy_agent,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
        repair_tier="flash",
        native_schema=True,
    )
    port = await srv.start(0)
    req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Say hello"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "greeting_schema", "schema": schema},
        },
    }
    try:
        code, body = await _raw_http_exchange(port, _http_post_json("/v1/chat/completions", req))
        assert code == 200
        assert json.loads(body["choices"][0]["message"]["content"]) == {
            "result": {"greeting": "Привет"}
        }
        assert len(workers_created) == 1
        assert len(calls) == 2
        assert calls[0]["wid"] == 0 and calls[1]["wid"] == 0
        assert calls[0]["schema"] == expected_inlined
        assert calls[1]["schema"] == expected_inlined
        assert "Previous response JSON:" in calls[1]["prompt"]
        assert '{"wrong": "значение"}' in calls[1]["prompt"]
    finally:
        await srv.stop()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(metrics) == 1
    assert metrics[0]["status"] == "ok"
    assert metrics[0]["bridge_repairs"] == 1


# ---------------------------------------------------------------------------
# WS-8: Telemetry in all branches, awaiting_human alert, glossary decide, SKILL.md budget
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_record_metric_telemetry_in_all_branches_and_defaults_compatible(
    tmp_path: Path,
) -> None:
    from datetime import datetime

    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    schema_req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Check"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "tel_schema", "schema": schema},
        },
    }
    fallback_req = {
        "model": "subagent-pro",
        "messages": [{"role": "user", "content": "Fallback"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "fallback_schema", "schema": schema},
        },
    }

    # 1. Direct _record_metric call without new optional telemetry kwargs remains compatible
    direct_metrics_path = tmp_path / "direct_metrics.json"
    direct_srv = bridge_core.SubagentBridgeServer(
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        metrics_path=direct_metrics_path,
        timeout_seconds=10.0,
    )
    direct_srv._record_metric(
        cid=1,
        schema_name="legacy_call",
        req_model="subagent-pro",
        tier="pro",
        prompt_chars=10,
        prompt_bytes=10,
        truncation_risk=False,
        response_chars=5,
        repairs=0,
        repair_errors=[],
        elapsed=0.1,
        status="ok",
    )
    assert len(direct_srv.metrics) == 1
    assert direct_srv.metrics[0]["started_at"] is None
    assert direct_srv.metrics[0]["completed_at"] is None
    assert direct_srv.metrics[0]["in_flight_at_start"] == 0
    assert direct_srv.metrics[0]["native_schema_used"] is False
    assert direct_srv.metrics[0]["schema_bytes"] == 0

    # 2. All handle_completion branches populate telemetry fields
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def slow_then_ok(_prompt: str):
        entered.set()
        await gate.wait()
        return {"ok": True}

    async def timeout_worker(_prompt: str):
        await asyncio.sleep(5)
        return {"ok": True}

    call_idx = 0
    responses: list[Any] = [
        # (a) structured JSON ok with native_schema=True (also overlaps with (b) plain-text)
        slow_then_ok,
        # (b) plain-text ok while (a) is in flight -> in_flight_at_start >= 2
        "plain pong",
        # (c) raw_passthrough (3 invalid dicts -> passthrough)
        {"bad": 1},
        {"bad": 2},
        {"bad": 3},
        # (d) HTTP 500 error (unexpected RuntimeError on non-native / plain text)
        RuntimeError("boom-500"),
        # (e) native_schema runtime rejection -> scoped fallback to string mode
        RuntimeError("schema rejected by runtime"),
        '{"ok": true}',
    ]

    def multi_agent(*, role: str, type_name: str, model: str):
        async def worker(prompt: str, schema: dict[str, Any] | None = None):
            nonlocal call_idx
            item = responses[call_idx]
            call_idx += 1
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return await item(prompt)
            return item

        return worker

    metrics_path = tmp_path / "all_branches.json"
    srv = bridge_core.SubagentBridgeServer(
        agent_fn=multi_agent,
        log_fn=lambda _m: None,
        metrics_path=metrics_path,
        timeout_seconds=10.0,
        native_schema=True,
        hard_prompt_limit_bytes=4096,
    )
    port = await srv.start(0)
    try:
        # Start (a) and wait until in-flight, then run (b) concurrently
        task_a = asyncio.create_task(
            _raw_http_exchange(port, _http_post_json("/v1/chat/completions", schema_req))
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        code_b, _ = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {"model": "subagent-flash", "messages": [{"role": "user", "content": "ping"}]},
            ),
        )
        gate.set()
        code_a, _ = await task_a
        assert code_a == 200
        assert code_b == 200

        # (c) raw_passthrough
        code_c, _ = await _raw_http_exchange(
            port, _http_post_json("/v1/chat/completions", schema_req)
        )
        assert code_c == 200

        # (d) HTTP 500 on plain-text worker exception
        code_d, _ = await _raw_http_exchange(
            port,
            _http_post_json(
                "/v1/chat/completions",
                {"model": "subagent-flash", "messages": [{"role": "user", "content": "fail"}]},
            ),
        )
        assert code_d == 500

        # (e) native_schema rejection fallback -> native_schema_used becomes False
        code_e, body_e = await _raw_http_exchange(
            port, _http_post_json("/v1/chat/completions", fallback_req)
        )
        assert code_e == 200
        assert json.loads(body_e["choices"][0]["message"]["content"]) == {"ok": True}

        # (f) context_length_exceeded (prompt > 4096 bytes)
        huge_req = {
            "model": "subagent-pro",
            "messages": [{"role": "user", "content": "x" * 5000}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "tel_schema", "schema": schema},
            },
        }
        code_f, _ = await _raw_http_exchange(
            port, _http_post_json("/v1/chat/completions", huge_req)
        )
        assert code_f == 400
    finally:
        await srv.stop()

    # (g) timeout branch (503) on short-timeout server
    timeout_metrics_path = tmp_path / "timeout_tel.json"
    srv_to = bridge_core.SubagentBridgeServer(
        agent_fn=_make_fake_agent([timeout_worker])[0],
        log_fn=lambda _m: None,
        metrics_path=timeout_metrics_path,
        timeout_seconds=0.1,
        native_schema=True,
    )
    port_to = await srv_to.start(0)
    try:
        code_to, _ = await _raw_http_exchange(
            port_to, _http_post_json("/v1/chat/completions", schema_req)
        )
        assert code_to == 503
    finally:
        await srv_to.stop()

    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    to_metrics = json.loads(timeout_metrics_path.read_text(encoding="utf-8"))
    assert len(all_metrics) == 6
    assert len(to_metrics) == 1

    for rec in [*all_metrics, *to_metrics]:
        assert isinstance(rec["started_at"], str) and rec["started_at"]
        assert isinstance(rec["completed_at"], str) and rec["completed_at"]
        t_start = datetime.fromisoformat(rec["started_at"])
        t_end = datetime.fromisoformat(rec["completed_at"])
        assert t_start.tzinfo is not None and t_end.tzinfo is not None
        assert t_end >= t_start
        assert isinstance(rec["in_flight_at_start"], int) and rec["in_flight_at_start"] >= 1
        assert isinstance(rec["native_schema_used"], bool)
        assert isinstance(rec["schema_bytes"], int) and rec["schema_bytes"] >= 0

    by_status_or_schema = all_metrics
    # Find specific branch records
    plain_ok = next(m for m in by_status_or_schema if m["schema_name"] == "plain_text" and m["status"] == "ok")
    assert plain_ok["in_flight_at_start"] >= 2
    assert plain_ok["native_schema_used"] is False
    assert plain_ok["schema_bytes"] == 0

    json_ok = next(m for m in by_status_or_schema if m["schema_name"] == "tel_schema" and m["status"] == "ok")
    assert json_ok["native_schema_used"] is True
    assert json_ok["schema_bytes"] > 0

    passthrough = next(m for m in by_status_or_schema if m["status"] == "raw_passthrough")
    assert passthrough["native_schema_used"] is True
    assert passthrough["schema_bytes"] > 0

    err_500 = next(m for m in by_status_or_schema if m["status"].startswith("error:"))
    assert err_500["native_schema_used"] is False
    assert err_500["schema_bytes"] == 0

    fallback_rec = next(m for m in by_status_or_schema if m["schema_name"] == "fallback_schema")
    assert fallback_rec["status"] == "ok"
    assert fallback_rec["native_schema_used"] is False
    assert fallback_rec["schema_bytes"] > 0

    ctx_rec = next(m for m in by_status_or_schema if m["status"] == "context_length_exceeded")
    assert ctx_rec["native_schema_used"] is True
    assert ctx_rec["schema_bytes"] > 0

    assert to_metrics[0]["status"] == "timeout"
    assert to_metrics[0]["native_schema_used"] is True
    assert to_metrics[0]["schema_bytes"] > 0


@pytest.mark.asyncio
async def test_read_awaiting_human_candidates_filters_active_run_handles_minimal_schema_and_quotes_config(
    tmp_path: Path,
) -> None:
    import shlex

    # 1. Two runs in DB: only awaiting_human from the active/latest run are returned
    db_path = tmp_path / "multi_run.db"
    _create_test_db(db_path, book_id="book-h", book_status="READY_TO_EXPORT", paused=False)
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(
            """
            CREATE TABLE processing_runs (
                id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE correction_candidates (
                candidate_id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                section_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                state TEXT NOT NULL,
                review_json TEXT
            );
            """
        )
        con.executemany(
            "INSERT INTO processing_runs (id, book_id, status, created_at) VALUES (?, ?, ?, ?)",
            [
                ("run-old", "book-h", "completed", "2026-01-01T00:00:00Z"),
                ("run-active", "book-h", "active", "2026-01-02T00:00:00Z"),
            ],
        )
        con.executemany(
            "INSERT INTO correction_candidates "
            "(candidate_id, book_id, run_id, section_id, block_id, state, review_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("cand-old", "book-h", "run-old", "ch1", "b1", "awaiting_human", '{"reason": "stale"}'),
                ("cand-ok", "book-h", "run-active", "ch2", "b2", "auto_applied", '{"reason": "applied"}'),
                (
                    "cand-new-1",
                    "book-h",
                    "run-active",
                    "ch2",
                    "b5",
                    "awaiting_human",
                    json.dumps({"reason": "Спорная стилистическая правка"}, ensure_ascii=False),
                ),
                (
                    "cand-new-2",
                    "book-h",
                    "run-active",
                    "ch3",
                    "b9",
                    "awaiting_human",
                    "{not valid json",
                ),
            ],
        )
        con.commit()
    finally:
        con.close()

    spaced_cfg = tmp_path / "dir with spaces" / "linguary_bridge.toml"
    candidates = bridge_core.read_awaiting_human_candidates(
        db_path, "book-h", config_path=spaced_cfg
    )
    assert [c["candidate_id"] for c in candidates] == ["cand-new-1", "cand-new-2"]
    assert candidates[0]["section_id"] == "ch2"
    assert candidates[0]["block_id"] == "b5"
    assert candidates[0]["review_reason"] == "Спорная стилистическая правка"
    assert candidates[1]["review_reason"] == ""
    assert shlex.quote(str(spaced_cfg)) in candidates[0]["resolve_command"]
    assert candidates[0]["resolve_accept_command"] == candidates[0]["resolve_command"]
    assert "--action accept" in candidates[0]["resolve_accept_command"]
    assert "--action keep" in candidates[0]["resolve_keep_command"]
    assert shlex.quote(str(spaced_cfg)) in candidates[0]["resolve_keep_command"]
    parsed_cmd = shlex.split(candidates[0]["resolve_command"])
    assert "--config" in parsed_cmd
    assert parsed_cmd[parsed_cmd.index("--config") + 1] == str(spaced_cfg)
    assert "corrections" in parsed_cmd and "resolve" in parsed_cmd
    assert "cand-new-1" in parsed_cmd
    parsed_keep_cmd = shlex.split(candidates[0]["resolve_keep_command"])
    assert parsed_keep_cmd[parsed_keep_cmd.index("--action") + 1] == "keep"

    # 2. Minimal correction_candidates table (missing section_id/block_id/review_json) returns []
    min_db = tmp_path / "minimal_cand.db"
    _create_test_db(min_db, book_id="book-m", book_status="READY_TO_EXPORT", paused=False)
    con_min = sqlite3.connect(str(min_db))
    try:
        con_min.executescript(
            """
            CREATE TABLE processing_runs (id TEXT PRIMARY KEY, book_id TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE correction_candidates (
                candidate_id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                state TEXT NOT NULL
            );
            """
        )
        con_min.execute(
            "INSERT INTO processing_runs (id, book_id, status, created_at) VALUES ('r1', 'book-m', 'active', '2026-01-01T00:00:00Z')"
        )
        con_min.execute(
            "INSERT INTO correction_candidates (candidate_id, book_id, run_id, state) VALUES ('c1', 'book-m', 'r1', 'awaiting_human')"
        )
        con_min.commit()
    finally:
        con_min.close()

    assert bridge_core.read_awaiting_human_candidates(min_db, "book-m") == []
    assert bridge_core.read_awaiting_human_candidates(tmp_path / "missing.db", "book-m") == []

    # 3. run_workflow_main adds awaiting_human_candidates to result_payload and logs [WARNING]
    work_dir = tmp_path / "work with space"
    wf_db = work_dir / "linguary_data" / "linguary.db"
    wf_cfg = work_dir / "linguary_bridge.toml"
    bridge_core.write_config(
        wf_cfg,
        port=18891,
        data_root=work_dir / "linguary_data",
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-pro",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        timeout_seconds=60,
        max_attempts=2,
        auto_accept_glossary=True,
        sequential_analysis=True,
        concurrency=2,
        reader_level="a2",
    )
    wf_db.parent.mkdir(parents=True, exist_ok=True)
    wf_db.write_bytes(db_path.read_bytes())

    logs: list[str] = []

    async def fake_export(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    res = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "book-h",
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=logs.append,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export,
    )
    assert "awaiting_human_candidates" in res
    assert [c["candidate_id"] for c in res["awaiting_human_candidates"]] == ["cand-new-1", "cand-new-2"]
    assert any(
        "[WARNING]" in line and "review_reason" in line and "--action keep" in line and "--action accept" in line
        for line in logs
    )
    assert any(
        "[WARNING]" in line
        and "corrections resolve" in line
        and "cand-new-1" in line
        and "--action keep" in line
        and "--action accept" in line
        for line in logs
    )


@pytest.mark.asyncio
async def test_correction_review_model_toml_roundtrip_real_loader_and_workflow(
    tmp_path: Path,
) -> None:
    from linguary.adapters.config import load_settings

    # 1. write_config writes [llm].correction_review_model, load_settings accepts it,
    #    and read_config_defaults reads back both model name and resolved tier.
    for preset_name, expected_model, expected_tier in (
        ("balanced", "subagent-pro", "pro"),
        ("fast_parallel", "subagent-flash", "flash"),
        ("turbo", "subagent-flash", "flash"),
        ("max_quality", "subagent-pro", "pro"),
        ("debug", "subagent-flash", "flash"),
    ):
        _, opts = bridge_core.resolve_preset_options({"preset": preset_name})
        cfg_path = tmp_path / f"crm_{preset_name}.toml"
        bridge_core.write_config(
            cfg_path,
            port=18787,
            data_root=tmp_path / f"data_{preset_name}",
            default_model=bridge_core.tier_to_model_name(opts["default_tier"]),
            narrative_model=bridge_core.tier_to_model_name(opts["narrative_tier"]),
            pedagogical_model=bridge_core.tier_to_model_name(opts["pedagogical_tier"]),
            processing_model=bridge_core.tier_to_model_name(opts["processing_tier"]),
            correction_model=bridge_core.tier_to_model_name(opts["correction_tier"]),
            correction_review_model=bridge_core.tier_to_model_name(opts["correction_review_tier"]),
            timeout_seconds=opts["timeout_seconds"],
            max_attempts=2,
            auto_accept_glossary=True,
            sequential_analysis=opts["sequential_analysis"],
            concurrency=opts["concurrency"],
            reader_level="a2",
        )
        parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        assert parsed["llm"]["correction_review_model"] == expected_model

        loaded = load_settings(environ={}, config_path=cfg_path)
        assert loaded.llm.correction_review_model == expected_model
        assert loaded.llm.effective_correction_review_model == expected_model

        defaults = bridge_core.read_config_defaults(cfg_path)
        assert defaults["correction_review_model"] == expected_model
        assert defaults["correction_review_tier"] == expected_tier

    # 2. run_workflow_main writes correction_review_model into linguary_bridge.toml
    #    and restores it cleanly on resume_from even when bridge_options.json is absent.
    work_dir = tmp_path / "wf_crm"
    db_path = work_dir / "linguary_data" / "linguary.db"
    _create_test_db(db_path, book_id="book-crm", book_status="READY_TO_EXPORT", paused=False)
    cfg_path = work_dir / "linguary_bridge.toml"
    bridge_core.write_config(
        cfg_path,
        port=18892,
        data_root=work_dir / "linguary_data",
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-pro",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        correction_review_model="subagent-flash",
        timeout_seconds=60,
        max_attempts=2,
        auto_accept_glossary=True,
        sequential_analysis=True,
        concurrency=2,
        reader_level="a2",
    )

    async def fake_export(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "book-crm",
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export,
    )
    reloaded = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert reloaded["llm"]["correction_review_model"] == "subagent-flash"
    saved_opts = json.loads((work_dir / bridge_core.BRIDGE_OPTIONS_FILENAME).read_text(encoding="utf-8"))
    assert saved_opts["correction_review_tier"] == "flash"

    # 3. Explicit [llm].correction_review_model in TOML remains authoritative over a stale
    #    correction_review_tier in bridge_options.json on resume.
    bridge_core.write_bridge_options(
        work_dir / bridge_core.BRIDGE_OPTIONS_FILENAME,
        {"preset": "balanced", "correction_review_tier": "pro"},
    )
    await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "book-crm",
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export,
    )
    reloaded_after_stale_opts = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert reloaded_after_stale_opts["llm"]["correction_review_model"] == "subagent-flash"


def test_awaiting_glossary_payload_mentions_glossary_decide_cli(tmp_path: Path) -> None:
    import shlex

    cfg = tmp_path / "space dir" / "linguary_bridge.toml"
    payload = bridge_core._awaiting_glossary_payload(
        book_id="hp1-a2",
        reader_level="a2",
        config_path=cfg,
        data_root=tmp_path / "data",
        metrics_path=tmp_path / "metrics.json",
        total_llm_calls=5,
    )
    quoted_cfg = shlex.quote(str(cfg))
    assert "glossary decide" in payload["next_step"]
    assert quoted_cfg in payload["next_step"]
    assert quoted_cfg in payload["inspect_command"]
    assert "glossary list hp1-a2 --pending-only" in payload["inspect_command"]
    assert 'resume_from="process"' in payload["next_step"]


def test_skill_md_strict_size_budget_and_reference_doc() -> None:
    skill_md = SKILL_DIR / "SKILL.md"
    ref_md = SKILL_DIR / "references" / "reference.md"

    assert skill_md.is_file()
    raw_bytes = skill_md.read_bytes()
    text = raw_bytes.decode("utf-8")
    line_count = len(text.splitlines())

    assert line_count <= 130, f"SKILL.md has {line_count} lines (limit <= 130)"
    assert len(raw_bytes) <= 9_000, f"SKILL.md has {len(raw_bytes)} bytes (limit <= 9000)"
    assert "references/reference.md" in text
    assert "fast_parallel" in text
    assert "route_ipa_only_to_flash" in text

    assert ref_md.is_file(), "references/reference.md must exist"
    ref_text = ref_md.read_text(encoding="utf-8")
    assert "Troubleshooting" in ref_text
    assert "glossary decide" in ref_text
    assert "glossary note" in ref_text
    assert "bridge_options.json" in ref_text
    assert "slice_epub.py" in ref_text
    assert "pause_on_awaiting_human" in ref_text
    assert "{block_id, quote, gloss}" in ref_text


@pytest.mark.asyncio
async def test_mr7_restores_max_in_flight_from_persisted_metrics_with_legacy_gaps(
    tmp_path: Path,
) -> None:
    # 1. Direct helper handles legacy records without in_flight_at_start and malformed values safely
    assert bridge_core.compute_max_in_flight([]) == 0
    assert (
        bridge_core.compute_max_in_flight(
            [
                {"call_id": 1, "status": "ok"},
                {"call_id": 2, "in_flight_at_start": None},
                {"call_id": 3, "in_flight_at_start": True},
                {"call_id": 4, "in_flight_at_start": -5},
                {"call_id": 5, "in_flight_at_start": "bad"},
                {"call_id": 6, "in_flight_at_start": "²"},
            ]
        )
        == 0
    )
    assert (
        bridge_core.compute_max_in_flight(
            [
                {"call_id": 1, "status": "ok"},
                {"call_id": 2, "in_flight_at_start": 4},
                {"call_id": 3, "in_flight_at_start": "7"},
                {"call_id": 4, "in_flight_at_start": None},
                {"call_id": 5, "in_flight_at_start": True},
            ]
        )
        == 7
    )

    # 2. SubagentBridgeServer restores max_in_flight on init and preserves peak across lower-concurrency calls
    agent_fn, _, _ = _make_fake_agent(['{"ok": true}'])
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent_fn,
        log_fn=lambda _m: None,
        metrics_path=tmp_path / "srv_metrics.json",
        initial_metrics=[
            {"call_id": 1, "status": "ok"},
            {"call_id": 2, "in_flight_at_start": 6, "status": "ok"},
        ],
    )
    assert server.max_in_flight == 6
    await server.handle_completion(
        {
            "model": "subagent-pro",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "ping",
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                },
            },
        }
    )
    assert server.max_in_flight == 6
    server.reset_metrics()
    assert server.max_in_flight == 0

    # 3. Workflow resume_from="export" restores max_in_flight across .json + .jsonl metrics
    work_dir = tmp_path / "mr7_max_in_flight_work"
    db_path = work_dir / "linguary_data" / "linguary.db"
    _create_test_db(db_path, book_id="b-mif", book_status="READY_TO_EXPORT", paused=False)
    (work_dir / "bridge_metrics.json").write_text(
        json.dumps(
            [
                {"call_id": 1, "schema_name": "translate_unit", "status": "ok", "elapsed_seconds": 1.0},
                {"call_id": 2, "schema_name": "translate_unit", "status": "ok", "elapsed_seconds": 2.0, "in_flight_at_start": 6},
            ]
        ),
        encoding="utf-8",
    )
    (work_dir / "bridge_metrics.jsonl").write_text(
        json.dumps({"call_id": 3, "schema_name": "translate_unit", "status": "ok", "elapsed_seconds": 1.5, "in_flight_at_start": 9})
        + "\n",
        encoding="utf-8",
    )

    async def fake_export(cmd, label, *, cwd, log_fn, check=True):
        return 0, "", ""

    result = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-mif",
            "port": 18973,
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export,
    )
    assert result["max_in_flight"] == 9


@pytest.mark.asyncio
async def test_mr8_max_attempts_preset_paths_in_bridge_options_and_glossary_summary(
    tmp_path: Path,
) -> None:
    """MR 8: max_attempts in presets (not BRIDGE_OPTION_KEYS), output_epub/html_output_dir persistence, glossary summary."""
    # 1. max_attempts preset defaults & validation; NOT in BRIDGE_OPTION_KEYS
    assert "max_attempts" not in bridge_core.BRIDGE_OPTION_KEYS
    assert "output_epub" in bridge_core.BRIDGE_OPTION_KEYS
    assert "html_output_dir" in bridge_core.BRIDGE_OPTION_KEYS
    for preset_name, expected_attempts in (
        ("balanced", 2),
        ("fast_parallel", 2),
        ("turbo", 2),
        ("max_quality", 3),
        ("debug", 2),
    ):
        _, opts = bridge_core.resolve_preset_options({"preset": preset_name})
        assert opts["max_attempts"] == expected_attempts

    for bad_attempts in (0, -1, True, "bad"):
        with pytest.raises(ValueError, match="max_attempts"):
            bridge_core.resolve_preset_options({"max_attempts": bad_attempts})

    # 2. read_bridge_options validates output_epub / html_output_dir (non-empty strings without NUL)
    corrupt_opts = tmp_path / "corrupt_paths.json"
    corrupt_opts.write_text(
        json.dumps(
            {
                "output_epub": "   ",
                "html_output_dir": str(tmp_path / "bad\x00dir"),
                "max_attempts": 99,
            }
        ),
        encoding="utf-8",
    )
    assert bridge_core.read_bridge_options(corrupt_opts) == {}

    null_opts = tmp_path / "null_paths.json"
    null_opts.write_text(
        json.dumps({"output_epub": None, "html_output_dir": 123}),
        encoding="utf-8",
    )
    assert bridge_core.read_bridge_options(null_opts) == {}

    # 3. Fresh run with preset="max_quality", export_html=False, auto_accept_glossary=False:
    #    - writes max_attempts=3 to TOML (not bridge_options.json)
    #    - persists resolved output_epub and omits html_output_dir (no null!)
    #    - populates glossary_summary + inspect_command (--pending-only) + inspect_full_command (--full)
    epub = tmp_path / "sample.epub"
    epub.write_bytes(b"fake-epub")
    work_dir = tmp_path / "work_mr8"
    custom_epub = tmp_path / "custom_out" / "book-mq.epub"
    custom_html = tmp_path / "custom_html_out"
    glossary_json = json.dumps(
        {
            "book_id": "b-mr8",
            "total": 18,
            "pending": 4,
            "summary": {
                "decided": 2,
                "auto_mandatory": 6,
                "awaiting_review": 4,
                "suggested": 6,
            },
            "items": [],
        }
    )

    async def fake_cmd_glossary(cmd, label, *, cwd, log_fn, check=True):
        if label == "glossary-list-summary":
            return 0, glossary_json, ""
        return 0, "", ""

    res_pause = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir),
            "book_id": "b-mr8",
            "output_epub": str(custom_epub),
            "port": 18981,
            "preset": "max_quality",
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_glossary,
    )
    assert res_pause["status"] == "awaiting_glossary_review"
    assert res_pause["glossary_summary"] == {
        "total": 18,
        "pending": 4,
        "auto_mandatory": 6,
        "suggested": 6,
        "awaiting_review": 4,
    }
    assert "glossary list b-mr8 --pending-only" in res_pause["inspect_command"]
    assert "glossary list b-mr8 --full" in res_pause["inspect_full_command"]
    assert "glossary list b-mr8 --flagged" in res_pause["inspect_flagged_command"]
    assert "--flagged" in res_pause["next_step"]
    assert "--json" in res_pause["next_step"]

    parsed_toml = tomllib.loads((work_dir / "linguary_bridge.toml").read_text(encoding="utf-8"))
    assert parsed_toml["llm"]["max_attempts"] == 3

    saved_opts = json.loads((work_dir / "bridge_options.json").read_text(encoding="utf-8"))
    assert "max_attempts" not in saved_opts
    assert saved_opts["output_epub"] == str(custom_epub.resolve())
    assert "html_output_dir" not in saved_opts

    # 4. Best-effort glossary summary handles non-zero exit / invalid JSON gracefully
    async def fake_cmd_glossary_fail(cmd, label, *, cwd, log_fn, check=True):
        if label == "glossary-list-summary":
            return 1, "not-json", "cli failed"
        return 0, "", ""

    res_pause_err = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub),
            "work_dir": str(work_dir),
            "book_id": "b-mr8",
            "output_epub": str(custom_epub),
            "export_html": True,
            "html_output_dir": str(custom_html),
            "port": 18981,
            "preset": "max_quality",
            "auto_accept_glossary": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_glossary_fail,
    )
    assert res_pause_err["status"] == "awaiting_glossary_review"
    assert "glossary_summary" not in res_pause_err
    saved_opts_html = json.loads((work_dir / "bridge_options.json").read_text(encoding="utf-8"))
    assert saved_opts_html["output_epub"] == str(custom_epub.resolve())
    assert saved_opts_html["html_output_dir"] == str(custom_html.resolve())

    # 5. resume_from="export" with explicit preset restores BOTH output_epub and html_output_dir
    db_path = work_dir / "linguary_data" / "linguary.db"
    _create_test_db(db_path, book_id="b-mr8", book_status="READY_TO_EXPORT", paused=False)
    exported_targets: list[str] = []

    async def fake_export_cmd(cmd, label, *, cwd, log_fn, check=True):
        if label == "export":
            out_idx = cmd.index("--output") + 1
            exported_targets.append(cmd[out_idx])
            out_file = Path(cmd[out_idx])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            # Minimal valid EPUB for export_html
            import zipfile

            with zipfile.ZipFile(out_file, "w") as zf:
                zf.writestr("mimetype", b"application/epub+zip")
                zf.writestr(
                    "META-INF/container.xml",
                    '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
                )
                zf.writestr(
                    "OEBPS/content.opf",
                    '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" '
                    'xmlns:dc="http://purl.org/dc/elements/1.1/" version="3.0">'
                    "<metadata><dc:identifier>id-1</dc:identifier><dc:title>T</dc:title><dc:language>en</dc:language></metadata>"
                    '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
                    '<spine><itemref idref="c1"/></spine></package>',
                )
                zf.writestr(
                    "OEBPS/ch1.xhtml",
                    '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body><h1>Ch 1</h1><p>Hi</p></body></html>',
                )
        return 0, "", ""

    res_resume = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_dir),
            "book_id": "b-mr8",
            "preset": "fast_parallel",
            "export_html": True,
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_export_cmd,
    )
    assert exported_targets == [str(custom_epub.resolve())]
    assert res_resume["exported_epub"] == str(custom_epub.resolve())
    assert res_resume["html_output_dir"] == str(custom_html.resolve())
    assert (custom_html / "index.html").is_file()


# ---------------------------------------------------------------------------
# MR E5: debug_llm_payloads default, 0644 atomic writes, diagnostics summary CLI
# ---------------------------------------------------------------------------


def test_mr_e5_debug_llm_payloads_defaults_false_except_debug_and_roundtrips(
    tmp_path: Path,
) -> None:
    from linguary.adapters.config import load_settings

    for preset_name in ("balanced", "fast_parallel", "turbo", "max_quality"):
        _, opts = bridge_core.resolve_preset_options({"preset": preset_name})
        assert opts["debug_llm_payloads"] is False, f"{preset_name} must default debug_llm_payloads=False"

    _, debug_opts = bridge_core.resolve_preset_options({"preset": "debug"})
    assert debug_opts["debug_llm_payloads"] is True

    _, explicit_true = bridge_core.resolve_preset_options(
        {"preset": "balanced", "debug_llm_payloads": True}
    )
    assert explicit_true["debug_llm_payloads"] is True

    cfg_default = tmp_path / "default.toml"
    bridge_core.write_config(
        cfg_default,
        port=18787,
        data_root=tmp_path / "data_default",
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-pro",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        timeout_seconds=600,
        max_attempts=2,
        auto_accept_glossary=True,
        sequential_analysis=True,
        concurrency=4,
        reader_level="a2",
    )
    parsed_default = tomllib.loads(cfg_default.read_text(encoding="utf-8"))
    assert parsed_default["llm"]["debug_llm_payloads"] is False
    assert bridge_core.read_config_defaults(cfg_default)["debug_llm_payloads"] is False
    assert load_settings(environ={}, config_path=cfg_default).llm.debug_llm_payloads is False

    cfg_debug = tmp_path / "debug.toml"
    bridge_core.write_config(
        cfg_debug,
        port=18787,
        data_root=tmp_path / "data_debug",
        default_model="subagent-flash",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-flash",
        processing_model="subagent-flash",
        correction_model="subagent-flash",
        timeout_seconds=600,
        max_attempts=2,
        auto_accept_glossary=True,
        sequential_analysis=False,
        concurrency=4,
        reader_level="a2",
        debug_llm_payloads=True,
    )
    parsed_debug = tomllib.loads(cfg_debug.read_text(encoding="utf-8"))
    assert parsed_debug["llm"]["debug_llm_payloads"] is True
    assert bridge_core.read_config_defaults(cfg_debug)["debug_llm_payloads"] is True
    assert load_settings(environ={}, config_path=cfg_debug).llm.debug_llm_payloads is True


def test_mr_e5_write_json_atomic_sets_0644_permissions(tmp_path: Path) -> None:
    import stat

    target = tmp_path / "metrics.json"
    bridge_core.write_json_atomic(target, [{"call_id": 1}])
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_mr_e5_bridge_state_uses_diagnostics_summary_cli_for_quality_awaiting_and_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    cfg_path = tmp_path / "linguary_bridge.toml"
    cfg_path.write_text("[llm]\nmodel = 'subagent-pro'\n", encoding="utf-8")
    missing_db = tmp_path / "nonexistent.db"

    fake_summary = {
        "book_id": "book-diag",
        "run_id": "run-7",
        "import_warnings": [{"kind": "empty", "message": "w1", "section_id": None, "block_id": None}],
        "result_warnings": [
            {"kind": "style", "message": "w2", "block_id": "b1", "section_id": "s1", "chapter_number": 1},
            {"kind": "glossary", "message": "w3", "block_id": "b2", "section_id": "s1", "chapter_number": 1},
        ],
        "warnings_total": 3,
        "llm_calls_total": 10,
        "llm_retries": 2,
        "llm_validation_rejections": 1,
        "llm_failed_by_stage": {"translate": 1},
        "corrections": {
            "auto_applied": 4,
            "auto_rejected": 1,
            "awaiting_human": 1,
            "awaiting_human_candidates": [
                {
                    "candidate_id": "cand-cli-1",
                    "section_id": "sec-2",
                    "block_id": "blk-9",
                    "proposal_sha256": "abc",
                    "input_sha256": "def",
                    "review_reason": "Needs human check",
                }
            ],
        },
        "ipa": {"db_total": 55, "blocks_with_ipa": 12},
        "recovery_roots": [
            {
                "root_id": "root-cli-42",
                "generation": 3,
                "status": "stopped",
                "reason": "unknown_outcome",
                "operation_kind": "translation",
                "calls_used": 2,
                "limit": 4,
                "section_id": "sec-2",
                "has_unknown_or_sent_attempts": True,
                "task_ids": ["task-cli-1"],
            }
        ],
    }

    calls_seen: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(cmd, *, cwd=None, env=None, capture_output=False, text=False, check=False, timeout=None):
        calls_seen.append((list(cmd), dict(env or {})))
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps(fake_summary, ensure_ascii=False), stderr=""
        )

    monkeypatch.setenv("LINGUARY_LLM_API_KEY", "should-be-stripped")
    monkeypatch.setattr(bridge_core._bridge_state.subprocess, "run", fake_run)

    qual = bridge_core.read_quality_summary(
        missing_db,
        "book-diag",
        config_path=cfg_path,
        bridge_metrics=[{"call_id": 1, "bridge_repairs": 2}],
        epubcheck_summary=bridge_core.EpubCheckSummary(status="passed"),
    )
    assert qual == {
        "import_warnings": 1,
        "result_warnings": 2,
        "warnings_total": 3,
        "llm_retries": 2,
        "llm_validation_rejections": 1,
        "bridge_repairs": 2,
        "auto_applied": 4,
        "auto_rejected": 1,
        "awaiting_human": 1,
        "ipa_notes_count": None,
        "ipa_db_total": 55,
        "ipa_epub_rendered": None,
        "ipa_epub_standalone": None,
        "ipa_epub_in_notes": None,
        "epubcheck_status": "passed",
    }

    awaiting = bridge_core.read_awaiting_human_candidates(
        missing_db, "book-diag", config_path=cfg_path
    )
    assert len(awaiting) == 1
    assert awaiting[0]["candidate_id"] == "cand-cli-1"
    assert awaiting[0]["review_reason"] == "Needs human check"
    assert "--action accept" in awaiting[0]["resolve_accept_command"]
    assert "--action keep" in awaiting[0]["resolve_keep_command"]

    roots = bridge_core._read_rooted_task_recovery_roots(
        missing_db, "book-diag", "task-cli-1", config_path=cfg_path
    )
    assert roots == [
        {
            "root_id": "root-cli-42",
            "generation": 3,
            "status": "stopped",
            "reason": "unknown_outcome",
            "operation_kind": "translation",
            "has_unknown_or_sent_attempts": True,
        }
    ]
    assert bridge_core._read_rooted_task_recovery_roots(
        missing_db, "book-diag", "other-task", config_path=cfg_path
    ) == []

    assert len(calls_seen) == 4
    for argv, env in calls_seen:
        assert argv[-4:] == ["diagnostics", "summary", "book-diag", "--json"]
        assert "--config" in argv and argv[argv.index("--config") + 1] == str(cfg_path)
        assert "LINGUARY_LLM_API_KEY" not in env


def test_mr_e5_diagnostics_summary_cli_end_to_end_real_db(tmp_path: Path) -> None:
    """Real end-to-end check: `fetch_diagnostics_summary` invokes live `linguary diagnostics summary --json`."""
    from datetime import UTC, datetime

    from linguary.adapters.config import load_settings
    from linguary.application.ports.persistence import BookRecord
    from linguary.composition import build_application
    from linguary.domain import (
        BookMetadata,
        BookStatus,
        ErrorType,
        LLMCallLog,
        LLMCallStage,
        TaskError,
    )

    data_root = tmp_path / "real_data"
    cfg_path = tmp_path / "linguary_bridge.toml"
    bridge_core.write_config(
        cfg_path,
        port=18787,
        data_root=data_root,
        default_model="subagent-pro",
        narrative_model="subagent-flash",
        pedagogical_model="subagent-pro",
        processing_model="subagent-pro",
        correction_model="subagent-pro",
        timeout_seconds=60,
        max_attempts=2,
        auto_accept_glossary=True,
        sequential_analysis=True,
        concurrency=2,
        reader_level="a2",
    )
    settings = load_settings(environ={}, config_path=cfg_path)
    app = build_application(settings=settings, migrate=True)
    now = datetime.now(UTC)
    with app.unit_of_work.transaction() as tx:
        tx.books.add(
            BookRecord(
                id="real-book-1",
                metadata=BookMetadata(title="Real Book", authors=("Author",)),
                source_language="en",
                target_language="ru",
                status=BookStatus.COMPLETED,
                source_epub_path=str(tmp_path / "book.epub"),
                created_at=now,
            )
        )
        tx.llm_calls.add(
            LLMCallLog(
                id="call-fail-1",
                book_id="real-book-1",
                stage=LLMCallStage.TRANSLATION_UNIT,
                provider="subagent-bridge",
                model="subagent-pro",
                started_at=now,
                duration_ms=120,
                attempt=1,
                success=False,
                error=TaskError(type=ErrorType.VALIDATION, message="validator rejected"),
            )
        )

    db_path = data_root / "linguary.db"
    summary = bridge_core.fetch_diagnostics_summary("real-book-1", cfg_path, db_path=db_path)
    assert summary is not None
    assert summary["book_id"] == "real-book-1"
    assert summary["llm_validation_rejections"] == 1
    assert summary["ipa"]["db_total"] == 0

    qual = bridge_core.read_quality_summary(db_path, "real-book-1", config_path=cfg_path)
    assert qual["llm_validation_rejections"] == 1
    assert qual["ipa_db_total"] == 0
    assert qual["ipa_epub_rendered"] is None


def test_mr_e5_non_venv_host_python_shim_import_does_not_pollute_sys_path_or_cli_prefix() -> None:
    """MR E5 regression: outside `.venv` (`python -S`), shim fallback cleans up `sys.path`/`sys.modules` and keeps `uv run python`."""
    import subprocess

    script = r"""
import importlib.util
import json
import sys
from pathlib import Path

scripts_dir = Path(sys.argv[1])
src_dir = str((scripts_dir.parents[3] / "src").resolve())

def _load(name):
    path = scripts_dir / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"isolated_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

path_before = list(sys.path)
embed_mod = _load("embed_illustrations")
export_mod = _load("export_html")
path_after = list(sys.path)
linguary_mods = [m for m in sys.modules if m == "linguary" or m.startswith("linguary.")]

png_1x1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)
detected = list(embed_mod.detect_image_format(png_1x1))

bridge_core = _load("bridge_core")
prefix_state = bridge_core._bridge_state._linguary_cli_prefix()
prefix_ill = bridge_core._bridge_illustrations._linguary_cli_prefix()

# Even if `<repo_root>/src` is manually inserted into sys.path in a non-venv Python,
# `_linguary_cli_prefix()` must still choose `uv run python` (not `sys.executable`).
sys.path.insert(0, src_dir)
prefix_with_src = bridge_core._bridge_state._linguary_cli_prefix()

print(json.dumps({
    "path_unchanged": path_after == path_before,
    "src_in_path": src_dir in path_after,
    "linguary_mods": linguary_mods,
    "embed_core_none": embed_mod._core_embed_illustrations_into_epub is None,
    "export_core_none": export_mod._core_export_epub_to_html is None,
    "detected": detected,
    "prefix_state": prefix_state,
    "prefix_ill": prefix_ill,
    "prefix_with_src": prefix_with_src,
}))
"""
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-S", "-c", script, str(SCRIPTS_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"python -S probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads(proc.stdout)
    assert data["path_unchanged"] is True
    assert data["src_in_path"] is False
    assert data["linguary_mods"] == []
    assert data["embed_core_none"] is True
    assert data["export_core_none"] is True
    assert data["detected"] == [".png", "image/png"]
    assert data["prefix_state"] == ["uv", "run", "python", "-m", "linguary.cli"]
    assert data["prefix_ill"] == ["uv", "run", "python", "-m", "linguary.cli"]
    assert data["prefix_with_src"] == ["uv", "run", "python", "-m", "linguary.cli"]


# ---------------------------------------------------------------------------
# MR S1: Optional pause_on_awaiting_human lifecycle
# ---------------------------------------------------------------------------


def _seed_awaiting_human_db(
    db_path: Path,
    *,
    book_id: str,
    book_status: str = "READY_TO_PROCESS",
    with_candidates: bool = True,
    with_failed_task: bool = False,
) -> None:
    _create_test_db(
        db_path,
        book_id=book_id,
        book_status=book_status,
        paused=False,
        tasks=[
            {
                "id": "task-fail-1",
                "task_type": "chapter_correction",
                "status": "failed",
                "error_type": "ValidationError",
                "error_message": "err",
            }
        ]
        if with_failed_task
        else None,
    )
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(
            """
            CREATE TABLE processing_runs (
                id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE correction_candidates (
                candidate_id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                section_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                state TEXT NOT NULL,
                review_json TEXT
            );
            """
        )
        con.execute(
            "INSERT INTO processing_runs (id, book_id, status, created_at) VALUES (?, ?, ?, ?)",
            ("run-active", book_id, "active", "2026-12-30T00:00:00Z"),
        )
        if with_candidates:
            con.execute(
                "INSERT INTO correction_candidates "
                "(candidate_id, book_id, run_id, section_id, block_id, state, review_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    "cand-s1-1",
                    book_id,
                    "run-active",
                    "ch4",
                    "blk-42",
                    "awaiting_human",
                    json.dumps({"reason": "Спорный выбор оттенка значения"}, ensure_ascii=False),
                ),
            )
        con.commit()
    finally:
        con.close()


@pytest.mark.asyncio
async def test_mr_s1_pause_on_awaiting_human_defaults_persistence_and_full_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """MR S1: `pause_on_awaiting_human` default/persistence, no extra subprocess at False, conditional next_step, and loop-free resume."""
    import shlex
    import subprocess

    # 1. Option allowlist, preset defaults (False), parsing, and bridge_options.json validation
    assert "pause_on_awaiting_human" in bridge_core.BRIDGE_OPTION_KEYS
    for preset_name in bridge_core.BRIDGE_PRESETS:
        _, opts = bridge_core.resolve_preset_options({"preset": preset_name})
        assert opts["pause_on_awaiting_human"] is False

    _, opts_true = bridge_core.resolve_preset_options({"pause_on_awaiting_human": True})
    assert opts_true["pause_on_awaiting_human"] is True
    _, opts_str = bridge_core.resolve_preset_options({"pause_on_awaiting_human": "true"})
    assert opts_str["pause_on_awaiting_human"] is True

    opts_file = tmp_path / "opts_s1.json"
    bridge_core.write_bridge_options(
        opts_file, {"preset": "balanced", "pause_on_awaiting_human": True}
    )
    assert bridge_core.read_bridge_options(opts_file) == {
        "preset": "balanced",
        "pause_on_awaiting_human": True,
    }
    bad_opts_file = tmp_path / "opts_s1_bad.json"
    bad_opts_file.write_text(json.dumps({"pause_on_awaiting_human": "yes"}), encoding="utf-8")
    assert bridge_core.read_bridge_options(bad_opts_file) == {}

    # 2. Default pause_on_awaiting_human=False: does NOT pause, keeps [WARNING], NO extra subprocess!
    work_default = tmp_path / "work_default"
    db_default = work_default / "linguary_data" / "linguary.db"
    _seed_awaiting_human_db(db_default, book_id="book-def", book_status="READY_TO_PROCESS")

    diag_subprocs: list[list[str]] = []
    real_read_awaiting = bridge_core.read_awaiting_human_candidates
    read_awaiting_calls: list[str] = []

    def spy_read_awaiting(*args, **kwargs):
        read_awaiting_calls.append("called")
        return real_read_awaiting(*args, **kwargs)

    def fake_diag_run(cmd, *, cwd=None, env=None, capture_output=False, text=False, check=False, timeout=None):
        diag_subprocs.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "book_id": "book-def",
                    "run_id": "run-active",
                    "import_warnings": [],
                    "result_warnings": [],
                    "warnings_total": 0,
                    "llm_calls_total": 1,
                    "llm_retries": 0,
                    "llm_validation_rejections": 0,
                    "corrections": {
                        "auto_applied": 0,
                        "auto_rejected": 0,
                        "awaiting_human": 1,
                        "awaiting_human_candidates": [
                            {
                                "candidate_id": "cand-s1-1",
                                "section_id": "ch4",
                                "block_id": "blk-42",
                                "review_reason": "Спорный выбор оттенка значения",
                            }
                        ],
                    },
                    "ipa": {"db_total": 0},
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(bridge_core, "read_awaiting_human_candidates", spy_read_awaiting)
    monkeypatch.setattr(bridge_core._bridge_state.subprocess, "run", fake_diag_run)

    default_labels: list[str] = []
    default_logs: list[str] = []

    async def fake_cmd_default(cmd, label, *, cwd, log_fn, check=True):
        default_labels.append(label)
        return 0, "", ""

    res_default = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_default),
            "book_id": "book-def",
            "port": 18991,
            "resume_from": "process",
            "auto_accept_glossary": False,
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=default_logs.append,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_default,
    )
    capsys.readouterr()
    assert res_default["status"] == "completed"
    assert "export" in default_labels
    assert len(read_awaiting_calls) == 1
    assert len(diag_subprocs) == 1
    assert any("[WARNING]" in line and "cand-s1-1" in line for line in default_logs)
    assert [c["candidate_id"] for c in res_default["awaiting_human_candidates"]] == ["cand-s1-1"]

    # Restore spies for remaining subcases
    monkeypatch.setattr(bridge_core, "read_awaiting_human_candidates", real_read_awaiting)
    monkeypatch.setattr(
        bridge_core._bridge_state.subprocess,
        "run",
        bridge_core._bridge_state._REAL_SUBPROCESS_RUN,
    )

    # 3. pause_on_awaiting_human=True + generate_illustrations=False -> pauses before export with next_step resume_from="export"
    work_exp = tmp_path / "work pause export"
    db_exp = work_exp / "linguary_data" / "linguary.db"
    _seed_awaiting_human_db(db_exp, book_id="book-pause-exp", book_status="READY_TO_PROCESS")
    exp_labels: list[str] = []
    exp_logs: list[str] = []

    async def fake_cmd_exp(cmd, label, *, cwd, log_fn, check=True):
        exp_labels.append(label)
        return 0, "", ""

    res_pause_exp = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_exp),
            "book_id": "book-pause-exp",
            "port": 18992,
            "resume_from": "process",
            "auto_accept_glossary": False,
            "pause_on_awaiting_human": True,
            "generate_illustrations": False,
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=exp_logs.append,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_exp,
    )
    printed_exp = json.loads(capsys.readouterr().out)
    assert printed_exp == res_pause_exp
    assert res_pause_exp["status"] == "awaiting_correction_review"
    assert exp_labels == ["process", "worker-process"]
    assert not any("[WARNING]" in line for line in exp_logs)
    assert [c["candidate_id"] for c in res_pause_exp["awaiting_human_candidates"]] == ["cand-s1-1"]
    quoted_cfg_exp = shlex.quote(str(work_exp / "linguary_bridge.toml"))
    assert f"--config {quoted_cfg_exp} corrections list book-pause-exp --awaiting-only" in res_pause_exp["inspect_command"]
    assert "corrections list" in res_pause_exp["next_step"]
    assert "corrections resolve" in res_pause_exp["next_step"]
    assert "[--full]" in res_pause_exp["next_step"]
    assert "[--json]" in res_pause_exp["next_step"]
    assert 'resume_from="export"' in res_pause_exp["next_step"]
    assert 'resume_from="illustrations"' not in res_pause_exp["next_step"]
    saved_opts_exp = json.loads((work_exp / bridge_core.BRIDGE_OPTIONS_FILENAME).read_text(encoding="utf-8"))
    assert saved_opts_exp["pause_on_awaiting_human"] is True

    # 3b. Resuming with resume_from="export" MUST NOT loop back into pause even if candidate remains unresolved
    con = sqlite3.connect(str(db_exp))
    try:
        con.execute("UPDATE books SET status = 'READY_TO_EXPORT' WHERE id = 'book-pause-exp'")
        con.commit()
    finally:
        con.close()

    res_after_exp = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_exp),
            "book_id": "book-pause-exp",
            "resume_from": "export",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=exp_logs.append,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_exp,
    )
    capsys.readouterr()
    assert res_after_exp["status"] == "completed"
    assert "export" in exp_labels
    assert any(
        line.startswith("[WARNING]") and res_pause_exp["inspect_command"] in line
        for line in exp_logs
    )

    # 4. pause_on_awaiting_human=True + generate_illustrations=True -> pauses BEFORE illustrations with resume_from="illustrations"
    work_ill = tmp_path / "work_pause_ill"
    db_ill = work_ill / "linguary_data" / "linguary.db"
    _seed_awaiting_human_db(db_ill, book_id="book-pause-ill", book_status="READY_TO_PROCESS")
    ill_phase_calls: list[str] = []

    async def fake_ill_phase(**kwargs):
        ill_phase_calls.append("called")
        return {"enabled": True, "images_generated": 0, "moments_planned": 0, "incomplete": False}

    monkeypatch.setattr(bridge_core, "_run_illustrations_phase", fake_ill_phase)
    ill_labels: list[str] = []

    async def fake_cmd_ill(cmd, label, *, cwd, log_fn, check=True):
        ill_labels.append(label)
        return 0, "", ""

    res_pause_ill = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_ill),
            "book_id": "book-pause-ill",
            "port": 18993,
            "resume_from": "process",
            "auto_accept_glossary": False,
            "pause_on_awaiting_human": True,
            "generate_illustrations": True,
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_ill,
    )
    printed_ill = json.loads(capsys.readouterr().out)
    assert printed_ill == res_pause_ill
    assert res_pause_ill["status"] == "awaiting_correction_review"
    assert ill_phase_calls == []
    assert ill_labels == ["process", "worker-process"]
    assert 'resume_from="illustrations"' in res_pause_ill["next_step"]
    assert 'resume_from="export"' not in res_pause_ill["next_step"]

    # 4b. Resuming with resume_from="illustrations" proceeds into illustrations + export without pause loop
    con = sqlite3.connect(str(db_ill))
    try:
        con.execute("UPDATE books SET status = 'READY_TO_EXPORT' WHERE id = 'book-pause-ill'")
        con.commit()
    finally:
        con.close()

    res_after_ill = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_ill),
            "book_id": "book-pause-ill",
            "resume_from": "illustrations",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_ill,
    )
    capsys.readouterr()
    assert res_after_ill["status"] == "completed"
    assert ill_phase_calls == ["called"]
    assert "export" in ill_labels

    # 5. pause_on_awaiting_human=True with 0 candidates does NOT pause; retry_failed with candidates DOES pause
    work_empty = tmp_path / "work_empty_cand"
    db_empty = work_empty / "linguary_data" / "linguary.db"
    _seed_awaiting_human_db(
        db_empty, book_id="book-empty", book_status="READY_TO_PROCESS", with_candidates=False
    )
    res_empty = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_empty),
            "book_id": "book-empty",
            "port": 18994,
            "resume_from": "process",
            "auto_accept_glossary": False,
            "pause_on_awaiting_human": True,
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_exp,
    )
    capsys.readouterr()
    assert res_empty["status"] == "completed"

    work_retry = tmp_path / "work_retry_pause"
    db_retry = work_retry / "linguary_data" / "linguary.db"
    _seed_awaiting_human_db(
        db_retry,
        book_id="book-retry",
        book_status="FAILED",
        with_candidates=True,
        with_failed_task=True,
    )

    async def fake_cmd_retry(cmd, label, *, cwd, log_fn, check=True):
        if label == "worker-retry":
            con_r = sqlite3.connect(str(db_retry))
            try:
                con_r.execute("UPDATE processing_tasks SET status = 'succeeded' WHERE book_id = 'book-retry'")
                con_r.execute("UPDATE books SET status = 'READY_TO_EXPORT' WHERE id = 'book-retry'")
                con_r.commit()
            finally:
                con_r.close()
        return 0, "", ""

    res_retry_pause = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_retry),
            "book_id": "book-retry",
            "port": 18995,
            "resume_from": "retry_failed",
            "pause_on_awaiting_human": True,
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_retry,
    )
    capsys.readouterr()
    assert res_retry_pause["status"] == "awaiting_correction_review"
    assert 'resume_from="export"' in res_retry_pause["next_step"]

    # 6. Persisted across awaiting_glossary_review -> resume_from="process" (without re-passing pause_on_awaiting_human)
    epub_gl = tmp_path / "gl.epub"
    epub_gl.write_bytes(b"fake-epub")
    work_gl = tmp_path / "work_gl_pause"

    async def fake_cmd_gl(cmd, label, *, cwd, log_fn, check=True):
        if label == "worker-analyze":
            _seed_awaiting_human_db(
                work_gl / "linguary_data" / "linguary.db",
                book_id="book-gl",
                book_status="GLOSSARY_REVIEW",
                with_candidates=True,
            )
        return 0, "", ""

    res_gl = await bridge_core.run_workflow_main(
        args={
            "epub_path": str(epub_gl),
            "work_dir": str(work_gl),
            "book_id": "book-gl",
            "port": 18996,
            "auto_accept_glossary": False,
            "pause_on_awaiting_human": True,
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_gl,
    )
    capsys.readouterr()
    assert res_gl["status"] == "awaiting_glossary_review"

    res_gl_proc = await bridge_core.run_workflow_main(
        args={
            "work_dir": str(work_gl),
            "book_id": "book-gl",
            "resume_from": "process",
            "run_epubcheck": False,
        },
        agent_fn=_make_fake_agent([])[0],
        log_fn=lambda _m: None,
        phase_fn=lambda _p: None,
        workspaces=[tmp_path],
        run_cmd_fn=fake_cmd_gl,
    )
    capsys.readouterr()
    assert res_gl_proc["status"] == "awaiting_correction_review"
    assert 'resume_from="export"' in res_gl_proc["next_step"]








@pytest.mark.asyncio
@pytest.mark.parametrize("rescue", [False, True])
async def test_wall_timeout_after_suspend(tmp_path, rescue):
    loop = asyncio.get_running_loop()
    gap = 0
    released = asyncio.Event()
    finished = asyncio.Event()

    async def worker(prompt):
        nonlocal gap
        gap = 3780
        if rescue:
            loop.call_later(.01, released.set)
        try:
            await released.wait()
            return "awake"
        finally:
            finished.set()

    agent, _, _ = _make_fake_agent([worker])
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent, log_fn=lambda line: None, metrics_path=tmp_path / "metrics.json",
        timeout_seconds=30, mono_clock=loop.time, wall_clock=lambda: loop.time() + gap,
        wake_grace_seconds=.05, poll_interval=.001,
    )
    port = await server.start(0)
    try:
        code, body = await _raw_http_exchange(port, _http_post_json(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "ping"}]},
        ))
        assert code == (200 if rescue else 503)
        assert finished.is_set()
        assert not server.in_flight_calls
        assert server.metrics[0]["wall_elapsed_seconds"] >= 3780
        if not rescue:
            assert body["error"]["code"] == "subagent_timeout"
            assert server.metrics[0]["timeout_reason"] == "wall_clock_timeout"
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_exhausted_wall_budget_closes_coroutine():
    http = bridge_core._bridge_http
    pending = asyncio.sleep(10)
    with pytest.raises(http.WallClockTimeoutError):
        await http.await_with_wall_clock_timeout(
            pending, mono_timeout=10, wall_timeout=0, wake_grace=60,
            mono_clock=lambda: 0, wall_clock=lambda: 0,
        )
    assert pending.cr_frame is None


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot", [None, "process:running=1"])
async def test_progress_detects_first_tick_sleep(monkeypatch, tmp_path, snapshot):
    stop = asyncio.Event()
    reads = 0
    wall = 0

    def read(*args, **kwargs):
        nonlocal reads, wall
        reads += 1
        if reads == 1:
            wall = 3780
        return snapshot

    class Process:
        async def communicate(self):
            await stop.wait()
            self.returncode = 0
            return b"", b""

    async def spawn(*args, **kwargs):
        return Process()

    lines = []

    def log(line):
        lines.append(line)
        if "suspension gap" in line:
            stop.set()

    monkeypatch.setattr(bridge_core, "_read_progress_snapshot", read)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    async with asyncio.timeout(.4):
        await bridge_core.run_cmd(["worker"], "worker", cwd=tmp_path, db_path=tmp_path / "db",
                                  log_fn=log, mono_clock=lambda: 0, wall_clock=lambda: wall,
                                  poll_interval=.001)
    assert any("gap of +3780s" in line for line in lines)
    assert any("oldest_in_flight=none" in line for line in lines) == bool(snapshot)


@pytest.mark.asyncio
async def test_wall_timeout_carries_gap_from_previous_stage():
    http = bridge_core._bridge_http
    released = asyncio.Event()
    clock = asyncio.get_running_loop().time
    async with asyncio.timeout(.4):
        with pytest.raises(http.WallClockTimeoutError):
            await http.await_with_wall_clock_timeout(
                released.wait(), mono_timeout=500, wall_timeout=.01, wake_grace=0,
                mono_clock=clock, wall_clock=clock, poll_interval=.001,
            )


@pytest.mark.asyncio
async def test_wall_deadline_survives_suspend_between_remaining_budget_and_wait(tmp_path):
    wall_reads = 0

    def wall_clock():
        nonlocal wall_reads
        wall_reads += 1
        return 0 if wall_reads == 1 else 3780

    server = bridge_core.SubagentBridgeServer(
        agent_fn=_make_fake_agent([])[0], log_fn=lambda line: None,
        metrics_path=tmp_path / "metrics.json", mono_clock=lambda: 0,
        wall_clock=wall_clock, wake_grace_seconds=0,
    )
    pending = asyncio.Event().wait()
    tasks_before = asyncio.all_tasks()
    async with asyncio.timeout(.2):
        with pytest.raises(bridge_core._bridge_http.WallClockTimeoutError):
            await server._await_deadline(pending, 30, 30)
    assert pending.cr_frame is None
    assert asyncio.all_tasks() == tasks_before


@pytest.mark.asyncio
async def test_workflow_excludes_other_launches_and_isolates_smoke_metrics(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(work, target_is_directory=True)
    old = {
        work / "bridge_metrics.json": b'[{"call_id": 41}]',
        work / "bridge_metrics.jsonl": b'{"call_id":41}\n',
        work / "linguary_bridge.toml": b"# previous run\n",
        work / "bridge_options.json": b'{"preset":"fast_parallel"}',
        work / "linguary_data" / "linguary.db": b"previous book data",
    }
    for path, content in old.items():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    started, release = asyncio.Event(), asyncio.Event()

    def agent(**_kwargs):
        async def answer(_prompt, *, schema):
            started.set()
            await release.wait()
            return {"result": {"greeting": "Привет"}}
        return answer

    pending = asyncio.create_task(bridge_core.run_workflow_main(
        args={"work_dir": str(work), "port": 0, "smoke_test": True},
        agent_fn=agent, log_fn=lambda _: None, phase_fn=lambda _: None,
    ))
    try:
        await asyncio.wait_for(started.wait(), 10)
        with pytest.raises(RuntimeError, match=r"\.linguary-bridge\.lock"):
            await _run_smoke(alias)
        assert (await _run_smoke(tmp_path / "independent"))["status"] == "smoke_ok"
    finally:
        release.set()
        result = await pending
    assert result["status"] == "smoke_ok"
    assert (await _run_smoke(alias))["status"] == "smoke_ok"
    assert {path: path.read_bytes() for path in old} == old
    assert (work / ".linguary-bridge.lock").stat().st_mode & 0o777 == 0o600


async def _run_smoke(work: Path, greeting: str = "Привет", **options: Any) -> dict[str, Any]:
    agent, _, _ = _make_fake_agent([{"result": {"greeting": greeting}}] * 3)
    return await bridge_core.run_workflow_main(
        args={"work_dir": str(work), "port": 0, "smoke_test": True, **options},
        agent_fn=agent, log_fn=lambda _: None, phase_fn=lambda _: None,
    )


@pytest.mark.asyncio
async def test_smoke_rejects_empty_greeting_without_leaking_response(tmp_path: Path, capsys) -> None:
    with pytest.raises(RuntimeError, match=r"Smoke test.*greeting"):
        await _run_smoke(tmp_path, " \t ")
    assert "SMOKE_OK" not in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [tmp_path / ".linguary-bridge.lock"]


@pytest.mark.asyncio
async def test_smoke_failure_keeps_model_body_out_of_logs(tmp_path: Path, capsys) -> None:
    raw = "private invalid model reply"
    agent, _, _ = _make_fake_agent([raw] * 3)
    logs: list[str] = []
    with pytest.raises(RuntimeError, match="Smoke test response"):
        await bridge_core.run_workflow_main(
            args={"work_dir": str(tmp_path), "port": 0, "smoke_test": True},
            agent_fn=agent, log_fn=logs.append, phase_fn=lambda _: None,
        )
    assert all(raw not in line for line in logs)
    assert raw not in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize("collision", ["same-file", "parent", "index-symlink", "case-alias", "index-escape",
                                        "epub-directory", "epub-parent-file", "index-directory"])
async def test_workflow_rejects_export_collisions_before_mutation(tmp_path: Path, collision: str) -> None:
    import socket

    work = tmp_path / "work"
    work.mkdir()
    metrics = work / "bridge_metrics.json"
    metrics.write_bytes(b'[{"call_id":42}]')
    epub = tmp_path / "input.epub"
    epub.touch()
    html = work / "html"
    output = html / "index.html"
    if collision == "parent":
        output = html
    elif collision == "index-symlink":
        html.mkdir()
        output.symlink_to(work / ".linguary-bridge.lock")
        output = work / "book.epub"
    elif collision == "case-alias":
        probe = work / "MiXeD"
        probe.touch()
        if not (work / "mixed").exists():
            pytest.skip("This file system distinguishes case")
        output = html / "INDEX.HTML"
    elif collision == "index-escape":
        html.mkdir()
        output.symlink_to(tmp_path / "outside.html")
        output = work / "book.epub"
    elif collision == "epub-directory":
        output = work / "book.epub"
        output.mkdir()
    elif collision == "epub-parent-file":
        parent = work / "existing-file"
        parent.touch()
        output = parent / "book.epub"
    elif collision == "index-directory":
        output.mkdir(parents=True)
        output = work / "book.epub"
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with pytest.raises(ValueError, match=r"(?i)(output|export|index\.html)"):
            await bridge_core.run_workflow_main(
                args={"work_dir": str(work), "port": busy.getsockname()[1],
                      "epub_path": str(epub), "output_epub": str(output),
                      "export_html": True, "html_output_dir": str(html)},
                agent_fn=_make_fake_agent([])[0], log_fn=lambda _: None, phase_fn=lambda _: None,
            )
    assert metrics.read_bytes() == b'[{"call_id":42}]'
    assert (await _run_smoke(work))["status"] == "smoke_ok"


@pytest.mark.asyncio
async def test_bridge_authenticates_known_routes_before_reading_body(tmp_path: Path) -> None:
    agent, _, _ = _make_fake_agent(["pong"])
    server = bridge_core.SubagentBridgeServer(
        agent_fn=agent, log_fn=lambda _: None, metrics_path=tmp_path / "metrics.json",
        api_key="fixture-current-key",
    )
    port = await server.start(0)
    try:
        for auth in (
            b"",
            b"Authorization: Bearer fixture-previous-key\r\n",
            b"Authorization: Bearer fixture-current-key\r\nAuthorization: Bearer fixture-current-key\r\n",
            b"Authorization:\xa0Bearer fixture-current-key\r\n",
        ):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(b"POST /chat/completions HTTP/1.1\r\nContent-Length: 55\r\n" + auth + b"\r\n")
                await writer.drain()
                reply = await asyncio.wait_for(reader.read(), 2)
                assert reply.startswith(b"HTTP/1.1 401 ")
                assert b"\r\nWWW-Authenticate: Bearer\r\n" in reply
            finally:
                writer.close()
                await writer.wait_closed()
        code, _ = await _raw_http_exchange(port, b"GET /unknown HTTP/1.1\r\n\r\n")
        assert code == 404
        for path in (b"/models", b"/v1/models"):
            code, result = await _raw_http_exchange(
                port, b"GET " + path + b" HTTP/1.1\r\nAuthorization: Bearer fixture-current-key\r\n\r\n",
            )
            assert code == 200 and result["object"] == "list"
        assert server.metrics == []
    finally:
        await server.stop()


def _synthetic_book_reply(prompt: str, properties: dict[str, Any]) -> dict[str, Any]:
    import re

    aliases = list(dict.fromkeys(re.findall(r"(?m)^\[(b\d+)\](?:$| режим )", prompt)))
    assert aliases, prompt[:500]
    if "chapter_summary" in properties:
        return {
            "translation_instructions": "Сохранить нейтральное повествование.",
            "chapter_summary": "The scene continues.",
            "glossary_candidates": [], "context_facts": [],
            "scenes": [{
                "start_block_id": aliases[0], "end_block_id": aliases[-1],
                "summary": "Действие продолжается.", "location": None, "participants": [],
                "visual_facts": [], "visual_assumptions": [], "continues_previous_scene": False,
            }],
        }
    if "treatment_plan" in properties:
        result = {
            "treatment_plan": [
                {"source_block_id": alias, "treatment": "TRANSLATE", "segments": []}
                for alias in aliases
            ],
            "before_you_read": [], "difficulties": [],
        }
        if "reader_chapter_summary" in properties:
            result["reader_chapter_summary"] = "The story continued."
        return result
    assert "blocks" in properties
    block_props = properties["blocks"]["items"]["properties"]
    block_results = [
        {"source_block_id": alias, "treatment": "TRANSLATE", "segments": [],
         "translated_text": "Действие продолжается.", "glossary_hints": []}
        for alias in aliases
    ]
    return {
        "blocks": [{k: v for k, v in block.items() if k in block_props} for block in block_results],
        "language_notes": [],
        **({"fragment_assistances": []} if "fragment_assistances" in properties else {}),
    }


@pytest.mark.asyncio
async def test_real_worker_resumes_with_stored_key_and_rejects_a_different_endpoint(
    tmp_path: Path, monkeypatch,
) -> None:
    import os
    import socket

    from linguary.adapters.config.settings import OPENAI_COMPATIBLE_PROVIDER
    from linguary.adapters.db.engine import create_database_engine
    from linguary.adapters.db.system_settings import SystemSettingsStore

    repo = Path(__file__).resolve().parents[4]
    work = tmp_path / "work"
    config = work / "linguary_bridge.toml"
    data = work / "linguary_data"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    fixture = repo / "tests" / "fixtures" / "epub" / "synthetic_story.epub"
    book = "auth-regression"
    cli = [sys.executable, "-m", "linguary.cli", "--config", str(config)]
    bridge_core.write_config(
        config, port=port, data_root=data, default_model="subagent-pro",
        narrative_model="subagent-flash", pedagogical_model="subagent-pro",
        processing_model="subagent-pro", correction_model="subagent-pro",
        timeout_seconds=5, max_attempts=1, auto_accept_glossary=False,
        sequential_analysis=True, concurrency=4, reader_level="a2", correction_mode="off",
    )
    await bridge_core.run_cmd([*cli, "import", str(fixture), "--book-id", book], "import", cwd=repo)
    await bridge_core.run_cmd([*cli, "worker", "--once"], "import-worker", cwd=repo)
    engine = create_database_engine(data / "linguary.db")
    store = SystemSettingsStore(engine)
    overrides = {
        "provider": OPENAI_COMPATIBLE_PROVIDER, "model": "subagent-pro", "base_url": f"http://127.0.0.1:{port}/v1/",
        "requests_per_minute": None, "concurrency": 4,
    }
    store.save(overrides, "fixture-stored-key", expected_revision=0)
    models: list[str] = []

    def agent(*, role, type_name, model):
        assert type_name == "linguary-llm"

        async def answer(prompt, *, schema):
            models.append(model)
            return _synthetic_book_reply(prompt, schema["properties"])
        return answer

    async def workflow(stage: str) -> dict[str, Any]:
        return await bridge_core.run_workflow_main(
            args={"work_dir": str(work), "book_id": book, "resume_from": stage,
                  "auto_accept_glossary": False},
            agent_fn=agent, log_fn=print, phase_fn=lambda _: None, workspaces=(repo,),
        )

    try:
        paused = await workflow("analyze")
        assert paused["status"] == "awaiting_glossary_review"
        assert {"flash", "pro"} <= set(models)
        assert store.load().api_key == "fixture-stored-key"
        assert 'api_key = "local-subagent-bridge-key"' in config.read_text()
        assert (await workflow("process"))["status"] == "completed"

        previous_calls = len(models)
        store.save({**overrides, "base_url": "http://127.0.0.1:1/v1"},
                   "fixture-stored-key", expected_revision=1)
        rc, _, err = await bridge_core.run_cmd(
            [*cli, "worker", "--once"], "wrong-endpoint", check=False, cwd=repo,
            env={**bridge_core.clean_subprocess_env(), "LINGUARY_BRIDGE_API_KEY": "fixture-run-key"},
        )
        assert rc == 1 and "Адрес LLM не совпадает с адресом локального моста" in err
        assert len(models) == previous_calls
    finally:
        engine.dispose()

    if bridge_core._resolve_epubcheck_command() is None:
        return
    java = tmp_path / "java"
    reached = tmp_path / "epubcheck-running"
    stopped = tmp_path / "unexpected-epubcheck-write"
    java.write_text(
        f"#!{sys.executable}\n"
        "import os, time\nfrom pathlib import Path\n"
        f"Path({str(reached)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(2)\n"
        f"Path({str(stopped)!r}).touch()\n"
    )
    java.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    export = asyncio.create_task(workflow("export"))
    try:
        async with asyncio.timeout(10):
            while not reached.is_file():
                if export.done():
                    await export
                    pytest.fail("CLI export did not start EPUBCheck")
                await asyncio.sleep(0.02)
        with pytest.raises(RuntimeError, match=r"\.linguary-bridge\.lock"):
            await _run_smoke(work)
    finally:
        export.cancel()
        with pytest.raises(asyncio.CancelledError):
            await export

    with pytest.raises(ProcessLookupError):
        os.kill(int(reached.read_text()), 0)
    assert not stopped.exists()
    assert (await _run_smoke(work))["status"] == "smoke_ok"
