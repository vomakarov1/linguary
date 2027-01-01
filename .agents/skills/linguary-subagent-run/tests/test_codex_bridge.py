from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

SKILL = Path(__file__).resolve().parents[1]
LAUNCHER = SKILL / "scripts" / "codex_bridge_workflow.py"


def _executable(path: Path, source: str) -> None:
    path.write_text(f"#!{sys.executable}\n" + dedent(source), encoding="utf-8")
    path.chmod(0o700)


@pytest.mark.parametrize("pro_model", ["shared", "other", None])
def test_codex_schema_rejection_is_scoped_and_other_failures_preserve_native(
    tmp_path: Path, pro_model: str | None,
) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    epub = tmp_path / "input.epub"
    epub.touch()
    work = tmp_path / "work"
    args_file = tmp_path / "args.json"
    args_file.write_text(json.dumps({
        "epub_path": str(epub), "work_dir": str(work), "port": port,
        "timeout_seconds": 1.5, "auto_accept_glossary": False, "hard_prompt_limit_bytes": 5000,
    }))
    _executable(tmp_path / "codex", r'''
        import json, os, sys, time
        from pathlib import Path

        args = sys.argv[1:]
        prompt = sys.stdin.read()
        native = "--output-schema" in args
        model = args[args.index("--model") + 1] if "--model" in args else None
        with (Path(os.environ["TEST_BRIDGE_ROOT"]) / "calls.jsonl").open("a") as out:
            print(json.dumps([model, native]), file=out)
        if "provider-timeout" in prompt:
            time.sleep(20)
        code = None
        result = '{"ok": true}'
        if ("generic-error" in prompt
            or ("generic-repair" in prompt and "Validation feedback" in prompt)
            or ("Fix ONLY" in prompt and "nope" in prompt)):
            code = "rate_limit_exceeded"
        elif native and ("reject-schema" in prompt or (
            "reject-repair" in prompt and "Validation feedback" in prompt
        )):
            code = "invalid_json_schema"
        elif "reject-repair" in prompt or "generic-repair" in prompt:
            result = '{"ok": "wrong"}'
        elif "flash-repair" in prompt and "Validation feedback" not in prompt:
            result = '{"broken": nope, "padding": "' + "ordinary narrative " * 12 + '"}'
        if "no-final-message" in prompt:
            sys.exit(0)
        if "empty-final-message" in prompt:
            result = " "
        if "local-schema-file" in prompt:
            print("invalid_json_schema: local schema.json could not be read", file=sys.stderr)
            sys.exit(1)
        if "stale-event" in prompt:
            print(json.dumps({"type": "error", "code": "invalid_json_schema"}))
            print(json.dumps({"type": "turn.completed"}))
            print(json.dumps({"type": []}))
            sys.exit(1)
        if code:
            provider = json.dumps({"error": {"code": code, "param": "text.format.schema"}})
            message = f"unexpected status 400 Bad Request: {provider}, url: http://example.test/v1/responses"
            if "--json" in args:
                print(json.dumps({"type": "error", "message": message}))
                print(json.dumps({"type": "turn.failed", "error": {"message": message}}))
            sys.exit(1)
        Path(args[args.index("--output-last-message") + 1]).write_text(result)
    ''')
    _executable(tmp_path / "uv", r'''
        import json, os, sys, tomllib, urllib.error, urllib.request
        from pathlib import Path

        if sys.argv[-2:] != ["worker", "--once"]:
            sys.exit(0)
        config = Path(sys.argv[sys.argv.index("--config") + 1])
        root = Path(os.environ["TEST_BRIDGE_ROOT"])
        responses = root / "responses.json"
        if responses.exists():
            sys.exit(0)
        base = tomllib.loads(config.read_text())["llm"]["base_url"]
        all_results = []
        for tier, name, prompt in [
            ("flash", "main", "generic-error"),
            ("flash", "main", "provider-timeout"),
            ("flash", "main", "reject-schema"),
            ("flash-lite", "main", "ordinary"),
            ("pro", "main", "ordinary"),
            ("inherit", "main", "ordinary"),
            ("pro", "repair", "reject-repair"),
            ("pro", "repair", "ordinary"),
            ("pro", "flash", "flash-repair"),
            ("pro", "diagnostics", "no-final-message"),
            ("pro", "diagnostics", "empty-final-message"),
            ("pro", "diagnostics", "local-schema-file"),
            ("pro", "diagnostics", "stale-event"),
            ("pro", "diagnostics", "ordinary"),
            ("pro", "default-model", "reject-schema"),
            ("inherit", "default-model", "ordinary"),
            ("pro", "repair-failure", "generic-repair"),
            ("pro", "repair-failure", "ordinary"),
            ("inherit", "over-limit", "oversize " * 1000),
        ]:
            body = {
                "model": "subagent-" + tier,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": name, "strict": True,
                    "schema": {"type": "object", "required": ["ok"],
                               "properties": {"ok": {"type": "boolean"}}},
                }},
            }
            key = os.environ.get("LINGUARY_BRIDGE_API_KEY", "test")
            request = urllib.request.Request(
                base + "/chat/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )
            try:
                reply = urllib.request.urlopen(request, timeout=5)
            except urllib.error.HTTPError as error:
                reply = error
            with reply:
                all_results.append([reply.code, json.load(reply)])
        responses.write_text(json.dumps(all_results))
    ''')
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), str(args_file),
         "--flash-model", "shared", *(("--pro-model", pro_model) if pro_model is not None else ())],
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
             "TEST_BRIDGE_ROOT": str(tmp_path)},
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    responses = json.loads((tmp_path / "responses.json").read_text())
    assert [code for code, _ in responses] == [
        500, 503, 200, 200, 200, 200, 200, 200, 200,
        500, 500, 500, 500, 200, 200, 200, 500, 200, 400,
    ]
    assert "exited with status 1" in responses[12][1]["error"]["message"]
    assert responses[1][1]["error"]["code"] == "subagent_timeout"
    assert responses[6][1]["choices"][0]["message"]["content"] == '{"ok": "wrong"}'
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assignment = pro_model or None
    assert calls == [
        ["shared", True], ["shared", True],
        ["shared", True], ["shared", False], ["shared", False],
        [assignment, assignment != "shared"], [None, True],
        [assignment, True], [assignment, True], [assignment, False],
        [assignment, True], ["shared", False], [assignment, True],
        *([[assignment, True]] * 6), [assignment, False], [None, assignment is not None],
        *([[assignment, True]] * 3),
    ]
    metrics = json.loads((work / "bridge_metrics.json").read_text())
    assert len(metrics) == len(responses)
    assert metrics[0]["status"].startswith("error: ")
    assert metrics[1]["timeout_reason"] == "mono_timeout"
    assert metrics[6]["status"] == "raw_passthrough"
    assert metrics[-1]["status"] == "context_length_exceeded"
    assert metrics[-1]["backend"] == "codex" and metrics[-1]["codex_model"] is None


@pytest.fixture
def launch_codex_book(tmp_path: Path):
    fixture = SKILL / "tests" / "bridge_book_fixture.py"
    _executable(tmp_path / "codex", fixture.read_text(encoding="utf-8"))
    args_file = tmp_path / "book-args.json"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    defaults = {
        "work_dir": str(tmp_path / "work"),
        "epub_path": str(SKILL.parents[2] / "tests/fixtures/epub/synthetic_story.epub"),
        "book_id": "models-regression",
        "port": port,
        "auto_accept_glossary": False,
        "correction_mode": "off",
        "concurrency": 1,
    }
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
           "BRIDGE_FIXTURE_CALLS": str(tmp_path / "calls.jsonl")}

    def launch(*options: str, **overrides):
        args_file.write_text(json.dumps({**defaults, **overrides}))
        return subprocess.run(
            [sys.executable, str(LAUNCHER), str(args_file), *options],
            env=env, capture_output=True, text=True, timeout=60, check=False,
        )

    return launch


def test_codex_book_keeps_model_assignments_across_review_and_export(
    tmp_path: Path, launch_codex_book,
) -> None:
    def completed(result):
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    work = tmp_path / "work"
    sidecar = work / "codex_models.json"
    metrics_path = work / "bridge_metrics.json"
    calls_path = tmp_path / "calls.jsonl"

    assert completed(launch_codex_book("--flash-model", "light", "--pro-model", "quality"))["status"] == (
        "awaiting_glossary_review"
    )
    initial = json.loads(sidecar.read_text())
    assert initial == {
        "version": 1, "book_id": "models-regression", "flash_model": "light", "pro_model": "quality",
    }
    analysis_calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert {call["model"] for call in analysis_calls} == {"light", "quality"}
    before = json.loads(metrics_path.read_text())
    assert {metric["codex_model"] for metric in before} == {"light", "quality"}
    assert all(metric["backend"] == "codex" for metric in before)

    exported = completed(launch_codex_book(resume_from="process"))
    assert exported["status"] == "completed"
    assert exported["epubcheck"]["fatals"] == exported["epubcheck"]["errors"] == 0
    assert Path(exported["exported_epub"]).is_file()
    after = json.loads(metrics_path.read_text())
    assert after == [json.loads(line) for line in metrics_path.with_suffix(".jsonl").read_text().splitlines()]
    assert after[:len(before)] == before
    assert {metric["codex_model"] for metric in after[len(before):]} == {"quality"}
    calls_after = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert calls_after[:len(analysis_calls)] == analysis_calls
    processing_calls = calls_after[len(analysis_calls):]
    assert {call["model"] for call in processing_calls} == {"quality"}
    assert len(processing_calls) >= 3
    assert [call["native"] for call in processing_calls] == [True, *([False] * (len(processing_calls) - 1))]

    invalid = launch_codex_book("--flash-model", "")
    assert invalid.returncode != 0 and "flash" in invalid.stderr
    assert json.loads(sidecar.read_text()) == initial

    if os.geteuid() != 0:
        previous_metrics = metrics_path.read_bytes()
        previous_models = sidecar.read_bytes()
        work.chmod(0o500)
        try:
            failed_write = launch_codex_book("--flash-model", "not-saved", resume_from="worker")
        finally:
            work.chmod(0o700)
        assert failed_write.returncode != 0 and "Cannot save Codex model assignments" in failed_write.stderr
        assert metrics_path.read_bytes() == previous_metrics
        assert sidecar.read_bytes() == previous_models
        assert len(calls_path.read_text().splitlines()) == len(calls_after)

    # A model-capable resume saves one explicit override even if the worker has no queued task.
    override = launch_codex_book("--flash-model", "lighter", resume_from="worker")
    assert completed(override)["status"] == "completed"
    assert "lighter" in override.stderr
    assert json.loads(sidecar.read_text()) == {**initial, "flash_model": "lighter"}

    previous_config = (work / "linguary_bridge.toml").read_bytes()
    for damage in ("invalid JSON", json.dumps({**initial, "version": 2}),
                   json.dumps({**initial, "book_id": "some-other-book"}),
                   json.dumps({**initial, "pro_model": "\ud800"})):
        sidecar.write_text(damage)
        error = launch_codex_book(resume_from="process")
        assert error.returncode != 0 and str(sidecar) in error.stderr
        assert sidecar.read_text() == damage
        assert (work / "linguary_bridge.toml").read_bytes() == previous_config
        assert len(calls_path.read_text().splitlines()) == len(calls_after)

    assert completed(launch_codex_book(resume_from="export"))["status"] == "completed"
    assert json.loads(sidecar.read_text())["pro_model"] == "\ud800"
    assert len(calls_path.read_text().splitlines()) == len(calls_after)
    assert completed(launch_codex_book(smoke_test=True, port=0))["status"] == "smoke_ok"
    assert json.loads(sidecar.read_text())["pro_model"] == "\ud800"
    assert json.loads(calls_path.read_text().splitlines()[-1])["model"] is None

    sidecar.unlink()
    mistyped = launch_codex_book(resume_from="process", book_id="misspelled-book")
    assert mistyped.returncode != 0 and "was not found" in mistyped.stderr
    assert not sidecar.exists()
    legacy = launch_codex_book("--pro-model", "quality", resume_from="worker")
    assert completed(legacy)["status"] == "completed"
    assert "unavailable" in legacy.stderr
    assert json.loads(sidecar.read_text()) == {**initial, "flash_model": None}

    assert completed(launch_codex_book("--pro-model", "fresh"))["status"] == "awaiting_glossary_review"
    assert json.loads(sidecar.read_text()) == {**initial, "flash_model": None, "pro_model": "fresh"}
    fresh_metrics = json.loads(metrics_path.read_text())
    assert {metric["codex_model"] for metric in fresh_metrics} == {None, "fresh"}


@pytest.mark.parametrize("as_parent", [False, True])
def test_codex_reserves_model_state_path_before_creating_it(
    tmp_path: Path, launch_codex_book, as_parent: bool,
) -> None:
    work = tmp_path / "work"
    sidecar = work / "codex_models.json"
    output = sidecar / "managed.epub" if as_parent else sidecar
    result = launch_codex_book(output_epub=str(output))
    assert result.returncode != 0 and "Conflicting export paths" in result.stderr
    assert not sidecar.exists()
    assert not (tmp_path / "calls.jsonl").exists()


@pytest.mark.parametrize("file_type", ["symlink", "fifo", "directory"])
def test_model_resume_rejects_nonregular_saved_state(
    tmp_path: Path, launch_codex_book, file_type: str,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    sidecar = work / "codex_models.json"
    if file_type == "symlink":
        sidecar.symlink_to(work / "missing.json")
    elif file_type == "fifo":
        os.mkfifo(sidecar)
    else:
        sidecar.mkdir()
    result = launch_codex_book(resume_from="process")
    assert result.returncode != 0 and str(sidecar) in result.stderr
    assert not (tmp_path / "calls.jsonl").exists()


@pytest.mark.parametrize("blocked_by", ["directory", "permissions"])
def test_failed_fresh_model_setup_preserves_previous_book(tmp_path: Path, launch_codex_book, blocked_by: str) -> None:
    work = tmp_path / "work"
    data = work / "linguary_data"
    data.mkdir(parents=True)
    sidecar = work / "codex_models.json"
    previous = {
        data / "linguary.db": b"previous book",
        work / "bridge_metrics.json": b'[{"call_id":1}]',
        work / "bridge_options.json": b'{"preset":"fast_parallel"}',
    }
    if blocked_by == "directory":
        sidecar.mkdir()
        previous[sidecar / "index.html"] = b"previous HTML export"
    elif os.geteuid() == 0:
        pytest.skip("Owner write permission must be enforced")
    for path, content in previous.items():
        path.write_bytes(content)
    if blocked_by == "permissions":
        work.chmod(0o500)
    try:
        result = launch_codex_book("--pro-model", "new")
    finally:
        work.chmod(0o700)
    assert result.returncode != 0
    assert {path: path.read_bytes() for path in previous} == previous
    assert not (tmp_path / "calls.jsonl").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="Owner write permission must be enforced")
def test_failed_fresh_cleanup_preserves_old_assignments_and_metrics(
    tmp_path: Path, launch_codex_book,
) -> None:
    work = tmp_path / "work"
    data = work / "linguary_data"
    data.mkdir(parents=True)
    previous = {
        work / "codex_models.json": b'{"version":1,"book_id":"models-regression","flash_model":null,"pro_model":"old"}',
        work / "bridge_metrics.json": b'[{"call_id":1}]',
        data / "linguary.db": b"previous book",
    }
    for path, content in previous.items():
        path.write_bytes(content)
    data.chmod(0o500)
    try:
        result = launch_codex_book("--pro-model", "new")
    finally:
        if data.exists():
            data.chmod(0o700)
    assert result.returncode != 0
    assert {path: path.read_bytes() for path in previous} == previous
    assert not (tmp_path / "calls.jsonl").exists()
