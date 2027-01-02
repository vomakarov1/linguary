# ruff: noqa: ASYNC240

from __future__ import annotations

import json
import re
from collections import Counter
import sqlite3
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from test_bridge_illustrations import PNG_1X1, _create_epub3_and_book_db, bridge_core


@pytest.fixture
def release(tmp_path: Path):
    work = tmp_path / "work"
    db = work / "linguary_data" / "linguary.db"
    output = work / "adapted.epub"
    source = tmp_path / "source.epub"
    _create_epub3_and_book_db(source, db, book_id="book", book_status="READY_TO_EXPORT")
    supplied = work / "drawing.png"
    supplied.write_bytes(PNG_1X1)
    state = {"generation": "gen-1", "fault": "", "report": "ok"}
    calls = []

    def book_status(status):
        with sqlite3.connect(db) as con:
            con.execute("UPDATE books SET status=?", (status,))

    async def command(argv, label, **kwargs):
        calls.append(label)
        if label == "illustration-files-decode":
            state["staging"] = argv[-1]
            return await bridge_core.run_cmd(argv, label, **kwargs)
        fault = state["fault"]
        if label == "worker-analyze":
            book_status("READY_TO_PROCESS")
        if label == "worker-process":
            book_status("READY_TO_EXPORT")
        if label.startswith("illustrations-"):
            active = state["generation"]
            viewed = argv[argv.index("--generation-id") + 1] if "--generation-id" in argv else active
            assert viewed == "gen-1"
            headers = [
                {"section_id": "sec-1", "title": "Chapter 1", "state": "ready", "moment_count": 5},
                {"section_id": "sec-2", "title": "Chapter 2", "state": "ready", "moment_count": 4},
            ]
            generation_state = "ready"
            if fault == "zero":
                headers[0]["moment_count"] = 0
                headers[1].update(state="skipped", moment_count=0)
            if fault == "chapter":
                headers[1].update(state="failed", moment_count=0)
                generation_state = "failed"
            if fault == "worker":
                generation_state = "queued"
            offset = int(argv[argv.index("--offset") + 1]) if "--offset" in argv else 0
            view = {
                "active_generation_id": active, "viewed_generation_id": viewed, "is_current": active == viewed,
                "settings_revision": 1, "state": generation_state, "registry_progress": {"state": "ready"},
                "settings": {
                    "enabled": True, "max_per_chapter": 5, "style": "ink_watercolor",
                    "model_reference": "subagent-pro", "model_prompts": "subagent-pro",
                    "model_extract": "subagent-flash", "model_alias": "subagent-flash", "model_design": "subagent-pro",
                    "model_candidates": "subagent-flash", "model_selection": "subagent-flash", "model_prompt": "subagent-pro",
                },
                "chapter_headers": headers,
                "pagination": {"offset": offset, "limit": 50, "total": 2, "next_offset": None},
            }
            if fault == "page" and "--generation-id" in argv:
                view["chapter_headers"] = headers[:1] if offset == 0 else []
                view["pagination"]["next_offset"] = 50 if offset == 0 else None
            if label.startswith("illustrations-show-"):
                assert "--generation-id" in argv or fault == "antigravity"
                section = label.removeprefix("illustrations-show-")
                numbers = range(1, 6) if section == "sec-1" else range(6, 10)
                view["selected_chapter"] = {
                    "section_id": section,
                    "moments": [] if fault == "show" else [
                        {"id": f"m{n}", "prompt_en": f"Scene number {n}.", "title_ru": f"Scene {n}",
                         "insert_after_block_id": "blk-1" if section == "sec-1" else "blk-3"}
                        for n in numbers
                    ],
                }
                if fault == "new_plan":
                    state["generation"] = "gen-2"
            return 0, json.dumps(view), ""
        if label == "worker-illustrations" and fault == "worker":
            state["generation"] = "gen-2"
        if label == "export":
            output.write_bytes(source.read_bytes())
            if fault == "manifest_removed":
                (work / "illustrations" / "illustrations_manifest.json").unlink()
        if label == "epubcheck-post-illustrations":
            assert "--failonwarnings" in argv
            assert argv[1] == str(output)
            report_path = Path(argv[argv.index("--json") + 1])
            assert not report_path.exists()
            report = state["report"]
            if fault == "new_after_check":
                state["generation"] = "gen-2"
            if report != "cli":
                report_path.write_text(
                    {"empty": "{}", "broken": "{"}.get(report)
                    or json.dumps({"checker": {"nFatal": 0, "nError": 0, "nWarning": int(report == "warning")}}),
                    encoding="utf-8",
                )
            return int(report == "exit"), "", ""
        return 0, "", ""

    async def agent(*, prompt, type_name, **_kwargs):
        assert state["fault"] == "antigravity" and type_name == "image-generator"
        return "Provider refused drawing." if "number 9." in prompt else str(supplied)

    async def run(**options):
        return await bridge_core.run_workflow_main(
            args={"work_dir": str(work), "book_id": "book", "output_epub": str(output), "port": 19650, **options},
            agent_fn=state.get("agent", agent), log_fn=state.get("log", lambda _message: None),
            phase_fn=lambda _phase: None, workspaces=[tmp_path],
            run_cmd_fn=command, supports_image_generation=state["fault"] == "antigravity",
            which_fn=lambda name: "/test/epubcheck" if name == "epubcheck" and state["report"] != "absent" else None,
        )

    return run, state, calls, work, source, book_status


def complete_files():
    return {
        "generation_id": "gen-1",
        "files": [
            {"section_id": "sec-1" if n <= 5 else "sec-2", "moment_id": f"m{n}", "path": "drawing.png"}
            for n in range(1, 10)
        ],
    }


async def test_external_file_reuses_eight_images_and_releases_html(release):
    run, state, calls, work, source, _book_status = release
    state["fault"] = "antigravity"
    partial = await run(
        resume_from="illustrations", illustration_source="antigravity", require_complete_illustrations=False,
        illustrations_per_chapter=5, illustration_style="ink_watercolor", allow_missing_illustrations=True,
        run_epubcheck=False,
    )
    assert partial["status"] == "completed"
    assert partial["illustrations_summary"]["images_embedded"] == 8
    manifest_path = Path(partial["illustrations_summary"]["manifest_path"])
    manifest = json.loads(manifest_path.read_text())
    old_image = Path(manifest["moments"][0]["image_path"])
    legacy = old_image.with_name("m1.png")
    old_image.rename(legacy)
    state["fault"] = ""
    initial = await run(
        resume_from="analyze", illustration_source="local_files", require_complete_illustrations=True,
        auto_accept_glossary=False, export_html=True, run_epubcheck=True, fail_on_epubcheck_warnings=True,
    )
    assert initial["status"] == "awaiting_glossary_review"
    waiting = await run(resume_from="process", preset="max_quality")
    assert waiting["status"] == "awaiting_illustration_files"
    plan = waiting["illustrations_summary"]
    missing, = plan["awaiting_files"]
    assert (plan["generation_id"], plan["style"]) == ("gen-1", "ink_watercolor")
    assert (missing["section_id"], missing["moment_id"], missing["chapter_title"]) == ("sec-2", "m9", "Chapter 2")
    assert "Scene number 9." in missing["prompt"]
    missing_export = await run(resume_from="export")
    assert missing_export["status"] == "illustrations_incomplete" and "sec-2/m9" in missing_export["reason"]
    valid = {"section_id": "sec-2", "moment_id": "m9", "path": "drawing.png"}
    invalid = {"section_id": "sec-1", "moment_id": "m1", "path": "invalid.png"}
    (work / "invalid.png").write_bytes(b"bad")
    cached_before = manifest_path.read_bytes()
    calls.clear()
    for generation, files, options, reason in [
        ("wrong", [valid], {}, "generation_id"),
        ("gen-1", [valid], {"illustration_selection_tier": "pro"}, "illustration_selection_tier"),
        ("gen-1", [valid, invalid], {}, "Chapter 1, sec-1/m1"),
        ("gen-1", [valid, valid], {}, "duplicate pair"),
    ]:
        rejected = await run(resume_from="illustrations", illustration_files={"generation_id": generation, "files": files}, **options)
        assert rejected["status"] == "illustrations_incomplete" and reason in rejected["reason"]
        assert manifest_path.read_bytes() == cached_before and legacy.read_bytes() == PNG_1X1
    released = await run(resume_from="illustrations", illustration_files={"generation_id": "gen-1", "files": [valid]})
    summary = released["illustrations_summary"]
    assert released["status"] == "completed" and released["epubcheck"]["status"] == "passed"
    assert summary["images_embedded"] == 9
    assert summary["image_generation_summary"]["cached_reused"] == 8
    assert not set(calls) & {"illustrations-settings", "illustrations-prepare", "worker-illustrations", "process"}
    with zipfile.ZipFile(released["exported_epub"]) as epub:
        assert sum(epub.read(f"OEBPS/Text/ch{n}.xhtml").count(b'<figure class="lg-illustration">') for n in (1, 2)) == 9
    assert Path(released["html_index_path"]).is_file()
    assert source.is_file()
    bare = await run(resume_from="export", require_complete_illustrations=False, generate_illustrations=False, run_epubcheck=False)
    assert bare["status"] == "completed" and "illustrations_summary" not in bare


@pytest.mark.parametrize(("fault", "reason"), [
    ("page", "Incomplete illustration status pages"), ("show", "did not return"),
    ("worker", "no longer current"), ("new_plan", "no longer current"),
    ("chapter", "sec-2"), ("new_after_check", "no longer current"),
])
async def test_unconfirmed_plan_never_publishes_paths(release, fault, reason):
    run, state, _calls, work, _source, _book_status = release
    state["fault"] = fault
    result = await run(
        resume_from="export" if fault == "chapter" else "illustrations",
        illustration_style="ink_watercolor", illustrations_per_chapter=5, illustration_source="local_files",
        illustration_files=complete_files() if fault == "new_after_check" else None,
        require_complete_illustrations=True, export_html=True, fail_on_epubcheck_warnings=True,
    )
    assert result["status"] == "illustrations_incomplete" and reason in result["reason"]
    assert "html_index_path" not in result and "exported_epub" not in result
    assert ("intermediate_epub" in result) == (fault == "new_after_check")
    if fault == "worker":
        assert not (work / "illustrations" / ".cache_meta.json").exists()


@pytest.mark.parametrize(("report", "expected"), [
    ("ok", "passed"), ("cli", "passed_cli"), ("absent", "unavailable"), ("exit", "exit code 1"),
    ("empty", "no valid result"), ("broken", "line 1"), ("warning", "warning(s)"),
    ("disabled", ""),
])
async def test_zero_moment_release_checks_fresh_epub(release, report, expected):
    run, state, calls, _work, _source, _book_status = release
    state.update(fault="zero", report=report)
    result = await run(
        resume_from="export", require_complete_illustrations=True, export_html=True,
        fail_on_epubcheck_warnings=True, run_epubcheck=report != "disabled",
    )
    if report in {"ok", "cli", "disabled"}:
        assert result["status"] == "completed" and Path(result["html_index_path"]).is_file()
        assert result.get("epubcheck", {}).get("status", "") == expected
    else:
        assert result["status"] == "illustrations_incomplete" and expected in result["reason"]
        assert "intermediate_epub" in result and "html_index_path" not in result
    assert ("epubcheck-post-illustrations" in calls) == (report not in {"absent", "disabled"})
    if report == "disabled":
        calls.clear()
        resumed = await run(resume_from="export", preset="max_quality")
        assert resumed["status"] == "completed" and "epubcheck" not in resumed
        assert "epubcheck-post-illustrations" not in calls


@pytest.mark.parametrize(("target", "fault", "reason"), [
    ("manifest", "foreign", "unexpected illustration pair sec-2/foreign"),
    ("manifest", "duplicate", "duplicate illustration pair sec-1/m2"),
    ("embedded", "foreign", "unexpected illustration pair sec-2/foreign"),
    ("embedded", "duplicate", "duplicate illustration pair sec-1/m2"),
    ("embedded", "failed", "Embedding problem"),
    ("removed", "manifest_removed", "did not embed"),
])
async def test_release_checks_actual_pairs_and_embedding_failures(release, monkeypatch, target, fault, reason):
    run, state, _calls, _work, _source, _book_status = release
    prepared = await run(
        resume_from="illustrations", require_complete_illustrations=True, illustration_source="local_files",
        illustration_files=complete_files(), run_epubcheck=False,
    )
    assert prepared["status"] == "completed"

    def damage(items):
        if fault == "foreign":
            items[-1]["moment_id"] = "foreign"
        else:
            items[0] = items[1].copy()

    if target == "manifest":
        path = Path(prepared["illustrations_summary"]["manifest_path"])
        manifest = json.loads(path.read_text())
        damage(manifest["moments"])
        path.write_text(json.dumps(manifest), encoding="utf-8")
    elif target == "removed":
        state["fault"] = fault
    else:
        renderer = bridge_core._bridge_illustrations._load_embed_illustrations_module()
        original_embed = renderer.embed_illustrations_into_epub

        def embed_with_bad_report(**kwargs):
            report = original_embed(**kwargs)
            if fault == "failed":
                report["failed_embeds"] = [{"section_id": "sec-2", "moment_id": "m9", "error": "Embedding problem"}]
            else:
                damage(report["embedded"])
            return report

        monkeypatch.setattr(renderer, "embed_illustrations_into_epub", embed_with_bad_report)
    blocked = await run(resume_from="export", export_html=True)
    assert blocked["status"] == "illustrations_incomplete" and reason in blocked["reason"]
    assert "exported_epub" not in blocked and "html_index_path" not in blocked
    assert ("intermediate_epub" in blocked) == (target != "manifest")


async def test_external_files_validate_pixel_data_and_snapshot_cached_sources(release):
    run, state, calls, work, _source, _book_status = release
    other = work / "other.png"
    with Image.new("RGB", (4, 4), "red") as image:
        image.save(other)
    files = complete_files()
    files["files"][1]["path"] = other.name
    prepared = await run(
        resume_from="illustrations", require_complete_illustrations=True, illustration_source="local_files",
        illustration_files=files, run_epubcheck=False,
    )
    assert prepared["status"] == "completed"
    manifest_path = Path(prepared["illustrations_summary"]["manifest_path"])
    manifest_before = manifest_path.read_bytes()
    first, second = [Path(moment["image_path"]) for moment in json.loads(manifest_before)["moments"][:2]]
    first_bytes, second_bytes = first.read_bytes(), second.read_bytes()

    truncated = work / "truncated.png"
    truncated.write_bytes(other.read_bytes()[:42])
    with Image.open(truncated) as image, pytest.raises(OSError, match="truncated"):
        image.load()
    calls.clear()
    rejected = await run(
        resume_from="illustrations", export_html=True,
        illustration_files={"generation_id": "gen-1", "files": [
            {"section_id": "sec-1", "moment_id": "m2", "path": "drawing.png"},
            {"section_id": "sec-1", "moment_id": "m1", "path": truncated.name},
        ]},
    )
    assert rejected["status"] == "illustrations_incomplete" and "Chapter 1, sec-1/m1" in rejected["reason"]
    assert "export" not in calls and "html_index_path" not in rejected
    assert not Path(state["staging"]).exists()
    assert manifest_path.read_bytes() == manifest_before
    assert (first.read_bytes(), second.read_bytes()) == (first_bytes, second_bytes)

    swapped = await run(
        resume_from="illustrations",
        illustration_files={"generation_id": "gen-1", "files": [
            {"section_id": "sec-1", "moment_id": "m1", "path": str(second)},
            {"section_id": "sec-1", "moment_id": "m2", "path": str(first)},
        ]},
    )
    assert swapped["status"] == "completed"
    assert not Path(state["staging"]).exists()
    assert (first.read_bytes(), second.read_bytes()) == (second_bytes, first_bytes)


@pytest.mark.parametrize(
    ("replace_existing", "quota_phrase", "reset"),
    [
        (False, "will be reset in", "4 hours, 36 minutes and 24 seconds"),
        (True, "will be reset in", "4h36m24s"),
        (True, "resets in", "4 hours, 36 mins and 24 secs"),
        (True, "resets in", "4 hr 36 min 24 sec"),
        (True, "reset is in", "4h36m24s"),
        (False, "will\nreset after", "4h36m24s"),
    ],
)
async def test_long_quota_skips_retry_waves_and_resumes_release(release, monkeypatch, replace_existing, quota_phrase, reset):
    run, state, commands, work, _, _ = release
    state["fault"] = "antigravity"
    attempts = Counter()
    hints_seen = []
    logs = []
    state["log"] = logs.append
    original = work / "drawing.png"
    replacement = work / "replacement.png"
    Image.new("RGB", (4, 4), "purple").save(replacement)
    quota = (
        "HTTP 429 RESOURCE_EXHAUSTED. Workspace quota resets after 1h15m. "
        + "details " * 40 + f"Project quota {quota_phrase} {reset}."
    )
    exhausted = not replace_existing

    async def agent(*, prompt, type_name, **_kwargs):
        assert type_name == "image-generator"
        match = re.search(r"Scene number (\d+)", prompt)
        assert match is not None
        scene = int(match[1])
        attempts[scene] += 1
        if scene == 9:
            hints_seen.append("Use purple." in prompt)
            if exhausted:
                if replace_existing:
                    return quota
                return {"path": str(work / "missing.png"), "message": quota}
            return str(replacement if "Use purple." in prompt or not replace_existing else original)
        if exhausted and not replace_existing and scene == 7 and attempts[scene] <= 2:
            return "HTTP 503 Service Unavailable"
        if exhausted and not replace_existing and scene == 8 and attempts[scene] == 1:
            return str(work / "missing.png")
        return {"path": str(original), "message": quota}

    state["agent"] = agent
    phase = bridge_core._run_illustrations_phase

    async def fast_phase(**kwargs):
        return await phase(**kwargs, retry_wave_delays=(0.0, 0.0))

    monkeypatch.setattr(bridge_core, "_run_illustrations_phase", fast_phase)
    options = dict(
        illustration_source="antigravity", illustrations_per_chapter=5,
        illustration_style="ink_watercolor", run_epubcheck=False, export_html=True,
    )
    regen = dict(regenerate_moments=["m9"], moment_prompt_hints={"m9": "Use purple."})
    manifest_path = work / "illustrations" / "illustrations_manifest.json"
    old_image = None
    if replace_existing:
        first = await run(resume_from="illustrations", **options)
        assert first["illustrations_summary"]["images_embedded"] == 9
        old_image = Path(json.loads(manifest_path.read_text())["moments"][-1]["image_path"])
        exhausted = True
        attempts.clear()
        hints_seen.clear()

    partial = await run(
        resume_from="illustrations", require_complete_illustrations=False,
        **options, **(regen if replace_existing else {}),
    )
    assert partial["status"] == "completed"
    assert partial["illustrations_summary"]["images_embedded"] == 8
    manifest = json.loads(manifest_path.read_text())
    failure, = manifest["failed_moments"]
    assert (failure["moment_id"], failure["error_kind"]) == ("m9", "quota_exhausted")
    assert reset in failure["error"]
    assert any("quota_exhausted" in line and reset in line for line in logs)
    assert attempts[9] == 1
    assert Path(partial["html_index_path"]).is_file()
    if replace_existing:
        assert attempts == {9: 1} and hints_seen == [True]
        assert old_image.read_bytes() == PNG_1X1
    else:
        assert attempts == {**dict.fromkeys(range(1, 7), 1), 7: 3, 8: 2, 9: 1}

    attempts.clear()
    commands.clear()
    strict = await run(resume_from="export", require_complete_illustrations=True, **options)
    assert strict["status"] == "illustrations_incomplete" and "export" not in commands
    if replace_existing:
        fallback = await run(resume_from="illustrations", require_complete_illustrations=True, **options)
        assert fallback["illustrations_summary"]["images_embedded"] == 9
        assert old_image.read_bytes() == PNG_1X1 and not attempts
    exhausted = False
    recovered = await run(
        resume_from="illustrations", require_complete_illustrations=True,
        **options, **(regen if replace_existing else {}),
    )
    assert recovered["status"] == "completed"
    manifest = json.loads(manifest_path.read_text())
    assert not manifest["failed_moments"]
    assert len(manifest["moments"]) == 9 and attempts == {9: 1}
    assert Path(manifest["moments"][-1]["image_path"]).read_bytes() == replacement.read_bytes()
    if replace_existing:
        assert hints_seen == [True, True]
    await run(resume_from="export", require_complete_illustrations=True, **options)
    assert attempts == {9: 1}
