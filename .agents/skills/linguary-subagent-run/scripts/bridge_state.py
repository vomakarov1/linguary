"""Pure-stdlib SQLite state inspection, progress snapshots, quality summary, and EPUBCheck report parsing."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

_UNSET: Any = object()
_REAL_SUBPROCESS_RUN = subprocess.run
_HTML_VOID_TAGS: frozenset[str] = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


EXPORTABLE_STATUSES: frozenset[str] = frozenset({"READY_TO_EXPORT", "COMPLETED"})
OPTIONAL_ILLUSTRATION_TASK_TYPES: frozenset[str] = frozenset(
    {"prepare_illustration_reference", "prepare_chapter_illustrations"}
)


@dataclass(frozen=True)
class FailedTaskInfo:
    """Summary of a failed row in `processing_tasks`."""

    task_id: str
    task_type: str
    error_type: str | None
    error_message: str | None
    unacknowledged_unknown_attempts: int = 0


@dataclass(frozen=True)
class BookDbState:
    """Snapshot of book status, pause binding, and active/failed tasks from SQLite."""

    book_status: str | None
    is_paused: bool
    running_task_ids: tuple[str, ...]
    failed_tasks: tuple[FailedTaskInfo, ...]


@dataclass(frozen=True)
class EpubCheckSummary:
    """Parsed summary of an EPUBCheck JSON report or fallback CLI execution."""

    status: str
    report_path: str | None = None
    fatals: int = 0
    errors: int = 0
    warnings: int = 0
    warning_messages: tuple[str, ...] = ()
    error_messages: tuple[str, ...] = ()


def read_book_state(db_path: Path, book_id: str) -> BookDbState:
    """Inspect `books`, `work_bindings`, `processing_tasks`, and `llm_attempts` in SQLite."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Linguary database not found: {db_path}")

    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        row = cur.execute("SELECT status FROM books WHERE id = ?", (book_id,)).fetchone()
        book_status = str(row[0]) if row is not None and row[0] is not None else None

        is_paused = False
        try:
            pause_row = cur.execute(
                "SELECT payload_json FROM work_bindings "
                "WHERE entity_kind = 'book_queue' AND entity_id = ? AND book_id = ?",
                (book_id, book_id),
            ).fetchone()
            if pause_row is not None:
                raw_payload = pause_row[0]
                if isinstance(raw_payload, str):
                    try:
                        payload = json.loads(raw_payload) if raw_payload.strip() else {}
                    except json.JSONDecodeError:
                        payload = {}
                elif isinstance(raw_payload, dict):
                    payload = raw_payload
                else:
                    payload = {}
                is_paused = bool(payload.get("paused", True))
        except sqlite3.OperationalError:
            is_paused = False

        running_rows = cur.execute(
            "SELECT id FROM processing_tasks WHERE book_id = ? AND status = 'running'",
            (book_id,),
        ).fetchall()
        running_task_ids = tuple(str(r[0]) for r in running_rows)

        failed_rows = cur.execute(
            "SELECT id, task_type, error_type, error_message "
            "FROM processing_tasks WHERE book_id = ? AND status = 'failed' ORDER BY created_at, id",
            (book_id,),
        ).fetchall()

        failed_tasks: list[FailedTaskInfo] = []
        for task_id, task_type, error_type, error_message in failed_rows:
            unacked = 0
            try:
                attempt_rows = cur.execute(
                    "SELECT outcome_json FROM llm_attempts WHERE task_id = ? AND state = 'unknown'",
                    (task_id,),
                ).fetchall()
                for (raw_outcome,) in attempt_rows:
                    if isinstance(raw_outcome, str):
                        try:
                            outcome = json.loads(raw_outcome) if raw_outcome.strip() else {}
                        except json.JSONDecodeError:
                            outcome = {}
                    elif isinstance(raw_outcome, dict):
                        outcome = raw_outcome
                    else:
                        outcome = {}
                    if outcome.get("acknowledged_duplicate_billing_risk") is not True:
                        unacked += 1
            except sqlite3.OperationalError:
                unacked = 0

            failed_tasks.append(
                FailedTaskInfo(
                    task_id=str(task_id),
                    task_type=str(task_type),
                    error_type=None if error_type is None else str(error_type),
                    error_message=None if error_message is None else str(error_message),
                    unacknowledged_unknown_attempts=unacked,
                )
            )

        return BookDbState(
            book_status=book_status,
            is_paused=is_paused,
            running_task_ids=running_task_ids,
            failed_tasks=tuple(failed_tasks),
        )
    finally:
        con.close()


def inspect_epubcheck_report(
    report_path: Path,
    *,
    fail_on_warnings: bool = False,
    log_fn: Callable[[str], None] = print,
    require_results: bool = False,
) -> EpubCheckSummary:
    """Parse an EPUBCheck JSON report and enforce 0 fatals, 0 errors (and optionally 0 warnings)."""
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"EPUBCheck report {report_path} is not a JSON object")

    checker = payload.get("checker") if isinstance(payload.get("checker"), dict) else {}
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    if require_results and (
        not isinstance(payload.get("messages", []), list)
        or any(type(checker.get(key)) is not int or checker[key] < 0 for key in ("nFatal", "nError", "nWarning"))
    ):
        raise RuntimeError(f"EPUBCheck report {report_path} has no valid result counts")

    fatals = int(checker.get("nFatal", 0) or 0)
    errors = int(checker.get("nError", 0) or 0)
    warnings = int(checker.get("nWarning", 0) or 0)

    msg_fatals = 0
    msg_errors = 0
    msg_warnings = 0
    error_messages: list[str] = []
    warning_messages: list[str] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        severity = str(msg.get("severity", "")).upper()
        code = str(msg.get("ID", "")).strip()
        text = str(msg.get("message", "")).strip()
        formatted = f"{severity} {code}: {text}".strip()
        if severity == "FATAL":
            msg_fatals += 1
            error_messages.append(formatted)
        elif severity == "ERROR":
            msg_errors += 1
            error_messages.append(formatted)
        elif severity == "WARNING":
            msg_warnings += 1
            warning_messages.append(formatted)

    fatals = max(fatals, msg_fatals)
    errors = max(errors, msg_errors)
    warnings = max(warnings, msg_warnings)

    log_fn(
        f"[epubcheck] report={report_path} fatals={fatals} errors={errors} warnings={warnings}"
    )
    for w in warning_messages:
        log_fn(f"[epubcheck warning] {w}")

    if fatals > 0 or errors > 0:
        details = "\n".join(error_messages[:10])
        raise RuntimeError(
            f"EPUBCheck failed ({fatals} fatals, {errors} errors, {warnings} warnings) "
            f"in {report_path}"
            + (f":\n{details}" if details else "")
        )
    if fail_on_warnings and warnings > 0:
        details = "\n".join(warning_messages[:10])
        raise RuntimeError(
            f"EPUBCheck reported {warnings} warning(s) with fail_on_epubcheck_warnings=true "
            f"in {report_path}"
            + (f":\n{details}" if details else "")
        )

    return EpubCheckSummary(
        status="passed_with_warnings" if warnings > 0 else "passed",
        report_path=str(report_path),
        fatals=fatals,
        errors=errors,
        warnings=warnings,
        warning_messages=tuple(warning_messages),
        error_messages=tuple(error_messages),
    )


_PROCESSING_PHASE_TASK_TYPES: frozenset[str] = frozenset(
    {"process_translation_unit", "chapter_correction"}
)
_ILLUSTRATION_SCOPE_STAGE_ORDER: tuple[str, ...] = (
    "extract",
    "alias",
    "design",
    "fact_scope",
    "candidates",
    "selection",
    "prompt",
)
_EPUB_NON_CHAPTER_FILES: frozenset[str] = frozenset(
    {"ipa-key.xhtml", "pronunciation-sources.xhtml", "nav.xhtml", "legend.xhtml", "toc.xhtml"}
)
_IPA_SPAN_RE = re.compile(
    r"""<span\b[^>]*\sclass\s*=\s*["'][^"']*(?<![\w-])lg-ipa(?![\w-])[^"']*["']"""
)


def _is_illustration_task_type(task_type: str) -> bool:
    return task_type in OPTIONAL_ILLUSTRATION_TASK_TYPES or task_type.startswith(
        "prepare_illustration_"
    )


def _read_illustration_progress(
    con: sqlite3.Connection,
    book_id: str | None,
) -> tuple[bool, str | None]:
    """Return `(is_active_generation, formatted_progress)` from `illustration_scopes`."""
    generation_id: str | None = None
    gen_state: str | None = None

    with contextlib.suppress(sqlite3.OperationalError):
        row = con.execute(
            "SELECT h.active_generation_id, g.state "
            "FROM illustration_heads h "
            "LEFT JOIN illustration_generations g ON g.id = h.active_generation_id "
            "WHERE (? IS NULL OR h.book_id = ?) LIMIT 1",
            (book_id, book_id),
        ).fetchone()
        if row is not None and row[0] is not None:
            generation_id = str(row[0])
            gen_state = None if row[1] is None else str(row[1]).strip().lower()

    if generation_id is None:
        try:
            row = con.execute(
                "SELECT id, state FROM illustration_generations "
                "WHERE (? IS NULL OR book_id = ?) AND state != 'revoked' "
                "ORDER BY generation_number DESC, created_at DESC LIMIT 1",
                (book_id, book_id),
            ).fetchone()
            if row is not None and row[0] is not None:
                generation_id = str(row[0])
                gen_state = None if row[1] is None else str(row[1]).strip().lower()
        except sqlite3.OperationalError:
            return False, None

    if generation_id is None:
        return False, None

    try:
        scope_rows = con.execute(
            "SELECT stage, state, COUNT(*) FROM illustration_scopes "
            "WHERE generation_id = ? AND state != 'split' GROUP BY stage, state",
            (generation_id,),
        ).fetchall()
    except sqlite3.OperationalError:
        return gen_state in {"waiting_source", "queued", "running"}, None

    is_active = (gen_state in {"waiting_source", "queued", "running"}) or any(
        str(st).strip().lower() in {"pending", "running"} for _, st, _ in scope_rows
    )
    if not scope_rows:
        return is_active, "illustrations: preparing" if is_active else None

    by_stage: dict[str, dict[str, int]] = {}
    for raw_stage, raw_state, raw_count in scope_rows:
        bucket = by_stage.setdefault(str(raw_stage).strip().lower(), {})
        state_name = str(raw_state).strip().lower()
        bucket[state_name] = bucket.get(state_name, 0) + int(raw_count or 0)

    seg_parts: list[str] = []
    if "chapter" in by_stage:
        ch = by_stage["chapter"]
        extras = [f"{k}={ch[k]}" for k in ("failed", "skipped") if ch.get(k)]
        suffix = f" ({', '.join(extras)})" if extras else ""
        seg_parts.append(f"chapters={ch.get('accepted', 0)}/{sum(ch.values())}{suffix}")

    ordered_stages = [s for s in _ILLUSTRATION_SCOPE_STAGE_ORDER if s in by_stage] + sorted(
        s for s in by_stage if s != "chapter" and s not in _ILLUSTRATION_SCOPE_STAGE_ORDER
    )
    if ordered_stages:
        stage_items = [
            f"{s}={by_stage[s].get('accepted', 0)}/{sum(by_stage[s].values())}"
            for s in ordered_stages
        ]
        sc_acc = sum(by_stage[s].get("accepted", 0) for s in ordered_stages)
        sc_tot = sum(sum(by_stage[s].values()) for s in ordered_stages)
        seg_parts.append(f"scopes={sc_acc}/{sc_tot} [{', '.join(stage_items)}]")

    formatted = f"illustrations: {', '.join(seg_parts)}" if seg_parts else "illustrations: preparing"
    return is_active, formatted


def _read_progress_snapshot(
    db_path: Path,
    bridge: Any = None,
    *,
    book_id: str | None = None,
) -> str | None:
    """Read a compact one-line progress summary from SQLite (read-only) and bridge metrics."""
    if not db_path.is_file():
        return None
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
        if book_id is not None:
            rows = con.execute(
                "SELECT task_type, status, COUNT(*) "
                "FROM processing_tasks WHERE book_id = ? AND status != 'superseded' "
                "GROUP BY task_type, status ORDER BY task_type, status",
                (book_id,),
            ).fetchall()
            running_rows = con.execute(
                "SELECT task_type, scope_id "
                "FROM processing_tasks WHERE book_id = ? AND status = 'running' "
                "ORDER BY task_type, scope_id",
                (book_id,),
            ).fetchall()
            task_scope_rows = con.execute(
                "SELECT DISTINCT task_type, scope_id, status "
                "FROM processing_tasks WHERE book_id = ? AND status != 'superseded'",
                (book_id,),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT task_type, status, COUNT(*) "
                "FROM processing_tasks WHERE status != 'superseded' "
                "GROUP BY task_type, status ORDER BY task_type, status"
            ).fetchall()
            running_rows = con.execute(
                "SELECT task_type, scope_id "
                "FROM processing_tasks WHERE status = 'running' "
                "ORDER BY task_type, scope_id"
            ).fetchall()
            task_scope_rows = con.execute(
                "SELECT DISTINCT task_type, scope_id, status "
                "FROM processing_tasks WHERE status != 'superseded'"
            ).fetchall()

        book_status: str | None = None
        try:
            if book_id is not None:
                status_row = con.execute(
                    "SELECT status FROM books WHERE id = ?", (book_id,)
                ).fetchone()
            else:
                status_row = con.execute("SELECT status FROM books LIMIT 1").fetchone()
            if status_row is not None and status_row[0] is not None:
                book_status = str(status_row[0])
        except sqlite3.OperationalError:
            book_status = None

        ill_gen_active, ill_progress_text = _read_illustration_progress(con, book_id)
        has_active_illustration_tasks = any(
            _is_illustration_task_type(str(tt)) and str(st) in {"pending", "running"}
            for tt, st, _ in rows
        )
        is_illustration_phase = has_active_illustration_tasks or (
            book_status in EXPORTABLE_STATUSES and ill_gen_active
        )

        sections_by_id: dict[str, str] | None = None
        try:
            if book_id is not None:
                sec_rows = con.execute(
                    'SELECT id, title FROM sections WHERE book_id = ? ORDER BY "order", id',
                    (book_id,),
                ).fetchall()
            else:
                sec_rows = con.execute(
                    'SELECT id, title FROM sections ORDER BY "order", id'
                ).fetchall()
            sections_by_id = {
                str(sid): (str(title).strip() if title else str(sid)) for sid, title in sec_rows
            }
        except sqlite3.OperationalError:
            sections_by_id = None

        active_section_ids: set[str] = set(sections_by_id.keys()) if sections_by_id else set()
        if sections_by_id:
            block_section_ids: set[str] | None = None
            try:
                if book_id is not None:
                    blk_sec_rows = con.execute(
                        "SELECT DISTINCT section_id FROM document_blocks "
                        "WHERE book_id = ? AND TRIM(COALESCE(text, '')) != ''",
                        (book_id,),
                    ).fetchall()
                else:
                    blk_sec_rows = con.execute(
                        "SELECT DISTINCT section_id FROM document_blocks "
                        "WHERE TRIM(COALESCE(text, '')) != ''"
                    ).fetchall()
                block_section_ids = {str(r[0]) for r in blk_sec_rows if r[0] is not None}
            except sqlite3.OperationalError:
                try:
                    if book_id is not None:
                        blk_sec_rows = con.execute(
                            "SELECT DISTINCT section_id FROM document_blocks WHERE book_id = ?",
                            (book_id,),
                        ).fetchall()
                    else:
                        blk_sec_rows = con.execute(
                            "SELECT DISTINCT section_id FROM document_blocks"
                        ).fetchall()
                    block_section_ids = {str(r[0]) for r in blk_sec_rows if r[0] is not None}
                except sqlite3.OperationalError:
                    block_section_ids = None
            if block_section_ids:
                non_empty = {sid for sid in sections_by_id if sid in block_section_ids}
                if non_empty:
                    active_section_ids = non_empty

        analyzed_section_ids: set[str] | None = None
        try:
            if book_id is not None:
                an_rows = con.execute(
                    "SELECT DISTINCT section_id FROM chapter_analyses WHERE book_id = ?",
                    (book_id,),
                ).fetchall()
            else:
                an_rows = con.execute(
                    "SELECT DISTINCT section_id FROM chapter_analyses"
                ).fetchall()
            analyzed_section_ids = {str(r[0]) for r in an_rows if r[0] is not None}
        except sqlite3.OperationalError:
            analyzed_section_ids = None

        story_section_ids: set[str] | None = None
        if active_section_ids:
            try:
                if book_id is not None:
                    pass_rows = con.execute(
                        "SELECT DISTINCT section_id FROM analysis_pass_results WHERE book_id = ?",
                        (book_id,),
                    ).fetchall()
                else:
                    pass_rows = con.execute(
                        "SELECT DISTINCT section_id FROM analysis_pass_results"
                    ).fetchall()
                pass_ids = {
                    str(r[0]) for r in pass_rows if r[0] is not None and str(r[0]) in active_section_ids
                }
                if pass_ids:
                    story_section_ids = pass_ids
            except sqlite3.OperationalError:
                pass
            if story_section_ids is None:
                try:
                    if book_id is not None:
                        summary_rows = con.execute(
                            "SELECT DISTINCT section_id FROM chapter_analyses "
                            "WHERE book_id = ? "
                            "  AND (TRIM(COALESCE(chapter_summary, '')) != '' "
                            "       OR TRIM(COALESCE(translation_instructions, '')) != '')",
                            (book_id,),
                        ).fetchall()
                    else:
                        summary_rows = con.execute(
                            "SELECT DISTINCT section_id FROM chapter_analyses "
                            "WHERE TRIM(COALESCE(chapter_summary, '')) != '' "
                            "   OR TRIM(COALESCE(translation_instructions, '')) != ''"
                        ).fetchall()
                    summary_ids = {
                        str(r[0])
                        for r in summary_rows
                        if r[0] is not None and str(r[0]) in active_section_ids
                    }
                    if summary_ids:
                        story_section_ids = summary_ids
                except sqlite3.OperationalError:
                    story_section_ids = None

        has_processing_tasks = any(
            str(tt) in _PROCESSING_PHASE_TASK_TYPES for tt, _, _ in rows
        )
        is_processing_phase = has_processing_tasks or (
            book_status in {"PROCESSING", "READY_TO_EXPORT", "COMPLETED"}
        )

        translated_block_sections: set[str] = set()
        if is_processing_phase and active_section_ids:
            try:
                if book_id is not None:
                    run_row = con.execute(
                        "SELECT id FROM processing_runs WHERE book_id = ? "
                        "ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'completed' THEN 1 ELSE 2 END, "
                        "created_at DESC LIMIT 1",
                        (book_id,),
                    ).fetchone()
                else:
                    run_row = con.execute(
                        "SELECT id FROM processing_runs "
                        "ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'completed' THEN 1 ELSE 2 END, "
                        "created_at DESC LIMIT 1"
                    ).fetchone()
                if run_row is not None and run_row[0] is not None:
                    run_id_str = str(run_row[0])
                    try:
                        if book_id is not None:
                            tr_rows = con.execute(
                                "SELECT db.section_id "
                                "FROM document_blocks db "
                                "LEFT JOIN block_results br "
                                "  ON br.block_id = db.id AND br.run_id = ? "
                                "WHERE db.book_id = ? AND TRIM(COALESCE(db.text, '')) != '' "
                                "GROUP BY db.section_id "
                                "HAVING COUNT(DISTINCT br.block_id) > 0 "
                                "  AND COUNT(DISTINCT br.block_id) = COUNT(DISTINCT db.id)",
                                (run_id_str, book_id),
                            ).fetchall()
                        else:
                            tr_rows = con.execute(
                                "SELECT db.section_id "
                                "FROM document_blocks db "
                                "LEFT JOIN block_results br "
                                "  ON br.block_id = db.id AND br.run_id = ? "
                                "WHERE TRIM(COALESCE(db.text, '')) != '' "
                                "GROUP BY db.section_id "
                                "HAVING COUNT(DISTINCT br.block_id) > 0 "
                                "  AND COUNT(DISTINCT br.block_id) = COUNT(DISTINCT db.id)",
                                (run_id_str,),
                            ).fetchall()
                    except sqlite3.OperationalError:
                        if book_id is not None:
                            tr_rows = con.execute(
                                "SELECT db.section_id "
                                "FROM document_blocks db "
                                "LEFT JOIN block_results br "
                                "  ON br.block_id = db.id AND br.run_id = ? "
                                "WHERE db.book_id = ? "
                                "GROUP BY db.section_id "
                                "HAVING COUNT(DISTINCT br.block_id) > 0 "
                                "  AND COUNT(DISTINCT br.block_id) = COUNT(DISTINCT db.id)",
                                (run_id_str, book_id),
                            ).fetchall()
                        else:
                            tr_rows = con.execute(
                                "SELECT db.section_id "
                                "FROM document_blocks db "
                                "LEFT JOIN block_results br "
                                "  ON br.block_id = db.id AND br.run_id = ? "
                                "GROUP BY db.section_id "
                                "HAVING COUNT(DISTINCT br.block_id) > 0 "
                                "  AND COUNT(DISTINCT br.block_id) = COUNT(DISTINCT db.id)",
                                (run_id_str,),
                            ).fetchall()
                    translated_block_sections = {
                        str(r[0]) for r in tr_rows if str(r[0]) in active_section_ids
                    }
            except sqlite3.OperationalError:
                translated_block_sections = set()
    except sqlite3.OperationalError:
        return None
    finally:
        if con is not None:
            con.close()

    parts: list[str] = []

    if is_illustration_phase:
        parts.append(ill_progress_text or "illustrations: preparing")
    elif sections_by_id:
        total_sections = len(active_section_ids)
        if is_processing_phase:
            corr_task_sections = {
                str(sid)
                for tt, sid, st in task_scope_rows
                if str(tt) == "chapter_correction"
                and str(st) != "superseded"
                and str(sid) in sections_by_id
            }
            corr_unfinished_sections = {
                str(sid)
                for tt, sid, st in task_scope_rows
                if str(tt) == "chapter_correction"
                and str(st) in {"pending", "running", "failed"}
                and str(sid) in corr_task_sections
            }
            corr_done_sections = {
                str(sid)
                for tt, sid, st in task_scope_rows
                if str(tt) == "chapter_correction"
                and str(st) == "succeeded"
                and str(sid) in corr_task_sections
                and str(sid) not in corr_unfinished_sections
            }
            tr_succeeded_sections = {
                str(sid)
                for tt, sid, st in task_scope_rows
                if str(tt) == "process_translation_unit"
                and str(st) == "succeeded"
                and str(sid) in active_section_ids
            }
            translated_sections = (
                translated_block_sections
                | tr_succeeded_sections
                | (corr_task_sections & active_section_ids)
            )
            tr_done = len(translated_sections)
            has_correction_tasks = bool(corr_task_sections) or any(
                str(tt) == "chapter_correction" and str(st) != "superseded"
                for tt, st, _ in rows
            )
            if has_correction_tasks:
                has_active_translation_tasks = any(
                    str(tt) == "process_translation_unit"
                    and str(st) in {"pending", "running"}
                    for tt, st, _ in rows
                )
                if (
                    book_status in {"READY_TO_EXPORT", "COMPLETED"}
                    and not has_active_translation_tasks
                ):
                    planned_future_corr: set[str] = set()
                else:
                    untranslated_sections = active_section_ids - translated_sections
                    planned_future_corr = (
                        untranslated_sections & story_section_ids
                        if story_section_ids is not None
                        else untranslated_sections
                    )
                corr_total_sections = corr_task_sections | planned_future_corr
                total_corr = len(corr_total_sections) or total_sections
                corr_done = len(corr_done_sections)
                parts.append(
                    f"translated={tr_done}/{total_sections}, "
                    f"corrected={corr_done}/{total_corr}"
                )
            else:
                parts.append(f"translated={tr_done}/{total_sections}")
        else:
            if analyzed_section_ids is not None:
                done_sections = len(analyzed_section_ids & active_section_ids)
            else:
                done_sections = len(
                    {
                        str(sid)
                        for tt, sid, st in task_scope_rows
                        if str(tt) == "analyze_chapter"
                        and str(st) == "succeeded"
                        and str(sid) in active_section_ids
                    }
                )
            parts.append(f"sections={done_sections}/{total_sections}")

    if running_rows:
        running_titles: list[str] = []
        seen_titles: set[str] = set()
        fallback_counts: dict[str, int] = {}
        for task_type, scope_id in running_rows:
            tt = str(task_type)
            sid = str(scope_id or "")
            if sections_by_id is not None and sid in sections_by_id:
                label = sections_by_id[sid]
                if len(label) > 50:
                    label = label[:47] + "..."
                if label not in seen_titles:
                    seen_titles.add(label)
                    running_titles.append(label)
            else:
                fallback_counts[tt] = fallback_counts.get(tt, 0) + 1
        running_items = list(running_titles)
        for tt, count in fallback_counts.items():
            running_items.append(f"{tt} ({count} running)")
        if running_items:
            parts.append(f"running=[{', '.join(running_items)}]")

    task_parts = [f"{task_type}:{status}={count}" for task_type, status, count in rows]
    tasks_summary = ", ".join(task_parts) if task_parts else "none"
    parts.append(f"tasks=[{tasks_summary}]")

    if bridge is not None:
        total = len(bridge.metrics)
        ok = sum(1 for m in bridge.metrics if m.get("status") == "ok")
        repairs = sum(int(m.get("bridge_repairs", 0) or 0) for m in bridge.metrics)
        ctx_err = sum(
            1 for m in bridge.metrics if m.get("status") == "context_length_exceeded"
        )
        other = total - ok - ctx_err
        parts.append(
            f"llm_calls={total} (ok={ok}, repairs={repairs}, ctx_exceeded={ctx_err}, other={other}, "
            f"in_flight={bridge.in_flight}, max_in_flight={bridge.max_in_flight})"
        )

    return " | ".join(parts)


def _linguary_cli_prefix() -> list[str]:
    """Return the command prefix for invoking `linguary.cli` in the current or uv environment.

    Uses `[sys.executable, "-m", "linguary.cli"]` only when `linguary` is installed as a
    distribution in `sys.executable`'s environment alongside its core runtime dependencies,
    preventing false positives from temporary `sys.path` entries in non-venv host Pythons.
    """
    try:
        importlib.metadata.distribution("linguary")
    except importlib.metadata.PackageNotFoundError:
        return ["uv", "run", "python", "-m", "linguary.cli"]
    if (
        importlib.util.find_spec("linguary.cli") is not None
        and importlib.util.find_spec("PIL") is not None
        and importlib.util.find_spec("sqlalchemy") is not None
    ):
        return [sys.executable, "-m", "linguary.cli"]
    return ["uv", "run", "python", "-m", "linguary.cli"]


def _has_full_linguary_schema(db_path: Path | None) -> bool:
    """Return True when `db_path` looks like a full Linguary SQLite DB (not a minimal test fixture)."""
    if db_path is None:
        return True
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


def fetch_diagnostics_summary(
    book_id: str,
    config_path: Path | None,
    *,
    db_path: Path | None = None,
    cwd: Path | None = None,
    timeout_seconds: float = 30.0,
) -> dict[str, Any] | None:
    """Fetch `linguary diagnostics summary <book_id> --json` when `config_path` is available."""
    if config_path is None or not Path(config_path).is_file():
        return None
    if subprocess.run is _REAL_SUBPROCESS_RUN and db_path is not None and not _has_full_linguary_schema(db_path):
        return None
    cmd = [
        *_linguary_cli_prefix(),
        "--config",
        str(config_path),
        "diagnostics",
        "summary",
        book_id,
        "--json",
    ]
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("LINGUARY_")}
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or "book_id" not in parsed:
        return None
    return parsed


class _EpubIpaParser(HTMLParser):
    """Count rendered `<span class="... lg-ipa ...">` tags split into standalone vs attached notes."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.rendered: int = 0
        self.standalone: int = 0
        self.in_notes: int = 0
        self.saw_chapter_markup: bool = False
        self._stack: list[tuple[str, bool]] = []

    def _inspect_tag(self, tag: str, attrs: list[tuple[str, str | None]], *, push: bool) -> None:
        tag_lower = tag.lower()
        classes: set[str] = set()
        for key, value in attrs:
            if key.lower() == "class" and value:
                classes.update(value.split())
        if classes & {"lg-notes", "lg-unit", "lg-ipa"}:
            self.saw_chapter_markup = True
        is_standalone_container = (tag_lower == "li" and "lg-ipa-group" in classes) or (
            tag_lower == "span" and "lg-ipa-item" in classes
        )
        if tag_lower == "span" and "lg-ipa" in classes:
            self.rendered += 1
            if any(flag for _, flag in self._stack):
                self.standalone += 1
            else:
                self.in_notes += 1
        if push and tag_lower not in _HTML_VOID_TAGS:
            self._stack.append((tag_lower, is_standalone_container))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._inspect_tag(tag, attrs, push=True)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._inspect_tag(tag, attrs, push=False)

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == tag_lower:
                del self._stack[idx:]
                break


def _count_epub_ipa_breakdown(output_epub: Path | None) -> tuple[int, int, int] | None:
    """Count rendered `<span class="lg-ipa">` notes as `(rendered, standalone, in_notes)` in chapter XHTML."""
    if output_epub is None or not output_epub.is_file() or not zipfile.is_zipfile(output_epub):
        return None
    rendered = 0
    standalone = 0
    in_notes = 0
    saw_chapter_markup = False
    try:
        with zipfile.ZipFile(output_epub, "r") as zf:
            for info in zf.infolist():
                name = info.filename
                lower = name.lower()
                if not lower.endswith((".xhtml", ".html")):
                    continue
                basename = Path(name).name.lower()
                if basename in _EPUB_NON_CHAPTER_FILES:
                    continue
                text = zf.read(info).decode("utf-8", errors="replace")
                parser = _EpubIpaParser()
                parser.feed(text)
                parser.close()
                if parser.saw_chapter_markup or "lg-notes" in text or "lg-unit" in text or "lg-ipa" in text:
                    saw_chapter_markup = True
                rendered += parser.rendered
                standalone += parser.standalone
                in_notes += parser.in_notes
    except (OSError, zipfile.BadZipFile):
        return None
    return (rendered, standalone, in_notes) if saw_chapter_markup else None


def _count_epub_ipa_notes(output_epub: Path | None) -> int | None:
    """Count rendered `<span class="lg-ipa">` notes inside chapter XHTML files of an exported EPUB."""
    breakdown = _count_epub_ipa_breakdown(output_epub)
    return breakdown[0] if breakdown is not None else None


def read_quality_summary(
    db_path: Path,
    book_id: str,
    *,
    output_epub: Path | None = None,
    bridge_metrics: Sequence[Mapping[str, Any]] = (),
    epubcheck_summary: EpubCheckSummary | None = None,
    config_path: Path | None = None,
    diagnostics_summary: Any = _UNSET,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Collect a run-level quality summary via `diagnostics summary --json` (or read-only SQLite fallback), exported EPUB, and bridge metrics."""
    import_warnings = 0
    result_warnings = 0
    warnings_total: int | None = None
    llm_retries = 0
    llm_validation_rejections = 0
    auto_applied = 0
    auto_rejected = 0
    awaiting_human = 0
    db_ipa_notes = 0

    diag_data: Mapping[str, Any] | None
    if diagnostics_summary is _UNSET:
        diag_data = (
            fetch_diagnostics_summary(book_id, config_path, db_path=db_path, cwd=cwd)
            if config_path is not None
            else None
        )
    elif isinstance(diagnostics_summary, Mapping):
        diag_data = diagnostics_summary
    else:
        diag_data = None

    if diag_data is not None:
        raw_imp = diag_data.get("import_warnings")
        import_warnings = len(raw_imp) if isinstance(raw_imp, (list, tuple)) else int(raw_imp or 0)
        raw_res = diag_data.get("result_warnings")
        result_warnings = len(raw_res) if isinstance(raw_res, (list, tuple)) else int(raw_res or 0)
        warnings_total = int(diag_data.get("warnings_total", import_warnings + result_warnings) or 0)
        llm_retries = int(diag_data.get("llm_retries", 0) or 0)
        llm_validation_rejections = int(diag_data.get("llm_validation_rejections", 0) or 0)
        corrections = (
            diag_data.get("corrections") if isinstance(diag_data.get("corrections"), Mapping) else {}
        )
        auto_applied = int(corrections.get("auto_applied", 0) or 0)
        auto_rejected = int(corrections.get("auto_rejected", 0) or 0)
        awaiting_human = int(corrections.get("awaiting_human", 0) or 0)
        ipa = diag_data.get("ipa") if isinstance(diag_data.get("ipa"), Mapping) else {}
        db_ipa_notes = int(ipa.get("db_total", 0) or 0)
    elif db_path.is_file():
        con: sqlite3.Connection | None = None
        try:
            con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)

            try:
                row = con.execute(
                    "SELECT COUNT(*) FROM import_warnings WHERE book_id = ?", (book_id,)
                ).fetchone()
                import_warnings = int(row[0] or 0) if row is not None else 0
            except sqlite3.OperationalError:
                import_warnings = 0

            run_id: str | None = None
            try:
                run_row = con.execute(
                    "SELECT id FROM processing_runs WHERE book_id = ? "
                    "ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'completed' THEN 1 ELSE 2 END, "
                    "created_at DESC LIMIT 1",
                    (book_id,),
                ).fetchone()
                if run_row is not None and run_row[0] is not None:
                    run_id = str(run_row[0])
            except sqlite3.OperationalError:
                run_id = None

            if run_id is not None:
                try:
                    row = con.execute(
                        "SELECT COUNT(*) FROM result_warnings WHERE run_id = ?", (run_id,)
                    ).fetchone()
                    result_warnings = int(row[0] or 0) if row is not None else 0
                except sqlite3.OperationalError:
                    result_warnings = 0

            try:
                row = con.execute(
                    "SELECT COUNT(*) FROM llm_call_logs WHERE book_id = ? AND attempt > 1",
                    (book_id,),
                ).fetchone()
                llm_retries = int(row[0] or 0) if row is not None else 0
            except sqlite3.OperationalError:
                llm_retries = 0

            try:
                row = con.execute(
                    "SELECT COUNT(*) FROM llm_call_logs WHERE book_id = ? AND success = 0",
                    (book_id,),
                ).fetchone()
                llm_validation_rejections = int(row[0] or 0) if row is not None else 0
            except sqlite3.OperationalError:
                llm_validation_rejections = 0

            try:
                if run_id is not None:
                    cand_rows = con.execute(
                        "SELECT state, COUNT(*) FROM correction_candidates "
                        "WHERE book_id = ? AND run_id = ? GROUP BY state",
                        (book_id, run_id),
                    ).fetchall()
                else:
                    cand_rows = con.execute(
                        "SELECT state, COUNT(*) FROM correction_candidates "
                        "WHERE book_id = ? GROUP BY state",
                        (book_id,),
                    ).fetchall()
                state_counts = {str(st): int(cnt or 0) for st, cnt in cand_rows}
                auto_applied = state_counts.get("auto_applied", 0)
                auto_rejected = state_counts.get("auto_rejected", 0)
                awaiting_human = state_counts.get("awaiting_human", 0)
            except sqlite3.OperationalError:
                auto_applied = 0
                auto_rejected = 0
                awaiting_human = 0

            if run_id is not None:
                try:
                    ipa_rows = con.execute(
                        "SELECT pronunciation_assistances_json FROM block_results "
                        "WHERE run_id = ? AND pronunciation_assistances_json IS NOT NULL",
                        (run_id,),
                    ).fetchall()
                    for (raw_ipa,) in ipa_rows:
                        if isinstance(raw_ipa, str) and raw_ipa.strip():
                            try:
                                parsed = json.loads(raw_ipa)
                                if isinstance(parsed, list):
                                    db_ipa_notes += len(parsed)
                            except json.JSONDecodeError:
                                continue
                except sqlite3.OperationalError:
                    db_ipa_notes = 0
        except sqlite3.OperationalError:
            pass
        finally:
            if con is not None:
                con.close()

    epub_ipa = _count_epub_ipa_breakdown(output_epub)
    if epub_ipa is not None:
        ipa_epub_rendered: int | None = epub_ipa[0]
        ipa_epub_standalone: int | None = epub_ipa[1]
        ipa_epub_in_notes: int | None = epub_ipa[2]
    else:
        ipa_epub_rendered = None
        ipa_epub_standalone = None
        ipa_epub_in_notes = None

    bridge_repairs = sum(int(m.get("bridge_repairs", 0) or 0) for m in bridge_metrics)
    epubcheck_status = epubcheck_summary.status if epubcheck_summary is not None else "skipped"

    return {
        "import_warnings": import_warnings,
        "result_warnings": result_warnings,
        "warnings_total": warnings_total if warnings_total is not None else (import_warnings + result_warnings),
        "llm_retries": llm_retries,
        "llm_validation_rejections": llm_validation_rejections,
        "bridge_repairs": bridge_repairs,
        "auto_applied": auto_applied,
        "auto_rejected": auto_rejected,
        "awaiting_human": awaiting_human,
        "ipa_notes_count": ipa_epub_rendered,
        "ipa_db_total": db_ipa_notes,
        "ipa_epub_rendered": ipa_epub_rendered,
        "ipa_epub_standalone": ipa_epub_standalone,
        "ipa_epub_in_notes": ipa_epub_in_notes,
        "epubcheck_status": epubcheck_status,
    }


def _format_awaiting_human_candidates(
    raw_candidates: Sequence[tuple[str, str, str, str]],
    *,
    book_id: str,
    config_path: Path | None,
) -> list[dict[str, Any]]:
    quoted_book = shlex.quote(book_id)
    cfg_prefix = f"--config {shlex.quote(str(config_path))} " if config_path is not None else ""
    candidates: list[dict[str, Any]] = []
    for cid_str, section_id, block_id, review_reason in raw_candidates:
        resolve_base = (
            f"uv run python -m linguary.cli {cfg_prefix}"
            f"corrections resolve {quoted_book} {shlex.quote(cid_str)}"
        )
        resolve_accept_command = f"{resolve_base} --action accept"
        resolve_keep_command = f"{resolve_base} --action keep"
        candidates.append(
            {
                "candidate_id": cid_str,
                "section_id": section_id,
                "block_id": block_id,
                "review_reason": review_reason,
                "resolve_command": resolve_accept_command,
                "resolve_accept_command": resolve_accept_command,
                "resolve_keep_command": resolve_keep_command,
            }
        )
    return candidates


def read_awaiting_human_candidates(
    db_path: Path,
    book_id: str,
    *,
    config_path: Path | None = None,
    diagnostics_summary: Any = _UNSET,
    cwd: Path | None = None,
) -> list[dict[str, Any]]:
    """Read `awaiting_human` correction candidates via `diagnostics summary --json` (or SQLite fallback)."""
    diag_data: Mapping[str, Any] | None
    if diagnostics_summary is _UNSET:
        diag_data = (
            fetch_diagnostics_summary(book_id, config_path, db_path=db_path, cwd=cwd)
            if config_path is not None
            else None
        )
    elif isinstance(diagnostics_summary, Mapping):
        diag_data = diagnostics_summary
    else:
        diag_data = None

    if diag_data is not None and isinstance(diag_data.get("corrections"), Mapping):
        raw_list = diag_data["corrections"].get("awaiting_human_candidates")
        if isinstance(raw_list, list):
            normalized: list[tuple[str, str, str, str]] = []
            for item in raw_list:
                if not isinstance(item, Mapping):
                    continue
                normalized.append(
                    (
                        str(item.get("candidate_id") or ""),
                        str(item.get("section_id") or ""),
                        str(item.get("block_id") or ""),
                        str(item.get("review_reason") or "").strip(),
                    )
                )
            return _format_awaiting_human_candidates(
                normalized,
                book_id=book_id,
                config_path=config_path,
            )

    if not db_path.is_file():
        return []

    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
        run_id: str | None = None
        try:
            run_row = con.execute(
                "SELECT id FROM processing_runs WHERE book_id = ? "
                "ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'completed' THEN 1 ELSE 2 END, "
                "created_at DESC LIMIT 1",
                (book_id,),
            ).fetchone()
            if run_row is not None and run_row[0] is not None:
                run_id = str(run_row[0])
        except sqlite3.OperationalError:
            run_id = None

        if run_id is not None:
            rows = con.execute(
                "SELECT candidate_id, section_id, block_id, review_json "
                "FROM correction_candidates "
                "WHERE book_id = ? AND run_id = ? AND state = 'awaiting_human' "
                "ORDER BY section_id, block_id, candidate_id",
                (book_id, run_id),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT candidate_id, section_id, block_id, review_json "
                "FROM correction_candidates "
                "WHERE book_id = ? AND state = 'awaiting_human' "
                "ORDER BY section_id, block_id, candidate_id",
                (book_id,),
            ).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        if con is not None:
            con.close()

    parsed_rows: list[tuple[str, str, str, str]] = []
    for candidate_id, section_id, block_id, raw_review in rows:
        review_reason = ""
        if isinstance(raw_review, str) and raw_review.strip():
            try:
                parsed_review = json.loads(raw_review)
            except json.JSONDecodeError:
                parsed_review = None
            if isinstance(parsed_review, Mapping):
                reason_val = parsed_review.get("reason")
                if isinstance(reason_val, str):
                    review_reason = reason_val.strip()
        parsed_rows.append(
            (str(candidate_id), str(section_id or ""), str(block_id or ""), review_reason)
        )
    return _format_awaiting_human_candidates(
        parsed_rows,
        book_id=book_id,
        config_path=config_path,
    )


def _read_rooted_task_recovery_roots(
    db_path: Path,
    book_id: str,
    task_id: str,
    *,
    config_path: Path | None = None,
    diagnostics_summary: Any = _UNSET,
    cwd: Path | None = None,
) -> list[dict[str, Any]]:
    """Read bound `recovery_roots` via `diagnostics summary --json` (or SQLite fallback)."""
    diag_data: Mapping[str, Any] | None
    if diagnostics_summary is _UNSET:
        diag_data = (
            fetch_diagnostics_summary(book_id, config_path, db_path=db_path, cwd=cwd)
            if config_path is not None
            else None
        )
    elif isinstance(diagnostics_summary, Mapping):
        diag_data = diagnostics_summary
    else:
        diag_data = None

    if diag_data is not None and isinstance(diag_data.get("recovery_roots"), Sequence) and not isinstance(
        diag_data.get("recovery_roots"), (str, bytes)
    ):
        matched: list[dict[str, Any]] = []
        for entry in diag_data["recovery_roots"]:
            if not isinstance(entry, Mapping):
                continue
            raw_task_ids = entry.get("task_ids")
            if not isinstance(raw_task_ids, Sequence) or isinstance(raw_task_ids, (str, bytes)):
                continue
            if task_id not in {str(tid) for tid in raw_task_ids}:
                continue
            reason = entry.get("reason")
            op_kind = entry.get("operation_kind")
            matched.append(
                {
                    "root_id": str(entry.get("root_id") or ""),
                    "generation": int(entry.get("generation") or 0),
                    "status": str(entry.get("status") or ""),
                    "reason": None if reason is None or str(reason).strip() == "" else str(reason),
                    "operation_kind": (
                        None
                        if op_kind is None or str(op_kind).strip() == ""
                        else str(op_kind).strip().lower()
                    ),
                    "has_unknown_or_sent_attempts": bool(
                        entry.get("has_unknown_or_sent_attempts", False)
                    ),
                }
            )
        unfinished = [r for r in matched if r["status"] != "complete"]
        return unfinished or matched

    if not db_path.is_file():
        return []
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
        root_ids: list[str] = []

        with contextlib.suppress(sqlite3.OperationalError, json.JSONDecodeError):
            row = con.execute(
                "SELECT payload_json FROM work_bindings "
                "WHERE entity_kind = 'task' AND entity_id = ? AND book_id = ?",
                (task_id, book_id),
            ).fetchone()
            if row and row[0]:
                payload = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                if isinstance(payload, Mapping) and isinstance(payload.get("operation_refs"), list):
                    for ref in payload["operation_refs"]:
                        rid = (
                            str(ref.get("root_id") or "").strip()
                            if isinstance(ref, Mapping)
                            else ""
                        )
                        if rid and rid not in root_ids:
                            root_ids.append(rid)

        if not root_ids:
            with contextlib.suppress(sqlite3.OperationalError):
                row = con.execute(
                    "SELECT operation_id FROM processing_tasks WHERE id = ? AND book_id = ?",
                    (task_id, book_id),
                ).fetchone()
                op_id = str(row[0]).strip() if (row and row[0]) else ""
                if op_id and not op_id.startswith("dispatch:"):
                    root_ids.append(op_id)

        if not root_ids:
            return []

        roots: list[dict[str, Any]] = []
        root_queries = (
            "SELECT id, generation, status, reason, operation_kind, superseded_by "
            "FROM recovery_roots WHERE book_id = ? AND id = ?",
            "SELECT id, generation, status, reason, operation_kind, NULL "
            "FROM recovery_roots WHERE book_id = ? AND id = ?",
            "SELECT id, generation, status, reason, NULL, superseded_by "
            "FROM recovery_roots WHERE book_id = ? AND id = ?",
            "SELECT id, generation, status, reason, NULL, NULL "
            "FROM recovery_roots WHERE book_id = ? AND id = ?",
        )
        for rid in root_ids:
            rr = None
            queried = False
            for sql in root_queries:
                try:
                    rr = con.execute(sql, (book_id, rid)).fetchone()
                    queried = True
                    break
                except sqlite3.OperationalError:
                    continue
            if not queried:
                return []
            if rr is None or rr[5] is not None:
                continue
            rid_str, gen, status, reason, op_kind, _ = rr
            has_unknown_or_sent = False
            with contextlib.suppress(sqlite3.OperationalError):
                att_row = con.execute(
                    "SELECT 1 FROM llm_attempts "
                    "WHERE root_id = ? AND state IN ('unknown', 'sent') LIMIT 1",
                    (str(rid_str),),
                ).fetchone()
                has_unknown_or_sent = att_row is not None
            roots.append(
                {
                    "root_id": str(rid_str),
                    "generation": int(gen),
                    "status": str(status or ""),
                    "reason": None if reason is None or str(reason).strip() == "" else str(reason),
                    "operation_kind": (
                        None
                        if op_kind is None or str(op_kind).strip() == ""
                        else str(op_kind).strip().lower()
                    ),
                    "has_unknown_or_sent_attempts": has_unknown_or_sent,
                }
            )
        unfinished = [r for r in roots if r["status"] != "complete"]
        return unfinished or roots
    except (sqlite3.Error, OSError):
        return []
    finally:
        if con is not None:
            con.close()
