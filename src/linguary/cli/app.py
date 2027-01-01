"""Command-line interface.

The CLI serves the local Web UI (`serve`) and provides diagnostics and local execution
of the same use cases that the Web UI itself uses: book import, task queue processing,
retry of failed tasks, running analysis and processing, and technical export in
`structure_only` mode.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import uvicorn

from linguary.composition import build_application, drain_tasks, run_worker
from linguary.composition.system_facade import (
    CONFIG_PATH_VARIABLE,
    SUPPORTED_READER_LEVELS,
    SettingsError,
    export_epub_to_html,
    load_settings,
    read_source_language_tag,
)
from linguary.composition.view_schemas import (
    EpubCheckConfigResponse,
    IllustrationRegistryResponse,
    IllustrationViewResponse,
    LLMConfigResponse,
)
from linguary.application.book_conditions import ConditionsError
from linguary.application.book_overview import book_overview
from linguary.application.errors import ApplicationError
from linguary.application.use_cases.approve_glossary import (
    GlossaryBatchOperation,
    GlossaryDecision,
    GlossaryDecisionCommand,
    GlossaryNoteCommand,
    StartProcessingCommand,
)
from linguary.application.use_cases.embed_illustrations import EmbedIllustrationsCommand
from linguary.application.use_cases.export_book import ExportBookCommand, ExportMode
from linguary.application.use_cases.pause_book import PauseBookCommand, ResumeBookCommand
from linguary.application.use_cases.register_book import RegisterBookCommand
from linguary.application.use_cases.resolve_correction_candidate import (
    CorrectionCandidateNotFound,
    ResolveCorrectionCommand,
)
from linguary.application.use_cases.restart_translation import RestartTranslationCommand
from linguary.application.use_cases.retry_task import RetryTaskCommand
from linguary.domain import (
    BookStatus,
    ConceptType,
    DomainError,
    TaskStatus,
    TaskType,
    detect_english_variant,
)
from linguary.domain.book_conditions import WorkStateError
from linguary.domain.illustrations import (
    ILLUSTRATION_STAGE_MODEL_FIELDS,
    ILLUSTRATION_STYLE_INK_WATERCOLOR,
    ILLUSTRATION_STYLE_MONOCHROME_INK,
    IllustrationError,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationSettings,
    IllustrationValidationError,
    normalize_model_name,
)


_ILLUSTRATION_TASK_TYPES: frozenset[TaskType] = frozenset({
    TaskType.PREPARE_ILLUSTRATION_REFERENCE,
    TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
})
_ILLUSTRATION_TASK_STATUS_ORDER: tuple[str, ...] = (
    TaskStatus.PENDING.value, TaskStatus.RUNNING.value, TaskStatus.FAILED.value,
    TaskStatus.SUCCEEDED.value, TaskStatus.SUPERSEDED.value,
)
_MAX_STATUS_WARNING_LINES = 5
_CLI_CORRECTION_REASON = "Решено через CLI"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except IllustrationError as error:
        if getattr(args, "json_output", False):
            print(
                json.dumps({"detail": {"reason_code": error.reason_code}}, ensure_ascii=False),
                file=sys.stderr,
            )
        else:
            print(f"{error.reason_code}: {error}", file=sys.stderr)
        return 1
    except (ApplicationError, DomainError, SettingsError, OSError) as error:
        if getattr(args, "json_output", False):
            print(
                json.dumps(
                    {"detail": {"reason_code": "error", "message": str(error)}},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
        else:
            print(str(error), file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    """Command-line argument parser."""
    common_parent = argparse.ArgumentParser(add_help=False)
    common_parent.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="path to TOML configuration file",
    )
    common_parent.add_argument(
        "--reader-level",
        choices=sorted(SUPPORTED_READER_LEVELS),
        default=argparse.SUPPRESS,
        help="reader level (a2, b1, b2, c1)",
    )

    parser = argparse.ArgumentParser(prog="linguary")
    parser.add_argument("--config", default=None, help="path to TOML configuration file")
    parser.add_argument(
        "--reader-level",
        choices=sorted(SUPPORTED_READER_LEVELS),
        default=None,
        help="reader level (a2, b1, b2, c1)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser(
        "serve", parents=[common_parent], help="run local Web UI"
    )
    serve.add_argument(
        "--reload",
        action="store_true",
        help="restart the server when source files change (development only)",
    )
    serve.set_defaults(handler=_serve)

    doctor = subparsers.add_parser(
        "doctor", parents=[common_parent], help="check local configuration"
    )
    doctor.set_defaults(handler=_doctor)

    status = subparsers.add_parser(
        "status", parents=[common_parent], help="show book status and task progress"
    )
    status.add_argument("book_id")
    status.add_argument("--json", dest="json_output", action="store_true")
    status.set_defaults(handler=_status)

    import_book = subparsers.add_parser(
        "import", parents=[common_parent], help="import EPUB and enqueue import task"
    )
    import_book.add_argument("epub", help="path to EPUB file")
    import_book.add_argument("--book-id", help="book identifier")
    import_book.add_argument("--source-language", default="en", help="source language")
    import_book.add_argument("--target-language", default="ru", help="target language")
    import_book.set_defaults(handler=_import)

    analyze = subparsers.add_parser(
        "analyze", parents=[common_parent], help="enqueue book analysis tasks"
    )
    analyze.add_argument("book_id")
    analyze.add_argument(
        "--english-help",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Read in original language with simple English notes only (disables Russian paragraph and poem translations; default: off).",
    )
    analyze.add_argument(
        "--pronunciation-help",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable or disable pronunciation hints",
    )
    analyze.add_argument(
        "--pronunciation-variant",
        choices=["uk", "us", "auto"],
        default=None,
        help=(
            "pronunciation variant when pronunciation help is enabled "
            "(uk, us, or auto: detect from EPUB dc:language, fallback to us)"
        ),
    )
    analyze.add_argument(
        "--seed-first-chapter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="analyze the first substantive chapter before enqueuing remaining chapters",
    )
    analyze.set_defaults(handler=_analyze)

    process = subparsers.add_parser(
        "process", parents=[common_parent], help="enqueue book processing tasks"
    )
    process.add_argument("book_id")
    process.add_argument(
        "--correction-mode",
        choices=("full", "flagged_only", "off"),
        default=None,
        help="override chapter correction mode for this processing run",
    )
    process.set_defaults(handler=_process)

    pause = subparsers.add_parser(
        "pause", parents=[common_parent], help="pause claiming queued tasks for a book"
    )
    pause.add_argument("book_id")
    pause.set_defaults(handler=_pause)

    resume = subparsers.add_parser(
        "resume", parents=[common_parent], help="resume claiming queued tasks for a book"
    )
    resume.add_argument("book_id")
    resume.set_defaults(handler=_resume)

    restart_translation = subparsers.add_parser(
        "restart-translation",
        parents=[common_parent],
        help="restart unfinished scopes of a translation recovery root",
    )
    restart_translation.add_argument("book_id")
    restart_translation.add_argument("root_id")
    restart_translation.add_argument(
        "--expected-generation",
        type=int,
        required=True,
        help="expected generation of the recovery root",
    )
    restart_translation.add_argument(
        "--acknowledge-unknown-outcome",
        action="store_true",
        help="confirm restart after an unknown provider outcome (possible duplicate charge)",
    )
    restart_translation.set_defaults(handler=_restart_translation)

    worker = subparsers.add_parser(
        "worker", parents=[common_parent], help="execute local task queue"
    )
    worker.add_argument("--once", action="store_true", help="drain queue and exit")
    worker.set_defaults(handler=_worker)

    retry = subparsers.add_parser(
        "retry", parents=[common_parent], help="retry failed task"
    )
    retry.add_argument("task_id")
    retry.add_argument(
        "--acknowledge-unknown-outcome",
        action="store_true",
        help="confirm another chapter-correction send after an unknown provider outcome",
    )
    retry.add_argument(
        "--clear-cache",
        action="store_true",
        help="clear cached intermediate fragment passes before retrying an analysis task",
    )
    retry.set_defaults(handler=_retry)

    export = subparsers.add_parser(
        "export", parents=[common_parent], help="assemble book EPUB"
    )
    export.add_argument("book_id")
    export.add_argument("--output", required=True, help="output EPUB file path")
    export.add_argument(
        "--mode",
        choices=[mode.value for mode in ExportMode],
        default=ExportMode.FULL.value,
        help="EPUB assembly mode: full (default) or structure_only",
    )
    export.add_argument(
        "--strict-corrections",
        action="store_true",
        help="fail with exit code 1 if awaiting_human correction candidates exist",
    )
    export.add_argument(
        "--html-dir",
        default=None,
        help="optional output directory to also export the assembled EPUB as static HTML",
    )
    export.set_defaults(handler=_export)

    export_html = subparsers.add_parser(
        "export-html",
        parents=[common_parent],
        help="export an EPUB 3 archive to a self-contained static HTML bundle",
    )
    export_html.add_argument("epub_path", help="path to input EPUB 3 file")
    export_html.add_argument(
        "--output-dir",
        "-o",
        required=True,
        help="output directory for static HTML bundle",
    )
    export_html.add_argument("--json", dest="json_output", action="store_true")
    export_html.set_defaults(handler=_export_html)

    glossary = subparsers.add_parser(
        "glossary", parents=[common_parent], help="inspect and approve book glossary items"
    )
    glossary_actions = glossary.add_subparsers(dest="glossary_action", required=True)
    glossary_list = glossary_actions.add_parser(
        "list", parents=[common_parent], help="list glossary review items"
    )
    glossary_list.add_argument("book_id")
    glossary_list.add_argument(
        "--pending-only",
        action="store_true",
        help="show only unresolved items requiring review",
    )
    glossary_list.add_argument(
        "--flagged",
        action="store_true",
        help="show only items flagged for review by the model",
    )
    glossary_list.add_argument(
        "--full",
        action="store_true",
        help="show full glossary notes without truncation",
    )
    glossary_list.add_argument("--json", dest="json_output", action="store_true")
    glossary_list.set_defaults(handler=_glossary_list)

    glossary_accept_all = glossary_actions.add_parser(
        "accept-all",
        parents=[common_parent],
        help="accept all unresolved glossary items requiring review",
    )
    glossary_accept_all.add_argument("book_id")
    glossary_accept_all.add_argument("--json", dest="json_output", action="store_true")
    glossary_accept_all.set_defaults(handler=_glossary_accept_all)

    glossary_decide = glossary_actions.add_parser(
        "decide",
        parents=[common_parent],
        help="record a decision (accept, correct, lock, skip) for a glossary item",
    )
    glossary_decide.add_argument("book_id")
    glossary_decide.add_argument("concept_id", nargs="?", default=None)
    glossary_decide.add_argument(
        "--source",
        dest="source_text",
        default=None,
        help="glossary item source text (alternative to concept_id)",
    )
    glossary_decide.add_argument(
        "--action",
        choices=[action.value for action in GlossaryDecision],
        required=True,
        help="decision action: accept, correct, lock, or skip",
    )
    glossary_decide.add_argument(
        "--translation",
        default=None,
        help="corrected translation (required with --action correct)",
    )
    glossary_decide.add_argument(
        "--type",
        dest="concept_type",
        choices=[ct.value for ct in ConceptType],
        default=None,
        help="corrected concept type (optional with --action correct)",
    )
    glossary_decide.add_argument(
        "--note",
        default=None,
        help="translation guideline note (pass empty string to clear)",
    )
    glossary_decide.add_argument(
        "--ipa",
        dest="pronunciation_ipa",
        default=None,
        help="approved IPA transcription (pass empty string to clear)",
    )
    glossary_decide.add_argument("--json", dest="json_output", action="store_true")
    glossary_decide.set_defaults(handler=_glossary_decide)

    glossary_note = glossary_actions.add_parser(
        "note",
        parents=[common_parent],
        help="set or clear the translation note for a glossary item",
    )
    glossary_note.add_argument("book_id")
    glossary_note.add_argument("concept_id")
    glossary_note.add_argument(
        "--note",
        required=True,
        help="translation guideline note (pass empty string to clear)",
    )
    glossary_note.add_argument("--json", dest="json_output", action="store_true")
    glossary_note.set_defaults(handler=_glossary_note)

    glossary_apply = glossary_actions.add_parser(
        "apply", parents=[common_parent],
        help="apply a batch of glossary decisions and notes from a JSON file or stdin",
    )
    glossary_apply.add_argument("book_id")
    glossary_apply.add_argument(
        "--file", dest="file_path", required=True,
        help="path to JSON file with batch operations, or '-' to read from stdin",
    )
    glossary_apply.add_argument("--json", dest="json_output", action="store_true")
    glossary_apply.set_defaults(handler=_glossary_apply)

    corrections = subparsers.add_parser(
        "corrections", parents=[common_parent], help="inspect and resolve chapter correction candidates"
    )
    corrections_actions = corrections.add_subparsers(dest="corrections_action", required=True)
    corrections_list = corrections_actions.add_parser(
        "list", parents=[common_parent], help="list correction candidates for active run"
    )
    corrections_list.add_argument("book_id")
    corrections_list.add_argument(
        "--awaiting-only",
        action="store_true",
        help="show only candidates in awaiting_human state",
    )
    corrections_list.add_argument(
        "--full",
        action="store_true",
        help="show full original, current, and proposed texts without truncation",
    )
    corrections_list.add_argument("--json", dest="json_output", action="store_true")
    corrections_list.set_defaults(handler=_corrections_list)

    corrections_resolve = corrections_actions.add_parser(
        "resolve",
        parents=[common_parent],
        help="accept or keep a correction candidate awaiting human review",
    )
    corrections_resolve.add_argument("book_id")
    corrections_resolve.add_argument("candidate_id")
    corrections_resolve.add_argument(
        "--action",
        choices=["accept", "keep"],
        required=True,
        help="human decision: accept proposal or keep current translation",
    )
    corrections_resolve.add_argument("--reason", default=None, help="decision rationale")
    corrections_resolve.add_argument("--proposal-sha256", default=None)
    corrections_resolve.add_argument("--input-sha256", default=None)
    corrections_resolve.add_argument("--json", dest="json_output", action="store_true")
    corrections_resolve.set_defaults(handler=_corrections_resolve)

    corrections_apply = corrections_actions.add_parser(
        "apply", parents=[common_parent], help="apply a JSON batch of correction decisions"
    )
    corrections_apply.add_argument("book_id")
    corrections_apply.add_argument("--file", required=True, help="JSON file or - for standard input")
    corrections_apply.add_argument("--json", dest="json_output", action="store_true")
    corrections_apply.set_defaults(handler=_corrections_apply)
    diagnostics = subparsers.add_parser(
        "diagnostics",
        parents=[common_parent],
        help="local diagnostic metadata and bodies",
    )
    actions = diagnostics.add_subparsers(dest="diagnostics_action", required=True)
    for action in ("list", "show", "purge", "summary"):
        command = actions.add_parser(action, parents=[common_parent])
        command.add_argument("book_id")
        if action == "show":
            command.add_argument("call_id")
            command.add_argument(
                "--pretty",
                action="store_true",
                help="pretty-print JSON output with indentation",
            )
            command.add_argument(
                "--decode-body",
                action="store_true",
                help="parse JSON string body into body_parsed without dropping body",
            )
        if action == "purge":
            command.add_argument("--call-id")
            command.add_argument(
                "--vacuum",
                action="store_true",
                help="checkpoint WAL and run SQLite VACUUM after purging diagnostic bodies",
            )
        if action == "summary":
            command.add_argument("--json", dest="json_output", action="store_true")
            command.add_argument(
                "--pretty",
                action="store_true",
                help="pretty-print JSON output with indentation (implies --json)",
            )
        command.set_defaults(handler=_diagnostics)

    illustrations = subparsers.add_parser(
        "illustrations",
        parents=[common_parent],
        help="optional book illustration prompt preparation",
    )
    ill_actions = illustrations.add_subparsers(dest="illustrations_action", required=True)

    ill_settings = ill_actions.add_parser(
        "settings",
        parents=[common_parent],
        help="update book illustration settings without starting preparation",
    )
    ill_settings.add_argument("book_id")
    ill_settings.add_argument("--expected-revision", type=int, required=True)
    enable_group = ill_settings.add_mutually_exclusive_group()
    enable_group.add_argument("--enable", dest="enabled", action="store_true", default=None)
    enable_group.add_argument("--disable", dest="enabled", action="store_false")
    ill_settings.add_argument("--max-per-chapter", type=int, default=None)
    ill_settings.add_argument(
        "--style",
        choices=(ILLUSTRATION_STYLE_MONOCHROME_INK, ILLUSTRATION_STYLE_INK_WATERCOLOR),
        default=None,
        help="illustration visual style profile",
    )
    ill_settings.add_argument("--model-reference", default=None)
    ill_settings.add_argument("--model-prompts", default=None)
    for field_name in ILLUSTRATION_STAGE_MODEL_FIELDS:
        ill_settings.add_argument(f"--{field_name.replace('_', '-')}", default=None)
    ill_settings.add_argument("--json", dest="json_output", action="store_true")
    ill_settings.set_defaults(handler=_illustrations_settings)

    ill_prepare = ill_actions.add_parser(
        "prepare",
        parents=[common_parent],
        help="start or expand illustration preparation for a book or chapter",
    )
    ill_prepare.add_argument("book_id")
    ill_prepare.add_argument("--expected-revision", type=int, default=None)
    ill_prepare.add_argument("--expected-generation", dest="expected_generation_id", default=None)
    ill_prepare.add_argument("--section-id", default=None)
    ill_prepare.add_argument("--force-new-generation", action="store_true")
    ill_prepare.add_argument("--json", dest="json_output", action="store_true")
    ill_prepare.set_defaults(handler=_illustrations_prepare)

    ill_retry = ill_actions.add_parser(
        "retry",
        parents=[common_parent],
        help="retry failed retryable scopes of the active illustration generation",
    )
    ill_retry.add_argument("book_id")
    ill_retry.add_argument("--expected-generation", dest="expected_generation_id", required=True)
    ill_retry.add_argument("--expected-revision", type=int, default=None)
    ill_retry.add_argument("--section-id", default=None)
    ill_retry.add_argument("--json", dest="json_output", action="store_true")
    ill_retry.set_defaults(handler=_illustrations_retry)

    ill_status = ill_actions.add_parser(
        "status",
        parents=[common_parent],
        help="show book illustration preparation status",
    )
    ill_status.add_argument("book_id")
    ill_status.add_argument("--generation-id", default=None)
    ill_status.add_argument("--offset", type=int, default=0)
    ill_status.add_argument("--limit", type=int, default=50)
    ill_status.add_argument("--json", dest="json_output", action="store_true")
    ill_status.set_defaults(handler=_illustrations_status)

    ill_show = ill_actions.add_parser(
        "show",
        parents=[common_parent],
        help="show illustration prompts for a single chapter",
    )
    ill_show.add_argument("book_id")
    ill_show.add_argument("section_id")
    ill_show.add_argument("--generation-id", default=None)
    ill_show.add_argument("--json", dest="json_output", action="store_true")
    ill_show.set_defaults(handler=_illustrations_show)

    ill_registry = ill_actions.add_parser(
        "registry",
        parents=[common_parent],
        help="show read-only book illustration registry entries",
    )
    ill_registry.add_argument("book_id")
    ill_registry.add_argument("--generation-id", default=None)
    ill_registry.add_argument("--entity-id", default=None)
    ill_registry.add_argument(
        "--kind",
        choices=[member.value for member in IllustrationRegistryKind],
        default=None,
    )
    ill_registry.add_argument("--offset", type=int, default=0)
    ill_registry.add_argument("--limit", type=int, default=50)
    ill_registry.add_argument("--json", dest="json_output", action="store_true")
    ill_registry.set_defaults(handler=_illustrations_registry)

    ill_embed = ill_actions.add_parser(
        "embed",
        parents=[common_parent],
        help="embed generated illustrations from a manifest into an exported EPUB",
    )
    ill_embed.add_argument("book_id")
    ill_embed.add_argument("--epub", required=True, help="input EPUB 3 file path")
    ill_embed.add_argument(
        "--manifest",
        required=True,
        help="path to illustrations_manifest.json",
    )
    ill_embed.add_argument(
        "--output",
        default=None,
        help="optional output EPUB path (defaults to atomic in-place update of --epub)",
    )
    ill_embed.add_argument(
        "--allowed-root",
        default=None,
        help="optional root directory restricting allowed image_path files (defaults to manifest parent)",
    )
    ill_embed.add_argument(
        "--style",
        choices=(ILLUSTRATION_STYLE_MONOCHROME_INK, ILLUSTRATION_STYLE_INK_WATERCOLOR),
        default=None,
        help="optional illustration style override",
    )
    ill_embed.add_argument(
        "--max-dimension",
        type=int,
        default=None,
        help="maximum image width/height in pixels before downscaling",
    )
    ill_embed.add_argument(
        "--jpeg-quality",
        type=int,
        default=None,
        help="JPEG quality 1..100 for optimized illustrations",
    )
    ill_embed.add_argument(
        "--no-optimize",
        action="store_true",
        help="embed original image bytes without resizing or JPEG re-encoding",
    )
    ill_embed.add_argument("--json", dest="json_output", action="store_true")
    ill_embed.set_defaults(handler=_illustrations_embed)

    maintenance = subparsers.add_parser(
        "maintenance",
        parents=[common_parent],
        help="offline database maintenance and storage compaction",
    )
    maint_actions = maintenance.add_subparsers(
        dest="maintenance_action", required=True
    )
    maint_compact = maint_actions.add_parser(
        "compact",
        parents=[common_parent],
        help="compact completed book storage and reclaim SQLite disk space via VACUUM",
    )
    maint_compact.add_argument(
        "book_id",
        nargs="?",
        default=None,
        help="optional completed book ID to compact (defaults to all eligible completed books)",
    )
    maint_compact.add_argument("--json", dest="json_output", action="store_true")
    maint_compact.set_defaults(handler=_maintenance_compact)
    return parser


def _serve(args: argparse.Namespace) -> int:
    """Run local Web UI at the address specified in settings (PRD § 4.1, § 21.6).

    The address is retrieved from the `[server]` section rather than CLI flags:
    the application displays the same address on the configuration screen and uses
    it to enforce allowed hostnames in the `Host` header, so they must not diverge.

    The application is assembled by the factory inside the server process and cannot
    see CLI flags: an explicitly specified config file is passed to it via an
    environment variable — just as it is provided to any other run.
    """
    settings = load_settings(config_path=args.config)
    if args.config:
        os.environ[CONFIG_PATH_VARIABLE] = args.config
    if getattr(args, "reader_level", None):
        os.environ["LINGUARY_READING_READER_LEVEL"] = args.reader_level
    uvicorn.run(
        "linguary.web.app:create_app",
        factory=True,
        reload=args.reload,
        reload_dirs=(
            [str(Path(__file__).resolve().parents[1])] if args.reload else None
        ),
        proxy_headers=False,
        host=settings.server.host,
        port=settings.server.port,
    )
    return 0


def _doctor(args: argparse.Namespace) -> int:
    """Print local environment status without secrets."""
    application = _application(args)
    try:
        llm = LLMConfigResponse.of_settings(application.settings)
        epubcheck = EpubCheckConfigResponse.of_availability(
            application.epubcheck.availability()
        )
        print(f"LLM: {'ready' if llm.is_ready else 'not configured'}")
        print(f"LLM provider: {llm.provider}")
        print(f"LLM model: {llm.model or 'not set'}")
        print(f"LLM api key: {'set' if llm.has_api_key else 'not set'}")
        print(f"EPUBCheck: {'available' if epubcheck.available else 'unavailable'}")
        if epubcheck.reason:
            print(f"EPUBCheck reason: {epubcheck.reason}")
        print(f"Data root: {application.paths.data_root}")
        print(f"Database: {application.paths.database_path}")
        print(f"Server: {application.settings.server.base_url}")
        print(f"Reader level: {application.settings.reading.normalized_level}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _call_book_overview(
    unit_of_work: Any,
    book_id: str,
    *,
    configured_correction_mode: str | None = None,
    include_warnings: bool = False,
) -> Any:
    """Invoke `book_overview` forwarding only kwargs supported by its signature."""
    params = inspect.signature(book_overview).parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if configured_correction_mode is not None and (
        has_var_kw or "configured_correction_mode" in params
    ):
        kwargs["configured_correction_mode"] = configured_correction_mode
    if include_warnings and (has_var_kw or "include_warnings" in params):
        kwargs["include_warnings"] = True
    return book_overview(unit_of_work, book_id, **kwargs)


def _serialize_import_warnings(warnings: Sequence[Any]) -> list[dict[str, Any]]:
    return [
        {
            "kind": w.kind.value if hasattr(w.kind, "value") else str(w.kind),
            "message": str(w.message),
            "section_id": w.section_id,
            "block_id": w.block_id,
        }
        for w in warnings
    ]


def _serialize_result_warnings(entries: Sequence[Any]) -> list[dict[str, Any]]:
    return [
        {
            "kind": (
                entry.warning.kind.value
                if hasattr(entry.warning.kind, "value")
                else str(entry.warning.kind)
            ),
            "message": str(entry.warning.message),
            "block_id": entry.block_id,
            "section_id": entry.section_id,
            "chapter_number": entry.chapter_number,
        }
        for entry in entries
    ]


def _format_warning_lines(
    import_warnings: Sequence[Mapping[str, Any]],
    result_warnings: Sequence[Mapping[str, Any]],
) -> list[str]:
    lines: list[str] = []
    for item in import_warnings:
        loc_parts = [
            str(part)
            for part in (item.get("section_id"), item.get("block_id"))
            if part
        ]
        loc = f" ({'/'.join(loc_parts)})" if loc_parts else ""
        msg = " ".join(str(item.get("message") or "").split())
        lines.append(f"- [import:{item.get('kind')}]{loc}: {msg}")
    for item in result_warnings:
        loc_parts = []
        chapter_number = item.get("chapter_number")
        section_id = item.get("section_id")
        block_id = item.get("block_id")
        if chapter_number is not None:
            loc_parts.append(f"ch{chapter_number}")
        elif section_id:
            loc_parts.append(str(section_id))
        if block_id:
            loc_parts.append(str(block_id))
        loc = f" ({' '.join(loc_parts)})" if loc_parts else ""
        msg = " ".join(str(item.get("message") or "").split())
        lines.append(f"- [result:{item.get('kind')}]{loc}: {msg}")
    return lines


def _print_warning_lines(
    import_warnings: Sequence[Mapping[str, Any]],
    result_warnings: Sequence[Mapping[str, Any]],
    *,
    limit: int = _MAX_STATUS_WARNING_LINES,
) -> None:
    lines = _format_warning_lines(import_warnings, result_warnings)
    for line in lines[:limit]:
        print(line)
    if len(lines) > limit:
        print(f"  ... and {len(lines) - limit} more")


def _status(args: argparse.Namespace) -> int:
    """Print concise book status, section progress, tasks, corrections, and warnings."""
    application = _application(args)
    try:
        checks_settings = getattr(getattr(application, "settings", None), "checks", None)
        configured_correction_mode = getattr(checks_settings, "correction_mode", None)
        overview = _call_book_overview(
            application.unit_of_work,
            args.book_id,
            configured_correction_mode=configured_correction_mode,
            include_warnings=True,
        )
        serialized_import_warnings = _serialize_import_warnings(
            getattr(overview, "import_warnings", ())
        )
        serialized_result_warnings = _serialize_result_warnings(
            getattr(overview, "result_warnings", ())
        )
        with application.unit_of_work.read_transaction() as tx:
            tasks = tx.tasks.list_for_book(args.book_id)
        tasks_by_type_and_status: dict[str, dict[str, int]] = {}
        tasks_by_status: dict[str, int] = {}
        primary_tasks_by_status: dict[str, int] = {}
        illustration_tasks: dict[str, int] = {
            **{status: 0 for status in _ILLUSTRATION_TASK_STATUS_ORDER},
            "total": 0,
        }
        for task in tasks:
            type_bucket = tasks_by_type_and_status.setdefault(task.task_type.value, {})
            status_key = task.status.value
            type_bucket[status_key] = type_bucket.get(status_key, 0) + 1
            tasks_by_status[status_key] = tasks_by_status.get(status_key, 0) + 1
            if task.task_type in _ILLUSTRATION_TASK_TYPES:
                illustration_tasks[status_key] = illustration_tasks.get(status_key, 0) + 1
                illustration_tasks["total"] += 1
            else:
                primary_tasks_by_status[status_key] = (
                    primary_tasks_by_status.get(status_key, 0) + 1
                )
        tasks_summary = {
            task_type: dict(sorted(counts.items()))
            for task_type, counts in sorted(tasks_by_type_and_status.items())
        }
        sorted_by_status = dict(sorted(tasks_by_status.items()))
        sorted_primary_by_status = dict(sorted(primary_tasks_by_status.items()))
        title = overview.book.metadata.title
        correction_mode = getattr(overview, "correction_mode", None)
        correction_mode_source = getattr(overview, "correction_mode_source", None)
        correction_skipped_reason = getattr(overview, "correction_skipped_reason", None)
        total_blocks = getattr(overview.progress, "total_blocks", 0)
        planned_blocks = overview.progress.planned_blocks
        processed_blocks = overview.progress.processed_blocks
        percent_complete = overview.progress.percent_complete
        if getattr(args, "json_output", False):
            blocks_payload: dict[str, int] = {
                "processed": processed_blocks,
                "planned": planned_blocks,
                "percent_complete": percent_complete,
            }
            if total_blocks > 0 or planned_blocks == 0:
                blocks_payload["total"] = total_blocks
            payload = {
                "book_id": overview.book.id,
                "title": title,
                "status": overview.book.status.value,
                "paused": overview.is_paused,
                "pause_requested": overview.pause_requested,
                "epub_ready": overview.epub_ready,
                "sections": {
                    "analyzed": overview.progress.analyzed_sections,
                    "total": overview.progress.total_sections,
                },
                "blocks": blocks_payload,
                "tasks": tasks_summary,
                "tasks_by_status": sorted_by_status,
                "primary_tasks_by_status": sorted_primary_by_status,
                "pending_tasks": overview.progress.pending_tasks,
                "running_tasks": overview.progress.running_tasks,
                "failed_tasks": len(overview.progress.failures),
                "illustration_tasks": illustration_tasks,
                "awaiting_human": overview.pending_corrections,
                "warnings": overview.warning_count,
                "import_warnings": serialized_import_warnings,
                "result_warnings": serialized_result_warnings,
            }
            if isinstance(correction_mode, str) and correction_mode.strip():
                payload["correction_mode"] = correction_mode
                if isinstance(correction_mode_source, str) and correction_mode_source.strip():
                    payload["correction_mode_source"] = correction_mode_source
                if (
                    isinstance(correction_skipped_reason, str)
                    and correction_skipped_reason.strip()
                ):
                    payload["correction_skipped_reason"] = correction_skipped_reason
            print(json.dumps(payload, ensure_ascii=False))
            return 0
        print(f"Book: {overview.book.id}")
        print(f"Title: {title}")
        print(f"Status: {overview.book.status.value}")
        if correction_skipped_reason == "english_help_unsupported":
            print("Correction mode: off (skipped: english_help)")
        elif isinstance(correction_mode, str) and correction_mode.strip():
            if correction_mode_source in {"conditions", "configured"}:
                print(f"Correction mode: {correction_mode} (configured)")
            else:
                print(f"Correction mode: {correction_mode}")
        else:
            print("Correction mode: pending")
        if overview.is_paused or overview.pause_requested:
            print(f"Paused: {overview.is_paused} (requested: {overview.pause_requested})")
        print(
            f"Sections: {overview.progress.analyzed_sections}/{overview.progress.total_sections}"
        )
        if total_blocks > 0 and planned_blocks < total_blocks:
            print(
                f"Blocks: {processed_blocks}/{total_blocks} "
                f"(analyzed: {planned_blocks}/{total_blocks}, {percent_complete}%)"
            )
        else:
            print(f"Blocks: {processed_blocks}/{planned_blocks} ({percent_complete}%)")
        print(f"Awaiting human: {overview.pending_corrections}")
        print(f"Warnings: {overview.warning_count}")
        _print_warning_lines(serialized_import_warnings, serialized_result_warnings)
        print(f"EPUB ready: {overview.epub_ready}")
        if tasks_summary:
            print("Tasks:")
            for task_type, counts in tasks_summary.items():
                counts_text = ", ".join(f"{st}={cnt}" for st, cnt in counts.items())
                print(f"- {task_type}: {counts_text}")
        else:
            print("Tasks: none")
        if illustration_tasks["total"] > 0:
            ill_counts = ", ".join(
                f"{st}={illustration_tasks[st]}"
                for st in _ILLUSTRATION_TASK_STATUS_ORDER
                if illustration_tasks[st] > 0
            )
            print(f"Illustrations tasks: {ill_counts} (total={illustration_tasks['total']})")
        return 0
    finally:
        asyncio.run(application.aclose())


def _import(args: argparse.Namespace) -> int:
    """Copy EPUB to the data directory and enqueue import task."""
    source = Path(args.epub).expanduser()
    if source.suffix.lower() != ".epub":
        raise ApplicationError("импорт принимает только EPUB-файлы")
    book_id = args.book_id or uuid4().hex
    application = _application(args)
    try:
        target = application.paths.source_epub(book_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        book = application.register_book(
            RegisterBookCommand(
                book_id=book_id,
                source_epub_path=str(target),
                title=source.stem,
                source_language=args.source_language,
                target_language=args.target_language,
            )
        )
        task = asyncio.run(application.start_import(book.id))
        print(f"Book: {book.id}")
        print(f"Status: {book.status.value}")
        print(f"Task: {task.id}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _analyze(args: argparse.Namespace) -> int:
    """Verify LLM settings, optionally pin initial conditions, and enqueue analysis."""
    application = _application(args)
    try:
        application.settings.llm.ensure_ready()
        reader_level = getattr(args, "reader_level", None)
        english_help = getattr(args, "english_help", None)
        pronunciation_help = getattr(args, "pronunciation_help", None)
        pronunciation_variant = getattr(args, "pronunciation_variant", None)
        seed_first_chapter = getattr(args, "seed_first_chapter", None)
        if pronunciation_variant == "auto":
            with application.unit_of_work.read_transaction() as tx:
                book = tx.books.get(args.book_id)
            raw_lang = (
                read_source_language_tag(book.source_epub_path)
                if book is not None
                else None
            )
            pronunciation_variant = detect_english_variant(raw_lang) or "us"
        if any(
            value is not None
            for value in (
                reader_level,
                english_help,
                pronunciation_help,
                pronunciation_variant,
                seed_first_chapter,
            )
        ):
            try:
                application.book_conditions.ensure_initial_for_analysis(
                    args.book_id,
                    reader_level=reader_level,
                    english_help=english_help,
                    pronunciation_help_enabled=pronunciation_help,
                    pronunciation_variant=pronunciation_variant,
                    seed_first_chapter=seed_first_chapter,
                    default_seed_first_chapter=application.settings.checks.seed_first_chapter,
                    validate_conditions=application.book_runtime.settings_for,
                )
            except (ConditionsError, WorkStateError) as error:
                raise ApplicationError(str(error)) from error
        task = asyncio.run(application.analysis.start(args.book_id))
        print(f"Book: {args.book_id}")
        print(f"Task: {task.id if task is not None else 'none'}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _pause(args: argparse.Namespace) -> int:
    """Pause claiming pending tasks for a book."""
    application = _application(args)
    try:
        if application.pause_book is None:
            raise ApplicationError("пауза очереди недоступна")
        result = application.pause_book(PauseBookCommand(book_id=args.book_id))
        print(f"Book: {result.book_id}")
        print(f"Pause requested: {result.pause_requested}")
        print(f"Paused: {result.is_paused}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _resume(args: argparse.Namespace) -> int:
    """Resume claiming pending tasks for a book."""
    application = _application(args)
    try:
        if application.resume_book is None:
            raise ApplicationError("возобновление очереди недоступно")
        result = application.resume_book(ResumeBookCommand(book_id=args.book_id))
        if application.settings.llm.is_ready:
            with application.unit_of_work.read_transaction() as tx:
                book = tx.books.get(args.book_id)
                tasks = tx.tasks.list_for_book(args.book_id)
                run = tx.runs.active_for_book(args.book_id)
                stopped_roots = (
                    any(
                        getattr(root, "superseded_by", None) is None
                        and root.status == "stopped"
                        for root in tx.work.list_roots(args.book_id, run_id=run.id)
                    )
                    if run is not None
                    else False
                )
            try:
                if book is not None and book.status is BookStatus.ANALYZING:
                    if not any(
                        task.task_type is TaskType.ANALYZE_CHAPTER
                        and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.FAILED)
                        for task in tasks
                    ):
                        asyncio.run(application.analysis.start(args.book_id))
                elif (
                    book is not None
                    and book.status is BookStatus.PROCESSING
                    and run is not None
                    and not stopped_roots
                ):
                    if not any(
                        task.task_type
                        in (
                            TaskType.PROCESS_TRANSLATION_UNIT,
                            TaskType.CHAPTER_CORRECTION,
                            TaskType.REGENERATE_BLOCK,
                        )
                        and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.FAILED)
                        for task in tasks
                    ):
                        asyncio.run(application.processing.start(args.book_id))
            except (ApplicationError, WorkStateError):
                pass
        print(f"Book: {result.book_id}")
        print(f"Paused: {result.is_paused}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _warn_if_book_paused(unit_of_work: Any, book_id: str) -> None:
    open_tx = getattr(unit_of_work, "read_transaction", unit_of_work.transaction)
    with open_tx() as tx:
        is_book_paused = getattr(tx.work, "is_book_paused", None)
        paused = bool(is_book_paused(book_id)) if callable(is_book_paused) else False
    if paused:
        print(
            f"Warning: очередь задач книги {book_id} на паузе (pause_requested); "
            f"задачи ожидают до выполнения 'linguary resume {book_id}'.",
            file=sys.stderr,
        )


def _restart_translation(args: argparse.Namespace) -> int:
    """Restart unfinished scopes of a translation recovery root."""
    application = _application(args)
    try:
        result = application.restart_translation(
            RestartTranslationCommand(
                book_id=args.book_id,
                root_id=args.root_id,
                expected_generation=args.expected_generation,
                acknowledge_unknown_outcome=args.acknowledge_unknown_outcome,
            )
        )
        _warn_if_book_paused(application.unit_of_work, args.book_id)
        print(f"Book: {args.book_id}")
        print(f"Successor root: {result.successor_root_id}")
        print(f"Task: {result.task_id}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _process(args: argparse.Namespace) -> int:
    """Freeze glossary and enqueue processing tasks."""
    application = _application(args)
    try:
        run = application.start_processing(
            correction_mode=getattr(args, "correction_mode", None)
        )(StartProcessingCommand(book_id=args.book_id))
        with application.unit_of_work.transaction() as tx:
            set_book_paused = getattr(tx.work, "set_book_paused", None)
            if callable(set_book_paused):
                set_book_paused(args.book_id, None, False)
        tasks = asyncio.run(application.processing.start(args.book_id))
        print(f"Book: {args.book_id}")
        print(f"Run: {run.id}")
        print(f"Tasks: {len(tasks)}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _worker(args: argparse.Namespace) -> int:
    """Run local worker."""
    bridge_api_key = os.environ.pop("LINGUARY_BRIDGE_API_KEY", None) if args.once else None
    application = _application(args, bridge_api_key=bridge_api_key)
    async def execute() -> int:
        try:
            if args.once:
                tasks = await drain_tasks(application)
                primary_failed = [
                    task
                    for task in tasks
                    if task.last_error is not None
                    and task.task_type not in _ILLUSTRATION_TASK_TYPES
                ]
                illustration_failed = [
                    task
                    for task in tasks
                    if task.last_error is not None
                    and task.task_type in _ILLUSTRATION_TASK_TYPES
                ]
                print(f"Tasks finished: {len(tasks)}")
                print(f"Tasks failed: {len(primary_failed)}")
                print(f"Optional illustration tasks failed: {len(illustration_failed)}")
                return 1 if primary_failed else 0
            await run_worker(application)
            return 0
        finally:
            await application.aclose()

    return asyncio.run(execute())


def _retry(args: argparse.Namespace) -> int:
    """Re-enqueue a failed task."""
    application = _application(args)
    try:
        task = application.retry_task(RetryTaskCommand(
            task_id=args.task_id,
            acknowledge_unknown_outcome=args.acknowledge_unknown_outcome,
            clear_cache=args.clear_cache,
        ))
        _warn_if_book_paused(application.unit_of_work, task.book_id)
        print(f"Task: {task.id}")
        print(f"Status: {task.status.value}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _export(args: argparse.Namespace) -> int:
    """Assemble EPUB in selected mode (full by default)."""
    raw_html_dir = getattr(args, "html_dir", None)
    html_dir: str | None = None
    if raw_html_dir is not None:
        if not str(raw_html_dir).strip():
            raise ApplicationError("каталог --html-dir не должен быть пустым")
        html_dir = _expand_cli_path(str(raw_html_dir))
    application = _application(args)
    try:
        if getattr(args, "strict_corrections", False):
            with application.unit_of_work.read_transaction() as tx:
                run = tx.runs.active_for_book(args.book_id)
                pending = (
                    len(tx.work.list_correction_candidates(run.id, states=("awaiting_human",)))
                    if run is not None
                    else 0
                )
            if pending > 0:
                raise ApplicationError(
                    f"экспорт отклонён (--strict-corrections): книга {args.book_id} содержит "
                    f"непросмотренные предложения исправлений ({pending})"
                )
        result = application.export_book(
            ExportBookCommand(
                book_id=args.book_id,
                target_path=args.output,
                mode=ExportMode(args.mode),
            )
        )
        with application.unit_of_work.transaction() as tx:
            from linguary.application.illustrations import has_unfinished_illustration_work

            set_book_paused = getattr(tx.work, "set_book_paused", None)
            if callable(set_book_paused) and not has_unfinished_illustration_work(tx, args.book_id):
                set_book_paused(args.book_id, None, False)
        overview = book_overview(application.unit_of_work, args.book_id)
        if overview.pending_corrections > 0:
            print(
                f"Warning: книга содержит непросмотренные предложения исправлений ({overview.pending_corrections}).",
                file=sys.stderr,
            )
        html_result: dict[str, Any] | None = None
        if html_dir is not None:
            try:
                html_result = export_epub_to_html(result.path, html_dir)
            except ValueError as error:
                raise ApplicationError(str(error)) from error
        print(f"Book: {result.book_id}")
        print(f"Export: {result.path}")
        print(
            "EPUBCheck: "
            f"{result.validation_status.value if result.validation_status else 'none'}"
        )
        if html_result is not None:
            print(f"HTML: {html_result['index_path']}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _export_html(args: argparse.Namespace) -> int:
    """Export an EPUB 3 archive to a static HTML viewer without touching the database."""
    if not str(args.output_dir).strip():
        raise ApplicationError("каталог --output-dir не должен быть пустым")
    try:
        result = export_epub_to_html(
            _expand_cli_path(str(args.epub_path)),
            _expand_cli_path(str(args.output_dir)),
        )
    except ValueError as error:
        raise ApplicationError(str(error)) from error
    if getattr(args, "json_output", False):
        print(json.dumps(result, ensure_ascii=False))
        return 0
    print(f"EPUB: {result['epub_path']}")
    print(f"HTML: {result['index_path']}")
    print(f"Title: {result['title']}")
    print(f"Sections: {result['sections_count']}")
    print(f"Assets: {result['assets_count']}")
    if result["skipped_non_linear"]:
        print(f"Skipped non-linear: {result['skipped_non_linear']}")
    return 0


def _format_model_flagged_breakdown(items: Sequence[Any]) -> str:
    """Format mutually exclusive status breakdown for ``model_flagged_review`` items."""
    pending = 0
    suggested = 0
    decided = 0
    auto_mandatory = 0
    for item in items:
        if not item.model_flagged_review:
            continue
        if item.is_decided:
            decided += 1
        elif item.is_auto_mandatory:
            auto_mandatory += 1
        elif item.awaits_decision:
            pending += 1
        else:
            suggested += 1
    parts = [
        f"pending={pending}",
        f"suggested={suggested}",
        f"decided={decided}",
    ]
    if auto_mandatory > 0:
        parts.append(f"auto_mandatory={auto_mandatory}")
    return ", ".join(parts)


def _glossary_list(args: argparse.Namespace) -> int:
    """List glossary review items for a book."""
    application = _application(args)
    try:
        review = application.approve_glossary.review(args.book_id)
        items = [
            item
            for item in review.items
            if (not args.pending_only or (item.requires_review and not item.is_decided))
            and (not getattr(args, "flagged", False) or item.model_flagged_review)
        ]
        pending_count = sum(
            1 for item in review.items if item.requires_review and not item.is_decided
        )
        decided_count = sum(1 for item in review.items if item.is_decided)
        auto_mandatory_count = sum(1 for item in review.items if item.is_auto_mandatory)
        awaiting_review_count = sum(1 for item in review.items if item.awaits_decision)
        suggested_count = sum(
            1
            for item in review.items
            if not item.is_decided
            and not item.is_auto_mandatory
            and not item.awaits_decision
        )
        policy_summary = review.policy_summary_counts()
        if args.json_output:
            payload = {
                "book_id": args.book_id,
                "total": len(review.items),
                "pending": pending_count,
                "summary": {
                    "decided": decided_count,
                    "auto_mandatory": auto_mandatory_count,
                    "awaiting_review": awaiting_review_count,
                    "suggested": suggested_count,
                },
                "policy_summary": policy_summary,
                "items": [
                    {
                        "concept_id": item.concept_id,
                        "source_text": item.source_text,
                        "type": item.concept_type.value,
                        "translation": _review_item_translation(item),
                        "suggested_translation": item.suggested_translation,
                        "requires_review": item.requires_review,
                        "is_decided": item.is_decided,
                        "auto_mandatory": item.is_auto_mandatory,
                        "decision": (
                            item.decision.status.value if item.decision is not None else None
                        ),
                        "model_flagged_review": item.model_flagged_review,
                        "model_doubts": item.model_doubts,
                        "confidence": item.confidence,
                        "mention_count": item.mention_count,
                        "note": item.note,
                        "suggested_note": item.suggested_note,
                        "pronunciation_ipa": item.pronunciation_ipa,
                        "spellings": list(item.spellings),
                    }
                    for item in items
                ],
            }
            print(json.dumps(payload, ensure_ascii=False))
            return 0
        print(f"Book: {args.book_id}")
        print(
            f"Items: {len(items)}/{len(review.items)} "
            f"(pending: {pending_count}, decided: {decided_count}, "
            f"auto_mandatory: {auto_mandatory_count}, awaiting_review: {awaiting_review_count}, "
            f"suggested: {suggested_count})"
        )
        flagged_breakdown = _format_model_flagged_breakdown(review.items)
        print(
            "Policy summary: "
            f"total_items={policy_summary['total_items']}, "
            f"approved_explicit={policy_summary['approved_explicit']}, "
            f"auto_approved_by_policy={policy_summary['auto_approved_by_policy']}, "
            f"awaiting_decision={policy_summary['awaiting_decision']}, "
            f"model_flagged_review={policy_summary['model_flagged_review']} "
            f"({flagged_breakdown})"
        )
        note_max_chars = None if getattr(args, "full", False) else 80
        for item in items:
            if item.decision is not None:
                state = item.decision.status.value
            elif item.is_auto_mandatory:
                state = "auto_mandatory"
            elif item.awaits_decision:
                state = "pending"
            else:
                state = "suggested"
            flag = " [review]" if item.requires_review and not item.is_decided else ""
            translation = _review_item_translation(item)
            ipa_suffix = f" {item.pronunciation_ipa}" if item.pronunciation_ipa else ""
            note_suffix = _format_glossary_note_suffix(item.note, max_chars=note_max_chars)
            print(
                f"- {item.concept_id}: {item.source_text} -> {translation} "
                f"({state}){flag}{ipa_suffix}{note_suffix}"
            )
        return 0
    finally:
        asyncio.run(application.aclose())


def _glossary_accept_all(args: argparse.Namespace) -> int:
    """Accept all unresolved glossary items requiring review."""
    application = _application(args)
    try:
        accepted = application.approve_glossary.accept_all_awaiting(args.book_id)
        review = application.approve_glossary.review(args.book_id)
        remaining_pending = sum(
            1 for item in review.items if item.requires_review and not item.is_decided
        )
        if args.json_output:
            print(
                json.dumps(
                    {
                        "book_id": args.book_id,
                        "accepted_count": len(accepted),
                        "remaining_pending": remaining_pending,
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        print(f"Book: {args.book_id}")
        print(f"Accepted: {len(accepted)}")
        print(f"Remaining pending: {remaining_pending}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _concept_translation(concept: Any) -> str:
    """Primary translation variant text of a persisted glossary concept."""
    variants = getattr(concept, "variants", ())
    if variants:
        return variants[0].text
    return ""


def _review_item_translation(item: Any) -> str:
    """Active translation text for a glossary review item."""
    decision = getattr(item, "decision", None)
    if decision is not None:
        decided = _concept_translation(decision)
        if decided:
            return decided
    return item.suggested_translation


def _format_glossary_note_suffix(note: str, *, max_chars: int | None = 80) -> str:
    """Compact single-line suffix for displaying an active glossary note."""
    compact = " ".join(note.split())
    if not compact:
        return ""
    if max_chars is not None and len(compact) > max_chars:
        compact = f"{compact[: max_chars - 1].rstrip()}…"
    return f" — {compact}"


def _glossary_decide(args: argparse.Namespace) -> int:
    """Record a single user decision for a glossary item."""
    has_concept_id = bool(args.concept_id and args.concept_id.strip())
    has_source = bool(args.source_text and args.source_text.strip())
    if not has_concept_id and not has_source:
        message = "укажите concept_id или --source для команды glossary decide"
        if args.json_output:
            print(
                json.dumps(
                    {"detail": {"reason_code": "invalid_arguments", "message": message}},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
        else:
            print(message, file=sys.stderr)
        return 2
    application = _application(args)
    try:
        command = GlossaryDecisionCommand(
            book_id=args.book_id,
            decision=GlossaryDecision(args.action),
            source_text=args.source_text,
            translation=args.translation,
            concept_id=args.concept_id,
            note=args.note,
            type=ConceptType(args.concept_type) if args.concept_type is not None else None,
            pronunciation_ipa=args.pronunciation_ipa,
        )
        concept = application.approve_glossary(command)
        review = application.approve_glossary.review(args.book_id)
        pending_remaining = len(review.awaiting_decision)
        book_status = review.book_status.value if review.book_status is not None else None
        translation = _concept_translation(concept)
        if args.json_output:
            print(
                json.dumps(
                    {
                        "book_id": args.book_id,
                        "concept_id": concept.id,
                        "source_text": concept.canonical_source_text,
                        "type": concept.type.value,
                        "status": concept.status.value,
                        "translation": translation,
                        "note": concept.note,
                        "pronunciation_ipa": concept.pronunciation_ipa,
                        "pending_remaining": pending_remaining,
                        "book_status": book_status,
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        print(f"Book: {args.book_id}")
        print(f"Concept: {concept.id}")
        print(f"Source: {concept.canonical_source_text}")
        print(f"Type: {concept.type.value}")
        print(f"Status: {concept.status.value}")
        print(f"Translation: {translation}")
        if concept.pronunciation_ipa:
            print(f"IPA: {concept.pronunciation_ipa}")
        if concept.note:
            print(f"Note: {concept.note}")
        print(f"Pending remaining: {pending_remaining}")
        if book_status is not None:
            print(f"Book status: {book_status}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _glossary_note(args: argparse.Namespace) -> int:
    """Set or clear the translation guideline note for a glossary item."""
    application = _application(args)
    try:
        concept = application.approve_glossary.set_note(
            GlossaryNoteCommand(
                book_id=args.book_id,
                concept_id=args.concept_id,
                note=args.note,
            )
        )
        review = application.approve_glossary.review(args.book_id)
        book_status = review.book_status.value if review.book_status is not None else None
        translation = _concept_translation(concept)
        if args.json_output:
            print(
                json.dumps(
                    {
                        "book_id": args.book_id,
                        "concept_id": concept.id,
                        "source_text": concept.canonical_source_text,
                        "type": concept.type.value,
                        "status": concept.status.value,
                        "translation": translation,
                        "note": concept.note,
                        "book_status": book_status,
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        print(f"Book: {args.book_id}")
        print(f"Concept: {concept.id}")
        print(f"Source: {concept.canonical_source_text}")
        print(f"Type: {concept.type.value}")
        print(f"Status: {concept.status.value}")
        print(f"Translation: {translation}")
        print(f"Note: {concept.note}")
        if book_status is not None:
            print(f"Book status: {book_status}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _optional_str_field(entry: Mapping[str, Any], field: str, *, index: int) -> str | None:
    value = entry.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ApplicationError(
            f"элемент #{index} пакета глоссария: поле {field!r} должно быть строкой"
        )
    return value


def _parse_glossary_batch_operations(
    book_id: str, payload: Any
) -> tuple[GlossaryBatchOperation, ...]:
    """Parses JSON batch payload (list or `{'items': [...]}`) into glossary commands."""
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, Mapping) and isinstance(payload.get("items"), list):
        raw_items = payload["items"]
    else:
        raise ApplicationError("пакет глоссария должен быть JSON-списком или объектом с полем 'items'")
    valid_decisions = {member.value for member in GlossaryDecision}
    operations: list[GlossaryBatchOperation] = []
    for index, raw in enumerate(raw_items):
        if not isinstance(raw, Mapping):
            raise ApplicationError(f"элемент #{index} пакета глоссария должен быть JSON-объектом")
        raw_action = raw.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            raise ApplicationError(f"элемент #{index} пакета глоссария: отсутствует строковое поле 'action'")
        action = raw_action.strip()
        concept_id = _optional_str_field(raw, "concept_id", index=index)
        source_alias = _optional_str_field(raw, "source", index=index)
        source_text = _optional_str_field(raw, "source_text", index=index) or source_alias
        if not (concept_id and concept_id.strip()) and not (source_text and source_text.strip()):
            raise ApplicationError(
                f"элемент #{index} пакета глоссария: укажите 'concept_id' или 'source_text'"
            )
        translation = _optional_str_field(raw, "translation", index=index)
        raw_type = _optional_str_field(raw, "type", index=index)
        note = _optional_str_field(raw, "note", index=index)
        ipa = _optional_str_field(raw, "ipa", index=index)
        if action == "note":
            if note is None:
                raise ApplicationError(
                    f"элемент #{index} пакета глоссария: для действия 'note' требуется строковое поле 'note'"
                )
            if translation is not None or raw_type is not None or ipa is not None:
                raise ApplicationError(
                    f"элемент #{index} пакета глоссария: действие 'note' не принимает поля 'translation', 'type' или 'ipa'"
                )
            operations.append(
                GlossaryNoteCommand(book_id=book_id, concept_id=concept_id, source_text=source_text, note=note)
            )
            continue
        if action not in valid_decisions:
            raise ApplicationError(f"элемент #{index} пакета глоссария: недопустимое действие {action!r}")
        try:
            concept_type = ConceptType(raw_type) if raw_type is not None else None
        except ValueError as error:
            raise ApplicationError(
                f"элемент #{index} пакета глоссария: недопустимый тип понятия {raw_type!r}"
            ) from error
        operations.append(
            GlossaryDecisionCommand(
                book_id=book_id, decision=GlossaryDecision(action), source_text=source_text,
                concept_id=concept_id, translation=translation, type=concept_type, note=note,
                pronunciation_ipa=ipa,
            )
        )
    return tuple(operations)


def _glossary_apply(args: argparse.Namespace) -> int:
    """Apply a batch of glossary decisions and notes atomically from JSON or stdin."""
    raw_text = (
        sys.stdin.read()
        if args.file_path == "-"
        else Path(args.file_path).expanduser().read_text(encoding="utf-8")
    )
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as error:
        raise ApplicationError(f"некорректный JSON в пакете глоссария: {error}") from error
    operations = _parse_glossary_batch_operations(args.book_id, payload)
    application = _application(args)
    try:
        concepts = application.approve_glossary.apply_batch(args.book_id, operations)
        review = application.approve_glossary.review(args.book_id)
        pending_remaining = len(review.awaiting_decision)
        book_status = review.book_status.value if review.book_status is not None else None
        if args.json_output:
            print(json.dumps({
                "book_id": args.book_id,
                "applied_count": len(concepts),
                "pending_remaining": pending_remaining,
                "book_status": book_status,
                "items": [
                    {
                        "concept_id": c.id, "source_text": c.canonical_source_text,
                        "type": c.type.value, "status": c.status.value,
                        "translation": _concept_translation(c), "note": c.note,
                        "pronunciation_ipa": c.pronunciation_ipa,
                    }
                    for c in concepts
                ],
            }, ensure_ascii=False))
            return 0
        print(f"Book: {args.book_id}")
        print(f"Applied: {len(concepts)}")
        print(f"Pending remaining: {pending_remaining}")
        if book_status is not None:
            print(f"Book status: {book_status}")
        for concept in concepts:
            ipa_suffix = f" {concept.pronunciation_ipa}" if concept.pronunciation_ipa else ""
            note_suffix = _format_glossary_note_suffix(concept.note)
            print(
                f"- {concept.id}: {concept.canonical_source_text} -> "
                f"{_concept_translation(concept)} ({concept.status.value}){ipa_suffix}{note_suffix}"
            )
        return 0
    finally:
        asyncio.run(application.aclose())


def _extract_candidate_text(mapping: Mapping[str, Any]) -> str | None:
    raw_text = mapping.get("translated_text")
    if isinstance(raw_text, str) and raw_text.strip():
        return raw_text
    seg_translations = mapping.get("segment_translations")
    if isinstance(seg_translations, Sequence) and not isinstance(
        seg_translations, (str, bytes)
    ):
        parts = [
            item
            for item in seg_translations
            if isinstance(item, str) and item.strip()
        ]
        if parts:
            return " ".join(parts)
    segments = mapping.get("segments")
    if isinstance(segments, Sequence) and not isinstance(segments, (str, bytes)):
        parts = [
            seg["translated_text"]
            for seg in segments
            if isinstance(seg, Mapping)
            and isinstance(seg.get("translated_text"), str)
            and seg["translated_text"].strip()
        ]
        if parts:
            return " ".join(parts)
    return None


def _candidate_snippet(candidate: Any) -> tuple[str | None, str | None]:
    prop_text: str | None = None
    if isinstance(candidate.payload, Mapping):
        for key in ("result", "proposed_result", "proposal"):
            source = candidate.payload.get(key)
            if isinstance(source, Mapping):
                extracted = _extract_candidate_text(source)
                if extracted is not None:
                    prop_text = extracted
                    break
    review = candidate.review if isinstance(candidate.review, Mapping) else None
    reason = review.get("reason") if isinstance(review, Mapping) else None
    return reason, prop_text


def _candidate_context_texts(candidate: Any) -> tuple[str | None, str | None]:
    orig_text: str | None = None
    curr_text: str | None = None
    if isinstance(candidate.payload, Mapping):
        original = candidate.payload.get("original")
        if isinstance(original, Mapping):
            raw_orig = original.get("text")
            if isinstance(raw_orig, str) and raw_orig.strip():
                orig_text = raw_orig
        current_result = candidate.payload.get("current_result")
        if isinstance(current_result, Mapping):
            curr_text = _extract_candidate_text(current_result)
    return orig_text, curr_text


def _format_correction_preview(text: str | None, *, max_chars: int | None = 200) -> str:
    compact = " ".join(text.split()) if text is not None else ""
    if not compact:
        return "<none>"
    if max_chars is not None and len(compact) > max_chars:
        return f"{compact[: max_chars - 1].rstrip()}…"
    return compact


def _corrections_list(args: argparse.Namespace) -> int:
    """List chapter correction candidates for the active processing run."""
    application = _application(args)
    try:
        with application.unit_of_work.read_transaction() as tx:
            if tx.books.get(args.book_id) is None:
                raise ApplicationError(f"книга {args.book_id} не найдена")
            run = tx.runs.active_for_book(args.book_id)
            states = ("awaiting_human",) if args.awaiting_only else None
            candidates = (
                tx.work.list_correction_candidates(run.id, states=states)
                if run is not None
                else ()
            )
            contexts = [_candidate_context_texts(cand) for cand in candidates]
            doc_blocks: dict[str, str] = {}
            if any(orig is None for orig, _ in contexts):
                document = tx.documents.get(args.book_id)
                if document is not None:
                    doc_blocks = {
                        block.id: block.text
                        for section in document.ordered_sections
                        for block in section.blocks
                    }
            missing_result_ids = [
                cand.block_id
                for cand, (_, curr) in zip(candidates, contexts, strict=True)
                if curr is None
            ]
            fallback_results = (
                tx.results.get_many(run.id, missing_result_ids)
                if run is not None and missing_result_ids
                else {}
            )
        serialized = []
        for cand, (original_text, current_text) in zip(candidates, contexts, strict=True):
            review_reason, proposed_text = _candidate_snippet(cand)
            if original_text is None:
                original_text = doc_blocks.get(cand.block_id)
            if current_text is None and cand.block_id in fallback_results:
                res = fallback_results[cand.block_id]
                current_text = _extract_candidate_text(
                    {
                        "translated_text": res.translated_text,
                        "segment_translations": res.segment_translations,
                    }
                )
            serialized.append(
                {
                    "candidate_id": cand.candidate_id,
                    "section_id": cand.section_id,
                    "block_id": cand.block_id,
                    "state": cand.state,
                    "proposal_sha256": cand.proposal_sha256,
                    "input_sha256": cand.input_sha256,
                    "review_reason": review_reason,
                    "original_text": original_text,
                    "current_text": current_text,
                    "proposed_text": proposed_text,
                }
            )
        if args.json_output:
            print(
                json.dumps(
                    {
                        "book_id": args.book_id,
                        "run_id": run.id if run is not None else None,
                        "items": serialized,
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        print(f"Book: {args.book_id}")
        print(f"Candidates: {len(serialized)}")
        max_chars = None if getattr(args, "full", False) else 200
        for item in serialized:
            reason_suffix = f" — {item['review_reason']}" if item["review_reason"] else ""
            print(
                f"- {item['candidate_id']} [{item['state']}] "
                f"{item['section_id']}/{item['block_id']}{reason_suffix}"
            )
            current_text = item["current_text"]
            proposed_text = item["proposed_text"]
            original_preview = _format_correction_preview(item["original_text"], max_chars=max_chars)
            current_preview = _format_correction_preview(current_text, max_chars=max_chars)
            if current_text is None and proposed_text is None:
                proposed_preview = "(no text change — notes/glossary only)"
            elif current_text is not None and current_text == proposed_text:
                proposed_preview = "(unchanged — notes/glossary only)"
            else:
                proposed_preview = _format_correction_preview(proposed_text, max_chars=max_chars)
            print(f"  Original: {original_preview}")
            print(f"  Current:  {current_preview}")
            print(f"  Proposed: {proposed_preview}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _corrections_resolve(args: argparse.Namespace) -> int:
    """Resolve an awaiting_human correction candidate using ResolveCorrectionCandidate."""
    application = _application(args)
    try:
        resolver = application.resolve_correction_candidate
        if resolver is None:
            raise ApplicationError("разрешение предложений исправлений недоступно")
        reason = (args.reason if args.reason is not None else _CLI_CORRECTION_REASON).strip()
        if not reason:
            raise ApplicationError("причина решения не должна быть пустой")
        proposal_sha256 = args.proposal_sha256
        input_sha256 = args.input_sha256
        if proposal_sha256 is None or input_sha256 is None:
            with application.unit_of_work.read_transaction() as tx:
                candidate = tx.work.get_correction_candidate(args.candidate_id)
                if candidate is None or candidate.book_id != args.book_id:
                    raise CorrectionCandidateNotFound("предложение исправления не найдено")
                if proposal_sha256 is None:
                    proposal_sha256 = candidate.proposal_sha256
                if input_sha256 is None:
                    input_sha256 = candidate.input_sha256
        block_id = resolver(
            ResolveCorrectionCommand(
                book_id=args.book_id,
                candidate_id=args.candidate_id,
                proposal_sha256=proposal_sha256,
                input_sha256=input_sha256,
                action=args.action,
                reason=reason,
            )
        )
        if args.json_output:
            print(
                json.dumps(
                    {
                        "book_id": args.book_id,
                        "candidate_id": args.candidate_id,
                        "block_id": block_id,
                        "action": args.action,
                        "reason": reason,
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        print(f"Book: {args.book_id}")
        print(f"Candidate: {args.candidate_id}")
        print(f"Block: {block_id}")
        print(f"Action: {args.action}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _read_correction_batch(args: argparse.Namespace) -> list[ResolveCorrectionCommand]:
    try:
        raw = sys.stdin.read() if args.file == "-" else Path(args.file).expanduser().read_text(encoding="utf-8")
        items = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise ApplicationError(f"не удалось прочитать пакет JSON ({error})") from error
    if not isinstance(items, list) or not items:
        raise ApplicationError("ожидается непустой массив решений JSON")
    commands = []
    seen = set()
    required_fields = ("candidate_id", "proposal_sha256", "input_sha256", "action")
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ApplicationError(f"элемент {index} должен быть объектом JSON")
        for field in required_fields:
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ApplicationError(f"элемент {index} требует непустое строковое поле {field}")
        candidate_id = item["candidate_id"]
        if candidate_id in seen:
            raise ApplicationError(f"элемент {index} повторяет candidate_id {candidate_id}")
        if item["action"] not in {"accept", "keep"}:
            raise ApplicationError(f"элемент {index} ({candidate_id}) требует действие accept или keep")
        reason = item.get("reason", _CLI_CORRECTION_REASON)
        if not isinstance(reason, str) or not reason.strip():
            raise ApplicationError(f"элемент {index} ({candidate_id}) требует непустую строку reason")
        commands.append(ResolveCorrectionCommand(
            args.book_id, candidate_id, item["proposal_sha256"], item["input_sha256"], item["action"], reason.strip(),
        ))
        seen.add(candidate_id)
    return commands


def _corrections_apply(args: argparse.Namespace) -> int:
    commands = _read_correction_batch(args)
    application = _application(args)
    try:
        resolver = application.resolve_correction_candidate
        if resolver is None:
            raise ApplicationError("разрешение предложений исправлений недоступно")
        applied, waiting = resolver.apply_batch(args.book_id, commands)
        count = sum(applied)
        if args.json_output:
            print(json.dumps({
                "book_id": args.book_id, "applied": count, "already_applied": len(applied) - count,
                "awaiting_human": waiting, "items": [
                    {"candidate_id": command.candidate_id, "action": command.action, "applied": recorded}
                    for command, recorded in zip(commands, applied, strict=True)
                ],
            }, ensure_ascii=False))
        else:
            print(f"Book: {args.book_id}")
            print(f"Applied: {count}")
            print(f"Already applied: {len(applied) - count}")
            print(f"Awaiting human: {waiting}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _print_diagnostics_summary(summary: Mapping[str, Any]) -> None:
    print(f"Book: {summary.get('book_id')}")
    print(f"Run: {summary.get('run_id') or 'none'}")
    import_warnings = summary.get("import_warnings") or ()
    result_warnings = summary.get("result_warnings") or ()
    print(
        f"Warnings: {summary.get('warnings_total', 0)} "
        f"(import={len(import_warnings)}, result={len(result_warnings)})"
    )
    _print_warning_lines(import_warnings, result_warnings)
    print(
        f"LLM calls: {summary.get('llm_calls_total', 0)} "
        f"(retries={summary.get('llm_retries', 0)}, "
        f"rejections={summary.get('llm_validation_rejections', 0)})"
    )
    failed_by_stage = summary.get("llm_failed_by_stage") or {}
    if failed_by_stage:
        stage_parts = ", ".join(
            f"{stage}={count}" for stage, count in failed_by_stage.items()
        )
        print(f"LLM failed by stage: {stage_parts}")
    corrections = summary.get("corrections") or {}
    print(
        f"Corrections: auto_applied={corrections.get('auto_applied', 0)}, "
        f"auto_rejected={corrections.get('auto_rejected', 0)}, "
        f"awaiting_human={corrections.get('awaiting_human', 0)}"
    )
    for cand in corrections.get("awaiting_human_candidates") or ():
        reason = cand.get("review_reason") or ""
        suffix = f" — {reason}" if reason else ""
        print(
            f"- {cand.get('candidate_id')} "
            f"{cand.get('section_id')}/{cand.get('block_id')}{suffix}"
        )
    ipa = summary.get("ipa") or {}
    print(
        f"IPA: db_total={ipa.get('db_total', 0)}, "
        f"blocks_with_ipa={ipa.get('blocks_with_ipa', 0)}"
    )
    roots = summary.get("recovery_roots") or ()
    print(f"Recovery roots: {len(roots)}")
    for root in roots:
        limit = root.get("limit")
        calls_part = (
            f"{root.get('calls_used', 0)}/{limit}"
            if limit is not None
            else str(root.get("calls_used", 0))
        )
        details = [
            f"kind={root.get('operation_kind') or 'unknown'}",
            f"calls={calls_part}",
        ]
        if root.get("reason"):
            details.append(f"reason={root['reason']}")
        if root.get("has_unknown_or_sent_attempts"):
            details.append("in_flight_or_unknown=true")
        print(
            f"- {root.get('root_id')} [gen={root.get('generation', 0)}] "
            f"{root.get('status')} ({', '.join(details)})"
        )


def _diagnostics(args: argparse.Namespace) -> int:
    """Local/container alternative to loopback-only HTTP; never invokes a model."""
    application = _application(args)
    try:
        service = application.diagnostics
        if args.diagnostics_action == 'list':
            value: Any = service.list(args.book_id)
        elif args.diagnostics_action == 'show':
            value = service.read(args.book_id, args.call_id)
            if getattr(args, 'decode_body', False) and isinstance(value, Mapping):
                body = value.get('body')
                if isinstance(body, str):
                    try:
                        parsed_body = json.loads(body)
                    except json.JSONDecodeError:
                        parsed_body = None
                    else:
                        if isinstance(parsed_body, (dict, list)):
                            value = {**value, 'body_parsed': parsed_body}
        elif args.diagnostics_action == 'summary':
            value = service.summary(args.book_id)
            if not getattr(args, 'json_output', False) and not getattr(args, 'pretty', False):
                _print_diagnostics_summary(value)
                return 0
        else:
            vacuum = bool(getattr(args, 'vacuum', False))
            if vacuum:
                size_fn = getattr(
                    getattr(application, 'unit_of_work', None),
                    'database_size_bytes',
                    None,
                )
                bytes_before = int(size_fn()) if callable(size_fn) else None
                purged = service.purge(args.book_id, call_id=args.call_id, vacuum=True)
                bytes_after = int(size_fn()) if callable(size_fn) else None
                value = dict(purged=purged, vacuumed=True)
                if bytes_before is not None and bytes_after is not None:
                    value.update(
                        bytes_before=bytes_before,
                        bytes_after=bytes_after,
                        saved_bytes=bytes_before - bytes_after,
                    )
            else:
                value = dict(purged=service.purge(args.book_id, call_id=args.call_id))
        if getattr(args, 'pretty', False):
            print(json.dumps(value, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(value, ensure_ascii=False))
        return 0
    finally:
        asyncio.run(application.aclose())


def _format_form_suffix(form_key: str | None, form_label: str | None) -> str:
    if not form_key:
        return ""
    if form_label and form_label != form_key:
        return f" [form: {form_label} ({form_key})]"
    return f" [form: {form_key}]"


def _print_visual_parts(parts: Sequence[Any], *, indent: str) -> None:
    for part in parts:
        origin_label = (
            part.origin
            if part.origin in {"source_fact", "design_assumption"}
            else (part.origin or "unknown")
        )
        slots = "+".join(part.slots)
        line = f"{indent}* [{origin_label}] ({slots}) {part.description_en}"
        if part.origin == "design_assumption" and part.assumption_ru:
            line += f" — допущение: {part.assumption_ru}"
        print(line)
        for src in part.sources:
            loc = src.block_id or src.fact_id
            if src.start is not None and src.end is not None and src.block_id:
                loc = f"{src.block_id}:{src.start}-{src.end}"
            if src.quote:
                print(f'{indent}  source [{src.fact_id} @ {loc}]: "{src.quote}"')
            else:
                print(f"{indent}  source [{src.fact_id} @ {loc}]")


def _print_illustration_view(view: Any, *, as_json: bool) -> None:
    dto = IllustrationViewResponse.of_view(view)
    if as_json:
        print(json.dumps(dto.model_dump(mode="json"), ensure_ascii=False))
        return
    print(f"Book: {dto.book_id}")
    print(f"State: {dto.state}")
    if dto.reason_code:
        print(f"Reason: {dto.reason_code}")
    print(f"Revision: {dto.settings_revision}")
    print(f"Enabled: {dto.enabled}")
    print(f"Style: {dto.settings.style}")
    if dto.active_generation_id:
        print(f"Active generation: {dto.active_generation_id}")
    print(
        f"Source chapters: {dto.source_progress.ready_chapters}/{dto.source_progress.expected_chapters}"
    )
    if dto.selected_chapter is not None:
        ch = dto.selected_chapter
        print(f"Chapter: {ch.section_id} ({ch.state})")
        if ch.zero_reason_ru:
            print(f"Zero reason: {ch.zero_reason_ru}")
        for moment in ch.moments:
            print(f"- {moment.title_ru}: {moment.prompt_en}")
            for char in moment.character_descriptions:
                if char.form_key or char.visual_anchor_en or char.parts:
                    form_suffix = _format_form_suffix(char.form_key, char.form_label)
                    anchor = char.visual_anchor_en or char.description_en
                    print(f"  Character: {char.name_ru}{form_suffix} — {anchor}")
                    _print_visual_parts(char.parts, indent="    ")


def _illustrations_settings(args: argparse.Namespace) -> int:
    application = _application(args)

    async def execute() -> int:
        try:
            current = application.illustrations.get(args.book_id)
            with application.unit_of_work.read_transaction() as tx:
                head = tx.illustrations.get_head(args.book_id)
                existing_policy = head.effective_settings.policy
            enabled = current.settings.enabled if args.enabled is None else bool(args.enabled)
            max_per = (
                current.settings.max_per_chapter
                if args.max_per_chapter is None
                else args.max_per_chapter
            )
            def _resolve_model_arg(current_value: str | None, raw_arg: str | None) -> str | None:
                if raw_arg is None:
                    return current_value
                return None if raw_arg == "" else normalize_model_name(raw_arg)

            model_ref = _resolve_model_arg(current.settings.model_reference, args.model_reference)
            model_prompts = _resolve_model_arg(current.settings.model_prompts, args.model_prompts)
            stage_models = {
                field_name: _resolve_model_arg(
                    getattr(current.settings, field_name),
                    getattr(args, field_name),
                )
                for field_name in ILLUSTRATION_STAGE_MODEL_FIELDS
            }
            style = current.settings.style if args.style is None else args.style
            new_settings = IllustrationSettings(
                enabled=enabled,
                max_per_chapter=max_per,
                style=style,
                model_reference=model_ref,
                model_prompts=model_prompts,
                policy=existing_policy,
                **stage_models,
            )
            application.illustrations.save_settings(
                args.book_id,
                expected_revision=args.expected_revision,
                settings=new_settings,
            )
            view = application.illustrations.get(args.book_id)
            _print_illustration_view(view, as_json=args.json_output)
            return 0
        finally:
            await application.aclose()

    return asyncio.run(execute())


def _illustrations_prepare(args: argparse.Namespace) -> int:
    application = _application(args)

    async def execute() -> int:
        try:
            expected_rev = args.expected_revision
            expected_gen = args.expected_generation_id
            if expected_rev is None or (args.force_new_generation and expected_gen is None):
                current = application.illustrations.get(args.book_id)
                if expected_rev is None:
                    expected_rev = current.settings_revision
                if args.force_new_generation and expected_gen is None:
                    expected_gen = current.active_generation_id
            view = await application.illustrations.prepare(
                args.book_id,
                expected_revision=expected_rev,
                expected_generation_id=expected_gen,
                section_id=args.section_id,
                force_new_generation=bool(args.force_new_generation),
            )
            _warn_if_book_paused(application.unit_of_work, args.book_id)
            _print_illustration_view(view, as_json=args.json_output)
            return 0
        finally:
            await application.aclose()

    return asyncio.run(execute())


def _illustrations_retry(args: argparse.Namespace) -> int:
    application = _application(args)

    async def execute() -> int:
        try:
            expected_rev = args.expected_revision
            if expected_rev is None:
                expected_rev = application.illustrations.get(args.book_id).settings_revision
            view = await application.illustrations.retry(
                args.book_id,
                expected_revision=expected_rev,
                expected_generation_id=args.expected_generation_id,
                section_id=args.section_id,
            )
            _warn_if_book_paused(application.unit_of_work, args.book_id)
            _print_illustration_view(view, as_json=args.json_output)
            return 0
        finally:
            await application.aclose()

    return asyncio.run(execute())


def _illustrations_status(args: argparse.Namespace) -> int:
    if args.offset < 0 or args.limit < 1 or args.limit > 50:
        raise IllustrationValidationError(
            IllustrationReasonCode.INVALID_REQUEST,
            "допустимы offset >= 0 и 1 <= limit <= 50",
        )
    application = _application(args)

    async def execute() -> int:
        try:
            view = application.illustrations.get(
                args.book_id,
                offset=args.offset,
                limit=args.limit,
                generation_id=args.generation_id,
            )
            _print_illustration_view(view, as_json=args.json_output)
            return 0
        finally:
            await application.aclose()

    return asyncio.run(execute())


def _illustrations_show(args: argparse.Namespace) -> int:
    application = _application(args)

    async def execute() -> int:
        try:
            view = application.illustrations.get(
                args.book_id,
                section_id=args.section_id,
                generation_id=args.generation_id,
            )
            _print_illustration_view(view, as_json=args.json_output)
            return 0
        finally:
            await application.aclose()

    return asyncio.run(execute())


def _illustrations_registry(args: argparse.Namespace) -> int:
    if args.offset < 0 or args.limit < 1 or args.limit > 100:
        raise IllustrationValidationError(
            IllustrationReasonCode.INVALID_REQUEST,
            "допустимы offset >= 0 и 1 <= limit <= 100",
        )
    application = _application(args)

    async def execute() -> int:
        try:
            kind = IllustrationRegistryKind(args.kind) if args.kind is not None else None
            reg = application.illustrations.get_registry(
                args.book_id,
                generation_id=args.generation_id,
                entity_id=args.entity_id,
                kind=kind,
                offset=args.offset,
                limit=args.limit,
            )
            dto = IllustrationRegistryResponse.of_view(reg)
            if args.json_output:
                print(json.dumps(dto.model_dump(mode="json"), ensure_ascii=False))
            else:
                print(f"Book: {dto.book_id}")
                print(f"Items: {len(dto.items)}/{dto.pagination.total}")
                for item in dto.items:
                    form_suffix = _format_form_suffix(item.form_key, item.form_label)
                    print(f"- [{item.kind}] {item.item_key}{form_suffix}: {item.summary_ru}")
                    if item.visual_anchor_en:
                        print(f"  Anchor: {item.visual_anchor_en}")
                    if item.parts:
                        _print_visual_parts(item.parts, indent="  ")
            return 0
        finally:
            await application.aclose()

    return asyncio.run(execute())


def _expand_cli_path(raw: str) -> str:
    return str(Path(raw).expanduser()) if raw.strip() else raw


def _illustrations_embed(args: argparse.Namespace) -> int:
    application = _application(args)
    try:
        result = application.embed_illustrations(
            EmbedIllustrationsCommand(
                book_id=args.book_id,
                epub_path=_expand_cli_path(args.epub),
                manifest_path=_expand_cli_path(args.manifest),
                output_path=(
                    _expand_cli_path(args.output) if args.output is not None else None
                ),
                allowed_root=(
                    _expand_cli_path(args.allowed_root)
                    if args.allowed_root is not None
                    else None
                ),
                style=args.style,
                max_image_dimension=args.max_dimension,
                jpeg_quality=args.jpeg_quality,
                optimize_images=not args.no_optimize,
            )
        )
        for warning in result.optimization_warnings:
            print(f"Warning: {warning}", file=sys.stderr)
        if args.json_output:
            payload = {
                "book_id": args.book_id,
                "epub_path": result.epub_path,
                "style": result.style,
                "images_embedded": result.images_embedded,
                "original_image_bytes": result.original_image_bytes,
                "embedded_image_bytes": result.embedded_image_bytes,
                "embedded": [
                    {
                        "moment_id": item.moment_id,
                        "section_id": item.section_id,
                        "chapter_zip_path": item.chapter_zip_path,
                        "image_zip_path": item.image_zip_path,
                        "manifest_id": item.manifest_id,
                        "media_type": item.media_type,
                        "match_strategy": item.match_strategy,
                        "optimization_backend": item.optimization_backend,
                        "original_bytes": item.original_bytes,
                        "embedded_bytes": item.embedded_bytes,
                        "width": item.width,
                        "height": item.height,
                    }
                    for item in result.embedded
                ],
                "failed_embeds": [
                    {
                        "moment_id": item.moment_id,
                        "section_id": item.section_id,
                        "error": item.error,
                    }
                    for item in result.failed_embeds
                ],
                "optimization_warnings": list(result.optimization_warnings),
                "css_updated": result.css_updated,
            }
            print(json.dumps(payload, ensure_ascii=False))
            return 0
        print(f"Book: {args.book_id}")
        print(f"EPUB: {result.epub_path}")
        print(f"Style: {result.style}")
        print(f"Images embedded: {result.images_embedded}")
        print(f"Failed embeds: {len(result.failed_embeds)}")
        print(f"Original image bytes: {result.original_image_bytes}")
        print(f"Embedded image bytes: {result.embedded_image_bytes}")
        print(f"CSS updated: {result.css_updated}")
        for failed in result.failed_embeds:
            print(f"- Failed {failed.moment_id} ({failed.section_id}): {failed.error}")
        return 0
    finally:
        asyncio.run(application.aclose())


def _maintenance_compact(args: argparse.Namespace) -> int:
    application = _application(args)
    try:
        result = application.diagnostics.compact(book_id=args.book_id)
        if getattr(args, "json_output", False):
            print(json.dumps(result, ensure_ascii=False))
            return 0
        compacted = result.get("compacted_book_ids") or ()
        skipped = result.get("skipped_books") or ()
        print(f"Compacted books: {', '.join(compacted) if compacted else 'none'}")
        if skipped:
            print(f"Skipped books: {len(skipped)}")
            for item in skipped:
                print(f"- {item.get('book_id')}: {item.get('reason')}")
        print(f"Purged LLM bodies: {result.get('purged_llm_bodies', 0)}")
        print(
            "Compacted correction bindings: "
            f"requests={result.get('compacted_request_bindings', 0)}, "
            f"groups={result.get('compacted_group_bindings', 0)}"
        )
        print(
            "Compacted illustration summaries: "
            f"{result.get('compacted_illustration_summaries', 0)}"
        )
        print(f"Re-encoded UTF-8 JSON rows: {result.get('reencoded_utf8_rows', 0)}")
        print(
            f"Database size: {result.get('bytes_before', 0)} -> "
            f"{result.get('bytes_after', 0)} bytes "
            f"(saved {result.get('saved_bytes', 0)} bytes)"
        )
        return 0
    finally:
        asyncio.run(application.aclose())


def _application(args: argparse.Namespace, *, bridge_api_key: str | None = None):
    """Assemble application based on CLI settings."""
    settings = load_settings(config_path=args.config)
    reader_level = getattr(args, "reader_level", None)
    if reader_level is not None:
        settings = replace(
            settings,
            reading=replace(settings.reading, reader_level=reader_level),
        )
    if bridge_api_key is not None:
        return build_application(settings=settings, bridge_api_key=bridge_api_key)
    return build_application(settings=settings)


__all__ = ["main"]
