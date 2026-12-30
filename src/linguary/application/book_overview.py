"""Reading book status for UI: overview card, progress, plan, and warnings.

Web UI and CLI present identical state views (PRD § 18, § 21.1, § 21.4): processed block count,
treatment distribution, currently running chapters, remaining time estimates, failed tasks,
and import/processing warnings. Computed from tasks, saved treatment plans, block results,
and LLM call logs — querying persisted storage rather than runtime process memory.

The module queries through ports without mutating state. It resides in the application layer
rather than routes: computing progress is an application policy that must not be repeated across views.
"""

from __future__ import annotations

import math
import statistics
from decimal import Decimal
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from linguary.application.context_builder import textual_blocks
from linguary.application.errors import ApplicationError
from linguary.application.layout.book import (
    ChapterLayout,
    build_book_layout,
    build_layout_inputs,
)
from linguary.application.layout.ipa_reference import IpaSymbol
from linguary.application.ports.persistence import BookRecord, UnitOfWork
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BookImportWarning,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    DomainError,
    ErrorType,
    LLMCallLog,
    LLMCallStage,
    ProcessingTask,
    ResultWarning,
    TaskStatus,
    TaskType,
)
from linguary.domain.llm_log import TokenPricing, TokenUsage


class BookNotFoundError(ApplicationError):
    """Book with specified ID does not exist in storage."""


class ProcessingPlanUnavailableError(ApplicationError):
    """Processing plan is not yet available: no chapters have been analyzed."""


class ResultBlockNotFoundError(ApplicationError):
    """Requested block not found in the book's canonical document."""


#: Task types whose chapter is displayed as active/current (PRD § 21.4).
#: Import and export are book-level tasks without a specific chapter.
_CHAPTER_TASK_TYPES = (
    TaskType.ANALYZE_CHAPTER,
    TaskType.PROCESS_TRANSLATION_UNIT,
    TaskType.CHAPTER_CORRECTION,
)

#: Stage for which time is estimated based on book status, and its associated task type.
#: Single block regeneration is an ad-hoc action and does not need time estimation.
_ESTIMATED_STAGES: Mapping[BookStatus, tuple[LLMCallStage, TaskType]] = {
    BookStatus.ANALYZING: (LLMCallStage.CHAPTER_ANALYSIS, TaskType.ANALYZE_CHAPTER),
    BookStatus.PROCESSING: (
        LLMCallStage.TRANSLATION_UNIT,
        TaskType.PROCESS_TRANSLATION_UNIT,
    ),
}

#: Seconds per minute: request rate limit is configured in requests per minute.
_SECONDS_PER_MINUTE = 60.0

#: Stopped translation roots the reader may restart explicitly.
_RESTARTABLE_STOP_REASONS = frozenset({
    'limit',
    'scope_limit',
    'unknown_outcome',
    'interrupted',
    'unsafe_partition',
    'output_truncated',
    'context_capacity',
    'provider_refusal',
})

#: Tasks whose ordinary retry must also pass the recovery guards.
_RECOVERY_RETRY_TASKS = frozenset({
    TaskType.PROCESS_TRANSLATION_UNIT,
    TaskType.REGENERATE_BLOCK,
    TaskType.CHAPTER_CORRECTION,
})


@dataclass(frozen=True, slots=True)
class TaskFailure:
    """Failed book task along with user-actionable retry status (PRD § 16)."""

    task_id: str
    task_type: TaskType
    scope_id: str
    error_type: ErrorType
    message: str
    detail: str | None
    attempts: int
    is_retryable: bool
    requires_unknown_acknowledgement: bool = False


@dataclass(frozen=True, slots=True)
class RunningChapter:
    """Chapter whose task is currently executing."""

    chapter_number: int
    title: str


@dataclass(frozen=True, slots=True)
class RemainingTime:
    """Coarse estimate of time remaining for the current book processing stage.

    `seconds` is empty until the stage completes at least one model call: without measurements,
    it is cleaner to indicate that estimates will appear later rather than fabricate numbers.
    """

    stage: LLMCallStage
    seconds: int | None = None

    @property
    def is_known(self) -> bool:
        """Whether sufficient data exists for estimation."""
        return self.seconds is not None


@dataclass(frozen=True, slots=True)
class BookProgress:
    """Book processing progress in terms of the processing screen (PRD § 21.4)."""

    total_sections: int = 0
    analyzed_sections: int = 0
    total_blocks: int = 0
    planned_blocks: int = 0
    processed_blocks: int = 0
    treatment_counts: Mapping[BlockTreatment, int] = field(default_factory=dict)
    running_chapters: tuple[RunningChapter, ...] = ()
    remaining_time: RemainingTime | None = None
    failures: tuple[TaskFailure, ...] = ()
    pending_tasks: int = 0
    running_tasks: int = 0

    @property
    def current_chapter(self) -> int | None:
        """Chapter number of the first active chapter."""
        return self.running_chapters[0].chapter_number if self.running_chapters else None

    @property
    def current_chapter_title(self) -> str | None:
        """Title of the first active chapter."""
        return self.running_chapters[0].title if self.running_chapters else None

    @property
    def percent_complete(self) -> int:
        """Percentage of planned blocks processed, rounded to integer.

        A book without a plan is considered unprocessed rather than complete:
        the plan emerges during analysis, and before then there is nothing to process.
        """
        if self.planned_blocks <= 0:
            return 0
        return round(100 * self.processed_blocks / self.planned_blocks)


@dataclass(frozen=True, slots=True)
class BookOverview:
    """Book card: status, progress, treatment counters, and errors (API-01)."""

    book: BookRecord
    progress: BookProgress
    warning_count: int = 0
    import_warnings: tuple[BookImportWarning, ...] = ()
    result_warnings: tuple[ResultWarningEntry, ...] = ()
    conditions: Mapping = field(default_factory=dict)
    reproducibility: str = 'unknown'
    recovery: Mapping = field(default_factory=dict)
    quality_review: Mapping = field(default_factory=lambda: {'state': 'not-requested'})
    epub_ready: bool = False
    ordinary_cost: Mapping = field(default_factory=dict)
    pending_corrections: int = 0
    correction_mode: str | None = None
    correction_mode_source: str | None = None
    correction_skipped_reason: str | None = None
    pause_requested: bool = False
    is_paused: bool = False
    stage_estimate: Mapping[str, object] = field(default_factory=dict)
    _document: CanonicalDocument | None = field(default=None, repr=False, compare=False)
    _tasks: tuple[ProcessingTask, ...] | None = field(default=None, repr=False, compare=False)
    _calls: tuple[LLMCallLog, ...] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class PlanBlockSummary:
    """A single chapter block with its assigned treatment mode."""

    block: DocumentBlock
    treatment: BlockTreatment | None


@dataclass(frozen=True, slots=True)
class ChapterPlanSummary:
    """Treatment plan summary for a single chapter (PRD § 21, UX notes)."""

    section_id: str
    chapter_number: int
    title: str
    coverage_status: CoverageStatus
    textual_blocks: int
    treatment_counts: Mapping[BlockTreatment, int]
    blocks: tuple[PlanBlockSummary, ...] = ()
    is_notes: bool = False


@dataclass(frozen=True, slots=True)
class ProcessingPlanSummary:
    """Diagnostic summary of book processing plan broken down by chapter."""

    chapters: tuple[ChapterPlanSummary, ...]
    treatment_counts: Mapping[BlockTreatment, int]
    analyzed_sections: int
    total_sections: int

    @property
    def is_complete(self) -> bool:
        """Whether all chapters are analyzed and their plans are complete."""
        return self.analyzed_sections == self.total_sections and all(
            chapter.coverage_status is CoverageStatus.COMPLETE
            for chapter in self.chapters
        )


@dataclass(frozen=True, slots=True)
class ResultWarningEntry:
    """Processing result warning along with its location in the book (PRD § 15)."""

    warning: ResultWarning
    block_id: str
    section_id: str | None
    chapter_number: int | None


@dataclass(frozen=True, slots=True)
class BookWarnings:
    """Import and processing warnings for a book (PRD § 21.6)."""

    import_warnings: tuple[BookImportWarning, ...] = ()
    result_warnings: tuple[ResultWarningEntry, ...] = ()

    @property
    def total(self) -> int:
        """Total number of warnings accumulated by the book."""
        return len(self.import_warnings) + len(self.result_warnings)


@dataclass(frozen=True, slots=True)
class ResultBlockSummary:
    """Source block, planned treatment, and persisted processing result."""

    block: DocumentBlock
    chapter_number: int
    treatment: BlockTreatment | None = None
    result: BlockProcessingResult | None = None
    correction_candidates: tuple[Mapping, ...] = ()
    show_ipa_variant: bool = True


@dataclass(frozen=True, slots=True)
class BeforeYouReadSummary:
    """Chapter preparation after applying its existing reader presentation policy."""

    expression: str
    explanation: str


@dataclass(frozen=True, slots=True)
class ResultChapterSummary:
    """Result chapter with blocks in reading order."""

    section_id: str
    chapter_number: int
    title: str
    blocks: tuple[ResultBlockSummary, ...] = ()
    is_notes: bool = False
    before_you_read: tuple[BeforeYouReadSummary, ...] = ()
    support_coverage: str = 'not_evaluated'
    unresolved_count: int = 0
    layout: ChapterLayout | None = None


@dataclass(frozen=True, slots=True)
class BookResultSummary:
    """Book result grouped by chapter along with warnings and export status."""

    book: BookRecord
    chapters: tuple[ResultChapterSummary, ...] = ()
    warnings: BookWarnings = field(default_factory=BookWarnings)
    conditions: Mapping = field(default_factory=dict)
    reproducibility: str = 'unknown'
    recovery: Mapping = field(default_factory=dict)
    quality_review: Mapping = field(default_factory=lambda: {'state': 'not-requested'})
    epub_ready: bool = False
    ordinary_cost: Mapping = field(default_factory=dict)
    tasks: tuple[ProcessingTask, ...] = ()
    pending_corrections: int = 0
    correction_mode: str | None = None
    correction_mode_source: str | None = None
    correction_skipped_reason: str | None = None
    pause_requested: bool = False
    is_paused: bool = False
    reading_support: Mapping = field(default_factory=dict)
    prior_pronunciation_hints: Mapping[tuple[str, str, str], str] = field(default_factory=dict)
    legend: tuple[str, ...] = ()
    ipa_key: tuple[IpaSymbol, ...] = ()


def _read_transaction(unit_of_work: UnitOfWork):
    """Open a read-only transaction when supported by the unit of work."""
    return getattr(unit_of_work, "read_transaction", unit_of_work.transaction)()


def _chapter_for_blocks(block_sections, ordered_blocks):
    """Section id and title when every ordered block belongs to one chapter."""
    if not ordered_blocks:
        return None, None
    sections = []
    for block_id in ordered_blocks:
        section = block_sections.get(block_id)
        if section is None:
            return None, None
        sections.append(section)
    first = sections[0]
    if any(section.id != first.id for section in sections):
        return None, None
    return first.id, first.title


def _quality_projection(transaction, book, document, analyses, run, tasks, *, stored_results=None, stored_calls=None, result_block_ids=None, preload=None, configured_correction_mode: str | None = None):
    """Current technical coverage and optional review, without accepting or scheduling work."""
    from linguary.application.use_cases.quality_review import quality_review_state
    from linguary.application.use_cases.export_book import _ensure_ready, _validate_content_plans, ExportBookError
    from linguary.application.retry_policy import ResultValidationError
    from linguary.application.translation_policy import require_policy
    from linguary.domain.book_conditions import thaw
    conditions = transaction.work.latest_conditions(book.id)
    summary = dict(conditions_id=None, revision=None, reader_level=None, english_help=None, profile=None, models={}, state='unknown', name_translation_state='not_saved', name_translation_policy=None,
        source_language=book.source_language, staged_analysis=False, pronunciation_help_enabled=False, pronunciation_variant=None, seed_first_chapter=False, sequential_analysis=True)
    if conditions is not None:
        policy = conditions.payload.get('name_translation_policy')
        summary.update(conditions_id=conditions.id, revision=conditions.revision,
            reader_level=conditions.payload.get('reader_level'), english_help=conditions.payload.get('english_help'), profile=conditions.payload.get('profile'),
            models=thaw(conditions.payload.get('models', {})), state='saved',
            staged_analysis=conditions.payload.get('staged_analysis', False),
            name_translation_state='configured' if policy is not None else 'not_saved',
            name_translation_policy=thaw(policy) if policy is not None else None,
            pronunciation_help_enabled=conditions.pronunciation_help_enabled,
            pronunciation_variant=conditions.pronunciation_variant,
            seed_first_chapter=bool((conditions.payload.get('checks') or {}).get('seed_first_chapter', False)),
            sequential_analysis=bool((conditions.payload.get('checks') or {}).get('sequential_analysis', True)))
    results = stored_results
    if result_block_ids is not None:
        result_ids = set(result_block_ids)
    elif results is not None:
        result_ids = {result.block_id for result in results}
    elif run is None:
        result_ids = set()
    else:
        block_ids_for_run = getattr(transaction.results, "block_ids_for_run", None)
        if block_ids_for_run is not None:
            result_ids = set(block_ids_for_run(run.id))
        else:
            results = transaction.results.list_for_run(run.id)
            result_ids = {result.block_id for result in results}
    textual = {block.id for section in document.sections for block in textual_blocks(section)} if document else set()
    roots = (
        ()
        if run is None
        else tuple(
            root
            for root in transaction.work.list_roots(book.id, run_id=run.id)
            if getattr(root, "superseded_by", None) is None
        )
    )
    root_summaries = []
    durable_coverage = set()
    if roots:
        root_ids = tuple(root.id for root in roots)
        list_scopes_for_roots = getattr(transaction.work, "list_scopes_for_roots", None)
        scopes_by_root = (
            list_scopes_for_roots(root_ids)
            if list_scopes_for_roots is not None
            else {root.id: transaction.work.list_scopes(root.id) for root in roots}
        )
        list_attempts_for_roots = getattr(transaction.work, "list_attempts_for_roots", None)
        attempts_by_root = (
            list_attempts_for_roots(root_ids)
            if list_attempts_for_roots is not None
            else {root.id: transaction.work.list_root_attempts(root.id) for root in roots}
        )
        result_bindings_fn = getattr(transaction.work, "result_bindings", None)
        bindings = result_bindings_fn(run.id) if result_bindings_fn is not None else None
        attempts_by_id = {
            attempt.id: attempt
            for attempts in attempts_by_root.values()
            for attempt in attempts
        }
    else:
        scopes_by_root = {}
        attempts_by_root = {}
        bindings = None
        attempts_by_id = {}
    if preload is not None:
        preload["conditions"] = conditions
        preload["roots_by_id"] = {root.id: root for root in roots}
        preload["scopes_by_root"] = scopes_by_root
        preload["attempts_by_root"] = attempts_by_root
    block_sections = {}
    if document is not None:
        for section in document.ordered_sections:
            for block in section.ordered_blocks:
                block_sections[block.id] = section
    blocking_roots_complete = True
    for root in roots:
        scopes = scopes_by_root.get(root.id, ())
        attempts = attempts_by_root.get(root.id, ())
        # A live `sent` call is still in flight. It is not an unknown outcome.
        has_unknown_outcome = root.reason in ('unknown_outcome', 'interrupted') or any(
            attempt.state == 'unknown' for attempt in attempts
        )
        in_flight = any(attempt.state == 'sent' for attempt in attempts)
        attempt_unknown = any(attempt.state == 'unknown' for attempt in attempts)
        current = conditions is not None and root.conditions_id == conditions.id
        scope_counts = {
            scope.id: sum(
                attempt.scope_id == scope.id and attempt.state != 'cancelled'
                for attempt in attempts
            )
            for scope in scopes
        }
        retryable = any(scope.status == 'pending' and scope_counts[scope.id] < root.manifest['policy']['max_scope_calls']
            for scope in scopes)
        busy = any(scope.status == 'claimed' for scope in scopes)
        covered = set(root.manifest.get('historical_coverage', ()))
        for scope in scopes:
            if scope.status == 'accepted':
                covered.update(scope.ordered_blocks)
        covered.intersection_update(result_ids)
        covered.intersection_update(root.manifest['ordered_blocks'])
        if not current:
            covered.clear()
        durable_coverage.update(covered)
        limit = root.manifest['policy']['max_calls'] + root.extra_calls
        try:
            complete = transaction.work.root_coverage_complete(
                root.id,
                update_state=False,
                root=root,
                scopes=scopes,
                bindings=bindings,
                attempts_by_id=attempts_by_id,
                present_blocks=result_ids,
                conditions=conditions,
                run=run,
            )
        except TypeError:
            complete = transaction.work.root_coverage_complete(root.id, update_state=False)
        ordered_blocks = root.manifest['ordered_blocks']
        section_id, chapter_title = _chapter_for_blocks(block_sections, ordered_blocks)
        policy_ok = True
        try:
            require_policy(getattr(root, 'policy_version', None))
        except Exception:
            policy_ok = False
        stopped_restartable = root.status == 'stopped' and (
            root.reason in _RESTARTABLE_STOP_REASONS or has_unknown_outcome
        )
        can_restart = bool(
            current
            and not busy
            and not complete
            and getattr(root, 'superseded_by', None) is None
            and getattr(root, 'operation_kind', 'translation') == 'translation'
            and policy_ok
            and ordered_blocks
            and len(covered) < len(ordered_blocks)
            and (root.status in ('pending', 'running') or stopped_restartable)
        )
        if not current:
            projected_reason = 'conditions_unavailable'
        elif attempt_unknown and root.reason not in ('unknown_outcome', 'interrupted'):
            projected_reason = 'unknown'
        else:
            projected_reason = root.reason
        is_stopped_regeneration = (
            getattr(root, 'operation_kind', 'translation') == 'regeneration'
            and getattr(root, 'status', None) == 'stopped'
        )
        if not is_stopped_regeneration and not complete:
            blocking_roots_complete = False
        root_summaries.append(dict(root_id=root.id, generation=root.generation,
            covered=len(covered), total=len(ordered_blocks), calls_used=root.calls_used,
            limit=limit, reason=projected_reason, status=root.status,
            section_id=section_id, chapter_title=chapter_title,
            has_unknown_outcome=has_unknown_outcome, in_flight=in_flight,
            can_retry=bool(current and not has_unknown_outcome and not in_flight and not busy and retryable
                and root.calls_used < limit and root.status in ('pending', 'running')),
            can_extend=bool(current and not has_unknown_outcome and not in_flight and not busy and retryable
                and root.status == 'stopped' and root.reason == 'limit'),
            can_restart=can_restart, complete=complete))
    recovery_reason = (
        next(
            (
                item['reason']
                for item in root_summaries
                if item['reason'] in ('unknown', 'unknown_outcome', 'interrupted')
            ),
            None,
        )
        or next(
            (
                item['reason']
                for item in root_summaries
                if item['has_unknown_outcome'] and item['reason']
            ),
            None,
        )
        or next((item['reason'] for item in root_summaries if item['reason']), None)
    )
    recovery = dict(covered=len(durable_coverage) if roots else len(result_ids & textual), total=len(textual),
        calls_used=sum(int(item['calls_used']) for item in root_summaries),
        limit=sum(int(item['limit']) for item in root_summaries),
        reason=recovery_reason,
        can_retry=any(item['can_retry'] for item in root_summaries),
        can_extend=any(item['can_extend'] for item in root_summaries),
        can_restart=any(item['can_restart'] for item in root_summaries), roots=root_summaries)
    epub_ready = bool(document and document.sections and run is not None and textual <= result_ids
        and blocking_roots_complete)
    if epub_ready:
        try:
            from linguary.application.correction import correction_coverage_complete
            _ensure_ready(book, tasks)
            if results is None:
                results = transaction.results.list_for_run(run.id)
            try:
                coverage_complete = correction_coverage_complete(
                    transaction,
                    book.id,
                    document=document,
                    analyses=analyses,
                    run=run,
                    conditions=conditions,
                    result_bindings=bindings,
                    run_results=results,
                )
            except TypeError:
                coverage_complete = correction_coverage_complete(transaction, book.id)
            if not coverage_complete:
                epub_ready = False
            else:
                _validate_content_plans(
                    document,
                    analyses,
                    results,
                    english_help=bool(conditions and conditions.payload.get("english_help")),
                    validators_version=1 if conditions is None else conditions.payload['versions']['validators'],
                    reader_level=None if conditions is None else conditions.payload.get('reader_level'),
                )
        except (ExportBookError, ResultValidationError, DomainError):
            epub_ready = False
    calls = (
        transaction.llm_calls.list_for_book(book.id)
        if stored_calls is None
        else stored_calls
    )
    ordinary = [
        call
        for call in calls
        if call.stage
        not in {
            LLMCallStage.QUALITY_REVIEW,
            LLMCallStage.ILLUSTRATION_REFERENCE,
            LLMCallStage.ILLUSTRATION_CHAPTER,
        }
    ]
    known_cost = sum((call.cost for call in ordinary if call.cost is not None), Decimal('0'))
    regeneration_cost = sum((call.cost for call in ordinary if call.cost is not None
        and call.stage == LLMCallStage.BLOCK_REGENERATION), Decimal('0'))
    ordinary_cost = dict(currency='USD', known_spent_usd=str(known_cost),
        unknown_calls=sum(call.cost is None for call in ordinary), regeneration_spent_usd=str(regeneration_cost),
        regeneration_unknown_calls=sum(call.cost is None for call in ordinary if call.stage == LLMCallStage.BLOCK_REGENERATION),
        analysis=_analysis_call_statistics(ordinary))
    get_binding = getattr(transaction.work, 'get_binding', None)
    run_binding = None if run is None or not callable(get_binding) else get_binding('run', run.id)
    run_payload = run_binding.get('payload_json') if isinstance(run_binding, Mapping) else None
    raw_run_mode = (
        run_payload.get('correction_mode') if isinstance(run_payload, Mapping) else None
    )
    raw_skipped_reason = (
        run_payload.get('correction_skipped_reason') if isinstance(run_payload, Mapping) else None
    )
    conditions_checks = (
        conditions.payload.get('checks')
        if conditions is not None and isinstance(conditions.payload, Mapping)
        else None
    )
    raw_conditions_mode = (
        conditions_checks.get('correction_mode')
        if isinstance(conditions_checks, Mapping)
        else None
    )
    correction_mode: str | None = None
    correction_mode_source: str | None = None
    correction_skipped_reason: str | None = None
    if isinstance(raw_run_mode, str) and raw_run_mode.strip():
        correction_mode = raw_run_mode.strip()
        correction_mode_source = 'run'
        if isinstance(raw_skipped_reason, str) and raw_skipped_reason.strip():
            correction_skipped_reason = raw_skipped_reason.strip()
    elif isinstance(raw_conditions_mode, str) and raw_conditions_mode.strip():
        correction_mode = raw_conditions_mode.strip()
        correction_mode_source = 'conditions'
    elif isinstance(configured_correction_mode, str) and configured_correction_mode.strip():
        correction_mode = configured_correction_mode.strip()
        correction_mode_source = 'configured'
    return dict(conditions=summary, reproducibility='unknown' if conditions is None else conditions.reproducibility,
        recovery=recovery, quality_review=quality_review_state(transaction, book.id),
        epub_ready=epub_ready, ordinary_cost=ordinary_cost,
        correction_mode=correction_mode,
        correction_mode_source=correction_mode_source,
        correction_skipped_reason=correction_skipped_reason)


_ANALYSIS_STAGES = {
    'single': LLMCallStage.CHAPTER_ANALYSIS,
    'narrative': LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE,
    'pedagogical': LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL,
}


def _call_statistics(calls):
    """Count every physical attempt; unknown prices and token totals stay unknown."""
    known_cost = sum((call.cost for call in calls if call.cost is not None), Decimal('0'))
    unknown_cost = sum(call.cost is None for call in calls)
    result = dict(calls=len(calls), failed_calls=sum(not call.success for call in calls),
        cost_usd=None if unknown_cost else str(known_cost), known_spent_usd=str(known_cost),
        unknown_calls=unknown_cost)
    for name in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        values = [getattr(call.usage, name, None) for call in calls]
        result[name] = None if any(value is None for value in values) else sum(v for v in values if v is not None)
    return result


def _analysis_call_statistics(calls):
    analysis = [call for call in calls if call.stage in _ANALYSIS_STAGES.values()]
    return {**_call_statistics(analysis), 'passes': {
        kind: _call_statistics([call for call in analysis if call.stage == stage])
        for kind, stage in _ANALYSIS_STAGES.items()}}


def list_books(
    unit_of_work: UnitOfWork, *, status: BookStatus | None = None
) -> tuple[BookRecord, ...]:
    """Books ordered by addition, optionally filtered by status."""
    with _read_transaction(unit_of_work) as transaction:
        books = transaction.books.list_all()
    if status is None:
        return books
    return tuple(book for book in books if book.status is status)


def book_overview(
    unit_of_work: UnitOfWork,
    book_id: str,
    *,
    concurrency: int = 1,
    requests_per_minute: int | None = None,
    input_price_per_mtok: float | None = None,
    output_price_per_mtok: float | None = None,
    configured_correction_mode: str | None = None,
    include_warnings: bool = False,
) -> BookOverview:
    """Book card: status, progress, treatment counters, and failed tasks.

    `concurrency` and `requests_per_minute` — worker concurrency and rate limits:
    without them, remaining time estimation cannot determine how many calls run in parallel.
    """
    from linguary.domain.book_conditions import WorkStateError

    with _read_transaction(unit_of_work) as transaction:
        book = _book(transaction, book_id)
        document = transaction.documents.get(book_id)
        analyses = transaction.analyses.list_for_book(book_id)
        tasks = transaction.tasks.list_for_book(book_id)
        run = transaction.runs.active_for_book(book_id)
        processed_blocks = (
            transaction.results.count_for_run(run.id) if run is not None else 0
        )
        stored_results = None
        done_block_ids: set[str] = set()
        if run is not None:
            block_ids_for_run = getattr(transaction.results, "block_ids_for_run", None)
            if block_ids_for_run is not None:
                done_block_ids = set(block_ids_for_run(run.id))
            else:
                stored_results = transaction.results.list_for_run(run.id)
                done_block_ids = {r.block_id for r in stored_results}
        calls = transaction.llm_calls.list_for_book(book_id)
        preload: dict[str, object] = {}
        quality = _quality_projection(
            transaction,
            book,
            document,
            analyses,
            run,
            tasks,
            stored_results=stored_results,
            stored_calls=calls,
            result_block_ids=done_block_ids,
            preload=preload,
            configured_correction_mode=configured_correction_mode,
        )
        import_warnings = tuple(transaction.documents.import_warnings(book_id))
        result_warnings: tuple[ResultWarningEntry, ...] = ()
        result_warning_count = 0
        if run is not None:
            if include_warnings:
                list_warnings_for_run = getattr(
                    transaction.results, "list_warnings_for_run", None
                )
                if callable(list_warnings_for_run):
                    raw_warnings = list_warnings_for_run(run.id)
                    result_warnings = result_warning_entries(
                        document=document,
                        raw_warnings=raw_warnings,
                    )
                    result_warning_count = len(result_warnings)
                else:
                    if stored_results is None:
                        stored_results = transaction.results.list_for_run(run.id)
                    result_warnings = _warnings_of(
                        document=document,
                        import_warnings=(),
                        results=stored_results,
                    ).result_warnings
                    result_warning_count = len(result_warnings)
            else:
                count_warnings_for_run = getattr(
                    transaction.results, "count_warnings_for_run", None
                )
                if callable(count_warnings_for_run):
                    result_warning_count = count_warnings_for_run(run.id)
                else:
                    if stored_results is None:
                        stored_results = transaction.results.list_for_run(run.id)
                    result_warning_count = sum(
                        len(result.warnings) for result in stored_results
                    )
        warning_count = len(import_warnings) + result_warning_count
        is_book_paused_fn = getattr(transaction.work, "is_book_paused", None)
        pause_requested = bool(is_book_paused_fn(book_id)) if is_book_paused_fn is not None else False
        pending_corrections = 0
        if run is not None and hasattr(transaction.work, "list_correction_candidates"):
            try:
                candidates = _correction_candidates_projection(
                    transaction,
                    book_id,
                    run,
                    document=document,
                    analyses=analyses,
                    stored_results=stored_results,
                    states={"awaiting_human"},
                    analyses_complete=True,
                )
                pending_corrections = sum(c["state"] == "awaiting_human" for c in candidates)
            except WorkStateError:
                pending_corrections = 0
        progress = _progress(
            document=document,
            analyses=analyses,
            tasks=tasks,
            processed_blocks=processed_blocks,
            transaction=transaction,
            active_run=run,
            preload=preload,
        )
    is_paused = bool(
        pause_requested and not any(task.status is TaskStatus.RUNNING for task in tasks)
    )
    stage_estimate = _stage_estimate(
        status=book.status,
        document=document,
        analyses=analyses,
        tasks=tasks,
        done_block_ids=done_block_ids,
        input_price_per_mtok=input_price_per_mtok,
        output_price_per_mtok=output_price_per_mtok,
        staged_analysis=bool((quality.get("conditions") or {}).get("staged_analysis", False)),
    )
    return BookOverview(
        book=book,
        progress=replace(
            progress,
            remaining_time=_remaining_time(
                status=book.status,
                progress=progress,
                document=document,
                tasks=tasks,
                calls=calls,
                concurrency=concurrency,
                requests_per_minute=requests_per_minute,
            ),
        ),
        warning_count=warning_count,
        import_warnings=import_warnings,
        result_warnings=result_warnings,
        pending_corrections=pending_corrections,
        pause_requested=pause_requested,
        is_paused=is_paused,
        stage_estimate=stage_estimate,
        _document=document,
        _tasks=tuple(tasks),
        _calls=tuple(calls),
        **quality,
    )


def _stage_estimate(
    *,
    status: BookStatus,
    document: CanonicalDocument | None,
    analyses: Sequence[ChapterAnalysis],
    tasks: Sequence[ProcessingTask],
    done_block_ids: set[str],
    input_price_per_mtok: float | None,
    output_price_per_mtok: float | None,
    staged_analysis: bool = False,
) -> Mapping[str, object]:
    """Local pre-run or remaining-work token and cost estimate without external calls."""
    if document is None or status not in {
        BookStatus.IMPORTED,
        BookStatus.ANALYZING,
        BookStatus.GLOSSARY_REVIEW,
        BookStatus.READY_TO_PROCESS,
        BookStatus.PROCESSING,
    }:
        return {}
    if status in {BookStatus.IMPORTED, BookStatus.ANALYZING}:
        stage = LLMCallStage.CHAPTER_ANALYSIS.value
        analyzed_ids = {analysis.section_id for analysis in analyses}
        remaining_sections = [
            section
            for section in document.ordered_sections
            if section.id not in analyzed_ids
            and textual_blocks(section)
            and not getattr(
                document,
                "is_non_story_section",
                getattr(document, "is_front_matter", lambda _s: False),
            )(section)
            and not section.is_notes_only
        ]
        section_blocks = [(section, textual_blocks(section)) for section in remaining_sections]
    else:
        active_translation = any(
            task.task_type is TaskType.PROCESS_TRANSLATION_UNIT
            and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)
            for task in tasks
        )
        active_correction_scopes = {
            task.scope_id
            for task in tasks
            if task.task_type is TaskType.CHAPTER_CORRECTION
            and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)
        }
        if status is BookStatus.PROCESSING and not active_translation and active_correction_scopes:
            stage = LLMCallStage.CHAPTER_CORRECTION.value
            section_blocks = [
                (section, textual_blocks(section))
                for section in document.ordered_sections
                if section.id in active_correction_scopes and textual_blocks(section)
            ]
        else:
            stage = LLMCallStage.TRANSLATION_UNIT.value
            analyses_by_section = {analysis.section_id: analysis for analysis in analyses}
            section_blocks = []
            for section in document.ordered_sections:
                if section.id in analyses_by_section or not analyses:
                    blocks = tuple(
                        block
                        for block in textual_blocks(section)
                        if block.id not in done_block_ids
                    )
                else:
                    blocks = ()
                if blocks:
                    section_blocks.append((section, blocks))
    sections_count = len(section_blocks)
    remaining_blocks = [block for _, blocks in section_blocks for block in blocks]
    blocks_count = len(remaining_blocks)
    characters_count = sum(len(block.text) for block in remaining_blocks)
    if blocks_count > 0:
        pass_multiplier = (
            2
            if staged_analysis and status in {BookStatus.IMPORTED, BookStatus.ANALYZING}
            else 1
        )
        input_tokens = pass_multiplier * (
            sections_count * 600 + blocks_count * 40 + math.ceil(characters_count / 3.8)
        )
        output_tokens = blocks_count * 35 + math.ceil(characters_count / 3.2)
    else:
        input_tokens = 0
        output_tokens = 0
    estimated_cost_usd: str | None = None
    if input_price_per_mtok is not None and output_price_per_mtok is not None:
        pricing = TokenPricing(
            input_per_mtok=Decimal(str(input_price_per_mtok)),
            output_per_mtok=Decimal(str(output_price_per_mtok)),
        )
        cost = pricing.cost_of(
            TokenUsage(prompt_tokens=input_tokens, completion_tokens=output_tokens)
        )
        if cost is not None:
            estimated_cost_usd = f"{cost.quantize(Decimal('0.000001')):f}"
    return {
        "stage": stage,
        "sections_count": sections_count,
        "blocks_count": blocks_count,
        "characters_count": characters_count,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": estimated_cost_usd,
    }


def estimate_remaining_seconds(
    *,
    durations_ms: Sequence[int],
    completed_blocks: int,
    remaining_blocks: int,
    parallelism: int = 1,
    requests_per_minute: int | None = None,
) -> int | None:
    """Coarse estimate of remaining stage duration in seconds (QA-13).

    Median duration of model calls is multiplied by remaining calls and divided by
    effective concurrency. Remaining calls are projected through block counts:
    call/block ratio observed so far is extrapolated to remaining blocks, accounting for
    multi-block groups and chapter fragment splits. Rate limits prevent parallelism from
    compressing call intervals below `60 / requests_per_minute`. Median is used rather than
    mean so individual timeouts do not skew the entire estimate.

    Returns `None` if there is insufficient data (no successful calls or zero completed blocks).
    """
    if not durations_ms or completed_blocks <= 0:
        return None
    if remaining_blocks <= 0:
        return 0
    remaining_calls = remaining_blocks * len(durations_ms) / completed_blocks
    seconds_per_call = statistics.median(durations_ms) / 1000 / max(1, parallelism)
    if requests_per_minute is not None:
        seconds_per_call = max(
            seconds_per_call, _SECONDS_PER_MINUTE / requests_per_minute
        )
    return math.ceil(remaining_calls * seconds_per_call)


def processing_plan(unit_of_work: UnitOfWork, book_id: str) -> ProcessingPlanSummary:
    """Processing plan summary grouped by chapter.

    The plan is produced by analysis and does not exist before it: an unanalyzed book
    raises an error rather than returning an empty summary, which would look like a book
    with zero textual blocks (HTTP 409 in Web UI).
    """
    with _read_transaction(unit_of_work) as transaction:
        _book(transaction, book_id)
        document = transaction.documents.get(book_id)
        analyses = transaction.analyses.list_for_book(book_id)
    if not analyses:
        raise ProcessingPlanUnavailableError(
            f"план обработки книги {book_id} ещё не готов: главы не проанализированы"
        )
    sections = document.ordered_sections if document is not None else ()
    chapters = tuple(
        _chapter_plan(section=section, number=number, analysis=analysis)
        for number, section, analysis in _analysed_sections(sections, analyses)
    )
    return ProcessingPlanSummary(
        chapters=chapters,
        treatment_counts=_merge_counts(
            chapter.treatment_counts for chapter in chapters
        ),
        analyzed_sections=len(chapters),
        total_sections=len(sections),
    )


def book_warnings(unit_of_work: UnitOfWork, book_id: str) -> BookWarnings:
    """Import warnings and block processing result warnings for a book."""
    with _read_transaction(unit_of_work) as transaction:
        _book(transaction, book_id)
        import_warnings = tuple(transaction.documents.import_warnings(book_id))
        document = transaction.documents.get(book_id)
        run = transaction.runs.active_for_book(book_id)
        if run is None:
            return BookWarnings(import_warnings=import_warnings)
        list_warnings_for_run = getattr(
            transaction.results, "list_warnings_for_run", None
        )
        if callable(list_warnings_for_run):
            raw_warnings = list_warnings_for_run(run.id)
            return BookWarnings(
                import_warnings=import_warnings,
                result_warnings=result_warning_entries(
                    document=document,
                    raw_warnings=raw_warnings,
                ),
            )
        results = transaction.results.list_for_run(run.id)
    return _warnings_of(
        document=document, import_warnings=import_warnings, results=results
    )


def book_result(
    unit_of_work: UnitOfWork,
    book_id: str,
    *,
    include_quality: bool = True,
    block_ids: Collection[str] | None = None,
    include_chapters: bool = True,
    configured_correction_mode: str | None = None,
) -> BookResultSummary:
    """Processing results by block in stable original document order.

    Document, plan, and results are read in one transaction. The reading layout
    is projected after that transaction closes, through `build_layout_inputs`,
    because the loader opens a transaction of its own. No document, or
    `include_chapters` false, leaves `layout` unset and does not call the loader.
    """
    from linguary.domain.book_conditions import WorkStateError

    requested_set = None if block_ids is None else set(block_ids)
    prior_pronunciation_hints: dict[tuple[str, str, str], str] = {}
    with _read_transaction(unit_of_work) as transaction:
        book = _book(transaction, book_id)
        document = transaction.documents.get(book_id)
        import_warnings = (
            transaction.documents.import_warnings(book_id)
            if include_quality and include_chapters
            else ()
        )
        run = transaction.runs.active_for_book(book_id)
        tasks = transaction.tasks.list_for_book(book_id)
        is_book_paused_fn = getattr(transaction.work, "is_book_paused", None)
        pause_requested = (
            bool(is_book_paused_fn(book_id))
            if include_quality and callable(is_book_paused_fn)
            else False
        )
        if not include_chapters:
            analyses = (
                transaction.analyses.list_for_book(book_id)
                if include_quality
                else ()
            )
            stored_results: Sequence[BlockProcessingResult] = ()
            done_block_ids: set[str] | None = None
            if include_quality and run is not None:
                block_ids_for_run = getattr(transaction.results, "block_ids_for_run", None)
                if callable(block_ids_for_run):
                    done_block_ids = set(block_ids_for_run(run.id))
                else:
                    stored_results = transaction.results.list_for_run(run.id)
                    done_block_ids = {r.block_id for r in stored_results}
            quality = (
                _quality_projection(
                    transaction,
                    book,
                    document,
                    analyses,
                    run,
                    tasks,
                    stored_results=stored_results or None,
                    result_block_ids=done_block_ids,
                    configured_correction_mode=configured_correction_mode,
                )
                if include_quality
                else {}
            )
            reading_support = _saved_reading_support(transaction, run)
            try:
                candidates = (
                    _correction_candidates_projection(
                        transaction,
                        book_id,
                        run,
                        document=document,
                        analyses=analyses,
                        stored_results=stored_results or None,
                        states={"awaiting_human"},
                        analyses_complete=True,
                    )
                    if include_quality
                    else ()
                )
            except WorkStateError:
                candidates = ()
            selected_sections = ()
        elif requested_set is None:
            analyses = transaction.analyses.list_for_book(book_id)
            stored_results = (
                transaction.results.list_for_run(run.id) if run is not None else ()
            )
            quality = (
                _quality_projection(
                    transaction,
                    book,
                    document,
                    analyses,
                    run,
                    tasks,
                    stored_results=stored_results,
                    configured_correction_mode=configured_correction_mode,
                )
                if include_quality
                else {}
            )
            reading_support = _saved_reading_support(transaction, run)
            candidates = _correction_candidates_projection(
                transaction, book_id, run, document=document, analyses=analyses,
                stored_results=stored_results, analyses_complete=True,
            )
            selected_sections = (
                tuple(enumerate(document.ordered_sections, start=1))
                if document is not None
                else ()
            )
        else:
            ordered_sections: tuple[Any, ...] = document.ordered_sections if document is not None else ()
            selected_sections = tuple(
                (number, section)
                for number, section in enumerate(ordered_sections, start=1)
                if any(block.id in requested_set for block in section.ordered_blocks)
            )
            target_section_ids: set[str] = {section.id for _, section in selected_sections}
            get_for_section = getattr(transaction.analyses, "get_for_section", None)
            if get_for_section is not None and not include_quality:
                analyses = tuple(
                    analysis
                    for _, section in selected_sections
                    if (analysis := get_for_section(book_id, section.id)) is not None
                )
                projection_analyses = analyses
                projection_analyses_complete = False
            else:
                all_analyses = transaction.analyses.list_for_book(book_id)
                analyses = (
                    all_analyses
                    if include_quality
                    else tuple(a for a in all_analyses if a.section_id in target_section_ids)
                )
                projection_analyses = all_analyses
                projection_analyses_complete = True
            max_target_number = max((number for number, _ in selected_sections), default=0)
            target_block_ids_seq = tuple(
                block.id
                for _, section in selected_sections
                for block in section.ordered_blocks
            )
            target_block_ids = set(target_block_ids_seq)
            preceding_block_ids: tuple[str, ...] = tuple(
                block.id
                for number, section in enumerate(ordered_sections, start=1)
                if number < max_target_number and section.id not in target_section_ids
                for block in section.ordered_blocks
            )
            target_results_by_id: dict[str, BlockProcessingResult] = {}
            preceding_pronunciations: dict[str, Sequence] = {}
            if run is not None:
                get_many = getattr(transaction.results, "get_many", None)
                pron_for_blocks = getattr(
                    transaction.results, "pronunciation_assistances_for_blocks", None
                )
                if get_many is not None and not include_quality:
                    for offset in range(0, len(target_block_ids_seq), 500):
                        target_results_by_id.update(
                            get_many(
                                run.id,
                                target_block_ids_seq[offset : offset + 500],
                            )
                        )
                    if preceding_block_ids:
                        if callable(pron_for_blocks):
                            preceding_pronunciations = dict(
                                pron_for_blocks(run.id, preceding_block_ids)
                            )
                        else:
                            for offset in range(0, len(preceding_block_ids), 500):
                                for bid, res in get_many(
                                    run.id,
                                    preceding_block_ids[offset : offset + 500],
                                ).items():
                                    if res.block_id == bid and res.pronunciation_assistances:
                                        preceding_pronunciations[bid] = (
                                            res.pronunciation_assistances
                                        )
                else:
                    for item in transaction.results.list_for_run(run.id):
                        if item.block_id in target_block_ids:
                            target_results_by_id[item.block_id] = item
                        elif item.pronunciation_assistances:
                            preceding_pronunciations[item.block_id] = (
                                item.pronunciation_assistances
                            )
            stored_results = tuple(
                target_results_by_id[bid]
                for bid in target_block_ids_seq
                if bid in target_results_by_id
            )
            pronunciations_by_block: dict[str, Sequence] = dict(preceding_pronunciations)
            for bid, res in target_results_by_id.items():
                if res.block_id == bid and res.pronunciation_assistances:
                    pronunciations_by_block[bid] = res.pronunciation_assistances
            prior_pronunciation_hints = _prior_pronunciation_hints(
                ordered_sections=ordered_sections,
                max_target_number=max_target_number,
                target_section_ids=target_section_ids,
                pronunciations_by_block=pronunciations_by_block,
            )
            quality = (
                _quality_projection(
                    transaction,
                    book,
                    document,
                    analyses,
                    run,
                    tasks,
                    configured_correction_mode=configured_correction_mode,
                )
                if include_quality
                else {}
            )
            reading_support = _saved_reading_support(transaction, run)
            if len(selected_sections) == 1:
                candidates = _correction_candidates_projection(
                    transaction,
                    book_id,
                    run,
                    document=document,
                    analyses=projection_analyses,
                    stored_results=stored_results,
                    section_id=selected_sections[0][1].id,
                    analyses_complete=projection_analyses_complete,
                )
            elif selected_sections:
                collected_candidates = []
                for _, section in selected_sections:
                    collected_candidates.extend(
                        _correction_candidates_projection(
                            transaction,
                            book_id,
                            run,
                            document=document,
                            analyses=projection_analyses,
                            stored_results=stored_results,
                            section_id=section.id,
                            analyses_complete=projection_analyses_complete,
                        )
                    )
                candidates = tuple(collected_candidates)
            else:
                candidates = ()
    is_paused = bool(
        pause_requested
        and not any(task.status is TaskStatus.RUNNING for task in tasks)
    )
    if not include_chapters:
        reading_support["coverage_state"] = "not_evaluated"
        return BookResultSummary(
            book=book,
            tasks=tasks,
            pending_corrections=sum(c["state"] == "awaiting_human" for c in candidates),
            pause_requested=pause_requested,
            is_paused=is_paused,
            **quality,
            chapters=(),
            reading_support=reading_support,
            prior_pronunciation_hints=prior_pronunciation_hints,
            warnings=BookWarnings(),
        )
    chapter_layouts: Mapping[str, ChapterLayout] = {}
    legend: tuple[str, ...] = ()
    ipa_key: tuple[IpaSymbol, ...] = ()
    show_ipa_variant = True
    if document is not None and selected_sections:
        layout = build_book_layout(build_layout_inputs(unit_of_work, book_id))
        chapter_layouts = layout.chapters
        legend = layout.legend
        ipa_key = layout.ipa_key
        show_ipa_variant = layout.features.show_ipa_variant
    treatments = {
        item.block_id: item.treatment
        for analysis in analyses
        for item in analysis.treatment_plan.items
    }
    results = {result.block_id: result for result in stored_results}
    analyses_by_section = {analysis.section_id: analysis for analysis in analyses}
    candidates_by_block = {}
    for candidate in candidates:
        candidates_by_block.setdefault(candidate['block_id'], []).append(candidate)
    chapters = []
    if document is not None:
        for number, section in selected_sections:
            analysis = analyses_by_section.get(section.id)
            is_non_story = getattr(
                document,
                "is_non_story_section",
                getattr(document, "is_front_matter", lambda _s: False),
            )(section)
            is_notes_or_front = section.is_notes_only or is_non_story
            coverage, unresolved_count = _reading_support_coverage(analysis, section, results,
                english_help=reading_support['english_help'])
            chapters.append(ResultChapterSummary(
                section_id=section.id,
                chapter_number=number,
                title=section.title,
                is_notes=is_notes_or_front,
                before_you_read=_result_before_you_read(analysis) if not is_notes_or_front else (),
                support_coverage=coverage,
                unresolved_count=unresolved_count,
                layout=chapter_layouts.get(section.id),
                blocks=tuple(
                    ResultBlockSummary(
                        block=block,
                        chapter_number=number,
                        treatment=treatments.get(block.id),
                        result=results.get(block.id),
                        correction_candidates=tuple(candidates_by_block.get(block.id, ())),
                        show_ipa_variant=show_ipa_variant,
                    )
                    for block in section.ordered_blocks
                ),
            ))
    states = {chapter.support_coverage for chapter in chapters if not chapter.is_notes}
    reading_support['coverage_state'] = next((state for state in ('unresolved', 'not_evaluated', 'pending')
        if state in states), 'checked' if states else 'not_evaluated')
    return BookResultSummary(
        book=book,
        tasks=tasks,
        pending_corrections=sum(c['state'] == 'awaiting_human' for c in candidates),
        pause_requested=pause_requested,
        is_paused=is_paused,
        **quality,
        chapters=tuple(chapters),
        reading_support=reading_support,
        prior_pronunciation_hints=prior_pronunciation_hints,
        legend=legend,
        ipa_key=ipa_key,
        warnings=_warnings_of(
            document=document,
            import_warnings=import_warnings,
            results=stored_results,
        ),
    )


def _prior_pronunciation_hints(
    *,
    ordered_sections: Sequence[DocumentSection],
    max_target_number: int,
    target_section_ids: set[str],
    pronunciations_by_block: Mapping[str, Sequence],
) -> dict[tuple[str, str, str], str]:
    """Map `(lemma_key, variant, display_ipa_bare) -> first hint_id` from preceding non-target sections."""
    from linguary.application.pronunciation_projection import pronunciation_projection_key
    from linguary.application.validators.pronunciation import is_complete_pronunciation_form

    prior: dict[tuple[str, str, str], str] = {}
    seen_any: set[tuple[str, str, str]] = set()
    for number, section in enumerate(ordered_sections, start=1):
        if number > max_target_number:
            break
        in_target = section.id in target_section_ids
        for block in section.ordered_blocks:
            assistances = pronunciations_by_block.get(block.id)
            if not assistances:
                continue
            texts = {block.id: block.text}
            valid_items = []
            for item in assistances:
                if item.anchor.block_id != block.id:
                    continue
                try:
                    item.anchor.validate(texts)
                except DomainError:
                    continue
                if not is_complete_pronunciation_form(block.text, item.anchor.start, item.anchor.end):
                    continue
                valid_items.append(item)
            valid_items.sort(key=lambda item: (item.anchor.start, item.anchor.end))
            for item in valid_items:
                key = pronunciation_projection_key(item)
                if in_target:
                    seen_any.add(key)
                elif key not in seen_any:
                    seen_any.add(key)
                    prior[key] = item.hint_id
    return prior


def _saved_reading_support(transaction, run):
    summary = dict(reader_level=None, english_help=None)
    if run is None:
        return summary
    binding = transaction.work.get_binding('run', run.id)
    bindings = (binding,) if binding is not None else tuple(transaction.work.result_bindings(run.id).values())
    conditions_ids = {item['conditions_id'] for item in bindings if item.get('conditions_id')}
    if len(conditions_ids) != 1:
        return summary
    conditions = transaction.work.get_conditions(next(iter(conditions_ids)))
    if conditions is not None:
        summary.update(reader_level=conditions.payload.get('reader_level'),
            english_help=conditions.payload.get('english_help'))
    return summary


def _result_before_you_read(analysis):
    if analysis is None:
        return ()
    from linguary.application.analysis_merge import sanitize_before_you_read_explanation

    verified = analysis.content_plan is not None and analysis.content_plan.version == 3
    return tuple(BeforeYouReadSummary(entry.expression, entry.explanation if verified
        else sanitize_before_you_read_explanation(entry.explanation)) for entry in analysis.before_you_read)


def _reading_support_coverage(analysis, section, results, *, english_help):
    chapter_results = tuple(results[block.id] for block in textual_blocks(section) if block.id in results)
    unresolved = sum(item.kind == 'unresolved' for result in chapter_results for item in result.fragment_assistances)
    if unresolved:
        return 'unresolved', unresolved
    plan = None if analysis is None else analysis.content_plan
    if plan is None:
        return 'not_evaluated', 0
    if len(chapter_results) != len(textual_blocks(section)):
        return 'pending', 0
    covered = set()
    for result in chapter_results:
        evidence = result.content_evidence
        if evidence and evidence.plan_sha256 == plan.sha256 and evidence.version == plan.version:
            covered.update((item.difficulty_id, item.point_id) for item in evidence.evidence)
        for item in result.fragment_assistances:
            difficulty = next((d for d in plan.difficulties if d.id == item.difficulty_id
                and d.owner_block_id == result.block_id), None)
            if difficulty is not None and item.anchors == difficulty.anchors:
                covered.update((difficulty.id, point_id) for point_id in item.point_ids)
    required = {(difficulty.id, point.id) for difficulty in plan.difficulties for point in difficulty.required_points}
    if required and required <= covered:
        return 'checked', 0
    if not required and (english_help is True or all(result.content_evidence
            and result.content_evidence.plan_sha256 == plan.sha256
            and result.content_evidence.version == plan.version for result in chapter_results)):
        return 'checked', 0
    return 'not_evaluated', 0


def _correction_candidates_projection(transaction, book_id, run, *, document, analyses,
                                      stored_results=None, section_id=None, states=None,
                                      analyses_complete: bool = False):
    from linguary.application.chapter_instructions import prior_story_section_ids
    from linguary.application.correction import (
        CorrectionInputs,
        book_translation_rules_for_section,
        candidate_is_current,
    )
    from linguary.application.correction_dto import parse_correction_snapshot
    from linguary.domain.book_conditions import WorkStateError, thaw
    from linguary.domain.correction import correction_policy, is_candidate_correction_policy

    binding = None if run is None else transaction.work.get_binding('run', run.id)
    if binding is None:
        return ()
    if binding['payload_json'].get('correction_mode') == 'off':
        return ()
    policy = binding['payload_json'].get('correction', {})
    if not is_candidate_correction_policy(policy.get('policy_version')):
        return ()
    pending = transaction.work.list_correction_candidates(
        run.id,
        section_id=section_id,
        states={'awaiting_review', 'awaiting_human'} if states is None else states,
    )
    if not pending:
        return ()
    policy = correction_policy(binding['payload_json'])
    conditions = transaction.work.latest_conditions(book_id)
    if (binding['book_id'] != book_id or conditions is None
            or binding['conditions_id'] != conditions.id):
        raise WorkStateError('условия исправления больше не активны')
    if document is None:
        raise WorkStateError('книга исправления отсутствует')
    snapshot = parse_correction_snapshot(policy)
    sections_by_id = {section.id: section for section in document.ordered_sections}
    affected_section_ids = {candidate.section_id for candidate in pending}
    section_blocks_by_id = {}
    for pending_section_id in affected_section_ids:
        section = sections_by_id.get(pending_section_id)
        if section is None:
            raise WorkStateError('глава исправления отсутствует')
        section_blocks_by_id[pending_section_id] = textual_blocks(section)

    needed_block_ids = tuple(
        block.id
        for blocks in section_blocks_by_id.values()
        for block in blocks
    )
    if stored_results is not None:
        results = {result.block_id: result for result in stored_results}
    elif not needed_block_ids:
        results = {}
    else:
        get_many = getattr(transaction.results, 'get_many', None)
        list_for_section = getattr(transaction.results, 'list_for_section', None)
        if callable(get_many):
            results = {}
            for offset in range(0, len(needed_block_ids), 500):
                results.update(
                    get_many(run.id, needed_block_ids[offset : offset + 500])
                )
        elif callable(list_for_section):
            results = {
                result.block_id: result
                for sid in affected_section_ids
                for result in list_for_section(run.id, sid)
            }
        else:
            results = {
                result.block_id: result
                for result in transaction.results.list_for_run(run.id)
            }
    try:
        bindings = transaction.work.result_bindings(run.id, block_ids=needed_block_ids)
    except TypeError:
        bindings = transaction.work.result_bindings(run.id)
    generations = transaction.work.correction_input_generations(run.id)
    analyses_by_section = {analysis.section_id: analysis for analysis in analyses if analysis is not None}
    if not analyses_complete:
        missing_prior_ids = tuple(
            dict.fromkeys(
                prior_sid
                for pending_section_id in affected_section_ids
                for prior_sid in prior_story_section_ids(
                    document, sections_by_id[pending_section_id]
                )
                if prior_sid not in analyses_by_section
            )
        )
        if missing_prior_ids:
            list_for_book = getattr(transaction.analyses, "list_for_book", None)
            if callable(list_for_book):
                for loaded in list_for_book(book_id):
                    if loaded is not None:
                        analyses_by_section.setdefault(loaded.section_id, loaded)
            else:
                get_for_section = getattr(transaction.analyses, "get_for_section", None)
                if callable(get_for_section):
                    for prior_sid in missing_prior_ids:
                        loaded = get_for_section(book_id, prior_sid)
                        if loaded is not None and loaded.section_id == prior_sid:
                            analyses_by_section[prior_sid] = loaded
    sections = {}
    for pending_section_id, blocks in section_blocks_by_id.items():
        section = sections_by_id[pending_section_id]
        sections[pending_section_id] = CorrectionInputs(
            document, section, analyses_by_section.get(pending_section_id), run, conditions, snapshot,
            blocks, {block.id: results[block.id] for block in blocks if block.id in results},
            {block.id: bindings.get(block.id) for block in blocks},
            {block.id: generations.get(block.id, 0) for block in blocks},
            book_translation_rules=book_translation_rules_for_section(
                document, section, run, analyses_by_section
            ),
        )
    projected = []
    for candidate in pending:
        if not candidate_is_current(transaction, sections[candidate.section_id], candidate):
            continue
        payload = candidate.payload
        allowed = ('translated_text', 'glossary_hints', 'language_notes', 'segment_translations')
        projected.append(dict(candidate_id=candidate.candidate_id, block_id=candidate.block_id,
            state=candidate.state, proposal_sha256=candidate.proposal_sha256, input_sha256=candidate.input_sha256,
            original_text=payload['original']['text'],
            current_result={k: thaw(payload['current_result'][k]) for k in allowed},
            proposed_result={k: thaw(payload['result'][k]) for k in allowed},
            issues=thaw(payload['proposal']['issues']),
            evidence_valid=payload['evidence_valid'],
            review_reason=None if candidate.review is None else candidate.review['reason']))
    return tuple(projected)


def result_block(
    unit_of_work: UnitOfWork, book_id: str, block_id: str
) -> tuple[ResultBlockSummary, ...]:
    """Read the one requested block."""
    with _read_transaction(unit_of_work) as transaction:
        _book(transaction, book_id)
        document = transaction.documents.get(book_id)
        located = _locate_block(document, block_id)
        if located is None:
            raise ResultBlockNotFoundError(f"блока {block_id} нет в книге {book_id}")
        chapter_number, section_id, block = located
        analysis = transaction.analyses.get_for_section(book_id, section_id)
        run = transaction.runs.active_for_book(book_id)
        candidates = _correction_candidates_projection(
            transaction, book_id, run, document=document, analyses=(analysis,), section_id=section_id,
        )
        return (ResultBlockSummary(
            block=block,
            chapter_number=chapter_number,
            treatment=_planned_treatment(analysis, block.id),
            result=transaction.results.get(run.id, block.id) if run is not None else None,
            correction_candidates=tuple(c for c in candidates if c['block_id'] == block.id),
        ),)


def _block_reading_order(document: CanonicalDocument | None) -> Mapping[str, int]:
    """0-based reading-order position for each block in the document."""
    if document is None:
        return {}
    order: dict[str, int] = {}
    position = 0
    for section in document.ordered_sections:
        for block in section.ordered_blocks:
            order[block.id] = position
            position += 1
    return order


def result_warning_entries(
    *,
    document: CanonicalDocument | None,
    raw_warnings: Sequence[tuple[str, ResultWarning]],
) -> tuple[ResultWarningEntry, ...]:
    """Attach section/chapter coordinates and sort raw warnings in document order."""
    if not raw_warnings:
        return ()
    sections_by_block = _sections_by_block(document)
    numbers = _chapter_numbers(document)
    block_order = _block_reading_order(document)
    fallback_position = len(block_order)
    indexed = [
        (
            block_order.get(block_id, fallback_position),
            index,
            ResultWarningEntry(
                warning=warning,
                block_id=block_id,
                section_id=sections_by_block.get(block_id),
                chapter_number=numbers.get(sections_by_block.get(block_id, "")),
            ),
        )
        for index, (block_id, warning) in enumerate(raw_warnings)
    ]
    indexed.sort(key=lambda item: (item[0], item[1]))
    return tuple(entry for _, _, entry in indexed)


def _warnings_of(
    *,
    document: CanonicalDocument | None,
    import_warnings: Sequence[BookImportWarning],
    results: Sequence[BlockProcessingResult],
) -> BookWarnings:
    """Book warnings computed from already retrieved document and results."""
    sections_by_block = _sections_by_block(document)
    numbers = _chapter_numbers(document)
    return BookWarnings(
        import_warnings=tuple(import_warnings),
        result_warnings=tuple(
            ResultWarningEntry(
                warning=warning,
                block_id=result.block_id,
                section_id=sections_by_block.get(result.block_id),
                chapter_number=numbers.get(sections_by_block.get(result.block_id, "")),
            )
            for result in results
            for warning in result.warnings
        ),
    )


def _locate_block(
    document: CanonicalDocument | None, block_id: str
) -> tuple[int, str, DocumentBlock] | None:
    """Book block along with chapter number and chapter section ID."""
    if document is None:
        return None
    for number, section in enumerate(document.ordered_sections, start=1):
        for block in section.ordered_blocks:
            if block.id == block_id:
                return number, section.id, block
    return None


def _planned_treatment(
    analysis: ChapterAnalysis | None, block_id: str
) -> BlockTreatment | None:
    """Block treatment mode from chapter plan or `None` if plan not yet ready."""
    if analysis is None:
        return None
    return next(
        (
            item.treatment
            for item in analysis.treatment_plan.items
            if item.block_id == block_id
        ),
        None,
    )


def _progress(
    *,
    document: CanonicalDocument | None,
    analyses: Sequence[ChapterAnalysis],
    tasks: Sequence[ProcessingTask],
    processed_blocks: int,
    transaction=None,
    active_run=None,
    preload: Mapping[str, Any] | None = None,
) -> BookProgress:
    """Assembles book progress from its plan, tasks, and stored results."""
    sections = document.ordered_sections if document is not None else ()
    numbers = _chapter_numbers(document)
    titles = {section.id: section.title for section in sections}
    primary_tasks = tuple(
        task
        for task in tasks
        if task.task_type
        not in {
            TaskType.PREPARE_ILLUSTRATION_REFERENCE,
            TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
        }
    )
    failed_tasks = tuple(task for task in primary_tasks if task.status is TaskStatus.FAILED)
    failures = _build_failures(
        failed_tasks,
        transaction=transaction,
        active_run=active_run,
        preload=preload,
    )
    return BookProgress(
        total_sections=len(sections),
        analyzed_sections=len(analyses),
        total_blocks=(
            0
            if document is None
            else sum(len(textual_blocks(section)) for section in sections)
        ),
        planned_blocks=sum(
            len(analysis.treatment_plan.textual_block_ids) for analysis in analyses
        ),
        processed_blocks=processed_blocks,
        treatment_counts=_merge_counts(
            _treatment_counts(analysis) for analysis in analyses
        ),
        running_chapters=_running_chapters(primary_tasks, numbers=numbers, titles=titles),
        failures=failures,
        pending_tasks=sum(1 for task in primary_tasks if task.status is TaskStatus.PENDING),
        running_tasks=sum(1 for task in primary_tasks if task.status is TaskStatus.RUNNING),
    )


def _build_failures(
    failed_tasks: Sequence[ProcessingTask],
    *,
    transaction=None,
    active_run=None,
    preload: Mapping[str, Any] | None = None,
) -> tuple[TaskFailure, ...]:
    if not failed_tasks:
        return ()
    if transaction is None or getattr(transaction, "work", None) is None:
        return tuple(_failure(task, transaction) for task in failed_tasks)

    from linguary.application.use_cases.retry_task import _bound_root_ids, evaluate_task_retryable

    work = transaction.work
    guarded = [
        task for task in failed_tasks
        if task.is_retryable and task.task_type in _RECOVERY_RETRY_TASKS
    ]
    if not guarded:
        return tuple(_failure(task, None) for task in failed_tasks)

    root_tasks = [
        task for task in guarded
        if task.task_type in {TaskType.PROCESS_TRANSLATION_UNIT, TaskType.REGENERATE_BLOCK}
    ]
    correction_tasks = [
        task for task in guarded
        if task.task_type is TaskType.CHAPTER_CORRECTION
    ]

    bindings_by_task: dict[str, dict | None] = {}
    if root_tasks:
        get_bindings = getattr(work, "get_bindings", None)
        if callable(get_bindings):
            bindings_by_task = dict(get_bindings("task", [task.id for task in root_tasks]))
        else:
            get_binding = getattr(work, "get_binding", None)
            if callable(get_binding):
                bindings_by_task = {
                    task.id: get_binding("task", task.id) for task in root_tasks
                }

    task_attempts_by_task: dict[str, Sequence[object]] | None = None
    if correction_tasks:
        list_attempts_for_tasks = getattr(work, "list_attempts_for_tasks", None)
        if callable(list_attempts_for_tasks):
            task_attempts_by_task = dict(
                list_attempts_for_tasks([task.id for task in correction_tasks])
            )
        else:
            list_task_attempts = getattr(work, "list_task_attempts", None)
            if callable(list_task_attempts):
                task_attempts_by_task = {
                    task.id: list_task_attempts(task.id) for task in correction_tasks
                }

    conditions = preload.get("conditions") if preload is not None else None
    if preload is None and root_tasks:
        conditions = work.latest_conditions(root_tasks[0].book_id)
    if active_run is None and preload is None and root_tasks:
        runs = getattr(transaction, "runs", None)
        active_run = None if runs is None else runs.active_for_book(root_tasks[0].book_id)

    roots_by_id = dict(preload.get("roots_by_id", {})) if preload is not None else {}
    scopes_by_root = (
        dict(preload.get("scopes_by_root", {}))
        if preload is not None and "scopes_by_root" in preload
        else ({} if callable(getattr(work, "list_scopes", None)) else None)
    )
    attempts_by_root = dict(preload.get("attempts_by_root", {})) if preload is not None else {}

    missing_root_ids: list[str] = []
    for task in root_tasks:
        binding = bindings_by_task.get(task.id)
        for root_id in (() if binding is None else _bound_root_ids(binding)):
            if root_id not in roots_by_id:
                missing_root_ids.append(root_id)
    if missing_root_ids:
        unique_missing = tuple(dict.fromkeys(missing_root_ids))
        for root_id in unique_missing:
            root = work.get_root(root_id)
            if root is not None:
                roots_by_id[root_id] = root
        loaded_missing = tuple(rid for rid in unique_missing if rid in roots_by_id)
        if loaded_missing:
            list_scopes_for_roots = getattr(work, "list_scopes_for_roots", None)
            list_scopes = getattr(work, "list_scopes", None)
            if scopes_by_root is not None:
                if callable(list_scopes_for_roots):
                    scopes_by_root.update(list_scopes_for_roots(loaded_missing))
                elif callable(list_scopes):
                    for rid in loaded_missing:
                        scopes_by_root[rid] = list_scopes(rid)
            list_attempts_for_roots = getattr(work, "list_attempts_for_roots", None)
            if callable(list_attempts_for_roots):
                attempts_by_root.update(list_attempts_for_roots(loaded_missing))
            else:
                for rid in loaded_missing:
                    attempts_by_root[rid] = work.list_root_attempts(rid)

    result: list[TaskFailure] = []
    for task in failed_tasks:
        error = task.last_error
        if error is None:
            raise ApplicationError(f"у неуспешной задачи {task.id} нет ошибки")
        retryable = task.is_retryable
        requires_unknown_ack = False
        if retryable and task.task_type in _RECOVERY_RETRY_TASKS:
            retryable, _reason, requires_unknown_ack = evaluate_task_retryable(
                task,
                active_run=active_run,
                conditions=conditions,
                binding=bindings_by_task.get(task.id),
                roots_by_id=roots_by_id,
                scopes_by_root=scopes_by_root,
                attempts_by_root=attempts_by_root,
                task_attempts=(
                    None
                    if task_attempts_by_task is None
                    else task_attempts_by_task.get(task.id, ())
                ),
            )
            requires_unknown_ack = bool(
                task.is_retryable
                and task.task_type is TaskType.CHAPTER_CORRECTION
                and requires_unknown_ack
            )
        result.append(
            TaskFailure(
                task_id=task.id,
                task_type=task.task_type,
                scope_id=task.scope_id,
                error_type=error.type,
                message=error.message,
                detail=error.detail,
                attempts=task.attempts,
                is_retryable=retryable,
                requires_unknown_acknowledgement=requires_unknown_ack,
            )
        )
    return tuple(result)


def _running_chapters(
    tasks: Sequence[ProcessingTask],
    *,
    numbers: Mapping[str, int],
    titles: Mapping[str, str],
) -> tuple[RunningChapter, ...]:
    """All chapters whose tasks are executing right now, in reading order.

    With parallel execution (PRD § 25), several chapters run concurrently; showing only one
    would conceal the others.
    """
    sections = {
        task.scope_id
        for task in tasks
        if task.status is TaskStatus.RUNNING
        and task.task_type in _CHAPTER_TASK_TYPES
        and task.scope_id in numbers
    }
    return tuple(
        RunningChapter(chapter_number=numbers[section_id], title=titles[section_id])
        for section_id in sorted(sections, key=numbers.__getitem__)
    )


def _remaining_time(
    *,
    status: BookStatus,
    progress: BookProgress,
    document: CanonicalDocument | None,
    tasks: Sequence[ProcessingTask],
    calls: Sequence[LLMCallLog],
    concurrency: int,
    requests_per_minute: int | None,
) -> RemainingTime | None:
    """Remaining time estimation for analysis or processing while stage is active.

    Stages with no pending or running tasks are not estimated: they are either complete
    or paused by error. Only calls from currently existing tasks are counted: returning to
    glossary review prunes cancelled run tasks, so earlier calls do not skew remaining work.
    """
    if status not in _ESTIMATED_STAGES:
        return None
    stage, task_type = _ESTIMATED_STAGES[status]
    stage_tasks = [task for task in tasks if task.task_type is task_type]
    active = sum(
        1
        for task in stage_tasks
        if task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)
    )
    if active == 0 and status is BookStatus.PROCESSING:
        stage = LLMCallStage.CHAPTER_CORRECTION
        task_type = TaskType.CHAPTER_CORRECTION
        stage_tasks = [task for task in tasks if task.task_type is task_type]
        active = sum(
            1
            for task in stage_tasks
            if task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)
        )
    if active == 0:
        return None
    task_ids = (
        {task.id for task in stage_tasks if task.status is TaskStatus.SUCCEEDED}
        if stage is LLMCallStage.CHAPTER_ANALYSIS
        else {task.id for task in stage_tasks}
    )
    call_stages = (
        (LLMCallStage.CHAPTER_CORRECTION, LLMCallStage.CHAPTER_CORRECTION_REVIEW)
        if stage is LLMCallStage.CHAPTER_CORRECTION
        else tuple(_ANALYSIS_STAGES.values()) if stage is LLMCallStage.CHAPTER_ANALYSIS
        else (stage,)
    )
    matched_calls = [
        call
        for call in calls
        if call.stage in call_stages and call.success and call.task_id in task_ids
    ]
    if (
        stage is LLMCallStage.CHAPTER_ANALYSIS
        and requests_per_minute is None
        and any(
            call.stage
            in {
                LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE,
                LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL,
            }
            for call in matched_calls
        )
    ):
        durations_by_task: dict[str, int] = {}
        for call in matched_calls:
            if call.task_id is not None:
                durations_by_task[call.task_id] = (
                    durations_by_task.get(call.task_id, 0) + call.duration_ms
                )
        durations = list(durations_by_task.values())
    else:
        durations = [call.duration_ms for call in matched_calls]
    if stage is LLMCallStage.CHAPTER_ANALYSIS:
        completed = progress.planned_blocks
        remaining = _textual_block_count(document) - completed
        parallelism = min(concurrency, active)
    elif stage is LLMCallStage.CHAPTER_CORRECTION:
        if document is None:
            completed = sum(
                1 for task in stage_tasks if task.status is TaskStatus.SUCCEEDED
            )
            remaining = active
        else:
            blocks_by_section = {
                section.id: len(textual_blocks(section))
                for section in document.ordered_sections
            }
            completed = sum(
                blocks_by_section.get(task.scope_id, 0)
                for task in stage_tasks
                if task.status is TaskStatus.SUCCEEDED
            )
            remaining = sum(
                blocks_by_section.get(task.scope_id, 0)
                for task in stage_tasks
                if task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)
            )
        parallelism = min(concurrency, active)
    else:
        completed = progress.processed_blocks
        remaining = progress.planned_blocks - completed
        parallelism = min(concurrency, active)
    return RemainingTime(
        stage=stage,
        seconds=estimate_remaining_seconds(
            durations_ms=durations,
            completed_blocks=completed,
            remaining_blocks=remaining,
            parallelism=parallelism,
            requests_per_minute=requests_per_minute,
        ),
    )


def _textual_block_count(document: CanonicalDocument | None) -> int:
    """Number of blocks in the book passed to the model."""
    if document is None:
        return 0
    return sum(len(textual_blocks(section)) for section in document.ordered_sections)


def _failure(task: ProcessingTask, transaction=None) -> TaskFailure:
    """Failed task in UI representation."""
    error = task.last_error
    if error is None:  # domain invariant forbids `failed` status without an error
        raise ApplicationError(f"у неуспешной задачи {task.id} нет ошибки")
    retryable = task.is_retryable
    if retryable and transaction is not None and task.task_type in _RECOVERY_RETRY_TASKS:
        from linguary.application.use_cases.retry_task import is_task_retryable_for_recovery

        retryable = is_task_retryable_for_recovery(transaction, task)[0]
    return TaskFailure(
        task_id=task.id,
        task_type=task.task_type,
        scope_id=task.scope_id,
        error_type=error.type,
        message=error.message,
        detail=error.detail,
        attempts=task.attempts,
        is_retryable=retryable,
    )


def _chapter_plan(
    *, section: DocumentSection, number: int, analysis: ChapterAnalysis
) -> ChapterPlanSummary:
    """Plan summary for a single chapter."""
    treatments = {
        item.block_id: item.treatment for item in analysis.treatment_plan.items
    }
    return ChapterPlanSummary(
        section_id=analysis.section_id,
        chapter_number=number,
        title=section.title,
        is_notes=section.is_notes_only,
        coverage_status=analysis.coverage_status,
        textual_blocks=len(analysis.treatment_plan.textual_block_ids),
        treatment_counts=_treatment_counts(analysis),
        blocks=tuple(
            PlanBlockSummary(block=block, treatment=treatments.get(block.id))
            for block in section.ordered_blocks
        ),
    )


def _analysed_sections(
    sections: Sequence[DocumentSection], analyses: Sequence[ChapterAnalysis]
) -> tuple[tuple[int, DocumentSection, ChapterAnalysis], ...]:
    """Analyzed chapters in reading order with their sequence numbers.

    Analyses without matching document chapters are skipped: storage does not produce this state,
    but summaries should not crash if a book was re-imported.
    """
    by_section = {analysis.section_id: analysis for analysis in analyses}
    return tuple(
        (number, section, by_section[section.id])
        for number, section in enumerate(sections, start=1)
        if section.id in by_section
    )


def _treatment_counts(analysis: ChapterAnalysis) -> Mapping[BlockTreatment, int]:
    """Number of chapter blocks assigned each treatment mode (PRD § 10.1)."""
    counts: dict[BlockTreatment, int] = {}
    for item in analysis.treatment_plan.items:
        counts[item.treatment] = counts.get(item.treatment, 0) + 1
    return counts


def _merge_counts(
    counts: Iterable[Mapping[BlockTreatment, int]],
) -> Mapping[BlockTreatment, int]:
    """Aggregates treatment counters across multiple chapters."""
    total: dict[BlockTreatment, int] = {}
    for chapter_counts in counts:
        for treatment, value in chapter_counts.items():
            total[treatment] = total.get(treatment, 0) + value
    return total


def _chapter_numbers(document: CanonicalDocument | None) -> Mapping[str, int]:
    """Chapter numbers in reading order by section ID."""
    if document is None:
        return {}
    return {
        section.id: number
        for number, section in enumerate(document.ordered_sections, start=1)
    }


def _sections_by_block(document: CanonicalDocument | None) -> Mapping[str, str]:
    """Section ID for each block in the book."""
    if document is None:
        return {}
    return {
        block.id: section.id
        for section in document.ordered_sections
        for block in section.ordered_blocks
    }


def _book(transaction: UnitOfWork, book_id: str) -> BookRecord:
    """Book record within an open transaction."""
    book = transaction.books.get(book_id)
    if book is None:
        raise BookNotFoundError(f"книги {book_id} нет в хранилище")
    return book


__all__ = [
    "BookNotFoundError",
    "BookOverview",
    "BookProgress",
    "BookResultSummary",
    "BookWarnings",
    "ChapterPlanSummary",
    "PlanBlockSummary",
    "ProcessingPlanSummary",
    "ProcessingPlanUnavailableError",
    "RemainingTime",
    "ResultBlockNotFoundError",
    "ResultBlockSummary",
    "ResultChapterSummary",
    "ResultWarningEntry",
    "RunningChapter",
    "TaskFailure",
    "book_overview",
    "book_result",
    "book_warnings",
    "estimate_remaining_seconds",
    "list_books",
    "processing_plan",
    "result_block",
    "result_warning_entries",
]
