"""Persistence ports: repositories and unit of work.

The application layer interacts with storage only through these protocols and knows
nothing about SQLAlchemy or SQLite: concrete implementations live in `linguary.adapters.db`.

Repositories return and accept domain entities. Where there is no domain entity
(such as a book record assembled from metadata, languages, status, and file paths),
the contract is defined by a standard library `dataclass`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from linguary.application.errors import ApplicationError
from linguary.application.ports.illustrations import IllustrationRepository
from linguary.domain import (
    BlockProcessingResult,
    BookImportWarning,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    AnalysisPassKind,
    AnalysisPassResult,
    LLMCallLog,
    ProcessingRun,
    ProcessingTask,
    ResultWarning,
    TaskIdentity,
    TaskType,
    TermConcept,
    TaskError,
)
from linguary.domain.recovery import CallAttempt
from linguary.domain.correction import CorrectionCheck


class PersistenceError(ApplicationError):
    """Storage access in an invalid state.

    The adapter uses this error class to report violations of port contracts — for example,
    operating on a repository outside an active transaction. Domain invariant violations
    remain subclasses of `DomainError`.
    """


class ExportValidationStatus(StrEnum):
    """Result of validating exported EPUB with external EPUBCheck (PRD § 20).

    Before the first export, a book has no value. `NOT_VALIDATED` means EPUBCheck
    is unavailable on the user's machine and the book was exported without external validation.
    """

    NOT_VALIDATED = "not_validated"
    PASSED = "passed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class BookRecord:
    """Book record: what storage tracks about a book beyond the canonical document.

    The canonical document model (sections, blocks, resources) is stored separately
    in `DocumentRepository`; here lies book status and its relationship with the file system.
    """

    id: str
    metadata: BookMetadata
    source_language: str
    target_language: str
    status: BookStatus
    source_epub_path: str
    created_at: datetime
    export_validation_status: ExportValidationStatus | None = None


class BookRepository(Protocol):
    """Books and their user-facing state."""

    def add(self, book: BookRecord) -> None:
        """Adds a new book."""

    def save(self, book: BookRecord) -> None:
        """Overwrites an existing book entirely."""

    def get(self, book_id: str) -> BookRecord | None:
        """Returns book by ID or `None` if not found."""

    def list_all(self) -> tuple[BookRecord, ...]:
        """All books ordered by creation: Web UI book list."""


class DocumentRepository(Protocol):
    """Canonical document model and import warnings."""

    def save(
        self,
        document: CanonicalDocument,
        *,
        stored_resource_paths: Mapping[str, str] | None = None,
    ) -> None:
        """Saves document entirely, replacing previous sections, blocks, and resources.

        `stored_resource_paths` maps original resource paths to the file system path
        where the importer stored them; domain is unaware of this path.
        """

    def get(self, book_id: str) -> CanonicalDocument | None:
        """Canonical model of the book or `None` if no such book exists.

        Before import completes, the document exists but may have no sections.
        """

    def get_block_texts(self, book_id: str, block_ids: Sequence[str]) -> dict[str, str]:
        """Return `{block_id: text}` for the requested block IDs of the book."""

    def stored_resource_paths(self, book_id: str) -> Mapping[str, str]:
        """Paths to stored book resources by their original paths."""

    def add_import_warnings(
        self, book_id: str, warnings: Sequence[BookImportWarning]
    ) -> None:
        """Adds import warnings for the book."""

    def import_warnings(self, book_id: str) -> tuple[BookImportWarning, ...]:
        """Import warnings for the book."""


class GlossaryRepository(Protocol):
    """Book glossary concepts along with their language variants."""

    def save(self, concept: TermConcept) -> None:
        """Saves a concept with its variants, replacing the previous entry."""

    def get(self, concept_id: str) -> TermConcept | None:
        """Concept by ID or `None`."""

    def list_for_book(self, book_id: str) -> tuple[TermConcept, ...]:
        """All glossary concepts for the book."""

    def delete(self, concept_id: str) -> None:
        """Deletes concept along with its variants."""


class ChapterAnalysisRepository(Protocol):
    """Chapter analysis: treatment plan, glossary candidates, and chapter learning materials."""

    def save(self, book_id: str, analysis: ChapterAnalysis) -> None:
        """Saves chapter analysis, replacing previous analysis for that section."""

    def get_for_section(self, book_id: str, section_id: str) -> ChapterAnalysis | None:
        """Analysis for a specific section or `None` if not yet analyzed."""

    def list_for_book(self, book_id: str) -> tuple[ChapterAnalysis, ...]:
        """Analyses for all analyzed chapters of the book."""

    def delete_for_book(self, book_id: str) -> None:
        """Remove current analysis projections, preserving archives."""

    def save_pass(self, result: AnalysisPassResult) -> None:
        """Upsert a pass by book, section, kind and scope."""

    def get_pass(self, book_id: str, section_id: str, pass_kind: AnalysisPassKind,
                 *, scope_key: str = "") -> AnalysisPassResult | None:
        """Accepted pass for the exact scope, or None."""

    def list_passes_for_section(
        self, book_id: str, section_id: str, *, pass_kind: AnalysisPassKind | None = None
    ) -> tuple[AnalysisPassResult, ...]:
        """Accepted chapter passes ordered by kind and scope, optionally filtered by kind."""

    def list_passes_for_book(
        self, book_id: str, *, pass_kind: AnalysisPassKind | None = None, scope_key: str | None = ""
    ) -> tuple[AnalysisPassResult, ...]:
        """Accepted passes for a book, optionally filtered by kind and scope."""

    def delete_fragment_passes_for_section(
        self, book_id: str, section_id: str, pass_kind: AnalysisPassKind
    ) -> None:
        """Delete intermediate fragment passes once the full chapter pass is saved."""

    def delete_passes_for_book(self, book_id: str, *, pass_kind: AnalysisPassKind | None = None) -> None:
        """Delete all book passes, optionally limited to a kind."""

    def compact_utf8_json(self, book_id: str) -> int:
        """Rewrite stored JSON columns for the book to compact UTF-8."""


class ProcessingRunRepository(Protocol):
    """Processing runs for books."""

    def add(self, run: ProcessingRun) -> None:
        """Adds a new processing run."""

    def save(self, run: ProcessingRun) -> None:
        """Overwrites existing run: state transitions and snapshots."""

    def get(self, run_id: str) -> ProcessingRun | None:
        """Run by ID or `None`."""

    def active_for_book(self, book_id: str) -> ProcessingRun | None:
        """The single active run for the book or `None`."""

    def delete(self, run_id: str) -> None:
        """Deletes run along with block results, notes, and warnings."""


class BlockResultRepository(Protocol):
    """Block processing results along with notes and warnings."""

    def replace_results(
        self, run_id: str, results: Sequence[BlockProcessingResult]
    ) -> None:
        """Replaces results for listed blocks in a single operation (PRD § 17).

        Previous results, notes, and warnings for these blocks are removed, and new ones
        are written entirely: partially saved `TranslationUnit` results must not occur.
        Pronunciation anchors must match the original blocks of this run's book.
        """

    def get(self, run_id: str, block_id: str) -> BlockProcessingResult | None:
        """Processing result for a single block within a run."""

    def get_many(
        self, run_id: str, block_ids: Sequence[str]
    ) -> dict[str, BlockProcessingResult]:
        """Processing results for multiple blocks within a run."""

    def pronunciation_assistances_for_blocks(
        self, run_id: str, block_ids: Sequence[str]
    ) -> dict[str, tuple]:
        """Non-empty pronunciation assistances for the specified blocks."""

    def list_for_run(self, run_id: str) -> tuple[BlockProcessingResult, ...]:
        """All results for the run in original document block order."""

    def list_for_section(
        self, run_id: str, section_id: str
    ) -> tuple[BlockProcessingResult, ...]:
        """Results for blocks of a single chapter in original document block order."""

    def count_for_run(self, run_id: str) -> int:
        """Number of run blocks already processed.

        A separate method is used for processing progress: book card is updated via polling,
        so retrieving all block results just for a count is unnecessary.
        """

    def count_warnings_for_run(self, run_id: str) -> int:
        """Number of result warnings persisted for the run."""

    def list_warnings_for_run(
        self, run_id: str
    ) -> tuple[tuple[str, ResultWarning], ...]:
        """All result warnings persisted for the run as `(block_id, ResultWarning)` pairs.

        Reads only the `result_warnings` table without loading or deserializing
        `block_results`.
        """

    def pronunciation_summary_for_run(self, run_id: str) -> tuple[int, int]:
        """Total stored pronunciation hints and number of blocks with at least one hint."""

    def allocate_note_ids(
        self, run_id: str, chapter_number: int, count: int
    ) -> tuple[str, ...]:
        """Reserve the next language-note ids for one run and chapter.

        `count == 0` returns an empty tuple and does not change the counter.
        A negative `count` or a `chapter_number` below 1 raises `ValueError`.
        The increment runs in the caller's transaction. A missing counter is
        seeded from note ids already stored for that run and chapter.
        """

    def compact_utf8_json(self, book_id: str) -> int:
        """Rewrite stored block-result JSON columns for the book to compact UTF-8."""


class TaskRepository(Protocol):
    """Local resumable processing tasks."""

    def add(self, task: ProcessingTask) -> None:
        """Adds task; duplicate idempotency key is rejected by storage."""

    def save(self, task: ProcessingTask) -> None:
        """Saves updated task state after a transition."""

    def get(self, task_id: str) -> ProcessingTask | None:
        """Task by ID or `None`."""

    def find_by_identity(self, identity: TaskIdentity) -> ProcessingTask | None:
        """Task by book, type, scope, operation ID, and pinned policy version."""

    def list_for_book(self, book_id: str) -> tuple[ProcessingTask, ...]:
        """Tasks for the book in order of creation."""

    def list_for_scope(
        self, book_id: str, task_type: TaskType, scope_id: str
    ) -> tuple[ProcessingTask, ...]:
        """Tasks for a book, type, and scope in order of creation."""

    def delete(self, task_id: str) -> None:
        """Deletes task along with its idempotency key.

        The key `book_id + task_type + scope_id` lives as long as the task lives, and
        resubmitting returns the existing task in its current state. Therefore work that
        must be redone begins with deleting the previous task: returning to glossary review
        removes cancelled run tasks, and block regeneration removes its prior task
        (PRD § 18.1, § 21.5).
        """


class LLMCallLogRepository(Protocol):
    """Technical LLM call log (PRD § 24).

    Response text is stored separately only when debugging is enabled.
    """

    def add(self, entry: LLMCallLog, *, response_text: str | None = None) -> None:
        """Adds a log entry."""

    def mark_rejected(
        self, call_id: str, *, error: TaskError, response_text: str | None
    ) -> None:
        """Marks a response rejected by validation after a successful call."""

    def response_text_for(self, call_id: str) -> str | None:
        """Stored response text for diagnostic purposes or `None`."""

    def list_for_book(self, book_id: str) -> tuple[LLMCallLog, ...]:
        """Log entries for the book ordered by call execution."""

    def diagnostic_record(self, *, call_id=None, attempt_id=None):
        """Internal diagnostic record; body is never part of public book projections."""

    def update_diagnostics(self, call_id, *, metadata) -> None: ...
    def store_diagnostic_body(self, call_id, body) -> None: ...
    def purge_diagnostic_bodies(self, book_id, *, call_id=None) -> int: ...
    def enforce_diagnostics_policy(self, policy, now, *, book_id=None) -> None: ...


class WorkRepository(Protocol):
    """Versioned provenance and atomic work operations, without network calls."""

    def add_conditions(self, conditions) -> None: ...
    def get_conditions(self, conditions_id): ...
    def latest_conditions(self, book_id): ...
    def bind(self, entity_kind, entity_id, *, book_id, conditions_id,
             attempt_id=None, artifact_revision_id=None, payload=None) -> None: ...
    def get_binding(self, entity_kind, entity_id): ...
    def result_bindings(self, run_id: str, block_ids: Sequence[str] | None = None): ...
    def correction_input_generations(self, run_id): ...
    def observe_correction_input(self, run_id, block_id, fingerprint): ...
    def advance_correction_input(self, run_id, block_id, *, expected_generation, fingerprint) -> None: ...
    def add_correction_candidates(self, candidates) -> None: ...
    def get_correction_candidate(self, candidate_id): ...
    def list_correction_candidates(self, run_id, *, section_id=None, states=None): ...
    def record_correction_verdict(self, candidate_id, *, proposal_sha256, input_sha256,
                                  review_attempt_id, review, state) -> None: ...
    def resolve_correction_candidate(self, candidate_id, *, proposal_sha256, input_sha256, decision) -> None: ...
    def stale_correction_candidates(self, run_id, *, block_ids=None, candidate_ids=None) -> None: ...
    def correction_checks(self, run_id: str, section_id: str) -> tuple[CorrectionCheck, ...]:
        """Read the current chapter checks in block reading order."""

    def replace_correction_checks(self, run_id: str, section_id: str,
                                  checks: Sequence[CorrectionCheck]) -> None:
        """Replace checks for the supplied blocks within the caller's transaction.

        Preserve checks for other blocks, including earlier accepted groups.
        Validate run, chapter, block and accepted correction attempt ownership.
        """

    def delete_correction_checks(self, run_id: str, *, section_id: str | None = None,
                                 block_ids: Sequence[str] | None = None) -> None:
        """Delete matching checks, or all checks in a run when no filter is given."""
    def bind_operation_refs(
        self,
        task_id: str,
        *,
        book_id: str,
        conditions_id: str,
        operation_refs: Sequence[Mapping[str, str]],
    ) -> None:
        """Bind ordered `{root_id, policy_version}` references without duplicate roots.

        Check book, conditions, policy and that neither task nor roots are superseded.
        Repeating the same list is idempotent; changing it raises `WorkStateError`,
        as do incompatible references. Write within the caller's transaction.
        """

    def add_root(self, root) -> None: ...
    def get_root(self, root_id): ...
    def add_scope(self, scope) -> None: ...
    def get_scope(self, scope_id): ...
    def claim_scope(self, scope_id, *, expected_generation): ...
    def accept_scope(self, scope_id, *, attempt_id, expected_generation, results) -> None: ...
    def add_attempt(self, attempt) -> None: ...
    def get_attempt(self, attempt_id): ...
    def list_task_attempts(self, task_id: str) -> tuple[CallAttempt, ...]:
        """Return all task attempts without ordering guarantees, or an empty tuple."""

    def attach_legacy_attempts(
        self,
        root_id: str,
        scope_id: str,
        *,
        task_id: str,
        attempt_ids: Sequence[str],
    ) -> None:
        """Attach unbound failed, rejected or cancelled task attempts to an unpinned root.

        Verify scope ownership, book, conditions, active run and exact target order.
        Change only root/scope references, preserving attempt context. Incompatible
        attempts raise `WorkStateError`; write within the caller's transaction.
        """

    def transition_attempt(self, attempt_id, state, *, expected_state, outcome=None): ...
    def archive_artifacts(self, artifacts): ...
    def get_artifact(self, artifact_id): ...
    def replace_analysis_binding(
        self,
        analysis_id: str,
        *,
        book_id: str,
        conditions_id: str,
        attempt_id: str | None = None,
        artifact_revision_id: str,
    ) -> None: ...
    def replace_result_binding(self, entity_id, *, book_id, conditions_id, attempt_id,
                               artifact_revision_id, expected_attempt_id, provenance,
                               expected_artifact_revision_id=None) -> None:
        """Replace a projection pointer, verifying exact correction predecessor lineage.

        Correction archives contain source_revision and source_attempt matching the
        current pointer. Their accepted chain must reach a translation in the same
        book, run, conditions and block; cycles or broken archives are rejected.
        """
    def find_review(self, book_id, request_key): ...
    def list_reviews(self, book_id): ...
    def review_progress(self, review_id): ...
    def review_attempt_count(self, review_id): ...
    def update_review(self, review_id, *, state, findings=(), checked=(), missing=(), reason=None, partial=False): ...
    def mark_review_sent(self, attempt_id): ...
    def reconcile_quality_attempts(self): ...
    def add_review(self, review) -> None: ...
    def get_review(self, review_id): ...
    def reserve(self, reservation, *, expected_revision): ...
    def get_reservation(self, attempt_id): ...
    def settle(self, attempt_id, *, actual): ...
    def purge_diagnostics(self, book_id, *, call_id=None, before=None) -> int: ...
    def find_root_by_key(self, root_key): ...
    def extend_recovery_limit(self, root_id, *, additional_calls, expected_generation): ...
    def list_roots(self, book_id, *, run_id=None): ...
    def list_active_roots(self, book_id, *, run_id):
        """Return resumable roots, excluding superseded historical operations."""

    def restart_root(self, root_id, *, expected_generation, successor, scopes, task):
        """Atomically transfer unfinished ownership and persist the successor task.

        Revoke old generations before the successor can send; preserve accepted
        artifacts and their provenance. Detach only the replaced dispatcher link.
        Any failure rolls back the entire transition; network calls are excluded.
        """

    def pin_legacy_policy(self, root_id, *, expected_generation, proof):
        """Fill an unpinned historical root from verified proof; never replace a policy."""

    def list_root_attempts(self, root_id): ...
    def list_scopes(self, root_id): ...
    def rebind_root(self, root_id, *, run_id, historical_coverage=()): ...
    def supersede_stopped_regeneration_roots(
        self, book_id: str, *, run_id: str, block_id: str, successor_id: str
    ) -> tuple[str, ...]: ...
    def stop_root(self, root_id, reason, *, expected_generation=None): ...
    def pause_root(self, root_id, reason, *, expected_generation): ...
    def begin_recovery_attempt(self, root_id, scope_id, *, task_id, run_id, stage, assigned_model, prompt_hash, policy_version): ...
    def mark_attempt_sent(self, attempt_id, *, expected_root_generation: int): ...
    def begin_local_acceptance(self, root_id, scope_id, *, task_id, run_id, stage, assigned_model, prompt_hash, policy_version): ...
    def cancel_unsent_attempt(self, attempt_id): ...
    def rollback_not_sent_attempt(self, attempt_id):
        """Undo a charged send that was proven not to leave the client.

        Decrement ``calls_used`` only when it is positive and the root generation
        still matches. Move ``sent`` to ``cancelled`` and release a matching
        claimed scope back to ``pending``.
        """
    def acknowledge_unknown_attempts(self, task_id):
        """Record that a later chapter-correction send accepts duplicate billing risk."""
    def set_book_paused(self, book_id: str, conditions_id: str | None, paused: bool) -> None: ...
    def record_recovery_failure(self, attempt_id, violation, *, outcome="known"): ...
    def split_scope(self, scope_id, *, expected_generation, children, expected_root_generation=None): ...
    def owns_recovery_attempt(self, attempt_id) -> bool: ...
    def mark_recovery_accepted(self, attempt_id): ...
    def root_coverage_complete(self, root_id, *, update_state=True) -> bool: ...
    def invalidate_run_coverage(self, book_id, run_id): ...
    def reconcile_recovery_attempts(self): ...
    def reconcile_correction_attempts(self) -> int: ...
    def scope_attempt_count(self, scope_id) -> int: ...
    def stale_reviews(self, book_id): ...
    def audit_stale_attempt(self, attempt_id, *, call_id=None): ...
    def compact_correction_bindings(self, book_id: str) -> dict[str, int]: ...
    def compact_utf8_json(self, book_id: str) -> int: ...



class UnitOfWork(Protocol):
    """Transactional boundary of an application use case.

    Repositories are accessible only within `transaction()`: the use case explicitly
    defines the boundary, and the adapter guarantees all changes within it commit
    or roll back as a unit. Transactions are short and do not span HTTP calls to LLM (ADR § 3).
    """

    @property
    def books(self) -> BookRepository:
        """Book repository."""

    @property
    def documents(self) -> DocumentRepository:
        """Canonical document repository."""

    @property
    def glossary(self) -> GlossaryRepository:
        """Glossary repository."""

    @property
    def analyses(self) -> ChapterAnalysisRepository:
        """Chapter analysis repository."""

    @property
    def runs(self) -> ProcessingRunRepository:
        """Processing run repository."""

    @property
    def results(self) -> BlockResultRepository:
        """Block result repository."""

    @property
    def tasks(self) -> TaskRepository:
        """Local task repository."""

    @property
    def llm_calls(self) -> LLMCallLogRepository:
        """LLM call log repository."""

    @property
    def work(self) -> WorkRepository:
        """Immutable work history and transactional execution state."""

    @property
    def illustrations(self) -> IllustrationRepository:
        """Optional book illustration preparation storage."""

    def transaction(self) -> AbstractContextManager[UnitOfWork]:
        """Opens a transaction and makes repositories accessible.

        Exiting the context manager without exception commits changes; an exception rolls back.
        """


class VacuumableUnitOfWork(UnitOfWork, Protocol):
    """Unit of work capable of out-of-transaction SQLite storage maintenance."""

    def database_size_bytes(self) -> int:
        """Current storage footprint in bytes, including any WAL journal file."""

    def vacuum(self) -> None:
        """Checkpoint WAL and reclaim unused database space outside any transaction."""


__all__ = [
    "BlockResultRepository",
    "BookRecord",
    "BookRepository",
    "ChapterAnalysisRepository",
    "DocumentRepository",
    "ExportValidationStatus",
    "GlossaryRepository",
    "LLMCallLogRepository",
    "PersistenceError",
    "ProcessingRunRepository",
    "TaskRepository",
    "UnitOfWork",
    "VacuumableUnitOfWork",
    "WorkRepository",
]
