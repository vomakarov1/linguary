"""Bounded local diagnostics, independent of provider envelopes and storage technology."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import re
from typing import Any

from linguary.application.ports.llm import LLMConfigurationError
from linguary.application.ports.persistence import PersistenceError
from linguary.application.errors import ApplicationError
from linguary.domain import BookStatus, TaskStatus, TaskType


class DiagnosticNotFoundError(ApplicationError):
    """Absent or foreign diagnostic call; contains no information about its owner."""


class CompactionPreconditionError(ApplicationError):
    """Requested book is not eligible for offline storage compaction."""


@dataclass(frozen=True, slots=True)
class DiagnosticsPolicy:
    bodies_enabled: bool = True
    max_body_bytes: int = 64 * 1024
    max_book_bytes: int = 10 * 1024 * 1024
    retention_seconds: int = 7 * 24 * 60 * 60

    def __post_init__(self):
        for value in (self.max_body_bytes, self.max_book_bytes, self.retention_seconds):
            if type(value) is not int or value <= 0:
                raise ValueError('предел диагностики должен быть конечным положительным целым')


def bounded_body(body, *, max_bytes=64 * 1024, secrets=()):
    if body is None:
        return None, {'body_status': 'unavailable', 'redacted': False, 'truncated': False,
                      'original_bytes': None, 'stored_bytes': 0}
    original_bytes = len(body.encode('utf-8'))
    cleaned = body
    redacted_count = 0
    for secret in sorted((value for value in secrets if value), key=len, reverse=True):
        count = cleaned.count(secret)
        if count:
            redacted_count += count
            cleaned = cleaned.replace(secret, '[REDACTED]')
    cleaned, count_url = re.subn(r'(?i)(https?://)[^/\s@]+@', r'\1[REDACTED]@', cleaned)
    cleaned, count_auth = re.subn(r'''(?i)(authorization["']?\s*[:=]\s*["']?\s*(?:bearer|basic)\s+)[^\s"',}]+''', r'\1[REDACTED]', cleaned)
    redacted_count += count_url + count_auth
    encoded = cleaned.encode('utf-8')
    result = encoded[:max_bytes].decode('utf-8', errors='ignore')
    return result, {'body_status': 'available', 'redacted': cleaned != body,
                    'redacted_count': redacted_count,
                    'truncated': len(encoded) > max_bytes, 'original_bytes': original_bytes,
                    'stored_bytes': len(result.encode('utf-8'))}


def is_transient_lock_error(error: BaseException) -> bool:
    """A temporary SQLite writer lock surfaced as `PersistenceError`."""
    if not isinstance(error, PersistenceError):
        return False
    text = str(error).casefold()
    return 'занята' in text or 'locked' in text or 'busy' in text


_is_transient_lock_error = is_transient_lock_error


class Diagnostics:
    """Metadata is mandatory; optional body failures never invent evidence."""
    def __init__(self, unit_of_work, *, policy=None, clock=None):
        self.uow = unit_of_work
        self.policy = policy or DiagnosticsPolicy()
        self.clock = clock or (lambda: datetime.now(UTC))
        self.uow._diagnostics_service = self
        self.uow.diagnostics_policy = self.policy
        self.uow.diagnostics_clock = self.clock
        self._failed = False
        self._last_cleanup = None

    def ensure_available(self):
        if self._failed:
            raise LLMConfigurationError('Запись наблюдения недоступна; новые вызовы остановлены')
        self.periodic_purge()

    def needs_periodic_purge(self, now=None, *, min_interval_seconds: float = 3600.0) -> bool:
        if self._failed or self._last_cleanup is None:
            return True
        current = now if now is not None else self.clock()
        return (current - self._last_cleanup).total_seconds() >= min_interval_seconds

    def periodic_purge(self, now=None, *, min_interval_seconds: float = 3600.0) -> bool:
        current = now if now is not None else self.clock()
        if not self.needs_periodic_purge(current, min_interval_seconds=min_interval_seconds):
            return False
        try:
            self.purge_expired(current)
        except Exception as error:
            if is_transient_lock_error(error):
                return False
            raise
        self._last_cleanup = current
        return True

    def fail(self):
        self._failed = True
        raise LLMConfigurationError('Запись наблюдения недоступна; новые вызовы остановлены') from None

    def finalize_attempt(self, *args, **kwargs):
        try:
            return self._finalize_attempt(*args, **kwargs)
        except Exception as error:
            if _is_transient_lock_error(error):
                raise
            self.fail()

    def _finalize_attempt(self, attempt_id, decision, violation=None, body=None, *, call_id=None,
                         body_meta=None, retain_accepted=False, transaction=None):
        if decision not in {'accepted', 'rejected', 'unknown', 'stale'}:
            raise ValueError('неизвестное решение по ответу')
        if transaction is None:
            with self.uow.transaction() as active:
                return self.finalize_attempt(attempt_id, decision, violation, body, call_id=call_id,
                    body_meta=body_meta, retain_accepted=retain_accepted, transaction=active)
        record = transaction.llm_calls.diagnostic_record(call_id=call_id, attempt_id=attempt_id)
        if record is None:
            raise LLMConfigurationError('метаданные вызова отсутствуют')
        metadata: dict[str, Any] = dict(record['metadata'] or {'schema_version': 1})
        previous = metadata.get('decision')
        if previous in {'accepted', 'rejected', 'stale'}:
            if previous != decision:
                raise LLMConfigurationError('решение по вызову уже зафиксировано')
            return metadata
        metadata['decision'] = decision
        if violation is not None:
            metadata['violation'] = violation.to_dict()
        if body_meta:
            metadata['body_meta'] = dict(body_meta)
        current_body_meta = dict(metadata.get('body_meta') or {})
        status = current_body_meta.get('body_status')
        keep = decision == 'rejected' or retain_accepted
        if not self.policy.bodies_enabled:
            current_body_meta.update(body_status='disabled', stored_bytes=0)
            metadata.pop('input_text', None)
            body = None
        elif not keep:
            current_body_meta.update(body_status='unavailable', stored_bytes=0)
            metadata.pop('input_text', None)
            body = None
        elif status in {'expired', 'deleted', 'disabled'}:
            metadata.pop('input_text', None)
            body = None
        elif body is not None:
            encoded_len = len(body.encode('utf-8'))
            if (
                'redacted_count' in current_body_meta
                and encoded_len <= self.policy.max_body_bytes
            ):
                current_body_meta = {
                    **current_body_meta,
                    'body_status': 'available',
                    'stored_bytes': encoded_len,
                }
            else:
                body, bounded_meta = bounded_body(body, max_bytes=self.policy.max_body_bytes)
                # Preserve adapter-reported redaction/truncation and original size.
                current_body_meta = {
                    **bounded_meta,
                    **current_body_meta,
                    'redacted': bool(current_body_meta.get('redacted')) or bounded_meta['redacted'],
                    'truncated': bool(current_body_meta.get('truncated')) or bounded_meta['truncated'],
                    'original_bytes': current_body_meta.get('original_bytes') or bounded_meta['original_bytes'],
                    'body_status': 'available',
                    'stored_bytes': len(body.encode('utf-8')),
                }
        else:
            body = record['body']
            if body is None:
                current_body_meta.update(body_status='unavailable', stored_bytes=0)
        if 'input_text' in metadata and isinstance(metadata['input_text'], str):
            if len(metadata['input_text'].encode('utf-8')) > self.policy.max_body_bytes:
                metadata['input_text'], _ = bounded_body(
                    metadata['input_text'], max_bytes=self.policy.max_body_bytes
                )
        current_body_meta['expires_at'] = (record['started_at'] + timedelta(seconds=self.policy.retention_seconds)).isoformat()
        metadata['body_meta'] = current_body_meta
        transaction.llm_calls.update_diagnostics(record['call_id'], metadata=metadata)
        try:
            transaction.llm_calls.store_diagnostic_body(record['call_id'], body)
        except Exception:
            metadata['body_meta'].update(body_status='unavailable', stored_bytes=0)
            transaction.llm_calls.update_diagnostics(record['call_id'], metadata=metadata)
        stage = record.get('stage') or (metadata.get('context') or {}).get('stage')
        if (
            attempt_id is not None
            and decision != 'unknown'
            and stage not in {'illustration_reference', 'illustration_chapter'}
        ):
            from linguary.domain.book_conditions import thaw
            attempt = transaction.work.get_attempt(attempt_id)
            if attempt is None:
                raise LLMConfigurationError('происхождение вызова отсутствует')
            if decision == 'stale':
                transaction.work.audit_stale_attempt(attempt_id, call_id=record['call_id'])
                target = attempt.state
            else:
                target = 'accepted' if decision == 'accepted' else 'rejected'
            if attempt.state != target:
                transaction.work.transition_attempt(attempt_id, target, expected_state=attempt.state,
                    outcome={**thaw(attempt.outcome), 'decision': decision})
        transaction.llm_calls.enforce_diagnostics_policy(self.policy, self.clock(), book_id=record['book_id'])
        return metadata

    def purge_expired(self, now=None):
        try:
            with self.uow.transaction() as transaction:
                transaction.llm_calls.enforce_diagnostics_policy(self.policy, now or self.clock())
        except Exception as error:
            if _is_transient_lock_error(error):
                raise
            self.fail()

    def _require_book(self, transaction, book_id):
        from linguary.application.book_overview import BookNotFoundError
        if transaction.books.get(book_id) is None:
            raise BookNotFoundError('книга не найдена')

    @staticmethod
    def _metadata(entry):
        from dataclasses import asdict
        return dict(call_id=entry.id, book_id=entry.book_id, attempt_id=entry.attempt_id,
            stage=entry.stage.value, provider=entry.provider, model=entry.model,
            started_at=entry.started_at.isoformat(), success=entry.success,
            usage=None if entry.usage is None else asdict(entry.usage),
            cost=None if entry.cost is None else str(entry.cost),
            diagnostic_meta=entry.diagnostic_meta)

    def list(self, book_id):
        """Local metadata listing; diagnostic bodies never enter the list."""
        with self.uow.transaction() as transaction:
            self._require_book(transaction, book_id)
            transaction.llm_calls.enforce_diagnostics_policy(self.policy, self.clock(), book_id=book_id)
            return tuple(self._metadata(entry) for entry in transaction.llm_calls.list_for_book(book_id))

    def read(self, book_id, call_id):
        with self.uow.transaction() as transaction:
            self._require_book(transaction, book_id)
            repo = transaction.llm_calls
            record = repo.diagnostic_record(call_id=call_id)
            if record is None or record['book_id'] != book_id:
                raise DiagnosticNotFoundError('диагностическая запись не найдена')
            repo.enforce_diagnostics_policy(self.policy, self.clock(), book_id=book_id)
            record = repo.diagnostic_record(call_id=call_id)
            get_for_book = getattr(repo, 'get_for_book', None)
            if callable(get_for_book):
                entry = get_for_book(book_id, call_id)
            else:
                entry = next(
                    (item for item in repo.list_for_book(book_id) if item.id == call_id),
                    None,
                )
            if entry is None:
                raise DiagnosticNotFoundError('диагностическая запись не найдена')
            body_status = ((record['metadata'] or {}).get('body_meta') or {}).get('body_status')
            return dict(metadata=self._metadata(entry), body=record['body'],
                body_status=body_status or ('available' if record['body'] is not None else 'unavailable'))

    def purge(self, book_id, *, call_id=None, vacuum: bool = False):
        with self.uow.transaction() as transaction:
            self._require_book(transaction, book_id)
            if call_id is not None:
                record = transaction.llm_calls.diagnostic_record(call_id=call_id)
                if record is None or record['book_id'] != book_id:
                    raise DiagnosticNotFoundError('диагностическая запись не найдена')
            purged = transaction.llm_calls.purge_diagnostic_bodies(book_id, call_id=call_id)
        if vacuum:
            self.uow.vacuum()
        return purged

    @staticmethod
    def _book_compaction_blocker(transaction, book) -> str | None:
        if book.status is not BookStatus.COMPLETED:
            return f"книга имеет статус {book.status.value}, ожидался COMPLETED"
        tasks_repo = getattr(transaction, "tasks", None)
        if tasks_repo is not None and callable(getattr(tasks_repo, "list_for_book", None)):
            active_tasks = [
                task
                for task in tasks_repo.list_for_book(book.id)
                if task.status in {TaskStatus.PENDING, TaskStatus.RUNNING}
            ]
            if active_tasks:
                return f"у книги есть активные задачи ({len(active_tasks)})"
        runs_repo = getattr(transaction, "runs", None)
        work_repo = getattr(transaction, "work", None)
        run = (
            runs_repo.active_for_book(book.id)
            if runs_repo is not None and callable(getattr(runs_repo, "active_for_book", None))
            else None
        )
        if run is not None and work_repo is not None:
            list_candidates = getattr(work_repo, "list_correction_candidates", None)
            if callable(list_candidates):
                awaiting = tuple(list_candidates(run.id, states={"awaiting_human"}))
                if awaiting:
                    return f"у книги есть неразрешённые кандидаты корректуры (awaiting_human={len(awaiting)})"
        return None

    def compact(self, book_id: str | None = None) -> dict[str, Any]:
        """Offline-compact eligible COMPLETED books and reclaim SQLite space via VACUUM."""
        from linguary.application.book_overview import BookNotFoundError

        size_fn = getattr(self.uow, "database_size_bytes", None)
        bytes_before = int(size_fn()) if callable(size_fn) else 0
        compacted_book_ids: list[str] = []
        skipped_books: list[dict[str, str]] = []
        purged_llm_bodies = 0
        compacted_request_bindings = 0
        compacted_group_bindings = 0
        compacted_illustration_summaries = 0
        reencoded_utf8_rows = 0

        with self.uow.transaction() as transaction:
            if book_id is not None:
                book = transaction.books.get(book_id)
                if book is None:
                    raise BookNotFoundError("книга не найдена")
                blocker = self._book_compaction_blocker(transaction, book)
                if blocker is not None:
                    raise CompactionPreconditionError(
                        f"невозможно сжать книгу {book_id}: {blocker}"
                    )
                eligible_books = (book,)
            else:
                eligible_list = []
                for book in transaction.books.list_all():
                    blocker = self._book_compaction_blocker(transaction, book)
                    if blocker is None:
                        eligible_list.append(book)
                    else:
                        skipped_books.append({"book_id": book.id, "reason": blocker})
                eligible_books = tuple(eligible_list)

            for book in eligible_books:
                compacted_book_ids.append(book.id)
                purged_llm_bodies += int(
                    transaction.llm_calls.purge_diagnostic_bodies(book.id)
                )
                work_repo = getattr(transaction, "work", None)
                compact_bindings = getattr(work_repo, "compact_correction_bindings", None)
                if callable(compact_bindings):
                    stats = compact_bindings(book.id)
                    compacted_request_bindings += int(stats.get("request_bindings", 0))
                    compacted_group_bindings += int(stats.get("group_bindings", 0))

                illustrations_repo = getattr(transaction, "illustrations", None)
                compact_summaries = getattr(
                    illustrations_repo, "compact_completed_scope_summaries", None
                )
                if callable(compact_summaries):
                    compacted_illustration_summaries += int(compact_summaries(book.id))

                for repo in (
                    work_repo,
                    getattr(transaction, "results", None),
                    getattr(transaction, "analyses", None),
                    illustrations_repo,
                ):
                    compact_utf8 = getattr(repo, "compact_utf8_json", None)
                    if callable(compact_utf8):
                        reencoded_utf8_rows += int(compact_utf8(book.id))

        vacuum_fn = getattr(self.uow, "vacuum", None)
        if callable(vacuum_fn):
            vacuum_fn()
        bytes_after = int(size_fn()) if callable(size_fn) else 0
        return {
            "book_id": book_id,
            "compacted_book_ids": compacted_book_ids,
            "skipped_books": skipped_books,
            "purged_llm_bodies": purged_llm_bodies,
            "compacted_request_bindings": compacted_request_bindings,
            "compacted_group_bindings": compacted_group_bindings,
            "compacted_illustration_summaries": compacted_illustration_summaries,
            "reencoded_utf8_rows": reencoded_utf8_rows,
            "bytes_before": bytes_before,
            "bytes_after": bytes_after,
            "saved_bytes": bytes_before - bytes_after,
        }

    def summary(self, book_id: str) -> dict[str, Any]:
        """Read-only run-level diagnostic summary without full block result deserialization."""
        from linguary.application.book_overview import result_warning_entries

        read_tx = getattr(self.uow, 'read_transaction', self.uow.transaction)
        with read_tx() as transaction:
            self._require_book(transaction, book_id)
            documents_repo = getattr(transaction, 'documents', None)
            import_warnings = (
                tuple(documents_repo.import_warnings(book_id))
                if documents_repo is not None
                and callable(getattr(documents_repo, 'import_warnings', None))
                else ()
            )
            runs_repo = getattr(transaction, 'runs', None)
            run = (
                runs_repo.active_for_book(book_id)
                if runs_repo is not None
                and callable(getattr(runs_repo, 'active_for_book', None))
                else None
            )
            results_repo = getattr(transaction, 'results', None)
            stored_results = None
            raw_result_warnings: tuple[Any, ...] = ()
            if run is not None and results_repo is not None:
                list_warnings_for_run = getattr(results_repo, 'list_warnings_for_run', None)
                if callable(list_warnings_for_run):
                    raw_result_warnings = tuple(list_warnings_for_run(run.id))
                elif callable(getattr(results_repo, 'list_for_run', None)):
                    stored_results = tuple(results_repo.list_for_run(run.id))
                    raw_result_warnings = tuple(
                        (result.block_id, warning)
                        for result in stored_results
                        for warning in result.warnings
                    )

            work_repo = getattr(transaction, 'work', None)
            roots: tuple[Any, ...] = ()
            if run is not None and work_repo is not None:
                list_roots = getattr(work_repo, 'list_roots', None)
                if callable(list_roots):
                    roots = tuple(
                        root
                        for root in list_roots(book_id, run_id=run.id)
                        if getattr(root, 'superseded_by', None) is None
                    )

            document = None
            if (
                (raw_result_warnings or roots)
                and documents_repo is not None
                and callable(getattr(documents_repo, 'get', None))
            ):
                document = documents_repo.get(book_id)

            resolved_result_warnings = result_warning_entries(
                document=document,
                raw_warnings=raw_result_warnings,
            )

            llm_calls_repo = getattr(transaction, 'llm_calls', None)
            calls = (
                tuple(llm_calls_repo.list_for_book(book_id))
                if llm_calls_repo is not None
                and callable(getattr(llm_calls_repo, 'list_for_book', None))
                else ()
            )

            candidates: tuple[Any, ...] = ()
            if run is not None and work_repo is not None:
                list_candidates = getattr(work_repo, 'list_correction_candidates', None)
                if callable(list_candidates):
                    candidates = tuple(list_candidates(run.id))

            ipa_db_total = 0
            ipa_blocks_with_ipa = 0
            if run is not None and results_repo is not None:
                pron_summary = getattr(results_repo, 'pronunciation_summary_for_run', None)
                if callable(pron_summary):
                    ipa_db_total, ipa_blocks_with_ipa = pron_summary(run.id)
                else:
                    if stored_results is None and callable(
                        getattr(results_repo, 'list_for_run', None)
                    ):
                        stored_results = tuple(results_repo.list_for_run(run.id))
                    if stored_results is not None:
                        ipa_db_total = sum(
                            len(result.pronunciation_assistances)
                            for result in stored_results
                        )
                        ipa_blocks_with_ipa = sum(
                            1
                            for result in stored_results
                            if result.pronunciation_assistances
                        )

            attempts_by_root: Mapping[str, Sequence[Any]] = {}
            task_ids_by_root: dict[str, list[str]] = {}
            if roots and work_repo is not None:
                root_ids = tuple(root.id for root in roots)
                list_attempts_for_roots = getattr(
                    work_repo, 'list_attempts_for_roots', None
                )
                if callable(list_attempts_for_roots):
                    attempts_by_root = list_attempts_for_roots(root_ids)
                elif callable(getattr(work_repo, 'list_root_attempts', None)):
                    attempts_by_root = {
                        root.id: work_repo.list_root_attempts(root.id)
                        for root in roots
                    }
                tasks_repo = getattr(transaction, 'tasks', None)
                if tasks_repo is not None and callable(
                    getattr(tasks_repo, 'list_for_book', None)
                ):
                    root_id_set = set(root_ids)
                    rooted_tasks = [
                        task
                        for task in tasks_repo.list_for_book(book_id)
                        if task.task_type
                        in {
                            TaskType.PROCESS_TRANSLATION_UNIT,
                            TaskType.REGENERATE_BLOCK,
                        }
                    ]
                    bindings_by_task: dict[str, Any] = {}
                    if rooted_tasks:
                        get_bindings = getattr(work_repo, 'get_bindings', None)
                        if callable(get_bindings):
                            bindings_by_task = dict(
                                get_bindings('task', [task.id for task in rooted_tasks])
                            )
                        else:
                            get_binding = getattr(work_repo, 'get_binding', None)
                            if callable(get_binding):
                                bindings_by_task = {
                                    task.id: get_binding('task', task.id)
                                    for task in rooted_tasks
                                }
                    for task in rooted_tasks:
                        bound_root_ids: list[str] = []
                        binding = bindings_by_task.get(task.id)
                        if isinstance(binding, Mapping):
                            payload = binding.get('payload_json')
                            if isinstance(payload, Mapping):
                                refs = payload.get('operation_refs')
                                if isinstance(refs, Sequence) and not isinstance(
                                    refs, (str, bytes)
                                ):
                                    for ref in refs:
                                        if isinstance(ref, Mapping):
                                            rid = ref.get('root_id')
                                            if isinstance(rid, str) and rid in root_id_set:
                                                bound_root_ids.append(rid)
                        if not bound_root_ids and task.operation_id in root_id_set:
                            bound_root_ids.append(task.operation_id)
                        for rid in dict.fromkeys(bound_root_ids):
                            task_ids_by_root.setdefault(rid, []).append(task.id)

        serialized_import_warnings = [
            {
                'kind': warning.kind.value,
                'message': warning.message,
                'section_id': warning.section_id,
                'block_id': warning.block_id,
            }
            for warning in import_warnings
        ]
        serialized_result_warnings = [
            {
                'kind': entry.warning.kind.value,
                'message': entry.warning.message,
                'block_id': entry.block_id,
                'section_id': entry.section_id,
                'chapter_number': entry.chapter_number,
            }
            for entry in resolved_result_warnings
        ]
        llm_retries = sum(1 for call in calls if call.attempt > 1)
        failed_calls = [call for call in calls if not call.success]
        failed_by_stage: dict[str, int] = {}
        for call in failed_calls:
            stage_key = call.stage.value if hasattr(call.stage, 'value') else str(call.stage)
            failed_by_stage[stage_key] = failed_by_stage.get(stage_key, 0) + 1

        auto_applied = sum(1 for c in candidates if c.state == 'auto_applied')
        auto_rejected = sum(1 for c in candidates if c.state == 'auto_rejected')
        awaiting_candidates = sorted(
            (c for c in candidates if c.state == 'awaiting_human'),
            key=lambda c: (c.section_id, c.block_id, c.candidate_id),
        )
        awaiting_human_candidates: list[dict[str, Any]] = []
        for candidate in awaiting_candidates:
            review_reason = ''
            if isinstance(candidate.review, Mapping):
                raw_reason = candidate.review.get('reason')
                if isinstance(raw_reason, str):
                    review_reason = raw_reason.strip()
            awaiting_human_candidates.append(
                {
                    'candidate_id': candidate.candidate_id,
                    'section_id': candidate.section_id,
                    'block_id': candidate.block_id,
                    'proposal_sha256': candidate.proposal_sha256,
                    'input_sha256': candidate.input_sha256,
                    'review_reason': review_reason,
                }
            )

        sections_by_block: dict[str, str] = {}
        block_order: dict[str, int] = {}
        if document is not None:
            pos = 0
            for section in document.ordered_sections:
                for block in section.ordered_blocks:
                    sections_by_block[block.id] = section.id
                    block_order[block.id] = pos
                    pos += 1

        fallback_order = len(block_order)
        indexed_roots: list[tuple[int, str, dict[str, Any]]] = []
        for root in roots:
            attempts = attempts_by_root.get(root.id, ())
            has_unknown_or_sent = any(
                attempt.state in {'unknown', 'sent'} for attempt in attempts
            )
            manifest = root.manifest if isinstance(root.manifest, Mapping) else {}
            raw_policy = manifest.get('policy')
            policy = raw_policy if isinstance(raw_policy, Mapping) else {}
            raw_max_calls = policy.get('max_calls')
            limit = (
                int(raw_max_calls) + int(root.extra_calls)
                if isinstance(raw_max_calls, int) and not isinstance(raw_max_calls, bool)
                else None
            )
            ordered_blocks = manifest.get('ordered_blocks')
            section_id = None
            first_pos = fallback_order
            if (
                isinstance(ordered_blocks, Sequence)
                and not isinstance(ordered_blocks, (str, bytes))
                and ordered_blocks
            ):
                first_bid = str(ordered_blocks[0])
                first_pos = block_order.get(first_bid, fallback_order)
                first_section = sections_by_block.get(first_bid)
                if first_section is not None and all(
                    sections_by_block.get(str(bid)) == first_section
                    for bid in ordered_blocks
                ):
                    section_id = first_section
            indexed_roots.append(
                (
                    first_pos,
                    root.id,
                    {
                        'root_id': root.id,
                        'generation': root.generation,
                        'status': root.status,
                        'reason': root.reason,
                        'operation_kind': root.operation_kind,
                        'calls_used': root.calls_used,
                        'limit': limit,
                        'section_id': section_id,
                        'has_unknown_or_sent_attempts': has_unknown_or_sent,
                        'task_ids': task_ids_by_root.get(root.id, []),
                    },
                )
            )
        indexed_roots.sort(key=lambda item: (item[0], item[1]))
        recovery_roots = [entry for _, _, entry in indexed_roots]

        return {
            'book_id': book_id,
            'run_id': run.id if run is not None else None,
            'import_warnings': serialized_import_warnings,
            'result_warnings': serialized_result_warnings,
            'warnings_total': len(serialized_import_warnings) + len(serialized_result_warnings),
            'llm_calls_total': len(calls),
            'llm_retries': llm_retries,
            'llm_validation_rejections': len(failed_calls),
            'llm_failed_by_stage': dict(sorted(failed_by_stage.items())),
            'corrections': {
                'auto_applied': auto_applied,
                'auto_rejected': auto_rejected,
                'awaiting_human': len(awaiting_human_candidates),
                'awaiting_human_candidates': awaiting_human_candidates,
            },
            'ipa': {
                'db_total': int(ipa_db_total),
                'blocks_with_ipa': int(ipa_blocks_with_ipa),
            },
            'recovery_roots': recovery_roots,
        }


def diagnostics_for(unit_of_work):
    existing = getattr(unit_of_work, '_diagnostics_service', None)
    return existing if existing is not None else Diagnostics(unit_of_work)
