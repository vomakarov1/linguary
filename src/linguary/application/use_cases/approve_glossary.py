"""User glossary review and book processing start (PRD § 11-12, § 21.3).

`ApproveGlossary` displays the book glossary and manages four user actions per
item: accept suggested translation, correct it, lock as mandatory,
and skip the item as not requiring translation consistency. Each action persists
a `TermConcept` — the accepted decision; they differ in concept status and variant status.
While the glossary is being edited, decisions can be re-applied — both to items
already decided and to suggestions that did not require attention (PRD § 11, § 21.3).

`StartProcessing` completes the review: it rejects if unresolved items requiring attention
remain (PRD § 12), and otherwise freezes decisions into a snapshot
in `ProcessingRun`. From that point on, the book glossary is read-only — returning
it to editable status is only possible by rewinding to glossary review (P3.T7), which deletes
processing results.

Block processing itself is outside this use case: this opens the run with its snapshots,
while `TranslationUnit` processes in P3.T6.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from linguary.domain.book_conditions import thaw
from linguary.domain.glossary import _comparable_translation

from linguary.application.analysis_merge import (
    _collect_glossary_fact_conflicts,
    glossary_context_constraints,
)
from linguary.application.errors import GlossaryFactConflictError
from linguary.application.glossary_review import (
    GlossaryNotFoundError,
    GlossaryReview,
    GlossaryReviewError,
    GlossaryReviewItem,
    build_glossary_review,
    glossary_snapshot,
)
from linguary.application.correction_dto import CorrectionSnapshot, CorrectionSnapshotV2, parse_correction_snapshot
from linguary.application.mention_counter import mention_counter
from linguary.application.ports.persistence import BookRecord, UnitOfWork
from linguary.application.ports.pronunciation import valid_lookup_form
from linguary.domain import (
    BookEvent,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    TermConcept,
    TermStatus,
    TermVariant,
    apply_book_event,
    glossary_key,
)
from linguary.domain.name_translation import NameTranslationPolicy
from linguary.domain.pronunciation import canonicalize_pronunciation_apostrophes
from linguary.domain.pronunciation_normalize import validate_learner_ipa

#: Factory for IDs of persisted glossary records and processing runs.
type IdFactory = Callable[[], str]

#: Book statuses where glossary decisions remain editable (PRD § 11).
EDITABLE_STATUSES: frozenset[BookStatus] = frozenset(
    {BookStatus.GLOSSARY_REVIEW, BookStatus.READY_TO_PROCESS}
)


class GlossaryDecision(StrEnum):
    """User action for a glossary item (PRD § 12)."""

    ACCEPT = "accept"
    CORRECT = "correct"
    LOCK = "lock"
    SKIP = "skip"


#: Status of the concept and its variant after each action. `skip` leaves the item
#: as an optional hint: user decided consistency is not required,
#: and the model-suggested variant remains in the glossary without binding force (PRD § 12).
DECISION_STATUSES: dict[GlossaryDecision, TermStatus] = {
    GlossaryDecision.ACCEPT: TermStatus.APPROVED,
    GlossaryDecision.CORRECT: TermStatus.APPROVED,
    GlossaryDecision.LOCK: TermStatus.LOCKED,
    GlossaryDecision.SKIP: TermStatus.SUGGESTED,
}


@dataclass(frozen=True, slots=True)
class GlossaryDecisionCommand:
    """User decision for a single book glossary item.

    `translation` is only used for corrections: other actions work with an already known
    variant — suggested by the model or preserved from a previous decision. `concept_id`
    links the HTTP command to the displayed item and preserves its ID upon the first decision;
    direct use case invocations can continue working by source text.

    `note` is a translation guideline for the item. `None` means "leave existing unchanged",
    and a provided string replaces it completely, including an empty string: the user can
    clear a guideline just as they can set one (PRD § 11). The exception is skipping an item
    without an existing decision: the model-suggested guideline was not confirmed by the user,
    and skipping does not save it.

    `type` is the concept type corrected by the user. Like `translation`, it is only
    accepted during correction: a model classification mistake ("dessert — character")
    is corrected in the same action as the translation variant.
    """

    book_id: str
    decision: GlossaryDecision
    source_text: str | None = None
    translation: str | None = None
    concept_id: str | None = None
    note: str | None = None
    type: ConceptType | None = None
    pronunciation_ipa: str | None = None

    def __post_init__(self) -> None:
        has_source = bool(self.source_text and self.source_text.strip())
        has_concept = bool(self.concept_id and self.concept_id.strip())
        if not has_source and not has_concept:
            raise GlossaryReviewError(
                "команда решения по глоссарию должна содержать source_text или concept_id"
            )


@dataclass(frozen=True, slots=True)
class GlossaryNoteCommand:
    """Editing translation note for a single glossary item (PRD § 11)."""

    book_id: str
    concept_id: str | None = None
    note: str = ""
    source_text: str | None = None

    def __post_init__(self) -> None:
        has_source = bool(self.source_text and self.source_text.strip())
        has_concept = bool(self.concept_id and self.concept_id.strip())
        if not has_source and not has_concept:
            raise GlossaryReviewError(
                "команда пометы глоссария должна содержать source_text или concept_id"
            )


#: Single operation accepted by `ApproveGlossary.apply_batch`.
type GlossaryBatchOperation = GlossaryDecisionCommand | GlossaryNoteCommand


@dataclass(frozen=True, slots=True)
class StartProcessingCommand:
    """Command to start processing a book."""

    book_id: str


class ApproveGlossary:
    """Presents book glossary and saves user decisions (PRD § 12)."""

    def __init__(
        self,
        *,
        unit_of_work: UnitOfWork,
        glossary_confidence_threshold: float,
        glossary_review_min_mentions: int = 5,
        glossary_review_min_chapters: int = 3,
        id_factory: IdFactory | None = None,
    ) -> None:
        self._unit_of_work = unit_of_work
        self._glossary_confidence_threshold = glossary_confidence_threshold
        self._glossary_review_min_mentions = glossary_review_min_mentions
        self._glossary_review_min_chapters = glossary_review_min_chapters
        self._id_factory = id_factory or _new_id

    def review(self, book_id: str) -> GlossaryReview:
        """Book glossary along with already accepted decisions."""
        with getattr(
            self._unit_of_work, "read_transaction", self._unit_of_work.transaction
        )() as transaction:
            book = _book(transaction, book_id)
            return replace(
                _load_review(
                    transaction,
                    book_id,
                    confidence_threshold=self._glossary_confidence_threshold,
                    min_mentions=self._glossary_review_min_mentions,
                    min_chapters=self._glossary_review_min_chapters,
                ),
                book_status=book.status,
                is_editable=book.status in EDITABLE_STATUSES,
            )

    def __call__(self, command: GlossaryDecisionCommand) -> TermConcept:
        """Saves user decision for a single glossary item."""
        with self._unit_of_work.transaction() as transaction:
            book = _book(transaction, command.book_id)
            _ensure_editable(book)
            analyses = transaction.analyses.list_for_book(command.book_id)
            conditions = (
                work.latest_conditions(command.book_id)
                if (work := getattr(transaction, "work", None)) is not None
                else None
            )
            document = transaction.documents.get(command.book_id)
            count_mentions = (
                mention_counter(document)
                if document is not None
                else None
            )
            review = _load_review(
                transaction,
                command.book_id,
                confidence_threshold=self._glossary_confidence_threshold,
                min_mentions=self._glossary_review_min_mentions,
                min_chapters=self._glossary_review_min_chapters,
                analyses=analyses,
                count_mentions=count_mentions,
                conditions=conditions,
                document=document,
            )
            item, command = _resolve_decision_item(review, command)
            concept = self._decide(
                item,
                command,
                book=book,
                pronunciation_variant=_pronunciation_variant(conditions),
            )
            transaction.glossary.save(concept)
            _drop_superseded(transaction, item)
            _complete_review_if_ready(
                transaction,
                book,
                confidence_threshold=self._glossary_confidence_threshold,
                min_mentions=self._glossary_review_min_mentions,
                min_chapters=self._glossary_review_min_chapters,
                analyses=analyses,
                count_mentions=count_mentions,
                conditions=conditions,
                document=document,
                review=review,
                resolved_keys=(item.source_text,),
            )
        return concept

    def accept_all_awaiting(self, book_id: str) -> tuple[TermConcept, ...]:
        """Accepts suggested translations for all items awaiting decision (PRD § 12).

        Batch action runs in a single transaction and over a single assembled glossary:
        per-item invocation would reassemble the whole book glossary for each item.
        """
        with self._unit_of_work.transaction() as transaction:
            book = _book(transaction, book_id)
            _ensure_editable(book)
            analyses = transaction.analyses.list_for_book(book_id)
            conditions = (
                work.latest_conditions(book_id)
                if (work := getattr(transaction, "work", None)) is not None
                else None
            )
            document = transaction.documents.get(book_id)
            count_mentions = (
                mention_counter(document)
                if document is not None
                else None
            )
            review = _load_review(
                transaction,
                book_id,
                confidence_threshold=self._glossary_confidence_threshold,
                min_mentions=self._glossary_review_min_mentions,
                min_chapters=self._glossary_review_min_chapters,
                analyses=analyses,
                count_mentions=count_mentions,
                conditions=conditions,
                document=document,
            )
            awaiting_items = review.awaiting_decision
            concepts = tuple(
                self._decide(
                    item,
                    GlossaryDecisionCommand(
                        book_id=book_id,
                        decision=GlossaryDecision.ACCEPT,
                        source_text=item.source_text,
                        concept_id=item.concept_id,
                    ),
                    book=book,
                )
                for item in awaiting_items
            )
            for concept in concepts:
                transaction.glossary.save(concept)
            for item in awaiting_items:
                _drop_superseded(transaction, item)
            _complete_review_if_ready(
                transaction,
                book,
                confidence_threshold=self._glossary_confidence_threshold,
                min_mentions=self._glossary_review_min_mentions,
                min_chapters=self._glossary_review_min_chapters,
                analyses=analyses,
                count_mentions=count_mentions,
                conditions=conditions,
                document=document,
                review=review,
                resolved_keys=(item.source_text for item in awaiting_items),
            )
        return concepts

    def apply_batch(
        self, book_id: str, operations: Iterable[GlossaryBatchOperation]
    ) -> tuple[TermConcept, ...]:
        """Applies decision and note operations atomically in a single transaction."""
        batch = tuple(operations)
        with self._unit_of_work.transaction() as transaction:
            book = _book(transaction, book_id)
            _ensure_editable(book)
            analyses = transaction.analyses.list_for_book(book_id)
            work = getattr(transaction, "work", None)
            conditions = work.latest_conditions(book_id) if work is not None else None
            document = transaction.documents.get(book_id)
            count_mentions = mention_counter(document) if document is not None else None
            review_kwargs: dict[str, Any] = dict(
                confidence_threshold=self._glossary_confidence_threshold,
                min_mentions=self._glossary_review_min_mentions,
                min_chapters=self._glossary_review_min_chapters,
                analyses=analyses,
                count_mentions=count_mentions,
                conditions=conditions,
                document=document,
            )
            review = _load_review(transaction, book_id, **review_kwargs)
            items_list = list(review.items)
            index_by_key = {glossary_key(it.source_text): i for i, it in enumerate(items_list)}
            current_review = review
            concepts: list[TermConcept] = []
            superseded_ids: list[str] = []
            seen_superseded: set[str] = set()
            resolved_keys: list[str] = []

            pronunciation_variant = _pronunciation_variant(conditions)
            for op in batch:
                if not isinstance(op, (GlossaryDecisionCommand, GlossaryNoteCommand)):
                    raise GlossaryReviewError(f"неподдерживаемая операция глоссария: {type(op).__name__}")
                if op.book_id != book_id:
                    raise GlossaryReviewError(
                        f"операция пакетного обновления относится к книге {op.book_id!r}, а не к {book_id!r}"
                    )
                if isinstance(op, GlossaryDecisionCommand):
                    item, resolved_cmd = _resolve_decision_item(current_review, op)
                    concept = self._decide(
                        item,
                        resolved_cmd,
                        book=book,
                        pronunciation_variant=pronunciation_variant,
                    )
                    drop_superseded = item.superseded_decisions
                    resolved_keys.append(item.source_text)
                else:
                    item = _resolve_item(
                        current_review, book_id=book_id, source_text=op.source_text, concept_id=op.concept_id
                    )
                    concept = self._with_note(item, op.note.strip(), book=book)
                    drop_superseded = item.superseded_decisions if item.decision is None else ()
                    if item.decision is None:
                        resolved_keys.append(item.source_text)

                concepts.append(concept)
                for old in drop_superseded:
                    if old.id not in seen_superseded:
                        seen_superseded.add(old.id)
                        superseded_ids.append(old.id)
                idx = index_by_key[glossary_key(item.source_text)]
                items_list[idx] = replace(
                    item,
                    concept_id=concept.id,
                    decision=concept,
                    superseded_decisions=() if drop_superseded else item.superseded_decisions,
                )
                current_review = replace(current_review, items=tuple(items_list))

            for concept in concepts:
                transaction.glossary.save(concept)
            for old_id in superseded_ids:
                transaction.glossary.delete(old_id)
            _complete_review_if_ready(
                transaction, book, **review_kwargs, review=review, resolved_keys=resolved_keys
            )
        return tuple(concepts)

    def set_note(self, command: GlossaryNoteCommand) -> TermConcept:
        """Updates translation note for an item without modifying the decision itself.

        Notes are edited separately from decisions because they outlive them: a character's
        gender may become apparent only after several chapters, while their name's translation
        has already been approved. This cannot be done via normal decision — re-applying `accept`
        would revert to model-suggested variant and overwrite user correction.
        """
        with self._unit_of_work.transaction() as transaction:
            book = _book(transaction, command.book_id)
            _ensure_editable(book)
            analyses = transaction.analyses.list_for_book(command.book_id)
            conditions = (
                work.latest_conditions(command.book_id)
                if (work := getattr(transaction, "work", None)) is not None
                else None
            )
            document = transaction.documents.get(command.book_id)
            count_mentions = (
                mention_counter(document)
                if document is not None
                else None
            )
            review = _load_review(
                transaction,
                command.book_id,
                confidence_threshold=self._glossary_confidence_threshold,
                min_mentions=self._glossary_review_min_mentions,
                min_chapters=self._glossary_review_min_chapters,
                analyses=analyses,
                count_mentions=count_mentions,
                conditions=conditions,
                document=document,
            )
            item = _resolve_item(
                review,
                book_id=command.book_id,
                source_text=command.source_text,
                concept_id=command.concept_id,
            )
            concept = self._with_note(item, command.note.strip(), book=book)
            transaction.glossary.save(concept)
            if item.decision is None:
                _drop_superseded(transaction, item)
                _complete_review_if_ready(
                    transaction,
                    book,
                    confidence_threshold=self._glossary_confidence_threshold,
                    min_mentions=self._glossary_review_min_mentions,
                    min_chapters=self._glossary_review_min_chapters,
                    analyses=analyses,
                    count_mentions=count_mentions,
                    conditions=conditions,
                    document=document,
                    review=review,
                    resolved_keys=(item.source_text,),
                )
        return concept

    def _with_note(
        self, item: GlossaryReviewItem, note: str, *, book: BookRecord
    ) -> TermConcept:
        """Glossary concept with new note.

        There may not yet be an explicit decision for the item: adding a note to a model-suggested
        variant constitutes a user decision, so the item becomes approved with the suggested variant.
        """
        if item.decision is not None:
            return replace(item.decision, note=note)
        concept_id = item.concept_id
        return TermConcept(
            id=concept_id,
            book_id=book.id,
            type=item.type,
            canonical_source_text=item.source_text,
            status=TermStatus.APPROVED,
            note=note,
            variants=(
                TermVariant(
                    concept_id=concept_id,
                    language=book.target_language,
                    text=item.suggested_translation,
                    status=TermStatus.APPROVED,
                ),
            ),
        )

    def complete_if_ready(self, book_id: str) -> None:
        """Completes glossary review if no mandatory decisions remain."""
        with self._unit_of_work.transaction() as transaction:
            book = _book(transaction, book_id)
            _ensure_editable(book)
            _complete_review_if_ready(
                transaction,
                book,
                confidence_threshold=self._glossary_confidence_threshold,
                min_mentions=self._glossary_review_min_mentions,
                min_chapters=self._glossary_review_min_chapters,
            )

    def _decide(
        self,
        item: GlossaryReviewItem,
        command: GlossaryDecisionCommand,
        *,
        book: BookRecord,
        pronunciation_variant: str = "uk",
    ) -> TermConcept:
        """Glossary concept resulting from user decision.

        A repeated decision on the same item rewrites the concept completely:
        concept ID is preserved, while status and translation variant are replaced.
        Concept type is only changed by correction; other decisions preserve previous type.
        """
        status = DECISION_STATUSES[command.decision]
        concept_id = item.decision.id if item.decision is not None else (
            command.concept_id or self._id_factory()
        )
        concept_type = _concept_type(item, command)
        translation = _translation(item, command, language=book.target_language)
        pronunciation_ipa = _decision_pronunciation_ipa(
            item, command, variant=pronunciation_variant
        )
        return TermConcept(
            id=concept_id,
            book_id=book.id,
            type=concept_type,
            canonical_source_text=item.source_text,
            status=status,
            note=_decision_note(item, command),
            pronunciation_ipa=pronunciation_ipa,
            variants=(
                TermVariant(
                    concept_id=concept_id,
                    language=book.target_language,
                    text=translation,
                    status=status,
                ),
            ),
        )


_CORRECTION_ROUTE_KEYS = frozenset({"provider", "base_url", "proxy", "route_id"})
_SUPPORTED_CORRECTION_MODES = frozenset({"full", "flagged_only", "off"})


class StartProcessing:
    """Freezes glossary decisions and initiates book processing run (PRD § 11-12)."""

    def __init__(
        self,
        *,
        unit_of_work: UnitOfWork,
        glossary_confidence_threshold: float,
        llm_settings_snapshot: LLMSettingsSnapshot,
        correction_snapshot: CorrectionSnapshot | CorrectionSnapshotV2 | None = None,
        correction_mode: Literal["full", "flagged_only", "off"] = "full",
        glossary_review_min_mentions: int = 5,
        glossary_review_min_chapters: int = 3,
        id_factory: IdFactory | None = None,
        book_conditions=None,
        validate_route: Callable[[Mapping[str, Any] | None], None] | None = None,
    ) -> None:
        self._unit_of_work = unit_of_work
        self._book_conditions = book_conditions
        self._validate_route = validate_route
        self._glossary_confidence_threshold = glossary_confidence_threshold
        self._glossary_review_min_mentions = glossary_review_min_mentions
        self._glossary_review_min_chapters = glossary_review_min_chapters
        self._llm_settings_snapshot = llm_settings_snapshot
        normalized_mode = correction_mode.strip().lower() if isinstance(correction_mode, str) else ""
        if normalized_mode not in _SUPPORTED_CORRECTION_MODES:
            raise ValueError(f"неподдерживаемый режим коррекции: {correction_mode!r}")
        self._correction_mode = normalized_mode
        if self._correction_mode != "off" and book_conditions is not None and correction_snapshot is None:
            from linguary.application.book_conditions import ConditionsError
            raise ConditionsError('correction_policy_unavailable')
        self._correction_snapshot = (
            None
            if self._correction_mode == "off" or correction_snapshot is None
            else parse_correction_snapshot(correction_snapshot.to_payload())
        )
        self._id_factory = id_factory or _new_id

    def __call__(self, command: StartProcessingCommand) -> ProcessingRun:
        """Creates an active processing run with snapshots of glossary and LLM settings.

        Rejection can originate from three places: unhandled items requiring attention
        (PRD § 12), an already active run for the book (ADR § 3), and book states from which
        processing cannot be launched (ALG-06).
        """
        with self._unit_of_work.transaction() as transaction:
            book = _book(transaction, command.book_id)
            conditions = None if self._book_conditions is None else self._book_conditions.require(book.id, transaction=transaction)
            if self._book_conditions is not None and conditions is None:
                from linguary.application.book_conditions import ConditionsError
                raise ConditionsError('conditions_unavailable')
            if conditions is not None and self._validate_route is not None:
                self._validate_route(conditions.payload.get('route'))
            snapshot = self._llm_settings_snapshot
            if conditions is not None:
                payload = conditions.payload
                snapshot = LLMSettingsSnapshot(provider=payload['route']['provider'], model=payload['models']['processing'],
                    temperature=payload['llm_parameters']['temperature'], max_output_tokens=payload['llm_parameters']['max_output_tokens'])
            if transaction.runs.active_for_book(book.id) is not None:
                raise GlossaryReviewError(f"у книги {book.id} уже идёт обработка")
            analyses = transaction.analyses.list_for_book(book.id)
            review = _load_review(
                transaction,
                book.id,
                confidence_threshold=self._glossary_confidence_threshold,
                min_mentions=self._glossary_review_min_mentions,
                min_chapters=self._glossary_review_min_chapters,
                analyses=analyses,
                conditions=conditions,
            )
            review.ensure_complete()
            frozen_glossary = glossary_snapshot(review, language=book.target_language)
            _ensure_no_glossary_fact_conflicts(
                analyses,
                frozen_glossary.mandatory_entries,
            )
            started = _status_after_start(book.status)
            run = ProcessingRun(
                id=self._id_factory(),
                book_id=book.id,
                status=ProcessingRunStatus.ACTIVE,
                glossary_snapshot=frozen_glossary,
                llm_settings_snapshot=snapshot,
            )
            transaction.runs.add(run)
            if conditions is not None:
                from linguary.application.book_conditions import payload_digest
                glossary = run.glossary_snapshot.to_digest_payload()
                is_english_help = bool(conditions.payload.get('english_help', False))
                skip_correction_for_english_help = (
                    is_english_help and self._correction_mode != "off"
                )
                effective_correction_mode = (
                    "off" if skip_correction_for_english_help else self._correction_mode
                )
                payload_dict: dict[str, object] = {
                    'schema_version': 1,
                    'glossary_snapshot': glossary,
                    'glossary_sha256': payload_digest(glossary),
                    'note_numbering': 'story-v1',
                    'correction_mode': effective_correction_mode,
                }
                if skip_correction_for_english_help:
                    payload_dict['configured_correction_mode'] = self._correction_mode
                    payload_dict['correction_skipped_reason'] = 'english_help_unsupported'
                if (
                    effective_correction_mode != "off"
                    and self._correction_snapshot is not None
                ):
                    corr_payload = self._correction_snapshot.to_payload()
                    pinned_route = conditions.payload.get('route')
                    if (
                        isinstance(pinned_route, Mapping)
                        and frozenset(pinned_route) == _CORRECTION_ROUTE_KEYS
                    ):
                        corr_payload = {**corr_payload, 'route': thaw(pinned_route)}
                    payload_dict['correction'] = corr_payload
                transaction.work.bind('run', run.id, book_id=book.id, conditions_id=conditions.id,
                    payload=payload_dict)
            transaction.books.save(replace(book, status=started))
        return run


def _ensure_no_glossary_fact_conflicts(
    analyses: Sequence[ChapterAnalysis],
    mandatory_entries: Sequence[Any],
) -> None:
    """Rejects contradictory glossary gender/speaker facts before creating a run."""
    if not mandatory_entries:
        return
    mandatory_facts = glossary_context_constraints(mandatory_entries)
    if not mandatory_facts:
        return
    per_section: list[tuple[str, list[str]]] = []
    for analysis in analyses:
        plan = analysis.content_plan
        if plan is None or plan.version != 3:
            continue
        details, _block_ids = _collect_glossary_fact_conflicts(
            plan.context_facts, mandatory_facts
        )
        if details:
            per_section.append((analysis.section_id, details))
    if not per_section:
        return
    if len(per_section) == 1:
        section_id, details = per_section[0]
        raise GlossaryFactConflictError(section_id=section_id, conflicts=details)
    combined = [
        f"{section_id} / {detail}"
        for section_id, details in per_section
        for detail in details
    ]
    raise GlossaryFactConflictError(section_id=None, conflicts=combined)


def _load_review(
    transaction: UnitOfWork, book_id: str, *, confidence_threshold: float,
    min_mentions: int = 5, min_chapters: int = 3,
    analyses: Sequence[ChapterAnalysis] | None = None,
    count_mentions: Callable[[Iterable[str]], int] | None = None,
    conditions=None,
    document: CanonicalDocument | None = None,
) -> GlossaryReview:
    """Book glossary assembled in open transaction."""
    if conditions is None and (work := getattr(transaction, "work", None)) is not None:
        conditions = work.latest_conditions(book_id)
    policy = None
    if conditions is not None:
        from linguary.application.book_conditions import ConditionsError
        payload = conditions.payload
        checks = payload.get("checks", {})
        confidence_threshold = checks.get("glossary_confidence_threshold", confidence_threshold)
        min_mentions = checks.get("glossary_review_min_mentions", min_mentions)
        min_chapters = checks.get("glossary_review_min_chapters", min_chapters)
        if "name_translation_policy" in payload:
            try:
                policy = NameTranslationPolicy(**thaw(payload["name_translation_policy"]))
            except (TypeError, ValueError):
                raise ConditionsError("conditions_unavailable") from None
    if analyses is None:
        analyses = transaction.analyses.list_for_book(book_id)
    if document is None:
        document = transaction.documents.get(book_id)
    if count_mentions is None and document is not None:
        count_mentions = mention_counter(document)
    return build_glossary_review(
        book_id=book_id,
        analyses=analyses,
        confidence_threshold=confidence_threshold,
        decisions=transaction.glossary.list_for_book(book_id),
        count_mentions=count_mentions,
        min_mentions=min_mentions,
        min_chapters=min_chapters,
        name_translation_policy=policy,
        conditions_id=conditions.id if conditions is not None else None,
        document=document,
    )


def _book(transaction: UnitOfWork, book_id: str) -> BookRecord:
    """Book record in open transaction."""
    book = transaction.books.get(book_id)
    if book is None:
        raise GlossaryNotFoundError(f"книги {book_id} нет в хранилище")
    return book


def _complete_review_if_ready(
    transaction: UnitOfWork,
    book: BookRecord,
    *,
    confidence_threshold: float,
    min_mentions: int = 5,
    min_chapters: int = 3,
    analyses: Sequence[ChapterAnalysis] | None = None,
    count_mentions: Callable[[Iterable[str]], int] | None = None,
    conditions=None,
    document: CanonicalDocument | None = None,
    review: GlossaryReview | None = None,
    resolved_keys: Iterable[str] = (),
) -> None:
    """Transitions book to ready to process after closing all mandatory decisions."""
    if book.status is not BookStatus.GLOSSARY_REVIEW:
        return
    if review is None:
        review = _load_review(
            transaction,
            book.id,
            confidence_threshold=confidence_threshold,
            min_mentions=min_mentions,
            min_chapters=min_chapters,
            analyses=analyses,
            count_mentions=count_mentions,
            conditions=conditions,
            document=document,
        )
        is_complete = review.is_complete
    else:
        resolved = {glossary_key(key) for key in resolved_keys}
        is_complete = all(
            glossary_key(item.source_text) in resolved
            for item in review.awaiting_decision
        )
    if is_complete:
        transaction.books.save(
            replace(
                book,
                status=apply_book_event(
                    book.status, BookEvent.GLOSSARY_REVIEW_COMPLETED
                ),
            )
        )


def _ensure_editable(book: BookRecord) -> None:
    """Checks that the book glossary is still editable (PRD § 11, § 21.3).

    After processing starts, decisions are frozen in the run snapshot, and the review screen
    is read-only: returning glossary to editable state requires rewinding to glossary review,
    which deletes processing results.
    """
    if book.status not in EDITABLE_STATUSES:
        raise GlossaryReviewError(
            f"глоссарий книги {book.id} в состоянии {book.status} доступен только "
            f"для чтения: чтобы изменить решения, вернитесь к проверке глоссария"
        )


def _drop_superseded(transaction: UnitOfWork, item: GlossaryReviewItem) -> None:
    """Removes previous decisions for other spellings of the item after a new decision.

    Until user makes a new decision, diverging decisions are shown as conflicts;
    the new decision applies to the whole item, and previous decisions no longer apply.
    """
    for concept in item.superseded_decisions:
        transaction.glossary.delete(concept.id)


def _concept_type(
    item: GlossaryReviewItem, command: GlossaryDecisionCommand
) -> ConceptType:
    """Concept type after decision: user corrected or previous."""
    if command.type is not None and command.decision is not GlossaryDecision.CORRECT:
        raise GlossaryReviewError(
            f"действие {command.decision} по элементу {item.source_text!r} типа понятия "
            f"не принимает: тип меняется исправлением"
        )
    return command.type or item.concept_type


def _resolve_item(
    review: GlossaryReview, *, book_id: str, source_text: str | None, concept_id: str | None
) -> GlossaryReviewItem:
    """Resolves a glossary item by source text or concept ID."""
    if source_text is not None and source_text.strip():
        item = review.item_for(source_text)
        if item is None:
            raise GlossaryNotFoundError(f"в глоссарии книги {book_id} нет элемента {source_text!r}")
        if concept_id is not None and concept_id != item.concept_id:
            raise GlossaryNotFoundError(f"в глоссарии книги {book_id} нет понятия {concept_id!r}")
        return item
    cleaned_id = (concept_id or "").strip()
    item = review.item_for_concept(concept_id or "") or review.item_for_concept(cleaned_id)
    if item is None:
        raise GlossaryNotFoundError(f"в глоссарии книги {book_id} нет понятия {concept_id!r}")
    return item


def _resolve_decision_item(
    review: GlossaryReview, command: GlossaryDecisionCommand
) -> tuple[GlossaryReviewItem, GlossaryDecisionCommand]:
    """Resolves a review item for a decision command and normalizes ID-only commands."""
    item = _resolve_item(
        review, book_id=command.book_id, source_text=command.source_text, concept_id=command.concept_id
    )
    if not (command.source_text and command.source_text.strip()):
        command = replace(command, source_text=item.source_text, concept_id=item.concept_id)
    return item, command


def _pronunciation_variant(conditions: Any) -> str:
    """Configured pronunciation variant for IPA validation, defaulting to `uk`."""
    payload = getattr(conditions, "payload", None) if conditions is not None else None
    if isinstance(payload, Mapping):
        variant = payload.get("pronunciation_variant")
        if variant in {"uk", "us"}:
            return variant
    return "uk"


def _decision_pronunciation_ipa(
    item: GlossaryReviewItem,
    command: GlossaryDecisionCommand,
    *,
    variant: str,
) -> str | None:
    """Approved IPA after user decision: validated on set, preserved on omit, cleared on skip/empty."""
    if command.decision is GlossaryDecision.SKIP:
        if command.pronunciation_ipa is not None:
            raise GlossaryReviewError(
                f"действие skip по элементу {item.source_text!r} не принимает транскрипцию IPA"
            )
        return None
    if command.pronunciation_ipa is None:
        if item.decision is not None and item.decision.status.is_user_decision:
            return item.decision.pronunciation_ipa
        return None
    if command.pronunciation_ipa == "":
        return None
    canonical_form = canonicalize_pronunciation_apostrophes(item.source_text.strip())
    if not valid_lookup_form(canonical_form):
        raise GlossaryReviewError(
            f"транскрипция IPA поддерживается только для однословных терминов "
            f"без пробелов и знаков препинания: {item.source_text!r}"
        )
    return validate_learner_ipa(command.pronunciation_ipa, variant=variant)


def _decision_note(item: GlossaryReviewItem, command: GlossaryDecisionCommand) -> str:
    """Translation note after user decision.

    An explicitly provided note replaces the current one. Without one, the decision preserves
    the previous decision's note, or for the first decision — the note suggested by chapters:
    approving an item with a shown note implies agreeing with it. Skipping an item
    without a decision does not preserve the suggested note: user did not confirm it,
    and it should not pass to processing. Correcting an undecided item to a different
    translation without an explicit note clears the model's suggested note because it may
    contradict the user's new translation (e.g., grammatical gender of a replaced phrase).
    """
    if command.note is not None:
        return command.note.strip()
    if item.decision is not None:
        return item.decision.note
    if command.decision is GlossaryDecision.SKIP:
        return ""
    if (
        command.decision is GlossaryDecision.CORRECT
        and _comparable_translation(command.translation or "")
        != _comparable_translation(item.suggested_translation)
    ):
        return ""
    return item.suggested_note


def _translation(
    item: GlossaryReviewItem, command: GlossaryDecisionCommand, *, language: str
) -> str:
    """Translation variant text after user decision.

    `correct` uses submitted text, `accept` uses model suggestion, and `lock` and `skip`
    preserve text of previous decision if one existed: lock and skip change the item's
    status rather than its translation.
    """
    corrected = (command.translation or "").strip()
    if command.decision is GlossaryDecision.CORRECT:
        if not corrected:
            raise GlossaryReviewError(
                f"исправление элемента {item.source_text!r} не содержит варианта перевода"
            )
        return corrected
    if corrected:
        raise GlossaryReviewError(
            f"действие {command.decision} по элементу {item.source_text!r} варианта "
            f"перевода не принимает: исправление — отдельное действие"
        )
    if command.decision is GlossaryDecision.ACCEPT:
        return item.suggested_translation
    previous = item.decision.variant_for(language) if item.decision is not None else None
    return previous.text if previous is not None else item.suggested_translation


def _status_after_start(status: BookStatus) -> BookStatus:
    """Book status after starting processing (ALG-06).

    Completing glossary review and starting the run are two transition table rows,
    but a single user action. A book in a state where processing cannot start
    is rejected by the domain (409 in Web UI).
    """
    if status is BookStatus.GLOSSARY_REVIEW:
        status = apply_book_event(status, BookEvent.GLOSSARY_REVIEW_COMPLETED)
    return apply_book_event(status, BookEvent.PROCESSING_RUN_STARTED)


def _new_id() -> str:
    """ID for new glossary concept or processing run."""
    return str(uuid4())


__all__ = [
    "DECISION_STATUSES",
    "EDITABLE_STATUSES",
    "ApproveGlossary",
    "GlossaryBatchOperation",
    "GlossaryDecision",
    "GlossaryDecisionCommand",
    "GlossaryNoteCommand",
    "IdFactory",
    "StartProcessing",
    "StartProcessingCommand",
]
