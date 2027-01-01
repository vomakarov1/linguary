"""Current correction coverage and transactional recovery of required chapter work."""

from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields, replace
from hashlib import sha256
import json
import re
from typing import Any
from uuid import uuid4

from linguary.application.a2_core_vocab import non_core_a2_words
from linguary.application.block_processing import note_numbering_from_binding
from linguary.application.chapter_instructions import (
    prior_book_address_rules,
    legacy_book_address_rules,
    prior_book_lexical_rules,
    prior_story_analyses,
    prior_story_section_ids,
)
from linguary.application.context_builder import (
    _extract_word_stems,
    _matches_chapter_text,
    textual_blocks,
)
from linguary.application.correction_dto import CorrectionSnapshot, CorrectionSnapshotV2, parse_correction_snapshot
from linguary.application.llm_dto import SegmentTranslationResponse
from linguary.application.verse import detect_verse_stanza_runs
from linguary.domain import (
    BlockProcessingResult, BlockTreatment, BlockType, BookStatus, CanonicalDocument, ChapterAnalysis,
    ConceptType, DocumentBlock, DocumentSection, DomainError, ProcessingRun, ProcessingTask,
    TaskStatus, TaskType, glossary_key,
)
from linguary.domain.book_conditions import BookConditions, WorkStateError, thaw
from linguary.domain.content_plan import canonical_sha
from linguary.domain.correction import (
    DEFAULT_CORRECTION_MAX_REQUEST_BYTES as DEFAULT_CORRECTION_MAX_REQUEST_BYTES,
    CorrectionCheck,
    correction_policy,
    correction_task_identity,
    is_candidate_correction_policy,
)

_SCOPED_RECONCILE_SECTION_ID: ContextVar[str | None] = ContextVar('_SCOPED_RECONCILE_SECTION_ID', default=None)


@contextmanager
def _scoped_reconcile_section(section_id: str | None):
    token = _SCOPED_RECONCILE_SECTION_ID.set(section_id)
    try:
        yield
    finally:
        _SCOPED_RECONCILE_SECTION_ID.reset(token)


def original_block_payload(block):
    payload = {field.name: getattr(block, field.name) for field in fields(block)}
    payload['source_reference'] = asdict(block.source_reference)
    payload['inline_annotations'] = [asdict(annotation) for annotation in block.inline_annotations]
    payload['attributes'] = dict(block.attributes)
    payload['segments'] = [asdict(segment) for segment in block.segments]
    return payload


def segments_for_correction_request(result: Mapping) -> list[dict] | None:
    """Slots of a multi-segment block. A one-span block keeps the whole-block shape."""
    treatments = tuple(result.get('segment_treatments') or ())
    translations = tuple(result.get('segment_translations') or ())
    if len(treatments) < 2 and len(translations) < 2:
        return None
    return [
        {'index': index, 'translated_text': text}
        for index, text in enumerate(translations, start=1)
        if isinstance(text, str) and text.strip()
    ]


def merge_corrected_segments(previous, returned) -> tuple[SegmentTranslationResponse, ...]:
    """A returned index replaces that slot. An omitted index keeps the stored text."""
    stored = tuple(getattr(previous, 'segment_translations', ()) or ())
    returned_segments = tuple(returned or ())
    returned_indexes = {segment.index for segment in returned_segments}
    kept = tuple(
        SegmentTranslationResponse(index, text)
        for index, text in enumerate(stored, start=1)
        if isinstance(text, str) and text.strip() and index not in returned_indexes
    )
    return returned_segments + kept


def translation_covers_anchor(result, anchor, block) -> bool:
    """True when the anchor starts inside a TRANSLATE span of this block."""
    if block is None or getattr(anchor, 'block_id', None) != block.id:
        return False
    segments = tuple(getattr(block, 'segments', ()) or ())
    treatments = tuple(getattr(result, 'segment_treatments', ()) or ())
    if len(segments) >= 2 and len(treatments) == len(segments):
        for span, treatment in zip(segments, treatments, strict=True):
            if span.start <= anchor.start < span.end:
                return treatment is BlockTreatment.TRANSLATE
        return False
    if len(segments) >= 2 and not treatments:
        if getattr(result, 'treatment', None) is BlockTreatment.TRANSLATE:
            for span in segments:
                if span.start <= anchor.start < span.end:
                    return True
        return False
    return bool(getattr(result, 'translated_text', None))


_HEAD_NOUN_STOP_WORDS = frozenset({
    'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'and', 'or', 'by', 'with', 'from',
})
_TERM_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё0-9'’-]*")


def _entry_candidate_terms(entry: Any) -> list[str]:
    if isinstance(entry, Mapping):
        terms: list[str] = []
        for key in ('source_text', 'canonical_source_text', 'term', 'original'):
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                terms.append(value.strip())
        for list_key in ('surface_forms', 'source_variants', 'variants', 'spellings', 'aliases'):
            values = entry.get(list_key)
            if isinstance(values, (list, tuple)):
                for item in values:
                    if isinstance(item, str) and item.strip():
                        terms.append(item.strip())
                    elif isinstance(item, Mapping):
                        for subkey in ('source_text', 'text', 'form'):
                            subval = item.get(subkey)
                            if isinstance(subval, str) and subval.strip():
                                terms.append(subval.strip())
        return terms
    terms = []
    source_text = getattr(entry, 'source_text', None)
    if isinstance(source_text, str) and source_text.strip():
        terms.append(source_text.strip())
    aliases = getattr(entry, 'aliases', ()) or ()
    for alias in aliases:
        if isinstance(alias, str) and alias.strip():
            terms.append(alias.strip())
    return terms


def _is_approved_or_locked(entry: Any) -> bool:
    status = entry.get('status') if isinstance(entry, Mapping) else getattr(entry, 'status', None)
    value = getattr(status, 'value', status)
    return value in {'approved', 'locked'}


def _matches_head_noun_alias(
    term: str,
    text: str,
    *,
    entry_type: Any = None,
) -> bool:
    if getattr(entry_type, 'value', entry_type) == ConceptType.PERSON.value:
        return False
    tokens = _TERM_TOKEN_RE.findall(term)
    while tokens and tokens[0].casefold() in {'the', 'a', 'an'}:
        tokens = tokens[1:]
    if len(tokens) < 2:
        return False
    head = tokens[-1]
    if len(head) < 3 or not head[:1].isupper() or head.casefold() in _HEAD_NOUN_STOP_WORDS:
        return False
    return re.search(rf"\b[Tt]he\s+{re.escape(head)}\b", text) is not None


def matches_glossary_entry_in_text(
    entry: Any,
    text: str,
    word_stems: set[str],
    *,
    normalized_text: str | None = None,
    allow_head_noun_alias: bool = True,
) -> bool:
    """Match a glossary entry (domain object or mapping) against text, including aliases and optional 'the <Head>'."""
    terms = _entry_candidate_terms(entry)
    if not terms:
        return isinstance(entry, Mapping)
    norm = glossary_key(text) if normalized_text is None else normalized_text
    if any(
        _matches_chapter_text(term, text, word_stems, normalized_blocks_text=norm)
        for term in terms
    ):
        return True
    if allow_head_noun_alias and _is_approved_or_locked(entry):
        entry_type = entry.get('type') if isinstance(entry, Mapping) else getattr(entry, 'type', None)
        return any(
            _matches_head_noun_alias(term, text, entry_type=entry_type)
            for term in terms
        )
    return False


def _glossary_snapshot_payload(glossary: Any) -> dict[str, Any]:
    """Serialize glossary snapshot preserving legacy JSON byte-identity when `aliases` is empty."""
    return {
        "entries": [
            {
                "source_text": entry.source_text,
                "translation": entry.translation,
                "type": entry.type,
                "status": entry.status,
                "note": entry.note,
                **({"aliases": entry.aliases} if entry.aliases else {}),
            }
            for entry in glossary.entries
        ]
    }


def _encoded_json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def _block_checksum(prefix, block, result_obj) -> str:
    digest = prefix.copy()
    result_payload = None if result_obj is None else asdict(result_obj)
    digest.update(_encoded_json_bytes(result_payload))
    digest.update(b',"original":')
    digest.update(_encoded_json_bytes(original_block_payload(block)))
    digest.update(b'}')
    return digest.hexdigest()


def book_translation_rules_for_section(
    document: CanonicalDocument,
    section: DocumentSection,
    run: ProcessingRun,
    analyses: Sequence[ChapterAnalysis] | Mapping[str, ChapterAnalysis] | None,
) -> tuple[str, ...]:
    """Original schema v1 «ты/вы» rules used to verify persisted correction state."""
    if not analyses:
        return ()
    prior = prior_story_analyses(document, section, analyses)
    if not prior:
        return ()
    glossary = getattr(run, "glossary_snapshot", None)
    decisions = (
        tuple(getattr(glossary, "mandatory_entries", ()) or ())
        if glossary is not None
        else ()
    )
    return legacy_book_address_rules(prior, decisions=decisions)


def book_lexical_rules_for_section(document, section, run, analyses):
    return prior_book_lexical_rules(
        prior_story_analyses(document, section, analyses),
        decisions=run.glossary_snapshot.mandatory_entries,
    )


@dataclass(frozen=True, slots=True)
class CorrectionInputs:
    document: CanonicalDocument
    section: DocumentSection
    analysis: ChapterAnalysis | None
    run: ProcessingRun
    conditions: BookConditions
    snapshot: CorrectionSnapshot | CorrectionSnapshotV2
    blocks: tuple[DocumentBlock, ...]
    results: dict[str, BlockProcessingResult]
    bindings: dict[str, dict | None]
    input_generations: dict[str, int] = field(default_factory=dict)
    note_numbering: str | None = None
    correction_mode: str = "full"
    retried_block_ids: frozenset[str] = field(default_factory=frozenset)
    book_translation_rules: tuple[str, ...] = ()
    book_lexical_rules: tuple[str, ...] = ()
    prompt_address_rules: tuple[str, ...] | None = None
    _precomputed: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    _context: dict = field(init=False, repr=False, compare=False)
    _context_sha256: str = field(init=False, repr=False, compare=False)
    _context_bytes: bytes = field(init=False, repr=False, compare=False)
    _checksums: dict[str, str] = field(init=False, repr=False, compare=False)
    _block_aliases: dict[str, str] = field(init=False, repr=False, compare=False)
    _alias_to_block_id: dict[str, str] = field(init=False, repr=False, compare=False)
    _verse_block_ids: frozenset[str] | None = field(default=None, init=False, repr=False, compare=False)
    _flagged_difficulty_block_ids: frozenset[str] | None = field(default=None, init=False, repr=False, compare=False)
    _noted_non_person_glossary: tuple[Any, ...] | None = field(default=None, init=False, repr=False, compare=False)
    _glossary_known_names: tuple[str, ...] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        precomputed = self._precomputed
        if precomputed is not None:
            object.__setattr__(self, '_precomputed', None)
            object.__setattr__(self, '_context', precomputed['context'])
            object.__setattr__(self, '_context_sha256', precomputed['context_sha256'])
            object.__setattr__(self, '_context_bytes', precomputed['context_bytes'])
            object.__setattr__(self, '_checksums', precomputed['checksums'])
            object.__setattr__(self, '_block_aliases', precomputed['block_aliases'])
            object.__setattr__(self, '_alias_to_block_id', precomputed['alias_to_block_id'])
            return

        block_aliases = {
            block.id: f"b{index}"
            for index, block in enumerate(self.section.ordered_blocks, start=1)
        }
        alias_to_block_id = {alias: block_id for block_id, alias in block_aliases.items()}
        chapter_blocks = [
            {"block_id": block_aliases[block.id], "text": block.text}
            for block in self.section.ordered_blocks
        ]
        chapter_text = " ".join(block.text for block in self.section.ordered_blocks)
        word_stems = _extract_word_stems(chapter_text)
        normalized_chapter_text = glossary_key(chapter_text)
        filtered_entries = tuple(
            entry for entry in self.run.glossary_snapshot.entries
            if matches_glossary_entry_in_text(
                entry,
                chapter_text,
                word_stems,
                normalized_text=normalized_chapter_text,
                allow_head_noun_alias=False,
            )
        )
        filtered_glossary = replace(self.run.glossary_snapshot, entries=filtered_entries)

        rules = tuple(
            rule
            for rule in self.book_translation_rules
            if isinstance(rule, str) and rule.strip()
        )
        if rules != self.book_translation_rules:
            object.__setattr__(self, 'book_translation_rules', rules)
        context: dict[str, Any] = dict(
            schema_version=1,
            book_id=self.document.id,
            source_language=self.document.source_language,
            target_language=self.document.target_language,
            section_id=self.section.id,
            chapter_blocks=chapter_blocks,
            chapter_analysis=None if self.analysis is None else asdict(self.analysis),
            run_glossary=_glossary_snapshot_payload(filtered_glossary),
        )
        if rules:
            context['book_translation_rules'] = list(rules)

        context_bytes = _encoded_json_bytes(context)
        # Preserve the existing canonical JSON checksum while hashing the shared context once.
        prefix = sha256(b'{"context":' + context_bytes + b',"current_persisted_result":')
        checksums = {
            block.id: _block_checksum(prefix, block, self.results.get(block.id))
            for block in self.blocks
        }
        object.__setattr__(self, '_context', context)
        object.__setattr__(self, '_context_sha256', sha256(context_bytes).hexdigest())
        object.__setattr__(self, '_context_bytes', context_bytes)
        object.__setattr__(self, '_checksums', checksums)
        object.__setattr__(self, '_block_aliases', block_aliases)
        object.__setattr__(self, '_alias_to_block_id', alias_to_block_id)

    def with_updated_state(
        self,
        *,
        updated_results=(),
        updated_bindings=None,
        input_generations=None,
    ) -> "CorrectionInputs":
        if isinstance(updated_results, Mapping):
            changed_results = dict(updated_results)
        else:
            changed_results = {r.block_id: r for r in updated_results}
        new_results = {**self.results, **changed_results} if changed_results else dict(self.results)
        new_bindings = (
            {**self.bindings, **updated_bindings}
            if updated_bindings is not None
            else dict(self.bindings)
        )
        new_generations = (
            dict(input_generations)
            if input_generations is not None
            else dict(self.input_generations)
        )
        new_checksums = dict(self._checksums)
        if changed_results:
            prefix = sha256(b'{"context":' + self._context_bytes + b',"current_persisted_result":')
            blocks_by_id = {block.id: block for block in self.blocks}
            for block_id, result_obj in changed_results.items():
                block = blocks_by_id.get(block_id)
                if block is not None:
                    new_checksums[block_id] = _block_checksum(prefix, block, result_obj)
        return CorrectionInputs(
            document=self.document,
            section=self.section,
            analysis=self.analysis,
            run=self.run,
            conditions=self.conditions,
            snapshot=self.snapshot,
            blocks=self.blocks,
            results=new_results,
            bindings=new_bindings,
            input_generations=new_generations,
            note_numbering=self.note_numbering,
            correction_mode=self.correction_mode,
            retried_block_ids=self.retried_block_ids,
            book_translation_rules=self.book_translation_rules,
            book_lexical_rules=self.book_lexical_rules,
            prompt_address_rules=self.prompt_address_rules,
            _precomputed=dict(
                context=self._context,
                context_sha256=self._context_sha256,
                context_bytes=self._context_bytes,
                checksums=new_checksums,
                block_aliases=self._block_aliases,
                alias_to_block_id=self._alias_to_block_id,
            ),
        )

    @property
    def block_aliases(self) -> dict[str, str]:
        return self._block_aliases

    @property
    def alias_to_block_id(self) -> dict[str, str]:
        return self._alias_to_block_id

    @property
    def context(self):
        return self._context

    @property
    def context_sha256(self):
        return self._context_sha256

    @property
    def checksums(self):
        return self._checksums

    @property
    def manifest(self):
        result = dict(checksums=self.checksums, bindings=self.bindings)
        if isinstance(self.snapshot, CorrectionSnapshotV2):
            result['input_generations'] = self.input_generations
        return result

    @property
    def translated(self):
        if self.blocks and self.analysis is None:
            return False
        if not {block.id for block in self.blocks} <= self.results.keys():
            return False
        if any(
            (binding := self.bindings[block.id]) is None
            or binding['book_id'] != self.document.id
            or binding['conditions_id'] != self.conditions.id
            or not binding['attempt_id']
            or not binding['artifact_revision_id']
            for block in self.blocks
        ):
            return False
        try:
            if self.analysis is not None:
                self.analysis.ensure_ready_for_processing()
            return self.analysis is None or all(
                self.results[block.id].treatment == self.analysis.treatment_plan.treatment_for(block.id)
                for block in self.blocks)
        except DomainError:
            return False


def _correction_mode_from_binding(binding: Mapping[str, Any] | None) -> str:
    if not isinstance(binding, Mapping):
        return "full"
    payload = binding.get("payload_json")
    if not isinstance(payload, Mapping):
        return "full"
    mode = payload.get("correction_mode")
    return str(mode).strip().lower() if isinstance(mode, str) and mode.strip() else "full"


def _load_retried_block_ids(
    tx,
    run_id: str,
    *,
    correction_mode: str,
    section_id: str | None = None,
    book_id: str | None = None,
) -> frozenset[str]:
    if correction_mode != "flagged_only":
        return frozenset()
    work = getattr(tx, "work", None)
    loader = getattr(work, "list_retried_block_ids", None)
    if not callable(loader):
        return frozenset()
    try:
        loaded = loader(run_id, section_id=section_id, book_id=book_id)
    except TypeError:
        try:
            loaded = loader(run_id, section_id=section_id)
        except TypeError:
            loaded = loader(run_id)
    return frozenset(loaded)


def _section_correction_inputs(
    tx,
    *,
    document,
    section,
    run,
    conditions,
    snapshot,
    analyses_by_section=None,
    result_bindings=None,
    generations=None,
    run_results=None,
    note_numbering=None,
    correction_mode: str = "full",
    retried_block_ids: frozenset[str] = frozenset(),
):
    blocks = textual_blocks(section)
    block_ids = {b.id for b in blocks}
    if run_results is not None:
        if isinstance(run_results, Mapping):
            results = {b.id: run_results[b.id] for b in blocks if b.id in run_results}
        else:
            results = {r.block_id: r for r in run_results if r.block_id in block_ids}
    else:
        list_for_section = getattr(tx.results, 'list_for_section', None)
        stored_results = (
            list_for_section(run.id, section.id)
            if callable(list_for_section)
            else tx.results.list_for_run(run.id)
        )
        results = {r.block_id: r for r in stored_results if r.block_id in block_ids}
    if result_bindings is not None:
        bindings = {b.id: result_bindings.get(b.id) for b in blocks}
    else:
        result_bindings_fn = getattr(tx.work, 'result_bindings', None)
        if callable(result_bindings_fn):
            run_bindings = result_bindings_fn(run.id)
            bindings = {b.id: run_bindings.get(b.id) for b in blocks}
        else:
            bindings = {b.id: tx.work.get_binding('result', f'{run.id}:{b.id}') for b in blocks}
    if generations is None:
        generations = (
            tx.work.correction_input_generations(run.id)
            if isinstance(snapshot, CorrectionSnapshotV2)
            else {}
        )
    loaded_analyses = analyses_by_section
    if loaded_analyses is None:
        list_analyses = getattr(tx.analyses, 'list_for_book', None)
        if callable(list_analyses):
            loaded_analyses = {
                ch.section_id: ch
                for ch in list_analyses(document.id)
                if ch is not None
            }
    if loaded_analyses is None:
        analysis = tx.analyses.get_for_section(document.id, section.id)
        loaded_analyses = {}
        for prior_sid in prior_story_section_ids(document, section):
            prior_ch = tx.analyses.get_for_section(document.id, prior_sid)
            if prior_ch is not None and prior_ch.section_id == prior_sid:
                loaded_analyses[prior_sid] = prior_ch
    else:
        analysis = loaded_analyses.get(section.id)
    prior = prior_story_analyses(document, section, loaded_analyses)
    book_rules = book_translation_rules_for_section(document, section, run, loaded_analyses)
    english_help = conditions.payload.get("english_help", False)
    return CorrectionInputs(
        document,
        section,
        analysis,
        run,
        conditions,
        snapshot,
        blocks,
        results,
        bindings,
        {b.id: generations.get(b.id, 0) for b in blocks},
        note_numbering=note_numbering,
        correction_mode=correction_mode,
        retried_block_ids=frozenset(retried_block_ids),
        book_translation_rules=book_rules,
        book_lexical_rules=() if english_help else book_lexical_rules_for_section(document, section, run, loaded_analyses),
        prompt_address_rules=() if english_help else prior_book_address_rules(prior, decisions=run.glossary_snapshot.mandatory_entries),
    )


def _load_book_correction_inputs_state(
    tx,
    book_id,
    *,
    run,
    binding,
    policy,
    section_id: str | None = None,
    conditions=None,
    analyses=None,
    result_bindings=None,
    run_results=None,
):
    if conditions is None:
        conditions = tx.work.latest_conditions(book_id)
    if (binding['book_id'] != book_id or conditions is None
            or binding['conditions_id'] != conditions.id):
        raise WorkStateError('условия исправления больше не активны')
    snapshot = parse_correction_snapshot(policy)
    analyses_by_section = None
    if analyses is not None:
        analyses_by_section = (
            dict(analyses)
            if isinstance(analyses, Mapping)
            else {analysis.section_id: analysis for analysis in analyses if analysis is not None}
        )
    else:
        list_analyses = getattr(tx.analyses, 'list_for_book', None)
        if callable(list_analyses):
            analyses_by_section = {
                analysis.section_id: analysis
                for analysis in list_analyses(book_id)
                if analysis is not None
            }
    if result_bindings is None:
        list_result_bindings = getattr(tx.work, 'result_bindings', None)
        result_bindings = (
            list_result_bindings(run.id)
            if callable(list_result_bindings)
            else None
        )
    generations = (
        tx.work.correction_input_generations(run.id)
        if isinstance(snapshot, CorrectionSnapshotV2)
        else {}
    )
    if run_results is not None:
        if not isinstance(run_results, Mapping):
            run_results = {r.block_id: r for r in run_results}
    else:
        list_for_section = getattr(tx.results, 'list_for_section', None)
        if not callable(list_for_section):
            run_results = {r.block_id: r for r in tx.results.list_for_run(run.id)}
    correction_mode = _correction_mode_from_binding(binding)
    retried_block_ids = _load_retried_block_ids(
        tx,
        run.id,
        correction_mode=correction_mode,
        section_id=section_id,
        book_id=book_id,
    )
    return dict(
        run=run,
        conditions=conditions,
        snapshot=snapshot,
        analyses_by_section=analyses_by_section,
        result_bindings=result_bindings,
        generations=generations,
        run_results=run_results,
        note_numbering=note_numbering_from_binding(binding),
        correction_mode=correction_mode,
        retried_block_ids=retried_block_ids,
    )


def correction_inputs(tx, book_id, section_id):
    """Read all significant inputs through the caller's existing transaction."""
    run = tx.runs.active_for_book(book_id)
    if run is None:
        return None
    work_repo = getattr(tx, 'work', None)
    get_binding = getattr(work_repo, 'get_binding', None)
    binding = None if not callable(get_binding) else get_binding('run', run.id)
    if binding is None:
        return None
    correction_mode = _correction_mode_from_binding(binding)
    if correction_mode == "off":
        return None
    policy = correction_policy(binding['payload_json'])
    if policy is None:
        return None
    conditions = tx.work.latest_conditions(book_id)
    if (binding['book_id'] != book_id or conditions is None
            or binding['conditions_id'] != conditions.id):
        raise WorkStateError('условия исправления больше не активны')
    snapshot = parse_correction_snapshot(policy)
    document = tx.documents.get(book_id)
    if document is None:
        raise WorkStateError('книга исправления отсутствует')
    section = next((s for s in document.ordered_sections if s.id == section_id), None)
    if section is None:
        raise WorkStateError('глава исправления отсутствует')
    retried_block_ids = _load_retried_block_ids(
        tx,
        run.id,
        correction_mode=correction_mode,
        section_id=section_id,
        book_id=book_id,
    )
    return _section_correction_inputs(
        tx,
        document=document,
        section=section,
        run=run,
        conditions=conditions,
        snapshot=snapshot,
        note_numbering=note_numbering_from_binding(binding),
        correction_mode=correction_mode,
        retried_block_ids=retried_block_ids,
    )


def _is_pure_read_as_is(block: DocumentBlock, inputs: CorrectionInputs) -> bool:
    """Return True when a READ_AS_IS block needs no LLM correction.

    When ``english_help=True``, correction is intentionally skipped while
    ``CorrectedBlockResponse`` does not support ``fragment_assistances``.
    New runs set ``correction_mode="off"`` explicitly in ``StartProcessing``,
    and keeping the ``if english_help: return True`` guard here preserves
    backward compatibility for legacy databases whose ``run_payload`` still
    records ``correction_mode="flagged_only"``.
    """
    if inputs.section.is_notes_only:
        return False
    treatment = None
    if inputs.analysis is not None and inputs.analysis.treatment_plan is not None:
        with suppress(Exception):
            treatment = inputs.analysis.treatment_plan.treatment_for(block.id)
    if treatment is None and block.id in inputs.results:
        treatment = inputs.results[block.id].treatment
    if treatment != BlockTreatment.READ_AS_IS:
        return False
    result = inputs.results.get(block.id)
    if result is not None:
        if (
            result.treatment != BlockTreatment.READ_AS_IS
            or result.translated_text
            or result.glossary_hints
            or result.language_notes
        ):
            return False
    conditions = getattr(inputs, "conditions", None)
    payload = getattr(conditions, "payload", None)
    english_help = bool(
        (payload.get("english_help") if isinstance(payload, Mapping) else None)
        or getattr(conditions, "english_help", False)
    )
    if english_help:
        return True
    if result is not None and getattr(result, "fragment_assistances", ()):
        return False
    if inputs.analysis is not None and inputs.analysis.content_plan is not None:
        plan = inputs.analysis.content_plan
        covered_points = {
            (e.difficulty_id, e.point_id)
            for e in plan.before_you_read_evidence
        }
        for d in plan.difficulties:
            if d.owner_block_id == block.id and (
                not d.required_points
                or any((d.id, p.id) not in covered_points for p in d.required_points)
            ):
                return False
    return True


_FLAGGED_DIFFICULTY_KINDS = frozenset({
    "speech_style",
    "wordplay",
    "parody",
    "cultural_reference",
    "false_friend",
})

_FLAGGED_FRAGMENT_ASSISTANCE_KINDS = frozenset({
    "unresolved",
    "russian_explanation",
})


def _verse_block_ids_for(inputs: CorrectionInputs) -> frozenset[str]:
    cached = getattr(inputs, "_verse_block_ids", None)
    if cached is not None:
        return cached
    computed = frozenset(
        b.id
        for stanza in detect_verse_stanza_runs(getattr(inputs, "blocks", ()))
        for b in stanza
    )
    with suppress(AttributeError, TypeError):
        object.__setattr__(inputs, "_verse_block_ids", computed)
    return computed


def _flagged_difficulty_block_ids_for(inputs: CorrectionInputs) -> frozenset[str]:
    cached = getattr(inputs, "_flagged_difficulty_block_ids", None)
    if cached is not None:
        return cached
    flagged: set[str] = set()
    analysis = getattr(inputs, "analysis", None)
    plan = getattr(analysis, "content_plan", None) if analysis is not None else None
    if plan is not None:
        for difficulty in getattr(plan, "difficulties", ()) or ():
            if (
                getattr(difficulty, "kind", None) in _FLAGGED_DIFFICULTY_KINDS
                or (
                    getattr(difficulty, "priority", None) == "critical"
                    and getattr(difficulty, "help_kind", "explanation") == "explanation"
                )
            ):
                owner = getattr(difficulty, "owner_block_id", None)
                if isinstance(owner, str) and owner:
                    flagged.add(owner)
    computed = frozenset(flagged)
    with suppress(AttributeError, TypeError):
        object.__setattr__(inputs, "_flagged_difficulty_block_ids", computed)
    return computed


def _noted_non_person_glossary_for(inputs: CorrectionInputs) -> tuple[Any, ...]:
    cached = getattr(inputs, "_noted_non_person_glossary", None)
    if cached is not None:
        return cached
    glossary = getattr(getattr(inputs, "run", None), "glossary_snapshot", None)
    mandatory = getattr(glossary, "mandatory_entries", ()) if glossary is not None else ()
    entries = tuple(
        entry
        for entry in mandatory
        if _is_approved_or_locked(entry)
        and getattr(getattr(entry, "type", None), "value", getattr(entry, "type", None))
        != ConceptType.PERSON.value
        and isinstance(getattr(entry, "note", None), str)
        and bool(entry.note.strip())
    )
    with suppress(AttributeError, TypeError):
        object.__setattr__(inputs, "_noted_non_person_glossary", entries)
    return entries


def _glossary_known_names_for(inputs: CorrectionInputs) -> tuple[str, ...]:
    cached = getattr(inputs, "_glossary_known_names", None)
    if cached is not None:
        return cached
    glossary = getattr(getattr(inputs, "run", None), "glossary_snapshot", None)
    raw_entries = getattr(glossary, "entries", ()) if glossary is not None else ()
    names: list[str] = []
    name_types = {ConceptType.PERSON.value, ConceptType.PLACE.value, ConceptType.ORGANIZATION.value}
    for entry in raw_entries:
        etype = getattr(getattr(entry, "type", None), "value", getattr(entry, "type", None))
        if etype in name_types:
            names.extend(_entry_candidate_terms(entry))
    computed = tuple(names)
    with suppress(AttributeError, TypeError):
        object.__setattr__(inputs, "_glossary_known_names", computed)
    return computed


def is_flagged_for_correction(block: DocumentBlock, inputs: CorrectionInputs) -> bool:
    """Deterministic risk predicate selecting blocks for `correction_mode == 'flagged_only'`."""
    result = inputs.results.get(block.id)

    # 1. Validator warnings (glossary_missing, repetition, lost italics, glued punctuation, etc.)
    if result is not None and bool(getattr(result, "warnings", ())):
        return True

    # 2. Translation retries or recovery splits in this run
    if block.id in getattr(inputs, "retried_block_ids", ()):
        return True

    # 3. Explicit poem blocks or detected verse stanzas
    if getattr(block, "type", None) is BlockType.POEM or block.id in _verse_block_ids_for(inputs):
        return True

    # 4. Risky content_plan difficulties (critical priority or stylistic/linguistic kinds)
    if block.id in _flagged_difficulty_block_ids_for(inputs):
        return True

    # 5. Partial structural coverage, high-risk/dense fragment assistances, or complex A2 GLOSSARY_ONLY block
    if result is not None:
        evidence = getattr(result, "content_evidence", None)
        if getattr(evidence, "structural_coverage", None) == "partial":
            return True
        fragment_assistances = getattr(result, "fragment_assistances", ()) or ()
        if fragment_assistances and (
            len(fragment_assistances) >= 5
            or any(
                (
                    item.get("kind")
                    if isinstance(item, Mapping)
                    else getattr(item, "kind", None)
                )
                in _FLAGGED_FRAGMENT_ASSISTANCE_KINDS
                for item in fragment_assistances
            )
        ):
            return True
        if result.treatment is BlockTreatment.GLOSSARY_ONLY:
            raw_source_lang = getattr(getattr(inputs, "document", None), "source_language", "")
            source_lang = raw_source_lang.strip().lower() if isinstance(raw_source_lang, str) else ""
            conditions = getattr(inputs, "conditions", None)
            payload = getattr(conditions, "payload", None)
            raw_level = (
                payload.get("reader_level")
                if isinstance(payload, Mapping)
                else getattr(conditions, "reader_level", None)
            )
            reader_level = str(raw_level).strip().lower() if isinstance(raw_level, str) else ""
            if source_lang == "en" and reader_level == "a2":
                non_core = non_core_a2_words(
                    block.text,
                    known_names=_glossary_known_names_for(inputs),
                )
                if len(non_core) >= 5:
                    return True

    # 6. Mandatory non-PERSON glossary entries with non-empty translator note
    noted_entries = _noted_non_person_glossary_for(inputs)
    if noted_entries:
        block_stems = _extract_word_stems(block.text)
        block_norm = glossary_key(block.text)
        if any(
            matches_glossary_entry_in_text(
                entry,
                block.text,
                block_stems,
                normalized_text=block_norm,
                allow_head_noun_alias=False,
            )
            for entry in noted_entries
        ):
            return True

    return False


def flagged_correction_stats(inputs: CorrectionInputs) -> tuple[int, int]:
    """Return ``(flagged_count, eligible_count)`` over non-pure-READ_AS_IS blocks in the section."""
    flagged = 0
    eligible = 0
    for block in getattr(inputs, "blocks", ()):
        if _is_pure_read_as_is(block, inputs):
            continue
        eligible += 1
        if is_flagged_for_correction(block, inputs):
            flagged += 1
    return flagged, eligible


def unchecked_blocks(tx, inputs):
    current = inputs.checksums
    checked = {}
    for check in tx.work.correction_checks(inputs.run.id, inputs.section.id):
        attempt = tx.work.get_attempt(check.attempt_id)
        if (attempt is not None and attempt.state == 'accepted'
                and attempt.run_id == inputs.run.id and attempt.book_id == inputs.document.id
                and attempt.conditions_id == inputs.conditions.id
                and attempt.context.get('stage') == 'chapter_correction'
                and check.block_id in attempt.context.get('ordered_block_ids', ())):
            if isinstance(inputs.snapshot, CorrectionSnapshotV2):
                if check.basis == 'unchanged':
                    group = tx.work.get_binding('correction_group', check.attempt_id)
                    payload = {} if group is None else group['payload_json']
                    if (check.block_id not in payload.get('unchanged_block_ids', ())
                            or payload.get('manifest', {}).get('bindings', {}).get(check.block_id) != inputs.bindings[check.block_id]
                            or payload.get('manifest', {}).get('input_generations', {}).get(check.block_id) != inputs.input_generations[check.block_id]):
                        continue
                elif check.basis in {'confirmed', 'human', 'rejected'}:
                    candidate = tx.work.get_correction_candidate(check.candidate_id)
                    expected_states = (
                        {'auto_applied'}
                        if check.basis == 'confirmed'
                        else ({'auto_rejected'} if check.basis == 'rejected' else {'accepted', 'kept'})
                    )
                    if (candidate is None or not candidate_is_current(tx, inputs, candidate)
                            or candidate.state not in expected_states
                            or candidate.proposal_attempt_id != check.attempt_id):
                        continue
                else:
                    continue
            checked[check.block_id] = check.input_sha256
    flagged_only = getattr(inputs, "correction_mode", "full") == "flagged_only"
    return tuple(
        b.id for b in inputs.blocks
        if checked.get(b.id) != current[b.id]
        and not _is_pure_read_as_is(b, inputs)
        and (not flagged_only or is_flagged_for_correction(b, inputs))
    )


def candidate_is_current(tx, inputs, candidate):
    if (candidate.state == 'stale' or candidate.run_id != inputs.run.id
            or candidate.conditions_id != inputs.conditions.id or candidate.book_id != inputs.document.id
            or candidate.section_id != inputs.section.id or candidate.block_id not in inputs.results
            or candidate.input_generation != inputs.input_generations.get(candidate.block_id)
            or candidate.payload.get('context_sha256') != inputs.context_sha256):
        return False
    binding = inputs.bindings[candidate.block_id]
    if candidate.state in {'awaiting_review', 'awaiting_human', 'auto_rejected', 'kept'}:
        return (candidate.input_sha256 == inputs.checksums[candidate.block_id]
                and thaw(candidate.payload['source_binding']) == binding)
    if candidate.state not in {'auto_applied', 'accepted'} or binding is None:
        return False
    artifact = tx.work.get_artifact(binding['artifact_revision_id'])
    return (artifact is not None and artifact['body'].get('correction_candidate_id') == candidate.candidate_id
            and artifact['body'].get('proposal_sha256') == candidate.proposal_sha256
            and binding['attempt_id'] == candidate.proposal_attempt_id
            and canonical_sha(asdict(inputs.results[candidate.block_id])) == canonical_sha(thaw(candidate.payload['result'])))


def current_correction_candidates(tx, inputs, *, states=None):
    if not isinstance(inputs.snapshot, CorrectionSnapshotV2):
        return ()
    return tuple(c for c in tx.work.list_correction_candidates(inputs.run.id, section_id=inputs.section.id,
        states=states if states is not None else {'awaiting_review', 'awaiting_human', 'auto_applied', 'auto_rejected', 'accepted', 'kept'})
        if candidate_is_current(tx, inputs, c))


def model_correction_blocks(tx, inputs):
    waiting = {c.block_id for c in current_correction_candidates(tx, inputs, states={'awaiting_human'})}
    return tuple(b for b in unchecked_blocks(tx, inputs) if b not in waiting)


def correction_input_fingerprint(inputs, block_id):
    return canonical_sha(dict(input_sha256=inputs.checksums[block_id],
                              source_result_binding=inputs.bindings[block_id]))


def correction_manifest_sha256(manifest: Any) -> str:
    """Deterministic SHA-256 digest of a correction manifest."""
    return canonical_sha(thaw(manifest))


def slice_correction_manifest(
    manifest: Mapping[str, Any],
    block_ids: Sequence[str],
) -> dict[str, Any]:
    """Restrict a correction manifest to entries belonging to `block_ids`."""
    allowed = set(block_ids)
    sliced: dict[str, Any] = {}
    for key in ("checksums", "bindings", "input_generations"):
        section = manifest.get(key)
        if isinstance(section, Mapping):
            sliced[key] = {bid: section[bid] for bid in section if bid in allowed}
    for key, value in manifest.items():
        if key not in sliced:
            sliced[key] = value
    return sliced


def correction_receipt_matches_manifest(
    receipt: Mapping[str, Any] | None,
    expected: Any,
) -> bool:
    """Verify a correction request receipt against `expected` (`manifest_sha256` or legacy `manifest`)."""
    if receipt is None:
        return False
    payload = receipt.get("payload_json")
    if not isinstance(payload, Mapping):
        return False
    has_sha = "manifest_sha256" in payload
    has_manifest = "manifest" in payload
    if not has_sha and not has_manifest:
        return False
    if has_sha and payload["manifest_sha256"] != correction_manifest_sha256(expected):
        return False
    if has_manifest and payload["manifest"] != expected:
        return False
    return True


def _observe_correction_inputs(tx, inputs):
    if not isinstance(inputs.snapshot, CorrectionSnapshotV2):
        return inputs
    updated_generations = dict(inputs.input_generations)
    for block in inputs.blocks:
        generation = tx.work.observe_correction_input(inputs.run.id, block.id,
            correction_input_fingerprint(inputs, block.id))
        if inputs.input_generations.get(block.id) and generation != inputs.input_generations.get(block.id):
            tx.work.stale_correction_candidates(inputs.run.id, block_ids=(block.id,))
        updated_generations[block.id] = generation
    return inputs.with_updated_state(input_generations=updated_generations)


def _restore_correction_checks(tx, inputs, tasks):
    if not isinstance(inputs.snapshot, CorrectionSnapshotV2):
        return
    candidates = tx.work.list_correction_candidates(inputs.run.id, section_id=inputs.section.id,
        states={'awaiting_review', 'awaiting_human', 'auto_applied', 'auto_rejected', 'accepted', 'kept'})
    checks = []
    for candidate in candidates:
        if not candidate_is_current(tx, inputs, candidate):
            if candidate.state != 'stale':
                tx.work.stale_correction_candidates(inputs.run.id, candidate_ids=(candidate.candidate_id,))
            continue
        if candidate.state in {'auto_applied', 'auto_rejected', 'accepted', 'kept'}:
            basis = (
                'confirmed'
                if candidate.state == 'auto_applied'
                else ('rejected' if candidate.state == 'auto_rejected' else 'human')
            )
            checks.append(CorrectionCheck(inputs.run.id, candidate.block_id, inputs.section.id,
                inputs.checksums[candidate.block_id], candidate.proposal_attempt_id,
                basis, candidate.candidate_id))
    for task in tasks:
        if task.task_type != TaskType.CHAPTER_CORRECTION or task.scope_id != inputs.section.id:
            continue
        for attempt in tx.work.list_task_attempts(task.id):
            if attempt.state != 'accepted' or attempt.run_id != inputs.run.id:
                continue
            group = tx.work.get_binding('correction_group', attempt.id)
            if group is None:
                continue
            payload = group['payload_json']
            members = [c for c in candidates if c.group_id == attempt.id]
            if any(c.review is None or c.state == 'stale' for c in members):
                continue
            for block_id in payload.get('unchanged_block_ids', ()):
                if (payload['manifest']['checksums'].get(block_id) == inputs.checksums.get(block_id)
                        and payload['manifest']['bindings'].get(block_id) == inputs.bindings.get(block_id)
                        and payload['manifest'].get('input_generations', {}).get(block_id) == inputs.input_generations.get(block_id)):
                    checks.append(CorrectionCheck(inputs.run.id, block_id, inputs.section.id,
                        inputs.checksums[block_id], attempt.id, 'unchanged'))
    if checks:
        unique = {c.block_id: c for c in checks}
        tx.work.replace_correction_checks(inputs.run.id, inputs.section.id, tuple(unique.values()))


def task_matches_inputs(tx, task, payload, inputs):
    """Accept proven successors of the task's exact inputs, including adopted candidates."""
    baseline = payload.get('manifest', {})
    checks = {c.block_id: c for c in tx.work.correction_checks(inputs.run.id, inputs.section.id)}
    current = inputs.manifest
    if set(baseline.get('checksums', {})) != set(current['checksums']):
        return False
    for block_id, checksum in current['checksums'].items():
        if (isinstance(inputs.snapshot, CorrectionSnapshotV2)
                and baseline.get('input_generations', {}).get(block_id) != inputs.input_generations[block_id]):
            return False
        if (baseline['checksums'][block_id] == checksum
                and baseline.get('bindings', {}).get(block_id) == inputs.bindings[block_id]):
            continue
        check = checks.get(block_id)
        attempt = None if check is None else tx.work.get_attempt(check.attempt_id)
        if (check is None or check.input_sha256 != checksum or attempt is None
                or attempt.state != 'accepted'
                or attempt.book_id != inputs.document.id or attempt.run_id != inputs.run.id
                or attempt.conditions_id != inputs.conditions.id
                or attempt.context.get('stage') != 'chapter_correction'):
            return False
        if not isinstance(inputs.snapshot, CorrectionSnapshotV2):
            if attempt.task_id != task.id:
                return False
            continue
        candidate = tx.work.get_correction_candidate(check.candidate_id)
        if (candidate is None or candidate.proposal_attempt_id != attempt.id
                or candidate.block_id != block_id
                or candidate.input_generation != baseline.get('input_generations', {}).get(block_id)
                or candidate.input_sha256 != baseline['checksums'][block_id]
                or thaw(candidate.payload['source_binding']) != baseline.get('bindings', {}).get(block_id)
                or not candidate_is_current(tx, inputs, candidate)):
            return False
        if check.basis == 'confirmed' and candidate.state == 'auto_applied':
            review_attempt = tx.work.get_attempt(candidate.review_attempt_id)
            receipt = None if review_attempt is None else tx.work.get_binding('correction_review_request', review_attempt.id)
            refs = () if receipt is None else receipt['payload_json'].get('candidate_refs', ())
            if (review_attempt is None or review_attempt.state != 'accepted' or review_attempt.task_id != task.id
                    or review_attempt.book_id != inputs.document.id or review_attempt.run_id != inputs.run.id
                    or review_attempt.conditions_id != inputs.conditions.id
                    or review_attempt.context.get('stage') != 'chapter_correction_review'
                    or (candidate.candidate_id, candidate.proposal_sha256) not in tuple(map(tuple, refs))):
                return False
        elif not (check.basis == 'human' and candidate.state == 'accepted'
                  and candidate.decision and candidate.decision.get('action') == 'accept'
                  and candidate.decision.get('reason')):
            return False
    return True


def _correction_sections(document):
    is_non_story = getattr(
        document,
        "is_non_story_section",
        getattr(document, "is_front_matter", lambda _s: False),
    )
    return tuple(
        section for section in document.ordered_sections
        if not is_non_story(section) and not section.is_notes_only
    )


def correction_coverage_complete(
    tx,
    book_id,
    *,
    document=None,
    analyses=None,
    run=None,
    conditions=None,
    result_bindings=None,
    run_results=None,
):
    """Legacy runs retain their prior export semantics; required runs need current checks."""
    if run is None:
        run = tx.runs.active_for_book(book_id)
    get_binding = getattr(tx.work, 'get_binding', None)
    binding = None if run is None or not callable(get_binding) else get_binding('run', run.id)
    if _correction_mode_from_binding(binding) == "off":
        return True
    policy = correction_policy({} if binding is None else binding['payload_json'])
    if policy is None:
        return True
    if document is None:
        document = tx.documents.get(book_id)
    if document is None:
        return False
    sections = _correction_sections(document)
    if not sections:
        return True
    shared = _load_book_correction_inputs_state(
        tx,
        book_id,
        run=run,
        binding=binding,
        policy=policy,
        conditions=conditions,
        analyses=analyses,
        result_bindings=result_bindings,
        run_results=run_results,
    )
    loaded_bindings = shared.get('result_bindings')
    if loaded_bindings is not None:
        expected_blocks = {
            block.id
            for section in document.sections
            for block in textual_blocks(section)
        }
        if not all(loaded_bindings.get(block_id) is not None for block_id in expected_blocks):
            return False
    elif shared.get('run_results') is not None:
        expected_blocks = {
            block.id
            for section in document.sections
            for block in textual_blocks(section)
        }
        shared_results = shared['run_results']
        actual_blocks = (
            set(shared_results.keys())
            if isinstance(shared_results, Mapping)
            else {r.block_id for r in shared_results}
        )
        if not expected_blocks <= actual_blocks:
            return False
    for section in sections:
        inputs = _section_correction_inputs(tx, document=document, section=section, **shared)
        if (not inputs.translated or model_correction_blocks(tx, inputs)
                or current_correction_candidates(tx, inputs, states={'awaiting_review'})):
            return False
    return True


def _supersede(tx, task):
    if task.status is TaskStatus.SUPERSEDED:
        return
    tx.tasks.save(replace(task, status=TaskStatus.SUPERSEDED, last_error=None))
    for attempt in tx.work.list_task_attempts(task.id):
        target = {'created': 'cancelled', 'reserved': 'cancelled', 'sent': 'unknown',
                  'validated': 'rejected'}.get(attempt.state)
        if target:
            tx.work.transition_attempt(attempt.id, target, expected_state=attempt.state)


def _reset_book_readiness(tx, book_id):
    books = getattr(tx, 'books', None)
    if books is None:
        return
    book = books.get(book_id)
    if book is not None and (
        book.status in {BookStatus.READY_TO_EXPORT, BookStatus.COMPLETED}
        or getattr(book, 'export_validation_status', None) is not None
    ):
        books.save(replace(book, status=BookStatus.PROCESSING, export_validation_status=None))


def _correction_task_is_current(tx, task, inputs):
    binding = tx.work.get_binding('task', task.id)
    payload = {} if binding is None else binding['payload_json']
    book_id, run_id, section_id = inputs.document.id, inputs.run.id, inputs.section.id
    return (binding is not None and binding['book_id'] == book_id
        and binding['conditions_id'] == inputs.conditions.id
        and payload.get('run_id') == run_id and payload.get('section_id') == section_id
        and bool(payload.get('input_generation')) and task_matches_inputs(tx, task, payload, inputs)
        and task.identity == correction_task_identity(book_id=book_id, run_id=run_id,
            section_id=section_id, input_generation=payload['input_generation'],
            policy_version=inputs.snapshot.policy_version))


def can_reconcile_correction_section(tx, book_id: str, section_id: str) -> bool:
    """Use a local reconciliation only when other chapters have the work they need."""
    run = tx.runs.active_for_book(book_id)
    binding = None if run is None else tx.work.get_binding('run', run.id)
    policy = correction_policy({} if binding is None else binding['payload_json'])
    document = tx.documents.get(book_id)
    if policy is None or document is None or _correction_mode_from_binding(binding) == 'off':
        return False
    sections = _correction_sections(document)
    if section_id not in {section.id for section in sections}:
        return False
    shared = _load_book_correction_inputs_state(tx, book_id, run=run, binding=binding, policy=policy)
    if not isinstance(shared['snapshot'], CorrectionSnapshotV2):
        return False
    tasks = tuple(task for task in tx.tasks.list_for_book(book_id)
        if task.task_type is TaskType.CHAPTER_CORRECTION
        and task.status not in {TaskStatus.SUCCEEDED, TaskStatus.SUPERSEDED})
    for section in sections:
        if section.id == section_id:
            continue
        inputs = _section_correction_inputs(tx, document=document, section=section, **shared)
        if not inputs.translated or any(
            inputs.input_generations.get(block.id, 0) <= 0 for block in inputs.blocks
        ):
            return False
        unfinished = tuple(task for task in tasks if task.scope_id == section.id)
        needs_task = bool(model_correction_blocks(tx, inputs))
        if needs_task != bool(unfinished) or any(
            not _correction_task_is_current(tx, task, inputs) for task in unfinished
        ):
            return False
        if not needs_task and current_correction_candidates(tx, inputs, states={'awaiting_review'}):
            return False
    return True


def reconcile_corrections(tx, book_id, *, section_id: str | None = None):
    """ALG-03: restore tasks from run policy, preserving explicit retries of FAILED work."""
    effective_section_id = (
        section_id if section_id is not None else _SCOPED_RECONCILE_SECTION_ID.get()
    )
    run = tx.runs.active_for_book(book_id)
    binding = None if run is None else tx.work.get_binding('run', run.id)
    if _correction_mode_from_binding(binding) == "off":
        return ()
    policy = correction_policy({} if binding is None else binding['payload_json'])
    if policy is None:
        return ()
    document = tx.documents.get(book_id)
    if document is None:
        return ()
    sections = _correction_sections(document)
    if effective_section_id is not None:
        matched = tuple(section for section in sections if section.id == effective_section_id)
        if not matched:
            matched = tuple(
                section
                for section in sections
                if any(block.id == effective_section_id for block in section.blocks)
            )
            if matched:
                effective_section_id = matched[0].id
        sections = matched
    if not sections:
        return ()
    shared = _load_book_correction_inputs_state(
        tx,
        book_id,
        run=run,
        binding=binding,
        policy=policy,
        section_id=effective_section_id,
    )
    tasks = tx.tasks.list_for_book(book_id)
    pending = []
    complete = True
    for section in sections:
        inputs = _section_correction_inputs(tx, document=document, section=section, **shared)
        inputs = _observe_correction_inputs(tx, inputs)
        _restore_correction_checks(tx, inputs, tasks)
        model_missing = model_correction_blocks(tx, inputs)
        awaiting_review = current_correction_candidates(tx, inputs, states={'awaiting_review'})
        covered = inputs.translated and not model_missing and not awaiting_review
        complete = complete and covered
        matching = None
        for task in tasks:
            if task.task_type is not TaskType.CHAPTER_CORRECTION or task.scope_id != section.id:
                continue
            current = _correction_task_is_current(tx, task, inputs)
            if current and task.status is not TaskStatus.SUPERSEDED:
                matching = task
            elif task.status is not TaskStatus.SUPERSEDED:
                _supersede(tx, task)
        if covered and isinstance(inputs.snapshot, CorrectionSnapshotV2) and matching is not None:
            if matching.status not in {TaskStatus.SUCCEEDED, TaskStatus.SUPERSEDED}:
                tx.tasks.save(replace(matching, status=TaskStatus.SUCCEEDED, last_error=None))
        if covered or not inputs.translated or not model_missing:
            continue
        if matching is not None and matching.status is not TaskStatus.SUCCEEDED:
            pending.append(matching)
            continue
        # A disappeared check after success is new work even if the text is unchanged.
        generation = canonical_sha(dict(manifest=inputs.manifest,
            predecessor=None if matching is None else matching.id))
        if matching is not None:
            _supersede(tx, matching)
        identity = correction_task_identity(book_id=book_id, run_id=run.id,
            section_id=section.id, input_generation=generation, policy_version=inputs.snapshot.policy_version)
        task = tx.tasks.find_by_identity(identity)
        if task is None or task.status is TaskStatus.SUPERSEDED:
            if task is not None:
                # Returning to old input still represents a fresh operation.
                generation = canonical_sha(dict(generation=generation, nonce=str(uuid4())))
                identity = correction_task_identity(book_id=book_id, run_id=run.id,
                    section_id=section.id, input_generation=generation, policy_version=inputs.snapshot.policy_version)
            task = ProcessingTask(id=str(uuid4()), book_id=book_id,
                task_type=identity.task_type, scope_id=identity.scope_id,
                operation_id=identity.operation_id, policy_version=identity.policy_version)
            tx.tasks.add(task)
            tx.work.bind('task', task.id, book_id=book_id, conditions_id=inputs.conditions.id,
                payload=dict(schema_version=1, run_id=run.id, section_id=section.id,
                    input_generation=generation, manifest=inputs.manifest))
        pending.append(task)
    if not complete:
        _reset_book_readiness(tx, book_id)
    return tuple(pending)


def invalidate_correction(tx, book_id, run_id, block_ids, *, reconcile: bool = True) -> None:
    """Revoke checks and readiness in the transaction that changes source results."""
    block_ids = tuple(block_ids)
    tx.work.delete_correction_checks(run_id, block_ids=block_ids)
    binding = tx.work.get_binding('run', run_id)
    policy = {} if binding is None else binding['payload_json'].get('correction', {})
    if is_candidate_correction_policy(policy.get('policy_version')):
        tx.work.stale_correction_candidates(run_id, block_ids=block_ids)
    if reconcile:
        reconcile_corrections(tx, book_id)
    else:
        _reset_book_readiness(tx, book_id)
