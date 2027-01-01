"""Correction of complete persisted block groups, with atomic stale-safe acceptance."""

import asyncio
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import asdict, dataclass, replace
import difflib
from hashlib import sha256
import inspect
import json
import logging
import re
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

from linguary.application.analysis_merge import find_quote_span
from linguary.application.block_processing import (
    complete_processing,
    note_chapter_number,
    note_id_factory,
    run_note_numbering,
)
from linguary.application.chapter_instructions import (
    explicit_short_form,
    instructions_respecting_glossary,
    note_respecting_glossary,
)
from linguary.application.context_builder import _extract_word_stems
from linguary.application.correction import (
    _glossary_snapshot_payload,
    correction_inputs, flagged_correction_stats, reconcile_corrections, task_matches_inputs,
    unchecked_blocks, current_correction_candidates, candidate_is_current, model_correction_blocks,
    correction_input_fingerprint, correction_manifest_sha256, correction_receipt_matches_manifest,
    matches_glossary_entry_in_text, merge_corrected_segments,
    segments_for_correction_request, slice_correction_manifest, translation_covers_anchor,
)
from linguary.application.correction_dto import (
    ChapterCorrectionResponse, CorrectedBlockResponse, ChapterCorrectionV2Response,
    ChapterCorrectionReviewResponse, CorrectionSnapshotV2, ProposedBlockResponse,
    proposed_block_from_payload, unchanged_reader_texts,
)
from linguary.application.llm_dto import (
    BlockResultResponse,
    GlossaryHintResponse,
    LanguageNoteResponse,
    LLMPayloadError,
    SegmentTranslationResponse,
    TranslationResultResponse,
)
from linguary.application.llm_rejections import finalize_response, record_rejection
from linguary.application.ports.llm import (
    LLMContextCapacityError,
    LLMRequest,
    LLMRequestTooLargeError,
    LLMResponseFormatError,
)
from linguary.application.reader_text import ReaderTextPolicy, source_quote_fragments
from linguary.application.recovery import RecoveryError
from linguary.application.retry_policy import (
    ExpectedBlock,
    ResultExpectation,
    ResultValidationError,
    RetryPolicy,
)
from linguary.application.validators import TranslationResultValidator, expectation_for_unit
from linguary.application.validators.content_plan import (
    resolve_content_coverage,
    resolve_response_evidence,
    validate_content_coverage,
    validate_note_sources,
)
from linguary.application.validators.dialogue import segmented_dialogue_seam_violation
from linguary.domain import (
    BlockTreatment,
    LLMCallStage,
    TaskStatus,
    TaskType,
    TranslationUnit,
    TranslationUnitItem,
    glossary_key,
    without_footnote_markers,
)
from linguary.domain.book_conditions import WorkStateError, thaw
from linguary.domain.content_plan import ContentEvidence, canonical_sha
from linguary.domain.correction import (
    AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
    CORRECTION_POLICY_VERSION_V3,
    DEFAULT_CORRECTION_MAX_REQUEST_BYTES,
    REVIEW_ARTIFACT_KEY,
    CorrectionCandidate,
    CorrectionCheck,
    correction_task_identity,
)
from linguary.domain.inline_markup import strip_inline_italics
from linguary.domain.llm_log import CallContext

logger = logging.getLogger(__name__)


def _log_flagged_correction_selectivity(command: CorrectChapterCommand, inputs: Any) -> None:
    if getattr(inputs, 'correction_mode', 'full') != 'flagged_only':
        return
    flagged, eligible = flagged_correction_stats(inputs)
    ratio = (flagged / eligible) if eligible else 0.0
    run_id = getattr(getattr(inputs, 'run', None), 'id', None)
    logger.info(
        "Chapter flagged_only correction selectivity: book_id=%s section_id=%s "
        "run_id=%s flagged=%d eligible=%d ratio=%.3f",
        command.book_id,
        command.section_id,
        run_id or '',
        flagged,
        eligible,
        ratio,
        extra={
            'book_id': command.book_id,
            'section_id': command.section_id,
            'run_id': run_id,
            'correction_mode': 'flagged_only',
            'flagged': flagged,
            'eligible': eligible,
            'ratio': round(ratio, 4),
        },
    )


def _accepts_keyword(method: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    if name in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


@dataclass(frozen=True, slots=True)
class CorrectChapterCommand:
    book_id: str
    section_id: str
    task_id: str


@dataclass(frozen=True, slots=True)
class CorrectChapterResult:
    section_id: str
    run_id: str
    checked_blocks: int = 0


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


_STATIC_CHAPTER_PREFIX_KEYS = (
    'schema_version',
    'book_id',
    'section_id',
    'source_language',
    'target_language',
    'book_conditions',
    'run_glossary',
    'book_translation_rules',
    'book_lexical_rules',
    'chapter_analysis',
    'chapter_blocks',
)


def _normalize_sorted_keys(value: Any) -> Any:
    return json.loads(_json(value))


_STRIPPED_GLOSSARY_KEYS = ('id', 'book_id', 'created_at', 'concept_id')


def _clean_glossary_entry(entry: Any) -> Any:
    if not isinstance(entry, Mapping):
        return entry
    return {
        k: v
        for k, v in entry.items()
        if k not in _STRIPPED_GLOSSARY_KEYS
        and not (k == 'note' and (v is None or (isinstance(v, str) and not v.strip())))
        and not (k == 'aliases' and not v)
    }


def _reconcile_glossary_entry_note(
    entry: Any,
    *,
    mandatory_glossary: Sequence[Any],
    chapter_candidates: Sequence[Any],
) -> Any:
    if not mandatory_glossary or not isinstance(entry, Mapping):
        return entry
    raw_note = entry.get('note')
    source_text = entry.get('source_text')
    if (
        not isinstance(raw_note, str)
        or not raw_note.strip()
        or not isinstance(source_text, str)
    ):
        return entry
    translation = entry.get('translation')
    reconciled_note = note_respecting_glossary(
        cast(
            Any,
            SimpleNamespace(
                source_text=source_text,
                translation=translation if isinstance(translation, str) else '',
                type=entry.get('type'),
                note=raw_note,
            ),
        ),
        decisions=cast(Any, mandatory_glossary),
        chapter_candidates=cast(Any, chapter_candidates),
    )
    if reconciled_note == raw_note:
        return entry
    return {**entry, 'note': reconciled_note}


def _llm_run_glossary(
    glossary: Any,
    *,
    mandatory_glossary: Sequence[Any] = (),
    chapter_candidates: Sequence[Any] = (),
) -> Any:
    raw = thaw(glossary)
    if isinstance(raw, Mapping):
        out = {k: v for k, v in raw.items() if k not in _STRIPPED_GLOSSARY_KEYS}
        if isinstance(out.get('entries'), (list, tuple)):
            out['entries'] = [
                _clean_glossary_entry(
                    _reconcile_glossary_entry_note(
                        e,
                        mandatory_glossary=mandatory_glossary,
                        chapter_candidates=chapter_candidates,
                    )
                )
                for e in out['entries']
            ]
        return out
    if isinstance(raw, (list, tuple)):
        return [
            _clean_glossary_entry(
                _reconcile_glossary_entry_note(
                    e,
                    mandatory_glossary=mandatory_glossary,
                    chapter_candidates=chapter_candidates,
                )
            )
            for e in raw
        ]
    return raw


def _filter_llm_run_glossary(glossary: Any, window_text: str) -> Any:
    word_stems = _extract_word_stems(window_text)
    normalized_window = glossary_key(window_text)

    def _matches(entry: Any) -> bool:
        if not isinstance(entry, Mapping):
            return True
        if entry.get("type") == "term" and entry.get("status") == "suggested":
            short = explicit_short_form(entry.get("note", ""))
            if short and re.search(rf"(?<!\w){re.escape(short[0])}(?!\w)", window_text, re.I):
                return True
        return matches_glossary_entry_in_text(
            entry,
            window_text,
            word_stems,
            normalized_text=normalized_window,
            allow_head_noun_alias=True,
        )

    if isinstance(glossary, Mapping):
        if isinstance(glossary.get('entries'), (list, tuple)):
            return {**glossary, 'entries': [e for e in glossary['entries'] if _matches(e)]}
        return glossary
    if isinstance(glossary, (list, tuple)):
        return [e for e in glossary if _matches(e)]
    return glossary


def _filtered_chapter_context(
    inputs: Any,
    allowed_block_ids: Sequence[str] | set[str] | None = None,
    *,
    target_block_ids: Sequence[str] | set[str] | None = None,
) -> dict[str, Any]:
    requested_ids = target_block_ids if allowed_block_ids is None else allowed_block_ids
    context = dict(getattr(inputs, 'context', None) or {})
    document = getattr(inputs, 'document', None)
    if document is not None:
        if 'book_id' not in context and getattr(document, 'id', None) is not None:
            context['book_id'] = document.id
        if 'source_language' not in context and getattr(document, 'source_language', None) is not None:
            context['source_language'] = document.source_language
        if 'target_language' not in context and getattr(document, 'target_language', None) is not None:
            context['target_language'] = document.target_language
    section = getattr(inputs, 'section', None)
    if section is not None and 'section_id' not in context and getattr(section, 'id', None) is not None:
        context['section_id'] = section.id
    run = getattr(inputs, 'run', None)
    run_glossary_snapshot = getattr(run, 'glossary_snapshot', None) if run is not None else None
    use_full_run_glossary = bool(
        run_glossary_snapshot is not None
        and getattr(run_glossary_snapshot, 'entries', None)
    )
    mandatory_glossary = (
        tuple(getattr(run_glossary_snapshot, 'mandatory_entries', ()) or ())
        if run_glossary_snapshot is not None
        else ()
    )
    analysis_obj = getattr(inputs, 'analysis', None)
    chapter_candidates = (
        tuple(getattr(analysis_obj, 'glossary_candidates', ()) or ())
        if analysis_obj is not None
        else ()
    )
    if not chapter_candidates and isinstance(context.get('chapter_analysis'), Mapping):
        raw_cands = context['chapter_analysis'].get('glossary_candidates')
        if isinstance(raw_cands, (list, tuple)):
            chapter_candidates = tuple(
                SimpleNamespace(
                    source_text=c['source_text'],
                    suggested_translation=c['suggested_translation'],
                )
                for c in raw_cands
                if isinstance(c, Mapping)
                and isinstance(c.get('source_text'), str)
                and isinstance(c.get('suggested_translation'), str)
            )
    if 'run_glossary' in context and context['run_glossary'] is not None:
        if use_full_run_glossary:
            context['run_glossary'] = _llm_run_glossary(
                _glossary_snapshot_payload(run_glossary_snapshot),
                mandatory_glossary=mandatory_glossary,
                chapter_candidates=chapter_candidates,
            )
        else:
            context['run_glossary'] = _llm_run_glossary(
                context['run_glossary'],
                mandatory_glossary=mandatory_glossary,
                chapter_candidates=chapter_candidates,
            )
    aliases = getattr(inputs, 'block_aliases', {})
    window_block_ids: set[str] | None = None
    blocks = getattr(inputs, 'blocks', ())
    target_set = set(requested_ids) if requested_ids is not None else set()
    ordered_blocks = (
        section.ordered_blocks
        if section is not None and hasattr(section, 'ordered_blocks')
        else blocks
    )
    if blocks and 0 < len(target_set) < len(blocks):
        ordered_ids = [b.id for b in ordered_blocks]
        window_block_ids = set(target_set)
        for idx, bid in enumerate(ordered_ids):
            if bid in target_set:
                window_block_ids.update(
                    ordered_ids[max(0, idx - 2) : min(len(ordered_ids), idx + 3)]
                )
        allowed_aliases = {aliases.get(bid, bid) for bid in window_block_ids} | window_block_ids
        if isinstance(context.get('chapter_blocks'), (list, tuple)):
            context['chapter_blocks'] = [
                cb for cb in context['chapter_blocks']
                if isinstance(cb, Mapping) and cb.get('block_id') in allowed_aliases
            ]
    elif not blocks and target_set and isinstance(context.get('chapter_blocks'), (list, tuple)):
        cb_ids = [
            cb.get('block_id')
            for cb in context['chapter_blocks']
            if isinstance(cb, Mapping) and isinstance(cb.get('block_id'), str)
        ]
        target_aliases = {aliases.get(bid, bid) for bid in target_set} | target_set
        if 0 < len(target_aliases & set(cb_ids)) < len(cb_ids):
            window_aliases = set(target_aliases)
            for idx, cid in enumerate(cb_ids):
                if cid in target_aliases:
                    window_aliases.update(cb_ids[max(0, idx - 2) : min(len(cb_ids), idx + 3)])
            window_block_ids = window_aliases
            context['chapter_blocks'] = [
                cb for cb in context['chapter_blocks']
                if isinstance(cb, Mapping) and cb.get('block_id') in window_aliases
            ]
    if (target_set or use_full_run_glossary) and 'run_glossary' in context and context['run_glossary'] is not None:
        if isinstance(context.get('chapter_blocks'), (list, tuple)):
            window_texts = [
                cb['text']
                for cb in context['chapter_blocks']
                if isinstance(cb, Mapping) and isinstance(cb.get('text'), str)
            ]
            context['run_glossary'] = _filter_llm_run_glossary(
                context['run_glossary'],
                ' '.join(window_texts),
            )
        elif ordered_blocks:
            active_ids = (
                window_block_ids
                if window_block_ids is not None
                else (
                    ({b.id for b in ordered_blocks} & target_set or {b.id for b in ordered_blocks})
                    if target_set
                    else {b.id for b in ordered_blocks}
                )
            )
            window_texts = [
                b.text
                for b in ordered_blocks
                if getattr(b, 'id', None) in active_ids and isinstance(getattr(b, 'text', None), str)
            ]
            context['run_glossary'] = _filter_llm_run_glossary(
                context['run_glossary'],
                ' '.join(window_texts),
            )
    raw_book_rules = context.get('book_translation_rules')
    book_rules = tuple(
        rule
        for rule in (raw_book_rules if isinstance(raw_book_rules, (list, tuple)) else ())
        if isinstance(rule, str) and rule.strip()
    )
    if not book_rules:
        inputs_book_rules = getattr(inputs, 'book_translation_rules', ())
        if isinstance(inputs_book_rules, (list, tuple)):
            book_rules = tuple(
                rule
                for rule in inputs_book_rules
                if isinstance(rule, str) and rule.strip()
            )
            if book_rules:
                context['book_translation_rules'] = list(book_rules)
    corrected = getattr(inputs, 'prompt_address_rules', None)
    if corrected is not None:
        book_rules = corrected
        if corrected:
            context['book_translation_rules'] = list(corrected)
        else:
            context.pop('book_translation_rules', None)
    lexical = getattr(inputs, 'book_lexical_rules', ())
    if lexical:
        context['book_lexical_rules'] = list(lexical)
    if 'chapter_analysis' in context:
        block_order: dict[str, int] = {
            b.id: idx for idx, b in enumerate(ordered_blocks) if hasattr(b, 'id')
        }
        context['chapter_analysis'] = _llm_chapter_analysis(
            context['chapter_analysis'],
            aliases,
            allowed_block_ids=window_block_ids,
            block_order=block_order or None,
            mandatory_glossary=mandatory_glossary,
            chapter_candidates=chapter_candidates,
            book_translation_rules=book_rules,
            book_lexical_rules=lexical,
            suggested_terms=tuple(e for e in getattr(run_glossary_snapshot, "entries", ()) if e not in mandatory_glossary),
        )
    return context


def _request_input_json(
    context: Mapping[str, Any],
    *,
    payload_key: str,
    payload_value: Any,
) -> str:
    ordered_body: dict[str, Any] = {}
    for key in _STATIC_CHAPTER_PREFIX_KEYS:
        if key in context:
            ordered_body[key] = _normalize_sorted_keys(context[key])
    for key in sorted(context):
        if key not in ordered_body and key != payload_key:
            ordered_body[key] = _normalize_sorted_keys(context[key])
    ordered_body[payload_key] = _normalize_sorted_keys(payload_value)
    return json.dumps(
        ordered_body,
        ensure_ascii=False,
        sort_keys=False,
        separators=(',', ':'),
        allow_nan=False,
    )


# Calibrated wire-envelope overhead constants (JSON schema + request wrapper + provider metadata,
# measured against serialize_request(..., include_openrouter_provider=True) + ~1.4-1.7 KB margin).
_PROPOSE_V2_WIRE_ENVELOPE_BYTES = 6_000
_PROPOSE_V1_WIRE_ENVELOPE_BYTES = 4_500
_REVIEW_WIRE_ENVELOPE_BYTES = 2_500


def _snapshot_prompt_text(snapshot: Any, attr: str) -> str:
    value = getattr(snapshot, attr, '')
    return value if isinstance(value, str) else ''


def _wire_request_bytes(
    input_text: str,
    instructions: str,
    *,
    envelope_bytes: int,
) -> int:
    return (
        len(json.dumps(input_text, ensure_ascii=False).encode('utf-8'))
        + len(json.dumps(instructions, ensure_ascii=False).encode('utf-8'))
        + envelope_bytes
    )


def _segmented_dialogue_seam_warning_for_block(
    inputs: Any,
    block_id: str,
    result: Any,
    blocks_by_id: Mapping[str, Any],
) -> str | None:
    if result is None:
        return None
    document = getattr(inputs, 'document', None)
    target_language = getattr(document, 'target_language', None)
    if not isinstance(target_language, str):
        ctx = getattr(inputs, 'context', None)
        raw_lang = ctx.get('target_language') if isinstance(ctx, Mapping) else None
        target_language = raw_lang if isinstance(raw_lang, str) else ''
    if not target_language:
        return None
    source_block = blocks_by_id.get(block_id)
    if (
        source_block is None
        or not hasattr(source_block, 'segments')
        or len(source_block.segments) < 2
    ):
        return None
    seg_translations = getattr(result, 'segment_translations', None)
    if not seg_translations:
        return None
    seg_treatments = getattr(result, 'segment_treatments', ()) or ()
    if not seg_treatments:
        analysis = getattr(inputs, 'analysis', None)
        plan = getattr(analysis, 'treatment_plan', None) if analysis is not None else None
        if plan is not None and hasattr(plan, 'items'):
            plan_item = next((p for p in plan.items if p.block_id == block_id), None)
            if plan_item is not None and getattr(plan_item, 'segment_treatments', ()):
                seg_treatments = plan_item.segment_treatments
    treatment = getattr(result, 'treatment', BlockTreatment.TRANSLATE)
    segments = tuple(
        SegmentTranslationResponse(index=index, translated_text=text)
        for index, text in enumerate(seg_translations, start=1)
        if isinstance(text, str) and text.strip()
    )
    if len(segments) < 2:
        return None
    block_resp = BlockResultResponse(
        source_block_id=block_id,
        treatment=treatment,
        translated_text=None,
        segments=segments,
    )
    unit_item = TranslationUnitItem(
        block=source_block,
        treatment=treatment,
        segment_treatments=tuple(seg_treatments),
    )
    return segmented_dialogue_seam_violation(
        block_resp,
        item=unit_item,
        target_language=target_language,
    )


def _build_propose_input_text(
    inputs: Any,
    block_ids: Sequence[str],
    *,
    is_v2: bool,
) -> str:
    difficulty_aliases = _inputs_difficulty_aliases(inputs)
    fact_aliases = _inputs_fact_aliases(inputs)
    context = _filtered_chapter_context(inputs, block_ids)
    aliases = getattr(inputs, 'block_aliases', {}) or {}
    results = getattr(inputs, 'results', None) or {}
    section = getattr(inputs, 'section', None)
    source_blocks = (
        section.ordered_blocks
        if section is not None and hasattr(section, 'ordered_blocks')
        else getattr(inputs, 'blocks', ())
    )
    blocks_by_id = {b.id: b for b in source_blocks if hasattr(b, 'id')}
    blocks_payload = []
    for block_id in block_ids:
        alias = aliases.get(block_id, block_id)
        result = results.get(block_id)
        current_result = (
            _llm_block_result(
                asdict(result) if hasattr(result, '__dataclass_fields__') else thaw(result),
                aliases,
                difficulty_aliases=difficulty_aliases,
            )
            if result is not None
            else {}
        )
        block_entry: dict[str, Any] = dict(
            block_id=alias,
            current_result=current_result,
        )
        warnings = getattr(result, 'warnings', None) if result is not None else None
        if is_v2:
            aliased_warnings: list[str] = []
            if warnings:
                for w in warnings:
                    raw_msg = w.get('message') if isinstance(w, Mapping) else getattr(w, 'message', None)
                    if not isinstance(raw_msg, str) or not raw_msg.strip():
                        continue
                    aliased_warnings.append(
                        _alias_error_for_retry(
                            raw_msg.strip(),
                            aliases,
                            difficulty_aliases,
                            fact_aliases,
                        )
                    )
            seam_warning = _segmented_dialogue_seam_warning_for_block(
                inputs, block_id, result, blocks_by_id
            )
            if seam_warning:
                aliased_warnings.append(
                    _alias_error_for_retry(
                        seam_warning,
                        aliases,
                        difficulty_aliases,
                        fact_aliases,
                    )
                )
            deduped_warnings = list(dict.fromkeys(aliased_warnings))
            if deduped_warnings:
                block_entry['validator_warnings'] = deduped_warnings
        blocks_payload.append(block_entry)
    return _request_input_json(context, payload_key='blocks', payload_value=blocks_payload)


def _build_review_input_text(
    inputs: Any,
    candidates: Sequence[Any],
) -> str:
    difficulty_aliases = _inputs_difficulty_aliases(inputs)
    allowed_block_ids = {c.block_id for c in candidates}
    # Do NOT add referenced bN blocks into allowed_block_ids so scenes/analysis stay compact.
    context = _filtered_chapter_context(inputs, allowed_block_ids)
    for key in ('run_glossary', 'chapter_analysis', 'chapter_blocks'):
        context.setdefault(key, None)
    aliases = getattr(inputs, 'block_aliases', {}) or {}
    alias_to_block_id = getattr(inputs, 'alias_to_block_id', None) or {
        alias: bid for bid, alias in aliases.items()
    }
    section = getattr(inputs, 'section', None)
    ordered_blocks = (
        section.ordered_blocks
        if section is not None and hasattr(section, 'ordered_blocks')
        else getattr(inputs, 'blocks', ())
    )
    ordered_ids = [b.id for b in ordered_blocks if hasattr(b, 'id')]
    blocks_by_id = {b.id: b for b in ordered_blocks if hasattr(b, 'id')}
    block_order = {bid: idx for idx, bid in enumerate(ordered_ids)}

    neighbor_block_ids: set[str] = set()
    for idx, bid in enumerate(ordered_ids):
        if bid in allowed_block_ids:
            for n_idx in range(max(0, idx - 2), min(len(ordered_ids), idx + 3)):
                neighbor_bid = ordered_ids[n_idx]
                if neighbor_bid not in allowed_block_ids:
                    neighbor_block_ids.add(neighbor_bid)

    referenced_ids = _referenced_block_ids(candidates, alias_to_block_id) - allowed_block_ids
    if referenced_ids and isinstance(context.get('chapter_blocks'), (list, tuple)):
        existing_blocks = list(context['chapter_blocks'])
        existing_aliases = {
            cb.get('block_id')
            for cb in existing_blocks
            if isinstance(cb, Mapping)
        }
        for ref_bid in referenced_ids:
            ref_alias = aliases.get(ref_bid, ref_bid)
            if ref_alias not in existing_aliases and ref_bid in blocks_by_id:
                existing_blocks.append({'block_id': ref_alias, 'text': blocks_by_id[ref_bid].text})
                existing_aliases.add(ref_alias)
        existing_blocks.sort(
            key=lambda cb: (
                block_order.get(
                    alias_to_block_id.get(cb.get('block_id', ''), cb.get('block_id', '')),
                    len(ordered_ids),
                )
                if isinstance(cb, Mapping)
                else len(ordered_ids)
            )
        )
        context['chapter_blocks'] = existing_blocks

    results_map = getattr(inputs, 'results', None) or {}
    neighbor_translations: dict[str, str] = {}
    for bid in sorted(
        neighbor_block_ids | referenced_ids,
        key=lambda item_id: block_order.get(item_id, len(ordered_ids)),
    ):
        tr_text = _block_translation_text(results_map.get(bid))
        if tr_text is not None:
            neighbor_translations[aliases.get(bid, bid)] = tr_text
    context['neighbor_translations'] = neighbor_translations

    candidates_payload = []
    for idx, c in enumerate(candidates, start=1):
        payload = getattr(c, 'payload', None) or {}
        cur_raw = payload.get('current_result')
        prop_raw = payload.get('result')
        current_llm = (
            _llm_block_result(
                thaw(cur_raw),
                aliases,
                difficulty_aliases=difficulty_aliases,
            )
            if isinstance(cur_raw, Mapping)
            else cur_raw
        )
        proposed_llm = (
            _llm_block_result(
                thaw(prop_raw),
                aliases,
                difficulty_aliases=difficulty_aliases,
            )
            if isinstance(prop_raw, Mapping)
            else prop_raw
        )
        changes = (
            _candidate_changes(current_llm, proposed_llm)
            if isinstance(current_llm, Mapping) and isinstance(proposed_llm, Mapping)
            else ()
        )
        proposal = payload.get('proposal')
        issues = thaw(proposal.get('issues', ())) if isinstance(proposal, Mapping) else ()
        candidates_payload.append(
            dict(
                candidate_id=f'c{idx}',
                block_id=aliases.get(c.block_id, c.block_id),
                current_result=current_llm,
                changes=changes,
                issues=issues,
            )
        )
    return _request_input_json(context, payload_key='candidates', payload_value=candidates_payload)


def _measure_propose_request_bytes(
    inputs: Any,
    block_ids: Sequence[str],
    *,
    instructions: str = '',
    is_v2: bool = True,
) -> int:
    input_text = _build_propose_input_text(inputs, block_ids, is_v2=is_v2)
    envelope = _PROPOSE_V2_WIRE_ENVELOPE_BYTES if is_v2 else _PROPOSE_V1_WIRE_ENVELOPE_BYTES
    return _wire_request_bytes(input_text, instructions, envelope_bytes=envelope)


def _measure_review_request_bytes(
    inputs: Any,
    block_ids: Sequence[str],
    candidates_by_block: Mapping[str, Any],
    *,
    instructions: str = '',
) -> int:
    candidates = tuple(
        candidates_by_block[bid] for bid in block_ids if bid in candidates_by_block
    )
    input_text = _build_review_input_text(inputs, candidates)
    return _wire_request_bytes(
        input_text,
        instructions,
        envelope_bytes=_REVIEW_WIRE_ENVELOPE_BYTES,
    )


def _fit_chunk_to_byte_budget(
    chunk: tuple[str, ...],
    *,
    byte_limit: int,
    measure: Callable[[Sequence[str]], int],
) -> list[tuple[str, ...]]:
    if len(chunk) <= 1 or measure(chunk) <= byte_limit:
        return [chunk]
    mid = len(chunk) // 2
    return (
        _fit_chunk_to_byte_budget(chunk[:mid], byte_limit=byte_limit, measure=measure)
        + _fit_chunk_to_byte_budget(chunk[mid:], byte_limit=byte_limit, measure=measure)
    )


def _chunk_correction_blocks(
    block_ids: Sequence[str],
    inputs: Any,
    max_chars: int | None,
    *,
    max_request_bytes: int | None = None,
    candidates_by_block: Mapping[str, Any] | None = None,
    measure_bytes: Callable[[Sequence[str]], int] | None = None,
) -> tuple[tuple[str, ...], ...]:
    ordered = tuple(block_ids)
    if not ordered:
        return ()
    blocks = getattr(inputs, 'blocks', None)
    char_limit = max_chars if (max_chars is not None and max_chars > 1) else None
    byte_limit = max_request_bytes if (max_request_bytes is not None and max_request_bytes > 0) else None
    if char_limit is None and byte_limit is None:
        return (ordered,)
    if not blocks:
        if byte_limit is not None and measure_bytes is not None:
            return tuple(
                _fit_chunk_to_byte_budget(ordered, byte_limit=byte_limit, measure=measure_bytes)
            )
        return (ordered,)
    blocks_by_id = {
        block.id: block
        for block in blocks
        if hasattr(block, 'id') and hasattr(block, 'text')
    }
    if not blocks_by_id:
        if byte_limit is not None and measure_bytes is not None:
            return tuple(
                _fit_chunk_to_byte_budget(ordered, byte_limit=byte_limit, measure=measure_bytes)
            )
        return (ordered,)

    if char_limit is not None:
        char_chunks: list[tuple[str, ...]] = []
        current: list[str] = []
        current_chars = 0
        for block_id in ordered:
            block = blocks_by_id.get(block_id)
            block_len = len(block.text) if block is not None else 0
            if current and current_chars + block_len > char_limit:
                char_chunks.append(tuple(current))
                current = []
                current_chars = 0
            current.append(block_id)
            current_chars += block_len
        if current:
            char_chunks.append(tuple(current))
    else:
        char_chunks = [ordered]

    if byte_limit is None:
        return tuple(char_chunks)

    if measure_bytes is not None:
        effective_measure = measure_bytes
    else:
        snapshot = getattr(inputs, 'snapshot', None)
        if candidates_by_block is not None:
            raw_review_prompt = getattr(snapshot, 'review_prompt', '')
            review_instructions = raw_review_prompt if isinstance(raw_review_prompt, str) else ''

            def effective_measure(
                chunk: Sequence[str],
                *,
                _inputs: Any = inputs,
                _cands: Mapping[str, Any] = candidates_by_block,
                _instr: str = review_instructions,
            ) -> int:
                return _measure_review_request_bytes(
                    _inputs,
                    chunk,
                    _cands,
                    instructions=_instr,
                )
        else:
            raw_prompt = getattr(snapshot, 'prompt', '')
            propose_instructions = raw_prompt if isinstance(raw_prompt, str) else ''
            is_v2 = isinstance(snapshot, CorrectionSnapshotV2) or hasattr(snapshot, 'review_prompt')

            def effective_measure(
                chunk: Sequence[str],
                *,
                _inputs: Any = inputs,
                _instr: str = propose_instructions,
                _is_v2: bool = is_v2,
            ) -> int:
                return _measure_propose_request_bytes(
                    _inputs,
                    chunk,
                    instructions=_instr,
                    is_v2=_is_v2,
                )

    fitted: list[tuple[str, ...]] = []
    for chunk in char_chunks:
        fitted.extend(
            _fit_chunk_to_byte_budget(chunk, byte_limit=byte_limit, measure=effective_measure)
        )
    return tuple(fitted)


def _needs_plan_id_alias(raw_id: Any, prefix: str) -> bool:
    return isinstance(raw_id, str) and (raw_id.startswith(prefix) or len(raw_id) > 16)


def _difficulty_aliases(analysis: Any) -> dict[str, str]:
    if analysis is None:
        return {}
    raw = thaw(analysis) if isinstance(analysis, Mapping) else analysis
    cp = raw.get('content_plan') if isinstance(raw, Mapping) else getattr(raw, 'content_plan', None)
    if cp is None:
        return {}
    difficulties = cp.get('difficulties') if isinstance(cp, Mapping) else getattr(cp, 'difficulties', None)
    if not isinstance(difficulties, (list, tuple)):
        return {}
    aliases: dict[str, str] = {}
    for idx, d in enumerate(difficulties, start=1):
        diff_id = d.get('id') if isinstance(d, Mapping) else getattr(d, 'id', None)
        if isinstance(diff_id, str) and _needs_plan_id_alias(diff_id, 'df-'):
            aliases[diff_id] = f'd{idx}'
    return aliases


def _fact_aliases(analysis: Any) -> dict[str, str]:
    if analysis is None:
        return {}
    raw = thaw(analysis) if isinstance(analysis, Mapping) else analysis
    cp = raw.get('content_plan') if isinstance(raw, Mapping) else getattr(raw, 'content_plan', None)
    if cp is None:
        return {}
    facts = cp.get('context_facts') if isinstance(cp, Mapping) else getattr(cp, 'context_facts', None)
    if not isinstance(facts, (list, tuple)):
        return {}
    aliases: dict[str, str] = {}
    for idx, f in enumerate(facts, start=1):
        fact_id = f.get('id') if isinstance(f, Mapping) else getattr(f, 'id', None)
        if isinstance(fact_id, str) and _needs_plan_id_alias(fact_id, 'cf-'):
            aliases[fact_id] = f'f{idx}'
    return aliases


def _inputs_difficulty_aliases(inputs: Any) -> Mapping[str, str]:
    explicit = getattr(inputs, 'difficulty_aliases', None)
    if explicit is not None:
        return explicit
    raw_analysis = (
        getattr(inputs, 'analysis', None)
        or (inputs.context.get('chapter_analysis') if isinstance(getattr(inputs, 'context', None), Mapping) else None)
    )
    return _difficulty_aliases(raw_analysis)


def _inputs_fact_aliases(inputs: Any) -> Mapping[str, str]:
    explicit = getattr(inputs, 'fact_aliases', None)
    if explicit is not None:
        return explicit
    raw_analysis = (
        getattr(inputs, 'analysis', None)
        or (inputs.context.get('chapter_analysis') if isinstance(getattr(inputs, 'context', None), Mapping) else None)
    )
    return _fact_aliases(raw_analysis)


def _alias_error_for_retry[T: (Exception, str)](
    error: T,
    block_aliases: Mapping[str, str] | None = None,
    difficulty_aliases: Mapping[str, str] | None = None,
    fact_aliases: Mapping[str, str] | None = None,
    candidate_aliases: Mapping[str, str] | None = None,
) -> T:
    replacements: dict[str, str] = {}
    for mapping in (block_aliases, difficulty_aliases, fact_aliases, candidate_aliases):
        if mapping:
            replacements.update(mapping)
    if not replacements:
        return error
    raw_message = error if isinstance(error, str) else str(error)
    sorted_keys = [k for k in sorted(replacements, key=len, reverse=True) if k]
    if sorted_keys:
        pattern = re.compile(
            r"(?<![0-9A-Za-z_-])("
            + "|".join(re.escape(k) for k in sorted_keys)
            + r")(?![0-9A-Za-z_-])"
        )
        message = pattern.sub(lambda m: replacements[m.group(0)], raw_message)
    else:
        message = raw_message
    if isinstance(error, str):
        return cast(T, message)
    expectation = getattr(error, 'expectation', None)
    new_expectation = expectation
    if expectation is not None and getattr(expectation, 'blocks', None):
        aliased_blocks = tuple(
            replace(b, block_id=replacements.get(b.block_id, b.block_id))
            for b in expectation.blocks
        )
        if aliased_blocks != expectation.blocks:
            new_expectation = replace(expectation, blocks=aliased_blocks)
    violation = getattr(error, 'violation', None)
    new_violation = violation
    if violation is not None and getattr(violation, 'block_ids', None):
        aliased_block_ids = tuple(
            replacements.get(b, b) for b in violation.block_ids
        )
        if aliased_block_ids != violation.block_ids:
            new_violation = replace(violation, block_ids=aliased_block_ids)
    if message == raw_message and new_expectation is expectation and new_violation is violation:
        return error
    copied = copy.copy(error)
    if message != raw_message:
        copied.args = (message, *error.args[1:])
    if new_expectation is not expectation:
        cast(Any, copied).expectation = new_expectation
    if new_violation is not violation:
        cast(Any, copied).violation = new_violation
    return copied


def _llm_anchor(anchor: Mapping[str, Any], aliases: Mapping[str, str]) -> dict[str, Any]:
    out = {k: v for k, v in anchor.items() if k not in ('start', 'end')}
    if 'block_id' in out and isinstance(out['block_id'], str):
        out['block_id'] = aliases.get(out['block_id'], out['block_id'])
    return out


def _compact_llm_scenes(
    scenes: Sequence[Any],
    aliases: Mapping[str, str],
    *,
    allowed_block_ids: set[str] | None,
    allowed_with_aliases: set[str] | None,
    block_order: Mapping[str, int] | None,
) -> list[Any]:
    allowed_positions = (
        sorted(block_order[bid] for bid in allowed_block_ids if bid in block_order)
        if (allowed_block_ids is not None and block_order)
        else []
    )
    allowed_pos_set = set(allowed_positions)

    compacted: list[Any] = []
    for raw_scene in scenes:
        if not isinstance(raw_scene, Mapping):
            compacted.append(raw_scene)
            continue
        start_id = raw_scene.get('start_block_id')
        end_id = raw_scene.get('end_block_id')
        if allowed_block_ids is not None:
            if allowed_positions and block_order is not None:
                start_pos = block_order.get(start_id) if isinstance(start_id, str) else None
                end_pos = block_order.get(end_id) if isinstance(end_id, str) else None
                if start_pos is not None and end_pos is not None:
                    lo, hi = (start_pos, end_pos) if start_pos <= end_pos else (end_pos, start_pos)
                    idx = bisect_left(allowed_positions, lo)
                    if idx >= len(allowed_positions) or allowed_positions[idx] > hi:
                        continue
                elif start_pos is not None:
                    if start_pos not in allowed_pos_set:
                        continue
                elif end_pos is not None:
                    if end_pos not in allowed_pos_set:
                        continue
                else:
                    assert allowed_with_aliases is not None
                    start_aliased = aliases.get(start_id, start_id) if isinstance(start_id, str) else start_id
                    end_aliased = aliases.get(end_id, end_id) if isinstance(end_id, str) else end_id
                    if (
                        start_id not in allowed_with_aliases
                        and end_id not in allowed_with_aliases
                        and start_aliased not in allowed_with_aliases
                        and end_aliased not in allowed_with_aliases
                    ):
                        continue
            else:
                assert allowed_with_aliases is not None
                start_aliased = aliases.get(start_id, start_id) if isinstance(start_id, str) else start_id
                end_aliased = aliases.get(end_id, end_id) if isinstance(end_id, str) else end_id
                if (
                    start_id not in allowed_with_aliases
                    and end_id not in allowed_with_aliases
                    and start_aliased not in allowed_with_aliases
                    and end_aliased not in allowed_with_aliases
                ):
                    continue
        compacted.append(
            {
                'start_block_id': aliases.get(start_id, start_id) if isinstance(start_id, str) else start_id,
                'end_block_id': aliases.get(end_id, end_id) if isinstance(end_id, str) else end_id,
                'summary': raw_scene.get('summary', ''),
                'location': raw_scene.get('location', ''),
                'participants': list(raw_scene.get('participants', ())),
            }
        )
    return compacted


def _llm_chapter_analysis(
    analysis: Mapping[str, Any] | None,
    aliases: Mapping[str, str],
    *,
    allowed_block_ids: set[str] | None = None,
    block_order: Mapping[str, int] | None = None,
    mandatory_glossary: Sequence[Any] = (),
    chapter_candidates: Sequence[Any] = (),
    book_translation_rules: Sequence[str] = (),
    book_lexical_rules: Sequence[str] = (),
    suggested_terms: Sequence[Any] = (),
) -> dict[str, Any] | None:
    if analysis is None:
        return None
    allowed = (
        ({aliases.get(bid, bid) for bid in allowed_block_ids} | set(allowed_block_ids))
        if allowed_block_ids is not None
        else None
    )
    out = {
        k: thaw(v)
        for k, v in analysis.items()
        if k
        not in (
            'id',
            'section_id',
            'coverage_status',
            'glossary_candidates',
            'name_translation_evidence',
            'before_you_read_evidence',
        )
    }
    raw_instructions = out.get('translation_instructions')
    if isinstance(raw_instructions, str) and raw_instructions.strip() and (
        mandatory_glossary or book_translation_rules or book_lexical_rules or suggested_terms
    ):
        candidates = tuple(chapter_candidates)
        if not candidates and isinstance(analysis.get('glossary_candidates'), (list, tuple)):
            candidates = tuple(
                SimpleNamespace(
                    source_text=c['source_text'],
                    suggested_translation=c['suggested_translation'],
                )
                for c in analysis['glossary_candidates']
                if isinstance(c, Mapping)
                and isinstance(c.get('source_text'), str)
                and isinstance(c.get('suggested_translation'), str)
            )
        out['translation_instructions'] = instructions_respecting_glossary(
            raw_instructions,
            decisions=cast(Any, mandatory_glossary),
            chapter_candidates=cast(Any, candidates),
            prior_address_rules=book_translation_rules,
            prior_lexical_rules=book_lexical_rules,
            suggested_terms=suggested_terms,
        )
    treatment_plan = out.get('treatment_plan')
    if isinstance(treatment_plan, Mapping):
        tp = {k: v for k, v in treatment_plan.items() if k != 'section_id'}
        if isinstance(tp.get('items'), (list, tuple)):
            items = [
                {**item, 'block_id': aliases.get(item['block_id'], item['block_id'])}
                if isinstance(item, Mapping) and 'block_id' in item
                else item
                for item in tp['items']
            ]
            if allowed is not None:
                items = [
                    item for item in items
                    if not isinstance(item, Mapping) or 'block_id' not in item or item['block_id'] in allowed
                ]
            tp['items'] = items
        out['treatment_plan'] = tp
    content_plan = out.get('content_plan')
    if isinstance(content_plan, Mapping):
        difficulty_aliases = _difficulty_aliases(out)
        cp = {
            k: v
            for k, v in content_plan.items()
            if k not in ('version', 'profile', 'sha256', 'before_you_read_evidence')
        }
        if isinstance(cp.get('difficulties'), (list, tuple)):
            difficulties = []
            for idx, d in enumerate(cp['difficulties'], start=1):
                if isinstance(d, Mapping):
                    diff = dict(d)
                    diff_id = diff.get('id')
                    if isinstance(diff_id, str):
                        if diff_id in difficulty_aliases:
                            diff['id'] = difficulty_aliases[diff_id]
                        elif _needs_plan_id_alias(diff_id, 'df-'):
                            diff['id'] = f'd{idx}'
                    if 'owner_block_id' in diff:
                        diff['owner_block_id'] = aliases.get(diff['owner_block_id'], diff['owner_block_id'])
                    if isinstance(diff.get('anchors'), (list, tuple)):
                        diff['anchors'] = [
                            _llm_anchor(a, aliases) if isinstance(a, Mapping) else a
                            for a in diff['anchors']
                        ]
                    if allowed is not None:
                        in_window = (
                            diff.get('owner_block_id') in allowed
                            or any(
                                isinstance(a, Mapping) and a.get('block_id') in allowed
                                for a in diff.get('anchors', ())
                            )
                        )
                        if not in_window:
                            continue
                    difficulties.append(diff)
                else:
                    difficulties.append(d)
            cp['difficulties'] = difficulties
        if isinstance(cp.get('context_facts'), (list, tuple)):
            facts = []
            for idx, f in enumerate(cp['context_facts'], start=1):
                if isinstance(f, Mapping):
                    fact = dict(f)
                    fact_id = fact.get('id')
                    if _needs_plan_id_alias(fact_id, 'cf-'):
                        fact['id'] = f'f{idx}'
                    if isinstance(fact.get('anchors'), (list, tuple)):
                        fact['anchors'] = [
                            _llm_anchor(a, aliases) if isinstance(a, Mapping) else a
                            for a in fact['anchors']
                        ]
                    if isinstance(fact.get('subject_anchor'), Mapping):
                        fact['subject_anchor'] = _llm_anchor(fact['subject_anchor'], aliases)
                    if allowed is not None:
                        subj = fact.get('subject_anchor')
                        in_window = (
                            (isinstance(subj, Mapping) and subj.get('block_id') in allowed)
                            or any(
                                isinstance(a, Mapping) and a.get('block_id') in allowed
                                for a in fact.get('anchors', ())
                            )
                        )
                        if not in_window:
                            continue
                    facts.append(fact)
                else:
                    facts.append(f)
            cp['context_facts'] = facts
        if isinstance(cp.get('scenes'), (list, tuple)):
            compact_scenes = _compact_llm_scenes(
                cp['scenes'],
                aliases,
                allowed_block_ids=allowed_block_ids,
                allowed_with_aliases=allowed,
                block_order=block_order,
            )
            if compact_scenes:
                cp['scenes'] = compact_scenes
            else:
                cp.pop('scenes', None)
        out['content_plan'] = cp
        # ChapterAnalysis.scenes mirrors content_plan.scenes; avoid sending a raw/duplicate copy.
        out.pop('scenes', None)
    elif isinstance(out.get('scenes'), (list, tuple)):
        compact_scenes = _compact_llm_scenes(
            out['scenes'],
            aliases,
            allowed_block_ids=allowed_block_ids,
            allowed_with_aliases=allowed,
            block_order=block_order,
        )
        if compact_scenes:
            out['scenes'] = compact_scenes
        else:
            out.pop('scenes', None)
    return out


_LLM_RESULT_FIELDS = (
    'treatment',
    'translated_text',
    'glossary_hints',
    'language_notes',
    'fragment_assistances',
)


def _same_quote(first: str, second: str) -> bool:
    clean_first = without_footnote_markers(first).strip()
    clean_second = without_footnote_markers(second).strip()
    return (
        bool(clean_first)
        and bool(clean_second)
        and find_quote_span(clean_first, clean_second) is not None
        and find_quote_span(clean_second, clean_first) is not None
    )


def _llm_block_result(
    result: Mapping[str, Any],
    aliases: Mapping[str, str],
    difficulty_aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in _LLM_RESULT_FIELDS:
        if key not in result:
            continue
        value = thaw(result[key])
        if key == 'language_notes' and isinstance(value, (list, tuple)):
            notes = []
            for n in value:
                if isinstance(n, Mapping):
                    target: dict[str, Any] = {}
                    if 'source_block_id' in n or 'block_id' in n:
                        raw_bid = n.get('source_block_id', n.get('block_id'))
                        target['source_block_id'] = (
                            aliases.get(raw_bid, raw_bid)
                            if isinstance(raw_bid, str)
                            else raw_bid
                        )
                    for k, v in n.items():
                        if k not in ('id', 'block_id', 'source_block_id'):
                            target[k] = v
                    notes.append(target)
                else:
                    notes.append(n)
            out[key] = notes
        elif key == 'fragment_assistances' and isinstance(value, (list, tuple)):
            assistances = []
            fallback_diff_aliases: dict[str, str] = {}
            for fa in value:
                if isinstance(fa, Mapping):
                    item = dict(fa)
                    diff_id = item.get('difficulty_id')
                    if isinstance(diff_id, str):
                        if difficulty_aliases and diff_id in difficulty_aliases:
                            item['difficulty_id'] = difficulty_aliases[diff_id]
                        elif diff_id in aliases:
                            item['difficulty_id'] = aliases[diff_id]
                        elif _needs_plan_id_alias(diff_id, 'df-'):
                            if diff_id not in fallback_diff_aliases:
                                fallback_diff_aliases[diff_id] = f'd{len(fallback_diff_aliases) + 1}'
                            item['difficulty_id'] = fallback_diff_aliases[diff_id]
                    if isinstance(item.get('anchors'), (list, tuple)):
                        item['anchors'] = [
                            _llm_anchor(a, aliases) if isinstance(a, Mapping) else a
                            for a in item['anchors']
                        ]
                    assistances.append(item)
                else:
                    assistances.append(fa)
            out[key] = assistances
        else:
            out[key] = value
    segments = segments_for_correction_request(result)
    if segments is not None:
        out['translated_text'] = None
        out['segments'] = segments
    return out


_SHORT_DIFF_MAX_LEN = 120
_DIFF_CONTEXT_TOKENS = 5
_DIFF_TOKEN_RE = re.compile(r"\n|[^\S\n]+|[^\s]+")
_LIST_DIFF_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('glossary_hints', ('original', 'translation', 'note')),
    ('language_notes', ('original_excerpt', 'translated_excerpt', 'note')),
)


def _render_diff_tokens(tokens: Sequence[str]) -> str:
    return ''.join(token.replace('\n', '\\n') for token in tokens)


def _coalesce_group_opcodes(
    group: Sequence[tuple[str, int, int, int, int]],
    before_tokens: Sequence[str],
) -> list[tuple[str, int, int, int, int]]:
    merged: list[tuple[str, int, int, int, int]] = []
    idx = 0
    while idx < len(group):
        tag, i1, i2, j1, j2 = group[idx]
        if tag != 'equal':
            while (
                idx + 2 < len(group)
                and group[idx + 1][0] == 'equal'
                and group[idx + 2][0] != 'equal'
                and all(
                    tok and '\n' not in tok and tok.isspace()
                    for tok in before_tokens[group[idx + 1][1] : group[idx + 1][2]]
                )
            ):
                i2 = group[idx + 2][2]
                j2 = group[idx + 2][4]
                tag = 'replace' if (i2 > i1 and j2 > j1) else ('delete' if i2 > i1 else 'insert')
                idx += 2
        merged.append((tag, i1, i2, j1, j2))
        idx += 1
    return merged


def _compact_text_diff(
    before: str,
    after: str,
    *,
    context_tokens: int = _DIFF_CONTEXT_TOKENS,
) -> str:
    before_tokens = _DIFF_TOKEN_RE.findall(before)
    after_tokens = _DIFF_TOKEN_RE.findall(after)
    matcher = difflib.SequenceMatcher(None, before_tokens, after_tokens, autojunk=False)
    groups = list(matcher.get_grouped_opcodes(n=context_tokens))
    if not groups:
        if before == after:
            return ''
        return f"[-{before.replace('\n', '\\n')}-][+{after.replace('\n', '\\n')}+]"
    rendered_groups: list[str] = []
    for group in groups:
        parts: list[str] = []
        for tag, i1, i2, j1, j2 in _coalesce_group_opcodes(group, before_tokens):
            if tag == 'equal':
                parts.append(_render_diff_tokens(before_tokens[i1:i2]))
            elif tag == 'delete':
                parts.append(f'[-{_render_diff_tokens(before_tokens[i1:i2])}-]')
            elif tag == 'insert':
                parts.append(f'[+{_render_diff_tokens(after_tokens[j1:j2])}+]')
            elif tag == 'replace':
                parts.append(
                    f'[-{_render_diff_tokens(before_tokens[i1:i2])}-]'
                    f'[+{_render_diff_tokens(after_tokens[j1:j2])}+]'
                )
        rendered_groups.append(''.join(parts).strip(' '))
    prefix = '… ' if groups[0][0][1] > 0 or groups[0][0][3] > 0 else ''
    suffix = (
        ' …'
        if groups[-1][-1][2] < len(before_tokens) or groups[-1][-1][4] < len(after_tokens)
        else ''
    )
    return f"{prefix}{' … '.join(rendered_groups)}{suffix}"


def _field_change_entry(field_path: str, before: Any, after: Any) -> dict[str, Any] | None:
    if before == after:
        return None
    if before is None and after is not None:
        return {'field_path': field_path, 'kind': 'added', 'value': after}
    if before is not None and after is None:
        return {'field_path': field_path, 'kind': 'removed', 'value': before}
    if isinstance(before, str) and isinstance(after, str):
        entry: dict[str, Any] = {
            'field_path': field_path,
            'kind': 'modified',
            'diff': _compact_text_diff(before, after),
            'after': after,
        }
        if len(before) <= _SHORT_DIFF_MAX_LEN and len(after) <= _SHORT_DIFF_MAX_LEN:
            entry['before'] = before
        return entry
    return {'field_path': field_path, 'kind': 'modified', 'before': before, 'after': after}


def _segment_map(llm_result: Mapping[str, Any]) -> dict[int, Any]:
    raw_segments = llm_result.get('segments')
    if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes)):
        return {}
    mapped: dict[int, Any] = {}
    for seg in raw_segments:
        if isinstance(seg, Mapping):
            seg_index = seg.get('index')
            if isinstance(seg_index, int) and not isinstance(seg_index, bool):
                mapped[seg_index] = seg.get('translated_text')
    return mapped


def _candidate_changes(
    current_llm: Mapping[str, Any],
    proposed_llm: Mapping[str, Any],
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    text_change = _field_change_entry(
        'translated_text',
        current_llm.get('translated_text'),
        proposed_llm.get('translated_text'),
    )
    if text_change is not None:
        changes.append(text_change)

    current_segs = _segment_map(current_llm)
    proposed_segs = _segment_map(proposed_llm)
    for seg_index in sorted(set(current_segs) | set(proposed_segs)):
        path = f'segments.{seg_index}.translated_text'
        if seg_index not in current_segs:
            changes.append({'field_path': path, 'kind': 'added', 'value': proposed_segs[seg_index]})
        elif seg_index not in proposed_segs:
            changes.append({'field_path': path, 'kind': 'removed', 'value': current_segs[seg_index]})
        else:
            seg_change = _field_change_entry(path, current_segs[seg_index], proposed_segs[seg_index])
            if seg_change is not None:
                changes.append(seg_change)

    for list_key, editable_fields in _LIST_DIFF_FIELDS:
        raw_cur = current_llm.get(list_key)
        raw_prop = proposed_llm.get(list_key)
        cur_list = (
            list(raw_cur)
            if isinstance(raw_cur, Sequence) and not isinstance(raw_cur, (str, bytes))
            else []
        )
        prop_list = (
            list(raw_prop)
            if isinstance(raw_prop, Sequence) and not isinstance(raw_prop, (str, bytes))
            else []
        )
        common = min(len(cur_list), len(prop_list))
        for idx in range(common):
            cur_item = cur_list[idx]
            prop_item = prop_list[idx]
            if isinstance(cur_item, Mapping) and isinstance(prop_item, Mapping):
                for field_name in editable_fields:
                    entry = _field_change_entry(
                        f'{list_key}.{idx}.{field_name}',
                        cur_item.get(field_name),
                        prop_item.get(field_name),
                    )
                    if entry is not None:
                        changes.append(entry)
            elif cur_item != prop_item:
                entry = _field_change_entry(f'{list_key}.{idx}', cur_item, prop_item)
                if entry is not None:
                    changes.append(entry)
        for idx in range(common, len(prop_list)):
            changes.append({'field_path': f'{list_key}.{idx}', 'kind': 'added', 'value': prop_list[idx]})
        for idx in range(common, len(cur_list)):
            changes.append({'field_path': f'{list_key}.{idx}', 'kind': 'removed', 'value': cur_list[idx]})

    return changes


_BLOCK_ALIAS_REF_RE = re.compile(r"\b(b\d+)\b")


def _normalize_field_path(path: str) -> str:
    return path.replace('[', '.').replace(']', '').strip('.')


def _field_path_allowed(path: str, normalized_allowed: set[str]) -> bool:
    norm = _normalize_field_path(path)
    return any(
        norm == allowed or norm.startswith(f'{allowed}.')
        for allowed in normalized_allowed
    )


def _excerpt_in_texts(excerpt: str | None, texts: Sequence[str]) -> bool:
    if not isinstance(excerpt, str) or not excerpt.strip():
        return False
    return any(find_quote_span(text, excerpt) is not None for text in texts if text)


def _restrict_proposal_to_issue_fields(
    proposal: ProposedBlockResponse,
    previous: Any,
    allowed_paths: set[str],
) -> ProposedBlockResponse:
    """Revert edits outside issue field_paths, preserving dependent translated_excerpt sync."""
    normalized_allowed = {_normalize_field_path(p) for p in allowed_paths if isinstance(p, str) and p.strip()}
    prev_hints = tuple(
        GlossaryHintResponse(original=h.original, translation=h.translation, note=h.note)
        for h in getattr(previous, 'glossary_hints', ()) or ()
    )
    prev_notes = tuple(
        LanguageNoteResponse(
            source_block_id=getattr(n, 'block_id', getattr(n, 'source_block_id', proposal.block_id)),
            original_excerpt=n.original_excerpt,
            note=n.note,
            translated_excerpt=n.translated_excerpt,
        )
        for n in getattr(previous, 'language_notes', ()) or ()
    )

    stored_segs = tuple(getattr(previous, 'segment_translations', ()) or ())
    stored_treatments = tuple(getattr(previous, 'segment_treatments', ()) or ())
    is_multi = len(stored_segs) >= 2 or len(stored_treatments) >= 2

    if is_multi:
        new_translated_text: str | None = None
        prev_seg_map = {
            idx: text
            for idx, text in enumerate(stored_segs, start=1)
            if isinstance(text, str) and text.strip()
        }
        prop_seg_map = {seg.index: seg.translated_text for seg in proposal.segments}
        first_seg_idx = (
            min(prev_seg_map)
            if prev_seg_map
            else (min(prop_seg_map) if prop_seg_map else None)
        )
        allow_first_via_zero = (
            first_seg_idx is not None
            and _field_path_allowed('segments.0.translated_text', normalized_allowed)
        )
        restricted_segs: list[SegmentTranslationResponse] = []
        for seg_idx in sorted(set(prev_seg_map) | set(prop_seg_map)):
            seg_path = f'segments.{seg_idx}.translated_text'
            if _field_path_allowed(seg_path, normalized_allowed) or (
                allow_first_via_zero and seg_idx == first_seg_idx
            ):
                if seg_idx in prop_seg_map:
                    restricted_segs.append(SegmentTranslationResponse(seg_idx, prop_seg_map[seg_idx]))
            elif seg_idx in prev_seg_map:
                restricted_segs.append(SegmentTranslationResponse(seg_idx, prev_seg_map[seg_idx]))
        new_segments = tuple(restricted_segs)
        new_translation_texts = tuple(seg.translated_text for seg in new_segments if seg.translated_text)
    else:
        new_segments = ()
        if _field_path_allowed('translated_text', normalized_allowed):
            new_translated_text = proposal.translated_text
        else:
            new_translated_text = getattr(previous, 'translated_text', None)
        new_translation_texts = (new_translated_text,) if isinstance(new_translated_text, str) and new_translated_text else ()

    if proposal.glossary_hints is None:
        new_hints = prev_hints
    elif 'glossary_hints' in normalized_allowed:
        new_hints = proposal.glossary_hints
    else:
        prop_hints = proposal.glossary_hints
        allowed_single_removal = False
        if len(prop_hints) == len(prev_hints) - 1:
            for removed_idx in range(len(prev_hints)):
                if (
                    _field_path_allowed(f'glossary_hints.{removed_idx}', normalized_allowed)
                    and tuple(h for i, h in enumerate(prev_hints) if i != removed_idx) == prop_hints
                ):
                    allowed_single_removal = True
                    break
        if allowed_single_removal:
            new_hints = prop_hints
        else:
            restricted_hints: list[GlossaryHintResponse] = []
            common = min(len(prev_hints), len(prop_hints))
            for idx in range(common):
                prev_h = prev_hints[idx]
                prop_h = prop_hints[idx]
                restricted_hints.append(
                    GlossaryHintResponse(
                        original=(
                            prop_h.original
                            if _field_path_allowed(f'glossary_hints.{idx}.original', normalized_allowed)
                            else prev_h.original
                        ),
                        translation=(
                            prop_h.translation
                            if _field_path_allowed(f'glossary_hints.{idx}.translation', normalized_allowed)
                            else prev_h.translation
                        ),
                        note=(
                            prop_h.note
                            if _field_path_allowed(f'glossary_hints.{idx}.note', normalized_allowed)
                            else prev_h.note
                        ),
                    )
                )
            for idx in range(common, len(prop_hints)):
                if _field_path_allowed(f'glossary_hints.{idx}', normalized_allowed):
                    restricted_hints.append(prop_hints[idx])
            for idx in range(common, len(prev_hints)):
                if not _field_path_allowed(f'glossary_hints.{idx}', normalized_allowed):
                    restricted_hints.append(prev_hints[idx])
            new_hints = tuple(restricted_hints)

    translation_edit_allowed = any(
        p == 'translated_text'
        or p.startswith('translated_text.')
        or p == 'segments'
        or p.startswith('segments.')
        for p in normalized_allowed
    )

    if proposal.language_notes is None:
        new_notes = prev_notes
    elif 'language_notes' in normalized_allowed:
        new_notes = proposal.language_notes
    else:
        prop_notes = proposal.language_notes
        allowed_single_note_removal = False
        if len(prop_notes) == len(prev_notes) - 1:
            for removed_idx in range(len(prev_notes)):
                if (
                    _field_path_allowed(f'language_notes.{removed_idx}', normalized_allowed)
                    and tuple(n for i, n in enumerate(prev_notes) if i != removed_idx) == prop_notes
                ):
                    allowed_single_note_removal = True
                    break
        if allowed_single_note_removal:
            new_notes = prop_notes
        else:
            restricted_notes: list[LanguageNoteResponse] = []
            common = min(len(prev_notes), len(prop_notes))
            for idx in range(common):
                prev_n = prev_notes[idx]
                prop_n = prop_notes[idx]
                allow_excerpt = _field_path_allowed(
                    f'language_notes.{idx}.translated_excerpt', normalized_allowed
                )
                if (
                    not allow_excerpt
                    and translation_edit_allowed
                    and prev_n.translated_excerpt != prop_n.translated_excerpt
                    and isinstance(prev_n.translated_excerpt, str)
                    and prev_n.translated_excerpt.strip()
                    and not _excerpt_in_texts(prev_n.translated_excerpt, new_translation_texts)
                    and _excerpt_in_texts(prop_n.translated_excerpt, new_translation_texts)
                ):
                    allow_excerpt = True
                restricted_notes.append(
                    LanguageNoteResponse(
                        source_block_id=prev_n.source_block_id,
                        original_excerpt=(
                            prop_n.original_excerpt
                            if _field_path_allowed(f'language_notes.{idx}.original_excerpt', normalized_allowed)
                            else prev_n.original_excerpt
                        ),
                        note=(
                            prop_n.note
                            if _field_path_allowed(f'language_notes.{idx}.note', normalized_allowed)
                            else prev_n.note
                        ),
                        translated_excerpt=(
                            prop_n.translated_excerpt if allow_excerpt else prev_n.translated_excerpt
                        ),
                    )
                )
            for idx in range(common, len(prop_notes)):
                if _field_path_allowed(f'language_notes.{idx}', normalized_allowed):
                    restricted_notes.append(prop_notes[idx])
            for idx in range(common, len(prev_notes)):
                if not _field_path_allowed(f'language_notes.{idx}', normalized_allowed):
                    restricted_notes.append(prev_notes[idx])
            new_notes = tuple(restricted_notes)

    return ProposedBlockResponse(
        proposal.block_id,
        new_translated_text,
        new_hints,
        new_notes,
        proposal.issues,
        segments=new_segments,
    )


def _restrict_payload_to_issue_fields(
    payload: ChapterCorrectionV2Response,
    results: Mapping[str, Any],
) -> ChapterCorrectionV2Response:
    restricted_blocks = tuple(
        _restrict_proposal_to_issue_fields(
            block,
            results[block.block_id],
            {issue.field_path for issue in block.issues},
        )
        if isinstance(block, ProposedBlockResponse) and block.block_id in results
        else block
        for block in payload.blocks
    )
    return payload if restricted_blocks == payload.blocks else ChapterCorrectionV2Response(restricted_blocks)


def _referenced_block_ids(
    candidates: Sequence[Any],
    alias_to_block_id: Mapping[str, str],
) -> set[str]:
    """Extract canonical block IDs referenced as bN inside candidate issue reasons/evidence."""
    referenced: set[str] = set()
    if not alias_to_block_id:
        return referenced

    def _scan(value: Any) -> None:
        if isinstance(value, str):
            for match in _BLOCK_ALIAS_REF_RE.finditer(value):
                bid = alias_to_block_id.get(match.group(1))
                if bid is not None:
                    referenced.add(bid)
        elif isinstance(value, Mapping):
            for v in value.values():
                _scan(v)
        elif isinstance(value, (list, tuple)):
            for item in value:
                _scan(item)

    for cand in candidates:
        payload = getattr(cand, 'payload', None)
        if not isinstance(payload, Mapping):
            continue
        proposal = payload.get('proposal')
        if isinstance(proposal, Mapping):
            _scan(proposal.get('issues'))
    return referenced


def _block_translation_text(result: Any) -> str | None:
    if result is None:
        return None
    translated = getattr(result, 'translated_text', None)
    if isinstance(translated, str) and translated.strip():
        return translated
    segments = getattr(result, 'segment_translations', ()) or ()
    parts = [s.strip() for s in segments if isinstance(s, str) and s.strip()]
    if parts:
        return ' '.join(parts)
    return None


def _batch_expectation(inputs: Any, block_ids: Sequence[str]) -> ResultExpectation:
    """Build a retry expectation covering every block in the correction batch in order."""
    originals = {b.id: b for b in inputs.blocks}
    target_language = inputs.document.target_language
    analysis = getattr(inputs, 'analysis', None)
    treatment_plan = getattr(analysis, 'treatment_plan', None) if analysis is not None else None
    if treatment_plan is not None and block_ids:
        plan_treatments = {item.block_id: item.treatment for item in treatment_plan.items}
        if all(
            bid in originals
            and bid in plan_treatments
            and plan_treatments[bid].is_textual
            for bid in block_ids
        ):
            unit = TranslationUnit.of_blocks(
                id=str(uuid4()),
                blocks=tuple(originals[bid] for bid in block_ids),
                plan=treatment_plan,
            )
            return expectation_for_unit(unit, target_language=target_language)
    expected_blocks = []
    for bid in block_ids:
        result = inputs.results.get(bid)
        treatment = getattr(result, 'treatment', None)
        if treatment is not None and not treatment.is_textual:
            treatment = None
        segment_treatments = tuple(getattr(result, 'segment_treatments', ()) or ())
        expected_blocks.append(
            ExpectedBlock(
                block_id=bid,
                treatment=treatment,
                segment_treatments=segment_treatments,
            )
        )
    return ResultExpectation(
        target_language=target_language,
        blocks=tuple(expected_blocks),
    )


def _with_batch_expectation(error: Exception, batch_expectation: ResultExpectation) -> Exception:
    """Attach the full-batch expectation to a shallow copy of payload/format/expectationless errors."""
    if isinstance(error, (LLMPayloadError, LLMResponseFormatError)) or (
        isinstance(error, ResultValidationError) and getattr(error, 'expectation', None) is None
    ):
        copied = copy.copy(error)
        cast(Any, copied).expectation = batch_expectation
        return copied
    return error


class CorrectChapter:
    def __init__(
        self,
        *,
        unit_of_work,
        llm_client,
        snapshot,
        validator: TranslationResultValidator,
        retry_policy=None,
        sleep=None,
        max_concurrent_chunks: int = 1,
        max_request_bytes: int = DEFAULT_CORRECTION_MAX_REQUEST_BYTES,
    ):
        self.uow, self.client, self.snapshot, self.validator = unit_of_work, llm_client, snapshot, validator
        self.retry = retry_policy or RetryPolicy(max_attempts=snapshot.parameters['max_attempts'])
        self.sleep = sleep or asyncio.sleep
        self._max_concurrent_chunks = max(1, int(max_concurrent_chunks))
        self._max_request_bytes = max_request_bytes

    def _load(self, tx, command, *, expected_task_attempt=None):
        inputs = correction_inputs(tx, command.book_id, command.section_id)
        task = tx.tasks.get(command.task_id)
        binding = tx.work.get_binding('task', command.task_id)
        if (inputs is None or task is None or binding is None or not inputs.translated
                or task.status is not TaskStatus.RUNNING or task.book_id != command.book_id
                or task.task_type is not TaskType.CHAPTER_CORRECTION or task.scope_id != command.section_id
                or binding['book_id'] != command.book_id or binding['conditions_id'] != inputs.conditions.id
                or inputs.snapshot != self.snapshot
                or (expected_task_attempt is not None and task.attempts != expected_task_attempt)):
            raise RecoveryError('interrupted')
        payload = binding['payload_json']
        if (payload.get('run_id') != inputs.run.id or payload.get('section_id') != command.section_id
                or not payload.get('input_generation')
                or task.identity != correction_task_identity(book_id=command.book_id, run_id=inputs.run.id,
                    section_id=command.section_id, input_generation=payload['input_generation'],
                    policy_version=self.snapshot.policy_version)
                or not task_matches_inputs(tx, task, payload, inputs)):
            raise RecoveryError('interrupted')
        return inputs, task, payload

    def _request(self, inputs, task, block_ids):
        aliases = getattr(inputs, 'block_aliases', {})
        is_v2 = isinstance(self.snapshot, CorrectionSnapshotV2)
        block_aliases = tuple((aliases[b], b) for b in block_ids if b in aliases)
        max_request_bytes = (
            self._max_request_bytes
            if (
                self._max_request_bytes is not None
                and self._max_request_bytes > 0
                and len(block_ids) > 1
            )
            else None
        )
        request = LLMRequest.for_chapter_correction(
            instructions=self.snapshot.prompt,
            input_text=_build_propose_input_text(inputs, block_ids, is_v2=is_v2),
            ordered_block_ids=block_ids,
            contract_version=2 if is_v2 else 1,
            block_aliases=block_aliases,
        ).with_logging(
            book_id=task.book_id,
            stage=LLMCallStage.CHAPTER_CORRECTION,
            task_id=task.id,
            scope_id=task.scope_id,
            ordered_block_ids=block_ids,
            run_id=inputs.run.id,
        )
        return replace(
            request,
            max_completion_tokens=self.snapshot.parameters['max_output_tokens'],
            max_request_bytes=max_request_bytes,
        )

    async def __call__(self, command):
        checked = 0
        logged_selectivity = False
        while True:
            with self.uow.transaction() as tx:
                inputs, _task, _ = self._load(tx, command)
                missing = unchecked_blocks(tx, inputs)
            if not logged_selectivity:
                _log_flagged_correction_selectivity(command, inputs)
                logged_selectivity = True
            if not missing:
                return CorrectChapterResult(command.section_id, inputs.run.id, checked)
            max_chars = getattr(self.snapshot, 'parameters', {}).get('max_unit_source_chars')
            is_v2 = isinstance(self.snapshot, CorrectionSnapshotV2)
            propose_prompt = _snapshot_prompt_text(self.snapshot, 'prompt')
            for chunk in _chunk_correction_blocks(
                missing,
                inputs,
                max_chars,
                max_request_bytes=self._max_request_bytes,
                measure_bytes=lambda c, _inputs=inputs, _is_v2=is_v2, _prompt=propose_prompt: _measure_propose_request_bytes(
                    _inputs,
                    c,
                    instructions=_prompt,
                    is_v2=_is_v2,
                ),
            ):
                checked += await self._group(command, chunk)

    async def _group(self, command, block_ids):
        response = None
        repair_turns = ()
        repair_instructions = ()
        for ordinal in range(1, self.retry.max_attempts + 1):
            with self.uow.transaction() as tx:
                inputs, task, payload = self._load(tx, command)
                request = self._request(inputs, task, block_ids)
                context = CallContext(conditions_id=inputs.conditions.id,
                    stage=LLMCallStage.CHAPTER_CORRECTION.value, scope_id=command.section_id,
                    ordered_block_ids=block_ids, attempt_id=str(uuid4()), generation=task.attempts,
                    assigned_model=self.snapshot.model,
                    prompt_hash=sha256(self.snapshot.prompt.encode()).hexdigest(),
                    run_id=inputs.run.id, task_id=task.id, policy_version=self.snapshot.policy_version)
                request = replace(request, call_context=context, attempt=ordinal,
                    max_completion_tokens=self.snapshot.parameters['max_output_tokens'],
                    repair_turns=repair_turns, repair_instructions=repair_instructions)
                expected = inputs.manifest
                tx.work.bind('correction_request', context.attempt_id, book_id=command.book_id,
                    conditions_id=inputs.conditions.id, payload=dict(schema_version=1,
                        run_id=inputs.run.id, section_id=command.section_id,
                        manifest_sha256=correction_manifest_sha256(expected),
                        task_id=task.id, task_attempt=task.attempts,
                        input_generation=payload['input_generation'], block_ids=list(block_ids)))
            batch_expectation = _batch_expectation(inputs, block_ids)
            try:
                response = await self.client.generate(request)
                if (response.truncated or not isinstance(response.payload, ChapterCorrectionResponse)
                        or response.call_context != context):
                    raise LLMResponseFormatError(
                        'неполный ответ исправления или неверная попытка',
                        truncated=response.truncated,
                        raw_content=response.raw_content,
                        usage=response.usage,
                        cost=response.cost,
                        provider=response.provider,
                        model=response.model,
                        call_context=response.call_context,
                    )
                response.payload.validate_for({b: inputs.results[b].treatment for b in block_ids})
                with self.uow.transaction() as tx:
                    current, owned_task, current_payload = self._load(tx, command,
                        expected_task_attempt=task.attempts)
                    attempt = tx.work.get_attempt(context.attempt_id)
                    persisted = tx.work.get_binding('correction_request', context.attempt_id)
                    if (current.manifest != expected or current.run.id != inputs.run.id
                            or current.conditions.id != inputs.conditions.id
                            or not correction_receipt_matches_manifest(persisted, expected)
                            or current_payload['input_generation'] != payload['input_generation']
                            or attempt is None or attempt.state != 'validated'
                            or attempt.task_id != owned_task.id or attempt.run_id != current.run.id
                            or attempt.conditions_id != current.conditions.id
                            or any(attempt.context.get(key) != value
                                for key, value in context.to_dict().items()
                                if key != 'ordered_block_ids')
                            or attempt.context.get('task_attempt') != owned_task.attempts
                            or attempt.context.get('operation_id') != owned_task.operation_id
                            or tuple(attempt.context.get('ordered_block_ids', ())) != block_ids):
                        raise RecoveryError('interrupted')
                    candidates = self._candidates(
                        tx,
                        current,
                        response.payload,
                        batch_expectation=_batch_expectation(current, block_ids),
                    )
                    changed = tuple(r for r in candidates if r != current.results[r.block_id])
                    updated_bindings = {}
                    # Validate the whole group before writing any projection or archive.
                    for result in changed:
                        predecessor = current.bindings[result.block_id]
                        if predecessor is None:
                            raise WorkStateError('исправление не имеет доказанного предшественника')
                        artifact, = tx.work.archive_artifacts([dict(book_id=command.book_id,
                            conditions_id=current.conditions.id, attempt_id=attempt.id, run_id=current.run.id,
                            kind='block_result', scope_id=result.block_id,
                            body=dict(schema_version=1, result=asdict(result),
                                source_revision=predecessor['artifact_revision_id'],
                                source_attempt=predecessor['attempt_id']))])
                        tx.work.replace_result_binding(f'{current.run.id}:{result.block_id}',
                            book_id=command.book_id, conditions_id=current.conditions.id,
                            attempt_id=attempt.id, artifact_revision_id=artifact,
                            expected_attempt_id=predecessor['attempt_id'],
                            provenance=None,
                            expected_artifact_revision_id=predecessor['artifact_revision_id'])
                        updated_bindings[result.block_id] = {
                            **predecessor,
                            'book_id': command.book_id,
                            'conditions_id': current.conditions.id,
                            'attempt_id': attempt.id,
                            'artifact_revision_id': artifact,
                            'payload_json': {'schema_version': 1},
                        }
                    if changed:
                        tx.results.replace_results(current.run.id, changed)
                        tx.work.stale_reviews(command.book_id)
                    tx.work.transition_attempt(attempt.id, 'accepted', expected_state='validated')
                    accepted = (
                        current.with_updated_state(
                            updated_results=changed,
                            updated_bindings=updated_bindings,
                        )
                        if hasattr(current, 'with_updated_state')
                        else correction_inputs(tx, command.book_id, command.section_id)
                    )
                    checksums = accepted.checksums
                    tx.work.replace_correction_checks(current.run.id, command.section_id,
                        tuple(CorrectionCheck(current.run.id, b, command.section_id, checksums[b], attempt.id)
                              for b in block_ids))
                    finalize_response(self.uow, response, 'accepted', transaction=tx)
                return len(block_ids)
            except (LLMContextCapacityError, LLMRequestTooLargeError) as error:
                if len(block_ids) == 1:
                    if isinstance(error, LLMRequestTooLargeError):
                        raise
                    raise LLMContextCapacityError('целый блок с обязательным контекстом исправления не помещается') from None
                middle = len(block_ids) // 2
                return (await self._group(command, block_ids[:middle])
                        + await self._group(command, block_ids[middle:]))
            except RecoveryError:
                if response is not None:
                    with self.uow.transaction() as tx:
                        attempt = tx.work.get_attempt(context.attempt_id)
                        if attempt is not None and attempt.state == 'validated':
                            tx.work.transition_attempt(attempt.id, 'rejected', expected_state='validated')
                    finalize_response(self.uow, response, 'stale')
                raise
            except Exception as error:
                if response is not None:
                    record_rejection(self.uow, response, error)
                    with self.uow.transaction() as tx:
                        attempt = tx.work.get_attempt(context.attempt_id)
                        if attempt is not None and attempt.state == 'validated':
                            tx.work.transition_attempt(attempt.id, 'rejected', expected_state='validated')
                if isinstance(error, LLMResponseFormatError) and error.truncated and len(block_ids) > 1:
                    middle = len(block_ids) // 2
                    return (await self._group(command, block_ids[:middle])
                            + await self._group(command, block_ids[middle:]))
                retry_error = _with_batch_expectation(error, batch_expectation)
                aliased_error = _alias_error_for_retry(
                    retry_error,
                    getattr(inputs, 'block_aliases', None),
                    _inputs_difficulty_aliases(inputs),
                    _inputs_fact_aliases(inputs),
                )
                decision = self.retry.decide(
                    aliased_error,
                    attempts=ordinal,
                    raw_content=response.raw_content if response is not None else None,
                )
                if not decision.should_retry:
                    raise
                if decision.backoff_seconds:
                    await self.sleep(decision.backoff_seconds)
                next_req = decision.next_request(request)
                repair_turns = next_req.repair_turns
                repair_instructions = next_req.repair_instructions
                response = None
        raise ResultValidationError('исчерпаны попытки исправления главы')

    def _candidates(
        self,
        tx,
        inputs,
        response,
        *,
        allocate_from_db: bool = True,
        batch_expectation: ResultExpectation | None = None,
    ):
        from linguary.application.use_cases.export_book import _validate_content_plans
        ids = response.block_ids
        effective_expectation = (
            batch_expectation
            if batch_expectation is not None
            else _batch_expectation(inputs, ids)
        )
        all_results = tuple(inputs.results.values())
        used_note_ids = {note.id for result in all_results for note in result.language_notes}
        if isinstance(inputs.snapshot, CorrectionSnapshotV2):
            used_note_ids.update(n['id'] for c in tx.work.list_correction_candidates(inputs.run.id,
                section_id=inputs.section.id,
                states={'awaiting_review', 'awaiting_human', 'auto_applied', 'accepted', 'kept'})
                for n in c.payload['result']['language_notes'])
        notes = note_id_factory(chapter_number=_correction_chapter_number(tx, inputs), used=used_note_ids)
        originals = {b.id: b for b in inputs.blocks}
        is_body_section = (
            not getattr(
                inputs.document,
                'is_non_story_section',
                getattr(inputs.document, 'is_front_matter', lambda s: False),
            )(inputs.section)
            and not getattr(inputs.section, 'is_notes_only', False)
        )
        plan = (
            getattr(inputs.analysis, 'content_plan', None)
            if (is_body_section and getattr(inputs, 'analysis', None) is not None)
            else None
        )
        english_help = bool(inputs.conditions.payload.get('english_help', False))
        validators_version = inputs.conditions.payload['versions']['validators']
        a2_v4 = (
            validators_version == 4
            and inputs.conditions.payload.get('reader_level') == 'a2'
        )
        run_glossary = getattr(getattr(inputs, 'run', None), 'glossary_snapshot', None)
        mandatory_glossary = (
            () if run_glossary is None else run_glossary.mandatory_entries
        )
        covering_glossary = (
            () if run_glossary is None else run_glossary.entries
        )
        source_texts = {b.id: b.text for b in inputs.section.ordered_blocks}
        section_quote_fragments = None
        validation_policy = (
            'v2'
            if getattr(inputs.snapshot, 'policy_version', None) == CORRECTION_POLICY_VERSION_V3
            else 'v1'
        )
        candidates = []
        corrected_candidates = []
        for block in response.blocks:
            previous = inputs.results[block.block_id]
            if isinstance(block, ProposedBlockResponse):
                block = block.materialize_for(previous)
            if not isinstance(block, CorrectedBlockResponse):
                candidates.append(previous)
                continue
            if section_quote_fragments is None:
                section_quote_fragments = source_quote_fragments(b.text for b in inputs.section.ordered_blocks)
            unit = TranslationUnit.of_blocks(id=str(uuid4()), blocks=(originals[block.block_id],),
                                            plan=inputs.analysis.treatment_plan)
            source = originals[block.block_id]
            returned_segments = tuple(block.segments)
            if len(source.segments) >= 2 and block.translated_text is None:
                response_segments = merge_corrected_segments(previous, returned_segments)
                response_text = None
            else:
                response_segments = returned_segments
                response_text = block.translated_text
            payload = TranslationResultResponse(
                blocks=(BlockResultResponse(block.block_id, previous.treatment,
                    response_text, block.glossary_hints, response_segments),),
                language_notes=block.language_notes)
            validate_kwargs: dict[str, Any] = {
                "unit": unit,
                "target_language": inputs.document.target_language,
                "note_id_factory": notes,
                "expectation": effective_expectation,
                "mandatory_glossary": mandatory_glossary,
                "covering_glossary": covering_glossary,
                "validation_policy": validation_policy,
                "protected_quotes": section_quote_fragments,
                "excluded_service_texts": {block.block_id: unchanged_reader_texts(previous)},
            }
            if _accepts_keyword(self.validator.validate, "english_help"):
                validate_kwargs["english_help"] = english_help
            validated, = self.validator.validate(payload, **validate_kwargs)
            # Preserve identifiers of notes surviving a correction at the same source anchor.
            used = set()
            restored_notes = []
            for raw, note in zip(block.language_notes, validated.language_notes, strict=True):
                raw_original_excerpt = strip_inline_italics(raw.original_excerpt)
                raw_translated_excerpt = (
                    strip_inline_italics(raw.translated_excerpt)
                    if raw.translated_excerpt is not None
                    else None
                )
                old = next(
                    (
                        n
                        for n in previous.language_notes
                        if strip_inline_italics(n.original_excerpt) == raw_original_excerpt
                        and n.id not in used
                    ),
                    None,
                ) or next(
                    (
                        n
                        for n in previous.language_notes
                        if _same_quote(strip_inline_italics(n.original_excerpt), raw_original_excerpt)
                        and n.id not in used
                    ),
                    None,
                )
                if old is not None:
                    used.add(old.id)
                restored_notes.append(
                    replace(
                        note,
                        id=note.id if old is None else old.id,
                        original_excerpt=raw_original_excerpt,
                        translated_excerpt=raw_translated_excerpt,
                    )
                )
            slots = validated.segment_translations
            candidate = replace(previous, translated_text=validated.translated_text,
                segment_translations=slots,
                segment_treatments=(
                    validated.segment_treatments
                    if slots or validated.segment_treatments
                    else previous.segment_treatments
                ),
                glossary_hints=tuple(
                    replace(h, original=strip_inline_italics(raw.original))
                    for h, raw in zip(validated.glossary_hints, block.glossary_hints, strict=True)
                ),
                language_notes=tuple(restored_notes),
                warnings=validated.warnings)
            if slots:
                candidate = replace(candidate, translated_text=candidate.rebuild_translation())
            candidate, = ReaderTextPolicy().prepare_results((candidate,), section_quote_fragments)
            if plan is not None and not english_help and candidate.treatment.is_textual:
                byr = () if inputs.section.is_notes_only else inputs.analysis.before_you_read
                raw_evidence = resolve_response_evidence(
                    plan,
                    SimpleNamespace(content_evidence=(), language_notes=()),
                    (candidate,),
                    byr,
                    owner_block_ids=(candidate.block_id,),
                    source_texts=source_texts,
                )
                if a2_v4:
                    checked, unresolved = resolve_content_coverage(
                        plan,
                        (candidate,),
                        byr,
                        raw_evidence,
                        owner_block_ids=(candidate.block_id,),
                        source_texts=source_texts,
                        validators_version=validators_version,
                    )
                    candidate = replace(
                        candidate,
                        content_evidence=ContentEvidence(
                            plan.sha256,
                            tuple(e for e in checked if e.block_id == candidate.block_id),
                            version=plan.version,
                            structural_coverage='partial' if unresolved[candidate.block_id] else 'complete',
                        ),
                        fragment_assistances=unresolved[candidate.block_id],
                    )
                else:
                    checked = validate_content_coverage(
                        plan,
                        (candidate,),
                        byr,
                        raw_evidence,
                        owner_block_ids=(candidate.block_id,),
                        source_texts=source_texts,
                        validators_version=validators_version,
                    )
                    candidate = replace(
                        candidate,
                        content_evidence=ContentEvidence(
                            plan.sha256,
                            tuple(e for e in checked if e.block_id == candidate.block_id),
                            version=plan.version,
                            structural_coverage='complete',
                        ),
                    )
            candidates.append(candidate)
            corrected_candidates.append(candidate)
        has_v3_content_plan = (
            getattr(inputs, 'analysis', None) is not None
            and getattr(inputs.analysis, 'content_plan', None) is not None
            and inputs.analysis.content_plan.version == 3
            and not getattr(
                inputs.document,
                'is_non_story_section',
                getattr(inputs.document, 'is_front_matter', lambda s: False),
            )(inputs.section)
            and not getattr(inputs.section, 'is_notes_only', False)
        )
        corrected_ids = {candidate.block_id for candidate in corrected_candidates}
        if not has_v3_content_plan:
            unchanged_candidates = tuple(
                candidate for candidate in candidates if candidate.block_id not in corrected_ids
            )
            if unchanged_candidates:
                validate_note_sources(unchanged_candidates, source_texts)
            if corrected_candidates:
                validate_note_sources(
                    corrected_candidates,
                    source_texts,
                    check_glossary_hints=True,
                )
        elif any(candidate.glossary_hints for candidate in corrected_candidates):
            validate_note_sources(
                tuple(candidate for candidate in corrected_candidates if candidate.glossary_hints),
                source_texts,
                check_glossary_hints=True,
            )
        merged = tuple(next((candidate for candidate in candidates if candidate.block_id == r.block_id), r)
                       for r in all_results)
        note_ids = [n.id for r in merged for n in r.language_notes]
        if len(set(note_ids)) != len(note_ids):
            raise ResultValidationError('идентификаторы языковых заметок повторяются')
        _validate_content_plans(inputs.document, (inputs.analysis,), merged,
                               english_help=inputs.conditions.payload.get('english_help', False),
                               validators_version=inputs.conditions.payload['versions']['validators'],
                               reader_level=inputs.conditions.payload.get('reader_level'))
        treatments = (
            {item.block_id: item.treatment for item in inputs.analysis.treatment_plan.items}
            if getattr(inputs, 'analysis', None) is not None
            and getattr(inputs.analysis, 'treatment_plan', None) is not None
            else {}
        )
        for candidate in candidates:
            block_treatment = treatments.get(candidate.block_id, candidate.treatment)
            source = originals.get(candidate.block_id)
            multi_segment = (
                source is not None
                and len(source.segments) >= 2
                and (
                    len(candidate.segment_treatments) == len(source.segments)
                    or not candidate.segment_treatments
                )
            )
            for assistance in (candidate.fragment_assistances
                               if inputs.conditions.payload.get('english_help', False) else ()):
                quotes = tuple(anchor.quote for anchor in assistance.anchors)
                if multi_segment:
                    translation_duplicate = any(
                        anchor.block_id == candidate.block_id
                        and translation_covers_anchor(candidate, anchor, source)
                        for anchor in assistance.anchors
                    )
                else:
                    translation_duplicate = (
                        bool(candidate.translated_text) and block_treatment != BlockTreatment.TRANSLATE
                    )
                if (
                    translation_duplicate
                    or any(_same_quote(h.original, q) for h in candidate.glossary_hints for q in quotes)
                    or any(_same_quote(n.original_excerpt, q) for n in candidate.language_notes for q in quotes)
                ):
                    raise ResultValidationError('исправление дублирует защищённую помощь к фрагменту')
        chosen = tuple(next(r for r in candidates if r.block_id == block_id) for block_id in ids)
        if not allocate_from_db:
            return chosen
        return _issue_correction_note_ids(tx, inputs, chosen)


def _correction_chapter_number(tx, inputs) -> int:
    numbering = getattr(inputs, 'note_numbering', None) or run_note_numbering(tx, inputs.run.id)
    return note_chapter_number(
        inputs.document,
        inputs.section,
        note_numbering=numbering,
    )


def _issue_correction_note_ids(tx, inputs, candidates):
    """Replace temporary note ids after every check has passed."""
    allocator = getattr(getattr(tx, "results", None), "allocate_note_ids", None)
    if not callable(allocator):
        return candidates
    preserved = {
        note.id
        for result in inputs.results.values()
        for note in result.language_notes
    }
    fresh_ids = [
        note.id
        for candidate in candidates
        for note in candidate.language_notes
        if note.id not in preserved
    ]
    if not fresh_ids:
        return candidates
    issued = allocator(
        inputs.run.id,
        _correction_chapter_number(tx, inputs),
        len(fresh_ids),
    )
    mapping = dict(zip(fresh_ids, issued, strict=True))
    return tuple(
        replace(
            candidate,
            language_notes=tuple(
                note if note.id not in mapping else replace(note, id=mapping[note.id])
                for note in candidate.language_notes
            ),
        )
        for candidate in candidates
    )


def prepare_correction_candidates(tx, inputs, candidates, validator):
    """Revalidate allowed fields while keeping the immutable proposal's note IDs."""
    response = ChapterCorrectionV2Response(tuple(proposed_block_from_payload(thaw(c.payload['proposal']))
                                               for c in candidates))
    validated = CorrectChapter(unit_of_work=None, llm_client=None, snapshot=inputs.snapshot,
                               validator=validator)._candidates(tx, inputs, response, allocate_from_db=False)
    results = []
    for candidate, result in zip(candidates, validated, strict=True):
        saved_notes = candidate.payload['result']['language_notes']
        if len(saved_notes) != len(result.language_notes):
            raise ResultValidationError('состав заметок кандидата изменился')
        result = replace(result, language_notes=tuple(replace(note, id=saved['id'])
            for note, saved in zip(result.language_notes, saved_notes, strict=True)))
        if canonical_sha(asdict(result)) != canonical_sha(thaw(candidate.payload['result'])):
            raise ResultValidationError('результат не совпадает с неизменяемым предложением')
        results.append(result)
    ids = {r.block_id for r in results}
    all_results = [r for r in tuple(inputs.results.values()) if r.block_id not in ids] + results
    notes = [n.id for r in all_results for n in r.language_notes]
    if len(notes) != len(set(notes)):
        raise ResultValidationError('идентификаторы заметок кандидата заняты')
    return tuple(results)


def apply_correction_candidate(tx, inputs, candidate, result, *, resolution):
    predecessor = inputs.bindings[candidate.block_id]
    if predecessor is None or predecessor != thaw(candidate.payload['source_binding']):
        raise WorkStateError('исходная версия кандидата изменилась')
    artifact, = tx.work.archive_artifacts([dict(book_id=candidate.book_id,
        conditions_id=candidate.conditions_id, attempt_id=candidate.proposal_attempt_id,
        run_id=candidate.run_id, kind='block_result', scope_id=candidate.block_id,
        body=dict(schema_version=1, result=asdict(result),
            source_revision=predecessor['artifact_revision_id'], source_attempt=predecessor['attempt_id'],
            correction_candidate_id=candidate.candidate_id, proposal_sha256=candidate.proposal_sha256,
            resolution=resolution))])
    tx.work.replace_result_binding(f'{candidate.run_id}:{candidate.block_id}',
        book_id=candidate.book_id, conditions_id=candidate.conditions_id,
        attempt_id=candidate.proposal_attempt_id, artifact_revision_id=artifact,
        expected_attempt_id=predecessor['attempt_id'],
        expected_artifact_revision_id=predecessor['artifact_revision_id'], provenance=None)
    return {
        **(predecessor or {}),
        'book_id': candidate.book_id,
        'conditions_id': candidate.conditions_id,
        'attempt_id': candidate.proposal_attempt_id,
        'artifact_revision_id': artifact,
        'payload_json': {'schema_version': 1},
    }


def _review_ordered_block_ids(inputs: Any) -> list[str]:
    section = getattr(inputs, 'section', None)
    ordered_blocks = (
        section.ordered_blocks
        if section is not None and hasattr(section, 'ordered_blocks')
        else getattr(inputs, 'blocks', ())
    )
    return [b.id for b in ordered_blocks if hasattr(b, 'id')]


def _review_chunk_watched_blocks(
    chunk: Sequence[str],
    *,
    inputs: Any,
    candidates_by_block: Mapping[str, Any],
    group_unchanged: Mapping[str, Sequence[str]],
    ordered_ids: Sequence[str] | None = None,
    block_order: Mapping[str, int] | None = None,
    alias_to_block_id: Mapping[str, str] | None = None,
) -> frozenset[str]:
    if ordered_ids is None:
        ordered_ids = _review_ordered_block_ids(inputs)
    if block_order is None:
        block_order = {bid: idx for idx, bid in enumerate(ordered_ids)}
    if alias_to_block_id is None:
        aliases = getattr(inputs, 'block_aliases', {}) or {}
        alias_to_block_id = getattr(inputs, 'alias_to_block_id', None) or {
            alias: bid for bid, alias in aliases.items()
        }
    watched: set[str] = set(chunk)
    for bid in chunk:
        idx = block_order.get(bid)
        if idx is not None:
            for n_idx in range(max(0, idx - 2), min(len(ordered_ids), idx + 3)):
                watched.add(ordered_ids[n_idx])
    chunk_candidates = [
        candidates_by_block[bid]
        for bid in chunk
        if bid in candidates_by_block
    ]
    watched.update(_referenced_block_ids(chunk_candidates, alias_to_block_id))
    for cand in chunk_candidates:
        gid = getattr(cand, 'group_id', None)
        if gid:
            watched.update(group_unchanged.get(gid, ()))
    return frozenset(watched)


def _partition_disjoint_review_waves(
    chunks: Sequence[tuple[str, ...]],
    *,
    inputs: Any,
    candidates_by_block: Mapping[str, Any],
    group_unchanged: Mapping[str, Sequence[str]],
) -> tuple[tuple[tuple[str, ...], ...], ...]:
    """Partition review chunks into waves where no chunk modifies another chunk's watched blocks."""
    if not chunks:
        return ()
    ordered_ids = _review_ordered_block_ids(inputs)
    block_order = {bid: idx for idx, bid in enumerate(ordered_ids)}
    aliases = getattr(inputs, 'block_aliases', {}) or {}
    alias_to_block_id = getattr(inputs, 'alias_to_block_id', None) or {
        alias: bid for bid, alias in aliases.items()
    }
    chunk_meta = [
        (
            tuple(chunk),
            frozenset(chunk),
            _review_chunk_watched_blocks(
                chunk,
                inputs=inputs,
                candidates_by_block=candidates_by_block,
                group_unchanged=group_unchanged,
                ordered_ids=ordered_ids,
                block_order=block_order,
                alias_to_block_id=alias_to_block_id,
            ),
        )
        for chunk in chunks
    ]
    waves: list[list[tuple[str, ...]]] = []
    wave_cands: list[set[str]] = []
    wave_watched: list[set[str]] = []
    for chunk, cands, watched in chunk_meta:
        placed = False
        for idx in range(len(waves)):
            if cands.isdisjoint(wave_watched[idx]) and watched.isdisjoint(wave_cands[idx]):
                waves[idx].append(chunk)
                wave_cands[idx].update(cands)
                wave_watched[idx].update(watched)
                placed = True
                break
        if not placed:
            waves.append([chunk])
            wave_cands.append(set(cands))
            wave_watched.append(set(watched))
    return tuple(tuple(wave) for wave in waves)


def _manifest_matches_watched(
    current: Any,
    expected: Mapping[str, Any],
    watched_block_ids: frozenset[str],
) -> bool:
    current_manifest = current.manifest
    current_checksums = current_manifest.get('checksums', {})
    expected_checksums = expected.get('checksums', {})
    if set(current_checksums) != set(expected_checksums):
        return False
    current_bindings = current_manifest.get('bindings', {})
    expected_bindings = expected.get('bindings', {})
    has_generations = 'input_generations' in expected or 'input_generations' in current_manifest
    current_generations = current_manifest.get('input_generations', {})
    expected_generations = expected.get('input_generations', {})
    for bid in watched_block_ids:
        if bid not in expected_checksums and bid not in current_checksums:
            continue
        if current_checksums.get(bid) != expected_checksums.get(bid):
            return False
        if current_bindings.get(bid) != expected_bindings.get(bid):
            return False
        if has_generations and current_generations.get(bid) != expected_generations.get(bid):
            return False
    return True


class CorrectChapterV2(CorrectChapter):
    """Persist proposals before reviewing them; uncertain text never replaces the current text."""

    async def __call__(self, command):
        checked = 0
        logged_selectivity = False
        while True:
            with self.uow.transaction() as tx:
                inputs, _, _ = self._load(tx, command)
                pending = current_correction_candidates(tx, inputs, states={'awaiting_review'})
                missing = model_correction_blocks(tx, inputs)
                group_unchanged: dict[str, tuple[str, ...]] = {}
                get_binding = getattr(getattr(tx, 'work', None), 'get_binding', None)
                if callable(get_binding):
                    for cand in pending:
                        gid = cand.group_id
                        if gid and gid not in group_unchanged:
                            binding = get_binding('correction_group', gid)
                            payload_json = binding['payload_json'] if isinstance(binding, Mapping) else {}
                            group_unchanged[gid] = tuple(payload_json.get('unchanged_block_ids', ()))
            if not logged_selectivity:
                _log_flagged_correction_selectivity(command, inputs)
                logged_selectivity = True
            max_chars = getattr(self.snapshot, 'parameters', {}).get('max_unit_source_chars')
            if pending:
                block_order = {
                    b.id: idx
                    for idx, b in enumerate(getattr(inputs, 'blocks', ()))
                    if hasattr(b, 'id')
                }
                ordered_pending = sorted(
                    pending,
                    key=lambda c: block_order.get(c.block_id, len(block_order)),
                )
                by_block: dict[str, str] = {}
                candidates_by_block: dict[str, Any] = {}
                for cand in ordered_pending:
                    if cand.block_id not in by_block:
                        by_block[cand.block_id] = cand.candidate_id
                        candidates_by_block[cand.block_id] = cand
                review_prompt = _snapshot_prompt_text(self.snapshot, 'review_prompt')
                chunks = _chunk_correction_blocks(
                    tuple(by_block),
                    inputs,
                    max_chars,
                    max_request_bytes=self._max_request_bytes,
                    candidates_by_block=candidates_by_block,
                    measure_bytes=lambda c, _inputs=inputs, _cands=candidates_by_block, _prompt=review_prompt: _measure_review_request_bytes(
                        _inputs,
                        c,
                        _cands,
                        instructions=_prompt,
                    ),
                )
                if len(chunks) > 1 and self._max_concurrent_chunks > 1:
                    ordered_ids = _review_ordered_block_ids(inputs)
                    rev_block_order = {bid: idx for idx, bid in enumerate(ordered_ids)}
                    aliases = getattr(inputs, 'block_aliases', {}) or {}
                    alias_to_block_id = getattr(inputs, 'alias_to_block_id', None) or {
                        alias: bid for bid, alias in aliases.items()
                    }
                    waves = _partition_disjoint_review_waves(
                        chunks,
                        inputs=inputs,
                        candidates_by_block=candidates_by_block,
                        group_unchanged=group_unchanged,
                    )
                    for wave in waves:
                        if len(wave) == 1:
                            chunk = wave[0]
                            checked += await self._review_group(
                                command, tuple(by_block[b] for b in chunk)
                            )
                            continue
                        sem = asyncio.Semaphore(self._max_concurrent_chunks)

                        async def _run_review(
                            chunk: tuple[str, ...],
                            watched: frozenset[str],
                            *,
                            semaphore: asyncio.Semaphore = sem,
                            block_to_cand: Mapping[str, str] = by_block,
                        ) -> tuple[int, Exception | None]:
                            try:
                                async with semaphore:
                                    return (
                                        await self._review_group(
                                            command,
                                            tuple(block_to_cand[b] for b in chunk),
                                            watched_block_ids=watched,
                                        ),
                                        None,
                                    )
                            except Exception as error:
                                return 0, error

                        tasks = [
                            asyncio.create_task(
                                _run_review(
                                    chunk,
                                    _review_chunk_watched_blocks(
                                        chunk,
                                        inputs=inputs,
                                        candidates_by_block=candidates_by_block,
                                        group_unchanged=group_unchanged,
                                        ordered_ids=ordered_ids,
                                        block_order=rev_block_order,
                                        alias_to_block_id=alias_to_block_id,
                                    ),
                                )
                            )
                            for chunk in wave
                        ]
                        try:
                            outcomes = await asyncio.gather(*tasks)
                        except BaseException:
                            for task in tasks:
                                if not task.done():
                                    task.cancel()
                            await asyncio.gather(*tasks, return_exceptions=True)
                            raise
                        failures = [err for _, err in outcomes if err is not None]
                        if failures:
                            if len(failures) > 1:
                                for idx, err in enumerate(failures, start=1):
                                    logger.warning(
                                        "Parallel correction review wave chunk failure %d/%d (book=%s, section=%s): %r",
                                        idx,
                                        len(failures),
                                        command.book_id,
                                        command.section_id,
                                        err,
                                    )
                            raise failures[0]
                        checked += sum(count for count, _ in outcomes)
                else:
                    for chunk in chunks:
                        checked += await self._review_group(
                            command, tuple(by_block[b] for b in chunk)
                        )
            elif missing:
                propose_prompt = _snapshot_prompt_text(self.snapshot, 'prompt')
                chunks = _chunk_correction_blocks(
                    missing,
                    inputs,
                    max_chars,
                    max_request_bytes=self._max_request_bytes,
                    measure_bytes=lambda c, _inputs=inputs, _prompt=propose_prompt: _measure_propose_request_bytes(
                        _inputs,
                        c,
                        instructions=_prompt,
                        is_v2=True,
                    ),
                )
                sem = (
                    asyncio.Semaphore(self._max_concurrent_chunks)
                    if self._max_concurrent_chunks > 1
                    else None
                )
                pass_semaphore = sem is not None and _accepts_keyword(self._propose_group, 'semaphore')
                if len(chunks) > 1 and sem is not None:
                    async def _run_propose(
                        chunk: tuple[str, ...],
                        *,
                        semaphore: asyncio.Semaphore = sem,
                        use_semaphore: bool = pass_semaphore,
                    ) -> tuple[int, Exception | None]:
                        try:
                            if use_semaphore:
                                return await self._propose_group(
                                    command, chunk, semaphore=semaphore
                                ), None
                            return await self._propose_group(command, chunk), None
                        except Exception as error:
                            return 0, error

                    tasks = [asyncio.create_task(_run_propose(chunk)) for chunk in chunks]
                    try:
                        outcomes = await asyncio.gather(*tasks)
                    except BaseException:
                        for task in tasks:
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        raise
                    failures = [err for _, err in outcomes if err is not None]
                    if failures:
                        if len(failures) > 1:
                            for idx, err in enumerate(failures, start=1):
                                logger.warning(
                                    "Parallel correction propose wave chunk failure %d/%d (book=%s, section=%s): %r",
                                    idx,
                                    len(failures),
                                    command.book_id,
                                    command.section_id,
                                    err,
                                )
                        raise failures[0]
                    checked += sum(count for count, _ in outcomes)
                else:
                    for chunk in chunks:
                        if pass_semaphore:
                            checked += await self._propose_group(command, chunk, semaphore=sem)
                        else:
                            checked += await self._propose_group(command, chunk)
            else:
                return CorrectChapterResult(command.section_id, inputs.run.id, checked)

    def _call(self, tx, inputs, task, payload, request, ordinal, *, kind, refs=()):
        assigned_model = (
            self.snapshot.effective_review_model
            if request.stage == LLMCallStage.CHAPTER_CORRECTION_REVIEW
            else self.snapshot.model
        )
        context = CallContext(conditions_id=inputs.conditions.id, stage=request.stage.value,
            scope_id=inputs.section.id, ordered_block_ids=request.ordered_block_ids,
            attempt_id=str(uuid4()), generation=task.attempts, assigned_model=assigned_model,
            prompt_hash=sha256(request.instructions.encode()).hexdigest(), run_id=inputs.run.id,
            task_id=task.id, policy_version=self.snapshot.policy_version)
        request = replace(request, call_context=context, attempt=ordinal,
                          max_completion_tokens=self.snapshot.parameters['max_output_tokens'])
        tx.work.bind(kind, context.attempt_id, book_id=task.book_id, conditions_id=inputs.conditions.id,
            payload=dict(schema_version=1, run_id=inputs.run.id, section_id=inputs.section.id,
                manifest_sha256=correction_manifest_sha256(inputs.manifest),
                task_id=task.id, task_attempt=task.attempts,
                input_generation=payload['input_generation'], candidate_refs=[list(r) for r in refs]))
        return request, context

    def _owned_response(
        self,
        tx,
        command,
        task,
        expected,
        context,
        *,
        kind,
        watched_block_ids: frozenset[str] | None = None,
        expected_context_sha256: str | None = None,
    ):
        current, owned, _ = self._load(tx, command, expected_task_attempt=task.attempts)
        attempt = tx.work.get_attempt(context.attempt_id)
        receipt = tx.work.get_binding(kind, context.attempt_id)
        if watched_block_ids is None:
            manifest_ok = current.manifest == expected
        else:
            manifest_ok = (
                (
                    expected_context_sha256 is None
                    or getattr(current, 'context_sha256', None) == expected_context_sha256
                )
                and _manifest_matches_watched(current, expected, watched_block_ids)
            )
        if (
            not manifest_ok
            or not correction_receipt_matches_manifest(receipt, expected)
            or attempt is None
            or attempt.state != 'validated'
            or attempt.task_id != owned.id
            or attempt.run_id != current.run.id
            or attempt.conditions_id != current.conditions.id
            or attempt.context.get('task_attempt') != owned.attempts
            or attempt.context.get('operation_id') != owned.operation_id
            or tuple(attempt.context.get('ordered_block_ids', ())) != context.ordered_block_ids
            or any(
                attempt.context.get(k) != v
                for k, v in context.to_dict().items()
                if k != 'ordered_block_ids'
            )
        ):
            raise RecoveryError('interrupted')
        return current, attempt

    def _archive_response(self, tx, inputs, context, response, kind, request):
        body = {
            'schema_version': 1,
            'response': asdict(response.payload),
            'context_sha256': inputs.context_sha256,
            'input_checksums': {
                bid: inputs.checksums[bid]
                for bid in request.ordered_block_ids
                if bid in inputs.checksums
            },
            'request_sha256': sha256(
                (request.instructions + '\n' + request.input_text).encode('utf-8')
            ).hexdigest(),
            'ordered_block_ids': list(request.ordered_block_ids),
            'candidate_refs': [list(ref) for ref in request.correction_candidate_refs],
        }
        artifact, = tx.work.archive_artifacts([dict(book_id=inputs.document.id,
            conditions_id=inputs.conditions.id, run_id=inputs.run.id, attempt_id=context.attempt_id,
            kind=kind, scope_id=inputs.section.id, body=body)])
        return artifact

    def _reject(self, response, context, error):
        if response is None:
            return
        if isinstance(error, RecoveryError):
            finalize_response(self.uow, response, 'stale')
        else:
            record_rejection(self.uow, response, error)
        with self.uow.transaction() as tx:
            attempt = tx.work.get_attempt(context.attempt_id)
            if attempt is not None and attempt.state == 'validated':
                tx.work.transition_attempt(attempt.id, 'rejected', expected_state='validated')

    async def _split_propose_group(
        self,
        command,
        block_ids: tuple[str, ...],
        *,
        semaphore: asyncio.Semaphore | None,
    ) -> int:
        middle = len(block_ids) // 2
        left_ids = block_ids[:middle]
        right_ids = block_ids[middle:]
        if self._max_concurrent_chunks > 1:
            left_task = asyncio.create_task(
                self._propose_group(command, left_ids, semaphore=semaphore)
            )
            right_task = asyncio.create_task(
                self._propose_group(command, right_ids, semaphore=semaphore)
            )
            try:
                left, right = await asyncio.gather(left_task, right_task)
            except BaseException:
                for t in (left_task, right_task):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(left_task, right_task, return_exceptions=True)
                raise
            return left + right
        return (
            await self._propose_group(command, left_ids, semaphore=semaphore)
            + await self._propose_group(command, right_ids, semaphore=semaphore)
        )

    async def _propose_group(
        self,
        command,
        block_ids,
        *,
        semaphore: asyncio.Semaphore | None = None,
    ):
        if semaphore is None and self._max_concurrent_chunks > 1:
            semaphore = asyncio.Semaphore(self._max_concurrent_chunks)
        repair_turns = ()
        repair_instructions = ()
        for ordinal in range(1, self.retry.max_attempts + 1):
            response = None
            with self.uow.transaction() as tx:
                inputs, task, payload = self._load(tx, command)
                base_request = self._request(inputs, task, block_ids)
                if repair_turns or repair_instructions:
                    base_request = replace(
                        base_request,
                        repair_turns=repair_turns,
                        repair_instructions=repair_instructions,
                    )
                request, context = self._call(tx, inputs, task, payload,
                    base_request, ordinal, kind='correction_request')
                expected = inputs.manifest
            batch_expectation = _batch_expectation(inputs, block_ids)
            try:
                if semaphore is not None:
                    async with semaphore:
                        response = await self.client.generate(request)
                else:
                    response = await self.client.generate(request)
                if (response.truncated or not isinstance(response.payload, ChapterCorrectionV2Response)
                        or response.call_context != context):
                    raise LLMResponseFormatError(
                        'неполное предложение исправления',
                        truncated=response.truncated,
                        raw_content=response.raw_content,
                        usage=response.usage,
                        cost=response.cost,
                        provider=response.provider,
                        model=response.model,
                        call_context=response.call_context,
                    )
                materialized_payload = response.payload.materialize_for(inputs.results)
                restricted_payload = _restrict_payload_to_issue_fields(materialized_payload, inputs.results)
                if restricted_payload != response.payload:
                    response = replace(response, payload=restricted_payload)
                response.payload.validate_for({b: inputs.results[b].treatment for b in block_ids})
                with self.uow.transaction() as tx:
                    current, attempt = self._owned_response(tx, command, task, expected, context,
                                                           kind='correction_request')
                    current_materialized = response.payload.materialize_for(current.results)
                    current_restricted = _restrict_payload_to_issue_fields(current_materialized, current.results)
                    if current_restricted != response.payload:
                        response = replace(response, payload=current_restricted)
                    prepared = self._candidates(
                        tx,
                        current,
                        response.payload,
                        batch_expectation=_batch_expectation(current, block_ids),
                    )
                    raw = {b.block_id: b for b in response.payload.blocks}
                    candidates, unchanged = [], []
                    for result in prepared:
                        if result == current.results[result.block_id]:
                            unchanged.append(result.block_id)
                            continue
                        proposal = raw[result.block_id]
                        evidence_valid = all(
                            i.valid_for(
                                next(b.text for b in current.blocks if b.id == result.block_id),
                                asdict(current.results[result.block_id]),
                            )
                            for i in proposal.issues
                        )
                        immutable = json.loads(_json(dict(schema_version=1, book_id=command.book_id,
                            run_id=current.run.id, conditions_id=current.conditions.id,
                            section_id=command.section_id, block_id=result.block_id,
                            input_sha256=current.checksums[result.block_id],
                            input_generation=current.input_generations[result.block_id],
                            group_id=attempt.id, proposal_attempt_id=attempt.id,
                            context_sha256=current.context_sha256,
                            source_binding=current.bindings[result.block_id],
                            original=dict(text=next(b.text for b in current.blocks if b.id == result.block_id)),
                            current_result=asdict(current.results[result.block_id]), result=asdict(result),
                            proposal=asdict(proposal), evidence_valid=evidence_valid)))
                        candidate_id = str(uuid4())
                        sha = canonical_sha(immutable)
                        if evidence_valid:
                            candidates.append(CorrectionCandidate(
                                candidate_id, command.book_id, current.run.id,
                                current.conditions.id, command.section_id, result.block_id,
                                current.checksums[result.block_id], current.input_generations[result.block_id],
                                sha, immutable, attempt.id, attempt.id,
                            ))
                        else:
                            candidates.append(CorrectionCandidate(
                                candidate_id, command.book_id, current.run.id,
                                current.conditions.id, command.section_id, result.block_id,
                                current.checksums[result.block_id], current.input_generations[result.block_id],
                                sha, immutable, attempt.id, attempt.id,
                                state='awaiting_human',
                                review={
                                    'candidate_id': candidate_id,
                                    'proposal_sha256': sha,
                                    'verdict': 'needs_human',
                                    'error_supported': False,
                                    'evidence_valid': False,
                                    'minimal': False,
                                    'no_semantic_loss': False,
                                    'reason': 'Цитата или доказательство в предложении не подтверждены текстом блока.',
                                },
                            ))
                    artifact = self._archive_response(tx, current, context, response, 'correction_proposal', request)
                    tx.work.add_correction_candidates(candidates)
                    tx.work.bind('correction_group', attempt.id, book_id=command.book_id,
                        conditions_id=current.conditions.id, attempt_id=attempt.id, artifact_revision_id=artifact,
                        payload=dict(schema_version=1, run_id=current.run.id, section_id=command.section_id,
                            manifest=slice_correction_manifest(expected, block_ids),
                            block_ids=list(block_ids), unchanged_block_ids=unchanged,
                            candidate_ids=[c.candidate_id for c in candidates]))
                    tx.work.transition_attempt(attempt.id, 'accepted', expected_state='validated')
                    has_awaiting_review = any(c.state == 'awaiting_review' for c in candidates)
                    if not has_awaiting_review:
                        tx.work.replace_correction_checks(current.run.id, command.section_id,
                            tuple(CorrectionCheck(current.run.id, b, command.section_id,
                                current.checksums[b], attempt.id, 'unchanged') for b in unchanged))
                    finalize_response(self.uow, response, 'accepted', transaction=tx)
                return len(block_ids) - sum(1 for c in candidates if c.state == 'awaiting_review')
            except (LLMContextCapacityError, LLMRequestTooLargeError) as error:
                if len(block_ids) == 1:
                    if isinstance(error, LLMRequestTooLargeError):
                        raise
                    raise LLMContextCapacityError('блок с контекстом предложения не помещается') from None
                return await self._split_propose_group(command, block_ids, semaphore=semaphore)
            except Exception as error:
                self._reject(response, context, error)
                if isinstance(error, RecoveryError):
                    raise
                if isinstance(error, LLMResponseFormatError) and error.truncated and len(block_ids) > 1:
                    return await self._split_propose_group(command, block_ids, semaphore=semaphore)
                retry_error = _with_batch_expectation(error, batch_expectation)
                aliased_error = _alias_error_for_retry(
                    retry_error,
                    getattr(inputs, 'block_aliases', None),
                    _inputs_difficulty_aliases(inputs),
                    _inputs_fact_aliases(inputs),
                )
                decision = self.retry.decide(
                    aliased_error,
                    attempts=ordinal,
                    raw_content=response.raw_content if response is not None else None,
                )
                if not decision.should_retry:
                    raise
                if decision.backoff_seconds:
                    await self.sleep(decision.backoff_seconds)
                next_req = decision.next_request(request)
                repair_turns = next_req.repair_turns
                repair_instructions = next_req.repair_instructions
                response = None
        raise ResultValidationError('исчерпаны попытки предложения исправления')

    def _review_request(self, inputs, task, candidates):
        max_request_bytes = (
            self._max_request_bytes
            if (
                self._max_request_bytes is not None
                and self._max_request_bytes > 0
                and len(candidates) > 1
            )
            else None
        )
        request = LLMRequest.for_chapter_correction_review(
            instructions=self.snapshot.review_prompt,
            input_text=_build_review_input_text(inputs, candidates),
            ordered_block_ids=tuple(c.block_id for c in candidates),
            candidate_refs=tuple((c.candidate_id, c.proposal_sha256) for c in candidates),
        ).with_logging(
            book_id=task.book_id,
            stage=LLMCallStage.CHAPTER_CORRECTION_REVIEW,
            task_id=task.id,
            scope_id=task.scope_id,
            run_id=inputs.run.id,
        )
        return replace(request, max_request_bytes=max_request_bytes)

    async def _review_group(
        self,
        command,
        candidate_ids,
        *,
        watched_block_ids: frozenset[str] | None = None,
    ):
        repair_turns = ()
        repair_instructions = ()
        for ordinal in range(1, self.retry.max_attempts + 1):
            response = None
            with self.uow.transaction() as tx:
                inputs, task, payload = self._load(tx, command)
                candidates = tuple(tx.work.get_correction_candidate(i) for i in candidate_ids)
                if any(c is None or c.state != 'awaiting_review' or not candidate_is_current(tx, inputs, c)
                       for c in candidates):
                    raise RecoveryError('interrupted')
                max_chars = getattr(self.snapshot, 'parameters', {}).get('max_unit_source_chars')
                by_block = {c.block_id: c.candidate_id for c in candidates}
                candidates_by_block = {c.block_id: c for c in candidates}
                review_prompt = _snapshot_prompt_text(self.snapshot, 'review_prompt')
                chunks = _chunk_correction_blocks(
                    tuple(by_block),
                    inputs,
                    max_chars,
                    max_request_bytes=self._max_request_bytes,
                    candidates_by_block=candidates_by_block,
                    measure_bytes=lambda c, _inputs=inputs, _cands=candidates_by_block, _prompt=review_prompt: _measure_review_request_bytes(
                        _inputs,
                        c,
                        _cands,
                        instructions=_prompt,
                    ),
                )
                if len(chunks) <= 1:
                    refs = tuple((c.candidate_id, c.proposal_sha256) for c in candidates)
                    base_request = self._review_request(inputs, task, candidates)
                    if repair_turns or repair_instructions:
                        base_request = replace(
                            base_request,
                            repair_turns=repair_turns,
                            repair_instructions=repair_instructions,
                        )
                    request, context = self._call(tx, inputs, task, payload,
                        base_request, ordinal,
                        kind='correction_review_request', refs=refs)
                    expected = inputs.manifest
                    expected_context_sha256 = getattr(inputs, 'context_sha256', None)
            if len(chunks) > 1:
                total = 0
                for chunk in chunks:
                    total += await self._review_group(
                        command,
                        tuple(by_block[b] for b in chunk),
                        watched_block_ids=watched_block_ids,
                    )
                return total
            try:
                response = await self.client.generate(request)
                if (response.truncated or not isinstance(response.payload, ChapterCorrectionReviewResponse)
                        or response.call_context != context):
                    raise LLMResponseFormatError(
                        'неполная проверка кандидатов',
                        truncated=response.truncated,
                        raw_content=response.raw_content,
                        usage=response.usage,
                        cost=response.cost,
                        provider=response.provider,
                        model=response.model,
                        call_context=response.call_context,
                    )
                resolved_payload = response.payload.with_resolved_proposal_shas(refs)
                if resolved_payload != response.payload:
                    response = replace(response, payload=resolved_payload)
                response.payload.validate_coverage(refs)
                with self.uow.transaction() as tx:
                    current, attempt = self._owned_response(
                        tx,
                        command,
                        task,
                        expected,
                        context,
                        kind='correction_review_request',
                        watched_block_ids=watched_block_ids,
                        expected_context_sha256=expected_context_sha256,
                    )
                    receipt = tx.work.get_binding('correction_review_request', attempt.id)
                    if tuple(tuple(r) for r in receipt['payload_json']['candidate_refs']) != refs:
                        raise RecoveryError('interrupted')
                    live = tuple(tx.work.get_correction_candidate(c.candidate_id) for c in candidates)
                    if any(c is None or c.state != 'awaiting_review' or not candidate_is_current(tx, current, c)
                           or (c.candidate_id, c.proposal_sha256) != ref for c, ref in zip(live, refs, strict=True)):
                        raise RecoveryError('interrupted')
                    verdicts = {v.candidate_id: v for v in response.payload.candidates}
                    accepted = tuple(c for c in live if verdicts[c.candidate_id].confirmed and c.payload['evidence_valid'])
                    accepted_ids = {c.candidate_id for c in accepted}
                    rejected = tuple(
                        c for c in live
                        if c.candidate_id not in accepted_ids
                        and c.payload.get('evidence_valid') is True
                        and verdicts[c.candidate_id].error_supported is False
                        and verdicts[c.candidate_id].evidence_valid is True
                        and verdicts[c.candidate_id].verdict != 'confirmed'
                    )
                    rejected_ids = {c.candidate_id for c in rejected}
                    results = prepare_correction_candidates(tx, current, accepted, self.validator) if accepted else ()
                    artifact = self._archive_response(tx, current, context, response, 'correction_review', request)
                    tx.work.transition_attempt(attempt.id, 'accepted', expected_state='validated')
                    for candidate in live:
                        verdict = verdicts[candidate.candidate_id]
                        review_payload = {**asdict(verdict), REVIEW_ARTIFACT_KEY: artifact}
                        if candidate.candidate_id in accepted_ids:
                            state = 'auto_applied'
                        elif candidate.candidate_id in rejected_ids:
                            state = 'auto_rejected'
                            review_payload['auto_rejected'] = True
                            review_payload['auto_rejected_reason'] = AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED
                        else:
                            state = 'awaiting_human'
                        tx.work.record_correction_verdict(candidate.candidate_id,
                            proposal_sha256=candidate.proposal_sha256, input_sha256=candidate.input_sha256,
                            review_attempt_id=attempt.id, review=review_payload,
                            state=state)
                    updated_bindings = {}
                    for candidate, result in zip(accepted, results, strict=True):
                        updated_bindings[candidate.block_id] = apply_correction_candidate(
                            tx, current, candidate, result, resolution='confirmed'
                        )
                    if results:
                        tx.results.replace_results(current.run.id, results)
                        tx.work.stale_reviews(command.book_id)
                    after = (
                        current.with_updated_state(
                            updated_results=results,
                            updated_bindings=updated_bindings,
                        )
                        if hasattr(current, 'with_updated_state')
                        else correction_inputs(tx, command.book_id, command.section_id)
                    )
                    for candidate in accepted:
                        tx.work.advance_correction_input(current.run.id, candidate.block_id,
                            expected_generation=candidate.input_generation,
                            fingerprint=correction_input_fingerprint(after, candidate.block_id))
                    checks = [CorrectionCheck(current.run.id, c.block_id, command.section_id,
                        after.checksums[c.block_id], c.proposal_attempt_id, 'confirmed', c.candidate_id) for c in accepted]
                    checks.extend(
                        CorrectionCheck(current.run.id, c.block_id, command.section_id,
                            after.checksums[c.block_id], c.proposal_attempt_id, 'rejected', c.candidate_id)
                        for c in rejected
                    )
                    reviewed_ids = {c.candidate_id for c in live}
                    for group_id in sorted({c.group_id for c in live}):
                        group_binding = tx.work.get_binding('correction_group', group_id)
                        if group_binding is None:
                            continue
                        group = group_binding['payload_json']
                        has_remaining_awaiting_review = any(
                            cid not in reviewed_ids
                            and (member := tx.work.get_correction_candidate(cid)) is not None
                            and member.state == 'awaiting_review'
                            and candidate_is_current(tx, after, member)
                            for cid in group.get('candidate_ids', ())
                        )
                        if has_remaining_awaiting_review:
                            continue
                        for block_id in group['unchanged_block_ids']:
                            if (after.checksums[block_id] != group['manifest']['checksums'][block_id]
                                    or after.bindings[block_id] != group['manifest']['bindings'][block_id]):
                                raise RecoveryError('interrupted')
                            checks.append(CorrectionCheck(current.run.id, block_id, command.section_id,
                                after.checksums[block_id], group_id, 'unchanged'))
                    tx.work.replace_correction_checks(current.run.id, command.section_id, tuple(checks))
                    finalize_response(self.uow, response, 'accepted', transaction=tx)
                return len(candidate_ids)
            except (LLMContextCapacityError, LLMRequestTooLargeError) as error:
                if len(candidate_ids) == 1:
                    if isinstance(error, LLMRequestTooLargeError):
                        raise
                    raise LLMContextCapacityError('кандидат с контекстом проверки не помещается') from None
                middle = len(candidate_ids) // 2
                return (
                    await self._review_group(
                        command,
                        candidate_ids[:middle],
                        watched_block_ids=watched_block_ids,
                    )
                    + await self._review_group(
                        command,
                        candidate_ids[middle:],
                        watched_block_ids=watched_block_ids,
                    )
                )
            except Exception as error:
                self._reject(response, context, error)
                if isinstance(error, RecoveryError):
                    raise
                if isinstance(error, LLMResponseFormatError) and error.truncated and len(candidate_ids) > 1:
                    middle = len(candidate_ids) // 2
                    return (
                        await self._review_group(
                            command,
                            candidate_ids[:middle],
                            watched_block_ids=watched_block_ids,
                        )
                        + await self._review_group(
                            command,
                            candidate_ids[middle:],
                            watched_block_ids=watched_block_ids,
                        )
                    )
                candidate_aliases = {
                    cid: f'c{idx}' for idx, cid in enumerate(candidate_ids, start=1)
                }
                aliased_error = _alias_error_for_retry(
                    error,
                    getattr(inputs, 'block_aliases', None),
                    _inputs_difficulty_aliases(inputs),
                    _inputs_fact_aliases(inputs),
                    candidate_aliases=candidate_aliases,
                )
                decision = self.retry.decide(
                    aliased_error,
                    attempts=ordinal,
                    raw_content=response.raw_content if response is not None else None,
                )
                if not decision.should_retry:
                    raise
                if decision.backoff_seconds:
                    await self.sleep(decision.backoff_seconds)
                next_req = decision.next_request(request)
                repair_turns = next_req.repair_turns
                repair_instructions = next_req.repair_instructions
                response = None
        raise ResultValidationError('исчерпаны попытки проверки кандидатов')


class CorrectionSequence:
    """Lease the run-pinned correction role; a correction retry never translates blocks."""

    def __init__(self, *, unit_of_work, queue, runtime_resolver, validator_factory):
        self.uow, self.queue, self.resolver = unit_of_work, queue, runtime_resolver
        self.validator_factory = validator_factory

    def reconcile(self):
        with self.uow.transaction() as tx:
            for book in tx.books.list_all():
                reconcile_corrections(tx, book.id)

    async def start(self, book_id):
        with self.uow.transaction() as tx:
            tasks = reconcile_corrections(tx, book_id)
        for task in tasks:
            if task.status is TaskStatus.PENDING:
                await self.queue.enqueue(task.identity)
        return tasks

    async def run_task(self, task):
        if task.task_type is not TaskType.CHAPTER_CORRECTION:
            raise WorkStateError('неверный тип задачи исправления')
        with self.uow.transaction() as tx:
            binding = tx.work.get_binding('task', task.id)
            if binding is None:
                raise RecoveryError('interrupted')
            run_id = binding['payload_json']['run_id']
        async with self.resolver.lease(run_id) as runtime:
            with self.uow.transaction() as tx:
                conditions = tx.work.get_conditions(runtime.conditions_id)
            handler = CorrectChapterV2 if isinstance(runtime.snapshot, CorrectionSnapshotV2) else CorrectChapter
            worker_settings = getattr(runtime.settings, 'worker', None)
            concurrency = max(1, int(getattr(worker_settings, 'concurrency', 1)))
            llm_settings = getattr(runtime.settings, 'llm', None)
            max_request_bytes = getattr(
                llm_settings,
                'max_correction_request_bytes',
                DEFAULT_CORRECTION_MAX_REQUEST_BYTES,
            )
            await handler(
                unit_of_work=self.uow,
                llm_client=runtime.llm_client,
                snapshot=runtime.snapshot,
                validator=self.validator_factory(runtime.settings, conditions),
                max_concurrent_chunks=concurrency,
                max_request_bytes=max_request_bytes,
            )(CorrectChapterCommand(task.book_id, task.scope_id, task.id))
        complete_processing(self.uow, book_id=task.book_id, finished_task_id=task.id,
            task_types={TaskType.PROCESS_TRANSLATION_UNIT, TaskType.REGENERATE_BLOCK,
                        TaskType.CHAPTER_CORRECTION})
