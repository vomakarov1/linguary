"""Application contract for corrections of an explicitly selected block group."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
import re
from typing import Any, Literal

from linguary.application.analysis_merge import find_quote_span
from linguary.application.llm_dto import (
    BlockResultResponse, GlossaryHintResponse, LanguageNoteResponse, LLMPayloadError,
    SegmentTranslationResponse,
)
from linguary.domain import BlockProcessingResult, BlockTreatment
from linguary.domain.book_conditions import freeze, thaw
from linguary.domain.correction import (
    CORRECTION_POLICY_VERSION, CORRECTION_POLICY_VERSION_V2, CORRECTION_POLICY_VERSION_V3,
    is_candidate_correction_policy,
)
from linguary.domain.inline_markup import strip_inline_italics


CORRECTION_VERSIONS = {'context': 1, 'schema': 1, 'validation': 1, 'grouping': 1}
CORRECTION_VERSIONS_V2 = {'context': 2, 'schema': 2, 'validation': 2, 'grouping': 1, 'review_schema': 1}
CORRECTION_VERSIONS_V3 = {'context': 2, 'schema': 2, 'validation': 3, 'grouping': 1, 'review_schema': 1}
CORRECTION_PARAMETERS = frozenset({
    'temperature', 'max_output_tokens', 'timeout_seconds', 'max_attempts',
    'max_unit_source_chars', 'input_price_per_mtok', 'output_price_per_mtok',
})


@dataclass(frozen=True, slots=True)
class CorrectionSnapshot:
    """DTO-01: independent, immutable correction role for a new processing run."""

    model: str
    route: Mapping
    parameters: Mapping
    prompt: str
    versions: Mapping
    required: bool = True
    policy_version: str = CORRECTION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.required is not True or self.policy_version != CORRECTION_POLICY_VERSION:
            raise LLMPayloadError('неподдерживаемая политика исправления главы')
        if not isinstance(self.model, str) or not self.model.strip():
            raise LLMPayloadError('модель исправления не задана')
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise LLMPayloadError('инструкция исправления пуста')
        if (not isinstance(self.versions, Mapping) or dict(self.versions) != CORRECTION_VERSIONS
                or any(type(value) is not int for value in self.versions.values())):
            raise LLMPayloadError('неподдерживаемые версии исправления главы')
        if not isinstance(self.parameters, Mapping) or set(self.parameters) != CORRECTION_PARAMETERS:
            raise LLMPayloadError('неполные параметры исправления главы')
        if not isinstance(self.route, Mapping) or set(self.route) != {'provider', 'base_url', 'proxy', 'route_id'}:
            raise LLMPayloadError('неполный маршрут исправления главы')
        for name in ('route', 'parameters', 'versions'):
            object.__setattr__(self, name, freeze(getattr(self, name)))

    def to_payload(self) -> dict:
        return {name: thaw(getattr(self, name)) for name in self.__dataclass_fields__}

    @classmethod
    def from_payload(cls, payload: Mapping) -> CorrectionSnapshot:
        if not isinstance(payload, Mapping) or set(payload) != set(cls.__dataclass_fields__):
            raise LLMPayloadError('неполный снимок исправления главы')
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class UnchangedBlockResponse:
    block_id: str
    status: Literal['unchanged'] = field(default='unchanged', init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id.strip():
            raise LLMPayloadError('исправление не привязано к блоку')


@dataclass(frozen=True, slots=True)
class CorrectedBlockResponse:
    block_id: str
    translated_text: str | None
    glossary_hints: tuple[GlossaryHintResponse, ...]
    language_notes: tuple[LanguageNoteResponse, ...]
    status: Literal['corrected'] = field(default='corrected', init=False)
    _: KW_ONLY
    segments: tuple[SegmentTranslationResponse, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id.strip():
            raise LLMPayloadError('исправление не привязано к блоку')
        if self.translated_text is not None and (
            not isinstance(self.translated_text, str) or not self.translated_text.strip()
        ):
            raise LLMPayloadError('исправленный перевод должен быть непустым текстом или null')
        object.__setattr__(self, 'glossary_hints', tuple(self.glossary_hints))
        object.__setattr__(self, 'language_notes', tuple(self.language_notes))
        object.__setattr__(self, 'segments', tuple(self.segments))
        if any(not isinstance(hint, GlossaryHintResponse) for hint in self.glossary_hints):
            raise LLMPayloadError('неверный тип исправленной словарной подсказки')
        if any(not isinstance(note, LanguageNoteResponse) or note.source_block_id != self.block_id
               for note in self.language_notes):
            raise LLMPayloadError('исправленная заметка относится к чужому блоку')
        if any(not isinstance(segment, SegmentTranslationResponse) for segment in self.segments):
            raise LLMPayloadError('неверный перевод сегмента')
        if self.segments and self.translated_text is not None:
            raise LLMPayloadError('для блока с переводами сегментов полный перевод блока недопустим')

    def validate_treatment(self, treatment: BlockTreatment) -> None:
        """Use the saved treatment; the model cannot select one."""
        if not isinstance(self.glossary_hints, tuple) or not isinstance(self.language_notes, tuple):
            raise LLMPayloadError('частичное предложение исправления должно быть материализовано до проверки режима')
        if treatment.is_textual:
            BlockResultResponse(
                self.block_id, treatment, self.translated_text, self.glossary_hints, self.segments,
            )
        elif self.translated_text is not None or self.glossary_hints or self.segments:
            raise LLMPayloadError('нетекстовый блок не допускает перевода и подсказок')
        if self.language_notes and not treatment.allows_language_notes:
            raise LLMPayloadError('режим блока не допускает языковых заметок')


type CorrectionBlockResponse = UnchangedBlockResponse | CorrectedBlockResponse


@dataclass(frozen=True, slots=True)
class ChapterCorrectionResponse:
    blocks: tuple[CorrectionBlockResponse, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'blocks', tuple(self.blocks))
        if any(not isinstance(block, UnchangedBlockResponse | CorrectedBlockResponse)
               for block in self.blocks):
            raise LLMPayloadError('неверный тип исправления блока')
        if len(set(self.block_ids)) != len(self.blocks):
            raise LLMPayloadError('ответ исправления содержит повторяющиеся блоки')

    @property
    def block_ids(self) -> tuple[str, ...]:
        return tuple(block.block_id for block in self.blocks)

    def validate_coverage(self, block_ids: Sequence[str]) -> None:
        expected = tuple(block_ids)
        if len(set(expected)) != len(expected) or set(expected) != set(self.block_ids):
            raise LLMPayloadError('ответ исправления должен содержать ровно все переданные блоки')

    def validate_for(self, treatments: Mapping[str, BlockTreatment]) -> None:
        self.validate_coverage(tuple(treatments))
        for block in self.blocks:
            if isinstance(block, CorrectedBlockResponse):
                block.validate_treatment(treatments[block.block_id])

    def with_resolved_block_ids(self, aliases: Mapping[str, str]) -> ChapterCorrectionResponse:
        resolved_blocks = []
        for block in self.blocks:
            resolved_id = aliases.get(block.block_id, block.block_id)
            if isinstance(block, UnchangedBlockResponse):
                resolved_blocks.append(UnchangedBlockResponse(resolved_id))
            elif isinstance(block, ProposedBlockResponse):
                new_notes = (
                    None
                    if block.language_notes is None
                    else tuple(
                        replace(note, source_block_id=aliases.get(note.source_block_id, note.source_block_id))
                        for note in block.language_notes
                    )
                )
                resolved_blocks.append(
                    ProposedBlockResponse(
                        resolved_id,
                        block.translated_text,
                        block.glossary_hints,
                        new_notes,
                        block.issues,
                        segments=block.segments,
                    )
                )
            elif isinstance(block, CorrectedBlockResponse):
                new_notes = tuple(
                    replace(note, source_block_id=aliases.get(note.source_block_id, note.source_block_id))
                    for note in block.language_notes
                )
                resolved_blocks.append(
                    CorrectedBlockResponse(
                        resolved_id,
                        block.translated_text,
                        block.glossary_hints,
                        new_notes,
                        segments=block.segments,
                    )
                )
            else:
                resolved_blocks.append(block)
        return self.__class__(tuple(resolved_blocks))



@dataclass(frozen=True, slots=True)
class CorrectionSnapshotV2:
    model: str
    route: Mapping
    parameters: Mapping
    prompt: str
    review_prompt: str
    versions: Mapping
    required: bool = True
    policy_version: str = CORRECTION_POLICY_VERSION_V2
    review_model: str = ""

    def __post_init__(self):
        if self.required is not True or not is_candidate_correction_policy(self.policy_version):
            raise LLMPayloadError('неподдерживаемая политика исправления главы')
        # Reuse the unchanged route/parameter validation of the first contract.
        base = CorrectionSnapshot(self.model, self.route, self.parameters, self.prompt, CORRECTION_VERSIONS)
        expected = (CORRECTION_VERSIONS_V3 if self.policy_version == CORRECTION_POLICY_VERSION_V3
                    else CORRECTION_VERSIONS_V2)
        if (not isinstance(self.review_prompt, str) or not self.review_prompt.strip()
                or not isinstance(self.review_model, str)
                or not isinstance(self.versions, Mapping) or dict(self.versions) != expected
                or any(type(v) is not int for v in self.versions.values())):
            raise LLMPayloadError('неполный снимок проверки кандидатов')
        object.__setattr__(self, 'review_model', self.review_model.strip())
        object.__setattr__(self, 'route', base.route)
        object.__setattr__(self, 'parameters', base.parameters)
        object.__setattr__(self, 'versions', freeze(self.versions))

    @property
    def effective_review_model(self) -> str:
        return self.review_model or self.model

    def to_payload(self):
        payload = {name: thaw(getattr(self, name)) for name in self.__dataclass_fields__}
        if not self.review_model:
            payload.pop('review_model', None)
        return payload


def unchanged_reader_texts(previous: BlockProcessingResult) -> frozenset[str]:
    """Every reader string already stored on one block result."""
    texts: list[str] = []
    if isinstance(previous.translated_text, str):
        texts.append(previous.translated_text)
    texts.extend(text for text in previous.segment_translations if isinstance(text, str))
    for hint in previous.glossary_hints:
        texts.append(hint.translation)
        if isinstance(hint.note, str):
            texts.append(hint.note)
    for note in previous.language_notes:
        texts.append(note.note)
        if isinstance(note.translated_excerpt, str):
            texts.append(note.translated_excerpt)
    for assistance in previous.fragment_assistances:
        if isinstance(assistance.text, str):
            texts.append(assistance.text)
    return frozenset(texts)


def parse_correction_snapshot(payload):
    if not isinstance(payload, Mapping):
        raise LLMPayloadError('неполный снимок исправления главы')
    if payload.get('policy_version') == CORRECTION_POLICY_VERSION:
        return CorrectionSnapshot.from_payload(payload)
    all_fields = set(CorrectionSnapshotV2.__dataclass_fields__)
    required_fields = all_fields - {'review_model'}
    keys = set(payload)
    if (not is_candidate_correction_policy(payload.get('policy_version'))
            or not (required_fields <= keys <= all_fields)):
        raise LLMPayloadError('неполный снимок проверки кандидатов')
    return CorrectionSnapshotV2(**payload)


def _resolve_segment_entries(current: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Return canonical 1-based translated segment entries from either LLM or domain shape."""
    if not isinstance(current, Mapping):
        return None
    if 'segments' in current and isinstance(current['segments'], (list, tuple)):
        return [dict(item) for item in current['segments'] if isinstance(item, Mapping)]
    if 'segment_translations' in current and isinstance(current['segment_translations'], (list, tuple)):
        return [
            {'index': idx, 'translated_text': text}
            for idx, text in enumerate(current['segment_translations'], start=1)
            if isinstance(text, str) and text.strip()
        ]
    return None


def _evidence_value(current, path):
    if not isinstance(path, str) or not re.fullmatch(r'[a-z_]+(?:\.[a-z_0-9]+|\[\d+\])*', path):
        raise LLMPayloadError('неверный путь доказательства исправления')
    parts = path.replace('[', '.').replace(']', '').split('.')
    if parts[0] not in {'translated_text', 'segments', 'glossary_hints', 'language_notes'}:
        raise LLMPayloadError('доказательство указывает на защищённое поле')
    allowed = {
        'glossary_hints': {'original', 'translation', 'note'},
        'language_notes': {'original_excerpt', 'translated_excerpt', 'note'},
        'segments': {'translated_text'},
    }
    if ((parts[0] == 'translated_text' and len(parts) != 1)
            or len(parts) > 3
            or (len(parts) > 1 and not parts[1].isdigit())
            or (len(parts) == 3 and parts[2] not in allowed.get(parts[0], set()))):
        raise LLMPayloadError('путь доказательства не является читательским полем')
    if parts[0] == 'segments':
        entries = _resolve_segment_entries(current)
        if entries is None:
            return None
        if len(parts) == 1:
            return entries
        req_idx = int(parts[1])
        entry = next(
            (
                item for item in entries
                if type(item.get('index')) is int and item.get('index') == req_idx
            ),
            None,
        )
        if entry is None and req_idx == 0 and entries:
            entry = entries[0]
        if entry is None:
            return None
        return entry if len(parts) == 2 else entry.get(parts[2])
    value = current
    for part in parts:
        if isinstance(value, Mapping):
            value = value.get(part)
        elif isinstance(value, (tuple, list)) and part.isdigit():
            value = value[int(part)] if int(part) < len(value) else None
        else:
            return None
    return value


@dataclass(frozen=True, slots=True)
class CurrentQuoteEvidence:
    field_path: str
    quote: str
    kind: Literal['quote'] = field(default='quote', init=False)

    def __post_init__(self):
        _evidence_value({}, self.field_path)
        if not isinstance(self.quote, str) or not self.quote.strip():
            raise LLMPayloadError('цитата текущего результата пуста')

    def valid_for(self, current):
        value = _evidence_value(current, self.field_path)
        def texts(item):
            if isinstance(item, str):
                yield item
            elif isinstance(item, Mapping):
                for key, child in item.items():
                    if key not in {'id', 'block_id', 'source_block_id', 'index'}:
                        yield from texts(child)
            elif isinstance(item, (tuple, list)):
                for child in item:
                    yield from texts(child)

        stripped_quote = strip_inline_italics(self.quote)

        def _matches(text: str) -> bool:
            if find_quote_span(text, self.quote) is not None:
                return True
            if stripped_quote:
                stripped_text = strip_inline_italics(text)
                if stripped_text != text or stripped_quote != self.quote:
                    return find_quote_span(stripped_text, stripped_quote) is not None
            return False

        if any(_matches(text) for text in texts(value)):
            return True
        parts = self.field_path.replace('[', '.').replace(']', '').split('.')
        if parts[0] == 'segments' and len(parts) >= 2:
            req_idx = int(parts[1])
            if req_idx >= 1:
                entries = _resolve_segment_entries(current)
                if entries is not None and req_idx < len(entries):
                    fallback_entry = entries[req_idx]
                    fallback_value = (
                        fallback_entry if len(parts) == 2 else fallback_entry.get(parts[2])
                    )
                    return any(
                        _matches(text)
                        for text in texts(fallback_value)
                    )
        return False


@dataclass(frozen=True, slots=True)
class CurrentAbsenceEvidence:
    field_path: str
    observed: str | None
    missing_meaning: str
    kind: Literal['absence'] = field(default='absence', init=False)

    def __post_init__(self):
        _evidence_value({}, self.field_path)
        if self.observed not in {None, 'empty_list', 'empty_text', 'meaning_missing'}:
            raise LLMPayloadError('неверное свидетельство отсутствия')
        if not isinstance(self.missing_meaning, str) or not self.missing_meaning.strip():
            raise LLMPayloadError('не указано, какой смысл отсутствует')

    def valid_for(self, current):
        value = _evidence_value(current, self.field_path)
        if self.observed is None:
            return value is None
        if self.observed == 'empty_list':
            return isinstance(value, (tuple, list)) and not value
        if self.observed == 'empty_text':
            return value == ''
        # The reviewer, rather than a string check, establishes semantic absence.
        return value is not None and value != '' and value != []


@dataclass(frozen=True, slots=True)
class CorrectionIssue:
    field_path: str
    source_quote: str
    current_evidence: CurrentQuoteEvidence | CurrentAbsenceEvidence
    problem: str
    minimal_fix_reason: str

    def __post_init__(self):
        _evidence_value({}, self.field_path)
        if (self.current_evidence.field_path != self.field_path
                or any(not isinstance(v, str) or not v.strip()
                       for v in (self.source_quote, self.problem, self.minimal_fix_reason))):
            raise LLMPayloadError('неполное основание исправления')

    def valid_for(self, original, current):
        return (
            find_quote_span(original, self.source_quote) is not None
            and self.current_evidence.valid_for(current)
        )


@dataclass(frozen=True, slots=True)
class ProposedBlockResponse(CorrectedBlockResponse):
    glossary_hints: tuple[GlossaryHintResponse, ...] | None = ()  # ty: ignore[incompatible-attribute-override]
    language_notes: tuple[LanguageNoteResponse, ...] | None = ()  # ty: ignore[incompatible-attribute-override]
    issues: tuple[CorrectionIssue, ...] = ()
    status: Literal['proposed'] = field(default='proposed', init=False)  # ty: ignore[incompatible-attribute-override]

    def __post_init__(self):
        if not isinstance(self.block_id, str) or not self.block_id.strip():
            raise LLMPayloadError('исправление не привязано к блоку')
        if self.translated_text is not None and (
            not isinstance(self.translated_text, str) or not self.translated_text.strip()
        ):
            raise LLMPayloadError('исправленный перевод должен быть непустым текстом или null')
        if self.glossary_hints is not None:
            object.__setattr__(self, 'glossary_hints', tuple(self.glossary_hints))
            if any(not isinstance(hint, GlossaryHintResponse) for hint in self.glossary_hints):
                raise LLMPayloadError('неверный тип исправленной словарной подсказки')
        if self.language_notes is not None:
            object.__setattr__(self, 'language_notes', tuple(self.language_notes))
            if any(
                not isinstance(note, LanguageNoteResponse) or note.source_block_id != self.block_id
                for note in self.language_notes
            ):
                raise LLMPayloadError('исправленная заметка относится к чужому блоку')
        object.__setattr__(self, 'segments', tuple(self.segments))
        if any(not isinstance(segment, SegmentTranslationResponse) for segment in self.segments):
            raise LLMPayloadError('неверный перевод сегмента')
        if self.segments and self.translated_text is not None:
            raise LLMPayloadError('для блока с переводами сегментов полный перевод блока недопустим')
        object.__setattr__(self, 'issues', tuple(self.issues))
        if not self.issues or any(not isinstance(i, CorrectionIssue) for i in self.issues):
            raise LLMPayloadError('предложение исправления требует основания')

    def materialize_for(self, previous) -> ProposedBlockResponse:
        stored_translations = tuple(getattr(previous, 'segment_translations', ()) or ())
        stored_treatments = tuple(getattr(previous, 'segment_treatments', ()) or ())
        multi = len(stored_translations) >= 2 or len(stored_treatments) >= 2
        if self.segments and not multi:
            raise LLMPayloadError(
                f'для блока {self.block_id} без нескольких сегментов список segments недопустим'
            )
        if multi and self.translated_text is not None:
            raise LLMPayloadError(
                f'для блока {self.block_id} с сегментами полный перевод блока недопустим'
            )
        requires_translation = getattr(
            previous.treatment,
            'requires_translation',
            previous.treatment == BlockTreatment.TRANSLATE,
        )
        if multi:
            from linguary.application.correction import merge_corrected_segments
            translated_text = None
            segments = merge_corrected_segments(previous, self.segments)
        elif self.translated_text is None and requires_translation:
            if (
                any(
                    i.field_path == 'translated_text'
                    or i.field_path.startswith(('translated_text.', 'translated_text['))
                    for i in self.issues
                )
                or (self.glossary_hints is None and self.language_notes is None)
                or previous.translated_text is None
            ):
                raise LLMPayloadError(f'для блока {self.block_id} обязателен полный перевод')
            translated_text = previous.translated_text
            segments = ()
        else:
            translated_text = self.translated_text
            segments = ()
        glossary_hints = (
            tuple(
                GlossaryHintResponse(original=h.original, translation=h.translation, note=h.note)
                for h in previous.glossary_hints
            )
            if self.glossary_hints is None
            else self.glossary_hints
        )
        language_notes = (
            tuple(
                LanguageNoteResponse(
                    source_block_id=n.block_id,
                    original_excerpt=n.original_excerpt,
                    note=n.note,
                    translated_excerpt=n.translated_excerpt,
                )
                for n in previous.language_notes
            )
            if self.language_notes is None
            else self.language_notes
        )
        return ProposedBlockResponse(
            self.block_id,
            translated_text,
            glossary_hints,
            language_notes,
            self.issues,
            segments=segments,
        )


@dataclass(frozen=True, slots=True)
class ChapterCorrectionV2Response(ChapterCorrectionResponse):
    def __post_init__(self):
        object.__setattr__(self, 'blocks', tuple(self.blocks))
        if (any(not isinstance(b, UnchangedBlockResponse | ProposedBlockResponse) for b in self.blocks)
                or len(set(self.block_ids)) != len(self.blocks)):
            raise LLMPayloadError('неверный ответ предложения исправлений')

    def with_resolved_block_ids(self, aliases: Mapping[str, str]) -> ChapterCorrectionV2Response:
        resolved = ChapterCorrectionResponse.with_resolved_block_ids(self, aliases)
        return ChapterCorrectionV2Response(resolved.blocks)

    def materialize_for(self, results: Mapping) -> ChapterCorrectionV2Response:
        blocks = tuple(
            b.materialize_for(results[b.block_id])
            if isinstance(b, ProposedBlockResponse) and b.block_id in results
            else b
            for b in self.blocks
        )
        return self if blocks == self.blocks else ChapterCorrectionV2Response(blocks)


@dataclass(frozen=True, slots=True, init=False)
class CorrectionVerdict:
    candidate_id: str
    proposal_sha256: str | None
    verdict: Literal['confirmed', 'needs_human']
    error_supported: bool
    evidence_valid: bool
    minimal: bool
    no_semantic_loss: bool
    reason: str

    def __init__(
        self,
        candidate_id: str,
        proposal_sha256: str | None = None,
        verdict: Literal['confirmed', 'needs_human'] | None = None,
        error_supported: bool | None = None,
        evidence_valid: bool | None = None,
        minimal: bool | None = None,
        no_semantic_loss: bool | None = None,
        reason: str = '',
    ) -> None:
        if (
            proposal_sha256 in {'confirmed', 'needs_human'}
            and type(verdict) is bool
            and reason == ''
            and isinstance(no_semantic_loss, str)
        ):
            reason = no_semantic_loss
            no_semantic_loss = minimal
            minimal = evidence_valid
            evidence_valid = error_supported
            error_supported = verdict
            verdict = proposal_sha256  # type: ignore[assignment]
            proposal_sha256 = None
        object.__setattr__(self, 'candidate_id', candidate_id)
        object.__setattr__(self, 'proposal_sha256', proposal_sha256)
        object.__setattr__(self, 'verdict', verdict)
        object.__setattr__(self, 'error_supported', error_supported)
        object.__setattr__(self, 'evidence_valid', evidence_valid)
        object.__setattr__(self, 'minimal', minimal)
        object.__setattr__(self, 'no_semantic_loss', no_semantic_loss)
        object.__setattr__(self, 'reason', reason)
        self.__post_init__()

    def __post_init__(self):
        if (
            not self.candidate_id
            or (self.proposal_sha256 is not None and (not isinstance(self.proposal_sha256, str) or len(self.proposal_sha256) != 64))
            or self.verdict not in {'confirmed', 'needs_human'}
            or not isinstance(self.reason, str)
            or any(
                type(getattr(self, n)) is not bool
                for n in ('error_supported', 'evidence_valid', 'minimal', 'no_semantic_loss')
            )
            or (not self.confirmed and not self.reason.strip())
        ):
            raise LLMPayloadError('неполный вердикт проверки кандидата')
        if self.confirmed and not self.reason.strip() and self.reason != '':
            object.__setattr__(self, 'reason', '')

    @property
    def confirmed(self):
        return self.verdict == 'confirmed' and all((self.error_supported, self.evidence_valid,
                                                  self.minimal, self.no_semantic_loss))


@dataclass(frozen=True, slots=True)
class ChapterCorrectionReviewResponse:
    candidates: tuple[CorrectionVerdict, ...]

    def __post_init__(self):
        object.__setattr__(self, 'candidates', tuple(self.candidates))
        if any(not isinstance(v, CorrectionVerdict) for v in self.candidates):
            raise LLMPayloadError('неверный вердикт кандидата')

    def with_resolved_proposal_shas(self, refs) -> ChapterCorrectionReviewResponse:
        if not refs:
            return self
        ordered_refs = (
            tuple(refs.items())
            if isinstance(refs, Mapping)
            else tuple((cid, sha) for cid, sha in refs)
        )
        by_candidate = dict(ordered_refs)
        by_alias = {
            f'c{idx}': (cid, sha)
            for idx, (cid, sha) in enumerate(ordered_refs, start=1)
        }
        resolved: list[CorrectionVerdict] = []
        for v in self.candidates:
            if v.candidate_id in by_candidate:
                sha = by_candidate[v.candidate_id]
                resolved.append(
                    replace(v, proposal_sha256=sha)
                    if v.proposal_sha256 is None
                    else v
                )
            elif v.candidate_id in by_alias:
                canonical_cid, sha = by_alias[v.candidate_id]
                resolved.append(
                    replace(
                        v,
                        candidate_id=canonical_cid,
                        proposal_sha256=sha if v.proposal_sha256 is None else v.proposal_sha256,
                    )
                )
            else:
                resolved.append(v)
        return ChapterCorrectionReviewResponse(tuple(resolved))

    def validate_coverage(self, refs):
        actual = tuple((v.candidate_id, v.proposal_sha256) for v in self.candidates)
        expected = tuple(tuple(r) for r in refs)
        if len(set(actual)) != len(actual) or len(set(expected)) != len(expected) or set(actual) != set(expected):
            raise LLMPayloadError('проверка должна покрывать ровно переданные предложения')


def proposed_block_from_payload(payload):
    issues = []
    for item in payload['issues']:
        evidence = dict(item['current_evidence'])
        kind = evidence.pop('kind')
        current = CurrentQuoteEvidence(**evidence) if kind == 'quote' else CurrentAbsenceEvidence(**evidence)
        issues.append(CorrectionIssue(item['field_path'], item['source_quote'], current,
                                      item['problem'], item['minimal_fix_reason']))
    raw_hints = payload.get('glossary_hints')
    raw_notes = payload.get('language_notes')
    raw_segments = payload.get('segments') or ()
    return ProposedBlockResponse(
        payload['block_id'],
        payload.get('translated_text'),
        None if raw_hints is None else tuple(GlossaryHintResponse(**h) for h in raw_hints),
        None if raw_notes is None else tuple(LanguageNoteResponse(**n) for n in raw_notes),
        tuple(issues),
        segments=tuple(
            item if isinstance(item, SegmentTranslationResponse)
            else SegmentTranslationResponse(item['index'], item['translated_text'])
            for item in raw_segments
        ),
    )
