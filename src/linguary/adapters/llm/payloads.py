"""Model response parsing and conversion into internal application DTOs.

Defines the boundary for Pydantic: raw provider response text arrives on the outside,
standard `linguary.application.llm_dto` dataclasses leave on the inside (ADR § 3).
Any parsing failure is translated into `LLMResponseFormatError` so that retry policies
do not inspect third-party library exceptions (PRD § 16).

Truncation due to token limits is communicated by the provider separately from content.
Truncated JSON fails validation entirely, so the truncation flag is propagated into
the format error: otherwise the cause would appear as random syntax corruption.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json

from pydantic import BaseModel, ValidationError
from linguary.adapters.llm.correction_payloads import (
    ChapterCorrectionSchema, ChapterCorrectionV2Schema, ChapterCorrectionReviewSchema,
)
from linguary.adapters.llm.illustration_payloads import (
    IllustrationAliasSchema,
    IllustrationCandidatesSchema,
    IllustrationCandidatesV2Schema,
    IllustrationDesignBatchV2Schema,
    IllustrationDesignSchema,
    IllustrationDesignV2Schema,
    IllustrationExtractSchema,
    IllustrationExtractV2Schema,
    IllustrationFactScopeSchema,
    IllustrationFactScopeV2Schema,
    IllustrationPromptSchema,
    IllustrationPromptV2Schema,
    IllustrationSelectionSchema,
)
from linguary.adapters.llm.quality_payloads import QualityReviewSchema
from linguary.domain.llm_log import Violation

from linguary.adapters.llm.schemas import (
    HelpEvidenceSchema,
    QuotedSceneSchema,
    QuotedDifficultySchema,
    QuotedContextFactSchema,
    NarrativeAnalysisSchema,
    NarrativeAnalysisWithNameAssessmentSchema,
    PedagogicalAnalysisSchema,
    PedagogicalAnalysisA2Schema,
    CompactPronunciationCandidateSchema,
    PronunciationCandidateSchema,
    TranslationWithCompactPronunciationSchema,
    TranslationV2WithCompactPronunciationSchema,
    TranslationV3WithCompactPronunciationSchema,
    TranslationV4WithCompactPronunciationSchema,
    TranslationWithPronunciationSchema,
    TranslationV2WithPronunciationSchema,
    TranslationV3WithPronunciationSchema,
    TranslationV4WithPronunciationSchema,
    ChapterAnalysisV2Schema,
    ChapterAnalysisV3Schema,
    ChapterAnalysisV5Schema,
    ChapterAnalysisWithNameAssessmentSchema,
    ChapterAnalysisV2WithNameAssessmentSchema,
    ChapterAnalysisV3WithNameAssessmentSchema,
    ChapterAnalysisV5WithNameAssessmentSchema,
    QuotedContentPlanSchema,
    GlossaryCandidateWithNameAssessmentSchema,
    TranslationResultV3Schema,
    TranslationResultV4Schema,
    TranslationResultV2Schema,
    BeforeYouReadEntrySchema,
    BlockResultSchema,
    ChapterAnalysisSchema,
    GlossaryCandidateSchema,
    GlossaryHintSchema,
    LanguageNoteSchema,
    TranslationResultSchema,
    TreatmentPlanItemSchema,
)
from linguary.application.llm_dto import (
    PronunciationAnchorResponse,
    PronunciationCandidateResponse,
    PronunciationContextResponse,
    ContentPlanResponse,
    QuotedContentPlanResponse,
    QuotedSourceAnchorResponse,
    QuotedDifficultyResponse,
    QuotedContextFactResponse,
    FragmentAssistanceResponse,
    HelpEvidenceResponse,
    QuotedSceneResponse,
    QuotedSceneVisualFactResponse,
    NarrativeAnalysisResponse,
    PedagogicalAnalysisResponse,
    BeforeYouReadEntryResponse,
    BlockResultResponse,
    ChapterAnalysisResponse,
    GlossaryCandidateResponse,
    GlossaryHintResponse,
    LanguageNoteResponse,
    LLMPayloadError,
    SegmentTranslationResponse,
    SegmentTreatmentResponse,
    TranslationResultResponse,
    TreatmentPlanItemResponse,
)
from linguary.application.ports.llm import (
    LLMPayload,
    LLMResponseFormatError,
    LLMResponseKind,
)
from linguary.domain import BlockTreatment
from linguary.domain.content_plan import ContextFact, Difficulty, SourceAnchor, RequiredPoint
from linguary.domain.errors import DomainError
from linguary.domain.name_translation import NameTranslationAssessment

_ILLUSTRATION_SCHEMAS: Mapping[LLMResponseKind, type[BaseModel]] = {
    LLMResponseKind.ILLUSTRATION_EXTRACT: IllustrationExtractSchema,
    LLMResponseKind.ILLUSTRATION_ALIAS: IllustrationAliasSchema,
    LLMResponseKind.ILLUSTRATION_DESIGN: IllustrationDesignSchema,
    LLMResponseKind.ILLUSTRATION_FACT_SCOPE: IllustrationFactScopeSchema,
    LLMResponseKind.ILLUSTRATION_CANDIDATES: IllustrationCandidatesSchema,
    LLMResponseKind.ILLUSTRATION_SELECTION: IllustrationSelectionSchema,
    LLMResponseKind.ILLUSTRATION_PROMPT: IllustrationPromptSchema,
}
_ILLUSTRATION_V2_SCHEMAS: Mapping[LLMResponseKind, type[BaseModel]] = {
    LLMResponseKind.ILLUSTRATION_EXTRACT: IllustrationExtractV2Schema,
    LLMResponseKind.ILLUSTRATION_DESIGN: IllustrationDesignV2Schema,
    LLMResponseKind.ILLUSTRATION_CANDIDATES: IllustrationCandidatesV2Schema,
    LLMResponseKind.ILLUSTRATION_FACT_SCOPE: IllustrationFactScopeV2Schema,
    LLMResponseKind.ILLUSTRATION_PROMPT: IllustrationPromptV2Schema,
}
_ILLUSTRATION_V3_SCHEMAS: Mapping[LLMResponseKind, type[BaseModel]] = {
    LLMResponseKind.ILLUSTRATION_DESIGN: IllustrationDesignBatchV2Schema,
}
_ILLUSTRATION_KINDS = frozenset(_ILLUSTRATION_SCHEMAS)

#: Response schema for each request kind.
SCHEMAS: Mapping[LLMResponseKind, type[BaseModel]] = {
    LLMResponseKind.CHAPTER_CORRECTION: ChapterCorrectionSchema,
    LLMResponseKind.CHAPTER_CORRECTION_REVIEW: ChapterCorrectionReviewSchema,
    LLMResponseKind.QUALITY_REVIEW: QualityReviewSchema,
    LLMResponseKind.CHAPTER_ANALYSIS: ChapterAnalysisSchema,
    LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE: NarrativeAnalysisSchema,
    LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL: PedagogicalAnalysisSchema,
    LLMResponseKind.TRANSLATION_RESULT: TranslationResultSchema,
    **_ILLUSTRATION_SCHEMAS,
}

def schema_for(
    kind: LLMResponseKind, *, contract_version: int = 1,
    name_translation_policy_version: int | None = None,
    pronunciation_candidates_version: int | None = None,
) -> type[BaseModel]:
    """Structured response schema for request kind."""
    if kind in _ILLUSTRATION_KINDS:
        if (
            type(contract_version) is int
            and name_translation_policy_version is None
            and pronunciation_candidates_version is None
        ):
            if contract_version == 1:
                return _ILLUSTRATION_SCHEMAS[kind]
            if contract_version == 2 and kind in _ILLUSTRATION_V2_SCHEMAS:
                return _ILLUSTRATION_V2_SCHEMAS[kind]
            if contract_version == 3 and kind in _ILLUSTRATION_V3_SCHEMAS:
                return _ILLUSTRATION_V3_SCHEMAS[kind]
        raise LLMResponseFormatError("неизвестная версия контракта подготовки иллюстраций")
    if kind in {LLMResponseKind.CHAPTER_CORRECTION, LLMResponseKind.CHAPTER_CORRECTION_REVIEW}:
        if (type(contract_version) is not int or contract_version not in {1, 2}
                or name_translation_policy_version is not None or pronunciation_candidates_version is not None):
            raise LLMResponseFormatError('неизвестная версия контракта исправления')
        if kind == LLMResponseKind.CHAPTER_CORRECTION_REVIEW:
            if contract_version != 1:
                raise LLMResponseFormatError('неизвестная версия проверки кандидатов')
            return ChapterCorrectionReviewSchema
        return ChapterCorrectionSchema if contract_version == 1 else ChapterCorrectionV2Schema
    if pronunciation_candidates_version is not None:
        if (
            type(pronunciation_candidates_version) is not int
            or pronunciation_candidates_version not in {1, 2}
            or kind != LLMResponseKind.TRANSLATION_RESULT
        ):
            raise LLMResponseFormatError('неизвестный режим кандидатов произношения')
        schema_for(kind, contract_version=contract_version,
                   name_translation_policy_version=name_translation_policy_version)
        if pronunciation_candidates_version == 2:
            return {
                1: TranslationWithCompactPronunciationSchema,
                2: TranslationV2WithCompactPronunciationSchema,
                3: TranslationV3WithCompactPronunciationSchema,
                4: TranslationV4WithCompactPronunciationSchema,
            }[contract_version]
        return {1: TranslationWithPronunciationSchema, 2: TranslationV2WithPronunciationSchema,
                3: TranslationV3WithPronunciationSchema, 4: TranslationV4WithPronunciationSchema}[contract_version]
    if name_translation_policy_version is not None and (
        type(name_translation_policy_version) is not int or name_translation_policy_version != 1
    ):
        raise LLMResponseFormatError("неизвестная версия политики передачи имён")
    if kind == LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE:
        if type(contract_version) is not int or contract_version != 1:
            raise LLMResponseFormatError("неизвестная версия повествовательного анализа")
        return (NarrativeAnalysisWithNameAssessmentSchema
                if name_translation_policy_version == 1 else NarrativeAnalysisSchema)
    if kind == LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL:
        if type(contract_version) is not int or contract_version not in {1, 2}:
            raise LLMResponseFormatError("неизвестная версия педагогического анализа")
        return PedagogicalAnalysisA2Schema if contract_version == 2 else PedagogicalAnalysisSchema
    if kind == LLMResponseKind.QUALITY_REVIEW:
        if contract_version != 1 or name_translation_policy_version is not None:
            raise LLMResponseFormatError("неизвестная версия вычитки")
        return QualityReviewSchema
    if type(contract_version) is not int or contract_version not in (1, 2, 3, 4, 5):
        raise LLMResponseFormatError("неизвестная версия контракта ответа")
    if contract_version == 5:
        if kind != LLMResponseKind.CHAPTER_ANALYSIS:
            raise LLMResponseFormatError('версия 5 доступна только для анализа главы')
        return (ChapterAnalysisV5WithNameAssessmentSchema
                if name_translation_policy_version == 1 else ChapterAnalysisV5Schema)
    if contract_version == 4:
        if kind != LLMResponseKind.TRANSLATION_RESULT:
            raise LLMResponseFormatError('версия 4 доступна только для обработки')
        return TranslationResultV4Schema
    if contract_version == 3:
        if kind == LLMResponseKind.CHAPTER_ANALYSIS and name_translation_policy_version == 1:
            return ChapterAnalysisV3WithNameAssessmentSchema
        return {LLMResponseKind.CHAPTER_ANALYSIS: ChapterAnalysisV3Schema,
                LLMResponseKind.TRANSLATION_RESULT: TranslationResultV3Schema}[kind]
    if contract_version == 2:
        if kind == LLMResponseKind.CHAPTER_ANALYSIS and name_translation_policy_version == 1:
            return ChapterAnalysisV2WithNameAssessmentSchema
        return {LLMResponseKind.CHAPTER_ANALYSIS: ChapterAnalysisV2Schema,
                LLMResponseKind.TRANSLATION_RESULT: TranslationResultV2Schema}[kind]
    if kind == LLMResponseKind.CHAPTER_ANALYSIS and name_translation_policy_version == 1:
        return ChapterAnalysisWithNameAssessmentSchema
    return SCHEMAS[kind]


def _strip_markdown_fence(content: str) -> str:
    """Strips an outer ```json ... ``` or ``` ... ``` fence if present."""
    if not isinstance(content, str):
        return content
    stripped = content.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            header = stripped[3:first_newline].strip().lower()
            if header in {"", "json"}:
                inner = stripped[first_newline + 1 : -3].strip()
                if inner:
                    return inner
    return content


def _translation_validation_violation(
    kind: LLMResponseKind,
    *,
    error: ValidationError,
    raw_object: object,
    truncated: bool,
    block_aliases: Mapping[str, str] | None,
) -> Violation:
    """Builds structured violation, localizing `blocks[i]` errors on non-truncated translation payloads."""
    if truncated:
        return Violation(
            "provider_truncated",
            kind.value,
            safe_message="Ответ не соответствует формату",
        )
    errors = error.errors(include_input=False, include_context=False)
    if any(item["type"] == "json_invalid" for item in errors):
        return Violation(
            "response_parse",
            kind.value,
            safe_message="Ответ не соответствует формату",
        )
    if kind == LLMResponseKind.TRANSLATION_RESULT and errors and isinstance(raw_object, Mapping):
        raw_blocks = raw_object.get("blocks")
        if isinstance(raw_blocks, list) and raw_blocks:
            known_values = set(block_aliases.values()) if block_aliases is not None else None
            resolved: list[str] = []
            for item in errors:
                loc = item.get("loc", ())
                if (
                    len(loc) < 2
                    or loc[0] != "blocks"
                    or type(loc[1]) is not int
                    or not (0 <= loc[1] < len(raw_blocks))
                ):
                    break
                entry = raw_blocks[loc[1]]
                if not isinstance(entry, Mapping):
                    break
                raw_id = entry.get("source_block_id")
                if not isinstance(raw_id, str) or not raw_id.strip():
                    break
                if block_aliases is not None:
                    assert known_values is not None
                    if raw_id in block_aliases:
                        resolved.append(block_aliases[raw_id])
                    elif raw_id in known_values:
                        resolved.append(raw_id)
                    else:
                        break
                else:
                    resolved.append(raw_id)
            else:
                if resolved:
                    return Violation(
                        "response_schema",
                        kind.value,
                        scope="local",
                        block_ids=tuple(dict.fromkeys(resolved)),
                        safe_message="Ответ не соответствует формату",
                    )
    return Violation(
        "response_schema",
        kind.value,
        safe_message="Ответ не соответствует формату",
    )


def parse_payload(
    kind: LLMResponseKind, content: str, *, contract_version: int = 1,
    name_translation_policy_version: int | None = None, truncated: bool = False,
    pronunciation_candidates_version: int | None = None,
    block_aliases: Mapping[str, str] | None = None,
) -> LLMPayload:
    """Parses model response text and returns application layer DTO.

    `truncated` indicates provider token limit truncation; included in the parsing
    error when a truncated response cannot be validated.
    """
    schema = schema_for(kind, contract_version=contract_version, name_translation_policy_version=name_translation_policy_version,
                        pronunciation_candidates_version=pronunciation_candidates_version)
    if kind in {LLMResponseKind.CHAPTER_CORRECTION, LLMResponseKind.CHAPTER_CORRECTION_REVIEW} and truncated:
        raise LLMResponseFormatError(
            'ответ исправления оборван по лимиту токенов', truncated=True, raw_content=content,
            violation=Violation('provider_truncated', kind.value, safe_message='Ответ исправления оборван'),
        )
    if kind in _ILLUSTRATION_KINDS and truncated:
        raise LLMResponseFormatError(
            'ответ подготовки иллюстраций оборван по лимиту токенов',
            truncated=True,
            raw_content=content,
            violation=Violation(
                'provider_truncated',
                kind.value,
                safe_message='Ответ подготовки иллюстраций оборван',
            ),
        )
    try:
        raw_object = json.loads(_strip_markdown_fence(content))
    except (json.JSONDecodeError, TypeError, ValueError):
        reason = "обрыв ответа по лимиту токенов" if truncated else "ответ не оборван"
        raise LLMResponseFormatError(
            f"ответ модели ({kind.value}) не соответствует схеме: 1 нарушений (json_invalid); {reason}",
            truncated=truncated,
            raw_content=content,
            violation=Violation(
                'provider_truncated' if truncated else 'response_parse',
                kind.value,
                safe_message='Ответ не соответствует формату',
            ),
        ) from None
    candidate_items = ()
    if pronunciation_candidates_version in {1, 2}:
        if isinstance(raw_object, dict) and isinstance(raw_object.get('pronunciation_candidates'), list):
            candidate_items = raw_object.pop('pronunciation_candidates')
            schema = schema_for(kind, contract_version=contract_version,
                                name_translation_policy_version=name_translation_policy_version)
    if kind in {LLMResponseKind.CHAPTER_ANALYSIS, LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE} and name_translation_policy_version == 1:
        if isinstance(raw_object, dict) and isinstance(raw_object.get("glossary_candidates"), list):
            for candidate in raw_object["glossary_candidates"]:
                if isinstance(candidate, dict):
                    candidate.setdefault("name_translation_assessment", None)
    byr_evidence_items = ()
    content_evidence_items = ()
    if isinstance(raw_object, dict):
        if kind == LLMResponseKind.TRANSLATION_RESULT and "content_evidence" in raw_object:
            raw_ev = raw_object.pop("content_evidence")
            if isinstance(raw_ev, list):
                content_evidence_items = raw_ev
        elif kind == LLMResponseKind.CHAPTER_ANALYSIS and isinstance(raw_object.get("content_plan"), dict):
            if "before_you_read_evidence" in raw_object["content_plan"]:
                raw_byr = raw_object["content_plan"].pop("before_you_read_evidence")
                if isinstance(raw_byr, list):
                    byr_evidence_items = raw_byr
    try:
        validated = schema.model_validate(raw_object)
    except ValidationError as error:
        raise LLMResponseFormatError(
            _format_error(kind, error=error, truncated=truncated),
            truncated=truncated,
            raw_content=content,
            violation=_translation_validation_violation(
                kind,
                error=error,
                raw_object=raw_object,
                truncated=truncated,
                block_aliases=block_aliases,
            ),
        ) from None
    try:
        result = _to_dto(validated)
    except (LLMPayloadError, DomainError, ValueError) as error:
        hint = _STATIC_CONTRACT_ERROR_HINTS.get(str(error).strip())
        if hint is not None:
            message = (
                f"ответ модели ({kind.value}) не соответствует внутреннему контракту "
                f"({type(error).__name__}): {hint}"
            )
        else:
            message = (
                f"ответ модели ({kind.value}) не соответствует внутреннему контракту: "
                f"{type(error).__name__}"
            )
        raise LLMResponseFormatError(
            message,
            truncated=truncated,
            raw_content=content,
            violation=Violation('provider_truncated' if truncated else 'response_domain', kind.value, safe_message='Ответ не соответствует внутреннему контракту'),
        ) from None
    if byr_evidence_items and isinstance(result, ChapterAnalysisResponse) and result.content_plan is not None:
        evs = []
        for item in byr_evidence_items:
            try:
                evs.append(HelpEvidenceResponse(**HelpEvidenceSchema.model_validate(item).model_dump()))
            except ValidationError as error:
                raise LLMResponseFormatError(
                    _format_error(kind, error=error, truncated=truncated),
                    truncated=truncated,
                    raw_content=content,
                    violation=Violation('provider_truncated' if truncated else 'response_schema', kind.value, safe_message='Ответ не соответствует формату'),
                ) from None
        result = replace(result, content_plan=replace(result.content_plan, before_you_read_evidence=tuple(evs)))
    if content_evidence_items and isinstance(result, TranslationResultResponse):
        evs = []
        for item in content_evidence_items:
            try:
                evs.append(HelpEvidenceResponse(**HelpEvidenceSchema.model_validate(item).model_dump()))
            except ValidationError as error:
                raise LLMResponseFormatError(
                    _format_error(kind, error=error, truncated=truncated),
                    truncated=truncated,
                    raw_content=content,
                    violation=Violation('provider_truncated' if truncated else 'response_schema', kind.value, safe_message='Ответ не соответствует формату'),
                ) from None
        result = replace(result, content_evidence=tuple(evs))
    if pronunciation_candidates_version in {1, 2} and isinstance(result, TranslationResultResponse):
        candidate_schema = (
            CompactPronunciationCandidateSchema
            if pronunciation_candidates_version == 2
            else PronunciationCandidateSchema
        )
        candidates = []
        for item in candidate_items:
            try:
                candidates.append(_pronunciation_candidate(candidate_schema.model_validate(item)))
            except (ValidationError, LLMPayloadError, DomainError, ValueError):
                continue
        result = replace(result, pronunciation_candidates=tuple(candidates))
    return result


def _pronunciation_candidate(
    item: PronunciationCandidateSchema | CompactPronunciationCandidateSchema,
) -> PronunciationCandidateResponse:
    gloss = item.gloss.strip() if isinstance(item.gloss, str) else None
    if not gloss:
        gloss = None
    if isinstance(item, CompactPronunciationCandidateSchema):
        return PronunciationCandidateResponse(
            anchor=PronunciationAnchorResponse(block_id=item.block_id, quote=item.quote),
            form=item.quote,
            context=PronunciationContextResponse(None, None, None, is_proper_name=False),
            selection_reason="unpredictable_spelling",
            gloss=gloss,
        )
    form = item.form if item.form is not None else item.anchor.quote
    return PronunciationCandidateResponse(
        anchor=PronunciationAnchorResponse(**item.anchor.model_dump()), form=form,
        context=PronunciationContextResponse(**item.context.model_dump()), selection_reason=item.selection_reason,
        gloss=gloss,
    )


def _to_dto(validated: BaseModel) -> LLMPayload:
    """Converts validated schema object into an application layer DTO."""
    if isinstance(validated, (ChapterCorrectionSchema, ChapterCorrectionV2Schema, ChapterCorrectionReviewSchema)):
        return validated.to_dto()
    if isinstance(
        validated,
        (
            IllustrationExtractSchema,
            IllustrationExtractV2Schema,
            IllustrationAliasSchema,
            IllustrationDesignSchema,
            IllustrationDesignV2Schema,
            IllustrationDesignBatchV2Schema,
            IllustrationFactScopeSchema,
            IllustrationFactScopeV2Schema,
            IllustrationCandidatesSchema,
            IllustrationCandidatesV2Schema,
            IllustrationSelectionSchema,
            IllustrationPromptSchema,
            IllustrationPromptV2Schema,
        ),
    ):
        return validated.to_dto()
    if isinstance(validated, QualityReviewSchema):
        return validated.to_dto()
    if isinstance(validated, NarrativeAnalysisSchema):
        return NarrativeAnalysisResponse(
            translation_instructions=validated.translation_instructions,
            chapter_summary=validated.chapter_summary,
            glossary_candidates=tuple(_glossary_candidate(item) for item in validated.glossary_candidates),
            context_facts=tuple(_quoted_context_fact(item, index)
                                for index, item in enumerate(validated.context_facts, start=1)),
            scenes=tuple(_quoted_scene(item) for item in validated.scenes),
        )
    if isinstance(validated, PedagogicalAnalysisSchema):
        return PedagogicalAnalysisResponse(
            treatment_plan=tuple(_plan_item(item) for item in validated.treatment_plan),
            before_you_read=tuple(_before_you_read(item) for item in validated.before_you_read),
            difficulties=tuple(_quoted_difficulty(item) for item in validated.difficulties),
            before_you_read_evidence=tuple(HelpEvidenceResponse(**item.model_dump())
                                           for item in validated.before_you_read_evidence),
            reader_chapter_summary=getattr(validated, "reader_chapter_summary", None),
        )
    if isinstance(validated, ChapterAnalysisSchema):
        return _chapter_analysis(validated)
    if isinstance(validated, TranslationResultSchema):
        return _translation_result(validated)
    raise LLMPayloadError(f"нет преобразования для схемы {type(validated).__name__}")


def _chapter_analysis(schema: ChapterAnalysisSchema) -> ChapterAnalysisResponse:
    """Chapter analysis DTO."""
    raw_content_plan = getattr(schema, 'content_plan', None)
    if isinstance(raw_content_plan, QuotedContentPlanSchema):
        content_plan = _quoted_content_plan(raw_content_plan)
    elif isinstance(schema, (ChapterAnalysisV2Schema, ChapterAnalysisV3Schema)):
        content_plan = _content_plan(schema.content_plan)
    else:
        content_plan = None
    return ChapterAnalysisResponse(
        content_plan=content_plan,
        translation_instructions=schema.translation_instructions,
        chapter_summary=schema.chapter_summary,
        glossary_candidates=tuple(
            _glossary_candidate(item) for item in schema.glossary_candidates
        ),
        treatment_plan=tuple(_plan_item(item) for item in schema.treatment_plan),
        before_you_read=tuple(_before_you_read(item) for item in schema.before_you_read),
    )


def _glossary_candidate(schema: GlossaryCandidateSchema) -> GlossaryCandidateResponse:
    """Glossary candidate DTO."""
    return GlossaryCandidateResponse(
        source_text=schema.source_text,
        type=schema.type,
        suggested_translation=schema.suggested_translation,
        confidence=schema.confidence,
        model_flagged_review=schema.model_flagged_review,
        note=(schema.note or "").strip(),
        description=schema.description,
        name_translation_assessment=(
            NameTranslationAssessment(
                applied_method=schema.name_translation_assessment.applied_method,
                eligible_without_review=schema.name_translation_assessment.eligible_without_review,
                review_reasons=tuple(schema.name_translation_assessment.review_reasons),
                rationale=schema.name_translation_assessment.rationale,
                opaque_name=schema.name_translation_assessment.opaque_name,
            )
            if isinstance(schema, GlossaryCandidateWithNameAssessmentSchema)
            and schema.name_translation_assessment is not None else None
        ),
    )


def _plan_item(schema: TreatmentPlanItemSchema) -> TreatmentPlanItemResponse:
    """Treatment plan item DTO."""
    return TreatmentPlanItemResponse(
        source_block_id=schema.source_block_id,
        treatment=BlockTreatment(schema.treatment),
        segments=tuple(
            SegmentTreatmentResponse(item.index, BlockTreatment(item.treatment))
            for item in schema.segments
        ),
    )


def _before_you_read(schema: BeforeYouReadEntrySchema) -> BeforeYouReadEntryResponse:
    """Before You Read material DTO."""
    return BeforeYouReadEntryResponse(
        expression=schema.expression, explanation=schema.explanation
    )


def _translation_result(schema: TranslationResultSchema) -> TranslationResultResponse:
    """Block group translation result DTO."""
    return TranslationResultResponse(
        pronunciation_candidates=tuple(_pronunciation_candidate(item)
            for item in getattr(schema, 'pronunciation_candidates', ())),
        content_evidence=tuple(HelpEvidenceResponse(**e.model_dump()) for e in getattr(schema, 'content_evidence', ())),
        fragment_assistances=tuple(FragmentAssistanceResponse(**item.model_dump()) for item in schema.fragment_assistances) if isinstance(schema, TranslationResultV4Schema) else (),
        blocks=tuple(_block_result(item) for item in schema.blocks),
        language_notes=tuple(_language_note(item) for item in schema.language_notes),
    )


def _block_result(schema: BlockResultSchema) -> BlockResultResponse:
    """Single block result DTO."""
    return BlockResultResponse(
        source_block_id=schema.source_block_id,
        treatment=BlockTreatment(schema.treatment),
        translated_text=schema.translated_text or None,
        glossary_hints=tuple(_glossary_hint(item) for item in schema.glossary_hints),
        segments=tuple(
            SegmentTranslationResponse(item.index, item.translated_text)
            for item in schema.segments
            if item.translated_text and item.translated_text.strip()
        ),
    )


def _glossary_hint(schema: GlossaryHintSchema) -> GlossaryHintResponse:
    """Glossary hint DTO."""
    return GlossaryHintResponse(
        original=schema.original, translation=schema.translation, note=schema.note or None
    )


def _language_note(schema: LanguageNoteSchema) -> LanguageNoteResponse:
    """Language note DTO."""
    return LanguageNoteResponse(
        source_block_id=schema.source_block_id,
        original_excerpt=schema.original_excerpt,
        note=schema.note,
        translated_excerpt=schema.translated_excerpt or None,
    )


def _format_loc(loc: tuple[int | str, ...]) -> str:
    """Formats a Pydantic error location tuple into dot/bracket path notation."""
    parts: list[str] = []
    for segment in loc:
        if isinstance(segment, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{segment}]"
            else:
                parts.append(f"[{segment}]")
        else:
            parts.append(str(segment))
    return ".".join(parts)


#: Static privacy-safe hints mapped by exact message for internal contract errors in `parse_payload()`.
#: Only static messages without book text, raw model output, or `source_block_id` belong here.
_STATIC_CONTRACT_ERROR_HINTS: Mapping[str, str] = {
    message: message
    for message in (
        # correction_dto.py
        "исправление не привязано к блоку",
        "исправленный перевод должен быть непустым текстом или null",
        "неверный тип исправленной словарной подсказки",
        "исправленная заметка относится к чужому блоку",
        "неверный перевод сегмента",
        "для блока с переводами сегментов полный перевод блока недопустим",
        "частичное предложение исправления должно быть материализовано до проверки режима",
        "нетекстовый блок не допускает перевода и подсказок",
        "режим блока не допускает языковых заметок",
        "неверный тип исправления блока",
        "ответ исправления содержит повторяющиеся блоки",
        "ответ исправления должен содержать ровно все переданные блоки",
        "неверный путь доказательства исправления",
        "доказательство указывает на защищённое поле",
        "путь доказательства не является читательским полем",
        "цитата текущего результата пуста",
        "неверное свидетельство отсутствия",
        "не указано, какой смысл отсутствует",
        "неполное основание исправления",
        "предложение исправления требует основания",
        "неверный ответ предложения исправлений",
        "неполный вердикт проверки кандидата",
        "неверный вердикт кандидата",
        "проверка должна покрывать ровно переданные предложения",
        # llm_dto.py (static messages without book text or block IDs)
        "исходный текст кандидата глоссария пуст",
        "индекс сегмента начинается с 1",
        "элемент плана обработки не привязан к блоку",
        "выражение материала Before You Read пусто",
        "инструкции перевода главы пусты",
        "сводка событий главы пуста",
        "исходное выражение словарной подсказки пусто",
        "результат обработки не привязан к блоку",
        "языковая заметка не привязана к блоку",
        "свидетельство требует аспект, индекс и непустое тело",
        "неизвестный канал помощи",
        "контекстные факты требуют версию 3",
        "неизвестная версия содержательного плана",
        "повторяющийся идентификатор трудности",
        "цитата требует видимый блок и непустой текст",
        "смещение цитаты должно быть целым числом",
        "неверные идентификаторы помощи",
    )
}


#: Static privacy-safe hints mapped by suffix for known `value_error` schema validators.
_STATIC_VALUE_ERROR_HINTS: tuple[tuple[str, str], ...] = (
    (
        "нельзя одновременно заполнять translated_text и segments: "
        "для блока без меток сегментов верни перевод в translated_text и segments: []; "
        "для блока с метками сегментов верни translated_text: null и заполни segments",
        "нельзя одновременно заполнять translated_text и segments: "
        "для блока без меток сегментов верни перевод в translated_text и segments: []; "
        "для блока с метками сегментов верни translated_text: null и заполни segments",
    ),
    (
        "с переводами сегментов полный перевод блока недопустим",
        "для блока с переводами сегментов полный перевод блока недопустим",
    ),
    (
        "обязателен полный перевод",
        "для выбранного режима блока обязателен полный перевод",
    ),
    (
        "полный перевод недопустим",
        "для выбранного режима блока полный перевод недопустим",
    ),
    (
        "обязательны словарные подсказки",
        "для выбранного режима блока обязательны словарные подсказки",
    ),
    (
        "словарные подсказки недопустимы",
        "для выбранного режима блока словарные подсказки недопустимы",
    ),
    (
        "пустой перевод сегмента",
        "перевод сегмента не может быть пустым",
    ),
    (
        "для вердикта needs_human нужна непустая причина",
        "для вердикта needs_human нужна непустая причина",
    ),
    (
        "два слота допустимы только для цельной одежды",
        'два слота допустимы только для цельной одежды ["upper", "lower"]; для остальных признаков указывай 0 или 1 слот',
    ),
    (
        "отсутствие признака должно указывать слот",
        'отсутствие признака должно указывать слот: при operation="clear" заполни slots',
    ),
    (
        "подтверждённый признак должен ссылаться на факты",
        'подтверждённый признак должен ссылаться на факты: при origin="source_fact" заполни fact_ids и укажи assumption_ru=null',
    ),
    (
        "для допущения требуется пояснение без ссылок на факты",
        'для допущения требуется пояснение без ссылок на факты: при origin="design_assumption" верни fact_ids=[] и непустой assumption_ru',
    ),
)


def _static_value_error_hint(raw_message: str) -> str | None:
    """Map known schema `ValueError` messages to static privacy-safe hints, or `None`."""
    for suffix, safe_hint in _STATIC_VALUE_ERROR_HINTS:
        if raw_message.endswith(suffix):
            return safe_hint
    return None


def _schema_hints(error: ValidationError) -> list[str]:
    """Collect up to 5 unique schema hints without parentheses or raw model input."""
    hints: list[str] = []
    seen: set[str] = set()
    for item in error.errors(include_input=False, include_context=True):
        err_type = str(item["type"])
        ctx = item.get("ctx") or {}
        path = _format_loc(item["loc"])
        prefix = f"{path}: " if path else ""
        hint: str | None = None
        if err_type in {"enum", "literal_error"}:
            expected = ctx.get("expected")
            if expected:
                safe_expected = str(expected).replace("(", "[").replace(")", "]")
                hint = f"{prefix}допустимые значения — {safe_expected}"
        elif err_type in {"too_short", "list_too_short"}:
            min_length = ctx.get("min_length", 1)
            hint = f"{prefix}список не может быть пустым, минимум {min_length}"
        elif err_type == "string_too_short":
            min_length = ctx.get("min_length", 1)
            hint = f"{prefix}строка не может быть пустой, минимум {min_length}"
        elif err_type == "string_too_long":
            max_length = ctx.get("max_length")
            if max_length is not None:
                hint = f"{prefix}строка слишком длинная, максимум {max_length} символов"
        elif err_type in {"too_long", "list_too_long"}:
            max_length = ctx.get("max_length")
            if max_length is not None:
                hint = f"{prefix}слишком много элементов, максимум {max_length}"
        elif err_type == "string_pattern_mismatch":
            if ctx.get("pattern") == r"\S":
                hint = f"{prefix}строка не может быть пустой"
        elif err_type == "greater_than_equal":
            if path.endswith(".index") and (".segments[" in path or path.startswith("segments[")):
                hint = (
                    f"{prefix}номер сегмента начинается с 1 и равен M из метки [bN.M]; "
                    "не используй 0 и не перенумеровывай пропущенные сегменты"
                )
            else:
                ge = ctx.get("ge", 1)
                hint = f"{prefix}значение должно быть не меньше {ge}"
        elif err_type == "greater_than":
            gt = ctx.get("gt", 0)
            hint = f"{prefix}значение должно быть больше {gt}"
        elif err_type == "value_error":
            static_hint = _static_value_error_hint(str(item.get("msg", "")))
            if static_hint is not None:
                hint = f"{prefix}{static_hint}"
        if hint is None:
            continue
        hint = hint.replace("(", "[").replace(")", "]")
        if hint in seen:
            continue
        seen.add(hint)
        hints.append(hint)
        if len(hints) == 5:
            break
    return hints


def _format_error(
    kind: LLMResponseKind, *, error: ValidationError, truncated: bool
) -> str:
    """Parsing error message explaining schema validation failures.

    Token limit truncation is explicitly stated: otherwise it appears as random syntax
    corruption, whereas resolution requires a larger token budget rather than identical retries.
    """
    entries: list[str] = []
    seen: set[str] = set()
    for item in error.errors(include_input=False, include_context=False):
        path = _format_loc(item["loc"])
        entry = f"{path}: {item['type']}" if path else str(item["type"])
        if entry in seen:
            continue
        seen.add(entry)
        entries.append(entry)
        if len(entries) == 10:
            break
    violations = ", ".join(entries)
    reason = "обрыв ответа по лимиту токенов" if truncated else "ответ не оборван"
    hints = _schema_hints(error)
    if hints:
        return (
            f"ответ модели ({kind.value}) не соответствует схеме: "
            f"{error.error_count()} нарушений ({violations}); "
            f"подсказки схемы: {'; '.join(hints)}; {reason}"
        )
    return (
        f"ответ модели ({kind.value}) не соответствует схеме: "
        f"{error.error_count()} нарушений ({violations}); {reason}"
    )


__all__ = ["SCHEMAS", "parse_payload", "schema_for"]


def _content_plan(schema) -> ContentPlanResponse:
    difficulties = []
    for d in schema.difficulties:
        anchors = []
        for a in d.anchors:
            start = a.start
            end = a.end if schema.version == 3 or a.end - a.start == len(a.quote) else a.start + len(a.quote)
            anchors.append(SourceAnchor(block_id=a.block_id, start=start, end=end, quote=a.quote))
        difficulties.append(
            Difficulty(
                id=d.id,
                owner_block_id=d.owner_block_id,
                kind=d.kind,
                priority=d.priority,
                help_kind=d.help_kind,
                anchors=tuple(anchors),
                required_points=tuple(RequiredPoint(**p.model_dump()) for p in d.required_points),
            )
        )
    return ContentPlanResponse(
        version=schema.version,
        profile=schema.profile,
        difficulties=tuple(difficulties),
        before_you_read_evidence=tuple(HelpEvidenceResponse(**e.model_dump()) for e in getattr(schema, 'before_you_read_evidence', ())),
        context_facts=tuple(ContextFact(id=fact.id, kind=fact.kind,
            anchors=tuple(SourceAnchor(**anchor.model_dump()) for anchor in fact.anchors),
            subject_anchor=SourceAnchor(**fact.subject_anchor.model_dump()), value=fact.value, certainty=fact.certainty)
            for fact in getattr(schema, 'context_facts', ())),
    )


def _quoted_content_plan(schema: QuotedContentPlanSchema) -> QuotedContentPlanResponse:
    """Preserve v5 quotes without inventing source coordinates at the adapter boundary."""
    return QuotedContentPlanResponse(
        version=schema.version,
        profile=schema.profile,
        difficulties=tuple(_quoted_difficulty(item) for item in schema.difficulties),
        before_you_read_evidence=tuple(HelpEvidenceResponse(**item.model_dump())
                                       for item in getattr(schema, 'before_you_read_evidence', ())),
        context_facts=tuple(_quoted_context_fact(item, index)
                            for index, item in enumerate(schema.context_facts, start=1)),
    )


def _quoted_difficulty(schema: QuotedDifficultySchema) -> QuotedDifficultyResponse:
    return QuotedDifficultyResponse(
        id=schema.id,
        anchors=tuple(QuotedSourceAnchorResponse(**anchor.model_dump()) for anchor in schema.anchors),
        owner_block_id=schema.owner_block_id,
        kind=schema.kind,
        priority=schema.priority,
        help_kind=schema.help_kind,
        required_points=tuple(RequiredPoint(**point.model_dump()) for point in schema.required_points),
    )


def _quoted_context_fact(schema: QuotedContextFactSchema, index: int) -> QuotedContextFactResponse:
    return QuotedContextFactResponse(
        id=schema.id.strip() or f"cf-{index}",
        kind=schema.kind,
        anchors=tuple(QuotedSourceAnchorResponse(**anchor.model_dump()) for anchor in schema.anchors),
        subject_anchor=QuotedSourceAnchorResponse(**schema.subject_anchor.model_dump()),
        value=schema.value,
        certainty=schema.certainty,
        joint=schema.joint,
    )


def _quoted_scene(schema: QuotedSceneSchema) -> QuotedSceneResponse:
    return QuotedSceneResponse(
        start_block_id=schema.start_block_id,
        end_block_id=schema.end_block_id,
        summary=schema.summary,
        location=schema.location,
        participants=tuple(schema.participants),
        visual_facts=tuple(QuotedSceneVisualFactResponse(
            anchor=QuotedSourceAnchorResponse(**item.anchor.model_dump()),
            subject=item.subject,
            detail=item.detail,
        ) for item in schema.visual_facts),
        visual_assumptions=tuple(schema.visual_assumptions),
        continues_previous_scene=schema.continues_previous_scene,
    )
