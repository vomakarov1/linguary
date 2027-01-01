"""Flat strict Pydantic schemas for the 7 illustration LLM operations (`P2.T2`).

Every schema enforces `extra="forbid"` and `strict=True`, avoids `str_strip_whitespace=True`
(preserving exact verbatim quotes), rejects JSON booleans on `contract_version: Literal[1]`,
forbids free `dict[str, str]`, and avoids `$ref` sibling keywords so `strict_json_schema()`
produces valid OpenAI strict structured output schemas.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from linguary.application.illustration_dto import (
    AgeBand,
    FormFamily,
    IllustrationAliasDecisionDTO,
    IllustrationAliasResponse,
    IllustrationCandidateEventDTO,
    IllustrationCandidateEventV2DTO,
    IllustrationCandidatesResponse,
    IllustrationCandidatesV2Response,
    IllustrationDesignBatchItemDTO,
    IllustrationDesignBatchV2Response,
    IllustrationDesignResponse,
    IllustrationDesignTraitDTO,
    IllustrationDesignV2Response,
    IllustrationExtractResponse,
    IllustrationExtractV2Response,
    IllustrationFactDTO,
    IllustrationFactScopeResponse,
    IllustrationFactScopeV2Response,
    IllustrationFactV2DTO,
    IllustrationFormEvidenceDTO,
    IllustrationMentionDTO,
    IllustrationMentionV2DTO,
    IllustrationPromptResponse,
    IllustrationPromptV2Response,
    IllustrationQuoteAnchorDTO,
    IllustrationSelectionReasonDTO,
    IllustrationSelectionResponse,
    IllustrationVisualPartDTO,
    TextEvidenceDTO,
    VisualSlot,
)

_MAX_STR = 4000
_MAX_COMPACT_DESC = 600
_MAX_QUOTE = 2000
_MAX_LIST = 32
_MAX_V2_EXTRACT_ITEMS = 96
_MAX_COVERED_IDS = 256
_MAX_PROMPT_USED_FACT_IDS = 128
_MAX_ANCHORS = 16
_MAX_ALIAS_PAIRS = 64
_MAX_SELECTION_REJECTED = 64
_MAX_DESIGN_BATCH_CARDS = 8


class _IllustrationStrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _VersionedIllustrationBase(_IllustrationStrictBase):
    contract_version: Literal[1] = 1

    @field_validator("contract_version", mode="before")
    @classmethod
    def _reject_bool_contract_version(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("contract_version не может быть логическим значением")
        return value


class IllustrationMentionSchema(_IllustrationStrictBase):
    mention_id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=400)
    entity_kind: Literal["person", "location"]
    alias_of_hint: str | None = Field(default=None, max_length=400)
    quote_block_id: str = Field(min_length=1, max_length=200)
    quote: str = Field(min_length=1, max_length=_MAX_QUOTE)


class IllustrationFactSchema(_IllustrationStrictBase):
    fact_id: str = Field(min_length=1, max_length=200)
    subject_mention_id: str = Field(min_length=1, max_length=200)
    temporal_scope: Literal["permanent", "episodic", "state_change"]
    back_applicable: bool
    reveals_future_spoiler: bool
    description_ru: str = Field(min_length=1, max_length=_MAX_STR)
    description_en: str = Field(min_length=1, max_length=_MAX_STR)
    quote_block_id: str = Field(min_length=1, max_length=200)
    quote: str = Field(min_length=1, max_length=_MAX_QUOTE)


class IllustrationExtractSchema(_VersionedIllustrationBase):
    mentions: list[IllustrationMentionSchema] = Field(max_length=_MAX_LIST)
    facts: list[IllustrationFactSchema] = Field(max_length=_MAX_LIST)
    covered_source_unit_ids: list[str] = Field(max_length=_MAX_COVERED_IDS)
    complete: bool

    @field_validator("covered_source_unit_ids")
    @classmethod
    def _check_unit_ids(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > 200 for item in value):
            raise ValueError("некорректный идентификатор исходного фрагмента")
        return value

    def to_dto(self) -> IllustrationExtractResponse:
        return IllustrationExtractResponse(
            mentions=tuple(
                IllustrationMentionDTO(
                    mention_id=m.mention_id,
                    name=m.name,
                    entity_kind=m.entity_kind,
                    alias_of_hint=m.alias_of_hint,
                    quote_block_id=m.quote_block_id,
                    quote=m.quote,
                )
                for m in self.mentions
            ),
            facts=tuple(
                IllustrationFactDTO(
                    fact_id=f.fact_id,
                    subject_mention_id=f.subject_mention_id,
                    temporal_scope=f.temporal_scope,
                    back_applicable=f.back_applicable,
                    reveals_future_spoiler=f.reveals_future_spoiler,
                    description_ru=f.description_ru,
                    description_en=f.description_en,
                    quote_block_id=f.quote_block_id,
                    quote=f.quote,
                )
                for f in self.facts
            ),
            covered_source_unit_ids=tuple(self.covered_source_unit_ids),
            complete=self.complete,
            contract_version=self.contract_version,
        )


class IllustrationAliasDecisionSchema(_IllustrationStrictBase):
    pair_id: str = Field(min_length=1, max_length=200)
    verdict: Literal["same_entity", "different", "unknown"]
    evidence_fact_ids: list[str] = Field(max_length=_MAX_LIST)

    @field_validator("evidence_fact_ids")
    @classmethod
    def _check_evidence_ids(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > 200 for item in value):
            raise ValueError("некорректный идентификатор факта")
        return value


class IllustrationAliasSchema(_VersionedIllustrationBase):
    decisions: list[IllustrationAliasDecisionSchema] = Field(max_length=_MAX_ALIAS_PAIRS)

    def to_dto(self) -> IllustrationAliasResponse:
        return IllustrationAliasResponse(
            decisions=tuple(
                IllustrationAliasDecisionDTO(
                    pair_id=d.pair_id,
                    verdict=d.verdict,
                    evidence_fact_ids=tuple(d.evidence_fact_ids),
                )
                for d in self.decisions
            ),
            contract_version=self.contract_version,
        )


class IllustrationDesignTraitSchema(_IllustrationStrictBase):
    trait: Literal[
        "hair",
        "eyes",
        "build",
        "age_appearance",
        "attire_default",
        "distinctive_mark",
        "palette_value",
        "architecture",
        "atmosphere",
    ]
    description_ru: str = Field(min_length=1, max_length=_MAX_STR)
    description_en: str = Field(min_length=1, max_length=_MAX_STR)
    assumption_ru: str = Field(default="", max_length=_MAX_STR)


class IllustrationDesignSchema(_VersionedIllustrationBase):
    entity_id: str = Field(min_length=1, max_length=200)
    traits: list[IllustrationDesignTraitSchema] = Field(max_length=_MAX_LIST)

    def to_dto(self) -> IllustrationDesignResponse:
        return IllustrationDesignResponse(
            entity_id=self.entity_id,
            traits=tuple(
                IllustrationDesignTraitDTO(
                    trait=t.trait,
                    description_ru=t.description_ru,
                    description_en=t.description_en,
                    assumption_ru=t.assumption_ru,
                )
                for t in self.traits
            ),
            contract_version=self.contract_version,
        )


class IllustrationFactScopeSchema(_VersionedIllustrationBase):
    event_id: str = Field(min_length=1, max_length=200)
    applicable_fact_ids: list[str] = Field(max_length=_MAX_LIST)
    excluded_fact_ids: list[str] = Field(max_length=_MAX_COVERED_IDS)
    compact_description_ru: str = Field(max_length=_MAX_COMPACT_DESC)
    compact_description_en: str = Field(max_length=_MAX_COMPACT_DESC)
    assumptions_ru: list[str] = Field(max_length=_MAX_LIST)
    complete: bool

    @field_validator("applicable_fact_ids", "excluded_fact_ids")
    @classmethod
    def _check_fact_ids(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > 200 for item in value):
            raise ValueError("некорректный идентификатор факта")
        return value

    @field_validator("assumptions_ru")
    @classmethod
    def _check_assumptions(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > _MAX_STR for item in value):
            raise ValueError("некорректное предположение")
        return value

    def to_dto(self) -> IllustrationFactScopeResponse:
        return IllustrationFactScopeResponse(
            event_id=self.event_id,
            applicable_fact_ids=tuple(self.applicable_fact_ids),
            excluded_fact_ids=tuple(self.excluded_fact_ids),
            compact_description_ru=self.compact_description_ru,
            compact_description_en=self.compact_description_en,
            assumptions_ru=tuple(self.assumptions_ru),
            complete=self.complete,
            contract_version=self.contract_version,
        )


class IllustrationQuoteAnchorSchema(_IllustrationStrictBase):
    block_id: str = Field(min_length=1, max_length=200)
    quote: str = Field(min_length=1, max_length=_MAX_QUOTE)


class IllustrationCandidateEventSchema(_IllustrationStrictBase):
    event_id: str = Field(min_length=1, max_length=200)
    title_ru: str = Field(min_length=1, max_length=400)
    event_ru: str = Field(min_length=1, max_length=_MAX_STR)
    significance_ru: str = Field(min_length=1, max_length=_MAX_STR)
    event_kind: str = Field(min_length=1, max_length=200)
    quote_anchors: list[IllustrationQuoteAnchorSchema] = Field(
        min_length=1,
        max_length=_MAX_ANCHORS,
        description="Непустой список (≥1) дословных цитат {block_id, quote} из переданных блоков.",
    )
    insert_after_block_id: str | None = Field(default=None, max_length=200)
    participant_names: list[str] = Field(
        max_length=_MAX_LIST,
        description=(
            "Только персонажи, видимые в кадре, на языке оригинала "
            "(при совпадении — точные имена из known_characters)."
        ),
    )
    location_names: list[str] = Field(
        max_length=_MAX_LIST,
        description=(
            "Место действия на языке оригинала "
            "(при совпадении — точные имена из known_locations, без перевода)."
        ),
    )

    @field_validator("participant_names", "location_names")
    @classmethod
    def _check_names(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > 400 for item in value):
            raise ValueError("некорректное имя участника или места")
        return value


class IllustrationCandidatesSchema(_VersionedIllustrationBase):
    scene_id: str = Field(min_length=1, max_length=200)
    events: list[IllustrationCandidateEventSchema] = Field(max_length=_MAX_LIST)
    zero_reason_ru: str | None = Field(default=None, max_length=_MAX_STR)
    covered_source_unit_ids: list[str] = Field(max_length=_MAX_COVERED_IDS)
    complete: bool

    @field_validator("covered_source_unit_ids")
    @classmethod
    def _check_covered(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > 200 for item in value):
            raise ValueError("некорректный идентификатор исходного фрагмента")
        return value

    def to_dto(self) -> IllustrationCandidatesResponse:
        return IllustrationCandidatesResponse(
            scene_id=self.scene_id,
            events=tuple(
                IllustrationCandidateEventDTO(
                    event_id=e.event_id,
                    title_ru=e.title_ru,
                    event_ru=e.event_ru,
                    significance_ru=e.significance_ru,
                    event_kind=e.event_kind,
                    quote_anchors=tuple(
                        IllustrationQuoteAnchorDTO(block_id=a.block_id, quote=a.quote)
                        for a in e.quote_anchors
                    ),
                    insert_after_block_id=e.insert_after_block_id,
                    participant_names=tuple(e.participant_names),
                    location_names=tuple(e.location_names),
                )
                for e in self.events
            ),
            zero_reason_ru=self.zero_reason_ru,
            covered_source_unit_ids=tuple(self.covered_source_unit_ids),
            complete=self.complete,
            contract_version=self.contract_version,
        )


class IllustrationSelectionReasonSchema(_IllustrationStrictBase):
    candidate_id: str = Field(min_length=1, max_length=200)
    reason_ru: str = Field(min_length=1, max_length=_MAX_STR)


class IllustrationSelectionSchema(_VersionedIllustrationBase):
    selected_candidate_ids: list[str] = Field(
        max_length=_MAX_LIST,
        description="Уникальные candidate_id из candidates, не более group_cap.",
    )
    selection_reasons_ru: list[IllustrationSelectionReasonSchema] = Field(
        max_length=_MAX_LIST,
        description=(
            "По одному {candidate_id, reason_ru} для каждого элемента "
            "selected_candidate_ids; [] если selected_candidate_ids пуст."
        ),
    )
    rejected_reasons_ru: list[IllustrationSelectionReasonSchema] = Field(
        max_length=_MAX_SELECTION_REJECTED,
        description="Краткие причины отклонения невыбранных кандидатов {candidate_id, reason_ru} на русском.",
    )
    zero_reason_ru: str | None = Field(
        default=None,
        max_length=_MAX_STR,
        description="Причина на русском, если selected_candidate_ids пуст; иначе null.",
    )

    @field_validator("selected_candidate_ids")
    @classmethod
    def _check_selected_ids(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > 200 for item in value):
            raise ValueError("некорректный идентификатор кандидата")
        return value

    def to_dto(self) -> IllustrationSelectionResponse:
        return IllustrationSelectionResponse(
            selected_candidate_ids=tuple(self.selected_candidate_ids),
            selection_reasons_ru=tuple(
                IllustrationSelectionReasonDTO(candidate_id=r.candidate_id, reason_ru=r.reason_ru)
                for r in self.selection_reasons_ru
            ),
            rejected_reasons_ru=tuple(
                IllustrationSelectionReasonDTO(candidate_id=r.candidate_id, reason_ru=r.reason_ru)
                for r in self.rejected_reasons_ru
            ),
            zero_reason_ru=self.zero_reason_ru,
            contract_version=self.contract_version,
        )


class IllustrationPromptSchema(_VersionedIllustrationBase):
    moment_id: str = Field(min_length=1, max_length=200)
    scene_composition_en: str = Field(min_length=1, max_length=_MAX_STR)
    depicted_entity_ids: list[str] = Field(
        max_length=_MAX_LIST,
        description=(
            "Уникальные entity_id из characters и locations, изображённые в scene_composition_en "
            "(включая всех владельцев used_fact_ids и used_design_keys)."
        ),
    )
    used_fact_ids: list[str] = Field(max_length=_MAX_PROMPT_USED_FACT_IDS)
    used_design_keys: list[str] = Field(max_length=_MAX_LIST)
    assumptions_ru: list[str] = Field(max_length=_MAX_LIST)

    @field_validator("depicted_entity_ids", "used_fact_ids", "used_design_keys")
    @classmethod
    def _check_refs(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > 200 for item in value):
            raise ValueError("некорректная ссылка в промте")
        return value

    @field_validator("assumptions_ru")
    @classmethod
    def _check_prompt_assumptions(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > _MAX_STR for item in value):
            raise ValueError("некорректное предположение")
        return value

    def to_dto(self) -> IllustrationPromptResponse:
        return IllustrationPromptResponse(
            moment_id=self.moment_id,
            scene_composition_en=self.scene_composition_en,
            used_fact_ids=tuple(self.used_fact_ids),
            used_design_keys=tuple(self.used_design_keys),
            assumptions_ru=tuple(self.assumptions_ru),
            depicted_entity_ids=tuple(self.depicted_entity_ids),
            contract_version=self.contract_version,
        )


_ID = Annotated[str, Field(min_length=1, max_length=200)]
_NAME = Annotated[str, Field(min_length=1, max_length=400)]
_TEXT = Annotated[str, Field(min_length=1, max_length=_MAX_STR)]
_COMPOSITION = Annotated[str, Field(max_length=_MAX_COMPACT_DESC, pattern=r"\S")]


class _IllustrationIntVersionBase(_IllustrationStrictBase):
    @field_validator("contract_version", mode="before", check_fields=False)
    @classmethod
    def _require_integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("contract_version должен быть целым числом")
        return value


class _IllustrationV2Base(_IllustrationIntVersionBase):
    contract_version: Literal[2]


class _TextEvidenceSchema(IllustrationQuoteAnchorSchema):
    evidence_text: str = Field(min_length=1, max_length=_MAX_QUOTE)
    evidence_occurrence: int = Field(ge=1)

    def to_dto(self) -> TextEvidenceDTO:
        return TextEvidenceDTO(self.block_id, self.quote, self.evidence_text, self.evidence_occurrence)


class _FormEvidenceSchema(_IllustrationStrictBase):
    family: FormFamily | None
    form_class_en: _ID
    age_band: AgeBand | None
    evidence: _TextEvidenceSchema

    def to_dto(self) -> IllustrationFormEvidenceDTO:
        return IllustrationFormEvidenceDTO(
            self.family, self.form_class_en, self.age_band, self.evidence.to_dto(),
        )


class _MentionV2Schema(_IllustrationStrictBase):
    mention_id: _ID
    name: _NAME
    entity_kind: Literal["person", "location"]
    alias_of_hint: _NAME | None
    evidence: _TextEvidenceSchema
    form: _FormEvidenceSchema | None

    def to_dto(self) -> IllustrationMentionV2DTO:
        return IllustrationMentionV2DTO(
            self.mention_id, self.name, self.entity_kind, self.alias_of_hint,
            self.evidence.to_dto(), self.form.to_dto() if self.form is not None else None,
        )


class _SlottedSchema(_IllustrationStrictBase):
    slots: list[VisualSlot] = Field(max_length=2)

    @field_validator("slots")
    @classmethod
    def _atomic_slots(cls, slots: list[VisualSlot]) -> list[VisualSlot]:
        if len(slots) == 2 and set(slots) != {"upper", "lower"}:
            raise ValueError("два слота допустимы только для цельной одежды")
        return slots


class _FactV2Schema(_SlottedSchema):
    fact_id: _ID
    subject_mention_id: _ID
    temporal_scope: Literal["permanent", "episodic", "state_change"]
    description_ru: _TEXT
    description_en: _TEXT
    operation: Literal["set", "clear"]
    evidence: _TextEvidenceSchema

    @model_validator(mode="after")
    def _clear_requires_slots(self) -> _FactV2Schema:
        if self.operation == "clear" and not self.slots:
            raise ValueError("отсутствие признака должно указывать слот")
        return self

    def to_dto(self) -> IllustrationFactV2DTO:
        return IllustrationFactV2DTO(
            self.fact_id, self.subject_mention_id, self.temporal_scope, self.description_ru,
            self.description_en, tuple(self.slots), self.operation, self.evidence.to_dto(),
        )


class IllustrationExtractV2Schema(_IllustrationV2Base):
    mentions: list[_MentionV2Schema] = Field(max_length=_MAX_V2_EXTRACT_ITEMS)
    facts: list[_FactV2Schema] = Field(max_length=_MAX_V2_EXTRACT_ITEMS)
    covered_source_unit_ids: list[_ID] = Field(max_length=_MAX_COVERED_IDS)
    complete: bool

    def to_dto(self) -> IllustrationExtractV2Response:
        return IllustrationExtractV2Response(
            tuple(item.to_dto() for item in self.mentions),
            tuple(item.to_dto() for item in self.facts),
            tuple(self.covered_source_unit_ids), self.complete,
        )


class _VisualPartSchema(_SlottedSchema):
    slots: list[VisualSlot] = Field(min_length=1, max_length=2)
    description_en: str = Field(max_length=120, pattern=r"\S")
    origin: Literal["source_fact", "design_assumption"]
    fact_ids: list[_ID] = Field(max_length=_MAX_LIST)
    assumption_ru: _COMPOSITION | None

    @model_validator(mode="after")
    def _check_origin(self) -> _VisualPartSchema:
        if self.origin == "source_fact":
            if not self.fact_ids or self.assumption_ru is not None:
                raise ValueError("подтверждённый признак должен ссылаться на факты")
        elif self.fact_ids or self.assumption_ru is None:
            raise ValueError("для допущения требуется пояснение без ссылок на факты")
        return self

    def to_dto(self) -> IllustrationVisualPartDTO:
        return IllustrationVisualPartDTO(
            tuple(self.slots), self.description_en, self.origin, tuple(self.fact_ids), self.assumption_ru,
        )


class IllustrationDesignV2Schema(_IllustrationV2Base):
    form_key: _ID
    parts: list[_VisualPartSchema] = Field(min_length=1, max_length=12)

    def to_dto(self) -> IllustrationDesignV2Response:
        return IllustrationDesignV2Response(self.form_key, tuple(part.to_dto() for part in self.parts))


class _DesignBatchCardSchema(_IllustrationStrictBase):
    card_id: _ID
    form_key: _ID
    parts: list[_VisualPartSchema] = Field(min_length=1, max_length=12)

    def to_dto(self) -> IllustrationDesignBatchItemDTO:
        return IllustrationDesignBatchItemDTO(self.card_id, self.form_key, tuple(p.to_dto() for p in self.parts))


class IllustrationDesignBatchV2Schema(_IllustrationIntVersionBase):
    contract_version: Literal[3]
    cards: list[_DesignBatchCardSchema] = Field(min_length=1, max_length=_MAX_DESIGN_BATCH_CARDS)

    def to_dto(self) -> IllustrationDesignBatchV2Response:
        return IllustrationDesignBatchV2Response(tuple(card.to_dto() for card in self.cards))


class _CandidateEventV2Schema(_IllustrationStrictBase):
    event_id: _ID
    title_ru: _NAME
    event_ru: _TEXT
    significance_ru: _TEXT
    event_kind: _ID
    action: _TextEvidenceSchema
    participants: list[_TextEvidenceSchema] = Field(max_length=_MAX_LIST)
    location_names: list[_NAME] = Field(max_length=_MAX_LIST)
    insert_after_block_id: _ID | None

    def to_dto(self) -> IllustrationCandidateEventV2DTO:
        return IllustrationCandidateEventV2DTO(
            self.event_id, self.title_ru, self.event_ru, self.significance_ru, self.event_kind,
            self.action.to_dto(), tuple(item.to_dto() for item in self.participants),
            tuple(self.location_names), self.insert_after_block_id,
        )


class IllustrationCandidatesV2Schema(_IllustrationV2Base):
    scene_id: _ID
    events: list[_CandidateEventV2Schema] = Field(max_length=_MAX_LIST)
    zero_reason_ru: _TEXT | None
    covered_source_unit_ids: list[_ID] = Field(max_length=_MAX_COVERED_IDS)
    complete: bool

    def to_dto(self) -> IllustrationCandidatesV2Response:
        return IllustrationCandidatesV2Response(
            self.scene_id, tuple(item.to_dto() for item in self.events), self.zero_reason_ru,
            tuple(self.covered_source_unit_ids), self.complete,
        )


class IllustrationFactScopeV2Schema(_IllustrationV2Base):
    event_id: _ID
    applicable_fact_ids: list[_ID] = Field(max_length=_MAX_LIST)
    excluded_fact_ids: list[_ID] = Field(max_length=_MAX_COVERED_IDS)
    complete: bool

    def to_dto(self) -> IllustrationFactScopeV2Response:
        return IllustrationFactScopeV2Response(
            self.event_id, tuple(self.applicable_fact_ids), tuple(self.excluded_fact_ids), self.complete,
        )


class IllustrationPromptV2Schema(_IllustrationV2Base):
    action_en: _COMPOSITION
    staging_en: _COMPOSITION
    setting_en: _COMPOSITION
    camera_en: _COMPOSITION
    lighting_en: _COMPOSITION
    caption_en: str = Field(min_length=1, max_length=90, pattern=r"\S")

    def to_dto(self) -> IllustrationPromptV2Response:
        return IllustrationPromptV2Response(
            self.action_en,
            self.staging_en,
            self.setting_en,
            self.camera_en,
            self.lighting_en,
            caption_en=self.caption_en,
        )


ILLUSTRATION_SCHEMA_CLASSES: tuple[type[BaseModel], ...] = (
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
)

__all__ = [
    "ILLUSTRATION_SCHEMA_CLASSES",
    "IllustrationAliasDecisionSchema",
    "IllustrationAliasSchema",
    "IllustrationCandidateEventSchema",
    "IllustrationCandidatesSchema",
    "IllustrationCandidatesV2Schema",
    "IllustrationDesignBatchV2Schema",
    "IllustrationDesignSchema",
    "IllustrationDesignTraitSchema",
    "IllustrationDesignV2Schema",
    "IllustrationExtractSchema",
    "IllustrationExtractV2Schema",
    "IllustrationFactSchema",
    "IllustrationFactScopeSchema",
    "IllustrationFactScopeV2Schema",
    "IllustrationMentionSchema",
    "IllustrationPromptSchema",
    "IllustrationPromptV2Schema",
    "IllustrationQuoteAnchorSchema",
    "IllustrationSelectionReasonSchema",
    "IllustrationSelectionSchema",
]
