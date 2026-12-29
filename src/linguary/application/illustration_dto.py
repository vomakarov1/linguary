"""Pure stdlib application DTOs for the 7 illustration LLM operations (`P2.T2`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from linguary.domain.illustration_appearance import AgeBand, FormFamily, VisualSlot


@dataclass(frozen=True, slots=True)
class IllustrationMentionDTO:
    mention_id: str
    name: str
    entity_kind: str  # "person" | "location"
    alias_of_hint: str | None
    quote_block_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class IllustrationFactDTO:
    fact_id: str
    subject_mention_id: str
    temporal_scope: str  # "permanent" | "episodic" | "state_change"
    back_applicable: bool
    reveals_future_spoiler: bool
    description_ru: str
    description_en: str
    quote_block_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class IllustrationExtractResponse:
    mentions: tuple[IllustrationMentionDTO, ...] = ()
    facts: tuple[IllustrationFactDTO, ...] = ()
    covered_source_unit_ids: tuple[str, ...] = ()
    complete: bool = True
    contract_version: int = 1


@dataclass(frozen=True, slots=True)
class IllustrationAliasDecisionDTO:
    pair_id: str
    verdict: str  # "same_entity" | "different" | "unknown"
    evidence_fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IllustrationAliasResponse:
    decisions: tuple[IllustrationAliasDecisionDTO, ...] = ()
    contract_version: int = 1


@dataclass(frozen=True, slots=True)
class IllustrationDesignTraitDTO:
    trait: str
    description_ru: str
    description_en: str
    assumption_ru: str


@dataclass(frozen=True, slots=True)
class IllustrationDesignResponse:
    entity_id: str
    traits: tuple[IllustrationDesignTraitDTO, ...] = ()
    contract_version: int = 1


@dataclass(frozen=True, slots=True)
class IllustrationFactScopeResponse:
    event_id: str
    applicable_fact_ids: tuple[str, ...] = ()
    excluded_fact_ids: tuple[str, ...] = ()
    compact_description_ru: str = ""
    compact_description_en: str = ""
    assumptions_ru: tuple[str, ...] = ()
    complete: bool = True
    contract_version: int = 1


@dataclass(frozen=True, slots=True)
class IllustrationQuoteAnchorDTO:
    block_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class IllustrationCandidateEventDTO:
    event_id: str
    title_ru: str
    event_ru: str
    significance_ru: str
    event_kind: str
    quote_anchors: tuple[IllustrationQuoteAnchorDTO, ...] = ()
    insert_after_block_id: str | None = None
    participant_names: tuple[str, ...] = ()
    location_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IllustrationCandidatesResponse:
    scene_id: str
    events: tuple[IllustrationCandidateEventDTO, ...] = ()
    zero_reason_ru: str | None = None
    covered_source_unit_ids: tuple[str, ...] = ()
    complete: bool = True
    contract_version: int = 1


@dataclass(frozen=True, slots=True)
class IllustrationSelectionReasonDTO:
    candidate_id: str
    reason_ru: str


@dataclass(frozen=True, slots=True)
class IllustrationSelectionResponse:
    selected_candidate_ids: tuple[str, ...] = ()
    selection_reasons_ru: tuple[IllustrationSelectionReasonDTO, ...] = ()
    rejected_reasons_ru: tuple[IllustrationSelectionReasonDTO, ...] = ()
    zero_reason_ru: str | None = None
    contract_version: int = 1


@dataclass(frozen=True, slots=True)
class IllustrationPromptResponse:
    moment_id: str
    scene_composition_en: str
    used_fact_ids: tuple[str, ...] = ()
    used_design_keys: tuple[str, ...] = ()
    assumptions_ru: tuple[str, ...] = ()
    depicted_entity_ids: tuple[str, ...] | None = None
    contract_version: int = 1


@dataclass(frozen=True, slots=True)
class TextEvidenceDTO:
    """A verbatim quote and the one-based occurrence of the evidence inside it."""

    block_id: str
    quote: str
    evidence_text: str
    evidence_occurrence: int


@dataclass(frozen=True, slots=True)
class IllustrationFormEvidenceDTO:
    family: FormFamily | None
    form_class_en: str
    age_band: AgeBand | None
    evidence: TextEvidenceDTO


@dataclass(frozen=True, slots=True)
class IllustrationMentionV2DTO:
    mention_id: str
    name: str
    entity_kind: Literal["person", "location"]
    alias_of_hint: str | None
    evidence: TextEvidenceDTO
    form: IllustrationFormEvidenceDTO | None


@dataclass(frozen=True, slots=True)
class IllustrationFactV2DTO:
    fact_id: str
    subject_mention_id: str
    temporal_scope: Literal["permanent", "episodic", "state_change"]
    description_ru: str
    description_en: str
    slots: tuple[VisualSlot, ...]
    operation: Literal["set", "clear"]
    evidence: TextEvidenceDTO


@dataclass(frozen=True, slots=True)
class IllustrationExtractV2Response:
    mentions: tuple[IllustrationMentionV2DTO, ...]
    facts: tuple[IllustrationFactV2DTO, ...]
    covered_source_unit_ids: tuple[str, ...]
    complete: bool
    contract_version: Literal[2] = 2


@dataclass(frozen=True, slots=True)
class IllustrationVisualPartDTO:
    slots: tuple[VisualSlot, ...]
    description_en: str
    origin: Literal["source_fact", "design_assumption"]
    fact_ids: tuple[str, ...]
    assumption_ru: str | None


@dataclass(frozen=True, slots=True)
class IllustrationDesignV2Response:
    form_key: str
    parts: tuple[IllustrationVisualPartDTO, ...]
    contract_version: Literal[2] = 2


@dataclass(frozen=True, slots=True)
class IllustrationDesignBatchItemDTO:
    card_id: str
    form_key: str
    parts: tuple[IllustrationVisualPartDTO, ...]


@dataclass(frozen=True, slots=True)
class IllustrationDesignBatchV2Response:
    cards: tuple[IllustrationDesignBatchItemDTO, ...]
    contract_version: Literal[3] = 3


@dataclass(frozen=True, slots=True)
class IllustrationCandidateEventV2DTO:
    event_id: str
    title_ru: str
    event_ru: str
    significance_ru: str
    event_kind: str
    action: TextEvidenceDTO
    participants: tuple[TextEvidenceDTO, ...]
    location_names: tuple[str, ...]
    insert_after_block_id: str | None


@dataclass(frozen=True, slots=True)
class IllustrationCandidatesV2Response:
    scene_id: str
    events: tuple[IllustrationCandidateEventV2DTO, ...]
    zero_reason_ru: str | None
    covered_source_unit_ids: tuple[str, ...]
    complete: bool
    contract_version: Literal[2] = 2


@dataclass(frozen=True, slots=True)
class IllustrationFactScopeV2Response:
    event_id: str
    applicable_fact_ids: tuple[str, ...]
    excluded_fact_ids: tuple[str, ...]
    complete: bool
    contract_version: Literal[2] = 2


@dataclass(frozen=True, slots=True)
class IllustrationPromptV2Response:
    action_en: str
    staging_en: str
    setting_en: str
    camera_en: str
    lighting_en: str
    caption_en: str = ""
    contract_version: Literal[2] = 2


__all__ = [
    "AgeBand",
    "FormFamily",
    "IllustrationAliasDecisionDTO",
    "IllustrationAliasResponse",
    "IllustrationCandidateEventDTO",
    "IllustrationCandidateEventV2DTO",
    "IllustrationCandidatesResponse",
    "IllustrationCandidatesV2Response",
    "IllustrationDesignBatchItemDTO",
    "IllustrationDesignBatchV2Response",
    "IllustrationDesignResponse",
    "IllustrationDesignTraitDTO",
    "IllustrationDesignV2Response",
    "IllustrationExtractResponse",
    "IllustrationExtractV2Response",
    "IllustrationFactDTO",
    "IllustrationFactScopeResponse",
    "IllustrationFactScopeV2Response",
    "IllustrationFactV2DTO",
    "IllustrationFormEvidenceDTO",
    "IllustrationMentionDTO",
    "IllustrationMentionV2DTO",
    "IllustrationPromptResponse",
    "IllustrationPromptV2Response",
    "IllustrationQuoteAnchorDTO",
    "IllustrationSelectionReasonDTO",
    "IllustrationSelectionResponse",
    "IllustrationVisualPartDTO",
    "TextEvidenceDTO",
    "VisualSlot",
]
