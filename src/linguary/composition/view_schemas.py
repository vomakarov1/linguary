"""Shared Pydantic view DTOs and helpers consumed by both CLI and Web views.

Living in `composition` lets CLI and Web share identical serialization contracts
without importing each other or reaching directly into `adapters`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, Field

from linguary.application.illustration_view import (
    IllustrationAppearancePart,
    IllustrationRegistryView,
    IllustrationView,
)
from linguary.composition.system_facade import (
    DEFAULT_TIMEOUT_SECONDS,
    AppSettings,
    EpubCheckAvailability,
    proxy_secrets,
)

#: Hint when LLM is not configured (PRD § 23).
LLM_NOT_CONFIGURED_HINT = (
    "Укажите модель и ключ провайдера в файле настроек ~/.linguary/config.toml "
    "или в переменных окружения LINGUARY_LLM_MODEL и LINGUARY_LLM_API_KEY."
)

#: Hint when external EPUBCheck validator is unavailable (PRD § 20, § 21.6).
EPUBCHECK_HINT = (
    "Внешняя проверка EPUBCheck необязательна: без неё книга собирается и помечается "
    "как непроверенная. Чтобы включить проверку, установите Java и распакуйте EPUBCheck "
    "в ~/.linguary/epubcheck."
)


def block_anchor(block_id: str) -> str:
    """Block anchor must match the `id` in `partials/result_block.html`."""
    return f"block-{block_id.replace(':', '-').replace('/', '-')}"


def _format_source_url(book_id: str, block_id: str | None) -> str | None:
    if not block_id:
        return None
    return f"/books/{quote(book_id, safe='')}/result#{block_anchor(block_id)}"


class LLMConfigResponse(BaseModel):
    """LLM configuration status (PRD § 21.6, § 23).

    Provider key is omitted from response — only a flag indicating it is set.
    """

    is_ready: bool
    provider: str
    model: str | None = None
    analysis_model: str | None = None
    processing_model: str | None = None
    correction_model: str | None = None
    correction_review_model: str | None = None
    temperature: float | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    proxy_mode: Literal["auto", "direct", "custom"] = "auto"
    has_proxy_url: bool = False
    has_api_key: bool
    base_url: str
    max_attempts: int
    requests_per_minute: int | None = None
    hint: str | None = None

    @classmethod
    def of_settings(cls, settings: AppSettings) -> LLMConfigResponse:
        """Assembles LLM state from local configuration."""
        llm = settings.llm

        def public_text(value: str) -> str:
            key = (llm.api_key or "").strip()
            return (
                ""
                if (key and key in value)
                or any(secret in value for secret in proxy_secrets(llm.proxy_url))
                else value
            )

        return cls(
            is_ready=llm.is_ready,
            provider=public_text(llm.provider),
            model=public_text(llm.model) or None,
            analysis_model=public_text(llm.analysis_model) or None,
            processing_model=public_text(llm.processing_model) or None,
            correction_model=public_text(llm.correction_model) or None,
            correction_review_model=public_text(llm.correction_review_model) or None,
            temperature=llm.temperature,
            timeout_seconds=llm.timeout_seconds,
            proxy_mode=llm.proxy_mode,
            has_proxy_url=bool(llm.proxy_url),
            has_api_key=bool(llm.api_key and llm.api_key.strip()),
            base_url=public_text(llm.base_url),
            max_attempts=llm.max_attempts,
            requests_per_minute=llm.requests_per_minute,
            hint=None if llm.is_ready else LLM_NOT_CONFIGURED_HINT,
        )


class EpubCheckConfigResponse(BaseModel):
    """External EPUBCheck availability (PRD § 20, § 21.6)."""

    available: bool
    reason: str | None = None
    java_path: str | None = None
    jar_path: str | None = None
    hint: str | None = None

    @classmethod
    def of_availability(
        cls, availability: EpubCheckAvailability
    ) -> EpubCheckConfigResponse:
        """Assembles external validator state."""
        return cls(
            available=availability.available,
            reason=availability.reason,
            java_path=availability.java_path,
            jar_path=availability.jar_path,
            hint=None if availability.available else EPUBCHECK_HINT,
        )


class IllustrationSettingsResponse(BaseModel):
    enabled: bool
    max_per_chapter: int
    style: str
    model_reference: str | None
    model_prompts: str | None
    model_extract: str | None = None
    model_alias: str | None = None
    model_design: str | None = None
    model_candidates: str | None = None
    model_selection: str | None = None
    model_prompt: str | None = None


class IllustrationDefaultsHintResponse(BaseModel):
    provider_ready: bool
    default_model: str | None
    max_calls_per_generation: int


class IllustrationSourceProgressResponse(BaseModel):
    expected_chapters: int
    ready_chapters: int
    skipped_sections: int
    blocking_section_id: str | None


class IllustrationRegistryProgressResponse(BaseModel):
    state: str
    reason_code: str | None
    completed_scopes: int
    total_scopes: int | None
    entities: int
    facts: int


class IllustrationChapterHeaderResponse(BaseModel):
    section_id: str
    order: int
    title: str
    state: str
    reason_code: str | None
    moment_count: int | None
    source_url: str | None


class IllustrationPaginationResponse(BaseModel):
    offset: int
    limit: int
    total: int
    next_offset: int | None
    previous_offset: int | None


class IllustrationAnchorResponse(BaseModel):
    block_id: str
    start: int
    end: int
    quote: str


class IllustrationVisualPartSourceResponse(BaseModel):
    fact_id: str
    block_id: str | None = None
    start: int | None = None
    end: int | None = None
    quote: str | None = None
    position_key: str | None = None
    source_url: str | None = None


class IllustrationVisualPartResponse(BaseModel):
    slots: list[str]
    description_en: str
    origin: str
    fact_ids: list[str] = Field(default_factory=list)
    assumption_ru: str | None = None
    sources: list[IllustrationVisualPartSourceResponse] = Field(default_factory=list)


def _visual_parts_response(
    book_id: str,
    parts: Sequence[IllustrationAppearancePart],
) -> list[IllustrationVisualPartResponse]:
    return [
        IllustrationVisualPartResponse(
            slots=list(part.slots),
            description_en=part.description_en,
            origin=part.origin,
            fact_ids=list(part.fact_ids),
            assumption_ru=part.assumption_ru,
            sources=[
                IllustrationVisualPartSourceResponse(
                    fact_id=src.fact_id,
                    block_id=src.block_id,
                    start=src.start,
                    end=src.end,
                    quote=src.quote,
                    position_key=src.position_key,
                    source_url=_format_source_url(book_id, src.source_block_id),
                )
                for src in part.sources
            ],
        )
        for part in parts
    ]


class IllustrationAppearanceResponse(BaseModel):
    entity_id: str
    name_ru: str
    description_ru: str
    description_en: str
    fact_ids: list[str]
    assumptions_ru: list[str]
    form_key: str | None = None
    form_label: str | None = None
    visual_anchor_en: str | None = None
    parts: list[IllustrationVisualPartResponse] = Field(default_factory=list)


class IllustrationMomentResponse(BaseModel):
    id: str
    scene_id: str
    title_ru: str
    reason_ru: str
    event_ru: str
    prompt_en: str
    insert_after_block_id: str
    source_url: str | None
    anchors: list[IllustrationAnchorResponse]
    character_descriptions: list[IllustrationAppearanceResponse]
    location_descriptions: list[IllustrationAppearanceResponse]
    assumptions_ru: list[str]
    caption_en: str = ""


class IllustrationSelectedChapterResponse(BaseModel):
    section_id: str
    title: str
    state: str
    reason_code: str | None
    zero_reason_ru: str | None
    moments: list[IllustrationMomentResponse]


class IllustrationHistoryItemResponse(BaseModel):
    generation_id: str
    generation_number: int
    state: str
    settings_revision: int
    source_sha256: str
    created_at: datetime


class IllustrationCostBucketResponse(BaseModel):
    calls: int
    total_tokens: int | None
    cost_usd: str | None
    estimate_usd: None = None


class IllustrationCostsResponse(BaseModel):
    reference: IllustrationCostBucketResponse
    chapters: IllustrationCostBucketResponse
    total: IllustrationCostBucketResponse


class IllustrationViewResponse(BaseModel):
    """Canonical HTTP/CLI `DTO-01` representation."""

    book_id: str
    book_title: str
    enabled: bool
    settings_revision: int
    settings: IllustrationSettingsResponse
    defaults_hint: IllustrationDefaultsHintResponse
    active_generation_id: str | None
    viewed_generation_id: str | None
    is_current: bool
    is_history: bool
    state: str
    reason_code: str | None
    source_progress: IllustrationSourceProgressResponse
    registry_progress: IllustrationRegistryProgressResponse
    allowed_actions: list[str]
    chapter_headers: list[IllustrationChapterHeaderResponse]
    pagination: IllustrationPaginationResponse
    selected_chapter: IllustrationSelectedChapterResponse | None
    history: list[IllustrationHistoryItemResponse]
    costs: IllustrationCostsResponse

    @classmethod
    def of_view(cls, view: IllustrationView) -> IllustrationViewResponse:
        selected: IllustrationSelectedChapterResponse | None = None
        if view.selected_chapter is not None:
            selected = IllustrationSelectedChapterResponse(
                section_id=view.selected_chapter.section_id,
                title=view.selected_chapter.title,
                state=view.selected_chapter.state,
                reason_code=view.selected_chapter.reason_code,
                zero_reason_ru=view.selected_chapter.zero_reason_ru,
                moments=[
                    IllustrationMomentResponse(
                        id=m.id,
                        scene_id=m.scene_id,
                        title_ru=m.title_ru,
                        reason_ru=m.reason_ru,
                        event_ru=m.event_ru,
                        prompt_en=m.prompt_en,
                        insert_after_block_id=m.insert_after_block_id,
                        source_url=_format_source_url(view.book_id, m.source_block_id),
                        anchors=[
                            IllustrationAnchorResponse(
                                block_id=a.block_id,
                                start=a.start,
                                end=a.end,
                                quote=a.quote,
                            )
                            for a in m.anchors
                        ],
                        character_descriptions=[
                            IllustrationAppearanceResponse(
                                entity_id=c.entity_id,
                                name_ru=c.name_ru,
                                description_ru=c.description_ru,
                                description_en=c.description_en,
                                fact_ids=list(c.fact_ids),
                                assumptions_ru=list(c.assumptions_ru),
                                form_key=c.form_key,
                                form_label=c.form_label,
                                visual_anchor_en=c.visual_anchor_en,
                                parts=_visual_parts_response(view.book_id, c.parts),
                            )
                            for c in m.character_descriptions
                        ],
                        location_descriptions=[
                            IllustrationAppearanceResponse(
                                entity_id=loc.entity_id,
                                name_ru=loc.name_ru,
                                description_ru=loc.description_ru,
                                description_en=loc.description_en,
                                fact_ids=list(loc.fact_ids),
                                assumptions_ru=list(loc.assumptions_ru),
                                form_key=loc.form_key,
                                form_label=loc.form_label,
                                visual_anchor_en=loc.visual_anchor_en,
                                parts=_visual_parts_response(view.book_id, loc.parts),
                            )
                            for loc in m.location_descriptions
                        ],
                        assumptions_ru=list(m.assumptions_ru),
                        caption_en=m.caption_en,
                    )
                    for m in view.selected_chapter.moments
                ],
            )
        return cls(
            book_id=view.book_id,
            book_title=view.book_title,
            enabled=view.enabled,
            settings_revision=view.settings_revision,
            settings=IllustrationSettingsResponse(
                enabled=view.settings.enabled,
                max_per_chapter=view.settings.max_per_chapter,
                style=view.settings.style,
                model_reference=view.settings.model_reference,
                model_prompts=view.settings.model_prompts,
                model_extract=view.settings.model_extract,
                model_alias=view.settings.model_alias,
                model_design=view.settings.model_design,
                model_candidates=view.settings.model_candidates,
                model_selection=view.settings.model_selection,
                model_prompt=view.settings.model_prompt,
            ),
            defaults_hint=IllustrationDefaultsHintResponse(
                provider_ready=view.defaults_hint.provider_ready,
                default_model=view.defaults_hint.default_model,
                max_calls_per_generation=view.defaults_hint.max_calls_per_generation,
            ),
            active_generation_id=view.active_generation_id,
            viewed_generation_id=view.viewed_generation_id,
            is_current=view.is_current,
            is_history=view.is_history,
            state=view.state,
            reason_code=view.reason_code,
            source_progress=IllustrationSourceProgressResponse(
                expected_chapters=view.source_progress.expected_chapters,
                ready_chapters=view.source_progress.ready_chapters,
                skipped_sections=view.source_progress.skipped_sections,
                blocking_section_id=view.source_progress.blocking_section_id,
            ),
            registry_progress=IllustrationRegistryProgressResponse(
                state=view.registry_progress.state,
                reason_code=view.registry_progress.reason_code,
                completed_scopes=view.registry_progress.completed_scopes,
                total_scopes=view.registry_progress.total_scopes,
                entities=view.registry_progress.entities,
                facts=view.registry_progress.facts,
            ),
            allowed_actions=list(view.allowed_actions),
            chapter_headers=[
                IllustrationChapterHeaderResponse(
                    section_id=h.section_id,
                    order=h.order,
                    title=h.title,
                    state=h.state,
                    reason_code=h.reason_code,
                    moment_count=h.moment_count,
                    source_url=_format_source_url(view.book_id, h.source_block_id),
                )
                for h in view.chapter_headers
            ],
            pagination=IllustrationPaginationResponse(
                offset=view.pagination.offset,
                limit=view.pagination.limit,
                total=view.pagination.total,
                next_offset=view.pagination.next_offset,
                previous_offset=view.pagination.previous_offset,
            ),
            selected_chapter=selected,
            history=[
                IllustrationHistoryItemResponse(
                    generation_id=h.generation_id,
                    generation_number=h.generation_number,
                    state=h.state,
                    settings_revision=h.settings_revision,
                    source_sha256=h.source_sha256,
                    created_at=h.created_at,
                )
                for h in view.history
            ],
            costs=IllustrationCostsResponse(
                reference=IllustrationCostBucketResponse(
                    calls=view.costs.reference.calls,
                    total_tokens=view.costs.reference.total_tokens,
                    cost_usd=view.costs.reference.cost_usd,
                    estimate_usd=None,
                ),
                chapters=IllustrationCostBucketResponse(
                    calls=view.costs.chapters.calls,
                    total_tokens=view.costs.chapters.total_tokens,
                    cost_usd=view.costs.chapters.cost_usd,
                    estimate_usd=None,
                ),
                total=IllustrationCostBucketResponse(
                    calls=view.costs.total.calls,
                    total_tokens=view.costs.total.total_tokens,
                    cost_usd=view.costs.total.cost_usd,
                    estimate_usd=None,
                ),
            ),
        )


class IllustrationRegistryItemResponse(BaseModel):
    kind: str
    item_key: str
    entity_id: str
    position_key: str
    summary_ru: str
    details: dict[str, Any]
    form_key: str | None = None
    form_label: str | None = None
    visual_anchor_en: str | None = None
    parts: list[IllustrationVisualPartResponse] = Field(default_factory=list)


class IllustrationRegistryResponse(BaseModel):
    """Canonical HTTP/CLI `DTO-02` representation."""

    book_id: str
    generation_id: str | None
    is_current: bool
    items: list[IllustrationRegistryItemResponse]
    pagination: IllustrationPaginationResponse

    @classmethod
    def of_view(cls, view: IllustrationRegistryView) -> IllustrationRegistryResponse:
        return cls(
            book_id=view.book_id,
            generation_id=view.generation_id,
            is_current=view.is_current,
            items=[
                IllustrationRegistryItemResponse(
                    kind=item.kind,
                    item_key=item.item_key,
                    entity_id=item.entity_id,
                    position_key=item.position_key,
                    summary_ru=item.summary_ru,
                    details=dict(item.details),
                    form_key=item.form_key,
                    form_label=item.form_label,
                    visual_anchor_en=item.visual_anchor_en,
                    parts=_visual_parts_response(view.book_id, item.parts),
                )
                for item in view.items
            ],
            pagination=IllustrationPaginationResponse(
                offset=view.pagination.offset,
                limit=view.pagination.limit,
                total=view.pagination.total,
                next_offset=view.pagination.next_offset,
                previous_offset=view.pagination.previous_offset,
            ),
        )


__all__ = [
    "EPUBCHECK_HINT",
    "LLM_NOT_CONFIGURED_HINT",
    "EpubCheckConfigResponse",
    "IllustrationAnchorResponse",
    "IllustrationAppearanceResponse",
    "IllustrationChapterHeaderResponse",
    "IllustrationCostBucketResponse",
    "IllustrationCostsResponse",
    "IllustrationDefaultsHintResponse",
    "IllustrationHistoryItemResponse",
    "IllustrationMomentResponse",
    "IllustrationPaginationResponse",
    "IllustrationRegistryItemResponse",
    "IllustrationRegistryProgressResponse",
    "IllustrationRegistryResponse",
    "IllustrationSelectedChapterResponse",
    "IllustrationSettingsResponse",
    "IllustrationSourceProgressResponse",
    "IllustrationViewResponse",
    "IllustrationVisualPartResponse",
    "IllustrationVisualPartSourceResponse",
    "LLMConfigResponse",
    "block_anchor",
]
