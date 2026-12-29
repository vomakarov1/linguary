"""LLM call port (PRD § 23, ADR § 3).

The application layer only knows `LLMClient.generate`: it constructs the request text
and receives a parsed internal DTO. Provider details, HTTP, structured response formatting,
and Pydantic remain behind the `linguary.adapters.llm` adapter.

The request is typed by response kind (`LLMRequest[ChapterAnalysisResponse]`), so the use case
receives the expected DTO without union discrimination on its side; the adapter selects
the parsing schema by `kind`.

The method is asynchronous: calling the model is network I/O, and the local task runner
executes handlers on the event loop, where configurable concurrency (PRD § 25) is specifically
designed for such waiting.

Port errors are structured so that retry policy (PRD § 16, ALG-05) can make decisions
without inspecting message text:

- `LLMConfigurationError` — nothing to call with: key or model not configured, provider rejected key.
  Retrying is pointless until the user fixes settings;
- `LLMTransportError` — transient failure: timeout, connection drop, rate limit, provider-side error;
- `LLMProviderError` — provider rejected the request itself and would repeat the rejection;
- `LLMResponseFormatError` — response cannot be parsed against schema, including generation truncation
  due to token limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal, Protocol

from linguary.application.errors import ApplicationError
from linguary.application.correction_dto import ChapterCorrectionResponse, ChapterCorrectionReviewResponse
from linguary.application.illustration_dto import (
    IllustrationAliasResponse,
    IllustrationCandidatesResponse,
    IllustrationCandidatesV2Response,
    IllustrationDesignBatchV2Response,
    IllustrationDesignResponse,
    IllustrationDesignV2Response,
    IllustrationExtractResponse,
    IllustrationExtractV2Response,
    IllustrationFactScopeResponse,
    IllustrationFactScopeV2Response,
    IllustrationPromptResponse,
    IllustrationPromptV2Response,
    IllustrationSelectionResponse,
)
from linguary.application.llm_dto import (
    ChapterAnalysisResponse, TranslationResultResponse,
    NarrativeAnalysisResponse, PedagogicalAnalysisResponse,
)
from linguary.domain.llm_log import CallContext, Violation
from linguary.application.quality_context import QualityReviewResponse
from linguary.domain import LLMCallStage, TokenUsage

#: Structured responses that the model can return (PRD § 23).
type LLMPayload = (
    NarrativeAnalysisResponse
    | PedagogicalAnalysisResponse
    | ChapterAnalysisResponse
    | TranslationResultResponse
    | QualityReviewResponse
    | ChapterCorrectionResponse
    | ChapterCorrectionReviewResponse
    | IllustrationExtractResponse
    | IllustrationExtractV2Response
    | IllustrationAliasResponse
    | IllustrationDesignResponse
    | IllustrationDesignV2Response
    | IllustrationDesignBatchV2Response
    | IllustrationFactScopeResponse
    | IllustrationFactScopeV2Response
    | IllustrationCandidatesResponse
    | IllustrationCandidatesV2Response
    | IllustrationSelectionResponse
    | IllustrationPromptResponse
    | IllustrationPromptV2Response
)


class LLMError(ApplicationError):
    """Calling the model did not yield a usable result."""


class LLMConfigurationError(LLMError):
    """LLM is not configured or the provider rejected configuration.

    Book analysis and processing do not start on this error: Web UI shows configuration state
    and corrective action, while CLI prints a diagnostic message (PRD § 23).
    The error text does not contain provider API keys.
    """


type TransportOutcome = Literal["not_sent", "known_transient", "unknown"]


class LLMTransportError(LLMError):
    """Transient call failure: timeout, connection drop, rate limit, provider error.

    `retry_after_seconds` — how long the provider requested to wait before the next request
    (`Retry-After` header of `429` and `503` responses), if reported. Retrying earlier will
    receive the same rejection, so retry policy does not make pauses shorter.

    `outcome` separates a request proven not to have been sent (`not_sent`), a known
    transient provider response (`known_transient`), and a send whose result cannot be
    proven (`unknown`). Existing constructors stay `known_transient`.
    """

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
        outcome: TransportOutcome = "known_transient",
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
        self.outcome = outcome


class LLMProviderError(LLMError):
    """Provider rejected the request and will return the same rejection on retry."""


class LLMRequestTooLargeError(LLMProviderError):
    """Serialized wire payload exceeded `LLMRequest.max_request_bytes` before HTTP send."""

    def __init__(
        self,
        message: str,
        *,
        size_bytes: int | None = None,
        max_bytes: int | None = None,
    ) -> None:
        super().__init__(message)
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes


class LLMContextCapacityError(LLMProviderError):
    """Provider explicitly reported that the request exceeds its context capacity."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        call_context: CallContext | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.call_context = call_context


class LLMResponseFormatError(LLMError):
    """Model response cannot be parsed against structured response schema.

    `truncated` indicates the provider reported output truncation due to token limits:
    the response was cut off by output limits rather than semantically by the model,
    and retrying makes sense only with different limits.
    """

    def __init__(
        self,
        message: str,
        *,
        truncated: bool = False,
        raw_content: str | None = None,
        usage: TokenUsage | None = None,
        cost: Decimal | None = None,
        provider: str | None = None,
        model: str | None = None,
        violation: Violation | None = None,
        body_meta: dict | None = None,
        call_context: CallContext | None = None,
        expectation: Any = None,
    ) -> None:
        super().__init__(message)
        self.truncated = truncated
        self.raw_content = raw_content
        self.usage = usage
        self.cost = cost
        self.provider = provider
        self.model = model
        self.violation = violation
        self.body_meta = body_meta
        self.call_context = call_context
        self.expectation = expectation
        self.call_id = None


class LLMResponseKind(StrEnum):
    """Kind of structured response requested by the use case."""

    QUALITY_REVIEW = "quality_review"
    CHAPTER_CORRECTION = "chapter_correction"
    CHAPTER_CORRECTION_REVIEW = "chapter_correction_review"
    CHAPTER_ANALYSIS = "chapter_analysis"
    CHAPTER_ANALYSIS_NARRATIVE = "chapter_analysis_narrative"
    CHAPTER_ANALYSIS_PEDAGOGICAL = "chapter_analysis_pedagogical"
    TRANSLATION_RESULT = "translation_result"
    ILLUSTRATION_EXTRACT = "illustration_extract"
    ILLUSTRATION_ALIAS = "illustration_alias"
    ILLUSTRATION_DESIGN = "illustration_design"
    ILLUSTRATION_FACT_SCOPE = "illustration_fact_scope"
    ILLUSTRATION_CANDIDATES = "illustration_candidates"
    ILLUSTRATION_SELECTION = "illustration_selection"
    ILLUSTRATION_PROMPT = "illustration_prompt"


@dataclass(frozen=True, slots=True)
class LLMRequest[PayloadT: LLMPayload]:
    """Request to the model: invariant instructions and assembled context.

    Request text is assembled by `ContextBuilder`: the port knows nothing of chapters
    or glossary. `kind` determines which structured response schema the adapter requires
    from the provider and which DTO it returns to the use case.
    """

    kind: LLMResponseKind
    instructions: str
    input_text: str
    book_id: str | None = None
    stage: LLMCallStage | None = None
    task_id: str | None = None
    attempt: int = 1
    contract_version: int = 1
    call_context: CallContext | None = None
    scope_id: str | None = None
    ordered_block_ids: tuple[str, ...] = ()
    run_id: str | None = None
    max_completion_tokens: int | None = None
    name_translation_policy_version: int | None = None
    pronunciation_candidates_version: int | None = None
    correction_candidate_refs: tuple[tuple[str, str], ...] = ()
    repair_instructions: tuple[str, ...] = ()
    repair_turns: tuple[tuple[str | None, str], ...] = ()
    block_aliases: tuple[tuple[str, str], ...] = ()
    max_request_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.max_request_bytes is not None and (
            type(self.max_request_bytes) is not int or self.max_request_bytes <= 0
        ):
            raise LLMError("предел размера запроса в байтах должен быть положительным целым числом")
        object.__setattr__(self, "block_aliases", tuple(tuple(item) for item in self.block_aliases))
        repair_turns = tuple(
            (turn[0], str(turn[1])) if len(turn) == 2 else (None, str(turn[0]))
            for turn in self.repair_turns
        )
        if not repair_turns and self.repair_instructions:
            repair_turns = tuple((None, instr) for instr in self.repair_instructions)
        object.__setattr__(self, "repair_turns", repair_turns)
        object.__setattr__(
            self,
            "repair_instructions",
            tuple(instr for _, instr in repair_turns) if repair_turns else tuple(self.repair_instructions),
        )
        if self.kind == LLMResponseKind.CHAPTER_CORRECTION:
            object.__setattr__(self, 'ordered_block_ids', tuple(self.ordered_block_ids))
            if (not self.ordered_block_ids or len(set(self.ordered_block_ids)) != len(self.ordered_block_ids)
                    or any(not isinstance(value, str) or not value.strip() for value in self.ordered_block_ids)):
                raise LLMError('исправление требует явный список уникальных блоков')
            if type(self.contract_version) is not int or self.contract_version not in {1, 2}:
                raise LLMError('неизвестная версия контракта исправления')
        if self.kind == LLMResponseKind.CHAPTER_CORRECTION_REVIEW:
            object.__setattr__(self, 'ordered_block_ids', tuple(self.ordered_block_ids))
            object.__setattr__(self, 'correction_candidate_refs', tuple(tuple(r) for r in self.correction_candidate_refs))
            if (type(self.contract_version) is not int or self.contract_version != 1
                    or not self.ordered_block_ids or len(set(self.ordered_block_ids)) != len(self.ordered_block_ids)
                    or any(not isinstance(b, str) or not b for b in self.ordered_block_ids)
                    or not self.correction_candidate_refs
                    or len(set(self.correction_candidate_refs)) != len(self.correction_candidate_refs)
                    or any(len(r) != 2 or any(not isinstance(v, str) or not v for v in r)
                           or len(r[1]) != 64 for r in self.correction_candidate_refs)
                    or len({r[0] for r in self.correction_candidate_refs}) != len(self.correction_candidate_refs)):
                raise LLMError('проверка требует точные идентификаторы и хеши кандидатов')
        if self.pronunciation_candidates_version is not None and (
            type(self.pronunciation_candidates_version) is not int
            or self.pronunciation_candidates_version not in {1, 2}
            or self.kind != LLMResponseKind.TRANSLATION_RESULT
        ):
            raise LLMError('неизвестный режим кандидатов произношения')
        if not self.instructions.strip():
            raise LLMError("инструкция запроса к модели пуста")
        if not self.input_text.strip():
            raise LLMError("содержимое запроса к модели пусто")
        if self.attempt < 1:
            raise LLMError("номер попытки вызова модели начинается с единицы")
        if (self.book_id is None) != (self.stage is None):
            raise LLMError("журналируемый запрос должен содержать книгу и этап")
        if self.book_id is not None and not self.book_id.strip():
            raise LLMError("идентификатор книги для журнала LLM пуст")
        if self.task_id is not None and not self.task_id.strip():
            raise LLMError("идентификатор задачи для журнала LLM пуст")

    def with_logging(
        self,
        *,
        book_id: str,
        stage: LLMCallStage,
        task_id: str | None = None,
        scope_id: str | None = None,
        ordered_block_ids: tuple[str, ...] = (),
        run_id: str | None = None,
    ) -> LLMRequest[PayloadT]:
        """Returns the same request with metadata for the call log."""
        return replace(
            self, book_id=book_id, stage=stage, task_id=task_id, attempt=1,
            scope_id=scope_id,
            ordered_block_ids=(ordered_block_ids or self.ordered_block_ids)
                if self.kind in {LLMResponseKind.CHAPTER_CORRECTION, LLMResponseKind.CHAPTER_CORRECTION_REVIEW} else ordered_block_ids,
            run_id=run_id
        )

    @classmethod
    def for_chapter_correction(
        cls, *, instructions: str, input_text: str, ordered_block_ids: tuple[str, ...], contract_version: int = 1,
        block_aliases: tuple[tuple[str, str], ...] = (),
    ) -> LLMRequest[ChapterCorrectionResponse]:
        return LLMRequest[ChapterCorrectionResponse](
            kind=LLMResponseKind.CHAPTER_CORRECTION, instructions=instructions,
            input_text=input_text, ordered_block_ids=tuple(ordered_block_ids), contract_version=contract_version,
            block_aliases=block_aliases,
        )

    @classmethod
    def for_chapter_correction_review(cls, *, instructions, input_text, ordered_block_ids, candidate_refs):
        return cls(kind=LLMResponseKind.CHAPTER_CORRECTION_REVIEW, instructions=instructions,
                   input_text=input_text, ordered_block_ids=tuple(ordered_block_ids),
                   correction_candidate_refs=tuple(candidate_refs))

    @classmethod
    def for_chapter_analysis(
        cls, *, instructions: str, input_text: str, contract_version: int = 1,
        name_translation_policy_version: int | None = None,
    ) -> LLMRequest[ChapterAnalysisResponse]:
        """Request for chapter or chapter fragment analysis (PRD § 11, § 14)."""
        return LLMRequest[ChapterAnalysisResponse](
            kind=LLMResponseKind.CHAPTER_ANALYSIS,
            instructions=instructions,
            input_text=input_text,
            contract_version=contract_version,
            name_translation_policy_version=name_translation_policy_version,
        )

    @classmethod
    def for_translation(
        cls, *, instructions: str, input_text: str, contract_version: int = 1,
        name_translation_policy_version: int | None = None,
        pronunciation_candidates_version: int | None = None,
        block_aliases: tuple[tuple[str, str], ...] = (),
    ) -> LLMRequest[TranslationResultResponse]:
        """Request for block group or single block processing (PRD § 10, § 14)."""
        return LLMRequest[TranslationResultResponse](
            pronunciation_candidates_version=pronunciation_candidates_version,
            kind=LLMResponseKind.TRANSLATION_RESULT,
            instructions=instructions,
            input_text=input_text,
            contract_version=contract_version,
            name_translation_policy_version=name_translation_policy_version,
            block_aliases=block_aliases,
        )


@dataclass(frozen=True, slots=True)
class LLMResponse[PayloadT: LLMPayload]:
    """Parsed model response along with technical call metadata.

    `truncated` — indicates output cutoff by token limits if reported by provider:
    this is a blocking check on results (PRD § 15). `usage` is populated only when
    the provider provides token volumes; the call log permits it to be missing (PRD § 24).
    """

    payload: PayloadT
    provider: str
    model: str
    truncated: bool = False
    usage: TokenUsage | None = None
    call_id: str | None = None
    raw_content: str | None = field(default=None, repr=False)
    cost: Decimal | None = None
    call_context: CallContext | None = None
    body_meta: dict | None = None


class LLMClient(Protocol):
    """Client for calling model with structured response."""

    async def generate[PayloadT: LLMPayload](
        self, request: LLMRequest[PayloadT]
    ) -> LLMResponse[PayloadT]:
        """Executes request and returns parsed response.

        The implementation must map any failure to a subclass of `LLMError`: retry
        policy discriminates them by type rather than text (PRD § 16).
        """


__all__ = [
    "LLMClient",
    "LLMConfigurationError",
    "LLMContextCapacityError",
    "LLMError",
    "LLMPayload",
    "LLMProviderError",
    "LLMRequest",
    "LLMRequestTooLargeError",
    "LLMResponse",
    "LLMResponseFormatError",
    "LLMResponseKind",
    "LLMTransportError",
    "TransportOutcome",
]
