"""LLM client over OpenAI-compatible chat completions HTTP API (ADR § 3).

Implementation of port `linguary.application.ports.llm.LLMClient` for the MVP's primary provider.
A compatible contract was chosen over vendor-specific SDKs: the same adapter serves gateways
and local inference servers, differing only in base URL and configured model — a second adapter
is not needed for this.

Requests always demand a strict structured output schema corresponding to the request kind:
free text is rejected by the MVP design (PRD § 23).

Errors are mapped to port exception types right here where distinguishing context is available:
authorization failure reflects configuration, rate limits and server errors are transient,
and rejected requests are permanent. The provider API key is never exposed in error messages (PRD § 24).
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from urllib.request import getproxies
from typing import Any, cast

import httpx

from linguary.adapters.config.settings import LLMSettings, proxy_secrets
from linguary.adapters.llm.json_schema import cached_strict_json_schema
from linguary.adapters.llm.payloads import parse_payload, schema_for
from linguary.application.correction_dto import (
    ChapterCorrectionResponse,
    ChapterCorrectionReviewResponse,
)
from linguary.application.ports.llm import (
    LLMClient,
    LLMConfigurationError,
    LLMContextCapacityError,
    LLMPayload,
    LLMProviderError,
    LLMRequest,
    LLMRequestTooLargeError,
    LLMResponseKind,
    LLMResponse,
    LLMResponseFormatError,
    LLMTransportError,
    TransportOutcome,
)
from linguary.domain import TokenUsage
from linguary.application.diagnostics import bounded_body
from linguary.application.llm_dto import LLMPayloadError
from linguary.domain.llm_log import Violation

#: Path for chat completion endpoint in compatible API.
_COMPLETIONS_PATH = "chat/completions"

#: HTTP status codes indicating rejected credentials or model access.
_AUTHORIZATION_STATUSES = frozenset({401, 403})

#: Rate limit status code: transient failure (PRD § 16).
_RATE_LIMIT_STATUS = 429

#: Insufficient credits status code: retrying without top-up produces identical result.
_PAYMENT_REQUIRED_STATUS = 402

#: Payload too large status code: gateway rejected request before model execution.
_PAYLOAD_TOO_LARGE_STATUS = 413

#: Structured error codes indicating context window overflow.
_CONTEXT_OVERFLOW_CODES = frozenset(
    {
        "context_length_exceeded",
        "context_overflow",
        "string_above_max_length",
    }
)

#: Explicit gateway message substrings indicating context window overflow when error.code is absent.
_CONTEXT_OVERFLOW_PHRASES = (
    "maximum context length",
    "prompt is too long",
    "input tokens exceed",
    "context window",
)

#: Finish reason indicating generation cut off due to token limits.
_LENGTH_FINISH_REASON = "length"

#: Finish reason indicating the provider stopped generation with a content filter.
_CONTENT_FILTER_FINISH_REASON = "content_filter"

#: HTTP statuses whose body is a known, repeatable transient provider response.
_KNOWN_TRANSIENT_STATUSES = frozenset({429, 500, 503})

#: Number of response characters included in error details.
_DETAIL_LIMIT = 300


class OpenAICompatibleLLMClient(LLMClient):
    """Model invocation via OpenAI-compatible HTTP API."""

    def __init__(
        self,
        *,
        settings: LLMSettings,
        http_client: httpx.AsyncClient | None = None,
        allow_explicit_prompt_cache: bool = True,
    ) -> None:
        """Creates the client; unconfigured LLM settings prevent creation altogether.

        Validation is placed in the constructor rather than invocation: analysis and processing
        workflows must not start without a key and model (PRD § 23), ensuring a built application
        either possesses a working client or surfaces its configuration state.
        """
        settings.ensure_ready()
        self._settings = settings
        self._allow_explicit_prompt_cache = bool(allow_explicit_prompt_cache)
        urls = ()
        if settings.proxy_mode == 'custom':
            urls = (settings.proxy_url,)
        elif settings.proxy_mode == 'auto':
            urls = tuple(value for key, value in getproxies().items() if key in ('http', 'https', 'all'))
        self._proxy_secrets = tuple(secret for url in urls for secret in proxy_secrets(url))
        try:
            self._http = http_client if http_client is not None else httpx.AsyncClient(
                timeout=settings.timeout_seconds,
                trust_env=settings.proxy_mode == 'auto',
                proxy=settings.proxy_url if settings.proxy_mode == 'custom' else None,
            )
        except Exception:
            raise LLMConfigurationError('Не удалось подготовить соединение с провайдером') from None
        self._owns_http = http_client is None

    async def generate[PayloadT: LLMPayload](
        self, request: LLMRequest[PayloadT]
    ) -> LLMResponse[PayloadT]:
        """Executes request and returns parsed structured response."""
        explicit_cache = self._uses_explicit_prompt_cache(self._settings)
        extra_headers = _loopback_correlation_headers(request, self._settings)
        try:
            if request.max_request_bytes is not None:
                include_openrouter = _is_openrouter_url(self._settings.base_url)
                wire_bytes = serialize_request(
                    request,
                    self._settings,
                    include_openrouter_provider=include_openrouter,
                    explicit_cache=explicit_cache,
                )
                if len(wire_bytes) > request.max_request_bytes:
                    raise LLMRequestTooLargeError(
                        f"размер запроса {len(wire_bytes)} Б превышает лимит {request.max_request_bytes} Б",
                        size_bytes=len(wire_bytes),
                        max_bytes=request.max_request_bytes,
                    )
                if isinstance(self._http, httpx.AsyncClient):
                    if extra_headers:
                        document = await self._post_bytes(
                            wire_bytes, extra_headers=extra_headers
                        )
                    else:
                        document = await self._post_bytes(wire_bytes)
                else:
                    body = _body(
                        request, settings=self._settings, explicit_cache=explicit_cache
                    )
                    if extra_headers:
                        document = await self._post(body, extra_headers=extra_headers)
                    else:
                        document = await self._post(body)
            else:
                body = _body(
                    request,
                    settings=self._settings,
                    explicit_cache=explicit_cache,
                )
                if extra_headers:
                    document = await self._post(body, extra_headers=extra_headers)
                else:
                    document = await self._post(body)
        except LLMContextCapacityError as error:
            error.provider = self._settings.provider
            error.model = self._safe(self._settings.model)
            error.call_context = request.call_context
            raise error from None
        usage = _usage(document)
        cost = _cost(document)
        model = safe_detail(
            _model(document, fallback=self._settings.model), api_key=self._settings.api_key, secrets=self._proxy_secrets
        )
        content = None
        truncated = False
        try:
            choice = _choice(document)
            finish_reason = _finish_reason(choice)
            truncated = finish_reason == _LENGTH_FINISH_REASON
            message = choice.get('message')
            if not isinstance(message, dict):
                message = None
            if message is not None and message.get('refusal'):
                correction = request.kind in {
                    LLMResponseKind.CHAPTER_CORRECTION, LLMResponseKind.CHAPTER_CORRECTION_REVIEW,
                }
                raise LLMResponseFormatError(
                    'провайдер отказался исправлять главу' if correction else 'провайдер отказался выполнить запрос',
                    truncated=False,
                    violation=Violation(
                        'provider_refusal', request.kind.value,
                        safe_message='Провайдер отказался исправлять главу' if correction else 'Провайдер отказался выполнить запрос',
                    ),
                )
            if finish_reason == _CONTENT_FILTER_FINISH_REASON:
                raise LLMResponseFormatError(
                    'провайдер остановил ответ фильтром содержимого', truncated=False,
                    violation=Violation('provider_content_filter', request.kind.value,
                                        safe_message='Провайдер остановил ответ фильтром содержимого'),
                )
            if finish_reason == "error":
                raw_message_content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(raw_message_content, str) or not raw_message_content.strip():
                    outcome: TransportOutcome = (
                        "known_transient"
                        if (
                            usage is not None
                            and usage.completion_tokens == 0
                            and (usage.reasoning_tokens is None or usage.reasoning_tokens == 0)
                        )
                        else "unknown"
                    )
                    raise LLMTransportError(
                        f"провайдер {self._settings.provider} завершил генерацию с ошибкой (finish_reason=error)",
                        outcome=outcome,
                    )
            content = _content(
                choice,
                truncated=truncated,
                finish_reason=finish_reason,
                stage=request.kind.value,
            )
            payload = parse_payload(
                request.kind,
                content,
                contract_version=request.contract_version,
                name_translation_policy_version=request.name_translation_policy_version,
                pronunciation_candidates_version=request.pronunciation_candidates_version,
                truncated=truncated,
                block_aliases=dict(request.block_aliases) if request.block_aliases else None,
            )
            if (
                request.kind == LLMResponseKind.CHAPTER_CORRECTION
                and request.block_aliases
                and isinstance(payload, ChapterCorrectionResponse)
            ):
                payload = payload.with_resolved_block_ids(dict(request.block_aliases))
            if (
                request.kind == LLMResponseKind.CHAPTER_CORRECTION_REVIEW
                and request.correction_candidate_refs
                and isinstance(payload, ChapterCorrectionReviewResponse)
            ):
                payload = payload.with_resolved_proposal_shas(request.correction_candidate_refs)
            if request.kind in {LLMResponseKind.CHAPTER_CORRECTION, LLMResponseKind.CHAPTER_CORRECTION_REVIEW}:
                try:
                    if isinstance(payload, ChapterCorrectionReviewResponse):
                        payload.validate_coverage(request.correction_candidate_refs)
                    elif isinstance(payload, ChapterCorrectionResponse):
                        payload.validate_coverage(request.ordered_block_ids)
                except LLMPayloadError:
                    raise LLMResponseFormatError(
                        'ответ исправления не покрывает переданные блоки',
                        truncated=truncated,
                        violation=Violation('response_coverage', request.kind.value,
                                            safe_message='Ответ исправления не покрывает переданные блоки'),
                    ) from None
        except LLMResponseFormatError as error:
            safe_content, body_meta = bounded_body(content,
                secrets=(*self._proxy_secrets, self._settings.api_key))
            error.raw_content = safe_content
            error.body_meta = body_meta
            error.args = (self._safe(str(error))[:300],)
            error.usage, error.cost = usage, cost
            error.provider, error.model = self._settings.provider, model
            error.call_context = request.call_context
            error.__cause__ = None
            error.__context__ = None
            error.__suppress_context__ = True
            raise error from None
        safe_content, body_meta = bounded_body(content,
            secrets=(*self._proxy_secrets, self._settings.api_key))
        return LLMResponse(
            payload=cast(PayloadT, payload),
            provider=self._settings.provider,
            model=model,
            truncated=truncated,
            usage=usage,
            cost=cost,
            raw_content=safe_content,
            body_meta=body_meta,
            call_context=request.call_context,
        )

    def _safe(self, text: str) -> str:
        return safe_detail(text, api_key=self._settings.api_key, secrets=self._proxy_secrets)

    def _uses_explicit_prompt_cache(self, settings: LLMSettings) -> bool:
        model = settings.model.strip().lower()
        return (
            self._allow_explicit_prompt_cache
            and _is_openrouter_url(settings.base_url)
            and ("anthropic/" in model or model.startswith("claude"))
        )

    @staticmethod
    def _build_messages(
        request: LLMRequest[Any], *, explicit_cache: bool = False
    ) -> list[dict[str, Any]]:
        return _build_messages(request, explicit_cache=explicit_cache)

    @staticmethod
    def _build_request_body(
        request: LLMRequest[Any],
        *,
        settings: LLMSettings,
        explicit_cache: bool = False,
    ) -> dict[str, Any]:
        return _body(request, settings=settings, explicit_cache=explicit_cache)

    @staticmethod
    def _raise_for_status(
        response: httpx.Response, *, provider: str, api_key: str | None, secrets: tuple[str, ...] = ()
    ) -> None:
        _raise_for_status(response, provider=provider, api_key=api_key, secrets=secrets)

    @staticmethod
    def _usage(document: dict[str, Any]) -> TokenUsage | None:
        return _usage(document)

    async def aclose(self) -> None:
        """Closes underlying HTTP connections if created internally."""
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> OpenAICompatibleLLMClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def _post(
        self,
        body: dict[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Sends request to provider and returns parsed JSON body on success."""
        if _is_openrouter_url(self._settings.base_url) and isinstance(self._http, httpx.AsyncClient):
            body = {**body, "provider": {"require_parameters": True}}
        hard_timeout = self._settings.timeout_seconds + min(
            0.5, max(0.05, self._settings.timeout_seconds * 0.2)
        )
        try:
            async with asyncio.timeout(hard_timeout):
                response = await self._http.post(
                    _endpoint(self._settings.base_url),
                    json=body,
                    headers=_headers(self._settings, extra_headers=extra_headers),
                    timeout=self._settings.timeout_seconds,
                )
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as error:
            raise LLMTransportError(
                _transport_failure_message(error, settings=self._settings, secrets=self._proxy_secrets),
                outcome=_connect_outcome(self._settings.base_url, self._settings.proxy_mode),
            ) from None
        except (
            httpx.WriteTimeout, httpx.WriteError, httpx.ReadTimeout, httpx.ReadError,
            httpx.RemoteProtocolError, httpx.CloseError, httpx.DecodingError,
            httpx.TimeoutException, httpx.HTTPError, TimeoutError,
        ) as error:
            raise LLMTransportError(
                _transport_failure_message(error, settings=self._settings, secrets=self._proxy_secrets),
                outcome='unknown',
            ) from None
        _raise_for_status(
            response, provider=self._settings.provider, api_key=self._settings.api_key, secrets=self._proxy_secrets
        )
        document = _document(response, api_key=self._settings.api_key, secrets=self._proxy_secrets)
        _raise_embedded_gateway_error(
            document,
            provider=self._settings.provider,
            api_key=self._settings.api_key,
            secrets=self._proxy_secrets,
            headers=response.headers,
        )
        return document

    async def _post_bytes(
        self,
        wire_bytes: bytes,
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Sends pre-serialized UTF-8 JSON bytes over `httpx.AsyncClient`."""
        hard_timeout = self._settings.timeout_seconds + min(
            0.5, max(0.05, self._settings.timeout_seconds * 0.2)
        )
        try:
            async with asyncio.timeout(hard_timeout):
                response = await self._http.post(
                    _endpoint(self._settings.base_url),
                    content=wire_bytes,
                    headers=_headers(self._settings, extra_headers=extra_headers),
                    timeout=self._settings.timeout_seconds,
                )
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as error:
            raise LLMTransportError(
                _transport_failure_message(error, settings=self._settings, secrets=self._proxy_secrets),
                outcome=_connect_outcome(self._settings.base_url, self._settings.proxy_mode),
            ) from None
        except (
            httpx.WriteTimeout, httpx.WriteError, httpx.ReadTimeout, httpx.ReadError,
            httpx.RemoteProtocolError, httpx.CloseError, httpx.DecodingError,
            httpx.TimeoutException, httpx.HTTPError, TimeoutError,
        ) as error:
            raise LLMTransportError(
                _transport_failure_message(error, settings=self._settings, secrets=self._proxy_secrets),
                outcome='unknown',
            ) from None
        _raise_for_status(
            response, provider=self._settings.provider, api_key=self._settings.api_key, secrets=self._proxy_secrets
        )
        document = _document(response, api_key=self._settings.api_key, secrets=self._proxy_secrets)
        _raise_embedded_gateway_error(
            document,
            provider=self._settings.provider,
            api_key=self._settings.api_key,
            secrets=self._proxy_secrets,
            headers=response.headers,
        )
        return document


def serialize_request(
    request: LLMRequest[Any],
    settings: LLMSettings,
    *,
    include_openrouter_provider: bool,
    explicit_cache: bool = False,
) -> bytes:
    """Serialize an LLM request to the exact UTF-8 JSON wire payload."""
    body = _body(request, settings=settings, explicit_cache=explicit_cache)
    if include_openrouter_provider:
        body = {**body, "provider": {"require_parameters": True}}
    return json.dumps(
        body,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _connect_outcome(base_url: str, proxy_mode: str) -> TransportOutcome:
    """Plain HTTP via a proxy is not proof that the request stayed unsent."""
    if urlsplit(base_url).scheme == "http" and proxy_mode != "direct":
        return "unknown"
    return "not_sent"


def _transport_failure_message(
    error: Exception, *, settings: LLMSettings, secrets: tuple[str, ...]
) -> str:
    if isinstance(error, (httpx.TimeoutException, TimeoutError)):
        return (
            f"провайдер {settings.provider} не ответил за "
            f"{settings.timeout_seconds:g} с"
        )
    detail = safe_detail(str(error), api_key=settings.api_key, secrets=secrets)
    return safe_detail(
        f"вызов провайдера {settings.provider} не удался: {detail}",
        api_key=settings.api_key,
        secrets=secrets,
    )


def _endpoint(base_url: str) -> str:
    """Full URL to completions endpoint."""
    return f"{base_url.rstrip('/')}/{_COMPLETIONS_PATH}"


def is_loopback_url(base_url: str) -> bool:
    """Whether the configured base URL targets a local loopback host."""
    try:
        host = (urlsplit(base_url.strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or (
        isinstance(address, ipaddress.IPv6Address)
        and address.ipv4_mapped is not None
        and address.ipv4_mapped.is_loopback
    )


def _loopback_correlation_headers(
    request: LLMRequest[Any],
    settings: LLMSettings,
) -> dict[str, str] | None:
    """Correlation headers forwarded strictly to local loopback endpoints."""
    if not is_loopback_url(settings.base_url):
        return None
    context = request.call_context
    if context is None:
        return None
    headers: dict[str, str] = {}
    for header_name, raw_value in (
        ("X-Linguary-Attempt-Id", getattr(context, "attempt_id", None)),
        ("X-Linguary-Scope-Id", getattr(context, "scope_id", None)),
        ("X-Linguary-Stage", getattr(context, "stage", None)),
    ):
        if isinstance(raw_value, str):
            value = raw_value.strip()
            if value and "\r" not in value and "\n" not in value:
                headers[header_name] = value
    return headers or None


def _headers(
    settings: LLMSettings,
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Request headers including provider authorization token."""
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        for key, value in extra_headers.items():
            if key.lower() in {"authorization", "content-type"}:
                continue
            headers[key] = value
    return headers


def _cached_text_content(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def _build_messages(
    request: LLMRequest[Any], *, explicit_cache: bool = False
) -> list[dict[str, Any]]:
    """Builds the message list for the completions endpoint including repair turns."""
    cache_first_user = explicit_cache and bool(
        request.repair_turns
        or request.repair_instructions
        or len(request.input_text) >= 1024
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                _cached_text_content(request.instructions)
                if explicit_cache
                else request.instructions
            ),
        },
        {
            "role": "user",
            "content": (
                _cached_text_content(request.input_text)
                if cache_first_user
                else request.input_text
            ),
        },
    ]
    if request.repair_turns:
        for assistant_content, user_content in request.repair_turns:
            if assistant_content:
                messages.append({"role": "assistant", "content": assistant_content})
            messages.append({"role": "user", "content": user_content})
    elif request.repair_instructions:
        for instruction in request.repair_instructions:
            messages.append({"role": "user", "content": instruction})
    return messages


def _is_openrouter_url(base_url: str) -> bool:
    """Whether the configured base URL targets OpenRouter."""
    try:
        host = (urlsplit(base_url.strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _body(
    request: LLMRequest[Any],
    *,
    settings: LLMSettings,
    explicit_cache: bool = False,
) -> dict[str, Any]:
    """Request payload: message list and required structured output schema."""
    body: dict[str, Any] = {
        "model": settings.model,
        "messages": _build_messages(request, explicit_cache=explicit_cache),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": request.kind.value,
                "strict": True,
                "schema": cached_strict_json_schema(schema_for(request.kind, contract_version=request.contract_version, name_translation_policy_version=request.name_translation_policy_version, pronunciation_candidates_version=request.pronunciation_candidates_version)),
            },
        },
    }
    if request.max_completion_tokens is not None:
        if type(request.max_completion_tokens) is not int or request.max_completion_tokens <= 0:
            raise LLMConfigurationError('неверный общий предел выходных токенов')
        body['max_completion_tokens'] = request.max_completion_tokens
    elif settings.max_output_tokens is not None:
        body["max_completion_tokens"] = settings.max_output_tokens
    if settings.temperature is not None:
        body["temperature"] = settings.temperature
    if settings.reasoning_effort is not None:
        if _is_openrouter_url(settings.base_url):
            body["reasoning"] = {"effort": settings.reasoning_effort}
        else:
            body["reasoning_effort"] = settings.reasoning_effort
    elif settings.reasoning_max_tokens is not None:
        if not _is_openrouter_url(settings.base_url):
            raise LLMConfigurationError(
                "reasoning_max_tokens поддерживается только для OpenRouter; используйте reasoning_effort"
            )
        effective_completion = body.get("max_completion_tokens")
        if (
            effective_completion is not None
            and settings.reasoning_max_tokens >= effective_completion
        ):
            raise LLMConfigurationError(
                "лимит токенов рассуждения должен быть меньше общего предела выходных токенов"
            )
        body["reasoning"] = {"max_tokens": settings.reasoning_max_tokens}
    return body


def _raise_for_status(
    response: httpx.Response, *, provider: str, api_key: str | None, secrets: tuple[str, ...] = ()
) -> None:
    """Maps provider error response status to port exception hierarchy (PRD § 16)."""
    status = response.status_code
    if status < 400:
        return
    detail = f"{status}{_detail(response, api_key=api_key, secrets=secrets)}"
    if _is_context_capacity_error(response):
        raise LLMContextCapacityError(f"запрос превысил вместимость контекста провайдера {provider}: {detail}")
    if status in _AUTHORIZATION_STATUSES:
        raise LLMConfigurationError(
            f"провайдер {provider} не принял ключ или доступ к модели: {detail}"
        )
    if status == _PAYMENT_REQUIRED_STATUS:
        raise LLMProviderError(
            f"у провайдера {provider} не хватает средств на счёте: {detail}"
        )
    if status == _RATE_LIMIT_STATUS or status >= 500:
        outcome: TransportOutcome = 'known_transient' if status in _KNOWN_TRANSIENT_STATUSES else 'unknown'
        raise LLMTransportError(
            f"провайдер {provider} временно недоступен: {detail}",
            retry_after_seconds=_retry_after(response),
            outcome=outcome,
        )
    raise LLMProviderError(f"провайдер {provider} отверг запрос: {detail}")


def _gateway_status(error: Any) -> int:
    """Numeric gateway code, or 400 so phrase and string overflow codes still match."""
    code = error.get("code") if isinstance(error, dict) else None
    if isinstance(code, str):
        stripped = code.strip()
        if stripped.isascii() and stripped.isdigit():
            code = int(stripped)
    if isinstance(code, int) and not isinstance(code, bool) and 400 <= code <= 599:
        return code
    return 400


def _raise_embedded_gateway_error(
    document: dict[str, Any],
    *,
    provider: str,
    api_key: str | None,
    secrets: tuple[str, ...],
    headers: httpx.Headers | dict[str, str] | None = None,
) -> None:
    """HTTP 200 with an error object and no valid choice content is classified by the gateway code."""
    choices = document.get("choices")
    first_choice = (
        choices[0]
        if isinstance(choices, list) and choices and isinstance(choices[0], dict)
        else None
    )
    error = document.get("error") or (first_choice.get("error") if first_choice is not None else None)
    if not error:
        return
    has_valid_content = False
    if first_choice is not None and _finish_reason(first_choice) != "error":
        message = first_choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        has_valid_content = isinstance(content, str) and bool(content.strip())
    if has_valid_content:
        return
    status = _gateway_status(error)
    synth_doc = document if document.get("error") else {**document, "error": error}
    retry_after = httpx.Headers(headers).get("Retry-After") if headers is not None else None
    synth_headers = {"Retry-After": retry_after} if retry_after is not None else None
    _raise_for_status(
        httpx.Response(status, json=synth_doc, headers=synth_headers),
        provider=provider,
        api_key=api_key,
        secrets=secrets,
    )
    raise LLMProviderError(f"провайдер {provider} отверг запрос: {status}")


def _is_context_capacity_error(response: httpx.Response) -> bool:
    """Detects context window overflow from HTTP 413 or structured/gateway HTTP 400 responses."""
    status = response.status_code
    if status == _PAYLOAD_TOO_LARGE_STATUS:
        return True
    if status != 400:
        return False
    try:
        document = response.json()
    except ValueError:
        return False
    error = document.get("error") if isinstance(document, dict) else None
    if not isinstance(error, dict):
        return False
    code = error.get("code")
    if isinstance(code, str) and code in _CONTEXT_OVERFLOW_CODES:
        return True
    message = error.get("message")
    if isinstance(message, str):
        lowered = message.lower()
        return any(phrase in lowered for phrase in _CONTEXT_OVERFLOW_PHRASES)
    return False


def _retry_after(response: httpx.Response) -> float | None:
    """Retry-After delay in seconds or parsed HTTP-date timestamp.

    An unparseable or negative value is treated as absent: the provider communicated
    no usable value, leaving delay determination to the retry policy.
    """
    raw = response.headers.get("Retry-After", "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        seconds = _seconds_until(raw)
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _seconds_until(http_date: str) -> float | None:
    """Seconds remaining until the target HTTP-date timestamp."""
    try:
        moment = parsedate_to_datetime(http_date)
    except (TypeError, ValueError, IndexError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max(0.0, (moment - _utc_now()).total_seconds())


def _utc_now() -> datetime:
    """Current timestamp in UTC."""
    return datetime.now(UTC)


def _document(response: httpx.Response, *, api_key: str | None, secrets: tuple[str, ...] = ()) -> dict[str, Any]:
    """Successful response JSON body."""
    try:
        document = response.json()
    except ValueError:
        raise LLMResponseFormatError(
            "ответ провайдера не является JSON",
            raw_content=None,
        ) from None
    if not isinstance(document, dict):
        raise LLMResponseFormatError(
            "ответ провайдера не похож на ответ генерации",
            raw_content=None,
        )
    return document


def _choice(document: dict[str, Any]) -> dict[str, Any]:
    """First generation choice from the model response."""
    choices = document.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseFormatError("ответ провайдера не содержит вариантов генерации")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMResponseFormatError("вариант генерации в ответе провайдера повреждён")
    return first


def _content(
    choice: dict[str, Any],
    *,
    truncated: bool = False,
    finish_reason: str | None = None,
    stage: str = "unknown",
) -> str:
    """Structured response message text."""
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        reason_suffix = f" (finish_reason={finish_reason})" if finish_reason else ""
        if truncated:
            raise LLMResponseFormatError(
                f"модель вернула ответ без содержимого; обрыв ответа по лимиту токенов{reason_suffix}",
                truncated=True,
                violation=Violation(
                    "provider_truncated",
                    stage,
                    safe_message="Ответ оборван по лимиту токенов",
                ),
            )
        raise LLMResponseFormatError(
            f"модель вернула ответ без содержимого{reason_suffix}",
            truncated=False,
        )
    return content


def _finish_reason(choice: dict[str, Any]) -> str | None:
    """Generation finish reason reported by provider, if present."""
    reason = choice.get("finish_reason")
    return reason if isinstance(reason, str) else None


def _model(document: dict[str, Any], *, fallback: str) -> str:
    """Model name reported by provider for this call.

    Compatible gateways often substitute actual model identifiers, which should
    be accurately recorded in call logs (PRD § 24).
    """
    model = document.get("model")
    return model if isinstance(model, str) and model.strip() else fallback


def _nonnegative_int(value: Any) -> int | None:
    """Returns non-negative integer token count, rejecting booleans and invalid types."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _usage(document: dict[str, Any]) -> TokenUsage | None:
    """Token usage metrics reported by provider (PRD § 24)."""
    usage = document.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt = _nonnegative_int(usage.get("prompt_tokens"))
    completion = _nonnegative_int(usage.get("completion_tokens"))
    if prompt is None and completion is None:
        return None
    prompt_details = usage.get("prompt_tokens_details")
    cached = (
        _nonnegative_int(prompt_details.get("cached_tokens"))
        if isinstance(prompt_details, dict)
        else None
    )
    if cached is None:
        cached = _nonnegative_int(usage.get("cached_tokens"))
    if cached is None:
        cached = _nonnegative_int(usage.get("cached_prompt_tokens"))
    completion_details = usage.get("completion_tokens_details")
    reasoning = (
        _nonnegative_int(completion_details.get("reasoning_tokens"))
        if isinstance(completion_details, dict)
        else None
    )
    if reasoning is None:
        reasoning = _nonnegative_int(usage.get("reasoning_tokens"))
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_prompt_tokens=cached,
        reasoning_tokens=reasoning,
    )


def _cost(document: dict[str, Any]) -> Decimal | None:
    """Call cost reported by provider if supported by gateway."""
    usage = document.get("usage")
    if not isinstance(usage, dict):
        return None
    value = usage.get("cost")
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
        return None
    cost = Decimal(str(value))
    return cost if cost.is_finite() and cost >= 0 else None


def safe_detail(text: str, *, api_key: str | None, secrets: tuple[str, ...] = ()) -> str:
    """Redacts secrets and API keys prior to truncating technical details."""
    for secret in sorted((*secrets, *((api_key,) if api_key else ())), key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return text


def _detail(response: httpx.Response, *, api_key: str | None, secrets: tuple[str, ...] = ()) -> str:
    """Appended provider response snippet for technical error details."""
    try:
        text = safe_detail(response.text, api_key=api_key, secrets=secrets).strip()
    except (UnicodeDecodeError, httpx.ResponseNotRead):
        return ""
    return f": {text[:_DETAIL_LIMIT]}" if text else ""


__all__ = ["OpenAICompatibleLLMClient"]
