"""Unit tests for loopback correlation headers in OpenAICompatibleLLMClient (WP7)."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import httpx
import pytest

from linguary.adapters.config import LLMSettings
from linguary.adapters.llm import OpenAICompatibleLLMClient, openai_compatible
from linguary.application.ports.llm import LLMRequest
from linguary.domain.llm_log import CallContext

API_KEY = "test-secret-key"


def _settings(base_url: str) -> LLMSettings:
    return LLMSettings(
        base_url=base_url,
        model="test-model",
        api_key=API_KEY,
        proxy_mode="direct",
    )


def _translation_completion() -> dict[str, Any]:
    content = json.dumps(
        {
            "blocks": [
                {
                    "source_block_id": "block-1",
                    "treatment": "TRANSLATE",
                    "translated_text": "Привет, мир.",
                    "glossary_hints": [],
                }
            ],
            "language_notes": [],
        },
        ensure_ascii=False,
    )
    return {
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }


def _call_context() -> CallContext:
    return CallContext(
        conditions_id="11111111-1111-4111-8111-111111111111",
        stage="translation_unit",
        scope_id="scope-ch1-u1",
        ordered_block_ids=("block-1",),
        attempt_id="22222222-2222-4222-8222-222222222222",
        generation=1,
        assigned_model="test-model",
        prompt_hash="a" * 64,
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8787/v1", True),
        ("http://127.0.0.2:8000/v1", True),
        ("http://localhost:8787/v1", True),
        ("http://LOCALHOST.:8787/v1", True),
        ("http://[::1]:8787/v1", True),
        ("http://[::ffff:127.0.0.1]:8787/v1", True),
        ("https://openrouter.ai/api/v1", False),
        ("https://api.openai.com/v1", False),
        ("http://localhost.evil.com/v1", False),
        ("http://127.0.0.1.evil.com/v1", False),
        ("http://[::1", False),
        ("", False),
    ],
)
def test_is_loopback_url_classification(url: str, expected: bool) -> None:
    assert openai_compatible.is_loopback_url(url) is expected


def test_headers_helper_accepts_optional_extra_headers() -> None:
    cfg = _settings("http://127.0.0.1:8787/v1")

    base = openai_compatible._headers(cfg)
    assert base == {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    merged = openai_compatible._headers(
        cfg,
        extra_headers={
            "X-Linguary-Attempt-Id": "attempt-1",
            "X-Linguary-Scope-Id": "scope-1",
            "X-Linguary-Stage": "chapter_analysis",
            "Authorization": "Bearer hijack",
        },
    )
    assert merged["Authorization"] == f"Bearer {API_KEY}"
    assert merged["Content-Type"] == "application/json"
    assert merged["X-Linguary-Attempt-Id"] == "attempt-1"
    assert merged["X-Linguary-Scope-Id"] == "scope-1"
    assert merged["X-Linguary-Stage"] == "chapter_analysis"


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:8787/v1",
        "http://localhost:8787/v1",
        "http://[::1]:8787/v1",
    ],
)
@pytest.mark.parametrize("max_request_bytes", [None, 200_000])
async def test_loopback_sends_correlation_headers_on_post_and_post_bytes(
    base_url: str, max_request_bytes: int | None
) -> None:
    seen_headers: list[httpx.Headers] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        seen_headers.append(http_request.headers)
        return httpx.Response(200, json=_translation_completion())

    client = OpenAICompatibleLLMClient(
        settings=_settings(base_url),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    ctx = _call_context()
    request = replace(
        LLMRequest.for_translation(
            instructions="Переводи",
            input_text="block-1: Hello, world.",
        ),
        call_context=ctx,
        max_request_bytes=max_request_bytes,
    )
    try:
        await client.generate(request)
    finally:
        await client.aclose()

    assert len(seen_headers) == 1
    headers = seen_headers[0]
    assert headers.get("x-linguary-attempt-id") == ctx.attempt_id
    assert headers.get("x-linguary-scope-id") == ctx.scope_id
    assert headers.get("x-linguary-stage") == ctx.stage


@pytest.mark.parametrize(
    "base_url",
    [
        "https://openrouter.ai/api/v1",
        "https://api.openai.com/v1",
    ],
)
@pytest.mark.parametrize("max_request_bytes", [None, 200_000])
async def test_external_urls_never_send_correlation_headers(
    base_url: str, max_request_bytes: int | None
) -> None:
    seen_headers: list[httpx.Headers] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        seen_headers.append(http_request.headers)
        return httpx.Response(200, json=_translation_completion())

    client = OpenAICompatibleLLMClient(
        settings=_settings(base_url),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    request = replace(
        LLMRequest.for_translation(
            instructions="Переводи",
            input_text="block-1: Hello, world.",
        ),
        call_context=_call_context(),
        max_request_bytes=max_request_bytes,
    )
    try:
        await client.generate(request)
    finally:
        await client.aclose()

    assert len(seen_headers) == 1
    header_names = {k.lower() for k in seen_headers[0].keys()}
    assert "x-linguary-attempt-id" not in header_names
    assert "x-linguary-scope-id" not in header_names
    assert "x-linguary-stage" not in header_names


async def test_loopback_without_call_context_omits_correlation_headers() -> None:
    seen_headers: list[httpx.Headers] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        seen_headers.append(http_request.headers)
        return httpx.Response(200, json=_translation_completion())

    client = OpenAICompatibleLLMClient(
        settings=_settings("http://127.0.0.1:8787/v1"),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    request = replace(
        LLMRequest.for_translation(
            instructions="Переводи",
            input_text="block-1: Hello, world.",
        ),
        call_context=None,
    )
    try:
        await client.generate(request)
    finally:
        await client.aclose()

    assert len(seen_headers) == 1
    header_names = {k.lower() for k in seen_headers[0].keys()}
    assert "x-linguary-attempt-id" not in header_names
    assert "x-linguary-scope-id" not in header_names
    assert "x-linguary-stage" not in header_names


async def test_post_and_post_bytes_backward_compatible_without_extra_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(http_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_translation_completion())

    client = OpenAICompatibleLLMClient(
        settings=_settings("http://127.0.0.1:8787/v1"),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        doc1 = await client._post({"model": "test-model", "messages": []})
        doc2 = await client._post_bytes(b'{"model":"test-model","messages":[]}')
        assert doc1["model"] == "test-model"
        assert doc2["model"] == "test-model"
    finally:
        await client.aclose()

    # Legacy 2-argument `_post(self, body)` mock remains compatible for external URLs.
    recorded_bodies: list[dict[str, Any]] = []

    async def legacy_post(self: OpenAICompatibleLLMClient, body: dict[str, Any]) -> dict[str, Any]:
        recorded_bodies.append(body)
        return _translation_completion()

    monkeypatch.setattr(OpenAICompatibleLLMClient, "_post", legacy_post)
    external_client = OpenAICompatibleLLMClient(
        settings=_settings("https://openrouter.ai/api/v1"),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        response = await external_client.generate(
            replace(
                LLMRequest.for_translation(
                    instructions="Переводи",
                    input_text="block-1: Hello, world.",
                ),
                call_context=_call_context(),
            )
        )
        assert len(recorded_bodies) == 1
        assert response.model == "test-model"
    finally:
        await external_client.aclose()
