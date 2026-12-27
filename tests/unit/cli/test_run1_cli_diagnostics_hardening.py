"""Unit tests for Run 1 audit hardening WS-7: CLI, LoggingLLMClient input_text, and composition facades."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from linguary.adapters.config import LLMSettings
from linguary.adapters.llm.logging import LoggingLLMClient
from linguary.adapters.llm.openai_compatible import OpenAICompatibleLLMClient
from linguary.application.diagnostics import Diagnostics, DiagnosticsPolicy
from linguary.application.glossary_review import GlossaryReview, GlossaryReviewItem
from linguary.application.ports.llm import LLMRequest, LLMResponse
from linguary.cli import app as cli_app
from linguary.domain import (
    BookStatus,
    ConceptType,
    LLMCallLog,
    LLMCallStage,
    TermConcept,
    TermStatus,
    TermVariant,
)
from linguary.domain.llm_log import CallContext, Violation


class _InMemoryDiagnosticsUoW:
    """In-memory unit of work for testing LoggingLLMClient + Diagnostics end-to-end."""

    def __init__(self) -> None:
        self.entries: list[LLMCallLog] = []
        self.metadata: dict[str, dict[str, object]] = {}
        self.bodies: dict[str, str | None] = {}

    def _add(self, entry: LLMCallLog) -> None:
        self.entries.append(entry)
        self.metadata[entry.id] = dict(entry.diagnostic_meta or {})

    def _diagnostic_record(
        self, *, call_id: str | None = None, attempt_id: str | None = None
    ) -> dict[str, object] | None:
        for entry in reversed(self.entries):
            if call_id is not None and entry.id == call_id:
                return {
                    "call_id": entry.id,
                    "book_id": entry.book_id,
                    "stage": entry.stage.value,
                    "started_at": entry.started_at,
                    "metadata": self.metadata.get(entry.id),
                    "body": self.bodies.get(entry.id),
                }
            if attempt_id is not None and entry.attempt_id == attempt_id:
                return {
                    "call_id": entry.id,
                    "book_id": entry.book_id,
                    "stage": entry.stage.value,
                    "started_at": entry.started_at,
                    "metadata": self.metadata.get(entry.id),
                    "body": self.bodies.get(entry.id),
                }
        return None

    def _update_diagnostics(self, call_id: str, *, metadata: dict[str, object]) -> None:
        self.metadata[call_id] = dict(metadata)

    def _store_body(self, call_id: str, body: str | None) -> None:
        self.bodies[call_id] = body

    @contextmanager
    def transaction(self):
        yield SimpleNamespace(
            llm_calls=SimpleNamespace(
                add=self._add,
                diagnostic_record=self._diagnostic_record,
                update_diagnostics=self._update_diagnostics,
                store_diagnostic_body=self._store_body,
                enforce_diagnostics_policy=lambda *_a, **_kw: None,
            ),
            work=SimpleNamespace(),
        )


def test_cli_parser_accepts_flagged_and_diagnostics_pretty_decode_body() -> None:
    parser = cli_app._parser()
    ns_g = parser.parse_args(
        ["glossary", "list", "book-1", "--pending-only", "--flagged", "--json"]
    )
    assert ns_g.pending_only is True
    assert ns_g.flagged is True
    assert ns_g.json_output is True

    ns_d = parser.parse_args(
        ["diagnostics", "show", "book-1", "call-1", "--pretty", "--decode-body"]
    )
    assert ns_d.pretty is True
    assert ns_d.decode_body is True


def test_glossary_list_suggested_label_flagged_filter_and_enriched_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    decided_concept = TermConcept(
        id="c-decided",
        book_id="book-gl",
        type=ConceptType.PLACE,
        canonical_source_text="Hogwarts",
        status=TermStatus.APPROVED,
        variants=(
            TermVariant(
                concept_id="c-decided",
                language="ru",
                text="Хогвартс",
                status=TermStatus.APPROVED,
            ),
        ),
    )
    review = GlossaryReview(
        book_id="book-gl",
        book_status=BookStatus.GLOSSARY_REVIEW,
        items=(
            GlossaryReviewItem(
                concept_id="c-decided",
                source_text="Hogwarts",
                type=ConceptType.PLACE,
                suggested_translation="Хогвартс",
                confidence=0.95,
                model_flagged_review=False,
                has_translation_conflict=False,
                requires_review=True,
                mention_count=12,
                chapter_count=3,
                decision=decided_concept,
                suggested_note="мужской род",
                spellings=("Hogwarts", "HOGWARTS"),
                exempt_type_review=False,
            ),
            GlossaryReviewItem(
                concept_id="c-auto",
                source_text="Harry Potter",
                type=ConceptType.PERSON,
                suggested_translation="Гарри Поттер",
                confidence=0.98,
                model_flagged_review=False,
                has_translation_conflict=False,
                requires_review=False,
                is_frequent=True,
                mention_count=20,
                chapter_count=4,
                decision=None,
                suggested_note="мужской род",
                spellings=("Harry Potter", "Harry"),
                exempt_type_review=True,
            ),
            GlossaryReviewItem(
                concept_id="c-await-flagged",
                source_text="Diagon Alley",
                type=ConceptType.PLACE,
                suggested_translation="Косой переулок",
                confidence=0.72,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=True,
                mention_count=4,
                chapter_count=1,
                decision=None,
                suggested_note="игра слов: diagonally",
                spellings=("Diagon Alley",),
                exempt_type_review=False,
            ),
            GlossaryReviewItem(
                concept_id="c-await-unflagged",
                source_text="Privet Drive",
                type=ConceptType.PLACE,
                suggested_translation="Тисовая улица",
                confidence=0.65,
                model_flagged_review=False,
                has_translation_conflict=True,
                requires_review=True,
                mention_count=6,
                chapter_count=2,
                decision=None,
                suggested_note="",
                spellings=("Privet Drive", "Privet Dr."),
                exempt_type_review=False,
            ),
            GlossaryReviewItem(
                concept_id="c-suggested-flagged",
                source_text="cauldron",
                type=ConceptType.TERM,
                suggested_translation="котёл",
                confidence=0.91,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=False,
                is_frequent=False,
                mention_count=2,
                chapter_count=1,
                decision=None,
                suggested_note="ведьмин котёл",
                spellings=("cauldron", "cauldrons"),
                exempt_type_review=False,
            ),
        ),
    )

    class _StubApp:
        approve_glossary = SimpleNamespace(review=lambda _bid: review)

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli_app, "_application", lambda _args: _StubApp())
    parser = cli_app._parser()

    # 1. Text mode shows (suggested) instead of (pending) for non-mandatory, non-awaiting items.
    assert cli_app._glossary_list(parser.parse_args(["glossary", "list", "book-gl"])) == 0
    text_out = capsys.readouterr().out
    assert "- c-decided: Hogwarts -> Хогвартс (approved)" in text_out
    assert "- c-auto: Harry Potter -> Гарри Поттер (auto_mandatory)" in text_out
    assert "- c-await-flagged: Diagon Alley -> Косой переулок (pending) [review]" in text_out
    assert "- c-suggested-flagged: cauldron -> котёл (suggested)" in text_out
    assert "cauldron -> котёл (pending)" not in text_out

    # 2. --flagged alone returns all model_flagged_review items (both pending and suggested).
    assert (
        cli_app._glossary_list(
            parser.parse_args(["glossary", "list", "book-gl", "--flagged", "--json"])
        )
        == 0
    )
    flagged_payload = json.loads(capsys.readouterr().out)
    assert [it["concept_id"] for it in flagged_payload["items"]] == [
        "c-await-flagged",
        "c-suggested-flagged",
    ]
    first_item, second_item = flagged_payload["items"]
    assert first_item["model_flagged_review"] is True
    assert first_item["model_doubts"] is False
    assert first_item["confidence"] == 0.72
    assert first_item["mention_count"] == 4
    assert first_item["suggested_note"] == "игра слов: diagonally"
    assert first_item["spellings"] == ["Diagon Alley"]

    assert second_item["model_flagged_review"] is True
    assert second_item["model_doubts"] is True
    assert second_item["confidence"] == 0.91
    assert second_item["mention_count"] == 2
    assert second_item["suggested_note"] == "ведьмин котёл"
    assert second_item["spellings"] == ["cauldron", "cauldrons"]

    # 3. --pending-only --flagged applies strict AND intersection.
    assert (
        cli_app._glossary_list(
            parser.parse_args(
                ["glossary", "list", "book-gl", "--pending-only", "--flagged", "--json"]
            )
        )
        == 0
    )
    both_payload = json.loads(capsys.readouterr().out)
    assert [it["concept_id"] for it in both_payload["items"]] == ["c-await-flagged"]


def test_diagnostics_show_pretty_and_decode_body(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_json_body = '{"blocks": [{"id": "b1", "text": "Привет"}]}'
    records = {
        "call-json": {
            "metadata": {"call_id": "call-json", "stage": "translation_unit"},
            "body": raw_json_body,
            "body_status": "available",
        },
        "call-text": {
            "metadata": {"call_id": "call-text", "stage": "translation_unit"},
            "body": "not valid json",
            "body_status": "available",
        },
        "call-none": {
            "metadata": {"call_id": "call-none", "stage": "translation_unit"},
            "body": None,
            "body_status": "unavailable",
        },
    }

    class _StubDiagApp:
        diagnostics = SimpleNamespace(read=lambda _bid, cid: dict(records[cid]))

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli_app, "_application", lambda _args: _StubDiagApp())
    parser = cli_app._parser()

    # --pretty --decode-body with JSON body
    assert (
        cli_app._diagnostics(
            parser.parse_args(
                ["diagnostics", "show", "book-1", "call-json", "--pretty", "--decode-body"]
            )
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "\n  " in out
    assert "Привет" in out
    parsed = json.loads(out)
    assert parsed["body"] == raw_json_body
    assert parsed["body_parsed"] == {"blocks": [{"id": "b1", "text": "Привет"}]}

    # --decode-body with non-JSON body preserves body and omits body_parsed
    assert (
        cli_app._diagnostics(
            parser.parse_args(
                ["diagnostics", "show", "book-1", "call-text", "--decode-body"]
            )
        )
        == 0
    )
    parsed_text = json.loads(capsys.readouterr().out)
    assert parsed_text["body"] == "not valid json"
    assert "body_parsed" not in parsed_text

    # --decode-body with None body preserves None and omits body_parsed
    assert (
        cli_app._diagnostics(
            parser.parse_args(
                ["diagnostics", "show", "book-1", "call-none", "--decode-body"]
            )
        )
        == 0
    )
    parsed_none = json.loads(capsys.readouterr().out)
    assert parsed_none["body"] is None
    assert "body_parsed" not in parsed_none


@pytest.mark.asyncio
async def test_logging_llm_client_records_attempt1_input_text_and_respects_finalization() -> None:
    uow = _InMemoryDiagnosticsUoW()
    diagnostics = Diagnostics(
        uow, policy=DiagnosticsPolicy(bodies_enabled=True, max_body_bytes=4096)  # type: ignore[arg-type]
    )
    inner = AsyncMock()
    inner.generate.return_value = LLMResponse(
        payload=object(),
        provider="fake",
        model="fake-model",
        raw_content='{"ok": true}',
        body_meta={
            "body_status": "available",
            "redacted": False,
            "redacted_count": 0,
            "truncated": False,
            "original_bytes": 12,
            "stored_bytes": 12,
        },
    )

    seq = iter(range(1, 10))
    client = LoggingLLMClient(
        inner=inner,
        unit_of_work=uow,  # type: ignore[arg-type]
        provider="fake",
        model="fake-model",
        id_factory=lambda: f"call-{next(seq)}",
        clock=lambda: datetime(2026, 12, 27, tzinfo=UTC),
        debug_payloads=True,
    )

    # 1. attempt=1, success=True, then finalized as rejected -> input_text preserved, instructions_sha256 fallback set.
    req1 = LLMRequest.for_translation(
        instructions="Translate carefully",
        input_text="Chapter 1 paragraph text",
    ).with_logging(book_id="book-1", stage=LLMCallStage.TRANSLATION_UNIT)
    assert req1.attempt == 1
    assert req1.repair_instructions == ()
    resp1 = await client.generate(req1)
    assert resp1.call_id == "call-1"

    diagnostics.finalize_attempt(
        None,
        "rejected",
        violation=Violation(
            rule_code="reader_text",
            stage="translation_unit",
            scope="unit",
            safe_message="reader_text: rejected",
        ),
        call_id=resp1.call_id,
    )
    meta1 = uow.metadata["call-1"]
    assert meta1["decision"] == "rejected"
    assert meta1["input_text"] == "Chapter 1 paragraph text"
    assert meta1["instructions_sha256"] == sha256(b"Translate carefully").hexdigest()

    # 2. attempt=1, success=True, then finalized as accepted with retain_accepted=False -> input_text cleared.
    req2 = LLMRequest.for_translation(
        instructions="Translate second",
        input_text="Chapter 2 paragraph text",
    ).with_logging(book_id="book-1", stage=LLMCallStage.TRANSLATION_UNIT)
    resp2 = await client.generate(req2)
    assert resp2.call_id == "call-2"
    assert uow.metadata["call-2"]["input_text"] == "Chapter 2 paragraph text"

    diagnostics.finalize_attempt(
        None,
        "accepted",
        call_id=resp2.call_id,
        retain_accepted=False,
    )
    meta2 = uow.metadata["call-2"]
    assert meta2["decision"] == "accepted"
    assert "input_text" not in meta2

    # 3. With call_context present, instructions_sha256 fallback is omitted (context.prompt_hash already carries it).
    ctx = CallContext(
        conditions_id=str(uuid4()),
        stage="translation_unit",
        scope_id="scope-1",
        ordered_block_ids=("b1",),
        attempt_id=str(uuid4()),
        generation=0,
        assigned_model="fake-model",
        prompt_hash="0" * 64,
        run_id="run-1",
        task_id="task-1",
        root_id=str(uuid4()),
        policy_version="v1",
    )
    req3 = replace(
        LLMRequest.for_translation(
            instructions="Translate with context",
            input_text="Chapter 3 text",
        ).with_logging(book_id="book-1", stage=LLMCallStage.TRANSLATION_UNIT),
        call_context=ctx,
    )
    resp3 = await client.generate(req3)
    assert resp3.call_id == "call-3"
    meta3 = uow.metadata["call-3"]
    assert meta3["input_text"] == "Chapter 3 text"
    assert "instructions_sha256" not in meta3
    assert meta3["context"]["prompt_hash"] == sha256(b"Translate with context").hexdigest()

    # 4. With debug_payloads=False, attempt=1 never stores input_text.
    quiet_client = LoggingLLMClient(
        inner=inner,
        unit_of_work=uow,  # type: ignore[arg-type]
        provider="fake",
        model="fake-model",
        id_factory=lambda: f"call-{next(seq)}",
        clock=lambda: datetime(2026, 12, 27, tzinfo=UTC),
        debug_payloads=False,
    )
    resp4 = await quiet_client.generate(req1)
    assert resp4.call_id == "call-4"
    assert "input_text" not in uow.metadata["call-4"]

    # 5. With bodies_enabled=False, attempt=1 never stores input_text even when debug_payloads=True.
    Diagnostics(
        uow, policy=DiagnosticsPolicy(bodies_enabled=False, max_body_bytes=4096)  # type: ignore[arg-type]
    )
    resp5 = await client.generate(req1)
    assert resp5.call_id == "call-5"
    assert "input_text" not in uow.metadata["call-5"]


@pytest.mark.asyncio
async def test_logging_llm_client_redacts_secrets_and_truncates_attempt1_input_text() -> None:
    uow = _InMemoryDiagnosticsUoW()
    Diagnostics(
        uow, policy=DiagnosticsPolicy(bodies_enabled=True, max_body_bytes=120)  # type: ignore[arg-type]
    )
    api_secret = "sk-live-super-secret-token-999"
    proxy_pass = "proxy-pass-xyz"
    settings = LLMSettings(
        model="fake-model",
        api_key=api_secret,
        proxy_mode="custom",
        proxy_url=f"http://bob:{proxy_pass}@127.0.0.1:8888",
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "fake-model",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "blocks": [
                                        {
                                            "source_block_id": "b1",
                                            "treatment": "READ_AS_IS",
                                            "translated_text": None,
                                            "glossary_hints": [],
                                        }
                                    ],
                                    "language_notes": [],
                                }
                            )
                        }
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        inner = OpenAICompatibleLLMClient(settings=settings, http_client=http)
        client = LoggingLLMClient(
            inner=inner,
            unit_of_work=uow,  # type: ignore[arg-type]
            provider="openai_compatible",
            model="fake-model",
            id_factory=lambda: "call-redacted",
            clock=lambda: datetime(2026, 12, 27, tzinfo=UTC),
            debug_payloads=True,
        )
        raw_input = (
            f"key={api_secret} proxy={proxy_pass} "
            "Authorization: Bearer top-secret-bearer "
            "https://alice:urlpass@example.com/v1 "
            + ("x" * 200)
        )
        req = LLMRequest.for_translation(
            instructions="Translate",
            input_text=raw_input,
        ).with_logging(book_id="book-1", stage=LLMCallStage.TRANSLATION_UNIT)
        await client.generate(req)

    meta = uow.metadata["call-redacted"]
    stored = meta["input_text"]
    assert isinstance(stored, str)
    for forbidden in (api_secret, proxy_pass, "top-secret-bearer", "urlpass"):
        assert forbidden not in stored
    assert "[REDACTED]" in stored
    assert len(stored.encode("utf-8")) <= 120
    assert meta["request_truncated"] is True
    assert meta["request_original_bytes"] == len(raw_input.encode("utf-8"))


@pytest.mark.asyncio
async def test_logging_llm_client_redacts_secrets_through_production_wrapper_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MAJ-1 regression: ConfiguredLLMClient.client_for + RateLimitedLLMClient redacts input_text, repair_instructions, and response body."""
    from linguary.adapters.llm.rate_limit import RateLimitedLLMClient
    from linguary.composition.llm import ConfiguredLLMClient

    uow = _InMemoryDiagnosticsUoW()
    Diagnostics(
        uow, policy=DiagnosticsPolicy(bodies_enabled=True, max_body_bytes=4096)  # type: ignore[arg-type]
    )
    api_secret = "sk-live-prod-chain-secret-777"
    proxy_pass = "proxy-chain-pass-888"
    url_secret = "repair-url-pass-999"
    settings = LLMSettings(
        model="gpt-test",
        api_key=api_secret,
        proxy_mode="custom",
        proxy_url=f"http://proxyuser:{proxy_pass}@127.0.0.1:8888",
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "blocks": [
                                        {
                                            "source_block_id": "b1",
                                            "treatment": "READ_AS_IS",
                                            "translated_text": None,
                                            "glossary_hints": [],
                                        }
                                    ],
                                    "language_notes": [
                                        {
                                            "source_block_id": "b1",
                                            "original_excerpt": "echo",
                                            "translated_excerpt": None,
                                            "note": f"leaked {api_secret} and {proxy_pass}",
                                        }
                                    ],
                                }
                            )
                        }
                    }
                ],
            },
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *_a, **_kw: real_async_client(transport=httpx.MockTransport(handler)),
    )

    configured = ConfiguredLLMClient(settings)
    try:
        bound = configured.client_for("gpt-test")
        rate_limited = RateLimitedLLMClient(inner=bound, requests_per_minute=None)
        # Deliberately omit explicit `secrets=` so `_secrets()` traversal itself is exercised.
        client = LoggingLLMClient(
            inner=rate_limited,
            unit_of_work=uow,  # type: ignore[arg-type]
            provider="openai_compatible",
            model="gpt-test",
            id_factory=lambda: "call-prod-chain",
            clock=lambda: datetime(2026, 12, 27, tzinfo=UTC),
            debug_payloads=True,
        )

        # Even before `_connected()` initializes `_clients`, `_secrets()` must find both API key and proxy credentials.
        discovered = client._secrets()
        assert api_secret in discovered
        assert proxy_pass in discovered

        req = replace(
            LLMRequest.for_translation(
                instructions="Translate",
                input_text=f"Paragraph with {api_secret} and {proxy_pass}",
            ).with_logging(book_id="book-1", stage=LLMCallStage.TRANSLATION_UNIT),
            attempt=2,
            repair_instructions=(
                f"Fix b1 without leaking {api_secret}, {proxy_pass}, or https://alice:{url_secret}@example.com/v1",
            ),
        )
        resp = await client.generate(req)
    finally:
        await configured.aclose()

    meta = uow.metadata["call-prod-chain"]
    stored_input = meta["input_text"]
    stored_repairs = meta["repair_instructions"]
    stored_body = uow.bodies["call-prod-chain"]

    assert isinstance(stored_input, str)
    assert isinstance(stored_repairs, list) and len(stored_repairs) == 1
    assert isinstance(stored_body, str)
    assert isinstance(resp.raw_content, str)

    for forbidden in (api_secret, proxy_pass, url_secret):
        assert forbidden not in stored_input
        assert forbidden not in stored_repairs[0]
        assert forbidden not in stored_body
        assert forbidden not in resp.raw_content
    assert "[REDACTED]" in stored_input
    assert "[REDACTED]" in stored_repairs[0]
    assert "[REDACTED]" in stored_body

    # Non-pre-redacted response (body_meta=None) wrapped behind ConfiguredLLMClient also gets scrubbed by LoggingLLMClient.
    class _UnredactedWrapper:
        def __init__(self, parent: ConfiguredLLMClient) -> None:
            self._parent = parent

        async def generate(self, _request):
            return LLMResponse(
                payload=object(),
                provider="custom",
                model="gpt-test",
                raw_content=f"raw body {api_secret} {proxy_pass}",
                body_meta=None,
            )

    raw_client = LoggingLLMClient(
        inner=_UnredactedWrapper(ConfiguredLLMClient(settings)),  # type: ignore[arg-type]
        unit_of_work=uow,  # type: ignore[arg-type]
        provider="custom",
        model="gpt-test",
        id_factory=lambda: "call-unredacted-body",
        clock=lambda: datetime(2026, 12, 27, tzinfo=UTC),
        debug_payloads=True,
    )
    raw_resp = await raw_client.generate(req)
    assert raw_resp.raw_content is not None
    assert api_secret not in raw_resp.raw_content
    assert proxy_pass not in raw_resp.raw_content
    assert "[REDACTED]" in raw_resp.raw_content

    # Cyclic wrappers must not cause infinite recursion in `_secrets()`.
    class _CyclicA:
        def __init__(self) -> None:
            self.inner: object = None
            self._settings = settings

    class _CyclicB:
        def __init__(self, a: _CyclicA) -> None:
            self._inner = a

    cyc_a = _CyclicA()
    cyc_b = _CyclicB(cyc_a)
    cyc_a.inner = cyc_b
    cyclic_client = LoggingLLMClient(
        inner=cyc_b,  # type: ignore[arg-type]
        unit_of_work=uow,  # type: ignore[arg-type]
        provider="fake",
        model="gpt-test",
    )
    cyclic_secrets = cyclic_client._secrets()
    assert api_secret in cyclic_secrets
    assert proxy_pass in cyclic_secrets


def test_composition_facades_and_view_schema_reexports() -> None:
    from linguary.composition import system_facade, view_schemas
    from linguary.web import illustration_schemas, schemas
    from linguary.web.routes import books, result, system

    assert view_schemas.block_anchor("sec:1/b1") == "block-sec-1-b1"
    assert result.block_anchor is view_schemas.block_anchor
    assert schemas.LLMConfigResponse is view_schemas.LLMConfigResponse
    assert schemas.EpubCheckConfigResponse is view_schemas.EpubCheckConfigResponse
    assert cli_app.LLMConfigResponse is view_schemas.LLMConfigResponse
    assert cli_app.EpubCheckConfigResponse is view_schemas.EpubCheckConfigResponse
    assert illustration_schemas.IllustrationViewResponse is view_schemas.IllustrationViewResponse
    assert (
        illustration_schemas.IllustrationRegistryResponse
        is view_schemas.IllustrationRegistryResponse
    )
    assert books.read_source_language_tag is system_facade.read_source_language_tag
    assert system.test_llm_connection is system_facade.test_llm_connection
    assert hasattr(system_facade, "CONFIG_PATH_VARIABLE")
    assert hasattr(system_facade, "load_settings")
    assert hasattr(system_facade, "SettingsStore")
    assert hasattr(system_facade, "validate_proxy")
