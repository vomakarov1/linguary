"""Unit tests for response and request truncation metadata in `LoggingLLMClient`."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from linguary.adapters.llm.logging import LoggingLLMClient
from linguary.application.diagnostics import Diagnostics, DiagnosticsPolicy
from linguary.application.ports.llm import LLMRequest, LLMResponse
from linguary.cli import app as cli_app
from linguary.domain import LLMCallLog, LLMCallStage


class _RecordingUoW:
    """Minimal unit of work capturing persisted `LLMCallLog` entries and diagnostic updates."""

    def __init__(self) -> None:
        self.logged_entries: list[LLMCallLog] = []
        self.updated_metadata: dict[str, dict[str, object]] = {}
        self.stored_bodies: dict[str, str | None] = {}
        self._work = SimpleNamespace(
            purge_diagnostics=lambda **_kw: 0,
        )

    def _add(self, entry: LLMCallLog) -> None:
        self.logged_entries.append(entry)
        self.updated_metadata[entry.id] = dict(entry.diagnostic_meta)

    def _diagnostic_record(self, *, call_id: str | None = None, attempt_id: str | None = None):
        for entry in reversed(self.logged_entries):
            if call_id is not None and entry.id == call_id:
                return {
                    "call_id": entry.id,
                    "book_id": entry.book_id,
                    "stage": entry.stage.value,
                    "started_at": entry.started_at,
                    "metadata": self.updated_metadata.get(entry.id, dict(entry.diagnostic_meta)),
                    "body": self.stored_bodies.get(entry.id),
                }
            if attempt_id is not None and entry.attempt_id == attempt_id:
                return {
                    "call_id": entry.id,
                    "book_id": entry.book_id,
                    "stage": entry.stage.value,
                    "started_at": entry.started_at,
                    "metadata": self.updated_metadata.get(entry.id, dict(entry.diagnostic_meta)),
                    "body": self.stored_bodies.get(entry.id),
                }
        return None

    def _update_diagnostics(self, call_id: str, *, metadata: dict[str, object]) -> None:
        self.updated_metadata[call_id] = dict(metadata)

    def _store_body(self, call_id: str, body: str | None) -> None:
        self.stored_bodies[call_id] = body

    @contextmanager
    def transaction(self):
        yield SimpleNamespace(
            llm_calls=SimpleNamespace(
                add=self._add,
                enforce_diagnostics_policy=lambda *_a, **_kw: None,
                diagnostic_record=self._diagnostic_record,
                update_diagnostics=self._update_diagnostics,
                store_diagnostic_body=self._store_body,
            ),
            work=self._work,
        )

    @contextmanager
    def read_transaction(self):
        with self.transaction() as tx:
            yield tx


@pytest.mark.asyncio
async def test_resolved_body_meta_not_overwritten_by_stale_outcome_meta() -> None:
    uow = _RecordingUoW()
    Diagnostics(uow, policy=DiagnosticsPolicy(bodies_enabled=True, max_body_bytes=64))  # type: ignore[arg-type]

    raw_content = '{"translated": "' + ("a" * 300) + '"}'
    raw_bytes = len(raw_content.encode("utf-8"))
    inner = AsyncMock()
    inner.generate.return_value = LLMResponse(
        payload=object(),
        provider="fake",
        model="fake-model",
        raw_content=raw_content,
        body_meta={"redacted": False, "truncated": False},
    )

    client = LoggingLLMClient(
        inner=inner,
        unit_of_work=uow,  # type: ignore[arg-type]
        provider="fake",
        model="fake-model",
        debug_payloads=True,
    )
    request = LLMRequest.for_translation(
        instructions="Translate",
        input_text="Short input",
    ).with_logging(book_id="book-trunc", stage=LLMCallStage.TRANSLATION_UNIT)

    await client.generate(request)

    assert len(uow.logged_entries) == 1
    meta = uow.logged_entries[0].diagnostic_meta
    assert meta["body_meta"]["truncated"] is True
    assert meta["body_meta"]["original_bytes"] == raw_bytes
    assert meta["response_truncated"] is True
    assert meta["response_original_bytes"] == raw_bytes


def test_truncated_request_sets_request_truncated_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    uow = _RecordingUoW()
    Diagnostics(uow, policy=DiagnosticsPolicy(bodies_enabled=True, max_body_bytes=64))  # type: ignore[arg-type]

    inner = AsyncMock()
    inner.generate.return_value = LLMResponse(
        payload=object(),
        provider="fake",
        model="fake-model",
        raw_content='{"ok": true}',
        body_meta={
            "redacted": False,
            "redacted_count": 0,
            "truncated": False,
            "original_bytes": 12,
            "stored_bytes": 12,
        },
    )

    client = LoggingLLMClient(
        inner=inner,
        unit_of_work=uow,  # type: ignore[arg-type]
        provider="fake",
        model="fake-model",
        debug_payloads=True,
    )
    repair = ("Fix block b1 immediately",)
    input_text = "Long source text " * 15
    raw_input = input_text + "\n\n" + "\n\n".join(repair)
    raw_input_bytes = len(raw_input.encode("utf-8"))

    request = replace(
        LLMRequest.for_translation(
            instructions="Translate",
            input_text=input_text,
        ).with_logging(book_id="book-req-trunc", stage=LLMCallStage.TRANSLATION_UNIT),
        attempt=2,
        repair_instructions=repair,
    )

    asyncio.run(client.generate(request))

    assert len(uow.logged_entries) == 1
    meta = uow.logged_entries[0].diagnostic_meta
    assert meta["request_truncated"] is True
    assert meta["request_original_bytes"] == raw_input_bytes
    assert "response_truncated" not in meta

    # Verify `cli diagnostics show` keeps strict JSON output on stdout with the truncation flags.
    class _StubDiagApp:
        diagnostics = SimpleNamespace(
            read=lambda _bid, _cid: {
                "call_id": "call-1",
                "metadata": meta,
            }
        )

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli_app, "_application", lambda _args: _StubDiagApp())
    parser = cli_app._parser()
    assert cli_app._diagnostics(parser.parse_args(["diagnostics", "show", "book-req-trunc", "call-1"])) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["metadata"]["request_truncated"] is True
    assert parsed["metadata"]["request_original_bytes"] == raw_input_bytes
