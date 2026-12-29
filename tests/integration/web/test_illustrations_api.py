"""Web API integration tests for optional illustrations (`API-01`, `API-02`, `API-04`, P1.T2)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient

from linguary.adapters.config import AppSettings, CheckSettings, LLMSettings, ServerSettings, StorageSettings
from linguary.application.ports.persistence import BookRecord
from linguary.composition import Application, build_application
from linguary.domain import (
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    ProcessingTask,
    SourceReference,
    SupportStatus,
    TaskStatus,
    TaskType,
)
from linguary.domain.content_plan import canonical_sha
from linguary.domain.illustrations import (
    ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
    LEGACY_ILLUSTRATION_POLICY_VERSION,
    IllustrationGenerationState,
    IllustrationPolicy,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettings,
    RegistryItem,
    format_position_key,
)
from linguary.web import create_app
from linguary.web.labels import (
    ILLUSTRATION_REASON_LABELS,
    ILLUSTRATION_REGISTRY_KIND_LABELS,
    ILLUSTRATION_STATE_LABELS,
    ILLUSTRATION_STYLE_LABELS,
)
from linguary.web.routes import illustrations as illustrations_route
from linguary.web.routes.result import block_anchor
from linguary.web.views import templates


def _seed_book(
    app: Application,
    book_id: str = "book-1",
    *,
    num_sections: int = 3,
    text_prefix: str = "Alice walked under the silver moon.",
) -> CanonicalDocument:
    sections = []
    for idx in range(num_sections):
        sec_id = f"{book_id}-sec-{idx}"
        blk_id = f"{book_id}:blk:{idx}"
        sections.append(
            DocumentSection(
                id=sec_id,
                document_id=book_id,
                title=f"Chapter {idx + 1}",
                order=idx,
                source_resource_path=f"Text/ch{idx + 1}.xhtml",
                blocks=(
                    DocumentBlock(
                        id=blk_id,
                        section_id=sec_id,
                        type=BlockType.PARAGRAPH,
                        order=0,
                        text=f"{text_prefix} Section {idx + 1}.",
                        source_reference=SourceReference(f"Text/ch{idx + 1}.xhtml", "p[0]"),
                        support_status=SupportStatus.SUPPORTED,
                    ),
                ),
            )
        )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title=f"Book {book_id}"),
        source_language="en",
        target_language="ru",
        sections=tuple(sections),
    )
    record = BookRecord(
        id=book_id,
        metadata=BookMetadata(title=f"Book {book_id}"),
        source_language="en",
        target_language="ru",
        status=BookStatus.IMPORTED,
        source_epub_path=f"/tmp/{book_id}.epub",
        created_at=datetime(2026, 11, 1, tzinfo=UTC),
    )
    with app.unit_of_work.transaction() as tx:
        tx.books.add(record)
        tx.documents.save(doc)
    return doc


def _seed_generation_with_chapters(
    app: Application,
    book_id: str,
    doc: CanonicalDocument,
    *,
    with_moments: bool = True,
) -> tuple[str, str]:
    with app.unit_of_work.transaction() as tx:
        head = tx.illustrations.get_head(book_id)
        rev = tx.illustrations.save_settings(
            book_id,
            expected_revision=head.revision_number,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=3,
                model_reference="openai/gpt-5-mini",
                model_prompts="openai/gpt-5",
            ),
        )
        gen, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=rev.id,
            request_key=f"req-{uuid4()}",
            source_sha256="a" * 64,
            source_authority={
                "conditions_id": str(uuid4()),
                "conditions_revision": 1,
                "source_digest": "a" * 64,
                "manifest_sha256": None,
            },
            requested_sections=[s.id for s in doc.ordered_sections],
        )
        specs = []
        for sec in doc.ordered_sections:
            blk = sec.ordered_blocks[0]
            quote = blk.text[:12]
            payload = (
                {
                    "zero_reason_ru": None,
                    "moments": [
                        {
                            "id": f"m-{sec.order}",
                            "scene_id": f"sc-{sec.order}",
                            "title_ru": f"Сцена {sec.order + 1}",
                            "reason_ru": "Ключевой момент главы",
                            "event_ru": "Алиса идёт под луной",
                            "prompt_en": "Monochrome ink illustration of Alice under the silver moon.",
                            "insert_after_block_id": blk.id,
                            "anchors": [
                                {"block_id": blk.id, "start": 0, "end": len(quote), "quote": quote}
                            ],
                            "character_descriptions": [
                                {
                                    "entity_id": "ent-alice",
                                    "name_ru": "Алиса",
                                    "description_ru": "Девушка в плаще",
                                    "description_en": "Young woman in a cloak",
                                    "fact_ids": ["f-1"],
                                    "assumptions_ru": [],
                                }
                            ],
                            "location_descriptions": [],
                            "assumptions_ru": [],
                        }
                    ],
                }
                if with_moments
                else {"zero_reason_ru": "Нет визуально выразительных сцен", "moments": []}
            )
            specs.append(
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.CHAPTER,
                    scope_key=f"chapter:{sec.id}",
                    input_sha256=canonical_sha({"sec": sec.id}),
                    section_id=sec.id,
                    section_order=sec.order,
                    section_title=sec.title,
                    state=IllustrationScopeState.ACCEPTED,
                    output_sha256=canonical_sha(payload),
                    payload=payload,
                    summary={"moment_count": len(payload["moments"])},
                )
            )
        tx.illustrations.upsert_scopes(gen.id, specs)
        tx.illustrations.update_generation_state(
            book_id, gen.id, state=IllustrationGenerationState.READY
        )
        return rev.id, gen.id


def test_settings_never_enqueues_or_calls_llm(
    application: Application, client: TestClient, llm_client
) -> None:
    _seed_book(application)
    resp = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 0,
            "enabled": True,
            "max_per_chapter": 2,
            "style": "monochrome_ink",
            "model_reference": "openai/gpt-5-mini",
            "model_prompts": "openai/gpt-5",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is True
    assert body["settings_revision"] == 1
    assert body["settings"]["max_per_chapter"] == 2
    assert llm_client.requests == []
    with application.unit_of_work.read_transaction() as tx:
        assert tx.tasks.list_for_book("book-1") == ()


def test_get_never_mutates(application: Application, client: TestClient, llm_client) -> None:
    _seed_book(application)
    resp = client.get("/books/book-1/illustrations")
    assert resp.status_code == 200
    assert resp.json()["state"] == "disabled"
    assert resp.json()["settings_revision"] == 0
    assert llm_client.requests == []
    with application.unit_of_work.read_transaction() as tx:
        head = tx.illustrations.get_head("book-1")
        assert head.settings_id is None
        assert head.active_generation_id is None
        assert tx.tasks.list_for_book("book-1") == ()


def test_get_succeeds_without_provider_api_key(tmp_path: Path) -> None:
    app_settings = AppSettings(
        llm=LLMSettings(api_key=None, model=""),
        checks=CheckSettings(),
        storage=StorageSettings(data_root=str(tmp_path / "nokey")),
        server=ServerSettings(),
    )
    built = build_application(settings=app_settings, llm_client=None)
    try:
        _seed_book(built)
        web_app = create_app(application=built, run_background_worker=False)
        with TestClient(web_app, base_url=app_settings.server.base_url) as tc:
            resp = tc.get("/books/book-1/illustrations")
            assert resp.status_code == 200
            data = resp.json()
            assert data["defaults_hint"]["provider_ready"] is False
            assert data["state"] == "disabled"
    finally:
        built.dispose()


def test_paginated_headers_only_one_payload(application: Application, client: TestClient) -> None:
    doc = _seed_book(application, num_sections=5)
    _seed_generation_with_chapters(application, "book-1", doc)

    page1 = client.get("/books/book-1/illustrations?offset=0&limit=2")
    assert page1.status_code == 200
    body1 = page1.json()
    assert len(body1["chapter_headers"]) == 2
    assert body1["pagination"] == {
        "offset": 0,
        "limit": 2,
        "total": 5,
        "next_offset": 2,
        "previous_offset": None,
    }
    assert body1["selected_chapter"] is None

    # Request a section outside the current header page (sec-4 while page shows 0..1).
    selected = client.get("/books/book-1/illustrations?offset=0&limit=2&section_id=book-1-sec-4")
    assert selected.status_code == 200
    body_sel = selected.json()
    assert len(body_sel["chapter_headers"]) == 2
    assert body_sel["selected_chapter"]["section_id"] == "book-1-sec-4"
    assert len(body_sel["selected_chapter"]["moments"]) == 1

    page2 = client.get("/books/book-1/illustrations?offset=4&limit=2")
    assert page2.status_code == 200
    assert page2.json()["pagination"]["previous_offset"] == 2
    assert page2.json()["pagination"]["next_offset"] is None


def test_api01_inline_registry_pagination_and_kind_filter(
    application: Application, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = _seed_book(application, num_sections=1)
    _, gen_id = _seed_generation_with_chapters(application, "book-1", doc)
    with application.unit_of_work.transaction() as tx:
        tx.illustrations.upsert_registry_items(
            gen_id,
            [
                RegistryItem(
                    generation_id=gen_id,
                    kind=IllustrationRegistryKind.ENTITY,
                    item_key="e-1",
                    entity_id="ent-alice",
                    position_key=format_position_key(0, 0, 0),
                    is_back_applicable=False,
                    payload_sha256="1" * 64,
                    payload={"name_ru": "Алиса"},
                ),
                RegistryItem(
                    generation_id=gen_id,
                    kind=IllustrationRegistryKind.FACT,
                    item_key="f-1",
                    entity_id="ent-alice",
                    position_key=format_position_key(0, 0, 1),
                    is_back_applicable=True,
                    payload_sha256="2" * 64,
                    payload={"description_ru": "Зелёные глаза"},
                ),
                RegistryItem(
                    generation_id=gen_id,
                    kind=IllustrationRegistryKind.FACT,
                    item_key="f-2",
                    entity_id="ent-alice",
                    position_key=format_position_key(0, 0, 2),
                    is_back_applicable=False,
                    payload_sha256="3" * 64,
                    payload={"description_ru": "Синий плащ"},
                ),
            ],
        )

    captured: dict[str, object] = {}

    def _fake_render(request, template, **context):
        captured["template"] = template
        captured.update(context)
        return HTMLResponse("<html>ok</html>")

    monkeypatch.setattr(illustrations_route, "render", _fake_render)
    resp = client.get(
        "/books/book-1/illustrations?registry_kind=fact&registry_offset=1&registry_limit=1",
        headers={"Accept": "text/html"},
    )
    assert resp.status_code == 200
    assert captured["template"] == "books/illustrations.html"
    assert captured["requested_generation_id"] is None
    assert captured["registry_kind"] == "fact"
    assert captured["active_tab"] == "illustrations"
    assert captured["page"] == "illustrations"
    reg = captured["registry"]
    assert reg is not None
    assert reg.pagination.total == 2
    assert reg.pagination.offset == 1
    assert reg.pagination.limit == 1
    assert len(reg.items) == 1
    assert reg.items[0].item_key == "f-2"


def test_web_save_preserves_persisted_policy(application: Application, client: TestClient) -> None:
    _seed_book(application)
    settings = IllustrationSettings(enabled=True, model_reference="model-ref", model_prompts="model-prompt")
    payload = {"enabled": True, "model_reference": settings.model_reference, "model_prompts": settings.model_prompts}
    policy = replace(settings.policy, policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION)
    with application.unit_of_work.transaction() as tx:
        revision = tx.illustrations.save_settings(
            "book-1", expected_revision=0, settings=replace(settings, policy=policy),
        )
        active, _ = tx.illustrations.create_or_get_generation(
            "book-1", settings_id=revision.id, request_key="policy-save",
            source_sha256="a" * 64, source_authority={}, requested_sections=(),
        )

    unchanged = client.post("/books/book-1/illustrations/settings", json={
        **payload, "expected_revision": 1, "max_per_chapter": settings.max_per_chapter,
    })
    assert unchanged.status_code == 200
    assert unchanged.json()["settings_revision"] == 1
    assert unchanged.json()["active_generation_id"] == active.id

    changed = client.post("/books/book-1/illustrations/settings", json={
        **payload, "expected_revision": 1, "max_per_chapter": 1,
    })
    assert changed.status_code == 200
    assert changed.json()["settings_revision"] == 2
    with application.unit_of_work.transaction() as tx:
        assert tx.illustrations.get_head("book-1").effective_settings.policy == policy


def test_settings_idempotent_replay_and_bool_int_rejection_for_revision_and_max_per_chapter(
    application: Application, client: TestClient
) -> None:
    _seed_book(application)
    payload = {
        "expected_revision": 0,
        "enabled": True,
        "max_per_chapter": 2,
        "style": "monochrome_ink",
        "model_reference": "openai/gpt-5-mini",
        "model_prompts": "openai/gpt-5",
    }
    first = client.post("/books/book-1/illustrations/settings", json=payload)
    assert first.status_code == 200
    assert first.json()["settings_revision"] == 1

    # Replay with expected_revision=0 (current - 1) and identical payload succeeds idempotently.
    replay = client.post("/books/book-1/illustrations/settings", json=payload)
    assert replay.status_code == 200
    assert replay.json()["settings_revision"] == 1

    # Bool rejected for expected_revision and max_per_chapter.
    bad_rev = client.post(
        "/books/book-1/illustrations/settings",
        json={**payload, "expected_revision": True},
    )
    assert bad_rev.status_code == 422
    assert bad_rev.json() == {"detail": {"reason_code": "invalid_request"}}

    bad_max = client.post(
        "/books/book-1/illustrations/settings",
        json={**payload, "expected_revision": 1, "max_per_chapter": True},
    )
    assert bad_max.status_code == 422
    assert bad_max.json() == {"detail": {"reason_code": "invalid_request"}}

    # Missing enabled in JSON is rejected.
    missing_enabled = client.post(
        "/books/book-1/illustrations/settings",
        json={"expected_revision": 1},
    )
    assert missing_enabled.status_code == 422
    assert missing_enabled.json() == {"detail": {"reason_code": "invalid_request"}}


def test_settings_change_revokes_and_supersedes_while_noop_preserves_generation(
    application: Application, client: TestClient
) -> None:
    doc = _seed_book(application, num_sections=1)
    _, gen_id = _seed_generation_with_chapters(application, "book-1", doc)
    with application.unit_of_work.transaction() as tx:
        tx.tasks.add(
            ProcessingTask(
                id="ill-task-1",
                book_id="book-1",
                task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                scope_id="scope-1",
                status=TaskStatus.PENDING,
                operation_id=f"{gen_id}:a1",
                policy_version="illustration-v1",
            )
        )

    # Identical payload at current revision=1 is a no-op and preserves active generation & task.
    noop = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 1,
            "enabled": True,
            "max_per_chapter": 3,
            "style": "monochrome_ink",
            "model_reference": "openai/gpt-5-mini",
            "model_prompts": "openai/gpt-5",
        },
    )
    assert noop.status_code == 200
    assert noop.json()["settings_revision"] == 1
    assert noop.json()["active_generation_id"] == gen_id

    # Changing max_per_chapter revokes active generation and supersedes its task.
    changed = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 1,
            "enabled": True,
            "max_per_chapter": 2,
            "style": "monochrome_ink",
            "model_reference": "openai/gpt-5-mini",
            "model_prompts": "openai/gpt-5",
        },
    )
    assert changed.status_code == 200
    assert changed.json()["settings_revision"] == 2
    assert changed.json()["active_generation_id"] is None
    with application.unit_of_work.read_transaction() as tx:
        revoked = tx.illustrations.get_generation("book-1", gen_id)
        assert revoked is not None
        assert revoked.state is IllustrationGenerationState.REVOKED
        assert revoked.reason_code == IllustrationReasonCode.SETTINGS_CHANGED.value
        task = tx.tasks.get("ill-task-1")
        assert task is not None
        assert task.status is TaskStatus.SUPERSEDED
        assert task.last_error is None


def test_settings_form_unchecked_enabled_validation_limits_and_control_char_rejection(
    application: Application, client: TestClient
) -> None:
    _seed_book(application)
    # Unchecked checkbox (no 'enabled' field) -> disabled; whitespace models -> null.
    resp = client.post(
        "/books/book-1/illustrations/settings",
        data={
            "expected_revision": "0",
            "max_per_chapter": "2",
            "model_reference": "   ",
            "model_prompts": "",
        },
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["enabled"] is False
    assert data["settings"]["model_reference"] is None
    assert data["settings"]["model_prompts"] is None

    # Model > 200 chars rejected.
    too_long = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 1,
            "enabled": False,
            "max_per_chapter": 2,
            "model_reference": "m" * 201,
            "model_prompts": None,
        },
    )
    assert too_long.status_code == 422
    assert too_long.json() == {"detail": {"reason_code": "invalid_request"}}

    # Control char rejected (no silent stripping).
    ctrl = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 1,
            "enabled": False,
            "max_per_chapter": 2,
            "model_reference": "gpt-5\nmini",
            "model_prompts": None,
        },
    )
    assert ctrl.status_code == 422
    assert ctrl.json() == {"detail": {"reason_code": "invalid_request"}}

    # Enabled without both models rejected.
    missing_model = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 1,
            "enabled": True,
            "max_per_chapter": 2,
            "model_reference": "gpt-5",
            "model_prompts": None,
        },
    )
    assert missing_model.status_code == 422


def test_settings_return_params_validated_before_mutation_html_303_and_forbidden_in_json(
    application: Application, client: TestClient
) -> None:
    _seed_book(application)
    # return_* forbidden in JSON.
    json_with_return = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 0,
            "enabled": False,
            "max_per_chapter": 3,
            "return_offset": 0,
        },
    )
    assert json_with_return.status_code == 422
    assert json_with_return.json() == {"detail": {"reason_code": "invalid_request"}}

    # Invalid return_limit in HTML form must fail BEFORE DB mutation.
    bad_return = client.post(
        "/books/book-1/illustrations/settings",
        data={
            "expected_revision": "0",
            "max_per_chapter": "2",
            "return_limit": "999",
        },
        headers={"Accept": "text/html"},
        follow_redirects=False,
    )
    assert bad_return.status_code == 422
    assert "text/html" in bad_return.headers["content-type"]
    with application.unit_of_work.read_transaction() as tx:
        assert tx.illustrations.get_head("book-1").revision_number == 0

    # Valid HTML form -> 303 redirect preserving encoded return_*.
    ok_form = client.post(
        "/books/book-1/illustrations/settings",
        data={
            "expected_revision": "0",
            "max_per_chapter": "2",
            "return_offset": "10",
            "return_limit": "20",
            "return_section_id": "book-1-sec-0",
        },
        headers={"Accept": "text/html"},
        follow_redirects=False,
    )
    assert ok_form.status_code == 303
    assert (
        ok_form.headers["location"]
        == "/books/book-1/illustrations?offset=10&limit=20&section_id=book-1-sec-0"
    )


def test_invalid_query_params_return_reason_code_422_json_and_safe_html(
    application: Application, client: TestClient
) -> None:
    _seed_book(application)
    for url in (
        "/books/book-1/illustrations?unknown=1",
        "/books/book-1/illustrations?offset=-1",
        "/books/book-1/illustrations?offset=%C2%B2",
        f"/books/book-1/illustrations?offset={'1' * 5000}",
        "/books/book-1/illustrations?limit=99",
        "/books/book-1/illustrations?limit=1&limit=2",
        "/books/book-1/illustrations?registry_kind=bogus",
    ):
        resp_json = client.get(url)
        assert resp_json.status_code == 422
        assert resp_json.json() == {"detail": {"reason_code": "invalid_request"}}

        resp_html = client.get(url, headers={"Accept": "text/html"})
        assert resp_html.status_code == 422
        assert "text/html" in resp_html.headers["content-type"]
        assert "Запрос заполнен неверно" in resp_html.text


def test_foreign_book_section_generation_404_json_and_safe_html(
    application: Application, client: TestClient
) -> None:
    doc1 = _seed_book(application, "book-1", num_sections=1)
    _seed_book(application, "book-2", num_sections=1)
    _, gen1_id = _seed_generation_with_chapters(application, "book-1", doc1)

    cases = [
        ("/books/missing/illustrations", "book_not_found"),
        ("/books/book-1/illustrations?section_id=book-2-sec-0", "section_not_found"),
        (f"/books/book-2/illustrations?generation_id={gen1_id}", "generation_not_found"),
    ]
    for url, expected_code in cases:
        resp_json = client.get(url)
        assert resp_json.status_code == 404
        assert resp_json.json() == {"detail": {"reason_code": expected_code}}

        resp_html = client.get(url, headers={"Accept": "text/html"})
        assert resp_html.status_code == 404
        assert "text/html" in resp_html.headers["content-type"]
        assert ILLUSTRATION_REASON_LABELS[expected_code] in resp_html.text


def test_foreign_origin_403_and_host_400_preserved(
    application: Application, client: TestClient
) -> None:
    _seed_book(application)
    bad_host = client.get("/books/book-1/illustrations", headers={"Host": "evil.example"})
    assert bad_host.status_code == 400

    bad_origin = client.post(
        "/books/book-1/illustrations/settings",
        json={"expected_revision": 0, "enabled": False},
        headers={"Origin": "http://evil.example"},
    )
    assert bad_origin.status_code == 403


def test_source_url_works_before_translation_and_null_after_source_change(
    application: Application, client: TestClient
) -> None:
    doc = _seed_book(application, num_sections=1)
    _seed_generation_with_chapters(application, "book-1", doc)

    # Book has NO translation run yet; source_url must still work!
    resp = client.get("/books/book-1/illustrations?section_id=book-1-sec-0")
    assert resp.status_code == 200
    body = resp.json()
    expected_url = f"/books/book-1/result#{block_anchor('book-1:blk:0')}"
    assert body["chapter_headers"][0]["source_url"] == expected_url
    assert body["selected_chapter"]["moments"][0]["source_url"] == expected_url

    # Modify source block text so anchor quote no longer matches.
    changed_doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Book book-1"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="book-1-sec-0",
                document_id="book-1",
                title="Chapter 1",
                order=0,
                source_resource_path="Text/ch1.xhtml",
                blocks=(
                    DocumentBlock(
                        id="book-1:blk:0",
                        section_id="book-1-sec-0",
                        type=BlockType.PARAGRAPH,
                        order=0,
                        text="Completely different text.",
                        source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                        support_status=SupportStatus.SUPPORTED,
                    ),
                ),
            ),
        ),
    )
    with application.unit_of_work.transaction() as tx:
        tx.documents.save(changed_doc)

    after = client.get("/books/book-1/illustrations?section_id=book-1-sec-0")
    assert after.status_code == 200
    assert after.json()["selected_chapter"]["moments"][0]["source_url"] is None


def test_historical_generation_after_reimport_readable_with_null_source_url(
    application: Application, client: TestClient
) -> None:
    doc = _seed_book(application, num_sections=2)
    _, gen_id = _seed_generation_with_chapters(application, "book-1", doc)

    # Revoke generation by changing settings so it becomes historical.
    client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 1,
            "enabled": False,
            "max_per_chapter": 3,
            "style": "monochrome_ink",
            "model_reference": None,
            "model_prompts": None,
        },
    )

    # Reimport document with new section IDs.
    reimported = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Reimported"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="reimp-sec-0",
                document_id="book-1",
                title="Reimported Ch 1",
                order=0,
                source_resource_path="Text/new.xhtml",
                blocks=(
                    DocumentBlock(
                        id="reimp-blk-0",
                        section_id="reimp-sec-0",
                        type=BlockType.PARAGRAPH,
                        order=0,
                        text="Brand new book content.",
                        source_reference=SourceReference("Text/new.xhtml", "p[0]"),
                        support_status=SupportStatus.SUPPORTED,
                    ),
                ),
            ),
        ),
    )
    with application.unit_of_work.transaction() as tx:
        tx.documents.save(reimported)

    resp = client.get(
        f"/books/book-1/illustrations?generation_id={gen_id}&section_id=book-1-sec-1"
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_history"] is True
    assert body["state"] == "stale"
    assert [h["section_id"] for h in body["chapter_headers"]] == ["book-1-sec-0", "book-1-sec-1"]
    assert all(h["source_url"] is None for h in body["chapter_headers"])
    assert body["selected_chapter"]["section_id"] == "book-1-sec-1"
    assert body["selected_chapter"]["moments"][0]["source_url"] is None


def test_registry_read_only_json_endpoint_paginated_and_scoped(
    application: Application, client: TestClient
) -> None:
    doc = _seed_book(application, num_sections=1)
    _seed_book(application, "book-2", num_sections=1)
    _, gen_id = _seed_generation_with_chapters(application, "book-1", doc)
    with application.unit_of_work.transaction() as tx:
        tx.illustrations.upsert_registry_items(
            gen_id,
            [
                RegistryItem(
                    generation_id=gen_id,
                    kind=IllustrationRegistryKind.ENTITY,
                    item_key="e-1",
                    entity_id="ent-alice",
                    position_key=format_position_key(0, 0, 0),
                    is_back_applicable=False,
                    payload_sha256="1" * 64,
                    payload={"name_ru": "Алиса", "api_key": "must-not-leak"},
                ),
                RegistryItem(
                    generation_id=gen_id,
                    kind=IllustrationRegistryKind.FACT,
                    item_key="f-1",
                    entity_id="ent-alice",
                    position_key=format_position_key(0, 0, 1),
                    is_back_applicable=True,
                    payload_sha256="2" * 64,
                    payload={"description_ru": "Светлые волосы"},
                ),
            ],
        )

    # Even with Accept: text/html, API-04 returns JSON only.
    resp = client.get(
        "/books/book-1/illustrations/registry?kind=entity&offset=0&limit=10",
        headers={"Accept": "text/html"},
    )
    assert resp.status_code == 200
    assert "application/json" in resp.headers["content-type"]
    body = resp.json()
    assert body["generation_id"] == gen_id
    assert len(body["items"]) == 1
    assert "api_key" not in body["items"][0]["details"]

    # Foreign generation_id -> JSON 404 even with Accept: text/html.
    foreign = client.get(
        f"/books/book-2/illustrations/registry?generation_id={gen_id}",
        headers={"Accept": "text/html"},
    )
    assert foreign.status_code == 404
    assert "application/json" in foreign.headers["content-type"]
    assert foreign.json() == {"detail": {"reason_code": "generation_not_found"}}

    # Book without active generation -> empty registry.
    empty = client.get("/books/book-2/illustrations/registry")
    assert empty.status_code == 200
    assert empty.json()["generation_id"] is None
    assert empty.json()["items"] == []


def test_all_12_states_31_reasons_and_4_registry_kinds_have_russian_labels() -> None:
    expected_states = {
        "disabled",
        "not_started",
        "waiting_source",
        "needs_analysis",
        "queued",
        "running",
        "ready",
        "failed",
        "stale",
        "skipped",
        "paused",
        "revoked",
    }
    assert set(ILLUSTRATION_STATE_LABELS.keys()) == expected_states
    assert len(ILLUSTRATION_STATE_LABELS) == 12
    assert all(val.strip() for val in ILLUSTRATION_STATE_LABELS.values())

    expected_reasons = {member.value for member in IllustrationReasonCode}
    assert set(ILLUSTRATION_REASON_LABELS.keys()) == expected_reasons
    assert len(ILLUSTRATION_REASON_LABELS) == 31
    assert all(val.strip() for val in ILLUSTRATION_REASON_LABELS.values())

    expected_kinds = {member.value for member in IllustrationRegistryKind}
    assert set(ILLUSTRATION_REGISTRY_KIND_LABELS.keys()) == expected_kinds
    assert len(ILLUSTRATION_REGISTRY_KIND_LABELS) == 4
    assert all(val.strip() for val in ILLUSTRATION_REGISTRY_KIND_LABELS.values())

    assert "monochrome_ink" in ILLUSTRATION_STYLE_LABELS
    assert templates.env.globals["illustration_state_labels"] is ILLUSTRATION_STATE_LABELS
    assert templates.env.globals["illustration_reason_labels"] is ILLUSTRATION_REASON_LABELS
    assert templates.env.globals["illustration_registry_kind_labels"] is ILLUSTRATION_REGISTRY_KIND_LABELS
    assert templates.env.globals["illustration_style_labels"] is ILLUSTRATION_STYLE_LABELS


# ── P4.T1 API-03 tests ────────────────────────────────────────────────────────


def _seed_staged_ready_book(
    app: Application,
    tmp_path: Path,
    *,
    book_id: str = "book-p4",
    num_sections: int = 2,
    include_front_matter: bool = False,
    policy: IllustrationPolicy | None = None,
) -> tuple[CanonicalDocument, str, str]:
    from hashlib import sha256
    from linguary.application.analysis_pass_cache import encode_pass
    from linguary.application.context_builder import ContextBuilder
    from linguary.application.illustration_source import _pass_model_dependencies
    from linguary.application.llm_dto import NarrativeAnalysisResponse, QuotedSceneResponse
    from linguary.application.token_budget import narrative_max_fragment_blocks_for
    from linguary.composition.book_runtime import conditions_payload
    from linguary.domain import AnalysisPassKind, AnalysisPassResult
    from linguary.domain.book_conditions import BookConditions
    from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

    epub_file = tmp_path / f"{book_id}.epub"
    epub_bytes = f"epub-bytes-{book_id}".encode()
    epub_file.write_bytes(epub_bytes)
    source_sha = sha256(epub_bytes).hexdigest()
    conditions_id = str(uuid4())

    sections: list[DocumentSection] = []
    order = 0
    if include_front_matter:
        sections.append(
            DocumentSection(
                id=f"{book_id}-fm",
                document_id=book_id,
                title="Title Page",
                order=order,
                source_resource_path="Text/title.xhtml",
                blocks=(
                    DocumentBlock(
                        id=f"{book_id}:fm:0",
                        section_id=f"{book_id}-fm",
                        type=BlockType.PARAGRAPH,
                        order=0,
                        text="Published 2026.",
                        source_reference=SourceReference("Text/title.xhtml", "p[0]"),
                        support_status=SupportStatus.SUPPORTED,
                    ),
                ),
            )
        )
        order += 1

    content_sections: list[DocumentSection] = []
    for idx in range(num_sections):
        sec_id = f"{book_id}-sec-{idx}"
        blk_id = f"{book_id}:blk:{idx}"
        sec = DocumentSection(
            id=sec_id,
            document_id=book_id,
            title=f"Chapter {idx + 1}",
            order=order,
            source_resource_path=f"Text/ch{idx + 1}.xhtml",
            blocks=(
                DocumentBlock(
                    id=blk_id,
                    section_id=sec_id,
                    type=BlockType.PARAGRAPH,
                    order=0,
                    text=f"Alice walked through hall {idx + 1} with a silver lantern.",
                    source_reference=SourceReference(f"Text/ch{idx + 1}.xhtml", "p[0]"),
                    support_status=SupportStatus.SUPPORTED,
                ),
            ),
        )
        sections.append(sec)
        content_sections.append(sec)
        order += 1

    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title=f"Book {book_id}"),
        source_language="en",
        target_language="ru",
        sections=tuple(sections),
    )
    book = BookRecord(
        id=book_id,
        metadata=doc.metadata,
        source_language="en",
        target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW,
        source_epub_path=str(epub_file),
        created_at=datetime(2026, 11, 1, tzinfo=UTC),
    )
    cond_payload = conditions_payload(book, app.settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = source_sha
    cond_payload["staged_analysis"] = True
    cond_payload["llm_parameters"]["staged_analysis"] = True
    cond_payload["checks"]["sequential_analysis"] = False
    prompts_version = int(cond_payload["versions"]["prompts"])
    strategy = app.settings.reading.name_translation_strategy
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(
            version=1, strategy=NameTranslationStrategy(strategy)
        ),
        reader_level=app.settings.reading.normalized_level,
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])

    with app.unit_of_work.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.work.add_conditions(
            BookConditions(
                id=conditions_id,
                book_id=book_id,
                revision=1,
                payload=cond_payload,
                created_at=datetime(2026, 11, 1, tzinfo=UTC),
            )
        )
        for sec in content_sections:
            narrative = NarrativeAnalysisResponse(
                translation_instructions="Сохранять спокойный ритм повествования.",
                chapter_summary=f"Alice walks quietly through {sec.title} holding a lantern.",
                glossary_candidates=(),
                context_facts=(),
                scenes=(
                    QuotedSceneResponse(
                        start_block_id=sec.blocks[0].id,
                        end_block_id=sec.blocks[-1].id,
                        summary=f"Сцена в {sec.title}.",
                        location="Зал",
                        participants=(),
                        visual_facts=(),
                        visual_assumptions=(),
                        continues_previous_scene=False,
                    ),
                ),
            )
            encoded = encode_pass(narrative)
            encoded["input_suggestions"] = []
            encoded["input_context"] = {
                "schema_version": 1,
                "sequential_analysis": False,
                "parallel_batch": False,
                "seed_active": False,
                "user_decisions": [],
                "nonbinding_suggestions": [],
                "prompts_version": prompts_version,
            }
            input_sha = ctx_builder.narrative_input_sha256(
                doc,
                sec,
                (),
                (),
                (),
                model_dependencies=model_deps,
                max_fragment_blocks=max_frag,
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec.id}",
                    book_id=book_id,
                    section_id=sec.id,
                    pass_kind=AnalysisPassKind.NARRATIVE,
                    scope_key="",
                    input_sha256=input_sha,
                    output_sha256=canonical_sha(encoded),
                    conditions_id=conditions_id,
                    attempt_id=None,
                    payload=encoded,
                )
            )
        tx.illustrations.save_settings(
            book_id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=3,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
                policy=policy or IllustrationPolicy(),
            ),
        )
    return doc, conditions_id, source_sha


def _build_ready_app(tmp_path: Path) -> tuple[Application, TestClient]:
    settings = AppSettings(
        storage=StorageSettings(data_root=str(tmp_path / "data")),
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.openai.com/v1",
            model="gpt-5-mini",
            api_key="test-key",
            staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
        server=ServerSettings(host="127.0.0.1", port=8000),
    )
    from linguary.web.dependencies import APPLICATION_STATE_ATTRIBUTE

    app = build_application(settings=settings)
    web_app = create_app(application=app, run_background_worker=False)
    setattr(web_app.state, APPLICATION_STATE_ATTRIBUTE, app)
    client = TestClient(web_app, base_url="http://127.0.0.1:8000")
    return app, client


@pytest.mark.parametrize("old_state", [IllustrationGenerationState.READY, IllustrationGenerationState.RUNNING])
def test_force_new_generation_upgrades_legacy_revision(tmp_path: Path, old_state: IllustrationGenerationState) -> None:
    import asyncio

    app, client = _build_ready_app(tmp_path)
    book_id = "book-old"
    endpoint = f"/books/{book_id}/illustrations"
    try:
        doc, _, source_sha = _seed_staged_ready_book(
            app, tmp_path, book_id=book_id, num_sections=1,
            policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
        )
        with app.unit_of_work.transaction() as tx:
            head = tx.illustrations.get_head(book_id)
            assert head.settings_id is not None
            old, _ = tx.illustrations.create_or_get_generation(
                book_id, settings_id=head.settings_id, request_key="legacy",
                source_sha256=source_sha, source_authority={}, requested_sections=(doc.ordered_sections[0].id,),
            )
            tx.illustrations.update_generation_state(book_id, old.id, state=old_state)
        app.illustration_coordinator.recover_interrupted()

        view = client.get(endpoint).json()
        assert view["active_generation_id"] == old.id
        assert "new_generation" in view["allowed_actions"]
        if old_state is IllustrationGenerationState.RUNNING:
            assert view["reason_code"] == "policy_version_unsupported"

        no_generation_check = client.post(f"{endpoint}/prepare", json={
            "force_new_generation": True, "expected_revision": 1,
        })
        assert no_generation_check.status_code == 422

        result = client.post(f"{endpoint}/prepare", json={
            "force_new_generation": True, "expected_revision": 1, "expected_generation_id": old.id,
        })
        assert result.status_code == 202
        current = result.json()
        assert current["settings_revision"] == 2 and current["active_generation_id"] != old.id
        assert current["state"] == "queued"
        with app.unit_of_work.read_transaction() as tx:
            head = tx.illustrations.get_head(book_id)
            gen = tx.illustrations.get_generation(book_id, current["active_generation_id"])
            assert gen is not None and gen.settings_id == head.settings_id
            assert head.effective_settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
            assert tx.illustrations.get_generation_policy_version(book_id, old.id) == LEGACY_ILLUSTRATION_POLICY_VERSION

        assert client.get(endpoint, params={"generation_id": old.id}).json()["is_history"]
        stale_rev = client.post(f"{endpoint}/prepare", json={
            "force_new_generation": True, "expected_revision": 1, "expected_generation_id": old.id,
        })
        assert stale_rev.status_code == 409 and stale_rev.json()["detail"]["reason_code"] == "revision_conflict"
        stale_gen = client.post(f"{endpoint}/prepare", json={
            "force_new_generation": True, "expected_revision": 2, "expected_generation_id": old.id,
        })
        assert stale_gen.status_code == 409 and stale_gen.json()["detail"]["reason_code"] == "generation_conflict"
    finally:
        asyncio.run(app.aclose())


def test_prepare_replaces_stale_skipped_legacy_generation(tmp_path: Path) -> None:
    import asyncio

    app, client = _build_ready_app(tmp_path)
    book_id = "book-old-skipped"
    endpoint = f"/books/{book_id}/illustrations"
    try:
        _seed_staged_ready_book(
            app, tmp_path, book_id=book_id, num_sections=1,
            policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
        )
        with app.unit_of_work.transaction() as tx:
            head = tx.illustrations.get_head(book_id)
            assert head.settings_id is not None
            old, _ = tx.illustrations.create_or_get_generation(
                book_id, settings_id=head.settings_id, request_key="legacy",
                source_sha256="0" * 64, source_authority={}, requested_sections=(),
            )
            tx.illustrations.update_generation_state(
                book_id, old.id, state=IllustrationGenerationState.SKIPPED, reason_code="no_content"
            )

        assert "prepare" in client.get(endpoint).json()["allowed_actions"]
        result = client.post(f"{endpoint}/prepare", json={
            "expected_revision": 1, "expected_generation_id": old.id,
        })
        assert result.status_code == 202
        assert result.json()["settings_revision"] == 2
        assert result.json()["active_generation_id"] != old.id
        with app.unit_of_work.read_transaction() as tx:
            previous = tx.illustrations.get_generation(book_id, old.id)
            assert previous is not None and previous.state is IllustrationGenerationState.SKIPPED
    finally:
        asyncio.run(app.aclose())


def test_legacy_prepare_without_force_and_retry_return_409_and_views_stay_consistent(
    tmp_path: Path,
) -> None:
    import asyncio
    from sqlalchemy import delete
    from linguary.adapters.db.models import BookConditionsRow

    app, client = _build_ready_app(tmp_path)
    legacy_policy = IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION)
    try:
        # 1. Partial READY legacy v1: non-force prepare with section_id returns 409 and does NOT expand.
        doc1, _, sha1 = _seed_staged_ready_book(
            app, tmp_path, book_id="book-leg-ready", num_sections=2, policy=legacy_policy
        )
        with app.unit_of_work.transaction() as tx:
            sid1 = tx.illustrations.get_head("book-leg-ready").settings_id
            assert sid1 is not None
            g_ready, _ = tx.illustrations.create_or_get_generation(
                "book-leg-ready", settings_id=sid1, request_key="leg-ready", source_sha256=sha1,
                source_authority={}, requested_sections=(doc1.ordered_sections[0].id,),
            )
            tx.illustrations.update_generation_state(
                "book-leg-ready", g_ready.id, state=IllustrationGenerationState.READY
            )
        r_expand = client.post(
            "/books/book-leg-ready/illustrations/prepare",
            json={
                "expected_revision": 1,
                "expected_generation_id": g_ready.id,
                "section_id": doc1.ordered_sections[1].id,
            },
        )
        assert r_expand.status_code == 409
        assert r_expand.json() == {"detail": {"reason_code": "policy_version_unsupported"}}
        with app.unit_of_work.read_transaction() as tx:
            stored = tx.illustrations.get_generation("book-leg-ready", g_ready.id)
            assert stored is not None and stored.requested_sections == (doc1.ordered_sections[0].id,)

        # 2. Unrecovered RUNNING & FAILED(provider_error) legacy v1:
        #    GET exposes new_generation; non-force prepare & retry return 409 without mutating DB;
        #    force_new_generation succeeds (202).
        for tag, state, reason in (
            ("run", IllustrationGenerationState.RUNNING, None),
            ("fail", IllustrationGenerationState.FAILED, IllustrationReasonCode.PROVIDER_ERROR.value),
        ):
            bid = f"book-leg-{tag}"
            doc, _, sha = _seed_staged_ready_book(
                app, tmp_path, book_id=bid, num_sections=1, policy=legacy_policy
            )
            with app.unit_of_work.transaction() as tx:
                sid = tx.illustrations.get_head(bid).settings_id
                assert sid is not None
                gen, _ = tx.illustrations.create_or_get_generation(
                    bid, settings_id=sid, request_key=f"leg-{tag}", source_sha256=sha,
                    source_authority={}, requested_sections=(doc.ordered_sections[0].id,),
                )
                tx.illustrations.update_generation_state(bid, gen.id, state=state, reason_code=reason)

            view = client.get(f"/books/{bid}/illustrations").json()
            assert "new_generation" in view["allowed_actions"]
            assert "prepare" not in view["allowed_actions"]
            assert "retry" not in view["allowed_actions"]

            r_prep = client.post(f"/books/{bid}/illustrations/prepare", json={"expected_revision": 1})
            assert r_prep.status_code == 409
            assert r_prep.json() == {"detail": {"reason_code": "policy_version_unsupported"}}
            r_retry = client.post(
                f"/books/{bid}/illustrations/retry",
                json={"expected_revision": 1, "expected_generation_id": gen.id},
            )
            assert r_retry.status_code == 409
            assert r_retry.json() == {"detail": {"reason_code": "policy_version_unsupported"}}
            with app.unit_of_work.read_transaction() as tx:
                unchanged = tx.illustrations.get_generation(bid, gen.id)
                assert unchanged is not None and unchanged.state is state and unchanged.reason_code == reason

            r_force = client.post(
                f"/books/{bid}/illustrations/prepare",
                json={"expected_revision": 1, "expected_generation_id": gen.id, "force_new_generation": True},
            )
            assert r_force.status_code == 202
            assert r_force.json()["settings_revision"] == 2
            assert r_force.json()["active_generation_id"] != gen.id

        # 3. Stale stopped legacy v1 (source_changed on full & partial book, plus source_incompatible):
        #    deps_compatible takes precedence over stopped; allowed_actions stay consistent.
        for tag, req_count in (("full", 2), ("partial", 1)):
            bid = f"book-stale-stop-{tag}"
            doc, _, _ = _seed_staged_ready_book(
                app, tmp_path, book_id=bid, num_sections=2, policy=legacy_policy
            )
            with app.unit_of_work.transaction() as tx:
                sid = tx.illustrations.get_head(bid).settings_id
                assert sid is not None
                gen, _ = tx.illustrations.create_or_get_generation(
                    bid, settings_id=sid, request_key=f"stale-{tag}", source_sha256="0" * 64,
                    source_authority={},
                    requested_sections=tuple(s.id for s in doc.ordered_sections[:req_count]),
                )
                tx.illustrations.update_generation_state(
                    bid, gen.id, state=IllustrationGenerationState.FAILED,
                    reason_code=IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value,
                )
            v = client.get(f"/books/{bid}/illustrations").json()
            assert v["state"] == "stale"
            assert v["reason_code"] == "source_changed"
            assert v["is_current"] is False
            assert v["allowed_actions"] == ["save_settings", "prepare", "refresh"]

        doc_inc, _, sha_inc = _seed_staged_ready_book(
            app, tmp_path, book_id="book-inc-stop", num_sections=1, policy=legacy_policy
        )
        with app.unit_of_work.transaction() as tx:
            sid_inc = tx.illustrations.get_head("book-inc-stop").settings_id
            assert sid_inc is not None
            g_inc, _ = tx.illustrations.create_or_get_generation(
                "book-inc-stop", settings_id=sid_inc, request_key="inc-stop", source_sha256=sha_inc,
                source_authority={}, requested_sections=(doc_inc.ordered_sections[0].id,),
            )
            tx.illustrations.update_generation_state(
                "book-inc-stop", g_inc.id, state=IllustrationGenerationState.FAILED,
                reason_code=IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value,
            )
            tx.illustrations._session.execute(
                delete(BookConditionsRow).where(BookConditionsRow.book_id == "book-inc-stop")
            )
        v_inc = client.get("/books/book-inc-stop/illustrations").json()
        assert v_inc["state"] == "stale"
        assert v_inc["reason_code"] == "source_incompatible"
        assert v_inc["is_current"] is False
        assert v_inc["allowed_actions"] == ["save_settings", "refresh"]
    finally:
        asyncio.run(app.aclose())


def test_legacy_v1_read_without_policy_key_preserves_moments_and_registry(tmp_path: Path) -> None:
    import asyncio
    from linguary.adapters.db.illustration_models import IllustrationSettingsRow
    from linguary.domain.illustrations import TIMELESS_POSITION_KEY

    app, client = _build_ready_app(tmp_path)
    book_id = "book-leg-read"
    try:
        doc, _, sha = _seed_staged_ready_book(
            app, tmp_path, book_id=book_id, num_sections=1,
            policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
        )
        sec0 = doc.ordered_sections[0]
        with app.unit_of_work.transaction() as tx:
            sid = tx.illustrations.get_head(book_id).settings_id
            assert sid is not None
            settings_row = tx.illustrations._session.get(IllustrationSettingsRow, sid)
            assert settings_row is not None
            raw_payload = dict(settings_row.payload_json)
            raw_payload.pop("policy", None)
            settings_row.payload_json = raw_payload
            tx.illustrations._session.flush()

            old, _ = tx.illustrations.create_or_get_generation(
                book_id, settings_id=sid, request_key="legacy-read", source_sha256=sha,
                source_authority={}, requested_sections=(sec0.id,),
            )
            (ch_scope,) = tx.illustrations.upsert_scopes(
                old.id,
                (
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=sec0.id,
                        section_id=sec0.id,
                        section_order=0,
                        section_title=sec0.title,
                        input_sha256=canonical_sha({"s": sec0.id}),
                    ),
                ),
            )
            tx.illustrations.accept_scope(
                ch_scope.id,
                attempt_id=None,
                expected_input_sha256=ch_scope.input_sha256,
                payload={
                    "schema_version": 1,
                    "moments": [
                        {
                            "id": "m-leg-1",
                            "scene_id": "sc-1",
                            "title_ru": "Алиса с фонарём",
                            "reason_ru": "Ключевой момент",
                            "event_ru": "Алиса идёт по залу",
                            "insert_after_block_id": sec0.blocks[0].id,
                            "anchors": [
                                {
                                    "block_id": sec0.blocks[0].id,
                                    "start": 0,
                                    "end": 27,
                                    "quote": "Alice walked through hall 1",
                                }
                            ],
                            "prompt_en": "Monochrome ink illustration of Alice with a silver lantern.",
                            "assumptions_ru": [],
                            "character_descriptions": [],
                            "location_descriptions": [],
                        }
                    ],
                },
                output_sha256=canonical_sha({"m": 1}),
                summary={"moment_count": 1},
            )
            ent_payload = {
                "entity_id": "ent:alice",
                "canonical_name": "Alice",
                "entity_kind": "person",
                "aliases": ["Alice"],
            }
            tx.illustrations.upsert_registry_items(
                old.id,
                (
                    RegistryItem(
                        generation_id=old.id,
                        kind=IllustrationRegistryKind.ENTITY,
                        item_key="ent:alice",
                        entity_id="ent:alice",
                        position_key=TIMELESS_POSITION_KEY,
                        is_back_applicable=False,
                        payload=ent_payload,
                        payload_sha256=canonical_sha(ent_payload),
                    ),
                ),
            )
            tx.illustrations.seal_registry(book_id, old.id, registry_sha256=canonical_sha({"r": 1}))
            tx.illustrations.update_generation_state(
                book_id, old.id, state=IllustrationGenerationState.READY
            )

        # Read active legacy generation (JSON, HTML, and registry) without any LLM calls.
        active_json = client.get(f"/books/{book_id}/illustrations", params={"section_id": sec0.id})
        assert active_json.status_code == 200
        assert active_json.json()["state"] == "ready"
        assert len(active_json.json()["selected_chapter"]["moments"]) == 1
        assert active_json.json()["selected_chapter"]["moments"][0]["id"] == "m-leg-1"
        active_html = client.get(
            f"/books/{book_id}/illustrations",
            params={"section_id": sec0.id},
            headers={"Accept": "text/html"},
        )
        assert active_html.status_code == 200
        assert "Алиса с фонарём" in active_html.text
        reg = client.get(
            f"/books/{book_id}/illustrations/registry", params={"generation_id": old.id}
        )
        assert reg.status_code == 200
        assert len(reg.json()["items"]) == 1 and reg.json()["items"][0]["entity_id"] == "ent:alice"

        # Upgrade via force_new_generation and verify historical read still returns v1 data intact.
        upgraded = client.post(
            f"/books/{book_id}/illustrations/prepare",
            json={"expected_revision": 1, "expected_generation_id": old.id, "force_new_generation": True},
        )
        assert upgraded.status_code == 202
        hist = client.get(
            f"/books/{book_id}/illustrations",
            params={"generation_id": old.id, "section_id": sec0.id},
        )
        assert hist.status_code == 200
        assert hist.json()["is_history"] is True
        assert hist.json()["selected_chapter"]["moments"][0]["id"] == "m-leg-1"
    finally:
        asyncio.run(app.aclose())


def test_prepare_replay_one_generation_one_task(tmp_path: Path) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(app, tmp_path, book_id="book-replay", num_sections=1)
        r1 = client.post("/books/book-replay/illustrations/prepare", json={"expected_revision": 1})
        assert r1.status_code == 202
        gen_id = r1.json()["active_generation_id"]
        assert gen_id is not None

        r2 = client.post("/books/book-replay/illustrations/prepare", json={"expected_revision": 1})
        assert r2.status_code == 202
        assert r2.json()["active_generation_id"] == gen_id

        with app.unit_of_work.read_transaction() as tx:
            tasks = [
                t
                for t in tx.tasks.list_for_book("book-replay")
                if t.task_type is TaskType.PREPARE_ILLUSTRATION_REFERENCE
            ]
            assert len(tasks) == 1
            assert tasks[0].operation_id == f"{gen_id}:a1"
            assert tasks[0].policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_prepare_after_revocation_under_same_request_key_creates_new_generation(tmp_path: Path) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(app, tmp_path, book_id="book-rev", num_sections=1)
        r1 = client.post("/books/book-rev/illustrations/prepare", json={"expected_revision": 1})
        assert r1.status_code == 202
        gen1 = r1.json()["active_generation_id"]
        assert gen1 is not None

        with app.unit_of_work.transaction() as tx:
            tx.illustrations.revoke_generation("book-rev", gen1, reason_code="source_changed")

        r2 = client.post("/books/book-rev/illustrations/prepare", json={"expected_revision": 1})
        assert r2.status_code == 202
        gen2 = r2.json()["active_generation_id"]
        assert gen2 is not None and gen2 != gen1
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_section_prepare_upgrades_to_full_book_preserving_ready_chapter(tmp_path: Path) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(app, tmp_path, book_id="book-upg", num_sections=2)
        r1 = client.post(
            "/books/book-upg/illustrations/prepare",
            json={"expected_revision": 1, "section_id": "book-upg-sec-0"},
        )
        assert r1.status_code == 202
        gen_id = r1.json()["active_generation_id"]

        # Simulate registry sealed and chapter 0 already ACCEPTED.
        with app.unit_of_work.transaction() as tx:
            tx.illustrations.seal_registry("book-upg", gen_id, registry_sha256="e" * 64)
            snap = app.illustrations._source_snapshot_fn(tx, "book-upg")  # type: ignore[misc]
            gen = tx.illustrations.get_generation("book-upg", gen_id)
            assert gen is not None
            ch0_specs = tx.illustrations.upsert_scopes(
                gen_id,
                [
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key="chapter:book-upg-sec-0",
                        input_sha256="f" * 64,
                        section_id="book-upg-sec-0",
                        section_order=0,
                        section_title="Chapter 1",
                        state=IllustrationScopeState.ACCEPTED,
                        payload={"schema_version": 1, "section_id": "book-upg-sec-0", "generation_id": gen_id, "style": "monochrome_ink", "moments": [], "zero_reason_ru": "Тихая глава."},
                        output_sha256="1" * 64,
                        summary={"moment_count": 0},
                    )
                ],
            )
            del snap, ch0_specs

        # Expand to full book -> same generation, requested_sections expanded, chapter 0 stays ACCEPTED!
        r2 = client.post(
            "/books/book-upg/illustrations/prepare",
            json={"expected_revision": 1, "expected_generation_id": gen_id},
        )
        assert r2.status_code == 202
        assert r2.json()["active_generation_id"] == gen_id
        with app.unit_of_work.read_transaction() as tx:
            gen = tx.illustrations.get_generation("book-upg", gen_id)
            assert gen is not None
            assert set(gen.requested_sections) == {"book-upg-sec-0", "book-upg-sec-1"}
            ch0 = tx.illustrations.list_scopes(
                gen_id, stage=IllustrationScopeStage.CHAPTER, section_id="book-upg-sec-0"
            )[0]
            assert ch0.state is IllustrationScopeState.ACCEPTED
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_prepare_before_initial_conditions_returns_409_source_incompatible(tmp_path: Path) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_book(app, "book-nocond", num_sections=1)
        with app.unit_of_work.transaction() as tx:
            tx.illustrations.save_settings(
                "book-nocond",
                expected_revision=0,
                settings=IllustrationSettings(
                    enabled=True,
                    max_per_chapter=3,
                    model_reference="gpt-5-mini",
                    model_prompts="gpt-5-mini",
                ),
            )
        resp = client.post(
            "/books/book-nocond/illustrations/prepare", json={"expected_revision": 1}
        )
        assert resp.status_code == 409
        assert resp.json() == {"detail": {"reason_code": "source_incompatible"}}
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_prepare_on_non_content_section_returns_409(tmp_path: Path) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(
            app, tmp_path, book_id="book-fm", num_sections=1, include_front_matter=True
        )
        resp = client.post(
            "/books/book-fm/illustrations/prepare",
            json={"expected_revision": 1, "section_id": "book-fm-fm"},
        )
        assert resp.status_code == 409
        assert resp.json() == {"detail": {"reason_code": "non_content_section"}}
    finally:
        import asyncio

        asyncio.run(app.aclose())


@pytest.mark.parametrize("state", [IllustrationGenerationState.READY, IllustrationGenerationState.FAILED])
def test_force_new_generation_replaces_ready_or_partial_current_generation(
    tmp_path: Path, state: IllustrationGenerationState
) -> None:
    import asyncio

    app, client = _build_ready_app(tmp_path)
    book_id = "book-replace"
    endpoint = f"/books/{book_id}/illustrations"
    try:
        _seed_staged_ready_book(app, tmp_path, book_id=book_id, num_sections=1)
        initial = client.post(f"{endpoint}/prepare", json={"expected_revision": 1})
        assert initial.status_code == 202
        gen_id = initial.json()["active_generation_id"]
        with app.unit_of_work.transaction() as tx:
            (scope,) = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
            tx.illustrations.accept_scope(
                scope.id, expected_input_sha256=scope.input_sha256,
                payload={"schema_version": 2, "mentions": [], "facts": []}, output_sha256="b" * 64, summary={},
            )
            tx.illustrations.update_generation_state(
                book_id, gen_id, state=state,
                reason_code="provider_error" if state is IllustrationGenerationState.FAILED else None,
            )
        assert "new_generation" in client.get(endpoint).json()["allowed_actions"]
        result = client.post(f"{endpoint}/prepare", json={
            "force_new_generation": True, "expected_revision": 1, "expected_generation_id": gen_id,
        })
        assert result.status_code == 202
        assert result.json()["settings_revision"] == 1
        assert result.json()["active_generation_id"] != gen_id
    finally:
        asyncio.run(app.aclose())


def test_prepare_supersedes_stale_generation_and_rejects_force_new_outside_limit_409(
    tmp_path: Path,
) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(app, tmp_path, book_id="book-stale", num_sections=1)
        r1 = client.post("/books/book-stale/illustrations/prepare", json={"expected_revision": 1})
        assert r1.status_code == 202
        gen1 = r1.json()["active_generation_id"]

        # force_new_generation on a non-limit-exhausted generation -> 409 generation_conflict!
        bad_force = client.post(
            "/books/book-stale/illustrations/prepare",
            json={
                "expected_revision": 1,
                "expected_generation_id": gen1,
                "force_new_generation": True,
            },
        )
        assert bad_force.status_code == 409
        assert bad_force.json() == {"detail": {"reason_code": "generation_conflict"}}

        with app.unit_of_work.transaction() as tx:
            tx.illustrations.update_generation_state("book-stale", gen1, state=IllustrationGenerationState.RUNNING)
        running_force = client.post(
            "/books/book-stale/illustrations/prepare",
            json={"expected_revision": 1, "expected_generation_id": gen1, "force_new_generation": True},
        )
        assert running_force.status_code == 409
        assert running_force.json() == {"detail": {"reason_code": "generation_conflict"}}

        # Mark gen1 failed with call_limit_exhausted -> force_new_generation SUCCEEDS (202) and creates gen2!
        with app.unit_of_work.transaction() as tx:
            tx.illustrations.update_generation_state(
                "book-stale",
                gen1,
                state=IllustrationGenerationState.FAILED,
                reason_code=IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value,
            )
        ok_force = client.post(
            "/books/book-stale/illustrations/prepare",
            json={
                "expected_revision": 1,
                "expected_generation_id": gen1,
                "force_new_generation": True,
            },
        )
        assert ok_force.status_code == 202
        gen2 = ok_force.json()["active_generation_id"]
        assert gen2 != gen1

        # Simulate stale generation (source_sha mismatch against stored manifest) -> prepare revokes stale & creates gen3!
        with app.unit_of_work.transaction() as tx:
            from linguary.adapters.db.illustration_models import IllustrationGenerationRow

            row = tx.illustrations._session.get(IllustrationGenerationRow, gen2)
            assert row is not None
            row.source_sha256 = "0" * 64
        r3 = client.post(
            "/books/book-stale/illustrations/prepare",
            json={"expected_revision": 1, "expected_generation_id": gen2},
        )
        assert r3.status_code == 202
        gen3 = r3.json()["active_generation_id"]
        assert gen3 != gen2
        with app.unit_of_work.read_transaction() as tx:
            old = tx.illustrations.get_generation("book-stale", gen2)
            assert old is not None and old.state is IllustrationGenerationState.REVOKED
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_prepare_and_retry_while_book_paused_return_202_paused(tmp_path: Path) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _, cond_id, _ = _seed_staged_ready_book(app, tmp_path, book_id="book-pause", num_sections=1)
        with app.unit_of_work.transaction() as tx:
            tx.work.set_book_paused("book-pause", cond_id, True)

        r_prep = client.post(
            "/books/book-pause/illustrations/prepare", json={"expected_revision": 1}
        )
        assert r_prep.status_code == 202
        assert r_prep.json()["state"] == "paused"
        assert r_prep.json()["reason_code"] == "book_paused"
        gen_id = r_prep.json()["active_generation_id"]

        # Fail the extract scope with retryable provider_error, then retry while paused -> 202 paused!
        with app.unit_of_work.transaction() as tx:
            scopes = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)
            tx.illustrations.fail_scope(
                scopes[0].id,
                attempt_id=None,
                reason_code=IllustrationReasonCode.PROVIDER_ERROR.value,
            )
            tx.illustrations.update_generation_state(
                "book-pause",
                gen_id,
                state=IllustrationGenerationState.FAILED,
                reason_code=IllustrationReasonCode.PROVIDER_ERROR.value,
            )

        r_retry = client.post(
            "/books/book-pause/illustrations/retry",
            json={"expected_revision": 1, "expected_generation_id": gen_id},
        )
        assert r_retry.status_code == 202
        assert r_retry.json()["state"] == "paused"
        assert r_retry.json()["reason_code"] == "book_paused"
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_retry_only_failed_scopes_and_rejects_nothing_to_retry_409(tmp_path: Path) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(app, tmp_path, book_id="book-retry", num_sections=1)
        r_prep = client.post(
            "/books/book-retry/illustrations/prepare", json={"expected_revision": 1}
        )
        gen_id = r_prep.json()["active_generation_id"]

        # Nothing failed yet -> 409 nothing_to_retry!
        r_none = client.post(
            "/books/book-retry/illustrations/retry",
            json={"expected_revision": 1, "expected_generation_id": gen_id},
        )
        assert r_none.status_code == 409
        assert r_none.json() == {"detail": {"reason_code": "nothing_to_retry"}}

        # Deterministic failure atomic_input_too_large -> not retryable -> 409 nothing_to_retry!
        with app.unit_of_work.transaction() as tx:
            sc = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)[0]
            tx.illustrations.fail_scope(
                sc.id,
                attempt_id=None,
                reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
            )
        r_det = client.post(
            "/books/book-retry/illustrations/retry",
            json={"expected_revision": 1, "expected_generation_id": gen_id},
        )
        assert r_det.status_code == 409
        assert r_det.json() == {"detail": {"reason_code": "nothing_to_retry"}}
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_retry_after_interrupted_vs_call_limit_exhausted_409(tmp_path: Path) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(app, tmp_path, book_id="book-rcall", num_sections=1)
        r_prep = client.post(
            "/books/book-rcall/illustrations/prepare", json={"expected_revision": 1}
        )
        gen_id = r_prep.json()["active_generation_id"]

        # Interrupted scope IS retryable (202)!
        with app.unit_of_work.transaction() as tx:
            sc = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)[0]
            tx.illustrations.fail_scope(
                sc.id, attempt_id=None, reason_code=IllustrationReasonCode.INTERRUPTED.value
            )
        r_int = client.post(
            "/books/book-rcall/illustrations/retry",
            json={"expected_revision": 1, "expected_generation_id": gen_id},
        )
        assert r_int.status_code == 202

        # call_limit_exhausted -> 409 call_limit_exhausted!
        with app.unit_of_work.transaction() as tx:
            sc = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)[0]
            tx.illustrations.fail_scope(
                sc.id,
                attempt_id=None,
                reason_code=IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value,
            )
        r_lim = client.post(
            "/books/book-rcall/illustrations/retry",
            json={"expected_revision": 1, "expected_generation_id": gen_id},
        )
        assert r_lim.status_code == 409
        assert r_lim.json() == {"detail": {"reason_code": "call_limit_exhausted"}}
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_http_json_202_html_303_preserving_return_params_and_forbidding_return_in_json(
    tmp_path: Path,
) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(app, tmp_path, book_id="book-http", num_sections=1)
        # return_* forbidden in JSON -> 422 invalid_request!
        bad_json = client.post(
            "/books/book-http/illustrations/prepare",
            json={"expected_revision": 1, "return_offset": 0},
        )
        assert bad_json.status_code == 422
        assert bad_json.json() == {"detail": {"reason_code": "invalid_request"}}

        # HTML form -> 303 preserving return_*!
        html_ok = client.post(
            "/books/book-http/illustrations/prepare",
            data={
                "expected_revision": "1",
                "section_id": "",
                "expected_generation_id": "",
                "return_offset": "10",
                "return_limit": "20",
                "return_section_id": "book-http-sec-0",
            },
            headers={"Accept": "text/html"},
            follow_redirects=False,
        )
        assert html_ok.status_code == 303
        assert (
            html_ok.headers["location"]
            == "/books/book-http/illustrations?offset=10&limit=20&section_id=book-http-sec-0"
        )
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_retry_source_changed_409_persists_revocation_and_supersedes_tasks(
    tmp_path: Path,
) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        _seed_staged_ready_book(app, tmp_path, book_id="book-rsrc", num_sections=1)
        r_prep = client.post(
            "/books/book-rsrc/illustrations/prepare", json={"expected_revision": 1}
        )
        assert r_prep.status_code == 202
        gen_id = r_prep.json()["active_generation_id"]

        # Fail extract scope and mutate EPUB on disk before calling retry!
        with app.unit_of_work.transaction() as tx:
            book = tx.books.get("book-rsrc")
            assert book is not None and book.source_epub_path is not None
            epub_path = Path(book.source_epub_path)
            sc = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)[0]
            tx.illustrations.fail_scope(
                sc.id, attempt_id=None, reason_code=IllustrationReasonCode.PROVIDER_ERROR.value
            )
            tx.illustrations.update_generation_state(
                "book-rsrc",
                gen_id,
                state=IllustrationGenerationState.FAILED,
                reason_code=IllustrationReasonCode.PROVIDER_ERROR.value,
            )
        epub_path.write_bytes(b"changed-source-epub-bytes")

        r_retry = client.post(
            "/books/book-rsrc/illustrations/retry",
            json={"expected_revision": 1, "expected_generation_id": gen_id},
        )
        assert r_retry.status_code == 409
        assert r_retry.json() == {"detail": {"reason_code": "source_changed"}}

        # Revocation & task superseding MUST have committed despite the 409 error!
        with app.unit_of_work.read_transaction() as tx:
            head = tx.illustrations.get_head("book-rsrc")
            assert head.active_generation_id is None
            gen = tx.illustrations.get_generation("book-rsrc", gen_id)
            assert gen is not None
            assert gen.state is IllustrationGenerationState.REVOKED
            assert gen.reason_code == IllustrationReasonCode.SOURCE_CHANGED.value
            ill_tasks = [
                t
                for t in tx.tasks.list_for_book("book-rsrc")
                if t.task_type
                in {
                    TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                    TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                }
            ]
            assert ill_tasks and all(t.status is TaskStatus.SUPERSEDED for t in ill_tasks)
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_partial_generation_lists_unrequested_chapters_allows_prepare_on_failed_gen_and_omits_payload_sql(
    tmp_path: Path,
) -> None:
    app, client = _build_ready_app(tmp_path)
    try:
        doc, _, _ = _seed_staged_ready_book(app, tmp_path, book_id="book-part", num_sections=3)
        sec0, sec1, sec2 = [s.id for s in doc.ordered_sections]

        # Prepare only sec0
        r1 = client.post(
            "/books/book-part/illustrations/prepare",
            json={"expected_revision": 1, "section_id": sec0},
        )
        assert r1.status_code == 202
        gen_id = r1.json()["active_generation_id"]

        # Seal registry and create failed CHAPTER scope for sec0 only
        with app.unit_of_work.transaction() as tx:
            ext = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)[0]
            tx.illustrations.accept_scope(
                ext.id,
                attempt_id=None,
                expected_input_sha256=ext.input_sha256,
                payload={"mentions": [], "facts": []},
                output_sha256="a" * 64,
                summary=ext.summary,
            )
            tx.illustrations.seal_registry("book-part", gen_id, registry_sha256="b" * 64)
            ch0 = tx.illustrations.upsert_scopes(
                gen_id,
                [
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=sec0,
                        section_id=sec0,
                        section_order=0,
                        section_title="Chapter 1",
                        input_sha256="c" * 64,
                        summary={},
                    )
                ],
            )[0]
            tx.illustrations.fail_scope(
                ch0.id, attempt_id=None, reason_code=IllustrationReasonCode.PROVIDER_ERROR.value
            )
            tx.illustrations.update_generation_state(
                "book-part",
                gen_id,
                state=IllustrationGenerationState.FAILED,
                reason_code=IllustrationReasonCode.PROVIDER_ERROR.value,
            )

        # GET /illustrations without section_id MUST list all 3 chapters (sec0 failed, sec1/sec2 not_started)
        # and MUST NOT select payload_json in SQL!
        executed_sql: list[str] = []
        from sqlalchemy import event

        def _capture_sql(_conn, _cursor, statement, _params, _context, _executemany):
            executed_sql.append(statement)

        engine = app.unit_of_work._session_factory.kw["bind"]
        event.listen(engine, "before_cursor_execute", _capture_sql)
        try:
            r_list = client.get("/books/book-part/illustrations?offset=0&limit=10")
        finally:
            event.remove(engine, "before_cursor_execute", _capture_sql)

        assert r_list.status_code == 200
        body = r_list.json()
        assert body["pagination"]["total"] == 3
        states_by_sid = {h["section_id"]: h["state"] for h in body["chapter_headers"]}
        assert states_by_sid == {sec0: "failed", sec1: "not_started", sec2: "not_started"}
        assert not any(
            "illustration_scopes" in sql and "payload_json" in sql for sql in executed_sql
        )

        # Selecting unrequested chapter sec1 returns 200 not_started (not 404!)
        r_sel = client.get(f"/books/book-part/illustrations?section_id={sec1}")
        assert r_sel.status_code == 200
        assert r_sel.json()["selected_chapter"]["section_id"] == sec1
        assert r_sel.json()["selected_chapter"]["state"] == "not_started"

        # Adding unrequested chapter sec1 onto FAILED generation via prepare -> 202 queued!
        r_add = client.post(
            "/books/book-part/illustrations/prepare",
            json={"expected_revision": 1, "expected_generation_id": gen_id, "section_id": sec1},
        )
        assert r_add.status_code == 202
        assert r_add.json()["active_generation_id"] == gen_id
        assert r_add.json()["state"] == "queued"
    finally:
        import asyncio

        asyncio.run(app.aclose())


def test_api_v2_cards_provenance_v1_no_backfill_and_resilience(
    tmp_path: Path,
) -> None:
    import asyncio
    from dataclasses import replace
    from typing import Any

    from sqlalchemy import event

    from linguary.domain.illustrations import TIMELESS_POSITION_KEY
    from linguary.web.routes.result import block_anchor
    from tests.integration.illustration_card_fixtures import make_form_key, seed_v2_mcgonagall_fixture

    app, client = _build_ready_app(tmp_path)
    book_id = "book-api-cards"
    try:
        doc, _, sha = _seed_staged_ready_book(
            app,
            tmp_path,
            book_id=book_id,
            num_sections=1,
            policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
        )
        sec0 = doc.ordered_sections[0]
        blk0 = sec0.blocks[0]
        mid_start = 6
        quote = blk0.text[mid_start : mid_start + 18]

        # 1. Seed historical v1 generation + active v2 generation with real ENTITY/FACT/DESIGN/CHAPTER.
        with app.unit_of_work.transaction() as tx:
            v1_sid = tx.illustrations.get_head(book_id).settings_id
            assert v1_sid is not None
            gen_v1, _ = tx.illustrations.create_or_get_generation(
                book_id,
                settings_id=v1_sid,
                request_key="api-v1",
                source_sha256=sha,
                source_authority={},
                requested_sections=(sec0.id,),
            )
            legacy_design = {
                "entity_id": "ent-a",
                "entity_kind": "person",
                "trait": "hair",
                "description_ru": "Светлые волосы",
                "description_en": "light hair",
                "assumption_ru": "Светлые волосы",
            }
            tx.illustrations.upsert_registry_items(
                gen_v1.id,
                [
                    RegistryItem(
                        generation_id=gen_v1.id,
                        kind=IllustrationRegistryKind.DESIGN,
                        item_key="ent-a:hair",
                        entity_id="ent-a",
                        position_key=TIMELESS_POSITION_KEY,
                        is_back_applicable=False,
                        payload_sha256=canonical_sha(legacy_design),
                        payload=legacy_design,
                    )
                ],
            )
            tx.illustrations.update_generation_state(
                book_id, gen_v1.id, state=IllustrationGenerationState.READY
            )

            rev_v2 = tx.illustrations.save_settings(
                book_id,
                expected_revision=1,
                settings=IllustrationSettings(
                    enabled=True,
                    max_per_chapter=2,
                    model_reference="gpt-5-mini",
                    model_prompts="gpt-5-mini",
                ),
            )
            gen_v2, _ = tx.illustrations.create_or_get_generation(
                book_id,
                settings_id=rev_v2.id,
                request_key="api-v2",
                source_sha256=sha,
                source_authority={},
                requested_sections=(sec0.id,),
            )
            bundle = seed_v2_mcgonagall_fixture(
                tx,
                generation_id=gen_v2.id,
                section_id=sec0.id,
                section_title=sec0.title,
                block_id=blk0.id,
                quote=quote,
                char_start=mid_start,
                moment_form="cat",
                moment_title_ru="Кошка на стене",
            )
            # Also seed an extra v2 DESIGN card with form_class_en=None + missing fact_id + bulk facts
            # to verify _design_v2_summary_ru fallback and bounded indexed batch lookup (no full scan).
            bulk_items: list[RegistryItem] = []
            for idx in range(450):
                fid = f"extract:bulk::f{idx}"
                fp = {
                    "schema_version": 2,
                    "fact_id": fid,
                    "entity_id": f"ent-bulk-{idx % 40}",
                    "block_id": blk0.id,
                    "char_start": 0,
                    "char_end": 5,
                    "quote": blk0.text[:5],
                    "position_key": format_position_key(0, 0, idx + 50),
                }
                bulk_items.append(
                    RegistryItem(
                        generation_id=gen_v2.id,
                        kind=IllustrationRegistryKind.FACT,
                        item_key=fid,
                        entity_id=fp["entity_id"],
                        position_key=fp["position_key"],
                        is_back_applicable=False,
                        payload_sha256=canonical_sha(fp),
                        payload=fp,
                    )
                )
            anon_fk = make_form_key("human", "human")
            no_class_card = {
                "schema_version": 2,
                "entity_id": "ent-orphan",
                "form_key": anon_fk,
                "family": "human",
                "age_band": "adult",
                "form_class_en": None,
                "design_cutoff_position_key": format_position_key(0, 0, 40),
                "visual_anchor_en": "dark cloak.",
                "parts": [
                    {
                        "slots": ["upper", "lower"],
                        "description_en": "dark cloak",
                        "origin": "source_fact",
                        "fact_ids": ["extract:missing::f999"],
                        "assumption_ru": None,
                    }
                ],
            }
            bulk_items.append(
                RegistryItem(
                    generation_id=gen_v2.id,
                    kind=IllustrationRegistryKind.DESIGN,
                    item_key=f"card:ent-orphan:{anon_fk}",
                    entity_id="ent-orphan",
                    position_key=format_position_key(0, 0, 40),
                    is_back_applicable=False,
                    payload_sha256=canonical_sha(no_class_card),
                    payload=no_class_card,
                )
            )
            tx.illustrations.upsert_registry_items(gen_v2.id, bulk_items)
            tx.illustrations.update_generation_state(
                book_id, gen_v2.id, state=IllustrationGenerationState.READY
            )

        expected_url = f"/books/{book_id}/result#{block_anchor(blk0.id)}"
        sql_statements: list[str] = []
        engine = app.unit_of_work._session_factory.kw["bind"]

        def _on_sql(_conn: Any, _cur: Any, stmt: str, _params: Any, _ctx: Any, _exec: Any) -> None:
            sql_statements.append(stmt)

        event.listen(engine, "before_cursor_execute", _on_sql)
        try:
            # v2 registry with kind=design uses targeted IN (...) lookups (bounded SQL count, no full scan).
            sql_statements.clear()
            reg_v2 = client.get(f"/books/{book_id}/illustrations/registry?kind=design").json()
            reg_item_queries = [q for q in sql_statements if "illustration_registry_items" in q]
            # 2 for main page (COUNT + SELECT) + 1 batch ENTITY + 1 batch FACT = 4 queries total!
            assert len(reg_item_queries) <= 4, f"Expected <=4 registry SQL queries, got {len(reg_item_queries)}"
        finally:
            event.remove(engine, "before_cursor_execute", _on_sql)

        cards_by_key = {item["item_key"]: item for item in reg_v2["items"]}
        cat_card = cards_by_key[f"card:{bundle.entity_id}:{bundle.cat_form_key}"]
        assert cat_card["form_key"] == bundle.cat_form_key
        assert cat_card["form_label"] == bundle.cat_form_label
        assert cat_card["summary_ru"] == f"Профессор Макгонагалл — {bundle.cat_form_label}"
        assert cat_card["visual_anchor_en"] == bundle.cat_anchor
        assert cat_card["parts"][0]["origin"] == "source_fact"
        assert cat_card["parts"][0]["sources"][0]["quote"] == quote
        assert cat_card["parts"][0]["sources"][0]["start"] == mid_start
        assert cat_card["parts"][0]["sources"][0]["source_url"] == expected_url
        assert cat_card["parts"][1]["origin"] == "design_assumption"
        # Missing ENTITY + form_class_en=None falls back cleanly to "Облик: human, adult".
        orphan_card = cards_by_key[f"card:ent-orphan:{anon_fk}"]
        assert orphan_card["summary_ru"] == "Облик: human, adult"
        assert orphan_card["parts"][0]["sources"][0]["source_url"] is None

        # Unfiltered registry (kind=None) also decodes v2 DESIGN rows cleanly.
        unfiltered = client.get(f"/books/{book_id}/illustrations/registry?limit=50").json()
        assert any(item["kind"] == "design" and item["form_key"] == bundle.cat_form_key for item in unfiltered["items"])

        # v2 view exposes moment character provenance + form_label + source_url.
        view_v2 = client.get(f"/books/{book_id}/illustrations", params={"section_id": sec0.id}).json()
        char = view_v2["selected_chapter"]["moments"][0]["character_descriptions"][0]
        assert char["form_key"] == bundle.cat_form_key
        assert char["form_label"] == bundle.cat_form_label
        assert char["visual_anchor_en"] == bundle.cat_anchor
        assert char["parts"][0]["sources"][0]["source_url"] == expected_url
        assert char["parts"][1]["origin"] == "design_assumption"

        # v1 historical registry does NOT backfill form_key, form_label, visual_anchor_en, or parts.
        reg_v1 = client.get(
            f"/books/{book_id}/illustrations/registry",
            params={"generation_id": gen_v1.id, "kind": "design"},
        ).json()
        assert reg_v1["items"][0]["form_key"] is None
        assert reg_v1["items"][0]["form_label"] is None
        assert reg_v1["items"][0]["visual_anchor_en"] is None
        assert reg_v1["items"][0]["parts"] == []

        # Negative _attach_source_block: edited source block text clears source_url to None.
        edited_doc = replace(
            doc,
            sections=(
                replace(
                    sec0,
                    blocks=(replace(blk0, text="Completely rewritten paragraph text."), *sec0.blocks[1:]),
                ),
                *doc.ordered_sections[1:],
            ),
        )
        with app.unit_of_work.transaction() as tx:
            tx.documents.save(edited_doc)
        reg_after_edit = client.get(f"/books/{book_id}/illustrations/registry?kind=design").json()
        edited_cat = next(i for i in reg_after_edit["items"] if i["form_key"] == bundle.cat_form_key)
        assert edited_cat["parts"][0]["sources"][0]["source_url"] is None
        view_after_edit = client.get(f"/books/{book_id}/illustrations", params={"section_id": sec0.id}).json()
        assert (
            view_after_edit["selected_chapter"]["moments"][0]["character_descriptions"][0]["parts"][0][
                "sources"
            ][0]["source_url"]
            is None
        )

        # Malformed stored JSON resilience: corrupt parts/fact_ids/start do NOT return HTTP 500.
        with app.unit_of_work.transaction() as tx:
            corrupt_card = {
                "schema_version": 2,
                "entity_id": "ent-corrupt",
                "form_key": anon_fk,
                "family": "human",
                "parts": [
                    {
                        "slots": "hair",
                        "description_en": "dark hair",
                        "origin": "source_fact",
                        "fact_ids": "f1",
                        "sources": [{"fact_id": "f1", "start": "bad", "end": True, "block_id": blk0.id}],
                    }
                ],
            }
            corrupt_scalar_parts = {
                "schema_version": 2,
                "entity_id": "ent-corrupt-2",
                "form_key": anon_fk,
                "parts": 42,
            }
            tx.illustrations.upsert_registry_items(
                gen_v2.id,
                [
                    RegistryItem(
                        gen_v2.id, IllustrationRegistryKind.DESIGN, "card:corrupt:1", "ent-corrupt",
                        format_position_key(0, 0, 1), False, canonical_sha(corrupt_card), corrupt_card,
                    ),
                    RegistryItem(
                        gen_v2.id, IllustrationRegistryKind.DESIGN, "card:corrupt:2", "ent-corrupt-2",
                        format_position_key(0, 0, 2), False, canonical_sha(corrupt_scalar_parts), corrupt_scalar_parts,
                    ),
                ],
            )
        r_corrupt = client.get(f"/books/{book_id}/illustrations/registry?kind=design")
        assert r_corrupt.status_code == 200
        corrupt_item = next(i for i in r_corrupt.json()["items"] if i["item_key"] == "card:corrupt:1")
        assert corrupt_item["parts"][0]["fact_ids"] == []
        assert corrupt_item["parts"][0]["sources"][0]["start"] is None
        assert corrupt_item["parts"][0]["sources"][0]["end"] is None
    finally:
        asyncio.run(app.aclose())


def test_mr4_settings_api_default_3_accepts_4_and_5_rejects_0_and_6(
    application: Application, client: TestClient
) -> None:
    """MR 4: JSON & form settings API default max_per_chapter=3, accept 1..5, reject 0 and 6 with 422."""
    _seed_book(application)

    # 1. Omitting max_per_chapter in JSON defaults to 3 (not 5).
    r_def = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 0,
            "enabled": True,
            "model_reference": "openai/gpt-5-mini",
            "model_prompts": "openai/gpt-5",
        },
    )
    assert r_def.status_code == 200
    assert r_def.json()["settings"]["max_per_chapter"] == 3

    # 2. JSON accepts 4 and 5.
    r_five = client.post(
        "/books/book-1/illustrations/settings",
        json={
            "expected_revision": 1,
            "enabled": True,
            "max_per_chapter": 5,
            "model_reference": "openai/gpt-5-mini",
            "model_prompts": "openai/gpt-5",
        },
    )
    assert r_five.status_code == 200
    assert r_five.json()["settings"]["max_per_chapter"] == 5

    # 3. Form accepts 4 and defaults empty max_per_chapter to 3.
    r_form4 = client.post(
        "/books/book-1/illustrations/settings",
        data={
            "expected_revision": "2",
            "enabled": "true",
            "max_per_chapter": "4",
            "model_reference": "openai/gpt-5-mini",
            "model_prompts": "openai/gpt-5",
        },
        headers={"Accept": "application/json"},
    )
    assert r_form4.status_code == 200
    assert r_form4.json()["settings"]["max_per_chapter"] == 4

    r_form_def = client.post(
        "/books/book-1/illustrations/settings",
        data={
            "expected_revision": "3",
            "enabled": "true",
            "max_per_chapter": "",
            "model_reference": "openai/gpt-5-mini",
            "model_prompts": "openai/gpt-5",
        },
        headers={"Accept": "application/json"},
    )
    assert r_form_def.status_code == 200
    assert r_form_def.json()["settings"]["max_per_chapter"] == 3

    # 4. Out-of-range values 0 and 6 are rejected with 422 in both JSON and form.
    for bad in (0, 6):
        r_bad_json = client.post(
            "/books/book-1/illustrations/settings",
            json={
                "expected_revision": 4,
                "enabled": False,
                "max_per_chapter": bad,
            },
        )
        assert r_bad_json.status_code == 422
        assert r_bad_json.json() == {"detail": {"reason_code": "invalid_request"}}

        r_bad_form = client.post(
            "/books/book-1/illustrations/settings",
            data={"expected_revision": "4", "max_per_chapter": str(bad)},
            headers={"Accept": "application/json"},
        )
        assert r_bad_form.status_code == 422
        assert r_bad_form.json() == {"detail": {"reason_code": "invalid_request"}}
