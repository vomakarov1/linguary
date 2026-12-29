"""HTML page tests for optional illustration viewing, registry pagination, labels and XSS safety (`P6.T1`)."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from lxml import html

from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
from linguary.application.analysis_pass_cache import encode_pass
from linguary.application.llm_dto import NarrativeAnalysisResponse, QuotedSceneResponse
from linguary.application.ports.persistence import BookRecord
from linguary.composition import build_application
from linguary.domain import (
    AnalysisPassKind,
    AnalysisPassResult,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    SourceReference,
    SupportStatus,
)
from linguary.domain.content_plan import canonical_sha
from linguary.domain.illustrations import (
    IllustrationGenerationState,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettings,
    RegistryItem,
)
from linguary.web.app import create_app
from linguary.web.labels import (
    ILLUSTRATION_REASON_LABELS,
    ILLUSTRATION_REGISTRY_KIND_LABELS,
    ILLUSTRATION_STATE_LABELS,
    ILLUSTRATION_STYLE_LABELS,
)
from linguary.web.views import templates

HTML_HEADERS = {"Accept": "text/html"}


class _StagedDummyLLM:
    supports_staged_analysis = True

    async def generate(self, request: Any) -> Any:
        raise AssertionError("HTML read tests must not call LLM")


def _make_v3_app(tmp_path: Path) -> Any:
    return build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="test-key", model="gpt-5-mini", staged_analysis=True),
        ),
        llm_client=_StagedDummyLLM(),
        content_plan_profile="content-plan-v3",
    )


def _seed_v3_book(
    app: Any,
    tmp_path: Path,
    book_id: str,
    *,
    chapter_count: int = 2,
    empty_first: bool = False,
    status: BookStatus = BookStatus.GLOSSARY_REVIEW,
) -> tuple[list[str], str]:
    epub_path = tmp_path / f"{book_id}.epub"
    epub_path.write_bytes(b"PK\x03\x04v3-web-test-epub")
    sections: list[DocumentSection] = []
    sec_ids: list[str] = []
    for idx in range(chapter_count):
        sid = f"{book_id}-sec-{idx:02d}"
        sec_ids.append(sid)
        blocks = (
            ()
            if (empty_first and idx == 0)
            else (
                DocumentBlock(
                    id=f"{book_id}:b{idx}",
                    section_id=sid,
                    type=BlockType.PARAGRAPH,
                    order=0,
                    text=f"Alice opened door {idx} beneath the lantern.",
                    source_reference=SourceReference(f"Text/ch{idx}.xhtml", "p[0]"),
                    support_status=SupportStatus.SUPPORTED,
                ),
            )
        )
        sections.append(
            DocumentSection(
                id=sid,
                document_id=book_id,
                title=f"Chapter {idx + 1}",
                order=idx,
                source_resource_path=f"Text/ch{idx}.xhtml",
                blocks=blocks,
            )
        )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title=f"Web Book {book_id}"),
        source_language="en",
        target_language="ru",
        sections=tuple(sections),
    )
    book = BookRecord(
        id=book_id,
        metadata=doc.metadata,
        source_language="en",
        target_language="ru",
        status=status,
        source_epub_path=str(epub_path),
        created_at=datetime(2026, 11, 12, tzinfo=UTC),
    )
    with app.unit_of_work.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        cond = app.book_conditions.create(tx, book, app.runtime_settings.revision)
    return sec_ids, cond.id


def test_illustrations_tab_present_and_aria_current(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        _seed_v3_book(app, tmp_path, "book-tab")
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            resp = client.get("/books/book-tab/illustrations", headers=HTML_HEADERS)
            assert resp.status_code == 200
            tree = html.fromstring(resp.text)
            tabs = tree.xpath('//nav[@class="tabs"]/a[@href="/books/book-tab/illustrations"]')
            assert len(tabs) == 1
            assert tabs[0].text_content().strip() == "Иллюстрации"
            assert tabs[0].get("aria-current") == "page"
    finally:
        asyncio.run(app.aclose())


def test_illustrations_disabled_and_not_started(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        _seed_v3_book(app, tmp_path, "book-dis")
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # Default: disabled
            r_dis = client.get("/books/book-dis/illustrations", headers=HTML_HEADERS)
            assert r_dis.status_code == 200
            assert ILLUSTRATION_STATE_LABELS["disabled"] in r_dis.text
            assert ILLUSTRATION_REASON_LABELS["channel_disabled"] in r_dis.text

            # Enable -> not_started (compatible v3 conditions)
            app.illustrations.save_settings(
                "book-dis",
                expected_revision=0,
                settings=IllustrationSettings(
                    enabled=True,
                    max_per_chapter=2,
                    model_reference="gpt-5-mini",
                    model_prompts="gpt-5-mini",
                ),
            )
            r_ns = client.get("/books/book-dis/illustrations", headers=HTML_HEADERS)
            assert r_ns.status_code == 200
            assert ILLUSTRATION_STATE_LABELS["not_started"] in r_ns.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_all_12_states_including_revoked_31_reasons_and_4_registry_kinds_have_russian_labels() -> None:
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
    assert len(ILLUSTRATION_REASON_LABELS) == 31
    assert set(ILLUSTRATION_REASON_LABELS.keys()) == {rc.value for rc in IllustrationReasonCode}
    assert len(ILLUSTRATION_REGISTRY_KIND_LABELS) == 4
    assert set(ILLUSTRATION_REGISTRY_KIND_LABELS.keys()) == {
        k.value for k in IllustrationRegistryKind
    }
    assert set(ILLUSTRATION_STYLE_LABELS.keys()) == {"monochrome_ink", "ink_watercolor"}
    assert ILLUSTRATION_STYLE_LABELS["monochrome_ink"] == "Монохромная графика тушью"
    assert ILLUSTRATION_STYLE_LABELS["ink_watercolor"] == "Книжная тушь и акварель"

    # Verify all 4 globals are registered in Jinja2 environment and non-empty Cyrillic text
    for name in (
        "illustration_state_labels",
        "illustration_reason_labels",
        "illustration_registry_kind_labels",
        "illustration_style_labels",
    ):
        mapping = templates.env.globals[name]
        for key, label in mapping.items():
            assert isinstance(label, str) and label.strip() and label != key
            assert any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in label)


def test_illustrations_source_progress_counts_full_narratives(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, cond_id = _seed_v3_book(app, tmp_path, "book-prog", chapter_count=3, empty_first=True)
        # Save a fragment pass (scope_key != "") and one full pass for sec_ids[1]
        nar = NarrativeAnalysisResponse(
            translation_instructions="Сохраняй тон.",
            chapter_summary="Alice opened the door.",
            scenes=(
                QuotedSceneResponse(
                    start_block_id="b1",
                    end_block_id="b1",
                    summary="Алиса открыла дверь.",
                    location="Холл",
                    participants=("Alice",),
                ),
            ),
        )
        encoded = encode_pass(nar)
        encoded["input_suggestions"] = []
        with app.unit_of_work.transaction() as tx:
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id="frag-only",
                    book_id="book-prog",
                    section_id=sec_ids[2],
                    pass_kind=AnalysisPassKind.NARRATIVE,
                    scope_key="frag:0",
                    input_sha256="a" * 64,
                    output_sha256=canonical_sha(encoded),
                    conditions_id=cond_id,
                    attempt_id=None,
                    payload=encoded,
                )
            )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            resp = client.get("/books/book-prog/illustrations", headers=HTML_HEADERS)
            assert resp.status_code == 200
            # Expected content chapters = 2 (sec-00 empty is skipped), ready = 0 (fragment does NOT count!)
            assert "0 / 2 глав" in resp.text
            assert "Пропущено служебных разделов: 1" in resp.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_sequential_analysis_waits_for_source(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(
            app, tmp_path, "book-seq", chapter_count=2, status=BookStatus.ANALYZING
        )
        app.illustrations.save_settings(
            "book-seq",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        asyncio.run(app.illustrations.prepare("book-seq", expected_revision=1))
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            resp = client.get("/books/book-seq/illustrations", headers=HTML_HEADERS)
            assert resp.status_code == 200
            assert ILLUSTRATION_STATE_LABELS["waiting_source"] in resp.text
            assert sec_ids[0] in resp.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_selected_chapter_outside_pagination_window(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-win", chapter_count=5)
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # Window shows chapters 0..1 (offset=0, limit=2), but selected section_id is chapter 4!
            resp = client.get(
                f"/books/book-win/illustrations?offset=0&limit=2&section_id={sec_ids[4]}",
                headers=HTML_HEADERS,
            )
            assert resp.status_code == 200
            assert "Глава: Chapter 5" in resp.text
            assert "Следующие главы" in resp.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_zero_and_skipped_reason(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-zero", chapter_count=2, empty_first=True)
        rev = app.illustrations.save_settings(
            "book-zero",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-zero",
                settings_id=rev.id,
                request_key="req-zero",
                source_sha256="a" * 64,
                source_authority={},
                requested_sections=(sec_ids[1],),
            )
            sc_skip, sc_zero = tx.illustrations.upsert_scopes(
                gen.id,
                [
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=sec_ids[0],
                        section_id=sec_ids[0],
                        section_order=0,
                        section_title="Chapter 1",
                        input_sha256="b" * 64,
                        state=IllustrationScopeState.SKIPPED,
                        reason_code=IllustrationReasonCode.NO_CONTENT.value,
                        summary={},
                    ),
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=sec_ids[1],
                        section_id=sec_ids[1],
                        section_order=1,
                        section_title="Chapter 2",
                        input_sha256="c" * 64,
                        summary={"moment_count": 0},
                    ),
                ],
            )
            tx.illustrations.accept_scope(
                sc_zero.id,
                attempt_id=None,
                expected_input_sha256=sc_zero.input_sha256,
                payload={
                    "schema_version": 1,
                    "section_id": sec_ids[1],
                    "generation_id": gen.id,
                    "style": "monochrome_ink",
                    "moments": [],
                    "zero_reason_ru": "В этой главе только спокойный диалог без выразительного действия.",
                },
                output_sha256="d" * 64,
                summary={"moment_count": 0},
            )
            del sc_skip
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            r1 = client.get(
                f"/books/book-zero/illustrations?section_id={sec_ids[1]}",
                headers=HTML_HEADERS,
            )
            assert r1.status_code == 200
            assert "В этой главе только спокойный диалог без выразительного действия." in r1.text
            assert ILLUSTRATION_REASON_LABELS["no_content"] in r1.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_read_only_registry_panel_paginated_via_api01_and_json_link(
    tmp_path: Path,
) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-reg", chapter_count=1)
        rev = app.illustrations.save_settings(
            "book-reg",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-reg",
                settings_id=rev.id,
                request_key="req-reg",
                source_sha256="a" * 64,
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            items = [
                RegistryItem(
                    generation_id=gen.id,
                    kind=IllustrationRegistryKind.ENTITY if idx % 2 == 0 else IllustrationRegistryKind.FACT,
                    item_key=f"item-{idx:02d}",
                    entity_id=f"ent-{idx:02d}",
                    position_key=f"0000:{idx:04d}",
                    is_back_applicable=True,
                    payload_sha256="e" * 64,
                    payload={"summary_ru": f"Запись справочника №{idx}"},
                )
                for idx in range(5)
            ]
            tx.illustrations.upsert_registry_items(gen.id, items)

        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            resp = client.get(
                "/books/book-reg/illustrations?registry_limit=2&registry_offset=0",
                headers=HTML_HEADERS,
            )
            assert resp.status_code == 200
            tree = html.fromstring(resp.text)
            assert "Запись справочника №0" in resp.text
            assert "Запись справочника №1" in resp.text
            assert "Запись справочника №2" not in resp.text
            # Next page link targets API-01 with registry_offset=2
            next_links = tree.xpath('//a[contains(@href, "registry_offset=2")]')
            assert next_links
            assert "/books/book-reg/illustrations?" in next_links[0].get("href", "")
            # JSON link explicitly labeled «JSON справочника» targeting API-04
            json_links = tree.xpath('//a[normalize-space(.)="JSON справочника"]')
            assert len(json_links) == 1
            assert "/books/book-reg/illustrations/registry" in json_links[0].get("href", "")
            # Kind filter link works via API-01
            r_fact = client.get(
                "/books/book-reg/illustrations?registry_kind=fact&registry_limit=10",
                headers=HTML_HEADERS,
            )
            assert r_fact.status_code == 200
            assert "Запись справочника №1" in r_fact.text
            assert "Запись справочника №0" not in r_fact.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_history_read_only_uses_is_history(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-hist", chapter_count=1)
        rev1 = app.illustrations.save_settings(
            "book-hist",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            gen1, _ = tx.illustrations.create_or_get_generation(
                "book-hist",
                settings_id=rev1.id,
                request_key="req-h1",
                source_sha256="a" * 64,
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            tx.illustrations.revoke_generation(
                "book-hist", gen1.id, reason_code=IllustrationReasonCode.SETTINGS_CHANGED.value
            )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # Viewing current book (no active generation, is_history=False) -> NO history banner!
            r_curr = client.get("/books/book-hist/illustrations", headers=HTML_HEADERS)
            assert r_curr.status_code == 200
            assert "Историческое поколение (только чтение)" not in r_curr.text
            # History table shows revoked Russian label
            assert ILLUSTRATION_STATE_LABELS["revoked"] in r_curr.text

            # Explicitly opening revoked gen1 -> is_history=True -> banner shown!
            r_hist = client.get(
                f"/books/book-hist/illustrations?generation_id={gen1.id}",
                headers=HTML_HEADERS,
            )
            assert r_hist.status_code == 200
            assert "Историческое поколение (только чтение)" in r_hist.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_textarea_breakout_and_xss_escaped_in_all_fields(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-xss", chapter_count=1)
        rev = app.illustrations.save_settings(
            "book-xss",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        xss = '</textarea><script>alert("xss")</script>'
        prompt_exact = f'Line 1 "quoted"\n{xss}\nLine 3'
        with app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-xss",
                settings_id=rev.id,
                request_key="req-xss",
                source_sha256="a" * 64,
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            sc = tx.illustrations.upsert_scopes(
                gen.id,
                [
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=sec_ids[0],
                        section_id=sec_ids[0],
                        section_order=0,
                        section_title="Chapter 1",
                        input_sha256="b" * 64,
                        summary={"moment_count": 1},
                    )
                ],
            )[0]
            tx.illustrations.accept_scope(
                sc.id,
                attempt_id=None,
                expected_input_sha256=sc.input_sha256,
                payload={
                    "schema_version": 1,
                    "section_id": sec_ids[0],
                    "generation_id": gen.id,
                    "style": "monochrome_ink",
                    "moments": [
                        {
                            "id": "m1",
                            "scene_id": "s0",
                            "title_ru": f"Заголовок {xss}",
                            "reason_ru": f"Причина {xss}",
                            "event_ru": f"Событие {xss}",
                            "prompt_en": prompt_exact,
                            "insert_after_block_id": "book-xss:b0",
                            "anchors": [
                                {
                                    "block_id": "book-xss:b0",
                                    "start": 0,
                                    "end": 5,
                                    "quote": f"Цитата {xss}",
                                }
                            ],
                            "character_descriptions": [
                                {
                                    "entity_id": "e1",
                                    "name_ru": f"Герой {xss}",
                                    "description_ru": f"Описание {xss}",
                                    "description_en": f"Desc {xss}",
                                    "fact_ids": [],
                                    "assumptions_ru": [f"Допущение {xss}"],
                                }
                            ],
                            "location_descriptions": [
                                {
                                    "entity_id": "l1",
                                    "name_ru": f"Место {xss}",
                                    "description_ru": f"Локация {xss}",
                                    "description_en": f"Loc {xss}",
                                    "fact_ids": [],
                                    "assumptions_ru": [],
                                }
                            ],
                            "assumptions_ru": [f"Решение {xss}"],
                        }
                    ],
                },
                output_sha256="c" * 64,
                summary={"moment_count": 1},
            )
            tx.illustrations.upsert_registry_items(
                gen.id,
                [
                    RegistryItem(
                        generation_id=gen.id,
                        kind=IllustrationRegistryKind.ENTITY,
                        item_key="e1",
                        entity_id="e1",
                        position_key="0000:0000",
                        is_back_applicable=True,
                        payload_sha256="d" * 64,
                        payload={"summary_ru": f"Реестр {xss}"},
                    )
                ],
            )

        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            resp = client.get(
                f"/books/book-xss/illustrations?section_id={sec_ids[0]}",
                headers=HTML_HEADERS,
            )
            assert resp.status_code == 200
            # Raw <script> MUST NOT appear anywhere in HTML!
            assert "<script>alert(" not in resp.text
            tree = html.fromstring(resp.text)
            assert len(tree.xpath("//textarea")) == 1
            textareas = tree.xpath('//textarea[@id="prompt-m1"]')
            assert len(textareas) == 1
            assert textareas[0].get("readonly") is not None
            # Exact verbatim prompt_en without leading/trailing indentation!
            assert textareas[0].text == prompt_exact
            assert "&lt;/textarea&gt;&lt;script&gt;alert(" in resp.text
            for prefix in ("Заголовок", "Причина", "Событие", "Герой", "Место", "Реестр"):
                assert prefix in resp.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_no_meta_refresh_or_polling_selectors(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-nopoll", chapter_count=1)
        rev = app.illustrations.save_settings(
            "book-nopoll",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-nopoll",
                settings_id=rev.id,
                request_key="req-np",
                source_sha256="a" * 64,
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            tx.illustrations.update_generation_state(
                "book-nopoll", gen.id, state=IllustrationGenerationState.RUNNING
            )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            resp = client.get("/books/book-nopoll/illustrations", headers=HTML_HEADERS)
            assert resp.status_code == 200
            assert 'http-equiv="refresh"' not in resp.text.lower()
            assert "data-result-page" not in resp.text
            assert "data-active-task" not in resp.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_settings_no_hidden_prepare(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        _seed_v3_book(app, tmp_path, "book-set", chapter_count=1)
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            r = client.post(
                "/books/book-set/illustrations/settings",
                data={
                    "expected_revision": "0",
                    "enabled": "true",
                    "max_per_chapter": "2",
                    "style": "monochrome_ink",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                    "return_offset": "0",
                    "return_limit": "10",
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert r.status_code == 303
            view = app.illustrations.get("book-set")
            assert view.enabled is True
            assert view.active_generation_id is None
            assert view.state == "not_started"
            with app.unit_of_work.read_transaction() as tx:
                assert tx.tasks.list_for_book("book-set") == ()
    finally:
        asyncio.run(app.aclose())


def test_illustrations_settings_unchecked_enabled_round_trip(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        _seed_v3_book(app, tmp_path, "book-chk", chapter_count=1)
        app.illustrations.save_settings(
            "book-chk",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # HTML page renders checked checkbox without duplicate hidden input
            page = client.get("/books/book-chk/illustrations", headers=HTML_HEADERS)
            tree = html.fromstring(page.text)
            enabled_inputs = tree.xpath('//form[contains(@action, "/illustrations/settings")]//input[@name="enabled"]')
            assert len(enabled_inputs) == 1
            assert enabled_inputs[0].get("type") == "checkbox"
            assert enabled_inputs[0].get("checked") is not None

            # Submitting form with unchecked checkbox (no `enabled` key) cleanly disables channel!
            resp = client.post(
                "/books/book-chk/illustrations/settings",
                data={
                    "expected_revision": "1",
                    "max_per_chapter": "2",
                    "style": "monochrome_ink",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert resp.status_code == 303
            assert app.illustrations.get("book-chk").enabled is False
    finally:
        asyncio.run(app.aclose())


def _epub_sha(tmp_path: Path, book_id: str) -> str:
    return hashlib.sha256((tmp_path / f"{book_id}.epub").read_bytes()).hexdigest()


def test_illustrations_settings_change_and_force_new_do_not_redirect_to_revoked_history(
    tmp_path: Path,
) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-redir", chapter_count=1)
        rev = app.illustrations.save_settings(
            "book-redir",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-redir",
                settings_id=rev.id,
                request_key="req-rd",
                source_sha256=_epub_sha(tmp_path, "book-redir"),
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            tx.illustrations.update_generation_state(
                "book-redir",
                gen.id,
                state=IllustrationGenerationState.FAILED,
                reason_code=IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value,
            )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # View current generation explicitly via ?generation_id=gen.id
            page = client.get(
                f"/books/book-redir/illustrations?generation_id={gen.id}",
                headers=HTML_HEADERS,
            )
            assert page.status_code == 200
            tree = html.fromstring(page.text)
            # Settings form MUST NOT carry return_generation_id
            settings_ret_gen = tree.xpath(
                '//form[contains(@action, "/illustrations/settings")]//input[@name="return_generation_id"]'
            )
            assert settings_ret_gen == []
            # force_new_generation form MUST NOT carry return_generation_id
            force_new_forms = tree.xpath(
                '//form[.//input[@name="force_new_generation" and @value="true"]]'
            )
            assert len(force_new_forms) == 1
            assert force_new_forms[0].xpath('.//input[@name="return_generation_id"]') == []
    finally:
        asyncio.run(app.aclose())


def test_illustrations_actions_current_generation_only(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-act", chapter_count=1)
        rev = app.illustrations.save_settings(
            "book-act",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-act",
                settings_id=rev.id,
                request_key="req-act",
                source_sha256="a" * 64,
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            tx.illustrations.revoke_generation(
                "book-act", gen.id, reason_code=IllustrationReasonCode.SETTINGS_CHANGED.value
            )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # Historical view: NO settings/prepare/retry forms!
            r_hist = client.get(
                f"/books/book-act/illustrations?generation_id={gen.id}",
                headers=HTML_HEADERS,
            )
            tree_hist = html.fromstring(r_hist.text)
            assert tree_hist.xpath('//form[contains(@action, "/illustrations/prepare")]') == []
            assert tree_hist.xpath('//form[contains(@action, "/illustrations/retry")]') == []
            assert tree_hist.xpath('//form[contains(@action, "/illustrations/settings")]') == []

            # Current view: prepare form IS present!
            r_curr = client.get("/books/book-act/illustrations", headers=HTML_HEADERS)
            tree_curr = html.fromstring(r_curr.text)
            assert len(tree_curr.xpath('//form[contains(@action, "/illustrations/prepare")]')) == 1
    finally:
        asyncio.run(app.aclose())


def test_illustrations_prepare_whole_book_from_chapter_preserves_view_params(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-wb", chapter_count=4)
        app.illustrations.save_settings(
            "book-wb",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # Viewing chapter 3 with offset=2, limit=2
            page = client.get(
                f"/books/book-wb/illustrations?offset=2&limit=2&section_id={sec_ids[2]}",
                headers=HTML_HEADERS,
            )
            tree = html.fromstring(page.text)
            form = tree.xpath('//form[contains(@action, "/illustrations/prepare")]')[0]
            assert form.xpath('.//input[@name="return_offset"]/@value') == ["2"]
            assert form.xpath('.//input[@name="return_limit"]/@value') == ["2"]
            assert form.xpath('.//input[@name="return_section_id"]/@value') == [sec_ids[2]]

            # Submit "whole book" (section_id="") -> 303 redirect preserves offset=2&limit=2&section_id=ch3!
            resp = client.post(
                "/books/book-wb/illustrations/prepare",
                data={
                    "expected_revision": "1",
                    "section_id": "",
                    "return_offset": "2",
                    "return_limit": "2",
                    "return_section_id": sec_ids[2],
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert resp.status_code == 303
            loc = resp.headers["location"]
            assert "offset=2" in loc
            assert "limit=2" in loc
            assert f"section_id={sec_ids[2]}" in loc
    finally:
        asyncio.run(app.aclose())


def test_illustrations_retry_form_303_preserves_return_params(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-ret", chapter_count=2)
        rev = app.illustrations.save_settings(
            "book-ret",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-ret",
                settings_id=rev.id,
                request_key="req-ret",
                source_sha256=_epub_sha(tmp_path, "book-ret"),
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            sc = tx.illustrations.upsert_scopes(
                gen.id,
                [
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.EXTRACT,
                        scope_key="extract:p0",
                        input_sha256="b" * 64,
                        summary={},
                    )
                ],
            )[0]
            tx.illustrations.fail_scope(
                sc.id, reason_code=IllustrationReasonCode.PROVIDER_ERROR.value
            )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            resp = client.post(
                "/books/book-ret/illustrations/retry",
                data={
                    "expected_revision": "1",
                    "expected_generation_id": gen.id,
                    "section_id": "",
                    "return_offset": "1",
                    "return_limit": "5",
                    "return_section_id": sec_ids[1],
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert resp.status_code == 303
            loc = resp.headers["location"]
            assert "offset=1" in loc
            assert "limit=5" in loc
            assert f"section_id={sec_ids[1]}" in loc
    finally:
        asyncio.run(app.aclose())


def test_illustrations_stale_form_conflict_409_and_invalid_form_422_safe_html(tmp_path: Path) -> None:
    app = _make_v3_app(tmp_path)
    try:
        _seed_v3_book(app, tmp_path, "book-err", chapter_count=1)
        app.illustrations.save_settings(
            "book-err",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # Stale expected_revision=0 when current is 1 -> 409 HTML with Russian label
            r409 = client.post(
                "/books/book-err/illustrations/settings",
                data={
                    "expected_revision": "0",
                    "enabled": "true",
                    "max_per_chapter": "3",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers=HTML_HEADERS,
            )
            assert r409.status_code == 409
            assert ILLUSTRATION_REASON_LABELS["revision_conflict"] in r409.text
            assert "Traceback" not in r409.text

            # Invalid max_per_chapter=99 -> 422 safe HTML
            r422 = client.post(
                "/books/book-err/illustrations/settings",
                data={
                    "expected_revision": "1",
                    "enabled": "true",
                    "max_per_chapter": "99",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers=HTML_HEADERS,
            )
            assert r422.status_code == 422
            assert ILLUSTRATION_REASON_LABELS["invalid_request"] in r422.text
            assert "Traceback" not in r422.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_missing_analysis_and_call_limit_new_generation(tmp_path: Path) -> None:
    # 1) Non-staged book -> needs_analysis notice & no prepare button
    legacy_app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "legacy_data")),
            llm=LLMSettings(api_key="test-key", model="gpt-5-mini", staged_analysis=False),
        ),
        llm_client=_StagedDummyLLM(),
    )
    try:
        _seed_v3_book(legacy_app, tmp_path, "book-leg", chapter_count=1)
        legacy_app.illustrations.save_settings(
            "book-leg",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        web_leg = create_app(application=legacy_app, run_background_worker=False)
        with TestClient(web_leg, base_url="http://127.0.0.1:8000") as client:
            r = client.get("/books/book-leg/illustrations", headers=HTML_HEADERS)
            assert r.status_code == 200
            assert ILLUSTRATION_STATE_LABELS["needs_analysis"] in r.text
            assert "Автоматический платный переанализ книги не запускается." in r.text
            tree = html.fromstring(r.text)
            assert tree.xpath('//form[contains(@action, "/illustrations/prepare")]') == []
    finally:
        asyncio.run(legacy_app.aclose())

    # 2) call_limit_exhausted -> explicit force_new_generation=true button rendered!
    v3_app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(v3_app, tmp_path, "book-lim", chapter_count=1)
        rev = v3_app.illustrations.save_settings(
            "book-lim",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with v3_app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-lim",
                settings_id=rev.id,
                request_key="req-lim",
                source_sha256=_epub_sha(tmp_path, "book-lim"),
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            tx.illustrations.update_generation_state(
                "book-lim",
                gen.id,
                state=IllustrationGenerationState.FAILED,
                reason_code=IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value,
            )
        web_v3 = create_app(application=v3_app, run_background_worker=False)
        with TestClient(web_v3, base_url="http://127.0.0.1:8000") as client:
            r = client.get("/books/book-lim/illustrations", headers=HTML_HEADERS)
            assert r.status_code == 200
            assert ILLUSTRATION_REASON_LABELS["call_limit_exhausted"] in r.text
            tree = html.fromstring(r.text)
            assert len(
                tree.xpath('//form[.//input[@name="force_new_generation" and @value="true"]]')
            ) == 1
    finally:
        asyncio.run(v3_app.aclose())


def test_illustrations_prepare_on_stale_omits_return_generation_id_and_alias_verdict_is_russian(
    tmp_path: Path,
) -> None:
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-st", chapter_count=1)
        rev = app.illustrations.save_settings(
            "book-st",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            # Active generation with mismatched source_sha256 -> state == "stale", is_history == False
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-st",
                settings_id=rev.id,
                request_key="req-st",
                source_sha256="0" * 64,
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            tx.illustrations.upsert_registry_items(
                gen.id,
                [
                    RegistryItem(
                        generation_id=gen.id,
                        kind=IllustrationRegistryKind.ALIAS_DECISION,
                        item_key="pair-1",
                        entity_id="ent-1",
                        position_key="0000:0000",
                        is_back_applicable=False,
                        payload_sha256="f" * 64,
                        payload={"verdict": "same_entity"},
                    ),
                    RegistryItem(
                        generation_id=gen.id,
                        kind=IllustrationRegistryKind.ALIAS_DECISION,
                        item_key="pair-2",
                        entity_id="ent-2",
                        position_key="0000:0001",
                        is_back_applicable=False,
                        payload_sha256="e" * 64,
                        payload={"verdict": "different"},
                    ),
                ],
            )

        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            r = client.get(
                f"/books/book-st/illustrations?generation_id={gen.id}",
                headers=HTML_HEADERS,
            )
            assert r.status_code == 200
            tree = html.fromstring(r.text)
            prepare_forms = tree.xpath('//form[contains(@action, "/illustrations/prepare")]')
            assert len(prepare_forms) == 1
            # On stale generation, prepare form MUST NOT carry return_generation_id of the stale gen!
            assert prepare_forms[0].xpath('.//input[@name="return_generation_id"]') == []
            # Default view without registry_kind hides noisy ALIAS_DECISION records!
            assert "один и тот же образ" not in r.text
            assert "разные образы" not in r.text
            assert "same_entity" not in r.text

            # Explicit registry_kind=alias_decision shows ALIAS_DECISION verdicts in Russian (no raw English enum).
            r_alias = client.get(
                f"/books/book-st/illustrations?generation_id={gen.id}&registry_kind=alias_decision",
                headers=HTML_HEADERS,
            )
            assert r_alias.status_code == 200
            assert "один и тот же образ" in r_alias.text
            assert "разные образы" in r_alias.text
            assert "same_entity" not in r_alias.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_stopped_legacy_page_and_html_force_new_generation_form(
    tmp_path: Path,
) -> None:
    from linguary.domain.illustrations import (
        ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
        LEGACY_ILLUSTRATION_POLICY_VERSION,
        IllustrationPolicy,
    )

    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-leg-html", chapter_count=1)
        rev = app.illustrations.save_settings(
            "book-leg-html",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
                policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
            ),
        )
        with app.unit_of_work.transaction() as tx:
            old, _ = tx.illustrations.create_or_get_generation(
                "book-leg-html",
                settings_id=rev.id,
                request_key="leg-html",
                source_sha256=_epub_sha(tmp_path, "book-leg-html"),
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            tx.illustrations.update_generation_state(
                "book-leg-html",
                old.id,
                state=IllustrationGenerationState.FAILED,
                reason_code=IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value,
            )

        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            page = client.get("/books/book-leg-html/illustrations", headers=HTML_HEADERS)
            assert page.status_code == 200
            assert ILLUSTRATION_REASON_LABELS["policy_version_unsupported"] in page.text
            tree = html.fromstring(page.text)
            assert tree.xpath('//form[contains(@action, "/illustrations/retry")]') == []
            force_forms = tree.xpath(
                '//form[.//input[@name="force_new_generation" and @value="true"]]'
            )
            assert len(force_forms) == 1
            assert force_forms[0].xpath('.//input[@name="expected_generation_id"]/@value') == [old.id]
            assert force_forms[0].xpath('.//input[@name="return_generation_id"]') == []
            assert "Создать новое поколение" in force_forms[0].text_content()

            # Wrong expected_generation_id from HTML form returns 404/409 error page.
            bad_submit = client.post(
                "/books/book-leg-html/illustrations/prepare",
                data={
                    "expected_revision": "1",
                    "expected_generation_id": "nonexistent-gen",
                    "force_new_generation": "true",
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert bad_submit.status_code == 404

            # Valid HTML form submission redirects 303 and upgrades book to v2 generation.
            ok_submit = client.post(
                "/books/book-leg-html/illustrations/prepare",
                data={
                    "expected_revision": "1",
                    "expected_generation_id": old.id,
                    "force_new_generation": "true",
                    "return_offset": "0",
                    "return_limit": "20",
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert ok_submit.status_code == 303
            with app.unit_of_work.read_transaction() as tx:
                head = tx.illustrations.get_head("book-leg-html")
                assert head.revision_number == 2
                assert head.active_generation_id not in (None, old.id)
                assert head.effective_settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
    finally:
        asyncio.run(app.aclose())


def test_illustrations_v2_cards_html_distinguishes_facts_assumptions_forms_and_escapes_html(
    tmp_path: Path,
) -> None:
    from tests.integration.illustration_card_fixtures import seed_v2_mcgonagall_fixture

    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-v2-html", chapter_count=1)
        blk_id = "book-v2-html:b0"
        quote = "Alice opened door 0"
        xss_name = 'McGonagall <script>alert("x")</script>'
        xss_assumption = 'Тёмная мантия <img src=x onerror="alert(1)">'

        rev = app.illustrations.save_settings(
            "book-v2-html",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        with app.unit_of_work.transaction() as tx:
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-v2-html",
                settings_id=rev.id,
                request_key="v2-html",
                source_sha256=_epub_sha(tmp_path, "book-v2-html"),
                source_authority={},
                requested_sections=tuple(sec_ids),
            )
            bundle = seed_v2_mcgonagall_fixture(
                tx,
                generation_id=gen.id,
                section_id=sec_ids[0],
                section_title="Chapter 1",
                block_id=blk_id,
                quote=quote,
                canonical_name=xss_name,
                glossary_translation_ru=None,
                human_assumption_ru=xss_assumption,
                moment_form="human",
                moment_title_ru="Появление профессора",
            )
            tx.illustrations.update_generation_state(
                "book-v2-html", gen.id, state=IllustrationGenerationState.READY
            )

        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            resp = client.get(
                f"/books/book-v2-html/illustrations?section_id={sec_ids[0]}&registry_kind=design",
                headers=HTML_HEADERS,
            )
            assert resp.status_code == 200
            assert '<script>alert("x")</script>' not in resp.text
            assert '&lt;script&gt;alert(&#34;x&#34;)&lt;/script&gt;' in resp.text
            assert '<img src=x onerror="alert(1)">' not in resp.text
            tree = html.fromstring(resp.text)
            human_badges = tree.xpath(f'//span[@data-form-key="{bundle.human_form_key}"]')
            cat_badges = tree.xpath(f'//span[@data-form-key="{bundle.cat_form_key}"]')
            assert len(human_badges) == 2  # registry + chapter moment
            assert len(cat_badges) == 1
            assert all(bundle.human_form_label in b.text_content() for b in human_badges)
            assert bundle.cat_form_label in cat_badges[0].text_content()
            assert tree.xpath('//li[@data-part-origin="source_fact" and contains(., "Факт из текста")]')
            assert tree.xpath(
                '//li[@data-part-origin="design_assumption" and contains(., "Художественное допущение")]'
            )
            provenance_links = tree.xpath(
                '//ul[@data-visual-parts]//a[contains(@href, "/books/book-v2-html/result#") and text()="К тексту"]'
            )
            assert len(provenance_links) == 3  # 2 registry cards + 1 chapter moment
            assert bundle.human_anchor in resp.text
            assert bundle.cat_anchor in resp.text
    finally:
        asyncio.run(app.aclose())


def test_illustrations_style_select_roundtrip_conflict_revocation_and_history_ui_checklist(
    tmp_path: Path,
) -> None:
    """Covers all 5 UI checklist items for style selection and historical style display."""
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, _ = _seed_v3_book(app, tmp_path, "book-style-ui", chapter_count=1)
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # 1. <select id="ill-style" name="style"> renders both profiles (no hidden style input).
            page0 = client.get("/books/book-style-ui/illustrations", headers=HTML_HEADERS)
            assert page0.status_code == 200
            tree0 = html.fromstring(page0.text)
            assert tree0.xpath('//form[contains(@action, "/illustrations/settings")]//input[@name="style"]') == []
            selects = tree0.xpath('//form[contains(@action, "/illustrations/settings")]//select[@id="ill-style" and @name="style"]')
            assert len(selects) == 1
            options = {
                opt.get("value"): opt.text_content().strip()
                for opt in selects[0].xpath("./option")
            }
            assert options == {
                "monochrome_ink": "Монохромная графика тушью",
                "ink_watercolor": "Книжная тушь и акварель",
            }
            assert selects[0].xpath('./option[@selected]/@value') == ["monochrome_ink"]

            # 2. Choose "Книжная тушь и акварель", save -> 303 redirect -> card & form reflect ink_watercolor, revision=1.
            save_wc = client.post(
                "/books/book-style-ui/illustrations/settings",
                data={
                    "expected_revision": "0",
                    "enabled": "true",
                    "max_per_chapter": "2",
                    "style": "ink_watercolor",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                    "return_offset": "0",
                    "return_limit": "10",
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert save_wc.status_code == 303
            page1 = client.get(save_wc.headers["location"], headers=HTML_HEADERS)
            assert page1.status_code == 200
            tree1 = html.fromstring(page1.text)
            profile_dd = tree1.xpath('//dt[normalize-space(.)="Профиль оформления"]/following-sibling::dd[1]')
            assert len(profile_dd) == 1
            assert profile_dd[0].text_content().strip() == "Книжная тушь и акварель"
            assert tree1.xpath('//select[@id="ill-style"]/option[@selected]/@value') == ["ink_watercolor"]
            assert tree1.xpath('//form[contains(@action, "/illustrations/settings")]//input[@name="expected_revision"]/@value') == ["1"]

            # 3. Stale expected_revision=0 returns 409 HTML conflict message cleanly (no crash); invalid style -> 422.
            stale = client.post(
                "/books/book-style-ui/illustrations/settings",
                data={
                    "expected_revision": "0",
                    "enabled": "true",
                    "max_per_chapter": "2",
                    "style": "monochrome_ink",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers=HTML_HEADERS,
            )
            assert stale.status_code == 409
            assert ILLUSTRATION_REASON_LABELS["revision_conflict"] in stale.text
            assert "Traceback" not in stale.text

            bad_style_json = client.post(
                "/books/book-style-ui/illustrations/settings",
                json={
                    "expected_revision": 1,
                    "enabled": True,
                    "max_per_chapter": 2,
                    "style": "oil_painting",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
            )
            assert bad_style_json.status_code == 422
            assert bad_style_json.json() == {"detail": {"reason_code": "invalid_request"}}

            bad_style_html = client.post(
                "/books/book-style-ui/illustrations/settings",
                data={
                    "expected_revision": "1",
                    "enabled": "true",
                    "max_per_chapter": "2",
                    "style": "oil_painting",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers=HTML_HEADERS,
            )
            assert bad_style_html.status_code == 422
            assert ILLUSTRATION_REASON_LABELS["invalid_request"] in bad_style_html.text

            # 4. Seed active generation under ink_watercolor, switch back to monochrome_ink -> gen1 revoked into History.
            with app.unit_of_work.transaction() as tx:
                head = tx.illustrations.get_head("book-style-ui")
                assert head.settings_id is not None
                gen1, _ = tx.illustrations.create_or_get_generation(
                    "book-style-ui",
                    settings_id=head.settings_id,
                    request_key="req-style-ui-1",
                    source_sha256=_epub_sha(tmp_path, "book-style-ui"),
                    source_authority={},
                    requested_sections=tuple(sec_ids),
                )
                tx.illustrations.update_generation_state(
                    "book-style-ui", gen1.id, state=IllustrationGenerationState.READY
                )

            switch_mono = client.post(
                "/books/book-style-ui/illustrations/settings",
                data={
                    "expected_revision": "1",
                    "enabled": "true",
                    "max_per_chapter": "2",
                    "style": "monochrome_ink",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert switch_mono.status_code == 303
            page2 = client.get(switch_mono.headers["location"], headers=HTML_HEADERS)
            assert page2.status_code == 200
            tree2 = html.fromstring(page2.text)
            assert tree2.xpath('//dt[normalize-space(.)="Профиль оформления"]/following-sibling::dd[1]')[0].text_content().strip() == "Монохромная графика тушью"
            assert tree2.xpath('//select[@id="ill-style"]/option[@selected]/@value') == ["monochrome_ink"]
            hist_links = tree2.xpath(f'//section[@aria-labelledby="illustration-history-heading"]//a[contains(@href, "generation_id={gen1.id}")]')
            assert len(hist_links) == 1
            assert ILLUSTRATION_STATE_LABELS["revoked"] in page2.text

            # 5. Open historical generation from History link -> form & action buttons hidden,
            #    and historical style displays as human-readable label «Книжная тушь и акварель»!
            hist_href = hist_links[0].get("href")
            assert hist_href is not None
            hist_page = client.get(hist_href, headers=HTML_HEADERS)
            assert hist_page.status_code == 200
            tree_h = html.fromstring(hist_page.text)
            assert "Историческое поколение (только чтение)" in hist_page.text
            assert tree_h.xpath('//form[contains(@action, "/illustrations/settings")]') == []
            assert tree_h.xpath('//form[contains(@action, "/illustrations/prepare")]') == []
            assert tree_h.xpath('//form[contains(@action, "/illustrations/retry")]') == []
            assert tree_h.xpath('//select[@id="ill-style"]') == []
            hist_profile_dd = tree_h.xpath('//dt[normalize-space(.)="Профиль оформления"]/following-sibling::dd[1]')
            assert len(hist_profile_dd) == 1
            assert hist_profile_dd[0].text_content().strip() == "Книжная тушь и акварель"

            # JSON view of historical generation also reflects its saved style while keeping head revision.
            hist_json = client.get(hist_href).json()
            assert hist_json["is_history"] is True
            assert hist_json["settings_revision"] == 2
            assert hist_json["settings"]["style"] == "ink_watercolor"
    finally:
        asyncio.run(app.aclose())


def test_illustrations_caption_en_rendered_conditionally_in_html_and_json(tmp_path: Path) -> None:
    """MR 1A.4: caption_en displays in HTML (XSS-safe) and JSON when present; omitted cleanly on legacy moments."""
    app = _make_v3_app(tmp_path)
    try:
        sec_ids, cond_id = _seed_v3_book(app, tmp_path, "book-caption-ui", chapter_count=1)
        sec0 = sec_ids[0]
        with app.unit_of_work.transaction() as tx:
            rev = tx.illustrations.save_settings(
                "book-caption-ui",
                expected_revision=0,
                settings=IllustrationSettings(
                    enabled=True, max_per_chapter=2, model_reference="gpt-5-mini", model_prompts="gpt-5-mini",
                ),
            )
            gen, _ = tx.illustrations.create_or_get_generation(
                "book-caption-ui",
                settings_id=rev.id,
                request_key="req-caption-ui",
                source_sha256="a" * 64,
                source_authority={"conditions_id": cond_id},
                requested_sections=(sec0,),
            )
            payload = {
                "schema_version": 1,
                "section_id": sec0,
                "generation_id": gen.id,
                "zero_reason_ru": None,
                "moments": [
                    {
                        "id": "m-with-caption",
                        "scene_id": "sc-0",
                        "title_ru": "Момент с подписью",
                        "reason_ru": "Ключевой кадр",
                        "event_ru": "Алиса открывает дверь",
                        "prompt_en": "Alice opens the door. Style: monochrome ink.",
                        "caption_en": "Alice opens the <door> beneath a lantern",
                        "insert_after_block_id": "book-caption-ui:b0",
                        "anchors": [{"block_id": "book-caption-ui:b0", "start": 0, "end": 5, "quote": "Alice"}],
                        "character_descriptions": [],
                        "location_descriptions": [],
                        "assumptions_ru": [],
                    },
                    {
                        "id": "m-legacy-no-caption",
                        "scene_id": "sc-0",
                        "title_ru": "Старый момент без подписи",
                        "reason_ru": "Ключевой кадр",
                        "event_ru": "Алиса ждёт",
                        "prompt_en": "Alice waits quietly. Style: monochrome ink.",
                        "insert_after_block_id": "book-caption-ui:b0",
                        "anchors": [{"block_id": "book-caption-ui:b0", "start": 0, "end": 5, "quote": "Alice"}],
                        "character_descriptions": [],
                        "location_descriptions": [],
                        "assumptions_ru": [],
                    },
                ],
            }
            tx.illustrations.upsert_scopes(
                gen.id,
                [
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=f"chapter:{sec0}",
                        input_sha256=canonical_sha({"sec": sec0}),
                        section_id=sec0,
                        section_order=0,
                        section_title="Chapter 1",
                        state=IllustrationScopeState.ACCEPTED,
                        output_sha256=canonical_sha(payload),
                        payload=payload,
                        summary={"moment_count": 2},
                    )
                ],
            )
            tx.illustrations.update_generation_state(
                "book-caption-ui", gen.id, state=IllustrationGenerationState.READY
            )

        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            html_resp = client.get(
                f"/books/book-caption-ui/illustrations?section_id={sec0}",
                headers=HTML_HEADERS,
            )
            assert html_resp.status_code == 200
            assert "Alice opens the &lt;door&gt; beneath a lantern" in html_resp.text
            tree = html.fromstring(html_resp.text)
            with_cap_article = tree.xpath('//article[@id="moment-m-with-caption"]')[0]
            legacy_article = tree.xpath('//article[@id="moment-m-legacy-no-caption"]')[0]
            assert "Подпись (EN):" in with_cap_article.text_content()
            assert "Alice opens the <door> beneath a lantern" in with_cap_article.text_content()
            assert "Подпись (EN):" not in legacy_article.text_content()

            json_resp = client.get(f"/books/book-caption-ui/illustrations?section_id={sec0}").json()
            moments_by_id = {m["id"]: m for m in json_resp["selected_chapter"]["moments"]}
            assert moments_by_id["m-with-caption"]["caption_en"] == "Alice opens the <door> beneath a lantern"
            assert moments_by_id["m-legacy-no-caption"]["caption_en"] == ""
    finally:
        asyncio.run(app.aclose())


def test_illustrations_stage_models_details_form_preserve_clear_conflict_and_json_api(
    tmp_path: Path,
) -> None:
    app = _make_v3_app(tmp_path)
    try:
        _seed_v3_book(app, tmp_path, "book-stage-ui", chapter_count=1)
        web = create_app(application=app, run_background_worker=False)
        stage_names = (
            "model_extract",
            "model_alias",
            "model_design",
            "model_candidates",
            "model_selection",
            "model_prompt",
        )

        def _extract_settings_form(html_text: str) -> tuple[Any, dict[str, str]]:
            tree = html.fromstring(html_text)
            form = tree.xpath('//form[contains(@action, "/illustrations/settings")]')[0]
            payload: dict[str, str] = {}
            for inp in form.xpath(".//input"):
                name = inp.get("name")
                if not name:
                    continue
                if inp.get("type") == "checkbox":
                    if inp.get("checked") is not None:
                        payload[name] = inp.get("value", "true")
                else:
                    payload[name] = inp.get("value", "")
            for sel in form.xpath(".//select"):
                name = sel.get("name")
                if not name:
                    continue
                selected = sel.xpath(".//option[@selected]")
                payload[name] = selected[0].get("value", "") if selected else ""
            return form, payload

        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            # 1. Initially collapsed <details> inside settings <form>, containing all 6 inputs.
            r0 = client.get("/books/book-stage-ui/illustrations", headers=HTML_HEADERS)
            assert r0.status_code == 200
            form0, data0 = _extract_settings_form(r0.text)
            details0 = form0.xpath('.//details[summary[contains(., "Раздельные модели по стадиям (опционально)")]]')
            assert len(details0) == 1
            assert details0[0].get("open") is None
            for fname in stage_names:
                assert fname in data0 and data0[fname] == ""

            # 2. Save model_extract & model_candidates via HTML form -> auto-opens <details> on reload.
            data0["enabled"] = "true"
            data0["model_reference"] = "gpt-5-mini"
            data0["model_prompts"] = "gpt-5-mini"
            data0["model_extract"] = "m-extract"
            data0["model_candidates"] = "m-candidates"
            r_save1 = client.post(
                "/books/book-stage-ui/illustrations/settings",
                data=data0,
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert r_save1.status_code == 303

            r1 = client.get("/books/book-stage-ui/illustrations", headers=HTML_HEADERS)
            assert r1.status_code == 200
            form1, data1 = _extract_settings_form(r1.text)
            details1 = form1.xpath('.//details[summary[contains(., "Раздельные модели по стадиям (опционально)")]]')
            assert len(details1) == 1
            assert details1[0].get("open") is not None
            assert data1["model_extract"] == "m-extract"
            assert data1["model_candidates"] == "m-candidates"

            # 3. Changing style & max_per_chapter preserves previously saved per-stage models!
            data1["style"] = "ink_watercolor"
            data1["max_per_chapter"] = "2"
            r_save2 = client.post(
                "/books/book-stage-ui/illustrations/settings",
                data=data1,
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert r_save2.status_code == 303
            j2 = client.get("/books/book-stage-ui/illustrations").json()
            assert j2["settings_revision"] == 2
            assert j2["settings"]["style"] == "ink_watercolor"
            assert j2["settings"]["max_per_chapter"] == 2
            assert j2["settings"]["model_extract"] == "m-extract"
            assert j2["settings"]["model_candidates"] == "m-candidates"

            # 4. Clearing model_extract resets it while preserving model_candidates; clearing all closes <details>.
            r2 = client.get("/books/book-stage-ui/illustrations", headers=HTML_HEADERS)
            _form2, data2 = _extract_settings_form(r2.text)
            stale_form_snapshot = dict(data2)
            data2["model_extract"] = ""
            r_save3 = client.post(
                "/books/book-stage-ui/illustrations/settings",
                data=data2,
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert r_save3.status_code == 303
            j3 = client.get("/books/book-stage-ui/illustrations").json()
            assert j3["settings_revision"] == 3
            assert j3["settings"]["model_extract"] is None
            assert j3["settings"]["model_candidates"] == "m-candidates"

            # 5. External update conflict (expected_revision=2 when current is 3) -> 409 without overwriting!
            stale_form_snapshot["model_prompt"] = "stale-overwrite"
            r_conflict = client.post(
                "/books/book-stage-ui/illustrations/settings",
                data=stale_form_snapshot,
                headers=HTML_HEADERS,
            )
            assert r_conflict.status_code == 409
            assert ILLUSTRATION_REASON_LABELS["revision_conflict"] in r_conflict.text
            j_after_conflict = client.get("/books/book-stage-ui/illustrations").json()
            assert j_after_conflict["settings_revision"] == 3
            assert j_after_conflict["settings"]["model_prompt"] is None

            # 6. JSON API accepts per-stage models, clears back to None, and rejects invalid stage model.
            r_json_ok = client.post(
                "/books/book-stage-ui/illustrations/settings",
                json={
                    "expected_revision": 3,
                    "enabled": True,
                    "max_per_chapter": 2,
                    "style": "ink_watercolor",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                    "model_alias": "m-alias-json",
                    "model_selection": "m-selection-json",
                },
            )
            assert r_json_ok.status_code == 200
            body_ok = r_json_ok.json()
            assert body_ok["settings_revision"] == 4
            assert body_ok["settings"]["model_alias"] == "m-alias-json"
            assert body_ok["settings"]["model_selection"] == "m-selection-json"
            assert body_ok["settings"]["model_candidates"] is None

            r_json_clear = client.post(
                "/books/book-stage-ui/illustrations/settings",
                json={
                    "expected_revision": 4,
                    "enabled": True,
                    "max_per_chapter": 2,
                    "style": "ink_watercolor",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
            )
            assert r_json_clear.status_code == 200
            r_closed = client.get("/books/book-stage-ui/illustrations", headers=HTML_HEADERS)
            form_closed, _ = _extract_settings_form(r_closed.text)
            details_closed = form_closed.xpath('.//details[summary[contains(., "Раздельные модели по стадиям (опционально)")]]')
            assert len(details_closed) == 1
            assert details_closed[0].get("open") is None

            r_json_bad = client.post(
                "/books/book-stage-ui/illustrations/settings",
                json={
                    "expected_revision": 5,
                    "enabled": True,
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                    "model_prompt": "bad\x00model",
                },
            )
            assert r_json_bad.status_code == 422
            assert r_json_bad.json() == {"detail": {"reason_code": "invalid_request"}}
    finally:
        asyncio.run(app.aclose())


def test_mr4_html_max_per_chapter_options_1_to_5_persist_and_reject_6(tmp_path: Path) -> None:
    """MR 4: HTML renders (1–5) label and options 1..5, saves 5 via form, rejects 6 with 422."""
    app = _make_v3_app(tmp_path)
    try:
        _seed_v3_book(app, tmp_path, "book-mr4-html", chapter_count=1)
        web = create_app(application=app, run_background_worker=False)
        with TestClient(web, base_url="http://127.0.0.1:8000") as client:
            r0 = client.get("/books/book-mr4-html/illustrations", headers=HTML_HEADERS)
            assert r0.status_code == 200
            assert "Максимум промтов на главу (1–5)" in r0.text
            tree0 = html.fromstring(r0.text)
            opts = tree0.xpath('//select[@id="ill-max-per-chapter"]/option/@value')
            assert opts == ["1", "2", "3", "4", "5"]
            selected0 = tree0.xpath('//select[@id="ill-max-per-chapter"]/option[@selected]/@value')
            assert selected0 == ["3"]

            r_save = client.post(
                "/books/book-mr4-html/illustrations/settings",
                data={
                    "expected_revision": "0",
                    "enabled": "true",
                    "max_per_chapter": "5",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert r_save.status_code == 303

            r1 = client.get("/books/book-mr4-html/illustrations", headers=HTML_HEADERS)
            assert r1.status_code == 200
            tree1 = html.fromstring(r1.text)
            assert tree1.xpath('//select[@id="ill-max-per-chapter"]/option[@selected]/@value') == ["5"]

            r_bad = client.post(
                "/books/book-mr4-html/illustrations/settings",
                data={
                    "expected_revision": "1",
                    "enabled": "true",
                    "max_per_chapter": "6",
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers=HTML_HEADERS,
                follow_redirects=False,
            )
            assert r_bad.status_code == 422
            assert app.illustrations.get("book-mr4-html").settings.max_per_chapter == 5
    finally:
        asyncio.run(app.aclose())

