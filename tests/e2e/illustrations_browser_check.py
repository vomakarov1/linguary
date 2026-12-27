"""Playwright browser checks for illustration prompt copying, accessibility and layout (`P7.T1`).

Run explicitly via:
    uv run --with pytest-playwright python -m playwright install chromium
    uv run --with pytest-playwright pytest tests/e2e/illustrations_browser_check.py -v
"""

from __future__ import annotations

import asyncio
import hashlib
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import uvicorn
from playwright.sync_api import sync_playwright

from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
from linguary.application.ports.persistence import BookRecord
from linguary.composition import build_application
from linguary.domain import (
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    SourceReference,
    SupportStatus,
)
from linguary.domain.illustrations import (
    IllustrationGenerationState,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    IllustrationSettings,
)
from linguary.web.app import create_app


class _LocalStagedFakeLLM:
    supports_staged_analysis = True

    async def generate(self, request: Any) -> Any:
        raise AssertionError(f"Browser check must not invoke LLM: {request}")


@contextmanager
def _run_uvicorn(app: Any) -> Iterator[str]:
    """Run FastAPI app in a background uvicorn thread on an ephemeral local port."""
    web_app = create_app(application=app, run_background_worker=False)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    port = sock.getsockname()[1]

    config = uvicorn.Config(web_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=lambda: asyncio.run(server.serve(sockets=[sock])), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        sock.close()
        asyncio.run(app.aclose())


@contextmanager
def _live_illustrations_server(
    tmp_path: Path,
    *,
    book_id: str,
    moments: list[dict[str, Any]],
    generation_state: IllustrationGenerationState = IllustrationGenerationState.READY,
) -> Iterator[tuple[str, str]]:
    """Seed DB strictly before starting uvicorn on a pre-bound socket and Playwright."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    epub_path = tmp_path / f"{book_id}.epub"
    epub_path.write_bytes(b"PK\x03\x04browser-e2e-epub")
    src_sha = hashlib.sha256(epub_path.read_bytes()).hexdigest()

    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="browser-key", model="gpt-5-mini", staged_analysis=True),
        ),
        llm_client=_LocalStagedFakeLLM(),
        content_plan_profile="content-plan-v3",
    )
    sec_id = f"{book_id}-sec-0"
    blk_id = f"{book_id}:b0"
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Browser Illustration Novel"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id=sec_id,
                document_id=book_id,
                title="Chapter 1: Storm",
                order=0,
                source_resource_path="Text/ch1.xhtml",
                blocks=(
                    DocumentBlock(
                        id=blk_id,
                        section_id=sec_id,
                        type=BlockType.PARAGRAPH,
                        order=0,
                        text="Alice opened the heavy iron gate beneath the storm lantern.",
                        source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                        support_status=SupportStatus.SUPPORTED,
                    ),
                ),
            ),
        ),
    )
    book = BookRecord(
        id=book_id,
        metadata=doc.metadata,
        source_language="en",
        target_language="ru",
        status=BookStatus.COMPLETED,
        source_epub_path=str(epub_path),
        created_at=datetime(2026, 11, 12, tzinfo=UTC),
    )
    with app.unit_of_work.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        app.book_conditions.create(tx, book, app.runtime_settings.revision)

    rev = app.illustrations.save_settings(
        book_id,
        expected_revision=0,
        settings=IllustrationSettings(
            enabled=True,
            max_per_chapter=3,
            model_reference="gpt-5-mini",
            model_prompts="gpt-5-mini",
        ),
    )
    with app.unit_of_work.transaction() as tx:
        gen, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=rev.id,
            request_key=f"req-{book_id}",
            source_sha256=src_sha,
            source_authority={},
            requested_sections=(sec_id,),
        )
        tx.illustrations.update_generation_state(book_id, gen.id, state=generation_state)
        sc = tx.illustrations.upsert_scopes(
            gen.id,
            [
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.CHAPTER,
                    scope_key=sec_id,
                    section_id=sec_id,
                    section_order=0,
                    section_title="Chapter 1: Storm",
                    input_sha256="b" * 64,
                    summary={"moment_count": len(moments)},
                )
            ],
        )[0]
        if moments:
            tx.illustrations.accept_scope(
                sc.id,
                attempt_id=None,
                expected_input_sha256=sc.input_sha256,
                payload={
                    "schema_version": 1,
                    "section_id": sec_id,
                    "generation_id": gen.id,
                    "style": "monochrome_ink",
                    "moments": moments,
                },
                output_sha256="c" * 64,
                summary={"moment_count": len(moments)},
            )

    with _run_uvicorn(app) as base_url:
        yield base_url, sec_id


def _sample_moments(book_id: str) -> list[dict[str, Any]]:
    blk_id = f"{book_id}:b0"
    return [
        {
            "id": "m1",
            "scene_id": "s0",
            "title_ru": "Первый момент",
            "reason_ru": "Завязка главы.",
            "event_ru": "Алиса открывает железные ворота.",
            "prompt_en": 'Moment 1: "iron gate"\nLine 2 </textarea><script>alert(1)</script>\nMonochrome ink.',
            "insert_after_block_id": blk_id,
            "anchors": [{"block_id": blk_id, "start": 0, "end": 12, "quote": "Alice opened"}],
            "character_descriptions": [],
            "location_descriptions": [],
            "assumptions_ru": [],
        },
        {
            "id": "m2",
            "scene_id": "s0",
            "title_ru": "Второй момент",
            "reason_ru": "Кульминация.",
            "event_ru": "Фонарь раскачивается на ветру.",
            "prompt_en": "Moment 2: swaying storm lantern, crisp black ink crosshatching.\nSecond line.",
            "insert_after_block_id": blk_id,
            "anchors": [{"block_id": blk_id, "start": 13, "end": 32, "quote": "the heavy iron gate"}],
            "character_descriptions": [],
            "location_descriptions": [],
            "assumptions_ru": [],
        },
    ]


def test_copy_prompt_exact_text_with_quotes_multiline_and_textarea_breakout_among_multiple_moments(
    tmp_path: Path,
) -> None:
    moments = _sample_moments("book-copy")
    with _live_illustrations_server(tmp_path, book_id="book-copy", moments=moments) as (base_url, sec_id):
        with sync_playwright() as p:
            browser = p.chromium.launch()
            context = browser.new_context()
            context.grant_permissions(["clipboard-read", "clipboard-write"])
            page = context.new_page()
            page.goto(f"{base_url}/books/book-copy/illustrations?section_id={sec_id}")

            btn1 = page.locator('button[data-prompt-id="prompt-m1"]')
            btn1.click()
            page.wait_for_function(
                "() => document.getElementById('copy-status-m1').textContent.includes('скопирован')"
            )
            copied = page.evaluate("() => navigator.clipboard.readText()")
            assert copied == moments[0]["prompt_en"]
            assert page.locator("#copy-status-m2").text_content() == ""

            # Copy second moment and confirm exact isolation
            page.locator('button[data-prompt-id="prompt-m2"]').click()
            page.wait_for_function(
                "() => document.getElementById('copy-status-m2').textContent.includes('скопирован')"
            )
            copied2 = page.evaluate("() => navigator.clipboard.readText()")
            assert copied2 == moments[1]["prompt_en"]
            browser.close()


def test_copy_failure_and_missing_clipboard_selects_readonly_text(tmp_path: Path) -> None:
    moments = _sample_moments("book-fb")
    with _live_illustrations_server(tmp_path, book_id="book-fb", moments=moments) as (base_url, sec_id):
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for init_script in (
                "Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true });",
                "Object.defineProperty(navigator, 'clipboard', { value: { writeText: () => Promise.reject(new Error('denied')) }, configurable: true });",
            ):
                context = browser.new_context()
                page = context.new_page()
                page.add_init_script(init_script)
                page.goto(f"{base_url}/books/book-fb/illustrations?section_id={sec_id}")
                page.locator('button[data-prompt-id="prompt-m1"]').click()
                page.wait_for_function(
                    "() => document.getElementById('copy-status-m1').textContent.includes('выделен')"
                )
                active_id = page.evaluate("() => document.activeElement && document.activeElement.id")
                assert active_id == "prompt-m1"
                selected_len = page.evaluate(
                    "() => { const el = document.getElementById('prompt-m1'); return el.selectionEnd - el.selectionStart; }"
                )
                assert selected_len == len(moments[0]["prompt_en"])
                context.close()
            browser.close()


def test_illustrations_keyboard_and_no_javascript(tmp_path: Path) -> None:
    moments = _sample_moments("book-nojs")
    with _live_illustrations_server(tmp_path, book_id="book-nojs", moments=moments) as (base_url, sec_id):
        with sync_playwright() as p:
            browser = p.chromium.launch()
            # 1) No-JS context: prompt text is verbatim in readonly textarea
            ctx_nojs = browser.new_context(java_script_enabled=False)
            page_nojs = ctx_nojs.new_page()
            page_nojs.goto(f"{base_url}/books/book-nojs/illustrations?section_id={sec_id}")
            assert page_nojs.locator("#prompt-m1").input_value() == moments[0]["prompt_en"]
            assert page_nojs.locator("#prompt-m1").get_attribute("readonly") is not None
            ctx_nojs.close()

            # 2) Keyboard activation (focus + Enter) triggers copy handler
            ctx_kb = browser.new_context()
            ctx_kb.grant_permissions(["clipboard-read", "clipboard-write"])
            page_kb = ctx_kb.new_page()
            page_kb.goto(f"{base_url}/books/book-nojs/illustrations?section_id={sec_id}")
            btn = page_kb.locator('button[data-prompt-id="prompt-m1"]')
            btn.focus()
            page_kb.keyboard.press("Enter")
            page_kb.wait_for_function(
                "() => document.getElementById('copy-status-m1').textContent.includes('скопирован')"
            )
            ctx_kb.close()
            browser.close()


def test_illustrations_no_background_refresh_while_active_and_ready(tmp_path: Path) -> None:
    for state, book_id in (
        (IllustrationGenerationState.RUNNING, "book-poll-run"),
        (IllustrationGenerationState.READY, "book-poll-ready"),
    ):
        moments = _sample_moments(book_id) if state is IllustrationGenerationState.READY else []
        with _live_illustrations_server(
            tmp_path / book_id, book_id=book_id, moments=moments, generation_state=state
        ) as (base_url, sec_id):
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page()
                page.goto(f"{base_url}/books/{book_id}/illustrations?section_id={sec_id}")
                page.wait_for_load_state("networkidle")
                extra_requests: list[str] = []
                page.on("request", lambda req, bag=extra_requests: bag.append(req.url))
                page.wait_for_timeout(3200)
                assert extra_requests == [], f"Unexpected background requests: {extra_requests}"
                browser.close()


def test_illustrations_long_prompt_small_viewport_no_overflow(tmp_path: Path) -> None:
    long_token = "MonochromeInkIllustrationCrosshatching" * 15
    moments = _sample_moments("book-vp")
    moments[0]["prompt_en"] = f"{long_token} {'wide scene details ' * 40}"
    moments[0]["character_descriptions"] = [
        {
            "entity_id": "ent-alice",
            "name_ru": "Алиса",
            "description_ru": "Длинное описание персонажа " + ("без переносов " * 10),
            "description_en": long_token,
            "fact_ids": ["f1"],
            "assumptions_ru": ["Допущение по эпохе " + long_token[:60]],
        }
    ]
    moments[0]["location_descriptions"] = [
        {
            "entity_id": "loc-gate",
            "name_ru": "Железные ворота",
            "description_ru": "Старые кованые ворота в ливень.",
            "description_en": "Wrought-iron gate under heavy rain " + long_token[:80],
            "fact_ids": [],
            "assumptions_ru": [],
        }
    ]
    with _live_illustrations_server(tmp_path, book_id="book-vp", moments=moments) as (base_url, sec_id):
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for width in (360, 820):
                context = browser.new_context(viewport={"width": width, "height": 800})
                page = context.new_page()
                page.goto(f"{base_url}/books/book-vp/illustrations?section_id={sec_id}")
                overflow = page.evaluate(
                    "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
                )
                assert overflow <= 0, f"Horizontal overflow detected at {width}px: {overflow}px"
                context.close()
            browser.close()


def test_v2_character_cards_xss_escaping_and_forms_distinction_in_browser(tmp_path: Path) -> None:
    from tests.integration.illustration_card_fixtures import seed_v2_mcgonagall_fixture

    book_id = "book-v2-e2e-ui"
    tmp_path.mkdir(parents=True, exist_ok=True)
    epub_path = tmp_path / f"{book_id}.epub"
    epub_path.write_bytes(b"PK\x03\x04browser-v2-epub")
    src_sha = hashlib.sha256(epub_path.read_bytes()).hexdigest()

    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="browser-key", model="gpt-5-mini", staged_analysis=True),
        ),
        llm_client=_LocalStagedFakeLLM(),
        content_plan_profile="content-plan-v3",
    )
    sec_id = f"{book_id}-sec-0"
    blk_id = f"{book_id}:b0"
    quote = 'Alice <script>window.__xss=1</script> "gate"'
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Browser V2 Cards"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id=sec_id,
                document_id=book_id,
                title="Chapter 1: Forms",
                order=0,
                source_resource_path="Text/ch1.xhtml",
                blocks=(
                    DocumentBlock(
                        id=blk_id,
                        section_id=sec_id,
                        type=BlockType.PARAGRAPH,
                        order=0,
                        text=f"{quote} beneath the lantern.",
                        source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                        support_status=SupportStatus.SUPPORTED,
                    ),
                ),
            ),
        ),
    )
    book = BookRecord(
        id=book_id,
        metadata=doc.metadata,
        source_language="en",
        target_language="ru",
        status=BookStatus.COMPLETED,
        source_epub_path=str(epub_path),
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )
    with app.unit_of_work.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        app.book_conditions.create(tx, book, app.runtime_settings.revision)

    rev = app.illustrations.save_settings(
        book_id,
        expected_revision=0,
        settings=IllustrationSettings(
            enabled=True, max_per_chapter=2, model_reference="gpt-5-mini", model_prompts="gpt-5-mini"
        ),
    )
    with app.unit_of_work.transaction() as tx:
        gen, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=rev.id,
            request_key="req-v2-ui",
            source_sha256=src_sha,
            source_authority={},
            requested_sections=(sec_id,),
        )
        bundle = seed_v2_mcgonagall_fixture(
            tx,
            generation_id=gen.id,
            section_id=sec_id,
            section_title="Chapter 1: Forms",
            block_id=blk_id,
            quote=quote,
            canonical_name='McGonagall <img src=x onerror="window.__xss=2">',
            glossary_translation_ru=None,
            moment_form="human",
            moment_title_ru="Сцена у фонаря",
        )
        tx.illustrations.update_generation_state(book_id, gen.id, state=IllustrationGenerationState.READY)

    with _run_uvicorn(app) as base_url:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for width in (360, 820):
                ctx = browser.new_context(viewport={"width": width, "height": 900})
                page = ctx.new_page()
                page.goto(f"{base_url}/books/{book_id}/illustrations?section_id={sec_id}&registry_kind=design")
                content = page.content()
                assert page.evaluate("() => window.__xss") is None
                assert "<script>window.__xss=1</script>" not in content
                assert "&lt;script&gt;window.__xss=1&lt;/script&gt;" in content
                assert '<img src=x onerror="window.__xss=2">' not in content
                human_badges = page.locator(f'[data-form-key="{bundle.human_form_key}"]')
                cat_badges = page.locator(f'[data-form-key="{bundle.cat_form_key}"]')
                assert human_badges.count() == 2  # registry + chapter moment
                assert cat_badges.count() == 1
                assert bundle.human_form_label in human_badges.first.inner_text()
                assert bundle.cat_form_label in cat_badges.first.inner_text()
                assert "Факт из текста" in page.locator('[data-part-origin="source_fact"]').first.inner_text()
                assert (
                    "Художественное допущение"
                    in page.locator('[data-part-origin="design_assumption"]').first.inner_text()
                )
                provenance_links = page.locator('[data-visual-parts] a', has_text="К тексту")
                assert provenance_links.count() == 3  # 2 registry cards + 1 moment
                for idx in range(provenance_links.count()):
                    href = provenance_links.nth(idx).get_attribute("href")
                    assert href is not None and href.startswith(f"/books/{book_id}/result#")
                overflow = page.evaluate(
                    "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
                )
                assert overflow <= 0, f"Horizontal overflow at {width}px: {overflow}px"
                ctx.close()
            browser.close()


def test_legacy_history_read_settings_policy_and_force_new_generation_in_browser(
    tmp_path: Path,
) -> None:
    from linguary.application.analysis_pass_cache import encode_pass
    from linguary.application.context_builder import ContextBuilder
    from linguary.application.illustration_source import _pass_model_dependencies
    from linguary.application.llm_dto import NarrativeAnalysisResponse, QuotedSceneResponse
    from linguary.application.token_budget import narrative_max_fragment_blocks_for
    from linguary.domain import AnalysisPassKind, AnalysisPassResult
    from linguary.domain.content_plan import canonical_sha
    from linguary.domain.illustrations import (
        ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
        LEGACY_ILLUSTRATION_POLICY_VERSION,
        IllustrationPolicy,
        IllustrationReasonCode,
    )
    from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

    book_id = "book-leg-ui"
    tmp_path.mkdir(parents=True, exist_ok=True)
    epub_path = tmp_path / f"{book_id}.epub"
    epub_path.write_bytes(b"PK\x03\x04browser-legacy-epub")
    src_sha = hashlib.sha256(epub_path.read_bytes()).hexdigest()

    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="browser-key", model="gpt-5-mini", staged_analysis=True),
        ),
        llm_client=_LocalStagedFakeLLM(),
        content_plan_profile="content-plan-v3",
    )
    sec_id = f"{book_id}-sec-0"
    blk_id = f"{book_id}:b0"
    sec = DocumentSection(
        id=sec_id,
        document_id=book_id,
        title="Chapter 1: Legacy",
        order=0,
        source_resource_path="Text/ch1.xhtml",
        blocks=(
            DocumentBlock(
                id=blk_id,
                section_id=sec_id,
                type=BlockType.PARAGRAPH,
                order=0,
                text="Alice stood before the lantern.",
                source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                support_status=SupportStatus.SUPPORTED,
            ),
        ),
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Browser Legacy Upgrade"),
        source_language="en",
        target_language="ru",
        sections=(sec,),
    )
    book = BookRecord(
        id=book_id,
        metadata=doc.metadata,
        source_language="en",
        target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW,
        source_epub_path=str(epub_path),
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )
    with app.unit_of_work.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        cond = app.book_conditions.create(tx, book, app.runtime_settings.revision)
        narrative = NarrativeAnalysisResponse(
            translation_instructions="Сохраняй тон.",
            chapter_summary="Alice stood before the lantern.",
            scenes=(
                QuotedSceneResponse(
                    start_block_id=blk_id,
                    end_block_id=blk_id,
                    summary="Алиса у фонаря.",
                    location="Двор",
                    participants=("Alice",),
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
            "prompts_version": int(cond.payload["versions"]["prompts"]),
        }
        ctx_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            name_translation_policy=NameTranslationPolicy(
                version=1, strategy=NameTranslationStrategy(app.settings.reading.name_translation_strategy)
            ),
            reader_level=app.settings.reading.normalized_level,
        )
        input_sha = ctx_builder.narrative_input_sha256(
            doc,
            sec,
            (),
            (),
            (),
            model_dependencies=_pass_model_dependencies(cond.payload),
            max_fragment_blocks=narrative_max_fragment_blocks_for(cond.payload["llm_parameters"]),
        )
        tx.analyses.save_pass(
            AnalysisPassResult(
                id=f"pass-{sec_id}",
                book_id=book_id,
                section_id=sec_id,
                pass_kind=AnalysisPassKind.NARRATIVE,
                scope_key="",
                input_sha256=input_sha,
                output_sha256=canonical_sha(encoded),
                conditions_id=cond.id,
                attempt_id=None,
                payload=encoded,
            )
        )
        rev_v1 = tx.illustrations.save_settings(
            book_id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
                policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
            ),
        )
        old_gen, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=rev_v1.id,
            request_key="req-leg-ui",
            source_sha256=src_sha,
            source_authority={},
            requested_sections=(sec_id,),
        )
        (old_ch,) = tx.illustrations.upsert_scopes(
            old_gen.id,
            [
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.CHAPTER,
                    scope_key=sec_id,
                    section_id=sec_id,
                    section_order=0,
                    section_title="Chapter 1: Legacy",
                    input_sha256="a" * 64,
                )
            ],
        )
        tx.illustrations.accept_scope(
            old_ch.id,
            attempt_id=None,
            expected_input_sha256=old_ch.input_sha256,
            payload={
                "schema_version": 1,
                "section_id": sec_id,
                "generation_id": old_gen.id,
                "style": "monochrome_ink",
                "zero_reason_ru": None,
                "moments": [
                    {
                        "id": "m-leg",
                        "scene_id": "s0",
                        "title_ru": "Старый кадр",
                        "reason_ru": "История",
                        "event_ru": "Алиса у фонаря",
                        "prompt_en": "Legacy monochrome prompt.",
                        "insert_after_block_id": blk_id,
                        "anchors": [{"block_id": blk_id, "start": 0, "end": 11, "quote": "Alice stood"}],
                        "character_descriptions": [],
                        "location_descriptions": [],
                        "assumptions_ru": [],
                    }
                ],
            },
            output_sha256="b" * 64,
            summary={"moment_count": 1},
        )
        tx.illustrations.update_generation_state(
            book_id,
            old_gen.id,
            state=IllustrationGenerationState.FAILED,
            reason_code=IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value,
        )
        # Seed a second legacy book to verify editing & saving settings preserves illustration-v1.
        save_book_id = "book-leg-save-ui"
        save_sec_id = f"{save_book_id}-sec-0"
        save_blk_id = f"{save_book_id}:b0"
        save_doc = CanonicalDocument(
            id=save_book_id,
            metadata=BookMetadata(title="Browser Legacy Settings Save"),
            source_language="en",
            target_language="ru",
            sections=(
                DocumentSection(
                    id=save_sec_id,
                    document_id=save_book_id,
                    title="Chapter 1: Save",
                    order=0,
                    source_resource_path="Text/ch1.xhtml",
                    blocks=(
                        DocumentBlock(
                            id=save_blk_id,
                            section_id=save_sec_id,
                            type=BlockType.PARAGRAPH,
                            order=0,
                            text="Alice stood before the lantern.",
                            source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                            support_status=SupportStatus.SUPPORTED,
                        ),
                    ),
                ),
            ),
        )
        save_book = BookRecord(
            id=save_book_id,
            metadata=save_doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.GLOSSARY_REVIEW,
            source_epub_path=str(epub_path),
            created_at=datetime(2026, 12, 27, tzinfo=UTC),
        )
        tx.books.add(save_book)
        tx.documents.save(save_doc)
        app.book_conditions.create(tx, save_book, app.runtime_settings.revision)
        tx.illustrations.save_settings(
            save_book_id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
                policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
            ),
        )

    with _run_uvicorn(app) as base_url:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context()
            page = ctx.new_page()
            stale_tab = ctx.new_page()

            # 1. Stopped legacy page shows Russian reason and "Создать новое поколение".
            page.goto(f"{base_url}/books/{book_id}/illustrations")
            assert "Версия подготовки иллюстраций устарела. Создайте новое поколение" in page.inner_text("body")
            assert page.locator('button:has-text("Создать новое поколение")').count() == 1

            # 2. Open second tab holding stale expected_generation_id, then upgrade via first tab.
            stale_tab.goto(f"{base_url}/books/{book_id}/illustrations")
            page.locator('button:has-text("Создать новое поколение")').click()
            page.wait_for_load_state("networkidle")
            with app.unit_of_work.read_transaction() as tx:
                head = tx.illustrations.get_head(book_id)
                assert head.revision_number == 2
                assert head.effective_settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
                assert head.active_generation_id not in (None, old_gen.id)

            # 3. Submitting stale expected_generation_id with current revision triggers GENERATION_CONFLICT.
            stale_tab.evaluate(
                """() => {
                    const form = document.querySelector('form input[name="force_new_generation"]').closest('form');
                    form.querySelector('input[name="expected_revision"]').value = '2';
                }"""
            )
            stale_tab.locator('button:has-text("Создать новое поколение")').click()
            stale_tab.wait_for_load_state("networkidle")
            assert "Состояние поколения изменилось" in stale_tab.inner_text("body")

            # 4. Historical v1 generation still opens cleanly by generation_id without LLM calls.
            page.goto(f"{base_url}/books/{book_id}/illustrations?generation_id={old_gen.id}&section_id={sec_id}")
            hist_text = page.inner_text("body")
            assert "Историческое поколение (только чтение)" in hist_text
            assert "Старый кадр" in hist_text
            assert page.locator("[data-visual-parts]").count() == 0

            # 5. Modifying & saving ordinary settings creates rev 2 while keeping illustration-v1!
            page.goto(f"{base_url}/books/{save_book_id}/illustrations")
            page.select_option("#ill-max-per-chapter", "3")
            page.locator('button:has-text("Сохранить параметры")').click()
            page.wait_for_load_state("networkidle")
            with app.unit_of_work.read_transaction() as tx:
                head_after_save = tx.illustrations.get_head(save_book_id)
                assert head_after_save.revision_number == 2
                assert head_after_save.effective_settings.max_per_chapter == 3
                assert (
                    head_after_save.effective_settings.policy.policy_version
                    == LEGACY_ILLUSTRATION_POLICY_VERSION
                )

            ctx.close()
            browser.close()
