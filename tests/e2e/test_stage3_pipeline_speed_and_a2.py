"""End-to-end tests for Stage 3 pipeline speed, A2 pedagogy, inline italics, correction modes, and legacy DB compatibility."""

from __future__ import annotations

import json
import zipfile
from hashlib import sha256
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from ebooklib import epub

from linguary.adapters.config.settings import (
    AppSettings,
    CheckSettings,
    LLMSettings,
    ReadingSettings,
    StorageSettings,
)
from linguary.adapters.epub.writer import verify_exported_epub
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.adapters.validation import Py3LangidDetector
from linguary.application.correction import correction_inputs
from linguary.application.correction_dto import parse_correction_snapshot
from linguary.application.illustration_source import IllustrationSource
from linguary.application.ports.llm import LLMResponseKind
from linguary.application.translation_units import DEFAULT_MAX_UNIT_BLOCKS
from linguary.application.use_cases.approve_glossary import StartProcessingCommand
from linguary.application.use_cases.export_book import ExportBookCommand
from linguary.application.use_cases.register_book import RegisterBookCommand
from linguary.composition import build_application, drain_tasks
from linguary.composition.book_runtime import check_settings_from_mapping
from linguary.domain import (
    BookStatus,
    TaskStatus,
)


def _make_italic_footnote_epub(path: Path) -> Path:
    """Create a minimal EPUB 3 with inline italics and a footnote call inside an italic span."""
    book = epub.EpubBook()
    book.set_identifier("stage3-e2e-book")
    book.set_title("Stage Three Story")
    book.set_language("en")
    book.add_author("Test Author")

    ch1 = epub.EpubHtml(
        title="Chapter 1",
        file_name="ch1.xhtml",
        lang="en",
    )
    ch1.set_content(
        b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en">
<head><title>Chapter 1</title></head>
<body>
<h1>Chapter 1</h1>
<p>Harry whispered <em>Never<a epub:type="noteref" href="#fn1">1</a> touch that</em> in the hall.</p>
<p>The heavy iron cauldron stood near the wooden door.</p>
<aside epub:type="footnote" id="fn1"><p>A magical warning from the old book.</p></aside>
</body>
</html>"""
    )

    ch2 = epub.EpubHtml(
        title="Chapter 2",
        file_name="ch2.xhtml",
        lang="en",
    )
    ch2.set_content(
        b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">
<head><title>Chapter 2</title></head>
<body>
<h1>Chapter 2</h1>
<p>The cauldron sat near the table while Harry walked inside.</p>
</body>
</html>"""
    )

    book.add_item(ch1)
    book.add_item(ch2)
    book.toc = (ch1, ch2)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", ch1, ch2]
    epub.write_epub(str(path), book)
    return path


class _Stage3PipelineFakeLLM:
    """Deterministic fake LLM supporting staged analysis, translation with inline italics + footnote, and correction."""

    supports_staged_analysis = True

    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.correction_calls = 0

    async def generate(self, request):
        self.requests.append(request)
        aliases = [f"b{i}" for i in range(1, len(request.ordered_block_ids) + 1)] or [
            alias for alias, _ in request.block_aliases
        ]

        if request.kind is LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE:
            is_ch1 = "Never" in request.input_text
            summary = (
                "Harry whispered a warning about a cauldron in the hall."
                if is_ch1
                else "Harry walked inside near the cauldron."
            )
            payload = {
                "translation_instructions": "Сохранять естественный стиль.",
                "chapter_summary": summary,
                "glossary_candidates": [],
                "context_facts": [],
                "scenes": [
                    {
                        "start_block_id": aliases[0],
                        "end_block_id": aliases[-1],
                        "summary": "Сцена в зале.",
                        "location": "Hall",
                        "participants": ["Harry"],
                        "visual_facts": [],
                        "visual_assumptions": [],
                    }
                ],
            }
            return await FakeLLMClient([FakeReply.of_payload(payload)]).generate(request)

        if request.kind is LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL:
            is_ch1 = "Never" in request.input_text
            difficulties = []
            plan = [
                {"source_block_id": alias, "treatment": "TRANSLATE"}
                for alias in aliases
            ]
            if is_ch1:
                # Find the exact block aliases for "Never" and "cauldron" in request.input_text.
                never_alias = None
                cauldron_alias = None
                for alias in aliases:
                    tag = f"[{alias}]"
                    pos = request.input_text.find(tag)
                    if pos != -1:
                        chunk_lines = request.input_text[pos:].splitlines()[:2]
                        block_line = " ".join(chunk_lines)
                        if "Never" in block_line:
                            never_alias = alias
                        if "cauldron" in block_line:
                            cauldron_alias = alias
                if cauldron_alias is not None:
                    for item in plan:
                        if item["source_block_id"] == cauldron_alias:
                            item["treatment"] = "GLOSSARY_ONLY"
                    difficulties.append(
                        {
                            "id": "d-cauldron",
                            "anchors": [{"block_id": cauldron_alias, "quote": "cauldron"}],
                            "owner_block_id": cauldron_alias,
                            "kind": "vocabulary",
                            "priority": "useful",
                            "help_kind": "lexical_hint",
                            "required_points": [{"id": "p1", "description": "котёл"}],
                        }
                    )
                if never_alias is not None:
                    difficulties.append(
                        {
                            "id": "d-wordplay",
                            "anchors": [{"block_id": never_alias, "quote": "Never"}],
                            "owner_block_id": never_alias,
                            "kind": "wordplay",
                            "priority": "critical",
                            "help_kind": "explanation",
                            "required_points": [
                                {"id": "p2", "description": "Игра слов. Логическое ударение."}
                            ],
                        }
                    )
            payload = {
                "treatment_plan": plan,
                "before_you_read": [],
                "difficulties": difficulties,
                "before_you_read_evidence": [],
                "reader_chapter_summary": (
                    "Harry saw a cauldron and waited in the hall."
                    if is_ch1
                    else "Harry walked inside and saw the cauldron."
                ),
            }
            return await FakeLLMClient([FakeReply.of_payload(payload)]).generate(request)

        if request.kind is LLMResponseKind.TRANSLATION_RESULT:
            owned_diffs: dict[str, list[dict[str, Any]]] = {}
            plan_marker = "Обязательные аспекты и точные связанные привязки:\n"
            if plan_marker in request.input_text:
                plan_json = request.input_text.split(plan_marker, 1)[1].strip()
                for diff in json.loads(plan_json).get("difficulties", []):
                    owned_diffs.setdefault(diff["owner_block_id"], []).append(diff)
            blocks_out = []
            notes_out = []
            evidence_out = []
            for alias, _block_id in request.block_aliases:
                ctx_only_marker = f"[{alias}] режим READ_AS_IS (только для контекста"
                if ctx_only_marker in request.input_text:
                    continue
                rd_marker = f"[{alias}] режим READ_AS_IS\n"
                tr_marker = f"[{alias}] режим TRANSLATE\n"
                gl_marker = f"[{alias}] режим GLOSSARY_ONLY\n"
                if rd_marker in request.input_text:
                    blocks_out.append(
                        {
                            "source_block_id": alias,
                            "treatment": "READ_AS_IS",
                            "translated_text": None,
                            "glossary_hints": [],
                        }
                    )
                    continue
                if tr_marker in request.input_text:
                    snippet = request.input_text.split(tr_marker, 1)[1].splitlines()[0]
                    is_glossary_only = False
                elif gl_marker in request.input_text:
                    snippet = request.input_text.split(gl_marker, 1)[1].splitlines()[0]
                    is_glossary_only = True
                else:
                    snippet = ""
                    is_glossary_only = False
                if is_glossary_only:
                    blocks_out.append(
                        {
                            "source_block_id": alias,
                            "treatment": "GLOSSARY_ONLY",
                            "translated_text": None,
                            "glossary_hints": [
                                {
                                    "original": "cauldron",
                                    "translation": "котёл",
                                    "note": "большой чугунный котёл",
                                }
                            ],
                        }
                    )
                    for diff in owned_diffs.get(alias, ()):
                        for point in diff.get("required_points", ()):
                            evidence_out.append(
                                {
                                    "difficulty_id": diff["id"],
                                    "point_id": point["id"],
                                    "artifact_kind": "glossary_hint.translation",
                                    "source_block_id": alias,
                                    "artifact_index": 0,
                                    "body_excerpt": "котёл",
                                }
                            )
                elif "[^1]" in snippet:
                    blocks_out.append(
                        {
                            "source_block_id": alias,
                            "treatment": "TRANSLATE",
                            "translated_text": (
                                "Гарри прошептал <i>Никогда[^1] не трогай это</i> в зале."
                            ),
                            "glossary_hints": [],
                        }
                    )
                    notes_out.append(
                        {
                            "source_block_id": alias,
                            "original_excerpt": "Never",
                            "translated_excerpt": "Никогда",
                            "note": "Игра слов. Логическое ударение в предупреждении.",
                        }
                    )
                    for diff in owned_diffs.get(alias, ()):
                        for point in diff.get("required_points", ()):
                            evidence_out.append(
                                {
                                    "difficulty_id": diff["id"],
                                    "point_id": point["id"],
                                    "artifact_kind": "language_note.note",
                                    "source_block_id": alias,
                                    "artifact_index": 0,
                                    "body_excerpt": "Игра слов. Логическое ударение в предупреждении.",
                                }
                            )
                elif "Chapter 1" in snippet:
                    blocks_out.append(
                        {
                            "source_block_id": alias,
                            "treatment": "TRANSLATE",
                            "translated_text": "Глава 1",
                            "glossary_hints": [],
                        }
                    )
                elif "Chapter 2" in snippet:
                    blocks_out.append(
                        {
                            "source_block_id": alias,
                            "treatment": "TRANSLATE",
                            "translated_text": "Глава 2",
                            "glossary_hints": [],
                        }
                    )
                elif "magical warning" in snippet:
                    blocks_out.append(
                        {
                            "source_block_id": alias,
                            "treatment": "TRANSLATE",
                            "translated_text": "Волшебное предупреждение из старой книги.",
                            "glossary_hints": [],
                        }
                    )
                else:
                    blocks_out.append(
                        {
                            "source_block_id": alias,
                            "treatment": "TRANSLATE",
                            "translated_text": "Котёл стоял у стола, пока Гарри входил внутрь.",
                            "glossary_hints": [],
                        }
                    )
            payload = {
                "blocks": blocks_out,
                "language_notes": notes_out,
                "content_evidence": evidence_out,
            }
            return await FakeLLMClient([FakeReply.of_payload(payload)]).generate(request)

        if request.kind is LLMResponseKind.CHAPTER_CORRECTION:
            self.correction_calls += 1
            body = json.loads(request.input_text)
            payload = {
                "blocks": [
                    {"block_id": item["block_id"], "status": "unchanged"}
                    for item in body["blocks"]
                ]
            }
            return await FakeLLMClient([FakeReply.of_payload(payload)]).generate(request)

        raise AssertionError(f"Unexpected request kind: {request.kind}")


async def _run_full_pipeline(
    tmp_path: Path,
    *,
    correction_mode: str,
    book_id: str,
) -> tuple[Path, _Stage3PipelineFakeLLM, Any]:
    epub_in = _make_italic_footnote_epub(tmp_path / f"{book_id}_in.epub")
    fake_llm = _Stage3PipelineFakeLLM()
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / f"data_{book_id}")),
            llm=LLMSettings(
                provider="fake",
                model="fake-m",
                api_key="k",
                staged_analysis=True,
                max_unit_blocks=36,
            ),
            reading=ReadingSettings(reader_level="a2"),
            checks=CheckSettings(
                extract_scene_visual_facts=False,
                correction_mode=correction_mode,  # type: ignore[arg-type]
                auto_approve_glossary=True,
            ),
        ),
        llm_client=fake_llm,
    )
    try:
        app.register_book(
            RegisterBookCommand(
                book_id=book_id,
                source_epub_path=str(epub_in),
                title="Stage Three Story",
                source_language="en",
                target_language="ru",
            )
        )
        await app.start_import(book_id)
        imported = await drain_tasks(app)
        assert all(t.status is TaskStatus.SUCCEEDED for t in imported)

        await app.analysis.start(book_id)
        analyzed = await drain_tasks(app)
        assert all(t.status is TaskStatus.SUCCEEDED for t in analyzed), [
            t.last_error for t in analyzed
        ]

        # Late illustration source check on new book analyzed with extract_scene_visual_facts=False.
        source = IllustrationSource(
            language_detector=Py3LangidDetector(),
            source_digest_fn=lambda p: sha256(Path(p).read_bytes()).hexdigest(),
        )
        with app.unit_of_work.read_transaction() as tx:
            snap = source.snapshot(tx, book_id)
            assert snap.compatible is True
            assert snap.ready is True, snap.reason_code

        # Start processing and drain translation (+ correction when flagged_only).
        app.start_processing()(StartProcessingCommand(book_id=book_id))
        await app.processing.start(book_id)
        processed = await drain_tasks(app)
        assert all(t.status is TaskStatus.SUCCEEDED for t in processed), [
            t.last_error for t in processed
        ]

        with app.unit_of_work.read_transaction() as tx:
            book_rec = tx.books.get(book_id)
            assert book_rec is not None
            assert book_rec.status is BookStatus.READY_TO_EXPORT

        epub_out = tmp_path / f"{book_id}_out.epub"
        app.export_book(ExportBookCommand(book_id=book_id, target_path=str(epub_out)))
        assert epub_out.is_file()

        with app.unit_of_work.read_transaction() as tx:
            final_rec = tx.books.get(book_id)
            assert final_rec is not None
            assert final_rec.status in {BookStatus.READY_TO_EXPORT, BookStatus.COMPLETED}
        return epub_out, fake_llm, app
    finally:
        await app.aclose()


async def test_e2e_stage3_pipeline_flagged_only_and_off_with_italics_and_footnote(
    tmp_path: Path,
) -> None:
    """E2E: import -> analyze (visual_facts=False) -> process (max_unit_blocks=36, flagged_only & off) -> export EPUB with <i>…</i> and [^1] inside <i>."""
    epub_flagged, llm_flagged, _ = await _run_full_pipeline(
        tmp_path, correction_mode="flagged_only", book_id="book-flagged"
    )
    # flagged_only ran correction for the flagged wordplay block in Chapter 1, NOT for unflagged Chapter 2.
    assert llm_flagged.correction_calls == 1

    # Verify Chapter 2 translation request received prior glossed lemma `cauldron` from Chapter 1.
    tr_requests = [
        r for r in llm_flagged.requests if r.kind is LLMResponseKind.TRANSLATION_RESULT
    ]
    assert any(
        "Лексика, уже объяснённая в прошлых главах" in r.input_text
        and "cauldron" in r.input_text
        for r in tr_requests
    )

    # Verify exported EPUB renders <i>Никогда</i><a class="lg-ref">…</a><i> не трогай это</i> cleanly inside <p class="lg-tr">.
    with zipfile.ZipFile(epub_flagged) as zf:
        xhtml_files = [n for n in zf.namelist() if n.endswith(".xhtml") and "ch1" in n]
        assert xhtml_files
        ch1_xml = zf.read(xhtml_files[0]).decode("utf-8")
    root = ET.fromstring(ch1_xml)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    tr_paragraphs = root.findall(".//x:p[@class='lg-tr']", ns)
    italic_tr = next(
        (p for p in tr_paragraphs if "Никогда" in "".join(p.itertext())), None
    )
    assert italic_tr is not None
    italic_nodes = italic_tr.findall("x:i", ns)
    assert len(italic_nodes) == 2
    assert italic_nodes[0].text == "Никогда"
    assert italic_nodes[1].text == " не трогай это"
    # Footnote link sits directly under <p class="lg-tr"> between the two <i> nodes (never nested inside <i>).
    direct_refs = [el for el in italic_tr if el.tag.endswith("}a")]
    assert len(direct_refs) >= 1
    assert any((el.attrib.get("href") or "").endswith("#fn1") for el in direct_refs)
    assert all(el.find("x:a", ns) is None for el in italic_nodes)
    assert verify_exported_epub(epub_flagged) == ()

    # Now run with correction_mode="off": 0 correction LLM calls, still reaches READY_TO_EXPORT and exports valid EPUB.
    epub_off, llm_off, _ = await _run_full_pipeline(
        tmp_path, correction_mode="off", book_id="book-off"
    )
    assert llm_off.correction_calls == 0
    assert epub_off.is_file()
    assert verify_exported_epub(epub_off) == ()


async def test_e2e_stage3_legacy_sqlite_backward_compatibility(tmp_path: Path) -> None:
    """Legacy BookConditions (no extract_scene_visual_facts), legacy run binding (no correction_mode), and legacy CorrectionSnapshot v1/v2 remain 100% compatible."""
    # 1. check_settings_from_mapping legacy fallback -> extract_scene_visual_facts=True.
    legacy_checks = check_settings_from_mapping({"glossary_confidence_threshold": 0.75})
    assert legacy_checks.extract_scene_visual_facts is True
    new_checks = check_settings_from_mapping(
        {"glossary_confidence_threshold": 0.75, "extract_scene_visual_facts": False}
    )
    assert new_checks.extract_scene_visual_facts is False

    # 2. Legacy CorrectionSnapshot v1 & CorrectionSnapshotV2 parse cleanly.
    from linguary.application.correction_dto import (
        CORRECTION_POLICY_VERSION,
        CORRECTION_POLICY_VERSION_V2,
        CORRECTION_VERSIONS,
        CORRECTION_VERSIONS_V2,
        CorrectionSnapshot,
        CorrectionSnapshotV2,
    )

    route = {
        "provider": "fake",
        "base_url": "https://example.invalid/v1",
        "proxy": {"mode": "none"},
        "route_id": "r1",
    }
    params = {
        "temperature": 0.2,
        "max_output_tokens": 4096,
        "timeout_seconds": 60.0,
        "max_attempts": 3,
        "max_unit_source_chars": 8000,
        "input_price_per_mtok": None,
        "output_price_per_mtok": None,
    }
    v1_payload = CorrectionSnapshot(
        model="fake-m",
        route=route,
        parameters=params,
        prompt="Legacy prompt",
        versions=CORRECTION_VERSIONS,
    ).to_payload()
    v2_payload = CorrectionSnapshotV2(
        model="fake-m",
        route=route,
        parameters=params,
        prompt="Legacy v2 prompt",
        review_prompt="Review prompt",
        versions=CORRECTION_VERSIONS_V2,
    ).to_payload()
    assert parse_correction_snapshot(v1_payload).policy_version == CORRECTION_POLICY_VERSION
    assert parse_correction_snapshot(v2_payload).policy_version == CORRECTION_POLICY_VERSION_V2

    # 3. Legacy run binding without 'correction_mode' reads as 'full' in correction_inputs().
    epub_in = _make_italic_footnote_epub(tmp_path / "legacy_in.epub")
    fake_llm = _Stage3PipelineFakeLLM()
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data_legacy")),
            llm=LLMSettings(
                provider="fake",
                model="fake-m",
                api_key="k",
                staged_analysis=True,
            ),
            reading=ReadingSettings(reader_level="a2"),
            checks=CheckSettings(
                extract_scene_visual_facts=True,
                correction_mode="full",
                auto_approve_glossary=True,
            ),
        ),
        llm_client=fake_llm,
    )
    try:
        app.register_book(
            RegisterBookCommand(
                book_id="book-legacy",
                source_epub_path=str(epub_in),
                title="Legacy Story",
                source_language="en",
                target_language="ru",
            )
        )
        await app.start_import("book-legacy")
        await drain_tasks(app)
        await app.analysis.start("book-legacy")
        await drain_tasks(app)

        # Strip 'extract_scene_visual_facts' from BookConditions to simulate a pre-Stage-3 SQLite DB.
        from linguary.domain.book_conditions import thaw

        with app.unit_of_work.transaction() as tx:
            cond = tx.work.latest_conditions("book-legacy")
            assert cond is not None
            legacy_cond_payload = thaw(cond.payload)
            legacy_cond_payload["checks"].pop("extract_scene_visual_facts", None)
            legacy_cond_payload["llm_parameters"].pop("max_unit_blocks", None)
            # Update the existing conditions row in place via SQLAlchemy session to simulate an untouched old DB.
            from linguary.adapters.db.models import BookConditionsRow

            row = tx.work._session.get(BookConditionsRow, cond.id)
            assert row is not None
            row.payload_json = legacy_cond_payload

        with app.unit_of_work.read_transaction() as tx:
            legacy_cond = tx.work.latest_conditions("book-legacy")
            assert legacy_cond is not None
        resolved_legacy_settings = app.book_runtime.settings_for(legacy_cond)
        assert DEFAULT_MAX_UNIT_BLOCKS == 16
        assert resolved_legacy_settings.llm.max_unit_blocks == DEFAULT_MAX_UNIT_BLOCKS

        # IllustrationSource.snapshot() MUST stay ready=True on this pre-Stage-3 DB!
        source = IllustrationSource(
            language_detector=Py3LangidDetector(),
            source_digest_fn=lambda p: sha256(Path(p).read_bytes()).hexdigest(),
        )
        with app.unit_of_work.read_transaction() as tx:
            snap = source.snapshot(tx, "book-legacy")
            assert snap.compatible is True
            assert snap.ready is True, snap.reason_code

        # Start processing and strip 'correction_mode' from the run binding to simulate a pre-Stage-3 run.
        run = app.start_processing()(StartProcessingCommand(book_id="book-legacy"))
        with app.unit_of_work.transaction() as tx:
            from linguary.adapters.db.models import WorkBindingRow

            binding_row = tx.work._session.get(WorkBindingRow, ("run", run.id))
            assert binding_row is not None
            legacy_run_payload = dict(binding_row.payload_json)
            legacy_run_payload.pop("correction_mode", None)
            binding_row.payload_json = legacy_run_payload
            doc = tx.documents.get("book-legacy")
            assert doc is not None
            first_sec_id = doc.ordered_sections[0].id

        with app.unit_of_work.read_transaction() as tx:
            inputs = correction_inputs(tx, "book-legacy", first_sec_id)
            assert inputs is not None
            assert inputs.correction_mode == "full"
    finally:
        await app.aclose()
