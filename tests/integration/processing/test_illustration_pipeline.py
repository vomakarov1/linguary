"""End-to-end integration tests for illustration pipeline invariants and isolation (`P5.T1`)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import event

from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
from linguary.application.book_overview import book_overview
from linguary.application.illustration_dto import (
    IllustrationAliasDecisionDTO,
    IllustrationAliasResponse,
    IllustrationCandidatesV2Response,
    IllustrationExtractV2Response,
    IllustrationMentionV2DTO,
    IllustrationSelectionResponse,
    TextEvidenceDTO,
)
from linguary.application.llm_dto import (
    NarrativeAnalysisResponse,
    PedagogicalAnalysisResponse,
    QuotedSceneResponse,
    TreatmentPlanItemResponse,
)
from linguary.application.ports.epub import ExportedBook
from linguary.application.ports.export_validation import ExportValidationReport
from linguary.application.ports.llm import (
    LLMRequest,
    LLMResponse,
    LLMResponseKind,
    LLMTransportError,
)
from linguary.application.ports.persistence import BookRecord
from linguary.application.use_cases.export_book import (
    ExportBook,
    ExportBookCommand,
    ExportMode,
)
from linguary.composition import build_application, drain_tasks
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    GlossarySnapshot,
    LLMCallLog,
    LLMCallStage,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    SourceReference,
    SupportStatus,
    TaskType,
    TokenUsage,
    TreatmentPlan,
)
from linguary.domain.content_plan import ContentPlan
from linguary.domain.illustrations import (
    IllustrationGenerationState,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettings,
)
from linguary.web.app import create_app


def _extract_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    return json.loads(text[start : end + 1])


class _PipelineFakeLLM:
    supports_staged_analysis = True

    def __init__(self, *, fail_quote: str | None = None, fail_calls: int = 0) -> None:
        self.fail_quote = fail_quote
        self.fail_calls = fail_calls
        self.calls: list[tuple[LLMResponseKind, str | None]] = []

    async def generate(self, request: LLMRequest[Any]) -> LLMResponse[Any]:
        self.calls.append((request.kind, request.scope_id))
        usage = TokenUsage(prompt_tokens=20, completion_tokens=20)
        if request.kind is LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE:
            aliases = tuple(alias for alias, _ in request.block_aliases) or ("b1",)
            return LLMResponse(
                payload=NarrativeAnalysisResponse(
                    translation_instructions="Сохраняй ровный повествовательный стиль.",
                    chapter_summary="Alice crossed the courtyard toward the old clocktower.",
                    scenes=(
                        QuotedSceneResponse(
                            start_block_id=aliases[0],
                            end_block_id=aliases[-1],
                            summary="Алиса пересекает двор у старой часовой башни.",
                            location="Двор",
                            participants=("Alice",),
                        ),
                    ),
                ),
                provider="fake",
                model="gpt-5-mini",
                usage=usage,
            )
        if request.kind is LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL:
            aliases = tuple(alias for alias, _ in request.block_aliases) or ("b1",)
            return LLMResponse(
                payload=PedagogicalAnalysisResponse(
                    treatment_plan=tuple(
                        TreatmentPlanItemResponse(
                            source_block_id=a, treatment=BlockTreatment.TRANSLATE
                        )
                        for a in aliases
                    )
                ),
                provider="fake",
                model="gpt-5-mini",
                usage=usage,
            )
        if request.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            data = _extract_json(request.input_text)
            units = data.get("units", ())
            unit_ids = tuple(str(u["source_unit_id"]) for u in units if isinstance(u, dict))
            mentions = tuple(
                IllustrationMentionV2DTO(
                    f"alice-{idx}", "Alice", "person", None,
                    TextEvidenceDTO(block["block_id"], block["text"], "Alice", 1), None,
                )
                for idx, block in enumerate(block for unit in units for block in unit["blocks"])
                if "Alice" in block["text"]
            )
            return LLMResponse(
                payload=IllustrationExtractV2Response(
                    mentions=mentions,
                    facts=(),
                    covered_source_unit_ids=unit_ids,
                    complete=True,
                ),
                provider="fake",
                model="gpt-5-mini",
                usage=usage,
            )
        if request.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            data = _extract_json(request.input_text)
            return LLMResponse(
                payload=IllustrationAliasResponse(
                    decisions=tuple(
                        IllustrationAliasDecisionDTO(
                            pair_id=p["pair_id"],
                            verdict="same_entity",
                            evidence_fact_ids=(),
                        )
                        for p in data.get("pairs", ())
                    )
                ),
                provider="fake",
                model="gpt-5-mini",
                usage=usage,
            )
        if request.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            data = _extract_json(request.input_text)
            if self.fail_calls and self.fail_quote and any(
                self.fail_quote in block["text"] for block in data["blocks"]
            ):
                self.fail_calls -= 1
                raise LLMTransportError("simulated chapter 2 outage")
            scene_id = str(data.get("scene_id") or "s000")
            unit_ids = tuple(
                str(b["source_unit_id"])
                for b in data.get("blocks", ())
                if isinstance(b, dict)
            )
            return LLMResponse(
                payload=IllustrationCandidatesV2Response(
                    scene_id=scene_id,
                    events=(),
                    zero_reason_ru="Обычный переходный эпизод без выразительной сцены.",
                    covered_source_unit_ids=unit_ids,
                    complete=True,
                ),
                provider="fake",
                model="gpt-5-mini",
                usage=usage,
            )
        if request.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            return LLMResponse(
                payload=IllustrationSelectionResponse(
                    selected_candidate_ids=(),
                    zero_reason_ru="Спокойная глава.",
                ),
                provider="fake",
                model="gpt-5-mini",
                usage=usage,
            )
        raise AssertionError(f"unexpected kind: {request.kind}")


def _make_doc(book_id: str, chapter_count: int) -> CanonicalDocument:
    sections = []
    for idx in range(chapter_count):
        sec_id = f"{book_id}-sec-{idx:02d}"
        sections.append(
            DocumentSection(
                id=sec_id,
                document_id=book_id,
                title=f"Chapter {idx + 1}",
                order=idx,
                source_resource_path=f"Text/ch{idx + 1}.xhtml",
                blocks=(
                    DocumentBlock(
                        id=f"{book_id}:b{idx}",
                        section_id=sec_id,
                        type=BlockType.PARAGRAPH,
                        order=0,
                        text=f"Alice crossed the quiet stone courtyard in chapter {idx + 1}.",
                        source_reference=SourceReference(f"Text/ch{idx + 1}.xhtml", "p[0]"),
                        support_status=SupportStatus.SUPPORTED,
                    ),
                ),
            )
        )
    return CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title=f"Book {book_id}"),
        source_language="en",
        target_language="ru",
        sections=tuple(sections),
    )


def test_limit_and_model_change_preserves_translation_ids_hashes_and_export(tmp_path: Path) -> None:
    fake_epub = tmp_path / "src.epub"
    fake_epub.write_bytes(b"PK\x03\x04pipeline-epub")
    fake_llm = _PipelineFakeLLM()
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="k", model="gpt-5-mini", staged_analysis=True, max_attempts=1),
        ),
        llm_client=fake_llm,
        content_plan_profile="content-plan-v3",
    )
    try:
        doc = _make_doc("book-preserve", 1)
        sec = doc.sections[0]
        blk = sec.blocks[0]
        book = BookRecord(
            id=doc.id,
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.READY_TO_EXPORT,
            source_epub_path=str(fake_epub),
            created_at=datetime(2026, 11, 12, tzinfo=UTC),
        )
        plan = ContentPlan(version=3, profile="content-plan-v3")
        run = ProcessingRun(
            id="run-1",
            book_id=doc.id,
            status=ProcessingRunStatus.ACTIVE,
            glossary_snapshot=GlossarySnapshot(entries=()),
            llm_settings_snapshot=LLMSettingsSnapshot(
                provider="openai_compatible",
                model="gpt-5-mini",
            ),
        )
        block_res = BlockProcessingResult(
            block_id=blk.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Алиса пересекла тихий каменный двор в первой главе.",
        )
        with app.unit_of_work.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            app.book_conditions.create(tx, book, app.runtime_settings.revision)
            tx.analyses.save(
                doc.id,
                ChapterAnalysis(
                    id="an-1",
                    section_id=sec.id,
                    coverage_status=CoverageStatus.COMPLETE,
                    treatment_plan=TreatmentPlan(section_id=sec.id, items=()),
                    translation_instructions="Переводи точно.",
                    chapter_summary="Alice crossed the courtyard.",
                    content_plan=plan,
                ),
            )
            tx.runs.add(run)
            tx.results.replace_results(run.id, (block_res,))
            tx.llm_calls.add(
                LLMCallLog(
                    id="log-ord-1",
                    book_id=doc.id,
                    stage=LLMCallStage.CHAPTER_ANALYSIS,
                    provider="openai_compatible",
                    model="gpt-5-mini",
                    started_at=datetime(2026, 11, 12, tzinfo=UTC),
                    duration_ms=50,
                    attempt=1,
                    success=True,
                    usage=TokenUsage(prompt_tokens=100, completion_tokens=50),
                    cost=Decimal("0.25"),
                )
            )

        plan_sha_before = plan.sha256
        ov_before = book_overview(app.unit_of_work, doc.id)

        # Update max_per_chapter & model_prompts via real HTTP API-02
        web_app = create_app(application=app, run_background_worker=False)
        with TestClient(web_app, base_url="http://127.0.0.1:8000") as client:
            resp = client.post(
                f"/books/{doc.id}/illustrations/settings",
                json={
                    "expected_revision": 0,
                    "enabled": True,
                    "max_per_chapter": 1,
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-pro",
                },
                headers={"Accept": "application/json"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["settings"]["style"] == "monochrome_ink"
            assert body["settings"]["max_per_chapter"] == 1
            assert body["settings"]["model_prompts"] == "gpt-5-pro"

            resp2 = client.post(
                f"/books/{doc.id}/illustrations/settings",
                json={
                    "expected_revision": 1,
                    "enabled": True,
                    "max_per_chapter": 3,
                    "model_reference": "gpt-5-mini",
                    "model_prompts": "gpt-5-mini",
                },
                headers={"Accept": "application/json"},
            )
            assert resp2.status_code == 200
            assert resp2.json()["settings"]["max_per_chapter"] == 3

        # Verify translation IDs, ContentPlan.sha256, ordinary_cost, source resources & export untouched!
        with app.unit_of_work.read_transaction() as tx:
            analyses_after = tx.analyses.list_for_book(doc.id)
            assert len(analyses_after) == 1
            assert analyses_after[0].content_plan is not None
            assert analyses_after[0].content_plan.sha256 == plan_sha_before
            results_after = tx.results.list_for_run(run.id)
            assert [r.block_id for r in results_after] == [blk.id]
            assert results_after[0].translated_text == block_res.translated_text
            book_after = tx.books.get(doc.id)
            assert book_after is not None and book_after.source_epub_path == str(fake_epub)

        ov_after = book_overview(app.unit_of_work, doc.id)
        assert ov_after.ordinary_cost == ov_before.ordinary_cost

        class _StubWriter:
            def write(self, request: Any) -> ExportedBook:
                Path(request.target_path).write_bytes(b"epub-preserved")
                return ExportedBook(path=request.target_path, warnings=())

        class _StubValidator:
            def validate(self, _request: Any) -> ExportValidationReport:
                return ExportValidationReport(available=False, unavailable_reason="stub")

        out_path = tmp_path / "export.epub"
        exp = ExportBook(
            unit_of_work=app.unit_of_work,
            writer=_StubWriter(),  # type: ignore[arg-type]
            validator=_StubValidator(),  # type: ignore[arg-type]
        )
        exp_res = exp(
            ExportBookCommand(
                book_id=doc.id, target_path=str(out_path), mode=ExportMode.STRUCTURE_ONLY
            )
        )
        assert exp_res.book_id == doc.id and out_path.exists()
    finally:
        asyncio.run(app.aclose())


def test_no_hidden_paid_reanalysis(tmp_path: Path) -> None:
    fake_epub = tmp_path / "legacy.epub"
    fake_epub.write_bytes(b"PK\x03\x04legacy-epub")
    fake_llm = _PipelineFakeLLM()
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="k", model="gpt-5-mini", staged_analysis=False, max_attempts=1),
        ),
        llm_client=fake_llm,
    )
    try:
        doc = _make_doc("book-legacy", 1)
        book = BookRecord(
            id=doc.id,
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.GLOSSARY_REVIEW,
            source_epub_path=str(fake_epub),
            created_at=datetime(2026, 11, 12, tzinfo=UTC),
        )
        with app.unit_of_work.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            app.book_conditions.create(tx, book, app.runtime_settings.revision)

        # Saving settings does NOT trigger analysis or LLM calls
        app.illustrations.save_settings(
            doc.id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        view = app.illustrations.get(doc.id)
        assert view.state == "needs_analysis"
        assert "prepare" not in view.allowed_actions

        # Draining queue produces 0 analysis tasks and 0 LLM calls
        asyncio.run(drain_tasks(app))
        assert fake_llm.calls == []
        with app.unit_of_work.read_transaction() as tx:
            assert not any(
                t.task_type is TaskType.ANALYZE_CHAPTER
                for t in tx.tasks.list_for_book(doc.id)
            )
    finally:
        asyncio.run(app.aclose())


def test_many_chapters_bounded_queries(tmp_path: Path) -> None:
    fake_epub = tmp_path / "big.epub"
    fake_epub.write_bytes(b"PK\x03\x04big-epub")
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="k", model="gpt-5-mini", staged_analysis=True, max_attempts=1),
        ),
        llm_client=_PipelineFakeLLM(),
        content_plan_profile="content-plan-v3",
    )
    try:
        doc = _make_doc("book-many", 25)
        book = BookRecord(
            id=doc.id,
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.GLOSSARY_REVIEW,
            source_epub_path=str(fake_epub),
            created_at=datetime(2026, 11, 12, tzinfo=UTC),
        )
        with app.unit_of_work.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            app.book_conditions.create(tx, book, app.runtime_settings.revision)

        engine = app.unit_of_work._session_factory.kw["bind"]  # type: ignore[attr-defined]
        sql_statements: list[str] = []

        def _before_cursor_execute(
            _conn: Any, _cursor: Any, statement: str, *_rest: Any
        ) -> None:
            sql_statements.append(statement)

        event.listen(engine, "before_cursor_execute", _before_cursor_execute)
        try:
            view = app.illustrations.get(doc.id, offset=10, limit=5)
        finally:
            event.remove(engine, "before_cursor_execute", _before_cursor_execute)

        assert len(view.chapter_headers) == 5
        assert view.pagination.total == 25
        assert view.pagination.offset == 10
        assert view.pagination.next_offset == 15
        assert view.pagination.previous_offset == 5
        assert view.selected_chapter is None
        # Bounded SQL count — NOT proportional to 25 chapters (no per-chapter N+1)
        assert len(sql_statements) < 25
    finally:
        asyncio.run(app.aclose())


def test_cancellation_and_restart_retains_accepted_parts(tmp_path: Path) -> None:
    fake_epub = tmp_path / "partial.epub"
    fake_epub.write_bytes(b"PK\x03\x04partial-epub")
    # Fail chapter 2 ONCE on CANDIDATES, while reference & chapter 1 succeed!
    fake_llm = _PipelineFakeLLM(fail_quote="in chapter 2.", fail_calls=3)
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="k", model="gpt-5-mini", staged_analysis=True, max_attempts=1),
        ),
        llm_client=fake_llm,
        content_plan_profile="content-plan-v3",
    )
    try:
        doc = _make_doc("book-partial", 2)
        book = BookRecord(
            id=doc.id,
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.IMPORTED,
            source_epub_path=str(fake_epub),
            created_at=datetime(2026, 11, 12, tzinfo=UTC),
        )
        with app.unit_of_work.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            app.book_conditions.create(tx, book, app.runtime_settings.revision)

        asyncio.run(app.analysis.start(doc.id))
        asyncio.run(drain_tasks(app))

        app.illustrations.save_settings(
            doc.id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        # First attempt: reference + chapter 0 accepted, chapter 1 fails with transient error (after 3 activation calls)
        view_start = asyncio.run(app.illustrations.prepare(doc.id, expected_revision=1))
        gen_id = view_start.active_generation_id
        assert gen_id is not None
        asyncio.run(drain_tasks(app))

        with app.unit_of_work.read_transaction() as tx:
            scopes_mid = tx.illustrations.list_scopes(gen_id)
            ch0_scope = next(
                s
                for s in scopes_mid
                if s.stage is IllustrationScopeStage.CHAPTER and s.section_id == "book-partial-sec-00"
            )
            assert ch0_scope.state is IllustrationScopeState.ACCEPTED
            failed_ch1 = [
                s
                for s in scopes_mid
                if s.section_id == "book-partial-sec-01" and s.state is IllustrationScopeState.FAILED
            ]
            assert failed_ch1

        # Clear calls list, then retry failed chapter 1 -> MUST NOT re-run reference or chapter 0!
        fake_llm.calls.clear()
        asyncio.run(
            app.illustrations.retry(
                doc.id,
                expected_generation_id=gen_id,
                expected_revision=1,
            )
        )
        asyncio.run(drain_tasks(app))

        # Reference & chapter 0 were retained without re-calling LLM!
        assert not any(
            kind in {LLMResponseKind.ILLUSTRATION_EXTRACT, LLMResponseKind.ILLUSTRATION_DESIGN}
            for kind, _ in fake_llm.calls
        )
        with app.unit_of_work.read_transaction() as tx:
            gen_after = tx.illustrations.get_generation(doc.id, gen_id)
            assert gen_after is not None and gen_after.state is IllustrationGenerationState.READY
            ch1_scope = next(
                s
                for s in tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.CHAPTER)
                if s.section_id == "book-partial-sec-01"
            )
            assert ch1_scope.state is IllustrationScopeState.ACCEPTED
    finally:
        asyncio.run(app.aclose())


def test_v2_character_anchors_end_to_end_forms_override_unresolved_participant_budget_and_export(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from linguary.application.illustration_dto import (
        IllustrationCandidateEventV2DTO,
        IllustrationDesignBatchItemDTO,
        IllustrationDesignBatchV2Response,
        IllustrationDesignV2Response,
        IllustrationFactV2DTO,
        IllustrationFormEvidenceDTO,
        IllustrationPromptV2Response,
        IllustrationSelectionReasonDTO,
        IllustrationVisualPartDTO,
    )
    from linguary.cli.app import main as cli_main
    from linguary.composition.illustration_runtime import IllustrationWireSizer
    from linguary.domain.illustrations import IllustrationReasonCode, IllustrationRegistryKind
    from linguary.web.app import create_app

    class _AnchorE2EFakeLLM:
        supports_staged_analysis = True

        def __init__(self) -> None:
            self.requests: list[LLMRequest[Any]] = []

        async def generate(self, request: LLMRequest[Any]) -> LLMResponse[Any]:
            self.requests.append(request)
            usage = TokenUsage(prompt_tokens=30, completion_tokens=30)

            if request.kind is LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE:
                aliases = tuple(alias for alias, _ in request.block_aliases) or ("b1",)
                return LLMResponse(
                    payload=NarrativeAnalysisResponse(
                        translation_instructions="Сохраняй ровный стиль.",
                        chapter_summary="Chapter narrative summary.",
                        scenes=(
                            QuotedSceneResponse(
                                start_block_id=aliases[0],
                                end_block_id=aliases[-1],
                                summary="Сцена главы.",
                                location="Улица",
                                participants=("McGonagall",),
                            ),
                        ),
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )
            if request.kind is LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL:
                aliases = tuple(alias for alias, _ in request.block_aliases) or ("b1",)
                return LLMResponse(
                    payload=PedagogicalAnalysisResponse(
                        treatment_plan=tuple(
                            TreatmentPlanItemResponse(
                                source_block_id=a, treatment=BlockTreatment.TRANSLATE
                            )
                            for a in aliases
                        )
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )

            data = _extract_json(request.input_text)
            if request.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
                units = data["units"]
                unit_ids = tuple(str(u["source_unit_id"]) for u in units)
                mentions: list[IllustrationMentionV2DTO] = []
                facts: list[IllustrationFactV2DTO] = []
                for unit in units:
                    for block in unit["blocks"]:
                        bid = str(block["block_id"])
                        text = str(block["text"])
                        if "tabby cat" in text:
                            # Emit duplicate nested mention on same span to test dedup;
                            # name stays spoiler-free ("tabby cat") and merges via ALIAS!
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-cat-{bid}",
                                    "tabby cat",
                                    "person",
                                    "Professor McGonagall",
                                    TextEvidenceDTO(bid, text, "a tabby cat", 1),
                                    IllustrationFormEvidenceDTO(
                                        "nonhuman",
                                        "tabby cat",
                                        None,
                                        TextEvidenceDTO(bid, text, "tabby cat", 1),
                                    ),
                                )
                            )
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-cat-dup-{bid}",
                                    "tabby cat",
                                    "person",
                                    None,
                                    TextEvidenceDTO(bid, text, "tabby cat", 1),
                                    None,
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-cat-{bid}",
                                    f"m-cat-{bid}",
                                    "permanent",
                                    "Квадратные отметины вокруг глаз",
                                    "square markings around eyes",
                                    ("mark",),
                                    "set",
                                    TextEvidenceDTO(bid, text, "square markings around its eyes", 1),
                                )
                            )
                        if "tight dark bun" in text:
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-hum1-{bid}",
                                    "Professor McGonagall",
                                    "person",
                                    None,
                                    TextEvidenceDTO(bid, text, "Professor McGonagall", 1),
                                    IllustrationFormEvidenceDTO(
                                        "human",
                                        "human",
                                        "adult",
                                        TextEvidenceDTO(bid, text, "severe woman with hair in a tight dark bun", 1),
                                    ),
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-bun-{bid}",
                                    f"m-hum1-{bid}",
                                    "permanent",
                                    "Волосы собраны в тугой пучок",
                                    "hair drawn into a tight dark bun",
                                    ("hair",),
                                    "set",
                                    TextEvidenceDTO(bid, text, "tight dark bun", 1),
                                )
                            )
                        if "heavy tartan cloak" in text:
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-hum2-{bid}",
                                    "Professor McGonagall",
                                    "person",
                                    None,
                                    TextEvidenceDTO(bid, text, "Professor McGonagall", 1),
                                    IllustrationFormEvidenceDTO(
                                        "human",
                                        "human",
                                        "adult",
                                        TextEvidenceDTO(bid, text, "Professor McGonagall", 1),
                                    ),
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-cloak-{bid}",
                                    f"m-hum2-{bid}",
                                    "state_change",
                                    "Тяжёлый клетчатый плащ",
                                    "heavy tartan travelling cloak",
                                    ("upper", "lower"),
                                    "set",
                                    TextEvidenceDTO(bid, text, "heavy tartan cloak", 1),
                                )
                            )
                return LLMResponse(
                    payload=IllustrationExtractV2Response(
                        mentions=tuple(mentions),
                        facts=tuple(facts),
                        covered_source_unit_ids=unit_ids,
                        complete=True,
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )

            if request.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
                return LLMResponse(
                    payload=IllustrationAliasResponse(
                        decisions=tuple(
                            IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ())
                            for p in data.get("pairs", ())
                        )
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )

            if request.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
                def _v2_parts(card: dict[str, Any]) -> tuple[IllustrationVisualPartDTO, ...]:
                    family = str(card["family"])
                    parts = [
                        IllustrationVisualPartDTO(
                            tuple(f["slots"]), str(f["description_en"]), "source_fact", (str(f["fact_id"]),), None,
                        )
                        for f in card.get("facts", ())
                    ]
                    if family == "nonhuman":
                        parts.append(IllustrationVisualPartDTO(
                            ("surface",), "striped tabby coat", "design_assumption", (),
                            "Полосатый окрас шерсти кошки по умолчанию",
                        ))
                    else:
                        parts.append(IllustrationVisualPartDTO(
                            ("silhouette",), "tall upright posture", "design_assumption", (),
                            "Выбрана строгая осанка по умолчанию",
                        ))
                    return tuple(parts)

                payload = (
                    IllustrationDesignBatchV2Response(tuple(
                        IllustrationDesignBatchItemDTO(str(c["card_id"]), str(c["form_key"]), _v2_parts(c))
                        for c in data["cards"]
                    ))
                    if "cards" in data
                    else IllustrationDesignV2Response(form_key=str(data["form_key"]), parts=_v2_parts(data))
                )
                return LLMResponse(payload=payload, provider="fake", model="gpt-5-mini", usage=usage)

            if request.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
                scene_id = str(data["scene_id"])
                blocks = data["blocks"]
                unit_ids = tuple(str(b["source_unit_id"]) for b in blocks)
                b0 = blocks[0]
                bid, text = str(b0["block_id"]), str(b0["text"])
                if "tabby cat" in text:
                    ev = IllustrationCandidateEventV2DTO(
                        "ev-cat",
                        "Кошка на стене",
                        "Кошка сидит на кирпичной стене.",
                        "Первое появление кошки.",
                        "reveal",
                        TextEvidenceDTO(bid, text, "sat reading the map", 1),
                        (TextEvidenceDTO(bid, text, "a tabby cat", 1),),
                        (),
                        bid,
                    )
                elif "tight dark bun" in text:
                    ev = IllustrationCandidateEventV2DTO(
                        "ev-hum1",
                        "Строгая женщина на пороге",
                        "Профессор стоит под фонарём.",
                        "Первое появление в человеческом облике.",
                        "arrival",
                        TextEvidenceDTO(bid, text, "waited beneath the street lamp", 1),
                        (TextEvidenceDTO(bid, text, "Professor McGonagall", 1),),
                        (),
                        bid,
                    )
                elif "heavy tartan cloak" in text:
                    ev = IllustrationCandidateEventV2DTO(
                        "ev-hum2",
                        "Профессор в клетчатом плаще",
                        "Профессор входит во двор в тяжёлом плаще.",
                        "Смена одежды по тексту.",
                        "arrival",
                        TextEvidenceDTO(bid, text, "crossed the misty courtyard", 1),
                        (TextEvidenceDTO(bid, text, "Professor McGonagall", 1),),
                        (),
                        bid,
                    )
                else:
                    # Chapter 4: referring span does NOT match any extracted entity -> participant_unresolved!
                    ev = IllustrationCandidateEventV2DTO(
                        "ev-missing",
                        "Незнакомец у ворот",
                        "Незнакомец стучит в ворота.",
                        "Проверка отказа при неизвестном участнике.",
                        "mystery",
                        TextEvidenceDTO(bid, text, "knocked on the iron gate", 1),
                        (TextEvidenceDTO(bid, text, "A hooded stranger", 1),),
                        (),
                        bid,
                    )
                return LLMResponse(
                    payload=IllustrationCandidatesV2Response(
                        scene_id=scene_id,
                        events=(ev,),
                        zero_reason_ru=None,
                        covered_source_unit_ids=unit_ids,
                        complete=True,
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )

            if request.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
                cid = str(data["candidates"][0]["candidate_id"])
                return LLMResponse(
                    payload=IllustrationSelectionResponse(
                        selected_candidate_ids=(cid,),
                        selection_reasons_ru=(
                            IllustrationSelectionReasonDTO(cid, "Выразительный визуальный кадр."),
                        ),
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )

            if request.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
                return LLMResponse(
                    payload=IllustrationPromptV2Response(
                        action_en="Subject 1 stands alert at the focal point of the scene",
                        staging_en="Positioned slightly off-center beside the wall and lamp",
                        setting_en="Quiet cobblestone street with stone archway behind",
                        camera_en="Medium-wide eye-level frame",
                        lighting_en="Crisp lantern light casting clean ink shadows",
                        caption_en="A figure stands beside the stone wall",
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )

            raise AssertionError(f"unexpected kind: {request.kind}")

    fake_epub = tmp_path / "anchors.epub"
    fake_epub.write_bytes(b"PK\x03\x04anchors-epub")
    fake_llm = _AnchorE2EFakeLLM()
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "data")),
            llm=LLMSettings(api_key="k", model="gpt-5-mini", staged_analysis=True, max_attempts=1),
        ),
        llm_client=fake_llm,
        content_plan_profile="content-plan-v3",
    )
    try:
        book_id = "book-v2-e2e"
        chapters = (
            (
                f"{book_id}-ch1",
                "Chapter 1: The Cat",
                0,
                "On the garden wall, a tabby cat with square markings around its eyes sat reading the map.",
            ),
            (
                f"{book_id}-ch2",
                "Chapter 2: The Woman",
                1,
                "Professor McGonagall, a severe woman with hair in a tight dark bun, waited beneath the street lamp.",
            ),
            (
                f"{book_id}-ch3",
                "Chapter 3: The Cloak",
                2,
                "Wearing a heavy tartan cloak, Professor McGonagall crossed the misty courtyard.",
            ),
            (
                f"{book_id}-ch4",
                "Chapter 4: The Stranger",
                3,
                "A hooded stranger knocked on the iron gate at midnight.",
            ),
        )
        sections = tuple(
            DocumentSection(
                id=sid,
                document_id=book_id,
                title=title,
                order=order,
                source_resource_path=f"Text/ch{order + 1}.xhtml",
                blocks=(
                    DocumentBlock(
                        id=f"{book_id}:b{order}",
                        section_id=sid,
                        type=BlockType.PARAGRAPH,
                        order=0,
                        text=text,
                        source_reference=SourceReference(f"Text/ch{order + 1}.xhtml", "p[0]"),
                        support_status=SupportStatus.SUPPORTED,
                    ),
                ),
            )
            for sid, title, order, text in chapters
        )
        doc = CanonicalDocument(
            id=book_id,
            metadata=BookMetadata(title="Anchors E2E Novel"),
            source_language="en",
            target_language="ru",
            sections=sections,
        )
        book = BookRecord(
            id=book_id,
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.IMPORTED,
            source_epub_path=str(fake_epub),
            created_at=datetime(2026, 12, 27, tzinfo=UTC),
        )
        with app.unit_of_work.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            app.book_conditions.create(tx, book, app.runtime_settings.revision)

        asyncio.run(app.analysis.start(book_id))
        asyncio.run(drain_tasks(app))

        app.illustrations.save_settings(
            book_id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        prep = asyncio.run(app.illustrations.prepare(book_id, expected_revision=1))
        gen_id = prep.active_generation_id
        assert gen_id is not None
        asyncio.run(drain_tasks(app))

        # 1. Verify exact HTTP wire request budget G-006 on every sent illustration request.
        ill_requests = [
            req
            for req in fake_llm.requests
            if req.stage in {LLMCallStage.ILLUSTRATION_REFERENCE, LLMCallStage.ILLUSTRATION_CHAPTER}
        ]
        assert ill_requests
        wire_sizer = IllustrationWireSizer(
            settings=app.settings.llm,
            include_openrouter_provider=False,
        )
        max_wire_bytes = max(wire_sizer.measure(req).size_bytes for req in ill_requests)
        assert max_wire_bytes <= 40_960

        # 2. Verify registry cards (AC-001, AC-002, AC-007, AC-008/009 provenance).
        reg = app.illustrations.get_registry(
            book_id, generation_id=gen_id, kind=IllustrationRegistryKind.DESIGN
        )
        assert len(reg.items) == 2
        cards_by_family = {str(item.details["family"]): item for item in reg.items}
        cat_card = cards_by_family["nonhuman"]
        human_card = cards_by_family["human"]
        assert cat_card.form_key != human_card.form_key
        assert cat_card.form_label == "nonhuman: tabby cat"
        assert human_card.form_label is not None and "human" in human_card.form_label
        assert cat_card.visual_anchor_en is not None
        assert human_card.visual_anchor_en is not None
        assert "McGonagall" not in cat_card.visual_anchor_en
        assert "McGonagall" not in human_card.visual_anchor_en
        assert "robe" not in cat_card.visual_anchor_en.casefold()
        assert "bun" not in cat_card.visual_anchor_en.casefold()
        assert any(p.origin == "source_fact" and p.sources for p in human_card.parts)
        assert any(p.origin == "design_assumption" and p.assumption_ru for p in human_card.parts)
        assert any(src.source_block_id == f"{book_id}:b1" for p in human_card.parts for src in p.sources)

        # 3. Verify chapter prompts & resolved appearances (AC-003, AC-004, AC-005, AC-007).
        ch1 = app.illustrations.get(book_id, section_id=f"{book_id}-ch1").selected_chapter
        ch2 = app.illustrations.get(book_id, section_id=f"{book_id}-ch2").selected_chapter
        ch3 = app.illustrations.get(book_id, section_id=f"{book_id}-ch3").selected_chapter
        ch4 = app.illustrations.get(book_id, section_id=f"{book_id}-ch4").selected_chapter
        assert ch1 is not None and ch1.state == "ready"
        assert ch2 is not None and ch2.state == "ready"
        assert ch3 is not None and ch3.state == "ready"
        assert ch4 is not None and ch4.state == "failed"
        assert ch4.reason_code == IllustrationReasonCode.PARTICIPANT_UNRESOLVED.value

        cat_moment = ch1.moments[0]
        hum_before = ch2.moments[0]
        hum_after = ch3.moments[0]
        # AC-007: cat prompt has cat traits only, never human bun/posture.
        assert "square markings around eyes" in cat_moment.prompt_en
        assert "striped tabby coat" in cat_moment.prompt_en
        assert "tight dark bun" not in cat_moment.prompt_en
        assert "tall upright posture" not in cat_moment.prompt_en
        cat_char = cat_moment.character_descriptions[0]
        assert cat_char.form_key == cat_card.form_key
        assert cat_char.form_label == "nonhuman: tabby cat"

        # AC-003 & AC-005: human prompt 1 includes verbatim fact + non-clothing assumption (empty clothing slot);
        # prompt 2 repeats unchanged traits verbatim while confirmed cloak fact adds clothing from source_fact!
        assert "hair drawn into a tight dark bun" in hum_before.prompt_en
        assert "tall upright posture" in hum_before.prompt_en
        assert "hair drawn into a tight dark bun" in hum_after.prompt_en
        assert "tall upright posture" in hum_after.prompt_en
        assert "heavy tartan travelling cloak" in hum_after.prompt_en
        hum_before_char = hum_before.character_descriptions[0]
        assert hum_before_char.form_label == human_card.form_label
        assert any(
            src.source_block_id == f"{book_id}:b1"
            and src.quote is not None
            and src.start is not None
            and src.end is not None
            for p in hum_before_char.parts
            for src in p.sources
        )
        hum_after_char = hum_after.character_descriptions[0]
        assert hum_after_char.form_key == human_card.form_key
        assert hum_after_char.form_label == human_card.form_label
        assert hum_after_char.visual_anchor_en == hum_after_char.description_en
        cloak_parts = [p for p in hum_after_char.parts if set(p.slots) == {"upper", "lower"}]
        assert len(cloak_parts) == 1 and cloak_parts[0].origin == "source_fact" and cloak_parts[0].sources
        assert all(
            p.origin != "design_assumption" or not ({"upper", "lower", "footwear"} & set(p.slots))
            for p in hum_after_char.parts
        )
        assert any(
            src.source_block_id == f"{book_id}:b2"
            and src.quote is not None
            and "cloak" in src.quote.casefold()
            for p in hum_after_char.parts
            for src in p.sources
        )

        # 4. Verify real pipeline DB renders cleanly through Web HTTP JSON/HTML and CLI show/registry.
        web_app = create_app(application=app, run_background_worker=False)
        with TestClient(web_app, base_url="http://127.0.0.1:8000") as client:
            html_resp = client.get(
                f"/books/{book_id}/illustrations?section_id={book_id}-ch2&registry_kind=design",
                headers={"Accept": "text/html"},
            )
            assert html_resp.status_code == 200
            assert f'data-form-key="{cat_card.form_key}"' in html_resp.text
            assert f'data-form-key="{human_card.form_key}"' in html_resp.text
            assert "nonhuman: tabby cat" in html_resp.text
            assert "Факт из текста" in html_resp.text
            assert "Художественное допущение" in html_resp.text
            assert f"/books/{book_id}/result#" in html_resp.text

            api_reg = client.get(f"/books/{book_id}/illustrations/registry?kind=design").json()
            assert len(api_reg["items"]) == 2
            assert {item["form_key"] for item in api_reg["items"]} == {
                cat_card.form_key,
                human_card.form_key,
            }

        cfg_path = tmp_path / "cli-e2e.toml"
        cfg_path.write_text(
            f'[storage]\ndata_root = "{(tmp_path / "data").as_posix()}"\n'
            '[llm]\napi_key = "fake-e2e-key"\nmodel = "gpt-5-mini"\n',
            encoding="utf-8",
        )
        assert cli_main(["--config", str(cfg_path), "illustrations", "registry", book_id, "--kind", "design"]) == 0
        cli_reg_out = capsys.readouterr().out
        assert f"({cat_card.form_key})" in cli_reg_out
        assert "nonhuman: tabby cat" in cli_reg_out
        assert "[source_fact]" in cli_reg_out
        assert "[design_assumption]" in cli_reg_out

        assert cli_main(["--config", str(cfg_path), "illustrations", "show", book_id, f"{book_id}-ch2"]) == 0
        cli_show_out = capsys.readouterr().out
        assert f"({human_card.form_key})" in cli_show_out
        assert "[source_fact]" in cli_show_out
        assert "[design_assumption]" in cli_show_out

        # 5. Verify ordinary book overview & EPUB export remain unaffected by failed ch4 illustration.
        ov = book_overview(app.unit_of_work, book_id)
        assert ov.progress.failures == ()
        assert ov.progress.pending_tasks == 0

        class _FakeWriter:
            def write(self, request: Any) -> Any:
                Path(request.target_path).write_bytes(b"PK\x03\x04exported")
                return ExportedBook(path=request.target_path, warnings=())

        class _FakeValidator:
            def validate(self, _request: Any) -> Any:
                return ExportValidationReport(available=False, unavailable_reason="stub")

        out_epub = tmp_path / "anchors-export.epub"
        exported = ExportBook(
            unit_of_work=app.unit_of_work,
            writer=_FakeWriter(),  # type: ignore[arg-type]
            validator=_FakeValidator(),  # type: ignore[arg-type]
        )(
            ExportBookCommand(
                book_id=book_id,
                target_path=str(out_epub),
                mode=ExportMode.STRUCTURE_ONLY,
            )
        )
        assert exported.book_id == book_id
        assert out_epub.exists()

        # 6. Verify stale pre-MR3 (MR 2c) CHAPTER cache lacking `parts` is NOT reused blindly,
        # while the accepted PROMPT LLM output IS reused (0 extra PROMPT LLM calls).
        from sqlalchemy import update
        from linguary.adapters.db.illustration_models import IllustrationScopeRow
        from linguary.domain.book_conditions import thaw

        with app.unit_of_work.read_transaction() as tx:
            ch2_scopes = tx.illustrations.list_scopes(
                gen_id, stage=IllustrationScopeStage.CHAPTER, section_id=f"{book_id}-ch2"
            )
            assert len(ch2_scopes) == 1
            ch2_scope = ch2_scopes[0]
            assert ch2_scope.payload is not None
            stripped = thaw(ch2_scope.payload)
            for moment in stripped["moments"]:
                for c in moment["character_descriptions"]:
                    c.pop("parts", None)
                    c.pop("form_key", None)
                    c.pop("form_label", None)
                    c.pop("visual_anchor_en", None)
        with app.unit_of_work._session_factory() as session:
            session.execute(
                update(IllustrationScopeRow)
                .where(IllustrationScopeRow.id == ch2_scope.id)
                .values(payload_json=stripped)
            )
            session.commit()

        prompt_calls_before = sum(
            1 for req in fake_llm.requests if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        )
        prep2 = asyncio.run(
            app.illustrations.prepare(
                book_id,
                expected_revision=1,
                expected_generation_id=gen_id,
                section_id=f"{book_id}-ch2",
                force_new_generation=True,
            )
        )
        assert prep2.active_generation_id not in (None, gen_id)
        asyncio.run(drain_tasks(app))

        prompt_calls_after = sum(
            1 for req in fake_llm.requests if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        )
        assert prompt_calls_after == prompt_calls_before
        rebuilt_ch2 = app.illustrations.get(book_id, section_id=f"{book_id}-ch2").selected_chapter
        assert rebuilt_ch2 is not None and rebuilt_ch2.state == "ready"
        rebuilt_char = rebuilt_ch2.moments[0].character_descriptions[0]
        assert rebuilt_char.form_key == human_card.form_key
        assert rebuilt_char.form_label == human_card.form_label
        assert rebuilt_char.parts
        assert any(p.origin == "source_fact" and p.sources for p in rebuilt_char.parts)
    finally:
        asyncio.run(app.aclose())


def test_style_switch_monochrome_and_ink_watercolor_reuses_extract_preserves_colors_and_context(
    tmp_path: Path,
) -> None:
    """MR 3b E2E: switching monochrome_ink <-> ink_watercolor reuses EXTRACT cache, keeps colors only
    for ink_watercolor, enforces monochrome for monochrome_ink, blocks stale state_change and foreign-form
    untagged facts, and passes scene_location_ru/scene_summary/event_ru/style into v2 PROMPT."""
    from linguary.adapters.config import CheckSettings
    from linguary.application.illustration_dto import (
        IllustrationAliasDecisionDTO,
        IllustrationAliasResponse,
        IllustrationCandidateEventV2DTO,
        IllustrationCandidatesV2Response,
        IllustrationDesignBatchItemDTO,
        IllustrationDesignBatchV2Response,
        IllustrationDesignV2Response,
        IllustrationExtractV2Response,
        IllustrationFactV2DTO,
        IllustrationFormEvidenceDTO,
        IllustrationMentionV2DTO,
        IllustrationPromptV2Response,
        IllustrationSelectionReasonDTO,
        IllustrationSelectionResponse,
        IllustrationVisualPartDTO,
        TextEvidenceDTO,
    )
    from linguary.application.illustration_validation import (
        INK_WATERCOLOR_DIRECTIVE,
        MONOCHROME_INK_DIRECTIVE,
        find_monochrome_color_word,
    )
    from linguary.domain.illustrations import (
        ILLUSTRATION_STYLE_INK_WATERCOLOR,
        ILLUSTRATION_STYLE_MONOCHROME_INK,
        IllustrationReasonCode,
    )

    book_id = "book-style-switch"
    b1_text = (
        "A tabby cat with pointed furry ears sat stiffly on the brick wall, "
        "its paws mud-splattered from the rain."
    )
    b2_text = (
        "Professor McGonagall, a severe woman in an emerald-green cloak, "
        "waited beneath the lantern on Privet Drive with a tight dark bun and flushed cheeks."
    )
    b3_text = (
        "The next evening, wearing a crimson wool scarf, Professor McGonagall crossed the Great Hall, "
        "her expression calm and focused."
    )

    class _StyleSwitchLLM:
        supports_staged_analysis = True

        def __init__(self) -> None:
            self.requests: list[LLMRequest[Any]] = []
            self.prompt_inputs: list[dict[str, Any]] = []

        async def generate(self, request: LLMRequest[Any]) -> LLMResponse[Any]:
            self.requests.append(request)
            usage = TokenUsage(prompt_tokens=60, completion_tokens=40)
            if request.kind is LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE:
                aliases = tuple(alias for alias, _ in request.block_aliases) or ("b1",)
                text = request.input_text
                if "tabby cat" in text:
                    summary, loc, parts = "Кошка ждёт на кирпичной стене.", "Кирпичная стена на Тисовой улице", ("tabby cat",)
                elif "flushed cheeks" in text:
                    summary, loc, parts = "Профессор ждёт у фонаря на улице.", "Тисовая улица под фонарём", ("Professor McGonagall",)
                else:
                    summary, loc, parts = "Профессор пересекает Большой зал вечером.", "Большой зал Хогвартса", ("Professor McGonagall",)
                return LLMResponse(
                    payload=NarrativeAnalysisResponse(
                        translation_instructions="Сохраняй ровный темп.",
                        chapter_summary="In this chapter the characters meet and move through the setting.",
                        scenes=(
                            QuotedSceneResponse(
                                start_block_id=aliases[0],
                                end_block_id=aliases[-1],
                                summary=summary,
                                location=loc,
                                participants=parts,
                            ),
                        ),
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )
            if request.kind is LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL:
                aliases = tuple(alias for alias, _ in request.block_aliases) or ("b1",)
                return LLMResponse(
                    payload=PedagogicalAnalysisResponse(
                        treatment_plan=tuple(
                            TreatmentPlanItemResponse(
                                source_block_id=a, treatment=BlockTreatment.TRANSLATE
                            )
                            for a in aliases
                        )
                    ),
                    provider="fake",
                    model="gpt-5-mini",
                    usage=usage,
                )

            data = json.loads(request.input_text)
            if request.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
                assert request.contract_version == 2
                mentions: list[IllustrationMentionV2DTO] = []
                facts: list[IllustrationFactV2DTO] = []
                unit_ids = tuple(str(u["source_unit_id"]) for u in data["units"])
                for u in data["units"]:
                    for blk in u["blocks"]:
                        bid, txt = str(blk["block_id"]), str(blk["text"])
                        if "tabby cat" in txt:
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-cat-{bid}", "tabby cat", "person", "Professor McGonagall",
                                    TextEvidenceDTO(bid, txt, "tabby cat", 1),
                                    IllustrationFormEvidenceDTO("nonhuman", "tabby cat", None, TextEvidenceDTO(bid, txt, "tabby cat", 1)),
                                )
                            )
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-cat-untagged-{bid}", "tabby cat", "person", "Professor McGonagall",
                                    TextEvidenceDTO(bid, txt, "tabby cat", 1),
                                    None,
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-ears-{bid}", f"m-cat-untagged-{bid}", "permanent",
                                    "Заострённые пушистые уши", "pointed furry ears",
                                    ("headwear",), "set", TextEvidenceDTO(bid, txt, "pointed furry ears", 1),
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-mud-{bid}", f"m-cat-{bid}", "state_change",
                                    "Лапы в грязи", "mud-splattered paws",
                                    ("surface",), "set", TextEvidenceDTO(bid, txt, "mud-splattered", 1),
                                )
                            )
                        elif "flushed cheeks" in txt:
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-mc2-{bid}", "Professor McGonagall", "person", None,
                                    TextEvidenceDTO(bid, txt, "Professor McGonagall", 1),
                                    IllustrationFormEvidenceDTO(
                                        "human", "woman", "adult",
                                        TextEvidenceDTO(bid, txt, "severe woman in an emerald-green cloak", 1),
                                    ),
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-cloak-{bid}", f"m-mc2-{bid}", "permanent",
                                    "Изумрудно-зелёный плащ", "emerald-green cloak",
                                    ("upper", "lower"), "set", TextEvidenceDTO(bid, txt, "emerald-green cloak", 1),
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-bun-{bid}", f"m-mc2-{bid}", "permanent",
                                    "Тугой тёмный пучок", "tight dark bun",
                                    ("hair",), "set", TextEvidenceDTO(bid, txt, "tight dark bun", 1),
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-flushed-{bid}", f"m-mc2-{bid}", "state_change",
                                    "Раскрасневшиеся щёки", "flushed cheeks",
                                    ("face",), "set", TextEvidenceDTO(bid, txt, "flushed cheeks", 1),
                                )
                            )
                        elif "Great Hall" in txt:
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-mc3-{bid}", "Professor McGonagall", "person", None,
                                    TextEvidenceDTO(bid, txt, "Professor McGonagall", 1),
                                    IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, txt, "Professor McGonagall", 1)),
                                )
                            )
                            facts.append(
                                IllustrationFactV2DTO(
                                    f"f-scarf-{bid}", f"m-mc3-{bid}", "episodic",
                                    "Алый шерстяной шарф", "crimson wool scarf",
                                    ("accessory",), "set", TextEvidenceDTO(bid, txt, "crimson wool scarf", 1),
                                )
                            )
                return LLMResponse(
                    payload=IllustrationExtractV2Response(
                        mentions=tuple(mentions), facts=tuple(facts),
                        covered_source_unit_ids=unit_ids, complete=True,
                    ),
                    provider="fake", model="gpt-5-mini", usage=usage,
                )

            if request.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
                return LLMResponse(
                    payload=IllustrationAliasResponse(
                        decisions=tuple(
                            IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ())
                            for p in data.get("pairs", ())
                        )
                    ),
                    provider="fake", model="gpt-5-mini", usage=usage,
                )

            if request.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
                style = str(data["style"])

                def _style_parts(card: dict[str, Any]) -> tuple[IllustrationVisualPartDTO, ...]:
                    family = str(card["family"])
                    parts = [
                        IllustrationVisualPartDTO(
                            tuple(f["slots"]),
                            "heavy dark woven cloak" if (style == ILLUSTRATION_STYLE_MONOCHROME_INK and "emerald-green" in str(f["description_en"])) else str(f["description_en"]),
                            "source_fact", (str(f["fact_id"]),), None,
                        )
                        for f in card.get("facts", ())
                    ]
                    if family == "nonhuman":
                        parts.append(IllustrationVisualPartDTO(
                            ("silhouette",),
                            "slender grey-brown tabby silhouette" if style == ILLUSTRATION_STYLE_INK_WATERCOLOR else "slender tabby silhouette",
                            "design_assumption", (), "Силуэт кошки по умолчанию",
                        ))
                    else:
                        parts.append(IllustrationVisualPartDTO(
                            ("silhouette",), "tall upright silhouette", "design_assumption", (), "Стройный силуэт",
                        ))
                    return tuple(parts)

                payload = (
                    IllustrationDesignBatchV2Response(tuple(
                        IllustrationDesignBatchItemDTO(str(c["card_id"]), str(c["form_key"]), _style_parts(c))
                        for c in data["cards"]
                    ))
                    if "cards" in data
                    else IllustrationDesignV2Response(form_key=str(data["form_key"]), parts=_style_parts(data))
                )
                return LLMResponse(payload=payload, provider="fake", model="gpt-5-mini", usage=usage)

            if request.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
                b0 = data["blocks"][0]
                bid, txt = str(b0["block_id"]), str(b0["text"])
                if "tabby cat" in txt:
                    ev = IllustrationCandidateEventV2DTO(
                        "ev-1", "Кошка на стене", "Кошка настороженно сидит на стене.",
                        "Загадочное ожидание.", "reveal",
                        TextEvidenceDTO(bid, txt, "sat stiffly on the brick wall", 1),
                        (TextEvidenceDTO(bid, txt, "tabby cat", 1),), (), bid,
                    )
                elif "flushed cheeks" in txt:
                    ev = IllustrationCandidateEventV2DTO(
                        "ev-2", "Ожидание под фонарём", "Профессор взволнованно ждёт под фонарём.",
                        "Напряжённое ожидание.", "arrival",
                        TextEvidenceDTO(bid, txt, "waited beneath the lantern", 1),
                        (TextEvidenceDTO(bid, txt, "Professor McGonagall", 1),), (), bid,
                    )
                else:
                    ev = IllustrationCandidateEventV2DTO(
                        "ev-3", "Проход через Большой зал", "Профессор уверенно пересекает Большой зал.",
                        "Спокойная решимость.", "action",
                        TextEvidenceDTO(bid, txt, "crossed the Great Hall", 1),
                        (TextEvidenceDTO(bid, txt, "Professor McGonagall", 1),), (), bid,
                    )
                return LLMResponse(
                    payload=IllustrationCandidatesV2Response(
                        scene_id=str(data["scene_id"]), events=(ev,), zero_reason_ru=None,
                        covered_source_unit_ids=tuple(str(b["source_unit_id"]) for b in data["blocks"]),
                        complete=True,
                    ),
                    provider="fake", model="gpt-5-mini", usage=usage,
                )

            if request.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
                cid = str(data["candidates"][0]["candidate_id"])
                return LLMResponse(
                    payload=IllustrationSelectionResponse(
                        selected_candidate_ids=(cid,),
                        selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
                    ),
                    provider="fake", model="gpt-5-mini", usage=usage,
                )

            assert request.kind is LLMResponseKind.ILLUSTRATION_PROMPT
            self.prompt_inputs.append(data)
            style = str(data["style"])
            if style == ILLUSTRATION_STYLE_INK_WATERCOLOR:
                return LLMResponse(
                    payload=IllustrationPromptV2Response(
                        "Subject 1 moves with resolute, focused calm",
                        "Positioned off-center with poised posture",
                        "Candlelit Great Hall with tall stone arches and warm amber banners",
                        "Medium-wide eye-level view",
                        "Warm golden lantern light with cool slate watercolor shadows",
                        caption_en="Alice walks through the candlelit Great Hall",
                    ),
                    provider="fake", model="gpt-5-mini", usage=usage,
                )
            return LLMResponse(
                payload=IllustrationPromptV2Response(
                    "Subject 1 moves with resolute, focused calm",
                    "Positioned off-center with poised posture",
                    "Vaulted stone Great Hall with tall arches and shadowed oak tables",
                    "Medium-wide eye-level view",
                    "Crisp lantern highlights and deep ink crosshatching",
                    caption_en="Alice walks through the stone Great Hall",
                ),
                provider="fake", model="gpt-5-mini", usage=usage,
            )

    fake_llm = _StyleSwitchLLM()
    settings = AppSettings(
        storage=StorageSettings(data_root=str(tmp_path / "data")),
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.openai.com/v1",
            api_key="fake-style-key",
            model="gpt-5-mini",
            staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
    )
    app = build_application(
        settings=settings, llm_client=fake_llm, content_plan_profile="content-plan-v3"
    )
    try:
        fake_epub = tmp_path / f"{book_id}.epub"
        fake_epub.write_bytes(b"PK\x03\x04style-switch-epub")
        chapters_raw = (
            ("ch1", "Chapter 1", f"{book_id}:b1", b1_text),
            ("ch2", "Chapter 2", f"{book_id}:b2", b2_text),
            ("ch3", "Chapter 3", f"{book_id}:b3", b3_text),
        )
        doc = CanonicalDocument(
            id=book_id,
            metadata=BookMetadata(title="Style Switch Novel"),
            source_language="en",
            target_language="ru",
            sections=tuple(
                DocumentSection(
                    id=f"{book_id}-{cid}",
                    document_id=book_id,
                    title=title,
                    order=idx,
                    source_resource_path=f"Text/{cid}.xhtml",
                    blocks=(
                        DocumentBlock(
                            id=bid,
                            section_id=f"{book_id}-{cid}",
                            type=BlockType.PARAGRAPH,
                            order=0,
                            text=txt,
                            source_reference=SourceReference(f"Text/{cid}.xhtml", "p[0]"),
                            support_status=SupportStatus.SUPPORTED,
                        ),
                    ),
                )
                for idx, (cid, title, bid, txt) in enumerate(chapters_raw)
            ),
        )
        book = BookRecord(
            id=book_id,
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.IMPORTED,
            source_epub_path=str(fake_epub),
            created_at=datetime(2026, 12, 27, tzinfo=UTC),
        )
        with app.unit_of_work.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            app.book_conditions.create(tx, book, app.runtime_settings.revision)

        asyncio.run(app.analysis.start(book_id))
        asyncio.run(drain_tasks(app))

        # 1. Run generation 1 in monochrome_ink.
        app.illustrations.save_settings(
            book_id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                style=ILLUSTRATION_STYLE_MONOCHROME_INK,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        gen1 = asyncio.run(app.illustrations.prepare(book_id, expected_revision=1)).active_generation_id
        assert gen1 is not None
        asyncio.run(drain_tasks(app))

        extract_calls_after_gen1 = sum(
            1 for r in fake_llm.requests if r.kind is LLMResponseKind.ILLUSTRATION_EXTRACT
        )
        alias_calls_after_gen1 = sum(
            1 for r in fake_llm.requests if r.kind is LLMResponseKind.ILLUSTRATION_ALIAS
        )
        assert extract_calls_after_gen1 >= 1

        ch3_mono = app.illustrations.get(book_id, section_id=f"{book_id}-ch3").selected_chapter
        assert ch3_mono is not None and ch3_mono.state == "ready"
        mono_prompt = ch3_mono.moments[0].prompt_en
        assert MONOCHROME_INK_DIRECTIVE in mono_prompt
        assert find_monochrome_color_word(mono_prompt) is None
        assert "heavy dark woven cloak" in mono_prompt  # rewritten from emerald-green cloak in DESIGN
        assert "wool scarf" in mono_prompt  # stripped from crimson wool scarf in _resolve_anchored_appearance
        assert "pointed furry ears" not in mono_prompt  # untagged cat-era fact blocked across form boundary
        assert "flushed cheeks" not in mono_prompt  # ch2 face state_change did not leak into ch3
        assert "mud-splattered" not in mono_prompt  # ch1 surface state_change did not leak into ch3

        # Verify v2 PROMPT received full scene context + event_ru + style.
        ch3_mono_prompt_in = next(
            p for p in fake_llm.prompt_inputs if p["style"] == ILLUSTRATION_STYLE_MONOCHROME_INK and "Большой зал" in p.get("scene_location_ru", "")
        )
        assert ch3_mono_prompt_in["scene_location_ru"] == "Большой зал Хогвартса"
        assert ch3_mono_prompt_in["scene_summary"] == "Профессор пересекает Большой зал вечером."
        assert ch3_mono_prompt_in["event_ru"] == "Профессор уверенно пересекает Большой зал."

        # 2. Switch style to ink_watercolor -> revokes gen1, increments revision, reuses EXTRACT & ALIAS!
        rev2 = app.illustrations.save_settings(
            book_id,
            expected_revision=1,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                style=ILLUSTRATION_STYLE_INK_WATERCOLOR,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        assert rev2.revision == 2
        with app.unit_of_work.read_transaction() as tx:
            old_gen = tx.illustrations.get_generation(book_id, gen1)
            assert old_gen is not None and old_gen.state is IllustrationGenerationState.REVOKED
            assert old_gen.reason_code == IllustrationReasonCode.SETTINGS_CHANGED.value

        gen2 = asyncio.run(app.illustrations.prepare(book_id, expected_revision=2)).active_generation_id
        assert gen2 is not None and gen2 != gen1
        asyncio.run(drain_tasks(app))

        extract_calls_after_gen2 = sum(
            1 for r in fake_llm.requests if r.kind is LLMResponseKind.ILLUSTRATION_EXTRACT
        )
        alias_calls_after_gen2 = sum(
            1 for r in fake_llm.requests if r.kind is LLMResponseKind.ILLUSTRATION_ALIAS
        )
        assert extract_calls_after_gen2 == extract_calls_after_gen1
        assert alias_calls_after_gen2 == alias_calls_after_gen1

        ch3_wc = app.illustrations.get(book_id, section_id=f"{book_id}-ch3").selected_chapter
        assert ch3_wc is not None and ch3_wc.state == "ready"
        wc_prompt = ch3_wc.moments[0].prompt_en
        assert INK_WATERCOLOR_DIRECTIVE in wc_prompt
        assert "emerald-green cloak" in wc_prompt  # preserved verbatim from EXTRACT -> DESIGN
        assert "crimson wool scarf" in wc_prompt  # preserved verbatim in _resolve_anchored_appearance
        assert "amber" in wc_prompt and "golden" in wc_prompt
        assert "pointed furry ears" not in wc_prompt
        assert "flushed cheeks" not in wc_prompt
        assert "mud-splattered" not in wc_prompt

        ch3_wc_prompt_in = next(
            p for p in fake_llm.prompt_inputs if p["style"] == ILLUSTRATION_STYLE_INK_WATERCOLOR and "Большой зал" in p.get("scene_location_ru", "")
        )
        assert ch3_wc_prompt_in["scene_location_ru"] == "Большой зал Хогвартса"
        assert ch3_wc_prompt_in["scene_summary"] == "Профессор пересекает Большой зал вечером."
        assert ch3_wc_prompt_in["event_ru"] == "Профессор уверенно пересекает Большой зал."

        # 3. Switch back to monochrome_ink -> full reuse with zero additional LLM calls!
        calls_before_gen3 = len(fake_llm.requests)
        app.illustrations.save_settings(
            book_id,
            expected_revision=2,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                style=ILLUSTRATION_STYLE_MONOCHROME_INK,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        gen3 = asyncio.run(app.illustrations.prepare(book_id, expected_revision=3)).active_generation_id
        assert gen3 is not None and gen3 not in {gen1, gen2}
        asyncio.run(drain_tasks(app))
        assert len(fake_llm.requests) == calls_before_gen3
        ch3_mono_reused = app.illustrations.get(book_id, section_id=f"{book_id}-ch3").selected_chapter
        assert ch3_mono_reused is not None and ch3_mono_reused.state == "ready"
        assert MONOCHROME_INK_DIRECTIVE in ch3_mono_reused.moments[0].prompt_en
    finally:
        asyncio.run(app.aclose())
