"""Unit tests for `cli status`, `BookProgress.total_blocks`, `glossary list` policy_summary, and `--english-help` CLI help."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from linguary.application.book_overview import book_overview, book_result
from linguary.application.glossary_review import GlossaryReview, GlossaryReviewItem
from linguary.application.ports.persistence import BookRecord
from linguary.cli import app as cli_app
from linguary.domain import (
    BlockTreatment,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    GlossarySnapshot,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    SourceReference,
    TermConcept,
    TermStatus,
    TermVariant,
    TreatmentPlan,
    TreatmentPlanItem,
)
from linguary.web.schemas import BookDetailResponse, BookResultResponse


def _make_document(book_id: str, section_sizes: tuple[int, ...]) -> CanonicalDocument:
    sections: list[DocumentSection] = []
    for sec_idx, count in enumerate(section_sizes, start=1):
        sec_id = f"sec-{sec_idx}"
        blocks = tuple(
            DocumentBlock.create(
                document_id=book_id,
                section_id=sec_id,
                type=BlockType.PARAGRAPH,
                order=order,
                text=f"Paragraph {sec_idx}.{order} text.",
                source_reference=SourceReference(f"ch{sec_idx}.xhtml", f"/body/p[{order + 1}]"),
            )
            for order in range(count)
        )
        sections.append(
            DocumentSection(
                id=sec_id,
                document_id=book_id,
                title=f"Chapter {sec_idx}",
                order=sec_idx - 1,
                source_resource_path=f"ch{sec_idx}.xhtml",
                blocks=blocks,
            )
        )
    return CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Observability Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=tuple(sections),
    )


def _make_analysis(book_id: str, section: DocumentSection) -> ChapterAnalysis:
    return ChapterAnalysis(
        id=f"an-{book_id}-{section.id}",
        section_id=section.id,
        coverage_status=CoverageStatus.COMPLETE,
        chapter_summary="Summary.",
        translation_instructions="Keep style.",
        treatment_plan=TreatmentPlan(
            section_id=section.id,
            items=tuple(
                TreatmentPlanItem(block_id=block.id, treatment=BlockTreatment.TRANSLATE)
                for block in section.ordered_blocks
            ),
        ),
    )


class _StubWork:
    def __init__(
        self,
        *,
        conditions_payload: dict | None = None,
        run_binding: dict | None = None,
    ) -> None:
        self._conditions = (
            None
            if conditions_payload is None
            else SimpleNamespace(
                id="cond-1",
                revision=1,
                payload=conditions_payload,
                reproducibility="reproducible",
                pronunciation_help_enabled=bool(
                    conditions_payload.get("pronunciation_help_enabled", False)
                ),
                pronunciation_variant=conditions_payload.get("pronunciation_variant"),
            )
        )
        self._run_binding = run_binding

    def latest_conditions(self, _book_id: str):
        return self._conditions

    def get_binding(self, kind: str, _target_id: str):
        if kind == "run":
            return self._run_binding
        return None

    def list_roots(self, _book_id: str, *, run_id: str | None = None):
        return ()

    def is_book_paused(self, _book_id: str) -> bool:
        return False

    def list_reviews(self, _book_id: str):
        return ()

    def list_quality_reviews(self, _book_id: str):
        return ()

    def list_review_findings(self, _review_id: str):
        return ()


class _StubUoW:
    def __init__(
        self,
        *,
        book: BookRecord,
        document: CanonicalDocument | None,
        analyses: tuple[ChapterAnalysis, ...] = (),
        run: ProcessingRun | None = None,
        work: _StubWork | None = None,
    ) -> None:
        self._book = book
        self._document = document
        self._analyses = analyses
        self._run = run
        self._work = work or _StubWork()

    @contextmanager
    def read_transaction(self):
        yield SimpleNamespace(
            books=SimpleNamespace(get=lambda bid: self._book if bid == self._book.id else None),
            documents=SimpleNamespace(
                get=lambda _bid: self._document,
                import_warnings=lambda _bid: (),
            ),
            analyses=SimpleNamespace(list_for_book=lambda _bid: self._analyses),
            tasks=SimpleNamespace(list_for_book=lambda _bid: ()),
            runs=SimpleNamespace(active_for_book=lambda _bid: self._run),
            results=SimpleNamespace(
                count_for_run=lambda _rid: 0,
                block_ids_for_run=lambda _rid: (),
                list_for_run=lambda _rid: (),
                count_warnings_for_run=lambda _rid: 0,
            ),
            llm_calls=SimpleNamespace(list_for_book=lambda _bid: ()),
            work=self._work,
        )

    @contextmanager
    def transaction(self):
        with self.read_transaction() as tx:
            yield tx


def _make_book(book_id: str, status: BookStatus) -> BookRecord:
    return BookRecord(
        id=book_id,
        metadata=BookMetadata(title="Observability Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        status=status,
        source_epub_path="/tmp/observability.epub",
        created_at=datetime.now(UTC),
    )


def test_status_during_analyzing_shows_configured_correction_mode_and_total_blocks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    book = _make_book("book-an", BookStatus.ANALYZING)
    doc = _make_document("book-an", (40, 60))
    analysis_ch1 = _make_analysis("book-an", doc.ordered_sections[0])
    uow = _StubUoW(
        book=book,
        document=doc,
        analyses=(analysis_ch1,),
        run=None,
        work=_StubWork(
            conditions_payload={
                "reader_level": "a2",
                "english_help": False,
                "checks": {"correction_mode": "flagged_only"},
            }
        ),
    )

    overview = book_overview(uow, "book-an", configured_correction_mode="full")  # type: ignore[arg-type]
    assert overview.progress.total_blocks == 100
    assert overview.progress.planned_blocks == 40
    assert overview.correction_mode == "flagged_only"
    assert overview.correction_mode_source == "conditions"
    assert overview.correction_skipped_reason is None

    # Fallback to configured_correction_mode when conditions has no checks.correction_mode
    uow_configured = _StubUoW(
        book=book,
        document=doc,
        analyses=(analysis_ch1,),
        run=None,
        work=_StubWork(conditions_payload={"reader_level": "a2", "english_help": False}),
    )
    overview_configured = book_overview(
        uow_configured,  # type: ignore[arg-type]
        "book-an",
        configured_correction_mode="flagged_only",
    )
    assert overview_configured.correction_mode == "flagged_only"
    assert overview_configured.correction_mode_source == "configured"

    class _StubApp:
        unit_of_work = uow
        settings = SimpleNamespace(checks=SimpleNamespace(correction_mode="full"))

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli_app, "_application", lambda _args: _StubApp())

    parser = cli_app._parser()
    assert cli_app._status(parser.parse_args(["status", "book-an"])) == 0
    text_out = capsys.readouterr().out
    assert "Correction mode: flagged_only (configured)" in text_out
    assert "Correction mode: full" not in text_out
    assert "Blocks: 0/100 (analyzed: 40/100, 0%)" in text_out

    assert cli_app._status(parser.parse_args(["status", "book-an", "--json"])) == 0
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["blocks"]["total"] == 100
    assert json_out["blocks"]["planned"] == 40
    assert json_out["correction_mode"] == "flagged_only"
    assert json_out["correction_mode_source"] == "conditions"
    assert "correction_skipped_reason" not in json_out


def test_status_handles_missing_document_and_none_correction_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    book = _make_book("book-imp", BookStatus.IMPORTING)
    uow = _StubUoW(book=book, document=None, analyses=(), run=None, work=_StubWork())

    overview = book_overview(uow, "book-imp")  # type: ignore[arg-type]
    assert overview.progress.total_blocks == 0
    assert overview.progress.planned_blocks == 0
    assert overview.correction_mode is None
    assert overview.correction_mode_source is None
    assert overview.correction_skipped_reason is None

    result = book_result(uow, "book-imp", include_chapters=False)  # type: ignore[arg-type]
    assert result.correction_mode is None
    assert result.correction_mode_source is None
    assert result.correction_skipped_reason is None

    detail_resp = BookDetailResponse.of_overview(overview)
    assert detail_resp.correction_mode is None
    assert detail_resp.correction_mode_source is None
    assert detail_resp.correction_skipped_reason is None
    assert detail_resp.progress.total_blocks == 0

    result_resp = BookResultResponse.of_result(result)
    assert result_resp.correction_mode is None
    assert result_resp.correction_mode_source is None
    assert result_resp.correction_skipped_reason is None

    class _StubApp:
        unit_of_work = uow

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli_app, "_application", lambda _args: _StubApp())
    parser = cli_app._parser()

    assert cli_app._status(parser.parse_args(["status", "book-imp"])) == 0
    text_out = capsys.readouterr().out
    assert "Correction mode: pending" in text_out

    assert cli_app._status(parser.parse_args(["status", "book-imp", "--json"])) == 0
    json_out = json.loads(capsys.readouterr().out)
    assert "correction_mode" not in json_out
    assert "correction_mode_source" not in json_out
    assert json_out["blocks"]["total"] == 0


def test_status_shows_skipped_english_help_correction_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    book = _make_book("book-eh", BookStatus.PROCESSING)
    doc = _make_document("book-eh", (10,))
    analysis = _make_analysis("book-eh", doc.ordered_sections[0])
    run = ProcessingRun(
        id="run-eh",
        book_id="book-eh",
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="fake-m"),
    )
    uow = _StubUoW(
        book=book,
        document=doc,
        analyses=(analysis,),
        run=run,
        work=_StubWork(
            conditions_payload={"reader_level": "a2", "english_help": True},
            run_binding={
                "payload_json": {
                    "correction_mode": "off",
                    "configured_correction_mode": "flagged_only",
                    "correction_skipped_reason": "english_help_unsupported",
                }
            },
        ),
    )

    overview = book_overview(uow, "book-eh", configured_correction_mode="flagged_only")  # type: ignore[arg-type]
    assert overview.correction_mode == "off"
    assert overview.correction_mode_source == "run"
    assert overview.correction_skipped_reason == "english_help_unsupported"

    detail_resp = BookDetailResponse.of_overview(overview)
    assert detail_resp.correction_mode == "off"
    assert detail_resp.correction_mode_source == "run"
    assert detail_resp.correction_skipped_reason == "english_help_unsupported"

    result = book_result(uow, "book-eh", include_chapters=False)  # type: ignore[arg-type]
    result_resp = BookResultResponse.of_result(result)
    assert result_resp.correction_mode == "off"
    assert result_resp.correction_mode_source == "run"
    assert result_resp.correction_skipped_reason == "english_help_unsupported"

    class _StubApp:
        unit_of_work = uow
        settings = SimpleNamespace(checks=SimpleNamespace(correction_mode="flagged_only"))

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli_app, "_application", lambda _args: _StubApp())
    parser = cli_app._parser()

    assert cli_app._status(parser.parse_args(["status", "book-eh"])) == 0
    text_out = capsys.readouterr().out
    assert "Correction mode: off (skipped: english_help)" in text_out

    assert cli_app._status(parser.parse_args(["status", "book-eh", "--json"])) == 0
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["correction_mode"] == "off"
    assert json_out["correction_mode_source"] == "run"
    assert json_out["correction_skipped_reason"] == "english_help_unsupported"


def test_glossary_list_keeps_existing_summary_and_adds_policy_summary(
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
                decision=decided_concept,
                exempt_type_review=False,
            ),
            GlossaryReviewItem(
                concept_id="c-auto",
                source_text="Harry",
                type=ConceptType.PERSON,
                suggested_translation="Гарри",
                confidence=0.98,
                model_flagged_review=False,
                has_translation_conflict=False,
                requires_review=False,
                is_frequent=True,
                mention_count=10,
                chapter_count=2,
                decision=None,
                exempt_type_review=True,
            ),
            GlossaryReviewItem(
                concept_id="c-await",
                source_text="Diagon Alley",
                type=ConceptType.PLACE,
                suggested_translation="Косой переулок",
                confidence=0.75,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=True,
                decision=None,
                exempt_type_review=False,
            ),
            GlossaryReviewItem(
                concept_id="c-sugg",
                source_text="cauldron",
                type=ConceptType.TERM,
                suggested_translation="котёл",
                confidence=0.92,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=False,
                is_frequent=False,
                decision=None,
                exempt_type_review=False,
            ),
        ),
    )

    assert review.policy_summary_counts() == {
        "total_items": 4,
        "approved_explicit": 1,
        "auto_approved_by_policy": 1,
        "awaiting_decision": 1,
        "model_flagged_review": 2,
    }

    class _StubApp:
        approve_glossary = SimpleNamespace(review=lambda _bid: review)

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli_app, "_application", lambda _args: _StubApp())
    parser = cli_app._parser()

    assert cli_app._glossary_list(parser.parse_args(["glossary", "list", "book-gl", "--json"])) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"] == {
        "decided": 1,
        "auto_mandatory": 1,
        "awaiting_review": 1,
        "suggested": 1,
    }
    assert payload["policy_summary"] == {
        "total_items": 4,
        "approved_explicit": 1,
        "auto_approved_by_policy": 1,
        "awaiting_decision": 1,
        "model_flagged_review": 2,
    }

    assert cli_app._glossary_list(parser.parse_args(["glossary", "list", "book-gl"])) == 0
    text_out = capsys.readouterr().out
    assert "auto_mandatory: 1" in text_out
    assert "approved_explicit=1" in text_out
    assert "auto_approved_by_policy=1" in text_out
    assert "model_flagged_review=2 (pending=1, suggested=1, decided=0)" in text_out


def test_glossary_list_model_flagged_breakdown_partitions_all_statuses(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    decided_flagged_1 = TermConcept(
        id="c-dec-1",
        book_id="book-gl2",
        type=ConceptType.PLACE,
        canonical_source_text="Gringotts",
        status=TermStatus.APPROVED,
        variants=(
            TermVariant(
                concept_id="c-dec-1",
                language="ru",
                text="Гринготтс",
                status=TermStatus.APPROVED,
            ),
        ),
    )
    decided_flagged_2 = TermConcept(
        id="c-dec-2",
        book_id="book-gl2",
        type=ConceptType.TERM,
        canonical_source_text="Quidditch",
        status=TermStatus.LOCKED,
        variants=(
            TermVariant(
                concept_id="c-dec-2",
                language="ru",
                text="Квиддич",
                status=TermStatus.LOCKED,
            ),
        ),
    )
    review = GlossaryReview(
        book_id="book-gl2",
        book_status=BookStatus.GLOSSARY_REVIEW,
        items=(
            GlossaryReviewItem(
                concept_id="c-dec-1",
                source_text="Gringotts",
                type=ConceptType.PLACE,
                suggested_translation="Гринготтс",
                confidence=0.8,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=True,
                decision=decided_flagged_1,
            ),
            GlossaryReviewItem(
                concept_id="c-dec-2",
                source_text="Quidditch",
                type=ConceptType.TERM,
                suggested_translation="Квиддич",
                confidence=0.82,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=True,
                decision=decided_flagged_2,
            ),
            GlossaryReviewItem(
                concept_id="c-pending",
                source_text="Diagon Alley",
                type=ConceptType.PLACE,
                suggested_translation="Косой переулок",
                confidence=0.7,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=True,
                decision=None,
            ),
            GlossaryReviewItem(
                concept_id="c-suggested",
                source_text="cauldron",
                type=ConceptType.TERM,
                suggested_translation="котёл",
                confidence=0.91,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=False,
                is_frequent=False,
                decision=None,
            ),
            GlossaryReviewItem(
                concept_id="c-auto-flagged",
                source_text="Harry",
                type=ConceptType.PERSON,
                suggested_translation="Гарри",
                confidence=0.95,
                model_flagged_review=True,
                has_translation_conflict=False,
                requires_review=False,
                is_frequent=True,
                mention_count=8,
                chapter_count=2,
                decision=None,
                exempt_type_review=True,
            ),
            GlossaryReviewItem(
                concept_id="c-unflagged",
                source_text="owl",
                type=ConceptType.TERM,
                suggested_translation="сова",
                confidence=0.99,
                model_flagged_review=False,
                has_translation_conflict=False,
                requires_review=False,
                is_frequent=False,
                decision=None,
            ),
        ),
    )

    assert review.policy_summary_counts() == {
        "total_items": 6,
        "approved_explicit": 2,
        "auto_approved_by_policy": 1,
        "awaiting_decision": 1,
        "model_flagged_review": 5,
    }

    class _StubApp:
        approve_glossary = SimpleNamespace(review=lambda _bid: review)

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(cli_app, "_application", lambda _args: _StubApp())
    parser = cli_app._parser()

    assert cli_app._glossary_list(parser.parse_args(["glossary", "list", "book-gl2"])) == 0
    text_out = capsys.readouterr().out
    assert (
        "model_flagged_review=5 (pending=1, suggested=1, decided=2, auto_mandatory=1)"
        in text_out
    )

    # Filtering with --pending-only still reports the full-book breakdown matching policy_summary.
    assert (
        cli_app._glossary_list(
            parser.parse_args(["glossary", "list", "book-gl2", "--pending-only"])
        )
        == 0
    )
    filtered_out = capsys.readouterr().out
    assert (
        "model_flagged_review=5 (pending=1, suggested=1, decided=2, auto_mandatory=1)"
        in filtered_out
    )

    # JSON policy_summary keys remain strictly unchanged.
    assert (
        cli_app._glossary_list(parser.parse_args(["glossary", "list", "book-gl2", "--json"]))
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["policy_summary"] == {
        "total_items": 6,
        "approved_explicit": 2,
        "auto_approved_by_policy": 1,
        "awaiting_decision": 1,
        "model_flagged_review": 5,
    }


def test_analyze_cli_english_help_description_states_no_translation() -> None:
    parser = cli_app._parser()
    subparsers_actions = [
        action
        for action in parser._actions
        if getattr(action, "choices", None) and "analyze" in action.choices
    ]
    assert subparsers_actions
    analyze_parser = subparsers_actions[0].choices["analyze"]
    help_text = " ".join(analyze_parser.format_help().split())
    assert "--english-help" in help_text
    assert "disables Russian paragraph and poem translations" in help_text
