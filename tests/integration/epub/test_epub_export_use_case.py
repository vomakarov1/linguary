"""Book export use case: modes, readiness, and external validation (P2.T5)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from conftest import FIXTURE_DIRECTORY

from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.epub import (
    EbookLibEpubReader,
    EpubExportWriter,
    FilesystemEpubResourceStore,
)
from linguary.application.layout.book import (
    BookLayout,
    build_book_layout,
    build_layout_inputs,
)
from linguary.application.ports.epub import EpubWriteRequest, ExportedBook
from linguary.application.ports.export_validation import (
    ExportIssueSeverity,
    ExportValidationIssue,
    ExportValidationReport,
    ExportValidationRequest,
)
from linguary.application.ports.persistence import ExportValidationStatus
from linguary.application.context_builder import textual_blocks
from linguary.application.use_cases.export_book import (
    ExportBook,
    ExportBookCommand,
    ExportBookError,
    ExportMode,
    ExportValidationRejectedError,
)
from linguary.application.use_cases.import_book import ImportBook, ImportBookCommand
from linguary.domain import (
    BeforeYouReadEntry,
    BookStatus,
    BlockProcessingResult,
    BlockTreatment,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    ErrorType,
    GlossaryCandidate,
    GlossarySnapshot,
    LanguageNote,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    ProcessingTask,
    TaskError,
    TaskStatus,
    TaskType,
    TermConcept,
    TermStatus,
    TermVariant,
    TreatmentPlan,
)
from linguary.domain.content_plan import ContentEvidence, ContentPlan, ContextFact, SourceAnchor

BOOK_ID = "book-1"


@dataclass(frozen=True, slots=True)
class FakeValidator:
    """External validator with a predetermined response."""

    report: ExportValidationReport

    def validate(self, request: ExportValidationRequest) -> ExportValidationReport:
        """Returns the prepared report regardless of book contents."""
        return replace(self.report, report_path=request.report_path)


class RecordingWriter:
    """Writer double: keeps the export request and does not assemble an EPUB."""

    def __init__(self) -> None:
        self.request: EpubWriteRequest | None = None

    def write(self, request: EpubWriteRequest) -> ExportedBook:
        """Records `request` and reports its target path as the assembled file."""
        self.request = request
        return ExportedBook(path=request.target_path)


@pytest.fixture
def imported(unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path) -> str:
    """Imported fixture book in the test repository."""
    ImportBook(
        unit_of_work=unit_of_work,
        reader=EbookLibEpubReader(),
        resource_store=FilesystemEpubResourceStore(root=tmp_path / "storage"),
    )(
        ImportBookCommand(
            book_id=BOOK_ID,
            source_epub_path=str(FIXTURE_DIRECTORY / "synthetic_story.epub"),
            target_language="ru",
        )
    )
    return BOOK_ID


def export(
    unit_of_work: SqlAlchemyUnitOfWork,
    *,
    validator: FakeValidator | None = None,
    writer: RecordingWriter | None = None,
) -> ExportBook:
    """Export use case configured for the test store."""
    return ExportBook(
        unit_of_work=unit_of_work,
        writer=writer if writer is not None else EpubExportWriter(),
        validator=validator,
    )


def command(tmp_path: Path, **overrides: object) -> ExportBookCommand:
    """Export command to a file within test directory."""
    arguments: dict[str, object] = {
        "book_id": BOOK_ID,
        "target_path": str(tmp_path / "export" / "book.epub"),
    }
    arguments.update(overrides)
    return ExportBookCommand(**arguments)  # type: ignore[arg-type]


def make_ready(
    unit_of_work: SqlAlchemyUnitOfWork,
    *,
    status: BookStatus = BookStatus.READY_TO_EXPORT,
    with_run: bool = True,
    tasks: tuple[ProcessingTask, ...] = (),
) -> None:
    """Brings the book to a state where full export is available."""
    with unit_of_work.transaction() as transaction:
        book = transaction.books.get(BOOK_ID)
        assert book is not None
        transaction.books.save(replace(book, status=status))
        if with_run:
            transaction.runs.add(
                ProcessingRun(
                    id="run-1",
                    book_id=BOOK_ID,
                    status=ProcessingRunStatus.ACTIVE,
                    glossary_snapshot=GlossarySnapshot(),
                    llm_settings_snapshot=LLMSettingsSnapshot(
                        provider="fake", model="fake-1"
                    ),
                )
            )
            document = transaction.documents.get(BOOK_ID)
            transaction.results.replace_results('run-1', [
                BlockProcessingResult(block.id, BlockTreatment.READ_AS_IS)
                for section in document.sections for block in textual_blocks(section)
            ])
        for task in tasks:
            transaction.tasks.add(task)


def status_of(unit_of_work: SqlAlchemyUnitOfWork) -> tuple[BookStatus, object]:
    """Book status and the outcome of its latest external validation."""
    with unit_of_work.transaction() as transaction:
        book = transaction.books.get(BOOK_ID)
        assert book is not None
        return book.status, book.export_validation_status


def test_structure_only_export_needs_no_processing_results(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """Technical `import -> export` cycle succeeds without LLM and without processing."""
    result = export(unit_of_work)(
        command(tmp_path, mode=ExportMode.STRUCTURE_ONLY)
    )

    assert Path(result.path).is_file()
    assert result.validation_status is ExportValidationStatus.NOT_VALIDATED
    assert status_of(unit_of_work) == (BookStatus.IMPORTED, None)


def test_full_export_is_rejected_before_processing_is_finished(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """Full export is unavailable for a book that is still being processed."""
    make_ready(unit_of_work, status=BookStatus.PROCESSING)

    with pytest.raises(ExportBookError, match="обработка ещё не завершена"):
        export(unit_of_work)(command(tmp_path))


def test_full_export_is_rejected_while_mandatory_tasks_are_unfinished(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """Unfinished mandatory tasks block full export (PRD § 20)."""
    make_ready(
        unit_of_work,
        tasks=(
            ProcessingTask(
                id="task-1",
                book_id=BOOK_ID,
                task_type=TaskType.ANALYZE_CHAPTER,
                scope_id="section-1",
                status=TaskStatus.FAILED,
                attempts=1,
                last_error=TaskError(
                    type=ErrorType.TRANSIENT, message="Провайдер недоступен"
                ),
            ),
        ),
    )

    with pytest.raises(ExportBookError, match="незавершённые обязательные задачи"):
        export(unit_of_work)(command(tmp_path))


def test_finished_export_task_does_not_block_a_repeated_export(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """The export task itself does not block export."""
    make_ready(
        unit_of_work,
        tasks=(
            ProcessingTask(
                id="task-1",
                book_id=BOOK_ID,
                task_type=TaskType.EXPORT_BOOK,
                status=TaskStatus.RUNNING,
                attempts=1,
            ),
        ),
    )

    result = export(unit_of_work)(command(tmp_path))

    assert Path(result.path).is_file()


def test_successful_full_export_completes_the_book(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """Successful export transitions the book to completed state (ALG-06)."""
    make_ready(unit_of_work)

    result = export(unit_of_work)(command(tmp_path))

    assert result.mode is ExportMode.FULL
    assert status_of(unit_of_work) == (
        BookStatus.COMPLETED,
        ExportValidationStatus.NOT_VALIDATED,
    )


def test_unavailable_validator_leaves_the_book_unchecked(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """Unavailable EPUBCheck does not fail export: the book is marked unvalidated."""
    make_ready(unit_of_work)
    validator = FakeValidator(
        ExportValidationReport(available=False, unavailable_reason="Java не найдена")
    )

    result = export(unit_of_work, validator=validator)(command(tmp_path))

    assert result.validation_status is ExportValidationStatus.NOT_VALIDATED
    assert status_of(unit_of_work) == (
        BookStatus.COMPLETED,
        ExportValidationStatus.NOT_VALIDATED,
    )


def test_clean_validator_report_marks_the_book_as_checked(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """Available validator with no issues grants the book a passed status."""
    make_ready(unit_of_work)
    validator = FakeValidator(ExportValidationReport(available=True))

    result = export(unit_of_work, validator=validator)(
        command(tmp_path, validation_report_path=str(tmp_path / "report.json"))
    )

    assert result.validation_status is ExportValidationStatus.PASSED
    assert result.validation_report_path == str(tmp_path / "report.json")
    assert status_of(unit_of_work) == (
        BookStatus.COMPLETED,
        ExportValidationStatus.PASSED,
    )


def test_validator_warnings_do_not_block_the_export(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """External validation warnings do not block export (PRD § 20)."""
    make_ready(unit_of_work)
    validator = FakeValidator(
        ExportValidationReport(
            available=True,
            issues=(
                ExportValidationIssue(
                    severity=ExportIssueSeverity.WARNING,
                    message="Обложка книги не объявлена",
                ),
            ),
        )
    )

    result = export(unit_of_work, validator=validator)(command(tmp_path))

    assert result.validation_status is ExportValidationStatus.PASSED


def test_strict_mode_turns_warnings_into_a_failed_export(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """In strict mode, a warning marks validation as failed."""
    make_ready(unit_of_work)
    validator = FakeValidator(
        ExportValidationReport(
            available=True,
            issues=(
                ExportValidationIssue(
                    severity=ExportIssueSeverity.WARNING,
                    message="Обложка книги не объявлена",
                ),
            ),
        )
    )

    with pytest.raises(ExportValidationRejectedError):
        export(unit_of_work, validator=validator)(
            command(tmp_path, strict_validation=True)
        )


def test_validator_errors_reject_the_export(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """External validation errors reject export and record failed status."""
    make_ready(unit_of_work)
    validator = FakeValidator(
        ExportValidationReport(
            available=True,
            issues=(
                ExportValidationIssue(
                    severity=ExportIssueSeverity.ERROR,
                    message="RSC-005: несоответствие схеме",
                ),
            ),
        )
    )

    with pytest.raises(ExportValidationRejectedError, match="RSC-005"):
        export(unit_of_work, validator=validator)(command(tmp_path))

    assert status_of(unit_of_work) == (
        BookStatus.READY_TO_EXPORT,
        ExportValidationStatus.FAILED,
    )


def test_export_of_an_unknown_book_is_rejected(
    unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """Export of a book absent from the repository is rejected."""
    with pytest.raises(ExportBookError, match="нет в хранилище"):
        export(unit_of_work)(command(tmp_path))


def test_export_rejects_missing_or_stale_v2_evidence():
    from types import SimpleNamespace
    from linguary.application.use_cases.export_book import _validate_content_plans
    from linguary.application.retry_policy import ResultValidationError
    from linguary.domain import BlockProcessingResult, BlockTreatment
    from linguary.domain.content_plan import ContentPlan, ContentEvidence
    p = ContentPlan()
    document = SimpleNamespace(blocks=lambda: (SimpleNamespace(id='b', section_id='s'),), sections=(SimpleNamespace(id='s', is_notes_only=False),))
    analysis = SimpleNamespace(section_id='s', content_plan=p, before_you_read=(), treatment_plan=SimpleNamespace(items=(SimpleNamespace(block_id='b', treatment=BlockTreatment.READ_AS_IS), SimpleNamespace(block_id='missing', treatment=BlockTreatment.READ_AS_IS))))
    result = BlockProcessingResult('b', BlockTreatment.READ_AS_IS)
    for value in (None, ContentEvidence('0' * 64)):
        with pytest.raises(ResultValidationError):
            _validate_content_plans(document, (analysis,), (replace(result, content_evidence=value),))
    valid = replace(result, content_evidence=ContentEvidence(p.sha256))
    with pytest.raises(ResultValidationError):
        _validate_content_plans(document, (analysis,), (valid,))
    analysis.treatment_plan = SimpleNamespace(items=analysis.treatment_plan.items[:1])
    _validate_content_plans(document, (analysis,), (valid,))


@pytest.mark.asyncio
async def test_export_book_sequence_returns_active_task_without_rechecking_readiness(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork
) -> None:
    from linguary.application.use_cases.export_book import ExportBookSequence

    active_task = ProcessingTask(
        id="export-task-active",
        book_id=BOOK_ID,
        task_type=TaskType.EXPORT_BOOK,
        status=TaskStatus.RUNNING,
        attempts=1,
    )
    with unit_of_work.transaction() as transaction:
        transaction.tasks.add(active_task)

    ensure_ready_calls = 0

    class SpyExportBook:
        def ensure_ready(self, book_id: str) -> None:
            nonlocal ensure_ready_calls
            ensure_ready_calls += 1
            raise AssertionError("ensure_ready must not be called when export task is already active")

    class ForbiddenQueue:
        async def enqueue(self, identity):
            raise AssertionError("enqueue must not be called when export task is already active")

    sequence = ExportBookSequence(
        unit_of_work=unit_of_work,
        queue=ForbiddenQueue(),  # type: ignore[arg-type]
        export_book=SpyExportBook(),  # type: ignore[arg-type]
    )
    returned = await sequence.start(BOOK_ID)
    assert returned.id == active_task.id
    assert returned.status is TaskStatus.RUNNING
    assert ensure_ready_calls == 0


def test_export_book_reuses_validated_export_inputs_helper(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_ready(unit_of_work)
    exporter = export(unit_of_work)
    assert hasattr(exporter, "_load_validated_export_inputs")

    calls: list[str] = []
    original = exporter._load_validated_export_inputs

    def spy_load(transaction, book_id: str):
        calls.append(book_id)
        return original(transaction, book_id)

    monkeypatch.setattr(exporter, "_load_validated_export_inputs", spy_load)

    exporter.ensure_ready(BOOK_ID)
    assert calls == [BOOK_ID]

    exporter(command(tmp_path, mode=ExportMode.STRUCTURE_ONLY))
    assert calls == [BOOK_ID]

    exporter(command(tmp_path, mode=ExportMode.FULL))
    assert calls == [BOOK_ID, BOOK_ID]


def test_export_ensure_ready_and_downloadable_task_use_read_transaction(
    imported: str,
    engine,
    unit_of_work: SqlAlchemyUnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import event

    export_task = ProcessingTask(
        id="export-task-ok",
        book_id=BOOK_ID,
        task_type=TaskType.EXPORT_BOOK,
        status=TaskStatus.SUCCEEDED,
        attempts=1,
    )
    make_ready(
        unit_of_work,
        status=BookStatus.COMPLETED,
        tasks=(export_task,),
    )
    exporter = export(unit_of_work)

    tx_calls: list[str] = []
    original_tx = unit_of_work.transaction
    original_read_tx = unit_of_work.read_transaction

    def spy_transaction():
        tx_calls.append("write")
        return original_tx()

    def spy_read_transaction():
        tx_calls.append("read")
        return original_read_tx()

    monkeypatch.setattr(unit_of_work, "transaction", spy_transaction)
    monkeypatch.setattr(unit_of_work, "read_transaction", spy_read_transaction)

    executed_sql: list[str] = []

    def capture_sql(_conn, _cursor, statement: str, *_args) -> None:
        executed_sql.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", capture_sql)
    try:
        exporter.ensure_ready(BOOK_ID)
        downloaded = exporter.downloadable_task(BOOK_ID)
    finally:
        event.remove(engine, "before_cursor_execute", capture_sql)

    assert downloaded.id == export_task.id
    assert tx_calls == ["read", "read"]
    assert not any("BEGIN IMMEDIATE" in sql for sql in executed_sql)
    assert not any(sql.startswith(("INSERT", "UPDATE", "DELETE")) for sql in executed_sql)

    fallback_calls = 0

    class _LegacyUoWProxy:
        def transaction(self):
            nonlocal fallback_calls
            fallback_calls += 1
            return original_read_tx()

    legacy_exporter = ExportBook(
        unit_of_work=_LegacyUoWProxy(),  # type: ignore[arg-type]
        writer=EpubExportWriter(),
    )
    legacy_exporter.ensure_ready(BOOK_ID)
    assert legacy_exporter.downloadable_task(BOOK_ID).id == export_task.id
    assert fallback_calls == 2


@dataclass(frozen=True, slots=True)
class _OpeningLine:
    """Untranslated block whose text opens with a replica."""

    section: DocumentSection
    id: str
    start: int
    end: int
    quote: str


def _untranslated_opening_line(document: CanonicalDocument, translated_id: str) -> _OpeningLine:
    """First untranslated content block that opens with a quoted replica."""
    closers = {"“": "”", "‘": "’", "«": "»", '"': '"'}
    for section in document.ordered_sections:
        if document.is_front_matter(section) or section.is_notes_only:
            continue
        for block in textual_blocks(section):
            if block.id == translated_id:
                continue
            start = 0
            while start < len(block.text) and block.text[start].isspace():
                start += 1
            if start >= len(block.text):
                continue
            closer = closers.get(block.text[start])
            if closer is None:
                continue
            end = block.text.find(closer, start + 1)
            if end < 0:
                continue
            return _OpeningLine(section, block.id, start, end + 1, block.text[start : end + 1])
    raise AssertionError("в фикстуре нет непереведённого блока с открывающей репликой")


def _content_block(document: CanonicalDocument) -> tuple[DocumentSection, DocumentBlock]:
    """First textual block of a content chapter in the imported fixture."""
    for section in document.ordered_sections:
        if document.is_front_matter(section) or section.is_notes_only:
            continue
        for block in textual_blocks(section):
            if block.text.strip():
                return section, block
    raise AssertionError("в фикстуре нет текстового блока содержательной главы")


def _translated_result(block: DocumentBlock) -> BlockProcessingResult:
    """One full translation plus a language note, so the projection has help."""
    spans = block.segment_spans
    translations = tuple(f"перевод-{index}" for index in range(len(spans)))
    excerpt = block.text.strip().split()[0]
    return BlockProcessingResult(
        block.id,
        BlockTreatment.TRANSLATE,
        translated_text=" ".join(translations),
        language_notes=(LanguageNote("note-layout", block.id, excerpt, "Пояснение к фрагменту."),),
        segment_treatments=(BlockTreatment.TRANSLATE,) * len(spans),
        segment_translations=translations,
    )


def _store_reading_sources(
    unit_of_work: SqlAlchemyUnitOfWork, *, create_run: bool
) -> tuple[str, str]:
    """Store a translation, a note, a chapter analysis, and a glossary decision.

    The book status is left untouched. `create_run` opens the active run when
    the caller has not already made the book ready for full export.
    """
    with unit_of_work.transaction() as transaction:
        document = transaction.documents.get(BOOK_ID)
        assert document is not None
        section, block = _content_block(document)
        if create_run:
            transaction.runs.add(
                ProcessingRun(
                    id="run-1",
                    book_id=BOOK_ID,
                    status=ProcessingRunStatus.ACTIVE,
                    glossary_snapshot=GlossarySnapshot(),
                    llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="fake-1"),
                )
            )
            transaction.results.replace_results(
                "run-1",
                [
                    BlockProcessingResult(item.id, BlockTreatment.READ_AS_IS)
                    for chapter in document.sections
                    for item in textual_blocks(chapter)
                    if item.id != block.id
                ],
            )
        transaction.results.replace_results("run-1", [_translated_result(block)])
        analysis_id = "analysis-layout"
        transaction.analyses.save(
            BOOK_ID,
            ChapterAnalysis(
                id=analysis_id,
                section_id=section.id,
                coverage_status=CoverageStatus.INCOMPLETE,
                treatment_plan=TreatmentPlan(section.id),
                translation_instructions="Держи имена.",
                chapter_summary="Кратко.",
                glossary_candidates=(
                    GlossaryCandidate(
                        id="candidate-layout",
                        analysis_id=analysis_id,
                        source_text="Wren Calder",
                        type=ConceptType.PERSON,
                        suggested_translation="Врен Колдер",
                        confidence=0.9,
                        model_flagged_review=False,
                        requires_review=True,
                        description="Путник.",
                    ),
                ),
                before_you_read=(
                    BeforeYouReadEntry("hedgerows", "Живые изгороди вдоль дороги."),
                ),
            ),
        )
        transaction.glossary.save(
            TermConcept(
                id="concept-layout",
                book_id=BOOK_ID,
                type=ConceptType.PERSON,
                canonical_source_text="Wren Calder",
                status=TermStatus.APPROVED,
                variants=(
                    TermVariant("concept-layout", "ru", "Рен Колдер", TermStatus.APPROVED),
                ),
            )
        )
        spoken = _untranslated_opening_line(document, block.id)
        anchor = SourceAnchor(spoken.id, spoken.start, spoken.end, spoken.quote)
        plan = ContentPlan(
            version=3,
            profile="content-plan-v3",
            context_facts=(
                ContextFact(
                    "fact-wren",
                    "speaker",
                    (anchor,),
                    anchor,
                    value="Wren Calder",
                    certainty="inferred",
                ),
            ),
        )
        evidence = ContentEvidence(plan.sha256, version=3)
        spoken_blocks = textual_blocks(spoken.section)
        transaction.results.replace_results(
            "run-1",
            [
                BlockProcessingResult(
                    item.id,
                    BlockTreatment.READ_AS_IS,
                    content_evidence=evidence,
                )
                for item in spoken_blocks
            ],
        )
        transaction.analyses.save(
            BOOK_ID,
            ChapterAnalysis(
                id="analysis-speaker",
                section_id=spoken.section.id,
                coverage_status=CoverageStatus.INCOMPLETE,
                treatment_plan=TreatmentPlan.of_treatments(
                    spoken.section.id,
                    ((item.id, BlockTreatment.READ_AS_IS) for item in spoken_blocks),
                ),
                translation_instructions="Держи имена.",
                chapter_summary="Кратко.",
                content_plan=plan,
            ),
        )
    return section.id, block.id


def _units(layout: BookLayout) -> tuple[object, ...]:
    """Every reading unit in chapter order."""
    return tuple(
        unit
        for chapter in layout.chapters.values()
        for grouped in chapter.units.values()
        for unit in grouped
    )


def test_export_passes_book_layout(
    imported: str,
    unit_of_work: SqlAlchemyUnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full export keeps readiness and passes the projection of the loader results."""
    make_ready(unit_of_work)
    section_id, block_id = _store_reading_sources(unit_of_work, create_run=False)
    writer = RecordingWriter()
    exporter = export(unit_of_work, writer=writer)
    calls: list[str] = []
    original = exporter._load_validated_export_inputs

    def spy_load(transaction: object, book_id: str) -> object:
        calls.append(book_id)
        return original(transaction, book_id)

    monkeypatch.setattr(exporter, "_load_validated_export_inputs", spy_load)

    exporter(command(tmp_path))

    assert calls == [BOOK_ID]
    request = writer.request
    assert request is not None
    inputs = build_layout_inputs(unit_of_work, BOOK_ID)
    assert dict(request.block_results) == dict(inputs.results)
    assert isinstance(request.layout, BookLayout)
    assert request.layout == build_book_layout(replace(inputs, results=dict(request.block_results)))
    units = request.layout.chapters[section_id].units[block_id]
    assert any(unit.translation for unit in units)
    assert any(unit.notes for unit in units)
    assert request.layout.who_is_who == ()
    spoken = [
        unit
        for unit in _units(request.layout)
        if any(item.note.origin == "speaker" for item in unit.notes)
    ]
    assert len(spoken) == 1
    assert spoken[0].translation is None
    assert spoken[0].speaker == "Рен Колдер"
    assert spoken[0].notes[-1].note.body == ("Говорит Рен Колдер",)
    assert "before_you_read" in request.layout.features.sections
    assert status_of(unit_of_work)[0] is BookStatus.COMPLETED


def test_structure_only_layout_without_help(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """Structure-only still projects source units, analyses, and glossary decisions.

    Processing results stay in storage and are not required to be export-ready.
    The layout passed to the writer is built from an empty result map, so
    translations and notes are absent.
    """
    section_id, block_id = _store_reading_sources(unit_of_work, create_run=True)
    writer = RecordingWriter()

    export(unit_of_work, writer=writer)(command(tmp_path, mode=ExportMode.STRUCTURE_ONLY))

    request = writer.request
    assert request is not None
    assert request.block_results == {}
    inputs = build_layout_inputs(unit_of_work, BOOK_ID)
    assert inputs.results and inputs.analyses and inputs.concepts
    assert isinstance(request.layout, BookLayout)
    without_results = build_book_layout(replace(inputs, results={}))
    assert request.layout == without_results
    assert request.layout != build_book_layout(inputs)
    assert request.layout != build_book_layout(replace(inputs, results={}, analyses=()))
    assert request.layout != build_book_layout(replace(inputs, results={}, concepts=()))
    document = inputs.document
    for section in document.ordered_sections:
        chapter = request.layout.chapters[section.id]
        assert tuple(chapter.units) == tuple(block.id for block in section.ordered_blocks)
        for block in section.ordered_blocks:
            unit, = chapter.units[block.id]
            assert (unit.start, unit.end) == (0, len(block.text))
            assert unit.translation is None
            if unit.notes:
                assert unit.speaker == "Рен Колдер"
                assert [item.note.origin for item in unit.notes] == ["speaker"]
                assert unit.notes[0].note.body == ("Говорит Рен Колдер",)
            else:
                assert unit.notes == ()
    helped = without_results.chapters[section_id].units[block_id]
    assert helped[0].translation is None and helped[0].notes == ()
    assert any(unit.translation for unit in build_book_layout(inputs).chapters[section_id].units[block_id])
    assert request.layout.who_is_who == ()
    assert [
        item.note.body
        for unit in _units(request.layout)
        for item in unit.notes
    ] == [("Говорит Рен Колдер",)]
    assert "before_you_read" in request.layout.features.sections
    assert status_of(unit_of_work) == (BookStatus.IMPORTED, None)


def test_export_legacy_db_with_phantom_glossary_hint_succeeds_and_omits_phantom_in_xhtml(
    imported: str, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    """MR P1: `export_book.py` keeps `check_glossary_hints=False` for old DBs and render cuts phantom `stitches`."""
    import zipfile
    from linguary.domain import GlossaryHint

    make_ready(unit_of_work)
    with unit_of_work.transaction() as transaction:
        document = transaction.documents.get(BOOK_ID)
        assert document is not None
        section = document.ordered_sections[0]
        blocks = textual_blocks(section)
        target_block = blocks[0]
        assert "stitches" not in target_block.text.casefold()
        plan = ContentPlan(version=3, profile="content-plan-v3", difficulties=())
        tplan = TreatmentPlan.of_treatments(
            section.id,
            tuple(
                (
                    b.id,
                    BlockTreatment.GLOSSARY_ONLY if b.id == target_block.id else BlockTreatment.READ_AS_IS,
                )
                for b in blocks
            ),
        )
        transaction.analyses.save(
            BOOK_ID,
            ChapterAnalysis.create(
                id="an-legacy-phantom",
                section_id=section.id,
                treatment_plan=tplan,
                translation_instructions="",
                chapter_summary="",
                expected_block_ids=tuple(b.id for b in blocks),
                content_plan=plan,
            ),
        )
        ev = ContentEvidence(plan_sha256=plan.sha256, version=3)
        transaction.results.replace_results(
            "run-1",
            [
                BlockProcessingResult(
                    block_id=b.id,
                    treatment=(
                        BlockTreatment.GLOSSARY_ONLY
                        if b.id == target_block.id
                        else BlockTreatment.READ_AS_IS
                    ),
                    glossary_hints=(
                        (GlossaryHint("stitches", "петли"),)
                        if b.id == target_block.id
                        else ()
                    ),
                    content_evidence=ev,
                )
                for b in blocks
            ],
        )

    # Full export succeeds (no failure in `_validate_v3_bodies`) and produces valid EPUB without phantom gloss.
    exported = export(unit_of_work)(command(tmp_path))
    assert Path(exported.path).is_file()
    with zipfile.ZipFile(exported.path) as archive:
        xhtml_contents = "\n".join(
            archive.read(name).decode("utf-8")
            for name in archive.namelist()
            if name.endswith(".xhtml")
        )
    assert "stitches" not in xhtml_contents
    assert "петли" not in xhtml_contents
    assert "lg-notes" not in xhtml_contents

