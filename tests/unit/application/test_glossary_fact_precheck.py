"""Unit tests for glossary-fact pre-checks and explicit `english_help` correction skip."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from analysis_fakes import (
    BOOK_ID,
    CONFIDENCE_THRESHOLD,
    FakeUnitOfWork,
    make_analysis_candidate,
    make_analysis_document,
    make_analysis_section,
    make_chapter_analysis,
    make_glossary_book,
    sequential_ids,
)
from processing_fakes import make_block, make_validator, note_ids

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.application.block_processing import TranslationCall
from linguary.application.context_builder import ContextBuilder
from linguary.application.correction_dto import CORRECTION_VERSIONS, CorrectionSnapshot
from linguary.application.errors import ApplicationError, GlossaryFactConflictError
from linguary.application.ports.persistence import BookRecord
from linguary.application.retry_policy import (
    ResultValidationError,
    RetryPolicy,
    classify_error,
)
from linguary.application.translation_policy import CURRENT_TRANSLATION_POLICY
from linguary.application.use_cases.approve_glossary import (
    StartProcessing,
    StartProcessingCommand,
)
from linguary.application.use_cases.process_chapter import (
    ProcessChapter,
    ProcessChapterCommand,
)
from linguary.composition.migrations import apply_migrations
from linguary.domain import (
    BlockTreatment,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    DocumentBlock,
    DocumentSection,
    ErrorType,
    GlossarySnapshot,
    GlossarySnapshotEntry,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    SourceReference,
    TermConcept,
    TermStatus,
    TermVariant,
    TranslationUnit,
    TreatmentPlan,
)
from linguary.domain.content_plan import ContentPlan, ContextFact, SourceAnchor
from linguary.domain.recovery import RecoveryRoot
from linguary.web.app import _status_for

LLM_SETTINGS = LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test")
CORRECTION_SETTINGS = CorrectionSnapshot(
    model=LLM_SETTINGS.model,
    route={
        "provider": LLM_SETTINGS.provider,
        "base_url": "https://example.test/v1",
        "proxy": "",
        "route_id": "test-route",
    },
    parameters={
        "temperature": LLM_SETTINGS.temperature,
        "max_output_tokens": LLM_SETTINGS.max_output_tokens,
        "timeout_seconds": 30,
        "max_attempts": 3,
        "max_unit_source_chars": 1000,
        "input_price_per_mtok": 0,
        "output_price_per_mtok": 0,
    },
    prompt="Check the chapter translation.",
    versions=CORRECTION_VERSIONS,
)


class _RecordingWork:
    def __init__(self, conditions: SimpleNamespace) -> None:
        self.conditions = conditions
        self.bindings: dict[tuple[str, str], dict[str, object]] = {}

    def latest_conditions(self, book_id: str) -> SimpleNamespace:
        return self.conditions

    def bind(self, scope: str, scope_id: str, **binding: object) -> None:
        self.bindings[scope, scope_id] = binding


class _ConditionsStub:
    def __init__(self, conditions: SimpleNamespace) -> None:
        self._conditions = conditions

    def require(self, book_id: str, *, transaction=None) -> SimpleNamespace:
        return self._conditions


def _gender_content_plan(block_id: str, text: str, quote: str, gender: str) -> ContentPlan:
    start = text.index(quote)
    anchor = SourceAnchor(block_id=block_id, start=start, end=start + len(quote), quote=quote)
    return ContentPlan(
        version=3,
        profile="content-plan-v3",
        context_facts=(
            ContextFact(
                id="fact-1",
                kind="gender",
                anchors=(anchor,),
                subject_anchor=anchor,
                value=gender,
                certainty="explicit",
            ),
        ),
    )


def _approved_person_concept(
    *,
    canonical_source: str,
    translation: str,
    note: str,
) -> TermConcept:
    return TermConcept(
        id="concept-1",
        book_id=BOOK_ID,
        type=ConceptType.PERSON,
        canonical_source_text=canonical_source,
        status=TermStatus.LOCKED,
        variants=(
            TermVariant(
                concept_id="concept-1",
                language="ru",
                text=translation,
                status=TermStatus.LOCKED,
            ),
        ),
        note=note,
    )


def _setup_glossary_book_with_gender_plan(
    *,
    character: str = "Minerva McGonagall",
    translation: str = "Минерва Макгонагалл",
    glossary_note: str,
    plan_gender: str = "female",
) -> tuple[FakeUnitOfWork, str]:
    text = f"{character} stood by the stone doorway."
    block = make_block(order=0, text=text, section_id="sec-4")
    section = make_analysis_section(section_id="sec-4", blocks=(block,))
    candidate = make_analysis_candidate(
        source_text=character,
        type=ConceptType.PERSON,
        suggested_translation=translation,
        confidence=0.95,
    )
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=section.id,
        treatment_plan=TreatmentPlan.of_treatments(
            section.id, ((block.id, BlockTreatment.TRANSLATE),)
        ),
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(block.id,),
        glossary_candidates=(candidate,),
        content_plan=_gender_content_plan(block.id, text, character, plan_gender),
    )
    uow = make_glossary_book((analysis,), status=BookStatus.READY_TO_PROCESS)
    uow.documents.save(make_analysis_document((section,)))
    uow.glossary.save(
        _approved_person_concept(
            canonical_source=character,
            translation=translation,
            note=glossary_note,
        ),
    )
    return uow, section.id


def test_glossary_fact_conflict_error_hierarchy_http_409_and_validation_error_type() -> None:
    error = GlossaryFactConflictError(
        section_id="sec-4",
        conflicts=("b1: «Minerva McGonagall»",),
    )

    assert issubclass(GlossaryFactConflictError, ApplicationError)
    assert not issubclass(GlossaryFactConflictError, ResultValidationError)
    assert error.section_id == "sec-4"
    assert error.conflicts == ("b1: «Minerva McGonagall»",)

    task_error = classify_error(error)
    assert task_error.type is ErrorType.VALIDATION
    assert task_error.type is not ErrorType.TRANSIENT
    assert RetryPolicy(max_attempts=3).decide(error, attempts=1).should_retry is False

    assert _status_for(error) == 409

    message = str(error)
    assert "переанализируйте затронутую главу" not in message
    assert "sec-4" in message
    assert "Minerva McGonagall" in message
    assert "Проверьте заметку рода в глоссарии или запустите повторный анализ книги." in message


def test_start_processing_rejects_glossary_fact_conflict_before_creating_run() -> None:
    uow, section_id = _setup_glossary_book_with_gender_plan(
        glossary_note="Мужской род",
        plan_gender="female",
    )
    start = StartProcessing(
        unit_of_work=uow,
        glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
        llm_settings_snapshot=LLM_SETTINGS,
        id_factory=sequential_ids(),
    )

    with pytest.raises(GlossaryFactConflictError) as exc_info:
        start(StartProcessingCommand(book_id=BOOK_ID))

    error = exc_info.value
    assert error.section_id == section_id
    assert any("Minerva McGonagall" in item for item in error.conflicts)
    assert uow.runs.active_for_book(BOOK_ID) is None
    book = uow.books.get(BOOK_ID)
    assert book is not None
    assert book.status is BookStatus.READY_TO_PROCESS


@pytest.mark.asyncio
async def test_process_chapter_load_rejects_conflict_with_zero_llm_calls(tmp_path: Path) -> None:
    db_path = tmp_path / "conflict.db"
    apply_migrations(db_path)
    engine = create_database_engine(db_path)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)

    text = "Minerva McGonagall looked down at the hall."
    block = DocumentBlock.create(
        document_id="book-1",
        section_id="sec-4",
        type=BlockType.PARAGRAPH,
        order=0,
        text=text,
        source_reference=SourceReference("ch4.xhtml", "/body/p[1]"),
    )
    section = DocumentSection(
        id="sec-4",
        document_id="book-1",
        title="Chapter 4",
        order=0,
        source_resource_path="ch4.xhtml",
        blocks=(block,),
    )
    document = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Test Book", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=section.id,
        treatment_plan=TreatmentPlan.of_treatments(
            section.id, ((block.id, BlockTreatment.TRANSLATE),)
        ),
        translation_instructions="Keep names consistent.",
        chapter_summary="A scene in the hall.",
        expected_block_ids=(block.id,),
        content_plan=_gender_content_plan(block.id, text, "Minerva McGonagall", "female"),
    )
    run = ProcessingRun(
        id=str(uuid4()),
        book_id=document.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(
            entries=(
                GlossarySnapshotEntry(
                    source_text="Minerva McGonagall",
                    translation="Минерва Макгонагалл",
                    type=ConceptType.PERSON,
                    status=TermStatus.LOCKED,
                    note="Мужской род",
                ),
            ),
        ),
        llm_settings_snapshot=LLM_SETTINGS,
    )
    with uow.transaction() as tx:
        tx.books.add(
            BookRecord(
                id=document.id,
                metadata=document.metadata,
                source_language=document.source_language,
                target_language=document.target_language,
                status=BookStatus.PROCESSING,
                created_at=datetime.now(UTC),
                source_epub_path=str(tmp_path / "book.epub"),
            )
        )
        tx.documents.save(document)
        tx.analyses.save(document.id, analysis)
        tx.runs.add(run)

    llm_client = FakeLLMClient.always(FakeReply.of_payload({"blocks": [], "language_notes": []}))
    process = ProcessChapter(
        unit_of_work=uow,
        llm_client=llm_client,
        retry_policy=RetryPolicy(max_attempts=3),
        validator=make_validator(),
    )

    with pytest.raises(GlossaryFactConflictError) as exc_info:
        await process(ProcessChapterCommand(book_id=document.id, section_id=section.id))

    assert exc_info.value.section_id == section.id
    assert any("Minerva McGonagall" in item for item in exc_info.value.conflicts)
    assert llm_client.call_count == 0


@pytest.mark.asyncio
async def test_translation_call_precheck_fails_before_while_loop_and_recovery_attempt() -> None:
    text = "Minerva McGonagall walked quickly."
    block = make_block(order=0, text=text, section_id="sec-4")
    section = make_analysis_section(section_id="sec-4", blocks=(block,))
    document = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(
        section.id, ((block.id, BlockTreatment.TRANSLATE),)
    )
    unit = TranslationUnit.of_blocks(id="unit-1", blocks=(block,), plan=plan)
    content_plan = _gender_content_plan(block.id, text, "Minerva McGonagall", "female")
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(block.id,),
        content_plan=content_plan,
    )
    conflicting_glossary = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Minerva McGonagall",
                translation="Минерва Макгонагалл",
                type=ConceptType.PERSON,
                status=TermStatus.LOCKED,
                note="Мужской род",
            ),
        ),
    )
    ctx = ContextBuilder(content_plan_profile="content-plan-v3").for_translation_unit(
        document=document,
        section=section,
        unit=unit,
        analysis=analysis,
        glossary=conflicting_glossary,
    )

    begin_attempt_calls = 0

    def forbidden_begin_recovery_attempt(*args: object, **kwargs: object) -> None:
        nonlocal begin_attempt_calls
        begin_attempt_calls += 1
        raise AssertionError("begin_recovery_attempt must not be called on glossary fact conflict")

    root_id = str(uuid4())
    scope_id = str(uuid4())
    conditions_id = str(uuid4())
    root = RecoveryRoot(
        id=root_id,
        book_id=document.id,
        conditions_id=conditions_id,
        root_key="root-key-1",
        manifest={"schema_version": 1, "blocks": [block.id]},
        policy_version=CURRENT_TRANSLATION_POLICY,
        status="running",
        generation=1,
    )
    fake_tx = SimpleNamespace(
        runs=SimpleNamespace(active_for_book=lambda _book_id: None),
        work=SimpleNamespace(
            get_root=lambda _root_id: root,
            get_binding=lambda _kind, _key: None,
            list_block_result_bindings=lambda _run_id, _block_ids: {},
            begin_recovery_attempt=forbidden_begin_recovery_attempt,
        ),
        documents=SimpleNamespace(get=lambda _book_id: document),
    )
    fake_uow = SimpleNamespace(transaction=lambda: nullcontext(fake_tx))

    llm_client = FakeLLMClient.always(FakeReply.of_payload({"blocks": [], "language_notes": []}))
    call = TranslationCall(
        unit_of_work=fake_uow,  # type: ignore[arg-type]
        llm_client=llm_client,
        retry_policy=RetryPolicy(max_attempts=3),
        validator=make_validator(),
        sleep=lambda _delay: None,  # type: ignore[arg-type]
    )

    with pytest.raises(GlossaryFactConflictError) as exc_info:
        await call.request(
            ctx,
            unit=unit,
            target_language="ru",
            note_ids=note_ids(),
            recovery=(root_id, scope_id),
            source_texts={block.id: block.text},
            glossary=conflicting_glossary,
        )

    assert exc_info.value.section_id == section.id
    assert llm_client.call_count == 0
    assert begin_attempt_calls == 0


def test_start_processing_sets_explicit_off_for_english_help() -> None:
    uow = make_glossary_book((make_chapter_analysis(),), status=BookStatus.READY_TO_PROCESS)
    uow.documents.save(make_analysis_document((make_analysis_section(),)))
    conditions = SimpleNamespace(
        id="cond-eh-1",
        payload={
            "english_help": True,
            "route": {
                "provider": LLM_SETTINGS.provider,
                "base_url": "https://example.test/v1",
                "proxy": "",
                "route_id": "test-route",
            },
            "models": {"processing": LLM_SETTINGS.model},
            "llm_parameters": {
                "temperature": LLM_SETTINGS.temperature,
                "max_output_tokens": LLM_SETTINGS.max_output_tokens,
            },
            "checks": {},
        },
    )
    work = _RecordingWork(conditions)
    uow.work = work  # type: ignore[attr-defined]

    start = StartProcessing(
        unit_of_work=uow,
        glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
        llm_settings_snapshot=LLM_SETTINGS,
        book_conditions=_ConditionsStub(conditions),  # type: ignore[arg-type]
        correction_mode="flagged_only",
        correction_snapshot=CORRECTION_SETTINGS,
        id_factory=sequential_ids(),
    )

    run = start(StartProcessingCommand(book_id=BOOK_ID))
    binding = work.bindings["run", run.id]
    run_payload = binding["payload"]
    assert isinstance(run_payload, dict)
    assert run_payload["correction_mode"] == "off"
    assert run_payload["configured_correction_mode"] == "flagged_only"
    assert run_payload["correction_skipped_reason"] == "english_help_unsupported"
    assert "correction" not in run_payload


def test_minerva_mcgonagall_abbreviated_note_passes_start_processing() -> None:
    uow, _section_id = _setup_glossary_book_with_gender_plan(
        character="Minerva McGonagall",
        translation="Минерва Макгонагалл",
        glossary_note=(
            "Жен., титул «профессор» склоняется в мужском роде по норме "
            "(«профессора Макгонагалл»)."
        ),
        plan_gender="female",
    )
    start = StartProcessing(
        unit_of_work=uow,
        glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
        llm_settings_snapshot=LLM_SETTINGS,
        id_factory=sequential_ids(),
    )

    run = start(StartProcessingCommand(book_id=BOOK_ID))
    assert run.book_id == BOOK_ID
    assert run.status is ProcessingRunStatus.ACTIVE
    book = uow.books.get(BOOK_ID)
    assert book is not None
    assert book.status is BookStatus.PROCESSING


def test_start_processing_reports_multi_chapter_conflicts_with_section_id_none() -> None:
    character = "Minerva McGonagall"
    text_a = f"{character} opened the door."
    text_b = f"{character} spoke softly."
    block_a = make_block(order=0, text=text_a, section_id="sec-1")
    block_b = make_block(order=0, text=text_b, section_id="sec-2")
    sec_a = make_analysis_section(section_id="sec-1", order=0, blocks=(block_a,))
    sec_b = make_analysis_section(section_id="sec-2", order=1, blocks=(block_b,))
    cand_a = make_analysis_candidate(
        analysis_id="analysis-1",
        source_text=character,
        type=ConceptType.PERSON,
        suggested_translation="Минерва Макгонагалл",
        confidence=0.95,
    )
    cand_b = make_analysis_candidate(
        analysis_id="analysis-2",
        source_text=character,
        type=ConceptType.PERSON,
        suggested_translation="Минерва Макгонагалл",
        confidence=0.95,
    )
    an_a = ChapterAnalysis.create(
        id="analysis-1",
        section_id=sec_a.id,
        treatment_plan=TreatmentPlan.of_treatments(
            sec_a.id, ((block_a.id, BlockTreatment.TRANSLATE),)
        ),
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(block_a.id,),
        glossary_candidates=(cand_a,),
        content_plan=_gender_content_plan(block_a.id, text_a, character, "female"),
    )
    an_b = ChapterAnalysis.create(
        id="analysis-2",
        section_id=sec_b.id,
        treatment_plan=TreatmentPlan.of_treatments(
            sec_b.id, ((block_b.id, BlockTreatment.TRANSLATE),)
        ),
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(block_b.id,),
        glossary_candidates=(cand_b,),
        content_plan=_gender_content_plan(block_b.id, text_b, character, "female"),
    )
    uow = make_glossary_book((an_a, an_b), status=BookStatus.READY_TO_PROCESS)
    uow.documents.save(make_analysis_document((sec_a, sec_b)))
    uow.glossary.save(
        _approved_person_concept(
            canonical_source=character,
            translation="Минерва Макгонагалл",
            note="Мужской род",
        ),
    )
    start = StartProcessing(
        unit_of_work=uow,
        glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
        llm_settings_snapshot=LLM_SETTINGS,
        id_factory=sequential_ids(),
    )

    with pytest.raises(GlossaryFactConflictError) as exc_info:
        start(StartProcessingCommand(book_id=BOOK_ID))

    error = exc_info.value
    assert error.section_id is None
    assert len(error.conflicts) == 2
    assert any("sec-1" in item for item in error.conflicts)
    assert any("sec-2" in item for item in error.conflicts)
    assert uow.runs.active_for_book(BOOK_ID) is None
