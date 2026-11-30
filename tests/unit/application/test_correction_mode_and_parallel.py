"""Unit tests for Stage 3 correction modes (full/flagged_only/off), 95KB budget, and safe parallel CorrectChapterV2."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from analysis_fakes import make_analysis_document, make_analysis_section
from processing_fakes import make_validator

from linguary.adapters.config.settings import AppSettings, LLMSettings
from linguary.application.block_processing import complete_processing
from linguary.application.book_conditions import ConditionsError
from linguary.application.book_overview import _correction_candidates_projection, _quality_projection
from linguary.application.correction import (
    DEFAULT_CORRECTION_MAX_REQUEST_BYTES,
    CorrectionInputs,
    _load_book_correction_inputs_state,
    correction_coverage_complete,
    correction_inputs,
    is_flagged_for_correction,
    reconcile_corrections,
    unchecked_blocks,
)
from linguary.application.correction_dto import (
    CORRECTION_VERSIONS,
    CORRECTION_VERSIONS_V2,
    ChapterCorrectionReviewResponse,
    ChapterCorrectionV2Response,
    CorrectionSnapshot,
    CorrectionSnapshotV2,
    CorrectionVerdict,
    CurrentQuoteEvidence,
    UnchangedBlockResponse,
)
from linguary.application.ports.llm import (
    LLMContextCapacityError,
    LLMProviderError,
    LLMResponse,
)
from linguary.application.ports.persistence import BookRecord
from linguary.application.use_cases.approve_glossary import (
    StartProcessing,
    StartProcessingCommand,
)
from linguary.application.use_cases.correct_chapter import (
    CorrectChapterCommand,
    CorrectChapterV2,
    CorrectionSequence,
    _partition_disjoint_review_waves,
)
from linguary.composition.correction_runtime import (
    CORRECTION_PROMPT_V2,
    CORRECTION_REVIEW_PROMPT,
    CorrectionRuntimeResolver,
    correction_snapshot,
)
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    DocumentBlock,
    DocumentSection,
    GlossaryHint,
    GlossarySnapshot,
    GlossarySnapshotEntry,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    ProcessingTask,
    ResultWarning,
    ResultWarningKind,
    SourceReference,
    SupportStatus,
    TaskStatus,
    TaskType,
    TermStatus,
    TreatmentPlan,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import (
    ContentEvidence,
    ContentPlan,
    Difficulty,
    RequiredPoint,
    SourceAnchor,
    canonical_sha,
)
from linguary.domain.learning import FragmentAssistance
from linguary.domain.correction import (
    CORRECTION_POLICY_VERSION,
    CorrectionCandidate,
    CorrectionCheck,
)
from linguary.domain.recovery import CallAttempt


def _uid() -> str:
    return str(uuid4())


def _v2_snapshot(*, max_chars: int = 8000, max_attempts: int = 1) -> CorrectionSnapshotV2:
    return CorrectionSnapshotV2(
        model="gpt-test",
        route={
            "provider": "openai_compatible",
            "base_url": "https://example.test/v1",
            "proxy": "",
            "route_id": "route-1",
        },
        parameters={
            "temperature": 0.0,
            "max_output_tokens": 1000,
            "timeout_seconds": 30,
            "max_attempts": max_attempts,
            "max_unit_source_chars": max_chars,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt="Propose.",
        review_prompt="Review.",
        versions=CORRECTION_VERSIONS_V2,
    )


def _v1_snapshot() -> CorrectionSnapshot:
    return CorrectionSnapshot(
        model="gpt-test",
        route={
            "provider": "openai_compatible",
            "base_url": "https://example.test/v1",
            "proxy": "",
            "route_id": "route-1",
        },
        parameters={
            "temperature": 0.0,
            "max_output_tokens": 1000,
            "timeout_seconds": 30,
            "max_attempts": 1,
            "max_unit_source_chars": 8000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt="Legacy.",
        versions=CORRECTION_VERSIONS,
        policy_version=CORRECTION_POLICY_VERSION,
    )


# ---------------------------------------------------------------------------
# 1. StartProcessing & correction_mode == "off"
# ---------------------------------------------------------------------------


class _MiniMemoryStore:
    """In-memory transaction fixture supporting StartProcessing, reconcile, coverage, complete_processing."""

    def __init__(self, doc: CanonicalDocument, analysis: ChapterAnalysis, *, conditions: BookConditions):
        self.doc = doc
        self.book = BookRecord(
            id=doc.id,
            metadata=doc.metadata,
            source_language=doc.source_language,
            target_language=doc.target_language,
            status=BookStatus.GLOSSARY_REVIEW,
            source_epub_path="/tmp/book.epub",
            created_at=datetime.now(UTC),
        )
        self.analyses = {analysis.section_id: analysis}
        self.conditions = conditions
        self.runs: dict[str, ProcessingRun] = {}
        self.bindings: dict[tuple[str, str], dict] = {}
        self.tasks: dict[str, ProcessingTask] = {}
        self.results: dict[tuple[str, str], BlockProcessingResult] = {}
        self.attempts: dict[str, CallAttempt] = {}
        self.artifacts: dict[str, dict] = {}
        self.candidates: dict[str, CorrectionCandidate] = {}
        self.checks: dict[tuple[str, str], dict[str, CorrectionCheck]] = {}
        self.generations: dict[tuple[str, str], int] = {}
        self.fingerprints: dict[tuple[str, str], str] = {}
        self.retried_blocks: set[str] = set()
        self.retried_calls: list[tuple[str, str | None]] = []

    def _tx(self):
        store = self

        class _Books:
            def get(self, book_id):
                return store.book if book_id == store.book.id else None

            def save(self, book):
                store.book = book

        class _Docs:
            def get(self, book_id):
                return store.doc if book_id == store.doc.id else None

            def import_warnings(self, _book_id):
                return ()

        class _Analyses:
            def list_for_book(self, _book_id):
                return tuple(store.analyses.values())

            def get_for_section(self, _book_id, section_id):
                return store.analyses.get(section_id)

        class _Glossary:
            def list_for_book(self, _book_id):
                return ()

        class _Runs:
            def active_for_book(self, book_id):
                for run in store.runs.values():
                    if run.book_id == book_id and run.status is ProcessingRunStatus.ACTIVE:
                        return run
                return None

            def add(self, run):
                store.runs[run.id] = run

            def get(self, run_id):
                return store.runs.get(run_id)

        class _Tasks:
            def list_for_book(self, book_id):
                return tuple(t for t in store.tasks.values() if t.book_id == book_id)

            def get(self, task_id):
                return store.tasks.get(task_id)

            def add(self, task):
                store.tasks[task.id] = task

            def save(self, task):
                store.tasks[task.id] = task

            def find_by_identity(self, identity):
                for t in store.tasks.values():
                    if t.identity == identity:
                        return t
                return None

        class _Results:
            def list_for_run(self, run_id):
                return tuple(r for (rid, _), r in store.results.items() if rid == run_id)

            def list_for_section(self, run_id, section_id):
                sec = next((s for s in store.doc.ordered_sections if s.id == section_id), None)
                ids = {b.id for b in sec.blocks} if sec else set()
                return tuple(
                    r for (rid, bid), r in store.results.items() if rid == run_id and bid in ids
                )

            def replace_results(self, run_id, results):
                for r in results:
                    store.results[(run_id, r.block_id)] = r

        class _Work:
            def latest_conditions(self, book_id):
                return store.conditions if book_id == store.conditions.book_id else None

            def get_conditions(self, conditions_id):
                return store.conditions if conditions_id == store.conditions.id else None

            def bind(self, kind, entity_id, *, book_id, conditions_id, attempt_id=None, artifact_revision_id=None, payload=None):
                store.bindings[(kind, entity_id)] = {
                    "book_id": book_id,
                    "conditions_id": conditions_id,
                    "attempt_id": attempt_id,
                    "artifact_revision_id": artifact_revision_id,
                    "payload_json": dict(payload or {}),
                }

            def get_binding(self, kind, entity_id):
                return store.bindings.get((kind, entity_id))

            def result_bindings(self, run_id, block_ids=None):
                prefix = f"{run_id}:"
                out = {}
                for (kind, eid), b in store.bindings.items():
                    if kind == "result" and eid.startswith(prefix):
                        bid = eid[len(prefix):]
                        if block_ids is None or bid in block_ids:
                            out[bid] = b
                return out

            def replace_result_binding(self, entity_id, **kwargs):
                store.bindings[("result", entity_id)] = {
                    "book_id": kwargs["book_id"],
                    "conditions_id": kwargs["conditions_id"],
                    "attempt_id": kwargs["attempt_id"],
                    "artifact_revision_id": kwargs["artifact_revision_id"],
                    "payload_json": {"schema_version": 1},
                }

            def list_roots(self, _book_id, run_id=None):
                return ()

            def list_active_roots(self, _book_id, run_id=None):
                return ()

            def list_reviews(self, _book_id):
                return ()

            def stale_reviews(self, _book_id):
                return None

            def list_retried_block_ids(self, run_id, section_id=None):
                store.retried_calls.append((run_id, section_id))
                if section_id is None:
                    return frozenset(store.retried_blocks)
                sec = next((s for s in store.doc.ordered_sections if s.id == section_id), None)
                ids = {b.id for b in sec.blocks} if sec else set()
                return frozenset(store.retried_blocks & ids)

            def correction_input_generations(self, run_id):
                return {bid: gen for (rid, bid), gen in store.generations.items() if rid == run_id}

            def observe_correction_input(self, run_id, block_id, fingerprint):
                key = (run_id, block_id)
                if key not in store.generations:
                    store.generations[key] = 1
                    store.fingerprints[key] = fingerprint
                elif store.fingerprints[key] != fingerprint:
                    store.generations[key] += 1
                    store.fingerprints[key] = fingerprint
                return store.generations[key]

            def advance_correction_input(self, run_id, block_id, *, expected_generation, fingerprint):
                key = (run_id, block_id)
                assert store.generations.get(key) == expected_generation
                store.fingerprints[key] = fingerprint

            def correction_checks(self, run_id, section_id):
                return tuple(store.checks.get((run_id, section_id), {}).values())

            def replace_correction_checks(self, run_id, section_id, checks):
                bucket = store.checks.setdefault((run_id, section_id), {})
                for chk in checks:
                    bucket[chk.block_id] = chk

            def list_correction_candidates(self, run_id, *, section_id=None, states=None):
                return tuple(
                    c
                    for c in store.candidates.values()
                    if c.run_id == run_id
                    and (section_id is None or c.section_id == section_id)
                    and (states is None or c.state in states)
                )

            def get_correction_candidate(self, cid):
                return store.candidates.get(cid)

            def add_correction_candidates(self, candidates):
                for c in candidates:
                    store.candidates[c.candidate_id] = c

            def record_correction_verdict(self, cid, *, proposal_sha256, input_sha256, review_attempt_id, review, state):
                cand = store.candidates[cid]
                store.candidates[cid] = replace(
                    cand,
                    review_attempt_id=review_attempt_id,
                    review=review,
                    state=state,
                )

            def stale_correction_candidates(self, run_id, *, block_ids=None, candidate_ids=None):
                for cid, cand in list(store.candidates.items()):
                    if cand.run_id != run_id:
                        continue
                    if (block_ids and cand.block_id in block_ids) or (candidate_ids and cid in candidate_ids):
                        store.candidates[cid] = replace(cand, state="stale")

            def get_attempt(self, aid):
                return store.attempts.get(aid)

            def add_attempt(self, attempt):
                store.attempts[attempt.id] = attempt

            def list_task_attempts(self, task_id):
                return tuple(a for a in store.attempts.values() if a.task_id == task_id)

            def transition_attempt(self, aid, state, *, expected_state=None):
                att = store.attempts[aid]
                if expected_state is not None:
                    assert att.state == expected_state
                store.attempts[aid] = replace(att, state=state)

            def archive_artifacts(self, items):
                ids = []
                for item in items:
                    aid = _uid()
                    store.artifacts[aid] = item
                    ids.append(aid)
                return tuple(ids)

            def get_artifact(self, aid):
                return store.artifacts.get(aid)

        return SimpleNamespace(
            books=_Books(),
            documents=_Docs(),
            analyses=_Analyses(),
            glossary=_Glossary(),
            runs=_Runs(),
            tasks=_Tasks(),
            results=_Results(),
            work=_Work(),
            llm_calls=SimpleNamespace(list_for_book=lambda _bid: ()),
        )

    @contextmanager
    def transaction(self):
        yield self._tx()


def _make_basic_book_setup(texts=("First sentence.", "Second sentence.")):
    section = make_analysis_section(texts=texts)
    doc = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(
        section.id,
        tuple((b.id, BlockTreatment.TRANSLATE) for b in section.blocks),
    )
    analysis = ChapterAnalysis.create(
        id="an-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(b.id for b in section.blocks),
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={
            "schema_version": 1,
            "reader_level": "a2",
            "english_help": False,
            "profile": "standard",
            "route": {
                "provider": "openai_compatible",
                "base_url": "https://example.test/v1",
                "proxy": "",
                "route_id": "route-1",
            },
            "models": {"processing": "gpt-test"},
            "llm_parameters": {"temperature": 0.2, "max_output_tokens": 1000},
            "versions": {"validators": 3},
        },
        created_at=datetime.now(UTC),
    )
    store = _MiniMemoryStore(doc, analysis, conditions=conditions)
    return store, doc, section, analysis, conditions


def test_start_processing_correction_mode_contracts_and_off_lifecycle():
    store, doc, section, analysis, conditions = _make_basic_book_setup()
    cond_service = SimpleNamespace(require=lambda book_id, transaction=None: conditions)
    llm_snap = LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test")

    # full / flagged_only without snapshot raises ConditionsError('correction_policy_unavailable')
    for mode in ("full", "flagged_only"):
        with pytest.raises(ConditionsError, match="correction_policy_unavailable"):
            StartProcessing(
                unit_of_work=store,
                glossary_confidence_threshold=0.8,
                llm_settings_snapshot=llm_snap,
                correction_snapshot=None,
                correction_mode=mode,
                book_conditions=cond_service,
            )

    # Invalid correction_mode rejected
    with pytest.raises(ValueError):
        StartProcessing(
            unit_of_work=store,
            glossary_confidence_threshold=0.8,
            llm_settings_snapshot=llm_snap,
            correction_snapshot=_v2_snapshot(),
            correction_mode="partial",  # type: ignore[arg-type]
            book_conditions=cond_service,
        )

    # correction_mode="off" with correction_snapshot=None succeeds
    starter_off = StartProcessing(
        unit_of_work=store,
        glossary_confidence_threshold=0.8,
        llm_settings_snapshot=llm_snap,
        correction_snapshot=None,
        correction_mode="off",
        book_conditions=cond_service,
    )
    run_off = starter_off(StartProcessingCommand(book_id=doc.id))
    run_binding = store.bindings[("run", run_off.id)]
    assert run_binding["payload_json"]["correction_mode"] == "off"
    assert "correction" not in run_binding["payload_json"]

    # Populate translated results for all blocks
    with store.transaction() as tx:
        for idx, block in enumerate(section.blocks, start=1):
            res = BlockProcessingResult(
                block_id=block.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=f"Перевод {idx}.",
            )
            tx.results.replace_results(run_off.id, (res,))
            tx.work.bind(
                "result",
                f"{run_off.id}:{block.id}",
                book_id=doc.id,
                conditions_id=conditions.id,
                attempt_id=_uid(),
                artifact_revision_id=_uid(),
                payload={"schema_version": 1},
            )
        assert reconcile_corrections(tx, doc.id) == ()
        assert correction_coverage_complete(tx, doc.id) is True
        proj = _quality_projection(
            tx,
            replace(store.book, status=BookStatus.READY_TO_EXPORT),
            doc,
            (analysis,),
            run_off,
            (),
            stored_calls=(),
        )
        assert proj["epub_ready"] is True
        assert proj["correction_mode"] == "off"
        assert _correction_candidates_projection(
            tx, doc.id, run_off, document=doc, analyses=(analysis,)
        ) == ()

    # complete_processing moves book straight to READY_TO_EXPORT
    t_proc = ProcessingTask(
        id=_uid(),
        book_id=doc.id,
        task_type=TaskType.PROCESS_TRANSLATION_UNIT,
        scope_id=section.id,
        operation_id="op-1",
        status=TaskStatus.SUCCEEDED,
    )
    store.tasks[t_proc.id] = t_proc
    complete_processing(
        store,
        book_id=doc.id,
        finished_task_id=t_proc.id,
        task_types={TaskType.PROCESS_TRANSLATION_UNIT, TaskType.CHAPTER_CORRECTION},
    )
    assert store.book.status is BookStatus.READY_TO_EXPORT

    # Simulate reset_processing -> relaunch with full and flagged_only
    for next_mode in ("flagged_only", "full", "off"):
        store.runs[run_off.id] = replace(run_off, status=ProcessingRunStatus.CANCELLED)
        store.book = replace(store.book, status=BookStatus.GLOSSARY_REVIEW)
        starter = StartProcessing(
            unit_of_work=store,
            glossary_confidence_threshold=0.8,
            llm_settings_snapshot=llm_snap,
            correction_snapshot=None if next_mode == "off" else _v2_snapshot(),
            correction_mode=next_mode,
            book_conditions=cond_service,
        )
        new_run = starter(StartProcessingCommand(book_id=doc.id))
        b_payload = store.bindings[("run", new_run.id)]["payload_json"]
        assert b_payload["correction_mode"] == next_mode
        if next_mode == "off":
            assert "correction" not in b_payload
        else:
            assert "correction" in b_payload
        run_off = new_run


# ---------------------------------------------------------------------------
# 2. flagged_only: context_sha256 identity, both loading paths, all 6 criteria,
#    anti-regression for ConceptType.PERSON, pause/retry lifecycle
# ---------------------------------------------------------------------------


def test_flagged_only_context_sha_identity_loading_paths_and_all_6_criteria():
    section = make_analysis_section(
        texts=(
            "Harry walked down the quiet street.",  # b0: plain PERSON with note -> NOT flagged!
            "Ordinary calm sentence here.",  # b1: has ResultWarning -> criterion #1
            "Another normal sentence here.",  # b2: in retried_block_ids -> criterion #2
            "Roses are red, violets are blue.",  # b3: BlockType.POEM -> criterion #3
            "A punning joke about owls.",  # b4: content_plan difficulty (wordplay) -> criterion #4
            "A tricky passage with partial help.",  # b5: structural_coverage == 'partial' -> criterion #5a
            "A passage with fragment help.",  # b6: high-risk fragment_assistances (russian_explanation) -> criterion #5b
            "He bewildered reluctantly consequently grimaced vehemently.",  # b7: GLOSSARY_ONLY + >=5 non-core A2 words -> criterion #5c
            "She touched the Ring gently.",  # b8: mandatory non-PERSON glossary entry with note -> criterion #6
            "Just a completely simple sentence.",  # b9: clean block -> NOT flagged!
        )
    )
    blocks_list = list(section.blocks)
    blocks_list[3] = replace(blocks_list[3], type=BlockType.POEM)
    section = replace(section, blocks=tuple(blocks_list))
    doc = make_analysis_document((section,))
    b = section.blocks

    treatments = tuple(
        (
            blk.id,
            BlockTreatment.GLOSSARY_ONLY if idx == 7 else BlockTreatment.TRANSLATE,
        )
        for idx, blk in enumerate(b)
    )
    plan = TreatmentPlan.of_treatments(section.id, treatments)
    content_plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(
            Difficulty(
                id="diff-wordplay",
                anchors=(SourceAnchor(block_id=b[4].id, start=0, end=9, quote="A punning"),),
                owner_block_id=b[4].id,
                kind="wordplay",
                priority="useful",
                help_kind="explanation",
                required_points=(RequiredPoint(id="p1", description="Объяснить каламбур"),),
            ),
        ),
    )
    analysis = ChapterAnalysis.create(
        id="an-flagged",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(blk.id for blk in b),
        content_plan=content_plan,
    )
    glossary = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Harry",
                translation="Гарри",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
                note="мужской род",
            ),
            GlossarySnapshotEntry(
                source_text="the Ring",
                translation="кольцо",
                type=ConceptType.TERM,
                status=TermStatus.LOCKED,
                note="со строчной буквы в косвенных упоминаниях",
            ),
        )
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={
            "schema_version": 1,
            "reader_level": "a2",
            "english_help": False,
            "profile": "standard",
            "versions": {"validators": 3},
        },
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=glossary,
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    snap = _v2_snapshot()
    results = {
        b[0].id: BlockProcessingResult(block_id=b[0].id, treatment=BlockTreatment.TRANSLATE, translated_text="Гарри шёл по тихой улице."),
        b[1].id: BlockProcessingResult(
            block_id=b[1].id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Обычная фраза.",
            warnings=(ResultWarning(kind=ResultWarningKind.QUALITY, message="Потерян курсив"),),
        ),
        b[2].id: BlockProcessingResult(block_id=b[2].id, treatment=BlockTreatment.TRANSLATE, translated_text="Ещё фраза."),
        b[3].id: BlockProcessingResult(block_id=b[3].id, treatment=BlockTreatment.TRANSLATE, translated_text="Розы красны."),
        b[4].id: BlockProcessingResult(block_id=b[4].id, treatment=BlockTreatment.TRANSLATE, translated_text="Шутка про сов."),
        b[5].id: BlockProcessingResult(
            block_id=b[5].id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Трудный абзац.",
            content_evidence=ContentEvidence(plan_sha256=content_plan.sha256, version=3, structural_coverage="partial"),
        ),
        b[6].id: BlockProcessingResult(
            block_id=b[6].id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Абзац с помощью.",
            fragment_assistances=(
                FragmentAssistance(
                    difficulty_id="d-frag",
                    point_ids=("p1",),
                    anchors=(SourceAnchor(block_id=b[6].id, start=0, end=9, quote="A passage"),),
                    kind="russian_explanation",
                    text="Пояснение к фрагменту.",
                ),
            ),
        ),
        b[7].id: BlockProcessingResult(
            block_id=b[7].id,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            translated_text=None,
            glossary_hints=(GlossaryHint(original="bewildered", translation="озадаченный"),),
        ),
        b[8].id: BlockProcessingResult(block_id=b[8].id, treatment=BlockTreatment.TRANSLATE, translated_text="Она коснулась кольца."),
        b[9].id: BlockProcessingResult(block_id=b[9].id, treatment=BlockTreatment.TRANSLATE, translated_text="Простое предложение."),
    }
    bindings = {
        blk.id: {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "attempt_id": _uid(),
            "artifact_revision_id": _uid(),
        }
        for blk in b
    }

    inputs_full = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=snap,
        blocks=b,
        results=results,
        bindings=bindings,
        input_generations={blk.id: 1 for blk in b},
        correction_mode="full",
        retried_block_ids=frozenset(),
    )
    inputs_flagged = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=snap,
        blocks=b,
        results=results,
        bindings=bindings,
        input_generations={blk.id: 1 for blk in b},
        correction_mode="flagged_only",
        retried_block_ids=frozenset({b[2].id}),
    )

    # _context_sha256 is 100% identical between full and flagged_only!
    assert inputs_flagged.context_sha256 == inputs_full.context_sha256
    assert inputs_flagged.checksums == inputs_full.checksums

    # Key anti-regression: Harry (ConceptType.PERSON, note="мужской род") is NOT flagged!
    assert is_flagged_for_correction(b[0], inputs_flagged) is False
    # Clean block is NOT flagged
    assert is_flagged_for_correction(b[9], inputs_flagged) is False
    # All 6 criteria ARE flagged
    for idx in (1, 2, 3, 4, 5, 6, 7, 8):
        assert is_flagged_for_correction(b[idx], inputs_flagged) is True, f"Expected b[{idx}] flagged"

    # Both loading paths (_load_book_correction_inputs_state and correction_inputs) propagate mode & retried_block_ids
    store = _MiniMemoryStore(doc, analysis, conditions=conditions)
    store.runs[run.id] = run
    store.retried_blocks = {b[2].id}
    with store.transaction() as tx:
        tx.work.bind(
            "run",
            run.id,
            book_id=doc.id,
            conditions_id=conditions.id,
            payload={
                "schema_version": 1,
                "correction_mode": "flagged_only",
                "correction": snap.to_payload(),
            },
        )
        tx.results.replace_results(run.id, tuple(results.values()))
        for blk in b:
            tx.work.bind(
                "result",
                f"{run.id}:{blk.id}",
                book_id=doc.id,
                conditions_id=conditions.id,
                attempt_id=bindings[blk.id]["attempt_id"],
                artifact_revision_id=bindings[blk.id]["artifact_revision_id"],
                payload={"schema_version": 1},
            )

        state = _load_book_correction_inputs_state(
            tx,
            doc.id,
            run=run,
            binding=tx.work.get_binding("run", run.id),
            policy=snap.to_payload(),
        )
        assert state["correction_mode"] == "flagged_only"
        assert state["retried_block_ids"] == frozenset({b[2].id})

        loaded = correction_inputs(tx, doc.id, section.id)
        assert loaded is not None
        assert loaded.correction_mode == "flagged_only"
        assert loaded.retried_block_ids == frozenset({b[2].id})
        assert loaded.context_sha256 == inputs_full.context_sha256

        # unchecked_blocks returns ONLY the 8 flagged blocks, skipping b[0] and b[9]
        missing = unchecked_blocks(tx, loaded)
        assert set(missing) == {b[idx].id for idx in (1, 2, 3, 4, 5, 6, 7, 8)}

        # Full flagged_only lifecycle: partial progress (pause/retry) -> complete -> READY_TO_EXPORT
        tasks = reconcile_corrections(tx, doc.id)
        assert len(tasks) == 1
        assert correction_coverage_complete(tx, doc.id) is False

        # Mark first 4 flagged blocks checked (simulating pause mid-chapter)
        att_id = _uid()
        flagged_ids = [b[idx].id for idx in (1, 2, 3, 4, 5, 6, 7, 8)]
        loaded_obs = correction_inputs(tx, doc.id, section.id)
        assert loaded_obs is not None
        tx.work.add_attempt(
            CallAttempt(
                id=att_id,
                book_id=doc.id,
                state="accepted",
                conditions_id=conditions.id,
                run_id=run.id,
                task_id=tasks[0].id,
                context={
                    "schema_version": 1,
                    "stage": "chapter_correction",
                    "ordered_block_ids": flagged_ids,
                },
            )
        )
        tx.work.bind(
            "correction_group",
            att_id,
            book_id=doc.id,
            conditions_id=conditions.id,
            attempt_id=att_id,
            payload={
                "schema_version": 1,
                "run_id": run.id,
                "section_id": section.id,
                "manifest": loaded_obs.manifest,
                "block_ids": flagged_ids,
                "unchanged_block_ids": flagged_ids,
                "candidate_ids": [],
            },
        )
        tx.work.replace_correction_checks(
            run.id,
            section.id,
            tuple(
                CorrectionCheck(run.id, bid, section.id, loaded_obs.checksums[bid], att_id, "unchanged")
                for bid in flagged_ids[:4]
            ),
        )
        assert correction_coverage_complete(tx, doc.id) is False
        assert set(unchecked_blocks(tx, loaded_obs)) == set(flagged_ids[4:])

        # Now complete remaining 4 flagged blocks (b[0] and b[9] still have NO checks!)
        tx.work.replace_correction_checks(
            run.id,
            section.id,
            tuple(
                CorrectionCheck(run.id, bid, section.id, loaded_obs.checksums[bid], att_id, "unchanged")
                for bid in flagged_ids[4:]
            ),
        )
        assert correction_coverage_complete(tx, doc.id) is True
        reconcile_corrections(tx, doc.id)
        assert tx.tasks.get(tasks[0].id).status is TaskStatus.SUCCEEDED

    store.book = replace(store.book, status=BookStatus.PROCESSING)
    complete_processing(
        store,
        book_id=doc.id,
        finished_task_id=tasks[0].id,
        task_types={TaskType.CHAPTER_CORRECTION},
    )
    assert store.book.status is BookStatus.READY_TO_EXPORT


# ---------------------------------------------------------------------------
# 3. CurrentQuoteEvidence.valid_for with inline italics <i>…</i>
# ---------------------------------------------------------------------------


def test_current_quote_evidence_matches_italicized_translation():
    current = {
        "translated_text": "Он прошептал: «<i>Никогда</i> не говори так!»",
        "segment_translations": ["Первый <i>сегмент</i>.", "Второй <i>важный</i> сегмент."],
    }
    ev_plain = CurrentQuoteEvidence(field_path="translated_text", quote="Никогда не говори")
    assert ev_plain.valid_for(current) is True

    ev_tagged = CurrentQuoteEvidence(field_path="translated_text", quote="<i>Никогда</i> не говори")
    assert ev_tagged.valid_for(current) is True

    ev_missing = CurrentQuoteEvidence(field_path="translated_text", quote="Совсем другой текст")
    assert ev_missing.valid_for(current) is False

    ev_seg = CurrentQuoteEvidence(field_path="segments.2.translated_text", quote="Второй важный")
    assert ev_seg.valid_for(current) is True


# ---------------------------------------------------------------------------
# 4. CorrectionRuntimeResolver max_correction_request_bytes & italic prompts
# ---------------------------------------------------------------------------


def test_correction_runtime_resolver_forwards_max_correction_request_bytes_and_prompts():
    assert DEFAULT_CORRECTION_MAX_REQUEST_BYTES == 95_000
    assert "<i>" in CORRECTION_PROMPT_V2
    assert "<i>" in CORRECTION_REVIEW_PROMPT

    settings_80k = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.example.com/v1",
            model="gpt-test",
            api_key="sk-test",
            proxy_mode="direct",
            max_correction_request_bytes=80_000,
        )
    )
    settings_95k = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.example.com/v1",
            model="gpt-test",
            api_key="sk-test",
            proxy_mode="direct",
            max_correction_request_bytes=95_000,
        )
    )
    snap = correction_snapshot(settings_80k)
    runtime_box = SimpleNamespace(current=SimpleNamespace(settings=settings_80k))
    resolver = CorrectionRuntimeResolver(
        service=SimpleNamespace(),
        runtime=runtime_box,
        limiter=SimpleNamespace(),
    )

    resolved = resolver.settings_for(snap)
    assert resolved.llm.max_correction_request_bytes == 80_000

    fp_80k = resolver._runtime_fingerprint(settings_80k)
    fp_95k = resolver._runtime_fingerprint(settings_95k)
    assert fp_80k != fp_95k


# ---------------------------------------------------------------------------
# 5. _partition_disjoint_review_waves: ordered_blocks ±2, bN refs, group_unchanged
# ---------------------------------------------------------------------------


def test_partition_disjoint_review_waves_respects_ordered_blocks_refs_and_group_unchanged():
    # Build section with 12 blocks including a non-textual IMAGE block between textual blocks
    sec_id = "sec-waves"
    blocks = []
    for idx in range(12):
        blocks.append(
            DocumentBlock(
                id=f"blk-{idx}",
                section_id=sec_id,
                type=BlockType.IMAGE if idx == 4 else BlockType.PARAGRAPH,
                order=idx,
                text="" if idx == 4 else f"Block {idx} text.",
                source_reference=SourceReference("ch1.xhtml", f"/p[{idx + 1}]", f"p{idx}"),
                support_status=SupportStatus.SUPPORTED,
            )
        )
    section = DocumentSection(
        id=sec_id,
        document_id="doc-waves",
        order=0,
        title="Ch 1",
        source_resource_path="OEBPS/ch1.xhtml",
        blocks=tuple(blocks),
    )
    textual = tuple(b for b in blocks if b.type is BlockType.PARAGRAPH)
    aliases = {b.id: f"b{i}" for i, b in enumerate(section.ordered_blocks, start=1)}
    inputs = SimpleNamespace(
        section=section,
        blocks=textual,
        block_aliases=aliases,
        alias_to_block_id={a: bid for bid, a in aliases.items()},
    )

    def _cand(bid: str, *, gid: str, issue_problem: str = "Fix"):
        return SimpleNamespace(
            block_id=bid,
            group_id=gid,
            payload={"proposal": {"issues": [{"problem": issue_problem}]}},
        )

    # Case A: Disjoint chunks (blk-0 and blk-10 are >2 apart in section.ordered_blocks) -> 1 parallel wave
    cands_a = {
        "blk-0": _cand("blk-0", gid="g1"),
        "blk-10": _cand("blk-10", gid="g2"),
    }
    waves_a = _partition_disjoint_review_waves(
        (("blk-0",), ("blk-10",)),
        inputs=inputs,
        candidates_by_block=cands_a,
        group_unchanged={"g1": (), "g2": ()},
    )
    assert waves_a == ((("blk-0",), ("blk-10",)),)

    # Case B: Adjacent within ±2 (blk-3 and blk-5 separated by IMAGE blk-4 -> distance 2 in ordered_blocks!)
    # Because ordered_blocks includes blk-4, blk-5 is at idx+2 of blk-3 -> MUST be sequential waves!
    cands_b = {
        "blk-3": _cand("blk-3", gid="g1"),
        "blk-5": _cand("blk-5", gid="g2"),
    }
    waves_b = _partition_disjoint_review_waves(
        (("blk-3",), ("blk-5",)),
        inputs=inputs,
        candidates_by_block=cands_b,
        group_unchanged={"g1": (), "g2": ()},
    )
    assert len(waves_b) == 2

    # Case C: Far apart (blk-0 and blk-10), but blk-0 issue references b11 (alias of blk-10) -> sequential waves
    cands_c = {
        "blk-0": _cand("blk-0", gid="g1", issue_problem=f"Повтор как в {aliases['blk-10']}"),
        "blk-10": _cand("blk-10", gid="g2"),
    }
    waves_c = _partition_disjoint_review_waves(
        (("blk-0",), ("blk-10",)),
        inputs=inputs,
        candidates_by_block=cands_c,
        group_unchanged={"g1": (), "g2": ()},
    )
    assert len(waves_c) == 2

    # Case D: Far apart (blk-0 and blk-10), but g1 has blk-10 in group_unchanged -> sequential waves
    cands_d = {
        "blk-0": _cand("blk-0", gid="g1"),
        "blk-10": _cand("blk-10", gid="g2"),
    }
    waves_d = _partition_disjoint_review_waves(
        (("blk-0",), ("blk-10",)),
        inputs=inputs,
        candidates_by_block=cands_d,
        group_unchanged={"g1": ("blk-10",), "g2": ()},
    )
    assert len(waves_d) == 2


# ---------------------------------------------------------------------------
# 6. CorrectChapterV2 parallel propose & review, partial failure, cancel, split
# ---------------------------------------------------------------------------


def _build_parallel_v2_harness(
    *,
    num_blocks: int = 10,
    max_chars: int = 50,
    max_attempts: int = 1,
):
    """Build a realistic in-memory harness for CorrectChapterV2 parallel tests."""
    texts = tuple(f"Sentence number {i:02d} with enough words." for i in range(num_blocks))
    section = make_analysis_section(texts=texts)
    doc = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(
        section.id, tuple((b.id, BlockTreatment.TRANSLATE) for b in section.blocks)
    )
    analysis = ChapterAnalysis.create(
        id="an-par",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(b.id for b in section.blocks),
    )
    snap = _v2_snapshot(max_chars=max_chars, max_attempts=max_attempts)
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={"schema_version": 1, "versions": {"validators": 3}},
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    store = _MiniMemoryStore(doc, analysis, conditions=conditions)
    store.runs[run.id] = run
    with store.transaction() as tx:
        tx.work.bind(
            "run",
            run.id,
            book_id=doc.id,
            conditions_id=conditions.id,
            payload={
                "schema_version": 1,
                "correction_mode": "full",
                "correction": snap.to_payload(),
            },
        )
        for idx, blk in enumerate(section.blocks):
            tx.results.replace_results(
                run.id,
                (
                    BlockProcessingResult(
                        block_id=blk.id,
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text=f"Предложение номер {idx:02d} старое.",
                    ),
                ),
            )
            tx.work.bind(
                "result",
                f"{run.id}:{blk.id}",
                book_id=doc.id,
                conditions_id=conditions.id,
                attempt_id=_uid(),
                artifact_revision_id=_uid(),
                payload={"schema_version": 1},
            )
        tasks = reconcile_corrections(tx, doc.id)
        assert len(tasks) == 1
        task = replace(tasks[0], status=TaskStatus.RUNNING, attempts=1)
        tx.tasks.save(task)
    return store, doc, section, run, snap, task


def _record_validated_attempt(store: _MiniMemoryStore, request, task: ProcessingTask) -> None:
    ctx = request.call_context
    store.attempts[ctx.attempt_id] = CallAttempt(
        id=ctx.attempt_id,
        book_id=task.book_id,
        state="validated",
        conditions_id=ctx.conditions_id,
        run_id=ctx.run_id,
        task_id=task.id,
        context={
            **ctx.to_dict(),
            "task_attempt": task.attempts,
            "operation_id": task.operation_id,
        },
    )


@pytest.mark.asyncio
async def test_parallel_propose_runs_concurrently_and_handles_partial_failure_without_cancelling_siblings():
    store, doc, section, run, snap, task = _build_parallel_v2_harness(num_blocks=4, max_chars=45)
    b = section.blocks

    in_flight = 0
    max_in_flight = 0
    started = asyncio.Event()
    fail_once = {b[0].id}
    cancelled_blocks: list[str] = []
    propose_calls: list[tuple[str, ...]] = []

    class _ParallelProposeClient:
        async def generate(self, request):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if in_flight >= 2:
                started.set()
            try:
                if request.stage.value == "chapter_correction":
                    propose_calls.append(request.ordered_block_ids)
                    try:
                        await asyncio.wait_for(started.wait(), timeout=1.0)
                    except TimeoutError:
                        pass
                    # Give failing sibling a moment to raise while others are still in flight
                    if b[0].id in request.ordered_block_ids and b[0].id in fail_once:
                        fail_once.remove(b[0].id)
                        raise LLMProviderError("transient chunk error")
                    await asyncio.sleep(0.03)
                    _record_validated_attempt(store, request, task)
                    return LLMResponse(
                        payload=ChapterCorrectionV2Response(
                            blocks=tuple(
                                UnchangedBlockResponse(block_id=bid)
                                for bid in request.ordered_block_ids
                            )
                        ),
                        model=snap.model,
                        provider="openai_compatible",
                        raw_content="{}",
                        call_context=request.call_context,
                    )
                raise AssertionError(f"unexpected stage {request.stage}")
            except asyncio.CancelledError:
                cancelled_blocks.extend(request.ordered_block_ids)
                raise
            finally:
                in_flight -= 1

    handler = CorrectChapterV2(
        unit_of_work=store,
        llm_client=_ParallelProposeClient(),
        snapshot=snap,
        validator=make_validator(),
        max_concurrent_chunks=4,
    )
    cmd = CorrectChapterCommand(doc.id, section.id, task.id)

    # First run: chunk containing b[0] fails, sibling chunks MUST finish without CancelledError
    with pytest.raises(LLMProviderError, match="transient chunk error"):
        await handler(cmd)

    assert max_in_flight >= 2
    assert cancelled_blocks == []
    # Sibling blocks (b[1], b[2], b[3]) were persisted as checked and NOT left as 'unknown'!
    with store.transaction() as tx:
        checked_ids = {c.block_id for c in tx.work.correction_checks(run.id, section.id)}
        assert checked_ids == {b[1].id, b[2].id, b[3].id}
        assert all(att.state != "unknown" for att in store.attempts.values())

    # Retry run: ONLY the failed block b[0] is proposed
    propose_calls.clear()
    res = await handler(cmd)
    assert propose_calls == [(b[0].id,)]
    assert res.checked_blocks == 1
    with store.transaction() as tx:
        assert correction_coverage_complete(tx, doc.id) is True


@pytest.mark.asyncio
async def test_parallel_propose_propagates_external_cancellation():
    store, doc, section, _run, snap, task = _build_parallel_v2_harness(num_blocks=4, max_chars=45)
    all_started = asyncio.Event()
    started_count = 0
    cancelled_count = 0

    class _BlockingClient:
        async def generate(self, request):
            nonlocal started_count, cancelled_count
            started_count += 1
            if started_count >= 2:
                all_started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled_count += 1
                raise

    handler = CorrectChapterV2(
        unit_of_work=store,
        llm_client=_BlockingClient(),
        snapshot=snap,
        validator=make_validator(),
        max_concurrent_chunks=4,
    )
    run_task = asyncio.create_task(handler(CorrectChapterCommand(doc.id, section.id, task.id)))
    await asyncio.wait_for(all_started.wait(), timeout=1.0)
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task
    assert cancelled_count >= 2


@pytest.mark.asyncio
async def test_parallel_review_wave_and_recursive_split_and_partial_failure():
    # 10 blocks so b[0], b[1] (chunk 1) and b[7], b[8] (chunk 2) are completely disjoint (>2 apart)
    store, doc, section, run, snap, task = _build_parallel_v2_harness(num_blocks=10, max_chars=90)
    b = section.blocks

    # Seed awaiting_review candidates for b[0], b[1] (group g1) and b[7], b[8] (group g2)
    with store.transaction() as tx:
        inputs = correction_inputs(tx, doc.id, section.id)
        assert inputs is not None
        g1 = _uid()
        g2 = _uid()
        for gid, c_blocks, unch in (
            (g1, (b[0], b[1]), (b[2].id, b[3].id)),
            (g2, (b[7], b[8]), (b[9].id,)),
        ):
            tx.work.add_attempt(
                CallAttempt(
                    id=gid,
                    book_id=doc.id,
                    state="accepted",
                    conditions_id=inputs.conditions.id,
                    run_id=run.id,
                    task_id=task.id,
                    context={
                        "schema_version": 1,
                        "stage": "chapter_correction",
                        "ordered_block_ids": [blk.id for blk in c_blocks] + list(unch),
                    },
                )
            )
            cands = []
            for blk in c_blocks:
                old_res = inputs.results[blk.id]
                new_text = old_res.translated_text.replace("старое", "исправленное")
                new_res = replace(old_res, translated_text=new_text)
                payload = json.loads(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "book_id": doc.id,
                            "run_id": run.id,
                            "conditions_id": inputs.conditions.id,
                            "section_id": section.id,
                            "block_id": blk.id,
                            "input_sha256": inputs.checksums[blk.id],
                            "input_generation": inputs.input_generations[blk.id],
                            "group_id": gid,
                            "proposal_attempt_id": gid,
                            "context_sha256": inputs.context_sha256,
                            "source_binding": inputs.bindings[blk.id],
                            "original": {"text": blk.text},
                            "current_result": asdict(old_res),
                            "result": asdict(new_res),
                            "proposal": {
                                "block_id": blk.id,
                                "status": "proposed",
                                "translated_text": new_text,
                                "glossary_hints": [],
                                "language_notes": [],
                                "issues": [
                                    {
                                        "field_path": "translated_text",
                                        "source_quote": "Sentence",
                                        "current_evidence": {
                                            "kind": "quote",
                                            "field_path": "translated_text",
                                            "quote": "старое",
                                        },
                                        "problem": "Точность",
                                        "minimal_fix_reason": "Минимальная правка",
                                    }
                                ],
                            },
                            "evidence_valid": True,
                        },
                        ensure_ascii=False,
                    )
                )
                cid = _uid()
                cands.append(
                    CorrectionCandidate(
                        cid,
                        doc.id,
                        run.id,
                        inputs.conditions.id,
                        section.id,
                        blk.id,
                        inputs.checksums[blk.id],
                        inputs.input_generations[blk.id],
                        canonical_sha(payload),
                        payload,
                        gid,
                        gid,
                    )
                )
            tx.work.add_correction_candidates(cands)
            tx.work.bind(
                "correction_group",
                gid,
                book_id=doc.id,
                conditions_id=inputs.conditions.id,
                attempt_id=gid,
                payload={
                    "schema_version": 1,
                    "run_id": run.id,
                    "section_id": section.id,
                    "manifest": inputs.manifest,
                    "block_ids": [blk.id for blk in c_blocks] + list(unch),
                    "unchanged_block_ids": list(unch),
                    "candidate_ids": [c.candidate_id for c in cands],
                },
            )

    in_flight = 0
    max_in_flight = 0
    both_started = asyncio.Event()
    split_triggered = False
    fail_chunk2_once = True
    cancelled_in_review = 0

    class _ParallelReviewClient:
        async def generate(self, request):
            nonlocal in_flight, max_in_flight, split_triggered, fail_chunk2_once, cancelled_in_review
            if request.stage.value == "chapter_correction_review":
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                if in_flight >= 2:
                    both_started.set()
                try:
                    try:
                        await asyncio.wait_for(both_started.wait(), timeout=1.0)
                    except TimeoutError:
                        pass
                    # Chunk 1 (b[0], b[1]) hits LLMContextCapacityError -> recursive split MUST preserve watched_block_ids!
                    if set(request.ordered_block_ids) == {b[0].id, b[1].id} and not split_triggered:
                        split_triggered = True
                        raise LLMContextCapacityError("split this review chunk")
                    # Chunk 2 (b[7], b[8]) fails once on first pass -> Chunk 1 MUST still complete cleanly!
                    if set(request.ordered_block_ids) == {b[7].id, b[8].id} and fail_chunk2_once:
                        fail_chunk2_once = False
                        raise LLMProviderError("review chunk 2 transient error")
                    await asyncio.sleep(0.02)
                    _record_validated_attempt(store, request, task)
                    return LLMResponse(
                        payload=ChapterCorrectionReviewResponse(
                            candidates=tuple(
                                CorrectionVerdict(
                                    candidate_id=cid,
                                    proposal_sha256=sha,
                                    verdict="confirmed",
                                    error_supported=True,
                                    evidence_valid=True,
                                    minimal=True,
                                    no_semantic_loss=True,
                                    reason="Подтверждено",
                                )
                                for cid, sha in request.correction_candidate_refs
                            )
                        ),
                        model=snap.model,
                        provider="openai_compatible",
                        raw_content="{}",
                        call_context=request.call_context,
                    )
                except asyncio.CancelledError:
                    cancelled_in_review += 1
                    raise
                finally:
                    in_flight -= 1
            # Propose remaining blocks (b[4], b[5], b[6]) as unchanged on retry pass
            _record_validated_attempt(store, request, task)
            return LLMResponse(
                payload=ChapterCorrectionV2Response(
                    blocks=tuple(
                        UnchangedBlockResponse(block_id=bid)
                        for bid in request.ordered_block_ids
                    )
                ),
                model=snap.model,
                provider="openai_compatible",
                raw_content="{}",
                call_context=request.call_context,
            )

    handler = CorrectChapterV2(
        unit_of_work=store,
        llm_client=_ParallelReviewClient(),
        snapshot=snap,
        validator=make_validator(),
        max_concurrent_chunks=4,
    )
    cmd = CorrectChapterCommand(doc.id, section.id, task.id)

    # First run: chunk 2 raises transient error, while chunk 1 splits recursively AND commits cleanly!
    with pytest.raises(LLMProviderError, match="review chunk 2 transient error"):
        await handler(cmd)

    assert max_in_flight >= 2
    assert split_triggered is True
    assert cancelled_in_review == 0
    assert "исправленное" in store.results[(run.id, b[0].id)].translated_text
    assert "исправленное" in store.results[(run.id, b[1].id)].translated_text

    # Retry run: finishes chunk 2 review + proposes remaining blocks cleanly without false interrupted
    await handler(cmd)
    assert "исправленное" in store.results[(run.id, b[7].id)].translated_text
    assert "исправленное" in store.results[(run.id, b[8].id)].translated_text
    with store.transaction() as tx:
        assert correction_coverage_complete(tx, doc.id) is True


# ---------------------------------------------------------------------------
# 7. Legacy V1 regression test: CorrectionSequence.run_task with CorrectionSnapshot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_correction_sequence_run_task_with_legacy_v1_snapshot_does_not_raise_type_error(
    monkeypatch,
):
    import linguary.application.use_cases.correct_chapter as mod

    v1_snap = _v1_snapshot()
    settings = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.example.com/v1",
            model="gpt-test",
            api_key="sk-test",
            max_correction_request_bytes=84_000,
        )
    )
    conditions = BookConditions(_uid(), "book-v1", 1, {"schema_version": 1}, datetime.now(UTC))
    task = ProcessingTask(
        id=_uid(),
        book_id="book-v1",
        task_type=TaskType.CHAPTER_CORRECTION,
        scope_id="sec-1",
        operation_id="op-v1",
        status=TaskStatus.RUNNING,
    )

    class _FakeUoW:
        @contextmanager
        def transaction(self):
            yield SimpleNamespace(
                work=SimpleNamespace(
                    get_binding=lambda kind, eid: {"payload_json": {"run_id": "run-v1"}},
                    get_conditions=lambda cid: conditions,
                )
            )

    class _FakeResolver:
        @asynccontextmanager
        async def lease(self, _run_id):
            yield SimpleNamespace(
                llm_client=SimpleNamespace(),
                snapshot=v1_snap,
                settings=settings,
                conditions_id=conditions.id,
            )

    called_with = {}

    async def _fake_call(self, command):
        called_with["max_concurrent_chunks"] = self._max_concurrent_chunks
        called_with["max_request_bytes"] = self._max_request_bytes
        called_with["command"] = command

    monkeypatch.setattr(mod.CorrectChapter, "__call__", _fake_call)
    monkeypatch.setattr(mod, "complete_processing", lambda *args, **kwargs: None)

    seq = CorrectionSequence(
        unit_of_work=_FakeUoW(),
        queue=SimpleNamespace(),
        runtime_resolver=_FakeResolver(),
        validator_factory=lambda _settings, _conditions: make_validator(),
    )
    await seq.run_task(task)
    assert called_with["max_request_bytes"] == 84_000
    assert called_with["max_concurrent_chunks"] >= 1
    assert called_with["command"] == CorrectChapterCommand(task.book_id, task.scope_id, task.id)


# ---------------------------------------------------------------------------
# 8. QA-P2.1: Additional is_flagged_for_correction edge cases
# ---------------------------------------------------------------------------


def test_is_flagged_for_correction_paragraph_stanzas_critical_anchor_and_a2_boundaries():
    section = make_analysis_section(
        texts=(
            # b0..b3: 4-line PARAGRAPH verse stanza (NOT BlockType.POEM) -> criterion #3
            "Oh, you may not think I am pretty,",
            "But do not judge on what you see,",
            "I will eat myself if you can find",
            "A smarter hat than me.",
            # b4: owner of critical explanation difficulty, b5: non-owner anchor of same difficulty -> criterion #4
            "The ancient cloak gleamed softly in the dark.",
            "Its silver hem trailed across the stone floor.",
            # b6: GLOSSARY_ONLY with exactly 4 non-core A2 words -> NOT flagged (< 5)
            "He bewildered reluctantly consequently grimaced.",
            # b7: GLOSSARY_ONLY with 5 non-core A2 words -> flagged for en+a2, NOT for b2 or non-en
            "He bewildered reluctantly consequently grimaced vehemently.",
        )
    )
    doc_en = make_analysis_document((section,))
    doc_fr = replace(doc_en, source_language="fr")
    b = section.blocks

    plan = TreatmentPlan.of_treatments(
        section.id,
        tuple(
            (
                blk.id,
                BlockTreatment.GLOSSARY_ONLY if idx in (6, 7) else BlockTreatment.TRANSLATE,
            )
            for idx, blk in enumerate(b)
        ),
    )
    content_plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(
            Difficulty(
                id="diff-crit-vocab",
                anchors=(
                    SourceAnchor(block_id=b[4].id, start=4, end=17, quote="ancient cloak"),
                    SourceAnchor(block_id=b[5].id, start=4, end=14, quote="silver hem"),
                ),
                owner_block_id=b[4].id,
                kind="vocabulary",
                priority="critical",
                help_kind="explanation",
                required_points=(RequiredPoint(id="p1", description="Древний плащ"),),
            ),
        ),
    )
    analysis = ChapterAnalysis.create(
        id="an-edge",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(blk.id for blk in b),
        content_plan=content_plan,
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc_en.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    snap = _v2_snapshot()
    results = {
        blk.id: (
            BlockProcessingResult(
                block_id=blk.id,
                treatment=BlockTreatment.GLOSSARY_ONLY,
                translated_text=None,
                glossary_hints=(GlossaryHint(original="bewildered", translation="озадаченный"),),
            )
            if idx in (6, 7)
            else BlockProcessingResult(
                block_id=blk.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=f"Перевод {idx}.",
            )
        )
        for idx, blk in enumerate(b)
    }
    bindings = {blk.id: {"book_id": doc_en.id} for blk in b}

    def _make_inputs(doc: CanonicalDocument, reader_level: str) -> CorrectionInputs:
        cond = BookConditions(
            id=_uid(),
            book_id=doc.id,
            revision=1,
            payload={
                "schema_version": 1,
                "reader_level": reader_level,
                "english_help": False,
                "versions": {"validators": 3},
            },
            created_at=datetime.now(UTC),
        )
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=cond,
            snapshot=snap,
            blocks=b,
            results=results,
            bindings=bindings,
            input_generations={blk.id: 1 for blk in b},
            correction_mode="flagged_only",
        )

    inputs_en_a2 = _make_inputs(doc_en, "a2")
    # 1. PARAGRAPH stanza lines b[0..3] flagged despite BlockType.PARAGRAPH
    for idx in range(4):
        assert b[idx].type is BlockType.PARAGRAPH
        assert is_flagged_for_correction(b[idx], inputs_en_a2) is True
    # 2. priority="critical" + help_kind="explanation" flags ONLY owner b[4], NOT contextual anchor b[5]
    assert is_flagged_for_correction(b[4], inputs_en_a2) is True
    assert is_flagged_for_correction(b[5], inputs_en_a2) is False
    # 3. len(non_core) == 4 is NOT flagged (< 5)
    assert is_flagged_for_correction(b[6], inputs_en_a2) is False
    # 4. len(non_core) == 5 IS flagged for en + a2
    assert is_flagged_for_correction(b[7], inputs_en_a2) is True
    # 5. reader_level="b2" is NOT flagged for GLOSSARY_ONLY #5c
    inputs_en_b2 = _make_inputs(doc_en, "b2")
    assert is_flagged_for_correction(b[7], inputs_en_b2) is False
    # 6. Non-English book (source_language="fr") with reader_level="a2" is NOT flagged for #5c
    inputs_fr_a2 = _make_inputs(doc_fr, "a2")
    assert is_flagged_for_correction(b[7], inputs_fr_a2) is False


# ---------------------------------------------------------------------------
# 9. P0-1 regression on CorrectChapter._candidates + QA-P1.3 italic escalation
# ---------------------------------------------------------------------------


def test_correct_chapter_candidates_strips_inline_italics_on_restore_and_preserves_note_id():
    from linguary.application.correction_dto import ChapterCorrectionResponse, CorrectedBlockResponse
    from linguary.application.llm_dto import GlossaryHintResponse, LanguageNoteResponse
    from linguary.application.use_cases.correct_chapter import CorrectChapter
    from linguary.domain import InlineAnnotation, InlineAnnotationType, LanguageNote

    source = "Never touch that old cauldron."
    blk = DocumentBlock.create(
        document_id="book-1",
        section_id="sec-p0",
        type=BlockType.PARAGRAPH,
        order=0,
        text=source,
        source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
        inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 5),),
    )
    section = DocumentSection(
        id="sec-p0",
        document_id="book-1",
        order=0,
        title="Chapter 1",
        source_resource_path="ch1.xhtml",
        blocks=(blk,),
    )
    doc = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(section.id, ((blk.id, BlockTreatment.TRANSLATE),))
    analysis = ChapterAnalysis.create(
        id="an-p0",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(blk.id,),
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={"schema_version": 1, "versions": {"validators": 3}},
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    store = _MiniMemoryStore(doc, analysis, conditions=conditions)
    store.runs[run.id] = run
    prev = BlockProcessingResult(
        block_id=blk.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Никогда не трогай этот старый котёл.",
        glossary_hints=(GlossaryHint(original="Never", translation="никогда"),),
        language_notes=(
            LanguageNote(
                id="ln-ch01-007",
                block_id=blk.id,
                original_excerpt="Never touch",
                note="Эмфатический запрет.",
                translated_excerpt="Никогда не трогай",
            ),
        ),
    )
    snap = _v2_snapshot()
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=snap,
        blocks=(blk,),
        results={blk.id: prev},
        bindings={blk.id: {"book_id": doc.id}},
        input_generations={blk.id: 1},
    )
    response = ChapterCorrectionResponse(
        blocks=(
            CorrectedBlockResponse(
                block_id=blk.id,
                translated_text="<i>Никогда</i> не трогай этот старый котёл.",
                glossary_hints=(
                    GlossaryHintResponse(
                        original="<i>Never</i>",
                        translation="<i>никогда</i>",
                        note="<i>усиление</i>",
                    ),
                ),
                language_notes=(
                    LanguageNoteResponse(
                        source_block_id=blk.id,
                        original_excerpt="<i>Never</i> touch",
                        note="Эмфатический запрет в диалоге.",
                        translated_excerpt="<i>Никогда</i> не трогай",
                    ),
                ),
            ),
        )
    )
    handler = CorrectChapter(
        unit_of_work=store,
        llm_client=SimpleNamespace(),
        snapshot=snap,
        validator=make_validator(),
    )
    with store.transaction() as tx:
        candidates = handler._candidates(tx, inputs, response)
    assert len(candidates) == 1
    cand = candidates[0]
    assert cand.translated_text == "<i>Никогда</i> не трогай этот старый котёл."
    assert cand.glossary_hints[0].original == "Never"
    assert "<i>" not in cand.glossary_hints[0].original
    # Existing note ID ln-ch01-007 preserved via strip_inline_italics matching, and <i> stripped!
    assert cand.language_notes[0].id == "ln-ch01-007"
    assert cand.language_notes[0].original_excerpt == "Never touch"
    assert cand.language_notes[0].translated_excerpt == "Никогда не трогай"
    assert "<i>" not in cand.language_notes[0].original_excerpt
    assert "<i>" not in (cand.language_notes[0].translated_excerpt or "")


@pytest.mark.asyncio
async def test_missing_italics_warning_escalates_in_flagged_only_and_correction_restores_italics():
    from linguary.application.correction_dto import CorrectionIssue, ProposedBlockResponse
    from linguary.application.llm_dto import BlockResultResponse, TranslationResultResponse
    from linguary.domain import InlineAnnotation, InlineAnnotationType, TranslationUnit

    blk_italic = DocumentBlock.create(
        document_id="book-1",
        section_id="sec-it",
        type=BlockType.PARAGRAPH,
        order=0,
        text="Never say that again.",
        source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
        inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 5),),
    )
    blk_plain = DocumentBlock.create(
        document_id="book-1",
        section_id="sec-it",
        type=BlockType.PARAGRAPH,
        order=1,
        text="The door closed quietly.",
        source_reference=SourceReference("ch1.xhtml", "/body/p[2]"),
    )
    section = DocumentSection(
        id="sec-it",
        document_id="book-1",
        order=0,
        title="Chapter 1",
        source_resource_path="ch1.xhtml",
        blocks=(blk_italic, blk_plain),
    )
    doc = make_analysis_document((section,))
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((blk_italic.id, BlockTreatment.TRANSLATE), (blk_plain.id, BlockTreatment.TRANSLATE)),
    )
    analysis = ChapterAnalysis.create(
        id="an-it",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(blk_italic.id, blk_plain.id),
    )
    snap = _v2_snapshot()
    conditions = BookConditions(
        id=_uid(),
        book_id=doc.id,
        revision=1,
        payload={"schema_version": 1, "versions": {"validators": 3}},
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id=_uid(),
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="openai_compatible", model="gpt-test"),
    )
    validator = make_validator()
    unit = TranslationUnit.of_blocks(id="u-it", blocks=(blk_italic, blk_plain), plan=plan)
    # Step 1: initial translation drops <i> on blk_italic -> validator emits missing-italics warning
    initial_results = validator.validate(
        TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=blk_italic.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="Никогда больше так не говори.",
                ),
                BlockResultResponse(
                    source_block_id=blk_plain.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="Дверь тихо закрылась.",
                ),
            )
        ),
        unit=unit,
        target_language="ru",
        note_id_factory=lambda: "ln-ch01-001",
    )
    assert any("курсив" in w.message.lower() for w in initial_results[0].warnings)
    assert initial_results[1].warnings == ()

    store = _MiniMemoryStore(doc, analysis, conditions=conditions)
    store.runs[run.id] = run
    with store.transaction() as tx:
        tx.work.bind(
            "run",
            run.id,
            book_id=doc.id,
            conditions_id=conditions.id,
            payload={
                "schema_version": 1,
                "correction_mode": "flagged_only",
                "correction": snap.to_payload(),
            },
        )
        tx.results.replace_results(run.id, initial_results)
        for blk in (blk_italic, blk_plain):
            tx.work.bind(
                "result",
                f"{run.id}:{blk.id}",
                book_id=doc.id,
                conditions_id=conditions.id,
                attempt_id=_uid(),
                artifact_revision_id=_uid(),
                payload={"schema_version": 1},
            )
        tasks = reconcile_corrections(tx, doc.id)
        assert len(tasks) == 1
        task = replace(tasks[0], status=TaskStatus.RUNNING, attempts=1)
        tx.tasks.save(task)

    propose_blocks_seen: list[tuple[str, ...]] = []

    class _ItalicFixClient:
        async def generate(self, request):
            _record_validated_attempt(store, request, task)
            if request.stage.value == "chapter_correction":
                propose_blocks_seen.append(request.ordered_block_ids)
                return LLMResponse(
                    payload=ChapterCorrectionV2Response(
                        blocks=(
                            ProposedBlockResponse(
                                block_id=blk_italic.id,
                                translated_text="<i>Никогда</i> больше так не говори.",
                                issues=(
                                    CorrectionIssue(
                                        field_path="translated_text",
                                        source_quote="Never",
                                        current_evidence=CurrentQuoteEvidence(
                                            field_path="translated_text",
                                            quote="Никогда",
                                        ),
                                        problem="Потерян курсив оригинала на слове Never.",
                                        minimal_fix_reason="Вернуть тег <i>…</i>.",
                                    ),
                                ),
                            ),
                        )
                    ),
                    model=snap.model,
                    provider="openai_compatible",
                    raw_content="{}",
                    call_context=request.call_context,
                )
            return LLMResponse(
                payload=ChapterCorrectionReviewResponse(
                    candidates=tuple(
                        CorrectionVerdict(
                            candidate_id=cid,
                            proposal_sha256=sha,
                            verdict="confirmed",
                            error_supported=True,
                            evidence_valid=True,
                            minimal=True,
                            no_semantic_loss=True,
                            reason="Курсив восстановлен корректно.",
                        )
                        for cid, sha in request.correction_candidate_refs
                    )
                ),
                model=snap.model,
                provider="openai_compatible",
                raw_content="{}",
                call_context=request.call_context,
            )

    handler = CorrectChapterV2(
        unit_of_work=store,
        llm_client=_ItalicFixClient(),
        snapshot=snap,
        validator=validator,
    )
    await handler(CorrectChapterCommand(doc.id, section.id, task.id))
    # Only blk_italic was escalated in flagged_only (blk_plain was skipped)!
    assert propose_blocks_seen == [(blk_italic.id,)]
    fixed = store.results[(run.id, blk_italic.id)]
    assert fixed.translated_text == "<i>Никогда</i> больше так не говори."
    assert fixed.warnings == ()


# ---------------------------------------------------------------------------
# 10. QA-P1.1 & S3-P2-2: Parallel review barrier happy-path, cancel, same group_id, multi-error logging
# ---------------------------------------------------------------------------


def _seed_review_candidate_group(
    store: _MiniMemoryStore,
    doc: CanonicalDocument,
    section: DocumentSection,
    run: ProcessingRun,
    task: ProcessingTask,
    *,
    group_id: str,
    candidate_blocks: tuple[DocumentBlock, ...],
    unchanged_block_ids: tuple[str, ...],
) -> tuple[CorrectionCandidate, ...]:
    with store.transaction() as tx:
        inputs = correction_inputs(tx, doc.id, section.id)
        assert inputs is not None
        tx.work.add_attempt(
            CallAttempt(
                id=group_id,
                book_id=doc.id,
                state="accepted",
                conditions_id=inputs.conditions.id,
                run_id=run.id,
                task_id=task.id,
                context={
                    "schema_version": 1,
                    "stage": "chapter_correction",
                    "ordered_block_ids": [blk.id for blk in candidate_blocks] + list(unchanged_block_ids),
                },
            )
        )
        cands: list[CorrectionCandidate] = []
        for blk in candidate_blocks:
            old_res = inputs.results[blk.id]
            new_text = (old_res.translated_text or "").replace("старое", "исправленное")
            new_res = replace(old_res, translated_text=new_text)
            payload = json.loads(
                json.dumps(
                    {
                        "schema_version": 1,
                        "book_id": doc.id,
                        "run_id": run.id,
                        "conditions_id": inputs.conditions.id,
                        "section_id": section.id,
                        "block_id": blk.id,
                        "input_sha256": inputs.checksums[blk.id],
                        "input_generation": inputs.input_generations[blk.id],
                        "group_id": group_id,
                        "proposal_attempt_id": group_id,
                        "context_sha256": inputs.context_sha256,
                        "source_binding": inputs.bindings[blk.id],
                        "original": {"text": blk.text},
                        "current_result": asdict(old_res),
                        "result": asdict(new_res),
                        "proposal": {
                            "block_id": blk.id,
                            "status": "proposed",
                            "translated_text": new_text,
                            "glossary_hints": [],
                            "language_notes": [],
                            "issues": [
                                {
                                    "field_path": "translated_text",
                                    "source_quote": "Sentence",
                                    "current_evidence": {
                                        "kind": "quote",
                                        "field_path": "translated_text",
                                        "quote": "старое",
                                    },
                                    "problem": "Точность",
                                    "minimal_fix_reason": "Минимальная правка",
                                }
                            ],
                        },
                        "evidence_valid": True,
                    },
                    ensure_ascii=False,
                )
            )
            cid = _uid()
            cands.append(
                CorrectionCandidate(
                    cid,
                    doc.id,
                    run.id,
                    inputs.conditions.id,
                    section.id,
                    blk.id,
                    inputs.checksums[blk.id],
                    inputs.input_generations[blk.id],
                    canonical_sha(payload),
                    payload,
                    group_id,
                    group_id,
                )
            )
        tx.work.add_correction_candidates(cands)
        tx.work.bind(
            "correction_group",
            group_id,
            book_id=doc.id,
            conditions_id=inputs.conditions.id,
            attempt_id=group_id,
            payload={
                "schema_version": 1,
                "run_id": run.id,
                "section_id": section.id,
                "manifest": inputs.manifest,
                "block_ids": [blk.id for blk in candidate_blocks] + list(unchanged_block_ids),
                "unchanged_block_ids": list(unchanged_block_ids),
                "candidate_ids": [c.candidate_id for c in cands],
            },
        )
    return tuple(cands)


@pytest.mark.asyncio
async def test_parallel_review_wave_barrier_happy_path_commits_second_chunk_after_manifest_changes():
    # 10 blocks; chunk 1 = (b[0],), chunk 2 = (b[7],) -> disjoint (>2 apart), same wave!
    store, doc, section, run, snap, task = _build_parallel_v2_harness(num_blocks=10, max_chars=45)
    b = section.blocks
    _seed_review_candidate_group(
        store, doc, section, run, task,
        group_id=_uid(), candidate_blocks=(b[0],), unchanged_block_ids=(b[1].id,),
    )
    _seed_review_candidate_group(
        store, doc, section, run, task,
        group_id=_uid(), candidate_blocks=(b[7],), unchanged_block_ids=(b[8].id,),
    )

    in_flight = 0
    max_in_flight = 0
    both_started = asyncio.Event()
    chunk1_committed = asyncio.Event()

    class _BarrierReviewClient:
        async def generate(self, request):
            nonlocal in_flight, max_in_flight
            if request.stage.value == "chapter_correction_review":
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                if in_flight >= 2:
                    both_started.set()
                try:
                    await asyncio.wait_for(both_started.wait(), timeout=2.0)
                    # Delay chunk 2 until chunk 1 has ALREADY committed and mutated current.manifest!
                    if b[7].id in request.ordered_block_ids:
                        await asyncio.wait_for(chunk1_committed.wait(), timeout=2.0)
                        assert "исправленное" in store.results[(run.id, b[0].id)].translated_text
                    _record_validated_attempt(store, request, task)
                    return LLMResponse(
                        payload=ChapterCorrectionReviewResponse(
                            candidates=tuple(
                                CorrectionVerdict(
                                    candidate_id=cid,
                                    proposal_sha256=sha,
                                    verdict="confirmed",
                                    error_supported=True,
                                    evidence_valid=True,
                                    minimal=True,
                                    no_semantic_loss=True,
                                    reason="Ок",
                                )
                                for cid, sha in request.correction_candidate_refs
                            )
                        ),
                        model=snap.model,
                        provider="openai_compatible",
                        raw_content="{}",
                        call_context=request.call_context,
                    )
                finally:
                    in_flight -= 1
            # Propose remaining blocks as unchanged
            _record_validated_attempt(store, request, task)
            return LLMResponse(
                payload=ChapterCorrectionV2Response(
                    blocks=tuple(UnchangedBlockResponse(block_id=bid) for bid in request.ordered_block_ids)
                ),
                model=snap.model,
                provider="openai_compatible",
                raw_content="{}",
                call_context=request.call_context,
            )

    # Hook store._tx to set chunk1_committed right after b[0] is replaced in results
    orig_tx = store._tx

    def _watching_tx():
        tx = orig_tx()
        orig_rr = tx.results.replace_results

        def _wrapped_rr(run_id, results):
            orig_rr(run_id, results)
            if any(r.block_id == b[0].id for r in results):
                chunk1_committed.set()

        tx.results.replace_results = _wrapped_rr
        return tx

    store._tx = _watching_tx  # type: ignore[method-assign]
    handler = CorrectChapterV2(
        unit_of_work=store,
        llm_client=_BarrierReviewClient(),
        snapshot=snap,
        validator=make_validator(),
        max_concurrent_chunks=4,
    )
    await handler(CorrectChapterCommand(doc.id, section.id, task.id))

    assert max_in_flight == 2
    assert chunk1_committed.is_set()
    assert "исправленное" in store.results[(run.id, b[0].id)].translated_text
    assert "исправленное" in store.results[(run.id, b[7].id)].translated_text
    with store.transaction() as tx:
        assert correction_coverage_complete(tx, doc.id) is True


@pytest.mark.asyncio
async def test_parallel_review_wave_propagates_external_cancellation():
    store, doc, section, run, snap, task = _build_parallel_v2_harness(num_blocks=10, max_chars=45)
    b = section.blocks
    _seed_review_candidate_group(
        store, doc, section, run, task,
        group_id=_uid(), candidate_blocks=(b[0],), unchanged_block_ids=(),
    )
    _seed_review_candidate_group(
        store, doc, section, run, task,
        group_id=_uid(), candidate_blocks=(b[7],), unchanged_block_ids=(),
    )

    both_started = asyncio.Event()
    started = 0
    cancelled = 0

    class _BlockingReviewClient:
        async def generate(self, request):
            nonlocal started, cancelled
            started += 1
            if started >= 2:
                both_started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled += 1
                raise

    handler = CorrectChapterV2(
        unit_of_work=store,
        llm_client=_BlockingReviewClient(),
        snapshot=snap,
        validator=make_validator(),
        max_concurrent_chunks=4,
    )
    run_task = asyncio.create_task(handler(CorrectChapterCommand(doc.id, section.id, task.id)))
    await asyncio.wait_for(both_started.wait(), timeout=2.0)
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task
    assert cancelled >= 2


@pytest.mark.asyncio
async def test_parallel_review_two_chunks_from_same_group_id_writes_unchanged_checks_on_last_commit():
    store, doc, section, run, snap, task = _build_parallel_v2_harness(num_blocks=10, max_chars=45)
    b = section.blocks
    shared_gid = _uid()
    # Both b[0] and b[7] belong to the SAME group_id, with unchanged b[3] disjoint from both!
    _seed_review_candidate_group(
        store, doc, section, run, task,
        group_id=shared_gid,
        candidate_blocks=(b[0], b[7]),
        unchanged_block_ids=(b[3].id,),
    )

    in_flight = 0
    max_in_flight = 0
    both_started = asyncio.Event()
    chunk1_committed = asyncio.Event()
    unchanged_present_after_first = None

    class _SharedGroupReviewClient:
        async def generate(self, request):
            nonlocal in_flight, max_in_flight
            if request.stage.value == "chapter_correction_review":
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                if in_flight >= 2:
                    both_started.set()
                try:
                    await asyncio.wait_for(both_started.wait(), timeout=2.0)
                    if b[7].id in request.ordered_block_ids:
                        await asyncio.wait_for(chunk1_committed.wait(), timeout=2.0)
                    _record_validated_attempt(store, request, task)
                    return LLMResponse(
                        payload=ChapterCorrectionReviewResponse(
                            candidates=tuple(
                                CorrectionVerdict(
                                    candidate_id=cid,
                                    proposal_sha256=sha,
                                    verdict="confirmed",
                                    error_supported=True,
                                    evidence_valid=True,
                                    minimal=True,
                                    no_semantic_loss=True,
                                    reason="Ок",
                                )
                                for cid, sha in request.correction_candidate_refs
                            )
                        ),
                        model=snap.model,
                        provider="openai_compatible",
                        raw_content="{}",
                        call_context=request.call_context,
                    )
                finally:
                    in_flight -= 1
            _record_validated_attempt(store, request, task)
            return LLMResponse(
                payload=ChapterCorrectionV2Response(
                    blocks=tuple(UnchangedBlockResponse(block_id=bid) for bid in request.ordered_block_ids)
                ),
                model=snap.model,
                provider="openai_compatible",
                raw_content="{}",
                call_context=request.call_context,
            )

    orig_tx = store._tx

    def _watching_tx():
        tx = orig_tx()
        orig_rcc = tx.work.replace_correction_checks

        def _wrapped_rcc(run_id, section_id, checks):
            nonlocal unchanged_present_after_first
            orig_rcc(run_id, section_id, checks)
            if any(c.block_id == b[0].id for c in checks) and not chunk1_committed.is_set():
                unchanged_present_after_first = any(
                    c.block_id == b[3].id and c.basis == "unchanged"
                    for c in store.checks.get((run_id, section_id), {}).values()
                )
                chunk1_committed.set()

        tx.work.replace_correction_checks = _wrapped_rcc
        return tx

    store._tx = _watching_tx  # type: ignore[method-assign]
    handler = CorrectChapterV2(
        unit_of_work=store,
        llm_client=_SharedGroupReviewClient(),
        snapshot=snap,
        validator=make_validator(),
        max_concurrent_chunks=4,
    )
    await handler(CorrectChapterCommand(doc.id, section.id, task.id))

    assert max_in_flight == 2
    # After chunk 1 commits, b[7] is still awaiting_review so unchanged b[3] is NOT checked yet.
    assert unchanged_present_after_first is False
    # After chunk 2 commits, b[3] gets its unchanged check from shared_gid!
    with store.transaction() as tx:
        checks_by_block = {c.block_id: c for c in tx.work.correction_checks(run.id, section.id)}
        assert checks_by_block[b[3].id].basis == "unchanged"
        assert checks_by_block[b[3].id].attempt_id == shared_gid
        assert checks_by_block[b[0].id].basis == "confirmed"
        assert checks_by_block[b[7].id].basis == "confirmed"
        assert correction_coverage_complete(tx, doc.id) is True


@pytest.mark.asyncio
async def test_parallel_propose_and_review_log_all_chunk_failures_when_multiple_fail(
    caplog: pytest.LogCaptureFixture,
):
    import logging

    # 1. Propose wave with 2 failing chunks logs both warnings
    store_p, doc_p, section_p, _run_p, snap_p, task_p = _build_parallel_v2_harness(
        num_blocks=2, max_chars=45
    )

    class _AllFailClient:
        def __init__(self, prefix: str) -> None:
            self._prefix = prefix
            self._n = 0

        async def generate(self, request):
            self._n += 1
            raise LLMProviderError(f"{self._prefix}-{self._n}")

    caplog.set_level(logging.WARNING, logger="linguary.application.use_cases.correct_chapter")
    handler_p = CorrectChapterV2(
        unit_of_work=store_p,
        llm_client=_AllFailClient("propose-err"),
        snapshot=snap_p,
        validator=make_validator(),
        max_concurrent_chunks=4,
    )
    with pytest.raises(LLMProviderError, match="propose-err-1"):
        await handler_p(CorrectChapterCommand(doc_p.id, section_p.id, task_p.id))
    assert any("propose-err-1" in rec.message for rec in caplog.records)
    assert any("propose-err-2" in rec.message for rec in caplog.records)

    # 2. Review wave with 2 failing chunks logs both warnings
    caplog.clear()
    store_r, doc_r, section_r, run_r, snap_r, task_r = _build_parallel_v2_harness(
        num_blocks=10, max_chars=45
    )
    br = section_r.blocks
    _seed_review_candidate_group(
        store_r, doc_r, section_r, run_r, task_r,
        group_id=_uid(), candidate_blocks=(br[0],), unchanged_block_ids=(),
    )
    _seed_review_candidate_group(
        store_r, doc_r, section_r, run_r, task_r,
        group_id=_uid(), candidate_blocks=(br[7],), unchanged_block_ids=(),
    )
    handler_r = CorrectChapterV2(
        unit_of_work=store_r,
        llm_client=_AllFailClient("review-err"),
        snapshot=snap_r,
        validator=make_validator(),
        max_concurrent_chunks=4,
    )
    with pytest.raises(LLMProviderError, match="review-err-1"):
        await handler_r(CorrectChapterCommand(doc_r.id, section_r.id, task_r.id))
    assert any("review-err-1" in rec.message for rec in caplog.records)
    assert any("review-err-2" in rec.message for rec in caplog.records)
