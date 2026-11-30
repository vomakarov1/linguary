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
            "A passage with fragment help.",  # b6: fragment_assistances -> criterion #5b
            "He bewildered reluctantly consequently.",  # b7: GLOSSARY_ONLY + >=3 non-core A2 words -> criterion #5c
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
