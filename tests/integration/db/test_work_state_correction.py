"""Integration tests for SqlAlchemyWorkRepository correction auto_rejected and rejected checks."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import UTC, datetime
import json
from uuid import uuid4

import pytest
from persistence_factories import make_book, make_document, make_run, make_translated_result
from sqlalchemy import update

from linguary.adapters.db.models import ArtifactRevisionRow, CorrectionCandidateRow
from linguary.application.correction import (
    CorrectionInputs,
    _restore_correction_checks,
    unchecked_blocks,
)
from linguary.application.correction_dto import CORRECTION_VERSIONS_V2, CorrectionSnapshotV2
from linguary.domain import ChapterAnalysis, TreatmentPlan
from linguary.domain.book_conditions import BookConditions, WorkStateError, freeze, thaw
from linguary.domain.content_plan import canonical_sha
from linguary.domain.correction import (
    AUTO_REJECTED_AUDIT_KEYS,
    AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
    CORRECTION_POLICY_VERSION_V2,
    REVIEW_ARTIFACT_KEY,
    CorrectionCandidate,
    CorrectionCheck,
    strip_review_metadata,
)
from linguary.domain.recovery import CallAttempt


def _uid() -> str:
    return str(uuid4())


def _snapshot() -> CorrectionSnapshotV2:
    return CorrectionSnapshotV2(
        model="gpt-test",
        route={
            "provider": "openai_compatible",
            "base_url": "https://example.test/v1",
            "proxy": "",
            "route_id": "route-1",
        },
        parameters={
            "temperature": 0.2,
            "max_output_tokens": 1000,
            "timeout_seconds": 30,
            "max_attempts": 1,
            "max_unit_source_chars": 4000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt="Propose.",
        review_prompt="Review.",
        versions=CORRECTION_VERSIONS_V2,
        policy_version=CORRECTION_POLICY_VERSION_V2,
    )


def _setup_v2_candidate(uow, *, evidence_valid: bool = True, run_id: str | None = None):
    doc = make_document()
    section = doc.ordered_sections[0]
    block = section.ordered_blocks[0]
    run = make_run(run_id=run_id or _uid())
    snap = _snapshot()
    results_map = {
        b.id: replace(make_translated_result(block_id=b.id), language_notes=())
        for b in section.ordered_blocks
    }
    result = results_map[block.id]
    plan = TreatmentPlan.of_treatments(
        section.id, tuple((b.id, results_map[b.id].treatment) for b in section.ordered_blocks)
    )
    analysis = ChapterAnalysis.create(
        id=f"analysis-{run.id}",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(b.id for b in section.ordered_blocks),
    )
    conditions = BookConditions(_uid(), doc.id, 1, {"schema_version": 1}, datetime.now(UTC))
    trans_attempt = CallAttempt(
        _uid(),
        doc.id,
        state="accepted",
        conditions_id=conditions.id,
        run_id=run.id,
        context={"schema_version": 1, "stage": "translate"},
    )
    proposal_attempt = CallAttempt(
        _uid(),
        doc.id,
        state="accepted",
        conditions_id=conditions.id,
        run_id=run.id,
        context={
            "schema_version": 1,
            "stage": "chapter_correction",
            "policy_version": CORRECTION_POLICY_VERSION_V2,
            "ordered_block_ids": [b.id for b in section.ordered_blocks],
        },
    )
    review_attempt = CallAttempt(
        _uid(),
        doc.id,
        state="accepted",
        conditions_id=conditions.id,
        run_id=run.id,
        context={
            "schema_version": 1,
            "stage": "chapter_correction_review",
            "policy_version": CORRECTION_POLICY_VERSION_V2,
            "ordered_block_ids": [block.id],
        },
    )

    with uow.transaction() as tx:
        if tx.books.get(doc.id) is None:
            tx.books.add(make_book(book_id=doc.id))
            tx.documents.save(doc)
        tx.analyses.save(doc.id, analysis)
        tx.runs.add(run)
        latest_cond = tx.work.latest_conditions(doc.id)
        if latest_cond is None:
            tx.work.add_conditions(conditions)
        else:
            conditions = latest_cond
            trans_attempt = CallAttempt(
                _uid(),
                doc.id,
                state="accepted",
                conditions_id=conditions.id,
                run_id=run.id,
                context={"schema_version": 1, "stage": "translate"},
            )
            proposal_attempt = CallAttempt(
                _uid(),
                doc.id,
                state="accepted",
                conditions_id=conditions.id,
                run_id=run.id,
                context={
                    "schema_version": 1,
                    "stage": "chapter_correction",
                    "policy_version": CORRECTION_POLICY_VERSION_V2,
                    "ordered_block_ids": [b.id for b in section.ordered_blocks],
                },
            )
            review_attempt = CallAttempt(
                _uid(),
                doc.id,
                state="accepted",
                conditions_id=conditions.id,
                run_id=run.id,
                context={
                    "schema_version": 1,
                    "stage": "chapter_correction_review",
                    "policy_version": CORRECTION_POLICY_VERSION_V2,
                    "ordered_block_ids": [block.id],
                },
            )
        tx.work.bind(
            "run",
            run.id,
            book_id=doc.id,
            conditions_id=conditions.id,
            payload={"schema_version": 1, "correction": snap.to_payload()},
        )
        tx.work.add_attempt(trans_attempt)
        tx.work.add_attempt(proposal_attempt)
        tx.work.add_attempt(review_attempt)
        res_artifacts = tx.work.archive_artifacts(
            [
                {
                    "book_id": doc.id,
                    "conditions_id": conditions.id,
                    "run_id": run.id,
                    "attempt_id": trans_attempt.id,
                    "kind": "block_result",
                    "scope_id": b.id,
                    "body": {"schema_version": 1, "result": asdict(results_map[b.id])},
                }
                for b in section.ordered_blocks
            ]
        )
        tx.results.replace_results(run.id, tuple(results_map.values()))
        bindings_map = {}
        for b, res_art_id in zip(section.ordered_blocks, res_artifacts, strict=True):
            tx.work.bind(
                "result",
                f"{run.id}:{b.id}",
                book_id=doc.id,
                conditions_id=conditions.id,
                attempt_id=trans_attempt.id,
                artifact_revision_id=res_art_id,
            )
            bindings_map[b.id] = tx.work.get_binding("result", f"{run.id}:{b.id}")
        result_binding = bindings_map[block.id]
        inputs = CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snap,
            blocks=(block,),
            results={block.id: result},
            bindings={block.id: result_binding},
            input_generations={block.id: 1},
        )
        input_sha = inputs.checksums[block.id]
        fingerprint = canonical_sha(
            dict(input_sha256=input_sha, source_result_binding=thaw(result_binding))
        )
        generation = tx.work.observe_correction_input(run.id, block.id, fingerprint)
        assert generation == 1
        candidate_id = _uid()
        payload = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "book_id": doc.id,
                    "run_id": run.id,
                    "conditions_id": conditions.id,
                    "section_id": section.id,
                    "block_id": block.id,
                    "input_sha256": input_sha,
                    "input_generation": generation,
                    "group_id": proposal_attempt.id,
                    "proposal_attempt_id": proposal_attempt.id,
                    "context_sha256": inputs.context_sha256,
                    "source_binding": thaw(result_binding),
                    "original": {"text": block.text},
                    "current_result": asdict(result),
                    "result": asdict(result),
                    "proposal": {"issues": []},
                    "evidence_valid": evidence_valid,
                }
            )
        )
        proposal_sha = canonical_sha(payload)
        candidate = CorrectionCandidate(
            candidate_id=candidate_id,
            book_id=doc.id,
            run_id=run.id,
            conditions_id=conditions.id,
            section_id=section.id,
            block_id=block.id,
            input_sha256=input_sha,
            input_generation=generation,
            proposal_sha256=proposal_sha,
            payload=payload,
            group_id=proposal_attempt.id,
            proposal_attempt_id=proposal_attempt.id,
            state="awaiting_review",
        )
        tx.work.add_correction_candidates((candidate,))

    return {
        "doc": doc,
        "section": section,
        "block": block,
        "run": run,
        "conditions": conditions,
        "snapshot": snap,
        "proposal_attempt": proposal_attempt,
        "review_attempt": review_attempt,
        "candidate": candidate,
        "inputs": inputs,
    }


def test_sqlite_work_state_accepts_auto_rejected_and_restores_rejected_check(unit_of_work) -> None:
    env = _setup_v2_candidate(unit_of_work, evidence_valid=True)
    cand = env["candidate"]
    review_attempt = env["review_attempt"]
    verdict_body = {
        "candidate_id": cand.candidate_id,
        "proposal_sha256": cand.proposal_sha256,
        "verdict": "needs_human",
        "error_supported": False,
        "evidence_valid": True,
        "minimal": True,
        "no_semantic_loss": True,
        "reason": "Ошибки нет, текущий перевод верен.",
    }

    with unit_of_work.transaction() as tx:
        (artifact_id,) = tx.work.archive_artifacts(
            [
                {
                    "book_id": env["doc"].id,
                    "conditions_id": env["conditions"].id,
                    "run_id": env["run"].id,
                    "attempt_id": review_attempt.id,
                    "kind": "correction_review",
                    "scope_id": env["section"].id,
                    "body": {
                        "schema_version": 1,
                        "response": {"candidates": [verdict_body]},
                    },
                }
            ]
        )
        tx.work.record_correction_verdict(
            cand.candidate_id,
            proposal_sha256=cand.proposal_sha256,
            input_sha256=cand.input_sha256,
            review_attempt_id=review_attempt.id,
            review={**verdict_body, "artifact_revision_id": artifact_id},
            state="auto_rejected",
        )
        persisted = tx.work.get_correction_candidate(cand.candidate_id)
        assert persisted is not None
        assert persisted.state == "auto_rejected"
        assert persisted.review is not None
        assert AUTO_REJECTED_AUDIT_KEYS.isdisjoint(persisted.review.keys())
        assert tx.work._rejected_candidate(persisted) is True

        check = CorrectionCheck(
            env["run"].id,
            env["block"].id,
            env["section"].id,
            cand.input_sha256,
            env["proposal_attempt"].id,
            "rejected",
            cand.candidate_id,
        )
        tx.work.replace_correction_checks(env["run"].id, env["section"].id, (check,))
        checks = tx.work.correction_checks(env["run"].id, env["section"].id)
        assert len(checks) == 1
        assert checks[0].basis == "rejected"
        assert checks[0].candidate_id == cand.candidate_id
        assert unchecked_blocks(tx, env["inputs"]) == ()

        # Delete checks and verify _restore_correction_checks recreates basis='rejected'.
        tx.work.delete_correction_checks(env["run"].id, section_id=env["section"].id)
        assert tx.work.correction_checks(env["run"].id, env["section"].id) == ()
        _restore_correction_checks(tx, env["inputs"], ())
        restored = tx.work.correction_checks(env["run"].id, env["section"].id)
        assert len(restored) == 1
        assert restored[0].basis == "rejected"
        assert restored[0].candidate_id == cand.candidate_id
        assert unchecked_blocks(tx, env["inputs"]) == ()


@pytest.mark.parametrize(
    "bad_fields",
    [
        pytest.param({"error_supported": True}, id="error-supported-true"),
        pytest.param({"evidence_valid": False}, id="review-evidence-invalid"),
        pytest.param({"verdict": "confirmed"}, id="verdict-confirmed"),
    ],
)
def test_sqlite_work_state_rejects_invalid_auto_rejected_verdict(
    unit_of_work, bad_fields: dict
) -> None:
    env = _setup_v2_candidate(unit_of_work, evidence_valid=True)
    cand = env["candidate"]
    review = {
        "candidate_id": cand.candidate_id,
        "proposal_sha256": cand.proposal_sha256,
        "verdict": "needs_human",
        "error_supported": False,
        "evidence_valid": True,
        "minimal": True,
        "no_semantic_loss": True,
        "reason": "Недопустимый вердикт.",
        **bad_fields,
    }
    with unit_of_work.transaction() as tx, pytest.raises(WorkStateError):
        tx.work.record_correction_verdict(
            cand.candidate_id,
            proposal_sha256=cand.proposal_sha256,
            input_sha256=cand.input_sha256,
            review_attempt_id=env["review_attempt"].id,
            review=review,
            state="auto_rejected",
        )


def test_sqlite_work_state_rejects_forged_rejected_check_artifact(unit_of_work) -> None:
    env = _setup_v2_candidate(unit_of_work, evidence_valid=True)
    cand = env["candidate"]
    review_attempt = env["review_attempt"]
    verdict_body = {
        "candidate_id": cand.candidate_id,
        "proposal_sha256": cand.proposal_sha256,
        "verdict": "needs_human",
        "error_supported": False,
        "evidence_valid": True,
        "minimal": True,
        "no_semantic_loss": True,
        "reason": "Ошибки нет.",
    }

    with unit_of_work.transaction() as tx:
        # Record verdict pointing to a nonexistent artifact_revision_id -> _rejected_candidate is False.
        tx.work.record_correction_verdict(
            cand.candidate_id,
            proposal_sha256=cand.proposal_sha256,
            input_sha256=cand.input_sha256,
            review_attempt_id=review_attempt.id,
            review={**verdict_body, "artifact_revision_id": "missing-artifact"},
            state="auto_rejected",
        )
        persisted = tx.work.get_correction_candidate(cand.candidate_id)
        assert tx.work._rejected_candidate(persisted) is False

        check = CorrectionCheck(
            env["run"].id,
            env["block"].id,
            env["section"].id,
            cand.input_sha256,
            env["proposal_attempt"].id,
            "rejected",
            cand.candidate_id,
        )
        with pytest.raises(WorkStateError):
            tx.work.replace_correction_checks(env["run"].id, env["section"].id, (check,))


def test_sqlite_work_state_rejects_tampered_artifact_sha256_for_rejected_check(
    unit_of_work,
) -> None:
    env2 = _setup_v2_candidate(unit_of_work, evidence_valid=True)
    cand2 = env2["candidate"]
    verdict2 = {
        "candidate_id": cand2.candidate_id,
        "proposal_sha256": cand2.proposal_sha256,
        "verdict": "needs_human",
        "error_supported": False,
        "evidence_valid": True,
        "minimal": True,
        "no_semantic_loss": True,
        "reason": "Ошибки нет.",
    }
    with unit_of_work.transaction() as tx:
        (art_id,) = tx.work.archive_artifacts(
            [
                {
                    "book_id": env2["doc"].id,
                    "conditions_id": env2["conditions"].id,
                    "run_id": env2["run"].id,
                    "attempt_id": env2["review_attempt"].id,
                    "kind": "correction_review",
                    "scope_id": env2["section"].id,
                    "body": {
                        "schema_version": 1,
                        "response": {"candidates": [verdict2]},
                    },
                }
            ]
        )
        tx.work.record_correction_verdict(
            cand2.candidate_id,
            proposal_sha256=cand2.proposal_sha256,
            input_sha256=cand2.input_sha256,
            review_attempt_id=env2["review_attempt"].id,
            review={**verdict2, "artifact_revision_id": art_id},
            state="auto_rejected",
        )
        # Tamper stored sha256 directly in DB.
        tx.work._session.execute(
            update(ArtifactRevisionRow)
            .where(ArtifactRevisionRow.id == art_id)
            .values(sha256="0" * 64)
        )
        tx.work._session.flush()
        persisted2 = tx.work.get_correction_candidate(cand2.candidate_id)
        assert tx.work._rejected_candidate(persisted2) is False
        check2 = CorrectionCheck(
            env2["run"].id,
            env2["block"].id,
            env2["section"].id,
            cand2.input_sha256,
            env2["proposal_attempt"].id,
            "rejected",
            cand2.candidate_id,
        )
        with pytest.raises(WorkStateError):
            tx.work.replace_correction_checks(env2["run"].id, env2["section"].id, (check2,))


def test_strip_review_metadata_contract_and_thaw() -> None:
    raw = {"verdict": "needs_human", "nested": [{"k": "v"}]}
    frozen_with_audit = freeze(
        {
            **raw,
            REVIEW_ARTIFACT_KEY: "art-1",
            "auto_rejected": True,
            "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
        }
    )
    stripped = strip_review_metadata(frozen_with_audit, allow_auto_rejected_audit=True)
    assert stripped == raw
    assert isinstance(stripped, dict)
    assert isinstance(stripped["nested"], list)
    assert isinstance(stripped["nested"][0], dict)
    assert strip_review_metadata(frozen_with_audit, allow_auto_rejected_audit=False) is None

    legacy = freeze({**raw, REVIEW_ARTIFACT_KEY: "art-1"})
    assert strip_review_metadata(legacy, allow_auto_rejected_audit=True) == raw
    assert strip_review_metadata(legacy, allow_auto_rejected_audit=False) == raw

    for invalid in (
        {**raw, "auto_rejected": True},
        {**raw, "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED},
        {**raw, "auto_rejected": False, "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED},
        {**raw, "auto_rejected": 1, "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED},
        {**raw, "auto_rejected": True, "auto_rejected_reason": "unexpected_reason"},
        {**raw, "auto_rejected": True, "auto_rejected_reason": ["error_not_supported"]},
    ):
        assert strip_review_metadata(invalid, allow_auto_rejected_audit=True) is None


def test_sqlite_work_state_accepts_auto_rejected_with_audit_fields_and_restores_check(
    unit_of_work,
) -> None:
    env = _setup_v2_candidate(unit_of_work, evidence_valid=True)
    cand = env["candidate"]
    review_attempt = env["review_attempt"]
    verdict_body = {
        "candidate_id": cand.candidate_id,
        "proposal_sha256": cand.proposal_sha256,
        "verdict": "needs_human",
        "error_supported": False,
        "evidence_valid": True,
        "minimal": True,
        "no_semantic_loss": True,
        "reason": "Ошибки нет, текущий перевод верен.",
    }

    with unit_of_work.transaction() as tx:
        (artifact_id,) = tx.work.archive_artifacts(
            [
                {
                    "book_id": env["doc"].id,
                    "conditions_id": env["conditions"].id,
                    "run_id": env["run"].id,
                    "attempt_id": review_attempt.id,
                    "kind": "correction_review",
                    "scope_id": env["section"].id,
                    "body": {
                        "schema_version": 1,
                        "response": {"candidates": [verdict_body]},
                    },
                }
            ]
        )
        tx.work.record_correction_verdict(
            cand.candidate_id,
            proposal_sha256=cand.proposal_sha256,
            input_sha256=cand.input_sha256,
            review_attempt_id=review_attempt.id,
            review={
                **verdict_body,
                REVIEW_ARTIFACT_KEY: artifact_id,
                "auto_rejected": True,
                "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
            },
            state="auto_rejected",
        )
        persisted = tx.work.get_correction_candidate(cand.candidate_id)
        assert persisted is not None
        assert persisted.state == "auto_rejected"
        assert persisted.review is not None
        assert persisted.review["auto_rejected"] is True
        assert (
            persisted.review["auto_rejected_reason"]
            == AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED
        )
        assert tx.work._rejected_candidate(persisted) is True

        check = CorrectionCheck(
            env["run"].id,
            env["block"].id,
            env["section"].id,
            cand.input_sha256,
            env["proposal_attempt"].id,
            "rejected",
            cand.candidate_id,
        )
        tx.work.replace_correction_checks(env["run"].id, env["section"].id, (check,))
        tx.work.delete_correction_checks(env["run"].id, section_id=env["section"].id)
        _restore_correction_checks(tx, env["inputs"], ())
        restored = tx.work.correction_checks(env["run"].id, env["section"].id)
        assert len(restored) == 1
        assert restored[0].basis == "rejected"
        assert restored[0].candidate_id == cand.candidate_id
        assert unchecked_blocks(tx, env["inputs"]) == ()


@pytest.mark.parametrize(
    "audit_fields",
    [
        pytest.param({"auto_rejected": True}, id="unpaired-flag-only"),
        pytest.param(
            {"auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED},
            id="unpaired-reason-only",
        ),
        pytest.param(
            {
                "auto_rejected": False,
                "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
            },
            id="auto-rejected-false",
        ),
        pytest.param(
            {
                "auto_rejected": 1,
                "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
            },
            id="auto-rejected-int-one",
        ),
        pytest.param(
            {"auto_rejected": True, "auto_rejected_reason": "fabricated_reason"},
            id="invalid-reason",
        ),
    ],
)
def test_sqlite_work_state_rejects_forged_auto_rejected_audit_on_write_and_read(
    unit_of_work, audit_fields: dict
) -> None:
    env = _setup_v2_candidate(unit_of_work, evidence_valid=True)
    cand = env["candidate"]
    verdict_body = {
        "candidate_id": cand.candidate_id,
        "proposal_sha256": cand.proposal_sha256,
        "verdict": "needs_human",
        "error_supported": False,
        "evidence_valid": True,
        "minimal": True,
        "no_semantic_loss": True,
        "reason": "Ошибки нет.",
    }

    with unit_of_work.transaction() as tx:
        (artifact_id,) = tx.work.archive_artifacts(
            [
                {
                    "book_id": env["doc"].id,
                    "conditions_id": env["conditions"].id,
                    "run_id": env["run"].id,
                    "attempt_id": env["review_attempt"].id,
                    "kind": "correction_review",
                    "scope_id": env["section"].id,
                    "body": {
                        "schema_version": 1,
                        "response": {"candidates": [verdict_body]},
                    },
                }
            ]
        )
        # Write-time guard must reject forged audit metadata.
        with pytest.raises(WorkStateError):
            tx.work.record_correction_verdict(
                cand.candidate_id,
                proposal_sha256=cand.proposal_sha256,
                input_sha256=cand.input_sha256,
                review_attempt_id=env["review_attempt"].id,
                review={**verdict_body, REVIEW_ARTIFACT_KEY: artifact_id, **audit_fields},
                state="auto_rejected",
            )

        # Persist a valid verdict, then tamper review_json directly in SQLite to test read-time guard.
        tx.work.record_correction_verdict(
            cand.candidate_id,
            proposal_sha256=cand.proposal_sha256,
            input_sha256=cand.input_sha256,
            review_attempt_id=env["review_attempt"].id,
            review={
                **verdict_body,
                REVIEW_ARTIFACT_KEY: artifact_id,
                "auto_rejected": True,
                "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
            },
            state="auto_rejected",
        )
        tx.work._session.execute(
            update(CorrectionCandidateRow)
            .where(CorrectionCandidateRow.candidate_id == cand.candidate_id)
            .values(review_json={**verdict_body, REVIEW_ARTIFACT_KEY: artifact_id, **audit_fields})
        )
        tx.work._session.flush()
        tampered = tx.work.get_correction_candidate(cand.candidate_id)
        assert tampered is not None
        assert tx.work._rejected_candidate(tampered) is False

        check = CorrectionCheck(
            env["run"].id,
            env["block"].id,
            env["section"].id,
            cand.input_sha256,
            env["proposal_attempt"].id,
            "rejected",
            cand.candidate_id,
        )
        with pytest.raises(WorkStateError):
            tx.work.replace_correction_checks(env["run"].id, env["section"].id, (check,))


@pytest.mark.parametrize(
    ("target_state", "audit_fields"),
    [
        pytest.param(
            "auto_applied",
            {
                "auto_rejected": True,
                "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
            },
            id="auto-applied-both-keys",
        ),
        pytest.param("auto_applied", {"auto_rejected": True}, id="auto-applied-flag-only"),
        pytest.param(
            "auto_applied",
            {"auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED},
            id="auto-applied-reason-only",
        ),
        pytest.param(
            "awaiting_human",
            {
                "auto_rejected": True,
                "auto_rejected_reason": AUTO_REJECTED_REASON_ERROR_NOT_SUPPORTED,
            },
            id="awaiting-human-both-keys",
        ),
    ],
)
def test_sqlite_work_state_rejects_audit_keys_for_non_auto_rejected_states(
    unit_of_work, target_state: str, audit_fields: dict
) -> None:
    env = _setup_v2_candidate(unit_of_work, evidence_valid=True)
    cand = env["candidate"]
    is_confirmed = target_state == "auto_applied"
    verdict_body = {
        "candidate_id": cand.candidate_id,
        "proposal_sha256": cand.proposal_sha256,
        "verdict": "confirmed" if is_confirmed else "needs_human",
        "error_supported": True,
        "evidence_valid": True,
        "minimal": is_confirmed,
        "no_semantic_loss": True,
        "reason": "Проверка.",
    }

    with unit_of_work.transaction() as tx:
        (artifact_id,) = tx.work.archive_artifacts(
            [
                {
                    "book_id": env["doc"].id,
                    "conditions_id": env["conditions"].id,
                    "run_id": env["run"].id,
                    "attempt_id": env["review_attempt"].id,
                    "kind": "correction_review",
                    "scope_id": env["section"].id,
                    "body": {
                        "schema_version": 1,
                        "response": {"candidates": [verdict_body]},
                    },
                }
            ]
        )
        with pytest.raises(WorkStateError):
            tx.work.record_correction_verdict(
                cand.candidate_id,
                proposal_sha256=cand.proposal_sha256,
                input_sha256=cand.input_sha256,
                review_attempt_id=env["review_attempt"].id,
                review={**verdict_body, REVIEW_ARTIFACT_KEY: artifact_id, **audit_fields},
                state=target_state,
            )

        if is_confirmed:
            tx.work.record_correction_verdict(
                cand.candidate_id,
                proposal_sha256=cand.proposal_sha256,
                input_sha256=cand.input_sha256,
                review_attempt_id=env["review_attempt"].id,
                review={**verdict_body, REVIEW_ARTIFACT_KEY: artifact_id},
                state="auto_applied",
            )
            valid = tx.work.get_correction_candidate(cand.candidate_id)
            assert valid is not None
            assert tx.work._confirmed_candidate(valid) is True

            tx.work._session.execute(
                update(CorrectionCandidateRow)
                .where(CorrectionCandidateRow.candidate_id == cand.candidate_id)
                .values(
                    review_json={**verdict_body, REVIEW_ARTIFACT_KEY: artifact_id, **audit_fields}
                )
            )
            tx.work._session.flush()
            tampered = tx.work.get_correction_candidate(cand.candidate_id)
            assert tampered is not None
            assert tx.work._confirmed_candidate(tampered) is False

            check = CorrectionCheck(
                env["run"].id,
                env["block"].id,
                env["section"].id,
                cand.input_sha256,
                env["proposal_attempt"].id,
                "confirmed",
                cand.candidate_id,
            )
            with pytest.raises(WorkStateError):
                tx.work.replace_correction_checks(env["run"].id, env["section"].id, (check,))
