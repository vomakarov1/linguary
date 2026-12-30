"""Integration tests for non-blocking awaiting_human correction candidates and localized prompts."""

from __future__ import annotations

from dataclasses import asdict
import json
from uuid import uuid4

from fastapi import status
from fastapi.testclient import TestClient

from linguary.application.block_processing import complete_processing_in_transaction
from linguary.application.correction import (
    correction_coverage_complete,
    correction_input_fingerprint,
    correction_inputs,
    reconcile_corrections,
)
from linguary.application import quality_context
from linguary.composition import Application
from linguary.composition.correction_runtime import (
    CORRECTION_PROMPT,
    CORRECTION_PROMPT_V2,
    CORRECTION_REVIEW_PROMPT,
    correction_snapshot,
)
from linguary.domain import BookStatus, TaskType
from linguary.domain.content_plan import canonical_sha
from linguary.domain.correction import CorrectionCandidate, CorrectionCheck
from linguary.domain.llm_log import CallContext
from linguary.domain.recovery import CallAttempt
from web_scenario import (
    SOURCE_TEXT,
    TRANSLATED_TEXT,
    pin_conditions,
    start_run,
    store_book,
    translated_result,
)


def _seed_book_with_awaiting_human_candidate(
    application: Application,
    *,
    book_id: str = "book-web-1",
) -> tuple[str, str, CorrectionCandidate]:
    scenario = store_book(
        application,
        book_id=book_id,
        status=BookStatus.PROCESSING,
        chapters=((SOURCE_TEXT, "She closed the window quietly."),),
    )
    b0, b1 = scenario.block_ids(0)
    r0 = translated_result(b0)
    r1 = translated_result(b1)
    conditions = pin_conditions(application, scenario.book_id)
    start_run(application, scenario, results=(r0, r1))
    snapshot = correction_snapshot(application.settings)
    section_id = scenario.section(0).id

    with application.unit_of_work.transaction() as tx:
        tx.work.bind(
            "run",
            scenario.run_id,
            book_id=scenario.book_id,
            conditions_id=conditions.id,
            payload={"schema_version": 1, "correction": snapshot.to_payload()},
        )
        for bid, res in ((b0, r0), (b1, r1)):
            art_id = str(uuid4())
            att_id = str(uuid4())
            trans_ctx = CallContext(
                conditions_id=conditions.id,
                stage="translation_unit",
                scope_id=section_id,
                ordered_block_ids=(bid,),
                attempt_id=att_id,
                generation=1,
                assigned_model=snapshot.model,
                prompt_hash="a" * 64,
                run_id=scenario.run_id,
                task_id="task-trans-1",
            )
            tx.work.add_attempt(
                CallAttempt(
                    att_id,
                    scenario.book_id,
                    conditions_id=conditions.id,
                    task_id="task-trans-1",
                    run_id=scenario.run_id,
                    ordinal=1,
                    context=trans_ctx.to_dict(),
                    state="accepted",
                )
            )
            tx.work.archive_artifacts(
                [
                    {
                        "id": art_id,
                        "book_id": scenario.book_id,
                        "conditions_id": conditions.id,
                        "run_id": scenario.run_id,
                        "attempt_id": att_id,
                        "kind": "block_result",
                        "scope_id": bid,
                        "body": {"schema_version": 1, "result": asdict(res)},
                    }
                ]
            )
            tx.work.bind(
                "result",
                f"{scenario.run_id}:{bid}",
                book_id=scenario.book_id,
                conditions_id=conditions.id,
                attempt_id=att_id,
                artifact_revision_id=art_id,
            )

        inputs = correction_inputs(tx, scenario.book_id, section_id)
        for bid in (b0, b1):
            tx.work.observe_correction_input(
                scenario.run_id,
                bid,
                correction_input_fingerprint(inputs, bid),
            )
        inputs = correction_inputs(tx, scenario.book_id, section_id)

        prop_attempt_id = str(uuid4())
        prop_ctx = CallContext(
            conditions_id=conditions.id,
            stage="chapter_correction",
            scope_id=section_id,
            ordered_block_ids=(b0, b1),
            attempt_id=prop_attempt_id,
            generation=1,
            assigned_model=snapshot.model,
            prompt_hash="c" * 64,
            run_id=scenario.run_id,
            task_id="task-corr-1",
            policy_version=snapshot.policy_version,
        )
        tx.work.add_attempt(
            CallAttempt(
                prop_attempt_id,
                scenario.book_id,
                conditions_id=conditions.id,
                task_id="task-corr-1",
                run_id=scenario.run_id,
                ordinal=1,
                context=prop_ctx.to_dict(),
                state="accepted",
            )
        )

        proposed_r1 = translated_result(b1)
        proposed_r1 = type(proposed_r1)(
            block_id=b1,
            treatment=proposed_r1.treatment,
            translated_text="Она тихо закрыла окно.",
            glossary_hints=(),
            language_notes=(),
            warnings=(),
        )
        proposal_payload = {
            "block_id": b1,
            "translated_text": proposed_r1.translated_text,
            "glossary_hints": [],
            "language_notes": [],
            "issues": [
                {
                    "field_path": "translated_text",
                    "source_quote": "closed the window",
                    "current_evidence": {
                        "field_path": "translated_text",
                        "quote": TRANSLATED_TEXT,
                        "kind": "quote",
                    },
                    "problem": "Неверный перевод абзаца.",
                    "minimal_fix_reason": "Исправляет перевод второго абзаца.",
                }
            ],
            "status": "proposed",
        }
        immutable = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "book_id": scenario.book_id,
                    "run_id": scenario.run_id,
                    "conditions_id": conditions.id,
                    "section_id": section_id,
                    "block_id": b1,
                    "input_sha256": inputs.checksums[b1],
                    "input_generation": inputs.input_generations[b1],
                    "group_id": prop_attempt_id,
                    "proposal_attempt_id": prop_attempt_id,
                    "context_sha256": inputs.context_sha256,
                    "source_binding": inputs.bindings[b1],
                    "original": {"text": "She closed the window quietly."},
                    "current_result": asdict(r1),
                    "result": asdict(proposed_r1),
                    "proposal": proposal_payload,
                    "evidence_valid": True,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        candidate = CorrectionCandidate(
            str(uuid4()),
            scenario.book_id,
            scenario.run_id,
            conditions.id,
            section_id,
            b1,
            inputs.checksums[b1],
            inputs.input_generations[b1],
            canonical_sha(immutable),
            immutable,
            prop_attempt_id,
            prop_attempt_id,
        )
        tx.work.add_correction_candidates([candidate])
        tx.work.bind(
            "correction_group",
            prop_attempt_id,
            book_id=scenario.book_id,
            conditions_id=conditions.id,
            attempt_id=prop_attempt_id,
            payload={
                "schema_version": 1,
                "run_id": scenario.run_id,
                "section_id": section_id,
                "manifest": inputs.manifest,
                "block_ids": [b0, b1],
                "unchanged_block_ids": [b0],
                "candidate_ids": [candidate.candidate_id],
            },
        )
        rev_attempt_id = str(uuid4())
        rev_ctx = CallContext(
            conditions_id=conditions.id,
            stage="chapter_correction_review",
            scope_id=section_id,
            ordered_block_ids=(b1,),
            attempt_id=rev_attempt_id,
            generation=1,
            assigned_model=snapshot.model,
            prompt_hash="d" * 64,
            run_id=scenario.run_id,
            task_id="task-corr-1",
            policy_version=snapshot.policy_version,
        )
        tx.work.add_attempt(
            CallAttempt(
                rev_attempt_id,
                scenario.book_id,
                conditions_id=conditions.id,
                task_id="task-corr-1",
                run_id=scenario.run_id,
                ordinal=1,
                context=rev_ctx.to_dict(),
                state="accepted",
            )
        )
        tx.work.record_correction_verdict(
            candidate.candidate_id,
            proposal_sha256=candidate.proposal_sha256,
            input_sha256=candidate.input_sha256,
            review_attempt_id=rev_attempt_id,
            review={
                "candidate_id": candidate.candidate_id,
                "proposal_sha256": candidate.proposal_sha256,
                "verdict": "needs_human",
                "error_supported": True,
                "evidence_valid": True,
                "minimal": False,
                "no_semantic_loss": True,
                "reason": "Предлагает полный пересказ абзаца.",
            },
            state="awaiting_human",
        )
        tx.work.replace_correction_checks(
            scenario.run_id,
            section_id,
            (
                CorrectionCheck(
                    scenario.run_id,
                    b0,
                    section_id,
                    inputs.checksums[b0],
                    prop_attempt_id,
                    "unchanged",
                ),
            ),
        )
        complete_processing_in_transaction(
            tx,
            book_id=scenario.book_id,
            finished_task_id=None,
            task_types={
                TaskType.PROCESS_TRANSLATION_UNIT,
                TaskType.REGENERATE_BLOCK,
                TaskType.CHAPTER_CORRECTION,
            },
        )

    return scenario.book_id, b1, candidate


def test_awaiting_human_candidate_does_not_block_ready_to_export_or_epub_build(
    configured_application: Application,
    configured_client: TestClient,
) -> None:
    book_id, block_id, candidate = _seed_book_with_awaiting_human_candidate(
        configured_application
    )

    with configured_application.unit_of_work.transaction() as tx:
        assert correction_coverage_complete(tx, book_id) is True
        assert reconcile_corrections(tx, book_id) == ()
        book = tx.books.get(book_id)
        assert book is not None
        assert book.status is BookStatus.READY_TO_EXPORT

    result_page = configured_client.get(
        f"/books/{book_id}/result",
        headers={"Accept": "text/html"},
    )
    assert result_page.status_code == status.HTTP_200_OK
    html = result_page.text
    assert f"/books/{book_id}/correction-candidates/{candidate.candidate_id}/resolve" in html
    assert "EPUB нельзя собрать" not in html
    assert '<form method="post" action="/books/book-web-1/export" data-export-form>' in html
    export_form_part = html.split('data-export-form>', 1)[1].split("</form>", 1)[0]
    assert "disabled" not in export_form_part

    export_resp = configured_client.post(f"/books/{book_id}/export")
    assert export_resp.status_code == status.HTTP_202_ACCEPTED
    assert export_resp.json()["task_type"] == "export_book"

    resolve_resp = configured_client.post(
        f"/books/{book_id}/correction-candidates/{candidate.candidate_id}/resolve",
        json={
            "proposal_sha256": candidate.proposal_sha256,
            "input_sha256": candidate.input_sha256,
            "action": "accept",
            "reason": "Перевод второго абзаца точен.",
        },
    )
    assert resolve_resp.status_code == status.HTTP_200_OK
    assert resolve_resp.json()["block_id"] == block_id


def test_russian_correction_and_quality_prompts_preserve_schema_contracts() -> None:
    prompts = (
        CORRECTION_PROMPT,
        CORRECTION_PROMPT_V2,
        CORRECTION_REVIEW_PROMPT,
        quality_context.INSTRUCTIONS,
    )
    for prompt in prompts:
        assert any("а" <= ch.lower() <= "я" for ch in prompt)
        assert not prompt.startswith(
            (
                "Review and correct",
                "Check the current results",
                "Evaluate each immutable",
                "Review the original",
            )
        )

    for token in (
        "block_id",
        "unchanged",
        "corrected",
        "translated_text",
        "glossary_hints",
        "language_notes",
        "TRANSLATE",
        "GLOSSARY_ONLY",
        "READ_AS_IS",
    ):
        assert token in CORRECTION_PROMPT

    for token in (
        "block_id",
        "unchanged",
        "proposed",
        "translated_text",
        "glossary_hints",
        "language_notes",
        "field_path",
        "source_quote",
        "current_evidence",
        "quote",
        "absence",
        "null",
        "empty_list",
        "empty_text",
        "missing_meaning",
        "meaning_missing",
        "glossary_hints.0.translation",
        "language_notes.0.note",
        "TRANSLATE",
        "GLOSSARY_ONLY",
        "READ_AS_IS",
    ):
        assert token in CORRECTION_PROMPT_V2

    for token in (
        "candidate_id",
        "confirmed",
        "needs_human",
    ):
        assert token in CORRECTION_REVIEW_PROMPT
    assert "proposal_sha256" not in CORRECTION_REVIEW_PROMPT


def test_pending_corrections_filter_refreshes_groups_on_resolve_and_regeneration(
    configured_application: Application,
    configured_client: TestClient,
) -> None:
    from pathlib import Path
    from lxml import html

    book_id, block_id, candidate = _seed_book_with_awaiting_human_candidate(
        configured_application
    )

    filtered_page = configured_client.get(
        f"/books/{book_id}/result?filter=pending_corrections",
        headers={"Accept": "text/html"},
    )
    assert filtered_page.status_code == status.HTTP_200_OK
    tree = html.fromstring(filtered_page.text)
    resolve_forms = tree.xpath("//form[@data-resolve-candidate-form]")
    assert len(resolve_forms) == 1
    resolve_form = resolve_forms[0]
    assert resolve_form.get("data-block-id") == block_id
    assert (
        resolve_form.get("action")
        == f"/books/{book_id}/correction-candidates/{candidate.candidate_id}/resolve?filter=pending_corrections"
    )

    # Fragment resolution returns the updated result block without data-resolve-candidate-form
    fragment_resp = configured_client.post(
        resolve_form.get("action"),
        data={
            "proposal_sha256": candidate.proposal_sha256,
            "input_sha256": candidate.input_sha256,
            "action": "keep",
            "reason": "Текущий перевод точен.",
        },
        headers={
            "Accept": "text/html",
            "X-Linguary-Fragment": "result-block",
        },
    )
    assert fragment_resp.status_code == status.HTTP_200_OK
    frag_tree = html.fromstring(fragment_resp.text)
    assert frag_tree.get("data-result-block") is not None
    assert not frag_tree.xpath(".//form[@data-resolve-candidate-form]")

    # Re-seed to verify HTML redirect preserves ?filter=pending_corrections
    book_id2, block_id2, candidate2 = _seed_book_with_awaiting_human_candidate(
        configured_application, book_id="book-web-2"
    )
    redirect_resp = configured_client.post(
        f"/books/{book_id2}/correction-candidates/{candidate2.candidate_id}/resolve?filter=pending_corrections",
        data={
            "proposal_sha256": candidate2.proposal_sha256,
            "input_sha256": candidate2.input_sha256,
            "action": "accept",
            "reason": "Принимаем исправление.",
        },
        headers={"Accept": "text/html"},
        follow_redirects=False,
    )
    assert redirect_resp.status_code == status.HTTP_303_SEE_OTHER
    assert (
        redirect_resp.headers["location"]
        == f"/books/{book_id2}/result?filter=pending_corrections#block-{block_id2}"
    )

    js_source = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "linguary"
        / "web"
        / "static"
        / "linguary.js"
    ).read_text(encoding="utf-8")
    assert "[data-resolve-candidate-form]" in js_source
    assert "new FormData(form, event.submitter)" in js_source
    assert "filter=pending_corrections" in js_source or "pending_corrections" in js_source
    assert "refreshResultGroups()" in js_source


def test_mr_q2_multichapter_prior_address_rules_keep_candidate_current_across_overview_and_resolve(
    configured_application: Application,
    configured_client: TestClient,
) -> None:
    """MR Q2: with Ch. 1 (`A → B: вы`) and parallel Ch. 2 conflict, `candidate_is_current` matches across book_detail, book_result (full & block_ids), result_block, and ResolveCorrectionCandidate."""
    from dataclasses import replace as dc_replace
    from linguary.application.book_overview import book_overview, book_result, result_block
    from linguary.application.use_cases.resolve_correction_candidate import ResolveCorrectionCommand
    from linguary.domain import BlockTreatment, ChapterAnalysis, TreatmentPlan

    scenario = store_book(
        configured_application,
        book_id="book-q2-ui",
        status=BookStatus.PROCESSING,
        chapters=(
            ("‘Who are you?’ Alice asked Bob politely.",),
            ("‘Where are we going?’ Alice asked Bob.",),
        ),
    )
    (b0,) = scenario.block_ids(0)
    (b1,) = scenario.block_ids(1)
    r0 = translated_result(b0)
    r1 = translated_result(b1)
    conditions = pin_conditions(configured_application, scenario.book_id)
    start_run(configured_application, scenario, results=(r0, r1))
    snapshot = correction_snapshot(configured_application.settings)
    sec0 = scenario.section(0)
    sec1 = scenario.section(1)

    with configured_application.unit_of_work.transaction() as tx:
        an0 = ChapterAnalysis.create(
            id="an-q2-0",
            section_id=sec0.id,
            treatment_plan=TreatmentPlan.of_treatments(sec0.id, ((b0, BlockTreatment.TRANSLATE),)),
            translation_instructions="- Алиса → Боб: на «вы».\n- Боб → Алиса: на «ты».",
            chapter_summary="Chapter 1.",
            expected_block_ids=(b0,),
        )
        an1 = ChapterAnalysis.create(
            id="an-q2-1",
            section_id=sec1.id,
            treatment_plan=TreatmentPlan.of_treatments(sec1.id, ((b1, BlockTreatment.TRANSLATE),)),
            translation_instructions="- Алиса → Боб: на «ты».",
            chapter_summary="Chapter 2.",
            expected_block_ids=(b1,),
        )
        tx.analyses.save(scenario.book_id, an0)
        tx.analyses.save(scenario.book_id, an1)
        tx.work.bind(
            "run",
            scenario.run_id,
            book_id=scenario.book_id,
            conditions_id=conditions.id,
            payload={"schema_version": 1, "correction": snapshot.to_payload()},
        )
        for sec, bid, res in ((sec0, b0, r0), (sec1, b1, r1)):
            art_id = str(uuid4())
            att_id = str(uuid4())
            trans_ctx = CallContext(
                conditions_id=conditions.id,
                stage="translation_unit",
                scope_id=sec.id,
                ordered_block_ids=(bid,),
                attempt_id=att_id,
                generation=1,
                assigned_model=snapshot.model,
                prompt_hash="a" * 64,
                run_id=scenario.run_id,
                task_id=f"task-trans-{sec.id}",
            )
            tx.work.add_attempt(
                CallAttempt(
                    att_id,
                    scenario.book_id,
                    conditions_id=conditions.id,
                    task_id=f"task-trans-{sec.id}",
                    run_id=scenario.run_id,
                    ordinal=1,
                    context=trans_ctx.to_dict(),
                    state="accepted",
                )
            )
            tx.work.archive_artifacts(
                [
                    {
                        "id": art_id,
                        "book_id": scenario.book_id,
                        "conditions_id": conditions.id,
                        "run_id": scenario.run_id,
                        "attempt_id": att_id,
                        "kind": "block_result",
                        "scope_id": bid,
                        "body": {"schema_version": 1, "result": asdict(res)},
                    }
                ]
            )
            tx.work.bind(
                "result",
                f"{scenario.run_id}:{bid}",
                book_id=scenario.book_id,
                conditions_id=conditions.id,
                attempt_id=att_id,
                artifact_revision_id=art_id,
            )
        inputs0 = correction_inputs(tx, scenario.book_id, sec0.id)
        inputs1 = correction_inputs(tx, scenario.book_id, sec1.id)
        assert inputs0 is not None and inputs0.book_translation_rules == ()
        assert inputs1 is not None and inputs1.book_translation_rules == (
            "Алиса → Боб: на «вы»",
            "Боб → Алиса: на «ты»",
        )
        # Mark Ch. 1 unchanged and checked; create an awaiting_human candidate on Ch. 2.
        gen0 = tx.work.observe_correction_input(
            scenario.run_id, b0, correction_input_fingerprint(inputs0, b0)
        )
        gen1 = tx.work.observe_correction_input(
            scenario.run_id, b1, correction_input_fingerprint(inputs1, b1)
        )
        att0 = str(uuid4())
        att0_ctx = CallContext(
            conditions_id=conditions.id,
            stage="chapter_correction",
            scope_id=sec0.id,
            ordered_block_ids=(b0,),
            attempt_id=att0,
            generation=1,
            assigned_model=snapshot.model,
            prompt_hash="c" * 64,
            run_id=scenario.run_id,
            task_id="task-corr-0",
            policy_version=snapshot.policy_version,
        )
        tx.work.add_attempt(
            CallAttempt(
                att0,
                scenario.book_id,
                conditions_id=conditions.id,
                task_id="task-corr-0",
                run_id=scenario.run_id,
                ordinal=1,
                context=att0_ctx.to_dict(),
                state="accepted",
            )
        )
        tx.work.bind(
            "correction_group",
            att0,
            book_id=scenario.book_id,
            conditions_id=conditions.id,
            payload={
                "schema_version": 1,
                "run_id": scenario.run_id,
                "unchanged_block_ids": [b0],
                "manifest": {
                    "checksums": {b0: inputs0.checksums[b0]},
                    "bindings": {b0: inputs0.bindings[b0]},
                    "input_generations": {b0: gen0},
                },
            },
        )
        tx.work.replace_correction_checks(
            scenario.run_id,
            sec0.id,
            (CorrectionCheck(scenario.run_id, b0, sec0.id, inputs0.checksums[b0], att0, "unchanged"),),
        )
        proposed_r1 = dc_replace(r1, translated_text="— Куда вы идёте? — вежливо спросила Алиса у Боба.")
        att1 = str(uuid4())
        att1_ctx = CallContext(
            conditions_id=conditions.id,
            stage="chapter_correction",
            scope_id=sec1.id,
            ordered_block_ids=(b1,),
            attempt_id=att1,
            generation=1,
            assigned_model=snapshot.model,
            prompt_hash="d" * 64,
            run_id=scenario.run_id,
            task_id="task-corr-1",
            policy_version=snapshot.policy_version,
        )
        tx.work.add_attempt(
            CallAttempt(
                att1,
                scenario.book_id,
                conditions_id=conditions.id,
                task_id="task-corr-1",
                run_id=scenario.run_id,
                ordinal=1,
                context=att1_ctx.to_dict(),
                state="accepted",
            )
        )
        cand_id = str(uuid4())
        payload = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "book_id": scenario.book_id,
                    "run_id": scenario.run_id,
                    "conditions_id": conditions.id,
                    "section_id": sec1.id,
                    "block_id": b1,
                    "input_sha256": inputs1.checksums[b1],
                    "input_generation": gen1,
                    "group_id": att1,
                    "proposal_attempt_id": att1,
                    "context_sha256": inputs1.context_sha256,
                    "source_binding": inputs1.bindings[b1],
                    "original": {"text": sec1.ordered_blocks[0].text},
                    "current_result": asdict(r1),
                    "result": asdict(proposed_r1),
                    "proposal": {
                        "block_id": b1,
                        "translated_text": proposed_r1.translated_text,
                        "glossary_hints": [],
                        "language_notes": [],
                        "issues": [
                            {
                                "field_path": "translated_text",
                                "source_quote": "Where are we going?",
                                "current_evidence": {
                                    "field_path": "translated_text",
                                    "quote": TRANSLATED_TEXT,
                                    "kind": "quote",
                                },
                                "problem": "Несогласованный регистр обращения.",
                                "minimal_fix_reason": "Сохранить «вы» из главы 1.",
                            }
                        ],
                        "status": "proposed",
                    },
                    "evidence_valid": True,
                }
            )
        )
        candidate = CorrectionCandidate(
            candidate_id=cand_id,
            book_id=scenario.book_id,
            run_id=scenario.run_id,
            conditions_id=conditions.id,
            section_id=sec1.id,
            block_id=b1,
            input_sha256=inputs1.checksums[b1],
            input_generation=gen1,
            proposal_sha256=canonical_sha(payload),
            payload=payload,
            group_id=att1,
            proposal_attempt_id=att1,
        )
        tx.work.add_correction_candidates((candidate,))
        rev_att = str(uuid4())
        rev_ctx = CallContext(
            conditions_id=conditions.id,
            stage="chapter_correction_review",
            scope_id=sec1.id,
            ordered_block_ids=(b1,),
            attempt_id=rev_att,
            generation=1,
            assigned_model=snapshot.model,
            prompt_hash="e" * 64,
            run_id=scenario.run_id,
            task_id="task-corr-1",
            policy_version=snapshot.policy_version,
        )
        tx.work.add_attempt(
            CallAttempt(
                rev_att,
                scenario.book_id,
                conditions_id=conditions.id,
                task_id="task-corr-1",
                run_id=scenario.run_id,
                ordinal=1,
                context=rev_ctx.to_dict(),
                state="accepted",
            )
        )
        tx.work.record_correction_verdict(
            candidate.candidate_id,
            proposal_sha256=candidate.proposal_sha256,
            input_sha256=candidate.input_sha256,
            review_attempt_id=rev_att,
            review={
                "candidate_id": candidate.candidate_id,
                "proposal_sha256": candidate.proposal_sha256,
                "verdict": "needs_human",
                "error_supported": True,
                "evidence_valid": True,
                "minimal": False,
                "no_semantic_loss": True,
                "reason": "Требуется проверка регистра.",
            },
            state="awaiting_human",
        )

    # Verify ALL book_overview.py entry points project the Ch. 2 candidate as current!
    detail = book_overview(configured_application.unit_of_work, scenario.book_id)
    assert detail.pending_corrections == 1

    full_res = book_result(configured_application.unit_of_work, scenario.book_id)
    assert full_res.pending_corrections == 1
    assert len(full_res.chapters[1].blocks[0].correction_candidates) == 1

    # Filtered block_ids with include_quality=False (get_for_section branch)
    filtered_res = book_result(
        configured_application.unit_of_work,
        scenario.book_id,
        include_quality=False,
        block_ids=(b1,),
    )
    assert filtered_res.pending_corrections == 1
    assert len(filtered_res.chapters[0].blocks[0].correction_candidates) == 1

    # Filtered block_ids with include_quality=False when analyses repo has ONLY list_for_book (L1174 branch)
    from contextlib import contextmanager
    from types import SimpleNamespace

    class _ListOnlyUow:
        def __init__(self, inner) -> None:
            self._inner = inner

        @contextmanager
        def read_transaction(self):
            with self._inner.read_transaction() as inner_tx:
                yield SimpleNamespace(
                    books=inner_tx.books,
                    documents=inner_tx.documents,
                    runs=inner_tx.runs,
                    results=inner_tx.results,
                    tasks=inner_tx.tasks,
                    work=inner_tx.work,
                    glossary=inner_tx.glossary,
                    analyses=SimpleNamespace(list_for_book=inner_tx.analyses.list_for_book),
                )

        transaction = read_transaction

    list_only_res = book_result(
        _ListOnlyUow(configured_application.unit_of_work),  # type: ignore[arg-type]
        scenario.book_id,
        include_quality=False,
        block_ids=(b1,),
    )
    assert list_only_res.pending_corrections == 1
    assert len(list_only_res.chapters[0].blocks[0].correction_candidates) == 1

    # Single result_block (L1587 get_for_section branch)
    (single_blk,) = result_block(configured_application.unit_of_work, scenario.book_id, b1)
    assert len(single_blk.correction_candidates) == 1
    assert single_blk.correction_candidates[0]["candidate_id"] == candidate.candidate_id

    # Filtered web route renders the resolve form without losing the candidate
    page = configured_client.get(
        f"/books/{scenario.book_id}/result?filter=pending_corrections",
        headers={"Accept": "text/html"},
    )
    assert page.status_code == status.HTTP_200_OK
    assert candidate.candidate_id in page.text

    # ResolveCorrectionCandidate succeeds with ZERO CorrectionCandidateConflict!
    assert configured_application.resolve_correction_candidate is not None
    resolved_block_id = configured_application.resolve_correction_candidate(
        ResolveCorrectionCommand(
            book_id=scenario.book_id,
            candidate_id=candidate.candidate_id,
            proposal_sha256=candidate.proposal_sha256,
            input_sha256=candidate.input_sha256,
            action="accept",
            reason="Подтверждено правило «вы» из главы 1.",
        )
    )
    assert resolved_block_id == b1
    with configured_application.unit_of_work.transaction() as tx:
        assert correction_coverage_complete(tx, scenario.book_id) is True
        assert reconcile_corrections(tx, scenario.book_id) == ()

