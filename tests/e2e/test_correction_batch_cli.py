"""Run correction operators against a real multi-chapter SQLite book."""

import asyncio
from contextlib import closing
from dataclasses import replace
from functools import partial
from html import escape
import io
import json
from shutil import copytree
import sqlite3
from uuid import uuid4

from ebooklib import epub
from fastapi.testclient import TestClient
import pytest
from test_content_plan_pipeline import processing_payload
from test_learner_quality_pipeline import BOOK, STORY, SceneFake, analysis_for, make_app, successful

from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.adapters.validation import EpubCheckSettings, EpubCheckValidator
from linguary.application import correction
from linguary.application.context_builder import textual_blocks
from linguary.application.errors import ApplicationError
from linguary.application.ports.llm import LLMResponseKind
from linguary.application.use_cases import resolve_correction_candidate
from linguary.application.use_cases.approve_glossary import (
    GlossaryDecision, GlossaryDecisionCommand, StartProcessingCommand,
)
from linguary.application.use_cases.register_book import RegisterBookCommand
from linguary.cli import app as cli
from linguary.composition import build_application, run_worker
from linguary.composition import container
from linguary.domain import BookStatus, LLMCallStage, ProcessingTask, TaskStatus, TaskType
from linguary.domain.correction import correction_task_identity
from linguary.web.app import create_app


_FOREIGN_BOOK = f'{BOOK}-foreign'
_READ_AS_IS_TEXT = 'She went home.'
_REVISED = (
    'Мара сказала: «Я готова!»',
    'Она подняла лампу. Она была не тяжелее коробки.',
    'У него были добрые намерения, однако дверь он не открыл.',
    '— Кыш! — резко ответила она. Свет погас.',
)


class ReviewFixture(SceneFake):
    def __init__(self):
        super().__init__()
        self.sections = {}
        self.proposed_sections = set()

    async def generate(self, request):
        if request.kind is LLMResponseKind.CHAPTER_CORRECTION:
            body = json.loads(request.input_text)
            sources = {item['block_id']: item['text'] for item in body['chapter_blocks']}
            blocks = []
            for item in body['blocks']:
                alias = item['block_id']
                index = STORY['blocks'].index(sources[alias])
                if request.scope_id in self.proposed_sections:
                    blocks.append(dict(block_id=alias, status='proposed', translated_text=_REVISED[index],
                        glossary_hints=[], language_notes=[], issues=[dict(field_path='translated_text',
                            source_quote=sources[alias], current_evidence=dict(kind='quote',
                                field_path='translated_text', quote=item['current_result']['translated_text']),
                            problem='Возможна более точная формулировка.', minimal_fix_reason='Малая правка.')]))
                else:
                    blocks.append(dict(block_id=alias, status='unchanged'))
            payload = dict(blocks=blocks)
        elif request.kind is LLMResponseKind.CHAPTER_CORRECTION_REVIEW:
            payload = dict(candidates=[dict(candidate_id=cid, proposal_sha256=sha, verdict='needs_human',
                error_supported=True, evidence_valid=True, minimal=False, no_semantic_loss=True,
                reason='Нужно решение редактора.') for cid, sha in request.correction_candidate_refs])
        elif request.stage is LLMCallStage.CHAPTER_ANALYSIS and _READ_AS_IS_TEXT in request.input_text:
            payload = analysis_for(self.profile)
            payload['treatment_plan'].append(dict(source_block_id='b5', treatment='READ_AS_IS'))
        elif request.stage in {LLMCallStage.TRANSLATION_UNIT, LLMCallStage.BLOCK_REGENERATION}:
            blocks, plan = self.sections[request.ordered_block_ids[0]]
            indices = [i for i, block in enumerate(blocks) if block.id in request.ordered_block_ids]
            story = STORY
            if blocks[-1].text == _READ_AS_IS_TEXT:
                story = dict(STORY, treatments=[*STORY['treatments'], 'READ_AS_IS'],
                    translations=[*STORY['translations'], None])
            payload = processing_payload(story, blocks, plan, indices=indices)
            if request.stage is LLMCallStage.BLOCK_REGENERATION:
                payload['blocks'][0]['translated_text'] = _REVISED[indices[0]]
        else:
            return await super().generate(request)
        return await FakeLLMClient.always(FakeReply.of_payload(payload)).generate(request)


@pytest.fixture(scope='module')
def reviewed_book(tmp_path_factory):
    data = tmp_path_factory.mktemp('correction-batch-book')
    fake = ReviewFixture()

    async def prepare_book(book_id, chapter_count):
        app = make_app(data, fake)
        try:
            path = app.paths.source_epub(book_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            book = epub.EpubBook()
            book.set_title('Correction fixture')
            book.set_identifier(book_id)
            book.set_language('en')
            chapters = []
            for i in range(chapter_count):
                chapter = epub.EpubHtml(title=f'Chapter {i + 1}', file_name=f'chapter-{i}.xhtml')
                texts = (*STORY['blocks'], _READ_AS_IS_TEXT) if i == 8 else STORY['blocks']
                chapter.content = '<body>' + ''.join(f'<p>{escape(text)}</p>' for text in texts) + '</body>'
                book.add_item(chapter)
                chapters.append(chapter)
            book.spine = book.toc = chapters
            book.add_item(epub.EpubNcx())
            book.add_item(epub.EpubNav())
            epub.write_epub(str(path), book)
            app.register_book(RegisterBookCommand(book_id=book_id, source_epub_path=str(path), title='Correction fixture',
                source_language='en', target_language='ru'))
            await app.start_import(book_id)
            await successful(app)
            await app.analysis.start(book_id)
            await successful(app)
            with app.unit_of_work.read_transaction() as tx:
                document = tx.documents.get(book_id)
                sections = [section for section in document.ordered_sections if textual_blocks(section)]
                assert len(sections) == chapter_count
                for section in sections:
                    blocks = textual_blocks(section)
                    plan = tx.analyses.get_for_section(book_id, section.id).content_plan
                    fake.sections.update({block.id: (blocks, plan) for block in blocks})
                fake.proposed_sections.update(section.id for section in sections[:8])
            item = app.approve_glossary.review(book_id).item_for('Mara')
            app.approve_glossary(GlossaryDecisionCommand(book_id=book_id, concept_id=item.concept_id,
                source_text=item.source_text, decision=GlossaryDecision.CORRECT, translation='Мара',
                note=STORY['glossary']['note']))
            app.start_processing()(StartProcessingCommand(book_id))
            await app.processing.start(book_id)
            await successful(app)
        finally:
            await app.aclose()

    asyncio.run(prepare_book(BOOK, 9))
    asyncio.run(prepare_book(_FOREIGN_BOOK, 1))
    return data, fake


@pytest.fixture
def scenario(tmp_path, reviewed_book, monkeypatch):
    original, source_fake = reviewed_book
    data = copytree(original, tmp_path / 'data')
    fake = ReviewFixture()
    fake.sections = source_fake.sections
    app = make_app(data, fake)
    config = tmp_path / 'linguary.toml'
    config.write_text(f'[storage]\ndata_root = {json.dumps(str(data))}\n'
        '[llm]\nmodel = "fake-source"\napi_key = "nonworking-test-key"\nproxy_mode = "direct"\nmax_attempts = 2\n'
        '[reading]\nreader_level = "a2"\n', encoding='utf-8')
    monkeypatch.setattr(cli, 'build_application', partial(build_application, llm_client=fake,
        content_plan_profile='content-plan-v3',
        epubcheck=EpubCheckValidator(settings=EpubCheckSettings(java_executable='missing-quality-test-java'))))

    def run(*args):
        return cli.main(['--config', str(config), *args])

    try:
        yield app, run
    finally:
        asyncio.run(app.aclose())


def _pending(run, capsys, book_id=BOOK):
    assert run('corrections', 'list', book_id, '--awaiting-only', '--json') == 0
    return json.loads(capsys.readouterr().out)['items']


def _snapshot(app):
    with app.unit_of_work.read_transaction() as tx:
        run = tx.runs.active_for_book(BOOK)
        checks = tuple(check for section in tx.documents.get(BOOK).ordered_sections
            for check in tx.work.correction_checks(run.id, section.id))
        return (
            tx.books.get(BOOK), tx.tasks.list_for_book(BOOK), tx.results.list_for_run(run.id),
            tx.work.result_bindings(run.id), tx.work.list_correction_candidates(run.id), checks,
            tx.work.correction_input_generations(run.id),
        )


def test_apply_file_stdin_and_idempotent_replay(scenario, tmp_path, capsys, monkeypatch):
    app, run = scenario
    items = _pending(run, capsys)
    assert len(items) == 32 and len({item['section_id'] for item in items}) == 8
    decisions = [dict(item, action='accept' if index % 2 == 0 else 'keep') for index, item in enumerate(items)]
    decisions[0]['reason'] = '  Исправлено после чтения.  '
    calls = []
    original = correction.reconcile_corrections

    def observe(tx, book_id, *, section_id=None):
        calls.append(section_id)
        return original(tx, book_id, section_id=section_id)

    monkeypatch.setattr(correction, 'reconcile_corrections', observe)
    output = str(tmp_path / 'export.epub')
    assert run('export', BOOK, '--output', output, '--strict-corrections') == 1
    assert '32' in capsys.readouterr().err
    assert run('export', BOOK, '--output', output) == 0
    assert '32' in capsys.readouterr().err

    batch = tmp_path / 'decisions.json'
    batch.write_text(json.dumps(decisions), encoding='utf-8')
    assert run('corrections', 'apply', BOOK, '--file', str(batch), '--json') == 0
    report = json.loads(capsys.readouterr().out)
    assert report == dict(book_id=BOOK, applied=32, already_applied=0, awaiting_human=0, items=[
        dict(candidate_id=item['candidate_id'], action=item['action'], applied=True) for item in decisions
    ])
    assert calls == [None]
    after = _snapshot(app)
    _, _, results, bindings, candidates, checks, _ = after
    translated = {result.block_id: result.translated_text for result in results}
    resolved = {candidate.candidate_id: candidate for candidate in candidates}
    by_block = {check.block_id: check for check in checks}
    with app.unit_of_work.read_transaction() as tx:
        for item in decisions:
            candidate = resolved[item['candidate_id']]
            accept = item['action'] == 'accept'
            assert translated[candidate.block_id] == item['proposed_text' if accept else 'current_text']
            assert candidate.state == ('accepted' if accept else 'kept')
            assert candidate.decision == dict(action=item['action'], reason=item.get('reason', 'Решено через CLI').strip())
            assert by_block[candidate.block_id].basis == 'human'
            if accept:
                artifact = tx.work.get_artifact(bindings[candidate.block_id]['artifact_revision_id'])
                assert artifact['body']['resolution'] == 'human'
    for item in decisions:
        item['reason'] = 'Другая причина при повторе.'
    monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps(decisions)))
    assert run('corrections', 'apply', BOOK, '--file', '-', '--json') == 0
    retry = json.loads(capsys.readouterr().out)
    assert (retry['applied'], retry['already_applied'], retry['awaiting_human']) == (0, 32, 0)
    assert all(not item['applied'] for item in retry['items'])
    assert calls == [None]
    assert _snapshot(app) == after
    assert run('export', BOOK, '--output', output, '--strict-corrections') == 0
    assert not capsys.readouterr().err


def _apply_stdin(run, monkeypatch, items):
    monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps(items)))
    return run('corrections', 'apply', BOOK, '--file', '-', '--json')


def _resolve_cli(run, item, action='keep'):
    return run('corrections', 'resolve', BOOK, item['candidate_id'], '--action', action,
        '--input-sha256', item['input_sha256'], '--proposal-sha256', item['proposal_sha256'], '--json')


@pytest.mark.parametrize('conflict', ['stale', 'foreign', 'opposite', 'reconcile'])
def test_apply_rolls_back_every_prior_write(scenario, capsys, monkeypatch, conflict):
    app, run = scenario
    first, second, *_ = _pending(run, capsys)
    if conflict == 'stale':
        with app.unit_of_work.transaction() as tx:
            active = tx.runs.active_for_book(BOOK)
            result = tx.results.get(active.id, second['block_id'])
            tx.results.replace_results(active.id, (replace(result, translated_text='Более свежий перевод.'),))
    elif conflict == 'foreign':
        second = _pending(run, capsys, _FOREIGN_BOOK)[0]
    elif conflict == 'opposite':
        assert _resolve_cli(run, second) == 0
        capsys.readouterr()
    else:
        obsolete = _mark_covered_chapter_pending(app)
        original = resolve_correction_candidate.complete_processing_in_transaction

        def fail_after_reconciling(tx, **kwargs):
            assert all(tx.work.get_correction_candidate(item['candidate_id']).state == 'accepted'
                for item in (first, second))
            original(tx, **kwargs)
            assert tx.tasks.get(obsolete.id).status is TaskStatus.SUPERSEDED
            assert tx.books.get(BOOK).status is BookStatus.READY_TO_EXPORT
            raise ApplicationError('Сбой проверки после записи.')

        monkeypatch.setattr(resolve_correction_candidate, 'complete_processing_in_transaction', fail_after_reconciling)
    before = _snapshot(app)
    assert _apply_stdin(run, monkeypatch, [dict(item, action='accept') for item in (first, second)]) == 1
    error = json.loads(capsys.readouterr().err)['detail']['message']
    if conflict == 'reconcile':
        assert 'Сбой проверки' in error
    else:
        assert f'элемент 2 ({second["candidate_id"]})' in error
        assert {'stale': 'данные изменились', 'foreign': 'не найдено', 'opposite': 'другое решение'}[conflict] in error
    assert _snapshot(app) == before


def test_invalid_batch_is_rejected_before_application_assembly(scenario, capsys, monkeypatch):
    _, run = scenario
    first = dict(_pending(run, capsys)[0], action='accept')

    def unexpected(**_):
        pytest.fail('A malformed batch reached application assembly')

    monkeypatch.setattr(cli, 'build_application', unexpected)
    cases = (
        ([], 'непустой массив'), ([first, first], 'повторяет candidate_id'),
        ([dict(first, reason='  ')], 'reason'), ([dict(first, reason=None)], 'reason'),
        ([dict(first, action=[])], 'action'), ([dict(first, action='decline')], 'accept или keep'),
        ([{key: value for key, value in first.items() if key != 'proposal_sha256'}], 'proposal_sha256'),
        ([{key: value for key, value in first.items() if key != 'input_sha256'}], 'input_sha256'),
    )
    for items, message in cases:
        assert _apply_stdin(run, monkeypatch, items) == 1
        assert message in capsys.readouterr().err
    monkeypatch.setattr('sys.stdin', io.StringIO('[{'))
    assert run('corrections', 'apply', BOOK, '--file', '-') == 1
    assert 'не удалось прочитать пакет JSON' in capsys.readouterr().err


def test_busy_database_refuses_before_writing_and_allows_retry(scenario, capsys, monkeypatch):
    app, run = scenario
    first, second, *_ = _pending(run, capsys)
    item = dict(first, action='accept')
    before = _snapshot(app)
    build = cli.build_application
    original_engine = container.create_database_engine
    with monkeypatch.context() as patch:
        patch.setattr(container, 'create_database_engine', partial(original_engine, busy_timeout_ms=1))
        writer = build(settings=app.settings, migrate=False)
        patch.setattr(cli, 'build_application', lambda **_: writer)
        with closing(sqlite3.connect(app.paths.database_path)) as external:
            external.execute('BEGIN IMMEDIATE')
            try:
                assert _apply_stdin(run, patch, [item]) == 1
                assert 'база данных занята после ограниченного повтора' in capsys.readouterr().err
                assert _snapshot(app) == before
            finally:
                external.rollback()
    assert _apply_stdin(run, monkeypatch, [item]) == 0
    assert json.loads(capsys.readouterr().out)['awaiting_human'] == 31
    assert _apply_stdin(run, monkeypatch, [item, dict(second, action='keep')]) == 0
    mixed = json.loads(capsys.readouterr().out)
    assert (mixed['applied'], mixed['already_applied'], mixed['awaiting_human']) == (1, 1, 30)
    assert [item['applied'] for item in mixed['items']] == [False, True]
    assert len(_pending(run, capsys)) == mixed['awaiting_human']


def _mark_covered_chapter_pending(app):
    with app.unit_of_work.transaction() as tx:
        book = tx.books.get(BOOK)
        task = next(task for task in tx.tasks.list_for_book(BOOK)
            if task.task_type is TaskType.CHAPTER_CORRECTION and task.scope_id == tx.documents.get(BOOK).sections[-1].id)
        binding = tx.work.get_binding('task', task.id)
        payload = binding['payload_json']
        manifest = payload['manifest']
        generation = 'older-manifest-id'
        outdated = dict(manifest, input_generations={block_id: old + 1
            for block_id, old in manifest['input_generations'].items()})
        identity = correction_task_identity(book_id=BOOK, run_id=payload['run_id'], section_id=task.scope_id,
            input_generation=generation, policy_version=task.policy_version)
        stale = ProcessingTask(id=str(uuid4()), book_id=BOOK, task_type=TaskType.CHAPTER_CORRECTION,
            scope_id=task.scope_id, operation_id=identity.operation_id, policy_version=identity.policy_version)
        tx.tasks.add(stale)
        tx.work.bind('task', stale.id, book_id=BOOK, conditions_id=binding['conditions_id'],
            payload=dict(payload, input_generation=generation, manifest=outdated))
        tx.books.save(replace(book, status=BookStatus.PROCESSING))
        return stale


def test_single_cli_and_web_reconcile_local_then_close_unnecessary_remote_task(scenario, capsys, monkeypatch):
    app, run = scenario
    first, second, *_ = _pending(run, capsys)
    calls = []
    original = correction.reconcile_corrections

    def observe(tx, book_id, *, section_id=None):
        calls.append(section_id)
        return original(tx, book_id, section_id=section_id)

    monkeypatch.setattr(correction, 'reconcile_corrections', observe)
    assert _resolve_cli(run, first) == 0
    assert json.loads(capsys.readouterr().out)['block_id'] == first['block_id']
    assert calls == [first['section_id']]
    obsolete = _mark_covered_chapter_pending(app)
    url = f'/books/{BOOK}/correction-candidates/{second["candidate_id"]}/resolve'
    command = dict(proposal_sha256=second['proposal_sha256'], input_sha256=second['input_sha256'],
        reason='Выбрана формулировка первого перевода.', action='keep')
    web = cli.build_application(settings=app.settings, migrate=False)
    with TestClient(create_app(application=web, run_background_worker=False), base_url='http://localhost') as client:
        stale = client.post(url, json=dict(command, input_sha256='0' * 64))
        assert stale.status_code == 409 and 'изменились' in stale.json()['detail']
        assert calls == [first['section_id']]
        resolved = client.post(url, json=command)
        assert resolved.status_code == 200 and resolved.json()['block_id'] == second['block_id']
    assert calls == [first['section_id'], None]
    with app.unit_of_work.read_transaction() as tx:
        assert tx.tasks.get(obsolete.id).status is TaskStatus.SUPERSEDED
        assert tx.books.get(BOOK).status is BookStatus.READY_TO_EXPORT



def test_single_cli_restores_missing_generation_in_covered_chapter(scenario, capsys):
    app, run = scenario
    item = _pending(run, capsys)[0]
    with app.unit_of_work.read_transaction() as tx:
        run_id = tx.runs.active_for_book(BOOK).id
        section = tx.documents.get(BOOK).ordered_sections[-1]
        block = next(block for block in section.blocks if block.text == _READ_AS_IS_TEXT)
        assert section.id != item['section_id']
        assert tx.work.correction_input_generations(run_id)[block.id] > 0
    with closing(sqlite3.connect(app.paths.database_path)) as connection, connection:
        deleted = connection.execute('DELETE FROM correction_inputs WHERE run_id = ? AND block_id = ?',
            (run_id, block.id))
        assert deleted.rowcount == 1
    with app.unit_of_work.read_transaction() as tx:
        assert correction.correction_coverage_complete(tx, BOOK)

    assert _resolve_cli(run, item) == 0
    with app.unit_of_work.read_transaction() as tx:
        assert tx.work.correction_input_generations(run_id).get(block.id) == 1
        assert tx.books.get(BOOK).status is BookStatus.READY_TO_EXPORT


def _first_chapter_items(app, items):
    with app.unit_of_work.read_transaction() as tx:
        chapters = [chapter for chapter in tx.documents.get(BOOK).ordered_sections if textual_blocks(chapter)]
    block_id = textual_blocks(chapters[0])[0].id
    return next(item for item in items if item['block_id'] == block_id), next(
        item for item in items if item['section_id'] == chapters[1].id
    )


def _pending_correction_tasks(app, section_id):
    with app.unit_of_work.read_transaction() as tx:
        return [task for task in tx.tasks.list_for_book(BOOK)
            if task.task_type is TaskType.CHAPTER_CORRECTION and task.scope_id == section_id
            and task.status is TaskStatus.PENDING]


async def test_live_worker_repairs_other_chapter_after_a_single_decision(scenario, tmp_path, capsys, monkeypatch):
    app, run = scenario
    stale, fresh = _first_chapter_items(app, await asyncio.to_thread(_pending, run, capsys))
    first_idle = asyncio.Event()
    second_idle = asyncio.Event()
    allow_poll = asyncio.Event()
    stop_at_idle = asyncio.Event()
    original = app.runner.run_next

    async def observe_poll():
        task = await original()
        if task is None and not first_idle.is_set():
            first_idle.set()
            await allow_poll.wait()
        elif task is None and not second_idle.is_set():
            second_idle.set()
            await stop_at_idle.wait()
        return task

    monkeypatch.setattr(app.runner, 'run_next', observe_poll)
    worker = asyncio.create_task(run_worker(app))
    try:
        await asyncio.wait_for(first_idle.wait(), timeout=10)
        await app.regeneration.start(BOOK, stale['block_id'])
        # The second executor saves the real regenerated result while the stage's reconciliation is missed.
        with monkeypatch.context() as patch:
            patch.setattr(correction, 'reconcile_corrections', lambda *args, **kwargs: ())
            assert await asyncio.to_thread(run, 'worker', '--once') == 0
        capsys.readouterr()
        allow_poll.set()
        await asyncio.wait_for(second_idle.wait(), timeout=10)
        assert _pending_correction_tasks(app, stale['section_id']) == []
        assert await asyncio.to_thread(_resolve_cli, run, stale) == 1
        assert 'данные изменились' in capsys.readouterr().err
        assert await asyncio.to_thread(_resolve_cli, run, fresh) == 0
        (pending,) = _pending_correction_tasks(app, stale['section_id'])
        stop_at_idle.set()
        async with asyncio.timeout(10):
            while True:
                with app.unit_of_work.read_transaction() as tx:
                    if tx.tasks.get(pending.id).status is TaskStatus.SUCCEEDED:
                        assert tx.books.get(BOOK).status is BookStatus.READY_TO_EXPORT
                        break
                await asyncio.sleep(.02)
        target = tmp_path / 'recovered.epub'
        assert await asyncio.to_thread(run, 'export', BOOK, '--output', str(target)) == 0
        assert target.is_file()
    finally:
        allow_poll.set()
        stop_at_idle.set()
        app.worker_pool.request_stop()
        await worker


async def test_interrupted_correction_remains_failed_until_operator_retry(scenario, capsys):
    app, run = scenario
    first, _ = _first_chapter_items(app, await asyncio.to_thread(_pending, run, capsys))
    await app.regeneration.start(BOOK, first['block_id'])
    regenerated = await app.runner.run_next()
    assert regenerated.task_type is TaskType.REGENERATE_BLOCK and regenerated.status is TaskStatus.SUCCEEDED
    claimed = await app.task_queue.claim_next_pending()
    assert claimed.task_type is TaskType.CHAPTER_CORRECTION and claimed.status is TaskStatus.RUNNING

    assert await asyncio.to_thread(run, 'worker', '--once') == 0
    assert 'Tasks finished: 0' in capsys.readouterr().out
    with app.unit_of_work.read_transaction() as tx:
        assert tx.tasks.get(claimed.id).status is TaskStatus.FAILED
        assert tx.books.get(BOOK).status is BookStatus.PROCESSING
    assert await asyncio.to_thread(run, 'retry', claimed.id) == 0
    assert await asyncio.to_thread(run, 'worker', '--once') == 0
    with app.unit_of_work.read_transaction() as tx:
        assert tx.tasks.get(claimed.id).status is TaskStatus.SUCCEEDED
        assert tx.books.get(BOOK).status is BookStatus.READY_TO_EXPORT
