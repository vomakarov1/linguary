"""Isolated full candidate path: fake verifies contract rather than model quality."""
from dataclasses import dataclass
from html import escape
import hashlib
import json
from pathlib import Path
import socket

from ebooklib import epub
import httpx
import pytest
from pipeline_support import exported_documents, sequential_ids

from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings, WorkerPoolSettings
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.adapters.validation import EpubCheckSettings, EpubCheckValidator
from linguary.application.context_builder import textual_blocks
from linguary.application.ports.llm import LLMResponseKind
from linguary.application.use_cases.approve_glossary import GlossaryDecision, GlossaryDecisionCommand, StartProcessingCommand
from linguary.application.use_cases.register_book import RegisterBookCommand
from linguary.composition import build_application, drain_tasks
from linguary.domain import TaskStatus

STORIES = json.loads((Path(__file__).resolve().parents[1] / 'fixtures/content_plan/stories.json').read_text())
BOOK = 'content-plan-story'


@pytest.fixture(autouse=True)
def network_forbidden(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('End-to-end check must not make network calls')
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(httpx.Client, 'send', forbidden)
    monkeypatch.setattr(httpx.AsyncClient, 'send', forbidden)


def run(awaitable):
    import asyncio
    return asyncio.run(awaitable)


def finish(app):
    tasks = run(drain_tasks(app))
    assert tasks and all(t.status is TaskStatus.SUCCEEDED for t in tasks), [(t.status, t.last_error) for t in tasks]
    return tasks


def make_app(root, client, story, *, candidate=True):
    return build_application(
        settings=AppSettings(llm=LLMSettings(model='fake-model', api_key='nonworking-test-key', max_attempts=2,
                                            staged_analysis=False,
                                            max_fragment_blocks=story.get('fragment_blocks', 100), max_unit_source_chars=1_000_000),
                             storage=StorageSettings(data_root=str(root)), worker=WorkerPoolSettings(concurrency=1)),
        llm_client=client, task_id_factory=sequential_ids('task'),
        epubcheck=EpubCheckValidator(settings=EpubCheckSettings(java_executable='missing-content-plan-java')),
        content_plan_profile='content-plan-v3',
    )


def import_story(app, story):
    path = app.paths.source_epub(BOOK)
    path.parent.mkdir(parents=True, exist_ok=True)
    book = epub.EpubBook()
    book.set_identifier('independent-content-plan')
    book.set_title('Independent synthetic story')
    book.set_language('en')
    chapter = epub.EpubHtml(title='Story', file_name='story.xhtml', lang='en')
    chapter.content = '<html><body>' + ''.join(f'<p id="source-{i}">{escape(t)}</p>' for i, t in enumerate(story['blocks'])) + '</body></html>'
    book.add_item(chapter)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.toc = (chapter,)
    book.spine = [chapter]
    epub.write_epub(str(path), book)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    app.register_book(RegisterBookCommand(book_id=BOOK, source_epub_path=str(path), title='Independent synthetic story', source_language='en', target_language='ru'))
    run(app.start_import(BOOK))
    finish(app)
    with app.unit_of_work.transaction() as uow:
        document = uow.documents.get(BOOK)
    sections = tuple(s for s in document.ordered_sections if textual_blocks(s))
    assert len(sections) == 1
    blocks = textual_blocks(sections[0])
    assert [b.text for b in blocks] == story['blocks']
    return document, sections[0], blocks, digest


def offset(text, anchor):
    start = -1
    for _ in range(anchor.get('occurrence', 0) + 1):
        start = text.index(anchor['quote'], start + 1)
    return start


def analysis_payload(story, indices, *, candidate=True):
    aliases = {i: f'b{n}' for n, i in enumerate(indices, 1)}
    difficulties, evidence = [], []
    for number, d in enumerate(story['difficulties']):
        if d['owner'] not in aliases:
            continue
        anchors = []
        for anchor in d['anchors']:
            start = offset(story['blocks'][anchor['block']], anchor)
            anchors.append(dict(block_id=aliases[anchor['block']], start=start, end=start + len(anchor['quote']), quote=anchor['quote']))
        difficulties.append(dict(id=f'd{number}', owner_block_id=aliases[d['owner']], anchors=anchors, kind=d['kind'], priority='critical', help_kind='explanation',
                                 required_points=[dict(id=p['id'], description=p['description']) for p in d['points']]))
        for p in d['points']:
            if p.get('channel') == 'byr':
                evidence.append(dict(difficulty_id=f'd{number}', point_id=p['id'], artifact_kind='before_you_read.explanation', source_block_id=aliases[d['owner']], artifact_index=0, body_excerpt=p['body']))
    glossary = story.get('glossary')
    payload = dict(translation_instructions='Сохранять смысл и принятые пользователем имена.', chapter_summary='Independent synthetic scene.',
                   treatment_plan=[dict(source_block_id=aliases[i], treatment=story['treatments'][i]) for i in indices],
                   glossary_candidates=([dict(source_text=glossary['source'], type='person', suggested_translation=glossary['suggested'], confidence=0.95, model_flagged_review=True, note='Имя героини.')] if glossary else []),
                   before_you_read=story['byr'])
    if candidate:
        payload['content_plan'] = dict(version=3, profile='content-plan-v3', difficulties=difficulties, before_you_read_evidence=evidence, context_facts=[])
    return payload


def processing_payload(story, blocks, plan, *, indices=None, regenerated=False, omit_evidence=False):
    indices = list(range(len(blocks))) if indices is None else indices
    aliases = {blocks[i].id: f'b{n}' for n, i in enumerate(indices, 1)}
    response = dict(blocks=[dict(source_block_id=aliases[blocks[i].id], treatment=story['treatments'][i], translated_text=story['translations'][i], glossary_hints=[]) for i in indices], language_notes=[], content_evidence=[])
    for expected in story['difficulties']:
        owner = blocks[expected['owner']].id
        if owner not in aliases:
            continue
        actual = next(d for d in plan.difficulties if d.owner_block_id == owner and {p.id for p in d.required_points} == {p['id'] for p in expected['points']})
        for point in expected['points']:
            if point.get('channel') == 'byr':
                continue
            body = story['regenerated'] if regenerated else point['body']
            index = len(response['language_notes'])
            response['language_notes'].append(dict(source_block_id=aliases[owner], original_excerpt=expected['anchors'][-1]['quote'], translated_excerpt=None, note=body))
            response['content_evidence'].append(dict(difficulty_id=actual.id, point_id=point['id'], artifact_kind='language_note.note', source_block_id=aliases[owner], artifact_index=index, body_excerpt=body))
    if story['byr'] and not regenerated:
        expr = story['byr'][0]['expression']
        byr_block = next((b for b in blocks if expr.casefold() in b.text.casefold()), blocks[-1])
        response['language_notes'].append(dict(source_block_id=aliases[byr_block.id], original_excerpt=expr, translated_excerpt=None, note=story['byr'][0]['explanation']))
    if omit_evidence:
        response['content_evidence'] = []
        response['language_notes'] = []
    return response


def correction_payload(blocks):
    return dict(blocks=[dict(block_id=block.id, status='unchanged') for block in blocks])


@dataclass
class Completed:
    story: dict
    plan: object
    results: tuple
    requests: tuple
    roots: dict
    logs: tuple


def pipeline(tmp_path, name, *, retry=False, regenerate=False):
    story = STORIES[name]
    client = FakeLLMClient()
    app = make_app(tmp_path / 'data', client, story)
    try:
        document, section, blocks, source_sha = import_story(app, story)
        chunk = story.get('fragment_blocks', len(blocks))
        groups = [list(range(i, min(i + chunk, len(blocks)))) for i in range(0, len(blocks), chunk)]
        client.replies = tuple(FakeReply.of_payload(analysis_payload(story, indices)) for indices in groups)
        run(app.analysis.start(BOOK))
        finish(app)
        assert len(client.requests) == len(groups)
        assert all(r.contract_version == 5 for r in client.requests)
        with app.unit_of_work.transaction() as uow:
            analysis = uow.analyses.get_for_section(BOOK, section.id)
        plan = analysis.content_plan
        assert len(plan.difficulties) == len(story['difficulties'])
        for expected in story['difficulties']:
            actual = next(d for d in plan.difficulties if d.owner_block_id == blocks[expected['owner']].id)
            assert {p.id for p in actual.required_points} == {p['id'] for p in expected['points']}
            assert {(a.block_id, a.start, a.quote) for a in actual.anchors} == {(blocks[a['block']].id, offset(story['blocks'][a['block']], a), a['quote']) for a in expected['anchors']}
        review = app.approve_glossary.review(BOOK)
        if 'glossary' in story:
            choice = story['glossary']
            item = review.item_for(choice['source'])
            assert item is not None
            app.approve_glossary(GlossaryDecisionCommand(book_id=BOOK, source_text=item.source_text, concept_id=item.concept_id,
                decision=GlossaryDecision.CORRECT, translation=choice['corrected'], note=choice['note']))
        processing_run = app.start_processing()(StartProcessingCommand(book_id=BOOK))
        if 'glossary' in story:
            entry = next(e for e in processing_run.glossary_snapshot.entries if e.source_text == story['glossary']['source'])
            assert entry.translation == story['glossary']['corrected']
            assert entry.note == story['glossary']['note']
        good = processing_payload(story, blocks, plan)
        replies = [FakeReply.of_payload(good)]
        if retry:
            replies.insert(0, FakeReply.of_payload(processing_payload(story, blocks, plan, omit_evidence=True)))
        checked_blocks = [
            b for b in blocks
            if not (story['treatments'][blocks.index(b)] == 'READ_AS_IS' and not any(
                d['owner'] == blocks.index(b) or any(a['block'] == blocks.index(b) for a in d['anchors'])
                for d in story.get('difficulties', [])
            ))
        ]
        if checked_blocks:
            replies.append(FakeReply.of_payload(correction_payload(checked_blocks)))
        # FakeLLMClient consumes a single cursor across stages.
        client.replies = (*client.replies, *replies)
        run(app.processing.start(BOOK))
        finish(app)
        with app.unit_of_work.transaction() as uow:
            before = uow.results.list_for_run(processing_run.id)
            logs = uow.llm_calls.list_for_book(BOOK)
        assert len(before) == len(blocks)
        for result, treatment in zip(before, story['treatments'], strict=True):
            assert result.treatment == treatment
            if treatment == 'TRANSLATE':
                assert result.translated_text
            elif treatment == 'READ_AS_IS':
                assert not result.translated_text and not result.glossary_hints
            assert result.content_evidence.plan_sha256 == plan.sha256
            assert result.content_evidence.semantic_correctness == 'not_evaluated'
        if retry:
            rejected = [log for log in logs if not log.success]
            assert len(rejected) == 1 and rejected[0].error is not None
            assert 'аспект' in rejected[0].error.message
            assert len(client.requests) == len(groups) + 3
        correction_requests = [request for request in client.requests
                               if request.kind is LLMResponseKind.CHAPTER_CORRECTION]
        if checked_blocks:
            assert correction_requests and all(request.contract_version == 2 for request in correction_requests)
        else:
            assert not correction_requests
        assert all(
            request.contract_version == (5 if request.kind is LLMResponseKind.CHAPTER_ANALYSIS else 3)
            for request in client.requests
            if request.kind is not LLMResponseKind.CHAPTER_CORRECTION
        )
        if regenerate:
            owner = story['difficulties'][0]['owner']
            client.replies = (*client.replies,
                              FakeReply.of_payload(processing_payload(story, blocks, plan, indices=[owner], regenerated=True)),
                              FakeReply.of_payload(correction_payload((blocks[owner],))))
            run(app.regeneration.start(BOOK, blocks[owner].id))
            finish(app)
        with app.unit_of_work.transaction() as uow:
            after = uow.results.list_for_run(processing_run.id)
            assert uow.documents.get(BOOK) == document
            assert uow.analyses.get_for_section(BOOK, section.id) == analysis
            assert uow.runs.active_for_book(BOOK).glossary_snapshot == processing_run.glossary_snapshot
        if regenerate:
            for i, (old, new) in enumerate(zip(before, after, strict=True)):
                if i == owner:
                    assert new.language_notes[0].note == story['regenerated']
                    assert new.content_evidence != old.content_evidence
                else:
                    assert new == old
        assert hashlib.sha256(app.paths.source_epub(BOOK).read_bytes()).hexdigest() == source_sha
        run(app.start_export(BOOK))
        finish(app)
        roots = exported_documents(app.paths.export_epub(BOOK))
        nodes = [node for root in roots.values() for node in root.iter()]
        originals = [node for node in nodes if node.get('id', '').startswith('source-')]

        def source_text(node):
            src = node
            if 'lg-src' not in (node.get('class') or '').split():
                src = next(
                    (child for child in node.iter() if 'lg-src' in (child.get('class') or '').split()),
                    node,
                )
            chunks = []

            def walk(element):
                if element.tag.rsplit('}', 1)[-1] == 'sup':
                    return
                if element.text:
                    chunks.append(element.text)
                for child in element:
                    walk(child)
                    if child.tail:
                        chunks.append(child.tail)

            walk(src)
            return ''.join(chunks)

        assert [(node.get('id'), source_text(node)) for node in originals] == [
            (f'source-{i}', text) for i, text in enumerate(story['blocks'])]
        visible = '\n'.join(''.join(root.itertext()) for root in roots.values())
        for forbidden in ('content-plan-v2', 'plan_sha256', 'structural_coverage', 'content_evidence', *(d.id for d in plan.difficulties)):
            assert forbidden not in visible
        for expected in story['difficulties']:
            for p in expected['points']:
                body = story['regenerated'] if regenerate and p.get('channel') != 'byr' else p['body']
                assert body in visible
                if p.get('channel') == 'byr':
                    containers = [n for n in nodes if n.tag.rsplit('}', 1)[-1] == 'dd'
                                  and n.getparent().getparent().get('class') == 'linguary-before-you-read']
                else:
                    assert [
                        n for n in nodes
                        if n.tag.rsplit('}', 1)[-1] == 'p'
                        and n.getparent() is not None
                        and n.getparent().tag.rsplit('}', 1)[-1] == 'li'
                        and n.getparent().getparent() is not None
                        and (set((n.getparent().getparent().get('class') or '').split())
                             & {'lg-notes', 'lg-notes-aux'})
                    ] == []
                    containers = [n for n in nodes if (
                                  n.tag.rsplit('}', 1)[-1] == 'span'
                                  and bool(set((n.get('class') or '').split()) & {'lg-note-body', 'lg-note-part'}))
                                  and n.getparent() is not None
                                  and n.getparent().tag.rsplit('}', 1)[-1] == 'li'
                                  and n.getparent().getparent() is not None
                                  and bool(set((n.getparent().getparent().get('class') or '').split())
                                           & {'lg-notes', 'lg-notes-aux'})]
                assert sum(''.join(n.itertext()) == body for n in containers) == 1
                assert all(not any(a.get('hidden') is not None or a.get('aria-hidden') == 'true'
                                   or 'display:none' in a.get('style', '').replace(' ', '')
                                   for a in (n, *n.iterancestors())) for n in containers)
        if regenerate:
            assert story['difficulties'][0]['points'][-1]['body'] not in visible
        if 'glossary' in story:
            assert story['glossary']['corrected'] in visible
            assert story['glossary']['suggested'] not in visible
            assert any(story['glossary']['note'] in request.input_text for request in client.requests[len(groups):])
        return Completed(story, plan, after, tuple(client.requests), roots, tuple(logs))
    finally:
        app.dispose()


def test_multiblock_wordplay_survives_dedup_and_epub(tmp_path):
    completed = pipeline(tmp_path, 'ledger', retry=True, regenerate=True)
    assert len(completed.plan.difficulties[0].anchors) == 2
    assert sum(len(r.language_notes) for r in completed.results) == 1


def test_grammar_and_cultural_help_without_lexical_flood(tmp_path):
    completed = pipeline(tmp_path, 'lantern')
    assert {d.kind for d in completed.plan.difficulties} == {'grammar', 'cultural_reference'}
    assert sum(len(r.language_notes) for r in completed.results) == 2
    assert all(not r.glossary_hints for r in completed.results)


def test_simple_story_accepts_empty_plan(tmp_path):
    completed = pipeline(tmp_path, 'window')
    assert not completed.plan.difficulties
    assert all(not r.translated_text and not r.language_notes and not r.glossary_hints for r in completed.results)


def test_long_chapter_alias_merge_and_repeated_quote(tmp_path):
    completed = pipeline(tmp_path, 'echo')
    analyses = completed.requests[:2]
    assert all('[b1]' in r.input_text and '[b2]' in r.input_text for r in analyses)
    assert STORIES['echo']['blocks'][2] not in analyses[0].input_text
    assert STORIES['echo']['blocks'][0] not in analyses[1].input_text
    assert len({d.id for d in completed.plan.difficulties}) == 2


def test_user_glossary_and_original_unchanged(tmp_path):
    pipeline(tmp_path, 'lantern')


def test_v3_profile_is_enforced_and_network_free(tmp_path):
    from linguary.application.context_builder import ContextBuildError

    story = STORIES['window']
    for bad_profile in ('legacy-v1', 'content-plan-v2'):
        with pytest.raises(ContextBuildError):
            build_application(
                settings=AppSettings(
                    llm=LLMSettings(model='fake-model', api_key='nonworking-test-key', staged_analysis=False),
                    storage=StorageSettings(data_root=str(tmp_path / bad_profile)),
                ),
                llm_client=FakeLLMClient(),
                content_plan_profile=bad_profile,
            )
    client = FakeLLMClient()
    app = make_app(tmp_path / 'v3', client, story)
    try:
        _, section, blocks, _ = import_story(app, story)
        client.replies = (FakeReply.of_payload(analysis_payload(story, list(range(len(blocks))))),)
        run(app.analysis.start(BOOK))
        finish(app)
        assert client.requests[0].contract_version == 5
        with app.unit_of_work.transaction() as uow:
            analysis = uow.analyses.get_for_section(BOOK, section.id)
        assert analysis.content_plan is not None
        assert analysis.content_plan.version == 3
    finally:
        app.dispose()


@pytest.mark.parametrize('level', ['a2', 'b1', 'b2'])
def test_plain_english_structural_contract_pipeline(level):
    """Structural acceptance only; Q-2 language quality remains unevaluated."""
    from linguary.adapters.llm.payloads import parse_payload
    from linguary.application.ports.llm import LLMResponseKind
    from linguary.application.context_builder import snapshot_prompt_templates
    from linguary.application.validators.content_plan import resolve_fragment_assistances
    from linguary.domain import BlockProcessingResult, BlockTreatment
    from linguary.domain.content_plan import ContentPlan, Difficulty, SourceAnchor, RequiredPoint

    original = 'Echo. The cat sat. Echo.'
    anchors = (SourceAnchor('block', 0, 4, 'Echo'), SourceAnchor('block', 19, 23, 'Echo'))
    plan = ContentPlan(version=3, profile='content-plan-v3', difficulties=tuple(
        Difficulty(f'd{i}', (anchor,), 'block', 'vocabulary', 'critical', 'lexical_hint', (RequiredPoint('p', 'Meaning in context'),))
        for i, anchor in enumerate(anchors)))
    templates = snapshot_prompt_templates(source_language='en', target_language='ru', reader_level=level, profile='content-plan-v3', english_help=True)
    assert level.upper() in templates['english_help']
    raw = dict(blocks=[dict(source_block_id='block', treatment='READ_AS_IS', translated_text=None, glossary_hints=[])], language_notes=[], content_evidence=[],
        fragment_assistances=[dict(difficulty_id=f'd{i}', point_ids=['p'], kind='lexical_hint', text='a returning sound') for i in range(2)])
    payload = parse_payload(LLMResponseKind.TRANSLATION_RESULT, json.dumps(raw), contract_version=4)
    bound = resolve_fragment_assistances(plan, payload, (BlockProcessingResult('block', BlockTreatment.READ_AS_IS),), {'block': original}, owner_block_ids=('block',))
    assert tuple(help.anchors[0] for help in bound['block']) == anchors
    assert len(bound['block']) == 2
    assert original[6:18] == 'The cat sat.'
    assert not any(anchor.start < 18 and anchor.end > 6 for help in bound['block'] for anchor in help.anchors)
