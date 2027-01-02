"""Staged analysis uses durable pass results and independent input dependencies."""
from dataclasses import replace

import pytest
from analysis_fakes import (
    BOOK_ID, FakeLanguageDetector, analysis_reply, make_analysis_block,
    make_analysis_document, make_analysis_section, make_book_record,
)

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.models import Base
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.application.context_builder import ContextBuilder, snapshot_prompt_templates
from linguary.application.ports.llm import LLMResponseFormatError, LLMTransportError
from linguary.application.retry_policy import ResultValidationError, RetryPolicy
from linguary.application.use_cases.analyze_chapter import AnalyzeChapter, AnalyzeChapterCommand
from linguary.domain import (
    AnalysisPassKind, BlockSegment, BlockTreatment, BlockType, LLMCallStage, SupportStatus,
)

NARRATIVE = LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE
PEDAGOGICAL = LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL
COMMAND = AnalyzeChapterCommand(BOOK_ID, 'section-1')


def narrative(aliases=('b1',), *, scenes=True, facts=()):
    return FakeReply.of_payload(dict(
        translation_instructions='Сохранять голос автора.', chapter_summary='Holmes opens the door.',
        glossary_candidates=[], context_facts=list(facts),
        scenes=[dict(start_block_id=aliases[0], end_block_id=aliases[-1],
                     summary='Холмс прибывает.', location='Baker Street', participants=['Holmes'],
                     visual_facts=[], visual_assumptions=[])] if scenes else [],
    ))


def pedagogical(aliases=('b1',), *, summary=None, **changes):
    payload = dict(treatment_plan=[dict(source_block_id=a, treatment='READ_AS_IS') for a in aliases],
                   before_you_read=[], difficulties=[], before_you_read_evidence=[])
    if summary is not None:
        payload['reader_chapter_summary'] = summary
    payload.update(changes)
    return FakeReply.of_payload(payload)


@pytest.fixture
def stored_book(tmp_path):
    engine = create_database_engine(tmp_path / 'book.db')
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    section = make_analysis_section(texts=('Holmes opens the door.',))
    document = make_analysis_document((section,))
    with uow.transaction() as tx:
        tx.books.add(make_book_record())
        tx.documents.save(document)
    yield engine, uow, document
    engine.dispose()


def builder(level='b2', *, help=False, notes=8, **kwargs):
    return ContextBuilder(content_plan_profile='content-plan-v3', reader_level=level,
        language_notes_per_chapter=notes, prompt_templates=snapshot_prompt_templates(
            source_language='en', target_language='ru', reader_level=level,
            profile='content-plan-v3', english_help=help), **kwargs)


def scenario(uow, client, *, context=None, attempts=1, **kwargs):
    class OutsideTransactionClient:
        def __getattr__(self, name):
            return getattr(client, name)

        async def generate(self, request):
            assert uow._current.get() is None, 'LLM request held a database transaction'
            return await client.generate(request)

    return AnalyzeChapter(unit_of_work=uow, llm_client=OutsideTransactionClient(),
        language_detector=FakeLanguageDetector(), retry_policy=RetryPolicy(max_attempts=attempts),
        glossary_confidence_threshold=.8, context_builder=context or builder(),
        staged_analysis=True, **kwargs)


async def test_second_pass_failure_preserves_first_pass_and_new_use_case_skips_it(stored_book):
    engine, uow, document = stored_book
    client = FakeLLMClient([narrative(), pedagogical(aliases=())])
    with pytest.raises(ResultValidationError, match='не покрывает'):
        await scenario(uow, client)(COMMAND)
    with uow.transaction() as tx:
        assert tx.analyses.get_for_section(BOOK_ID, COMMAND.section_id) is None
        saved = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE)
        assert saved is not None
        assert saved.payload['schema_version'] == 1
    restarted = SqlAlchemyUnitOfWork.for_engine(engine)
    retry = FakeLLMClient([pedagogical()])
    result = await scenario(restarted, retry)(COMMAND)
    assert [r.stage for r in retry.requests] == [PEDAGOGICAL]
    assert result.analysis.is_complete
    assert len(result.analysis.scenes) == 1
    assert result.analysis.scenes[0].start_block_id == document.sections[0].blocks[0].id
    with restarted.transaction() as tx:
        assert tx.analyses.get_for_section(BOOK_ID, COMMAND.section_id) == result.analysis
        assert tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.PEDAGOGICAL)
    no_calls = FakeLLMClient()
    cached = await scenario(restarted, no_calls)(COMMAND)
    assert cached.attempts == 0
    assert cached.analysis.content_plan == result.analysis.content_plan


@pytest.mark.parametrize('level,help,notes', [('a2', False, 8), ('b1', True, 8), ('b2', False, 0)])
async def test_reader_settings_recompute_only_pedagogy(stored_book, level, help, notes):
    _, uow, _ = stored_book
    await scenario(uow, FakeLLMClient([narrative(), pedagogical()]))(COMMAND)
    summary = 'Holmes opened the door.' if level == 'a2' else None
    client = FakeLLMClient([pedagogical(summary=summary)])
    result = await scenario(uow, client, context=builder(level, help=help, notes=notes))(COMMAND)
    assert [r.stage for r in client.requests] == [PEDAGOGICAL]
    assert result.analysis.chapter_summary == (summary or 'Holmes opens the door.')
    assert client.requests[0].contract_version == (2 if level == 'a2' else 1)


async def test_contextual_false_friends_refresh_only_pedagogical_pass(stored_book):
    _, uow, _ = stored_book
    template_args = dict(
        source_language="en", target_language="ru", reader_level="a2", profile="content-plan-v3",
    )
    templates = dict(snapshot_prompt_templates(**template_args))
    contextual_guidance = [
        line for line in templates["pedagogical_analysis"].splitlines() if "accurate" in line
    ]
    assert len(contextual_guidance) == 1
    templates["pedagogical_analysis"] = templates["pedagogical_analysis"].replace(
        contextual_guidance[0] + "\n", "",
    )
    legacy = ContextBuilder(
        content_plan_profile="content-plan-v3", reader_level="a2",
        language_notes_per_chapter=8, prompt_templates=templates,
    )
    reply = pedagogical(summary="Holmes opened the door.")
    await scenario(uow, FakeLLMClient([narrative(), reply]), context=legacy)(COMMAND)
    with uow.read_transaction() as tx:
        old_pass = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.PEDAGOGICAL)
        assert old_pass is not None

    client = FakeLLMClient([reply])
    result = await scenario(uow, client, context=builder("a2"))(COMMAND)

    request, = client.requests
    assert request.stage is PEDAGOGICAL
    assert contextual_guidance[0] in request.instructions
    assert result.analysis.is_complete
    with uow.read_transaction() as tx:
        new_pass = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.PEDAGOGICAL)
        assert new_pass is not None
        assert new_pass.input_sha256 != old_pass.input_sha256

    cached = FakeLLMClient()
    assert (await scenario(uow, cached, context=builder("a2"))(COMMAND)).attempts == 0
    assert cached.requests == []


def test_narrative_context_and_fingerprint_ignore_reader_only_settings(stored_book):
    _, _, document = stored_book
    section = document.sections[0]
    contexts = [b.for_chapter_narrative_analysis(document, section) for b in
                (builder(), builder('a2'), builder('b1', help=True), builder(notes=0))]
    assert len({(c.request.instructions, c.request.input_text) for c in contexts}) == 1
    hashes = [b.narrative_input_sha256(document, section) for b in
              (builder(), builder('a2'), builder('b1', help=True), builder(notes=0))]
    assert len(set(hashes)) == 1
    assert 'reader_chapter_summary' not in contexts[0].request.instructions


async def test_raw_source_change_invalidates_both_passes(stored_book):
    _, uow, document = stored_book
    await scenario(uow, FakeLLMClient([narrative(), pedagogical()]))(COMMAND)
    section = document.sections[0]
    changed = replace(section, blocks=(replace(section.blocks[0], text='Holmes shuts the door.'),))
    with uow.transaction() as tx:
        tx.documents.save(replace(document, sections=(changed,)))
    client = FakeLLMClient([narrative(), pedagogical()])
    await scenario(uow, client)(COMMAND)
    assert [r.stage for r in client.requests] == [NARRATIVE, PEDAGOGICAL]


async def test_long_chapter_merges_scene_across_fragment_alias_restarts(stored_book):
    engine, uow, _ = stored_book
    section = make_analysis_section(texts=tuple(f'Holmes opens door {n}.' for n in range(6)))
    document = make_analysis_document((section,))
    with uow.transaction() as tx:
        tx.documents.save(document)
    facts = [dict(kind='gender', anchors=[dict(block_id='b1', quote='Holmes')],
                  subject_anchor=dict(block_id='b1', quote='Holmes'), value='male', certainty='explicit')]
    client = FakeLLMClient([*[narrative(('b1', 'b2'), facts=facts) for _ in range(3)],
                            LLMTransportError('offline')])
    with pytest.raises(LLMTransportError, match='offline'):
        await scenario(uow, client, max_fragment_blocks=2)(COMMAND)
    retry = FakeLLMClient([pedagogical(('b1', 'b2')) for _ in range(3)])
    result = await scenario(SqlAlchemyUnitOfWork.for_engine(engine), retry, max_fragment_blocks=2)(COMMAND)
    assert [r.stage for r in retry.requests] == [PEDAGOGICAL] * 3
    scene, = result.analysis.scenes
    assert (scene.start_block_id, scene.end_block_id) == (section.blocks[0].id, section.blocks[-1].id)
    assert {f.subject_anchor.block_id for f in result.analysis.content_plan.context_facts} == {
        section.blocks[n].id for n in (0, 2, 4)}
    assert result.analysis.treatment_plan.block_ids == tuple(b.id for b in section.blocks)


@pytest.mark.parametrize('truncated_stage', [NARRATIVE, PEDAGOGICAL])
async def test_truncation_splits_only_the_affected_pass(stored_book, truncated_stage):
    _, uow, _ = stored_book
    section = make_analysis_section(texts=tuple(f'Holmes opens door {n}.' for n in range(4)))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    truncated = LLMResponseFormatError('too long', truncated=True)
    replies = ([truncated, narrative(('b1', 'b2')), narrative(('b1', 'b2')),
                pedagogical(('b1', 'b2', 'b3', 'b4'))] if truncated_stage == NARRATIVE else
               [narrative(('b1', 'b2', 'b3', 'b4')), truncated,
                pedagogical(('b1', 'b2')), pedagogical(('b1', 'b2'))])
    client = FakeLLMClient(replies)
    result = await scenario(uow, client)(COMMAND)
    assert result.attempts == 4
    assert [r.stage for r in client.requests] == (
        [NARRATIVE] * 3 + [PEDAGOGICAL] if truncated_stage == NARRATIVE else
        [NARRATIVE] + [PEDAGOGICAL] * 3)
    assert result.analysis.is_complete
    assert len(result.analysis.scenes) == 1


async def test_narrative_coverage_failure_retries_with_repair(stored_book):
    _, uow, _ = stored_book
    client = FakeLLMClient([narrative(scenes=False), narrative(), pedagogical()])
    result = await scenario(uow, client, attempts=2)(COMMAND)
    assert result.attempts == 3
    assert client.requests[1].repair_instructions
    assert len(result.analysis.scenes) == 1


async def test_default_is_one_pass_even_for_v3(stored_book):
    _, uow, _ = stored_book
    client = FakeLLMClient([analysis_reply(aliases=('b1',), before_you_read=[],
                                         content_plan=dict(version=3, profile='content-plan-v3',
                                         difficulties=[], before_you_read_evidence=[], context_facts=[]))])
    result = await AnalyzeChapter(unit_of_work=uow, llm_client=client,
        language_detector=FakeLanguageDetector(), retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=.8, context_builder=builder())(COMMAND)
    assert result.analysis.is_complete
    assert [r.stage for r in client.requests] == [LLMCallStage.CHAPTER_ANALYSIS]


def difficulty(alias='b1', quote='Holmes', *, kind='explanation'):
    return dict(id='d1', anchors=[dict(block_id=alias, quote=quote)], owner_block_id=alias,
                kind='grammar', priority='critical', help_kind=kind,
                required_points=[dict(id='p1', description='Объяснить условие')])


@pytest.mark.parametrize('invalid', [
    dict(difficulties=[difficulty(quote='missing')]),
    dict(difficulties=[difficulty(kind='lexical_hint')]),
    dict(
        difficulties=[difficulty(kind='lexical_hint')],
        before_you_read=[dict(expression='Holmes', explanation='Главный сыщик истории.')],
    ),
])
async def test_pedagogical_invalid_quotes_and_channels_preserve_narrative(stored_book, invalid):
    _, uow, _ = stored_book
    client = FakeLLMClient([narrative(), pedagogical(**invalid), pedagogical()])
    result = await scenario(uow, client, attempts=2)(COMMAND)
    assert [r.stage for r in client.requests] == [NARRATIVE, PEDAGOGICAL, PEDAGOGICAL]
    assert client.requests[2].repair_instructions
    assert result.analysis.is_complete


async def test_a2_retries_reader_summary_without_repeating_narrative(stored_book):
    _, uow, _ = stored_book
    summary = 'Holmes opened the door.'
    client = FakeLLMClient([
        narrative(),
        pedagogical(summary='Holmes opened the door.\n\nХолмс открыл дверь.'),
        pedagogical(summary=summary),
    ])
    result = await scenario(uow, client, context=builder('a2'), attempts=2)(COMMAND)
    assert [r.stage for r in client.requests] == [NARRATIVE, PEDAGOGICAL, PEDAGOGICAL]
    assert result.analysis.chapter_summary == summary
    assert result.analysis.content_plan.version == 3


async def test_a2_staged_rejects_two_paragraph_summary_even_with_old_template_text(stored_book):
    _, uow, _ = stored_book
    legacy_summary = 'Holmes opened the door.\n\nХолмс открыл дверь.'
    templates = dict(snapshot_prompt_templates(
        source_language='en', target_language='ru', reader_level='a2', profile='content-plan-v3',
    ))
    templates['pedagogical_analysis'] += '\nВерни ровно два абзаца через пустую строку.'
    ctx_builder = ContextBuilder(
        content_plan_profile='content-plan-v3',
        reader_level='a2',
        language_notes_per_chapter=8,
        prompt_templates=templates,
    )
    client = FakeLLMClient([
        narrative(),
        pedagogical(summary=legacy_summary),
        pedagogical(summary='Holmes opened the door.'),
    ])
    result = await scenario(uow, client, context=ctx_builder, attempts=2)(COMMAND)
    assert [r.stage for r in client.requests] == [NARRATIVE, PEDAGOGICAL, PEDAGOGICAL]
    assert result.analysis.chapter_summary == 'Holmes opened the door.'


async def test_notes_only_sections_require_empty_scenes(stored_book):
    _, uow, _ = stored_book
    section = make_analysis_section(texts=('Holmes opens the door.',))
    section = replace(section, blocks=(replace(section.blocks[0], type=BlockType.FOOTNOTE),))
    assert section.is_notes_only
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    client = FakeLLMClient([narrative(), narrative(scenes=False), pedagogical()])
    result = await scenario(uow, client, attempts=2)(COMMAND)
    assert result.analysis.scenes == ()
    assert [r.stage for r in client.requests] == [NARRATIVE, NARRATIVE, PEDAGOGICAL]
    assert 'служебный раздел' in client.requests[0].input_text


async def test_front_matter_remains_read_as_is_without_llm(stored_book):
    _, uow, _ = stored_book
    section = make_analysis_section(title='Title page', texts=('Title and publisher.',))
    section = replace(section, source_resource_path='titlepage.xhtml')
    document = make_analysis_document((section,))
    assert document.is_front_matter(section)
    with uow.transaction() as tx:
        tx.documents.save(document)
    client = FakeLLMClient()
    result = await scenario(uow, client)(COMMAND)
    assert result.attempts == 0
    assert result.analysis.scenes == ()
    assert result.analysis.content_plan.version == 3
    context = builder().for_chapter_narrative_analysis(document, section)
    assert 'служебный раздел' in context.request.input_text


def install_conditions(uow, *, revision=1, narrative_model='narrative-model', pedagogical_model='teaching-model',
                       temperature=None, api_key='first-secret'):
    from datetime import UTC, datetime
    from uuid import uuid4
    from linguary.domain.book_conditions import BookConditions
    conditions = BookConditions(str(uuid4()), BOOK_ID, revision,
        dict(schema_version=1, models=dict(analysis='fallback', processing='processing', analysis_passes=dict(
            narrative=narrative_model, pedagogical=pedagogical_model)),
            route=dict(provider='fake', base_url='https://public.invalid/v1', route_id='public-route'),
            llm_parameters=dict(api_key=api_key, temperature=temperature)), datetime.now(UTC))
    with uow.transaction() as tx:
        tx.work.add_conditions(conditions)
    return conditions


@pytest.mark.parametrize('change,stages', [
    (dict(pedagogical_model='new-teacher'), [PEDAGOGICAL]),
    (dict(narrative_model='new-narrator'), [NARRATIVE]),
    (dict(temperature=.2), [NARRATIVE, PEDAGOGICAL]),
    (dict(api_key='rotated-secret'), []),
])
async def test_pass_models_and_generation_parameters_invalidate_independently(stored_book, change, stages):
    _, uow, _ = stored_book
    install_conditions(uow)
    await scenario(uow, FakeLLMClient([narrative(), pedagogical()]))(COMMAND)
    install_conditions(uow, revision=2, **change)
    # Narrative model changed but its output did not: accepted pedagogy remains reusable.
    client = FakeLLMClient([narrative() if s == NARRATIVE else pedagogical() for s in stages])
    await scenario(uow, client)(COMMAND)
    assert [r.stage for r in client.requests] == stages


async def test_saved_pass_has_full_stable_dto_and_rejects_corrupt_checksum(stored_book):
    from sqlalchemy import update
    from linguary.adapters.db.models import AnalysisPassResultRow
    from linguary.application.use_cases.analyze_chapter import AnalyzeChapterError
    engine, uow, document = stored_book
    await scenario(uow, FakeLLMClient([narrative(), pedagogical()]))(COMMAND)
    with uow.transaction() as tx:
        saved = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE)
    assert saved.payload['response']['scenes'][0]['start_block_id'] == document.sections[0].blocks[0].id
    broken = dict(saved.payload)
    broken['response'] = {**broken['response'], 'chapter_summary': 'Corrupted.'}
    with engine.begin() as connection:
        connection.execute(update(AnalysisPassResultRow).where(AnalysisPassResultRow.id == saved.id)
                           .values(payload_json=broken))
    with pytest.raises(AnalyzeChapterError, match='сохранённый проход'):
        await scenario(uow, FakeLLMClient())(COMMAND)


async def test_invalid_cached_schema_is_reported_without_using_partial_dto(stored_book):
    from sqlalchemy import update
    from linguary.adapters.db.models import AnalysisPassResultRow
    from linguary.application.use_cases.analyze_chapter import AnalyzeChapterError
    from linguary.domain.content_plan import canonical_sha
    engine, uow, _ = stored_book
    await scenario(uow, FakeLLMClient([narrative(), pedagogical()]))(COMMAND)
    with uow.transaction() as tx:
        saved = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE)
    broken = dict(schema_version=2, response={})
    with engine.begin() as connection:
        connection.execute(update(AnalysisPassResultRow).where(AnalysisPassResultRow.id == saved.id)
                           .values(payload_json=broken, output_sha256=canonical_sha(broken)))
    with pytest.raises(AnalyzeChapterError, match='сохранённый проход'):
        await scenario(uow, FakeLLMClient())(COMMAND)


async def test_fragment_pedagogical_quotes_and_byr_survive_cache_round_trip(stored_book):
    _, uow, _ = stored_book
    section = make_analysis_section(texts=('Holmes opens a door.', 'Watson opens a door.'))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    def taught(name):
        return pedagogical(difficulties=[difficulty(quote=name)],
            before_you_read=[dict(expression=name, explanation='Это имя действующего лица.')],
            before_you_read_evidence=[dict(difficulty_id='d1', point_id='p1',
                artifact_kind='before_you_read.explanation', source_block_id='b1', artifact_index=0,
                body_excerpt='Это имя действующего лица.')])
    client = FakeLLMClient([narrative(), narrative(), taught('Holmes'), taught('Watson')])
    first = await scenario(uow, client, max_fragment_blocks=1)(COMMAND)
    second = await scenario(uow, FakeLLMClient(), max_fragment_blocks=1)(COMMAND)
    assert first.analysis.content_plan == second.analysis.content_plan
    assert len(second.analysis.content_plan.difficulties) == 2
    assert len(second.analysis.content_plan.before_you_read_evidence) == 2
    assert len(second.analysis.scenes) == 1


@pytest.mark.parametrize('level,help', [('a2', False), ('b1', True)])
async def test_real_reanalyze_with_own_glossary_suggestion_reuses_narrative(tmp_path, level, help):
    from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
    from linguary.application.use_cases.reset_processing import ChooseBookConditions
    from linguary.composition import build_application
    from linguary.domain import ConceptType, TermConcept, TermStatus, TermVariant
    from linguary.domain.book_conditions import thaw
    app = build_application(settings=AppSettings(
        llm=LLMSettings(model='pinned', api_key='synthetic-secret', proxy_mode='direct'),
        storage=StorageSettings(data_root=str(tmp_path / 'application'))),
        llm_client=FakeLLMClient(), content_plan_profile='content-plan-v3')
    try:
        section = make_analysis_section(texts=('Holmes opens the door.',))
        source = app.paths.source_epub(BOOK_ID)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'synthetic source')
        with app.unit_of_work.transaction() as tx:
            tx.books.add(replace(make_book_record(), source_epub_path=str(source)))
            tx.documents.save(make_analysis_document((section,)))
        choose = ChooseBookConditions(app.book_conditions, app.book_runtime)
        conditions = choose(BOOK_ID, action='reanalyze', expected_revision=0,
                            settings_revision=0, confirmed=True, reader_level='b2')
        def pinned_context(c):
            return ContextBuilder(content_plan_profile='content-plan-v3',
                reader_level=c.payload['reader_level'], prompt_templates=thaw(c.payload['prompt_templates']))
        import json
        raw = json.loads(narrative().content)
        raw['glossary_candidates'] = [dict(source_text='Holmes', type='person',
            suggested_translation='Холмс', confidence=.9, model_flagged_review=False,
            note='', name_translation_assessment=None)]
        await scenario(app.unit_of_work, FakeLLMClient([FakeReply.of_payload(raw), pedagogical()]),
                       context=pinned_context(conditions))(COMMAND)
        with app.unit_of_work.transaction() as tx:
            tx.glossary.save(TermConcept('own-suggestion', BOOK_ID, ConceptType.PERSON,
                'Holmes', TermStatus.SUGGESTED,
                variants=(TermVariant('own-suggestion', 'ru', 'Холмс'),)))
        fresh = choose(BOOK_ID, action='reanalyze', expected_revision=1,
                       settings_revision=0, confirmed=True, reader_level=level, english_help=help)
        summary = 'Holmes opened the door.' if level == 'a2' else None
        client = FakeLLMClient([pedagogical(summary=summary)])
        result = await scenario(app.unit_of_work, client, context=pinned_context(fresh))(COMMAND)
        assert [r.stage for r in client.requests] == [PEDAGOGICAL]
        assert result.analysis.is_complete
        assert result.analysis.glossary_candidates[0].source_text == 'Holmes'
    finally:
        await app.aclose()


async def test_pedagogical_note_budget_retries_locally(stored_book):
    _, uow, _ = stored_book
    client = FakeLLMClient([narrative(), pedagogical(difficulties=[difficulty()]), pedagogical()])
    await scenario(uow, client, context=builder(notes=0), attempts=2)(COMMAND)
    assert [r.stage for r in client.requests] == [NARRATIVE, PEDAGOGICAL, PEDAGOGICAL]
    assert 'обязательные заметки не помещаются' in client.requests[-1].repair_instructions[0]


@pytest.mark.parametrize('pass_kind', [NARRATIVE, PEDAGOGICAL])
async def test_service_markers_are_rejected_before_pass_is_saved(stored_book, pass_kind):
    import json
    _, uow, _ = stored_book
    if pass_kind == NARRATIVE:
        bad = json.loads(narrative().content)
        bad['chapter_summary'] = 'Holmes opens [b1].'
        replies = [FakeReply.of_payload(bad), narrative(), pedagogical()]
    else:
        replies = [narrative(), pedagogical(summary='Holmes opened [b1].'),
                   pedagogical(summary='Holmes opened the door.')]
    client = FakeLLMClient(replies)
    await scenario(uow, client, context=builder('a2') if pass_kind == PEDAGOGICAL else builder(),
                   attempts=2)(COMMAND)
    assert client.requests[1 if pass_kind == NARRATIVE else 2].repair_instructions


async def test_narrative_attempt_is_accepted_even_if_second_pass_fails(stored_book):
    from sqlalchemy import select
    from linguary.adapters.db.models import LLMAttemptRow
    from linguary.adapters.llm.logging import LoggingLLMClient
    from linguary.application.book_conditions import BookConditionsService
    from linguary.composition.book_runtime import ProvenanceClient
    engine, uow, _ = stored_book
    conditions = install_conditions(uow)
    # Use a real conditions service and logging/provenance decorators, with deterministic source hashing.
    from dataclasses import replace
    from uuid import uuid4
    conditions = replace(conditions, id=str(uuid4()), revision=2,
                         payload={**dict(conditions.payload), 'source_sha256': 'source'})
    with uow.transaction() as tx:
        tx.work.add_conditions(conditions)
    service = BookConditionsService(uow, None, lambda: 0, lambda _: 'source')
    client = ProvenanceClient(LoggingLLMClient(FakeLLMClient([narrative(), pedagogical(aliases=())]),
        unit_of_work=uow, provider='fake', model='pinned'), service, conditions.id)
    with pytest.raises(ResultValidationError, match='не покрывает'):
        await scenario(uow, client)(COMMAND)
    with engine.connect() as connection:
        states = connection.execute(select(LLMAttemptRow.state, LLMAttemptRow.context_json)).all()
    assert {row.context_json['stage']: row.state for row in states} == {
        NARRATIVE.value: 'accepted', PEDAGOGICAL.value: 'rejected'}


async def test_late_narrative_cannot_persist_after_conditions_change(stored_book):
    from linguary.application.book_conditions import ConditionsError
    _, uow, _ = stored_book
    install_conditions(uow)
    inner = FakeLLMClient([narrative()])
    class NewConditionsDuringRequest:
        async def generate(self, request):
            response = await inner.generate(request)
            install_conditions(uow, revision=2)
            return response
    with pytest.raises(ConditionsError, match='conditions_revision_conflict'):
        await scenario(uow, NewConditionsDuringRequest())(COMMAND)
    with uow.transaction() as tx:
        assert tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE) is None
        assert tx.analyses.get_for_section(BOOK_ID, COMMAND.section_id) is None


async def test_glossary_decision_change_invalidates_both_passes(stored_book):
    from linguary.domain import ConceptType, TermConcept, TermStatus, TermVariant
    from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy
    _, uow, _ = stored_book
    policy = NameTranslationPolicy(1, NameTranslationStrategy.SOUND)
    await scenario(uow, FakeLLMClient([narrative(), pedagogical()]),
                   context=builder(name_translation_policy=policy))(COMMAND)
    with uow.transaction() as tx:
        tx.glossary.save(TermConcept('approved', BOOK_ID, ConceptType.PERSON, 'Holmes', TermStatus.APPROVED,
            variants=(TermVariant('approved', 'ru', 'Холмс', TermStatus.APPROVED),)))
    client = FakeLLMClient([narrative(), pedagogical()])
    await scenario(uow, client, context=builder(name_translation_policy=policy))(COMMAND)
    assert [r.stage for r in client.requests] == [NARRATIVE, PEDAGOGICAL]
    assert 'Холмс' in client.requests[0].input_text


async def test_narrative_fact_conflicts_with_glossary_and_retries(stored_book):
    from linguary.domain import ConceptType, TermConcept, TermStatus, TermVariant
    _, uow, _ = stored_book
    with uow.transaction() as tx:
        tx.glossary.save(TermConcept('approved', BOOK_ID, ConceptType.PERSON, 'Holmes', TermStatus.APPROVED,
            note='Женский род.', variants=(TermVariant('approved', 'ru', 'Холмс', TermStatus.APPROVED),)))
    fact = dict(kind='gender', anchors=[dict(block_id='b1', quote='Holmes')],
                subject_anchor=dict(block_id='b1', quote='Holmes'), value='male', certainty='explicit')
    client = FakeLLMClient([narrative(facts=[fact]), narrative(), pedagogical()])
    await scenario(uow, client, attempts=2)(COMMAND)
    assert [r.stage for r in client.requests] == [NARRATIVE, NARRATIVE, PEDAGOGICAL]
    assert client.requests[1].repair_instructions


async def test_cached_visual_facts_keep_verbatim_anchors(stored_book):
    import json
    _, uow, document = stored_book
    raw = json.loads(narrative().content)
    raw['scenes'][0]['visual_facts'] = [dict(anchor=dict(block_id='b1', quote='door'),
        subject='room', detail='A door is present.')]
    raw['scenes'][0]['visual_assumptions'] = ['The door might be wooden.']
    first = await scenario(uow, FakeLLMClient([FakeReply.of_payload(raw), pedagogical()]))(COMMAND)
    second = await scenario(uow, FakeLLMClient())(COMMAND)
    fact, = second.analysis.scenes[0].visual_facts
    block = document.sections[0].blocks[0]
    assert fact.anchor.block_id == block.id
    assert block.text[fact.anchor.start:fact.anchor.end] == 'door'
    assert second.analysis.scenes == first.analysis.scenes
    assert second.analysis.scenes[0].visual_assumptions == ('The door might be wooden.',)


@pytest.mark.parametrize('method', ['for_chapter_narrative_analysis', 'for_chapter_pedagogical_analysis'])
@pytest.mark.parametrize('count,order', [(0, 0), (1, 1)])
def test_staged_context_rejects_invalid_fragment_coordinates(stored_book, method, count, order):
    from linguary.application.analysis_merge import ChapterFragment
    from linguary.application.context_builder import ContextBuildError
    _, _, document = stored_book
    section = document.sections[0]
    kwargs = dict(fragment=ChapterFragment(order, section.blocks), fragment_count=count)
    if method == 'for_chapter_pedagogical_analysis':
        kwargs['narrative_summary'] = 'Holmes opens the door.'
    with pytest.raises(ContextBuildError, match='фрагмент'):
        getattr(builder(), method)(document, section, **kwargs)


async def test_existing_upstream_suggestion_is_not_mistaken_for_own_output(stored_book):
    import json
    from linguary.domain import ConceptType, TermConcept, TermStatus, TermVariant
    from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy
    _, uow, _ = stored_book
    with uow.transaction() as tx:
        tx.glossary.save(TermConcept('upstream', BOOK_ID, ConceptType.PERSON, 'Holmes', TermStatus.SUGGESTED,
            variants=(TermVariant('upstream', 'ru', 'Холмс'),)))
    raw = json.loads(narrative().content)
    raw['glossary_candidates'] = [dict(source_text='Holmes', type='person', suggested_translation='Холмс',
        confidence=.9, model_flagged_review=False, note='', name_translation_assessment=None)]
    context = builder(name_translation_policy=NameTranslationPolicy(1, NameTranslationStrategy.SOUND))
    await scenario(uow, FakeLLMClient([FakeReply.of_payload(raw), pedagogical()]), context=context)(COMMAND)
    cached = await scenario(uow, FakeLLMClient(), context=context)(COMMAND)
    assert cached.attempts == 0


async def test_overwritten_pass_is_archived_with_original_conditions(stored_book):
    from sqlalchemy import select
    from linguary.adapters.db.models import ArtifactRevisionRow
    engine, uow, _ = stored_book
    original = install_conditions(uow)
    await scenario(uow, FakeLLMClient([narrative(), pedagogical()]))(COMMAND)
    with uow.transaction() as tx:
        saved = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE)
    install_conditions(uow, revision=2, narrative_model='new-narrator')
    await scenario(uow, FakeLLMClient([narrative()]))(COMMAND)
    with engine.connect() as connection:
        archived, = connection.execute(select(ArtifactRevisionRow.conditions_id, ArtifactRevisionRow.body_json)
            .where(ArtifactRevisionRow.kind == 'analysis_pass')).all()
    assert archived.conditions_id == original.id
    assert archived.body_json['input_sha256'] == saved.input_sha256
    assert archived.body_json['output_sha256'] == saved.output_sha256
    assert archived.body_json['payload'] == saved.payload


async def test_transient_pedagogical_failure_uses_backoff_without_repeating_narrative(stored_book):
    _, uow, _ = stored_book
    delays = []
    async def sleep(seconds):
        delays.append(seconds)
    client = FakeLLMClient([narrative(), LLMTransportError('temporary'), pedagogical()])
    result = await scenario(uow, client, attempts=2, sleep=sleep)(COMMAND)
    assert delays == [1.0]
    assert [r.stage for r in client.requests] == [NARRATIVE, PEDAGOGICAL, PEDAGOGICAL]
    assert result.attempts == 3
    assert result.analysis.is_complete


async def test_late_pedagogical_split_preserves_byr_parent_quota_with_evidence(stored_book):
    import re
    _, uow, _ = stored_book
    section = make_analysis_section(texts=tuple(
        ' '.join(f'phrase{index}{n}' for n in range(6)) for index in range(6)))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    blocks = {block.id: block for block in section.blocks}
    class BudgetFollowingClient:
        def __init__(self):
            self.requests, self.byr_quotas = [], []
            self.did_split = False
        async def generate(self, request):
            self.requests.append(request)
            aliases = tuple(f'b{n}' for n in range(1, len(request.ordered_block_ids) + 1))
            if request.stage == NARRATIVE:
                reply = narrative(aliases)
            else:
                budget = int(re.search(r'не больше (\d+) BYR', request.input_text).group(1))
                self.byr_quotas.append(budget)
                if not self.did_split and request.ordered_block_ids[0] == section.blocks[3].id:
                    self.did_split = True
                    raise LLMResponseFormatError('late cutoff', truncated=True)
                first = blocks[request.ordered_block_ids[0]]
                expressions = first.text.split()[:budget]
                entries, difficulties, evidence = [], [], []
                for n, expression in enumerate(expressions):
                    explanation = f'Это выражение передаёт отдельный смысл: вариант {n}.'
                    entries.append(dict(expression=expression, explanation=explanation))
                    difficulties.append({**difficulty(quote=expression), 'id': f'd{n}'})
                    evidence.append(dict(difficulty_id=f'd{n}', point_id='p1',
                        artifact_kind='before_you_read.explanation', source_block_id='b1',
                        artifact_index=n, body_excerpt=explanation))
                reply = pedagogical(aliases, before_you_read=entries, difficulties=difficulties,
                                    before_you_read_evidence=evidence)
            return await FakeLLMClient([reply]).generate(request)
    client = BudgetFollowingClient()
    result = await scenario(uow, client, max_fragment_blocks=3, attempts=2)(COMMAND)
    assert client.byr_quotas == [5, 5, 3, 2]
    assert len(result.analysis.before_you_read) == 10
    assert len(result.analysis.content_plan.before_you_read_evidence) == 10
    assert len(result.analysis.content_plan.difficulties) == 10
    assert result.analysis.is_complete


async def test_late_pedagogical_split_preserves_parent_note_budget(stored_book):
    import re
    _, uow, _ = stored_book
    # Nine blocks stay under the 24_000-character cap, so the chapter still splits as [9, 9].
    # A block that receives a note stays above half of an 8_000-character processing group,
    # so two such notes are not asked to share one group.
    lead = 'Holmes opens the door. '
    noted = {0, 1, 2, 3, 9, 10, 13, 14}
    filler = ('word ' * 900)[: 4500 - len(lead)]
    section = make_analysis_section(texts=tuple(
        lead + (filler if index in noted else '')
        for index in range(18)
    ))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    class NoteBudgetFollowingClient:
        def __init__(self):
            self.requests, self.note_quotas = [], []
            self.did_split = False
        async def generate(self, request):
            self.requests.append(request)
            aliases = tuple(f'b{n}' for n in range(1, len(request.ordered_block_ids) + 1))
            if request.stage == NARRATIVE:
                reply = narrative(aliases)
            else:
                budget = int(
                    re.search(
                        r'Бюджет обязательных заметок(?:\s+\([^)]+\))?\s+этого анализа:\s+(?:не более\s+)?(\d+)',
                        request.input_text,
                    ).group(1)
                )
                self.note_quotas.append(budget)
                if not self.did_split and request.ordered_block_ids[0] == section.blocks[9].id:
                    self.did_split = True
                    raise LLMResponseFormatError('late cutoff', truncated=True)
                reply = pedagogical(aliases, difficulties=[
                    {**difficulty(alias=alias), 'id': f'd{index}'}
                    for index, alias in enumerate(aliases[:budget])])
            return await FakeLLMClient([reply]).generate(request)
    client = NoteBudgetFollowingClient()
    result = await scenario(uow, client, max_fragment_blocks=9, attempts=2)(COMMAND)
    assert client.note_quotas == [4, 4, 2, 2]
    assert len({d.owner_block_id for d in result.analysis.content_plan.difficulties}) == 8
    assert result.analysis.is_complete


@pytest.mark.parametrize('conflict_stage', [NARRATIVE, PEDAGOGICAL])
@pytest.mark.parametrize('conflict', ['conditions', 'source', 'task'])
async def test_pass_save_conflicts_stale_only_unaccepted_attempts(stored_book, conflict_stage, conflict):
    from dataclasses import replace
    from sqlalchemy import select
    from uuid import uuid4
    from linguary.adapters.db.models import LLMAttemptRow, LLMCallLogRow
    from linguary.adapters.llm.logging import LoggingLLMClient
    from linguary.application.book_conditions import BookConditionsService, ConditionsError
    from linguary.composition.book_runtime import ProvenanceClient
    from linguary.domain import ProcessingTask, TaskType
    engine, uow, _ = stored_book
    conditions = install_conditions(uow)
    conditions = replace(conditions, id=str(uuid4()), revision=2,
                         payload={**dict(conditions.payload), 'source_sha256': 'source'})
    task = ProcessingTask(id='analysis-task', task_type=TaskType.ANALYZE_CHAPTER,
                                  book_id=BOOK_ID, scope_id=COMMAND.section_id)
    with uow.transaction() as tx:
        tx.work.add_conditions(conditions)
        tx.tasks.add(task)
    digest = ['source']
    service = BookConditionsService(uow, None, lambda: 0, lambda _: digest[0])
    inner = FakeLLMClient([narrative(), pedagogical()])
    class ConflictingClient:
        async def generate(self, request):
            response = await inner.generate(request)
            if request.stage == conflict_stage:
                if conflict == 'conditions':
                    changed = replace(conditions, id=str(uuid4()), revision=3)
                    with uow.transaction() as tx:
                        tx.work.add_conditions(changed)
                elif conflict == 'source':
                    digest[0] = 'changed-source'
                else:
                    with uow.transaction() as tx:
                        tx.tasks.delete(task.id)
            return response
    client = ProvenanceClient(LoggingLLMClient(ConflictingClient(), unit_of_work=uow,
        provider='fake', model='pinned'), service, conditions.id)
    expected = dict(conditions='conditions_revision_conflict', source='source_digest_mismatch',
                    task='task_no_longer_active')[conflict]
    with pytest.raises(ConditionsError, match=expected):
        await scenario(uow, client)(replace(COMMAND, task_id=task.id))
    with engine.connect() as connection:
        rows = connection.execute(select(LLMAttemptRow.state, LLMAttemptRow.context_json,
                                         LLMAttemptRow.outcome_json)).all()
        logs = connection.execute(select(LLMCallLogRow.stage, LLMCallLogRow.diagnostic_meta_json)).all()
    states = {row.context_json['stage']: (row.state, row.outcome_json.get('decision')) for row in rows}
    assert states[NARRATIVE.value] == (('validated', 'stale') if conflict_stage == NARRATIVE else ('accepted', 'accepted'))
    if conflict_stage == PEDAGOGICAL:
        assert states[PEDAGOGICAL.value] == ('validated', 'stale')
    decisions = {row.stage: row.diagnostic_meta_json['decision'] for row in logs}
    assert decisions[conflict_stage.value] == 'stale'
    if conflict_stage == PEDAGOGICAL:
        assert decisions[NARRATIVE.value] == 'accepted'
    with uow.transaction() as tx:
        assert tx.analyses.get_for_section(BOOK_ID, COMMAND.section_id) is None
        saved = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE)
        assert (saved is not None) == (conflict_stage == PEDAGOGICAL)
        assert tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.PEDAGOGICAL) is None


@pytest.mark.parametrize('suggestion_origin', ['suggested', 'skip', 'skip_without_note', 'initial', 'edited_note'])
async def test_reader_reanalyze_recognizes_independently_merged_own_glossary_suggestion(tmp_path, suggestion_origin):
    import json
    from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
    from linguary.application.use_cases.approve_glossary import (
        ApproveGlossary, GlossaryDecision, GlossaryDecisionCommand,
    )
    from linguary.application.use_cases.reset_processing import ChooseBookConditions
    from linguary.composition import build_application
    from linguary.domain import BookStatus, ConceptType, TermConcept, TermStatus, TermVariant
    from linguary.domain.book_conditions import thaw

    class FragmentClient:
        def __init__(self):
            self.requests = []
        async def generate(self, request):
            count = sum(r.stage == NARRATIVE for r in self.requests)
            self.requests.append(request)
            if request.stage == NARRATIVE:
                raw = json.loads(narrative().content)
                raw['glossary_candidates'] = [dict(source_text='Holmes', type='person',
                    suggested_translation='Холмс' if count % 2 == 0 else 'Хоумс',
                    confidence=.95 if count % 2 == 0 else .85,
                    model_flagged_review=False, note='' if count % 2 == 0 else 'Частный сыщик.',
                    name_translation_assessment=None)]
                reply = FakeReply.of_payload(raw)
            else:
                reply = pedagogical()
            return await FakeLLMClient([reply]).generate(request)

    app = build_application(settings=AppSettings(
        llm=LLMSettings(model='pinned', api_key='synthetic-secret', proxy_mode='direct'),
        storage=StorageSettings(data_root=str(tmp_path / 'application'))),
        llm_client=FakeLLMClient(), content_plan_profile='content-plan-v3')
    try:
        section = make_analysis_section(texts=('Holmes opens the door.', 'Holmes enters the room.'))
        source = app.paths.source_epub(BOOK_ID)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'synthetic source')
        def suggestion(note):
            return TermConcept('suggested-holmes', BOOK_ID, ConceptType.PERSON, 'Holmes',
                TermStatus.SUGGESTED, note=note,
                variants=(TermVariant('suggested-holmes', 'ru', 'Холмс'),))
        with app.unit_of_work.transaction() as tx:
            tx.books.add(replace(make_book_record(), source_epub_path=str(source)))
            tx.documents.save(make_analysis_document((section,)))
            if suggestion_origin == 'initial':
                tx.glossary.save(suggestion('Частный сыщик.'))
        choose = ChooseBookConditions(app.book_conditions, app.book_runtime)
        conditions = choose(BOOK_ID, action='reanalyze', expected_revision=0, settings_revision=0,
                            confirmed=True, reader_level='b2')
        def pinned_context(c):
            return ContextBuilder(content_plan_profile='content-plan-v3',
                reader_level=c.payload['reader_level'], prompt_templates=thaw(c.payload['prompt_templates']))
        first = await scenario(app.unit_of_work, FragmentClient(), max_fragment_blocks=1,
                               context=pinned_context(conditions))(COMMAND)
        candidate, = first.analysis.glossary_candidates
        assert (candidate.suggested_translation, candidate.note) == ('Холмс', 'Частный сыщик.')
        if suggestion_origin in {'skip', 'skip_without_note'}:
            with app.unit_of_work.transaction() as tx:
                tx.books.save(replace(tx.books.get(BOOK_ID), status=BookStatus.GLOSSARY_REVIEW))
            saved = ApproveGlossary(unit_of_work=app.unit_of_work, glossary_confidence_threshold=.8)(
                GlossaryDecisionCommand(BOOK_ID, GlossaryDecision.SKIP, source_text='Holmes',
                    note=candidate.note if suggestion_origin == 'skip' else None))
            assert saved.status is TermStatus.SUGGESTED
            assert saved.variant_for('ru').text == 'Холмс'
            assert saved.note == (candidate.note if suggestion_origin == 'skip' else '')
        elif suggestion_origin != 'initial':
            with app.unit_of_work.transaction() as tx:
                tx.glossary.save(suggestion('Уточнение пользователя.' if suggestion_origin == 'edited_note'
                                            else candidate.note))
        fresh = choose(BOOK_ID, action='reanalyze', expected_revision=1, settings_revision=0,
                       confirmed=True, reader_level='b1')
        retry = FragmentClient()
        result = await scenario(app.unit_of_work, retry, max_fragment_blocks=1,
                                context=pinned_context(fresh))(COMMAND)
        assert [r.stage for r in retry.requests] == (
            [NARRATIVE, NARRATIVE, PEDAGOGICAL, PEDAGOGICAL] if suggestion_origin == 'edited_note'
            else [PEDAGOGICAL, PEDAGOGICAL])
        assert result.analysis.is_complete
        if suggestion_origin == 'initial':
            with app.unit_of_work.transaction() as tx:
                saved_pass = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE)
            assert list(saved_pass.payload['input_suggestions'][0]) == ['holmes', 'Холмс', 'Частный сыщик.']
    finally:
        await app.aclose()


def test_pedagogical_context_facts_use_fragment_aliases_and_strip_offsets(stored_book):
    import json
    from linguary.application.analysis_merge import ChapterFragment
    from linguary.domain.content_plan import ContextFact, SourceAnchor

    _, _, _ = stored_book
    section = make_analysis_section(texts=('Holmes enters.', 'She smiles.', 'Watson nods.'))
    document = make_analysis_document((section,))
    b0, b1, b2 = section.blocks
    facts = (
        ContextFact(
            id='a' * 64,
            kind='gender',
            anchors=(SourceAnchor(b0.id, 0, 6, 'Holmes'), SourceAnchor(b1.id, 0, 3, 'She')),
            subject_anchor=SourceAnchor(b1.id, 0, 3, 'She'),
            value='female',
            certainty='explicit',
        ),
        ContextFact(
            id='c' * 64,
            kind='speaker',
            anchors=(SourceAnchor(b1.id, 0, 3, 'She'),),
            subject_anchor=SourceAnchor(b1.id, 0, 3, 'She'),
            value='Twins',
            certainty='explicit',
            joint=True,
        ),
        ContextFact(
            id='d' * 64,
            kind='speaker',
            anchors=(SourceAnchor(b1.id, 0, 3, 'She'),),
            subject_anchor=SourceAnchor(b1.id, 0, 3, 'She'),
            value=None,
            certainty='unknown',
        ),
        ContextFact(
            id='b' * 64,
            kind='gender',
            anchors=(SourceAnchor(b2.id, 0, 6, 'Watson'),),
            subject_anchor=SourceAnchor(b2.id, 0, 6, 'Watson'),
            value='male',
            certainty='explicit',
        ),
    )
    fragment = ChapterFragment(order=1, blocks=(b1,))
    context = builder().for_chapter_pedagogical_analysis(
        document,
        section,
        narrative_summary='Holmes enters and she smiles.',
        context_facts=facts,
        fragment=fragment,
        fragment_count=3,
    )
    prompt = context.request.input_text
    assert b0.id not in prompt
    assert b1.id not in prompt
    assert b2.id not in prompt
    assert 'a' * 64 not in prompt
    legend = (
        'Принятый повествовательный анализ '
        '(context_facts: b=блок, kind=тип, cert=уверенность, val=значение, q=цитата, joint=связанные блоки):\n'
    )
    assert legend in prompt
    payload_str = prompt.split(legend, 1)[1]
    parsed = json.loads(payload_str)
    assert parsed['context_facts'] == [
        {'b': 'b1', 'kind': 'gender', 'cert': 'explicit', 'val': 'female', 'q': 'She'},
        {'b': 'b1', 'kind': 'speaker', 'cert': 'explicit', 'val': 'Twins', 'q': 'She', 'joint': True},
        {'b': 'b1', 'kind': 'speaker', 'cert': 'unknown', 'q': 'She'},
    ]


async def test_multi_fragment_narrative_findings_keep_all_instructions_and_sanitize_scene(stored_book):
    import json
    _, uow, _ = stored_book
    section = make_analysis_section(texts=('Holmes opens door 1.', 'Note text.', 'Holmes opens door 2.'))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    raw_1 = json.loads(narrative(('b1',)).content)
    raw_1['translation_instructions'] = 'Сохранять первое правило.'
    raw_1['scenes'][0]['visual_facts'] = [
        dict(anchor=dict(block_id='b1', quote='door'), subject='door', detail='Open door.')
    ]
    raw_2 = json.loads(narrative(('b1',)).content)
    raw_2['translation_instructions'] = 'Сохранять второе правило.'
    client = FakeLLMClient([
        FakeReply.of_payload(raw_1),
        FakeReply.of_payload(raw_2),
        narrative(('b1',)),
        pedagogical(('b1',)),
        pedagogical(('b1',)),
        pedagogical(('b1',)),
    ])
    await scenario(uow, client, max_fragment_blocks=1)(COMMAND)
    third_narrative_prompt = client.requests[2].input_text
    assert 'Сохранять первое правило.' in third_narrative_prompt
    assert 'Сохранять второе правило.' in third_narrative_prompt
    assert 'Последняя сцена: {' in third_narrative_prompt
    for block in section.blocks:
        assert block.id not in third_narrative_prompt
    assert 'scene_id' not in third_narrative_prompt


async def test_multi_fragment_pedagogical_remaps_stem_duplicate_byr_with_different_explanation_and_retries_merge_conflict(stored_book):
    _, uow, _ = stored_book
    section = make_analysis_section(texts=('Holmes opens a door.', 'Holmes shuts a door.'))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    frag1_ped = pedagogical(
        ('b1',),
        difficulties=[difficulty(quote='Holmes')],
        before_you_read=[dict(expression='Holmes', explanation='Первое объяснение имени сыщика.')],
        before_you_read_evidence=[dict(
            difficulty_id='d1', point_id='p1', artifact_kind='before_you_read.explanation',
            source_block_id='b1', artifact_index=0, body_excerpt='Первое объяснение имени сыщика.',
        )],
    )
    frag2_ped_stem_diff_explanation = pedagogical(
        ('b1',),
        difficulties=[difficulty(quote='Holmes')],
        before_you_read=[dict(expression='Holmes', explanation='Второе независимое объяснение имени.')],
        before_you_read_evidence=[dict(
            difficulty_id='d1', point_id='p1', artifact_kind='before_you_read.explanation',
            source_block_id='b1', artifact_index=0, body_excerpt='Второе независимое объяснение имени.',
        )],
    )
    client = FakeLLMClient([
        narrative(('b1',)),
        narrative(('b1',)),
        frag1_ped,
        frag2_ped_stem_diff_explanation,
    ])
    result = await scenario(uow, client, max_fragment_blocks=1)(COMMAND)
    assert len(result.analysis.before_you_read) == 1
    assert len(result.analysis.content_plan.before_you_read_evidence) == 2
    assert all(
        ev.body_excerpt == 'Первое объяснение имени сыщика.'
        for ev in result.analysis.content_plan.before_you_read_evidence
    )


async def test_multi_fragment_pass_persists_completed_fragments_and_cleans_up_on_completion(stored_book):
    _, uow, _ = stored_book
    section = make_analysis_section(texts=('Holmes opens door 1.', 'Holmes opens door 2.'))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    client = FakeLLMClient([
        narrative(('b1',)),
        narrative(('b1',)),
        pedagogical(('b1',)),
        LLMTransportError('second pedagogical fragment failed'),
    ])
    with pytest.raises(LLMTransportError, match='second pedagogical fragment failed'):
        await scenario(uow, client, max_fragment_blocks=1)(COMMAND)
    with uow.transaction() as tx:
        passes = tx.analyses.list_passes_for_section(BOOK_ID, COMMAND.section_id)
        assert [(p.pass_kind, bool(p.scope_key)) for p in passes] == [
            (AnalysisPassKind.NARRATIVE, False),
            (AnalysisPassKind.PEDAGOGICAL, True),
        ]
    retry = FakeLLMClient([pedagogical(('b1',))])
    result = await scenario(uow, retry, max_fragment_blocks=1)(COMMAND)
    assert [r.stage for r in retry.requests] == [PEDAGOGICAL]
    assert result.attempts == 1
    with uow.transaction() as tx:
        passes_after = tx.analyses.list_passes_for_section(BOOK_ID, COMMAND.section_id)
        assert [(p.pass_kind, p.scope_key) for p in passes_after] == [
            (AnalysisPassKind.NARRATIVE, ''),
            (AnalysisPassKind.PEDAGOGICAL, ''),
        ]


async def test_multi_chapter_reanalyze_after_skip_reuses_narrative_across_all_chapters(tmp_path):
    import json
    from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
    from linguary.application.use_cases.approve_glossary import (
        ApproveGlossary, GlossaryDecision, GlossaryDecisionCommand,
    )
    from linguary.application.use_cases.reset_processing import ChooseBookConditions
    from linguary.composition import build_application
    from linguary.domain import BookStatus
    from linguary.domain.book_conditions import thaw

    app = build_application(
        settings=AppSettings(
            llm=LLMSettings(model='pinned', api_key='synthetic-secret', proxy_mode='direct'),
            storage=StorageSettings(data_root=str(tmp_path / 'application')),
        ),
        llm_client=FakeLLMClient(),
        content_plan_profile='content-plan-v3',
    )
    try:
        sec1 = make_analysis_section(section_id='section-1', order=0, texts=('Holmes opens the door.',))
        sec2 = make_analysis_section(section_id='section-2', order=1, texts=('Holmes enters the room.',))
        source = app.paths.source_epub(BOOK_ID)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'synthetic source')
        with app.unit_of_work.transaction() as tx:
            tx.books.add(replace(make_book_record(), source_epub_path=str(source)))
            tx.documents.save(make_analysis_document((sec1, sec2)))
        choose = ChooseBookConditions(app.book_conditions, app.book_runtime)
        conditions = choose(
            BOOK_ID, action='reanalyze', expected_revision=0, settings_revision=0, confirmed=True, reader_level='b2'
        )

        def pinned_context(c):
            return ContextBuilder(
                content_plan_profile='content-plan-v3',
                reader_level=c.payload['reader_level'],
                prompt_templates=thaw(c.payload['prompt_templates']),
            )

        raw1 = json.loads(narrative().content)
        raw1['glossary_candidates'] = [dict(
            source_text='Holmes', type='person', suggested_translation='Холмс',
            confidence=.95, model_flagged_review=False, note='Частный сыщик.',
            name_translation_assessment=None,
        )]
        await scenario(
            app.unit_of_work,
            FakeLLMClient([FakeReply.of_payload(raw1), pedagogical()]),
            context=pinned_context(conditions),
        )(AnalyzeChapterCommand(BOOK_ID, 'section-1'))
        await scenario(
            app.unit_of_work,
            FakeLLMClient([narrative(), pedagogical()]),
            context=pinned_context(conditions),
        )(AnalyzeChapterCommand(BOOK_ID, 'section-2'))

        with app.unit_of_work.transaction() as tx:
            tx.books.save(replace(tx.books.get(BOOK_ID), status=BookStatus.GLOSSARY_REVIEW))
        ApproveGlossary(unit_of_work=app.unit_of_work, glossary_confidence_threshold=.8)(
            GlossaryDecisionCommand(BOOK_ID, GlossaryDecision.SKIP, source_text='Holmes', note=None)
        )

        fresh = choose(
            BOOK_ID, action='reanalyze', expected_revision=1, settings_revision=0, confirmed=True, reader_level='b1'
        )
        client1 = FakeLLMClient([pedagogical()])
        await scenario(app.unit_of_work, client1, context=pinned_context(fresh))(
            AnalyzeChapterCommand(BOOK_ID, 'section-1')
        )
        assert [r.stage for r in client1.requests] == [PEDAGOGICAL]

        client2 = FakeLLMClient([pedagogical()])
        await scenario(app.unit_of_work, client2, context=pinned_context(fresh))(
            AnalyzeChapterCommand(BOOK_ID, 'section-2')
        )
        assert [r.stage for r in client2.requests] == [PEDAGOGICAL]
    finally:
        await app.aclose()


def test_save_pass_updates_loaded_row_in_same_sqlalchemy_session(stored_book):
    from linguary.domain import AnalysisPassResult
    _, uow, _ = stored_book
    first = AnalysisPassResult(
        id='pass-1', book_id=BOOK_ID, section_id='section-1', pass_kind=AnalysisPassKind.NARRATIVE,
        scope_key='', input_sha256='1' * 64, output_sha256='a' * 64, conditions_id=None,
        attempt_id='att-1', payload={'schema_version': 1, 'response': {'v': 1}},
    )
    second = AnalysisPassResult(
        id='pass-2', book_id=BOOK_ID, section_id='section-1', pass_kind=AnalysisPassKind.NARRATIVE,
        scope_key='', input_sha256='2' * 64, output_sha256='b' * 64, conditions_id=None,
        attempt_id='att-2', payload={'schema_version': 1, 'response': {'v': 2}},
    )
    with uow.transaction() as tx:
        tx.analyses.save_pass(first)
        loaded_1 = tx.analyses.get_pass(BOOK_ID, 'section-1', AnalysisPassKind.NARRATIVE)
        assert loaded_1.input_sha256 == '1' * 64
        tx.analyses.save_pass(second)
        loaded_2 = tx.analyses.get_pass(BOOK_ID, 'section-1', AnalysisPassKind.NARRATIVE)
        assert loaded_2.input_sha256 == '2' * 64
        assert loaded_2.attempt_id == 'att-2'


async def test_pedagogical_pass_receives_current_chapter_narrative_glossary_and_name_policy(stored_book):
    import json
    from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=('Holmes lives on Baker Street.', 'Watson arrives at noon.')
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    policy = NameTranslationPolicy(1, NameTranslationStrategy.SOUND)
    templates = snapshot_prompt_templates(
        source_language='en',
        target_language='ru',
        reader_level='a2',
        profile='content-plan-v3',
        name_translation_policy=policy,
    )
    ctx_builder = ContextBuilder(
        content_plan_profile='content-plan-v3',
        reader_level='a2',
        prompt_templates=templates,
        name_translation_policy=policy,
    )

    raw_1 = json.loads(narrative(('b1',)).content)
    raw_1['chapter_summary'] = 'Holmes waits on Baker Street.'
    raw_1['glossary_candidates'] = [
        dict(
            source_text='Baker Street',
            type='place',
            suggested_translation='Бейкер-стрит',
            confidence=0.95,
            model_flagged_review=False,
            note='Улица в Лондоне.',
            name_translation_assessment=None,
        )
    ]
    raw_2 = json.loads(narrative(('b1',)).content)
    raw_2['chapter_summary'] = 'Holmes waits on Baker Street and Watson arrives.'

    summary_1 = 'Holmes waited on Baker Street.'
    summary_2 = 'Holmes waited on Baker Street and Watson arrived.'
    client = FakeLLMClient([
        FakeReply.of_payload(raw_1),
        FakeReply.of_payload(raw_2),
        pedagogical(('b1',), summary=summary_1),
        pedagogical(('b1',), summary=summary_2),
    ])
    await scenario(uow, client, context=ctx_builder, max_fragment_blocks=1)(COMMAND)

    ped_requests = [r for r in client.requests if r.stage == PEDAGOGICAL]
    assert len(ped_requests) == 2
    for req in ped_requests:
        assert 'Политика имён' not in req.instructions
        assert 'name_translation_assessment' not in req.instructions
        assert '- Baker Street [place] -> Бейкер-стрит (Улица в Лондоне.)' in req.input_text


def save_segmented_block(uow, parts, sentences):
    """Replace the stored chapter with one block split into these spans."""
    text = "".join(parts)
    offset = 0
    spans = []
    for part, sentence in zip(parts, sentences, strict=True):
        spans.append(BlockSegment(offset, offset + len(part), sentence))
        offset += len(part)
    block = replace(
        make_analysis_block(section_id="section-1", order=0, text=text),
        segments=tuple(spans),
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((make_analysis_section(blocks=(block,)),)))
    return block


def plan_reply(treatment, segments):
    return pedagogical(treatment_plan=[dict(
        source_block_id="b1", treatment=treatment, segments=segments,
    )])


def _plan_item(analysis, block_id):
    return next(item for item in analysis.treatment_plan.items if item.block_id == block_id)


async def test_segment_treatments_build_mixed_plan_item(stored_book):
    """Segment modes are stored in span order, and the block mode is the strongest."""
    _, uow, _ = stored_book
    block = save_segmented_block(
        uow, ("Holmes speaks. ", "Watson listens."), (0, 1),
    )
    result = await scenario(uow, FakeLLMClient([
        narrative(),
        plan_reply("TRANSLATE", [
            dict(index=2, treatment="TRANSLATE"),
            dict(index=1, treatment="READ_AS_IS"),
        ]),
    ]))(COMMAND)
    item = _plan_item(result.analysis, block.id)
    assert item.treatment is BlockTreatment.TRANSLATE
    assert item.segment_treatments == (
        BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE,
    )


async def test_different_treatments_in_same_sentence_rejected_by_merge(stored_book):
    """Spans of one sentence cannot keep different modes."""
    _, uow, _ = stored_book
    save_segmented_block(
        uow, ("Holmes speaks softly ", "and then stops."), (0, 0),
    )
    client = FakeLLMClient([
        narrative(),
        plan_reply("TRANSLATE", [
            dict(index=1, treatment="READ_AS_IS"),
            dict(index=2, treatment="TRANSLATE"),
        ]),
    ])
    with pytest.raises(ResultValidationError, match="разные режимы"):
        await scenario(uow, client)(COMMAND)


async def test_partial_segment_coverage_rejected(stored_book):
    """A missing span, a repeated index, and an index past the spans are rejected."""
    _, uow, _ = stored_book
    save_segmented_block(
        uow, ("One. ", "Two. ", "Three."), (0, 1, 2),
    )
    cases = (
        ([dict(index=1, treatment="READ_AS_IS"), dict(index=3, treatment="TRANSLATE")],
         "не все сегменты"),
        ([dict(index=1, treatment="READ_AS_IS"), dict(index=1, treatment="TRANSLATE")],
         "повторно"),
        ([dict(index=1, treatment="READ_AS_IS"), dict(index=4, treatment="TRANSLATE")],
         "вне диапазона"),
    )
    for index, (segments, message) in enumerate(cases):
        client = FakeLLMClient(
            [plan_reply("TRANSLATE", segments)] if index else
            [narrative(), plan_reply("TRANSLATE", segments)]
        )
        with pytest.raises(ResultValidationError, match=message):
            await scenario(uow, client)(COMMAND)


async def test_segments_for_short_block_rejected(stored_book):
    """A one-span block normalizes consistent `segments` and rejects mismatched `segments`."""
    _, uow, _ = stored_book
    # Consistent single-segment list normalizes cleanly to whole-block treatment.
    ok_result = await scenario(
        uow,
        FakeLLMClient([
            narrative(),
            plan_reply("READ_AS_IS", [dict(index=1, treatment="READ_AS_IS")]),
        ]),
    )(COMMAND)
    assert ok_result.analysis.is_complete
    # Mismatched single-segment list is still rejected.
    with uow.transaction() as tx:
        tx.analyses.delete_passes_for_book(BOOK_ID)
    client = FakeLLMClient([
        narrative(),
        plan_reply("READ_AS_IS", [dict(index=1, treatment="TRANSLATE")]),
    ])
    with pytest.raises(ResultValidationError, match="одного сегмента"):
        await scenario(uow, client)(COMMAND)


async def test_uniform_segments_collapse_to_block_treatment(stored_book):
    """Identical segment modes collapse, and the block mode stays that mode."""
    _, uow, _ = stored_book
    block = save_segmented_block(
        uow, ("Holmes speaks. ", "Watson listens."), (0, 1),
    )
    result = await scenario(uow, FakeLLMClient([
        narrative(),
        plan_reply("GLOSSARY_ONLY", [
            dict(index=2, treatment="GLOSSARY_ONLY"),
            dict(index=1, treatment="GLOSSARY_ONLY"),
        ]),
    ]))(COMMAND)
    item = _plan_item(result.analysis, block.id)
    assert item.treatment is BlockTreatment.GLOSSARY_ONLY
    assert item.segment_treatments == ()
    assert result.analysis.treatment_plan.segment_treatments_for(block.id, 2) == (
        BlockTreatment.GLOSSARY_ONLY, BlockTreatment.GLOSSARY_ONLY,
    )


async def test_description_kept_for_person_and_place_only(stored_book):
    """A candidate description survives for all five ConceptType values."""
    import json

    _, uow, _ = stored_book
    candidates = [
        dict(source_text="Holmes", type="person", suggested_translation="Холмс",
             confidence=0.95, model_flagged_review=False, note="",
             description="Детектив с Бейкер-стрит."),
        dict(source_text="Baker Street", type="place", suggested_translation="Бейкер-стрит",
             confidence=0.95, model_flagged_review=False, note="",
             description="Улица в Лондоне."),
        dict(source_text="actual", type="term", suggested_translation="действительный",
             confidence=0.95, model_flagged_review=False, note="",
             description="ложный друг: не «актуальный»."),
        dict(source_text="Scotland Yard", type="organization",
             suggested_translation="Скотленд-Ярд", confidence=0.95,
             model_flagged_review=False, note="", description="Лондонская полиция."),
        dict(source_text="speckled band", type="fictional_concept",
             suggested_translation="пёстрая лента", confidence=0.95,
             model_flagged_review=False, note="", description="Вымышленный предмет."),
    ]
    raw = json.loads(narrative().content)
    raw["glossary_candidates"] = candidates
    result = await scenario(uow, FakeLLMClient([
        FakeReply.of_payload(raw), pedagogical(),
    ]))(COMMAND)
    by_source = {item.source_text: item.description for item in result.analysis.glossary_candidates}
    assert by_source == {
        "Holmes": "Детектив с Бейкер-стрит.",
        "Baker Street": "Улица в Лондоне.",
        "actual": "ложный друг: не «актуальный».",
        "Scotland Yard": "Лондонская полиция.",
        "speckled band": "Вымышленный предмет.",
    }


A2_SUMMARY = 'A speaker asked for a small box.'
_LONG_QUOTE = '“Please bring the small red wooden box from the front hall to the kitchen table before noon.”'
_LONG_CRATE = '“Please carry the small red wooden crate from the front hall to the kitchen table before noon.”'


def _block(order, text, *, type=BlockType.PARAGRAPH, segments=()):
    block = make_analysis_block(section_id='section-1', order=order, text=text, type=type)
    return replace(block, segments=segments) if segments else block


def _store(uow, blocks):
    section = make_analysis_section(blocks=tuple(blocks))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    return section


def _aliases(count):
    return tuple(f'b{index}' for index in range(1, count + 1))


def _plan(treatments):
    return [dict(source_block_id=alias, treatment=treatment) for alias, treatment in treatments]


def _vocab(alias, quote, difficulty_id, *, help_kind='lexical_hint', kind='vocabulary'):
    return dict(id=difficulty_id, anchors=[dict(block_id=alias, quote=quote)], owner_block_id=alias,
                kind=kind, priority='useful', help_kind=help_kind,
                required_points=[dict(id='p1', description='Объяснить значение слова в этой реплике.')])


def _modes(analysis, blocks):
    plan = analysis.treatment_plan
    return {block.text: plan.treatment_for(block.id) for block in blocks}


async def test_a2_dialogue_longer_than_eight_words_promoted_to_translate(stored_book):
    """A quoted A2 block or dialogue segment longer than fifteen words becomes TRANSLATE."""
    from sqlalchemy import update

    from linguary.adapters.db.models import AnalysisPassResultRow
    from linguary.application.analysis_pass_cache import decode_pass, encode_pass
    from linguary.domain import BlockSegment
    from linguary.domain.content_plan import canonical_sha

    engine, uow, _ = stored_book
    quote_block = _block(0, _LONG_QUOTE, type=BlockType.QUOTE)
    segment_text = _LONG_QUOTE + ' The cat slept.'
    split = len(_LONG_QUOTE)
    segment_block = _block(1, segment_text, segments=(
        BlockSegment(0, split, 0), BlockSegment(split, len(segment_text), 1),
    ))
    _store(uow, (quote_block, segment_block))

    class FragmentClient:
        async def generate(self, request):
            aliases = _aliases(len(request.ordered_block_ids))
            if request.stage == NARRATIVE:
                reply = narrative(aliases)
            elif request.ordered_block_ids == (segment_block.id,):
                reply = pedagogical(summary=A2_SUMMARY, treatment_plan=[dict(
                    source_block_id='b1', treatment='GLOSSARY_ONLY',
                    segments=[dict(index=1, treatment='GLOSSARY_ONLY'),
                              dict(index=2, treatment='READ_AS_IS')])])
            else:
                reply = pedagogical(aliases, summary=A2_SUMMARY)
            return await FakeLLMClient([reply]).generate(request)

    result = await scenario(uow, FragmentClient(), context=builder('a2'), max_fragment_blocks=1)(COMMAND)
    plan = result.analysis.treatment_plan
    assert plan.treatment_for(quote_block.id) is BlockTreatment.TRANSLATE
    assert plan.treatment_for(segment_block.id) is BlockTreatment.TRANSLATE
    assert plan.segment_treatments_for(segment_block.id, 2) == (
        BlockTreatment.TRANSLATE, BlockTreatment.READ_AS_IS,
    )
    with uow.transaction() as tx:
        saved = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.PEDAGOGICAL)
    by_id = {item['source_block_id']: item for item in saved.payload['response']['treatment_plan']}
    assert by_id[quote_block.id]['treatment'] == 'TRANSLATE'
    assert by_id[segment_block.id]['treatment'] == 'TRANSLATE'
    assert [segment['treatment'] for segment in by_id[segment_block.id]['segments']] == [
        'TRANSLATE', 'READ_AS_IS',
    ]

    decoded = decode_pass(saved.payload, pass_kind=AnalysisPassKind.PEDAGOGICAL)
    reverted = replace(decoded, treatment_plan=tuple(
        replace(item, treatment=BlockTreatment.READ_AS_IS, segments=())
        if item.source_block_id == quote_block.id else item
        for item in decoded.treatment_plan))
    encoded = encode_pass(reverted)
    with engine.begin() as connection:
        connection.execute(update(AnalysisPassResultRow).where(AnalysisPassResultRow.id == saved.id)
                           .values(payload_json=encoded, output_sha256=canonical_sha(encoded)))
    cached = await scenario(uow, FakeLLMClient(), context=builder('a2'), max_fragment_blocks=1)(COMMAND)
    assert cached.attempts == 0
    assert cached.analysis.treatment_plan.treatment_for(quote_block.id) is BlockTreatment.TRANSLATE

    one_pass_block = _block(0, _LONG_QUOTE)
    section = _store(uow, (one_pass_block,))
    from analysis_fakes import analysis_reply
    one_pass = FakeLLMClient([analysis_reply(
        aliases=('b1',), treatment='READ_AS_IS', chapter_summary=A2_SUMMARY, before_you_read=[],
        content_plan=dict(version=3, profile='content-plan-v3', difficulties=[],
                          before_you_read_evidence=[], context_facts=[]))])
    single = await AnalyzeChapter(unit_of_work=uow, llm_client=one_pass,
        language_detector=FakeLanguageDetector(), retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=.8, context_builder=builder('a2'))(COMMAND)
    assert single.analysis.treatment_plan.treatment_for(section.blocks[0].id) is BlockTreatment.TRANSLATE


async def test_a2_dialogue_with_conditional_or_reporting_difficulty_promoted_to_translate(stored_book):
    """A short quote is translated for a subordinator or a non-basic reporting verb.

    Remark vocabulary promotes a reply only when it is longer than fifteen words
    or the speech verb is non-basic without a glossary-only difficulty covering it.
    A short elementary reply keeps its mode.
    """
    _, uow, _ = stored_book
    cases = (
        ('‘Stay here if you can.’', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Come in,’ she demanded.', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Yes,’ he murmured.', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Stop,’ she snapped.', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Yes,’ he whispered.', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Yes,’ he said grudgingly.', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('“Call me when you arrive.”', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('"Bring it because I asked."', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Leave unless I call.’', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Ask whether he came today.’', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Wait although it is late.’', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Stay though it is cold.’', 'READ_AS_IS', BlockTreatment.TRANSLATE, None),
        ('‘Hello,’ he said about the ledger.', 'GLOSSARY_ONLY', BlockTreatment.GLOSSARY_ONLY,
         _vocab('b13', 'ledger', 'd-ledger')),
        ('‘Hello,’ he said about the actual.', 'GLOSSARY_ONLY', BlockTreatment.GLOSSARY_ONLY,
         _vocab('b14', 'actual', 'd-actual', kind='false_friend')),
        ('‘Hello ledger,’ he said.', 'GLOSSARY_ONLY', BlockTreatment.GLOSSARY_ONLY,
         _vocab('b15', 'ledger', 'd-inside')),
        ('‘Hello,’ he said about the tense.', 'READ_AS_IS', BlockTreatment.READ_AS_IS,
         _vocab('b16', 'tense', 'd-tense', help_kind='explanation', kind='grammar')),
    )
    blocks = tuple(_block(index, text) for index, (text, *_rest) in enumerate(cases))
    _store(uow, blocks)
    aliases = _aliases(len(blocks))
    difficulties = [case[3] for case in cases if case[3] is not None]
    taught = pedagogical(summary=A2_SUMMARY, treatment_plan=_plan(zip(aliases, (case[1] for case in cases), strict=True)),
                         difficulties=difficulties)
    result = await scenario(uow, FakeLLMClient([narrative(aliases), taught]),
                            context=builder('a2'))(COMMAND)
    assert _modes(result.analysis, blocks) == {block.text: case[2] for block, case in zip(blocks, cases, strict=True)}
    by_quote = {}
    for item in result.analysis.content_plan.difficulties:
        by_quote.setdefault(item.anchors[0].quote, []).append(item.help_kind)
    assert by_quote['ledger'] == ['lexical_hint', 'lexical_hint']
    assert by_quote['actual'] == ['lexical_hint']
    assert by_quote['tense'] == ['explanation']


async def test_a2_promoted_glossary_only_dialogue_switches_lexical_hint_to_explanation(stored_book):
    """A GLOSSARY_ONLY dialogue that becomes TRANSLATE drops vocabulary+lexical_hint while BYR-covered READ_AS_IS keeps lexical_hint."""
    _, uow, _ = stored_book
    promoted = _block(0, _LONG_QUOTE)
    covered = _block(1, _LONG_CRATE)
    kept = _block(2, '‘Go alone!’ he said loudly.')
    _store(uow, (promoted, covered, kept))
    explanation = 'Это слово называет ящик, а не животное.'
    taught = pedagogical(summary=A2_SUMMARY, treatment_plan=_plan((
        ('b1', 'GLOSSARY_ONLY'), ('b2', 'READ_AS_IS'), ('b3', 'GLOSSARY_ONLY'),
    )), difficulties=[
        _vocab('b1', 'box', 'd-box'),
        _vocab('b2', 'crate', 'd-crate'),
        _vocab('b3', 'alone', 'd-alone'),
    ], before_you_read=[dict(expression='crate', explanation=explanation)],
        before_you_read_evidence=[dict(difficulty_id='d-crate', point_id='p1',
            artifact_kind='before_you_read.explanation', source_block_id='b2', artifact_index=0,
            body_excerpt=explanation)])
    result = await scenario(uow, FakeLLMClient([narrative(('b1', 'b2', 'b3')), taught]),
                            context=builder('a2'))(COMMAND)
    plan = result.analysis.treatment_plan
    assert plan.treatment_for(promoted.id) is BlockTreatment.TRANSLATE
    assert plan.treatment_for(covered.id) is BlockTreatment.TRANSLATE
    assert plan.treatment_for(kept.id) is BlockTreatment.GLOSSARY_ONLY
    by_quote = {item.anchors[0].quote: item.help_kind for item in result.analysis.content_plan.difficulties}
    assert by_quote == {'crate': 'lexical_hint', 'alone': 'lexical_hint'}
    with uow.transaction() as tx:
        saved = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.PEDAGOGICAL)
    saved_help = {item['anchors'][0]['quote']: item['help_kind']
                  for item in saved.payload['response']['difficulties']}
    assert 'box' not in saved_help
    assert saved_help['crate'] == 'lexical_hint'

    one_pass_block = _block(0, _LONG_QUOTE)
    section = _store(uow, (one_pass_block,))
    from analysis_fakes import analysis_reply
    one_pass = FakeLLMClient([analysis_reply(
        aliases=('b1',), treatment='GLOSSARY_ONLY', chapter_summary=A2_SUMMARY, before_you_read=[],
        content_plan=dict(version=3, profile='content-plan-v3', before_you_read_evidence=[], context_facts=[],
            difficulties=[_vocab('b1', 'box', 'd-box')]))])
    single = await AnalyzeChapter(unit_of_work=uow, llm_client=one_pass,
        language_detector=FakeLanguageDetector(), retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=.8, context_builder=builder('a2'))(COMMAND)
    assert single.analysis.treatment_plan.treatment_for(section.blocks[0].id) is BlockTreatment.TRANSLATE
    assert single.analysis.content_plan.difficulties == ()


async def test_a2_elementary_short_dialogues_and_non_dialogue_lines_keep_mode(stored_book):
    """Short elementary replies and lines without dialogue quotes keep their mode."""
    import linguary.application.analysis_merge as analysis_merge

    assert hasattr(analysis_merge, 'normalize_a2_dialogue_response')
    _, uow, _ = stored_book
    cases = (
        ('‘Go now!’ he said loudly.', 'READ_AS_IS', BlockType.PARAGRAPH),
        ('‘Up now!’', 'GLOSSARY_ONLY', BlockType.PARAGRAPH),
        ('‘Yes.’', 'READ_AS_IS', BlockType.PARAGRAPH),
        ('‘Please come over here right now,’ she said.', 'READ_AS_IS', BlockType.PARAGRAPH),
        ('The old gardener walked slowly across the empty yard before noon.', 'GLOSSARY_ONLY', BlockType.PARAGRAPH),
        ('He demanded an answer if the old gardener walked slowly across the yard.', 'GLOSSARY_ONLY', BlockType.PARAGRAPH),
        ('It stopped.', 'READ_AS_IS', BlockType.PARAGRAPH),
        (_LONG_QUOTE, 'READ_AS_IS', BlockType.LIST_ITEM),
    )
    blocks = tuple(_block(index, text, type=block_type) for index, (text, _mode, block_type) in enumerate(cases))
    _store(uow, blocks)
    aliases = _aliases(len(blocks))
    original = _plan(zip(aliases, (case[1] for case in cases), strict=True))
    expected = {block.text: BlockTreatment(case[1]) for block, case in zip(blocks, cases, strict=True)}
    expected_a2 = {**expected, '‘Up now!’': BlockTreatment.READ_AS_IS}
    result = await scenario(uow, FakeLLMClient([
        narrative(aliases), pedagogical(summary=A2_SUMMARY, treatment_plan=original),
    ]), context=builder('a2'))(COMMAND)
    assert _modes(result.analysis, blocks) == expected_a2

    kept = await scenario(uow, FakeLLMClient([pedagogical(treatment_plan=original)]),
                          context=builder('b1'))(COMMAND)
    assert _modes(kept.analysis, blocks) == expected

    english_block = _block(0, _LONG_QUOTE)
    _store(uow, (english_block,))
    english = await scenario(uow, FakeLLMClient([narrative(), pedagogical(summary=A2_SUMMARY)]),
                             context=builder('a2', help=True))(COMMAND)
    assert english.analysis.treatment_plan.treatment_for(english_block.id) is BlockTreatment.READ_AS_IS


def test_a2_split_sentence_segments_share_the_promoted_mode():
    """One promoted piece of a split sentence lifts every piece of that sentence.

    A later sentence keeps the mode the model assigned. A lexical hint on the
    promoted tail or on another segment of a block that becomes TRANSLATE
    becomes an explanation. A quote split across two segments of one sentence is
    evaluated across the full sentence span. Assembly and validation must accept
    the plan.
    """
    from linguary.application.analysis_merge import (
        FragmentAnalysis,
        normalize_a2_dialogue_response,
        validate_content_plan,
    )
    from linguary.application.llm_dto import (
        ChapterAnalysisResponse,
        PedagogicalAnalysisResponse,
        QuotedContentPlanResponse,
        QuotedDifficultyResponse,
        QuotedSourceAnchorResponse,
        SegmentTreatmentResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    tail = 'He waited by the lane '
    quote = '‘Stay here if you can.’'
    other = ' ‘Yes.’'
    text = tail + quote + other
    quote_at = len(tail)
    other_at = quote_at + len(quote)
    assert text[quote_at:other_at] == quote
    assert 'lane' in tail and 'lane' not in quote and 'lane' not in other
    block = _block(0, text, segments=(
        BlockSegment(0, quote_at, 0),
        BlockSegment(quote_at, other_at, 0),
        BlockSegment(other_at, len(text), 1),
    ))
    split_open = '‘Stay here '
    split_close = 'if you can,’ she demanded.'
    split_tail = ' The cat slept.'
    split_text = split_open + split_close + split_tail
    first_cut = len(split_open)
    second_cut = first_cut + len(split_close)
    split_block = _block(1, split_text, segments=(
        BlockSegment(0, first_cut, 0),
        BlockSegment(first_cut, second_cut, 0),
        BlockSegment(second_cut, len(split_text), 1),
    ))
    point = (RequiredPoint('p1', 'Объяснить значение слова в этой реплике.'),)
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.GLOSSARY_ONLY, (
                SegmentTreatmentResponse(1, BlockTreatment.GLOSSARY_ONLY),
                SegmentTreatmentResponse(2, BlockTreatment.GLOSSARY_ONLY),
                SegmentTreatmentResponse(3, BlockTreatment.READ_AS_IS),
            )),
            TreatmentPlanItemResponse('b2', BlockTreatment.GLOSSARY_ONLY, (
                SegmentTreatmentResponse(1, BlockTreatment.READ_AS_IS),
                SegmentTreatmentResponse(2, BlockTreatment.READ_AS_IS),
                SegmentTreatmentResponse(3, BlockTreatment.GLOSSARY_ONLY),
            )),
        ),
        difficulties=(
            QuotedDifficultyResponse(
                'd-lane',
                (QuotedSourceAnchorResponse('b1', 'lane'),),
                'b1',
                'vocabulary',
                'useful',
                'lexical_hint',
                point,
            ),
            QuotedDifficultyResponse(
                'd-slept',
                (QuotedSourceAnchorResponse('b2', 'slept'),),
                'b2',
                'vocabulary',
                'useful',
                'lexical_hint',
                point,
            ),
        ),
    )
    aliases = {'b1': block.id, 'b2': split_block.id}
    normalized = normalize_a2_dialogue_response(
        payload, (block, split_block), aliases, reader_level='a2', english_help=False,
    )
    assert [segment.treatment for segment in normalized.treatment_plan[0].segments] == [
        BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE, BlockTreatment.READ_AS_IS,
    ]
    assert [segment.treatment for segment in normalized.treatment_plan[1].segments] == [
        BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY,
    ]
    assert [item.help_kind for item in normalized.difficulties] == ['lexical_hint']
    assert [item.id for item in normalized.difficulties] == ['d-slept']
    combined = ChapterAnalysisResponse(
        translation_instructions='Keep the voice.',
        chapter_summary='A speaker waits by the lane.',
        treatment_plan=normalized.treatment_plan,
        content_plan=QuotedContentPlanResponse(difficulties=normalized.difficulties),
    )
    texts = {block.id: block.text, split_block.id: split_block.text}
    visible = {'b1': block.text, 'b2': split_block.text}
    validated = validate_content_plan(
        combined, aliases, texts, visible_texts_by_alias=visible, blocks=(block, split_block),
    )
    assert validated is not None
    assert {item.anchors[0].quote: item.help_kind for item in validated.difficulties} == {
        'slept': 'lexical_hint',
    }
    fragment = FragmentAnalysis.of_response(
        combined,
        order=0,
        block_ids_by_alias=aliases,
        texts=texts,
        visible_texts_by_alias=visible,
        blocks=(block, split_block),
    )
    assert fragment.treatments[0].treatment is BlockTreatment.TRANSLATE
    assert fragment.treatments[0].segment_treatments == (
        BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE, BlockTreatment.READ_AS_IS,
    )
    assert fragment.treatments[1].treatment is BlockTreatment.TRANSLATE
    assert fragment.treatments[1].segment_treatments == (
        BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY,
    )


def test_a2_apostrophe_inside_single_quotes_is_not_the_closer():
    """An apostrophe inside, before, or after a word does not end ‘...’.

    ‘Don’t go if I call.’, ‘Get ’em if you can.’, and ‘Check the boys’ room if you can.’
    are translated. ‘I’m here.’ and ‘No,’ she said sharply. ‘Why?’ stay short exceptions.
    ‘Don’t touch the ledger.’ and ‘Check the boys’ ledger.’ keep ledger inside the reply.
    A vocabulary anchor in a short elementary remark stays glossary-only.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        PedagogicalAnalysisResponse, QuotedDifficultyResponse, QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    conditional = '‘Don’t go if I call.’'
    short = '‘I’m here.’'
    interior = '‘Don’t touch the ledger.’'
    remark = '‘Don’t,’ he said about the ledger.'
    elision = '‘Get ’em if you can.’'
    possessive = '‘Check the boys’ room if you can.’'
    possessive_interior = '‘Check the boys’ ledger.’'
    two_quotes = '‘No,’ she said sharply. ‘Why?’'
    typographic_remark = '‘No,’ he didn’t answer.'
    word_close_remark = '‘Boys’ if he didn’t say.'
    unclosed_many_apostrophes = '‘' + ' '.join(["don’t"] * 28)
    blocks = (
        _block(0, conditional),
        _block(1, short),
        _block(2, interior),
        _block(3, remark),
        _block(4, elision),
        _block(5, possessive),
        _block(6, possessive_interior),
        _block(7, two_quotes),
        _block(8, typographic_remark),
        _block(9, word_close_remark),
        _block(10, unclosed_many_apostrophes),
    )
    point = (RequiredPoint('p1', 'Объяснить значение слова в этой реплике.'),)

    def vocab(difficulty_id, alias, quote='ledger'):
        return QuotedDifficultyResponse(
            difficulty_id, (QuotedSourceAnchorResponse(alias, quote),), alias,
            'vocabulary', 'useful', 'lexical_hint', point,
        )

    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b2', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b3', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b4', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b5', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b6', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b7', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b8', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b9', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b10', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b11', BlockTreatment.READ_AS_IS),
        ),
        difficulties=(
            vocab('d-inside', 'b3'),
            vocab('d-remark', 'b4'),
            vocab('d-possessive-inside', 'b7'),
            vocab('d-typo-remark', 'b9', quote="didn't"),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.TRANSLATE,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.READ_AS_IS,
        # Linear-time FSM now recognizes unclosed multi-paragraph dialogue (28 words > A2 limit).
        BlockTreatment.TRANSLATE,
    ]
    assert [item.help_kind for item in normalized.difficulties] == [
        'lexical_hint',
        'lexical_hint',
        'lexical_hint',
        'lexical_hint',
    ]


def test_short_elementary_dialogue_with_adverb_difficulty_stays_or_demotes_to_glossary_only():
    """A remark adverb does not translate a short elementary A2 reply.

    ‘Shoo!’ said Mr Dursley loudly. and ‘No,’ she said sharply. ‘Why?’ stay
    GLOSSARY_ONLY when the only difficulty is that adverb. A model TRANSLATE on
    the same replies is demoted, and those vocabulary items become lexical hints.
    The same reply with no difficulty is demoted to READ_AS_IS.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        PedagogicalAnalysisResponse, QuotedDifficultyResponse, QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    shoo = '‘Shoo!’ said Mr Dursley loudly.'
    sharply = '‘No,’ she said sharply. ‘Why?’'
    bare = '‘Yes,’ he said.'
    blocks = (
        _block(0, shoo),
        _block(1, shoo),
        _block(2, sharply),
        _block(3, sharply),
        _block(4, bare),
    )
    point = (RequiredPoint('p1', 'Объяснить значение слова в этой реплике.'),)

    def vocab(difficulty_id, alias, quote, help_kind):
        return QuotedDifficultyResponse(
            difficulty_id, (QuotedSourceAnchorResponse(alias, quote),), alias,
            'vocabulary', 'useful', help_kind, point,
        )

    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b2', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b3', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b4', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b5', BlockTreatment.TRANSLATE),
        ),
        difficulties=(
            vocab('d-shoo-translate', 'b1', 'loudly', 'explanation'),
            vocab('d-shoo-glossary', 'b2', 'loudly', 'lexical_hint'),
            vocab('d-sharp-translate', 'b3', 'sharply', 'explanation'),
            vocab('d-sharp-glossary', 'b4', 'sharply', 'lexical_hint'),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.READ_AS_IS,
    ]
    assert [item.help_kind for item in normalized.difficulties] == [
        'lexical_hint',
        'lexical_hint',
        'lexical_hint',
        'lexical_hint',
    ]


def test_short_dialogue_with_non_elementary_speech_verb_still_promotes_to_translate():
    """Demanded, snapped, a question tag, and a reply over fifteen words are translated."""
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import PedagogicalAnalysisResponse, TreatmentPlanItemResponse

    demanded = '‘Are you up yet?’ she demanded.'
    snapped = '‘What did you say?’ his aunt snapped through the door.'
    tag = '‘No problems, were there?’'
    long_reply = '‘Please bring the small red wooden box from the front hall to the kitchen table,’ she said.'
    blocks = (
        _block(0, demanded),
        _block(1, snapped),
        _block(2, tag),
        _block(3, long_reply),
    )
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    payload = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(f'b{index}', BlockTreatment.READ_AS_IS)
            for index in range(1, 5)
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
    ]


def test_normalize_a2_dialogue_response_clears_before_you_read():
    """A2 without English help drops before_you_read when nothing cites it.

    PedagogicalAnalysisResponse and ChapterAnalysisResponse both lose the list
    when before_you_read_evidence is empty. Evidence keeps the list.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        BeforeYouReadEntryResponse, ChapterAnalysisResponse, HelpEvidenceResponse,
        PedagogicalAnalysisResponse, QuotedContentPlanResponse, TreatmentPlanItemResponse,
    )

    block = _block(0, 'It blinked.')
    aliases = {'b1': block.id}
    entry = BeforeYouReadEntryResponse('Holmes', 'Главный сыщик истории.')
    evidence = HelpEvidenceResponse(
        'd1', 'p1', 'before_you_read.explanation', 'b1', 0, entry.explanation,
    )
    pedagogical_cleared = normalize_a2_dialogue_response(
        PedagogicalAnalysisResponse(
            treatment_plan=(TreatmentPlanItemResponse('b1', BlockTreatment.READ_AS_IS),),
            before_you_read=(entry,),
        ),
        (block,), aliases, reader_level='a2', english_help=False,
    )
    assert pedagogical_cleared.before_you_read == ()

    pedagogical_kept = normalize_a2_dialogue_response(
        PedagogicalAnalysisResponse(
            treatment_plan=(TreatmentPlanItemResponse('b1', BlockTreatment.READ_AS_IS),),
            before_you_read=(entry,),
            before_you_read_evidence=(evidence,),
        ),
        (block,), aliases, reader_level='a2', english_help=False,
    )
    assert pedagogical_kept.before_you_read == (entry,)

    chapter_cleared = normalize_a2_dialogue_response(
        ChapterAnalysisResponse(
            translation_instructions='Keep the voice.',
            chapter_summary='A speaker waits.',
            treatment_plan=(TreatmentPlanItemResponse('b1', BlockTreatment.READ_AS_IS),),
            before_you_read=(entry,),
            content_plan=QuotedContentPlanResponse(),
        ),
        (block,), aliases, reader_level='a2', english_help=False,
    )
    assert chapter_cleared.before_you_read == ()

    chapter_kept = normalize_a2_dialogue_response(
        ChapterAnalysisResponse(
            translation_instructions='Keep the voice.',
            chapter_summary='A speaker waits.',
            treatment_plan=(TreatmentPlanItemResponse('b1', BlockTreatment.READ_AS_IS),),
            before_you_read=(entry,),
            content_plan=QuotedContentPlanResponse(before_you_read_evidence=(evidence,)),
        ),
        (block,), aliases, reader_level='a2', english_help=False,
    )
    assert chapter_kept.before_you_read == (entry,)


def test_cried_and_shouted_stay_glossary_only_like_other_basic_speech_verbs():
    """cried and shouted are basic: a light mode is not raised, and TRANSLATE drops.

    ‘Are you up yet?’ she demanded. still promotes. A reply longer than fifteen
    words still becomes TRANSLATE, and a model TRANSLATE on that reply stays.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        PedagogicalAnalysisResponse, QuotedDifficultyResponse, QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    cried_gl = '‘Stay alone,’ he cried.'
    shouted_gl = '‘Stay alone,’ he shouted.'
    cried = '‘Yes,’ he cried.'
    demanded = '‘Are you up yet?’ she demanded.'
    long_reply = '‘Please bring the small red wooden box from the front hall to the kitchen table,’ she said.'
    blocks = (
        _block(0, cried_gl),
        _block(1, shouted_gl),
        _block(2, cried),
        _block(3, cried),
        _block(4, demanded),
        _block(5, long_reply),
        _block(6, long_reply),
    )
    point = (RequiredPoint('p1', 'Объяснить значение слова в этой реплике.'),)
    difficulty = QuotedDifficultyResponse(
        'd-cried', (QuotedSourceAnchorResponse('b4', 'Yes'),), 'b4',
        'vocabulary', 'useful', 'explanation', point,
    )
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b2', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b3', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b4', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b5', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b6', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b7', BlockTreatment.TRANSLATE),
        ),
        difficulties=(difficulty,),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
    ]
    assert normalized.difficulties[0].help_kind == 'lexical_hint'


def test_segmented_elementary_translate_reply_demotes_with_its_segments():
    """Per-sentence TRANSLATE on a short elementary reply drops with the block."""
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        PedagogicalAnalysisResponse, QuotedDifficultyResponse, QuotedSourceAnchorResponse,
        SegmentTreatmentResponse, TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    text = '‘No,’ she said sharply. ‘Why?’'
    second = text.rindex('‘')
    block = _block(0, text, segments=(
        BlockSegment(0, second, 0),
        BlockSegment(second, len(text), 1),
    ))
    point = (RequiredPoint('p1', 'Объяснить значение слова в этой реплике.'),)
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE, (
                SegmentTreatmentResponse(1, BlockTreatment.TRANSLATE),
                SegmentTreatmentResponse(2, BlockTreatment.TRANSLATE),
            )),
        ),
        difficulties=(
            QuotedDifficultyResponse(
                'd-sharply', (QuotedSourceAnchorResponse('b1', 'sharply'),), 'b1',
                'vocabulary', 'useful', 'explanation', point,
            ),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, (block,), {'b1': block.id}, reader_level='a2', english_help=False,
    )
    item = normalized.treatment_plan[0]
    assert item.treatment is BlockTreatment.GLOSSARY_ONLY
    assert [segment.treatment for segment in item.segments] == [
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
    ]
    assert normalized.difficulties[0].help_kind == 'lexical_hint'


def test_secondary_anchor_on_demoted_reply_does_not_retarget_foreign_owner():
    """A vocabulary difficulty owned by a TRANSLATE block keeps `explanation`."""
    from linguary.application.analysis_merge import (
        normalize_a2_dialogue_response,
        validate_content_plan,
    )
    from linguary.application.llm_dto import (
        ChapterAnalysisResponse,
        QuotedContentPlanResponse,
        QuotedDifficultyResponse,
        QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    b1 = _block(0, 'He walked past the house, looking sharply at the cat on the wall.')
    b2 = _block(1, '‘No,’ she said sharply. ‘Why?’')
    point = (RequiredPoint('p1', 'Объяснить значение наречия sharply.'),)
    payload = ChapterAnalysisResponse(
        chapter_summary='Summary.',
        translation_instructions='Keep tone.',
        before_you_read=(),
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b2', BlockTreatment.TRANSLATE),
        ),
        content_plan=QuotedContentPlanResponse(
            version=3,
            profile='content-plan-v3',
            difficulties=(
                QuotedDifficultyResponse(
                    'd-sharply',
                    (
                        QuotedSourceAnchorResponse('b1', 'sharply'),
                        QuotedSourceAnchorResponse('b2', 'sharply'),
                    ),
                    'b1',
                    'vocabulary',
                    'useful',
                    'explanation',
                    point,
                ),
            ),
        ),
    )
    aliases = {'b1': b1.id, 'b2': b2.id}
    normalized = normalize_a2_dialogue_response(
        payload, (b1, b2), aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.TRANSLATE,
        BlockTreatment.READ_AS_IS,
    ]
    assert normalized.content_plan.difficulties[0].help_kind == 'explanation'
    plan = validate_content_plan(
        normalized,
        aliases,
        {b1.id: b1.text, b2.id: b2.text},
        visible_texts_by_alias={'b1': b1.text, 'b2': b2.text},
        blocks=(b1, b2),
    )
    assert plan is not None


def test_a2_chapter_title_heading_promotes_to_translate_and_drops_from_no_one_grammar_note():
    """A meaningful chapter title is translated and loses an unevidenced grammar note.

    — CHAPTER THREE — and a bare roman numeral stay READ_AS_IS. The Letters from
    No One becomes TRANSLATE. Grammar quote from no one is dropped only when
    nothing cites it. The same note with evidence, a vocabulary note, and the
    same title in a paragraph stay.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        HelpEvidenceResponse, PedagogicalAnalysisResponse, QuotedDifficultyResponse,
        QuotedSourceAnchorResponse, TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    numbered = '— CHAPTER THREE —'
    roman = 'II'
    title = 'The Letters from No One'
    blocks = (
        _block(0, numbered, type=BlockType.HEADING),
        _block(1, roman, type=BlockType.HEADING),
        _block(2, title, type=BlockType.HEADING),
        _block(3, title),
    )
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    point = (RequiredPoint('p1', 'Объяснить конструкцию в заголовке.'),)

    def grammar(difficulty_id, alias, quote='from no one'):
        return QuotedDifficultyResponse(
            difficulty_id, (QuotedSourceAnchorResponse(alias, quote),), alias,
            'grammar', 'useful', 'explanation', point,
        )

    payload = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(alias, BlockTreatment.READ_AS_IS) for alias in aliases
        ),
        difficulties=(
            grammar('d-from', 'b3'),
            grammar('d-from-evidenced', 'b3'),
            QuotedDifficultyResponse(
                'd-letters', (QuotedSourceAnchorResponse('b3', 'Letters'),), 'b3',
                'vocabulary', 'useful', 'lexical_hint', point,
            ),
            QuotedDifficultyResponse(
                'd-letters-expl', (QuotedSourceAnchorResponse('b3', 'The Letters'),), 'b3',
                'vocabulary', 'useful', 'explanation', point,
            ),
            grammar('d-paragraph', 'b4'),
        ),
        before_you_read_evidence=(
            HelpEvidenceResponse(
                'd-from-evidenced', 'p1', 'before_you_read.explanation', 'b3', 0,
                'Предлог from в заголовке.',
            ),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.TRANSLATE,
        BlockTreatment.READ_AS_IS,
    ]
    assert {item.id: item.help_kind for item in normalized.difficulties} == {
        'd-from-evidenced': 'explanation',
        'd-letters-expl': 'explanation',
        'd-paragraph': 'explanation',
    }

    untouched = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='b1', english_help=False,
    )
    assert [item.treatment for item in untouched.treatment_plan] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
    ]
    assert [item.id for item in untouched.difficulties] == [
        'd-from', 'd-from-evidenced', 'd-letters', 'd-letters-expl', 'd-paragraph',
    ]


def test_a2_short_lines_with_winked_groaned_chuckled_or_fancy_seeing_you_do_not_stay_read_as_is():
    """Short READ_AS_IS lines with the listed B1+ words or phrases leave that mode.

    No vocabulary difficulty means TRANSLATE. A vocabulary difficulty means
    GLOSSARY_ONLY and lexical_hint. Elementary replies, a line over ten words,
    and a line that is already GLOSSARY_ONLY stay as they are.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        PedagogicalAnalysisResponse, QuotedDifficultyResponse, QuotedSourceAnchorResponse,
        SegmentTreatmentResponse, TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    translate_lines = (
        'It winked.',
        'Harry groaned.',
        'Uncle Vernon chuckled.',
        '‘Fancy seeing you here, Professor McGonagall.’',
        '‘Thirty-nine, sweetums,’ said Aunt Petunia.',
        'How very wrong he was.',
        'He peered.',
        'They sniggered.',
        'She moaned.',
        '‘I suppose so.’',
    )
    stay_lines = (
        '‘Up! Get up! Now!’',
        '‘A what?’',
        '‘Nearly,’ said Harry.',
        '‘Shoo!’ said Mr Dursley loudly.',
        '‘No,’ she said sharply. ‘Why?’',
        'It blinked.',
        'Fancy that.',
        'How are you?',
        'I suppose he left.',
        'It winked at the boy who stood alone by the door.',
    )
    glossary_line = 'It winked.'
    already_glossary = 'He peered.'
    winked = 'It winked.'
    cut = len('It ')
    blocks = tuple(_block(index, text) for index, text in enumerate(translate_lines))
    glossary_block = _block(len(blocks), glossary_line)
    stay_blocks = tuple(
        _block(len(blocks) + 1 + index, text) for index, text in enumerate(stay_lines)
    )
    kept_glossary = _block(len(blocks) + 1 + len(stay_blocks), already_glossary)
    split = _block(
        len(blocks) + 2 + len(stay_blocks), winked, segments=(
            BlockSegment(0, cut, 0),
            BlockSegment(cut, len(winked), 0),
        ),
    )
    ordered = (*blocks, glossary_block, *stay_blocks, kept_glossary, split)
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(ordered)}
    glossary_alias = f'b{len(blocks) + 1}'
    split_alias = f'b{len(ordered)}'
    point = (RequiredPoint('p1', 'Объяснить значение слова в этой реплике.'),)
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            *(
                TreatmentPlanItemResponse(f'b{index + 1}', BlockTreatment.READ_AS_IS)
                for index in range(len(ordered) - 2)
            ),
            TreatmentPlanItemResponse(f'b{len(ordered) - 1}', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse(split_alias, BlockTreatment.READ_AS_IS, (
                SegmentTreatmentResponse(1, BlockTreatment.READ_AS_IS),
                SegmentTreatmentResponse(2, BlockTreatment.READ_AS_IS),
            )),
        ),
        difficulties=(
            QuotedDifficultyResponse(
                'd-winked', (QuotedSourceAnchorResponse(glossary_alias, 'winked'),),
                glossary_alias, 'vocabulary', 'useful', 'explanation', point,
            ),
            QuotedDifficultyResponse(
                'd-fancy', (QuotedSourceAnchorResponse('b4', 'Fancy seeing you here'),),
                'b4', 'idiom', 'useful', 'lexical_hint', point,
            ),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, ordered, aliases, reader_level='a2', english_help=False,
    )
    expected = [
        BlockTreatment.GLOSSARY_ONLY,   # It winked.
        BlockTreatment.GLOSSARY_ONLY,   # Harry groaned.
        BlockTreatment.GLOSSARY_ONLY,   # Uncle Vernon chuckled.
        BlockTreatment.TRANSLATE,       # Fancy seeing you...
        BlockTreatment.TRANSLATE,       # sweetums
        BlockTreatment.TRANSLATE,       # How very wrong he was.
        BlockTreatment.GLOSSARY_ONLY,   # He peered.
        BlockTreatment.GLOSSARY_ONLY,   # They sniggered.
        BlockTreatment.GLOSSARY_ONLY,   # She moaned.
        BlockTreatment.TRANSLATE,       # I suppose so.
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.READ_AS_IS,      # 'Up! Get up! Now!'
        BlockTreatment.READ_AS_IS,      # 'A what?'
        BlockTreatment.READ_AS_IS,      # 'Nearly,' said Harry.
        BlockTreatment.READ_AS_IS,      # 'Shoo!' said Mr Dursley loudly.
        BlockTreatment.READ_AS_IS,      # 'No,' she said sharply. 'Why?'
        BlockTreatment.GLOSSARY_ONLY,   # It blinked. (non-core A2)
        BlockTreatment.READ_AS_IS,      # Fancy that.
        BlockTreatment.READ_AS_IS,      # How are you?
        BlockTreatment.GLOSSARY_ONLY,   # I suppose he left. (non-core A2)
        BlockTreatment.GLOSSARY_ONLY,   # It winked at the boy... (non-core A2)
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
    ]
    assert [item.treatment for item in normalized.treatment_plan] == expected
    assert [segment.treatment for segment in normalized.treatment_plan[-1].segments] == [
        BlockTreatment.GLOSSARY_ONLY, BlockTreatment.GLOSSARY_ONLY,
    ]
    assert normalized.difficulties[0].help_kind == 'lexical_hint'
    assert normalized.difficulties[1].help_kind == 'explanation'


def test_a2_translate_block_drops_trivial_sounding_relieved_grammar_difficulty():
    """A block that ends as TRANSLATE loses unevidenced grammar quote sounding relieved.

    Evidence keeps the note. A block that stays READ_AS_IS keeps it. Another
    grammar quote on a translated block stays. The same drop applies when the
    difficulty is stored on a chapter content plan.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        ChapterAnalysisResponse, HelpEvidenceResponse, PedagogicalAnalysisResponse,
        QuotedContentPlanResponse, QuotedDifficultyResponse, QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    short = '‘Hagrid,’ said Dumbledore, sounding relieved.'
    promoted = (
        '‘Hagrid,’ said Dumbledore, sounding relieved. '
        '‘At last. And where on earth did you get that flying motorbike?’'
    )
    wrong = 'How very wrong he was, sounding relieved.'
    blocks = (
        _block(0, short),
        _block(1, short),
        _block(2, short),
        _block(3, promoted),
        _block(4, wrong),
    )
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    point = (RequiredPoint('p1', 'Объяснить конструкцию в этой реплике.'),)

    def grammar(difficulty_id, alias, quote):
        return QuotedDifficultyResponse(
            difficulty_id, (QuotedSourceAnchorResponse(alias, quote),), alias,
            'grammar', 'useful', 'explanation', point,
        )

    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b2', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b3', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b4', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b5', BlockTreatment.READ_AS_IS),
        ),
        difficulties=(
            grammar('d-relieved', 'b1', 'sounding relieved'),
            grammar('d-relieved-evidenced', 'b2', 'sounding relieved'),
            grammar('d-said', 'b2', 'said'),
            grammar('d-stay', 'b3', 'sounding relieved'),
            grammar('d-promoted', 'b4', 'sounding relieved'),
            grammar('d-wrong', 'b5', 'sounding relieved'),
        ),
        before_you_read_evidence=(
            HelpEvidenceResponse(
                'd-relieved-evidenced', 'p1', 'before_you_read.explanation', 'b2', 0,
                'Говорящий успокаивается.',
            ),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
        known_names=('Hagrid', 'Dumbledore'),
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
    ]
    assert {item.id: item.anchors[0].quote for item in normalized.difficulties} == {
        'd-relieved-evidenced': 'sounding relieved',
        'd-said': 'said',
        'd-stay': 'sounding relieved',
    }

    chapter_block = _block(0, short)
    relieved = grammar('d-relieved', 'b1', 'sounding relieved')
    chapter = normalize_a2_dialogue_response(
        ChapterAnalysisResponse(
            translation_instructions='Keep the voice.',
            chapter_summary='Dumbledore speaks.',
            treatment_plan=(TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE),),
            content_plan=QuotedContentPlanResponse(difficulties=(relieved,)),
        ),
        (chapter_block,), {'b1': chapter_block.id}, reader_level='a2', english_help=False,
    )
    assert chapter.treatment_plan[0].treatment is BlockTreatment.TRANSLATE
    assert chapter.content_plan.difficulties == ()


def test_a2_short_replies_with_cannon_budge_lump_or_eagerly_keep_translate():
    """B1+ words and non-basic remark adverbs keep a short reply in TRANSLATE.

    ‘Where’s the cannon?’ he said stupidly., ‘Budge up, yeh great lump,’ said
    the stranger., and ‘Kept what from me?’ said Harry eagerly. are not demoted.
    Up, A what, Nearly, Shoo, and No/Why are not promoted. A model TRANSLATE on
    Nearly, Shoo, or No/Why still drops to READ_AS_IS. B1 leaves those lines alone.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import PedagogicalAnalysisResponse, TreatmentPlanItemResponse

    translate_lines = (
        '‘Where’s the cannon?’ he said stupidly.',
        '‘Budge up, yeh great lump,’ said the stranger.',
        '‘Kept what from me?’ said Harry eagerly.',
        '‘Kept what from me?’ said Harry.',
        '‘Yes,’ he said stupidly.',
        '‘Yes,’ he said eagerly.',
        '‘Yes,’ he said gingerly.',
        '‘Yes,’ he said furiously.',
        '‘Yes,’ he said nervously.',
        '‘Yes,’ he said casually.',
        '‘Yes,’ he said sternly.',
        '‘Yes,’ he said firmly.',
        '‘Yes,’ he said anxiously.',
        '‘Yes,’ he said bitterly.',
        '‘Yes,’ he said wearily.',
        '‘Yes,’ he said sleepily.',
        '‘Yes,’ he said coldly.',
        '‘Cannon,’ he said.',
        '‘Budge,’ he said.',
        '‘Lump,’ he said.',
        '‘Shack,’ he said.',
        '‘Shivered,’ he said.',
        '‘Yeh,’ he said.',
        '‘Yer,’ he said.',
        '‘Ter,’ he said.',
        '‘Summat,’ he said.',
        '‘Fer,’ he said.',
        '‘Meself,’ he said.',
        '‘Mighta,’ he said.',
        '‘Dunno,’ he said.',
        '‘Shan’t,’ he said.',
        '‘Blimey,’ he said.',
        '‘Codswallop,’ he said.',
    )
    stay_read_as_is = (
        '‘Up! Get up! Now!’',
        '‘A what?’',
        '‘Nearly,’ said Harry.',
        '‘Shoo!’ said Mr Dursley loudly.',
        '‘No,’ she said sharply. ‘Why?’',
    )
    demote_to_read_as_is = (
        '‘Nearly,’ said Harry.',
        '‘Shoo!’ said Mr Dursley loudly.',
        '‘No,’ she said sharply. ‘Why?’',
    )
    lines = translate_lines + stay_read_as_is + demote_to_read_as_is
    blocks = tuple(_block(index, text) for index, text in enumerate(lines))
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    translate_until = len(translate_lines)
    stay_until = translate_until + len(stay_read_as_is)
    payload = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(
                f'b{index + 1}',
                BlockTreatment.READ_AS_IS if translate_until <= index < stay_until else BlockTreatment.TRANSLATE,
            )
            for index in range(len(blocks))
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == (
        [BlockTreatment.TRANSLATE] * translate_until
        + [BlockTreatment.READ_AS_IS] * len(stay_read_as_is)
        + [BlockTreatment.READ_AS_IS] * len(demote_to_read_as_is)
    )

    untouched = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='b1', english_help=False,
    )
    assert [item.treatment for item in untouched.treatment_plan] == [
        item.treatment for item in payload.treatment_plan
    ]


def test_a2_numbered_chapter_heading_forced_to_read_as_is():
    """A numbered heading the model marked TRANSLATE is forced to READ_AS_IS.

    — CHAPTER THREE — and a bare roman numeral lose an unevidenced grammar note.
    Evidence keeps its note. A meaningful title is still translated. The same
    title in a paragraph is left alone. B1 does not rewrite the plan.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        HelpEvidenceResponse, PedagogicalAnalysisResponse, QuotedDifficultyResponse,
        QuotedSourceAnchorResponse, TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    numbered = '— CHAPTER THREE —'
    roman = 'IV'
    title = 'The Letters from No One'
    blocks = (
        _block(0, numbered, type=BlockType.HEADING),
        _block(1, roman, type=BlockType.HEADING),
        _block(2, title, type=BlockType.HEADING),
        _block(3, title),
    )
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    point = (RequiredPoint('p1', 'Объяснить номер главы.'),)

    def grammar(difficulty_id, alias, quote):
        return QuotedDifficultyResponse(
            difficulty_id, (QuotedSourceAnchorResponse(alias, quote),), alias,
            'grammar', 'useful', 'explanation', point,
        )

    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b2', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b3', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b4', BlockTreatment.READ_AS_IS),
        ),
        difficulties=(
            grammar('d-numbered', 'b1', 'THREE'),
            grammar('d-numbered-evidenced', 'b1', 'CHAPTER'),
            grammar('d-roman', 'b2', 'IV'),
        ),
        before_you_read_evidence=(
            HelpEvidenceResponse(
                'd-numbered-evidenced', 'p1', 'before_you_read.explanation', 'b1', 0,
                'Номер главы уже объяснён.',
            ),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.TRANSLATE,
        BlockTreatment.READ_AS_IS,
    ]
    assert [item.id for item in normalized.difficulties] == ['d-numbered-evidenced']

    untouched = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='b1', english_help=False,
    )
    assert [item.treatment for item in untouched.treatment_plan] == [
        item.treatment for item in payload.treatment_plan
    ]
    assert [item.id for item in untouched.difficulties] == [
        'd-numbered', 'd-numbered-evidenced', 'd-roman',
    ]

    from linguary.application.analysis_merge import (
        combine_staged_analysis_responses,
        validate_content_plan,
    )
    from linguary.application.llm_dto import NarrativeAnalysisResponse

    vocab_on_heading = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.GLOSSARY_ONLY),
        ),
        difficulties=(
            QuotedDifficultyResponse(
                'd-ch-vocab',
                (QuotedSourceAnchorResponse('b1', 'CHAPTER'),),
                'b1',
                'vocabulary',
                'useful',
                'lexical_hint',
                point,
            ),
        ),
    )
    heading_blocks = (blocks[0],)
    heading_aliases = {'b1': blocks[0].id}
    normalized_vocab = normalize_a2_dialogue_response(
        vocab_on_heading, heading_blocks, heading_aliases, reader_level='a2', english_help=False,
    )
    assert normalized_vocab.treatment_plan[0].treatment is BlockTreatment.READ_AS_IS
    assert normalized_vocab.difficulties == ()
    assert validate_content_plan(
        combine_staged_analysis_responses(
            NarrativeAnalysisResponse('Keep the voice.', 'Chapter heading.'),
            normalized_vocab,
        ),
        heading_aliases,
        {blocks[0].id: blocks[0].text},
        visible_texts_by_alias={'b1': blocks[0].text},
        blocks=heading_blocks,
    ) is not None


def test_a2_translate_blocks_drop_trivial_ch5_grammar_and_vocabulary_notes_and_prune_forward_speech_style_spoiler():
    """TRANSLATE drops unevidenced Ch5 grammar and vocabulary notes on the closed list.

    could tell stays, including when the same note also anchors cupboard.
    Evidence and a READ_AS_IS block keep the note. A lexical
    hint is not an explanation. speech_style loses a later-block quote of any
    length, including "mighta sat" and «mighta», and dialect lemmas that first
    appear later, and keeps at least one point.
    """
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        HelpEvidenceResponse, PedagogicalAnalysisResponse, QuotedDifficultyResponse,
        QuotedSourceAnchorResponse, TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    blocks = (
        _block(0, 'The hut stood by the sea.'),
        _block(1, '‘Budge up, yeh great lump, and sit down here,’ said the stranger to the boy.'),
        _block(2, '‘I mighta sat on it,’ he said. Got summat fer meself las\' night.'),
        _block(3, 'Harry kept his eyes shut tight in the cupboard under the stairs.'),
        _block(4, 'The small cupboard was dark.'),
        _block(5, 'He waited quietly in the dark room until the grey morning light finally appeared.'),
    )
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    point = (RequiredPoint('p1', 'Объяснить конструкцию в этом блоке.'),)

    def note(difficulty_id, alias, quote, kind, help_kind='explanation'):
        return QuotedDifficultyResponse(
            difficulty_id, (QuotedSourceAnchorResponse(alias, quote),), alias,
            kind, 'useful', help_kind, point,
        )

    def speech(difficulty_id, points):
        return QuotedDifficultyResponse(
            difficulty_id, (QuotedSourceAnchorResponse('b2', 'yeh'),), 'b2',
            'speech_style', 'useful', 'explanation', points,
        )

    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b2', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b3', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b4', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b5', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b6', BlockTreatment.TRANSLATE),
        ),
        difficulties=(
            note('d-cupboard', 'b4', 'cupboard', 'vocabulary'),
            note('d-in-cupboard', 'b4', 'in my cupboard', 'grammar'),
            note('d-eyes', 'b4', 'kept his eyes shut tight', 'grammar'),
            note('d-giant', 'b4', 'a giant called Hagrid', 'vocabulary'),
            note('d-called', 'b4', 'called Hagrid', 'grammar'),
            note('d-school', 'b4', 'was going to a school', 'vocabulary'),
            note('d-wizards', 'b4', 'I was going to a school for wizards', 'grammar'),
            note('d-open', 'b4', 'when I open my eyes', 'grammar'),
            note('d-could', 'b4', 'could tell', 'vocabulary'),
            note('d-could-grammar', 'b4', 'could tell', 'grammar'),
            QuotedDifficultyResponse(
                'd-mixed',
                (
                    QuotedSourceAnchorResponse('b4', 'could tell'),
                    QuotedSourceAnchorResponse('b4', 'cupboard'),
                ),
                'b4', 'vocabulary', 'useful', 'explanation', point,
            ),
            note('d-lexical', 'b4', 'cupboard', 'vocabulary', 'lexical_hint'),
            note('d-read', 'b5', 'in my cupboard', 'grammar'),
            note('d-evidenced', 'b6', 'cupboard', 'vocabulary'),
            speech('d-style', (
                RequiredPoint('p-yeh', 'В этой реплике yeh значит you.'),
                RequiredPoint('p-quoted-you', 'В этой реплике «yeh» значит «you».'),
                RequiredPoint('p-quote', 'Позже он скажет "I mighta sat on it" про торт.'),
                RequiredPoint('p-two-words', 'Короткая цитата "mighta sat" из будущего блока.'),
                RequiredPoint('p-one-word', 'Одно слово «mighta» из будущего блока.'),
                RequiredPoint('p-guillemet', 'Он говорит «I mighta sat on it» про торт.'),
                RequiredPoint(
                    'p-lemmas',
                    "summat = something, fer = for, las' = last, meself = myself",
                ),
                RequiredPoint(
                    'p-curly-lemmas',
                    'summat = something, fer = for, las’ = last, meself = myself',
                ),
                RequiredPoint('p-yeh-lemma', 'yeh = you'),
                RequiredPoint('p-mixed', 'yeh = you, summat = something'),
                RequiredPoint('p-codswallop', 'codswallop = nonsense'),
                RequiredPoint('p-current-quote', 'Реплика "yeh great lump" звучит грубо.'),
                RequiredPoint('p-unknown-quote', 'Цитата "flying motorbike cake" нигде не стоит.'),
            )),
            speech('d-style-min', (
                RequiredPoint('p-only-quote', 'Спойлер "I mighta sat on it" про торт.'),
                RequiredPoint('p-only-lemma', 'summat = something, fer = for'),
            )),
            speech('d-style-one', (
                RequiredPoint('p-single', 'Единственный спойлер "I mighta sat on it".'),
            )),
        ),
        before_you_read_evidence=(
            HelpEvidenceResponse(
                'd-evidenced', 'p1', 'before_you_read.explanation', 'b6', 0,
                'Шкаф уже объяснён.',
            ),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.TRANSLATE,
    ]
    kept = {item.id: item for item in normalized.difficulties}
    model_kept = {k for k in kept if not k.startswith('auto-vocab-')}
    assert model_kept == {
        'd-could',
        'd-could-grammar',
        'd-mixed',
        'd-lexical',
        'd-read',
        'd-evidenced',
        'd-style',
        'd-style-min',
        'd-style-one',
    }
    assert 'auto-vocab-b1-1' in kept and kept['auto-vocab-b1-1'].help_kind == 'lexical_hint'
    assert [point.id for point in kept['d-style'].required_points] == [
        'p-yeh',
        'p-quoted-you',
        'p-yeh-lemma',
        'p-mixed',
        'p-codswallop',
        'p-current-quote',
        'p-unknown-quote',
    ]
    assert [point.id for point in kept['d-style-min'].required_points] == ['p-only-quote']
    assert [point.id for point in kept['d-style-one'].required_points] == ['p-single']
    assert kept['d-lexical'].help_kind == 'lexical_hint'


def test_combine_staged_analysis_marks_speaker_explicit_when_remark_names_character():
    """‘Why?’ said Harry. turns an inferred speaker into explicit.

    Harry and Harry Potter both match that remark. Mr. Dursley and Mrs. Weasley
    match it too: the title period is not the end of the remark. A name before
    Dr. in the opening remark matches as well. The same name only inside the
    quote, a remark that names nobody, and Harry on a later line stay inferred.
    Without blocks the fact is unchanged. content_plan_from_response applies
    the same rule from the block text.
    """
    from linguary.application.analysis_merge import (
        combine_staged_analysis_responses,
        content_plan_from_response,
    )
    from linguary.application.llm_dto import (
        ChapterAnalysisResponse, NarrativeAnalysisResponse, PedagogicalAnalysisResponse,
        QuotedContentPlanResponse, QuotedContextFactResponse, QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )

    harry = _block(0, '‘Why?’ said Harry.')
    named = _block(1, 'Harry said, ‘Why?’')
    potter = _block(2, '‘Why?’ said Harry.')
    stranger = _block(3, '‘Why?’ said the stranger.')
    inside = _block(4, '‘Harry?’ she said.')
    later = _block(5, '‘No,’ she said sharply. ‘Why?’ said Harry.')
    dursley = _block(6, '‘Why?’ said Mr. Dursley.')
    weasley = _block(7, '‘Why?’ said Mrs. Weasley.')
    titled = _block(8, 'Harry saw Dr. and said, ‘Why?’')
    addressee = _block(9, '‘Look at that,’ she said to Mr. Dursley.')
    dodged = _block(10, '‘Get out!’ Harry dodged past Uncle Vernon.')
    backed = _block(11, '‘Leave me alone.’ Harry backed away.')
    blocks = (
        harry, named, potter, stranger, inside, later,
        dursley, weasley, titled, addressee, dodged, backed,
    )

    def speaker(block, fact_id, value, quote, *, kind='speaker', certainty='inferred'):
        anchor = QuotedSourceAnchorResponse(block.id, quote)
        return QuotedContextFactResponse(fact_id, kind, (anchor,), anchor, value, certainty)

    facts = (
        speaker(harry, 'f-harry', 'Harry', 'Why?'),
        speaker(named, 'f-named', 'Harry', 'Why?'),
        speaker(potter, 'f-potter', 'Harry Potter', 'Why?'),
        speaker(dursley, 'f-dursley', 'Mr. Dursley', 'Why?'),
        speaker(weasley, 'f-weasley', 'Mrs. Weasley', 'Why?'),
        speaker(titled, 'f-titled', 'Harry', 'Why?'),
        speaker(stranger, 'f-stranger', 'Harry', 'Why?'),
        speaker(inside, 'f-inside', 'Harry', 'Harry?'),
        speaker(later, 'f-later', 'Harry', 'Why?'),
        speaker(addressee, 'f-addressee', 'Mrs. Dursley', 'Look at that,'),
        speaker(dodged, 'f-dodged', 'Uncle Vernon', 'Get out!'),
        speaker(backed, 'f-backed', 'Harry', 'Leave me alone.'),
        speaker(harry, 'f-gender', 'male', 'said', kind='gender'),
        speaker(harry, 'f-explicit', 'Harry', 'Why?', certainty='explicit'),
    )
    narrative = NarrativeAnalysisResponse(
        'Keep the voice.', 'Harry asks why.', context_facts=facts,
    )
    pedagogical = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(block.id, BlockTreatment.READ_AS_IS) for block in blocks
        ),
    )
    combined = combine_staged_analysis_responses(
        narrative, pedagogical, resolved_blocks=blocks,
    )
    assert [(fact.id, fact.certainty) for fact in combined.content_plan.context_facts] == [
        ('f-harry', 'explicit'),
        ('f-named', 'explicit'),
        ('f-potter', 'explicit'),
        ('f-dursley', 'explicit'),
        ('f-weasley', 'explicit'),
        ('f-titled', 'explicit'),
        ('f-stranger', 'inferred'),
        ('f-inside', 'inferred'),
        ('f-later', 'inferred'),
        ('f-addressee', 'inferred'),
        ('f-dodged', 'inferred'),
        ('f-backed', 'inferred'),
        ('f-gender', 'inferred'),
        ('f-explicit', 'explicit'),
    ]
    unchanged = combine_staged_analysis_responses(narrative, pedagogical)
    assert [fact.certainty for fact in unchanged.content_plan.context_facts] == [
        'inferred', 'inferred', 'inferred', 'inferred', 'inferred', 'inferred',
        'inferred', 'inferred', 'inferred', 'inferred', 'inferred', 'inferred',
        'inferred', 'explicit',
    ]

    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}

    def quoted_speaker(alias, fact_id, value, quote, *, kind='speaker', certainty='inferred'):
        anchor = QuotedSourceAnchorResponse(alias, quote)
        return QuotedContextFactResponse(fact_id, kind, (anchor,), anchor, value, certainty)

    plan = content_plan_from_response(
        ChapterAnalysisResponse(
            translation_instructions='Keep the voice.',
            chapter_summary='Harry asks why.',
            treatment_plan=tuple(
                TreatmentPlanItemResponse(alias, BlockTreatment.READ_AS_IS) for alias in aliases
            ),
            content_plan=QuotedContentPlanResponse(context_facts=(
                quoted_speaker('b1', 'f-harry', 'Harry', 'Why?'),
                quoted_speaker('b2', 'f-named', 'Harry', 'Why?'),
                quoted_speaker('b3', 'f-potter', 'Harry Potter', 'Why?'),
                quoted_speaker('b7', 'f-dursley', 'Mr. Dursley', 'Why?'),
                quoted_speaker('b8', 'f-weasley', 'Mrs. Weasley', 'Why?'),
                quoted_speaker('b9', 'f-titled', 'Harry', 'Why?'),
                quoted_speaker('b4', 'f-stranger', 'Harry', 'Why?'),
                quoted_speaker('b5', 'f-inside', 'Harry', 'Harry?'),
                quoted_speaker('b6', 'f-later', 'Harry', 'Why?'),
                quoted_speaker('b1', 'f-gender', 'male', 'said', kind='gender'),
            )),
        ),
        aliases,
        {block.id: block.text for block in blocks},
        visible_texts_by_alias={alias: block.text for alias, block in zip(aliases, blocks, strict=True)},
        blocks=blocks,
    )
    assert plan is not None
    grouped = {}
    for fact in plan.context_facts:
        grouped.setdefault(fact.subject_anchor.block_id, set()).add(
            (fact.kind, fact.value, fact.certainty),
        )
    assert grouped == {
        harry.id: {('speaker', 'Harry', 'explicit'), ('gender', 'male', 'inferred')},
        named.id: {('speaker', 'Harry', 'explicit')},
        potter.id: {('speaker', 'Harry Potter', 'explicit')},
        dursley.id: {('speaker', 'Mr. Dursley', 'explicit')},
        weasley.id: {('speaker', 'Mrs. Weasley', 'explicit')},
        titled.id: {('speaker', 'Harry', 'explicit')},
        stranger.id: {('speaker', 'Harry', 'inferred')},
        inside.id: {('speaker', 'Harry', 'inferred')},
        later.id: {('speaker', 'Harry', 'inferred')},
    }


def test_pruned_speech_point_drops_its_evidence_and_the_plan_still_builds():
    """A forward speech point cited by BYR evidence is removed with that evidence.

    The difficulty stays. Evidence for the kept point stays. A pedagogical
    payload and a chapter content plan both still build a content plan.
    """
    from linguary.application.analysis_merge import (
        combine_staged_analysis_responses,
        normalize_a2_dialogue_response,
        validate_content_plan,
    )
    from linguary.application.llm_dto import (
        BeforeYouReadEntryResponse, ChapterAnalysisResponse, HelpEvidenceResponse,
        NarrativeAnalysisResponse, PedagogicalAnalysisResponse, QuotedContentPlanResponse,
        QuotedDifficultyResponse, QuotedSourceAnchorResponse, TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    blocks = (
        _block(0, '‘Budge up, yeh great lump,’ said the stranger.'),
        _block(1, '‘I mighta sat on it,’ he said.'),
    )
    aliases = {f'b{index + 1}': block.id for index, block in enumerate(blocks)}
    speech = QuotedDifficultyResponse(
        'd-style', (QuotedSourceAnchorResponse('b1', 'yeh'),), 'b1',
        'speech_style', 'useful', 'explanation', (
            RequiredPoint('p-kept', 'В этой реплике yeh значит you.'),
            RequiredPoint('p-spoiler', 'Позже он скажет "I mighta sat on it".'),
        ),
    )
    explanation = 'Диалект этой реплики уже объяснён.'
    entry = BeforeYouReadEntryResponse('yeh', explanation)
    evidence = (
        HelpEvidenceResponse(
            'd-style', 'p-kept', 'before_you_read.explanation', 'b1', 0, explanation,
        ),
        HelpEvidenceResponse(
            'd-style', 'p-spoiler', 'before_you_read.explanation', 'b1', 0, explanation,
        ),
    )
    treatment = (
        TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE),
        TreatmentPlanItemResponse('b2', BlockTreatment.TRANSLATE),
    )

    def assert_plan(payload):
        plan = validate_content_plan(
            payload,
            aliases,
            {block.id: block.text for block in blocks},
            visible_texts_by_alias={
                alias: block.text for alias, block in zip(aliases, blocks, strict=True)
            },
            blocks=blocks,
        )
        assert plan is not None
        assert [point.id for point in plan.difficulties[0].required_points] == ['p-kept']
        assert [item.point_id for item in plan.before_you_read_evidence] == ['p-kept']

    normalized = normalize_a2_dialogue_response(
        PedagogicalAnalysisResponse(
            treatment_plan=treatment,
            before_you_read=(entry,),
            difficulties=(speech,),
            before_you_read_evidence=evidence,
        ),
        blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [point.id for point in normalized.difficulties[0].required_points] == ['p-kept']
    assert [item.point_id for item in normalized.before_you_read_evidence] == ['p-kept']
    assert_plan(combine_staged_analysis_responses(
        NarrativeAnalysisResponse('Keep the voice.', 'A stranger speaks.'),
        normalized,
    ))

    chapter = normalize_a2_dialogue_response(
        ChapterAnalysisResponse(
            translation_instructions='Keep the voice.',
            chapter_summary='A stranger speaks.',
            treatment_plan=treatment,
            before_you_read=(entry,),
            content_plan=QuotedContentPlanResponse(
                difficulties=(speech,),
                before_you_read_evidence=evidence,
            ),
        ),
        blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [point.id for point in chapter.content_plan.difficulties[0].required_points] == ['p-kept']
    assert [item.point_id for item in chapter.content_plan.before_you_read_evidence] == ['p-kept']
    assert_plan(chapter)


def test_a2_thresholds_allow_15_word_dialogue_and_45_word_simple_narrative_in_glossary_only():
    """A2 thresholds allow up to 15-word dialogue, single covered non-basic reporting verb,
    and up to 45-word / 4-sentence / <=3-difficulty narrative in GLOSSARY_ONLY."""
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        PedagogicalAnalysisResponse,
        QuotedDifficultyResponse,
        QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    # 15 words total, no dialect/idioms/subordinators/tags -> stays GLOSSARY_ONLY
    dialogue_15 = '‘Please put the small green saucer on the table near the kitchen window,’ she said.'
    # 16 words total -> promotes to TRANSLATE
    dialogue_16 = '‘Please put the small green cup on the round table near the kitchen window,’ she said.'
    # 12 words with dialect -> promotes to TRANSLATE
    dialogue_dialect = '‘Yer can bring the old brown bag to the door,’ said Hagrid.'
    # Single non-basic reporting verb in GLOSSARY_ONLY with difficulty covering it -> stays GLOSSARY_ONLY
    single_nonbasic_covered = '‘Come in,’ she demanded.'
    # Same line in READ_AS_IS -> promotes to TRANSLATE
    single_nonbasic_read = '‘Come in,’ she demanded.'
    # Two non-basic reporting words in GLOSSARY_ONLY -> promotes to TRANSLATE
    two_nonbasic = '‘Stop,’ she snapped furiously.'

    # 45-word simple narrative, 4 sentences, 3 difficulties -> stays GLOSSARY_ONLY
    narrative_45_sentences = (
        'Harry walked down the quiet street in the morning sun. ',
        'He carried a heavy brown bag in his left hand. ',
        'A small grey cat sat near the wooden garden gate and watched him pass by. ',
        'Everything looked calm and bright before the red bus arrived.',
    )
    narrative_45_text = ''.join(narrative_45_sentences)
    from linguary.application.explained_expressions import expression_words
    assert len(expression_words(dialogue_15)) == 15
    assert len(expression_words(dialogue_16)) == 16
    assert len(expression_words(narrative_45_text)) == 45
    offsets = []
    pos = 0
    for idx, sent in enumerate(narrative_45_sentences):
        offsets.append(BlockSegment(pos, pos + len(sent), idx))
        pos += len(sent)

    # 46-word simple narrative -> promotes to TRANSLATE
    narrative_46_text = narrative_45_text + ' Today.'
    # 5-sentence narrative (short words) -> promotes to TRANSLATE
    five_sents = ('One dog ran. ', 'Two cats sat. ', 'Three birds flew. ', 'Four fish swam. ', 'Five frogs jumped.')
    five_sents_text = ''.join(five_sents)
    five_spans = []
    pos = 0
    for idx, sent in enumerate(five_sents):
        five_spans.append(BlockSegment(pos, pos + len(sent), idx))
        pos += len(sent)

    # Short narrative with 4 difficulties (>3) -> promotes to TRANSLATE
    narrative_4_diffs = 'The tall stranger stood beside the narrow wooden door near the cold iron gate.'
    # Short narrative with 3 difficulties (<=3) -> stays GLOSSARY_ONLY
    narrative_3_diffs = 'The tall stranger stood beside the narrow wooden door near the cold iron gate.'

    blocks = (
        _block(0, dialogue_15),
        _block(1, dialogue_16),
        _block(2, dialogue_dialect),
        _block(3, single_nonbasic_covered),
        _block(4, single_nonbasic_read),
        _block(5, two_nonbasic),
        _block(6, narrative_45_text, segments=tuple(offsets)),
        _block(7, narrative_46_text),
        _block(8, five_sents_text, segments=tuple(five_spans)),
        _block(9, narrative_4_diffs),
        _block(10, narrative_3_diffs),
    )
    aliases = {f'b{i + 1}': b.id for i, b in enumerate(blocks)}
    point = (RequiredPoint('p1', 'Объяснить значение слова в контексте.'),)

    def vocab(diff_id, alias, quote):
        return QuotedDifficultyResponse(
            diff_id, (QuotedSourceAnchorResponse(alias, quote),), alias,
            'vocabulary', 'useful', 'lexical_hint', point,
        )

    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b2', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b3', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b4', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b5', BlockTreatment.READ_AS_IS),
            TreatmentPlanItemResponse('b6', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b7', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b8', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b9', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b10', BlockTreatment.GLOSSARY_ONLY),
            TreatmentPlanItemResponse('b11', BlockTreatment.GLOSSARY_ONLY),
        ),
        difficulties=(
            vocab('d-demanded', 'b4', 'demanded'),
            vocab('d-snapped', 'b6', 'snapped'),
            vocab('d-n45-1', 'b7', 'quiet'),
            vocab('d-n45-2', 'b7', 'heavy'),
            vocab('d-n45-3', 'b7', 'wooden'),
            vocab('d-4d-1', 'b10', 'stranger'),
            vocab('d-4d-2', 'b10', 'narrow'),
            vocab('d-4d-3', 'b10', 'wooden'),
            vocab('d-4d-4', 'b10', 'iron'),
            vocab('d-3d-1', 'b11', 'stranger'),
            vocab('d-3d-2', 'b11', 'narrow'),
            vocab('d-3d-3', 'b11', 'wooden'),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.GLOSSARY_ONLY,  # b1: 15 words
        BlockTreatment.TRANSLATE,      # b2: 16 words
        BlockTreatment.TRANSLATE,      # b3: 12 words + dialect
        BlockTreatment.GLOSSARY_ONLY,  # b4: single covered non-basic reporting verb
        BlockTreatment.TRANSLATE,      # b5: READ_AS_IS + non-basic reporting verb
        BlockTreatment.TRANSLATE,      # b6: two non-basic reporting words
        BlockTreatment.GLOSSARY_ONLY,  # b7: 45 words, 4 sentences, 3 difficulties
        BlockTreatment.TRANSLATE,      # b8: 46 words
        BlockTreatment.TRANSLATE,      # b9: 5 sentences
        BlockTreatment.TRANSLATE,      # b10: 4 difficulties (> 3)
        BlockTreatment.GLOSSARY_ONLY,  # b11: 3 difficulties (<= 3)
    ]


def test_a2_demotes_elementary_non_dialogue_item_like_1_telescope():
    """Short elementary non-dialogue and list-item blocks without quotes demote from TRANSLATE."""
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        PedagogicalAnalysisResponse,
        QuotedDifficultyResponse,
        QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    blocks = (
        _block(0, '1 telescope', type=BlockType.LIST_ITEM),
        _block(1, '1 telescope', type=BlockType.LIST_ITEM),
        _block(2, '1 telescope', type=BlockType.PARAGRAPH),
        _block(3, 'Hagrid was watching him sadly.'),
        _block(4, 'Hagrid was watching him sadly.'),
        _block(5, 'Hagrid was watching him sadly.'),
        _block(6, 'He left because it rained.'),
        _block(7, 'Harry shivered.'),
        _block(8, 'The old brown owl flew across the dark cold garden toward the house.'),
    )
    aliases = {f'b{i + 1}': b.id for i, b in enumerate(blocks)}
    point = (RequiredPoint('p1', 'Объяснить слово в блоке.'),)
    payload = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(f'b{i + 1}', BlockTreatment.TRANSLATE)
            for i in range(len(blocks))
        ),
        difficulties=(
            QuotedDifficultyResponse(
                'd-tele', (QuotedSourceAnchorResponse('b2', 'telescope'),), 'b2',
                'vocabulary', 'useful', 'explanation', point,
            ),
            QuotedDifficultyResponse(
                'd-sadly', (QuotedSourceAnchorResponse('b5', 'sadly'),), 'b5',
                'vocabulary', 'useful', 'explanation', point,
            ),
            QuotedDifficultyResponse(
                'd-gram', (QuotedSourceAnchorResponse('b6', 'was watching'),), 'b6',
                'grammar', 'useful', 'explanation', point,
            ),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
        known_names=('Hagrid', 'Harry'),
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.READ_AS_IS,     # b1: list item without difficulties
        BlockTreatment.GLOSSARY_ONLY,  # b2: list item with vocabulary difficulty
        BlockTreatment.READ_AS_IS,     # b3: paragraph "1 telescope"
        BlockTreatment.READ_AS_IS,     # b4: "Hagrid was watching him sadly."
        BlockTreatment.GLOSSARY_ONLY,  # b5: same with vocabulary difficulty
        BlockTreatment.TRANSLATE,      # b6: grammar difficulty keeps TRANSLATE
        BlockTreatment.TRANSLATE,      # b7: subordinator "because" keeps TRANSLATE
        BlockTreatment.TRANSLATE,      # b8: B1 word "shivered" keeps TRANSLATE
        BlockTreatment.TRANSLATE,      # b9: > 8 words keeps TRANSLATE
    ]
    help_by_id = {d.id: d.help_kind for d in normalized.difficulties}
    assert help_by_id == {'d-tele': 'lexical_hint', 'd-sadly': 'lexical_hint', 'd-gram': 'explanation'}


def test_a2_trivial_anchors_keep_turn_back_dreadlocks_and_have_got_to():
    """New trivial A2 anchors are dropped on TRANSLATE, non-trivial ones are kept,
    and single reporting verbs from _SHORT_B1_WORDS stay/move to GLOSSARY_ONLY."""
    from linguary.application.analysis_merge import normalize_a2_dialogue_response
    from linguary.application.llm_dto import (
        PedagogicalAnalysisResponse,
        QuotedDifficultyResponse,
        QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    long_block = _block(
        0,
        "Where's Mr H. Potter? You've got to stand up in Brazil, not to turn back with dreadlocks.",
    )
    verb_blocks = (
        _block(1, 'It winked.'),
        _block(2, 'Uncle Vernon chuckled.'),
        _block(3, 'Harry groaned.'),
        _block(4, 'He peered.'),
        _block(5, 'They sniggered.'),
        _block(6, 'She moaned.'),
        _block(7, 'It was a cannon.'),
    )
    blocks = (long_block, *verb_blocks)
    aliases = {f'b{i + 1}': b.id for i, b in enumerate(blocks)}
    point = (RequiredPoint('p1', 'Объяснить выражение в контексте.'),)

    def note(diff_id, quote, kind='vocabulary'):
        return QuotedDifficultyResponse(
            diff_id, (QuotedSourceAnchorResponse('b1', quote),), 'b1',
            kind, 'useful', 'explanation', point,
        )

    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE),
            *(TreatmentPlanItemResponse(f'b{i}', BlockTreatment.READ_AS_IS) for i in range(2, 9)),
        ),
        difficulties=(
            note('d-wheres', "Where's", 'grammar'),
            note('d-wheres-curly', 'Where’s', 'grammar'),
            note('d-stand-up', 'stand up', 'vocabulary'),
            note('d-brazil', 'Brazil', 'vocabulary'),
            note('d-mr-potter', 'Mr H. Potter', 'vocabulary'),
            note('d-mr-dot-potter', 'Mr. H. Potter', 'vocabulary'),
            note('d-turn-back', 'to turn back', 'vocabulary'),
            note('d-dreadlocks', 'dreadlocks', 'vocabulary'),
            note('d-got-to', "you've got to", 'grammar'),
            note('d-have-got-to', 'have got to', 'grammar'),
        ),
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False, known_names=('Harry',),
    )
    model_ids = {d.id for d in normalized.difficulties if not d.id.startswith('auto-vocab-')}
    auto_ids = {d.id for d in normalized.difficulties if d.id.startswith('auto-vocab-')}
    assert model_ids == {
        'd-turn-back',
        'd-dreadlocks',
        'd-got-to',
        'd-have-got-to',
    }
    assert auto_ids == {f'auto-vocab-b{i}-1' for i in range(2, 8)}
    assert all(
        d.kind == 'vocabulary' and d.help_kind == 'lexical_hint'
        for d in normalized.difficulties
        if d.id in auto_ids
    )
    assert [item.treatment for item in normalized.treatment_plan[1:]] == [
        BlockTreatment.GLOSSARY_ONLY,  # winked
        BlockTreatment.GLOSSARY_ONLY,  # chuckled
        BlockTreatment.GLOSSARY_ONLY,  # groaned
        BlockTreatment.GLOSSARY_ONLY,  # peered
        BlockTreatment.GLOSSARY_ONLY,  # sniggered
        BlockTreatment.GLOSSARY_ONLY,  # moaned
        BlockTreatment.TRANSLATE,      # cannon (not a reporting verb)
    ]


def test_forward_reference_pruning_applies_to_all_a2_difficulty_kinds():
    """In A2 normalization (not shared content_plan_from_response), all difficulty kinds
    prune anchors after owner_block_id and drop required_points with multi-word later quotes,
    always preserving at least one required_point."""
    from linguary.application.analysis_merge import (
        content_plan_from_response,
        normalize_a2_dialogue_response,
    )
    from linguary.application.llm_dto import (
        ChapterAnalysisResponse,
        PedagogicalAnalysisResponse,
        QuotedContentPlanResponse,
        QuotedDifficultyResponse,
        QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain.content_plan import RequiredPoint

    blocks = (
        _block(0, 'Harry saw an old wooden door in the dark hall.'),
        _block(1, 'He opened the heavy brass lock with a rusty key and walked inside.'),
        _block(2, 'A bright silver dragon flew across the stone bridge above the quiet lake.'),
    )
    aliases = {'b1': blocks[0].id, 'b2': blocks[1].id, 'b3': blocks[2].id}
    diffs = (
        QuotedDifficultyResponse(
            'd-grammar',
            (
                QuotedSourceAnchorResponse('b1', 'old wooden'),
                QuotedSourceAnchorResponse('b2', 'heavy brass'),
                QuotedSourceAnchorResponse('b3', 'silver dragon'),
            ),
            'b2',
            'grammar',
            'useful',
            'explanation',
            (
                RequiredPoint('p-cur', 'В этом блоке "heavy brass" описывает замок.'),
                RequiredPoint('p-one-word', 'Позже встречается слово "dragon" из другого блока.'),
                RequiredPoint('p-later', 'Впереди появится фраза "bright silver dragon" над озером.'),
            ),
        ),
        QuotedDifficultyResponse(
            'd-vocab-min',
            (
                QuotedSourceAnchorResponse('b2', 'rusty key'),
                QuotedSourceAnchorResponse('b3', 'stone bridge'),
            ),
            'b2',
            'vocabulary',
            'useful',
            'explanation',
            (
                RequiredPoint('p-only-later-1', 'Дальше встретится «stone bridge» в сцене у воды.'),
                RequiredPoint('p-only-later-2', 'Также там есть "quiet lake" в конце главы.'),
            ),
        ),
        QuotedDifficultyResponse(
            'd-idiom',
            (
                QuotedSourceAnchorResponse('b2', 'walked inside'),
                QuotedSourceAnchorResponse('b3', 'flew across'),
            ),
            'b2',
            'idiom',
            'useful',
            'explanation',
            (
                RequiredPoint('p-keep', 'Выражение "walked inside" означает вошёл внутрь.'),
                RequiredPoint('p-drop', 'Позже герой увидит «flew across the stone» сверху.'),
            ),
        ),
    )
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(
            TreatmentPlanItemResponse('b1', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b2', BlockTreatment.TRANSLATE),
            TreatmentPlanItemResponse('b3', BlockTreatment.TRANSLATE),
        ),
        difficulties=diffs,
    )
    normalized = normalize_a2_dialogue_response(
        payload, blocks, aliases, reader_level='a2', english_help=False,
    )
    by_id = {d.id: d for d in normalized.difficulties}
    # Earlier (b1) and owner (b2) anchors kept; later (b3) pruned
    assert [(a.block_id, a.quote) for a in by_id['d-grammar'].anchors] == [
        ('b1', 'old wooden'),
        ('b2', 'heavy brass'),
    ]
    assert [p.id for p in by_id['d-grammar'].required_points] == ['p-cur', 'p-one-word']
    # Always keeps at least 1 required_point
    assert [(a.block_id, a.quote) for a in by_id['d-vocab-min'].anchors] == [('b2', 'rusty key')]
    assert [p.id for p in by_id['d-vocab-min'].required_points] == ['p-only-later-1']
    # Idiom also pruned
    assert [(a.block_id, a.quote) for a in by_id['d-idiom'].anchors] == [('b2', 'walked inside')]
    assert [p.id for p in by_id['d-idiom'].required_points] == ['p-keep']

    # Shared content_plan_from_response MUST NOT prune forward anchors or points
    chapter = ChapterAnalysisResponse(
        translation_instructions='Keep tone.',
        chapter_summary='Summary.',
        treatment_plan=payload.treatment_plan,
        content_plan=QuotedContentPlanResponse(difficulties=diffs),
    )
    plan = content_plan_from_response(
        chapter,
        aliases,
        {b.id: b.text for b in blocks},
        visible_texts_by_alias={alias: blocks[i].text for i, alias in enumerate(aliases)},
        blocks=blocks,
    )
    assert plan is not None
    grammar_plan = next(d for d in plan.difficulties if d.kind == 'grammar')
    assert len(grammar_plan.anchors) == 3
    assert {p.id for p in grammar_plan.required_points} == {'p-cur', 'p-one-word', 'p-later'}


def test_pronoun_speaker_remark_explicit_only_when_all_scene_genders_known():
    """Pronoun speaker remarks (he/she said) become explicit ONLY when gender is known
    for ALL scene participants (from mandatory_facts, candidate.note, ContextFact(gender),
    or titles) AND strictly ONE participant matches the pronoun."""
    from linguary.application.analysis_merge import content_plan_from_response
    from linguary.application.llm_dto import (
        ChapterAnalysisResponse,
        GlossaryCandidateResponse,
        QuotedContentPlanResponse,
        QuotedContextFactResponse,
        QuotedSceneResponse,
        QuotedSourceAnchorResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.domain import ConceptType

    blocks = (
        # Scene 1: Harry (mandatory_facts: male) + Aunt Petunia (title: female)
        _block(0, '‘Yes,’ he said.'),
        _block(1, '‘No,’ she whispered.'),
        # Scene 2: Hagrid (candidate.note: мужской род) + Professor McGonagall (ContextFact gender: female)
        _block(2, '‘Good evening,’ she said. Professor McGonagall waited.'),
        _block(3, '‘Evenin’,’ he murmured.'),
        # Scene 3: Harry (male) + Uncle Vernon (male) + Aunt Petunia (female) -> 2 males, 1 female
        _block(4, '‘Wait,’ he said.'),
        _block(5, '‘Stop,’ she said.'),
        # Scene 4: Harry (male) + Aunt Petunia (female) + Mystery Stranger (unknown) -> stays inferred!
        _block(6, '‘Hello,’ he said.'),
        _block(7, '‘Quiet,’ she said.'),
        # Scene 5: Mr. Dursley (title) + Mrs. Dursley (title), addressee in remark
        _block(8, '‘Look at that,’ she said to Mr. Dursley.'),
    )
    aliases = {f'b{i + 1}': b.id for i, b in enumerate(blocks)}

    def spk(alias, fact_id, value, quote):
        anchor = QuotedSourceAnchorResponse(alias, quote)
        return QuotedContextFactResponse(fact_id, 'speaker', (anchor,), anchor, value, 'inferred')

    mc_anchor = QuotedSourceAnchorResponse('b3', 'Professor McGonagall')
    payload = ChapterAnalysisResponse(
        translation_instructions='Keep tone.',
        chapter_summary='Dialogue scenes.',
        glossary_candidates=(
            GlossaryCandidateResponse(
                source_text='Hagrid',
                type=ConceptType.PERSON,
                suggested_translation='Хагрид',
                confidence=0.95,
                model_flagged_review=False,
                note='мужской род',
            ),
        ),
        treatment_plan=tuple(
            TreatmentPlanItemResponse(f'b{i + 1}', BlockTreatment.READ_AS_IS)
            for i in range(len(blocks))
        ),
        content_plan=QuotedContentPlanResponse(
            scenes=(
                QuotedSceneResponse('b1', 'b2', 'Scene 1', 'Kitchen', ('Harry', 'Aunt Petunia')),
                QuotedSceneResponse('b3', 'b4', 'Scene 2', 'Street', ('Hagrid', 'Professor McGonagall')),
                QuotedSceneResponse('b5', 'b6', 'Scene 3', 'Hall', ('Harry', 'Uncle Vernon', 'Aunt Petunia')),
                QuotedSceneResponse('b7', 'b8', 'Scene 4', 'Door', ('Harry', 'Aunt Petunia', 'Mystery Stranger')),
                QuotedSceneResponse('b9', 'b9', 'Scene 5', 'Drive', ('Mr. Dursley', 'Mrs. Dursley')),
            ),
            context_facts=(
                spk('b1', 'f-s1-he', 'Harry', 'Yes,'),
                spk('b2', 'f-s1-she', 'Aunt Petunia', 'No,'),
                spk('b3', 'f-s2-she', 'Professor McGonagall', 'Good evening,'),
                spk('b4', 'f-s2-he', 'Hagrid', 'Evenin’,'),
                # Placed AFTER speaker facts to verify order-independence
                QuotedContextFactResponse(
                    'f-mcgonagall-gender', 'gender',
                    (mc_anchor,),
                    mc_anchor,
                    'female', 'explicit',
                ),
                spk('b5', 'f-s3-he', 'Harry', 'Wait,'),
                spk('b6', 'f-s3-she', 'Aunt Petunia', 'Stop,'),
                spk('b7', 'f-s4-he', 'Harry', 'Hello,'),
                spk('b8', 'f-s4-she', 'Aunt Petunia', 'Quiet,'),
                spk('b9', 'f-s5-she', 'Mrs. Dursley', 'Look at that,'),
            ),
        ),
    )

    plan = content_plan_from_response(
        payload,
        aliases,
        {b.id: b.text for b in blocks},
        visible_texts_by_alias={f'b{i + 1}': b.text for i, b in enumerate(blocks)},
        blocks=blocks,
        mandatory_facts={'Harry Potter': {'gender': 'male'}},
    )
    assert plan is not None
    certainty_by_block = {
        f.subject_anchor.block_id: f.certainty
        for f in plan.context_facts
        if f.kind == 'speaker'
    }
    assert certainty_by_block == {
        blocks[0].id: 'explicit',  # Scene 1: he -> Harry (all known, 1 male)
        blocks[1].id: 'explicit',  # Scene 1: she -> Aunt Petunia (all known, 1 female)
        blocks[2].id: 'explicit',  # Scene 2: she -> Professor McGonagall (candidate.note + ContextFact)
        blocks[3].id: 'explicit',  # Scene 2: he -> Hagrid
        blocks[4].id: 'inferred',  # Scene 3: he -> ambiguous (Harry + Uncle Vernon)
        blocks[5].id: 'explicit',  # Scene 3: she -> Aunt Petunia (all known, 1 female)
        blocks[6].id: 'inferred',  # Scene 4: Mystery Stranger gender unknown -> inferred
        blocks[7].id: 'inferred',  # Scene 4: Mystery Stranger gender unknown -> inferred
        blocks[8].id: 'explicit',  # Scene 5: Mr. + Mrs. Dursley from titles -> explicit
    }

    # Without mandatory_facts (default), Harry's gender is unknown so Scene 1 stays inferred,
    # while Scene 2 (candidate.note + ContextFact) and Scene 5 (titles) still become explicit.
    plan_default = content_plan_from_response(
        payload,
        aliases,
        {b.id: b.text for b in blocks},
        visible_texts_by_alias={f'b{i + 1}': b.text for i, b in enumerate(blocks)},
        blocks=blocks,
    )
    assert plan_default is not None
    default_certainty = {
        f.subject_anchor.block_id: f.certainty
        for f in plan_default.context_facts
        if f.kind == 'speaker'
    }
    assert default_certainty[blocks[0].id] == 'inferred'
    assert default_certainty[blocks[1].id] == 'inferred'
    assert default_certainty[blocks[2].id] == 'explicit'
    assert default_certainty[blocks[3].id] == 'explicit'
    assert default_certainty[blocks[8].id] == 'explicit'

    # Also verify combine_staged_analysis_responses with resolved_scenes, resolved_blocks, mandatory_facts
    from linguary.application.analysis_merge import combine_staged_analysis_responses
    from linguary.application.llm_dto import NarrativeAnalysisResponse, PedagogicalAnalysisResponse

    b0, b1 = blocks[0], blocks[1]
    a0 = QuotedSourceAnchorResponse(b0.id, 'Yes,')
    a1 = QuotedSourceAnchorResponse(b1.id, 'No,')
    combined = combine_staged_analysis_responses(
        NarrativeAnalysisResponse(
            'Keep tone.',
            'Scene 1.',
            context_facts=(
                QuotedContextFactResponse('f0', 'speaker', (a0,), a0, 'Harry', 'inferred'),
                QuotedContextFactResponse('f1', 'speaker', (a1,), a1, 'Aunt Petunia', 'inferred'),
            ),
        ),
        PedagogicalAnalysisResponse(
            treatment_plan=(
                TreatmentPlanItemResponse(b0.id, BlockTreatment.READ_AS_IS),
                TreatmentPlanItemResponse(b1.id, BlockTreatment.READ_AS_IS),
            ),
        ),
        resolved_scenes=(plan.scenes[0],),
        resolved_blocks=(b0, b1),
        mandatory_facts={'Harry Potter': {'gender': 'male'}},
    )
    assert [(f.id, f.certainty) for f in combined.content_plan.context_facts] == [
        ('f0', 'explicit'),
        ('f1', 'explicit'),
    ]

    # Finding 1 regression: explicit gendered title ("Mrs. Dursley") must never be overridden
    # by surname subset matching against untitled full name ("Vernon Dursley" -> male).
    from linguary.application.analysis_merge import _same_speaker_name

    assert not _same_speaker_name('Vernon Dursley', 'Mrs. Dursley')
    assert not _same_speaker_name('Mrs. Dursley', 'Vernon Dursley')

    reg_blocks = (
        _block(0, '‘Stop,’ she said.'),
        _block(1, '‘No,’ he said.'),
        _block(2, '‘Really?’ she asked.'),
        # Finding 3 regression: subordinate-clause pronoun/verb must NOT trigger promotion
        _block(3, '‘Hello,’ said the stranger as she went inside.'),
        _block(4, '‘Yes,’ said Harry as she smiled.'),
    )
    reg_aliases = {f'b{i + 1}': b.id for i, b in enumerate(reg_blocks)}
    reg_payload = ChapterAnalysisResponse(
        translation_instructions='Keep tone.',
        chapter_summary='Dursleys and subordinate clauses.',
        treatment_plan=tuple(
            TreatmentPlanItemResponse(f'b{i + 1}', BlockTreatment.READ_AS_IS)
            for i in range(len(reg_blocks))
        ),
        content_plan=QuotedContentPlanResponse(
            scenes=(
                QuotedSceneResponse('b1', 'b2', 'Vernon & Mrs. Dursley', 'Hall', ('Vernon Dursley', 'Mrs. Dursley')),
                QuotedSceneResponse('b3', 'b3', 'Two women', 'Kitchen', ('Aunt Petunia', 'Mrs. Dursley')),
                QuotedSceneResponse('b4', 'b5', 'Subordinate clauses', 'Door', ('Harry', 'Mrs. Dursley')),
            ),
            context_facts=(
                spk('b1', 'f-mrs', 'Mrs. Dursley', 'Stop,'),
                spk('b2', 'f-vernon', 'Vernon Dursley', 'No,'),
                spk('b3', 'f-two-women', 'Mrs. Dursley', 'Really?'),
                spk('b4', 'f-sub-went', 'Mrs. Dursley', 'Hello,'),
                spk('b5', 'f-sub-smiled', 'Mrs. Dursley', 'Yes,'),
            ),
        ),
    )
    reg_plan = content_plan_from_response(
        reg_payload,
        reg_aliases,
        {b.id: b.text for b in reg_blocks},
        visible_texts_by_alias={f'b{i + 1}': b.text for i, b in enumerate(reg_blocks)},
        blocks=reg_blocks,
        mandatory_facts={
            'Vernon Dursley': {'gender': 'male'},
            'Harry': {'gender': 'male'},
        },
    )
    assert reg_plan is not None
    reg_certainty = {
        f.subject_anchor.block_id: f.certainty
        for f in reg_plan.context_facts
        if f.kind == 'speaker'
    }
    assert reg_certainty == {
        reg_blocks[0].id: 'explicit',  # Vernon (male) + Mrs. Dursley (female from title, NOT male!)
        reg_blocks[1].id: 'explicit',  # he -> Vernon Dursley (strictly 1 male)
        reg_blocks[2].id: 'inferred',  # Aunt Petunia (female) + Mrs. Dursley (female) -> 2 females!
        reg_blocks[3].id: 'inferred',  # "said the stranger as she went inside" -> subordinate clause!
        reg_blocks[4].id: 'inferred',  # "said Harry as she smiled" -> subordinate clause!
    }

    # Finding 2 regression: validate_narrative_response must promote unambiguous pronoun remarks
    # using payload.scenes, payload.glossary_candidates, and mandatory_facts.
    from linguary.application.analysis_merge import validate_narrative_response

    nar_blocks = (
        _block(0, '‘Yes,’ he said.'),
        _block(1, '‘No,’ she whispered.'),
        _block(2, '‘Wait,’ he murmured.'),
    )
    nar_aliases = {'b1': nar_blocks[0].id, 'b2': nar_blocks[1].id, 'b3': nar_blocks[2].id}
    nar_payload = NarrativeAnalysisResponse(
        translation_instructions='Keep tone.',
        chapter_summary='Kitchen talk.',
        glossary_candidates=(
            GlossaryCandidateResponse(
                source_text='Hagrid',
                type=ConceptType.PERSON,
                suggested_translation='Хагрид',
                confidence=0.95,
                model_flagged_review=False,
                note='мужской род',
            ),
        ),
        scenes=(
            QuotedSceneResponse('b1', 'b2', 'Kitchen', 'Kitchen', ('Hagrid', 'Aunt Petunia')),
            QuotedSceneResponse('b3', 'b3', 'Hall', 'Hall', ('Harry', 'Aunt Petunia')),
        ),
        context_facts=(
            spk('b1', 'f-nar-he', 'Hagrid', 'Yes,'),
            spk('b2', 'f-nar-she', 'Aunt Petunia', 'No,'),
            spk('b3', 'f-nar-harry', 'Harry', 'Wait,'),
        ),
    )
    _nar_scenes, nar_facts = validate_narrative_response(
        nar_payload,
        nar_aliases,
        {b.id: b.text for b in nar_blocks},
        {'b1': nar_blocks[0].text, 'b2': nar_blocks[1].text, 'b3': nar_blocks[2].text},
        ordered_block_ids=tuple(b.id for b in nar_blocks),
        mandatory_facts={'Harry': {'gender': 'male'}},
        blocks=nar_blocks,
    )
    assert {f.subject_anchor.block_id: f.certainty for f in nar_facts} == {
        nar_blocks[0].id: 'explicit',
        nar_blocks[1].id: 'explicit',
        nar_blocks[2].id: 'explicit',
    }


async def test_staged_a2_fragmented_chapter_keeps_full_summary_when_last_fragment_is_short(stored_book):
    _, uow, _ = stored_book
    _store(uow, (
        _block(0, 'Nick wakes up in Everlost.'),
        _block(1, 'Allie meets Lief in the forest.'),
        _block(2, 'They walk toward the Twin Towers where Mary lives.'),
    ))

    def nar_reply(summary, scene_summary, participants):
        return FakeReply.of_payload(dict(
            translation_instructions='Сохранять естественный тон.',
            chapter_summary=summary,
            glossary_candidates=[],
            context_facts=[],
            scenes=[dict(
                start_block_id='b1', end_block_id='b1', summary=scene_summary,
                location='Forest', participants=participants,
                visual_facts=[], visual_assumptions=[],
            )],
        ))

    full_a2 = (
        'Nick and Allie woke up in Everlost, met Lief in the forest, '
        'and walked to the Twin Towers where Mary lived.'
    )
    short_frag2 = 'They met Lief in the forest.'
    short_frag3 = 'Mary lived in the Twin Towers.'

    client = FakeLLMClient([
        nar_reply('Nick wakes up in Everlost.', 'Ник просыпается в Эверлосте.', ['Nick']),
        nar_reply('Nick and Allie meet Lief in the forest.', 'Элли встречает Лифа в лесу.', ['Allie', 'Lief']),
        nar_reply(
            'Nick and Allie wake up in Everlost, meet Lief in the forest, '
            'and walk toward the Twin Towers where Mary lives.',
            'Герои идут к башням-близнецам, где живёт Мэри.',
            ['Nick', 'Allie'],
        ),
        pedagogical(('b1',), summary=full_a2),
        pedagogical(('b1',), summary=short_frag2),
        pedagogical(('b1',), summary=short_frag3),
    ])
    result = await scenario(uow, client, context=builder('a2'), max_fragment_blocks=1)(COMMAND)

    ped_requests = [r for r in client.requests if r.stage == PEDAGOGICAL]
    assert len(ped_requests) == 3
    assert f'Пересказ: {full_a2}' in ped_requests[2].input_text
    assert short_frag2 not in ped_requests[2].input_text
    assert result.analysis.chapter_summary == full_a2

    with uow.transaction() as tx:
        saved_ped = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.PEDAGOGICAL)
    assert saved_ped is not None
    assert saved_ped.payload['response']['reader_chapter_summary'] == full_a2

    cached = await scenario(uow, FakeLLMClient(), context=builder('a2'), max_fragment_blocks=1)(COMMAND)
    assert cached.attempts == 0
    assert cached.analysis.chapter_summary == full_a2


@pytest.mark.parametrize('sep_type,sep_status', [
    (BlockType.OTHER, SupportStatus.PRESERVE_OPAQUE),
    (BlockType.PAGE_BREAK, SupportStatus.SUPPORTED),
    (BlockType.IMAGE, SupportStatus.SUPPORTED),
])
async def test_staged_narrative_merge_passes_section_separators(stored_book, sep_type, sep_status):
    _, uow, _ = stored_book
    b1 = make_analysis_block(section_id='section-1', order=0, text='Holmes and Watson entered Baker Street.')
    sep = make_analysis_block(
        section_id='section-1',
        order=1,
        text='***' if sep_type is BlockType.OTHER else '',
        type=sep_type,
        support_status=sep_status,
    )
    b2 = make_analysis_block(section_id='section-1', order=2, text='Watson waited inside.')
    _store(uow, (b1, sep, b2))

    def frag_narrative(*, continues=False):
        return FakeReply.of_payload(dict(
            translation_instructions='Сохранять голос автора.',
            chapter_summary='Holmes meets Watson.',
            glossary_candidates=[],
            context_facts=[],
            scenes=[dict(
                start_block_id='b1',
                end_block_id='b1',
                summary='Сцена на Бейкер-стрит.',
                location='Baker Street',
                participants=['Holmes', 'Watson'],
                visual_facts=[],
                visual_assumptions=[],
                continues_previous_scene=continues,
            )],
        ))

    client = FakeLLMClient([
        frag_narrative(continues=False),
        frag_narrative(continues=True),
        pedagogical(('b1',)),
        pedagogical(('b1',)),
    ])
    result = await scenario(uow, client, max_fragment_blocks=1)(COMMAND)
    assert [(s.start_block_id, s.end_block_id) for s in result.analysis.scenes] == [
        (b1.id, b1.id),
        (b2.id, b2.id),
    ]


async def test_staged_narrative_retry_translates_all_error_blocks_to_aliases_without_translation_template(
    stored_book, monkeypatch,
):
    from linguary.application.use_cases.analyze_chapter import _worded_for_the_model
    from linguary.domain import ConceptType, TermConcept, TermStatus, TermVariant
    from linguary.domain.llm_log import Violation

    _, uow, _ = stored_book
    section = _store(uow, (
        _block(0, 'Holmes arrived early.'),
        _block(1, 'He wore a red coat.'),
        _block(2, 'Watson opened the door.'),
        _block(3, 'Lestrade checked the hall.'),
        _block(4, 'Hudson brought warm tea.'),
        _block(5, 'Moriarty watched outside.'),
    ))
    blocks = section.ordered_blocks
    with uow.transaction() as tx:
        tx.glossary.save(TermConcept(
            'approved-hudson', BOOK_ID, ConceptType.PERSON, 'Hudson', TermStatus.APPROVED,
            note='женский род',
            variants=(TermVariant('approved-hudson', 'ru', 'Хадсон', TermStatus.APPROVED),),
        ))

    seen_decisions = []
    original_decide = RetryPolicy.decide

    def spy_decide(self, error, *, attempts, raw_content=None):
        seen_decisions.append((error, getattr(error, 'violation', None)))
        return original_decide(self, error, attempts=attempts, raw_content=raw_content)

    monkeypatch.setattr(RetryPolicy, 'decide', spy_decide)

    holmes_anchor = dict(block_id='b1', quote='Holmes')
    hudson_anchor = dict(block_id='b5', quote='Hudson')
    attempt_1 = FakeReply.of_payload(dict(
        translation_instructions='Сохранять голос автора.',
        chapter_summary='Holmes arrives.',
        glossary_candidates=[],
        context_facts=[
            dict(
                id='f-bad-ctx', kind='speaker',
                anchors=[dict(block_id='b3', quote='silver key')],
                subject_anchor=dict(block_id='b3', quote='silver key'),
                value='Watson', certainty='explicit',
            ),
            dict(id='f-c1', kind='gender', anchors=[holmes_anchor], subject_anchor=holmes_anchor, value='male', certainty='explicit'),
            dict(id='f-c2', kind='gender', anchors=[holmes_anchor], subject_anchor=holmes_anchor, value='female', certainty='explicit'),
            dict(id='f-gl', kind='gender', anchors=[hudson_anchor], subject_anchor=hudson_anchor, value='male', certainty='explicit'),
        ],
        scenes=[
            dict(
                start_block_id='b1', end_block_id='b3', summary='Прибытие.',
                location='Baker Street', participants=['Holmes', 'Watson'],
                visual_facts=[dict(anchor=dict(block_id='b2', quote='blue hat'), subject='Holmes', detail='Hat')],
                visual_assumptions=[],
            ),
            dict(
                start_block_id='b5', end_block_id='b6', summary='На улице.',
                location='Street', participants=['Hudson', 'Moriarty'],
                visual_facts=[], visual_assumptions=[],
            ),
        ],
    ))
    attempt_2 = FakeReply.of_payload(dict(
        translation_instructions='Сохранять голос автора.',
        chapter_summary='Holmes arrives.',
        glossary_candidates=[],
        context_facts=[
            dict(id='f-c1', kind='gender', anchors=[holmes_anchor], subject_anchor=holmes_anchor, value='male', certainty='explicit'),
            dict(id='f-c2', kind='gender', anchors=[holmes_anchor], subject_anchor=holmes_anchor, value='female', certainty='explicit'),
            dict(id='f-gl', kind='gender', anchors=[hudson_anchor], subject_anchor=hudson_anchor, value='male', certainty='explicit'),
        ],
        scenes=[dict(
            start_block_id='b1', end_block_id='b6', summary='Вся глава.',
            location='Baker Street', participants=['Holmes', 'Watson'],
            visual_facts=[dict(anchor=dict(block_id='b2', quote='blue hat'), subject='Holmes', detail='Hat')],
            visual_assumptions=[],
        )],
    ))

    aliases = tuple(f'b{i}' for i in range(1, 7))
    inner_client = FakeLLMClient([attempt_1, attempt_2, narrative(aliases), pedagogical(aliases)])

    class RawContentClient:
        def __getattr__(self, name):
            return getattr(inner_client, name)

        async def generate(self, request):
            response = await inner_client.generate(request)
            return replace(response, raw_content='{"draft": true}')

    client = RawContentClient()
    result = await scenario(uow, client, attempts=3)(COMMAND)

    assert result.analysis.is_complete
    assert [r.stage for r in client.requests] == [NARRATIVE, NARRATIVE, NARRATIVE, PEDAGOGICAL]
    assert len(seen_decisions) == 2

    err_1, viol_1 = seen_decisions[0]
    assert viol_1 is not None
    assert viol_1.stage == 'chapter_analysis'
    assert viol_1.rule_code == 'scene_bounds'
    assert viol_1.scope == 'local'
    assert set(viol_1.block_ids) == {'b1', 'b2', 'b3', 'b4', 'b5'}

    err_2, viol_2 = seen_decisions[1]
    assert viol_2 is not None
    assert viol_2.stage == 'chapter_analysis'
    assert viol_2.rule_code == 'unresolved_quote'
    assert viol_2.scope == 'local'
    assert set(viol_2.block_ids) == {'b1', 'b2', 'b5'}

    repair_1 = client.requests[1].repair_instructions[-1]
    assert 'полный массив всех блоков' not in repair_1
    assert 'b1..b6' in repair_1
    assert 'b4' in repair_1
    assert 'b2' in repair_1 and 'blue hat' in repair_1
    assert 'b3' in repair_1 and 'silver key' in repair_1
    assert "@b1('Holmes')" in repair_1
    assert 'b5' in repair_1
    for block in blocks:
        assert block.id not in repair_1
        assert block.id not in str(err_1)
        assert block.id not in viol_1.safe_message

    repair_2 = client.requests[2].repair_instructions[-1]
    assert 'полный массив всех блоков' not in repair_2
    assert 'Исправь затронутые блоки и верни корректный JSON ответа анализа без изменения остальных блоков:' in repair_2
    for affected in ('- b1', '- b2', '- b5'):
        assert affected in repair_2
    for untouched in ('- b3', '- b4', '- b6'):
        assert untouched not in repair_2
    for block in blocks:
        assert block.id not in repair_2
        assert block.id not in str(err_2)
        assert block.id not in viol_2.safe_message

    ctx = builder().for_chapter_narrative_analysis(make_analysis_document((section,)), section)
    raw_msg = (
        f"конфликт атрибуций одного субъекта: gender@{blocks[0].id}('Holmes'): male/explicit vs female/explicit\n"
        f"дополнительно: {blocks[4].id}"
    )
    worded = _worded_for_the_model(
        ResultValidationError(
            raw_msg,
            expectation=ctx.expectation,
            violation=Violation(
                'context_fact_conflict',
                'chapter_analysis',
                scope='local',
                block_ids=(blocks[0].id, blocks[4].id),
                safe_message=raw_msg,
            ),
        ),
        ctx,
    )
    assert worded.violation is not None
    assert worded.violation.stage == 'chapter_analysis'
    assert worded.violation.rule_code == 'context_fact_conflict'
    assert worded.violation.block_ids == ('b1', 'b5')
    assert "@b1('Holmes')" in str(worded)
    assert 'дополнительно: b5' in str(worded)
    assert "@b1('Holmes')" in worded.violation.safe_message
    assert 'дополнительно: b5' in worded.violation.safe_message
    for block in blocks:
        assert block.id not in str(worded)
        assert block.id not in worded.violation.safe_message


async def test_staged_analysis_rejects_non_target_scene_summary_and_passes_prior_chapter_topics(
    tmp_path,
) -> None:
    """Staged analysis rejects English scenes[].summary for ru target, anchors A2 summary to narrative_summary, and passes prior chapter topics (excluding front matter and notes-only)."""
    from linguary.domain import BeforeYouReadEntry, ChapterAnalysis, TreatmentPlan
    from linguary.domain.content_plan import ContentPlan, Difficulty, RequiredPoint, SourceAnchor

    engine = create_database_engine(tmp_path / 'p6t2_topics.db')
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        titlepage = make_analysis_section(
            section_id='titlepage', title='Title Page', order=0, texts=('Novel Title',),
        )
        notes_only = make_analysis_section(
            section_id='notes-1',
            title='Notes',
            order=1,
            blocks=(
                make_analysis_block(
                    section_id='notes-1', order=0, text='Footnote note.', type=BlockType.FOOTNOTE,
                ),
            ),
        )
        assert notes_only.is_notes_only
        ch1 = make_analysis_section(
            section_id='section-1',
            title='Chapter 1',
            order=2,
            texts=('Holmes used to put up with the fog on Baker Street.',),
        )
        ch2 = make_analysis_section(
            section_id='section-2',
            title='Chapter 2',
            order=3,
            texts=('Holmes walked across the quiet bridge in London.',),
        )
        document = make_analysis_document((titlepage, notes_only, ch1, ch2))
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(document)
            # Persist synthetic analyses for front matter and notes-only with decoy BYR to verify filtering.
            tx.analyses.save(
                BOOK_ID,
                ChapterAnalysis.create(
                    id='an-fm',
                    section_id='titlepage',
                    treatment_plan=TreatmentPlan.of_treatments(
                        'titlepage', ((titlepage.blocks[0].id, BlockTreatment.READ_AS_IS),)
                    ),
                    translation_instructions='',
                    chapter_summary='',
                    expected_block_ids=(titlepage.blocks[0].id,),
                    before_you_read=(
                        BeforeYouReadEntry(expression='front-matter-decoy', explanation='не должно попасть'),
                    ),
                ),
            )
            tx.analyses.save(
                BOOK_ID,
                ChapterAnalysis.create(
                    id='an-notes',
                    section_id='notes-1',
                    treatment_plan=TreatmentPlan.of_treatments(
                        'notes-1', ((notes_only.blocks[0].id, BlockTreatment.READ_AS_IS),)
                    ),
                    translation_instructions='',
                    chapter_summary='',
                    expected_block_ids=(notes_only.blocks[0].id,),
                    before_you_read=(
                        BeforeYouReadEntry(expression='notes-only-decoy', explanation='не должно попасть'),
                    ),
                ),
            )
            # Persist Chapter 1 analysis with BYR and grammar difficulty.
            b_ch1 = ch1.blocks[0]
            tx.analyses.save(
                BOOK_ID,
                ChapterAnalysis.create(
                    id='an-ch1',
                    section_id='section-1',
                    treatment_plan=TreatmentPlan.of_treatments(
                        'section-1', ((b_ch1.id, BlockTreatment.TRANSLATE),)
                    ),
                    translation_instructions='Keep tone.',
                    chapter_summary='Holmes walked on Baker Street.',
                    expected_block_ids=(b_ch1.id,),
                    before_you_read=(
                        BeforeYouReadEntry(expression='put up with', explanation='мириться с чем-то'),
                    ),
                    content_plan=ContentPlan(
                        version=3,
                        profile='content-plan-v3',
                        difficulties=(
                            Difficulty(
                                id='d1',
                                anchors=(SourceAnchor(block_id=b_ch1.id, quote='used to', start=7, end=14),),
                                owner_block_id=b_ch1.id,
                                kind='grammar',
                                priority='critical',
                                help_kind='explanation',
                                required_points=(
                                    RequiredPoint(
                                        id='p1',
                                        description='Конструкция used to для прошлых привычек',
                                    ),
                                ),
                            ),
                        ),
                        before_you_read_evidence=(),
                        context_facts=(),
                    ),
                ),
            )

        bad_lang_narrative = FakeReply.of_payload(dict(
            translation_instructions='Сохранять голос автора.',
            chapter_summary='Holmes walks across the quiet bridge in London.',
            glossary_candidates=[],
            context_facts=[],
            scenes=[dict(
                start_block_id='b1',
                end_block_id='b1',
                summary='Holmes walks across the quiet bridge in London.',
                location='Лондонский мост',
                participants=['Holmes'],
                visual_facts=[],
                visual_assumptions=[],
            )],
        ))
        good_narrative = FakeReply.of_payload(dict(
            translation_instructions='Сохранять голос автора.',
            chapter_summary='Holmes walks across the quiet bridge in London.',
            glossary_candidates=[],
            context_facts=[],
            scenes=[dict(
                start_block_id='b1',
                end_block_id='b1',
                summary='Холмс идёт по тихому мосту в Лондоне.',
                location='Лондонский мост',
                participants=['Holmes'],
                visual_facts=[],
                visual_assumptions=[],
            )],
        ))
        off_topic_ped = pedagogical(
            ('b1',),
            treatment_plan=[dict(source_block_id='b1', treatment='TRANSLATE')],
            summary='Pirates discover a hidden treasure chest on a tropical desert island.',
        )
        on_topic_ped = pedagogical(
            ('b1',),
            treatment_plan=[dict(source_block_id='b1', treatment='TRANSLATE')],
            summary='Holmes walked across a quiet bridge in London.',
        )

        client = FakeLLMClient([bad_lang_narrative, good_narrative, off_topic_ped, on_topic_ped])
        result = await scenario(uow, client, context=builder('a2'), attempts=2)(
            AnalyzeChapterCommand(BOOK_ID, 'section-2')
        )
        assert result.analysis.is_complete
        # First narrative rejected (English scene summary), second accepted; first ped rejected (off-topic A2 summary), second accepted.
        assert [r.stage for r in client.requests] == [NARRATIVE, NARRATIVE, PEDAGOGICAL, PEDAGOGICAL]
        assert 'язык' in client.requests[1].repair_instructions[-1].casefold()
        assert 'narrative_summary' in client.requests[3].repair_instructions[-1]

        ped_input = client.requests[2].input_text
        assert 'Уже объяснено в предыдущих главах' in ped_input
        assert 'put up with' in ped_input
        assert 'used to' in ped_input
        assert 'front-matter-decoy' not in ped_input
        assert 'notes-only-decoy' not in ped_input
    finally:
        engine.dispose()


async def test_staged_analysis_allows_known_names_in_ch2_participants_and_rejects_spoilers(
    tmp_path,
) -> None:
    """Chapter 2 allows characters already known from Chapter 1 in early scene participants while still rejecting unintroduced spoilers."""
    engine = create_database_engine(tmp_path / 'p6t2_spoilers.db')
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        ch1 = make_analysis_section(
            section_id='section-1',
            title='Chapter 1',
            order=0,
            texts=('Harry opened the old letter in the kitchen.',),
        )
        ch2 = make_analysis_section(
            section_id='section-2',
            title='Chapter 2',
            order=1,
            texts=(
                'He walked slowly down the dark corridor.',
                'Harry stopped when Malfoy stepped out of the shadows.',
            ),
        )
        document = make_analysis_document((ch1, ch2))
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(document)

        ch1_narrative = FakeReply.of_payload(dict(
            translation_instructions='Сохранять тон.',
            chapter_summary='Harry opens the old letter in the kitchen.',
            glossary_candidates=[
                dict(
                    source_text='Harry',
                    type='person',
                    suggested_translation='Гарри',
                    confidence=0.95,
                    model_flagged_review=False,
                    note='мужской род',
                )
            ],
            context_facts=[],
            scenes=[dict(
                start_block_id='b1',
                end_block_id='b1',
                summary='Гарри открывает старое письмо на кухне.',
                location='Кухня',
                participants=['Harry'],
                visual_facts=[],
                visual_assumptions=[],
            )],
        ))
        ch1_ped = pedagogical(('b1',))
        await scenario(uow, FakeLLMClient([ch1_narrative, ch1_ped]))(
            AnalyzeChapterCommand(BOOK_ID, 'section-1')
        )

        # Chapter 2 attempt 1: Scene 1 mentions both Harry (known from Ch1) and Malfoy (spoiler from b2).
        ch2_spoiler_narrative = FakeReply.of_payload(dict(
            translation_instructions='Сохранять тон.',
            chapter_summary='Harry walks down the corridor and meets Malfoy.',
            glossary_candidates=[],
            context_facts=[],
            scenes=[
                dict(
                    start_block_id='b1',
                    end_block_id='b1',
                    summary='Гарри медленно идёт по тёмному коридору.',
                    location='Коридор',
                    participants=['Harry', 'Malfoy'],
                    visual_facts=[],
                    visual_assumptions=[],
                ),
                dict(
                    start_block_id='b2',
                    end_block_id='b2',
                    summary='Гарри встречает Малфоя в коридоре.',
                    location='Коридор',
                    participants=['Harry', 'Malfoy'],
                    visual_facts=[],
                    visual_assumptions=[],
                ),
            ],
        ))
        # Chapter 2 attempt 2: Scene 1 lists only Harry (known from Ch1 -> allowed!), Scene 2 introduces Malfoy.
        ch2_clean_narrative = FakeReply.of_payload(dict(
            translation_instructions='Сохранять тон.',
            chapter_summary='Harry walks down the corridor and meets Malfoy.',
            glossary_candidates=[],
            context_facts=[],
            scenes=[
                dict(
                    start_block_id='b1',
                    end_block_id='b1',
                    summary='Гарри медленно идёт по тёмному коридору.',
                    location='Коридор',
                    participants=['Harry'],
                    visual_facts=[],
                    visual_assumptions=[],
                ),
                dict(
                    start_block_id='b2',
                    end_block_id='b2',
                    summary='Гарри встречает Малфоя в коридоре.',
                    location='Коридор',
                    participants=['Harry', 'Malfoy'],
                    visual_facts=[],
                    visual_assumptions=[],
                ),
            ],
        ))
        ch2_ped = pedagogical(('b1', 'b2'))
        ch2_client = FakeLLMClient([ch2_spoiler_narrative, ch2_clean_narrative, ch2_ped])
        result = await scenario(uow, ch2_client, attempts=2)(
            AnalyzeChapterCommand(BOOK_ID, 'section-2')
        )
        assert result.analysis.is_complete
        assert [r.stage for r in ch2_client.requests] == [NARRATIVE, NARRATIVE, PEDAGOGICAL]
        repair = ch2_client.requests[1].repair_instructions[-1]
        assert 'Malfoy' in repair
        assert 'Harry' not in repair
        assert result.analysis.scenes[0].participants == ('Harry',)
        assert result.analysis.scenes[1].participants == ('Harry', 'Malfoy')
    finally:
        engine.dispose()


def test_prior_chapter_topics_bounds_window_and_cap_and_handles_parallel_seed_modes() -> None:
    """_prior_chapter_topics bounds sequential history by recent chapters + topic cap and respects parallel_batch/seed_active."""
    from linguary.application.use_cases.analyze_chapter import (
        DEFAULT_MAX_PRIOR_CHAPTER_TOPICS,
        DEFAULT_PRIOR_CHAPTER_TOPICS_WINDOW,
        _prior_chapter_topics,
    )
    from linguary.domain import BeforeYouReadEntry, ChapterAnalysis, TreatmentPlan

    assert DEFAULT_PRIOR_CHAPTER_TOPICS_WINDOW == 0
    assert DEFAULT_MAX_PRIOR_CHAPTER_TOPICS == 60

    titlepage = make_analysis_section(
        section_id='titlepage', title='Title Page', order=0, texts=('Novel Title',),
    )
    notes_only = make_analysis_section(
        section_id='notes-1',
        title='Notes',
        order=1,
        blocks=(
            make_analysis_block(
                section_id='notes-1', order=0, text='Footnote note.', type=BlockType.FOOTNOTE,
            ),
        ),
    )
    chapters = tuple(
        make_analysis_section(
            section_id=f'ch-{idx}',
            title=f'Chapter {idx}',
            order=idx + 1,
            texts=(f'Chapter {idx} story paragraph.',),
        )
        for idx in range(1, 10)
    )
    document = make_analysis_document((titlepage, notes_only, *chapters))

    def _analysis_for(sec, expressions: tuple[str, ...]) -> ChapterAnalysis:
        blk = sec.blocks[0]
        return ChapterAnalysis.create(
            id=f'an-{sec.id}',
            section_id=sec.id,
            treatment_plan=TreatmentPlan.of_treatments(
                sec.id, ((blk.id, BlockTreatment.TRANSLATE),)
            ),
            translation_instructions='Keep tone.',
            chapter_summary='Summary.',
            expected_block_ids=(blk.id,),
            before_you_read=tuple(
                BeforeYouReadEntry(expression=expr, explanation='объяснение')
                for expr in expressions
            ),
        )

    # 8 prior content chapters before ch-9, each with 15 unique topics + shared topic in ch-4 and ch-8.
    analyses = [
        _analysis_for(titlepage, ('front-matter-topic',)),
        _analysis_for(notes_only, ('notes-only-topic',)),
    ]
    for idx in range(1, 9):
        exprs = tuple(f'ch{idx}-topic-{j:02d}' for j in range(15))
        if idx in (4, 8):
            exprs = (*exprs, 'shared-recent-topic')
        analyses.append(_analysis_for(chapters[idx - 1], exprs))

    target = chapters[8]  # ch-9

    # (a) Sequential mode: no 5-chapter cutoff (unbounded chapter window), capped strictly at
    # DEFAULT_MAX_PRIOR_CHAPTER_TOPICS = 60 preferring most recent chapters (ch-5..ch-8 fill 60).
    seq_topics = _prior_chapter_topics(
        document, target, analyses, parallel_batch=False, seed_active=False,
    )
    assert len(seq_topics) == DEFAULT_MAX_PRIOR_CHAPTER_TOPICS
    assert 'front-matter-topic' not in seq_topics
    assert 'notes-only-topic' not in seq_topics
    # Older chapters beyond the 60-topic cap (ch-1..ch-3) are evicted by recency cap.
    for old_idx in (1, 2, 3):
        assert not any(t.startswith(f'ch{old_idx}-') for t in seq_topics)
    # Most recent chapter (ch-8) topics are all preserved, including deduplicated shared topic.
    for j in range(15):
        assert f'ch8-topic-{j:02d}' in seq_topics
    assert 'shared-recent-topic' in seq_topics
    assert seq_topics.count('shared-recent-topic') == 1
    # Deterministic across repeated calls.
    assert seq_topics == _prior_chapter_topics(
        document, target, analyses, parallel_batch=False, seed_active=False,
    )

    # Without 5-chapter cutoff, all 8 prior content chapters are retained when under max_topics cap.
    small_analyses = [
        _analysis_for(titlepage, ('front-matter-topic',)),
        _analysis_for(notes_only, ('notes-only-topic',)),
        *(_analysis_for(chapters[idx - 1], (f'small-ch{idx}',)) for idx in range(1, 9)),
    ]
    all_prior = _prior_chapter_topics(
        document, target, small_analyses, parallel_batch=False, seed_active=False,
    )
    assert all_prior == tuple(f'small-ch{idx}' for idx in range(1, 9))

    # (b) Parallel batch mode: seed_active=True uses ONLY first content chapter (ch-1); seed_active=False returns ().
    assert _prior_chapter_topics(
        document, target, small_analyses, parallel_batch=True, seed_active=True,
    ) == ('small-ch1',)
    assert _prior_chapter_topics(
        document, chapters[0], small_analyses, parallel_batch=True, seed_active=True,
    ) == ()
    assert _prior_chapter_topics(
        document, target, small_analyses, parallel_batch=True, seed_active=False,
    ) == ()


def test_ws4_prior_glossed_lemmas_sync_across_analysis_and_block_processing() -> None:
    """WS-4: both analyze_chapter and block_processing collect vocab, false_friend, idiom, speech_style, cultural_reference."""
    from linguary.application.block_processing import prior_glossed_lemmas_from_analyses
    from linguary.application.use_cases.analyze_chapter import _prior_glossed_lemmas
    from linguary.domain import ChapterAnalysis, TreatmentPlan
    from linguary.domain.content_plan import ContentPlan, Difficulty, RequiredPoint, SourceAnchor

    ch1 = make_analysis_section(
        section_id='ch-1',
        title='Chapter 1',
        order=0,
        texts=('He actually sized up the bloke on Bonfire Night and muttered loudly.',),
    )
    ch2 = make_analysis_section(
        section_id='ch-2',
        title='Chapter 2',
        order=1,
        texts=('Next chapter text.',),
    )
    doc = make_analysis_document((ch1, ch2))
    blk = ch1.blocks[0]
    pt = (RequiredPoint('p1', 'Пояснить.'),)
    diffs = (
        Difficulty('d-voc', (SourceAnchor(blk.id, 55, 63, 'muttered'),), blk.id, 'vocabulary', 'useful', 'lexical_hint', pt),
        Difficulty('d-ff', (SourceAnchor(blk.id, 3, 11, 'actually'),), blk.id, 'false_friend', 'useful', 'explanation', pt),
        Difficulty('d-id', (SourceAnchor(blk.id, 12, 20, 'sized up'),), blk.id, 'idiom', 'useful', 'explanation', pt),
        Difficulty('d-sp', (SourceAnchor(blk.id, 25, 30, 'bloke'),), blk.id, 'speech_style', 'useful', 'explanation', pt),
        Difficulty('d-cu', (SourceAnchor(blk.id, 34, 47, 'Bonfire Night'),), blk.id, 'cultural_reference', 'useful', 'explanation', pt),
        Difficulty('d-gr', (SourceAnchor(blk.id, 0, 2, 'He'),), blk.id, 'grammar', 'useful', 'explanation', pt),
    )
    an1 = ChapterAnalysis.create(
        id='an-1',
        section_id=ch1.id,
        treatment_plan=TreatmentPlan.of_treatments(ch1.id, ((blk.id, BlockTreatment.TRANSLATE),)),
        translation_instructions='Keep tone.',
        chapter_summary='Summary.',
        expected_block_ids=(blk.id,),
        content_plan=ContentPlan(version=3, profile='content-plan-v3', difficulties=diffs),
    )
    expected = {'mutter', 'actually', 'size up', 'bloke', 'bonfire night'}
    from_analysis = set(_prior_glossed_lemmas(doc, ch2, (an1,), parallel_batch=False, seed_active=False))
    from_processing = set(prior_glossed_lemmas_from_analyses(doc, ch2, (an1,)))
    assert from_analysis == expected
    assert from_processing == expected


async def test_narrative_and_pedagogical_use_separate_fragment_budgets(stored_book, monkeypatch):
    """Narrative scales by extract_scene_visual_facts (False: //230 cap 140 floor 35; True: //650 floor 20); pedagogical uses cap 150 floor 45."""
    _, uow, _ = stored_book
    blocks = tuple(_block(i, f'Sentence number {i} about Holmes.') for i in range(30))
    _store(uow, blocks)

    class AutoClient:
        def __init__(self):
            self.narrative_sizes = []
            self.pedagogical_sizes = []

        async def generate(self, request):
            aliases = tuple(f'b{i}' for i in range(1, len(request.ordered_block_ids) + 1))
            if request.stage == NARRATIVE:
                self.narrative_sizes.append(len(aliases))
                reply = narrative(aliases)
            else:
                self.pedagogical_sizes.append(len(aliases))
                reply = pedagogical(aliases)
            return await FakeLLMClient([reply]).generate(request)

    ctx = builder('b2')
    sha_max_blocks: list[int] = []
    original_sha = ctx.narrative_input_sha256

    def spy_sha(*args, **kwargs):
        sha_max_blocks.append(kwargs.get('max_fragment_blocks', -1))
        return original_sha(*args, **kwargs)

    monkeypatch.setattr(ctx, 'narrative_input_sha256', spy_sha)

    # 1. extract_scene_visual_facts=True keeps legacy cap: max(20, 13_000 // 650) == 20.
    client_visual = AutoClient()
    ac_visual = scenario(
        uow,
        client_visual,
        context=ctx,
        max_fragment_blocks=50,
        max_output_tokens=13_000,
        extract_scene_visual_facts=True,
    )
    assert ac_visual._narrative_max_fragment_blocks() == 20
    result_visual = await ac_visual(COMMAND)
    assert result_visual.analysis.is_complete
    assert sha_max_blocks == [20]
    assert len(client_visual.narrative_sizes) == 2
    assert sum(client_visual.narrative_sizes) == 30
    assert all(size <= 20 for size in client_visual.narrative_sizes)
    assert client_visual.pedagogical_sizes == [30]

    # 2. Default extract_scene_visual_facts=False uses larger cap: min(50, 140, max(35, 13_000 // 230)) == 50.
    sha_max_blocks.clear()
    with uow.transaction() as tx:
        tx.analyses.delete_passes_for_book(BOOK_ID)
    client_default = AutoClient()
    ac_default = scenario(
        uow,
        client_default,
        context=ctx,
        max_fragment_blocks=50,
        max_output_tokens=13_000,
    )
    assert ac_default._narrative_max_fragment_blocks() == 50
    assert (
        scenario(
            uow, client_default, context=ctx, max_fragment_blocks=160, max_output_tokens=32_768
        )._narrative_max_fragment_blocks()
        == 140
    )
    result_default = await ac_default(COMMAND)
    assert result_default.analysis.is_complete
    assert sha_max_blocks == [50]
    assert client_default.narrative_sizes == [30]
    assert client_default.pedagogical_sizes == [30]


async def test_staged_fragment_cache_recovers_split_for_any_fragment_with_stable_header_sha(stored_book):
    """Sub-fragment split recovery works on non-first fragments and _normalize_fragment_header_for_sha avoids misses when total grows."""
    from linguary.application.use_cases.analyze_chapter import _normalize_fragment_header_for_sha

    header_1_of_2 = 'Фрагмент главы: 1-й из 2. Остальные фрагменты главы тебе не показаны.'
    header_1_of_3 = 'Фрагмент главы: 1-й из 3. Остальные фрагменты главы тебе не показаны.'
    assert _normalize_fragment_header_for_sha(header_1_of_2) == _normalize_fragment_header_for_sha(header_1_of_3)

    _, uow, _ = stored_book
    # 8 blocks with max_fragment_blocks=4 -> initial fragments [F0(0..3), F1(4..7)].
    blocks = tuple(_block(i, f'Block {i} about Holmes on Baker Street.') for i in range(8))
    _store(uow, blocks)

    # Run 1: F0 succeeds (cached as 1-of-2); F1 truncates -> splits into [F1a(4..5), F1b(6..7)];
    # F1a succeeds (cached as 2-of-3); F1b fails with transport error.
    class FailOnF1bClient:
        def __init__(self):
            self.calls = []
            self.truncated_once = False

        async def generate(self, request):
            self.calls.append((request.stage, request.ordered_block_ids))
            aliases = tuple(f'b{i}' for i in range(1, len(request.ordered_block_ids) + 1))
            if request.stage == NARRATIVE:
                if request.ordered_block_ids == tuple(b.id for b in blocks[4:8]) and not self.truncated_once:
                    self.truncated_once = True
                    raise LLMResponseFormatError('truncated F1', truncated=True)
                if request.ordered_block_ids == tuple(b.id for b in blocks[6:8]):
                    raise LLMTransportError('network drop on F1b')
                return await FakeLLMClient([narrative(aliases)]).generate(request)
            return await FakeLLMClient([pedagogical(aliases)]).generate(request)

    first_client = FailOnF1bClient()
    with pytest.raises(LLMTransportError):
        await scenario(uow, first_client, max_fragment_blocks=4)(COMMAND)
    assert len(first_client.calls) == 4  # F0, F1(trunc), F1a, F1b(err)

    # Run 2: F0 (now 1-of-3!) AND F1a (2-of-3) BOTH hit cache -> only F1b calls NARRATIVE LLM!
    class ResumeClient:
        def __init__(self):
            self.narrative_calls = []
            self.narrative_inputs = []

        async def generate(self, request):
            aliases = tuple(f'b{i}' for i in range(1, len(request.ordered_block_ids) + 1))
            if request.stage == NARRATIVE:
                self.narrative_calls.append(request.ordered_block_ids)
                self.narrative_inputs.append(request.input_text)
                return await FakeLLMClient([narrative(aliases)]).generate(request)
            return await FakeLLMClient([pedagogical(aliases)]).generate(request)

    resume_client = ResumeClient()
    result = await scenario(uow, resume_client, max_fragment_blocks=4)(COMMAND)
    assert result.analysis.is_complete
    # Only F1b (blocks 6..7) was requested from LLM for narrative!
    assert resume_client.narrative_calls == [tuple(b.id for b in blocks[6:8])]
    # LLM request itself still gets the real fragment position header untouched.
    assert 'Фрагмент главы: 3-й из 3. Остальные фрагменты главы тебе не показаны.' in resume_client.narrative_inputs[0]


async def test_staged_narrative_candidates_findings_and_narrative_instructions_flow(stored_book):
    """FragmentFindings.candidates flows to narrative fragment 2; narrative_instructions flows to pedagogical prompt and sha."""
    import json

    _, uow, _ = stored_book
    blocks = tuple(_block(i, f'Paragraph {i} with Everlost and Nick.') for i in range(4))
    _store(uow, blocks)

    frag1_narrative = json.loads(narrative(('b1', 'b2')).content)
    frag1_narrative['translation_instructions'] = 'Обращаться к Nick на ты и не раскрывать тайну Everlost.'
    frag1_narrative['glossary_candidates'] = [
        dict(
            source_text='Everlost',
            type='place',
            suggested_translation='Вечноземье',
            confidence=0.92,
            model_flagged_review=False,
            note='мир между мирами',
            description='Промежуточный мир для погибших детей.',
        )
    ]
    frag2_narrative = json.loads(narrative(('b1', 'b2')).content)
    frag2_narrative['translation_instructions'] = 'Передавать короткие рубленые реплики естественно.'
    frag2_narrative['glossary_candidates'] = []

    client = FakeLLMClient([
        FakeReply.of_payload(frag1_narrative),
        FakeReply.of_payload(frag2_narrative),
        pedagogical(('b1', 'b2')),
        pedagogical(('b1', 'b2')),
    ])
    ctx = builder('b2')
    result = await scenario(uow, client, context=ctx, max_fragment_blocks=2)(COMMAND)
    assert result.analysis.is_complete

    narrative_reqs = [r for r in client.requests if r.stage == NARRATIVE]
    pedagogical_reqs = [r for r in client.requests if r.stage == PEDAGOGICAL]
    assert len(narrative_reqs) == 2
    assert 'Кандидаты глоссария из предыдущих частей этой главы:' in narrative_reqs[1].input_text
    assert 'Everlost [place] -> Вечноземье' in narrative_reqs[1].input_text
    assert 'мир между мирами' in narrative_reqs[1].input_text
    assert 'Промежуточный мир для погибших детей.' not in narrative_reqs[1].input_text

    assert len(pedagogical_reqs) == 2
    for req in pedagogical_reqs:
        assert 'Указания переводчику:' in req.input_text
        assert 'Обращаться к Nick на ты и не раскрывать тайну Everlost.' in req.input_text

    # Changing narrative_instructions changes pedagogical_input_sha256.
    with uow.transaction() as tx:
        doc = tx.documents.get(BOOK_ID)
    sec = doc.sections[0]
    sha_a = ctx.pedagogical_input_sha256(
        doc, sec, narrative_output_sha256='abc', narrative_summary='Summary',
        narrative_instructions='Rule A',
    )
    sha_b = ctx.pedagogical_input_sha256(
        doc, sec, narrative_output_sha256='abc', narrative_summary='Summary',
        narrative_instructions='Rule B',
    )
    assert sha_a != sha_b


async def test_staged_narrative_validation_passes_name_policy_and_preserves_v6_cache(stored_book):
    """validate_narrative_response receives name_translation_policy on fresh runs, skips it on V6 cache, and enforces on V7 cache."""
    import json
    from linguary.domain.book_conditions import BookConditions
    from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

    _, uow, _ = stored_book
    _store(uow, (_block(0, 'The freckled boy called Longbottom walked in.'),))
    policy = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.MEANING)
    ctx = builder('b2', name_translation_policy=policy)

    conflicting_narrative = json.loads(narrative(('b1',)).content)
    conflicting_narrative['glossary_candidates'] = [
        dict(
            source_text='Longbottom',
            type='person',
            suggested_translation='Лонгботтом',
            confidence=0.95,
            model_flagged_review=False,
            note='',
            name_translation_assessment=dict(
                opaque_name=False,
                applied_method='sound',
                eligible_without_review=True,
                review_reasons=[],
                rationale='Сохраняем звучание.',
            ),
        )
    ]

    # 1. Fresh run with MEANING policy rejects transparent SOUND eligible_without_review=True.
    with pytest.raises(ResultValidationError, match='review_reasons'):
        await scenario(
            uow,
            FakeLLMClient([FakeReply.of_payload(conflicting_narrative)]),
            context=ctx,
            name_translation_policy=policy,
        )(COMMAND)

    # 2. Pre-save a cached V6 narrative pass with the same conflicting payload: V6 conditions (prompts=6) must NOT reject it!
    from datetime import UTC, datetime
    from uuid import uuid4

    v6_id = str(uuid4())
    v6_conditions = BookConditions(
        id=v6_id,
        book_id=BOOK_ID,
        revision=1,
        payload={
            'schema_version': 1,
            'versions': {'runtime': 1, 'context_builder': 4, 'validators': 4, 'schemas': 5, 'prompts': 6},
            'models': {'analysis': 'm'},
            'llm_parameters': {'model': 'm'},
            'route': {'provider': 'fake', 'base_url': ''},
        },
        created_at=datetime.now(UTC),
    )
    with uow.transaction() as tx:
        tx.work.add_conditions(v6_conditions)
        doc = tx.documents.get(BOOK_ID)
    sec = doc.sections[0]

    # Save cached narrative pass directly using the exact hash expected for this section.
    ac_v6 = scenario(
        uow,
        FakeLLMClient([pedagogical(('b1',))]),
        context=ctx,
        name_translation_policy=policy,
        conditions_id=v6_id,
    )
    from linguary.application.analysis_pass_cache import decode_pass
    from linguary.application.use_cases.analyze_chapter import _pass_model_dependencies

    cached_conflict_raw = json.loads(narrative((sec.blocks[0].id,)).content)
    cached_conflict_raw['glossary_candidates'] = conflicting_narrative['glossary_candidates']
    decoded_conflict = decode_pass(
        {'schema_version': 1, 'response': cached_conflict_raw},
        pass_kind=AnalysisPassKind.NARRATIVE,
    )
    nar_hash = ctx.narrative_input_sha256(
        doc,
        sec,
        (),
        (),
        (),
        model_dependencies=_pass_model_dependencies(v6_conditions.payload, AnalysisPassKind.NARRATIVE),
        max_fragment_blocks=ac_v6._narrative_max_fragment_blocks(),
    )
    ac_v6._save_pass(COMMAND, AnalysisPassKind.NARRATIVE, nar_hash, decoded_conflict, v6_id)

    # Cached narrative passes ALWAYS enforce V7+ name policy (no legacy prompts < 7 exemption).
    from linguary.application.analysis_merge import AnalysisMergeError

    with pytest.raises(AnalysisMergeError, match='review_reasons'):
        await ac_v6(COMMAND)

    # 3. With V7 conditions (prompts=7), cached narrative pass IS validated against MEANING policy and rejected.
    v7_id = str(uuid4())
    v7_conditions = BookConditions(
        id=v7_id,
        book_id=BOOK_ID,
        revision=2,
        payload={
            'schema_version': 1,
            'versions': {'runtime': 1, 'context_builder': 5, 'validators': 4, 'schemas': 5, 'prompts': 7},
            'models': {'analysis': 'm'},
            'llm_parameters': {'model': 'm'},
            'route': {'provider': 'fake', 'base_url': ''},
        },
        created_at=datetime.now(UTC),
    )
    with uow.transaction() as tx:
        tx.work.add_conditions(v7_conditions)
    ac_v7 = scenario(
        uow,
        FakeLLMClient([]),
        context=ctx,
        name_translation_policy=policy,
        conditions_id=v7_id,
    )
    with pytest.raises(Exception, match='review_reasons'):
        await ac_v7(COMMAND)


async def test_staged_a2_normalization_passes_known_names_fresh_cached_and_assemble(stored_book):
    """known_names (narrative candidates + scene participants) flow into _normalize_a2_dialogue in fresh, cached, and assemble paths."""
    import json

    _, uow, _ = stored_book
    # 'Hagrid' at sentence start would be flagged as non-core A2 unless present in known_names!
    blocks = (_block(0, 'Hagrid was watching him sadly.'),)
    _store(uow, blocks)

    nar_raw = json.loads(narrative(('b1',)).content)
    nar_raw['scenes'][0]['participants'] = ['Hagrid']
    nar_raw['glossary_candidates'] = [
        dict(
            source_text='Hagrid',
            type='person',
            suggested_translation='Хагрид',
            confidence=0.95,
            model_flagged_review=False,
            note='',
        )
    ]

    # Model returns TRANSLATE for short elementary line 'Hagrid was watching him sadly.';
    # with known_names=('Hagrid', ...), A2 normalization demotes it to READ_AS_IS!
    ped_reply = pedagogical(
        ('b1',),
        summary='Hagrid watched the boy.',
        treatment_plan=[dict(source_block_id='b1', treatment='TRANSLATE')],
    )
    ctx = builder('a2')
    result = await scenario(
        uow,
        FakeLLMClient([FakeReply.of_payload(nar_raw), ped_reply]),
        context=ctx,
    )(COMMAND)
    assert [i.treatment for i in result.analysis.treatment_plan.items] == [BlockTreatment.READ_AS_IS]


    # Cached re-run exercises _assemble_staged with known_names and keeps READ_AS_IS with 0 LLM calls.
    cached_res = await scenario(uow, FakeLLMClient([]), context=ctx)(COMMAND)
    assert cached_res.attempts == 0
    assert [i.treatment for i in cached_res.analysis.treatment_plan.items] == [BlockTreatment.READ_AS_IS]


async def test_staged_a2_vocab_known_names_excludes_terms_fictional_concepts_and_translations(stored_book):
    """A2 known_names includes only PERSON/PLACE/ORGANIZATION source forms + scene participants, excluding TERM, FICTIONAL_CONCEPT, and translations."""
    import json
    from linguary.application.use_cases.analyze_chapter import (
        _a2_vocab_known_names_from_glossary,
    )
    from linguary.domain import ConceptType, GlossaryCandidate, TermConcept, TermStatus, TermVariant

    # Unit checks on helpers
    acc = (
        GlossaryCandidate(
            id='c1', analysis_id='a1', source_text='Allie', type=ConceptType.PERSON,
            suggested_translation='Элли', confidence=0.95, model_flagged_review=False, requires_review=False,
        ),
        GlossaryCandidate(
            id='c2', analysis_id='a1', source_text='Everlost', type=ConceptType.PLACE,
            suggested_translation='Вечноземье', confidence=0.95, model_flagged_review=False, requires_review=False,
        ),
        GlossaryCandidate(
            id='c3', analysis_id='a1', source_text='Afterlights', type=ConceptType.FICTIONAL_CONCEPT,
            suggested_translation='Послесветы', confidence=0.95, model_flagged_review=False, requires_review=False,
        ),
        GlossaryCandidate(
            id='c4', analysis_id='a1', source_text='skinjacker', type=ConceptType.TERM,
            suggested_translation='скинджекер', confidence=0.95, model_flagged_review=False, requires_review=False,
        ),
    )
    concepts = (
        TermConcept(
            id='t1', book_id=BOOK_ID, type=ConceptType.ORGANIZATION, canonical_source_text='Gringotts',
            status=TermStatus.APPROVED,
            variants=(TermVariant('t1', 'ru', 'Гринготтс', TermStatus.APPROVED),),
        ),
        TermConcept(
            id='t2', book_id=BOOK_ID, type=ConceptType.TERM, canonical_source_text='deadspot',
            status=TermStatus.APPROVED,
            variants=(TermVariant('t2', 'ru', 'мёртвая точка', TermStatus.APPROVED),),
        ),
    )
    vocab_names = _a2_vocab_known_names_from_glossary(acc, concepts, ())
    assert vocab_names == ('Allie', 'Everlost', 'Gringotts')
    assert 'Afterlights' not in vocab_names
    assert 'skinjacker' not in vocab_names
    assert 'deadspot' not in vocab_names
    assert 'Элли' not in vocab_names
    assert 'Гринготтс' not in vocab_names

    # Staged A2 end-to-end check: skinjacker (TERM) and Afterlights (FICTIONAL_CONCEPT) still lift READ_AS_IS -> GLOSSARY_ONLY,
    # while Allie (PERSON) stays READ_AS_IS.
    _, uow, _ = stored_book
    blocks = (
        _block(0, 'He is a skinjacker.'),
        _block(1, 'Afterlights live here.'),
        _block(2, 'Allie is here.'),
    )
    _store(uow, blocks)

    nar_raw = json.loads(narrative(('b1', 'b2', 'b3')).content)
    nar_raw['scenes'][0]['participants'] = ['Allie']
    nar_raw['glossary_candidates'] = [
        dict(
            source_text='Allie', type='person', suggested_translation='Элли',
            confidence=0.95, model_flagged_review=False, note='',
        ),
        dict(
            source_text='Afterlights', type='fictional_concept', suggested_translation='Послесветы',
            confidence=0.95, model_flagged_review=False, note='',
        ),
        dict(
            source_text='skinjacker', type='term', suggested_translation='скинджекер',
            confidence=0.95, model_flagged_review=False, note='',
        ),
    ]
    ped_reply = pedagogical(
        ('b1', 'b2', 'b3'),
        summary='Allie was here.',
        treatment_plan=[
            dict(source_block_id='b1', treatment='READ_AS_IS'),
            dict(source_block_id='b2', treatment='READ_AS_IS'),
            dict(source_block_id='b3', treatment='READ_AS_IS'),
        ],
    )
    ctx = builder('a2')
    result = await scenario(
        uow,
        FakeLLMClient([FakeReply.of_payload(nar_raw), ped_reply]),
        context=ctx,
    )(COMMAND)
    assert [i.treatment for i in result.analysis.treatment_plan.items] == [
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.READ_AS_IS,
    ]

    # Single-pass A2 (_request_analysis) also adds scenes[].participants and excludes TERM/FICTIONAL_CONCEPT.
    from linguary.application.llm_dto import (
        ChapterAnalysisResponse,
        GlossaryCandidateResponse,
        QuotedContentPlanResponse,
        QuotedSceneResponse,
        TreatmentPlanItemResponse,
    )
    from linguary.application.ports.llm import LLMResponse

    single_blocks = (
        _block(0, 'Hagrid is here.'),
        _block(1, 'He is a skinjacker.'),
    )
    _store(uow, single_blocks)

    class SinglePassSceneClient:
        async def generate(self, request):
            return LLMResponse(
                provider='fake',
                model='fake',
                payload=ChapterAnalysisResponse(
                    translation_instructions='Keep tone.',
                    chapter_summary='Hagrid was here.',
                    glossary_candidates=(
                        GlossaryCandidateResponse(
                            source_text='skinjacker',
                            type=ConceptType.TERM,
                            suggested_translation='скинджекер',
                            confidence=0.95,
                            model_flagged_review=False,
                        ),
                    ),
                    treatment_plan=(
                        TreatmentPlanItemResponse('b1', BlockTreatment.READ_AS_IS),
                        TreatmentPlanItemResponse('b2', BlockTreatment.READ_AS_IS),
                    ),
                    content_plan=QuotedContentPlanResponse(
                        scenes=(
                            QuotedSceneResponse(
                                start_block_id='b1',
                                end_block_id='b2',
                                summary='Хагрид здесь.',
                                location='Дом',
                                participants=('Hagrid',),
                            ),
                        ),
                    ),
                )
            )

    single = await AnalyzeChapter(
        unit_of_work=uow,
        llm_client=SinglePassSceneClient(),
        language_detector=FakeLanguageDetector(),
        retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=.8,
        context_builder=ctx,
        staged_analysis=False,
    )(COMMAND)
    assert [i.treatment for i in single.analysis.treatment_plan.items] == [
        BlockTreatment.READ_AS_IS,
        BlockTreatment.GLOSSARY_ONLY,
    ]


async def test_staged_fragment_cache_preserves_v6_name_policy_and_enforces_fresh_and_v7(stored_book):
    """cached_frag skips V7 name policy checks under frozen V6 conditions (prompts < 7), while fresh LLM replies and V7 cache still enforce MEANING."""
    import json
    from datetime import UTC, datetime
    from uuid import uuid4
    from linguary.application.analysis_merge import ChapterFragment
    from linguary.application.analysis_pass_cache import decode_pass
    from linguary.application.use_cases.analyze_chapter import (
        _fragment_input_sha,
        _pass_model_dependencies,
    )
    from linguary.domain.book_conditions import BookConditions
    from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

    _, uow, _ = stored_book
    blocks = (
        _block(0, 'The boy called Longbottom walked in.'),
        _block(1, 'Holmes greeted him warmly.'),
    )
    _store(uow, blocks)
    policy = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.MEANING)
    ctx = builder('b2', name_translation_policy=policy)

    conflicting_candidate = dict(
        source_text='Longbottom',
        type='person',
        suggested_translation='Лонгботтом',
        confidence=0.95,
        model_flagged_review=False,
        note='',
        name_translation_assessment=dict(
            opaque_name=False,
            applied_method='sound',
            eligible_without_review=True,
            review_reasons=[],
            rationale='Сохраняем звучание.',
        ),
    )

    v6_id = str(uuid4())
    v6_conditions = BookConditions(
        id=v6_id,
        book_id=BOOK_ID,
        revision=1,
        payload={
            'schema_version': 1,
            'versions': {'runtime': 1, 'context_builder': 4, 'validators': 4, 'schemas': 5, 'prompts': 6},
            'models': {'analysis': 'm'},
            'llm_parameters': {'model': 'm'},
            'route': {'provider': 'fake', 'base_url': ''},
        },
        created_at=datetime.now(UTC),
    )
    with uow.transaction() as tx:
        tx.work.add_conditions(v6_conditions)
        doc = tx.documents.get(BOOK_ID)
    sec = doc.sections[0]

    ac_v6 = scenario(
        uow,
        FakeLLMClient([narrative(('b1',)), pedagogical(('b1',)), pedagogical(('b1',))]),
        context=ctx,
        max_fragment_blocks=1,
        name_translation_policy=policy,
        conditions_id=v6_id,
    )
    frag0 = ChapterFragment(order=0, blocks=(sec.blocks[0],))
    frag0_ctx = ctx.for_chapter_narrative_analysis(
        doc, sec, (), (), (), fragment=frag0, fragment_count=2, findings=None,
    )
    frag0_scope_key = f'{sec.blocks[0].id}:{sec.blocks[0].id}'
    frag0_sha = _fragment_input_sha(
        pass_kind=AnalysisPassKind.NARRATIVE,
        scope_key=frag0_scope_key,
        source_language=doc.source_language,
        target_language=doc.target_language,
        name_translation_policy=policy,
        model_dependencies=_pass_model_dependencies(
            v6_conditions.payload, AnalysisPassKind.NARRATIVE
        ),
        instructions=frag0_ctx.request.instructions,
        input_text=frag0_ctx.request.input_text,
        contract_version=frag0_ctx.request.contract_version,
        before_you_read_limit=frag0_ctx.before_you_read_limit,
        language_notes_per_chapter=frag0_ctx.language_notes_per_chapter,
    )
    frag0_raw = json.loads(narrative(('b1',)).content)
    frag0_raw['glossary_candidates'] = [conflicting_candidate]
    decoded_frag0 = decode_pass({'schema_version': 1, 'response': frag0_raw}, pass_kind=AnalysisPassKind.NARRATIVE)
    ac_v6._save_pass(
        COMMAND,
        AnalysisPassKind.NARRATIVE,
        frag0_sha,
        decoded_frag0,
        v6_id,
        scope_key=frag0_scope_key,
    )

    # 1. Under V6, fresh fragment 2 returning conflicting candidate is STILL rejected.
    bad_fresh_frag2 = json.loads(narrative(('b1',)).content)
    bad_fresh_frag2['glossary_candidates'] = [
        {**conflicting_candidate, 'source_text': 'Fairweather', 'suggested_translation': 'Фэрвезер'}
    ]
    ac_v6_bad_fresh = scenario(
        uow,
        FakeLLMClient([FakeReply.of_payload(bad_fresh_frag2)]),
        context=ctx,
        max_fragment_blocks=1,
        name_translation_policy=policy,
        conditions_id=v6_id,
    )
    with pytest.raises(ResultValidationError, match='review_reasons'):
        await ac_v6_bad_fresh(COMMAND)

    # 2. Cached fragment passes ALWAYS enforce name policy regardless of old prompts version and self-heal to cache-miss.
    ac_v6_retry = scenario(
        uow,
        FakeLLMClient([FakeReply.of_payload(frag0_raw)]),
        context=ctx,
        max_fragment_blocks=1,
        name_translation_policy=policy,
        conditions_id=v6_id,
    )
    with pytest.raises(ResultValidationError, match='review_reasons'):
        await ac_v6_retry(COMMAND)

    # 3. Under V7 (prompts == 7), cached_frag 1 with conflicting candidate IS rejected and self-heals to cache-miss.
    v7_id = str(uuid4())
    v7_conditions = BookConditions(
        id=v7_id,
        book_id=BOOK_ID,
        revision=2,
        payload={
            'schema_version': 1,
            'versions': {'runtime': 1, 'context_builder': 5, 'validators': 4, 'schemas': 5, 'prompts': 7},
            'models': {'analysis': 'm'},
            'llm_parameters': {'model': 'm'},
            'route': {'provider': 'fake', 'base_url': ''},
        },
        created_at=datetime.now(UTC),
    )
    with uow.transaction() as tx:
        tx.analyses.delete_passes_for_book(BOOK_ID)
        tx.work.add_conditions(v7_conditions)
    v7_client = FakeLLMClient([FakeReply.of_payload(frag0_raw)])
    ac_v7 = scenario(
        uow,
        v7_client,
        context=ctx,
        max_fragment_blocks=1,
        name_translation_policy=policy,
        conditions_id=v7_id,
    )
    ac_v7._save_pass(
        COMMAND,
        AnalysisPassKind.NARRATIVE,
        frag0_sha,
        decoded_frag0,
        v7_id,
        scope_key=frag0_scope_key,
    )
    with pytest.raises(ResultValidationError, match='review_reasons'):
        await ac_v7(COMMAND)
    assert len(v7_client.requests) == 1


async def test_pedagogical_max_fragment_blocks_budget_and_balanced_split(stored_book, monkeypatch):
    """Pedagogical caps max_blocks at <= 150 (floor 45) with block_overhead=120 and max_weight=48_000."""
    _, uow, _ = stored_book
    blocks_161 = tuple(
        _block(
            i,
            f'“Keep walking along the gray stone path,” Allie told Nick quietly [{i + 1}].',
        )
        for i in range(161)
    )
    _store(uow, blocks_161)

    class AutoClient:
        def __init__(self):
            self.pedagogical_sizes = []

        async def generate(self, request):
            aliases = tuple(f'b{i}' for i in range(1, len(request.ordered_block_ids) + 1))
            if request.stage == NARRATIVE:
                reply = narrative(aliases)
            else:
                self.pedagogical_sizes.append(len(aliases))
                reply = pedagogical(aliases)
            return await FakeLLMClient([reply]).generate(request)

    ctx = builder('b2')
    ped_sha_max_blocks: list[int] = []
    original_ped_sha = ctx.pedagogical_input_sha256

    def spy_ped_sha(*args, **kwargs):
        ped_sha_max_blocks.append(kwargs.get('max_fragment_blocks', -1))
        return original_ped_sha(*args, **kwargs)

    monkeypatch.setattr(ctx, 'pedagogical_input_sha256', spy_ped_sha)

    client = AutoClient()
    ac_default = scenario(uow, client, context=ctx, max_fragment_blocks=160, max_output_tokens=32_768)
    assert ac_default._pedagogical_max_fragment_blocks() == 150
    assert scenario(uow, client, context=ctx, max_fragment_blocks=160, max_output_tokens=10_000)._pedagogical_max_fragment_blocks() == 47
    assert scenario(uow, client, context=ctx, max_fragment_blocks=160, max_output_tokens=8_000)._pedagogical_max_fragment_blocks() == 45
    assert scenario(uow, client, context=ctx, max_fragment_blocks=30, max_output_tokens=32_768)._pedagogical_max_fragment_blocks() == 30

    result = await ac_default(COMMAND)
    assert result.analysis.is_complete
    assert ped_sha_max_blocks == [150]
    assert client.pedagogical_sizes == [81, 80]

    # 50 longer blocks (~470 chars each): 50 * (470 + 120) = 29_500 <= 48_000 and ~23.5K <= 32_000 chars fits in 1 fragment.
    blocks_50_long = tuple(
        _block(
            i,
            f'Block {i + 1}: ' + ('The winding stone corridor echoed softly in the dim candlelight. ' * 7),
        )
        for i in range(50)
    )
    _store(uow, blocks_50_long)
    with uow.transaction() as tx:
        tx.analyses.delete_passes_for_book(BOOK_ID)
    client_50 = AutoClient()
    ac_50 = scenario(uow, client_50, context=ctx, max_fragment_blocks=160, max_output_tokens=32_768)
    result_50 = await ac_50(COMMAND)
    assert result_50.analysis.is_complete
    assert client_50.pedagogical_sizes == [50]


async def test_a2_analyze_chapter_lexical_help_channel_omits_byr(stored_book):
    """AnalyzeChapter passes byr_enabled=False for A2 content-plan-v3 so repair omits BYR in both staged and one-pass paths."""
    from analysis_fakes import analysis_reply

    _, uow, _ = stored_book
    client = FakeLLMClient([
        narrative(),
        pedagogical(
            summary=A2_SUMMARY,
            difficulties=[_vocab('b1', 'Holmes', 'd1', help_kind='lexical_hint')],
        ),
        pedagogical(summary=A2_SUMMARY),
    ])
    result = await scenario(uow, client, context=builder('a2'), attempts=2)(COMMAND)
    assert result.analysis.is_complete
    assert [r.stage for r in client.requests] == [NARRATIVE, PEDAGOGICAL, PEDAGOGICAL]
    repair = client.requests[2].repair_instructions[-1]
    assert 'GLOSSARY_ONLY' in repair
    assert 'BYR' not in repair

    _store(uow, (_block(0, _LONG_QUOTE),))
    one_pass_client = FakeLLMClient([
        analysis_reply(
            aliases=('b1',),
            treatment='TRANSLATE',
            chapter_summary=A2_SUMMARY,
            before_you_read=[],
            content_plan=dict(
                version=3,
                profile='content-plan-v3',
                before_you_read_evidence=[],
                context_facts=[],
                difficulties=[_vocab('b1', 'box', 'd1', help_kind='lexical_hint')],
            ),
        ),
        analysis_reply(
            aliases=('b1',),
            treatment='TRANSLATE',
            chapter_summary=A2_SUMMARY,
            before_you_read=[],
            content_plan=dict(
                version=3,
                profile='content-plan-v3',
                before_you_read_evidence=[],
                context_facts=[],
                difficulties=[],
            ),
        ),
    ])
    one_pass = AnalyzeChapter(
        unit_of_work=uow,
        llm_client=one_pass_client,
        language_detector=FakeLanguageDetector(),
        retry_policy=RetryPolicy(max_attempts=2),
        glossary_confidence_threshold=.8,
        context_builder=builder('a2'),
    )
    one_pass_result = await one_pass(COMMAND)
    assert one_pass_result.analysis.is_complete
    one_pass_repair = one_pass_client.requests[1].repair_instructions[-1]
    assert 'GLOSSARY_ONLY' in one_pass_repair
    assert 'BYR' not in one_pass_repair


async def test_staged_fragment_cache_cleared_on_narrative_and_pedagogical_merge_errors(stored_book):
    """Merge/chapter-validation errors clear fragment cache of the failing pass kind only."""
    import json
    from linguary.application.analysis_merge import AnalysisMergeError

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=(
            'The stranger stepped onto the quiet road.',
            'Then Voldemort appeared from the mist.',
        )
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    # 1. NARRATIVE merge/chapter validation failure (cross-fragment spoiler_name_leak):
    # Fragment 0 uses 'Voldemort' which is not in fragment 0's text (so fragment 0 passes locally),
    # while fragment 1 reveals 'Voldemort' — chapter-wide validation raises AnalysisMergeError
    # and MUST clear NARRATIVE fragment passes.
    frag0_nar = json.loads(narrative(('b1',)).content)
    frag0_nar['scenes'][0]['location'] = 'Quiet Road'
    frag0_nar['scenes'][0]['participants'] = ['Voldemort']
    frag1_nar = json.loads(narrative(('b1',)).content)
    frag1_nar['scenes'][0]['location'] = 'Dark Forest'
    frag1_nar['scenes'][0]['participants'] = ['Voldemort']
    frag1_nar['glossary_candidates'] = [
        dict(
            source_text='Voldemort',
            type='person',
            suggested_translation='Волдеморт',
            confidence=0.95,
            model_flagged_review=False,
            note='',
        )
    ]

    with pytest.raises(AnalysisMergeError) as nar_exc:
        await scenario(
            uow,
            FakeLLMClient([FakeReply.of_payload(frag0_nar), FakeReply.of_payload(frag1_nar)]),
            max_fragment_blocks=1,
        )(COMMAND)
    assert nar_exc.value.violation is not None
    assert nar_exc.value.violation.rule_code == 'spoiler_name_leak'
    with uow.transaction() as tx:
        remaining = tx.analyses.list_passes_for_section(BOOK_ID, COMMAND.section_id)
        assert remaining == ()

    # 2. PEDAGOGICAL chapter-wide failure inside _assemble_staged:
    # Whole-chapter NARRATIVE succeeds and is persisted (`scope_key == ''`).
    # Pedagogical fragments succeed locally and get cached in `analysis_pass_results`,
    # then `_assemble_staged` raises `AnalysisMergeError`.
    # PEDAGOGICAL fragment passes MUST be cleared, while whole-chapter NARRATIVE stays intact!
    clean_frag0 = json.loads(narrative(('b1',)).content)
    clean_frag0['scenes'][0]['location'] = 'Quiet Road'
    clean_frag0['scenes'][0]['participants'] = ['the stranger']
    clean_frag1 = json.loads(narrative(('b1',)).content)
    clean_frag1['scenes'][0]['location'] = 'Dark Forest'
    clean_frag1['scenes'][0]['participants'] = ['Voldemort']
    clean_frag1['glossary_candidates'] = frag1_nar['glossary_candidates']

    ped_frag0 = pedagogical(('b1',))
    ped_frag1 = pedagogical(('b1',))

    use_case = scenario(
        uow,
        FakeLLMClient([
            FakeReply.of_payload(clean_frag0),
            FakeReply.of_payload(clean_frag1),
            ped_frag0,
            ped_frag1,
        ]),
        max_fragment_blocks=1,
    )
    saw_cached_ped_fragments = False

    def _failing_assemble_staged(*args, **kwargs):
        nonlocal saw_cached_ped_fragments
        with uow.transaction() as tx:
            passes_before = tx.analyses.list_passes_for_section(BOOK_ID, COMMAND.section_id)
            saw_cached_ped_fragments = any(
                p.pass_kind is AnalysisPassKind.PEDAGOGICAL and bool(p.scope_key)
                for p in passes_before
            )
        raise AnalysisMergeError('assembled pedagogical chapter mismatch')

    use_case._assemble_staged = _failing_assemble_staged  # type: ignore[method-assign]

    with pytest.raises(AnalysisMergeError, match='assembled pedagogical chapter mismatch'):
        await use_case(COMMAND)

    assert saw_cached_ped_fragments is True
    with uow.transaction() as tx:
        passes = tx.analyses.list_passes_for_section(BOOK_ID, COMMAND.section_id)
        assert [(p.pass_kind, p.scope_key) for p in passes] == [
            (AnalysisPassKind.NARRATIVE, ''),
        ]


async def test_a2_vocab_known_names_allie_alias_from_note_and_context_facts(stored_book):
    """_a2_vocab_known_names_* extracts Latin proper-name aliases from PERSON/PLACE/ORG notes/descriptions and speaker/pronoun_referent context_facts."""
    import json
    from linguary.application.llm_dto import (
        GlossaryCandidateResponse,
        NarrativeAnalysisResponse,
        QuotedContextFactResponse,
        QuotedSourceAnchorResponse,
    )
    from linguary.application.use_cases.analyze_chapter import (
        _a2_vocab_known_names_from_glossary,
        _a2_vocab_known_names_with_narrative,
    )
    from linguary.domain import (
        ConceptType,
        GlossaryCandidate,
        TermConcept,
        TermStatus,
        TermVariant,
    )

    acc = (
        GlossaryCandidate(
            id='c1', analysis_id='a1', source_text='Alexandra', type=ConceptType.PERSON,
            suggested_translation='Александра', confidence=0.95, model_flagged_review=False,
            requires_review=False,
            note='Short form: Allie. She is fourteen.',
            description='Also known as Allie in Everlost.',
        ),
        GlossaryCandidate(
            id='c2', analysis_id='a1', source_text='skinjacker', type=ConceptType.TERM,
            suggested_translation='скинджекер', confidence=0.95, model_flagged_review=False,
            requires_review=False,
            note='See Phantom or Ghost.',
            description='Term for Shadow spirits.',
        ),
    )
    concepts = (
        TermConcept(
            id='t1', book_id=BOOK_ID, type=ConceptType.PERSON, canonical_source_text='Nicholas',
            status=TermStatus.APPROVED,
            variants=(TermVariant('t1', 'ru', 'Николас', TermStatus.APPROVED),),
            note='Обиходное имя Nick (Ник). The boy from Texas. Only Nick.',
        ),
        TermConcept(
            id='t2', book_id=BOOK_ID, type=ConceptType.FICTIONAL_CONCEPT, canonical_source_text='Afterlights',
            status=TermStatus.APPROVED,
            variants=(TermVariant('t2', 'ru', 'Послесветы', TermStatus.APPROVED),),
            note='Souls trapped in Limbo.',
        ),
    )

    from_glossary = _a2_vocab_known_names_from_glossary(acc, concepts, ())
    assert 'Alexandra' in from_glossary
    assert 'Allie' in from_glossary
    assert 'Everlost' in from_glossary
    assert 'Nicholas' in from_glossary
    assert 'Nick' in from_glossary
    assert 'Texas' in from_glossary
    # Stopwords and non-name types (TERM / FICTIONAL_CONCEPT) must be excluded.
    for excluded in ('Short', 'She', 'Also', 'The', 'Only', 'See', 'Phantom', 'Ghost', 'Shadow', 'Limbo', 'Souls'):
        assert excluded not in from_glossary, excluded

    nar = NarrativeAnalysisResponse(
        translation_instructions='Keep voice.',
        chapter_summary='Allie talks to Mikey.',
        glossary_candidates=(
            GlossaryCandidateResponse(
                source_text='Michael', type=ConceptType.PERSON, suggested_translation='Майкл',
                confidence=0.95, model_flagged_review=False,
                note='From chapter 1, called Mikey.',
                description='Name used by friends: Mikey.',
            ),
            GlossaryCandidateResponse(
                source_text='deadspot', type=ConceptType.TERM, suggested_translation='мёртвая точка',
                confidence=0.95, model_flagged_review=False,
                note='See Trapdoor.',
            ),
        ),
        context_facts=(
            QuotedContextFactResponse(
                id='f1', kind='speaker',
                anchors=(QuotedSourceAnchorResponse('b1', 'said Allie'),),
                subject_anchor=QuotedSourceAnchorResponse('b1', '“Hi.”'),
                value='Allie', certainty='explicit',
            ),
            QuotedContextFactResponse(
                id='f2', kind='pronoun_referent',
                anchors=(QuotedSourceAnchorResponse('b1', 'Lief'),),
                subject_anchor=QuotedSourceAnchorResponse('b1', 'he'),
                value='Lief', certainty='explicit',
            ),
            QuotedContextFactResponse(
                id='f3', kind='speaker',
                anchors=(QuotedSourceAnchorResponse('b1', 'the boy'),),
                subject_anchor=QuotedSourceAnchorResponse('b1', '“Wait.”'),
                value='the boy', certainty='inferred',
            ),
            QuotedContextFactResponse(
                id='f4', kind='gender',
                anchors=(QuotedSourceAnchorResponse('b1', 'he'),),
                subject_anchor=QuotedSourceAnchorResponse('b1', 'he'),
                value='Male', certainty='explicit',
            ),
        ),
    )
    with_nar = _a2_vocab_known_names_with_narrative(from_glossary, nar)
    assert 'Michael' in with_nar
    assert 'Mikey' in with_nar
    assert 'Lief' in with_nar
    assert 'From' not in with_nar
    assert 'Name' not in with_nar
    assert 'Trapdoor' not in with_nar
    assert 'the boy' not in with_nar
    assert 'Male' not in with_nar

    # End-to-end A2 staged check: concept 'Alexandra' with note 'Short: Allie' keeps 'Allie is here.' in READ_AS_IS.
    _, uow, _ = stored_book
    _store(uow, (_block(0, 'Allie is here.'),))
    with uow.transaction() as tx:
        tx.glossary.save(
            TermConcept(
                id='t-alex', book_id=BOOK_ID, type=ConceptType.PERSON,
                canonical_source_text='Alexandra', status=TermStatus.APPROVED,
                variants=(TermVariant('t-alex', 'ru', 'Александра', TermStatus.APPROVED),),
                note='Short: Allie.',
            )
        )
    nar_raw = json.loads(narrative(('b1',)).content)
    nar_raw['scenes'][0]['participants'] = ['Alexandra']
    ped_reply = pedagogical(
        ('b1',),
        summary='Alexandra was here.',
        treatment_plan=[dict(source_block_id='b1', treatment='READ_AS_IS')],
    )
    result = await scenario(
        uow,
        FakeLLMClient([FakeReply.of_payload(nar_raw), ped_reply]),
        context=builder('a2'),
    )(COMMAND)
    assert [i.treatment for i in result.analysis.treatment_plan.items] == [BlockTreatment.READ_AS_IS]


async def test_staged_narrative_merge_downgrades_cross_fragment_explicit_spoiler_fact_only(stored_book):
    """Cross-fragment spoiler_name_leak on explicit speaker fact downgrades only that fact and preserves fragment cache."""
    import json

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=(
            "The cloaked stranger muttered: ‘Wait in the shadows.’",
            "Holmes asked: ‘Who goes there?’",
            "Then Voldemort stepped out into the moonlight.",
        )
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    # 3 single-block fragments (max_fragment_blocks=1):
    # Fragment 0 ('Wait in the shadows.') has explicit speaker='Voldemort' (absent from frag 0's text -> passes locally).
    # Fragment 1 ('Who goes there?') has non-spoiler explicit speaker='Holmes'.
    # Fragment 2 reveals 'Voldemort' in text + glossary -> chapter merge hits cross-fragment spoiler_name_leak.
    frag0_nar = json.loads(narrative(('b1',)).content)
    frag0_nar['scenes'][0]['location'] = 'Quiet Road'
    frag0_nar['scenes'][0]['participants'] = ['the stranger']
    frag0_nar['context_facts'] = [
        dict(
            kind='speaker',
            anchors=[dict(block_id='b1', quote="‘Wait in the shadows.’")],
            subject_anchor=dict(block_id='b1', quote="‘Wait in the shadows.’"),
            value='Voldemort',
            certainty='explicit',
        ),
    ]

    frag1_nar = json.loads(narrative(('b1',)).content)
    frag1_nar['scenes'][0]['location'] = 'Quiet Road'
    frag1_nar['scenes'][0]['participants'] = ['Holmes']
    frag1_nar['context_facts'] = [
        dict(
            kind='speaker',
            anchors=[dict(block_id='b1', quote="‘Who goes there?’")],
            subject_anchor=dict(block_id='b1', quote="‘Who goes there?’"),
            value='Holmes',
            certainty='explicit',
        ),
    ]

    frag2_nar = json.loads(narrative(('b1',)).content)
    frag2_nar['scenes'][0]['location'] = 'Dark Forest'
    frag2_nar['scenes'][0]['participants'] = ['Voldemort']
    frag2_nar['glossary_candidates'] = [
        dict(
            source_text='Voldemort',
            type='person',
            suggested_translation='Волдеморт',
            confidence=0.95,
            model_flagged_review=False,
            note='',
        )
    ]

    use_case = scenario(
        uow,
        FakeLLMClient([
            FakeReply.of_payload(frag0_nar),
            FakeReply.of_payload(frag1_nar),
            FakeReply.of_payload(frag2_nar),
            pedagogical(('b1',)),
            pedagogical(('b1',)),
            pedagogical(('b1',)),
        ]),
        max_fragment_blocks=1,
    )
    clear_calls: list[AnalysisPassKind] = []
    original_clear = use_case._clear_fragment_passes

    def _recording_clear(book_id, section_id, pass_kind):
        clear_calls.append(pass_kind)
        return original_clear(book_id, section_id, pass_kind)

    use_case._clear_fragment_passes = _recording_clear  # type: ignore[method-assign]
    result = await use_case(COMMAND)

    assert clear_calls == []
    b0_id, b1_id, _b2_id = (b.id for b in section.blocks)
    by_block = {
        fact.subject_anchor.block_id: (fact.value, fact.certainty)
        for fact in result.analysis.content_plan.context_facts
    }
    assert by_block == {
        b0_id: ('Voldemort', 'inferred'),
        b1_id: ('Holmes', 'explicit'),
    }

    # Saved narrative pass has the downgraded certainty (and _clear_fragment_passes was never triggered).
    with uow.transaction() as tx:
        whole_nar = tx.analyses.get_pass(BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE)
        assert whole_nar is not None
        saved_by_block = {
            item['subject_anchor']['block_id']: (item['value'], item['certainty'])
            for item in whole_nar.payload['response']['context_facts']
        }
        assert saved_by_block == {
            b0_id: ('Voldemort', 'inferred'),
            b1_id: ('Holmes', 'explicit'),
        }

    # Re-running AnalyzeChapter reuses the saved downgraded narrative with 0 LLM calls.
    cached = await scenario(uow, FakeLLMClient(), max_fragment_blocks=1)(COMMAND)
    assert cached.attempts == 0
    assert {
        fact.subject_anchor.block_id: (fact.value, fact.certainty)
        for fact in cached.analysis.content_plan.context_facts
    } == {
        b0_id: ('Voldemort', 'inferred'),
        b1_id: ('Holmes', 'explicit'),
    }


async def test_staged_narrative_merge_still_fails_and_clears_cache_for_scene_participant_spoiler(stored_book):
    """If scenes[].participants also contains a spoiler, downgrading explicit facts does not hide it and cache is cleared."""
    import json
    from linguary.application.analysis_merge import AnalysisMergeError

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=(
            "The cloaked stranger muttered: ‘Wait in the shadows.’",
            "Then Voldemort stepped out into the moonlight.",
        )
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    frag0_nar = json.loads(narrative(('b1',)).content)
    frag0_nar['scenes'][0]['location'] = 'Quiet Road'
    frag0_nar['scenes'][0]['participants'] = ['Voldemort']
    frag0_nar['context_facts'] = [
        dict(
            kind='speaker',
            anchors=[dict(block_id='b1', quote="‘Wait in the shadows.’")],
            subject_anchor=dict(block_id='b1', quote="‘Wait in the shadows.’"),
            value='Voldemort',
            certainty='explicit',
        ),
    ]

    frag1_nar = json.loads(narrative(('b1',)).content)
    frag1_nar['scenes'][0]['location'] = 'Dark Forest'
    frag1_nar['scenes'][0]['participants'] = ['Voldemort']
    frag1_nar['glossary_candidates'] = [
        dict(
            source_text='Voldemort',
            type='person',
            suggested_translation='Волдеморт',
            confidence=0.95,
            model_flagged_review=False,
            note='',
        )
    ]

    with pytest.raises(AnalysisMergeError) as exc:
        await scenario(
            uow,
            FakeLLMClient([FakeReply.of_payload(frag0_nar), FakeReply.of_payload(frag1_nar)]),
            max_fragment_blocks=1,
        )(COMMAND)
    assert exc.value.violation is not None
    assert exc.value.violation.rule_code == 'spoiler_name_leak'
    with uow.transaction() as tx:
        assert tx.analyses.list_passes_for_section(BOOK_ID, COMMAND.section_id) == ()


@pytest.mark.parametrize('cap_stage', [NARRATIVE, PEDAGOGICAL])
async def test_staged_context_capacity_error_splits_fragment_and_preserves_usage(stored_book, cap_stage):
    """WP2: LLMContextCapacityError (no .usage attr) splits >1-block fragment cleanly and preserves accumulated usage."""
    from linguary.application.ports.llm import LLMContextCapacityError
    from linguary.domain import TokenUsage

    _, uow, _ = stored_book
    section = make_analysis_section(texts=tuple(f'Holmes opens door {n}.' for n in range(4)))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    cap_error = LLMContextCapacityError('prompt exceeds context limit')
    assert not hasattr(cap_error, 'usage')

    # Fail attempt 1 with a validation error (carrying usage), then hit capacity error on attempt 2,
    # verifying accumulated usage from attempt 1 survives the split.
    bad_nar = replace(narrative(('b1', 'b2', 'b3', 'b4'), scenes=False), usage=TokenUsage(100, 20))
    ok_nar_half = replace(narrative(('b1', 'b2')), usage=TokenUsage(50, 10))
    ok_nar_full = replace(narrative(('b1', 'b2', 'b3', 'b4')), usage=TokenUsage(80, 15))
    bad_ped = replace(pedagogical(aliases=()), usage=TokenUsage(100, 20))
    ok_ped_half = replace(pedagogical(('b1', 'b2')), usage=TokenUsage(50, 10))
    ok_ped_full = replace(pedagogical(('b1', 'b2', 'b3', 'b4')), usage=TokenUsage(80, 15))

    if cap_stage == NARRATIVE:
        replies = [bad_nar, cap_error, ok_nar_half, ok_nar_half, ok_ped_full]
    else:
        replies = [ok_nar_full, bad_ped, cap_error, ok_ped_half, ok_ped_half]

    client = FakeLLMClient(replies)
    result = await scenario(uow, client, attempts=3)(COMMAND)
    assert result.attempts == 5
    assert result.usage == TokenUsage(100 + 50 + 50 + 80, 20 + 10 + 10 + 15)
    assert result.analysis.is_complete
    assert len(result.analysis.scenes) == 1


async def test_staged_context_capacity_error_raises_on_single_block_fragment(stored_book):
    """WP2: LLMContextCapacityError on a 1-block fragment propagates cleanly without retry."""
    from linguary.application.ports.llm import LLMContextCapacityError

    _, uow, _ = stored_book
    client = FakeLLMClient([LLMContextCapacityError('still too large')])
    with pytest.raises(LLMContextCapacityError, match='still too large'):
        await scenario(uow, client, attempts=3)(COMMAND)
    assert len(client.requests) == 1


async def test_staged_repair_omits_oversized_assistant_response_for_format_and_local_validation_errors(stored_book):
    """WP2: 40KB error.raw_content is omitted from repair_turns while keeping RETRY_WITH_REPAIR; local scope clears is_local_turn."""
    _, uow, _ = stored_book
    huge_raw = '{"bad": "' + ('x' * 40_000) + '"}'

    # 1. LLMResponseFormatError with 40KB raw_content -> RETRY_WITH_REPAIR with schema message, assistant_response=None.
    format_err = LLMResponseFormatError('поле scenes отсутствует', raw_content=huge_raw)
    client_fmt = FakeLLMClient([format_err, narrative(), pedagogical()])
    result_fmt = await scenario(uow, client_fmt, attempts=2)(COMMAND)
    assert result_fmt.analysis.is_complete
    retry_req_fmt = client_fmt.requests[1]
    assert retry_req_fmt.repair_instructions
    assert 'поле scenes отсутствует' in retry_req_fmt.repair_instructions[0]
    assert retry_req_fmt.repair_turns == ((None, retry_req_fmt.repair_instructions[0]),)
    assert huge_raw not in str(retry_req_fmt.repair_turns)

    # 2. ResultValidationError with scope='local' and >20KB response raw_content -> assistant_response=None and no local-turn phrasing.
    section = make_analysis_section(texts=('Holmes opens door one.', 'Watson follows.'))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))
    bad_local_payload = {
        'translation_instructions': 'Инструкция ' + ('а' * 25_000),
        'chapter_summary': 'Holmes opens door.',
        'glossary_candidates': [],
        'context_facts': [],
        'scenes': [
            {
                'start_block_id': 'b1',
                'end_block_id': 'b1',  # missing b2 -> local coverage error
                'summary': 'Scene 1',
                'location': 'Baker Street',
                'participants': ['Holmes'],
                'visual_facts': [],
                'visual_assumptions': [],
            }
        ],
    }
    bad_reply = FakeReply.of_payload(bad_local_payload)
    assert len(bad_reply.content.encode('utf-8')) > 20_000
    client_val = FakeLLMClient([bad_reply, narrative(('b1', 'b2')), pedagogical(('b1', 'b2'))])
    result_val = await scenario(uow, client_val, attempts=2)(COMMAND)
    assert result_val.analysis.is_complete
    retry_req_val = client_val.requests[1]
    assert retry_req_val.repair_instructions
    assert retry_req_val.repair_turns == ((None, retry_req_val.repair_instructions[0]),)
    # Because raw_content=None was passed into RetryPolicy.decide, is_local_turn is False (no reference to previous assistant turn).
    assert 'исправь только' not in retry_req_val.repair_instructions[0].lower()


async def test_staged_narrative_findings_dedupes_instructions_and_caps_bytes_and_visual_facts(stored_book):
    """WP2: findings.instructions deduplicates repeated lines, caps at <=4000 UTF-8 bytes, and keeps <=8 latest visual_facts."""
    import json

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=(
            'Holmes opens door 1 with lantern.',
            'Holmes opens door 2 with hat.',
            'Holmes opens door 3 with coat.',
        )
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    repeated_instr = '\n'.join(f'Правило стиля {i}: ' + ('текст ' * 35) for i in range(25))
    many_visual_facts = [
        {
            'anchor': {'block_id': 'b1', 'quote': 'Holmes'},
            'subject': f'Subject{i}',
            'detail': f'Detail{i}',
        }
        for i in range(12)
    ]
    frag0 = json.loads(narrative(('b1',)).content)
    frag0['translation_instructions'] = repeated_instr
    frag0['scenes'][0]['visual_facts'] = many_visual_facts

    frag1 = json.loads(narrative(('b1',)).content)
    frag1['translation_instructions'] = repeated_instr
    frag1['scenes'][0]['visual_facts'] = many_visual_facts

    frag2 = json.loads(narrative(('b1',)).content)

    client = FakeLLMClient([
        FakeReply.of_payload(frag0),
        FakeReply.of_payload(frag1),
        FakeReply.of_payload(frag2),
        pedagogical(('b1',)),
        pedagogical(('b1',)),
        pedagogical(('b1',)),
    ])
    result = await scenario(uow, client, max_fragment_blocks=1)(COMMAND)
    assert result.analysis.is_complete

    third_input = client.requests[2].input_text
    instr_block = third_input.split('Указания: ')[1].split('\nВыражения:')[0]
    assert len(instr_block.encode('utf-8')) <= 4_000
    assert 'Последняя сцена: {' in instr_block
    scene_json = json.loads(instr_block.split('Последняя сцена: ')[1])
    assert len(scene_json['visual_facts']) == 8
    assert [f['subject'] for f in scene_json['visual_facts']] == [f'Subject{i}' for i in range(4, 12)]


async def test_staged_pedagogical_rejection_logs_aliases_not_uuids(stored_book, monkeypatch):
    """WP3.1: record_rejection and repair prompt receive `bN` aliases (batched) and zero raw UUIDs."""
    import json
    from linguary.application.use_cases import analyze_chapter as ac_mod

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=('Short block one.', 'Short block two.')
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    bad_ped = json.loads(pedagogical(('b1', 'b2')).content)
    bad_ped['treatment_plan'] = [
        dict(source_block_id='b1', treatment='READ_AS_IS', segments=[dict(index=1, treatment='TRANSLATE')]),
        dict(source_block_id='b2', treatment='READ_AS_IS', segments=[dict(index=1, treatment='TRANSLATE')]),
    ]
    recorded: list[Exception] = []
    monkeypatch.setattr(ac_mod, 'record_rejection', lambda _uow, _resp, err: recorded.append(err))

    client = FakeLLMClient([
        narrative(('b1', 'b2')),
        FakeReply.of_payload(bad_ped),
        pedagogical(('b1', 'b2')),
    ])
    result = await scenario(uow, client, attempts=2)(COMMAND)
    assert result.analysis.is_complete
    assert len(recorded) == 1
    rejected_err = recorded[0]
    assert 'b1' in str(rejected_err) and 'b2' in str(rejected_err)
    assert getattr(rejected_err, 'violation', None) is not None
    assert rejected_err.violation.block_ids == ('b1', 'b2')
    assert 'b1' in rejected_err.violation.safe_message and 'b2' in rejected_err.violation.safe_message
    repair_prompt = client.requests[2].repair_instructions[-1]
    assert 'b1' in repair_prompt and 'b2' in repair_prompt
    for block in section.blocks:
        assert block.id not in str(rejected_err)
        assert block.id not in rejected_err.violation.safe_message
        assert block.id not in repair_prompt


async def test_staged_narrative_heading_and_section_title_in_fragment_known_names(stored_book):
    """WP3.2: section.title and prior BlockType.HEADING texts enter fragment_known_names without downgrading explicit facts."""
    import json
    from linguary.domain import BlockType, DocumentBlock, DocumentSection, SourceReference, SupportStatus

    _, uow, _ = stored_book
    blocks = (
        DocumentBlock.create(
            document_id=BOOK_ID,
            section_id=COMMAND.section_id,
            type=BlockType.HEADING,
            order=0,
            text='Professor McGonagall',
            source_reference=SourceReference('ch7.xhtml', '/body/h2[1]'),
            support_status=SupportStatus.SUPPORTED,
        ),
        DocumentBlock.create(
            document_id=BOOK_ID,
            section_id=COMMAND.section_id,
            type=BlockType.PARAGRAPH,
            order=1,
            text='‘Stay calm,’ she said softly. ‘It knows everything.’',
            source_reference=SourceReference('ch7.xhtml', '/body/p[1]'),
            support_status=SupportStatus.SUPPORTED,
        ),
        DocumentBlock.create(
            document_id=BOOK_ID,
            section_id=COMMAND.section_id,
            type=BlockType.PARAGRAPH,
            order=2,
            text='Professor McGonagall placed the Sorting Hat on the stool.',
            source_reference=SourceReference('ch7.xhtml', '/body/p[2]'),
            support_status=SupportStatus.SUPPORTED,
        ),
    )
    filler = DocumentBlock.create(
        document_id=BOOK_ID,
        section_id=COMMAND.section_id,
        type=BlockType.PARAGRAPH,
        order=1,
        text='The Great Hall grew quiet.',
        source_reference=SourceReference('ch7.xhtml', '/body/p[0]'),
        support_status=SupportStatus.SUPPORTED,
    )
    section4 = DocumentSection(
        id=COMMAND.section_id,
        document_id=BOOK_ID,
        title='Chapter 7: The Sorting Hat',
        order=0,
        source_resource_path='ch7.xhtml',
        blocks=(blocks[0], filler, replace(blocks[1], order=2), replace(blocks[2], order=3)),
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section4,)))

    frag0_2 = json.loads(narrative(('b1', 'b2')).content)
    frag0_2['scenes'][0]['participants'] = ['Professor McGonagall']

    frag1 = json.loads(narrative(('b1', 'b2')).content)
    frag1['scenes'][0]['participants'] = ['Professor McGonagall', 'Sorting Hat']
    frag1['context_facts'] = [
        dict(
            kind='speaker',
            anchors=[dict(block_id='b1', quote='she said')],
            subject_anchor=dict(block_id='b1', quote='‘Stay calm,’'),
            value='Professor McGonagall',
            certainty='explicit',
        ),
        dict(
            kind='pronoun_referent',
            anchors=[dict(block_id='b1', quote='It knows everything.')],
            subject_anchor=dict(block_id='b1', quote='It'),
            value='Sorting Hat',
            certainty='explicit',
        ),
    ]

    client = FakeLLMClient([
        FakeReply.of_payload(frag0_2),
        FakeReply.of_payload(frag1),
        pedagogical(('b1', 'b2')),
        pedagogical(('b1', 'b2')),
    ])
    result = await scenario(uow, client, max_fragment_blocks=2)(COMMAND)
    assert result.analysis.is_complete
    certainties = {f.value: f.certainty for f in result.analysis.content_plan.context_facts}
    assert certainties['Professor McGonagall'] == 'explicit'
    assert certainties['Sorting Hat'] == 'explicit'


async def test_staged_narrative_fragment_downgrade_persists_in_cache_and_from_cache(stored_book):
    """WP3.2: Per-fragment explicit->inferred downgrade persists downgraded payload in analysis_pass_results and works on from_cache=True."""
    import json
    from linguary.application.analysis_pass_cache import decode_pass

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=(
            "The cloaked stranger muttered: ‘Wait in the shadows.’",
            "Then Voldemort stepped into the light.",
            "Holmes stood ready by the door.",
            "Watson checked the hallway.",
        )
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    # Fragment 0 (b1, b2): explicit speaker='Voldemort' on b1 before Voldemort appears in b2.
    # Per-fragment validation must downgrade to inferred AND persist inferred into fragment cache!
    frag0_nar = json.loads(narrative(('b1', 'b2')).content)
    frag0_nar['scenes'][0]['location'] = 'Quiet Road'
    frag0_nar['scenes'][0]['participants'] = ['the stranger', 'Voldemort']
    frag0_nar['context_facts'] = [
        dict(
            kind='speaker',
            anchors=[dict(block_id='b1', quote="‘Wait in the shadows.’")],
            subject_anchor=dict(block_id='b1', quote="‘Wait in the shadows.’"),
            value='Voldemort',
            certainty='explicit',
        ),
    ]
    frag0_nar['glossary_candidates'] = [
        dict(
            source_text='Voldemort',
            type='person',
            suggested_translation='Волдеморт',
            confidence=0.95,
            model_flagged_review=False,
            note='',
        )
    ]

    # Fail fragment 1 on first run so fragment 0 stays in analysis_pass_results for inspection.
    with pytest.raises(RuntimeError, match='transient frag1 boom'):
        await scenario(
            uow,
            FakeLLMClient([FakeReply.of_payload(frag0_nar), RuntimeError('transient frag1 boom')]),
            max_fragment_blocks=2,
        )(COMMAND)

    frag0_scope = f'{section.blocks[0].id}:{section.blocks[1].id}'
    with uow.transaction() as tx:
        cached_frag0 = tx.analyses.get_pass(
            BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE, scope_key=frag0_scope
        )
        assert cached_frag0 is not None
        assert cached_frag0.payload['response']['context_facts'][0]['certainty'] == 'inferred'

    # Second run reuses cached fragment 0 (0 LLM calls for frag0) and completes cleanly!
    frag1_nar = json.loads(narrative(('b1', 'b2')).content)
    frag1_nar['scenes'][0]['location'] = 'Hallway'
    frag1_nar['scenes'][0]['participants'] = ['Holmes', 'Watson']
    retry_client = FakeLLMClient([
        FakeReply.of_payload(frag1_nar),
        pedagogical(('b1', 'b2')),
        pedagogical(('b1', 'b2')),
    ])
    result = await scenario(uow, retry_client, max_fragment_blocks=2)(COMMAND)
    assert result.analysis.is_complete
    assert len(retry_client.requests) == 3  # frag0 reused from cache!
    b0_facts = [
        f for f in result.analysis.content_plan.context_facts if f.subject_anchor.block_id == section.blocks[0].id
    ]
    assert len(b0_facts) == 1
    assert b0_facts[0].certainty == 'inferred'

    # Also verify legacy un-downgraded cached fragment (from_cache=True) downgrades into parts without LLM call.
    import copy
    from linguary.domain.book_conditions import thaw

    with uow.transaction() as tx:
        tx.analyses.delete_passes_for_book(BOOK_ID)
    legacy_ac = scenario(
        uow,
        FakeLLMClient([
            FakeReply.of_payload(frag1_nar),
            pedagogical(('b1', 'b2')),
            pedagogical(('b1', 'b2')),
        ]),
        max_fragment_blocks=2,
    )
    legacy_payload = copy.deepcopy(thaw(cached_frag0.payload))
    legacy_payload['response']['context_facts'][0]['certainty'] = 'explicit'
    legacy_decoded = decode_pass(legacy_payload, pass_kind=AnalysisPassKind.NARRATIVE)
    legacy_ac._save_pass(
        COMMAND,
        AnalysisPassKind.NARRATIVE,
        cached_frag0.input_sha256,
        legacy_decoded,
        None,
        scope_key=frag0_scope,
        input_suggestions=(),
    )
    legacy_res = await legacy_ac(COMMAND)
    assert legacy_res.analysis.is_complete
    legacy_b0_facts = [
        f for f in legacy_res.analysis.content_plan.context_facts if f.subject_anchor.block_id == section.blocks[0].id
    ]
    assert legacy_b0_facts[0].certainty == 'inferred'


async def test_staged_chapter_level_downgrade_preserves_known_names(stored_book):
    """WP3.2: Chapter-level _downgrade_spoiler_explicit_facts receives known_names and keeps known characters explicit."""
    import json
    from linguary.domain import ChapterAnalysis, ConceptType, GlossaryCandidate, TreatmentPlan

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=(
            "‘Give it here!’ he yelled. ‘Stay back!’ the stranger hissed.",
            "Dudley ran as Voldemort stepped out.",
        )
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    # Seed prior chapter analysis with known character Dudley.
    prior_section = make_analysis_section(section_id='sec-0', order=0, texts=('Dudley lived on Privet Drive.',))
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((prior_section, replace(section, order=1))))
        prior_analysis = ChapterAnalysis.create(
            id='an-0',
            section_id='sec-0',
            treatment_plan=TreatmentPlan.of_treatments('sec-0', ((prior_section.blocks[0].id, BlockTreatment.READ_AS_IS),)),
            translation_instructions='Keep tone.',
            chapter_summary='Dudley lived on Privet Drive.',
            expected_block_ids=(prior_section.blocks[0].id,),
            glossary_candidates=(
                GlossaryCandidate(
                    id='gc-dudley',
                    analysis_id='an-0',
                    source_text='Dudley',
                    type=ConceptType.PERSON,
                    suggested_translation='Дадли',
                    confidence=0.95,
                    model_flagged_review=False,
                    requires_review=False,
                ),
            ),
        )
        tx.analyses.save(BOOK_ID, prior_analysis)

    frag0_nar = json.loads(narrative(('b1',)).content)
    frag0_nar['scenes'][0]['participants'] = ['Dudley', 'the stranger']
    frag0_nar['context_facts'] = [
        dict(
            kind='speaker',
            anchors=[dict(block_id='b1', quote='he yelled')],
            subject_anchor=dict(block_id='b1', quote='‘Give it here!’'),
            value='Dudley',
            certainty='explicit',
        ),
        dict(
            kind='speaker',
            anchors=[dict(block_id='b1', quote='the stranger hissed')],
            subject_anchor=dict(block_id='b1', quote='‘Stay back!’'),
            value='Voldemort',
            certainty='explicit',
        ),
    ]
    frag1_nar = json.loads(narrative(('b1',)).content)
    frag1_nar['scenes'][0]['participants'] = ['Dudley', 'Voldemort']
    frag1_nar['glossary_candidates'] = [
        dict(
            source_text='Voldemort',
            type='person',
            suggested_translation='Волдеморт',
            confidence=0.95,
            model_flagged_review=False,
            note='',
        )
    ]

    result = await scenario(
        uow,
        FakeLLMClient([
            FakeReply.of_payload(frag0_nar),
            FakeReply.of_payload(frag1_nar),
            pedagogical(('b1',)),
            pedagogical(('b1',)),
        ]),
        max_fragment_blocks=1,
    )(COMMAND)
    assert result.analysis.is_complete
    by_value = {f.value: f.certainty for f in result.analysis.content_plan.context_facts}
    assert by_value == {'Dudley': 'explicit', 'Voldemort': 'inferred'}


async def test_staged_corrupted_or_invalid_fragment_cache_self_heals_to_cache_miss(stored_book):
    """WP3.3: Corrupted checksum or invalid cached fragment clears fragment cache and regenerates cleanly via LLM."""
    import json
    from linguary.application.analysis_pass_cache import decode_pass
    from linguary.domain import AnalysisPassResult

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=(
            "The stranger whispered in the dark.",
            "Then Voldemort appeared in the doorway.",
        )
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    # First run caches fragment 0, then fails on fragment 1 so we get exact frag0 input_sha256.
    clean_frag0 = json.loads(narrative(('b1',)).content)
    clean_frag0['scenes'][0]['participants'] = ['the stranger']
    clean_frag1 = json.loads(narrative(('b1',)).content)
    clean_frag1['scenes'][0]['participants'] = ['Voldemort']

    with pytest.raises(RuntimeError):
        await scenario(
            uow,
            FakeLLMClient([FakeReply.of_payload(clean_frag0), RuntimeError('stop after frag0')]),
            max_fragment_blocks=1,
        )(COMMAND)

    frag0_scope = f'{section.blocks[0].id}:{section.blocks[0].id}'
    with uow.transaction() as tx:
        saved_frag0 = tx.analyses.get_pass(
            BOOK_ID, COMMAND.section_id, AnalysisPassKind.NARRATIVE, scope_key=frag0_scope
        )
        assert saved_frag0 is not None
        # Case A: corrupt output_sha256 -> _cached_pass raises AnalyzeChapterError -> self-heals to cache-miss.
        tx.analyses.save_pass(
            AnalysisPassResult(
                id=saved_frag0.id,
                book_id=saved_frag0.book_id,
                section_id=saved_frag0.section_id,
                pass_kind=saved_frag0.pass_kind,
                scope_key=saved_frag0.scope_key,
                input_sha256=saved_frag0.input_sha256,
                output_sha256='0' * 64,
                conditions_id=saved_frag0.conditions_id,
                attempt_id=saved_frag0.attempt_id,
                payload=saved_frag0.payload,
            )
        )

    client_corrupt = FakeLLMClient([
        FakeReply.of_payload(clean_frag0),
        FakeReply.of_payload(clean_frag1),
        pedagogical(('b1',)),
        pedagogical(('b1',)),
    ])
    res_corrupt = await scenario(uow, client_corrupt, max_fragment_blocks=1)(COMMAND)
    assert res_corrupt.analysis.is_complete
    assert len(client_corrupt.requests) == 4  # corrupted frag0 regenerated!

    # Case B: valid checksum cached fragment that fails validate(..., from_cache=True) -> self-heals to cache-miss.
    with uow.transaction() as tx:
        tx.analyses.delete_passes_for_book(BOOK_ID)
    bad_cached_frag0 = json.loads(narrative(('b1',)).content)
    bad_cached_frag0['scenes'] = []  # invalid: missing scene coverage -> fails validate(from_cache=True)
    bad_decoded = decode_pass({'schema_version': 1, 'response': bad_cached_frag0}, pass_kind=AnalysisPassKind.NARRATIVE)

    client_invalid = FakeLLMClient([
        FakeReply.of_payload(clean_frag0),
        FakeReply.of_payload(clean_frag1),
        pedagogical(('b1',)),
        pedagogical(('b1',)),
    ])
    ac_invalid = scenario(uow, client_invalid, max_fragment_blocks=1)
    ac_invalid._save_pass(
        COMMAND,
        AnalysisPassKind.NARRATIVE,
        saved_frag0.input_sha256,
        bad_decoded,
        None,
        scope_key=frag0_scope,
        input_suggestions=(),
    )
    res_invalid = await ac_invalid(COMMAND)
    assert res_invalid.analysis.is_complete
    assert len(client_invalid.requests) == 4  # invalid cached frag0 cleared & regenerated!


async def test_staged_incremental_pedagogical_merge_failure_clears_fragment_cache(stored_book, monkeypatch):
    """WP3.3: Incremental merge_chapter_analysis failure in PEDAGOGICAL clears fragment passes while keeping whole-chapter NARRATIVE."""
    from linguary.application.analysis_merge import AnalysisMergeError
    from linguary.application.use_cases import analyze_chapter as ac_mod

    _, uow, _ = stored_book
    section = make_analysis_section(
        texts=('Holmes opened the door.', 'Watson entered the room.')
    )
    with uow.transaction() as tx:
        tx.documents.save(make_analysis_document((section,)))

    def _always_fail_merge(*_args, **_kwargs):
        raise AnalysisMergeError('incremental pedagogical conflict')

    monkeypatch.setattr(ac_mod, 'merge_chapter_analysis', _always_fail_merge)

    client = FakeLLMClient([
        narrative(('b1',)),
        narrative(('b1',)),
        pedagogical(('b1',)),  # frag0 succeeds and gets cached!
        pedagogical(('b1',)),  # frag1 hits incremental merge failure and exhausts attempts=1
    ])
    with pytest.raises(ResultValidationError, match='incremental pedagogical conflict'):
        await scenario(uow, client, max_fragment_blocks=1, attempts=1)(COMMAND)

    with uow.transaction() as tx:
        passes = tx.analyses.list_passes_for_section(BOOK_ID, COMMAND.section_id)
        # Whole-chapter NARRATIVE is preserved; PEDAGOGICAL fragment passes are cleared!
        assert [(p.pass_kind, p.scope_key) for p in passes] == [
            (AnalysisPassKind.NARRATIVE, ''),
        ]


async def test_analyze_chapter_logs_effective_language_notes_limit(stored_book, caplog):
    """WP4: AnalyzeChapter logs effective_language_notes_limit (scaled from base language_notes_per_chapter)."""
    import logging
    from linguary.domain import LLMCallStage

    _, uow, _ = stored_book
    blocks = tuple(_block(i, f'Sentence number {i} in a long chapter.') for i in range(60))
    _store(uow, blocks)

    class DynamicStagedClient:
        async def generate(self, request):
            count = len(request.ordered_block_ids)
            aliases = _aliases(count)
            if request.stage is LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE:
                reply = narrative(aliases)
            else:
                reply = pedagogical(aliases, summary=A2_SUMMARY)
            return await FakeLLMClient([reply]).generate(request)

    with caplog.at_level(logging.INFO, logger='linguary.application.use_cases.analyze_chapter'):
        await scenario(uow, DynamicStagedClient(), context=builder('a2'), max_fragment_blocks=100)(COMMAND)

    assert any(
        'base_language_notes_per_chapter=8' in rec.message
        and 'effective_language_notes_limit=9' in rec.message
        for rec in caplog.records
    )


def _setup_three_chapter_db(tmp_path, db_name: str = 'pipeline.db'):
    from linguary.adapters.runtime.task_queue import SqliteTaskQueue

    engine = create_database_engine(tmp_path / db_name)
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    queue = SqliteTaskQueue.for_engine(engine)
    sections = (
        make_analysis_section(
            section_id='section-1',
            title='Chapter 1',
            order=0,
            texts=('Holmes noticed an uncanny shadow near the door.',),
        ),
        make_analysis_section(
            section_id='section-2',
            title='Chapter 2',
            order=1,
            texts=('Watson inspected the lantern beside the staircase.',),
        ),
        make_analysis_section(
            section_id='section-3',
            title='Chapter 3',
            order=2,
            texts=('They reached the bridge before midnight.',),
        ),
    )
    document = make_analysis_document(sections)
    with uow.transaction() as tx:
        tx.books.add(make_book_record())
        tx.documents.save(document)
    return engine, uow, queue, document


async def _drain_sqlite_queue(runner, queue, *, workers: int = 2) -> None:
    import asyncio

    idle_streak = 0
    lock = asyncio.Lock()

    async def _worker() -> None:
        nonlocal idle_streak
        while True:
            task = await runner.run_next()
            if task is not None:
                async with lock:
                    idle_streak = 0
                continue
            running = await queue.list_running()
            if running:
                await asyncio.sleep(0.01)
                continue
            async with lock:
                idle_streak += 1
                if idle_streak >= workers * 3:
                    return
            await asyncio.sleep(0.01)

    await asyncio.gather(*(_worker() for _ in range(workers)))


async def test_wp4_pipeline_overlaps_narrative_n1_with_pedagogical_n_and_gates_pedagogical_n1(
    tmp_path,
):
    """Depth-2 pipeline overlaps narrative(2) with pedagogical(1) while gating pedagogical(2) on ChapterAnalysis(1)."""
    import asyncio
    from linguary.application.task_runner import TaskRunner
    from linguary.application.use_cases.analyze_chapter import ChapterAnalysisSequence
    from linguary.domain import BookStatus, TaskType

    engine, uow, queue, _ = _setup_three_chapter_db(tmp_path, 'pipeline_overlap.db')
    ref_engine, ref_uow, ref_queue, _ = _setup_three_chapter_db(tmp_path, 'pipeline_ref.db')
    try:
        ped1_entered = asyncio.Event()
        narr2_completed = asyncio.Event()
        ped2_started_before_ch1_saved: list[bool] = []
        pedagogical_inputs: dict[str, str] = {}
        active_llm = 0
        max_active_llm = 0

        def _reply_for(request):
            if request.stage is NARRATIVE:
                return narrative(('b1',))
            if request.scope_id == 'section-1':
                return pedagogical(
                    ('b1',),
                    treatment_plan=[dict(source_block_id='b1', treatment='GLOSSARY_ONLY')],
                    difficulties=[_vocab('b1', 'uncanny', 'd1', help_kind='lexical_hint')],
                )
            return pedagogical(('b1',))

        class BarrierClient:
            async def generate(self, request):
                nonlocal active_llm, max_active_llm
                active_llm += 1
                max_active_llm = max(max_active_llm, active_llm)
                try:
                    if request.stage is PEDAGOGICAL and request.scope_id == 'section-1':
                        ped1_entered.set()
                        # Wait until narrative(2) has actually run concurrently with pedagogical(1)!
                        await asyncio.wait_for(narr2_completed.wait(), timeout=5.0)
                    elif request.stage is PEDAGOGICAL and request.scope_id == 'section-2':
                        with uow.transaction() as tx:
                            ch1_saved = tx.analyses.get_for_section(BOOK_ID, 'section-1') is not None
                        ped2_started_before_ch1_saved.append(not ch1_saved)
                    if request.stage is PEDAGOGICAL:
                        pedagogical_inputs[request.scope_id] = request.input_text
                    reply = _reply_for(request)
                    response = await FakeLLMClient([reply]).generate(request)
                    if request.stage is NARRATIVE and request.scope_id == 'section-2':
                        assert ped1_entered.is_set()
                        narr2_completed.set()
                    return response
                finally:
                    active_llm -= 1

        ac = scenario(
            uow,
            BarrierClient(),
            context=builder('b2'),
            max_concurrency=2,
            sequential_analysis=True,
        )
        sequence = ChapterAnalysisSequence(
            unit_of_work=uow,
            queue=queue,
            analyze_chapter=ac,
            sequential_analysis=True,
        )
        runner = TaskRunner(
            queue=queue,
            handlers={TaskType.ANALYZE_CHAPTER: sequence.run_task},
        )
        await sequence.start(BOOK_ID)
        await _drain_sqlite_queue(runner, queue, workers=2)

        assert narr2_completed.is_set()
        assert max_active_llm == 2
        assert ped2_started_before_ch1_saved == [False]
        assert 'uncanny' in pedagogical_inputs['section-2']

        # Compare pedagogical_input_sha256 against strict max_concurrency=1 reference run (100% determinism).
        class RefClient:
            async def generate(self, request):
                return await FakeLLMClient([_reply_for(request)]).generate(request)

        ref_ac = scenario(
            ref_uow,
            RefClient(),
            context=builder('b2'),
            max_concurrency=1,
            sequential_analysis=True,
        )
        ref_seq = ChapterAnalysisSequence(
            unit_of_work=ref_uow,
            queue=ref_queue,
            analyze_chapter=ref_ac,
            sequential_analysis=True,
        )
        ref_runner = TaskRunner(
            queue=ref_queue,
            handlers={TaskType.ANALYZE_CHAPTER: ref_seq.run_task},
        )
        await ref_seq.start(BOOK_ID)
        await _drain_sqlite_queue(ref_runner, ref_queue, workers=1)

        with uow.transaction() as tx_pipe, ref_uow.transaction() as tx_ref:
            assert tx_pipe.books.get(BOOK_ID).status is BookStatus.GLOSSARY_REVIEW
            assert tx_ref.books.get(BOOK_ID).status is BookStatus.GLOSSARY_REVIEW
            for sec_id in ('section-1', 'section-2', 'section-3'):
                pipe_ped = tx_pipe.analyses.get_pass(BOOK_ID, sec_id, AnalysisPassKind.PEDAGOGICAL)
                ref_ped = tx_ref.analyses.get_pass(BOOK_ID, sec_id, AnalysisPassKind.PEDAGOGICAL)
                assert pipe_ped is not None and ref_ped is not None
                assert pipe_ped.input_sha256 == ref_ped.input_sha256
    finally:
        engine.dispose()
        ref_engine.dispose()


async def test_wp4_pipeline_recovers_without_deadlock_after_pedagogical_failure(tmp_path):
    """After pedagogical(1) fails with NARRATIVE(1) persisted, start() retries section-1 with zero deadlock."""
    from linguary.application.task_runner import TaskRunner
    from linguary.application.use_cases.analyze_chapter import ChapterAnalysisSequence
    from linguary.domain import BookStatus, TaskType

    engine, uow, queue, _ = _setup_three_chapter_db(tmp_path, 'pipeline_deadlock.db')
    try:
        fail_ped1 = {'armed': True}

        class FlakyPedClient:
            async def generate(self, request):
                if request.stage is NARRATIVE:
                    return await FakeLLMClient([narrative(('b1',))]).generate(request)
                if request.scope_id == 'section-1' and fail_ped1['armed']:
                    fail_ped1['armed'] = False
                    raise LLMTransportError('temporary drop during pedagogical(1)')
                return await FakeLLMClient([pedagogical(('b1',))]).generate(request)

        ac = scenario(
            uow,
            FlakyPedClient(),
            context=builder('b2'),
            max_concurrency=2,
            sequential_analysis=True,
        )
        sequence = ChapterAnalysisSequence(
            unit_of_work=uow,
            queue=queue,
            analyze_chapter=ac,
            sequential_analysis=True,
        )
        runner = TaskRunner(
            queue=queue,
            handlers={TaskType.ANALYZE_CHAPTER: sequence.run_task},
        )
        await sequence.start(BOOK_ID)
        await _drain_sqlite_queue(runner, queue, workers=2)

        with uow.transaction() as tx:
            assert tx.analyses.get_pass(BOOK_ID, 'section-1', AnalysisPassKind.NARRATIVE) is not None
            assert tx.analyses.get_for_section(BOOK_ID, 'section-1') is None
            assert tx.books.get(BOOK_ID).status is BookStatus.ANALYZING

        # Restart/resume MUST pick section-1 (not skip it due to saved NARRATIVE) and finish all 3 chapters.
        resumed = await sequence.start(BOOK_ID)
        assert resumed is not None and resumed.scope_id == 'section-1'
        await _drain_sqlite_queue(runner, queue, workers=2)

        with uow.transaction() as tx:
            assert tx.books.get(BOOK_ID).status is BookStatus.GLOSSARY_REVIEW
            assert {a.section_id for a in tx.analyses.list_for_book(BOOK_ID)} == {
                'section-1',
                'section-2',
                'section-3',
            }
    finally:
        engine.dispose()


async def test_wp4_pipeline_stale_conditions_id_serializes_narrative(tmp_path):
    """A saved NARRATIVE from an old conditions_id must not unlock section-2 while section-1 is active under new conditions."""
    from datetime import UTC, datetime
    from uuid import uuid4
    from linguary.application.use_cases.analyze_chapter import ChapterAnalysisSequence
    from linguary.domain import TaskIdentity, TaskType
    from linguary.domain.book_conditions import BookConditions

    engine, uow, queue, _ = _setup_three_chapter_db(tmp_path, 'pipeline_stale_cond.db')
    try:
        cond1_id = str(uuid4())
        cond2_id = str(uuid4())
        cond1 = BookConditions(
            id=cond1_id,
            book_id=BOOK_ID,
            revision=1,
            payload={'schema_version': 1, 'checks': {'sequential_analysis': True}},
            created_at=datetime.now(UTC),
        )
        cond2 = BookConditions(
            id=cond2_id,
            book_id=BOOK_ID,
            revision=2,
            payload={'schema_version': 1, 'checks': {'sequential_analysis': True}},
            created_at=datetime.now(UTC),
        )
        with uow.transaction() as tx:
            tx.work.add_conditions(cond1)
        ac_old = scenario(
            uow,
            FakeLLMClient([narrative(('b1',)), LLMTransportError('stop after narrative')]),
            context=builder('b2'),
            conditions_id=cond1_id,
            max_concurrency=2,
            sequential_analysis=True,
        )
        with pytest.raises(LLMTransportError):
            await ac_old(AnalyzeChapterCommand(BOOK_ID, 'section-1'))
        with uow.transaction() as tx:
            tx.work.add_conditions(cond2)
        task1 = await queue.enqueue(
            TaskIdentity(book_id=BOOK_ID, task_type=TaskType.ANALYZE_CHAPTER, scope_id='section-1')
        )
        await queue.save(task1.start())

        ac_new = scenario(
            uow,
            FakeLLMClient([]),
            context=builder('b2'),
            conditions_id=cond2_id,
            max_concurrency=2,
            sequential_analysis=True,
        )
        sequence = ChapterAnalysisSequence(
            unit_of_work=uow,
            queue=queue,
            analyze_chapter=ac_new,
            sequential_analysis=True,
        )
        assert sequence._section_ids_for_wave(BOOK_ID) == []
    finally:
        engine.dispose()


async def test_wp4_pipeline_pause_or_non_analyzing_status_blocks_on_narrative_persisted(tmp_path):
    """_on_narrative_persisted enqueues nothing if book.status != ANALYZING or book is paused."""
    from datetime import UTC, datetime
    from uuid import uuid4
    from linguary.application.use_cases.analyze_chapter import ChapterAnalysisSequence
    from linguary.domain import BookStatus, TaskIdentity, TaskType
    from linguary.domain.book_conditions import BookConditions

    engine, uow, queue, _ = _setup_three_chapter_db(tmp_path, 'pipeline_pause.db')
    try:
        cond_id = str(uuid4())
        cond = BookConditions(
            id=cond_id,
            book_id=BOOK_ID,
            revision=1,
            payload={'schema_version': 1, 'checks': {'sequential_analysis': True}},
            created_at=datetime.now(UTC),
        )
        with uow.transaction() as tx:
            tx.work.add_conditions(cond)
        ac = scenario(
            uow,
            FakeLLMClient([]),
            context=builder('b2'),
            conditions_id=cond_id,
            max_concurrency=2,
            sequential_analysis=True,
        )
        sequence = ChapterAnalysisSequence(
            unit_of_work=uow,
            queue=queue,
            analyze_chapter=ac,
            sequential_analysis=True,
        )
        task1 = await queue.enqueue(
            TaskIdentity(book_id=BOOK_ID, task_type=TaskType.ANALYZE_CHAPTER, scope_id='section-1')
        )
        await queue.save(task1.start())

        # Case 1: book status is NOT ANALYZING (still IMPORTED).
        await sequence._on_narrative_persisted(BOOK_ID, 'section-1', cond_id)
        with uow.transaction() as tx:
            assert [t.scope_id for t in tx.tasks.list_for_book(BOOK_ID)] == ['section-1']

        # Case 2: book status is ANALYZING, but book is paused via PauseBook binding.
        with uow.transaction() as tx:
            tx.books.save(replace(tx.books.get(BOOK_ID), status=BookStatus.ANALYZING))
            tx.work.set_book_paused(BOOK_ID, cond_id, True)
        await sequence._on_narrative_persisted(BOOK_ID, 'section-1', cond_id)
        with uow.transaction() as tx:
            assert [t.scope_id for t in tx.tasks.list_for_book(BOOK_ID)] == ['section-1']
    finally:
        engine.dispose()


async def test_wp4_pipeline_cache_hit_advances_pipeline_and_orphaned_scope_no_keyerror(tmp_path):
    """NARRATIVE cache hit still triggers _notify_narrative_persisted, and orphaned scope_id never raises KeyError."""
    from linguary.application.use_cases.analyze_chapter import ChapterAnalysisSequence
    from linguary.domain import BookStatus, TaskIdentity, TaskType

    engine, uow, queue, _ = _setup_three_chapter_db(tmp_path, 'pipeline_cache_hit.db')
    try:
        # First run section-1 narrative only (fail pedagogical) so NARRATIVE(1) is cached in DB.
        first_client = FakeLLMClient([
            narrative(('b1',)),
            LLMTransportError('fail pedagogical once'),
        ])
        with pytest.raises(LLMTransportError):
            await scenario(
                uow,
                first_client,
                context=builder('b2'),
                max_concurrency=2,
                sequential_analysis=True,
            )(AnalyzeChapterCommand(BOOK_ID, 'section-1'))

        with uow.transaction() as tx:
            tx.books.save(replace(tx.books.get(BOOK_ID), status=BookStatus.ANALYZING))

        task1 = await queue.enqueue(
            TaskIdentity(book_id=BOOK_ID, task_type=TaskType.ANALYZE_CHAPTER, scope_id='section-1')
        )
        await queue.save(task1.start())

        section2_enqueued_before_ped1: list[bool] = []

        class CacheHitClient:
            async def generate(self, request):
                assert request.stage is PEDAGOGICAL
                with uow.transaction() as tx:
                    scopes = [t.scope_id for t in tx.tasks.list_for_book(BOOK_ID)]
                section2_enqueued_before_ped1.append('section-2' in scopes)
                return await FakeLLMClient([pedagogical(('b1',))]).generate(request)

        ac = scenario(
            uow,
            CacheHitClient(),
            context=builder('b2'),
            max_concurrency=2,
            sequential_analysis=True,
        )
        sequence = ChapterAnalysisSequence(
            unit_of_work=uow,
            queue=queue,
            analyze_chapter=ac,
            sequential_analysis=True,
        )
        await ac(AnalyzeChapterCommand(BOOK_ID, 'section-1', task_id=task1.id))
        assert section2_enqueued_before_ped1 == [True]

        # Orphaned scope_id in active tasks must not raise KeyError.
        await queue.enqueue(
            TaskIdentity(book_id=BOOK_ID, task_type=TaskType.ANALYZE_CHAPTER, scope_id='ghost-section')
        )
        wave = sequence._section_ids_for_wave(BOOK_ID, finished_task_id=task1.id)
        assert isinstance(wave, list)
    finally:
        engine.dispose()


async def test_stage3_empty_visual_facts_omitted_from_last_scene(stored_book):
    """When extract_scene_visual_facts=False and scene has empty visual_facts/visual_assumptions, last_scene omits those keys."""
    _, uow, _ = stored_book
    blocks = tuple(_block(i, f'Sentence {i} in the hall.') for i in range(4))
    _store(uow, blocks)

    client = FakeLLMClient([
        narrative(('b1', 'b2')),
        narrative(('b1', 'b2')),
        pedagogical(('b1', 'b2')),
        pedagogical(('b1', 'b2')),
    ])
    ac = scenario(uow, client, max_fragment_blocks=2, extract_scene_visual_facts=False)
    result = await ac(COMMAND)
    assert result.analysis.is_complete
    second_nar_req = client.requests[1]
    assert 'Последняя сцена: ' in second_nar_req.input_text
    assert '"visual_facts"' not in second_nar_req.input_text
    assert '"visual_assumptions"' not in second_nar_req.input_text


async def test_stage3_pedagogical_total_story_words_book_progress_and_prior_glossed_lemmas(tmp_path):
    """Stage 3: pedagogical gets total_story_words, book_progress reaches _elementary_reply_mode, and prior_glossed_lemmas covers all earlier story chapters."""
    from linguary.application.use_cases.analyze_chapter import _prior_glossed_lemmas
    from linguary.domain import BeforeYouReadEntry, ChapterAnalysis, TreatmentPlan
    from linguary.domain.content_plan import ContentPlan, Difficulty, RequiredPoint, SourceAnchor

    engine = create_database_engine(tmp_path / 'stage3_progress.db')
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        # 10,000 words in ch1 + 10,000 words in ch3 => ch2 starts at ~50% progress (>= 0.35)!
        ch1 = make_analysis_section(
            section_id='section-1',
            title='Chapter 1',
            order=0,
            texts=(' '.join(['story'] * 10_000),),
        )
        # 9-word pure-A1 reply: demotes to READ_AS_IS when book_progress >= 0.35!
        nine_word_reply = '“I want to go home right now,” he said.'
        ch2 = make_analysis_section(
            section_id='section-2',
            title='Chapter 2',
            order=1,
            texts=(
                nine_word_reply,
                'Harry walked down the quiet corridor toward the door.',
            ),
        )
        ch3 = make_analysis_section(
            section_id='section-3',
            title='Chapter 3',
            order=2,
            texts=(' '.join(['later'] * 10_000),),
        )
        document = make_analysis_document((ch1, ch2, ch3))
        ch1_block = ch1.ordered_blocks[0]
        ch1_analysis = ChapterAnalysis.create(
            id='an-ch1',
            section_id=ch1.id,
            treatment_plan=TreatmentPlan.of_treatments(ch1.id, ((ch1_block.id, BlockTreatment.TRANSLATE),)),
            translation_instructions='Keep tone.',
            chapter_summary='Harry arrived at school.',
            expected_block_ids=[ch1_block.id],
            before_you_read=(BeforeYouReadEntry(expression='cauldrons', explanation='котлы'),),
            content_plan=ContentPlan(
                version=3,
                profile='content-plan-v3',
                difficulties=(
                    Difficulty(
                        id='d-v1',
                        anchors=(SourceAnchor(ch1_block.id, 0, 8, 'muttered'),),
                        owner_block_id=ch1_block.id,
                        kind='vocabulary',
                        priority='useful',
                        help_kind='lexical_hint',
                        required_points=(RequiredPoint('p1', 'бормотал'),),
                    ),
                ),
            ),
        )
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(document)
            tx.analyses.save(BOOK_ID, ch1_analysis)

        # Unit test _prior_glossed_lemmas for sequential vs parallel_batch=True, seed_active=False.
        assert set(
            _prior_glossed_lemmas(
                document, ch2, (ch1_analysis,), parallel_batch=False, seed_active=False
            )
        ) == {'cauldron', 'mutter'}
        assert (
            _prior_glossed_lemmas(
                document, ch2, (ch1_analysis,), parallel_batch=True, seed_active=False
            )
            == ()
        )

        client = FakeLLMClient([
            narrative(('b1', 'b2')),
            pedagogical(
                ('b1', 'b2'),
                treatment_plan=[
                    {'source_block_id': 'b1', 'treatment': 'TRANSLATE'},
                    {'source_block_id': 'b2', 'treatment': 'TRANSLATE'},
                ],
                summary='Harry arrived at school and stayed there.',
            ),
        ])
        ac = scenario(uow, client, context=builder('a2'))
        result = await ac(AnalyzeChapterCommand(BOOK_ID, 'section-2'))
        assert result.analysis.is_complete

        ped_req = next(r for r in client.requests if r.stage is PEDAGOGICAL)
        assert '68–76%' in ped_req.input_text
        assert '1–12 слов' in ped_req.input_text
        assert 'Уже разобранная лексика прошлых глав' in ped_req.input_text
        assert 'cauldron' in ped_req.input_text and 'mutter' in ped_req.input_text
        # book_progress=0.50 reached _elementary_reply_mode and demoted the 9-word A1 reply to READ_AS_IS!
        assert result.analysis.treatment_plan.treatment_for(ch2.ordered_blocks[0].id) is BlockTreatment.READ_AS_IS
    finally:
        engine.dispose()


async def test_stage3_validate_a2_summary_receives_known_names_at_all_three_call_sites(tmp_path, monkeypatch):
    """Stage 3: known_names is forwarded to validate_a2_summary in _assemble_staged, fragment pedagogical pass, and monolithic _request_analysis."""
    from linguary.application.use_cases import analyze_chapter as ac_mod

    seen_calls: list[tuple[str, ...]] = []
    real_validate = ac_mod.validate_a2_summary

    def spy_validate(*args, **kwargs):
        seen_calls.append(tuple(kwargs.get('known_names', ())))
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(ac_mod, 'validate_a2_summary', spy_validate)

    engine = create_database_engine(tmp_path / 'stage3_known_names.db')
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        section = make_analysis_section(
            section_id='section-1',
            title='Chapter 1',
            order=0,
            texts=(
                'Hagrid walked into the old hall.',
                'Dumbledore opened the heavy door.',
            ),
        )
        document = make_analysis_document((section,))
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(document)

        # 1 & 2: Staged path triggers BOTH fragment pedagogical pass validate_a2_summary AND _assemble_staged validate_a2_summary.
        nar_reply = FakeReply.of_payload(dict(
            translation_instructions='Сохранять голос автора.',
            chapter_summary='Hagrid and Dumbledore met in the hall.',
            glossary_candidates=[
                dict(
                    source_text='Dumbledore',
                    type='person',
                    suggested_translation='Дамблдор',
                    confidence=0.95,
                    model_flagged_review=False,
                    note='мужской род',
                    description='Директор школы.',
                ),
            ],
            context_facts=[],
            scenes=[dict(
                start_block_id='b1',
                end_block_id='b2',
                summary='Встреча в зале.',
                location='Hall',
                participants=['Hagrid', 'Dumbledore'],
                visual_facts=[],
                visual_assumptions=[],
            )],
        ))
        ped_reply = pedagogical(
            ('b1', 'b2'),
            summary='Hagrid and Dumbledore met in the old hall.',
        )
        ac_staged = scenario(uow, FakeLLMClient([nar_reply, ped_reply]), context=builder('a2'))
        res_staged = await ac_staged(COMMAND)
        assert res_staged.analysis.is_complete
        assert len(seen_calls) == 2
        assert all('Dumbledore' in names and 'Hagrid' in names for names in seen_calls)

        # 3: Monolithic path (_request_analysis) forwards response_known_names to validate_a2_summary.
        seen_calls.clear()
        mono_reply = FakeReply.of_payload(
            dict(
                translation_instructions='Сохранять голос автора.',
                chapter_summary='Hagrid and Dumbledore met in the old hall.',
                glossary_candidates=[
                    dict(
                        source_text='Dumbledore',
                        type='person',
                        suggested_translation='Дамблдор',
                        confidence=0.95,
                        model_flagged_review=False,
                        note='мужской род',
                        description='Директор школы.',
                    ),
                    dict(
                        source_text='Hagrid',
                        type='person',
                        suggested_translation='Хагрид',
                        confidence=0.95,
                        model_flagged_review=False,
                        note='мужской род',
                        description='Лесничий школы.',
                    ),
                ],
                treatment_plan=[
                    dict(source_block_id='b1', treatment='READ_AS_IS'),
                    dict(source_block_id='b2', treatment='READ_AS_IS'),
                ],
                before_you_read=[],
                content_plan=dict(
                    difficulties=[],
                    before_you_read_evidence=[],
                    context_facts=[],
                ),
            )
        )
        ac_mono = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=FakeLLMClient([mono_reply]),
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=0.8,
            context_builder=builder('a2'),
            staged_analysis=False,
        )
        res_mono = await ac_mono(COMMAND)
        assert res_mono.analysis.is_complete
        assert len(seen_calls) == 1
        assert 'Dumbledore' in seen_calls[0] and 'Hagrid' in seen_calls[0]
    finally:
        engine.dispose()












