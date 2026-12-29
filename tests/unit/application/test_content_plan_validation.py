"""Structural coverage on final visible artifacts, without semantic evaluation."""
from dataclasses import replace

import pytest

from linguary.application.validators.content_plan import (
    artifact_catalog, resolve_response_evidence, validate_content_coverage,
)
from linguary.application.retry_policy import ResultValidationError
from linguary.application.llm_dto import (
    HelpEvidenceResponse, TranslationResultResponse, LanguageNoteResponse,
)
from linguary.domain import BeforeYouReadEntry, BlockProcessingResult, BlockTreatment, LanguageNote, GlossaryHint
from linguary.domain.content_plan import ContentEvidence, ContentPlan, Difficulty, SourceAnchor, RequiredPoint, HelpEvidence


def plan(*, owner='block', help_kind='explanation'):
    return ContentPlan(difficulties=(Difficulty('d', (SourceAnchor(owner, 0, 4, 'Echo'),), owner, 'wordplay', 'critical', help_kind, (RequiredPoint('p', 'Explain the relation'),)),))


def result(body='Слово связывает два самостоятельных значения.', *, owner='block'):
    return BlockProcessingResult(owner, BlockTreatment.READ_AS_IS, language_notes=(LanguageNote('n', owner, 'Echo', body),))


def evidence(p, r, *, kind='language_note.note', excerpt=None):
    a = next(a for a in artifact_catalog((r,), (), (r.block_id,)) if a.kind == kind)
    return ContentEvidence(p.sha256, (HelpEvidence('d', 'p', kind, r.block_id, a.key, excerpt or a.body),))


def check(p, r, e, byr=()):
    return validate_content_coverage(p, (r,), byr, e, owner_block_ids=(r.block_id,))


def test_missing_point_rejected():
    p, r = plan(), result()
    with pytest.raises(ResultValidationError):
        check(p, r, ContentEvidence(p.sha256))


@pytest.mark.parametrize('body', ['Echo', '«Echo»', '[^1]', ' «Echo» [^1] '])
def test_quote_only_is_not_explanation(body):
    p, r = plan(), result(body)
    with pytest.raises(ResultValidationError):
        check(p, r, evidence(p, r))


def test_wrong_block_or_stale_plan_rejected():
    p, r = plan(), result()
    e = evidence(p, r)
    for invalid in [replace(e, plan_sha256='0' * 64), replace(e, evidence=(replace(e.evidence[0], block_id='foreign'),)), replace(e, evidence=(replace(e.evidence[0], point_id='foreign'),))]:
        with pytest.raises(ResultValidationError):
            check(p, r, invalid)


def test_deleted_note_does_not_count():
    p, r = plan(), result()
    with pytest.raises(ResultValidationError):
        check(p, replace(r, language_notes=()), evidence(p, r))


def test_real_byr_body_can_cover_point():
    p, r = plan(), result()
    byr = (BeforeYouReadEntry('Echo', 'Одинаковое слово связывает два значения.'),)
    a = next(a for a in artifact_catalog((r,), byr, ('block',)) if a.kind == 'before_you_read.explanation')
    e = ContentEvidence(p.sha256, (HelpEvidence('d', 'p', a.kind, 'block', a.key, a.body),))
    assert check(p, replace(r, language_notes=()), e, byr) == e.evidence
    with pytest.raises(ResultValidationError):
        check(p, r, e, ())


def test_plausible_wrong_meaning_is_not_certified():
    p, r = plan(), result('Здесь автор говорит о движении небесных тел вокруг луны.')
    e = evidence(p, r)
    assert check(p, r, e) == e.evidence
    assert e.structural_coverage == 'complete'
    assert e.semantic_correctness == 'not_evaluated'


def test_translation_is_only_allowed_for_lexical_hint():
    r = BlockProcessingResult('block', BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint('Echo', 'эхо', 'Здесь слово связывает два значения.'),))
    p = plan()
    with pytest.raises(ResultValidationError):
        check(p, r, evidence(p, r, kind='glossary_hint.translation'))
    p = plan(help_kind='lexical_hint')
    assert check(p, r, evidence(p, r, kind='glossary_hint.translation'))
    r = replace(r, glossary_hints=(GlossaryHint('Echo', 'эхо', 'эхо'),))
    with pytest.raises(ResultValidationError):
        check(plan(), r, evidence(plan(), r, kind='glossary_hint.note'))


def test_global_note_index_is_bound_before_dedup_and_after_marker_normalization():
    p = plan(owner='second')
    first = result('Первое объяснение.', owner='first')
    second = result('Второе объяснение.', owner='second')
    payload = TranslationResultResponse(language_notes=(LanguageNoteResponse('first', 'Echo', 'Первое [^1] объяснение.'), LanguageNoteResponse('second', 'Echo', 'Второе [^1] объяснение.')), content_evidence=(HelpEvidenceResponse('d', 'p', 'language_note.note', 'second', 1, 'Второе [^1] объяснение.'),))
    e = resolve_response_evidence(p, payload, (first, second), (), owner_block_ids=('first', 'second'))
    assert e.evidence[0].body_excerpt == 'Второе объяснение.'
    assert validate_content_coverage(p, (replace(first, language_notes=()), second), (), e, owner_block_ids=('first', 'second'))


def test_empty_plan_still_checks_sha_and_result_owners():
    p = ContentPlan()
    r = result()
    assert check(p, r, ContentEvidence(p.sha256)) == ()
    with pytest.raises(ResultValidationError):
        check(p, r, ContentEvidence('0' * 64))
    with pytest.raises(ResultValidationError):
        validate_content_coverage(p, (), (), ContentEvidence(p.sha256), owner_block_ids=('block',))


async def test_post_dedup_failure_retries_and_records_rejection(monkeypatch):
    from types import SimpleNamespace
    from linguary.application.block_processing import TranslationCall
    from linguary.application.retry_policy import RetryPolicy
    from linguary.application.ports.llm import LLMRequest
    p, r = plan(), result()
    payload = TranslationResultResponse(language_notes=(LanguageNoteResponse('block', 'Echo', r.language_notes[0].note),), content_evidence=())
    request = LLMRequest.for_translation(contract_version='v2', instructions='test', input_text='test')
    context = SimpleNamespace(request=request, content_plan=p, before_you_read=(), explained_expressions=(), explained_entries=(), expectation=None, to_block_ids=lambda value:value, to_aliases=lambda text:text)
    calls, rejected = [], []
    async def generate(request):
        calls.append(request)
        return SimpleNamespace(payload=payload, truncated=False, usage=None)
    monkeypatch.setattr('linguary.application.block_processing.record_rejection', lambda *args:rejected.append(args))
    processor = TranslationCall(unit_of_work=None, llm_client=SimpleNamespace(generate=generate), retry_policy=RetryPolicy(max_attempts=2), validator=SimpleNamespace(validate=lambda *args, **kwargs:(replace(r, language_notes=()),)), sleep=None)
    with pytest.raises(ResultValidationError):
        await processor.request(context, unit=None, target_language='ru', note_ids=lambda:'n')
    assert len(calls) == len(rejected) == 2


def test_duplicate_byr_survives_as_real_evidence():
    from linguary.application.explained_expressions import ExplainedExpressions
    p, r = plan(), result()
    body = r.language_notes[0].note
    byr = (BeforeYouReadEntry('Echo', body),)
    a = next(a for a in artifact_catalog((r,), byr, ('block',)) if a.kind == 'before_you_read.explanation')
    e = ContentEvidence(p.sha256, (HelpEvidence('d', 'p', a.kind, 'block', a.key, body),))
    final = ExplainedExpressions(('Echo',), explanations=(('Echo', body),)).without_repeats_v2(r)
    assert final.language_notes == ()
    assert check(p, final, e, byr) == e.evidence
    with pytest.raises(ResultValidationError):
        check(p, final, evidence(p, r), byr)


def test_hint_index_bound_before_removal_of_first_hint():
    p = plan(help_kind='lexical_hint')
    r = BlockProcessingResult('block', BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint('First', 'первый'), GlossaryHint('Echo', 'эхо')))
    payload = TranslationResultResponse(content_evidence=(HelpEvidenceResponse('d', 'p', 'glossary_hint.translation', 'block', 1, 'эхо'),))
    e = resolve_response_evidence(p, payload, (r,), (), owner_block_ids=('block',))
    assert check(p, replace(r, glossary_hints=r.glossary_hints[1:]), e)
    with pytest.raises(ResultValidationError):
        check(p, replace(r, glossary_hints=r.glossary_hints[:1]), e)


def fragment_check(items, *, p=None, text='Echo Echo'):
    from linguary.application.validators.content_plan import resolve_fragment_assistances
    return resolve_fragment_assistances(p or plan(), TranslationResultResponse(fragment_assistances=items),
        (BlockProcessingResult('block', BlockTreatment.READ_AS_IS),), {'block': text}, owner_block_ids=('block',))


def test_fragment_assistance_keeps_repeated_quote_offsets_and_multiple_anchors():
    from linguary.application.llm_dto import FragmentAssistanceResponse
    p = plan()
    d = p.difficulties[0]
    p = replace(p, difficulties=(replace(d, anchors=(SourceAnchor('block', 0, 4, 'Echo'), SourceAnchor('block', 5, 9, 'Echo'))),))
    item = FragmentAssistanceResponse('d', ('p',), 'sentence_rephrase', 'A sound returns twice.')
    assert fragment_check((item,), p=p)['block'][0].anchors == p.difficulties[0].anchors


@pytest.mark.parametrize('case', ['missing', 'foreign', 'duplicate', 'point', 'anchor'])
def test_fragment_assistance_rejects_incomplete_or_competing_response(case):
    from linguary.application.llm_dto import FragmentAssistanceResponse
    item = FragmentAssistanceResponse('d', ('p',), 'lexical_hint', 'a returning sound')
    items = () if case == 'missing' else (replace(item, difficulty_id='foreign'),) if case == 'foreign' else (item, item) if case == 'duplicate' else (replace(item, point_ids=('other',)),) if case == 'point' else (item,)
    with pytest.raises(ResultValidationError):
        fragment_check(items, text='Wrong' if case == 'anchor' else 'Echo Echo')


def test_unresolved_is_explicit_coverage_without_success_claim():
    from linguary.application.llm_dto import FragmentAssistanceResponse
    help = fragment_check((FragmentAssistanceResponse('d', ('p',), 'unresolved', None),))['block'][0]
    assert help.kind == 'unresolved' and not help.resolved


def test_fragment_assistance_rejects_duplicate_material_and_glossary_conflict():
    from types import SimpleNamespace
    from linguary.application.llm_dto import FragmentAssistanceResponse
    from linguary.application.validators.content_plan import resolve_fragment_assistances
    payload = TranslationResultResponse(fragment_assistances=(FragmentAssistanceResponse('d', ('p',), 'russian_explanation', 'Чужое значение.'),))
    with pytest.raises(ResultValidationError, match='глоссария'):
        resolve_fragment_assistances(plan(), payload, (BlockProcessingResult('block', BlockTreatment.READ_AS_IS),), {'block': 'Echo'}, owner_block_ids=('block',), glossary_entries=(SimpleNamespace(source_text='Echo', translation='Эхо'),))
    with pytest.raises(ResultValidationError, match='дублирует'):
        resolve_fragment_assistances(plan(), payload, (result(),), {'block': 'Echo'}, owner_block_ids=('block',))


def test_content_plan_errors_include_offending_ids_and_local_violation():
    from linguary.application.validators.content_plan import validate_note_sources

    p = plan(owner='block-10')
    r = result(owner='block-10')

    with pytest.raises(ResultValidationError) as missing_exc:
        validate_content_coverage(
            p, (r,), (), ContentEvidence(p.sha256), owner_block_ids=('block-10',)
        )
    assert 'не все обязательные аспекты имеют конечное объяснение (d)' in str(missing_exc.value)
    assert missing_exc.value.violation is not None
    assert missing_exc.value.violation.scope == 'local'
    assert missing_exc.value.violation.block_ids == ('block-10',)

    bad_note_result = BlockProcessingResult(
        'block-10',
        BlockTreatment.READ_AS_IS,
        language_notes=(LanguageNote('n1', 'block-10', 'MissingQuote', 'Объяснение.'),),
    )
    with pytest.raises(ResultValidationError) as note_exc:
        validate_note_sources((bad_note_result,), {'block-10': 'Echo'})
    assert 'цитата языковой заметки отсутствует в исходном блоке (block-10)' in str(note_exc.value)
    assert note_exc.value.violation is not None
    assert note_exc.value.violation.rule_code == 'note_quote_missing'
    assert note_exc.value.violation.scope == 'local'
    assert note_exc.value.violation.block_ids == ('block-10',)

    dup_note_result = BlockProcessingResult(
        'block-10',
        BlockTreatment.READ_AS_IS,
        language_notes=(
            LanguageNote('n1', 'block-10', 'Echo', 'Одинаковое объяснение.'),
            LanguageNote('n2', 'block-10', 'Echo', 'Одинаковое объяснение!'),
        ),
    )
    with pytest.raises(ResultValidationError) as dup_exc:
        validate_note_sources((dup_note_result,), {'block-10': 'Echo'})
    assert 'повтор языковой заметки в исходном блоке (block-10)' in str(dup_exc.value)
    assert dup_exc.value.violation is not None
    assert dup_exc.value.violation.rule_code == 'note_duplicate'
    assert dup_exc.value.violation.scope == 'local'
    assert dup_exc.value.violation.block_ids == ('block-10',)

    e = evidence(p, r)
    with pytest.raises(ResultValidationError) as body_exc:
        validate_content_coverage(
            p,
            (replace(r, language_notes=()),),
            (),
            e,
            owner_block_ids=('block-10',),
        )
    assert 'свидетельство не указывает на конечное тело помощи (d, block-10)' in str(body_exc.value)
    assert body_exc.value.violation is not None
    assert body_exc.value.violation.scope == 'local'
    assert body_exc.value.violation.block_ids == ('block-10',)


def test_fragment_assistance_uses_quote_span_and_mutual_full_anchor_glossary_match():
    from types import SimpleNamespace
    from linguary.application.llm_dto import FragmentAssistanceResponse
    from linguary.application.validators.content_plan import resolve_fragment_assistances

    source_texts = {'block': 'One’s cheeks burned with shame.'}
    p = ContentPlan(
        version=3,
        profile='content-plan-v3',
        difficulties=(
            Difficulty(
                'd',
                (SourceAnchor('block', 0, 19, 'One’s cheeks burned'),),
                'block',
                'idiom',
                'critical',
                'explanation',
                (RequiredPoint('p', 'Explain blushing'),),
            ),
        ),
    )
    payload = TranslationResultResponse(
        fragment_assistances=(
            FragmentAssistanceResponse(
                'd', ('p',), 'russian_explanation', 'Герой покраснел от стыда.'
            ),
        )
    )
    read_as_is = BlockProcessingResult('block', BlockTreatment.READ_AS_IS)

    # Substring glossary entry ("cheeks") inside multi-word anchor must NOT force glossary match
    resolved = resolve_fragment_assistances(
        p,
        payload,
        (read_as_is,),
        source_texts,
        owner_block_ids=('block',),
        glossary_entries=(SimpleNamespace(source_text='cheeks', translation='щёки'),),
        validators_version=4,
    )
    assert len(resolved['block']) == 1

    # Mutual full-anchor match with normalized case/apostrophe MUST enforce glossary translation
    with pytest.raises(ResultValidationError, match='глоссария'):
        resolve_fragment_assistances(
            p,
            payload,
            (read_as_is,),
            source_texts,
            owner_block_ids=('block',),
            glossary_entries=(
                SimpleNamespace(source_text="one's cheeks burned", translation='щёки пылали'),
            ),
            validators_version=4,
        )

    # Case/typography-normalized duplicate material in same occurrence is rejected
    dup_note = BlockProcessingResult(
        'block',
        BlockTreatment.READ_AS_IS,
        language_notes=(LanguageNote('n1', 'block', "“one's cheeks burned”", 'Объяснение.'),),
    )
    with pytest.raises(ResultValidationError, match='дублирует'):
        resolve_fragment_assistances(
            p,
            payload,
            (dup_note,),
            source_texts,
            owner_block_ids=('block',),
            validators_version=4,
        )


def test_validate_note_sources_translated_excerpt_rules():
    from linguary.application.validators.content_plan import validate_note_sources
    from linguary.domain import BlockSegment, BlockType, DocumentBlock, SourceReference

    mixed_text = 'He wore a heavy cloak. She opened the wooden door, and she smiled.'
    cut1 = mixed_text.index(' She opened')
    block = DocumentBlock.create(
        document_id='book-1',
        section_id='sec-1',
        type=BlockType.PARAGRAPH,
        order=0,
        text=mixed_text,
        source_reference=SourceReference('sec-1.xhtml', '/body/p[1]'),
        segments=(
            BlockSegment(0, cut1, 0),
            BlockSegment(cut1, len(mixed_text), 1),
        ),
    )
    whole_block = DocumentBlock.create(
        document_id='book-1',
        section_id='sec-1',
        type=BlockType.PARAGRAPH,
        order=1,
        text='Whether he laughed or cried, he stood firm.',
        source_reference=SourceReference('sec-1.xhtml', '/body/p[2]'),
    )
    texts = {block.id: block.text, whole_block.id: whole_block.text}
    blocks = {block.id: block, whole_block.id: whole_block}

    # Default check_translated_excerpt=False leaves historical/export behavior intact
    legacy_bad = BlockProcessingResult(
        whole_block.id,
        BlockTreatment.TRANSLATE,
        translated_text='То ли он смеялся, то ли плакал — он устоял.',
        language_notes=(
            LanguageNote('n1', whole_block.id, 'stood firm', 'Устойчивое выражение.', 'совершенно другой текст'),
        ),
    )
    validate_note_sources((legacy_bad,), texts)

    # Under check_translated_excerpt=True:
    # 1. None and blank translated_excerpt are skipped
    # 2. Gapped match with `…` and `...` + quote/dash normalization passes on TRANSLATE block
    gapped_and_norm = BlockProcessingResult(
        whole_block.id,
        BlockTreatment.TRANSLATE,
        translated_text='— «То ли» он смеялся, то ли плакал — он устоял.',
        language_notes=(
            LanguageNote('n1', whole_block.id, 'Whether he laughed', 'Парный союз.', 'то ли … то ли'),
            LanguageNote('n2', whole_block.id, 'or cried', 'Парный союз 2.', '"То ли" ... плакал - он устоял'),
            LanguageNote('n3', whole_block.id, 'stood firm', 'Без перевода цитаты.', None),
            LanguageNote('n4', whole_block.id, 'laughed', 'Пустая цитата.', '   '),
        ),
    )
    validate_note_sources((gapped_and_norm,), texts, blocks=blocks, check_translated_excerpt=True)

    # 3. Hallucinated translated_excerpt fails on TRANSLATE block
    hallucinated_whole = BlockProcessingResult(
        whole_block.id,
        BlockTreatment.TRANSLATE,
        translated_text='То ли он смеялся, то ли плакал.',
        language_notes=(
            LanguageNote('n1', whole_block.id, 'stood firm', 'Объяснение.', 'выдуманный перевод'),
        ),
    )
    with pytest.raises(ResultValidationError) as whole_exc:
        validate_note_sources((hallucinated_whole,), texts, blocks=blocks, check_translated_excerpt=True)
    assert whole_exc.value.violation is not None
    assert whole_exc.value.violation.rule_code == 'note_translated_excerpt_missing'
    assert whole_exc.value.violation.block_ids == (whole_block.id,)

    # 4. Mixed block: note anchored in GLOSSARY_ONLY segment does NOT falsely fail
    mixed_glossary_note = BlockProcessingResult(
        block.id,
        BlockTreatment.TRANSLATE,
        translated_text='Она открыла деревянную дверь и улыбнулась.',
        glossary_hints=(GlossaryHint('cloak', 'плащ', 'Длинная накидка.'),),
        segment_treatments=(BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE),
        segment_translations=(None, 'Она открыла деревянную дверь и улыбнулась.'),
        language_notes=(
            LanguageNote('n1', block.id, 'heavy cloak', 'Старинная накидка.', 'тяжёлый плащ'),
        ),
    )
    validate_note_sources((mixed_glossary_note,), texts, blocks=blocks, check_translated_excerpt=True)

    # 5. Mixed block: note anchored in TRANSLATE segment with hallucinated excerpt fails
    mixed_bad_translate_note = BlockProcessingResult(
        block.id,
        BlockTreatment.TRANSLATE,
        translated_text='Она открыла деревянную дверь и улыбнулась.',
        glossary_hints=(GlossaryHint('cloak', 'плащ', 'Длинная накидка.'),),
        segment_treatments=(BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE),
        segment_translations=(None, 'Она открыла деревянную дверь и улыбнулась.'),
        language_notes=(
            LanguageNote('n1', block.id, 'wooden door', 'Пояснение.', 'железные ворота'),
        ),
    )
    with pytest.raises(ResultValidationError) as mixed_exc:
        validate_note_sources((mixed_bad_translate_note,), texts, blocks=blocks, check_translated_excerpt=True)
    assert mixed_exc.value.violation is not None
    assert mixed_exc.value.violation.rule_code == 'note_translated_excerpt_missing'


def test_validate_note_sources_check_glossary_hints_flag():
    """MR P1: `check_glossary_hints=True` rejects ungrounded hints with local `hint_source_missing`, default stays compatible."""
    from linguary.application.validators.content_plan import validate_note_sources

    texts = {
        'b62': 'He was knitting a bright yellow circus tent.',
        'b63': 'as he counted stitches and packed his work robes beside sharp knives.',
    }
    phantom_result = BlockProcessingResult(
        'b62',
        BlockTreatment.TRANSLATE,
        translated_text='Он вязал ярко-жёлтый цирковой шатёр.',
        glossary_hints=(GlossaryHint('stitches', 'петли', 'Петли при вязании.'),),
    )

    # Default `check_glossary_hints=False` keeps legacy / export compatibility.
    validate_note_sources((phantom_result,), texts)

    # `check_glossary_hints=True` rejects phantom `stitches` with local violation on `b62`.
    with pytest.raises(ResultValidationError) as exc_info:
        validate_note_sources((phantom_result,), texts, check_glossary_hints=True)
    assert exc_info.value.violation is not None
    assert exc_info.value.violation.rule_code == 'hint_source_missing'
    assert exc_info.value.violation.scope == 'local'
    assert exc_info.value.violation.block_ids == ('b62',)

    # Partial multi-word overlap (`silver stitches` when only `silver` is absent or only `stitches` is present) fails.
    partial_multiword = BlockProcessingResult(
        'b63',
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint('silver stitches', 'серебряные петли'),),
    )
    with pytest.raises(ResultValidationError) as mw_exc:
        validate_note_sources((partial_multiword,), texts, check_glossary_hints=True)
    assert mw_exc.value.violation is not None
    assert mw_exc.value.violation.rule_code == 'hint_source_missing'
    assert mw_exc.value.violation.block_ids == ('b63',)

    # Grounded hints (exact, stem singular/plural, irregular noun, multi-word all-stem, infinitive) pass.
    grounded_result = BlockProcessingResult(
        'b63',
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(
            GlossaryHint('stitches', 'петли'),
            GlossaryHint('stitch', 'петля'),
            GlossaryHint('work robe', 'рабочая мантия'),
            GlossaryHint('knife', 'нож'),
            GlossaryHint('to count', 'считать'),
        ),
    )
    validate_note_sources((grounded_result,), texts, check_glossary_hints=True)



