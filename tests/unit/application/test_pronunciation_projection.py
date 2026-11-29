"""One accepted book snapshot projects identically for every presentation."""
from dataclasses import asdict

import pytest

from linguary.application.pronunciation_projection import project_pronunciations
from linguary.domain import BlockProcessingResult, BlockTreatment, BlockType, DocumentBlock, SourceReference
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence


def block(identifier, order=0, text='zorp'):
    return DocumentBlock(id=identifier, section_id='s', order=order, type=BlockType.PARAGRAPH,
                         text=text, source_reference=SourceReference('s.xhtml', '/html/body/p'))


def assistance(identifier, *, start=0, ipa='zɔːp', hint='hint'):
    return PronunciationAssistance(SourceAnchor(identifier, start, start + 4, 'zorp'), 'zorp', ipa, 'uk', hint,
        PronunciationEvidence('synthetic-private', 'private-version', 'entry-1', 'private-sense', 'verb',
                              'zorp', ipa, 'Invented test data'))


def result(identifier, *items):
    return BlockProcessingResult(block_id=identifier, treatment=BlockTreatment.READ_AS_IS,
                                 pronunciation_assistances=items)


def test_pronunciation_projection_stable_original_order():
    blocks = [block('first', 0, 'zorp zorp'), block('later', 1)]
    results = {'later': result('later', assistance('later')), 'first': result('first', assistance('first', start=5), assistance('first'))}
    projected = project_pronunciations(blocks, results)
    assert [(p.block_id, p.start, p.is_primary) for p in projected] == [('first', 0, True), ('first', 5, False), ('later', 0, False)]
    assert project_pronunciations(blocks, dict(reversed(list(results.items())))) == projected


def test_pronunciation_projection_rejects_wrong_owner_or_anchor():
    blocks = [block('first'), block('later', 1)]
    assert project_pronunciations(blocks, {'first': result('later', assistance('later'))}) == ()
    corrupted = result('first')
    object.__setattr__(corrupted, 'pronunciation_assistances', (assistance('later'),))
    assert project_pronunciations(blocks, {'first': corrupted}) == ()
    assert project_pronunciations([block('first', text='nope')], {'first': result('first', assistance('first'))}) == ()


def test_pronunciation_projection_primary_and_repeat_identity():
    blocks = [block('first'), block('later', 1), block('other', 2)]
    projected = project_pronunciations(blocks, {'first': result('first', assistance('first')),
        'later': result('later', assistance('later', hint='different-stored-id')),
        'other': result('other', assistance('other', ipa='zɛp', hint='other-hint'))})
    assert [p.hint_id for p in projected] == ['hint', 'hint', 'other-hint']
    assert [p.is_primary for p in projected] == [True, False, True]


def test_pronunciation_projection_exposes_only_allowed_attribution():
    item, = project_pronunciations([block('first')], {'first': result('first', assistance('first'))})
    assert set(asdict(item)) == {'hint_id', 'block_id', 'start', 'end', 'quote', 'ipa', 'variant', 'source_label', 'source_ref', 'is_primary'}
    assert item.source_label == 'Invented test data' and item.source_ref == 'entry-1'
    assert 'private' not in repr(asdict(item))


@pytest.mark.parametrize('text,start', [('azorp', 1), ('zorps', 0), ('zorp\u0301', 0), ("zorp's", 0), ('a-zorp', 2)])
def test_pronunciation_projection_omits_legacy_partial_word(text, start):
    assert project_pronunciations([block('first', text=text)],
        {'first': result('first', assistance('first', start=start))}) == ()


@pytest.mark.parametrize('unavailable', [False, True])
def test_pronunciation_failure_does_not_restore_partial_word(unavailable):
    from linguary.application.validators.pronunciation import PronunciationSelection, preserve_unavailable
    partial = assistance('first', start=1)
    whole = assistance('first', start=6)
    selection = PronunciationSelection(unavailable=unavailable,
        unavailable_anchors=() if unavailable else (partial.anchor, whole.anchor))
    assert preserve_unavailable(selection, (partial, whole), texts={'first': 'azorp zorp'}, variant='uk') == (whole,)


def test_pronunciation_projection_normalizes_display_ipa_and_matches_initial_seen():
    from linguary.application.pronunciation_projection import pronunciation_projection_key

    b1 = block('b1', 0, 'The colonel laughed.')
    colonel = PronunciationAssistance(
        SourceAnchor('b1', 4, 11, 'colonel'), 'colonel', 'kˈɜːnəl', 'uk', 'h-col',
        PronunciationEvidence('synthetic', 'v1', 'e-col', 's-1', 'noun', 'colonel', 'kˈɜːnəl', 'Synthetic'),
    )
    laughed = PronunciationAssistance(
        SourceAnchor('b1', 12, 19, 'laughed'), 'laughed', 'lˈɑːfd', 'uk', 'h-laugh',
        PronunciationEvidence('synthetic', 'v1', 'e-laugh', 's-1', 'verb', 'laughed', 'lˈɑːfd', 'Synthetic'),
    )
    projected = project_pronunciations([b1], {'b1': result('b1', colonel, laughed)})
    assert [(p.quote, p.ipa, p.is_primary) for p in projected] == [
        ('colonel', '/ˈkɜːnəl/', True),
        ('laughed', '/lɑːft/', True),
    ]
    key = pronunciation_projection_key(colonel)
    assert key == ('colonel', 'uk', 'ˈkɜːnəl')
    reprojected = project_pronunciations([b1], {'b1': result('b1', colonel)}, initial_seen={key: 'prior-col'})
    assert reprojected[0].hint_id == 'prior-col'
    assert reprojected[0].is_primary is False
