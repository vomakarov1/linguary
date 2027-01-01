"""One accepted book snapshot projects identically for every presentation."""
from dataclasses import asdict, replace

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
    assert set(asdict(item)) == {
        'hint_id', 'block_id', 'start', 'end', 'quote', 'ipa', 'variant',
        'source_label', 'source_ref', 'is_primary', 'preserve_case', 'gloss',
    }
    assert item.preserve_case is False
    assert item.gloss is None
    assert item.source_label == 'Invented test data' and item.source_ref == 'entry-1'
    assert 'private' not in repr(asdict(item))


def test_pronunciation_projection_sets_preserve_case_for_proper_nouns_and_capitalized_glossary():
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    )

    text = 'Yvonne met Hermione and Bath with quidditch and whisper.'
    b = block('b1', 0, text)

    def _span(word: str) -> SourceAnchor:
        start = text.index(word)
        return SourceAnchor('b1', start, start + len(word), word)

    uk_proper = PronunciationAssistance(
        _span('Yvonne'), 'Yvonne', 'ɪˈvɒn', 'uk', 'h-yvonne',
        PronunciationEvidence(
            'wiktionary-kaikki', 'wiktionary-kaikki@2026-10-30:parser-1', 'uk:1:Yvonne',
            None, 'proper_noun', 'Yvonne', 'ɪˈvɒn', 'Wiktionary',
            kind='lexicon_form', license_id='CC-BY-SA-4.0',
            source_uri='https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz',
        ),
    )
    sense_proper = PronunciationAssistance(
        _span('Bath'), 'Bath', 'bɑːθ', 'uk', 'h-bath',
        PronunciationEvidence('synthetic', 'v1', 'e-bath', 's-1', 'proper noun', 'Bath', 'bɑːθ', 'Synthetic'),
    )
    gl_upper = PronunciationAssistance(
        _span('Hermione'), 'Hermione', 'həˈmaɪəni', 'uk', 'h-hermione',
        PronunciationEvidence(
            GLOSSARY_PRONUNCIATION_SOURCE_ID, GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            'glossary:Hermione:uk', None, None, 'Hermione', 'həˈmaɪəni',
            GLOSSARY_PRONUNCIATION_ATTRIBUTION, kind='glossary_approved',
        ),
    )
    gl_lower = PronunciationAssistance(
        _span('quidditch'), 'quidditch', 'ˈkwɪdɪtʃ', 'uk', 'h-quid',
        PronunciationEvidence(
            GLOSSARY_PRONUNCIATION_SOURCE_ID, GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            'glossary:quidditch:uk', None, None, 'quidditch', 'ˈkwɪdɪtʃ',
            GLOSSARY_PRONUNCIATION_ATTRIBUTION, kind='glossary_approved',
        ),
    )
    common = PronunciationAssistance(
        _span('whisper'), 'whisper', 'ˈhwɪspə', 'uk', 'h-whisper',
        PronunciationEvidence('synthetic', 'v1', 'e-whisper', 's-1', 'noun', 'whisper', 'ˈhwɪspə', 'Synthetic'),
    )
    projected = project_pronunciations([b], {'b1': result('b1', uk_proper, gl_upper, sense_proper, gl_lower, common)})
    by_quote = {item.quote: item for item in projected}
    assert by_quote['Yvonne'].preserve_case is True
    assert by_quote['Hermione'].preserve_case is True
    assert by_quote['Bath'].preserve_case is True
    assert by_quote['quidditch'].preserve_case is False
    assert by_quote['whisper'].preserve_case is False
    assert by_quote['whisper'].ipa == '/ˈwɪspə/'


@pytest.mark.parametrize('text,start', [('azorp', 1), ('zorps', 0), ('zorp\u0301', 0), ("zorp't", 0), ('a-zorp', 2)])
def test_pronunciation_projection_omits_legacy_partial_word(text, start):
    assert project_pronunciations([block('first', text=text)],
        {'first': result('first', assistance('first', start=start))}) == ()


@pytest.mark.parametrize(
    ('text', 'quote'),
    [
        ("They stopped at the apothecary’s.", 'apothecary'),
        ("They stopped at the apothecary's.", 'apothecary'),
        ("APOTHECARY'S sign creaked.", 'APOTHECARY'),
    ],
)
def test_pronunciation_projection_accepts_base_span_before_terminal_possessive(text, quote):
    start = text.index(quote)
    item = PronunciationAssistance(
        SourceAnchor('first', start, start + len(quote), quote),
        'apothecary',
        'əˈpɒθəkəri',
        'uk',
        'h-apoth',
        PronunciationEvidence(
            'synthetic-private', 'private-version', 'entry-apoth', 'private-sense', 'noun',
            'apothecary', 'əˈpɒθəkəri', 'Invented test data',
        ),
    )
    projected = project_pronunciations([block('first', text=text)], {'first': result('first', item)})
    assert [(p.quote, p.start, p.end, p.ipa) for p in projected] == [
        (quote, start, start + len(quote), '/əˈpɒθəkəri/'),
    ]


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


def test_pronunciation_projection_excludes_auto_unstressed_uk_but_preserves_manual_and_us():
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    )

    text = 'Scented marshes near a choir, bio, hiring, daydress, marshmallow, moustache, and scented herbs.'
    b1 = block('b1', 0, text)
    b2 = block('b2', 1, 'He bought scented candles and marshmallows, feeling uneasy and dishonest.')

    def _span(blk, word, start_from=0):
        pos = blk.text.index(word, start_from)
        return SourceAnchor(blk.id, pos, pos + len(word), word)

    def _lex_uk(blk, word, ipa, hint_id, start_from=0):
        return PronunciationAssistance(
            _span(blk, word, start_from),
            word,
            ipa,
            'uk',
            hint_id,
            PronunciationEvidence(
                'wiktionary-kaikki', 'wiktionary-kaikki@2026-10-30:parser-1', f'uk:1:{word}',
                None, None, word, ipa, 'Wiktionary',
                kind='lexicon_form', license_id='CC-BY-SA-4.0',
                source_uri='https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz',
            ),
        )

    def _manual_uk(blk, word, ipa, hint_id, start_from=0):
        return PronunciationAssistance(
            _span(blk, word, start_from),
            word,
            ipa,
            'uk',
            hint_id,
            PronunciationEvidence(
                GLOSSARY_PRONUNCIATION_SOURCE_ID, GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
                f'glossary:{word}:uk', None, None, word, ipa,
                GLOSSARY_PRONUNCIATION_ATTRIBUTION, kind='glossary_approved',
            ),
        )

    auto_scented_sense = PronunciationAssistance(
        _span(b1, 'Scented'), 'Scented', 'sɛntɪd', 'uk', 'h-scented-sense',
        PronunciationEvidence('synthetic', 'v1', 'e-scented', 's-1', 'adj', 'Scented', 'sɛntɪd', 'Synthetic'),
    )
    auto_marshes_lex = _lex_uk(b1, 'marshes', 'mɑːʃɪz', 'h-marshes')
    auto_choir_lex = _lex_uk(b1, 'choir', 'kwaɪə', 'h-choir')
    auto_bio_lex = _lex_uk(b1, 'bio', 'baɪəʊ', 'h-bio')
    auto_hiring_lex = _lex_uk(b1, 'hiring', 'haɪərɪŋ', 'h-hiring')
    auto_daydress = _lex_uk(b1, 'daydress', 'ˈdeɪdres', 'h-daydress')
    auto_marshmallow = _lex_uk(b1, 'marshmallow', 'mɑːʃˈmæləʊ', 'h-marsh')
    auto_moustache = _lex_uk(b1, 'moustache', 'məˌstɑːʃ', 'h-moust')
    manual_scented = _manual_uk(b1, 'scented', 'sɛntɪd', 'h-scented-manual', text.index('herbs') - 10)
    us_unstressed_scented = PronunciationAssistance(
        _span(b2, 'scented'), 'scented', 'sɛntɪd', 'us', 'h-scented-us',
        PronunciationEvidence('synthetic', 'v1', 'e-scented-us', 's-1', 'adj', 'scented', 'sɛntɪd', 'Synthetic'),
    )
    manual_custom_marshmallows = _manual_uk(b2, 'marshmallows', 'ˈmɑːʃˌmæləʊz', 'h-marsh-manual')
    manual_uneasy = _manual_uk(b2, 'uneasy', 'ʌnˈiːzi', 'h-uneasy-manual')
    manual_dishonest = _manual_uk(b2, 'dishonest', 'dɪsˈɒnɪst', 'h-dishonest-manual')

    projected = project_pronunciations(
        [b1, b2],
        {
            'b1': result(
                'b1',
                auto_scented_sense,
                auto_marshes_lex,
                auto_choir_lex,
                auto_bio_lex,
                auto_hiring_lex,
                auto_daydress,
                auto_marshmallow,
                auto_moustache,
                manual_scented,
            ),
            'b2': result(
                'b2',
                us_unstressed_scented,
                manual_custom_marshmallows,
                manual_uneasy,
                manual_dishonest,
            ),
        },
    )
    assert [(p.block_id, p.quote, p.variant, p.ipa) for p in projected] == [
        ('b1', 'choir', 'uk', '/kwaɪə/'),
        ('b1', 'daydress', 'uk', '/ˈdeɪdrɛs/'),
        ('b1', 'marshmallow', 'uk', '/ˌmɑːʃˈmæləʊ/'),
        ('b1', 'moustache', 'uk', '/məˈstɑːʃ/'),
        ('b1', 'scented', 'uk', '/sɛntɪd/'),
        ('b2', 'scented', 'us', '/sɛntɪd/'),
        ('b2', 'marshmallows', 'uk', '/ˈmɑːʃˌmæləʊz/'),
        ('b2', 'uneasy', 'uk', '/ʌnˈiːzi/'),
        ('b2', 'dishonest', 'uk', '/dɪsˈɒnɪst/'),
    ]


def test_pronunciation_projection_applies_falter_errata_and_uk_happy_i_while_skipping_manual_errata():
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    )

    b1 = block('b1', 0, 'He faltered near a mysterious beard.')
    b2 = block('b2', 1, 'She faltered at the mysterious gate.')

    def _span(blk, word):
        pos = blk.text.index(word)
        return SourceAnchor(blk.id, pos, pos + len(word), word)

    def _lex(blk, word, ipa, variant, hint_id):
        evidence = (
            PronunciationEvidence(
                'wiktionary-kaikki', 'wiktionary-kaikki@2026-10-30:parser-1', f'{variant}:1:{word}',
                None, None, word, ipa, 'Wiktionary',
                kind='lexicon_form', license_id='CC-BY-SA-4.0',
                source_uri='https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz',
            )
            if variant == 'uk'
            else PronunciationEvidence('synthetic', 'v1', f'e-{hint_id}', 's-1', 'adj', word, ipa, 'Synthetic')
        )
        return PronunciationAssistance(
            _span(blk, word),
            word,
            ipa,
            variant,
            hint_id,
            evidence,
        )

    manual_faltered = PronunciationAssistance(
        _span(b2, 'faltered'),
        'faltered',
        'ˈfɒltəd',
        'uk',
        'h-faltered-manual',
        PronunciationEvidence(
            GLOSSARY_PRONUNCIATION_SOURCE_ID, GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            'glossary:faltered:uk', None, None, 'faltered', 'ˈfɒltəd',
            GLOSSARY_PRONUNCIATION_ATTRIBUTION, kind='glossary_approved',
        ),
    )

    projected = project_pronunciations(
        [b1, b2],
        {
            'b1': result(
                'b1',
                _lex(b1, 'faltered', 'ˈfɒltəd', 'uk', 'h-faltered-uk'),
                _lex(b1, 'mysterious', 'mɪˈstɪərɪəs', 'uk', 'h-myst-uk'),
                _lex(b1, 'beard', 'bˈiəd', 'uk', 'h-beard-uk'),
            ),
            'b2': result(
                'b2',
                manual_faltered,
                _lex(b2, 'mysterious', 'mɪˈstɪɹiəs', 'us', 'h-myst-us'),
            ),
        },
    )
    assert [(p.block_id, p.quote, p.variant, p.ipa) for p in projected] == [
        ('b1', 'faltered', 'uk', '/ˈfɔːltəd/'),
        ('b1', 'mysterious', 'uk', '/mɪˈstɪəriəs/'),
        ('b1', 'beard', 'uk', '/bɪəd/'),
        ('b2', 'faltered', 'uk', '/ˈfɒltəd/'),
        ('b2', 'mysterious', 'us', '/mɪˈstɪrɪəs/'),
    ]


def test_pronunciation_projection_deduplicates_same_core_cognates_but_keeps_root_shifts():
    from linguary.application.pronunciation_projection import pronunciation_projection_key

    b1 = block('b1', 0, 'He was sweating and laughed while weighing a guard photograph.')
    b2 = block('b2', 1, 'The sweaty laughter carried the weight of bodyguards in photography.')

    def _item(blk, word, ipa, hint_id):
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            'uk',
            hint_id,
            PronunciationEvidence('synthetic', 'v1', f'e-{hint_id}', 's-1', 'word', word, ipa, 'Synthetic'),
        )

    b1_items = (
        _item(b1, 'sweating', 'ˈswɛtɪŋ', 'h-sweat'),
        _item(b1, 'laughed', 'lɑːft', 'h-laugh'),
        _item(b1, 'weighing', 'ˈweɪɪŋ', 'h-weigh'),
        _item(b1, 'guard', 'ɡɑːd', 'h-guard'),
        _item(b1, 'photograph', 'ˈfəʊtəˌɡrɑːf', 'h-photo'),
    )
    b2_items = (
        _item(b2, 'sweaty', 'ˈswɛti', 'h-sweaty'),
        _item(b2, 'laughter', 'ˈlɑːftə', 'h-laughter'),
        _item(b2, 'weight', 'weɪt', 'h-weight'),
        _item(b2, 'bodyguards', 'ˈbɒdɪɡɑːdz', 'h-bodyguards'),
        _item(b2, 'photography', 'fəˈtɒɡrəfi', 'h-photography'),
    )
    projected = project_pronunciations(
        [b1, b2],
        {'b1': result('b1', *b1_items), 'b2': result('b2', *b2_items)},
    )
    by_quote = {p.quote: p for p in projected}
    assert by_quote['sweaty'].is_primary is False and by_quote['sweaty'].hint_id == 'h-sweat'
    assert by_quote['laughter'].is_primary is False and by_quote['laughter'].hint_id == 'h-laugh'
    assert by_quote['weight'].is_primary is False and by_quote['weight'].hint_id == 'h-weigh'
    assert by_quote['bodyguards'].is_primary is False and by_quote['bodyguards'].hint_id == 'h-guard'
    # Distinct root pronunciation stays primary with its own hint_id.
    assert by_quote['photograph'].is_primary is True
    assert by_quote['photography'].is_primary is True
    assert by_quote['photography'].hint_id == 'h-photography'

    # Also matches pre-lemmatized `initial_seen` keys (used by single-block web endpoint).
    initial_seen = {pronunciation_projection_key(item): item.hint_id for item in b1_items}
    reprojected_b2 = project_pronunciations([b2], {'b2': result('b2', *b2_items)}, initial_seen=initial_seen)
    b2_by_quote = {p.quote: p for p in reprojected_b2}
    assert b2_by_quote['sweaty'].is_primary is False and b2_by_quote['sweaty'].hint_id == 'h-sweat'
    assert b2_by_quote['laughter'].is_primary is False and b2_by_quote['laughter'].hint_id == 'h-laugh'
    assert b2_by_quote['weight'].is_primary is False and b2_by_quote['weight'].hint_id == 'h-weigh'
    assert b2_by_quote['bodyguards'].is_primary is False and b2_by_quote['bodyguards'].hint_id == 'h-guard'
    assert b2_by_quote['photography'].is_primary is True and b2_by_quote['photography'].hint_id == 'h-photography'

    # Manual `glossary_approved` pronunciation is NEVER overwritten by an earlier auto-picked cognate.
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    )

    manual_laughter = PronunciationAssistance(
        SourceAnchor(b2.id, b2.text.index('laughter'), b2.text.index('laughter') + len('laughter'), 'laughter'),
        'laughter',
        'ˈlɑːftə',
        'uk',
        'h-manual-laughter',
        PronunciationEvidence(
            GLOSSARY_PRONUNCIATION_SOURCE_ID, GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            'glossary:laughter:uk', None, None, 'laughter', 'ˈlɑːftə',
            GLOSSARY_PRONUNCIATION_ATTRIBUTION, kind='glossary_approved',
        ),
    )
    projected_manual = project_pronunciations(
        [b1, b2],
        {'b1': result('b1', b1_items[1]), 'b2': result('b2', manual_laughter)},
    )
    manual_occ = next(p for p in projected_manual if p.quote == 'laughter')
    assert manual_occ.is_primary is True
    assert manual_occ.hint_id == 'h-manual-laughter'

    reprojected_manual = project_pronunciations(
        [b2],
        {'b2': result('b2', manual_laughter)},
        initial_seen={pronunciation_projection_key(b1_items[1]): b1_items[1].hint_id},
    )
    assert reprojected_manual[0].is_primary is True
    assert reprojected_manual[0].hint_id == 'h-manual-laughter'


def test_pronunciation_projection_carries_gloss_from_primary_or_first_nonempty_in_group():
    """MR Q4: `PronunciationOccurrence.gloss` preserves own gloss or falls back to primary / first non-empty in group."""
    from dataclasses import replace

    b1 = block('first', 0, 'zorp appears first')
    b2 = block('second', 1, 'zorp appears again')

    # 1. Primary has gloss, second has None -> both get primary's gloss.
    first_with = replace(assistance('first', hint='h1'), gloss='загадочный')
    second_none = assistance('second', hint='h2')
    proj1 = project_pronunciations(
        [b1, b2],
        {'first': result('first', first_with), 'second': result('second', second_none)},
    )
    assert [(p.block_id, p.is_primary, p.gloss) for p in proj1] == [
        ('first', True, 'загадочный'),
        ('second', False, 'загадочный'),
    ]

    # 2. Primary has None, second has gloss -> primary inherits first non-empty in group.
    first_none = assistance('first', hint='h1')
    second_with = replace(assistance('second', hint='h2'), gloss='таинственный')
    proj2 = project_pronunciations(
        [b1, b2],
        {'first': result('first', first_none), 'second': result('second', second_with)},
    )
    assert [(p.block_id, p.is_primary, p.gloss) for p in proj2] == [
        ('first', True, 'таинственный'),
        ('second', False, 'таинственный'),
    ]


@pytest.mark.parametrize(("glosses", "expected"), [
    (("отбил", "постучал", "постучал"), "постучал"),
    (("пропал", "ушёл", "утёк"), "ушёл"),
    (("ценный", "очень", "очень"), "ценный"),
    (("очень", "прямо"), None),
    (("редкий", "«ценный».", "ценный"), "ценный"),
])
def test_modal_gloss_overrides_primary(glosses, expected):
    blocks = [block(str(i), i) for i in range(len(glosses))]
    results = {b.id: result(b.id, replace(assistance(b.id), gloss=g)) for b, g in zip(blocks, glosses, strict=True)}
    assert [item.gloss for item in project_pronunciations(blocks, results)] == [expected] * len(glosses)
