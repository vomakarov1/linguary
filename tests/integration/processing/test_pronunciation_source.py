"""Source contracts and the pinned local pronunciation snapshot."""
from dataclasses import replace

import pytest

from linguary.adapters.pronunciation.source import DisabledPronunciationSource
from linguary.application.ports.pronunciation import InflectionRule, SourceEntry, SourceLookupResult, valid_lookup_form
from linguary.domain.pronunciation import PronunciationEvidence


def entry(*, form='zorp', ipa='zɔːp', variant='uk', sense='invented action', grammar='present'):
    return SourceEntry(form=form, ipa=ipa, variant=variant, sense=sense,
        grammatical_form=grammar, evidence=PronunciationEvidence(
            source_id='synthetic', source_version='test-1', entry_id='entry-1',
            sense_id=sense, part_of_speech='verb', dictionary_form=form,
            dictionary_ipa=ipa, attribution='Invented test data'))


def test_pronunciation_source_variant_and_sense():
    uk = entry()
    us = replace(uk, variant='us', ipa='zɔp', evidence=replace(uk.evidence, dictionary_ipa='zɔp'))
    other = replace(uk, sense='invented object', evidence=replace(uk.evidence, sense_id='sense-2', part_of_speech='noun'))
    found = SourceLookupResult.found((uk, us, other))
    assert found.status == 'found'
    assert {item.variant for item in found.entries} == {'uk', 'us'}
    assert {item.evidence.part_of_speech for item in found.entries} == {'verb', 'noun'}
    assert len({item.sense for item in found.entries}) == 2


def test_pronunciation_source_missing_vs_unavailable():
    assert SourceLookupResult.missing().status == 'missing'
    assert SourceLookupResult.unavailable('temporary_failure').status == 'unavailable'
    with pytest.raises(ValueError):
        SourceLookupResult(status='found')
    with pytest.raises(ValueError):
        SourceLookupResult(status='missing', entries=(entry(),))


@pytest.mark.parametrize('form', ['https://untrusted.invalid/entry', '//127.0.0.1', 'file:///tmp/source', 'zorp?url=x', 'two words', ''])
async def test_pronunciation_source_rejects_untrusted_url(form):
    assert not valid_lookup_form(form)
    assert (await DisabledPronunciationSource().lookup(form, 'uk')).status == 'unavailable'


async def test_pronunciation_disabled_source_skips():
    assert valid_lookup_form('zorp')
    assert valid_lookup_form("zorp’s")
    result = await DisabledPronunciationSource().lookup('zorp', 'us')
    assert result.status == 'unavailable'
    assert result.reason == 'source_disabled'
    assert result.entries == ()


def test_pronunciation_source_inflection_rule_checks_form_ipa_and_version():
    base = entry()
    rule = InflectionRule(id='test-past', version='1', grammatical_form='past',
                          form_suffix='ed', ipa_suffix='t')
    derived = replace(base, form='zorped', ipa='zɔːpt', grammatical_form='past',
        evidence=replace(base.evidence, rule_id=rule.id, rule_version=rule.version),
        inflection_rule=rule)
    assert rule.confirms(derived)
    assert not rule.confirms(replace(derived, ipa='zɔːpd'))
    assert not rule.confirms(replace(derived, form='zorps'))
    assert not rule.confirms(replace(derived, evidence=replace(derived.evidence, rule_version='2')))
    assert not replace(rule, base_form_suffix='x').confirms(derived)


async def test_ipa_dict_uk_us_exact_lookup():
    from linguary.adapters.pronunciation.source import (
        IpaDictPronunciationSource,
        UK_SOURCE_ID,
        UK_SOURCE_VERSION,
        US_SOURCE_ID,
        US_SOURCE_VERSION,
    )
    source = IpaDictPronunciationSource()
    uk = await source.lookup('colonel', 'uk')
    us = await source.lookup('colonel', 'us')
    assert [item.ipa for item in uk.entries] == ['ˈkɜːnəl']
    assert [item.ipa for item in us.entries] == ['ˈkɝnəɫ']
    assert all(
        item.evidence.kind == 'lexicon_form'
        and item.sense is None
        and item.evidence.source_id == UK_SOURCE_ID
        and item.evidence.source_version == UK_SOURCE_VERSION
        and item.evidence.license_id == 'CC-BY-SA-4.0'
        for item in uk.entries
    )
    assert all(
        item.evidence.kind == 'lexicon_form'
        and item.sense is None
        and item.evidence.source_id == US_SOURCE_ID
        and item.evidence.source_version == US_SOURCE_VERSION
        and item.evidence.license_id == 'MIT'
        for item in us.entries
    )
    assert (await source.lookup('Colonel', 'uk')).status == 'missing'
    assert (await source.lookup('colonel', 'au')).status == 'missing'

    # Dictionary-confirmed UK proper nouns carry proper_name flags.
    hermione = await source.lookup('Hermione', 'uk')
    assert hermione.status == 'found'
    h_entry, = hermione.entries
    assert h_entry.ipa == 'həˈmaɪəni'
    assert h_entry.proper_name_confirmed is True
    assert h_entry.proper_name_requires_mid_sentence is False
    assert h_entry.evidence.part_of_speech == 'proper_noun'

    reading = await source.lookup('Reading', 'uk')
    assert reading.status == 'found'
    r_entry, = reading.entries
    assert r_entry.ipa == 'ˈrɛdɪŋ'
    assert r_entry.proper_name_confirmed is True
    assert r_entry.proper_name_requires_mid_sentence is True
    assert r_entry.evidence.part_of_speech == 'proper_noun'


@pytest.mark.parametrize('field, expected', [
    ('/ðə, ði/', ('ðə', 'ði')),
    ('/ˈɹɛd/, /ˈɹid/', ('ˈɹɛd', 'ˈɹid')),
    ('/ðə/, /ðə/', ('ðə',)),
])
def test_ipa_dict_all_alternatives_in_one_or_many_wrappers(field, expected):
    from linguary.adapters.pronunciation.source import _parse_pronunciations
    assert _parse_pronunciations(field) == expected


def test_ipa_dict_duplicate_rows_union_before_selection():
    from linguary.adapters.pronunciation.source import _parse_rows
    entries = _parse_rows('zorp\t/zɔːp/\nzorp\t/zɔːp/, /zɛp/\n', 'uk')['zorp']
    assert [ipa for ipa, line in entries] == ['zɔːp', 'zɛp']
    assert [line for ipa, line in entries] == [1, 2]


@pytest.mark.parametrize('field', ['/zɔːp/, /?/', '/zɔːp, /', '/zɔːp/ garbage', '/zɔː(p)/'])
def test_ipa_dict_invalid_alternative_never_becomes_unique(field):
    from linguary.adapters.pronunciation.source import _parse_rows
    rows = _parse_rows(f'zorp\t/zɔːp/\nzorp\t{field}\n', 'uk')
    assert rows['zorp'] == ()


def test_parse_flagged_rows_validates_flags_and_conflicting_duplicates():
    from linguary.adapters.pronunciation.source import _parse_flagged_rows
    index, flags = _parse_flagged_rows('Hermione\t/həˈmaɪəni/\tP\nReading\t/ˈrɛdɪŋ/\tP_HOMO\nqueue\t/kjuː/\t\n', 'uk')
    assert flags == {'Hermione': 'P', 'Reading': 'P_HOMO', 'queue': ''}
    assert index['Hermione'] == (('həˈmaɪəni', 1),)

    conflict_index, conflict_flags = _parse_flagged_rows('Reading\t/ˈrɛdɪŋ/\tP\nReading\t/ˈrɛdɪŋ/\tP_HOMO\n', 'uk')
    assert conflict_index['Reading'] == ()
    assert conflict_flags['Reading'] == ''

    with pytest.raises(ValueError, match='invalid snapshot row'):
        _parse_flagged_rows('Hermione\t/həˈmaɪəni/\tBAD_FLAG\n', 'uk')


@pytest.mark.parametrize('missing', [False, True])
async def test_ipa_dict_corrupt_or_missing_resource_is_unavailable(monkeypatch, missing):
    from linguary.adapters.pronunciation import source as module
    original = module._read_resource
    calls = []
    def damaged(filename):
        if filename == 'en_UK.tsv.gz':
            calls.append(filename)
            if missing:
                raise FileNotFoundError(filename)
            return b'corrupted'
        return original(filename)
    module._load_index.cache_clear()
    monkeypatch.setattr(module, '_read_resource', damaged)
    try:
        source = module.IpaDictPronunciationSource()
        assert (await source.lookup('queue', 'uk')).status == 'unavailable'
        assert (await source.lookup('queue', 'uk')).status == 'unavailable'
        assert calls == ['en_UK.tsv.gz', 'en_UK.tsv.gz']
    finally:
        module._load_index.cache_clear()


async def test_ipa_dict_no_network(monkeypatch):
    import socket
    from linguary.adapters.pronunciation import source as module
    def no_network(*args, **kwargs):
        raise AssertionError('dictionary lookup must stay local')
    monkeypatch.setattr(socket, 'create_connection', no_network)
    module._load_index.cache_clear()
    assert (await module.IpaDictPronunciationSource().lookup('queue', 'uk')).status == 'found'


async def test_resolve_pronunciation_anchor_and_ipa_dict_accept_typographic_apostrophe():
    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource
    from linguary.application.llm_dto import PronunciationAnchorResponse
    from linguary.application.validators.pronunciation import resolve_pronunciation_anchor

    for form in ("can't", 'can’t', 'can‘t', 'canʼt'):
        assert valid_lookup_form(form)
    assert not valid_lookup_form('ʼ')

    source = IpaDictPronunciationSource()
    for query in ('can’t', 'can‘t', 'canʼt'):
        result = await source.lookup(query, 'us')
        assert result.status == 'found'
        matched, = result.entries
        assert matched.form == "can't"
        assert matched.evidence.dictionary_form == "can't"
        assert matched.ipa == 'ˈkænt'

    assert (await source.lookup('Can’t', 'us')).status == 'missing'

    texts = {'b1': 'He can’t, she can‘t, they canʼt; Colonel waited.'}
    used_spans: set[tuple[str, int, int]] = set()
    resolved_quotes = [
        resolve_pronunciation_anchor(
            PronunciationAnchorResponse('b1', "can't"), texts, used_spans=used_spans
        )
        for _ in range(3)
    ]
    for item in resolved_quotes:
        item.validate(texts)
    assert [item.quote for item in resolved_quotes] == ['can’t', 'can‘t', 'canʼt']

    colonel_anchor = resolve_pronunciation_anchor(
        PronunciationAnchorResponse('b1', 'colonel'), texts, used_spans=used_spans
    )
    colonel_anchor.validate(texts)
    assert colonel_anchor.quote == 'Colonel'
