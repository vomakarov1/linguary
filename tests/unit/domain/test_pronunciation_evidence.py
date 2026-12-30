"""Pronunciation provenance distinguishes senses from an exact lexicon form."""

from dataclasses import replace

import pytest

from linguary.application.ports.pronunciation import InflectionRule, SourceEntry
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.errors import DomainError, GlossaryError, ProcessingRunError
from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant
from linguary.domain.processing import GlossarySnapshotEntry
from linguary.domain.pronunciation import (
    GLOSSARY_PRONUNCIATION_ATTRIBUTION,
    GLOSSARY_PRONUNCIATION_SOURCE_ID,
    GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    PronunciationAssistance,
    PronunciationEvidence,
)


SNAPSHOT = '972cd67dd5f96bc5660e28070cde26e3928abcd7'


def lexicon_evidence(**changes):
    evidence = PronunciationEvidence(
        source_id='ipa-dict', source_version=f'ipa-dict@{SNAPSHOT}:parser-1',
        entry_id='en_UK.txt:1:queue', sense_id=None, part_of_speech=None,
        dictionary_form='queue', dictionary_ipa='kjuː', attribution='IPA-Dict',
        kind='lexicon_form', license_id='GPL-3.0',
        source_uri=f'https://raw.githubusercontent.com/open-dict-data/ipa-dict/{SNAPSHOT}/data/en_UK.txt',
    )
    return replace(evidence, **changes)


@pytest.mark.parametrize(('variant', 'filename', 'license_id'), [
    ('uk', 'en_UK.txt', 'GPL-3.0'), ('us', 'en_US.txt', 'MIT'),
])
def test_lexicon_form_evidence_has_no_semantic_claim(variant, filename, license_id):
    evidence = lexicon_evidence(
        license_id=license_id,
        source_uri=f'https://raw.githubusercontent.com/open-dict-data/ipa-dict/{SNAPSHOT}/data/{filename}',
    )
    entry = SourceEntry('queue', 'kjuː', variant, None, None, evidence)

    assert evidence.kind == 'lexicon_form'
    assert evidence.sense_id is None
    assert evidence.part_of_speech is None
    assert evidence.lexicon_variant == variant
    assert entry.sense is None
    assert entry.grammatical_form is None
    assert not entry.proper_name_confirmed


def test_dictionary_sense_evidence_stays_strict():
    evidence = PronunciationEvidence(
        'synthetic', 'invented-v1', 'entry', 'sense', 'noun', 'queue', 'kjuː', 'Invented data',
    )
    entry = SourceEntry('queue', 'kjuː', 'uk', 'a line of people', 'singular', evidence)

    assert evidence.kind == 'dictionary_sense'
    assert evidence.license_id is None
    assert evidence.source_uri is None
    assert entry.sense == 'a line of people'
    for changes in ({'sense_id': None}, {'part_of_speech': None}, {'sense_id': ''}):
        with pytest.raises(DomainError):
            replace(evidence, **changes)
    with pytest.raises(ValueError):
        replace(entry, sense=None)
    with pytest.raises(ValueError):
        replace(entry, grammatical_form=None)


@pytest.mark.parametrize('changes', [
    {'kind': 'other'}, {'kind': True}, {'kind': []},
    {'license_id': None}, {'license_id': ''}, {'license_id': True},
    {'source_id': 'other-lexicon'}, {'source_version': 'current'},
    {'source_uri': None}, {'source_uri': ''},
    {'source_uri': 'https://example.com/' + SNAPSHOT + '/data/en_UK.txt'},
    {'source_uri': 'http://raw.githubusercontent.com/open-dict-data/ipa-dict/' + SNAPSHOT + '/data/en_UK.txt'},
    {'source_uri': 'https://raw.githubusercontent.com/open-dict-data/ipa-dict/master/data/en_UK.txt'},
    {'source_uri': 'https://raw.githubusercontent.com/open-dict-data/ipa-dict/' + 'a' * 40 + '/data/en_UK.txt'},
    {'source_uri': 'https://raw.githubusercontent.com/open-dict-data/ipa-dict/' + SNAPSHOT + '/data/en_UK.txt?next=other'},
    {'license_id': 'MIT'},
])
def test_lexicon_form_requires_license_and_pinned_source(changes):
    with pytest.raises(DomainError):
        lexicon_evidence(**changes)


@pytest.mark.parametrize('changes', [
    {'sense_id': 'a line of people'}, {'part_of_speech': 'noun'},
    {'rule_id': 'plural', 'rule_version': '1'},
])
def test_lexicon_form_evidence_rejects_semantic_and_inflection_claims(changes):
    with pytest.raises(DomainError):
        lexicon_evidence(**changes)


@pytest.mark.parametrize('changes', [
    {'sense': 'a line of people'}, {'grammatical_form': 'singular'},
    {'proper_name_confirmed': True}, {'proper_name_confirmed': 1},
    {'inflection_rule': InflectionRule('plural', '1', 'plural', 's', 'z')},
    {'form': 'queues'}, {'ipa': 'kjuːz'}, {'variant': 'us'},
])
def test_lexicon_form_rejects_inflection_and_proper_name_claim(changes):
    entry = SourceEntry('queue', 'kjuː', 'uk', None, None, lexicon_evidence())
    with pytest.raises(ValueError):
        replace(entry, **changes)


def test_lexicon_assistance_variant_matches_its_source_file():
    help = PronunciationAssistance(
        SourceAnchor('block', 0, 5, 'queue'), 'queue', 'kjuː', 'uk', 'hint', lexicon_evidence(),
    )
    with pytest.raises(DomainError):
        replace(help, variant='us')


def test_pronunciation_assistance_allows_case_and_apostrophe_variants_between_anchor_and_dictionary_form():
    capitalized = PronunciationAssistance(
        SourceAnchor('block', 0, 5, 'Queue'), 'queue', 'kjuː', 'uk', 'hint', lexicon_evidence(),
    )
    assert capitalized.anchor.quote == 'Queue'
    assert capitalized.form == capitalized.evidence.dictionary_form == 'queue'
    with pytest.raises(DomainError):
        replace(capitalized, form='Queue')

    us_cant_evidence = lexicon_evidence(
        entry_id="en_US.txt:1:can't",
        dictionary_form="can't",
        dictionary_ipa='ˈkænt',
        license_id='MIT',
        source_uri=f'https://raw.githubusercontent.com/open-dict-data/ipa-dict/{SNAPSHOT}/data/en_US.txt',
    )
    for quote in ("can’t", "Can’t", "can‘t", "canʼt", "CAN'T"):
        assistance = PronunciationAssistance(
            SourceAnchor('block', 0, len(quote), quote),
            "can't",
            'ˈkænt',
            'us',
            'hint',
            us_cant_evidence,
        )
        assert assistance.anchor.quote == quote
        assert assistance.form == "can't"

    with pytest.raises(DomainError):
        PronunciationAssistance(
            SourceAnchor('block', 0, 5, 'can’t'), "can’t", 'ˈkænt', 'us', 'hint', us_cant_evidence,
        )
    with pytest.raises(DomainError):
        PronunciationAssistance(
            SourceAnchor('block', 0, 6, 'queues'), 'queue', 'kjuː', 'uk', 'hint', lexicon_evidence(),
        )
    with pytest.raises(ValueError):
        SourceEntry('can’t', 'ˈkænt', 'us', None, None, us_cant_evidence)


def test_wiktionary_kaikki_evidence_and_proper_noun_invariants():
    base_evidence = PronunciationEvidence(
        source_id='wiktionary-kaikki',
        source_version='wiktionary-kaikki@2026-10-30:parser-1',
        entry_id='uk:1:queue',
        sense_id=None,
        part_of_speech=None,
        dictionary_form='queue',
        dictionary_ipa='kjuː',
        attribution='Wiktionary / Kaikki',
        kind='lexicon_form',
        license_id='CC-BY-SA-4.0',
        source_uri='https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz',
    )
    assert base_evidence.lexicon_variant == 'uk'
    common = SourceEntry('queue', 'kjuː', 'uk', None, None, base_evidence)
    assert not common.proper_name_confirmed
    assert not common.proper_name_requires_mid_sentence

    proper_evidence = replace(
        base_evidence,
        entry_id='uk:2:Hermione',
        part_of_speech='proper_noun',
        dictionary_form='Hermione',
        dictionary_ipa='həˈmaɪəni',
    )
    proper = SourceEntry(
        'Hermione', 'həˈmaɪəni', 'uk', None, None, proper_evidence, proper_name_confirmed=True
    )
    assert proper.proper_name_confirmed
    assert not proper.proper_name_requires_mid_sentence

    homo = SourceEntry(
        'Hermione',
        'həˈmaɪəni',
        'uk',
        None,
        None,
        proper_evidence,
        proper_name_confirmed=True,
        proper_name_requires_mid_sentence=True,
    )
    assert homo.proper_name_requires_mid_sentence

    # Invalid combinations must fail closed.
    with pytest.raises(DomainError):
        replace(base_evidence, part_of_speech='noun')
    with pytest.raises(DomainError):
        replace(base_evidence, license_id='GPL-3.0')
    with pytest.raises(DomainError):
        replace(base_evidence, source_uri='https://example.com/kaikki.jsonl.gz')
    with pytest.raises(DomainError):
        lexicon_evidence(part_of_speech='proper_noun')
    with pytest.raises(ValueError):
        SourceEntry('Hermione', 'həˈmaɪəni', 'uk', None, None, proper_evidence, proper_name_confirmed=False)
    with pytest.raises(ValueError):
        SourceEntry('queue', 'kjuː', 'uk', None, None, base_evidence, proper_name_confirmed=True)
    with pytest.raises(ValueError):
        SourceEntry('queue', 'kjuː', 'uk', None, None, base_evidence, proper_name_requires_mid_sentence=True)


def test_glossary_approved_evidence_and_assistance_invariants():
    evidence = PronunciationEvidence(
        source_id=GLOSSARY_PRONUNCIATION_SOURCE_ID,
        source_version=GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
        entry_id='glossary:McGonagall:uk',
        sense_id=None,
        part_of_speech=None,
        dictionary_form='McGonagall',
        dictionary_ipa='məˈɡɒnəɡəl',
        attribution=GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        kind='glossary_approved',
    )
    assistance = PronunciationAssistance(
        SourceAnchor('b1', 0, 10, 'McGonagall'),
        'McGonagall',
        'məˈɡɒnəɡəl',
        'uk',
        'ph-mcg',
        evidence,
    )
    assert assistance.evidence.kind == 'glossary_approved'
    assert assistance.evidence.lexicon_variant is None

    for changes in (
        {'source_id': 'wiktionary-kaikki'},
        {'source_version': 'book-glossary:v0'},
        {'entry_id': 'concept:1'},
        {'entry_id': 'glossary:'},
        {'sense_id': 's1'},
        {'part_of_speech': 'proper_noun'},
        {'rule_id': 'r1', 'rule_version': '1'},
        {'license_id': 'MIT'},
        {'source_uri': 'https://example.com'},
    ):
        with pytest.raises(DomainError):
            replace(evidence, **changes)

    for bad_ipa in ('əˈhəm', 'bɑːx', 'mə ɡɒnəɡəl'):
        bad_ev = replace(evidence, dictionary_ipa=bad_ipa)
        with pytest.raises(DomainError):
            PronunciationAssistance(
                SourceAnchor('b1', 0, 10, 'McGonagall'),
                'McGonagall',
                bad_ipa,
                'uk',
                'ph-bad',
                bad_ev,
            )


def test_glossary_domain_rejects_pronunciation_ipa_on_suggested_and_blank():
    approved = TermConcept(
        id='c-1',
        book_id='b-1',
        type=ConceptType.PERSON,
        canonical_source_text='McGonagall',
        status=TermStatus.APPROVED,
        pronunciation_ipa='/məˈɡɒnəɡəl/',
        variants=(TermVariant('c-1', 'ru', 'Макгонагалл', TermStatus.APPROVED),),
    )
    assert approved.pronunciation_ipa == '/məˈɡɒnəɡəl/'

    for bad_kwargs in (
        {'status': TermStatus.SUGGESTED, 'pronunciation_ipa': '/məˈɡɒnəɡəl/'},
        {'status': TermStatus.APPROVED, 'pronunciation_ipa': ''},
        {'status': TermStatus.APPROVED, 'pronunciation_ipa': '   '},
    ):
        with pytest.raises(GlossaryError):
            TermConcept(
                id='c-1',
                book_id='b-1',
                type=ConceptType.PERSON,
                canonical_source_text='McGonagall',
                **bad_kwargs,
            )

    entry = GlossarySnapshotEntry(
        source_text='McGonagall',
        translation='Макгонагалл',
        type=ConceptType.PERSON,
        status=TermStatus.LOCKED,
        pronunciation_ipa='/məˈɡɒnəɡəl/',
    )
    assert entry.pronunciation_ipa == '/məˈɡɒnəɡəl/'

    for bad_kwargs in (
        {'status': TermStatus.SUGGESTED, 'pronunciation_ipa': '/məˈɡɒnəɡəl/'},
        {'status': TermStatus.APPROVED, 'pronunciation_ipa': ''},
        {'status': TermStatus.APPROVED, 'pronunciation_ipa': '   '},
    ):
        with pytest.raises(ProcessingRunError):
            GlossarySnapshotEntry(
                source_text='McGonagall',
                translation='Макгонагалл',
                type=ConceptType.PERSON,
                **bad_kwargs,
            )


def test_pronunciation_assistance_gloss_contract():
    base = PronunciationAssistance(
        SourceAnchor('block', 0, 5, 'queue'), 'queue', 'kjuː', 'uk', 'hint', lexicon_evidence(),
    )
    assert base.gloss is None
    with_gloss = replace(base, gloss='очередь')
    assert with_gloss.gloss == 'очередь'
    for bad_gloss in ('', '   ', 123, True):
        with pytest.raises(DomainError):
            replace(base, gloss=bad_gloss)  # type: ignore[arg-type]
