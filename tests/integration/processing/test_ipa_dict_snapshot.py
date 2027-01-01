"""Integrity and phonological invariants of the bundled UK/US pronunciation snapshot."""

from __future__ import annotations

import gzip
import hashlib
from importlib import resources
import json
import re
import time

import pytest

from linguary.adapters.pronunciation.source import (
    SNAPSHOT,
    SOURCE_VERSION,
    UK_SOURCE_ID,
    UK_SOURCE_URI,
    UK_SOURCE_VERSION,
    US_COMMIT,
    US_SOURCE_ID,
    US_SOURCE_URI,
    US_SOURCE_VERSION,
    known_english_words,
)
from linguary.application.layout.ipa_reference import IPA_REFERENCE
from linguary.domain.pronunciation_normalize import (
    _STRESSED_SCHWA_RE,
    syllable_nuclei_count,
    ipa_sanity_issues,
    normalize_display_ipa,
)

SNAPSHOT_DIR = resources.files('linguary.adapters.pronunciation').joinpath('data', SNAPSHOT)
_POSTVOCALIC_R_RE = re.compile(r'r(?![ˈˌ]?[ɪieɛæʌɒɑɔʊuəɜao])')
_ASCII_CONSONANTS = frozenset('bcdfhjklmnpqrstvwz')
_IPA_REF_BY_LEN = tuple(sorted((item.symbol for item in IPA_REFERENCE), key=len, reverse=True))


def _load_uk_rows() -> dict[str, tuple[tuple[str, ...], str]]:
    text = gzip.decompress(SNAPSHOT_DIR.joinpath('en_UK.tsv.gz').read_bytes()).decode('utf-8')
    rows: dict[str, tuple[tuple[str, ...], str]] = {}
    for line in text.splitlines():
        form, field, flag = line.split('\t')
        ipas = tuple(part.strip().strip('/') for part in field.split(','))
        rows[form] = (ipas, flag)
    return rows


def test_snapshot_manifest_hashes_size_and_decompression_speed():
    manifest = json.loads(SNAPSHOT_DIR.joinpath('manifest.json').read_text(encoding='utf-8'))
    assert manifest['schema_version'] == 2
    assert manifest['snapshot'] == SNAPSHOT
    assert manifest['parser_version'] == 2
    assert manifest['source_version'] == SOURCE_VERSION
    assert set(manifest['files']) == {'en_UK.tsv.gz', 'en_US.txt.gz'}

    uk_meta = manifest['files']['en_UK.tsv.gz']
    assert uk_meta['variant'] == 'uk'
    assert uk_meta['source_id'] == UK_SOURCE_ID
    assert uk_meta['source_version'] == UK_SOURCE_VERSION
    assert uk_meta['license_id'] == 'CC-BY-SA-4.0'
    assert uk_meta['source_uri'] == UK_SOURCE_URI
    assert uk_meta['compression'] == 'gzip'
    assert uk_meta['format'] == 'tsv3'
    bf_meta = uk_meta['supplement_and_cross_validation_source']
    assert bf_meta['license_id'] == 'MIT'
    assert 'fallback' in bf_meta['role'] and 'cross-validation' in bf_meta['role']

    us_meta = manifest['files']['en_US.txt.gz']
    assert us_meta['variant'] == 'us'
    assert us_meta['source_id'] == US_SOURCE_ID
    assert us_meta['source_version'] == US_SOURCE_VERSION
    assert us_meta['license_id'] == 'MIT'
    assert us_meta['commit'] == US_COMMIT
    assert us_meta['source_uri'] == US_SOURCE_URI
    assert us_meta['compression'] == 'gzip'
    assert us_meta['format'] == 'tsv2'

    total_gz_bytes = 0
    total_decompress_ms = 0.0
    for filename, record in manifest['files'].items():
        compressed = SNAPSHOT_DIR.joinpath(filename).read_bytes()
        total_gz_bytes += len(compressed)
        assert len(compressed) == record['bytes']
        assert hashlib.sha256(compressed).hexdigest() == record['sha256']

        t0 = time.perf_counter()
        raw = gzip.decompress(compressed)
        total_decompress_ms += (time.perf_counter() - t0) * 1000.0
        assert len(raw) == record['uncompressed_bytes']
        assert hashlib.sha256(raw).hexdigest() == record['uncompressed_sha256']
        assert len(raw.decode('utf-8').splitlines()) == record['lines']

    assert total_gz_bytes <= 2_500_000, f'Combined .gz too large: {total_gz_bytes}'
    assert total_decompress_ms < 250.0, f'Decompression too slow: {total_decompress_ms:.1f}ms'


@pytest.mark.parametrize(('filename', 'expected_tabs'), [('en_UK.tsv.gz', 2), ('en_US.txt.gz', 1)])
def test_snapshot_utf8_and_tab_format(filename, expected_tabs):
    lines = gzip.decompress(SNAPSHOT_DIR.joinpath(filename).read_bytes()).decode('utf-8').splitlines()
    for line in lines:
        assert line.count('\t') == expected_tabs
        parts = line.split('\t')
        assert parts[0]
        assert parts[1]
        if expected_tabs == 2:
            assert parts[2] in {'', 'P', 'P_HOMO'}
        assert '\ufffd' not in line


def test_snapshot_packaged_resources_and_zero_gpl():
    assert SNAPSHOT_DIR.is_dir()
    names = {item.name for item in SNAPSHOT_DIR.iterdir()}
    assert names >= {'manifest.json', 'NOTICE.md', 'LICENSES.txt', 'en_UK.tsv.gz', 'en_US.txt.gz'}
    assert 'en_UK.txt' not in names

    for doc_name in ('manifest.json', 'NOTICE.md', 'LICENSES.txt'):
        content = SNAPSHOT_DIR.joinpath(doc_name).read_text(encoding='utf-8')
        lowered = content.casefold()
        assert 'gpl' not in lowered, f'GPL reference found in {doc_name}'
        assert 'gnu general public license' not in lowered, f'GNU GPL found in {doc_name}'
        assert 'free software foundation' not in lowered, f'FSF found in {doc_name}'


def test_snapshot_notice_and_licenses_cover_uk_and_us():
    notice = SNAPSHOT_DIR.joinpath('NOTICE.md').read_text(encoding='utf-8')
    assert 'en_UK.tsv.gz' in notice and 'CC-BY-SA-4.0' in notice
    assert 'en_US.txt.gz' in notice and 'MIT' in notice
    assert f'https://github.com/open-dict-data/ipa-dict/tree/{US_COMMIT}' in notice
    for source in ('Wiktionary', 'Kaikki', 'Britfone', 'ipa-dict', 'CMUdict-IPA', 'syllabify', 'CMUdict'):
        assert source in notice

    licenses = SNAPSHOT_DIR.joinpath('LICENSES.txt').read_text(encoding='utf-8')
    assert 'Creative Commons Attribution-ShareAlike 4.0 International' in licenses
    assert 'https://creativecommons.org/licenses/by-sa/4.0/' in licenses
    for copyright_notice in (
        'Copyright (c) Jose Llarena',
        'Copyright (c) 2016 dohliam',
        'Copyright (c) 2016 Lingliang Zhang',
        'Copyright (c) 2012-2013 Kyle Gorman <gormanky@ohsu.edu>',
        'Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.',
    ):
        assert copyright_notice in licenses
    assert licenses.count('Permission is hereby granted, free of charge') == 4


def test_uk_snapshot_phonological_invariants_zero_sanity_issues_and_non_rhotic():
    rows = _load_uk_rows()
    assert len(rows) > 100_000
    uk_ing_hard_g_raw_count = 0
    for form, (ipas, _flag) in rows.items():
        for ipa in ipas:
            assert not re.search(r"(?<=[bcdfɡkpstvzðθʃʒ])l[dz]?$", ipa), (form, ipa)
            if (len(ipas) == 1 and syllable_nuclei_count(ipa) == 2
                    and re.search(r"(?<![aeɔ])ɪ[dz]$", ipa)
                    and form.casefold().endswith("ed" if ipa.endswith("d") else "s")
                    and not re.match(r"^[^aeiouɪɛæɑɒɔʊʌɜə]*ə(?!ʊ)", ipa)):
                assert "ˈ" in ipa or "ˌ" in ipa, (form, ipa)
            all_raw_issues = ipa_sanity_issues(f'/{ipa}/', variant='uk')
            if 'uk_ing_hard_g' in all_raw_issues:
                uk_ing_hard_g_raw_count += 1
            raw_issues = tuple(
                issue
                for issue in all_raw_issues
                if issue != 'secondary_without_primary_stress'
            )
            assert raw_issues == (), f'Raw sanity issues for {form} /{ipa}/: {raw_issues}'
            normalized = normalize_display_ipa(ipa, variant='uk', form=form)
            norm_issues = ipa_sanity_issues(normalized, variant='uk')
            assert norm_issues == (), f'Normalized sanity issues for {form} {normalized}: {norm_issues}'
            assert 'ɝ' not in ipa and 'ɚ' not in ipa and 'oʊ' not in ipa, (form, ipa)
            assert 'ʌɪ' not in ipa, f'Archaic PRICE diphthong ʌɪ in {form} /{ipa}/'
            assert _POSTVOCALIC_R_RE.search(ipa) is None, f'Rhotic UK IPA: {form} /{ipa}/'
            idx = 0
            while idx < len(ipa):
                matched = next((sym for sym in _IPA_REF_BY_LEN if ipa.startswith(sym, idx)), None)
                if matched is not None:
                    idx += len(matched)
                else:
                    assert ipa[idx] in _ASCII_CONSONANTS, f'Uncovered symbol {ipa[idx]!r} in {form} /{ipa}/'
                    idx += 1
    assert uk_ing_hard_g_raw_count == 0


def test_all_uk_and_us_rows_normalized_zero_secondary_without_primary_and_zero_new_stressed_schwa():
    """All 256,721 UK + US dictionary rows normalize with 0 secondary-without-primary and 0 new stressed schwas."""
    total_rows = 0
    secondary_without_primary: list[tuple[str, str, str]] = []
    new_stressed_schwas: list[tuple[str, str, str]] = []
    observed: dict[tuple[str, str], tuple[str, ...]] = {}
    targets = {
        ('uk', 'moustache'),
        ('us', 'supplemented'),
        ('us', 'unpaved'),
        ('us', 'des'),
    }

    for filename, variant in (('en_UK.tsv.gz', 'uk'), ('en_US.txt.gz', 'us')):
        lines = gzip.decompress(SNAPSHOT_DIR.joinpath(filename).read_bytes()).decode('utf-8').splitlines()
        total_rows += len(lines)
        for line in lines:
            parts = line.split('\t')
            form, ipa_field = parts[0], parts[1]
            normalized_parts: list[str] = []
            for raw_part in ipa_field.split(','):
                stripped = raw_part.strip().strip('/')
                if not stripped:
                    continue
                had_stressed_schwa = _STRESSED_SCHWA_RE.search(stripped.replace('ɐ', 'ə')) is not None
                normalized = normalize_display_ipa(stripped, variant=variant, form=form)
                normalized_parts.append(normalized)
                issues = ipa_sanity_issues(normalized, variant=variant)
                if 'secondary_without_primary_stress' in issues:
                    secondary_without_primary.append((variant, form, normalized))
                if not had_stressed_schwa and 'stressed_schwa' in issues:
                    new_stressed_schwas.append((variant, form, normalized))
            if (variant, form) in targets:
                observed[(variant, form)] = tuple(normalized_parts)

    assert total_rows == 256_721
    assert secondary_without_primary == []
    assert new_stressed_schwas == []
    assert observed[('uk', 'moustache')] == ('/məˈstɑːʃ/',)
    assert observed[('us', 'supplemented')] == ('/ˌsəpləˈmɛntɪd/',)
    assert observed[('us', 'unpaved')] == ('/ˌəˈpeɪvd/',)
    assert observed[('us', 'des')] == ('/dɛs/', '/dɪ/')


def test_uk_snapshot_control_words_homographs_proper_nouns_and_known_words():
    rows = _load_uk_rows()

    # Previously missing 16 literary words are all present.
    for word in (
        'ache', 'wednesday', 'february', 'corps', 'rendezvous', 'bourgeois',
        'slough', 'gaol', 'suite', 'worsted', 'pique', 'soiree',
        'wreathe', 'elixirs', 'snickered', 'coup',
    ):
        assert word in rows, f'Missing control word: {word}'

    # Previously broken eSpeak-ng words have accurate RP pronunciations.
    expected_rp = {
        'almond': 'ˈɑːmənd',
        'victuals': 'ˈvɪtəlz',
        'chauffeur': 'ˈʃəʊfə',
        'reservoir': 'ˈrɛzəvwɑː',
        'sovereign': 'ˈsɒvrɪn',
        'onomatopoeia': 'ˌɒnəˌmætəˈpiːə',
        'wrath': 'rɒθ',
        'laughed': 'lɑːft',
        'trousers': 'ˈtraʊzəz',
        'scissors': 'ˈsɪzəz',
        'chorused': 'ˈkɔːrəst',
        'photographs': 'ˈfəʊtəˌɡrɑːfs',
        'raspberry': 'ˈrɑːzbəri',
        'once': 'wʌns',
        'handsome': 'ˈhænsəm',
    }
    for word, expected_ipa in expected_rp.items():
        assert word in rows, f'Missing fixed word: {word}'
        assert rows[word][0] == (expected_ipa,), f'{word}: expected {expected_ipa}, got {rows[word]}'

    # Homographs across distinct POS/senses keep multiple distinct IPAs.
    for homograph in ('lead', 'tear', 'bow', 'wind', 'row', 'close', 'minute', 'live', 'present', 'record', 'the', 'read'):
        assert homograph in rows and len(rows[homograph][0]) >= 2, f'Homograph collapsed: {homograph} -> {rows.get(homograph)}'

    # Dictionary-confirmed proper nouns (P and P_HOMO).
    for proper_word in ('Hermione', 'Edinburgh', 'Thames', 'Worcestershire', 'Beauchamp', 'Hogwarts'):
        assert proper_word in rows and rows[proper_word][1] == 'P', f'Expected P for {proper_word}: {rows.get(proper_word)}'
    for homo_proper in ('Reading', 'Polish', 'Bath'):
        assert homo_proper in rows and rows[homo_proper][1] == 'P_HOMO', f'Expected P_HOMO for {homo_proper}: {rows.get(homo_proper)}'
    for absent_name in ('McGonagall', 'Hagrid', 'Gryffindor', 'Dumbledore', 'Cauldron'):
        assert absent_name not in rows, f'Unexpected proper entry: {absent_name}'

    # known_english_words() preserves >=147k forms including British spellings.
    words = known_english_words()
    assert len(words) >= 147_000
    for expected in ('colourful', 'realise', 'travelling', 'flavour', 'colour', 'gaol', 'color', 'i'):
        assert expected in words


def test_uk_snapshot_guards_against_truncated_compounds_unstressed_nurse_and_archaic_price():
    rows = _load_uk_rows()

    # Multi-word "Alternative spelling/form of ..." compounds must never inherit only the first word's IPA.
    truncated_first_word = {
        'air-conditioner': ('eə',),
        'air-raid': ('eə',),
        'centre-forward': ('ˈsɛntə',),
        'almondmilk': ('ˈɑːmənd',),
        'airstrike': ('eə',),
        'airstrikes': ('eəz',),
    }
    for compound, bad_ipa in truncated_first_word.items():
        if compound in rows:
            assert rows[compound][0] != bad_ipa, f'Truncated compound IPA: {compound} -> {rows[compound]}'

    # True single-word BrE spelling variants remain intact.
    for bre_word in ('colour', 'colourful', 'flavour', 'realise', 'organise', 'analyse', 'enrol', 'anaesthetise', 'woollen'):
        assert bre_word in rows, f'Missing BrE spelling variant: {bre_word}'

    # Unstressed /əː/ and Britfone-confirmed unstressed /ɜː/ normalize to /ə/, never false stressed /ɜː/.
    expected_unstressed_schwa = {
        'handkerchief': 'ˈhæŋkətʃɪf',
        'future': 'ˈfjuːtʃə',
        'feature': 'ˈfiːtʃə',
        'disaster': 'dɪˈzɑːstə',
        'finger': 'ˈfɪŋɡə',
        'actor': 'ˈæktə',
        'centre': 'ˈsɛntə',
        'center': 'ˈsɛntə',
        'capture': 'ˈkæptʃə',
        'lavender': 'ˈlævəndə',
        'backwards': 'ˈbækwədz',
        'inspector': 'ɪnˈspɛktə',
    }
    for word, expected_ipa in expected_unstressed_schwa.items():
        assert rows.get(word) == ((expected_ipa,), ''), f'{word}: expected {expected_ipa}, got {rows.get(word)}'

    # Genuine stressed NURSE /ɜː/ is preserved.
    for word, expected_ipa in {
        'work': 'wɜːk',
        'bird': 'bɜːd',
        'nurse': 'nɜːs',
        'curtain': 'ˈkɜːtən',
    }.items():
        assert rows.get(word) == ((expected_ipa,), ''), f'{word}: expected {expected_ipa}, got {rows.get(word)}'

    # Conservative RP /ʌɪ/ normalized to IPA_REFERENCE /aɪ/.
    for name, expected_ipa in {
        'Chimera': 'kaɪˈmɪərə',
        'Highbury': 'ˈhaɪbəri',
        'Highgate': 'haɪɡeɪt',
    }.items():
        assert name in rows and rows[name][0] == (expected_ipa,), f'{name}: got {rows.get(name)}'

    # WS-3 display errata normalize all 11 defective Kaikki UK entries with zero sanity issues.
    ws3_uk_errata = {
        'berserk': '/bəˈzɜːk/',
        'whisper': '/ˈwɪspə/',
        'whispers': '/ˈwɪspəz/',
        'whispering': '/ˈwɪspərɪŋ/',
        'nephew': '/ˈnɛfjuː/',
        'nephews': '/ˈnɛfjuːz/',
        'portrait': '/ˈpɔːtrət/',
        'portraits': '/ˈpɔːtrəts/',
        'tureen': '/tjʊəˈriːn/',
        'tureens': '/tjʊəˈriːnz/',
        'merry': '/ˈmɛri/',
    }
    for word, expected_display in ws3_uk_errata.items():
        assert word in rows and len(rows[word][0]) == 1, (word, rows.get(word))
        normalized = normalize_display_ipa(rows[word][0][0], variant='uk', form=word)
        assert normalized == expected_display, (word, rows[word][0][0], normalized)
        assert ipa_sanity_issues(normalized, variant='uk') == (), (word, normalized)


def test_generator_stresses_only_syllabic_inflections_of_strong_monosyllables():
    from pathlib import Path
    from runpy import run_path

    generator = run_path(str(Path(__file__).resolve().parents[3] / "scripts/build_pronunciation_snapshot.py"))
    derive_ed = generator["_derive_ed_ipa"]
    derive_s = generator["_derive_s_ipa"]
    assert derive_ed("sɛnt") == "ˈsɛntɪd"
    assert derive_ed("bləʊt") == "ˈbləʊtɪd"
    assert derive_ed("sənt") == "səntɪd"
    assert derive_s("wɪtʃ") == "ˈwɪtʃɪz"
    assert derive_s("kæt") == "kæts"
    assert not generator["_is_valid_rp_ipa"]("sɛntɪd")
