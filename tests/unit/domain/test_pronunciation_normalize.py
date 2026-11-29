"""Tests for pure domain IPA display normalization and lemma deduplication keys."""

from __future__ import annotations

import pytest

from linguary.domain.pronunciation_normalize import (
    normalize_display_ipa,
    pronunciation_lemma_key,
)


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "form", "expected"),
    [
        # Stress shift to syllable onset + monosyllabic primary stress stripping.
        ("/bˈeə/", "uk", "bear", "/beə/"),
        ("bˈeə", "uk", "bear", "/beə/"),
        ("/θɹˈuː/", "uk", "through", "/θruː/"),
        ("/stɹˈeɪt/", "uk", "straight", "/streɪt/"),
        ("/kˈæstəl/", "uk", "castle", "/ˈkæstəl/"),
        ("/kˈɑːsəl/", "uk", "castle", "/ˈkɑːsəl/"),
        ("/kˈɜːnəl/", "uk", "colonel", "/ˈkɜːnəl/"),
        ("/kjˈuː/", "uk", "queue", "/kjuː/"),
        ("/ˈkju/", "us", "queue", "/kju/"),
        ("/ˈzɔːp/", "uk", "zorp", "/zɔːp/"),
        ("/ˈzɛp/", "uk", "zorp", "/zɛp/"),
        # Monosyllabic iə -> ɪə diphthongs drop primary stress.
        ("/bˈiəd/", "uk", "beard", "/bɪəd/"),
        ("/fˈiəs/", "uk", "fierce", "/fɪəs/"),
        ("/wˈiəd/", "uk", "weird", "/wɪəd/"),
        # Already onset-placed US stress must not be corrupted.
        ("/kənˈtɹoʊl/", "us", "control", "/kənˈtroʊl/"),
        ("/ˈkɜː.nəl/", "uk", "colonel", "/ˈkɜː.nəl/"),
        ("/ˌɑːftəˈnuːn/", "uk", "afternoon", "/ˌɑːftəˈnuːn/"),
        # -ed devoicing after voiceless consonants ([pkfʃ]|tʃ)d$ -> \1t.
        ("/lˈɑːfd/", "uk", "laughed", "/lɑːft/"),
        ("/kˈɒfd/", "uk", "coughed", "/kɒft/"),
        ("/dˈɪʃd/", "uk", "dished", "/dɪʃt/"),
        ("/ˈɑːtʃd/", "uk", "arched", "/ɑːtʃt/"),
        ("/ɪlˈəʊpd/", "uk", "eloped", "/ɪˈləʊpt/"),
        # -ed after s: voiceless -> st$, voiced errata -> zd$.
        ("/fˈeɪsd/", "uk", "faced", "/feɪst/"),
        ("/nˈəʊtɪsd/", "uk", "noticed", "/ˈnəʊtɪst/"),
        ("/pɹˈɒmɪsd/", "uk", "promised", "/ˈprɒmɪst/"),
        ("/ɐmjˈuːsd/", "uk", "amused", "/əˈmjuːzd/"),
        ("/ɐbjˈuːsd/", "uk", "abused", "/əˈbjuːzd/"),
        ("/ɛkskjˈuːsd/", "uk", "excused", "/ɛksˈkjuːzd/"),
        ("/mjˈuːsd/", "uk", "mused", "/mjuːzd/"),
        ("/ɹɪhˈaʊsd/", "uk", "rehoused", "/rɪˈhaʊzd/"),
        ("/bɪmjˈuːsd/", "uk", "bemused", "/bɪˈmjuːzd/"),
        ("/kəɹˈaʊsd/", "uk", "caroused", "/kəˈraʊzd/"),
        ("/dɪsɐbjˈuːsd/", "uk", "disabused", "/dɪsəˈbjuːzd/"),
        ("/ɛnθjˈuːsd/", "uk", "enthused", "/ɛnˈθjuːzd/"),
        ("/ɛspˈaʊsd/", "uk", "espoused", "/ɛˈspaʊzd/"),
        ("/ɡɛtəʊˈaɪsd/", "uk", "ghettoised", "/ɡɛtəʊˈaɪzd/"),
        ("/ʌnɐmjˈuːsd/", "uk", "unamused", "/ʌnəˈmjuːzd/"),
        # -ed after θ: voiceless -> θt$, voiced errata -> ðd$, US writhed -> raɪðd.
        ("/bˈɜːθd/", "uk", "berthed", "/bɜːθt/"),
        ("/fɹˈɒθd/", "uk", "frothed", "/frɒθt/"),
        ("/sˈaɪθd/", "uk", "scythed", "/saɪðd/"),
        ("/sˈiːθd/", "uk", "seethed", "/siːðd/"),
        ("/tˈiːθd/", "uk", "teethed", "/tiːðd/"),
        ("/ˈɹɪθd/", "us", "writhed", "/raɪðd/"),
        ("/ɹˈaɪðd/", "uk", "writhed", "/raɪðd/"),
        # Rare en_UK.txt characters normalized cleanly.
        ("/kwˈɑːsɑ̃/", "uk", "croissant", "/ˈkwɑːsɑ/"),
        ("/ˈɑːɡʲaɪl/", "uk", "argyll", "/ˈɑːɡjaɪl/"),
        ("/ɬænˈəʊz/", "uk", "llanos", "/læˈnəʊz/"),
        # Narrow US/UK symbols ɹ, ɫ, ɐ normalized cleanly.
        ("/wˈɪspɐ/", "uk", "whisper", "/ˈwɪspə/"),
        ("/ˈkæsəɫ/", "us", "castle", "/ˈkæsəl/"),
        ("/jˈɔːnd/", "uk", "yawned", "/jɔːnd/"),
    ],
)
def test_normalize_display_ipa(
    raw_ipa: str, variant: str, form: str | None, expected: str
) -> None:
    assert normalize_display_ipa(raw_ipa, variant=variant, form=form) == expected


def test_normalize_display_ipa_multi_word_and_without_form() -> None:
    assert normalize_display_ipa("/lˈʌntʃ ɹuːm/", variant="uk") == "/lʌntʃ ruːm/"
    assert normalize_display_ipa("  /ðə, ði/  ", variant="uk") == "/ðə, ði/"
    # Without form, -ed voicing rules are not applied.
    assert normalize_display_ipa("/lˈɑːfd/", variant="uk") == "/lɑːfd/"


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        ("whisper", "whisper"),
        ("Whispered", "whisper"),
        ("whispering", "whisper"),
        ("whispers", "whisper"),
        ("Harry's", "harry"),
        ("Harry’s", "harry"),
        ("hurries", "hurry"),
        ("hurried", "hurry"),
        ("stopping", "stop"),
        ("stopped", "stop"),
        ("running", "run"),
        ("watches", "watch"),
        ("brushes", "brush"),
        ("boxes", "box"),
        ("buzzes", "buzz"),
        ("glasses", "glass"),
        ("glass", "glass"),
        ("colonel", "colonel"),
        ("colonels", "colonel"),
        ("queue", "queue"),
        ("queues", "queue"),
        ("cat", "cat"),
        ("gas", "gas"),
        ("king", "king"),
        ("shed", "shed"),
        ("yawned", "yawn"),
        ("yawning", "yawn"),
        ("yawn", "yawn"),
    ],
)
def test_pronunciation_lemma_key(form: str, expected: str) -> None:
    assert pronunciation_lemma_key(form) == expected


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "form", "expected"),
    [
        pytest.param("/tɹˈaɪʌmfz/", "uk", "triumphs", "/ˈtraɪʌmfs/", id="uk-triumphs"),
        pytest.param("/lˈɑːfz/", "uk", "laughs", "/lɑːfs/", id="uk-laughs"),
        pytest.param("/kˈɒfz/", "uk", "coughs", "/kɒfs/", id="uk-coughs"),
        pytest.param("/ˈeɪkz/", "uk", "aches", "/eɪks/", id="uk-aches"),
        pytest.param("/tʃˈɛkz/", "uk", "cheques", "/tʃɛks/", id="uk-cheques"),
        pytest.param("/ˈpoʊpz/", "us", "popes", "/poʊps/", id="us-popes"),
        pytest.param("/ˈbɑbˌkætz/", "us", "bobcats", "/ˈbɑbˌkæts/", id="us-bobcats"),
        pytest.param("/ˈfaɪtz/", "us", "fight's", "/faɪts/", id="us-possessive-fights"),
        pytest.param("/mˈɒθz/", "uk", "moths", "/mɒθs/", id="uk-voiceless-theta-s"),
        pytest.param("/dˈɒɡz/", "uk", "dogs", "/dɒɡz/", id="voiced-dogs-unchanged"),
        pytest.param("/tɹˈɛfz/", "uk", "trefz", "/trɛfz/", id="non-s-trefz-unchanged"),
    ],
)
def test_normalize_display_ipa_fixes_voiceless_s_suffix(
    raw_ipa: str, variant: str, form: str, expected: str
) -> None:
    assert normalize_display_ipa(raw_ipa, variant=variant, form=form) == expected
