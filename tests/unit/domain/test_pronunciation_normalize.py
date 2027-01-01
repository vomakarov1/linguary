"""Tests for pure domain IPA display normalization and lemma deduplication keys."""

from __future__ import annotations

import pytest

from linguary.domain.errors import DomainError
from linguary.domain.pronunciation_normalize import (
    LEARNER_IPA_REFERENCE_SYMBOLS,
    _longest_onset_suffix,
    are_pronunciation_cognates,
    ipa_sanity_issues,
    is_missing_polysyllabic_stress,
    is_opaque_proper_name,
    normalize_display_ipa,
    phonetic_difficulty_score,
    pronunciation_lemma_key,
    validate_learner_ipa,
    validate_phrase_learner_ipa,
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
        # Secondary stress `ˌ` without primary `ˈ` promotes to primary before monosyllable strip.
        ("/məˌstɑːʃ/", "uk", "moustache", "/məˈstɑːʃ/"),
        ("/ˌsəpləˌmɛntɪd/", "us", "supplemented", "/ˌsəpləˈmɛntɪd/"),
        ("/ˌəˌpeɪvd/", "us", "unpaved", "/ˌəˈpeɪvd/"),
        ("/ˌdɪ/", "us", "des", "/dɪ/"),
        ("/ˌkrɪŋklˌkrɪtə/", "uk", "crinklecritter", "/ˈkrɪŋklˌkrɪtə/"),
        # Fallback to first `ˌ` only when every `ˌ` precedes schwa.
        ("/ˌəbə/", "uk", None, "/ˈəbə/"),
        ("/ˌəˌə/", "uk", None, "/ˈəˌə/"),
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


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "form", "expected"),
    [
        # Prefix boundary preservation (un-, dis-, mis-), including secondary stress.
        pytest.param("/ʌnˈeɪbəl/", "uk", "unable", "/ʌnˈeɪbəl/", id="un-unable"),
        pytest.param("/ʌnjˈuːʒuːəli/", "uk", "unusually", "/ʌnˈjuːʒuːəli/", id="un-unusually"),
        pytest.param("/ˌʌnˈɛndɪŋ/", "uk", "unending", "/ˌʌnˈɛndɪŋ/", id="un-sec-unending"),
        pytest.param("/ˌʌnˈɪndʒəd/", "uk", "uninjured", "/ˌʌnˈɪndʒəd/", id="un-sec-uninjured"),
        pytest.param("/dˌɪsˈeɪbəld/", "uk", "disabled", "/ˌdɪsˈeɪbəld/", id="dis-sec-disabled"),
        pytest.param(
            "/ˌdɪsˈhɑɹtənɪŋ/", "us", "disheartening", "/ˌdɪsˈhɑrtənɪŋ/", id="dis-sec-disheartening-us"
        ),
        pytest.param(
            "/dɪshˈɑːtənɪŋ/", "uk", "disheartening", "/dɪsˈhɑːtənɪŋ/", id="dis-disheartening-uk"
        ),
        pytest.param(
            "/mɪsˈænθɹəʊp/", "uk", "misanthrope", "/mɪsˈænθrəʊp/", id="mis-misanthrope"
        ),
        pytest.param("/ˌmɪsˈhɝd/", "us", "misheard", "/ˌmɪsˈhɝd/", id="mis-sec-misheard-us"),
        pytest.param("/mˌɪsˈhɜːd/", "uk", "misheard", "/ˌmɪsˈhɜːd/", id="mis-sec-misheard-uk"),
        pytest.param("/mɪshˈɜːd/", "uk", "misheard", "/mɪsˈhɜːd/", id="mis-misheard-uk"),
        # Non-prefix mis- words must NOT be distorted by the mis- barrier.
        pytest.param("/mɪsˈəʊ/", "uk", "miso", "/mɪˈsəʊ/", id="non-prefix-miso"),
        pytest.param("/mɪsˈɛləni/", "uk", "miscellany", "/mɪˈsɛləni/", id="non-prefix-miscellany"),
        pytest.param("/mɪsˈuːsɪz/", "uk", "missuses", "/mɪˈsuːsɪz/", id="non-prefix-missuses"),
    ],
)
def test_normalize_display_ipa_prefix_onset_boundaries(
    raw_ipa: str, variant: str, form: str, expected: str
) -> None:
    assert normalize_display_ipa(raw_ipa, variant=variant, form=form) == expected


def test_longest_onset_suffix_empty_string_returns_zero() -> None:
    assert _longest_onset_suffix("") == 0


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "form", "expected"),
    [
        # Collapse eSpeak UK ʃjˈɔː -> ˈʃɔː.
        pytest.param("/əʃjˈɔːd/", "uk", "assured", "/əˈʃɔːd/", id="uk-assured"),
        pytest.param("/ɹˌiːəʃjˈɔː/", "uk", "reassure", "/ˌriːəˈʃɔː/", id="uk-reassure"),
        # Strip post-primary weak final secondary stress in UK.
        pytest.param("/ɹˈɛlətˌɪvz/", "uk", "relatives", "/ˈrɛlətɪvz/", id="uk-relatives"),
        pytest.param("/dˈɔːmɪtəɹˌi/", "uk", "dormitory", "/ˈdɔːmɪtəri/", id="uk-dormitory"),
        pytest.param("/ɪspˈɛʃəlˌi/", "uk", "especially", "/ɪˈspɛʃəli/", id="uk-especially"),
        pytest.param("/mˈɪzəɹˌi/", "uk", "misery", "/ˈmɪzəri/", id="uk-misery"),
        # Preserve pre-primary secondary stress and US secondary stress.
        pytest.param("/ˌɑːftəˈnuːn/", "uk", "afternoon", "/ˌɑːftəˈnuːn/", id="uk-afternoon"),
        pytest.param("/ˈbɑbˌkæts/", "us", "bobcats", "/ˈbɑbˌkæts/", id="us-bobcats"),
        # UK velarization of monk-family stems.
        pytest.param("/mˈʌnk/", "uk", "monk", "/mʌŋk/", id="uk-velar-monk"),
        pytest.param("/mˈʌnkɪz/", "uk", "monkeys", "/ˈmʌŋkɪz/", id="uk-velar-monkeys"),
        pytest.param("/həmˈʌnkjʊləs/", "uk", "homunculus", "/həˈmʌŋkjʊləs/", id="uk-velar-homunculus"),
        # US entries must not be altered by UK-only rules.
        pytest.param("/ˈtɹaʊzɝz/", "us", "trousers", "/ˈtraʊzɝz/", id="us-trousers-unchanged"),
        pytest.param("/vˈɒlts/", "uk", "vaults", "/vɒlts/", id="uk-rp-vaults"),
    ],
)
def test_normalize_display_ipa_uk_errata_and_weak_stress(
    raw_ipa: str, variant: str, form: str, expected: str
) -> None:
    assert normalize_display_ipa(raw_ipa, variant=variant, form=form) == expected


@pytest.mark.parametrize(
    ("form", "display_ipa", "expected"),
    [
        # Classic phonetic traps.
        ("although", "/ɒlˈðəʊ/", 7),
        ("moustache", "/məˈstɑːʃ/", 7),
        ("colonel", "/ˈkɜːnəl/", 5),
        ("queue", "/kjuː/", 5),
        ("queuing", "/ˈkjuːɪŋ/", 5),
        ("sword", "/sɔːd/", 5),
        ("whistle", "/ˈwɪsəl/", 5),
        ("cupboard", "/ˈkʌbəd/", 5),
        ("draught", "/drɑːft/", 5),
        ("knitting", "/ˈnɪtɪŋ/", 5),
        ("canary", "/kəˈneəri/", 5),
        ("fascinating", "/ˈfæsɪneɪtɪŋ/", 4),
        ("castle", "/ˈkɑːsəl/", 3),
        ("biscuit", "/ˈbɪskɪt/", 3),
        ("debt", "/dɛt/", 3),
        ("doubt", "/daʊt/", 3),
        ("island", "/ˈaɪlənd/", 3),
        ("salmon", "/ˈsæmən/", 3),
        ("bury", "/ˈbɛri/", 3),
        ("receipt", "/rɪˈsiːt/", 7),
        # Non-suffix ci/ti/si opaque palatalization keeps +3.
        ("ancient", "/ˈeɪnʃənt/", 3),
        ("special", "/ˈspɛʃəl/", 3),
        ("patient", "/ˈpeɪʃənt/", 3),
        ("suspicious", "/səˈspɪʃəs/", 8),
        ("conscience", "/ˈkɒnʃəns/", 5),
        # Regular -tion internationalisms do not get opaque +3.
        ("direction", "/dɪˈrɛkʃən/", 3),
        ("solutions", "/səˈluːʃənz/", 3),
        ("protection", "/prəˈtɛkʃən/", 3),
        ("imagination", "/ɪˌmædʒɪˈneɪʃən/", 3),
        # Affricate tʃ / dʒ do not falsely trigger palatal +3 or rare /ʒ/ +2.
        ("Cheating", "/ˈtʃiːtɪŋ/", 2),
        ("cheating", "/ˈtʃiːtɪŋ/", 2),
        ("magic", "/ˈmædʒɪk/", 0),
        # Standalone /ʒ/ triggers rare-sound +2.
        ("measure", "/ˈmɛʒə/", 2),
        ("vision", "/ˈvɪʒən/", 2),
        ("unusually", "/ʌnˈjuːʒuːəli/", 5),
        # Transparent regular words score 0.
        ("desk", "/dɛsk/", 0),
        ("lamp", "/læmp/", 0),
        ("sunset", "/ˈsʌnsɛt/", 0),
        # Silent `mb` extends to inflected forms without touching pronounced `b`.
        ("climb", "/klaɪm/", 3),
        ("climbing", "/ˈklaɪmɪŋ/", 3),
        ("climbed", "/klaɪmd/", 3),
        ("climbs", "/klaɪmz/", 3),
        ("combing", "/ˈkəʊmɪŋ/", 3),
        ("lumber", "/ˈlʌmbə/", 0),
        ("timber", "/ˈtɪmbə/", 0),
        ("number", "/ˈnʌmbə/", 0),
        ("member", "/ˈmɛmbə/", 0),
        ("combine", "/kəmˈbaɪn/", 2),
    ],
)
def test_phonetic_difficulty_score(form: str, display_ipa: str, expected: int) -> None:
    assert phonetic_difficulty_score(form, display_ipa) == expected


def test_phonetic_difficulty_score_ignores_sentence_initial_case() -> None:
    assert phonetic_difficulty_score("Cheating", "/ˈtʃiːtɪŋ/") == 2
    assert phonetic_difficulty_score("Cheating", "/ˈtʃiːtɪŋ/") == phonetic_difficulty_score(
        "cheating", "/ˈtʃiːtɪŋ/"
    )
    assert phonetic_difficulty_score("Protection", "/prəˈtɛkʃən/") == phonetic_difficulty_score(
        "protection", "/prəˈtɛkʃən/"
    )


_RUN1_ESPEAK_CASES: tuple[tuple[str, str, str, str], ...] = (
    # Palatal yod after affricates and sibilants (tʃj, dʒj, ʃj).
    ("/tʃjˈuːɪŋ/", "uk", "chewing", "/ˈtʃuːɪŋ/"),
    ("/tʃjˈuːd/", "uk", "chewed", "/tʃuːd/"),
    ("/tʃjˈuː/", "uk", "chew", "/tʃuː/"),
    ("/tʃjˈuːz/", "uk", "chews", "/tʃuːz/"),
    ("/ɐbdʒjˈɔː/", "uk", "abjure", "/əbˈdʒɔː/"),
    ("/kˈæʃjuː/", "uk", "cashew", "/ˈkæʃuː/"),
    ("/pˈɜːdʒjɔː/", "uk", "perjure", "/ˈpɜːdʒɔː/"),
    ("/əʃjˈɔːd/", "uk", "assured", "/əˈʃɔːd/"),
    ("/ɹˌiːəʃjˈɔː/", "uk", "reassure", "/ˌriːəˈʃɔː/"),
    # US variant must not be altered by UK palatal yod rule.
    ("/səˈpoʊz/", "us", "suppose", "/səˈpoʊz/"),
)


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "form", "expected"),
    _RUN1_ESPEAK_CASES,
    ids=[f"{variant}-{form}" for _, variant, form, _ in _RUN1_ESPEAK_CASES],
)
def test_normalize_display_ipa_run1_espeak_bugs(
    raw_ipa: str, variant: str, form: str, expected: str
) -> None:
    normalized = normalize_display_ipa(raw_ipa, variant=variant, form=form)
    assert normalized == expected
    assert ipa_sanity_issues(normalized, variant=variant) == ()


def test_ipa_sanity_issues() -> None:
    assert "stressed_schwa" in ipa_sanity_issues("/əˈhəm/", variant="uk")
    assert "stressed_schwa" in ipa_sanity_issues("/əˈhəm/", variant="us")
    assert "stressed_schwa" in ipa_sanity_issues("/ˈəm/", variant="uk")
    assert "stress_inside_cluster" in ipa_sanity_issues("/tʃˈjuːɪŋ/", variant="uk")
    assert "stress_inside_cluster" in ipa_sanity_issues("/tˈʃiːz/", variant="uk")
    assert "stress_inside_cluster" in ipa_sanity_issues("/dˈʒʌmp/", variant="us")
    assert "stress_inside_cluster" in ipa_sanity_issues("/dʒˈjɔː/", variant="uk")
    assert "uk_palatal_yod" in ipa_sanity_issues("/tʃjuːd/", variant="uk")
    assert "uk_palatal_yod" in ipa_sanity_issues("/ˈkæʃjuː/", variant="uk")
    assert "secondary_without_primary_stress" in ipa_sanity_issues("/məˌstɑːʃ/", variant="uk")
    assert "secondary_without_primary_stress" in ipa_sanity_issues("/ˌdɪ/", variant="us")
    multi_sec = ipa_sanity_issues("/ˈkɜːnəl məˌstɑːʃ, ˌdɪ/", variant="uk")
    assert multi_sec.count("secondary_without_primary_stress") == 1
    assert ipa_sanity_issues("/ˌɑːftəˈnuːn/", variant="uk") == ()
    assert ipa_sanity_issues("/ˌsəpləˈmɛntɪd/", variant="us") == ()
    assert ipa_sanity_issues("/tʃjuːd/", variant="us") == ()
    assert ipa_sanity_issues("", variant="uk") == ()
    # Valid RP forms (including /əʊ/ diphthong) must report zero issues.
    for valid_uk in (
        "/ɒlˈðəʊ/",
        "/vɒlts/",
        "/fɒlt/",
        "/ˈpɔːtreɪt/",
        "/səˈpəʊz/",
        "/ˈtʃuːɪŋ/",
        "/tʃuːd/",
    ):
        assert ipa_sanity_issues(valid_uk, variant="uk") == ()
    for _, variant, _, expected in _RUN1_ESPEAK_CASES:
        assert ipa_sanity_issues(expected, variant=variant) == ()


def test_uk_display_errata_audit_fixes_do_not_affect_us() -> None:
    assert normalize_display_ipa("/ˈpɔɹtɹət/", variant="us", form="portrait") == "/ˈpɔrtrət/"
    assert normalize_display_ipa("/ɔlˈðoʊ/", variant="us", form="although") == "/ɔlˈðoʊ/"
    assert normalize_display_ipa("/ˈmɛɹi/", variant="us", form="merry") == "/ˈmɛri/"
    assert normalize_display_ipa("/ˈnɛfju/", variant="us", form="nephew") == "/ˈnɛfju/"
    assert normalize_display_ipa("/ˈfɔɫtɝ/", variant="us", form="falter") == "/ˈfɔltɝ/"
    assert normalize_display_ipa("/ˈfɑɫtɝd/", variant="us", form="faltered") == "/ˈfɑltɝd/"
    # Multi-alternative, multi-word, and form=None inputs bypass single-word UK errata.
    assert normalize_display_ipa("/ˈhwɪspə, ˈwɪspə/", variant="uk", form="whisper") == "/ˈhwɪspə, ˈwɪspə/"
    assert normalize_display_ipa("/ə ˈhwɪspə/", variant="uk", form="whisper") == "/ə ˈhwɪspə/"
    assert normalize_display_ipa("/ˈpɔːtreɪt/", variant="uk") == "/ˈpɔːtreɪt/"


@pytest.mark.parametrize(
    ("raw_ipa", "form", "expected"),
    [
        ("/ˈbɜːsɜːk/", "berserk", "/bəˈzɜːk/"),
        ("/ˈhwɪspə/", "whisper", "/ˈwɪspə/"),
        ("/ˈhwɪspəz/", "whispers", "/ˈwɪspəz/"),
        ("/ˈhwɪspərɪŋ/", "whispering", "/ˈwɪspərɪŋ/"),
        ("/ˈnɛfjʊ/", "nephew", "/ˈnɛfjuː/"),
        ("/ˈnɛfjʊz/", "nephews", "/ˈnɛfjuːz/"),
        ("/ˈpɔːtreɪt/", "portrait", "/ˈpɔːtrət/"),
        ("/ˈpɔːtreɪts/", "portraits", "/ˈpɔːtrəts/"),
        ("/təˈriːn/", "tureen", "/tjʊəˈriːn/"),
        ("/təˈriːnz/", "tureens", "/tjʊəˈriːnz/"),
        ("/ˈmʌri/", "merry", "/ˈmɛri/"),
        ("/mɑːʃˈmæləʊ/", "marshmallow", "/ˌmɑːʃˈmæləʊ/"),
        ("/mɑːʃˈmæləʊz/", "marshmallows", "/ˌmɑːʃˈmæləʊz/"),
        ("/mɑːʃˈmæləʊ/", "Marshmallow", "/ˌmɑːʃˈmæləʊ/"),
        ("/ˈfɒltə/", "falter", "/ˈfɔːltə/"),
        ("/ˈfɒltəz/", "falters", "/ˈfɔːltəz/"),
        ("/ˈfɒltəd/", "faltered", "/ˈfɔːltəd/"),
        ("/ˈfɒltəd/", "Faltered", "/ˈfɔːltəd/"),
        ("/ˈfɒltərɪŋ/", "faltering", "/ˈfɔːltərɪŋ/"),
    ],
)
def test_uk_display_errata_all_entries(raw_ipa: str, form: str, expected: str) -> None:
    normalized = normalize_display_ipa(raw_ipa, variant="uk", form=form)
    assert normalized == expected
    assert ipa_sanity_issues(normalized, variant="uk") == ()


def test_normalize_display_ipa_apply_errata_false_keeps_prefix_barriers() -> None:
    assert (
        normalize_display_ipa("/ˈmɑːʃˌmæləʊ/", variant="uk", form="marshmallow", apply_errata=False)
        == "/ˈmɑːʃˌmæləʊ/"
    )
    assert (
        normalize_display_ipa("/ˈfɒltəd/", variant="uk", form="faltered", apply_errata=False)
        == "/ˈfɒltəd/"
    )
    assert (
        normalize_display_ipa("/ˈfɒltə/", variant="uk", form="falter", apply_errata=False)
        == "/ˈfɒltə/"
    )
    assert (
        normalize_display_ipa("/ʌnˈiːzi/", variant="uk", form="uneasy", apply_errata=False)
        == "/ʌnˈiːzi/"
    )
    assert (
        normalize_display_ipa("/dɪsˈɒnɪst/", variant="uk", form="dishonest", apply_errata=False)
        == "/dɪsˈɒnɪst/"
    )


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "form", "expected"),
    [
        # Unstressed UK happy-vowel `i` before `ə` (applied after `_shift_stress_to_onset`).
        ("/mɪˈstɪərɪəs/", "uk", "mysterious", "/mɪˈstɪəriəs/"),
        ("/mɪstˈɪərɪəs/", "uk", "mysterious", "/mɪˈstɪəriəs/"),
        ("/ˈkjʊərɪəs/", "uk", "curious", "/ˈkjʊəriəs/"),
        ("/ˈsɪərɪəs/", "uk", "serious", "/ˈsɪəriəs/"),
        ("/pɪˈkjuːlɪə/", "uk", "peculiar", "/pɪˈkjuːliə/"),
        # Stressed NEAR diphthong (primary, secondary, monosyllabic, pre-shift) stays `/ɪə/`.
        ("/bˈiəd/", "uk", "beard", "/bɪəd/"),
        ("/bɪəd/", "uk", "beard", "/bɪəd/"),
        ("/fˈiəs/", "uk", "fierce", "/fɪəs/"),
        ("/wˈiəd/", "uk", "weird", "/wɪəd/"),
        ("/ˈstɪə/", "uk", "steer", "/stɪə/"),
        ("/stˈɪə/", "uk", "steer", "/stɪə/"),
        ("/stɪə/", "uk", "steer", "/stɪə/"),
        ("/ˈstɪərɪŋ/", "uk", "steering", "/ˈstɪərɪŋ/"),
        ("/ˌstɪəˈrɪŋ/", "uk", None, "/ˌstɪəˈrɪŋ/"),
        ("/stˌɪəˈrɪŋ/", "uk", None, "/ˌstɪəˈrɪŋ/"),
        ("/ˈætməsˌfɪə/", "uk", "atmosphere", "/ˈætməsˌfɪə/"),
        ("/aɪˈdɪə/", "uk", "idea", "/aɪˈdɪə/"),
        ("/ˈθɪətə/", "uk", "theatre", "/ˈθɪətə/"),
        ("/ˈɪərɪŋ/", "uk", "earring", "/ˈɪərɪŋ/"),
        # Triphthongs `aɪə`, `eɪə`, `ɔɪə` must keep their diphthong `ɪ`.
        ("/ˈdʒaɪənt/", "uk", "giant", "/ˈdʒaɪənt/"),
        ("/ˈpleɪə/", "uk", "player", "/ˈpleɪə/"),
        ("/ˈlɔɪəl/", "uk", "loyal", "/ˈlɔɪəl/"),
        ("/ˌpaɪəˈnɪə/", "uk", "pioneer", "/ˌpaɪəˈnɪə/"),
        # US variant is never altered by UK prevocalic happy-vowel rule.
        ("/mɪˈstɪɹiəs/", "us", "mysterious", "/mɪˈstɪrɪəs/"),
        ("/ˈkjʊɹiəs/", "us", "curious", "/ˈkjʊrɪəs/"),
        ("/mɪˈstɪərɪəs/", "us", "mysterious", "/mɪˈstɪərɪəs/"),
    ],
)
def test_uk_unstressed_happy_i_before_schwa_preserves_stressed_near_triphthongs_and_us(
    raw_ipa: str, variant: str, form: str | None, expected: str
) -> None:
    normalized = normalize_display_ipa(raw_ipa, variant=variant, form=form)
    assert normalized == expected
    assert ipa_sanity_issues(normalized, variant=variant) == ()
    assert validate_learner_ipa(normalized, variant=variant) == normalized


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "form", "expected"),
    [
        # UK DRESS /e/ normalizes to /ɛ/.
        ("/dres/", "uk", "dress", "/drɛs/"),
        ("/ˈnaɪtdres/", "uk", "nightdress", "/ˈnaɪtdrɛs/"),
        ("/ˈsiːtbelt/", "uk", "seatbelt", "/ˈsiːtbɛlt/"),
        ("/əˈfendə/", "uk", "offender", "/əˈfɛndə/"),
        ("/bˈed/", "uk", "bed", "/bɛd/"),
        # Mixed words: DRESS /e/ -> /ɛ/ while diphthongs /eɪ/ and /eə/ stay intact.
        ("/ˈdeɪdres/", "uk", "daydress", "/ˈdeɪdrɛs/"),
        ("/zenˈdeɪə/", "uk", "Zendaya", "/zɛnˈdeɪə/"),
        ("/deɪ/", "uk", "day", "/deɪ/"),
        ("/beə/", "uk", "bear", "/beə/"),
        ("/skweə/", "uk", "square", "/skweə/"),
        ("/bˈeɐ/", "uk", "bear", "/beə/"),
        # US entries remain untouched by UK errata and UK DRESS normalization.
        ("/ˈmɑɹʃˌmɛɫoʊ/", "us", "marshmallow", "/ˈmɑrʃˌmɛloʊ/"),
        ("/ˈmɑɹʃˌmɛɫoʊz/", "us", "marshmallows", "/ˈmɑrʃˌmɛloʊz/"),
        ("/bed/", "us", "bed", "/bed/"),
    ],
)
def test_uk_dress_e_normalization_preserves_diphthongs_and_us(
    raw_ipa: str, variant: str, form: str, expected: str
) -> None:
    assert normalize_display_ipa(raw_ipa, variant=variant, form=form) == expected


@pytest.mark.parametrize(
    ("display_ipa", "expected"),
    [
        ("/sɛntɪd/", True),
        ("/spɒtɪd/", True),
        ("/mɑːʃɪz/", True),
        ("/baɪəʊ/", True),
        ("/haɪərɪŋ/", True),
        ("/ðə sɛntɪd/", True),
        ("/ˈsɛntɪd, sɛntɪd/", True),
        ("/ˈsɛntɪd/", False),
        ("/ˌmɑːʃˈmæləʊ/", False),
        ("/məˈstɑːʃ/", False),
        ("/ˌɑːftəˈnuːn/", False),
        ("/kwaɪə/", False),
        ("/aʊə/", False),
        ("/waɪə/", False),
        ("/taɪə/", False),
        ("/ʃaɪə/", False),
        ("/bɔɪəl/", False),
        ("/sɛnt/", False),
        ("/drɛs/", False),
        ("/kjuː/", False),
        ("/beə/", False),
        ("/deɪ/", False),
        ("/lʌntʃ ruːm/", False),
        ("", False),
    ],
)
def test_is_missing_polysyllabic_stress_uses_nucleus_count(
    display_ipa: str, expected: bool
) -> None:
    assert is_missing_polysyllabic_stress(display_ipa) is expected


def test_validate_learner_ipa_still_accepts_legacy_unstressed_polysyllable() -> None:
    assert validate_learner_ipa("/sɛntɪd/", variant="uk") == "/sɛntɪd/"


def test_phonetic_difficulty_score_s_to_sh_opacity_with_tion_guard() -> None:
    assert phonetic_difficulty_score("Seamus", "/ˈʃeɪməs/") >= 3
    assert phonetic_difficulty_score("sugar", "/ˈʃʊɡə/") >= 3
    # Regular -tion, sh, ch, and tʃ words stay calibrated.
    assert phonetic_difficulty_score("solutions", "/səˈluːʃənz/") == 3
    assert phonetic_difficulty_score("direction", "/dɪˈrɛkʃən/") == 3
    assert phonetic_difficulty_score("ship", "/ʃɪp/") == 0


def test_pronunciation_lemma_key_irregular_verbs_and_safe_est_superlatives() -> None:
    for group in (
        ("forbid", "forbids", "forbidding", "forbade", "forbidden"),
        ("shake", "shakes", "shook", "shaken", "unshaken"),
        ("wake", "wakes", "woke", "woken"),
        ("freeze", "froze", "frozen", "unfrozen"),
        ("choose", "chose", "chosen"),
        ("steal", "steals", "stealing", "stole", "stolen"),
        ("speak", "spoke", "spoken", "unspoken"),
        ("break", "broke", "broken", "unbroken"),
        ("write", "wrote", "written", "unwritten"),
        ("slight", "slightest"),
        ("bright", "brightest"),
        ("strong", "strongest"),
        ("long", "longest"),
        ("hot", "hottest"),
        ("stiff", "stiffest"),
        ("slow", "slowest"),
        ("fair", "fairest"),
        ("big", "biggest"),
        ("thin", "thinnest"),
        ("brave", "bravest"),
        ("gentle", "gentlest"),
        ("heavy", "heaviest"),
        ("happy", "happiest"),
    ):
        assert len({pronunciation_lemma_key(form) for form in group}) == 1, group

    # Non-superlative -est words, *priest compounds, and -er words must NOT be over-stripped.
    for intact in (
        "interest", "harvest", "earnest", "suggest", "request", "protest", "contest",
        "tempest", "manifest", "forest", "modest", "honest", "arrest",
        "priest", "archpriest", "highpriest", "depriest",
        "dishonest", "immodest", "deforest", "rearrest", "reinvest", "disinvest",
        "congest", "armrest", "backrest", "headrest", "footrest", "houseguest",
        "wildebeest", "palimpsest", "pretest", "closest", "severest",
        "anapest", "anapaest", "arbalest", "almagest",
        "whisper", "brother", "flower", "daughter", "corner", "master",
    ):
        assert pronunciation_lemma_key(intact) == intact
    for proper_intact in ("Everest", "Budapest", "Bucharest", "Forrest"):
        assert pronunciation_lemma_key(proper_intact) == proper_intact.casefold()
    assert pronunciation_lemma_key("honestly") == "honest"
    assert pronunciation_lemma_key("earnestly") == "earnest"


@pytest.mark.parametrize(
    "forms",
    [
        ("tight", "tightened", "tightly", "tightens"),
        ("comfortable", "uncomfortable"),
        ("moustache", "moustached"),
        ("anxious", "anxiously"),
        ("curious", "curiously"),
        ("furious", "furiously"),
        ("calmly", "calming"),
        ("realise", "realised"),
        ("wriggles", "wriggled"),
        ("wrestle", "wrestling"),
        ("introduce", "introduced"),
        ("whistle", "whistling"),
        ("echoes", "echoed"),
        ("breathe", "breathed"),
        ("examine", "examined"),
        ("receive", "received"),
        ("wrapped", "unwrapped"),
        ("certainly", "uncertainly"),
        ("fastenings", "fastened"),
        ("hurried", "hurriedly"),
        ("interfere", "interfering"),
    ],
    ids=lambda forms: "-".join(forms),
)
def test_pronunciation_lemma_key_audit_pairs_and_regressions_unify(forms: tuple[str, ...]) -> None:
    keys = {pronunciation_lemma_key(form) for form in forms}
    assert len(keys) == 1, f"Expected unified lemma key for {forms}, got {keys}"


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        ("stopping", "stop"),
        ("running", "run"),
        ("watched", "watch"),
        ("reached", "reach"),
        ("touched", "touch"),
        ("heated", "heat"),
        ("shouted", "shout"),
        ("repeated", "repeat"),
        ("floated", "float"),
        ("treated", "treat"),
        ("caused", "caus"),
        ("uncles", "uncle"),
        ("underneath", "underneath"),
        ("underground", "underground"),
        ("widen", "wide"),
        ("loosen", "loose"),
        ("flatten", "flat"),
        ("only", "only"),
        ("early", "early"),
        ("family", "family"),
        ("angrily", "angry"),
        ("shoes", "shoe"),
        ("canoes", "canoe"),
        ("hesitated", "hesitate"),
        ("distributed", "distribute"),
    ],
)
def test_pronunciation_lemma_key_audit_pairs_and_regressions(form: str, expected: str) -> None:
    assert pronunciation_lemma_key(form) == expected


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("live", "lively"),
        ("bath", "bathe"),
        ("breath", "breathe"),
        ("anxious", "anxiety"),
    ],
)
def test_pronunciation_lemma_key_contrastive_pairs_stay_distinct(left: str, right: str) -> None:
    assert pronunciation_lemma_key(left) != pronunciation_lemma_key(right)


def test_learner_ipa_reference_symbols_match_application_ipa_reference() -> None:
    from linguary.application.layout.ipa_reference import IPA_REFERENCE

    assert set(LEARNER_IPA_REFERENCE_SYMBOLS) == {item.symbol for item in IPA_REFERENCE}


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "expected"),
    [
        ("/məˈɡɒnəɡəl/", "uk", "/məˈɡɒnəɡəl/"),
        ("məˈɡɒnəɡəl", "uk", "/məˈɡɒnəɡəl/"),
        ("  /ˈhæɡrɪd/  ", "uk", "/ˈhæɡrɪd/"),
        ("ˈɡrɪfɪndɔː", "uk", "/ˈɡrɪfɪndɔː/"),
        ("/ˈdʌmbəldɔː/", "uk", "/ˈdʌmbəldɔː/"),
        ("/ˈhɒɡwɔːts/", "uk", "/ˈhɒɡwɔːts/"),
        ("/ˈkɝnəl/", "us", "/ˈkɝnəl/"),
        ("/tʃjuːd/", "us", "/tʃjuːd/"),
    ],
)
def test_validate_learner_ipa_accepts_and_canonicalizes(
    raw_ipa: str, variant: str, expected: str
) -> None:
    assert validate_learner_ipa(raw_ipa, variant=variant) == expected


@pytest.mark.parametrize(
    ("raw_ipa", "variant"),
    [
        ("", "uk"),
        ("   ", "uk"),
        ("/", "uk"),
        ("//", "uk"),
        ("/   /", "uk"),
        ("/məˈɡɒnəɡəl", "uk"),
        ("məˈɡɒnəɡəl/", "uk"),
        ("//məˈɡɒnəɡəl//", "uk"),
        ("/mə/ɡɒnəɡəl/", "uk"),
        ("/mə ɡɒnəɡəl/", "uk"),
        ("mə ɡɒnəɡəl", "uk"),
        ("/ˈ/", "uk"),
        ("/ː/", "uk"),
        ("/bɑːx/", "uk"),
        ("/маˈɡɒnəɡəl/", "uk"),
        ("/ˈhægrɪd/", "uk"),  # ASCII g instead of IPA ɡ (U+0261)
        ("/ˈwɪspɐ/", "uk"),
        ("/θɹuː/", "uk"),
        ("/əˈhəm/", "uk"),  # stressed_schwa
        ("/tˈʃiːz/", "uk"),  # stress_inside_cluster
        ("/tʃjuːd/", "uk"),  # uk_palatal_yod
        ("/ˈbiːstlinəs/", "uk"),  # uk_nonfinal_tense_i
        ("/kˈɒfd/", "uk"),  # voiceless_voiced_cluster
        ("/məˌstɑːʃ/", "uk"),  # secondary_without_primary_stress
        ("/ˌdɪ/", "us"),  # secondary_without_primary_stress
        ("/məˈɡɒnəɡəl/", "au"),  # invalid variant
    ],
)
def test_validate_learner_ipa_rejects_invalid_inputs(raw_ipa: str, variant: str) -> None:
    with pytest.raises(DomainError):
        validate_learner_ipa(raw_ipa, variant=variant)


def test_is_opaque_proper_name_four_rules_and_real_uk_dict_rate() -> None:
    from linguary.adapters.pronunciation.source import _load_index

    uk_index, uk_flags = _load_index("uk")
    positives = (
        "Hermione", "Seamus", "Penelope", "Siobhan", "Chloe", "Sean",
        "Edinburgh", "Gloucester", "Worcester", "Leicester", "Greenwich",
    )
    negatives = (
        "London", "Vernon", "Minerva", "Neville", "England", "Britain",
        "Scotland", "Michael", "Stephen", "Catherine", "Elizabeth", "Paddington",
        "Russia", "Ipswich", "Chesham", "Shoreditch",
    )
    for name in positives:
        ipa = normalize_display_ipa(uk_index[name][0][0], variant="uk", form=name)
        assert is_opaque_proper_name(name, ipa) is True, (name, ipa)
    for name in negatives:
        ipa = normalize_display_ipa(uk_index[name][0][0], variant="uk", form=name)
        assert is_opaque_proper_name(name, ipa) is False, (name, ipa)

    # Guard edge cases: short (<4), non-silent -burgh, non-ASCII.
    assert is_opaque_proper_name("Zoe", "/ˈzəʊi/") is False
    assert is_opaque_proper_name("Pittsburgh", "/ˈpɪtsbɝɡ/") is False
    assert is_opaque_proper_name("René", "/rəˈneɪ/") is False

    p_entries = [
        (form, normalize_display_ipa(ipas[0][0], variant="uk", form=form))
        for form, ipas in uk_index.items()
        if uk_flags.get(form) == "P" and ipas
    ]
    assert len(p_entries) == 9144
    opaque_hits = [form for form, ipa in p_entries if is_opaque_proper_name(form, ipa)]
    assert 200 <= len(opaque_hits) <= 350


def test_phonetic_difficulty_score_wa_qua_rounded_vowel_uk_and_us_and_bodyguards_rule() -> None:
    for word, ipa in (
        ("wand", "/wɒnd/"),
        ("wand", "/wɑnd/"),
        ("wands", "/wɒndz/"),
        ("quad", "/kwɒd/"),
        ("quad", "/kwɑd/"),
        ("squash", "/skwɒʃ/"),
        ("squash", "/skwɑʃ/"),
        ("swamp", "/swɒmp/"),
        ("swamp", "/swɑmp/"),
        ("wander", "/ˈwɒndə/"),
    ):
        assert phonetic_difficulty_score(word, ipa) >= 3, (word, ipa)

    # Non-rounded wa/qua and unrelated ɒ/ɑ in other syllables stay unboosted.
    assert phonetic_difficulty_score("wax", "/wæks/") == 0
    assert phonetic_difficulty_score("way", "/weɪ/") == 0
    assert phonetic_difficulty_score("square", "/skweə/") == 2
    assert phonetic_difficulty_score("Hogwarts", "/ˈhɒɡwɔːts/") == 0
    assert phonetic_difficulty_score("archway", "/ˈɑrtʃˌweɪ/") == 0

    # `uk_nonfinal_tense_i` stays active for `bodyguards` (no ɪ -> i unification).
    assert ipa_sanity_issues("/ˈbɒdiɡɑːdz/", variant="uk") == ("uk_nonfinal_tense_i",)
    assert ipa_sanity_issues("/ˈbɒdɪɡɑːdz/", variant="uk") == ()


def test_are_pronunciation_cognates_unifies_same_core_and_preserves_root_shifts() -> None:
    for left, left_ipa, right, right_ipa in (
        ("sweaty", "/ˈswɛti/", "sweating", "/ˈswɛtɪŋ/"),
        ("sweat", "ˈswɛtɪŋ", "sweaty", "/ˈswɛti/"),
        ("laughed", "/lɑːft/", "laughter", "/ˈlɑːftə/"),
        ("laugh", "lɑːft", "laughter", "/ˈlɑːftə/"),
        ("weight", "/weɪt/", "weighing", "/ˈweɪɪŋ/"),
        ("weigh", "ˈweɪɪŋ", "weight", "/weɪt/"),
        ("weighed", "/weɪd/", "weights", "/weɪts/"),
        ("guard", "/ɡɑːd/", "bodyguards", "/ˈbɒdɪɡɑːdz/"),
        ("bodyguard", "ˈbɒdɪɡɑːdz", "guard", "/ɡɑːd/"),
    ):
        assert are_pronunciation_cognates(left, left_ipa, right, right_ipa) is True
        assert are_pronunciation_cognates(right, right_ipa, left, left_ipa) is True

    for left, left_ipa, right, right_ipa in (
        ("photograph", "/ˈfəʊtəˌɡrɑːf/", "photography", "/fəˈtɒɡrəfi/"),
        ("nation", "/ˈneɪʃən/", "imagination", "/ɪˌmædʒɪˈneɪʃən/"),
        ("rate", "/reɪt/", "exaggerate", "/ɪɡˈzædʒəreɪt/"),
        ("late", "/leɪt/", "congratulate", "/kənˈɡrætʃʊleɪt/"),
        ("form", "/fɔːm/", "chloroform", "/ˈklɔːrəfɔːm/"),
        ("watch", "/wɒtʃ/", "wristwatch", "/ˈrɪstˌwɒtʃ/"),
        ("head", "/hɛd/", "headache", "/ˈhɛdeɪk/"),
        ("numb", "/nʌm/", "number", "/ˈnʌmbə/"),
        ("bomb", "/bɒm/", "bombard", "/bɒmˈbɑːd/"),
        ("limb", "/lɪm/", "limber", "/ˈlɪmbə/"),
        ("chaos", "/ˈkeɪɒs/", "chaotic", "/keɪˈɒtɪk/"),
        ("card", "/kɑːd/", "cardigan", "/ˈkɑːdɪɡən/"),
        ("port", "/pɔːt/", "portrait", "/ˈpɔːtrət/"),
        ("wand", "/wɒnd/", "wander", "/ˈwɒndə/"),
        ("sign", "/saɪn/", "signature", "/ˈsɪɡnətʃə/"),
        ("know", "/nəʊ/", "knowledge", "/ˈnɒlɪdʒ/"),
        ("anxious", "/ˈæŋkʃəs/", "anxiety", "/æŋˈzaɪəti/"),
        ("bath", "/bɑːθ/", "bathe", "/beɪð/"),
        ("breath", "/brɛθ/", "breathe", "/briːð/"),
        ("live", "/lɪv/", "lively", "/ˈlaɪvli/"),
        ("cupboard", "/ˈkʌbəd/", "board", "/bɔːd/"),
        ("read", "/riːd/", "ready", "/ˈrɛdi/"),
        ("light", "/laɪt/", "slight", "/slaɪt/"),
        ("sigh", "/saɪ/", "sight", "/saɪt/"),
        ("star", "/stɑː/", "start", "/stɑːt/"),
        ("zorp", "/zɔːp/", "zorp", "/zɛp/"),
    ):
        assert are_pronunciation_cognates(left, left_ipa, right, right_ipa) is False
        assert are_pronunciation_cognates(right, right_ipa, left, left_ipa) is False


@pytest.mark.parametrize(("variant", "ipa"), [
    ("uk", "kɑːr"), ("uk", "boʊt"), ("uk", "bɑt"), ("uk", "bed"), ("uk", "sɛntɪd"),
    ("uk", "wɪŋɡ"), ("us", "kɒt"), ("us", "nəʊ"),
])
def test_strict_learner_ipa_rejects_dialect_and_stress_errors(variant, ipa):
    with pytest.raises(DomainError):
        validate_learner_ipa(ipa, variant=variant, strict=True)


def test_strict_learner_ipa_preserves_uk_diphthongs():
    for ipa in ("/keə/", "/ɡeɪt/", "/bɔɪ/"):
        assert validate_learner_ipa(ipa, strict=True) == ipa


@pytest.mark.parametrize(("word", "ipa", "opaque"), [
    ("ceiling", "/ˈsiːlɪŋ/", True), ("receive", "/rɪˈsiːv/", True), ("deceive", "/dɪˈsiːv/", True),
    ("perceive", "/pəˈsiːv/", True), ("honour", "/ˈɒnə/", True), ("heir", "/eə/", True),
    ("hour", "/aʊə/", True), ("hat", "/hæt/", False), ("thin", "/θɪn/", False),
])
def test_opaque_spelling_is_independent_of_rare_phonemes(word, ipa, opaque):
    from linguary.domain.pronunciation_normalize import has_opaque_spelling

    assert has_opaque_spelling(word, ipa) is opaque

@pytest.mark.parametrize(("source", "ipa"), [
    ("Albus Dumbledore", "/ˈælbəs/"), ("Diagon Alley", "/daɪˈæɡən æl i/"),
    ("Mr.", "/mɪs/"), ("!!!", "/mɪs/"), ("King's! Cross", "/kɪŋz/"),
    ("North Beacon", "/nɔːθ biːkən/"), ("St. James", "/dʒeɪmz"),
])
def test_phrase_ipa_rejects_unaligned_or_invalid_readings(source, ipa):
    with pytest.raises(DomainError):
        validate_phrase_learner_ipa(source, ipa, variant="uk")
