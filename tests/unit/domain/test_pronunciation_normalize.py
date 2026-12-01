"""Tests for pure domain IPA display normalization and lemma deduplication keys."""

from __future__ import annotations

import pytest

from linguary.domain.pronunciation_normalize import (
    _longest_onset_suffix,
    ipa_sanity_issues,
    normalize_display_ipa,
    phonetic_difficulty_score,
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
        # UK display errata and monk-family velarization.
        pytest.param("/mˈʌnkʃʊd/", "uk", "monkshood", "/ˈmʌŋkshʊd/", id="uk-errata-monkshood"),
        pytest.param("/mˈʌnk/", "uk", "monk", "/mʌŋk/", id="uk-velar-monk"),
        pytest.param("/mˈʌnkɪz/", "uk", "monkeys", "/ˈmʌŋkɪz/", id="uk-velar-monkeys"),
        pytest.param("/həmˈʌnkjʊləs/", "uk", "homunculus", "/həˈmʌŋkjʊləs/", id="uk-velar-homunculus"),
        pytest.param("/kˈɔːɹuːsd/", "uk", "chorused", "/ˈkɔːrəst/", id="uk-errata-chorused"),
        pytest.param("/kˈæluːsd/", "uk", "callused", "/ˈkæləst/", id="uk-errata-callused"),
        pytest.param("/tɹˈaʊsɐ/", "uk", "trouser", "/ˈtraʊzə/", id="uk-errata-trouser"),
        pytest.param("/tɹˈaʊsəz/", "uk", "trousers", "/ˈtraʊzəz/", id="uk-errata-trousers"),
        pytest.param("/pˈeɪsli/", "uk", "paisley", "/ˈpeɪzli/", id="uk-errata-paisley"),
        pytest.param("/hˈændsʌm/", "uk", "handsome", "/ˈhænsəm/", id="uk-errata-handsome"),
        # US entries must not be overwritten by UK errata.
        pytest.param("/ˈtɹaʊzɝz/", "us", "trousers", "/ˈtraʊzɝz/", id="us-trousers-unchanged"),
        # Valid RP variants and audit errata.
        pytest.param("/ɒlðˈəʊ/", "uk", "although", "/ɔːlˈðəʊ/", id="uk-rp-although"),
        pytest.param("/vˈɒlts/", "uk", "vaults", "/vɒlts/", id="uk-rp-vaults"),
        pytest.param("/fˈɒlt/", "uk", "fault", "/fɔːlt/", id="uk-rp-fault"),
        pytest.param("/pˈɔːtɹeɪt/", "uk", "portrait", "/ˈpɔːtrət/", id="uk-rp-portrait"),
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
    # 20 verified UK eSpeak errata families (including linguist P1.4 words).
    ("/əhˈəm/", "uk", "ahem", "/əˈhɛm/"),
    ("/ɐsfˈəʊdəl/", "uk", "asphodel", "/ˈæsfədɛl/"),
    ("/ɡˈælɒʃɪz/", "uk", "galoshes", "/ɡəˈlɒʃɪz/"),
    ("/dˈɔːmɪs/", "uk", "dormice", "/ˈdɔːmaɪs/"),
    ("/sˈɪsəz/", "uk", "scissors", "/ˈsɪzəz/"),
    ("/fɹˈɑːntɪkli/", "uk", "frantically", "/ˈfræntɪkli/"),
    ("/ɹˈɑːsbəɹi/", "uk", "raspberry", "/ˈrɑːzbəri/"),
    ("/hˈændkətʃˌiːf/", "uk", "handkerchief", "/ˈhæŋkətʃɪf/"),
    ("/fˈɒltɐ/", "uk", "falter", "/ˈfɔːltə/"),
    ("/fˈɒltəd/", "uk", "faltered", "/ˈfɔːltəd/"),
    ("/fˈɒltəɹɪŋ/", "uk", "faltering", "/ˈfɔːltərɪŋ/"),
    ("/ˈɒpəsˌɪt/", "uk", "opposite", "/ˈɒpəzɪt/"),
    ("/sʌpˈəʊz/", "uk", "suppose", "/səˈpəʊz/"),
    ("/sʌpˈəʊzd/", "uk", "supposed", "/səˈpəʊzd/"),
    ("/kˈɒlʌm/", "uk", "column", "/ˈkɒləm/"),
    ("/kˈɒlʌmz/", "uk", "columns", "/ˈkɒləmz/"),
    ("/tˈæpəstɹˌi/", "uk", "tapestry", "/ˈtæpɪstri/"),
    ("/tˈæpəstɹˌɪz/", "uk", "tapestries", "/ˈtæpɪstriz/"),
    ("/kjˈʊɹɪəs/", "uk", "curious", "/ˈkjʊəriəs/"),
    ("/kjˈʊɹɪəsli/", "uk", "curiously", "/ˈkjʊəriəsli/"),
    ("/dˈʌmfaʊndɪd/", "uk", "dumbfounded", "/dʌmˈfaʊndɪd/"),
    ("/fˈʌŋɡi/", "uk", "fungi", "/ˈfʌŋɡaɪ/"),
    ("/tɹænsfˌɪɡjʊɹˈeɪʃən/", "uk", "transfiguration", "/ˌtrænsfɪɡəˈreɪʃən/"),
    ("/bˈɛzɔː/", "uk", "bezoar", "/ˈbiːzɔː/"),
    ("/dˈɛpjuːti/", "uk", "deputy", "/ˈdɛpjʊti/"),
    ("/pˈɔːkjuːpˌaɪn/", "uk", "porcupine", "/ˈpɔːkjʊpaɪn/"),
    # US variant must not be overwritten by UK errata or UK palatal yod rule.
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


_AUDIT_UK_ERRATA_CASES: tuple[tuple[str, str, str], ...] = (
    ("/mˈʌstæʃt/", "moustached", "/məˈstɑːʃt/"),
    ("/mˈʌstæʃt/", "mustached", "/məˈstɑːʃt/"),
    ("/ɒlðˈəʊ/", "although", "/ɔːlˈðəʊ/"),
    ("/pˈɔːtɹeɪt/", "portrait", "/ˈpɔːtrət/"),
    ("/pˈɔːtɹeɪts/", "portraits", "/ˈpɔːtrəts/"),
    ("/tɹˈʌbəlsʌm/", "troublesome", "/ˈtrʌbəlsəm/"),
    ("/kʌɹˈeɪdʒəs/", "courageous", "/kəˈreɪdʒəs/"),
    ("/fˈɒlt/", "fault", "/fɔːlt/"),
    ("/fˈɒlts/", "faults", "/fɔːlts/"),
    ("/sˈʌməsɒlt/", "somersault", "/ˈsʌməsɔːlt/"),
    ("/sˈʌməsɒlts/", "somersaults", "/ˈsʌməsɔːlts/"),
    ("/tˈɔːwəd/", "toward", "/təˈwɔːd/"),
    ("/tˈɔːwədz/", "towards", "/təˈwɔːdz/"),
    ("/ˈælkɛmɪst/", "alchemist", "/ˈælkəmɪst/"),
    ("/ˈælkɛmɪsts/", "alchemists", "/ˈælkəmɪsts/"),
    ("/fjˈʊɹɪəs/", "furious", "/ˈfjʊəriəs/"),
    ("/fjˈʊɹɪəsli/", "furiously", "/ˈfjʊəriəsli/"),
)


@pytest.mark.parametrize(
    ("raw_ipa", "form", "expected"),
    _AUDIT_UK_ERRATA_CASES,
    ids=[form for _, form, _ in _AUDIT_UK_ERRATA_CASES],
)
def test_uk_display_errata_audit_fixes(raw_ipa: str, form: str, expected: str) -> None:
    normalized = normalize_display_ipa(raw_ipa, variant="uk", form=form)
    assert normalized == expected
    assert ipa_sanity_issues(normalized, variant="uk") == ()


def test_uk_display_errata_audit_fixes_do_not_affect_us() -> None:
    assert normalize_display_ipa("/ˈpɔɹtɹət/", variant="us", form="portrait") == "/ˈpɔrtrət/"
    assert normalize_display_ipa("/ɔlˈðoʊ/", variant="us", form="although") == "/ɔlˈðoʊ/"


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
