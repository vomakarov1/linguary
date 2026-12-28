"""Regression tests for Run 1 pronunciation hardening (WS-3)."""

from __future__ import annotations

import pytest

from linguary.application.layout.ipa_reference import IPA_REFERENCE, ipa_symbol_display
from linguary.application.llm_dto import (
    PronunciationAnchorResponse,
    PronunciationCandidateResponse,
    PronunciationContextResponse,
)
from linguary.application.ports.pronunciation import SourceEntry, SourceLookupResult
from linguary.application.validators.pronunciation import (
    _LEXICON_HOMOGRAPH_STOPLIST,
    verify_candidates,
)
from linguary.domain.pronunciation import PronunciationEvidence
from linguary.domain.pronunciation_normalize import (
    ipa_sanity_issues,
    normalize_display_ipa,
    phonetic_difficulty_score,
)


@pytest.mark.asyncio
async def test_uk_display_errata_and_sanity_issues_phototactics() -> None:
    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource

    source = IpaDictPronunciationSource()
    uk_cases = (
        ("once", "/wʌns/"),
        ("photograph", "/ˈfəʊtəˌɡrɑːf/"),
        ("photographs", "/ˈfəʊtəˌɡrɑːfs/"),
        ("heavily", "/ˈhɛvɪli/"),
        ("anxious", "/ˈæŋkʃəs/"),
        ("moustache", "/məˈstɑːʃ/"),
    )
    for form, expected in uk_cases:
        found = await source.lookup(form, "uk")
        assert found.status == "found", form
        normalized = normalize_display_ipa(found.entries[0].ipa, variant="uk", form=form)
        assert normalized == expected, form
        assert ipa_sanity_issues(normalized, variant="uk") == ()

    for form, expected_forms in (
        ("supplemented", ("/ˌsəpləˈmɛntɪd/",)),
        ("unpaved", ("/ˌəˈpeɪvd/",)),
        ("des", ("/dɛs/", "/dɪ/")),
    ):
        found = await source.lookup(form, "us")
        assert found.status == "found", form
        normalized_forms = tuple(
            normalize_display_ipa(entry.ipa, variant="us", form=form)
            for entry in found.entries
        )
        assert normalized_forms == expected_forms, form
        for normalized in normalized_forms:
            assert "secondary_without_primary_stress" not in ipa_sanity_issues(
                normalized, variant="us"
            )
            assert "stressed_schwa" not in ipa_sanity_issues(normalized, variant="us")

    # US normalization remains intact.
    assert normalize_display_ipa("/ˈfoʊtəˌɡɹæf/", variant="us", form="photograph") == "/ˈfoʊtəˌɡræf/"
    # `unusually` remains untouched (NG-7 / test_pronunciation_normalize.py:156).
    assert normalize_display_ipa("/ʌnjˈuːʒuːəli/", variant="uk", form="unusually") == "/ʌnˈjuːʒuːəli/"

    assert "voiceless_voiced_cluster" in ipa_sanity_issues("/lɑːfd/", variant="uk")
    assert "voiceless_voiced_cluster" in ipa_sanity_issues("/pɜːsd/", variant="uk")
    assert "voiceless_voiced_cluster" in ipa_sanity_issues("/kætz/", variant="us")
    assert "voiceless_voiced_cluster" in ipa_sanity_issues("/lɑːfz/", variant="uk")
    assert "voiceless_voiced_cluster" in ipa_sanity_issues("/mɒθz/", variant="uk")
    # Multi-word / comma-separated transcriptions are checked per token without duplicate codes.
    multi_issues = ipa_sanity_issues("/lɑːfd, pɜːsd/", variant="uk")
    assert multi_issues.count("voiceless_voiced_cluster") == 1

    assert "uk_nonfinal_tense_i" in ipa_sanity_issues("/ˈhɛvili/", variant="uk")
    assert "uk_nonfinal_tense_i" not in ipa_sanity_issues("/ˈhɛvili/", variant="us")
    # Valid RP -iz/-id, word-final -i, and prevocalic -i- MUST NOT trigger uk_nonfinal_tense_i.
    for ok_ipa in (
        "/ˈtæpɪstriz/",
        "/ˈrɑːzbəriz/",
        "/ˈdɛpjutiz/",
        "/ˈwʌrid/",
        "/ˈhæpi/",
        "/ˈkjʊəriəs/",
    ):
        assert "uk_nonfinal_tense_i" not in ipa_sanity_issues(ok_ipa, variant="uk"), ok_ipa


def test_phonetic_difficulty_score_calibration_uk_and_us() -> None:
    assert phonetic_difficulty_score("ruins", "/ˈruːɪnz/") == 0
    assert phonetic_difficulty_score("ruin", "/ˈruːɪn/") == 0
    # Real `ui` opacity stays intact.
    assert phonetic_difficulty_score("biscuit", "/ˈbɪskɪt/") >= 3
    assert phonetic_difficulty_score("build", "/bɪld/") >= 3
    assert phonetic_difficulty_score("guitar", "/ɡɪˈtɑː/") >= 5
    assert phonetic_difficulty_score("circuit", "/ˈsɜːkɪt/") >= 3

    for word, ipa in (
        ("tortoise", "/ˈtɔːtəs/"),
        ("business", "/ˈbɪznəs/"),
        ("heard", "/hɜːd/"),
        ("heard", "/hɝd/"),
        ("heart", "/hɑːt/"),
        ("clothes", "/kləʊðz/"),
        ("clothes", "/kloʊðz/"),
        ("guess", "/ɡɛs/"),
        ("doughnut", "/ˈdəʊnʌt/"),
        ("thought", "/θɔːt/"),
        ("enough", "/ɪˈnʌf/"),
    ):
        assert phonetic_difficulty_score(word, ipa) >= 5, (word, ipa)

    # US /hɑrt/ has len("heart") - len("hɑrt") == 1 -> score 3 (opaque +3 only).
    assert phonetic_difficulty_score("heart", "/hɑrt/") == 3
    assert phonetic_difficulty_score("bowl", "/bəʊl/") >= 3
    assert phonetic_difficulty_score("bowl", "/boʊl/") >= 3
    assert phonetic_difficulty_score("owl", "/aʊl/") >= 3
    assert phonetic_difficulty_score("busy", "/ˈbɪzi/") >= 3
    assert phonetic_difficulty_score("guest", "/ɡɛst/") >= 3
    assert phonetic_difficulty_score("guide", "/ɡaɪd/") >= 3


def test_homograph_stoplist_and_ipa_key_i_descriptions() -> None:
    expected_homographs = (
        "minute",
        "minutes",
        "wound",
        "wounds",
        "lead",
        "leads",
        "leading",
        "close",
        "closes",
        "closing",
        "read",
        "reads",
        "dove",
        "doves",
        "sow",
        "sows",
        "bow",
        "bows",
        "tear",
        "tears",
        "tearing",
        "wind",
        "winds",
        "winding",
        "live",
        "lives",
        "living",
        "rowing",
        "bass",
        "polish",
        "desert",
        "deserts",
        "present",
        "presents",
        "object",
        "objects",
        "record",
        "records",
        "refuse",
        "produce",
        "subject",
        "subjects",
        "conduct",
        "content",
        "contract",
        "rebel",
        "invalid",
        "console",
        "august",
    )
    for word in expected_homographs:
        assert word in _LEXICON_HOMOGRAPH_STOPLIST, word

    by_sym = {s.symbol: s for s in IPA_REFERENCE}
    assert "UK" in by_sym["i"].description
    assert "US" in by_sym["i"].description
    assert "перед гласным" not in by_sym["i"].description
    assert "в конце слова" in by_sym["i"].description
    uk_ex, uk_desc = ipa_symbol_display(by_sym["i"], ipa_variants=frozenset({"uk"}))
    assert uk_ex == "happy /ˈhæpi/"
    assert "перед гласным" not in uk_desc
    assert "в конце слова" in uk_desc
    assert "US" not in uk_desc
    us_ex, us_desc = ipa_symbol_display(by_sym["i"], ipa_variants=frozenset({"us"}))
    assert us_ex == "happy /ˈhæpi/"
    assert "перед гласным" not in us_desc
    assert "в конце слова" in us_desc
    assert "долгое" in us_desc
    assert "UK" not in us_desc


@pytest.mark.asyncio
@pytest.mark.parametrize("word", ["minutes", "wounds", "leads", "closes", "tearing", "august"])
async def test_verify_candidates_rejects_new_single_entry_lexicon_homographs(word: str) -> None:
    sha = "a" * 40
    entry = SourceEntry(
        form=word,
        ipa="tɛst",
        variant="uk",
        sense=None,
        grammatical_form=None,
        evidence=PronunciationEvidence(
            source_id="ipa-dict",
            source_version=f"ipa-dict@{sha}:parser-1",
            entry_id=f"en_UK.txt:1:{word}",
            sense_id=None,
            part_of_speech=None,
            dictionary_form=word,
            dictionary_ipa="tɛst",
            attribution="IPA-Dict",
            kind="lexicon_form",
            license_id="GPL-3.0",
            source_uri=f"https://raw.githubusercontent.com/open-dict-data/ipa-dict/{sha}/data/en_UK.txt",
        ),
    )

    class _SingleEntrySource:
        configured = True

        async def lookup(self, form: str, variant: str) -> SourceLookupResult:
            if form == word and variant == "uk":
                return SourceLookupResult.found((entry,))
            return SourceLookupResult.missing()

    candidate = PronunciationCandidateResponse(
        anchor=PronunciationAnchorResponse(block_id="b1", quote=word),
        form=word,
        context=PronunciationContextResponse(None, None, None, is_proper_name=False),
        selection_reason="unpredictable_spelling",
    )
    selection = await verify_candidates(
        [candidate],
        source=_SingleEntrySource(),
        texts={"b1": f"The {word} stayed clear."},
        variant="uk",
        scope_id="run-1",
    )
    assert selection.accepted == ()
    assert [skip.reason for skip in selection.skipped] == ["missing_or_ambiguous"]


@pytest.mark.asyncio
async def test_ws3_confirmed_homographs_rejected_and_non_homographs_accepted_on_real_uk_dict() -> None:
    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource

    source = IpaDictPronunciationSource()
    confirmed_homographs = ("bowed", "bowing", "rowed", "lived")
    non_homographs = ("wounded", "closed", "sowed", "sown")

    for word in confirmed_homographs:
        assert word in _LEXICON_HOMOGRAPH_STOPLIST, word
    for word in non_homographs:
        assert word not in _LEXICON_HOMOGRAPH_STOPLIST, word

    homograph_cands = [
        PronunciationCandidateResponse(
            anchor=PronunciationAnchorResponse(block_id=f"h-{idx}", quote=word),
            form=word,
            context=PronunciationContextResponse(None, None, None, is_proper_name=False),
            selection_reason="unpredictable_spelling",
        )
        for idx, word in enumerate(confirmed_homographs)
    ]
    homograph_sel = await verify_candidates(
        homograph_cands,
        source=source,
        texts={f"h-{idx}": f"He {word} quietly." for idx, word in enumerate(confirmed_homographs)},
        variant="uk",
        scope_id="run-ws3",
    )
    assert homograph_sel.accepted == ()
    assert [skip.reason for skip in homograph_sel.skipped] == ["missing_or_ambiguous"] * 4

    ok_cands = [
        PronunciationCandidateResponse(
            anchor=PronunciationAnchorResponse(block_id=f"ok-{idx}", quote=word),
            form=word,
            context=PronunciationContextResponse(None, None, None, is_proper_name=False),
            selection_reason="unpredictable_spelling",
        )
        for idx, word in enumerate(non_homographs)
    ]
    ok_sel = await verify_candidates(
        ok_cands,
        source=source,
        texts={f"ok-{idx}": f"The {word} field waited." for idx, word in enumerate(non_homographs)},
        variant="uk",
        scope_id="run-ws3",
    )
    assert [item.form for item in ok_sel.accepted] == list(non_homographs)
    assert ok_sel.skipped == ()
