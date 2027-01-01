"""Offline deterministic builder for the pinned Linguary UK/US pronunciation snapshot.

Builds:
- `en_UK.tsv.gz`: UK RP IPA lexicon (`form\\tipa\\tflags`) extracted from English
  Wiktionary via Kaikki (`CC-BY-SA-4.0`) with build-time normalization under
  `IPA_REFERENCE`, regular `-s/-es` and `-ed` inflection completion from lemma
  `"forms"`/`"form_of"`, proper-noun (`P` / `P_HOMO`) marking, and cross-validation
  + verified missing-sounds fallback against Britfone (`MIT`).
- `en_US.txt.gz`: gzip-compressed pinned `en_US.txt` from `ipa-dict` (`MIT`).
- `manifest.json`: SHA-256 checksums, sizes, line counts, and upstream provenance.

Never runs at application runtime; requires no third-party packages and no network.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

# Ensure `src/` is importable when run directly as `uv run python scripts/...`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from linguary.application.layout.ipa_reference import IPA_REFERENCE  # noqa: E402
from linguary.application.ports.pronunciation import _valid_ipa, valid_lookup_form  # noqa: E402
from linguary.domain.pronunciation_normalize import (  # noqa: E402
    _POSTVOCALIC_R_RE,
    _count_syllable_nuclei,
    is_missing_polysyllabic_stress,
    ipa_sanity_issues,
    normalize_display_ipa,
)

SNAPSHOT_ID = "2026-10-30-kaikki-uk_ipa-dict-us"
KAIKKI_DATE = "2026-10-30"
UK_SOURCE_ID = "wiktionary-kaikki"
UK_SOURCE_VERSION = f"wiktionary-kaikki@{KAIKKI_DATE}:parser-1"
UK_SOURCE_URI = "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz"
US_COMMIT = "972cd67dd5f96bc5660e28070cde26e3928abcd7"
US_SOURCE_ID = "ipa-dict"
US_SOURCE_VERSION = f"ipa-dict@{US_COMMIT}:parser-1"
US_SOURCE_URI = f"https://raw.githubusercontent.com/open-dict-data/ipa-dict/{US_COMMIT}/data/en_US.txt"
BUNDLE_SOURCE_VERSION = f"{UK_SOURCE_VERSION}+{US_SOURCE_VERSION}"
BRITFONE_URI = "https://raw.githubusercontent.com/JoseLlarena/Britfone/master/britfone.main.3.0.1.csv"

_SKIP_POS: frozenset[str] = frozenset(
    {
        "affix",
        "character",
        "circumfix",
        "combining_form",
        "infix",
        "interfix",
        "phrase",
        "prefix",
        "proverb",
        "punct",
        "suffix",
        "symbol",
    }
)

_OBSOLETE_SENSE_TAGS: frozenset[str] = frozenset(
    {
        "archaic",
        "dated",
        "dialectal",
        "eye-dialect",
        "historical",
        "misspelling",
        "obsolete",
        "pronunciation-spelling",
        "proscribed",
        "rare",
    }
)

_SKIP_SOUND_TAGS: frozenset[str] = frozenset(
    {
        "archaic",
        "dated",
        "dialectal",
        "eye-dialect",
        "humorous",
        "jocular",
        "letter",
        "nonstandard",
        "obsolete",
        "phoneme",
        "proscribed",
        "rare",
    }
)

_UK_SUBDIALECT_TAGS: frozenset[str] = frozenset(
    {
        "Cockney",
        "East-Anglia",
        "Estuary-English",
        "Geordie",
        "Ireland",
        "Irish",
        "Lancashire",
        "Liverpool",
        "MLE",
        "Multicultural-London-English",
        "Norfolk",
        "Northern-England",
        "Northern-Ireland",
        "Northumbria",
        "Scotland",
        "Scottish",
        "Scouse",
        "Ulster",
        "Wales",
        "Welsh",
        "West-Country",
        "Yorkshire",
    }
)

_OTHER_REGION_TAGS: frozenset[str] = frozenset(
    {
        "AAVE",
        "African-American-Vernacular",
        "Australia",
        "Australian",
        "Boston",
        "California",
        "Canada",
        "Canadian",
        "Caribbean",
        "GA",
        "General-American",
        "General-Australian",
        "General-South-African",
        "Hong-Kong",
        "India",
        "Indian",
        "Midwest",
        "New-York",
        "New-Zealand",
        "Nigeria",
        "Philippines",
        "Singapore",
        "South-Africa",
        "South-Asia",
        "Southern-US",
        "US",
    }
)

_NON_RP_REGION_TAGS: frozenset[str] = _UK_SUBDIALECT_TAGS | _OTHER_REGION_TAGS

_HARD_SKIP_NOTE_MARKERS: tuple[str, ...] = (
    "obsolete",
    "archaic",
    "dated",
    "spelling pronunciation",
    "th-fronting",
    "pin-pen",
    "bad–lad",
    "fair–fur",
    "mary–merry",
    "cheer–chair",
    "toe–tow",
    "weak vowel merger",
    "without the trap–bath split",
    "local",
    "working-class",
    "northern england",
    "lancashire",
    "liverpool",
    "yorkshire",
    "humberside",
    "teesside",
    "cockney",
    "estuary",
    "geordie",
    "northumbria",
    "ulster",
    "dublin",
)

_REGION_SKIP_NOTE_MARKERS: tuple[str, ...] = (
    "connecticut",
    "american",
    "canada",
    "canadian",
    "scotland",
    "scottish",
    "ireland",
    "irish",
    "australia",
    "new zealand",
    "india",
    "south africa",
    "wales",
    "welsh",
    "ottawa",
    "midwestern",
    "chiefly us",
    "us,",
    "us ",
)

# Standard lowercase calendar/holiday/language words (always capitalized in prose,
# not character/place proper nouns; capitonyms like Polish/August/March/May stay separate).
_LOWERCASE_CALENDAR_AND_LANG_WORDS: frozenset[str] = frozenset(
    {
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "april",
        "june",
        "july",
        "september",
        "october",
        "november",
        "december",
        "christmas",
        "easter",
        "english",
        "british",
        "irish",
        "scottish",
        "welsh",
        "gaelic",
        "french",
        "german",
        "latin",
        "greek",
    }
)

# Irregular -ed adjectives and stem-voicing -s/-es plurals excluded from inflection completion.
_IRREGULAR_ED_STOPLIST: frozenset[str] = frozenset(
    {
        "aged",
        "beloved",
        "blessed",
        "crabbed",
        "cragged",
        "crooked",
        "cursed",
        "deuced",
        "dogged",
        "fanged",
        "forked",
        "horned",
        "jagged",
        "knotted",
        "learned",
        "legged",
        "marked",
        "naked",
        "peaked",
        "picked",
        "piked",
        "ragged",
        "rugged",
        "sacred",
        "scabbed",
        "shagged",
        "streaked",
        "striped",
        "stubbed",
        "tusked",
        "unlearned",
        "wicked",
        "winged",
        "wretched",
    }
)

_VOICED_STEM_S_STOPLIST: frozenset[str] = frozenset(
    {
        "baths",
        "beaux",
        "bureaux",
        "calves",
        "cloths",
        "dwarves",
        "elves",
        "halves",
        "hooves",
        "houses",
        "knives",
        "laths",
        "leaves",
        "lives",
        "loaves",
        "moths",
        "mouths",
        "oaths",
        "paths",
        "scarves",
        "selves",
        "sheaths",
        "sheaves",
        "shelves",
        "staves",
        "thieves",
        "truths",
        "wharves",
        "wives",
        "wolves",
        "wreaths",
        "youths",
    }
)

# Audited tie-breaker selecting among Wiktionary's OWN listed Received-Pronunciation variants
# when Britfone has no entry for the word and Wiktionary lists a secondary stress variant first.
_RP_VARIANT_PREFERENCE: dict[str, str] = {
    "chauffeur": "ˈʃəʊfə",
}

# Function words that genuinely require multiple contextual forms (weak vs strong).
_KEEP_WEAK_AND_STRONG: frozenset[str] = frozenset({"the"})

_IPA_SLASH_RE = re.compile(r"/([^/]+)/")
_IPA_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_BARE_RP_VOWEL_RE = re.compile(r"ɑ(?!ː)|ɔ(?![ːɪ])|ɜ(?!ː)|u(?!ː)|o|a(?![ɪʊ])")
_EPENTHETIC_PAREN_RE = re.compile(
    r"(?<=n)\(t\)(?=[sʃ])|(?<=m)\(p\)(?=[ft])|(?<=n)\(d\)(?=z)|(?<=ŋ)\(k\)(?=θ)"
)
_OPTIONAL_R_NONRHOTIC_RE = re.compile(r"\(r\)(?![.ˈˌ]*[ɪieɛæʌɒɑɔʊuəɜao])")
_OPTIONAL_KEEP_PAREN_RE = re.compile(r"\(([əɪʊjɡtdhwrpkfblsznm]+)\)")
_OPTIONAL_DROP_PAREN_RE = re.compile(r"\([ʔːˌʰɫ]+\)")
_STRESSED_LONG_SCHWA_RE = re.compile(r"([ˈˌ][^ˈˌ.ɪieɛæʌɒɑɔʊuəɜaoː]*)əː")
_STRESSED_NURSE_RE = re.compile(r"([ˈˌ][^ˈˌ.ɪieɛæʌɒɑɔʊuəɜaoː]*)ɜː")
_FINAL_HAPPY_I_RE = re.compile(r"(?<![eaɔˈˌ])ɪ$")
_NONFINAL_TENSE_I_RE = re.compile(r"(?<![ˈˌ])i(?!ː)(?=[bcdfɡhjklmnpqrstvwzðθʃʒŋ])(?![zd]$)")
_SPELLING_REGION_PATTERN = (
    r"(?:Non-Oxford\s+British|Oxford\s+British|British|Commonwealth|UK|US|"
    r"Australia|Australian|New\s+Zealand|Canada|Canadian|Ireland|Irish|"
    r"South\s+Africa|South\s+African|Standard|Alternative)"
)
_SPELLING_OF_RE = re.compile(
    rf"^(?:\([^()]+\)\s+)?"
    rf"{_SPELLING_REGION_PATTERN}"
    rf"(?:(?:,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+){_SPELLING_REGION_PATTERN})*"
    rf"\s+(?:English\s+)?(?:form\s+)?(?:standard\s+)?spelling\s+of\s+"
    rf"([A-Za-z][A-Za-z'-]*)"
    rf"(?:\s*\([^()]+\))?\.?$"
)
_ASCII_CONSONANTS: frozenset[str] = frozenset("bcdfhjklmnpqrstvwz")
_IPA_REF_BY_LEN: tuple[str, ...] = tuple(
    sorted((item.symbol for item in IPA_REFERENCE), key=len, reverse=True)
)
_VOWEL_BEFORE_SIBILANT = ("s", "z", "ʃ", "ʒ", "tʃ", "dʒ")
_VOICELESS_S = ("p", "t", "k", "f", "θ")
_VOICELESS_ED = ("p", "k", "f", "θ", "s", "ʃ", "tʃ")
_STRIP_DIACRITICS_TABLE = str.maketrans(
    {
        "\u0361": "",  # tie bar ͡
        "\u035c": "",  # bottom tie bar
        "\u032f": "",  # non-syllabic ̯
        "\u0303": "",  # nasal tilde
        "\u031e": "",  # lowered
        "\u031d": "",  # raised
        "\u031f": "",  # advanced
        "\u0320": "",  # retracted
        "\u0325": "",  # voiceless ring
        "\u030a": "",  # ring above
        "\u0306": "",  # breve
        "\u032a": "",  # dental
        "\u033b": "",  # laminal
        "\u033a": "",  # apical
        "\u031a": "",  # no audible release
        "\u02b0": "",  # aspiration ʰ
        "\u02b7": "",  # labialized ʷ
        "\u02d1": "",  # half-long ˑ
        "‿": "",
        "g": "ɡ",
        "ɹ": "r",
        "ɫ": "l",
        "ɬ": "l",
        "ʲ": "j",
        "ᵻ": "ɪ",
        "ᵿ": "ʊ",
        "ɨ": "ɪ",
    }
)


def _is_covered_by_ipa_reference(ipa: str) -> bool:
    idx = 0
    n = len(ipa)
    while idx < n:
        matched = None
        for sym in _IPA_REF_BY_LEN:
            if ipa.startswith(sym, idx):
                matched = sym
                break
        if matched is not None:
            idx += len(matched)
            continue
        if ipa[idx] in _ASCII_CONSONANTS:
            idx += 1
            continue
        return False
    return True


def _is_valid_rp_ipa(ipa: str) -> bool:
    if not ipa or not _valid_ipa(ipa) or is_missing_polysyllabic_stress(ipa):
        return False
    if any(ch.isspace() or ch in "()|/[]~-" for ch in ipa):
        return False
    if "ɝ" in ipa or "ɚ" in ipa or "oʊ" in ipa:
        return False
    if _POSTVOCALIC_R_RE.search(ipa) is not None:
        return False
    if _BARE_RP_VOWEL_RE.search(ipa) is not None:
        return False
    if not _is_covered_by_ipa_reference(ipa):
        return False
    return ipa_sanity_issues(f"/{ipa}/", variant="uk") == ()


def _normalize_kaikki_rp(raw: str, *, word: str, allow_brackets: bool = False) -> str | None:
    raw = raw.strip()
    if not raw or "~" in raw:
        return None
    m = _IPA_SLASH_RE.search(raw)
    if m is not None:
        inner = m.group(1).strip()
    elif allow_brackets:
        mb = _IPA_BRACKET_RE.search(raw)
        if mb is None:
            return None
        inner = mb.group(1).strip()
    else:
        return None

    if not inner or inner.startswith("-") or inner.endswith("-") or " " in inner or "," in inner:
        return None

    # Syllabic consonants before stripping combining marks.
    text = (
        inner.replace("l\u0329", "əl")
        .replace("ɫ\u0329", "əl")
        .replace("n\u0329", "ən")
        .replace("m\u0329", "əm")
        .replace("r\u0329", "ə")
    )
    text = text.translate(_STRIP_DIACRITICS_TABLE)
    text = text.replace("ɐ", "ə")

    # Handle parenthesized optional phonemes cleanly.
    text = _OPTIONAL_R_NONRHOTIC_RE.sub("", text)
    text = _EPENTHETIC_PAREN_RE.sub("", text)
    text = _OPTIONAL_DROP_PAREN_RE.sub("", text)
    text = _OPTIONAL_KEEP_PAREN_RE.sub(r"\1", text)
    if "(" in text or ")" in text or "[" in text or "]" in text or "/" in text:
        return None

    # Resolve /əː/ BEFORE stripping syllable dots:
    # stressed syllable (monosyllabic without stress marks, or immediately after ˈ/ˌ
    # within the same syllable) -> /ɜː/ (NURSE); unstressed syllable -> /ə/.
    if "əː" in text:
        if "ˈ" not in text and "ˌ" not in text and _count_syllable_nuclei(text) == 1:
            text = text.replace("əː", "ɜː")
        else:
            text = _STRESSED_LONG_SCHWA_RE.sub(r"\1ɜː", text).replace("əː", "ə")

    # Canonicalize conservative/older RP and modern SSB symbols to IPA_REFERENCE RP inventory.
    text = (
        text.replace("ʌɪ", "aɪ")
        .replace("ʌi", "aɪ")
        .replace(".", "")
        .replace("ɛː", "eə")
        .replace("ɛə", "eə")
        .replace("iə", "ɪə")
        .replace("ɵʊ", "əʊ")
        .replace("uə", "ʊə")
        .replace("uɪ", "ʊɪ")
    )
    # Weak prevocalic /u/ (not long /uː/) -> /ʊ/ (e.g., February, influence).
    text = re.sub(r"u(?!ː)", "ʊ", text)
    # Non-final unstressed /i/ before consonant -> /ɪ/ (avoid uk_nonfinal_tense_i).
    text = _NONFINAL_TENSE_I_RE.sub("ɪ", text)
    # Modern RP happy-tensing: word-final unstressed /ɪ/ in polysyllabic words -> /i/.
    if _count_syllable_nuclei(text) >= 2:
        text = _FINAL_HAPPY_I_RE.sub("i", text)

    # Apply display normalizer (onset stress shift, monosyllabic stress strip, etc.).
    display = normalize_display_ipa(f"/{text}/", variant="uk", form=word).strip("/")
    if not _is_valid_rp_ipa(display):
        return None
    return display


def _normalize_britfone_rp(raw_phones: str, *, word: str) -> str | None:
    compact = raw_phones.strip().replace(" ", "")
    if not compact:
        return None
    # Britfone uses /ɐ/ for STRUT (/ʌ/), NOT schwa!
    text = compact.replace("ɐ", "ʌ").translate(_STRIP_DIACRITICS_TABLE).replace(".", "")
    text = text.replace("ʌɪ", "aɪ").replace("ɛː", "eə").replace("ɛə", "eə").replace("iə", "ɪə")
    text = re.sub(r"u(?!ː)", "ʊ", text)
    text = _NONFINAL_TENSE_I_RE.sub("ɪ", text)
    if _count_syllable_nuclei(text) >= 2:
        text = _FINAL_HAPPY_I_RE.sub("i", text)
    display = normalize_display_ipa(f"/{text}/", variant="uk", form=word).strip("/")
    if not _is_valid_rp_ipa(display):
        return None
    return display


def load_britfone(path: Path) -> dict[str, tuple[str, ...]]:
    entries: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        raw_word, raw_ipa = line.split(",", 1)
        word = raw_word.split("(", 1)[0].strip().casefold()
        if not word or "_" in word or not valid_lookup_form(word):
            continue
        ipa = _normalize_britfone_rp(raw_ipa, word=word)
        if ipa is None:
            continue
        bucket = entries.setdefault(word, [])
        if ipa not in bucket:
            bucket.append(ipa)
    return {k: tuple(v) for k, v in entries.items()}


def _is_ssb(tags: set[str]) -> bool:
    return "Southern" in tags and "Standard" in tags


def _note_rp_uk_tier(note: str | None) -> int | None:
    if not note:
        return None
    lowered = note.casefold()
    if any(marker in lowered for marker in _HARD_SKIP_NOTE_MARKERS):
        return None
    if "received pronunciation" in lowered:
        return 1
    if "england" in lowered or re.search(r"\buk\b", lowered) is not None:
        return 2
    return None


def _note_disallowed(note: str | None) -> bool:
    if not note:
        return False
    lowered = note.casefold()
    if any(marker in lowered for marker in _HARD_SKIP_NOTE_MARKERS):
        return True
    if _note_rp_uk_tier(note) is not None:
        return False
    return any(marker in lowered for marker in _REGION_SKIP_NOTE_MARKERS)


def _is_weak_form_sound(tags: set[str], note: str | None) -> bool:
    if "weak-form" in tags or "unstressed" in tags:
        return True
    return bool(note and "weak form" in note.casefold())


def _extract_entry_rp_ipas(obj: dict[str, Any], word: str) -> list[str]:
    sounds = obj.get("sounds") or []
    if not sounds:
        return []

    tiers: dict[int, list[tuple[str, bool, bool]]] = {1: [], 2: [], 3: []}
    for sound in sounds:
        raw_ipa = sound.get("ipa")
        if not isinstance(raw_ipa, str) or not raw_ipa.strip():
            continue
        tags = set(sound.get("tags") or ())
        note = sound.get("note")
        if tags & _SKIP_SOUND_TAGS or _is_ssb(tags) or _note_disallowed(note):
            continue
        is_weak = _is_weak_form_sound(tags, note)
        is_phonemic = "/" in raw_ipa
        note_tier = _note_rp_uk_tier(note)

        if "Received-Pronunciation" in tags or note_tier == 1:
            tier = 1
        elif ("UK" in tags or note_tier == 2) and not (tags & _UK_SUBDIALECT_TAGS):
            tier = 2
        elif not (tags & _NON_RP_REGION_TAGS) and "UK" not in tags:
            tier = 3
        else:
            continue
        tiers[tier].append((raw_ipa, is_phonemic, is_weak))

    for tier_num in (1, 2, 3):
        candidates = tiers[tier_num]
        if not candidates:
            continue
        # Prefer phonemic /.../ over phonetic [...]; fall back to [...] only if none.
        phonemic = [item for item in candidates if item[1]]
        pool = phonemic if phonemic else candidates

        strong_ipas: list[str] = []
        weak_ipas: list[str] = []
        for raw_ipa, is_phonemic, is_weak in pool:
            norm = _normalize_kaikki_rp(raw_ipa, word=word, allow_brackets=not is_phonemic)
            if norm is None:
                continue
            target_list = weak_ipas if is_weak else strong_ipas
            if norm not in target_list:
                target_list.append(norm)

        if word.casefold() in _KEEP_WEAK_AND_STRONG:
            chosen_ws = []
            if weak_ipas:
                chosen_ws.append(weak_ipas[0])
            if strong_ipas and strong_ipas[0] not in chosen_ws:
                chosen_ws.append(strong_ipas[0])
            if chosen_ws:
                return chosen_ws
        if strong_ipas:
            return strong_ipas
        if weak_ipas:
            return weak_ipas
    return []


def _is_clean_ascii_spelling_target(target: str) -> bool:
    return (
        bool(target)
        and target.isascii()
        and " " not in target
        and valid_lookup_form(target)
        and all(ch.isalpha() or ch in "'-" for ch in target)
    )


def _replace_unstressed_nurse(ipa: str) -> str:
    if "ɜː" not in ipa or ("ˈ" not in ipa and "ˌ" not in ipa):
        return ipa
    masked = _STRESSED_NURSE_RE.sub(lambda m: m.group(1) + "\x00", ipa)
    return masked.replace("ɜː", "ə").replace("\x00", "ɜː")


def _classify_entry_senses(obj: dict[str, Any], word: str) -> tuple[bool, bool, str | None]:
    """Return `(is_obsolete_only, is_accented_alt_of, spelling_target)`."""
    senses = obj.get("senses") or []
    if not senses:
        return False, False, None

    spelling_target: str | None = None
    all_obsolete = True
    all_accented_alt = True
    spelling_skip_tags = {
        "archaic",
        "dated",
        "eye-dialect",
        "misspelling",
        "obsolete",
        "pronunciation-spelling",
        "rare",
    }

    for sense in senses:
        tags = set(sense.get("tags") or ())
        glosses = sense.get("glosses") or ()
        # Check for British/standard spelling link first (before filtering 'nonstandard'
        # because Wiktionary tags Non-Oxford -ise spellings with both UK and nonstandard).
        is_std_spelling = False
        alt_of_list = sense.get("alt_of") or ()
        allow_spelling = not (tags & spelling_skip_tags) and not (
            "nonstandard" in tags and "UK" not in tags and "Commonwealth" not in tags
        )
        if allow_spelling:
            if alt_of_list:
                # Structured alt_of is authoritative: never regex-scrape multi-word or
                # non-ASCII targets (e.g. "air conditioner", "almond milk", "Brasília").
                if len(alt_of_list) == 1 and any(
                    marker in g.casefold()
                    for g in glosses
                    for marker in ("spelling of", "standard form of")
                ):
                    alt_word = (alt_of_list[0].get("word") or "").strip()
                    if (
                        _is_clean_ascii_spelling_target(alt_word)
                        and alt_word.casefold() != word.casefold()
                    ):
                        if spelling_target is None:
                            spelling_target = alt_word
                        is_std_spelling = True
            else:
                for gloss in glosses:
                    m = _SPELLING_OF_RE.fullmatch(gloss.strip())
                    if m is not None:
                        cand = m.group(1)
                        if (
                            _is_clean_ascii_spelling_target(cand)
                            and cand.casefold() != word.casefold()
                        ):
                            if spelling_target is None:
                                spelling_target = cand
                            is_std_spelling = True
                            break

        is_us_only_sense = (
            bool(glosses) and all(g.strip().endswith("(US)") for g in glosses)
        )
        if (not (tags & _OBSOLETE_SENSE_TAGS) and not is_us_only_sense) or is_std_spelling:
            all_obsolete = False

        is_accented = bool(
            alt_of_list
            and all(
                any(ord(ch) > 127 for ch in (item.get("word") or ""))
                for item in alt_of_list
            )
        )
        if not is_accented:
            all_accented_alt = False

    return all_obsolete, all_accented_alt, spelling_target


def _select_primary_variant(
    word: str,
    variants: list[str],
    britfone: dict[str, tuple[str, ...]],
) -> list[str]:
    folded = word.casefold()
    if folded in _KEEP_WEAK_AND_STRONG:
        return variants[:2] if len(variants) >= 2 else variants
    if len(variants) == 1:
        return variants
    preferred = _RP_VARIANT_PREFERENCE.get(folded)
    if preferred is not None and preferred in variants:
        return [preferred]
    bf_ipas = britfone.get(folded)
    if bf_ipas:
        bf_no_sec = {ipa.replace("ˌ", "") for ipa in bf_ipas}
        for candidate in variants:
            if candidate in bf_ipas or candidate.replace("ˌ", "") in bf_no_sec:
                return [candidate]
    return [variants[0]]


def _stress_monosyllabic_base(base: str) -> str:
    if ("ˈ" not in base and "ˌ" not in base and _count_syllable_nuclei(base) == 1
            and not re.match(r"^[^aeiouɪɛæɑɒɔʊʌɜə]*ə(?!ʊ)", base)):
        return "ˈ" + base
    return base


def _derive_s_ipa(base_ipa: str) -> str:
    if base_ipa.endswith(_VOWEL_BEFORE_SIBILANT):
        return _stress_monosyllabic_base(base_ipa) + "ɪz"
    if base_ipa.endswith(_VOICELESS_S):
        return base_ipa + "s"
    return base_ipa + "z"


def _derive_ed_ipa(base_ipa: str) -> str:
    if base_ipa.endswith(("t", "d")):
        return _stress_monosyllabic_base(base_ipa) + "ɪd"
    if base_ipa.endswith(_VOICELESS_ED):
        return base_ipa + "t"
    return base_ipa + "d"


def _is_regular_s_orthography(base: str, form: str) -> bool:
    if form == base + "s" or form == base + "es":
        return True
    return len(base) >= 2 and base.endswith("y") and form == base[:-1] + "ies"


def _is_regular_ed_orthography(base: str, form: str) -> bool:
    if form == base + "ed":
        return True
    if base.endswith("e") and form == base + "d":
        return True
    if len(base) >= 2 and base.endswith("y") and form == base[:-1] + "ied":
        return True
    return (
        len(base) >= 3
        and base[-1].isalpha()
        and base[-1] not in "aeiouywx"
        and form == base + base[-1] + "ed"
    )


def build_uk_lexicon(
    kaikki_path: Path,
    britfone: dict[str, tuple[str, ...]],
) -> tuple[list[tuple[str, tuple[str, ...], str]], dict[str, Any]]:
    """Build sorted `(form, ipas, flags)` rows and build-time metrics."""
    # Per exact-case word: track modern vs obsolete/alt IPA lists and POS set.
    modern_ipas: dict[str, list[str]] = {}
    fallback_ipas: dict[str, list[str]] = {}
    word_pos: dict[str, set[str]] = {}
    modern_words_seen: set[str] = set()
    spelling_links: dict[str, str] = {}
    # Regular inflection candidates: (inflected_form, kind: 's'|'ed') -> set of base words
    inflection_links: dict[tuple[str, str], set[str]] = {}

    kaikki_en_entries = 0
    with gzip.open(kaikki_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            if obj.get("lang_code") != "en":
                continue
            word = obj.get("word")
            if not isinstance(word, str) or not word or " " in word:
                continue
            pos = obj.get("pos", "")
            if pos in _SKIP_POS and word not in {"I", "i"}:
                continue
            if not valid_lookup_form(word):
                continue
            # Filter noisy non-ASCII punctuation / weird symbols while keeping letters, ' and -.
            if any(ch in ".0123456789/\\*+@#$%^&=_~<>?" for ch in word):
                continue
            kaikki_en_entries += 1

            is_obsolete, is_accented_alt, spelling_target = _classify_entry_senses(obj, word)
            if not is_obsolete:
                modern_words_seen.add(word)
            if spelling_target is not None:
                spelling_links.setdefault(word, spelling_target)

            # Collect `form_of` links for regular -s/-es and -ed.
            for sense in obj.get("senses") or ():
                s_tags = set(sense.get("tags") or ())
                if s_tags & _OBSOLETE_SENSE_TAGS:
                    continue
                for fo in sense.get("form_of") or ():
                    base = fo.get("word", "")
                    if not base or " " in base or not base.islower() or not word.islower():
                        continue
                    if s_tags & {"plural", "third-person"} and _is_regular_s_orthography(base, word):
                        inflection_links.setdefault((word, "s"), set()).add(base)
                    elif "past" in s_tags and _is_regular_ed_orthography(base, word):
                        inflection_links.setdefault((word, "ed"), set()).add(base)

            # Collect lemma `forms[]` links for regular -s/-es and -ed.
            if word.islower() and not is_obsolete:
                for fm in obj.get("forms") or ():
                    f_word = fm.get("form", "")
                    f_tags = set(fm.get("tags") or ())
                    if (
                        not f_word
                        or " " in f_word
                        or not f_word.islower()
                        or not valid_lookup_form(f_word)
                        or f_tags & (_OBSOLETE_SENSE_TAGS | {"table-tags", "inflection-template", "nonstandard"})
                    ):
                        continue
                    if f_tags & {"plural", "third-person"} and _is_regular_s_orthography(word, f_word):
                        inflection_links.setdefault((f_word, "s"), set()).add(word)
                    elif "past" in f_tags and _is_regular_ed_orthography(word, f_word):
                        inflection_links.setdefault((f_word, "ed"), set()).add(word)

            # Extract RP/UK IPAs for this entry.
            raw_variants = _extract_entry_rp_ipas(obj, word)
            if not raw_variants:
                continue
            chosen = _select_primary_variant(word, raw_variants, britfone)
            if not chosen:
                continue

            if not is_obsolete and not is_accented_alt:
                word_pos.setdefault(word, set()).add(pos)
                bucket = modern_ipas.setdefault(word, [])
                for ipa in chosen:
                    if ipa not in bucket:
                        bucket.append(ipa)
            else:
                bucket = fallback_ipas.setdefault(word, [])
                for ipa in chosen:
                    if ipa not in bucket:
                        bucket.append(ipa)

    # Combine modern IPAs (preferred) with fallback IPAs only if no modern IPA exists.
    resolved: dict[str, list[str]] = {}
    for word, ipas in modern_ipas.items():
        resolved[word] = list(ipas)
    for word, ipas in fallback_ipas.items():
        if word not in resolved:
            resolved[word] = list(ipas)

    # Step 2: Inherit RP/UK IPA for British/Commonwealth/standard spelling variants.
    inherited_count = 0
    for word, target in spelling_links.items():
        if word in resolved:
            continue
        target_ipas = resolved.get(target) or resolved.get(target.casefold())
        if target_ipas:
            resolved[word] = list(target_ipas)
            inherited_count += 1

    # Step 2b: Fix Wiktionary unstressed /ɜː/ typos (e.g., backwards /ˈbækwɜːdz/) when
    # Britfone independently confirms the unstressed /ə/ reading and rejects /ɜː/.
    britfone_unstressed_er_fixes = 0
    for word, ipas in list(resolved.items()):
        if len(ipas) != 1 or "ɜː" not in ipas[0]:
            continue
        fixed = _replace_unstressed_nurse(ipas[0])
        if fixed == ipas[0]:
            continue
        bf_ipas = britfone.get(word.casefold())
        if not bf_ipas:
            continue
        bf_no_sec = {item.replace("ˌ", "") for item in bf_ipas}
        if ipas[0].replace("ˌ", "") not in bf_no_sec and fixed.replace("ˌ", "") in bf_no_sec:
            norm_fixed = normalize_display_ipa(f"/{fixed}/", variant="uk", form=word).strip("/")
            if _is_valid_rp_ipa(norm_fixed):
                resolved[word] = [norm_fixed]
                britfone_unstressed_er_fixes += 1

    # Step 3: Complete missing regular -s/-es and -ed inflections from lemma forms.
    inflected_s = 0
    inflected_ed = 0
    for (form, kind), bases in sorted(inflection_links.items()):
        if form in resolved:
            continue
        if kind == "s" and form in _VOICED_STEM_S_STOPLIST:
            continue
        if kind == "ed" and form in _IRREGULAR_ED_STOPLIST:
            continue
        derived: list[str] = []
        ambiguous_base = False
        for base in sorted(bases):
            base_ipas = resolved.get(base)
            if not base_ipas:
                continue
            if len(base_ipas) != 1:
                ambiguous_base = True
                break
            candidate = _derive_s_ipa(base_ipas[0]) if kind == "s" else _derive_ed_ipa(base_ipas[0])
            candidate = normalize_display_ipa(f"/{candidate}/", variant="uk", form=form).strip("/")
            if _is_valid_rp_ipa(candidate) and candidate not in derived:
                derived.append(candidate)
        if ambiguous_base or len(derived) != 1:
            continue
        resolved[form] = derived
        if kind == "s":
            inflected_s += 1
        else:
            inflected_ed += 1

    # Step 4: Verified Britfone (MIT) gap-fill for modern lowercase Kaikki words
    # whose Wiktionary pronunciation block was dropped by wiktextract (e.g., `corps`).
    britfone_gap_fills = 0
    for word, bf_ipas in sorted(britfone.items()):
        if word in resolved or word not in modern_words_seen or not word.islower():
            continue
        resolved[word] = list(bf_ipas)
        britfone_gap_fills += 1

    # Step 5: Normalize casing & assign proper-noun flags (`P` / `P_HOMO`).
    # Lowercase non-proper calendar/holiday/language entries (Wednesday -> wednesday, etc.)
    # when no lowercase homograph exists.
    final_rows: dict[str, tuple[tuple[str, ...], str]] = {}

    # First insert all lowercase forms and pronoun `I`.
    lowercase_forms: set[str] = set()
    for word, ipas in resolved.items():
        if word.islower() or word == "I":
            final_rows[word] = (tuple(ipas), "")
            lowercase_forms.add(word.casefold())

    for word, ipas in resolved.items():
        if word.islower() or word == "I":
            continue
        folded = word.casefold()
        if folded in _LOWERCASE_CALENDAR_AND_LANG_WORDS and folded not in lowercase_forms:
            final_rows[folded] = (tuple(ipas), "")
            lowercase_forms.add(folded)

    # Next assign `P` / `P_HOMO` to capitalized proper nouns and true capitonyms.
    p_count = 0
    p_homo_count = 0
    for word, ipas in sorted(resolved.items()):
        if word.islower() or word == "I":
            continue
        if not word[0].isupper() or not any(ch.islower() for ch in word):
            continue
        folded = word.casefold()
        if folded in _LOWERCASE_CALENDAR_AND_LANG_WORDS and folded in final_rows:
            continue
        pos_set = word_pos.get(word, set())
        has_lower = folded in final_rows
        if "name" in pos_set:
            if has_lower:
                flag = "P_HOMO"
                p_homo_count += 1
            else:
                flag = "P"
                p_count += 1
            final_rows[word] = (tuple(ipas), flag)
        elif has_lower and set(ipas) != set(final_rows[folded][0]):
            # Capitalized demonym/language/adjective capitonym (e.g., Polish /ˈpəʊlɪʃ/ vs polish /ˈpɒlɪʃ/).
            final_rows[word] = (tuple(ipas), "P_HOMO")
            p_homo_count += 1

    # Cross-validate final UK lexicon against Britfone.
    bf_overlap = 0
    bf_exact = 0
    bf_mismatches: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    for word, bf_ipas in sorted(britfone.items()):
        entry = final_rows.get(word)
        if entry is None:
            continue
        bf_overlap += 1
        uk_ipas = entry[0]
        bf_norm = {ipa.replace("ˌ", "") for ipa in bf_ipas}
        if any(ipa.replace("ˌ", "") in bf_norm for ipa in uk_ipas):
            bf_exact += 1
        elif len(bf_mismatches) < 25:
            bf_mismatches.append((word, uk_ipas, bf_ipas))

    sorted_rows = [(form, ipas, flag) for form, (ipas, flag) in sorted(final_rows.items())]
    metrics = {
        "kaikki_en_entries": kaikki_en_entries,
        "total_rows": len(sorted_rows),
        "inherited_spellings": inherited_count,
        "inflected_s": inflected_s,
        "inflected_ed": inflected_ed,
        "britfone_gap_fills": britfone_gap_fills,
        "britfone_unstressed_er_fixes": britfone_unstressed_er_fixes,
        "proper_P": p_count,
        "proper_P_HOMO": p_homo_count,
        "britfone_overlap": bf_overlap,
        "britfone_exact": bf_exact,
        "britfone_sample_mismatches": bf_mismatches[:10],
    }
    return sorted_rows, metrics


def _serialize_uk_tsv(rows: list[tuple[str, tuple[str, ...], str]]) -> bytes:
    lines = [
        f"{form}\t{', '.join(f'/{ipa}/' for ipa in ipas)}\t{flag}"
        for form, ipas, flag in rows
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    default_sources_dir = Path(tempfile.gettempdir()) / "linguary-ipa-sources"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kaikki",
        type=Path,
        default=default_sources_dir / "kaikki.org-dictionary-English.jsonl.gz",
    )
    parser.add_argument(
        "--britfone",
        type=Path,
        default=default_sources_dir / "britfone.main.3.0.1.csv",
    )
    parser.add_argument(
        "--en-us",
        type=Path,
        default=_REPO_ROOT
        / "src/linguary/adapters/pronunciation/data"
        / SNAPSHOT_ID
        / "en_US.txt.gz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "src/linguary/adapters/pronunciation/data" / SNAPSHOT_ID,
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    print(f"Loading Britfone from {args.britfone}...")
    britfone = load_britfone(args.britfone)
    britfone_sha = _file_sha256(args.britfone)
    print(f"  Loaded {len(britfone)} normalized Britfone entries (sha256={britfone_sha[:12]}...)")

    print(f"Streaming Kaikki from {args.kaikki}...")
    kaikki_sha = _file_sha256(args.kaikki)
    rows, metrics = build_uk_lexicon(args.kaikki, britfone)

    # Final invariant audit over every generated UK row.
    sanity_failures = 0
    uncovered_chars: Counter[str] = Counter()
    rhotic_failures = 0
    for _form, ipas, _flag in rows:
        for ipa in ipas:
            if ipa_sanity_issues(f"/{ipa}/", variant="uk"):
                sanity_failures += 1
            if _POSTVOCALIC_R_RE.search(ipa) is not None or "ɝ" in ipa or "ɚ" in ipa:
                rhotic_failures += 1
            if not _is_covered_by_ipa_reference(ipa):
                for ch in ipa:
                    if ord(ch) > 127:
                        uncovered_chars[ch] += 1
    assert sanity_failures == 0, f"UK sanity failures: {sanity_failures}"
    assert rhotic_failures == 0, f"UK non-rhotic failures: {rhotic_failures}"
    assert not uncovered_chars, f"Uncovered chars: {uncovered_chars}"

    uk_raw = _serialize_uk_tsv(rows)
    uk_gz = gzip.compress(uk_raw, compresslevel=9, mtime=0)

    us_bytes = args.en_us.read_bytes()
    us_raw = gzip.decompress(us_bytes) if args.en_us.suffix == ".gz" else us_bytes
    us_lines = len(us_raw.decode("utf-8").splitlines())
    us_gz = gzip.compress(us_raw, compresslevel=9, mtime=0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    uk_out = args.out_dir / "en_UK.tsv.gz"
    us_out = args.out_dir / "en_US.txt.gz"
    uk_out.write_bytes(uk_gz)
    us_out.write_bytes(us_gz)

    manifest = {
        "schema_version": 2,
        "snapshot": SNAPSHOT_ID,
        "parser_version": 2,
        "source_version": BUNDLE_SOURCE_VERSION,
        "files": {
            "en_UK.tsv.gz": {
                "variant": "uk",
                "source_id": UK_SOURCE_ID,
                "source_version": UK_SOURCE_VERSION,
                "license_id": "CC-BY-SA-4.0",
                "source_uri": UK_SOURCE_URI,
                "upstream_date": KAIKKI_DATE,
                "upstream_sha256": kaikki_sha,
                "supplement_and_cross_validation_source": {
                    "name": "Britfone",
                    "version": "3.0.1",
                    "license_id": "MIT",
                    "role": "cross-validation, variant tie-breaking, and verified missing-pronunciation fallback",
                    "source_uri": BRITFONE_URI,
                    "sha256": britfone_sha,
                },
                "compression": "gzip",
                "format": "tsv3",
                "bytes": len(uk_gz),
                "uncompressed_bytes": len(uk_raw),
                "lines": len(rows),
                "sha256": sha256(uk_gz).hexdigest(),
                "uncompressed_sha256": sha256(uk_raw).hexdigest(),
            },
            "en_US.txt.gz": {
                "variant": "us",
                "source_id": US_SOURCE_ID,
                "source_version": US_SOURCE_VERSION,
                "license_id": "MIT",
                "repository": "https://github.com/open-dict-data/ipa-dict",
                "commit": US_COMMIT,
                "upstream_path": "data/en_US.txt",
                "source_uri": US_SOURCE_URI,
                "compression": "gzip",
                "format": "tsv2",
                "bytes": len(us_gz),
                "uncompressed_bytes": len(us_raw),
                "lines": us_lines,
                "sha256": sha256(us_gz).hexdigest(),
                "uncompressed_sha256": sha256(us_raw).hexdigest(),
            },
        },
    }
    manifest_out = args.out_dir / "manifest.json"
    manifest_out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    print(f"\nBuilt snapshot {SNAPSHOT_ID} in {elapsed:.1f}s:")
    print(f"  en_UK.tsv.gz: {len(rows):,} rows, {len(uk_gz):,} B ({len(uk_gz)/1024/1024:.2f} MB), raw {len(uk_raw):,} B")
    print(f"  en_US.txt.gz: {us_lines:,} rows, {len(us_gz):,} B ({len(us_gz)/1024/1024:.2f} MB), raw {len(us_raw):,} B")
    print(f"  Combined .gz: {len(uk_gz)+len(us_gz):,} B ({(len(uk_gz)+len(us_gz))/1024/1024:.2f} MB)")
    print(f"  Inherited BrE/std spellings: {metrics['inherited_spellings']:,}")
    print(f"  Completed inflections: -s/-es={metrics['inflected_s']:,}, -ed={metrics['inflected_ed']:,}")
    print(f"  Britfone MIT gap-fills: {metrics['britfone_gap_fills']:,}, unstressed /ɜː/->/ə/ fixes: {metrics['britfone_unstressed_er_fixes']:,}")
    print(f"  Proper nouns: P={metrics['proper_P']:,}, P_HOMO={metrics['proper_P_HOMO']:,}")
    pct = 100.0 * metrics["britfone_exact"] / max(1, metrics["britfone_overlap"])
    print(f"  Britfone cross-validation: {metrics['britfone_exact']:,}/{metrics['britfone_overlap']:,} ({pct:.1f}%) exact match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
