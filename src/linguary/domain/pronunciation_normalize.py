"""Pure display IPA normalization and lemma key helpers (zero external deps)."""

from __future__ import annotations

import re

_ED_VOICELESS_RE = re.compile(r"([pkfʃ]|tʃ)d$")
_S_VOICELESS_RE = re.compile(r"([pkftθ])z$")
_POSSESSIVE_SUFFIX_RE = re.compile(r"['’]s$")

_VOICED_SD_ED_ERRATA: frozenset[str] = frozenset(
    {
        "abused",
        "amused",
        "bemused",
        "caroused",
        "disabused",
        "enthused",
        "espoused",
        "excused",
        "ghettoised",
        "mused",
        "rehoused",
        "unamused",
    }
)
_VOICED_TH_ED_ERRATA: frozenset[str] = frozenset({"scythed", "seethed", "teethed"})

_VOWEL_CHARS: frozenset[str] = frozenset("ɪieɛæʌɒɑɔʊuəɜɝao")
_STRESS_MARKS: frozenset[str] = frozenset("ˈˌ")
_NON_CONSONANT_CHARS: frozenset[str] = _VOWEL_CHARS | _STRESS_MARKS | frozenset("ː. ,/-")

_ONSET_CLUSTERS_3: frozenset[str] = frozenset({"spl", "spr", "str", "skr", "skw"})
_ONSET_CLUSTERS_2: frozenset[str] = frozenset(
    {
        "pl",
        "pr",
        "tr",
        "kr",
        "kl",
        "bl",
        "br",
        "dr",
        "gr",
        "ɡr",
        "gl",
        "ɡl",
        "fl",
        "fr",
        "θr",
        "ʃr",
        "sp",
        "st",
        "sk",
        "sm",
        "sn",
        "sl",
        "sw",
        "tw",
        "dw",
        "kw",
        "gw",
        "ɡw",
        "pj",
        "bj",
        "tj",
        "dj",
        "kj",
        "gj",
        "ɡj",
        "fj",
        "vj",
        "mj",
        "nj",
        "hj",
        "θj",
        "lj",
        "sj",
        "zj",
        "tʃ",
        "dʒ",
    }
)

_NUCLEUS_RE = re.compile(
    r"ɪə|eə|ʊə|eɪ|aɪ|ɔɪ|aʊ|əʊ|oʊ|iː|uː|ɑː|ɔː|ɜː"
    r"|[ɪieɛæʌɒɑɔʊuəɜɝao]"
    r"|[mnl]\u0329"
)

_ASCII_VOWELS: frozenset[str] = frozenset("aeiouy")
_DOUBLED_LEMMA_CONSONANTS: frozenset[str] = frozenset("bdgmnprt")


def normalize_display_ipa(ipa: str, *, variant: str, form: str | None = None) -> str:
    """Normalize narrow dictionary IPA into broad learner display IPA in `/.../`.

    Preserves raw dictionary strings elsewhere; operates purely on the display string.
    """
    del variant  # Kept in public API for variant-aware extension without signature churn.
    raw = ipa.strip().strip("/")
    if not raw:
        return ""
    alternatives = [part.strip() for part in raw.split(",")]
    normalized_alternatives: list[str] = []
    for alternative in alternatives:
        if not alternative:
            continue
        words = alternative.split()
        normalized_words: list[str] = []
        last_index = len(words) - 1
        for index, word in enumerate(words):
            word_form = form if index == last_index else None
            normalized_words.append(_normalize_token(word, form=word_form))
        if normalized_words:
            normalized_alternatives.append(" ".join(normalized_words))
    if not normalized_alternatives:
        return ""
    return f"/{', '.join(normalized_alternatives)}/"


def _normalize_token(token: str, *, form: str | None) -> str:
    text = (
        token.strip("/")
        .replace("ɹ", "r")
        .replace("ɫ", "l")
        .replace("ɐ", "ə")
        .replace("iə", "ɪə")
        .replace("ɬ", "l")
        .replace("ʲ", "j")
        .replace("\u0303", "")
    )
    if not text:
        return ""
    if form is not None:
        folded = form.strip().casefold()
        if folded.endswith("ed"):
            text = _fix_ed_voicing(text, folded)
        elif folded.endswith("s"):
            text = _S_VOICELESS_RE.sub(r"\1s", text)
    text = _shift_stress_to_onset(text)
    if "ˌ" not in text and _count_syllable_nuclei(text) <= 1:
        text = text.replace("ˈ", "")
    return text


def _fix_ed_voicing(token: str, folded_form: str) -> str:
    token = _ED_VOICELESS_RE.sub(r"\1t", token)
    if token.endswith("sd"):
        if folded_form in _VOICED_SD_ED_ERRATA:
            return token[:-2] + "zd"
        return token[:-2] + "st"
    if token.endswith("θd"):
        if folded_form == "writhed":
            return "raɪðd"
        if folded_form in _VOICED_TH_ED_ERRATA:
            return token[:-2] + "ðd"
        return token[:-2] + "θt"
    return token


def _shift_stress_to_onset(token: str) -> str:
    chars = list(token)
    index = 0
    while index < len(chars):
        mark = chars[index]
        if (
            mark in _STRESS_MARKS
            and index > 0
            and index + 1 < len(chars)
            and chars[index + 1] in _VOWEL_CHARS
            and chars[index - 1] not in _NON_CONSONANT_CHARS
        ):
            start = index
            while start > 0 and chars[start - 1] not in _NON_CONSONANT_CHARS:
                start -= 1
            consonants = "".join(chars[start:index])
            onset_len = _longest_onset_suffix(consonants)
            target = index - onset_len
            chars.pop(index)
            chars.insert(target, mark)
        index += 1
    return "".join(chars)


def _longest_onset_suffix(consonants: str) -> int:
    if len(consonants) >= 3 and consonants[-3:] in _ONSET_CLUSTERS_3:
        return 3
    if len(consonants) >= 2 and consonants[-2:] in _ONSET_CLUSTERS_2:
        return 2
    return 1


def _count_syllable_nuclei(token: str) -> int:
    return len(_NUCLEUS_RE.findall(token))


def _has_ascii_vowel(stem: str) -> bool:
    return any(ch in _ASCII_VOWELS for ch in stem)


def _simplify_doubled_tail(stem: str) -> str:
    if (
        len(stem) >= 3
        and stem[-1] == stem[-2]
        and stem[-1] in _DOUBLED_LEMMA_CONSONANTS
    ):
        return stem[:-1]
    return stem


def pronunciation_lemma_key(form: str) -> str:
    """Normalize regular English inflections to a base lemma key for deduplication."""
    word = _POSSESSIVE_SUFFIX_RE.sub("", form.strip().casefold())
    if len(word) <= 3:
        return word
    if len(word) > 4 and word.endswith(("ies", "ied")):
        return word[:-3] + "y"
    if word.endswith("ing"):
        stem = word[:-3]
        if len(stem) >= 2 and _has_ascii_vowel(stem):
            return _simplify_doubled_tail(stem)
        return word
    if word.endswith("ed"):
        stem = word[:-2]
        if len(stem) >= 2 and _has_ascii_vowel(stem):
            return _simplify_doubled_tail(stem)
        return word
    if word.endswith(("shes", "ches", "xes", "zes", "sses")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word
