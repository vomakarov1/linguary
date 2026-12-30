"""Pure display IPA normalization and lemma key helpers (zero external deps)."""

from __future__ import annotations

from collections.abc import Mapping
import re
import unicodedata

from linguary.domain.errors import DomainError

_ED_VOICELESS_RE = re.compile(r"([pkfʃ]|tʃ)d$")
_S_VOICELESS_RE = re.compile(r"([pkftθ])z$")
_POSSESSIVE_SUFFIX_RE = re.compile(r"['’]s$")
_UK_WEAK_FINAL_SEC_STRESS_RE = re.compile(r"ˌ(i|iz|ɪvz?)$")
_UK_PALATAL_YOD_RE = re.compile(r"(tʃ|dʒ|ʃ)j([ˈˌ]?(?:uː|ɔː))")
_UK_DRESS_E_RE = re.compile(r"e(?![ɪə])")
_STRESS_INSIDE_CLUSTER_RE = re.compile(r"tˈʃ|dˈʒ|tʃˈj|dʒˈj")
_UK_PALATAL_YOD_ISSUE_RE = re.compile(r"(?:tʃ|dʒ|ʃ)j(?:uː|ɔː)")
_UK_ING_HARD_G_RE = re.compile(r"ɪŋɡ$")
_VOICELESS_VOICED_END_RE = re.compile(r"(?:[pkfsθʃ]|tʃ)d$|(?:[pkftθsʃ]|tʃ)z$")
_UK_NONFINAL_TENSE_I_RE = re.compile(
    r"(?<![ˈˌ])i(?!ː)(?=[bcdfɡhjklmnpqrstvwzðθʃʒŋ])(?![zd]$)"
)

_OPAQUE_SPELLING_RE = re.compile(
    r"ough|augh|eigh|igh|queu|(?:st|ft)le$|sten|bt(?=$|l)"
    r"|^kn|^wr|^gn|gn$|mb(?:ing|ed|s)?$|mn$|^ps|^pn|^pt|^rh|gue$|que$|gh|ph"
)
_SC_SOFT_RE = re.compile(r"sc[eiy]")
_PALATAL_SPELL_RE = re.compile(r"(?:ti|ci|si)")
_NON_AFFRICATE_PALATAL_RE = re.compile(r"(?<!t)ʃ|(?<!d)ʒ")
_MEDIAL_PT_RE = re.compile(r"(?<=.)pt")
_SILENT_AL_RE = re.compile(r"al[mfk]")
_GU_EI_RE = re.compile(r"gu[ei]")
_BUS_IY_RE = re.compile(r"bus[iy]")
_RARE_IPA_RE = re.compile(r"(?<!d)ʒ|θ|ð|ɔɪ|eə|ɪə|ʊə")
_TION_SUFFIX_RE = re.compile(r"(?:ti|si)ons?$")
_NON_ASCII_LETTER_RE = re.compile(r"[^a-z]")
_IPA_NON_PHONEME_RE = re.compile(r"[ˈˌː. ,/-]")
_LOAN_SUFFIXES: tuple[str, ...] = (
    "ache",
    "ague",
    "ique",
    "oire",
    "eur",
    "ette",
    "eau",
    "ais",
)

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

_UK_DISPLAY_ERRATA: Mapping[str, str] = {
    "berserk": "bəˈzɜːk",
    "whisper": "ˈwɪspə",
    "whispers": "ˈwɪspəz",
    "whispering": "ˈwɪspərɪŋ",
    "nephew": "ˈnɛfjuː",
    "nephews": "ˈnɛfjuːz",
    "portrait": "ˈpɔːtrət",
    "portraits": "ˈpɔːtrəts",
    "tureen": "tjʊəˈriːn",
    "tureens": "tjʊəˈriːnz",
    "merry": "ˈmɛri",
    "marshmallow": "ˌmɑːʃˈmæləʊ",
    "marshmallows": "ˌmɑːʃˈmæləʊz",
    "falter": "ˈfɔːltə",
    "falters": "ˈfɔːltəz",
    "faltered": "ˈfɔːltəd",
    "faltering": "ˈfɔːltərɪŋ",
}

_VOWEL_CHARS: frozenset[str] = frozenset("ɪieɛæʌɒɑɔʊuəɜɝao")
_STRESS_MARKS: frozenset[str] = frozenset("ˈˌ")
_NON_CONSONANT_CHARS: frozenset[str] = _VOWEL_CHARS | _STRESS_MARKS | frozenset("ː. ,/-")
_STRESSED_SCHWA_RE = re.compile(
    rf"ˈ[^{re.escape(''.join(sorted(_NON_CONSONANT_CHARS)))}]*ə(?!ʊ)"
)
_UK_UNSTRESSED_HAPPY_SCHWA_RE = re.compile(
    rf"([ˈˌ][^{re.escape(''.join(sorted(_NON_CONSONANT_CHARS)))}]*ɪə)|(?<![aeɔ])ɪ(?=ə)"
)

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
_TRIPHTHONG_RE = re.compile(r"(?:aɪ|aʊ|eɪ|əʊ|ɔɪ)ə(?!ʊ)")

_ASCII_VOWELS: frozenset[str] = frozenset("aeiouy")
_DOUBLED_LEMMA_CONSONANTS: frozenset[str] = frozenset("bdgmnprt")
_UN_PREFIX_BLOCKLIST: tuple[str, ...] = (
    "under",
    "uncl",
    "uni",
    "uno",
    "unr",
    "unt",
    "unle",
    "unan",
    "unca",
)
_LY_STOPLIST: frozenset[str] = frozenset(
    {
        "lively",
        "only",
        "early",
        "daily",
        "lonely",
        "lovely",
        "deadly",
        "friendly",
        "costly",
        "ghastly",
        "ghostly",
        "elderly",
        "orderly",
        "melancholy",
        "woolly",
        "belly",
        "bully",
        "folly",
        "gully",
        "holly",
        "jolly",
        "rally",
        "sally",
        "tally",
        "ally",
        "rely",
        "reply",
        "apply",
        "supply",
        "imply",
        "comply",
        "multiply",
        "family",
        "homily",
        "anomaly",
        "monopoly",
        "assembly",
        "italy",
        "july",
        "lily",
        "ugly",
        "silly",
        "chilly",
        "hilly",
        "oily",
        "wily",
        "burly",
        "curly",
        "surly",
        "girly",
        "butterfly",
        "dragonfly",
        "firefly",
    }
)
_SILENT_E_EXACT: Mapping[str, str] = {
    "moustach": "moustache",
    "ach": "ache",
    "cach": "cache",
    "breath": "breathe",
    "bath": "bathe",
    "interfer": "interfere",
    "examin": "examine",
    "imagin": "imagine",
    "determin": "determine",
}
_LE_CONSONANTS: frozenset[str] = frozenset("bcdfgkpstz")
_OES_KEEP_E: frozenset[str] = frozenset({"shoes", "canoes", "hoes", "toes"})
_EN_DERIVATIVE_MAP: Mapping[str, str] = {
    "tighten": "tight",
    "brighten": "bright",
    "frighten": "fright",
    "lighten": "light",
    "stiffen": "stiff",
    "soften": "soft",
    "sharpen": "sharp",
    "darken": "dark",
    "widen": "wide",
    "weaken": "weak",
    "harden": "hard",
    "loosen": "loose",
    "straighten": "straight",
    "quieten": "quiet",
    "sweeten": "sweet",
    "deafen": "deaf",
    "flatten": "flat",
    "sadden": "sad",
    "madden": "mad",
    "redden": "red",
    "gladden": "glad",
    "thicken": "thick",
    "quicken": "quick",
}
_EST_NON_SUPERLATIVE_SUFFIXES: tuple[str, ...] = (
    "forest", "modest", "honest", "arrest", "invest", "digest", "congest",
    "interest", "harvest", "request", "protest", "contest", "conquest",
    "bequest", "inquest", "priest", "armrest", "backrest", "headrest",
    "footrest", "houseguest", "wildebeest", "hartebeest", "palimpsest",
)
_EST_STOPLIST: frozenset[str] = frozenset(
    {
        "earnest", "suggest", "tempest", "manifest",
        "northwest", "southwest", "midwest", "farthest", "furthest",
        "everest", "closest", "severest", "pretest", "anapest",
        "anapaest", "arbalest", "budapest", "bucharest", "forrest",
        "almagest",
    }
)
_IRREGULAR_LEMMA_MAP: Mapping[str, str] = {
    "forbade": "forbid", "forbidden": "forbid",
    "shook": "shake", "shaken": "shake",
    "woke": "wake", "woken": "wake",
    "awoke": "awake", "awoken": "awake",
    "froze": "freeze", "frozen": "freeze",
    "chose": "choose", "chosen": "choose",
    "stole": "steal", "stolen": "steal",
    "spoke": "speak", "spoken": "speak",
    "broke": "break", "broken": "break",
    "drove": "drive", "driven": "drive",
    "wrote": "write", "written": "write",
    "rode": "ride", "ridden": "ride",
    "forgave": "forgive", "forgiven": "forgive",
    "forgot": "forget", "forgotten": "forget",
    "began": "begin", "begun": "begin",
    "drank": "drink", "drunk": "drink",
    "sang": "sing", "sung": "sing",
    "sank": "sink", "sunk": "sink",
    "swam": "swim", "swum": "swim",
    "threw": "throw", "thrown": "throw",
    "grew": "grow", "grown": "grow",
    "knew": "know", "known": "know",
    "blew": "blow", "blown": "blow",
    "flew": "fly", "flown": "fly",
    "drew": "draw", "drawn": "draw",
    "tore": "tear", "torn": "tear",
    "wore": "wear", "worn": "wear",
    "swore": "swear", "sworn": "swear",
    "wove": "weave", "woven": "weave",
    "struck": "strike", "stricken": "strike",
    "trod": "tread", "trodden": "tread",
    "arose": "arise", "arisen": "arise",
    "mistook": "mistake", "mistaken": "mistake",
    "undertook": "undertake", "undertaken": "undertake",
    "withdrew": "withdraw", "withdrawn": "withdraw",
    "gave": "give", "given": "give",
    "took": "take", "taken": "take",
    "hidden": "hide", "bitten": "bite", "eaten": "eat",
    "fallen": "fall", "swollen": "swell", "understood": "understand",
}

#: Exact symbol inventory shared with `IPA_REFERENCE` (verified by unit tests to stay in sync).
LEARNER_IPA_REFERENCE_SYMBOLS: tuple[str, ...] = (
    "tʃ", "dʒ", "eɪ", "aɪ", "ɔɪ", "aʊ", "əʊ", "oʊ", "ɪə", "eə", "ʊə",
    "iː", "uː", "ɑː", "ɔː", "ɜː", "ˈ", "ˌ", "ː",
    "ɪ", "i", "e", "ɛ", "æ", "ʌ", "ɒ", "ɑ", "ɔ", "ʊ", "ə", "ɜ", "ɝ",
    "θ", "ð", "ʃ", "ʒ", "ŋ", "ɡ", "j", "w",
)
_LEARNER_IPA_REF_BY_LEN: tuple[str, ...] = tuple(
    sorted(LEARNER_IPA_REFERENCE_SYMBOLS, key=len, reverse=True)
)
_LEARNER_IPA_ASCII_CONSONANTS: frozenset[str] = frozenset("bdfhklmnprstvz")
_IPA_SUPRASEGMENTALS: frozenset[str] = frozenset("ˈˌː")


def validate_learner_ipa(ipa: str, *, variant: str = "uk") -> str:
    """Validate and canonicalize a single-word learner IPA transcription to `/.../`.

    Accepts `/məˈɡɒnəɡəl/` or `məˈɡɒnəɡəl`. Rejects empty/whitespace strings, internal
    spaces, unbalanced slashes, characters outside `IPA_REFERENCE` + English ASCII
    consonants, and any `ipa_sanity_issues(..., variant=variant)`.
    """
    if not isinstance(ipa, str):
        raise DomainError("транскрипция IPA должна быть строкой")
    normalized_variant = variant.strip().lower() if isinstance(variant, str) else ""
    if normalized_variant not in {"uk", "us"}:
        raise DomainError(f"неподдерживаемый вариант произношения: {variant!r}")
    stripped = unicodedata.normalize("NFC", ipa.strip())
    if not stripped:
        raise DomainError("транскрипция IPA не может быть пустой")
    if stripped.startswith("/") or stripped.endswith("/"):
        if not (stripped.startswith("/") and stripped.endswith("/") and len(stripped) >= 2):
            raise DomainError(f"непарные слэши в транскрипции IPA: {ipa!r}")
        body = stripped[1:-1]
    else:
        body = stripped
    if not body:
        raise DomainError("транскрипция IPA не может быть пустой")
    if "/" in body:
        raise DomainError(f"лишний символ '/' в транскрипции IPA: {ipa!r}")
    if any(char.isspace() for char in body):
        raise DomainError(f"транскрипция IPA не должна содержать пробелов: {ipa!r}")
    if all(char in _IPA_SUPRASEGMENTALS for char in body):
        raise DomainError(f"транскрипция IPA должна содержать звуки: {ipa!r}")

    index = 0
    length = len(body)
    while index < length:
        matched = next(
            (symbol for symbol in _LEARNER_IPA_REF_BY_LEN if body.startswith(symbol, index)),
            None,
        )
        if matched is not None:
            index += len(matched)
            continue
        if body[index] in _LEARNER_IPA_ASCII_CONSONANTS:
            index += 1
            continue
        raise DomainError(
            f"недопустимый знак IPA {body[index]!r} в транскрипции {ipa!r}"
        )

    canonical = f"/{body}/"
    issues = ipa_sanity_issues(canonical, variant=normalized_variant)
    if issues:
        raise DomainError(
            f"некорректная транскрипция IPA {ipa!r} ({normalized_variant}): {', '.join(issues)}"
        )
    return canonical


def normalize_display_ipa(
    ipa: str,
    *,
    variant: str,
    form: str | None = None,
    apply_errata: bool = True,
) -> str:
    """Normalize narrow dictionary IPA into broad learner display IPA in `/.../`.

    Preserves raw dictionary strings elsewhere; operates purely on the display string.
    """
    normalized_variant = variant.strip().lower()
    raw = ipa.strip().strip("/")
    if not raw:
        return ""
    alternatives = [part.strip() for part in raw.split(",") if part.strip()]
    if not alternatives:
        return ""
    if (
        apply_errata
        and normalized_variant == "uk"
        and form is not None
        and len(alternatives) == 1
    ):
        words = alternatives[0].split()
        if len(words) == 1:
            override = _UK_DISPLAY_ERRATA.get(form.strip().casefold())
            if override is not None:
                return f"/{override}/"
    normalized_alternatives: list[str] = []
    for alternative in alternatives:
        words = alternative.split()
        normalized_words: list[str] = []
        last_index = len(words) - 1
        for index, word in enumerate(words):
            word_form = form if index == last_index else None
            normalized_words.append(
                _normalize_token(word, variant=normalized_variant, form=word_form)
            )
        if normalized_words:
            normalized_alternatives.append(" ".join(normalized_words))
    if not normalized_alternatives:
        return ""
    return f"/{', '.join(normalized_alternatives)}/"


def _normalize_token(token: str, *, variant: str, form: str | None) -> str:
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
    folded = form.strip().casefold() if form is not None else None
    if variant == "uk":
        text = text.replace("mˈʌnk", "mˈʌŋk").replace("mʌnk", "mʌŋk")
        text = _UK_PALATAL_YOD_RE.sub(r"\1\2", text)
        text = _UK_DRESS_E_RE.sub("ɛ", text)
        text = _UK_ING_HARD_G_RE.sub("ɪŋ", text)
        if "ˈ" in text and text.rfind("ˌ") > text.rfind("ˈ"):
            text = _UK_WEAK_FINAL_SEC_STRESS_RE.sub(r"\1", text)
    if folded is not None:
        if folded.endswith("ed"):
            text = _fix_ed_voicing(text, folded)
        elif folded.endswith("s"):
            text = _S_VOICELESS_RE.sub(r"\1s", text)
    text = _shift_stress_to_onset(text, form=form)
    if "ˌ" in text and "ˈ" not in text:
        text = _promote_secondary_stress(text)
    if variant == "uk" and ("ˈ" in text or "ˌ" in text):
        text = _UK_UNSTRESSED_HAPPY_SCHWA_RE.sub(
            lambda match: match.group(1) if match.group(1) is not None else "i",
            text,
        )
    if "ˌ" not in text and _count_syllable_nuclei(text) <= 1:
        text = text.replace("ˈ", "")
    return text


def _promote_secondary_stress(token: str) -> str:
    """Promote secondary stress `ˌ` to primary `ˈ` when primary stress is absent.

    Prefers the first `ˌ` whose promotion does not introduce a stressed schwa,
    falling back to the first `ˌ` only when every `ˌ` precedes `ə`.
    """
    first_index = -1
    for index, char in enumerate(token):
        if char != "ˌ":
            continue
        if first_index < 0:
            first_index = index
        candidate = f"{token[:index]}ˈ{token[index + 1:]}"
        if _STRESSED_SCHWA_RE.search(candidate) is None:
            return candidate
    if first_index < 0:
        return token
    return f"{token[:first_index]}ˈ{token[first_index + 1:]}"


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


def _prefix_onset_barrier(token: str, form: str | None) -> int:
    folded = (form or "").strip().casefold()
    if folded.startswith("un"):
        if token.startswith("ʌn"):
            return 2
        if token.startswith("ˌʌn"):
            return 3
    elif folded.startswith("dis"):
        if token.startswith("dɪs"):
            return 3
        if token.startswith(("dˌɪs", "ˌdɪs")):
            return 4
    elif (
        folded.startswith("mis")
        and len(folded) >= 5
        and not folded.startswith(("misce", "miss"))
    ):
        if token.startswith("mɪs"):
            return 3
        if token.startswith(("mˌɪs", "ˌmɪs")):
            return 4
    return 0


def _shift_stress_to_onset(token: str, *, form: str | None = None) -> str:
    barrier = _prefix_onset_barrier(token, form)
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
            min_start = barrier if index >= barrier else 0
            start = index
            while start > min_start and chars[start - 1] not in _NON_CONSONANT_CHARS:
                start -= 1
            consonants = "".join(chars[start:index])
            onset_len = _longest_onset_suffix(consonants)
            target = max(min_start, index - onset_len)
            chars.pop(index)
            chars.insert(target, mark)
        index += 1
    return "".join(chars)


def _longest_onset_suffix(consonants: str) -> int:
    if not consonants:
        return 0
    if len(consonants) >= 3 and consonants[-3:] in _ONSET_CLUSTERS_3:
        return 3
    if len(consonants) >= 2 and consonants[-2:] in _ONSET_CLUSTERS_2:
        return 2
    return 1


def _count_syllable_nuclei(token: str) -> int:
    return len(_NUCLEUS_RE.findall(token))


def is_missing_polysyllabic_stress(display_ipa: str) -> bool:
    """Return True when any token has >= 2 syllable nuclei without primary stress `ˈ`."""
    cleaned = display_ipa.strip().strip("/")
    if not cleaned:
        return False
    tokens = [
        tok
        for raw_tok in re.split(r"[\s,]+", cleaned)
        if (tok := raw_tok.strip("/"))
    ]
    return any(
        "ˈ" not in tok
        and (_count_syllable_nuclei(tok) - len(_TRIPHTHONG_RE.findall(tok))) >= 2
        for tok in tokens
    )


def ipa_sanity_issues(display_ipa: str, *, variant: str) -> tuple[str, ...]:
    """Return diagnostic codes for phonologically impossible display IPA patterns."""
    cleaned = display_ipa.strip().strip("/")
    if not cleaned:
        return ()
    normalized_variant = variant.strip().lower()
    issues: list[str] = []
    if _STRESSED_SCHWA_RE.search(cleaned) is not None:
        issues.append("stressed_schwa")
    if _STRESS_INSIDE_CLUSTER_RE.search(cleaned) is not None:
        issues.append("stress_inside_cluster")
    if normalized_variant == "uk" and _UK_PALATAL_YOD_ISSUE_RE.search(cleaned) is not None:
        issues.append("uk_palatal_yod")
    tokens = [tok for raw_tok in re.split(r"[\s,]+", cleaned) if (tok := raw_tok.strip("/"))]
    if any(_VOICELESS_VOICED_END_RE.search(tok) is not None for tok in tokens):
        issues.append("voiceless_voiced_cluster")
    if normalized_variant == "uk" and any(
        _UK_NONFINAL_TENSE_I_RE.search(tok) is not None for tok in tokens
    ):
        issues.append("uk_nonfinal_tense_i")
    if normalized_variant == "uk" and any(
        _UK_ING_HARD_G_RE.search(tok) is not None for tok in tokens
    ):
        issues.append("uk_ing_hard_g")
    if any("ˌ" in tok and "ˈ" not in tok for tok in tokens):
        issues.append("secondary_without_primary_stress")
    return tuple(issues)


def phonetic_difficulty_score(form: str, display_ipa: str) -> int:
    """Estimate spelling-to-sound opacity for ranking standalone IPA candidates."""
    folded = form.strip().casefold()
    letters = _NON_ASCII_LETTER_RE.sub("", folded)
    ipa_clean = display_ipa.strip().strip("/").split(",", 1)[0].strip()
    phonemes = _IPA_NON_PHONEME_RE.sub("", ipa_clean)
    stem_no_tion = _TION_SUFFIX_RE.sub("", letters)

    score = 0
    if _has_opaque_spelling(letters, stem_no_tion, ipa_clean):
        score += 3
    if (
        len(letters) - len(phonemes) >= 2
        or _RARE_IPA_RE.search(ipa_clean) is not None
        or letters.endswith(_LOAN_SUFFIXES)
    ):
        score += 2
    stress_index = ipa_clean.find("ˈ")
    if stress_index > 0 and _count_syllable_nuclei(ipa_clean[:stress_index]) >= 1:
        score += 2
    if _count_syllable_nuclei(ipa_clean) >= 3:
        score += 1
    return score


def _has_opaque_spelling(letters: str, stem_no_tion: str, ipa_clean: str) -> bool:
    return (
        _OPAQUE_SPELLING_RE.search(letters) is not None
        or ("ch" in letters and "tʃ" not in ipa_clean)
        or (
            _SC_SOFT_RE.search(letters) is not None
            and "s" in ipa_clean
            and "sk" not in ipa_clean
        )
        or (
            _PALATAL_SPELL_RE.search(stem_no_tion) is not None
            and _NON_AFFRICATE_PALATAL_RE.search(ipa_clean) is not None
        )
        or ("isl" in letters and "s" not in ipa_clean and "z" not in ipa_clean)
        or ("sw" in letters and "w" not in ipa_clean)
        or ("pb" in letters and "p" not in ipa_clean)
        or (_MEDIAL_PT_RE.search(letters) is not None and "p" not in ipa_clean)
        or (
            "ui" in letters
            and "ɪ" in ipa_clean
            and "uːɪ" not in ipa_clean
            and "uɪ" not in ipa_clean
        )
        or (_SILENT_AL_RE.search(letters) is not None and "l" not in ipa_clean)
        or ("ol" in letters and "ɜː" in ipa_clean)
        or ("bu" in letters and "ɛ" in ipa_clean)
        or ("oise" in letters and "əs" in ipa_clean)
        or (
            "ear" in letters
            and (
                "ɜː" in ipa_clean
                or "ɝ" in ipa_clean
                or "ɑː" in ipa_clean
                or "ɑr" in ipa_clean
            )
        )
        or ("othes" in letters and ("əʊðz" in ipa_clean or "oʊðz" in ipa_clean))
        or (_GU_EI_RE.search(letters) is not None and "ɡ" in ipa_clean and "w" not in ipa_clean)
        or (_BUS_IY_RE.search(letters) is not None and "ɪ" in ipa_clean)
        or (
            "owl" in letters
            and ("əʊl" in ipa_clean or "oʊl" in ipa_clean or "aʊl" in ipa_clean)
        )
        or ("au" in letters and "ɔː" in ipa_clean)
        or ("ew" in letters and ("juː" in ipa_clean or "uː" in ipa_clean))
        or (
            "s" in stem_no_tion
            and "sh" not in letters
            and "ch" not in letters
            and _PALATAL_SPELL_RE.search(letters) is None
            and "ʃ" in ipa_clean
            and "tʃ" not in ipa_clean
        )
    )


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


def _restore_silent_e(stem: str) -> str:
    if stem in _SILENT_E_EXACT:
        return _SILENT_E_EXACT[stem]
    if len(stem) >= 4 and stem[-1] == "l" and stem[-2] in _LE_CONSONANTS:
        return stem + "e"
    if stem.endswith(("v", "c", "dg", "is", "iz")):
        return stem + "e"
    if (
        len(stem) >= 4
        and stem.endswith(("at", "ut"))
        and stem[-3] not in _ASCII_VOWELS
        and sum(1 for ch in stem if ch in _ASCII_VOWELS) >= 2
    ):
        return stem + "e"
    return stem


def pronunciation_lemma_key(form: str) -> str:
    """Normalize regular English inflections to a base lemma key for deduplication."""
    word = _POSSESSIVE_SUFFIX_RE.sub("", form.strip().casefold())
    if len(word) <= 3:
        return word
    if (
        word.startswith("un")
        and len(word) >= 6
        and not word.startswith(_UN_PREFIX_BLOCKLIST)
    ):
        rest = word[2:]
        if len(rest) >= 4 and _has_ascii_vowel(rest):
            word = rest
    if len(word) > 5 and word not in _LY_STOPLIST:
        if word.endswith("ily"):
            word = word[:-3] + "y"
        elif word.endswith("ly"):
            word = word[:-2]
    if len(word) > 6 and word.endswith("ings"):
        word = word[:-1]
    if len(word) > 4 and word.endswith(("ies", "ied")):
        word = word[:-3] + "y"
    elif word.endswith("ing"):
        stem = word[:-3]
        if len(stem) >= 2 and _has_ascii_vowel(stem):
            simplified = _simplify_doubled_tail(stem)
            word = simplified if simplified != stem else _restore_silent_e(stem)
    elif word.endswith("ed"):
        stem = word[:-2]
        if len(stem) >= 2 and _has_ascii_vowel(stem):
            simplified = _simplify_doubled_tail(stem)
            word = simplified if simplified != stem else _restore_silent_e(stem)
    elif word.endswith("iest"):
        if len(word) > 6 and not word.endswith("priest"):
            word = word[:-4] + "y"
    elif (
        word.endswith("est")
        and word not in _EST_STOPLIST
        and not word.endswith(_EST_NON_SUPERLATIVE_SUFFIXES)
    ):
        stem = word[:-3]
        if len(stem) >= 4 and _has_ascii_vowel(stem):
            simplified = _simplify_doubled_tail(stem)
            word = simplified if simplified != stem else _restore_silent_e(stem)
    elif len(word) > 4 and word.endswith("oes") and word not in _OES_KEEP_E:
        word = word[:-2]
    elif word.endswith(("shes", "ches", "xes", "zes", "sses")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    word = _EN_DERIVATIVE_MAP.get(word, word)
    return _IRREGULAR_LEMMA_MAP.get(word, word)
