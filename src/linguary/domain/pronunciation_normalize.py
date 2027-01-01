"""Pure display IPA normalization and lemma key helpers (zero external deps)."""

from __future__ import annotations

from collections.abc import Mapping
import re
import unicodedata

from linguary.domain.errors import DomainError

_OPAQUE_A1_IPA_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "owl", "owls", "ceiling", "bury", "buried", "honour", "honor", "giant",
        "through", "though", "thought", "enough", "heart", "answer", "answered",
        "laugh",
        "laughed",
        "laughing",
        "clothes",
        "island",
        "climb",
        "comb",
        "knife",
        "knock",
        "honest",
        "autumn",
        "castle",
        "sugar",
        "sure",
        "busy",
        "business",
        "calm",
        "taught",
        "blood",
        "flood",
        "shoe",
        "shoes",
        "scissors",
        "handkerchief",
        "sign",
        "ache",
        "stomach",
        "choir",
        "queue",
        "sword",
        "debt",
        "doubt",
        "receipt",
        "subtle",
        "ghost",
        "guard",
        "guess",
        "guest",
        "guide",
        "guitar",
        "biscuit",
        "circuit",
        "cupboard",
        "wednesday",
        "february",
        "colonel",
        "iron",
    }
)

_GLOSSARY_PROPER_NAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "mr", "mrs", "ms", "miss", "dr", "prof", "professor", "sir", "lord", "lady",
        "madam", "madame", "captain", "colonel", "general", "king", "queen",
        "prince", "princess", "uncle", "aunt", "saint", "st", "the", "of", "and",
    }
)

_PROPER_NAME_TITLE_STOPLIST: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "miss",
        "dr",
        "professor",
        "uncle",
        "aunt",
        "sir",
        "lord",
        "lady",
        "king",
        "queen",
        "prince",
        "captain",
        "colonel",
        "lieutenant",
        "sergeant",
        "general",
        "madam",
        "father",
        "mother",
        "brother",
        "sister",
        "saint",
        "st",
    }
)

_ED_VOICELESS_RE = re.compile(r"([pkfʃ]|tʃ)d$")
_S_VOICELESS_RE = re.compile(r"([pkftθ])z$")
_POSSESSIVE_SUFFIX_RE = re.compile(r"['’]s$")
_UK_WEAK_FINAL_SEC_STRESS_RE = re.compile(r"ˌ(i|iz|ɪvz?)$")
_UK_PALATAL_YOD_RE = re.compile(r"(tʃ|dʒ|ʃ)j([ˈˌ]?(?:uː|ɔː))")
_UK_DRESS_E_RE = re.compile(r"e(?![ɪə])")
_STRESS_INSIDE_CLUSTER_RE = re.compile(r"tˈʃ|dˈʒ|tʃˈj|dʒˈj")
_UK_PALATAL_YOD_ISSUE_RE = re.compile(r"(?:tʃ|dʒ|ʃ)j(?:uː|ɔː)")
_POSTOBSTRUENT_L_RE = re.compile(r"(?<=[bcdfɡkpstvzðθʃʒ])l(?=[dz]?$)")
_POSTVOCALIC_R_RE = re.compile(r"r(?![ˈˌ]?[ɪieɛæʌɒɑɔʊuəɜao])")
_UK_DISALLOWED_VOWEL_RE = re.compile(r"ɝ|ɚ|oʊ|ɑ(?!ː)|ɔ(?![ːɪ])|ɜ(?!ː)|e(?!ɪ|ə)")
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
_WA_ROUNDED_IPA_RE = re.compile(r"w[ɒɑ](?!ː)")
_RARE_IPA_RE = re.compile(r"(?<!d)ʒ|θ|ð|ɔɪ|eə|ɪə|ʊə")
_TION_SUFFIX_RE = re.compile(r"(?:ti|si)ons?$")
_NON_ASCII_LETTER_RE = re.compile(r"[^a-z]")
_IPA_NON_PHONEME_RE = re.compile(r"[ˈˌː. ,/-]")
_IPA_SPACE_DOT_RE = re.compile(r"[. ]")
_IPA_STRESS_SPACE_RE = re.compile(r"[ˈˌ. ]")
_DIPHTHONG_PAIRS: frozenset[str] = frozenset(
    {"eɪ", "aɪ", "ɔɪ", "aʊ", "əʊ", "oʊ", "ɪə", "eə", "ʊə"}
)
_AFFRICATE_PAIRS: frozenset[str] = frozenset({"tʃ", "dʒ"})
_COGNATE_DERIVATIONAL_SUFFIXES: frozenset[str] = frozenset(
    {
        "y", "ey", "ter", "en", "ful", "less", "ness",
        "ish", "able", "ible", "ment", "ship", "hood",
        "ly", "ier", "iest",
    }
)
_NON_COMPOUND_SUFFIX_ENDINGS: tuple[str, ...] = (
    "tion", "sion", "ment", "ness", "able", "ible", "ship", "hood", "less", "ward", "wise",
    "ity", "ism", "ist", "ive", "ous", "ic", "al",
)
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


def validate_learner_ipa(ipa: str, *, variant: str = "uk", strict: bool = False) -> str:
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
    if strict:
        if is_missing_polysyllabic_stress(body):
            raise DomainError("в многосложном слове требуется основное ударение")
        if normalized_variant == "uk" and (_POSTVOCALIC_R_RE.search(body) or _UK_DISALLOWED_VOWEL_RE.search(body)):
            raise DomainError("недопустимый звук для британского произношения")
        if normalized_variant == "us" and ("ɒ" in body or "əʊ" in body):
            raise DomainError("недопустимый звук для американского произношения")
    issues = ipa_sanity_issues(canonical, variant=normalized_variant)
    if issues:
        raise DomainError(
            f"некорректная транскрипция IPA {ipa!r} ({normalized_variant}): {', '.join(issues)}"
        )
    return canonical


_GENERIC_PLACE_AND_ORG_NOUNS = frozenset(
    "alley drive street road lane avenue square bank house hall castle school college academy "
    "forest wood woods tower bridge station express pub inn tavern shop park garden way cross "
    "hill mount mountain river lake sea island ministry office department order club society".split()
)
_PHRASE_STOPWORDS = _PROPER_NAME_TITLE_STOPLIST | _GLOSSARY_PROPER_NAME_STOPWORDS | _GENERIC_PLACE_AND_ORG_NOUNS


def _phrase_ipa_parts(source_text: str, ipa: str, variant: str) -> tuple[list[str], list[int], list[str]]:
    words = source_text.translate(str.maketrans("’‘ʼ", "'" * 3)).split()
    distinctive = []
    for index, word in enumerate(words):
        if word.endswith(".") and word[:-1].casefold() in {"mr", "mrs", "ms", "dr", "st", "prof"}:
            word = word[:-1]
        segments = re.split("['-]", word)
        if len(word) > 200 or not all(
            part and part[0].isalpha()
            and all(char.isalpha() or unicodedata.category(char).startswith("M") for char in part)
            for part in segments
        ):
            raise DomainError("недопустимая форма слова для транскрипции IPA")
        if word.casefold() not in _PHRASE_STOPWORDS:
            distinctive.append(index)
    body = ipa.strip()
    if body.startswith("/") and body.endswith("/"):
        body = body[1:-1]
    if "/" in body:
        raise DomainError("неверные слэши в транскрипции IPA")
    readings = [validate_learner_ipa(token, variant=variant, strict=True).strip("/") for token in body.split()]
    if not distinctive or not readings or not (
        len(readings) == len(words) or len(readings) == len(distinctive) == 1
    ):
        raise DomainError("число слов в транскрипции IPA не соответствует термину")
    return words, distinctive, readings


def validate_phrase_learner_ipa(source_text: str, ipa: str, *, variant: str) -> str:
    """Return canonical IPA after aligning the reading with the source phrase."""
    _, _, readings = _phrase_ipa_parts(source_text, ipa, variant)
    return "/" + " ".join(readings) + "/"


def distinctive_phrase_readings(source_text: str, ipa: str, *, variant: str) -> tuple[tuple[int, str, str], ...]:
    """Pair each distinctive source position and form with its aligned reading."""
    words, distinctive, readings = _phrase_ipa_parts(source_text, ipa, variant)
    return tuple((i, words[i], readings[i] if len(readings) > 1 else readings[0]) for i in distinctive)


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
        if _POSTOBSTRUENT_L_RE.search(text):
            text = _POSTOBSTRUENT_L_RE.sub("əl", text)
            if "ˈ" not in text and "ˌ" not in text:
                text = "ˈ" + text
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


def _clean_letters_and_ipa(form: str, display_ipa: str) -> tuple[str, str]:
    letters = _NON_ASCII_LETTER_RE.sub("", form.strip().casefold())
    ipa_clean = display_ipa.strip().strip("/").split(",", 1)[0].strip()
    return letters, ipa_clean


def phonetic_difficulty_score(form: str, display_ipa: str) -> int:
    """Estimate spelling-to-sound opacity for ranking standalone IPA candidates."""
    letters, ipa_clean = _clean_letters_and_ipa(form, display_ipa)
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
        or ("cei" in letters and "siː" in ipa_clean)
        or (re.match(r"^h[aeiou]", letters) is not None and "h" not in ipa_clean)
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
            ("wa" in letters or "qua" in letters)
            and _WA_ROUNDED_IPA_RE.search(ipa_clean) is not None
        )
        or (
            "s" in stem_no_tion
            and "sh" not in letters
            and "ch" not in letters
            and _PALATAL_SPELL_RE.search(letters) is None
            and "ʃ" in ipa_clean
            and "tʃ" not in ipa_clean
        )
    )


def has_opaque_spelling(form: str, display_ipa: str) -> bool:
    letters, ipa = _clean_letters_and_ipa(form, display_ipa)
    return bool(letters and ipa and _has_opaque_spelling(letters, _TION_SUFFIX_RE.sub("", letters), ipa))


def has_opaque_spelling_or_rare_ipa(form: str, display_ipa: str) -> bool:
    """Return True when `form`/`display_ipa` has opaque spelling, rare phonemes, or loan suffixes."""
    letters, ipa_clean = _clean_letters_and_ipa(form, display_ipa)
    if not letters or not ipa_clean:
        return False
    return (
        _has_opaque_spelling(letters, _TION_SUFFIX_RE.sub("", letters), ipa_clean)
        or _RARE_IPA_RE.search(ipa_clean) is not None
        or letters.endswith(_LOAN_SUFFIXES)
    )


def syllable_nuclei_count(display_ipa: str) -> int:
    """Count syllable nuclei in the primary alternative of `display_ipa`."""
    _, ipa_clean = _clean_letters_and_ipa("", display_ipa)
    return _count_syllable_nuclei(ipa_clean) if ipa_clean else 0


def _proper_name_opaque_shapes(letters: str) -> tuple[bool, bool, bool, bool]:
    has_s_shape = (
        "s" in letters
        and not any(tok in letters for tok in ("sh", "ch", "ss", "ti", "ci"))
    )
    has_final_e = letters.endswith("e") and not letters.endswith(("ee", "ie", "ye"))
    has_ch_shape = "ch" in letters and "sh" not in letters
    has_cluster = (
        "cester" in letters
        or letters.endswith(("wich", "burgh"))
        or "ough" in letters
        or "augh" in letters
    )
    return has_s_shape, has_final_e, has_ch_shape, has_cluster


def may_be_opaque_proper_name_spelling(form: str) -> bool:
    """Fast orthographic pre-filter matching the 4 rules of `is_opaque_proper_name`."""
    letters = form.strip().casefold()
    if len(letters) < 4 or not letters.isascii() or not letters.isalpha():
        return False
    return any(_proper_name_opaque_shapes(letters))


def is_opaque_proper_name(form: str, display_ipa: str) -> bool:
    """Book-neutral 4-rule predicate for orthographically opaque dictionary proper names."""
    letters = form.strip().casefold()
    if len(letters) < 4 or not letters.isascii() or not letters.isalpha():
        return False
    ipa = display_ipa.strip().strip("/").split(",", 1)[0].strip()
    if not ipa:
        return False
    has_s_shape, has_final_e, has_ch_shape, _ = _proper_name_opaque_shapes(letters)
    has_pure_sh = "ʃ" in ipa and "tʃ" not in ipa
    if (has_s_shape or has_ch_shape) and has_pure_sh:
        return True
    if has_final_e and ipa.endswith(("i", "iː")):
        return True
    return (
        ("cester" in letters and "sɛst" not in ipa)
        or (letters.endswith("wich") and not ipa.endswith("wɪtʃ"))
        or (letters.endswith("burgh") and not ipa.endswith("ɡ"))
        or "ough" in letters
        or "augh" in letters
    )


def strip_regular_inflection_ipa(
    form: str,
    display_ipa: str,
    *,
    keep_stress: bool = False,
) -> str:
    """Strip transparent regular inflectional IPA tail aligned with `pronunciation_lemma_key`.

    Works both on inflected surface forms (`("sweating", "/ˈswɛtɪŋ/")`) and on pre-lemmatized
    projection keys whose IPA still belongs to an inflected occurrence (`("sweat", "ˈswɛtɪŋ")`).
    Set `keep_stress=True` when feeding the result back into `phonetic_difficulty_score`.
    """
    word = _POSSESSIVE_SUFFIX_RE.sub("", form.strip().casefold())
    _, ipa_clean = _clean_letters_and_ipa("", display_ipa)
    ipa = (_IPA_SPACE_DOT_RE if keep_stress else _IPA_STRESS_SPACE_RE).sub("", ipa_clean)
    if not word or not ipa:
        return ipa
    lemma = pronunciation_lemma_key(form)
    if ipa.endswith("ɪŋ") and not lemma.endswith("ng") and len(ipa) > 3:
        return ipa[:-2]
    if word.endswith("ly") and not lemma.endswith("ly") and ipa.endswith("li") and len(ipa) > 3:
        return ipa[:-2]
    if word.endswith("est") and not lemma.endswith("est") and ipa.endswith(("ɪst", "əst")) and len(ipa) > 4:
        return ipa[:-3]
    if (
        ipa.endswith(("ɪd", "əd"))
        and len(ipa) > 3
        and ipa[:-2].endswith(("t", "d"))
        and (word.endswith("ed") or (word == lemma and not lemma.endswith(("ed", "id", "ad", "od", "ud"))))
    ):
        return ipa[:-2]
    if (
        ipa.endswith(("t", "d"))
        and len(ipa) > 2
        and not lemma.endswith(("t", "d", "te", "de", "th"))
        and (word.endswith("ed") or word == lemma)
    ):
        return ipa[:-1]
    if (
        ipa.endswith(("ɪz", "əz"))
        and len(ipa) > 3
        and ipa[:-2].endswith(("s", "z", "ʃ", "ʒ"))
        and not lemma.endswith(("s", "z", "se", "ze", "ce", "x"))
        and (word.endswith("s") or word == lemma)
    ):
        return ipa[:-2]
    if (
        ipa.endswith(("s", "z"))
        and len(ipa) > 2
        and not lemma.endswith(("s", "z", "se", "ze", "ce", "x"))
        and (word.endswith("s") or word == lemma)
    ):
        return ipa[:-1]
    return ipa


def _clean_ipa_prefix_boundary(short_p: str, long_p: str) -> bool:
    if not long_p.startswith(short_p):
        return False
    if len(long_p) == len(short_p):
        return True
    nxt = long_p[len(short_p)]
    return nxt != "ː" and (short_p[-1] + nxt) not in _DIPHTHONG_PAIRS


def _clean_ipa_suffix_boundary(short_p: str, long_p: str) -> bool:
    if not long_p.endswith(short_p):
        return False
    if len(long_p) == len(short_p):
        return True
    prev = long_p[len(long_p) - len(short_p) - 1]
    return (prev + short_p[0]) not in (_DIPHTHONG_PAIRS | _AFFRICATE_PAIRS)


def are_pronunciation_cognates(form_a: str, ipa_a: str, form_b: str, ipa_b: str) -> bool:
    """Return True when two forms are cognates sharing the same root pronunciation core.

    Unifies pairs like `sweaty`/`sweating`, `laughed`/`laughter`, `weight`/`weighing`,
    `guard`/`bodyguards`, while keeping pairs with distinct root pronunciations or unrelated
    stems (`photograph`/`photography`, `nation`/`imagination`, `watch`/`wristwatch`,
    `limb`/`limber`, `numb`/`number`, `head`/`headache`, `chaos`/`chaotic`) separate.
    """
    la = pronunciation_lemma_key(form_a)
    lb = pronunciation_lemma_key(form_b)
    if not la or not lb or not la.isascii() or not lb.isascii():
        return False
    pa = strip_regular_inflection_ipa(form_a, ipa_a)
    pb = strip_regular_inflection_ipa(form_b, ipa_b)
    if not pa or not pb:
        return False
    if la == lb:
        return pa == pb or _clean_ipa_prefix_boundary(pa, pb) or _clean_ipa_prefix_boundary(pb, pa)
    if len(la) <= len(lb):
        short_l, short_p, long_l, long_p = la, pa, lb, pb
    else:
        short_l, short_p, long_l, long_p = lb, pb, la, pa
    if len(short_l) < 4 or len(short_p) < 2:
        return False
    if long_l.startswith(short_l):
        tail = long_l[len(short_l) :]
        tail_dedup = tail[1:] if len(tail) >= 2 and tail[0] == short_l[-1] else tail
        if (
            tail in _COGNATE_DERIVATIONAL_SUFFIXES
            or tail_dedup in _COGNATE_DERIVATIONAL_SUFFIXES
            or (short_l.endswith("eigh") and tail == "t")
        ):
            if not _clean_ipa_prefix_boundary(short_p, long_p):
                return False
            # Reject silent-final-b awakening (`bomb`/`bombard`, `numb`/`number`, `limb`/`limber`).
            if (
                short_l.endswith("mb")
                and short_p.endswith("m")
                and long_p[len(short_p) :].startswith("b")
            ):
                return False
            return True
    if short_l.endswith("e") and len(short_l) >= 5 and long_l.startswith(short_l[:-1]):
        tail = long_l[len(short_l) - 1 :]
        if tail and tail[0] in _ASCII_VOWELS and tail in _COGNATE_DERIVATIONAL_SUFFIXES:
            return _clean_ipa_prefix_boundary(short_p, long_p)
    if (
        len(short_l) >= 5
        and short_l[0] not in _ASCII_VOWELS
        and _count_syllable_nuclei(short_p) == 1
        and not short_l.endswith(_NON_COMPOUND_SUFFIX_ENDINGS)
        and long_l.endswith(short_l)
        and _clean_ipa_suffix_boundary(short_p, long_p)
    ):
        head = long_l[: -len(short_l)]
        head_ipa = long_p[: -len(short_p)]
        if (
            len(head) >= 3
            and _has_ascii_vowel(head)
            and _count_syllable_nuclei(head_ipa) >= 1
            and not (head.endswith("k") and short_l.startswith("n"))
            and not (head.endswith("w") and short_l.startswith("r"))
            and not (len(head) >= 2 and head[-1] == head[-2] and head[-1] not in "ls")
            and phonetic_difficulty_score(head, f"/{head_ipa}/") == 0
            and not _has_opaque_spelling(head, _TION_SUFFIX_RE.sub("", head), head_ipa)
        ):
            return True
    return False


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
