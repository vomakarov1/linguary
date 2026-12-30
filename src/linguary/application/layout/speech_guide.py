"""Book-neutral chapter speech guide for recurring non-standard spoken reductions.

Pure application-layer projection over chapter dialogue and `speech_style`
difficulties/notes. Nothing is stored and no model is called.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from linguary.application.a2_core_vocab import (
    A2_CORE_VOCABULARY,
    _DOUBLEABLE_CONSONANTS,
    _TWO_LETTER_ING_STEMS,
    _VERB_INFLECT_ROOTS,
    _allows_undoubled_stem,
)
from linguary.application.analysis_merge import (
    COLLOQUIAL_SPEECH_CONTRACTIONS,
    LEXICAL_DIALECT_SLANG_WORDS,
    PHONETIC_DIALECT_WORDS,
)
from linguary.domain import (
    BlockProcessingResult,
    DocumentSection,
)
from linguary.domain.content_plan import (
    ContentEvidence,
    ContentPlan,
    Difficulty,
    HelpEvidence,
    artifact_key,
)
from linguary.domain.dialogue_quotes import dialogue_quote_spans

DEFAULT_SPEECH_GUIDE_TITLE = "Особенности разговорной речи в этой главе"
SPEECH_GUIDE_MIN_LINES = 4
SPEECH_GUIDE_MIN_NEW_MARKERS = 3
SPEECH_GUIDE_MAX_ENTRIES = 10

_APOSTROPHES_TO_ASCII = str.maketrans({
    "\u2019": "'",
    "\u2018": "'",
    "\u02bc": "'",
    "`": "'",
})
_QUOTE_CLOSE_FOR_OPEN: dict[str, str] = {
    "\u2018": "\u2019",
    "\u201c": "\u201d",
    "\u00ab": "\u00bb",
    '"': '"',
}

#: Valid non-verb `-in'` reductions (pronouns and common `-ing` nouns).
_IN_REDUCTION_SPECIALS: frozenset[str] = frozenset({
    "nothin",
    "somethin",
    "everythin",
    "anythin",
    "mornin",
    "evenin",
    "darlin",
    "puddin",
    "lightnin",
})

#: Real English words ending in `-in` that are NOT g-dropped `-ing` forms.
_NON_ING_IN_WORDS: frozenset[str] = frozenset({
    "basin",
    "casein",
    "formalin",
    "heroin",
    "latin",
    "matin",
    "raisin",
    "satin",
})

#: Common English literary verbs outside CEFR A2 core vocabulary that frequently take `-in'`.
_EXTRA_DIALECT_ING_VERBS: frozenset[str] = frozenset(
    """
    ache argue babble bang bark beg bleed bless blink blush boast boil bolt brag budge
    bump burn bust cackle chase cheat chew choke chop chuckle crawl creep crouch crush
    curse dash demand dig dive dodge doze drag drift drip drown duck escape fade faint
    fetch fiddle flap flash float flutter fool freeze frown fuss gallop gasp giggle
    glare glow grin groan growl grumble grunt guard gulp heal holler hop hover howl
    hunt itch kneel knit lean leap loom meddle melt mend mess mope mumble murmur mutter
    nag nod peek peer pinch plead poke pray quarrel rescue rip roar roast rob sail
    scold scowl scratch scream scrub sew shiver shove shrug sigh sink skip slam slap
    smack smash sneak sneer sneeze sniff snigger snooze snore snort soak soar sob spill
    spit sprawl squeeze stammer stare starve steal steer stir stitch stomp stuff
    stumble suppose swear sweat sweep tease thump tramp trap tremble trick trot tug
    tumble vanish roam whine whisper whistle wiggle wink wriggle yank yawn yell
    """.split()
)

_ING_VERB_ROOTS: frozenset[str] = (
    _VERB_INFLECT_ROOTS | frozenset({"do", "be"}) | _EXTRA_DIALECT_ING_VERBS
)

#: Unambiguous phonetic/orthographic marker specs: `(marker_key, regex, form, standard)`.
_UNAMBIGUOUS_SPECS: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
    ("yeh", re.compile(r"\byeh(?:['’](?:re|ve|ll|d)(?:['’]ve)?)?\b", re.IGNORECASE), "yeh", "you"),
    ("yer", re.compile(r"\byer(?:['’](?:re|ve|ll|d)(?:['’]ve)?)?\b", re.IGNORECASE), "yer", "your / you’re"),
    ("yerself", re.compile(r"\byerself\b", re.IGNORECASE), "yerself", "yourself"),
    ("ter", re.compile(r"\bter\b", re.IGNORECASE), "ter", "to"),
    ("fer", re.compile(r"\bfer\b", re.IGNORECASE), "fer", "for"),
    ("summat", re.compile(r"\bsummat\b", re.IGNORECASE), "summat", "something"),
    ("meself", re.compile(r"\bmeself\b", re.IGNORECASE), "meself", "myself"),
    ("mighta", re.compile(r"\bmighta\b", re.IGNORECASE), "mighta", "might have"),
    ("shouldn'ta", re.compile(r"\bshouldn['’]ta\b", re.IGNORECASE), "shouldn’ta", "shouldn’t have"),
    ("wouldn'ta", re.compile(r"\bwouldn['’]ta\b", re.IGNORECASE), "wouldn’ta", "wouldn’t have"),
    ("couldn'ta", re.compile(r"\bcouldn['’]ta\b", re.IGNORECASE), "couldn’ta", "couldn’t have"),
    ("shoulda", re.compile(r"\bshoulda\b", re.IGNORECASE), "shoulda", "should have"),
    ("woulda", re.compile(r"\bwoulda\b", re.IGNORECASE), "woulda", "would have"),
    ("coulda", re.compile(r"\bcoulda\b", re.IGNORECASE), "coulda", "could have"),
    ("musta", re.compile(r"\bmusta\b", re.IGNORECASE), "musta", "must have"),
    ("an'", re.compile(r"(?<![\w'‘’])an['’](?=\s|$|[,.!?;:—–-])", re.IGNORECASE), "an’", "and"),
    ("o'", re.compile(r"(?<![\w'‘’])o['’](?=\s+[A-Za-z])", re.IGNORECASE), "o’", "of"),
    ("'em", re.compile(r"(?<!\w)['’]em\b", re.IGNORECASE), "’em", "them"),
    ("las'", re.compile(r"(?<![\w'‘’])las['’](?=\s+[A-Za-z])", re.IGNORECASE), "las’", "last"),
    ("don'", re.compile(r"(?<![\w'‘’])don['’](?=\s+[A-Za-z])", re.IGNORECASE), "don’", "don’t"),
)
_UNAMBIGUOUS_SPEC_BY_KEY: Mapping[str, tuple[str, str]] = {
    key: (form, standard) for key, _, form, standard in _UNAMBIGUOUS_SPECS
}

#: Supplementary colloquialisms: enrich entries when threshold is met, never trigger alone.
_SUPPLEMENTARY_SPECS: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
    ("dunno", re.compile(r"\bdunno\b", re.IGNORECASE), "dunno", "don’t know"),
    ("gotta", re.compile(r"\bgotta\b", re.IGNORECASE), "gotta", "have got to"),
    ("outta", re.compile(r"\boutta\b", re.IGNORECASE), "outta", "out of"),
    ("gonna", re.compile(r"\bgonna\b", re.IGNORECASE), "gonna", "going to"),
    ("wanna", re.compile(r"\bwanna\b", re.IGNORECASE), "wanna", "want to"),
    ("lemme", re.compile(r"\blemme\b", re.IGNORECASE), "lemme", "let me"),
    ("gimme", re.compile(r"\bgimme\b", re.IGNORECASE), "gimme", "give me"),
    ("ain't", re.compile(r"\bain['’]t\b", re.IGNORECASE), "ain’t", "am not / isn’t / aren’t"),
)
_SUPPLEMENTARY_SPEC_BY_KEY: Mapping[str, tuple[str, str]] = {
    key: (form, standard) for key, _, form, standard in _SUPPLEMENTARY_SPECS
}

_IN_REDUCTION_RE = re.compile(r"\b([A-Za-z]{2,}in)['’](?!\w)")
_WE_THEY_WAS_RE = re.compile(r"\b(we|they)\s+was\b", re.IGNORECASE)
_YOU_WAS_RE = re.compile(
    r"(?:^|[,.!?;:—–-]\s*|"
    r"\b(?:if|when|while|as|since|because|cos|though|although|before|after|until|unless|"
    r"that|and|but|or|so|then|where|why|how|thought|said|knew|know|bet|reckon|suppose|"
    r"guess|wish|hope|think|mean|see)\s+|"
    r"\ban['’]\s+)(you)\s+was\b",
    re.IGNORECASE,
)

_STANDARD_ENGLISH_CONTRACTION_RE = re.compile(
    r"^(?:"
    r"(?:must|would|could|should|might|may)(?:n't)?'ve"
    r"|(?:is|are|was|were|do|does|did|have|has|had|wo|would|ca|could|should|sha|must|might|need|dare|ought)n't"
    r"|(?:i|you|he|she|it|we|they|who|what|where|when|why|how|that|there|here)'(?:m|re|s|ve|d|ll)"
    r"|let's"
    r"|o'clock"
    r")$",
    re.IGNORECASE,
)

_LLM_QUOTED_PAIR_RE = re.compile(
    r"[«\"'‘“](-?['’]?[A-Za-z][A-Za-z'’-]{0,20}['’]?)[»\"'’”]\s*"
    r"(?:=|→|->|=>|(?:(?:используется|употребляется|стоит|звучит|идёт|идет)\s+)?вместо(?:\s+(?:стандартн\w*|обычн\w*|литературн\w*))?|означает|значит)\s*"
    r"[«\"'‘“](-?[A-Za-z][A-Za-z\s'’/-]{0,28})[»\"'’”]",
    re.IGNORECASE,
)
_LLM_UNQUOTED_EQ_RE = re.compile(
    r"(?<![\w'‘’«\"“-])(-?['’]?[A-Za-z][A-Za-z'’-]{0,20}['’]?)\s*"
    r"(?:=|→|->|=>)\s*"
    r"(-?[A-Za-z][A-Za-z'’-]{0,20}(?:\s+(?:have|not|know|to|of|me|you|my|your|his|her|their|our|them|are|were|was|be|got|would|had|will|a|the|ing)\b){0,2})",
    re.IGNORECASE,
)
_LLM_UNQUOTED_VMESTO_RE = re.compile(
    r"(?<![\w'‘’«\"“-])([A-Za-z]{2,15}['’]?)\s+вместо(?:\s+(?:стандартн\w*|обычн\w*|литературн\w*))?\s+([A-Za-z]{2,15})(?!\w)",
    re.IGNORECASE,
)
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]*)*")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_EXTRA_ANCHOR_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "so", "as", "at", "by", "for", "from",
    "in", "of", "on", "to", "up", "out", "off", "with", "into", "over", "about",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "this", "that", "these", "those",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "done", "have", "has", "had",
    "will", "would", "can", "could", "shall", "should", "may", "might", "must",
    "not", "no", "yes", "all", "one", "two", "just", "now", "then", "here", "there",
    "what", "who", "when", "where", "why", "how", "very", "well", "too", "also",
})

_EXPANDED_MARKERS: Mapping[str, frozenset[str]] = {
    "yeh": frozenset({"yeh", "yeh're", "yeh've", "yeh'll", "yeh'd", "yeh'd've"}),
    "yer": frozenset({"yer", "yer're", "yer've", "yer'll", "yer'd", "yer'd've"}),
    "you/we was": frozenset({"you/we was", "you was", "we was", "they was"}),
}


@dataclass(frozen=True, slots=True)
class SpeechGuideEntry:
    """One non-standard spoken form paired with its standard English equivalent."""

    form: str
    standard: str
    example: str = ""
    marker_key: str = ""
    count: int = 1


@dataclass(frozen=True, slots=True)
class SpeechGuide:
    """Chapter-front compact reference for recurring non-standard spoken reductions."""

    title: str
    entries: tuple[SpeechGuideEntry, ...]
    explained_markers: frozenset[str] = frozenset()
    intro: str = ""


@dataclass(slots=True)
class _MarkerBucket:
    marker_key: str
    form: str
    standard: str
    count: int
    first_pos: tuple[int, int]
    supplementary: bool = False
    example: str = ""


def _to_curly_apostrophe(text: str) -> str:
    return text.replace("'", "\u2019")


def _to_ascii_key(text: str) -> str:
    return " ".join(text.translate(_APOSTROPHES_TO_ASCII).casefold().split())


def is_valid_in_reduction(word: str) -> bool:
    """Validate a g-dropped `-in` word via verb stemming plus known `-in'` pronouns/nouns."""
    low = word.strip().casefold()
    if len(low) < 4 or not low.endswith("in") or not low.isascii() or not low.isalpha():
        return False
    if low in _IN_REDUCTION_SPECIALS:
        return True
    if low in A2_CORE_VOCABULARY or low in _NON_ING_IN_WORDS:
        return False
    if low.endswith("yin") and (low[:-3] + "ie") in _ING_VERB_ROOTS:
        return True
    base = low[:-2]
    if (
        (len(base) >= 3 or base in _TWO_LETTER_ING_STEMS)
        and _allows_undoubled_stem(base)
        and base in _ING_VERB_ROOTS
    ):
        return True
    if len(base) >= 2 and (base + "e") in _ING_VERB_ROOTS:
        return True
    if (
        len(base) >= 4
        and base[-1] == base[-2]
        and base[-1] in _DOUBLEABLE_CONSONANTS
        and base[:-1] in _ING_VERB_ROOTS
    ):
        return True
    if len(base) >= 4 and base.endswith("ck") and base[:-1] in _ING_VERB_ROOTS:
        return True
    return False


def _dialogue_inner_spans(text: str) -> tuple[tuple[int, str], ...]:
    """Return `(quote_start, inner_text)` for each dialogue quotation in `text`.

    Closing delimiters of closed quotes are stripped so UK closing single quotes
    such as `‘Come in’` or `‘again’` are never mistaken for trailing apostrophes.
    """
    spans = dialogue_quote_spans(text)
    if not spans:
        return ()
    result: list[tuple[int, str]] = []
    for start, end in spans:
        segment = text[start:end]
        if not segment:
            continue
        close = _QUOTE_CLOSE_FOR_OPEN.get(segment[0])
        if close is not None:
            if len(segment) >= 2 and segment[-1] == close:
                inner = segment[1:-1]
            else:
                inner = segment[1:]
        else:
            inner = segment
        if inner:
            result.append((start, inner))
    return tuple(result)


def _strip_outer_quotes(text: str) -> str:
    stripped = text.strip()
    if len(stripped) >= 2:
        close = _QUOTE_CLOSE_FOR_OPEN.get(stripped[0])
        if close is not None and stripped[-1] == close:
            return stripped[1:-1]
    return stripped


def _normalize_llm_pair(
    raw_lhs: str, raw_rhs: str
) -> tuple[str, str, str, bool] | None:
    """Validate and normalize an LLM `(lhs, rhs)` speech-reduction pair.

    Returns `(marker_key, display_form, display_standard, is_supplementary)` or `None`.
    """
    lhs_ascii = _to_ascii_key(raw_lhs.strip(".,;:!?()[]"))
    rhs_ascii = _to_ascii_key(raw_rhs.strip(".,;:!?()[]"))
    if not lhs_ascii or not rhs_ascii or lhs_ascii == rhs_ascii:
        return None
    if _CYRILLIC_RE.search(lhs_ascii) or _CYRILLIC_RE.search(rhs_ascii):
        return None
    if not lhs_ascii.isascii() or not rhs_ascii.isascii():
        return None
    if any(ch.isdigit() for ch in lhs_ascii) or any(ch.isdigit() for ch in rhs_ascii):
        return None
    rhs_words = rhs_ascii.split()
    if not (1 <= len(rhs_words) <= 3):
        return None
    if lhs_ascii in LEXICAL_DIALECT_SLANG_WORDS:
        return None
    if _STANDARD_ENGLISH_CONTRACTION_RE.fullmatch(lhs_ascii) is not None:
        return None
    if len(lhs_ascii) == 1:
        return None

    if lhs_ascii == "-in'" or (
        lhs_ascii.endswith("in'") and is_valid_in_reduction(lhs_ascii[:-1])
    ):
        return ("-in'", "-in’", "-ing", False)
    if lhs_ascii in {"yeh", "yeh're", "yeh've", "yeh'll", "yeh'd", "yeh'd've"}:
        return ("yeh", "yeh", "you", False)
    if lhs_ascii in {"yer", "yer're", "yer've", "yer'll", "yer'd", "yer'd've"}:
        return ("yer", "yer", "your / you’re", False)
    if lhs_ascii in {"you was", "we was", "they was", "you/we was"}:
        return ("you/we was", lhs_ascii, rhs_ascii, False)
    if lhs_ascii in _UNAMBIGUOUS_SPEC_BY_KEY:
        form, standard = _UNAMBIGUOUS_SPEC_BY_KEY[lhs_ascii]
        return (lhs_ascii, form, standard, False)
    if lhs_ascii in _SUPPLEMENTARY_SPEC_BY_KEY:
        form, standard = _SUPPLEMENTARY_SPEC_BY_KEY[lhs_ascii]
        return (lhs_ascii, form, standard, True)
    if lhs_ascii in COLLOQUIAL_SPEECH_CONTRACTIONS:
        return (
            lhs_ascii,
            _to_curly_apostrophe(lhs_ascii),
            _to_curly_apostrophe(rhs_ascii),
            True,
        )
    if lhs_ascii.startswith("-") and lhs_ascii != "-in'":
        return None
    return (
        lhs_ascii,
        _to_curly_apostrophe(lhs_ascii),
        _to_curly_apostrophe(rhs_ascii),
        False,
    )


def extract_speech_style_pairs(text: str) -> tuple[tuple[str, str, str, bool], ...]:
    """Extract normalized `(marker_key, form, standard, is_supplementary)` pairs from LLM text."""
    if not text:
        return ()
    found: list[tuple[str, str, str, bool]] = []
    seen_keys: set[str] = set()
    for pattern in (_LLM_QUOTED_PAIR_RE, _LLM_UNQUOTED_EQ_RE, _LLM_UNQUOTED_VMESTO_RE):
        for match in pattern.finditer(text):
            normalized = _normalize_llm_pair(match.group(1), match.group(2))
            if normalized is None or normalized[0] in seen_keys:
                continue
            seen_keys.add(normalized[0])
            found.append(normalized)
    return tuple(found)


def _scan_text_markers(text: str) -> tuple[set[str], set[str]]:
    """Return `(unambiguous_keys, supplementary_keys)` detected in dialogue text."""
    unambiguous: set[str] = set()
    supplementary: set[str] = set()
    for key, pattern, _, _ in _UNAMBIGUOUS_SPECS:
        if pattern.search(text) is not None:
            unambiguous.add(key)
    for match in _IN_REDUCTION_RE.finditer(text):
        if is_valid_in_reduction(match.group(1)):
            unambiguous.add("-in'")
            break
    if _WE_THEY_WAS_RE.search(text) is not None or _YOU_WAS_RE.search(text) is not None:
        unambiguous.add("you/we was")
    for key, pattern, _, _ in _SUPPLEMENTARY_SPECS:
        if pattern.search(text) is not None:
            supplementary.add(key)
    return unambiguous, supplementary


def difficulty_speech_markers(difficulty: Difficulty) -> frozenset[str]:
    """Speech-style marker keys explained by `difficulty` (phonetic, LLM pairs, and slang)."""
    markers: set[str] = set()
    points_text = " ".join(
        point.description.strip()
        for point in difficulty.required_points
        if point.description and point.description.strip()
    )
    for marker_key, _, _, _ in extract_speech_style_pairs(points_text):
        markers.add(marker_key)

    anchor_words: set[str] = set()
    for anchor in difficulty.anchors:
        cleaned = _strip_outer_quotes(anchor.quote)
        unambiguous, supplementary = _scan_text_markers(cleaned)
        markers.update(unambiguous)
        markers.update(supplementary)
        for token in _ASCII_TOKEN_RE.findall(cleaned):
            norm = _to_ascii_key(token)
            if norm in LEXICAL_DIALECT_SLANG_WORDS:
                markers.add(norm)
            elif norm and norm not in _EXTRA_ANCHOR_STOPWORDS:
                anchor_words.add(norm)

    if points_text and anchor_words:
        points_tokens = {
            _to_ascii_key(tok) for tok in _ASCII_TOKEN_RE.findall(points_text)
        }
        covered_expanded = expand_explained_markers(markers)
        for word in anchor_words & points_tokens:
            if (
                word in covered_expanded
                or word in PHONETIC_DIALECT_WORDS
                or word in COLLOQUIAL_SPEECH_CONTRACTIONS
                or word in A2_CORE_VOCABULARY
                or _STANDARD_ENGLISH_CONTRACTION_RE.fullmatch(word) is not None
            ):
                continue
            if word.endswith("in'") and is_valid_in_reduction(word[:-1]):
                continue
            if len(word) >= 3:
                markers.add(word)
    return frozenset(markers)


def expand_explained_markers(keys: Sequence[str] | set[str] | frozenset[str]) -> frozenset[str]:
    """Expand canonical marker keys to cover contracted surface variants (`yeh're`, `you was`)."""
    expanded: set[str] = set()
    for key in keys:
        expanded.add(key)
        extra = _EXPANDED_MARKERS.get(key)
        if extra is not None:
            expanded.update(extra)
    return frozenset(expanded)


def _linked_speech_style_texts(
    section: DocumentSection,
    plan: ContentPlan | None,
    results: Mapping[str, BlockProcessingResult],
) -> tuple[tuple[int, str], ...]:
    """Collect `(block_index, text)` explanations from `speech_style` difficulties and linked notes."""
    if plan is None:
        return ()
    speech_diffs = [item for item in plan.difficulties if item.kind == "speech_style"]
    if not speech_diffs:
        return ()
    block_index_by_id = {block.id: idx for idx, block in enumerate(section.ordered_blocks)}
    speech_ids = {item.id for item in speech_diffs}
    collected: list[tuple[int, str]] = []
    for difficulty in speech_diffs:
        idx = block_index_by_id.get(difficulty.owner_block_id, len(section.ordered_blocks))
        parts = [
            pt.description.strip()
            for pt in difficulty.required_points
            if pt.description and pt.description.strip()
        ]
        if parts:
            collected.append((idx, " ".join(parts)))
    speech_block_ids = {
        block_id
        for item in speech_diffs
        for block_id in (item.owner_block_id, *(anchor.block_id for anchor in item.anchors))
    }
    for idx, block in enumerate(section.ordered_blocks):
        result = results.get(block.id)
        if result is None:
            continue
        for assistance in result.fragment_assistances:
            if assistance.difficulty_id in speech_ids and assistance.text:
                collected.append((idx, assistance.text))
        evidence_obj = result.content_evidence
        evidences: tuple[HelpEvidence, ...] = (
            tuple(item for item in evidence_obj.evidence if isinstance(item, HelpEvidence))
            if isinstance(evidence_obj, ContentEvidence)
            else ()
        )
        speech_note_keys: set[str] = {
            ev.artifact_key
            for ev in evidences
            if ev.difficulty_id in speech_ids and ev.artifact_kind == "language_note.note"
        }
        speech_hint_keys: set[str] = {
            ev.artifact_key
            for ev in evidences
            if ev.difficulty_id in speech_ids and ev.artifact_kind == "glossary_hint.note"
        }
        if speech_note_keys:
            for note in result.language_notes:
                note_key = artifact_key(
                    "language_note.note",
                    note.block_id,
                    {
                        "original_excerpt": note.original_excerpt,
                        "note": note.note,
                        "translated_excerpt": note.translated_excerpt,
                    },
                )
                if note_key in speech_note_keys:
                    collected.append((idx, note.note))
        elif not evidences and block.id in speech_block_ids:
            for note in result.language_notes:
                if note.note:
                    collected.append((idx, note.note))
        if speech_hint_keys:
            for hint in result.glossary_hints:
                if not hint.note:
                    continue
                hint_key = artifact_key(
                    "glossary_hint.note",
                    block.id,
                    {
                        "original": hint.original,
                        "translation": hint.translation,
                        "note": hint.note,
                    },
                )
                if hint_key in speech_hint_keys:
                    collected.append((idx, hint.note))
    return tuple(collected)


def _format_was_entry(observed_pronouns: set[str]) -> tuple[str, str]:
    ordered = [p for p in ("you", "we", "they") if p in observed_pronouns]
    if not ordered:
        return ("you / we was", "you / we were")
    joined = " / ".join(ordered)
    return (f"{joined} was", f"{joined} were")


def build_chapter_speech_guide(
    section: DocumentSection,
    *,
    plan: ContentPlan | None = None,
    results: Mapping[str, BlockProcessingResult] = {},
    previously_shown_markers: frozenset[str] = frozenset(),
    source_language: str = "en",
    resolve_title: Callable[[DocumentSection, ContentPlan | None, tuple[int, int], frozenset[str]], str] | None = None,
) -> SpeechGuide | None:
    """Build one chapter's speech guide when `>= 4` dialect lines and `>= 3` new markers appear."""
    if source_language.strip().lower() != "en":
        return None
    buckets: dict[str, _MarkerBucket] = {}
    in_word_counts: Counter[str] = Counter()
    was_pronouns: set[str] = set()
    dialect_block_ids: set[str] = set()
    first_dialect_pos: tuple[int, int] | None = None

    def _record(
        key: str,
        form: str,
        standard: str,
        pos: tuple[int, int],
        *,
        supplementary: bool = False,
        delta: int = 1,
    ) -> None:
        bucket = buckets.get(key)
        if bucket is None:
            buckets[key] = _MarkerBucket(
                marker_key=key,
                form=form,
                standard=standard,
                count=delta,
                first_pos=pos,
                supplementary=supplementary,
            )
        else:
            bucket.count += delta
            if pos < bucket.first_pos:
                bucket.first_pos = pos
            if not supplementary:
                bucket.supplementary = False

    for block_idx, block in enumerate(section.ordered_blocks):
        if not block.text:
            continue
        inner_spans = _dialogue_inner_spans(block.text)
        if not inner_spans:
            continue
        block_has_unambiguous = False
        for quote_start, inner in inner_spans:
            pos = (block_idx, quote_start)
            span_has_unambiguous = False
            for key, pattern, form, standard in _UNAMBIGUOUS_SPECS:
                matches = pattern.findall(inner)
                if matches:
                    _record(key, form, standard, pos, delta=len(matches))
                    span_has_unambiguous = True
            in_hits = [
                m.group(1).casefold()
                for m in _IN_REDUCTION_RE.finditer(inner)
                if is_valid_in_reduction(m.group(1))
            ]
            if in_hits:
                in_word_counts.update(in_hits)
                _record("-in'", "-in’", "-ing", pos, delta=len(in_hits))
                span_has_unambiguous = True
            was_hits = [m.group(1).casefold() for m in _WE_THEY_WAS_RE.finditer(inner)]
            was_hits.extend(m.group(1).casefold() for m in _YOU_WAS_RE.finditer(inner))
            if was_hits:
                was_pronouns.update(was_hits)
                _record("you/we was", "you / we was", "you / we were", pos, delta=len(was_hits))
                span_has_unambiguous = True
            for key, pattern, form, standard in _SUPPLEMENTARY_SPECS:
                matches = pattern.findall(inner)
                if matches:
                    _record(key, form, standard, pos, supplementary=True, delta=len(matches))
            if span_has_unambiguous:
                block_has_unambiguous = True
                if first_dialect_pos is None:
                    first_dialect_pos = pos
        if block_has_unambiguous:
            dialect_block_ids.add(block.id)

    if len(dialect_block_ids) < SPEECH_GUIDE_MIN_LINES or first_dialect_pos is None:
        return None

    # Merge explicit reduction pairs from LLM `speech_style` difficulties and linked notes
    # (e.g., `me = my`, `us = me`), deduplicated per source entry.
    seen_llm_keys_per_source: set[tuple[int, str]] = set()
    for block_idx, text in _linked_speech_style_texts(section, plan, results):
        for marker_key, form, standard, is_supp in extract_speech_style_pairs(text):
            source_key = (block_idx, marker_key)
            if source_key in seen_llm_keys_per_source:
                continue
            seen_llm_keys_per_source.add(source_key)
            if marker_key in buckets:
                # Deterministic frequency already reflects chapter occurrences; avoid inflating.
                continue
            _record(
                marker_key,
                form,
                standard,
                (block_idx, 0),
                supplementary=is_supp,
                delta=1,
            )

    new_qualifying_keys = {
        key
        for key, bucket in buckets.items()
        if not bucket.supplementary and key not in previously_shown_markers
    }
    if len(new_qualifying_keys) < SPEECH_GUIDE_MIN_NEW_MARKERS:
        return None

    if "-in'" in buckets and in_word_counts:
        top_word = min(in_word_counts.items(), key=lambda item: (-item[1], item[0]))[0]
        buckets["-in'"].example = f"{top_word}’ → {top_word}g"
    if "you/we was" in buckets and was_pronouns:
        form, standard = _format_was_entry(was_pronouns)
        buckets["you/we was"].form = form
        buckets["you/we was"].standard = standard

    # Emit only markers not previously explained in earlier chapter guides.
    candidates = [
        bucket
        for key, bucket in buckets.items()
        if key not in previously_shown_markers
    ]
    candidates.sort(
        key=lambda item: (
            1 if item.supplementary and len(candidates) > SPEECH_GUIDE_MAX_ENTRIES else 0,
            -item.count,
            item.first_pos,
            item.marker_key,
        )
    )
    selected = candidates[:SPEECH_GUIDE_MAX_ENTRIES]
    entries = tuple(
        SpeechGuideEntry(
            form=item.form,
            standard=item.standard,
            example=item.example,
            marker_key=item.marker_key,
            count=item.count,
        )
        for item in selected
    )
    explained = expand_explained_markers({item.marker_key for item in selected})
    title = (
        resolve_title(section, plan, first_dialect_pos, frozenset(dialect_block_ids))
        if resolve_title is not None
        else DEFAULT_SPEECH_GUIDE_TITLE
    )
    return SpeechGuide(
        title=title or DEFAULT_SPEECH_GUIDE_TITLE,
        entries=entries,
        explained_markers=explained,
    )
