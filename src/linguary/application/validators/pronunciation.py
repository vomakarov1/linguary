"""Conservative local selection, independent of translations and model retries."""
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
import re
import unicodedata

from linguary.application.a2_core_vocab import is_core_a2_word, is_trivial_a1_hint
from linguary.application.llm_dto import PronunciationAnchorResponse, PronunciationCandidateResponse
from linguary.application.ports.pronunciation import PronunciationSource, valid_lookup_form
from linguary.domain.content_plan import SourceAnchor, canonical_sha
from linguary.domain.errors import DomainError
from linguary.domain.glossary import ConceptType
from linguary.domain.processing import GlossarySnapshot
from linguary.domain.pronunciation import (
    GLOSSARY_PRONUNCIATION_ATTRIBUTION,
    GLOSSARY_PRONUNCIATION_ENTRY_PREFIX,
    GLOSSARY_PRONUNCIATION_SOURCE_ID,
    GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    PronunciationAssistance,
    PronunciationEvidence,
    canonical_pronunciation_form,
    canonicalize_pronunciation_apostrophes,
)
from linguary.domain.pronunciation_normalize import distinctive_phrase_readings, has_opaque_spelling, validate_learner_ipa


@dataclass(frozen=True, slots=True)
class PronunciationSkip:
    candidate: PronunciationCandidateResponse
    reason: str


@dataclass(frozen=True, slots=True)
class PronunciationSelection:
    accepted: tuple[PronunciationAssistance, ...] = ()
    skipped: tuple[PronunciationSkip, ...] = ()
    unavailable_anchors: tuple[SourceAnchor, ...] = ()
    unavailable: bool = False


_WORD_JOINERS = frozenset("'’‘ʼ-‐‑")
_POSSESSIVE_APOSTROPHES = frozenset("'’‘ʼ")
_VOICELESS_PLURAL_ENDINGS: tuple[str, ...] = ("p", "k", "f", "t", "θ")
_SIBILANT_PLURAL_ENDINGS: tuple[str, ...] = ("s", "z", "ʃ", "ʒ")

_CAPITALIZED_TITLE_WORDS: frozenset[str] = frozenset(
    {
        "colonel",
        "lieutenant",
        "sergeant",
        "professor",
        "captain",
        "general",
        "madam",
    }
)

_NON_PROPER_CAPITALIZED_WORDS: frozenset[str] = (
    frozenset(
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
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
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
    | _CAPITALIZED_TITLE_WORDS
)

_LEXICON_HOMOGRAPH_STOPLIST: frozenset[str] = frozenset(
    {
        "row",
        "rows",
        "rowed",
        "rowing",
        "entrance",
        "entrances",
        "sewer",
        "sewers",
        "house",
        "number",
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
        "bowed",
        "bowing",
        "tear",
        "tears",
        "tearing",
        "wind",
        "winds",
        "winding",
        "live",
        "lives",
        "lived",
        "living",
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
    }
)

_BLOCK_START_RE = re.compile(r'^[\s"\'“‘«(\[—–-]*$')
_SENTENCE_START_RE = re.compile(r'[.!?…:\n][\s"\'”’»)\]]*[\s"\'“‘«(\[—–-]*$')
_DIRECT_SPEECH_COMMA_START_RE = re.compile(
    r'(?:,\s+["\']|,\s*[“‘«])[\s"\'“‘«(\[—–-]*$'
)
_TITLE_ABBREV_BEFORE_DOT_RE = re.compile(
    r"(?<!\w)(?:mr|mrs|ms|dr|st|prof|rev|col|lt|sgt|capt|gen|hon|no)$",
    re.IGNORECASE,
)
_INITIAL_BEFORE_DOT_RE = re.compile(r"(?<!\w)[A-Za-z]$")
_ISOLATED_LINE_STRIP_CHARS = " \t\r.,;:!?\"'‘’“”"
_MAX_PRONUNCIATION_GLOSS_CHARS = 45
_INTENSIFIER_GLOSSES = {
    "очень": (), "весьма": (), "слишком": (), "вообще": (),
    "прямо": ("straight", "direct", "right"),
    "просто": ("just", "simply", "plain", "simple", "mere"),
    "совсем": ("quite", "utter", "sheer", "altogether"),
}
_BASE_ADVERBS = frozenset("very quite rather just enough too so really".split())
_IPA_SLASH_GLOSS_RE = re.compile(r"/[^/]*/")


def sanitize_pronunciation_gloss(
    raw: str | None,
    form: str,
    quote: str | None = None,
) -> str | None:
    """Clean optional brief translation gloss; drop malformed/IPA/echo values to None."""
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.split()).lstrip(" —-«»\"'").rstrip(" .,;:«»\"'")
    word = canonical_pronunciation_form(form)
    allowed = _INTENSIFIER_GLOSSES.get(cleaned.casefold())
    if allowed is not None and word not in allowed and word not in _BASE_ADVERBS and not word.endswith("ly"):
        return None
    if len(cleaned.split()) > 4:
        return None
    if not cleaned or len(cleaned) > _MAX_PRONUNCIATION_GLOSS_CHARS:
        return None
    if _IPA_SLASH_GLOSS_RE.search(cleaned) is not None:
        return None
    folded = canonical_pronunciation_form(cleaned)
    if folded == canonical_pronunciation_form(form):
        return None
    if quote is not None and folded == canonical_pronunciation_form(quote):
        return None
    return cleaned


def _is_isolated_line_non_core_proper_name(
    anchor: SourceAnchor,
    text: str,
    canonical_form: str,
) -> bool:
    """Return True when a capitalized `P_HOMO` token occupies its whole line and is non-A1/A2."""
    if not anchor.quote or not anchor.quote[:1].isupper() or anchor.quote.isupper():
        return False
    line_start = text.rfind("\n", 0, anchor.start) + 1
    line_end = text.find("\n", anchor.end)
    if line_end < 0:
        line_end = len(text)
    if text[line_start:line_end].strip(_ISOLATED_LINE_STRIP_CHARS) != anchor.quote:
        return False
    lower = canonical_form.casefold()
    return not is_trivial_a1_hint(lower) and not is_core_a2_word(lower)


def _is_word_char(char: str) -> bool:
    return char not in _WORD_JOINERS and unicodedata.category(char).startswith(("L", "M", "N"))


def _is_word_boundary(text: str, start: int, end: int) -> bool:
    if start > 0:
        prev = text[start - 1]
        if _is_word_char(prev):
            return False
        if prev in _WORD_JOINERS and start > 1 and _is_word_char(text[start - 2]):
            return False
    if end < len(text):
        nxt = text[end]
        if _is_word_char(nxt):
            return False
        if nxt in _WORD_JOINERS and end + 1 < len(text) and _is_word_char(text[end + 1]):
            return False
    return True


def _compile_phrase_patterns(phrases: Collection[str]) -> tuple[re.Pattern[str], ...]:
    patterns: list[re.Pattern[str]] = []
    seen: set[str] = set()
    for phrase in phrases:
        if not isinstance(phrase, str):
            continue
        norm = _normalized(phrase)
        parts = norm.split()
        if not parts:
            continue
        key = " ".join(parts)
        if key in seen:
            continue
        seen.add(key)
        body = r"\s+".join(re.escape(part) for part in parts)
        patterns.append(re.compile(rf"(?<!\w){body}(?:'s)?(?!\w)", re.IGNORECASE))
    return tuple(patterns)


def _is_sentence_or_block_start(text: str, start: int) -> bool:
    prefix = text[:start]
    if _BLOCK_START_RE.match(prefix) or _DIRECT_SPEECH_COMMA_START_RE.search(prefix):
        return True
    match = _SENTENCE_START_RE.search(prefix)
    if match is None:
        return False
    if prefix[match.start()] == ".":
        before_dot = prefix[: match.start()]
        for abbrev_re in (_TITLE_ABBREV_BEFORE_DOT_RE, _INITIAL_BEFORE_DOT_RE):
            abbrev_match = abbrev_re.search(before_dot)
            if abbrev_match is not None and _is_word_boundary(
                before_dot, abbrev_match.start(), abbrev_match.end()
            ):
                return False
    return True


def _is_inside_proper_name_phrase(
    anchor: SourceAnchor,
    text: str,
    proper_name_patterns: tuple[re.Pattern[str], ...],
) -> bool:
    if not proper_name_patterns:
        return False
    canon_text = canonicalize_pronunciation_apostrophes(text)
    for pattern in proper_name_patterns:
        for match in pattern.finditer(canon_text):
            if (
                match.start() <= anchor.start
                and anchor.end <= match.end()
                and _is_word_boundary(canon_text, match.start(), match.end())
            ):
                return True
    return False


def _matches_allowed_term_key(
    base_word: str,
    allowed_term_keys: frozenset[str],
) -> bool:
    if not allowed_term_keys or not base_word:
        return False
    if base_word in allowed_term_keys:
        return True
    return (
        len(base_word) > 2
        and base_word.endswith("s")
        and not base_word.endswith("ss")
        and base_word[:-1] in allowed_term_keys
    )


def _is_lexicon_proper_name(
    anchor: SourceAnchor,
    text: str,
    *,
    proper_name_keys: frozenset[str],
    proper_name_patterns: tuple[re.Pattern[str], ...],
    allowed_term_keys: frozenset[str] = frozenset(),
) -> bool:
    quote = anchor.quote
    if not quote or not quote[:1].isupper():
        return False
    norm_quote = _normalized(quote)
    base_word = norm_quote[:-2] if norm_quote.endswith("'s") else norm_quote
    if norm_quote in proper_name_keys or base_word in proper_name_keys:
        return True
    if (
        norm_quote not in _CAPITALIZED_TITLE_WORDS
        and base_word not in _CAPITALIZED_TITLE_WORDS
        and _is_inside_proper_name_phrase(anchor, text, proper_name_patterns)
    ):
        return True
    if (
        not quote.isupper()
        and norm_quote not in _NON_PROPER_CAPITALIZED_WORDS
        and base_word not in _NON_PROPER_CAPITALIZED_WORDS
        and not _matches_allowed_term_key(base_word, allowed_term_keys)
        and not _is_sentence_or_block_start(text, anchor.start)
    ):
        return True
    return False


def _iter_pronunciation_word_spans(text: str):
    def is_letter(char):
        return char not in _WORD_JOINERS and unicodedata.category(char).startswith('L')

    index = 0
    length = len(text)
    while index < length:
        if not is_letter(text[index]):
            index += 1
            continue
        word_start = index
        index += 1
        while index < length:
            char = text[index]
            if is_letter(char) or unicodedata.category(char).startswith('M'):
                index += 1
            elif char in _WORD_JOINERS and index + 1 < length and is_letter(text[index + 1]):
                index += 2
            else:
                break
        yield word_start, index


def _is_terminal_possessive_base(
    text: str,
    word_start: int,
    word_end: int,
    start: int,
    end: int,
) -> bool:
    return (
        word_start == start
        and word_end == end + 2
        and text[end] in _POSSESSIVE_APOSTROPHES
        and text[end + 1] in "sS"
    )


def _possessive_base_end(text: str, word_start: int, word_end: int) -> int | None:
    if (
        word_end - word_start >= 3
        and text[word_end - 2] in _POSSESSIVE_APOSTROPHES
        and text[word_end - 1] in "sS"
    ):
        return word_end - 2
    return None


def is_complete_pronunciation_form(text: str, start: int, end: int) -> bool:
    """Match a whole Unicode word or its base immediately before terminal `'s`/`’s`."""
    if not 0 <= start < end <= len(text):
        return False
    for word_start, word_end in _iter_pronunciation_word_spans(text):
        if word_end > start:
            return (
                word_start == start and word_end == end
            ) or _is_terminal_possessive_base(text, word_start, word_end, start, end)
    return False


def _normalized(text):
    return ' '.join(canonicalize_pronunciation_apostrophes(unicodedata.normalize('NFC', text)).split()).casefold()


def pronunciation_identity(item):
    return (_normalized(item.form), unicodedata.normalize('NFC', item.ipa).strip().strip('/'), item.variant)


@dataclass(frozen=True, slots=True)
class PronunciationGroup:
    hint_id: str
    primary: PronunciationAssistance
    occurrences: tuple[PronunciationAssistance, ...]


def group_pronunciations(occurrences, *, block_order):
    groups = {}
    for item in occurrences:
        groups.setdefault(pronunciation_identity(item), []).append(item)
    ordered = []
    for items in groups.values():
        items.sort(key=lambda item: (block_order[item.anchor.block_id], item.anchor.start, item.anchor.end))
        ordered.append(PronunciationGroup(items[0].hint_id, items[0], tuple(items)))
    return tuple(sorted(ordered, key=lambda group: (block_order[group.primary.anchor.block_id], group.primary.anchor.start)))


def _span_overlaps_used(
    block_id: str,
    start: int,
    end: int,
    used_spans: set[tuple[str, int, int]] | None,
) -> bool:
    if not used_spans:
        return False
    return any(
        used_block == block_id and used_start < end and start < used_end
        for used_block, used_start, used_end in used_spans
    )


def resolve_pronunciation_anchor(
    anchor: PronunciationAnchorResponse,
    texts: Mapping[str, str],
    *,
    used_spans: set[tuple[str, int, int]] | None = None,
) -> SourceAnchor:
    if anchor.block_id not in texts:
        raise DomainError(f"неизвестный блок {anchor.block_id}")
    text = texts[anchor.block_id]

    if anchor.start is not None and anchor.end is not None:
        source_anchor = SourceAnchor(anchor.block_id, anchor.start, anchor.end, anchor.quote)
        source_anchor.validate(texts)
        if used_spans is not None:
            used_spans.add((anchor.block_id, anchor.start, anchor.end))
        return source_anchor

    quote = anchor.quote
    if quote:
        raw_word_spans = list(_iter_pronunciation_word_spans(text))
        word_spans = [
            (pos, end_pos)
            for pos, end_pos in raw_word_spans
            if not _span_overlaps_used(anchor.block_id, pos, end_pos, used_spans)
        ]
        possessive_base_spans = [
            (pos, base_end)
            for pos, end_pos in raw_word_spans
            if (base_end := _possessive_base_end(text, pos, end_pos)) is not None
            and not _span_overlaps_used(anchor.block_id, pos, base_end, used_spans)
        ]
        candidate_spans = [*word_spans, *possessive_base_spans]

        for pos, end_pos in candidate_spans:
            if text[pos:end_pos] == quote:
                if used_spans is not None:
                    used_spans.add((anchor.block_id, pos, end_pos))
                return SourceAnchor(anchor.block_id, pos, end_pos, text[pos:end_pos])

        canonical_quote = canonicalize_pronunciation_apostrophes(quote)
        for pos, end_pos in candidate_spans:
            if canonicalize_pronunciation_apostrophes(text[pos:end_pos]) == canonical_quote:
                if used_spans is not None:
                    used_spans.add((anchor.block_id, pos, end_pos))
                return SourceAnchor(anchor.block_id, pos, end_pos, text[pos:end_pos])

        folded_quote = canonical_pronunciation_form(quote)
        for pos, end_pos in candidate_spans:
            if canonical_pronunciation_form(text[pos:end_pos]) == folded_quote:
                if used_spans is not None:
                    used_spans.add((anchor.block_id, pos, end_pos))
                return SourceAnchor(anchor.block_id, pos, end_pos, text[pos:end_pos])

    raise DomainError(f"не удалось найти целое слово {quote!r} в блоке {anchor.block_id}")


def _candidate_dedup_key(candidate: PronunciationCandidateResponse) -> tuple:
    normalize = (
        canonicalize_pronunciation_apostrophes
        if candidate.context.is_proper_name
        else canonical_pronunciation_form
    )
    return (
        candidate.anchor.block_id,
        candidate.anchor.start,
        candidate.anchor.end,
        normalize(candidate.anchor.quote),
        normalize(candidate.form),
        candidate.selection_reason,
        (
            candidate.context.meaning_in_context,
            candidate.context.part_of_speech,
            candidate.context.grammatical_form,
            candidate.context.is_proper_name,
        ),
    )


async def verify_candidates(
    candidates,
    *,
    source: PronunciationSource,
    texts,
    variant,
    scope_id,
    proper_name_keys: Collection[str] = (),
    proper_name_phrases: Collection[str] = (),
    allowed_term_keys: Collection[str] = (),
    allowed_compound_term_keys: Collection[str] = (),
):
    if not source.configured:
        return PronunciationSelection(unavailable=True)
    normalized_proper_keys = frozenset(
        _normalized(key) for key in proper_name_keys if isinstance(key, str) and key.strip()
    )
    proper_name_patterns = _compile_phrase_patterns(proper_name_phrases)
    normalized_allowed_terms = frozenset(
        _normalized(key) for key in allowed_term_keys if isinstance(key, str) and key.strip()
    )
    compound_keys = frozenset(_normalized(key) for key in allowed_compound_term_keys if isinstance(key, str))
    accepted, skipped, unavailable = [], [], []
    used_spans: set[tuple[str, int, int]] = set()
    candidate_cache: dict[tuple, tuple[PronunciationCandidateResponse, SourceAnchor]] = {}
    resolved_candidates: list[tuple[PronunciationCandidateResponse, SourceAnchor]] = []

    for candidate in candidates:
        cache_key = _candidate_dedup_key(candidate)
        if (candidate.anchor.start is not None and candidate.anchor.end is not None
                and cache_key in candidate_cache):
            cached_anchor = candidate_cache[cache_key][1]
            resolved_candidates.append(
                (
                    replace(
                        candidate,
                        anchor=replace(
                            candidate.anchor,
                            start=cached_anchor.start,
                            end=cached_anchor.end,
                        ),
                    ),
                    cached_anchor,
                )
            )
            continue

        try:
            anchor = resolve_pronunciation_anchor(candidate.anchor, texts, used_spans=used_spans)
        except DomainError:
            if cache_key in candidate_cache:
                cached_anchor = candidate_cache[cache_key][1]
                resolved_candidates.append(
                    (
                        replace(
                            candidate,
                            anchor=replace(
                                candidate.anchor,
                                start=cached_anchor.start,
                                end=cached_anchor.end,
                            ),
                        ),
                        cached_anchor,
                    )
                )
            else:
                skipped.append(PronunciationSkip(candidate, 'invalid_anchor'))
            continue

        updated_candidate = replace(
            candidate,
            anchor=replace(candidate.anchor, start=anchor.start, end=anchor.end),
        )
        candidate_cache[cache_key] = (updated_candidate, anchor)
        resolved_candidates.append((updated_candidate, anchor))

    by_anchor = {}
    for cand, anchor in resolved_candidates:
        by_anchor.setdefault((anchor.block_id, anchor.start, anchor.end), []).append((cand, anchor))
    for duplicates in by_anchor.values():
        candidate, anchor = duplicates[0]
        if any(_candidate_dedup_key(other[0]) != _candidate_dedup_key(candidate) for other in duplicates):
            skipped.append(PronunciationSkip(candidate, 'conflicting_candidates'))
            continue
        try:
            anchor.validate(texts)
        except DomainError:
            skipped.append(PronunciationSkip(candidate, 'invalid_anchor'))
            continue
        if canonical_pronunciation_form(candidate.form) != canonical_pronunciation_form(anchor.quote):
            skipped.append(PronunciationSkip(candidate, 'invalid_form'))
            continue
        if not is_complete_pronunciation_form(texts[anchor.block_id], anchor.start, anchor.end):
            skipped.append(PronunciationSkip(candidate, 'partial_word'))
            continue
        if not valid_lookup_form(candidate.form):
            skipped.append(PronunciationSkip(candidate, 'invalid_form'))
            continue
        if candidate.selection_reason not in {'unpredictable_spelling', 'unpredictable_stress', 'context_dependent'}:
            skipped.append(PronunciationSkip(candidate, 'selection_reason'))
            continue
        context = candidate.context
        canonical_form = canonicalize_pronunciation_apostrophes(candidate.form)
        try:
            found = await source.lookup(candidate.form, variant)
            if found.status == 'missing' and not context.is_proper_name:
                fallback_form = canonical_form.casefold()
                if fallback_form != candidate.form and valid_lookup_form(fallback_form):
                    found = await source.lookup(fallback_form, variant)
        except Exception:
            unavailable.append(anchor)
            skipped.append(PronunciationSkip(candidate, 'source_unavailable'))
            continue
        if found.status == 'unavailable':
            unavailable.append(anchor)
            skipped.append(PronunciationSkip(candidate, 'source_unavailable'))
            continue
        if any(item.evidence.kind == 'lexicon_form' for item in found.entries):
            confirmed_proper = bool(found.entries) and all(
                item.evidence.kind == 'lexicon_form' and item.proper_name_confirmed
                for item in found.entries
            )
            if confirmed_proper:
                exact_quote = canonicalize_pronunciation_apostrophes(anchor.quote)
                if exact_quote != canonical_form:
                    skipped.append(PronunciationSkip(candidate, 'proper_name'))
                    continue
                if any(item.proper_name_requires_mid_sentence for item in found.entries):
                    in_phrase = _is_inside_proper_name_phrase(
                        anchor, texts[anchor.block_id], proper_name_patterns
                    )
                    at_start = _is_sentence_or_block_start(texts[anchor.block_id], anchor.start)
                    if in_phrase:
                        skipped.append(PronunciationSkip(candidate, 'proper_name'))
                        continue
                    if at_start and not _is_isolated_line_non_core_proper_name(
                        anchor, texts[anchor.block_id], canonical_form
                    ):
                        # If sentence-initial P_HOMO shares an identical single IPA with its
                        # lowercase common word (e.g. Chaos, Knight, May), verify it through
                        # the standard common-word path instead of rejecting it as a proper name.
                        lower_fallback = None
                        if not context.is_proper_name:
                            lower_form = canonical_form.casefold()
                            if lower_form != candidate.form and valid_lookup_form(lower_form):
                                try:
                                    lower_found = await source.lookup(lower_form, variant)
                                except Exception:
                                    unavailable.append(anchor)
                                    skipped.append(PronunciationSkip(candidate, 'source_unavailable'))
                                    continue
                                if lower_found.status == 'unavailable':
                                    unavailable.append(anchor)
                                    skipped.append(PronunciationSkip(candidate, 'source_unavailable'))
                                    continue
                                if (
                                    lower_found.status == 'found'
                                    and all(
                                        item.evidence.kind == 'lexicon_form'
                                        and not item.proper_name_confirmed
                                        for item in lower_found.entries
                                    )
                                    and len({item.ipa for item in lower_found.entries}) == 1
                                    and {item.ipa for item in lower_found.entries}
                                    == {item.ipa for item in found.entries}
                                ):
                                    lower_fallback = lower_found
                        if lower_fallback is None:
                            skipped.append(PronunciationSkip(candidate, 'proper_name'))
                            continue
                        found = lower_fallback
                        confirmed_proper = False
            allowed_keys = normalized_allowed_terms
            folded = canonical_form.casefold()
            if folded in compound_keys and all(
                item.evidence.kind == "lexicon_form" and not item.proper_name_confirmed
                and has_opaque_spelling(item.form, item.ipa) for item in found.entries
            ):
                allowed_keys = allowed_keys | {folded}
            if not confirmed_proper and _is_lexicon_proper_name(
                anchor,
                texts[anchor.block_id],
                proper_name_keys=normalized_proper_keys,
                proper_name_patterns=proper_name_patterns,
                allowed_term_keys=allowed_keys,
            ):
                skipped.append(PronunciationSkip(candidate, 'proper_name'))
                continue
            matches = _lexicon_matches(
                found.entries, candidate, variant, confirmed_proper=confirmed_proper
            )
        else:
            if any(not isinstance(value, str) or not value.strip() for value in
                   (context.meaning_in_context, context.part_of_speech, context.grammatical_form)):
                skipped.append(PronunciationSkip(candidate, 'unknown_context'))
                continue
            matches = [item for item in found.entries if (
                    canonicalize_pronunciation_apostrophes(item.form) == canonical_form
                    if context.is_proper_name
                    else canonical_pronunciation_form(item.form) == canonical_pronunciation_form(candidate.form)
                ) and item.variant == variant
                and _normalized(item.sense) == _normalized(context.meaning_in_context)
                and _normalized(item.evidence.part_of_speech) == _normalized(context.part_of_speech)
                and _normalized(item.grammatical_form) == _normalized(context.grammatical_form)
                and (not context.is_proper_name or item.proper_name_confirmed)]
        if len(matches) != 1:
            skipped.append(PronunciationSkip(candidate, 'missing_or_ambiguous'))
            continue
        item, = matches
        if item.evidence.rule_id is not None and (item.inflection_rule is None or not item.inflection_rule.confirms(item)):
            skipped.append(PronunciationSkip(candidate, 'unproven_inflection'))
            continue
        resolved_gloss = next(
            (
                cleaned
                for dup_cand, _ in duplicates
                if (cleaned := sanitize_pronunciation_gloss(dup_cand.gloss, item.form, anchor.quote))
                is not None
            ),
            None,
        )
        try:
            assistance = PronunciationAssistance(
                anchor,
                item.form,
                item.ipa,
                item.variant,
                'ph-' + canonical_sha((scope_id, pronunciation_identity(item))),
                item.evidence,
                gloss=resolved_gloss,
            )
        except DomainError:
            skipped.append(PronunciationSkip(candidate, 'invalid_evidence'))
            continue
        accepted.append(assistance)
    return PronunciationSelection(tuple(accepted), tuple(skipped), tuple(unavailable))


def _lexicon_matches(entries, candidate, variant, *, confirmed_proper: bool = False):
    expected_form = canonical_pronunciation_form(candidate.form)
    if not confirmed_proper and expected_form in _LEXICON_HOMOGRAPH_STOPLIST:
        return []
    expected_exact = canonicalize_pronunciation_apostrophes(candidate.form)
    if (not confirmed_proper and candidate.context.is_proper_name) or any(
            item.evidence.kind != 'lexicon_form'
            or (
                canonicalize_pronunciation_apostrophes(item.form) != expected_exact
                if confirmed_proper
                else canonical_pronunciation_form(item.form) != expected_form
            )
            or item.variant != variant
            or item.sense is not None or item.grammatical_form is not None
            or item.evidence.sense_id is not None
            or (
                item.evidence.part_of_speech != 'proper_noun'
                if confirmed_proper
                else item.evidence.part_of_speech is not None
            )
            or item.evidence.rule_id is not None or item.evidence.rule_version is not None
            or item.inflection_rule is not None
            or item.proper_name_confirmed != confirmed_proper
            or item.evidence.dictionary_form != item.form or item.evidence.dictionary_ipa != item.ipa
            for item in entries):
        return []
    if len({item.ipa for item in entries}) != 1:
        return []
    return [min(entries, key=lambda item: item.evidence.entry_id)]


def preserve_unavailable(selection, previous, *, texts, variant):
    """Keep failed occurrences of the same run; checked misses deliberately disappear."""
    merged = {item.anchor: item for item in selection.accepted}
    failed = set(selection.unavailable_anchors)
    for item in previous:
        if item.variant != variant or not (selection.unavailable or item.anchor in failed):
            continue
        try:
            item.anchor.validate(texts)
        except DomainError:
            continue
        if not is_complete_pronunciation_form(texts[item.anchor.block_id], item.anchor.start, item.anchor.end):
            continue
        merged.setdefault(item.anchor, item)
    return tuple(sorted(merged.values(), key=lambda item: (item.anchor.block_id, item.anchor.start, item.anchor.end)))


_CAPITAL_SENSITIVE_GLOSSARY_TYPES: frozenset[ConceptType] = frozenset(
    {ConceptType.PERSON, ConceptType.PLACE, ConceptType.ORGANIZATION}
)
_PLURAL_GLOSSARY_TYPES: frozenset[ConceptType] = frozenset(
    {ConceptType.TERM, ConceptType.FICTIONAL_CONCEPT}
)


def _plural_s_ipa(bare_ipa: str) -> str:
    if bare_ipa.endswith(_SIBILANT_PLURAL_ENDINGS):
        return f"{bare_ipa}ɪz"
    if bare_ipa.endswith(_VOICELESS_PLURAL_ENDINGS):
        return f"{bare_ipa}s"
    return f"{bare_ipa}z"


type _GlossaryReading = tuple[str, str, bool, str | None]


def match_glossary_pronunciations(
    glossary: GlossarySnapshot | None,
    *,
    texts: Mapping[str, str],
    variant: str,
    scope_id: str | None,
) -> tuple[PronunciationAssistance, ...]:
    """Deterministically match user-approved glossary IPA entries on whole-word spans."""
    if glossary is None or not glossary.entries or variant not in {'uk', 'us'}:
        return ()
    by_folded: dict[str, list[_GlossaryReading]] = {}
    phrase_by_folded: dict[str, list[_GlossaryReading]] = {}
    plural_by_folded: dict[str, list[_GlossaryReading]] = {}
    phrases: list[tuple[re.Pattern[str], list[tuple[int, _GlossaryReading]]]] = []
    for entry in glossary.entries:
        if not entry.status.is_user_decision or entry.pronunciation_ipa is None:
            continue
        canonical_form = canonicalize_pronunciation_apostrophes(entry.source_text.strip())
        if len(canonical_form.split()) > 1:
            try:
                readings = distinctive_phrase_readings(canonical_form, entry.pronunciation_ipa, variant=variant)
            except DomainError:
                continue
            has_nontrivial = any(not is_trivial_a1_hint(word.casefold()) for _, word, _ in readings)
            gloss = sanitize_pronunciation_gloss(entry.translation, canonical_form)
            positioned = []
            for index, word, reading in readings:
                if has_nontrivial and is_trivial_a1_hint(word.casefold()):
                    continue
                require_capital = entry.type in _CAPITAL_SENSITIVE_GLOSSARY_TYPES and word[:1].isupper()
                spec = (word, reading, require_capital, gloss)
                positioned.append((index, spec))
                if has_nontrivial:
                    phrase_by_folded.setdefault(canonical_pronunciation_form(word), []).append(spec)
            pattern = r"\s+".join(f"({re.escape(part)})" for part in canonical_form.split())
            phrases.append((re.compile(rf"(?<!\w){pattern}(?!\w)", re.IGNORECASE), positioned))
            continue
        if not valid_lookup_form(canonical_form):
            continue
        try:
            bare_ipa = validate_learner_ipa(entry.pronunciation_ipa, variant=variant).strip('/')
        except DomainError:
            continue
        require_capital = (
            entry.type in _CAPITAL_SENSITIVE_GLOSSARY_TYPES and canonical_form[:1].isupper()
        )
        entry_gloss = sanitize_pronunciation_gloss(entry.translation, canonical_form)
        folded_form = canonical_pronunciation_form(canonical_form)
        by_folded.setdefault(folded_form, []).append(
            (canonical_form, bare_ipa, require_capital, entry_gloss)
        )
        if (
            entry.type in _PLURAL_GLOSSARY_TYPES
            and not folded_form.endswith(("s", "x", "z", "sh", "ch", "'s"))
        ):
            plural_form = f"{canonical_form}s"
            try:
                plural_ipa = validate_learner_ipa(_plural_s_ipa(bare_ipa), variant=variant).strip('/')
            except DomainError:
                continue
            plural_gloss = sanitize_pronunciation_gloss(entry.translation, plural_form)
            plural_by_folded.setdefault(f"{folded_form}s", []).append(
                (plural_form, plural_ipa, require_capital, plural_gloss)
            )
    if not by_folded and not phrases:
        return ()

    unambiguous = {key: specs for key, specs in phrase_by_folded.items() if len(set(specs)) == 1}
    matched: list[PronunciationAssistance] = []
    for block_id, text in texts.items():
        contextual: dict[tuple[int, int], list[_GlossaryReading]] = {}
        canonical_text = canonicalize_pronunciation_apostrophes(text)
        for pattern, positioned in phrases:
            for match in pattern.finditer(canonical_text):
                if _is_word_boundary(canonical_text, *match.span()):
                    for index, spec in positioned:
                        contextual.setdefault(match.span(index + 1), []).append(spec)

        for start, end in _iter_pronunciation_word_spans(text):
            quote = text[start:end]
            folded_quote = canonical_pronunciation_form(quote)
            canonical_quote = canonicalize_pronunciation_apostrophes(quote)
            chosen: tuple[str, str, bool, str | None] | None = None
            for specs in (
                by_folded.get(folded_quote), plural_by_folded.get(folded_quote),
                contextual.get((start, end)), unambiguous.get(folded_quote),
            ):
                if not specs:
                    continue
                eligible = [
                    spec for spec in specs if not spec[2] or quote[:1].isupper()
                ]
                if not eligible:
                    continue
                chosen = next(
                    (spec for spec in eligible if spec[0] == canonical_quote),
                    eligible[0],
                )
                break
            if chosen is None:
                continue
            canonical_form, bare_ipa, _, entry_gloss = chosen
            evidence = PronunciationEvidence(
                source_id=GLOSSARY_PRONUNCIATION_SOURCE_ID,
                source_version=GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
                entry_id=f'{GLOSSARY_PRONUNCIATION_ENTRY_PREFIX}{canonical_form}:{variant}',
                sense_id=None,
                part_of_speech=None,
                dictionary_form=canonical_form,
                dictionary_ipa=bare_ipa,
                attribution=GLOSSARY_PRONUNCIATION_ATTRIBUTION,
                kind='glossary_approved',
            )
            identity = (_normalized(canonical_form), unicodedata.normalize('NFC', bare_ipa), variant)
            matched.append(
                PronunciationAssistance(
                    anchor=SourceAnchor(block_id, start, end, quote),
                    form=canonical_form,
                    ipa=bare_ipa,
                    variant=variant,  # type: ignore[arg-type]
                    hint_id='ph-' + canonical_sha((scope_id, identity)),
                    evidence=evidence,
                    gloss=entry_gloss,
                )
            )
    return tuple(matched)


def merge_glossary_pronunciations(
    selection: PronunciationSelection,
    glossary_accepted: Sequence[PronunciationAssistance],
) -> PronunciationSelection:
    """Merge deterministic glossary IPAs into `selection`, preferring user-approved entries."""
    if not glossary_accepted:
        return selection
    by_span = {
        (item.anchor.block_id, item.anchor.start, item.anchor.end): item
        for item in selection.accepted
    }
    for item in glossary_accepted:
        for key in list(by_span):
            block_id, start, end = key
            if (
                block_id == item.anchor.block_id
                and start < item.anchor.end
                and item.anchor.start < end
            ):
                del by_span[key]
        by_span[(item.anchor.block_id, item.anchor.start, item.anchor.end)] = item
    merged = tuple(
        sorted(
            by_span.values(),
            key=lambda item: (item.anchor.block_id, item.anchor.start, item.anchor.end),
        )
    )
    return replace(selection, accepted=merged)
