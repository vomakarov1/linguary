"""Processing result language validation (PRD § 15, ALG-04).

Language compliance is determined by the share of target alphabet letters among all letters
in the text. The check applies only to full translations longer than a configurable minimum:
a short string may legitimately consist of a proper name, and a glossary hint consists of
the source language word it was written for. A segmented block is checked once, on the
same join the stored result keeps.

The alphabet is defined only for the MVP target language — Russian (PRD § 1). For other
target languages, the share of "target alphabet characters" is undefined and validation
is skipped: this is safer than counting a foreign alphabet's share and rejecting a valid translation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from linguary.application.llm_dto import BlockResultResponse, TranslationResultResponse
from linguary.application.validators.mixed_script import note_language_leak_violation
from linguary.application.validators.treatment import (
    joined_segment_translation,
    planned_segment_modes,
)
from linguary.application.verse import (
    detect_verse_stanza_runs,
    is_multiline_verse_block,
)
from linguary.domain import (
    BlockTreatment,
    BlockType,
    ConceptType,
    GlossarySnapshotEntry,
    TranslationUnit,
    TranslationUnitItem,
)
from linguary.domain.inline_markup import strip_inline_italics

#: Target languages whose alphabet is known to the application. Key is the book language code without region.
_TARGET_ALPHABETS: dict[str, tuple[str, str]] = {"ru": ("Ѐ", "ӿ")}

#: Source `dozen` (12) erroneously rendered as Russian `десяток` (10).
_DOZEN_SOURCE = re.compile(r"\bdozen\b", re.IGNORECASE)
_DESYATOK_TRANSLATION = re.compile(
    r"(?<![А-ЯЁа-яё])(?:пол)?десят(?:ок|ка|ку|ком|ке|ки|ков|кам|ками|ках)(?![А-ЯЁа-яё])",
    re.IGNORECASE,
)

#: Hyphenated spelling error `что-бы`.
_CHTO_BY = re.compile(r"(?<![А-ЯЁа-яё-])что-бы(?![А-ЯЁа-яё-])", re.IGNORECASE)

#: Invalid Russian preposition `со` before sibilant + vowel (does not match consonant clusters like `со зла`, `со знанием`).
_SO_SIBILANT_VOWEL = re.compile(
    r"(?<![А-ЯЁа-яё-])(со\s+[зсжш][аеёиоуыэюя][а-яё]*)",
    re.IGNORECASE,
)

#: Compound Russian epithet ending in `-Кто` kept in nominative after a Russian preposition.
_INDECLINABLE_COMPOUND_KTO_EPITHET = re.compile(
    r"(?<![А-ЯЁа-яё-])"
    r"(?i:о|об|обо|от|ото|к|ко|с|со|у|про|для|без|безо|из-за|из|против|"
    r"перед|передо|над|надо|под|подо|после|вместо|кроме|ради|вокруг|"
    r"возле|около|на|за|до|при|по|в|во|между|рядом\s+с)"
    r"\s+([А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)*-Кто)(?![А-ЯЁа-яё-])"
)
_INDECLINABLE_NOTE_RE = re.compile(
    r"не\s+склоня\w*|несклоняем\w*|неизменяем\w*",
    re.IGNORECASE,
)

#: Glued sentence punctuation without space in Russian prose (avoids initials like `А.Б.`, `Дж.К.`).
_GLUED_SENTENCE_PUNCT = re.compile(
    r"[!?…][А-ЯЁ]|(?<![А-ЯЁ])\.[А-ЯЁ][а-яё]|[.!?…]—"
)

#: Word tokens used for Russian inflection-aware mandatory glossary matching.
_TERM_WORD = re.compile(r"[А-ЯЁа-яёA-Za-z0-9]+")
_TERM_TOKEN_WITH_HYPHEN = re.compile(
    r"[А-ЯЁа-яёA-Za-z0-9]+(?:['’-][А-ЯЁа-яёA-Za-z0-9]+)*"
)
_PARENS = re.compile(r"\([^)]*\)")
_CASE_SENSITIVE_CONCEPT_TYPES = frozenset(
    {ConceptType.PERSON, ConceptType.PLACE, ConceptType.ORGANIZATION}
)
_LEADING_ARTICLE = re.compile(r"^(the|an?)\s+(.+)$", re.IGNORECASE)
_ADJ_ENDINGS = (
    "ая", "яя", "ое", "ее", "ые", "ие", "ый", "ий", "ой",
    "ую", "юю", "ым", "им", "ом", "ем",
)
_IRREGULAR_RUSSIAN_FORMS: dict[str, str] = {
    "кто": "(?:кто|кого|кому|кем|ком)",
    "что": "(?:что|чего|чему|чем|ч[её]м)",
    "тот": "(?:тот|того|тому|тем|том|та|ту|той|то|те|тех|теми)",
}
_RUSSIAN_CONSONANTS = frozenset("бвгджзйклмнпрстфхцчшщ")
_CONTEXT_DEPENDENT_NOTE_RE = re.compile(
    r"(?:\bв\s+значении\b|\bв\s+контексте\b|\bперевод\w*\s+как\b[^.\n]{0,80}\bа\s+не\b"
    r"|\bтолько\s+(?:когда|если|при\s+упоминании)\b|\bв\s+(?:обычном|буквальном)\s+значении\b)",
    re.IGNORECASE,
)
_POLYSEMOUS_LOWERCASE_GLOSSARY_TERMS: frozenset[str] = frozenset({
    "house", "point", "order", "head", "case", "line", "part", "place",
    "right", "side", "turn", "set", "play", "pass", "charge", "post",
    "board", "match", "state", "ground", "fair", "fine", "mean", "kind",
})
_POLYSEMOUS_ELIGIBLE_TYPES: frozenset[ConceptType] = frozenset(
    {ConceptType.TERM, ConceptType.FICTIONAL_CONCEPT}
)


def _is_polysemous_glossary_term(
    entry: GlossarySnapshotEntry, source_term: str
) -> bool:
    """Return True when a lowercase single-word term is too polysemous for blind drift warnings."""
    if entry.type not in _POLYSEMOUS_ELIGIBLE_TYPES:
        return False
    term = source_term.strip()
    if not term or not term.islower() or not term.isalpha():
        return False
    if entry.note and _CONTEXT_DEPENDENT_NOTE_RE.search(entry.note) is not None:
        return True
    return term.casefold() in _POLYSEMOUS_LOWERCASE_GLOSSARY_TERMS


def language_violation(
    payload: TranslationResultResponse,
    *,
    target_language: str,
    min_share: float,
    min_length: int,
) -> str | None:
    """Violation description of translation language mismatch with target language, or `None`."""
    alphabet = _TARGET_ALPHABETS.get(_language_key(target_language))
    if alphabet is None:
        return None
    for block in payload.blocks:
        # One check on the join a segmented result stores, not on each slice.
        text = joined_segment_translation(block)
        if text is None:
            continue
        text = strip_inline_italics(text)
        if len(text) <= min_length:
            continue
        share = _alphabet_share(text, alphabet=alphabet)
        if share is not None and share < min_share:
            return (
                f"перевод блока {block.source_block_id} не на языке {target_language}: "
                f"доля целевого алфавита {share:.2f} ниже порога {min_share:.2f}"
            )
    return None


def translation_quality_warnings(
    payload: TranslationResultResponse,
    *,
    unit: TranslationUnit,
    target_language: str,
    mandatory_glossary: Sequence[GlossarySnapshotEntry] = (),
    covering_glossary: Sequence[GlossarySnapshotEntry] = (),
) -> tuple[str, ...]:
    """Non-blocking Russian translation quality warnings (P2.T1).

    Flags:
    - `dozen` rendered as `десяток`;
    - hyphenated typo `что-бы`;
    - `со` before `[зсжш][аеёиоуыэюя]` (preserving consonant clusters like `со зла`, `со знанием`);
    - calque initial `Х. <Surname>` when canonical glossary entry maps `H*` to `Г*`;
    - compound Russian `-Кто` epithets left undeclined after Russian prepositions;
    - drift from `mandatory_glossary` when `source_text` appears in the block's original text.
    """
    if _language_key(target_language) != "ru":
        return ()
    items = {item.block.id: item for item in unit.items}
    verse_block_ids = _verse_block_ids(unit) if mandatory_glossary else frozenset()
    warnings: list[str] = []

    def add(message: str) -> None:
        if message not in warnings:
            warnings.append(message)

    for block in payload.blocks:
        block_id = block.source_block_id
        item = items.get(block_id)
        block_type = item.block.type if item is not None else None
        source_text = _translated_source_text(block, item)
        raw_translated = joined_segment_translation(block)
        translated_text = (
            strip_inline_italics(raw_translated) if raw_translated is not None else None
        )
        prose_texts = _russian_prose_texts(payload, block=block, translated_text=translated_text)

        if (
            translated_text is not None
            and source_text
            and _DOZEN_SOURCE.search(source_text)
            and _DESYATOK_TRANSLATION.search(translated_text)
        ):
            add(
                f"блок {block_id}: слово 'dozen' (дюжина = 12) переведено как «десяток» (10)"
            )

        for text in prose_texts:
            if _CHTO_BY.search(text):
                add(
                    f"блок {block_id}: орфографическая ошибка «что-бы» (нужно «чтобы» или «что бы»)"
                )
            so_match = _SO_SIBILANT_VOWEL.search(text)
            if so_match is not None:
                add(
                    f"блок {block_id}: предлог «со » перед шипящей/свистящей с гласной ({so_match.group(1)!r})"
                )
            for indec_match in _INDECLINABLE_COMPOUND_KTO_EPITHET.finditer(text):
                if not _is_explicitly_indeclinable_in_glossary(
                    indec_match.group(1),
                    mandatory_glossary,
                ):
                    add(
                        f"блок {block_id}: несклоняемое составное прозвище «{indec_match.group(1)}» "
                        f"после предлога ({indec_match.group(0)!r})"
                    )
            glued_match = _GLUED_SENTENCE_PUNCT.search(text)
            if glued_match is not None:
                add(
                    f"блок {block_id}: склейка пунктуации без пробела ({glued_match.group(0)!r})"
                )

        if translated_text is not None and mandatory_glossary:
            for initial_warning in _calque_initial_warnings(
                block_id=block_id,
                translated_text=translated_text,
                mandatory_glossary=mandatory_glossary,
            ):
                add(initial_warning)
            if source_text:
                for glossary_warning in _glossary_mismatch_warnings(
                    block_id=block_id,
                    source_text=source_text,
                    translated_text=translated_text,
                    mandatory_glossary=mandatory_glossary,
                    covering_glossary=covering_glossary,
                    block_type=block_type,
                    is_verse=block_id in verse_block_ids,
                ):
                    add(glossary_warning)

    return tuple(warnings)


def _verse_block_ids(unit: TranslationUnit) -> frozenset[str]:
    """IDs of blocks recognized as verse (explicit POEM, multiline verse, or stanza runs)."""
    blocks = [item.block for item in unit.items]
    verse_ids = {
        block.id
        for block in blocks
        if block.type is BlockType.POEM or is_multiline_verse_block(block)
    }
    for run in detect_verse_stanza_runs(blocks):
        for block in run:
            verse_ids.add(block.id)
    return frozenset(verse_ids)


def _is_explicitly_indeclinable_in_glossary(
    epithet: str,
    mandatory_glossary: Sequence[GlossarySnapshotEntry],
) -> bool:
    """Whether `mandatory_glossary` explicitly marks `epithet` as indeclinable."""
    target = epithet.casefold()
    for entry in mandatory_glossary:
        if not entry.note or not _INDECLINABLE_NOTE_RE.search(entry.note):
            continue
        cleaned = _PARENS.sub(" ", entry.translation)
        alternatives = (
            part.strip().casefold() for part in cleaned.split("/") if part.strip()
        )
        if target in alternatives:
            return True
    return False


def _translated_source_text(
    block: BlockResultResponse, item: TranslationUnitItem | None
) -> str:
    """Source text corresponding to translated content of `block`."""
    if item is None:
        return ""
    modes = planned_segment_modes(item)
    if not modes or not block.segments:
        return item.block.text
    parts = [
        item.block.text[span.start : span.end]
        for span, mode in zip(item.block.segment_spans, modes, strict=True)
        if mode is BlockTreatment.TRANSLATE
    ]
    return " ".join(parts)


def _russian_prose_texts(
    payload: TranslationResultResponse,
    *,
    block: BlockResultResponse,
    translated_text: str | None,
) -> list[str]:
    """Russian prose texts of a block inspected for spelling and grammar warnings."""
    texts: list[str] = []
    if translated_text is not None:
        texts.append(strip_inline_italics(translated_text))
    for hint in block.glossary_hints:
        if hint.note is not None:
            texts.append(strip_inline_italics(hint.note))
    for note in payload.notes_for(block.source_block_id):
        texts.append(strip_inline_italics(note.note))
    return texts


def _calque_initial_warnings(
    *,
    block_id: str,
    translated_text: str,
    mandatory_glossary: Sequence[GlossarySnapshotEntry],
) -> list[str]:
    """Detects calque initial `Х. <Surname>` when canonical Russian name begins with `Г*`."""
    warnings: list[str] = []
    h_to_g_surnames: list[tuple[str, str]] = []
    has_h_to_g_first = False
    single_surnames: list[str] = []

    for entry in mandatory_glossary:
        src_words = _TERM_WORD.findall(entry.source_text)
        tr_words = _TERM_WORD.findall(_PARENS.sub(" ", entry.translation))
        if not src_words or not tr_words:
            continue
        if len(src_words) >= 2 and len(tr_words) >= 2:
            if src_words[0][0].casefold() == "h" and tr_words[0][0].casefold() == "г":
                h_to_g_surnames.append((tr_words[-1], entry.translation))
        elif len(src_words) == 1 and len(tr_words) == 1:
            if src_words[0][0].casefold() == "h" and tr_words[0][0].casefold() == "г":
                has_h_to_g_first = True
            elif (
                entry.type is ConceptType.PERSON
                and src_words[0][0].isupper()
                and tr_words[0][0].isupper()
            ):
                single_surnames.append(tr_words[0])

    if has_h_to_g_first:
        for surname in single_surnames:
            h_to_g_surnames.append((surname, f"Г. {surname}"))

    for surname, canonical in h_to_g_surnames:
        surname_pattern = _word_stem_pattern(surname)
        match = re.search(
            rf"(?<![А-ЯЁа-яё])Х\.\s*(?i:{surname_pattern})(?![А-ЯЁа-яё])",
            translated_text,
        )
        if match is not None:
            warnings.append(
                f"блок {block_id}: калька инициала «{match.group(0)}» при каноническом «{canonical}» (нужен инициал «Г.»)"
            )
    return warnings


_SOURCE_PERSON_TITLES: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "miss",
        "dr",
        "prof",
        "professor",
        "sir",
        "lady",
        "lord",
        "madam",
        "madame",
        "uncle",
        "aunt",
        "master",
        "captain",
        "king",
        "queen",
        "prince",
        "princess",
    }
)
_RUSSIAN_PERSON_TITLES: frozenset[str] = frozenset(
    {
        "мистер",
        "миссис",
        "мисс",
        "профессор",
        "доктор",
        "сэр",
        "леди",
        "лорд",
        "дядя",
        "тётя",
        "тетя",
        "мадам",
        "мастер",
        "капитан",
        "король",
        "королева",
        "принц",
        "принцесса",
    }
)


def _is_first_name_person_alias(canonical_source: str, matched_alias: str) -> bool:
    canonical_words = [w.casefold() for w in _TERM_WORD.findall(canonical_source)]
    alias_words = [w.casefold() for w in _TERM_WORD.findall(matched_alias)]
    if not canonical_words or not alias_words:
        return False
    canonical_name_words = [w for w in canonical_words if w not in _SOURCE_PERSON_TITLES]
    if len(canonical_name_words) < 2:
        return False
    canonical_first = canonical_name_words[0]
    canonical_last = canonical_name_words[-1]
    alias_last = alias_words[-1]
    return alias_last == canonical_first and alias_last != canonical_last


def _person_alias_expected_translation(
    expected_translation: str,
    *,
    canonical_source: str = "",
    matched_alias: str = "",
) -> str:
    """First-name or surname expectation when a PERSON entry is matched via a shorter/titled alias."""
    use_first_name = bool(
        canonical_source
        and matched_alias
        and _is_first_name_person_alias(canonical_source, matched_alias)
    )
    cleaned = _PARENS.sub(" ", expected_translation)
    alternatives = [part.strip() for part in cleaned.split("/") if part.strip()]
    parts: list[str] = []
    for alternative in alternatives:
        words = _TERM_WORD.findall(alternative)
        if not words:
            continue
        if use_first_name:
            name_words = [w for w in words if w.casefold() not in _RUSSIAN_PERSON_TITLES]
            parts.append(name_words[0] if name_words else words[0])
        else:
            parts.append(words[-1])
    return " / ".join(dict.fromkeys(parts)) if parts else expected_translation


_NON_COMPOUND_TITLE_PREFIXES: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "of",
        "to",
        "for",
        "with",
        "from",
        "by",
        "into",
        "over",
        "under",
        "through",
        "and",
        "but",
        "or",
        "nor",
        "not",
        "no",
        "yes",
        "well",
        "oh",
        "ah",
        "he",
        "she",
        "they",
        "we",
        "it",
        "this",
        "that",
        "these",
        "those",
        "my",
        "your",
        "his",
        "her",
        "our",
        "their",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
        "who",
        "what",
        "where",
        "when",
        "why",
        "how",
        "which",
        "if",
        "as",
        "so",
        "then",
        "now",
        "soon",
        "here",
        "there",
        "while",
        "once",
        "still",
        "even",
        "only",
        "just",
        "never",
        "always",
        "every",
        "each",
        "some",
        "any",
        "all",
        "both",
        "such",
    }
)
_COMPOUND_LEFT_CAP_RE = re.compile(r"(?<![A-Za-z'-])([A-Z][A-Za-z'-]+)\s+$")
_COMPOUND_RIGHT_OF_RE = re.compile(
    r"[^\S\r\n]+(?i:of)[^\S\r\n]+(?:(?i:the|an?)[^\S\r\n]+)?([A-Z][A-Za-z'’-]+)"
)
_COMPOUND_RIGHT_TITLE_CONT_RE = re.compile(r"(?:['’]s)?\s+([A-Z][A-Za-z'-]+)")
_SENTENCE_START_PUNCT = frozenset(".!?…\n\"'“‘«—–(")


def _is_multiword_term(source_term: str, expected_translation: str) -> bool:
    """Whether a glossary term or every translation alternative has at least two content words."""
    term = source_term.strip()
    article_match = _LEADING_ARTICLE.match(term)
    if article_match is not None:
        term = article_match.group(2).strip()
    if len(_TERM_TOKEN_WITH_HYPHEN.findall(term)) >= 2:
        return True
    cleaned = _PARENS.sub(" ", expected_translation)
    alternatives = [part.strip() for part in cleaned.split("/") if part.strip()]
    return bool(alternatives) and all(
        len(_TERM_TOKEN_WITH_HYPHEN.findall(alt)) >= 2 for alt in alternatives
    )


def _is_compound_homonym_occurrence(
    source_text: str,
    span: tuple[int, int],
    entry: GlossarySnapshotEntry,
    *,
    source_term: str | None = None,
) -> bool:
    r"""Whether a single-word non-PERSON span is embedded in a distinct compound proper name/title.

    Heuristically filters false positives like `in the Black Forest`, `Keeper of Keys`,
    `Keeper of the Keys`, and `A Dragon Keeper's Guide` while keeping true standalone
    occurrences and sentence-start capitalized words (e.g. `Then Forest grew dark`,
    `Was Keeper ready?`, `the Gryffindor Keeper`). Note: same-line
    `[^\S\r\n]+of[^\S\r\n]+(?:(?:the|an?)[^\S\r\n]+)?[A-Z]` is an intentional heuristic
    trade-off restricted to single-word non-PERSON entries whose expanded phrase is not
    already listed in `entry.source_text` or `entry.aliases`.
    """
    if entry.type is ConceptType.PERSON:
        return False
    start, end = span
    matched = source_text[start:end]
    term = (source_term if source_term is not None else matched).strip()
    if not term or len(_TERM_WORD.findall(term)) != 1 or not matched[:1].isupper():
        return False

    known_terms: set[str] = set()
    for raw in (entry.source_text, *(getattr(entry, "aliases", ()) or ())):
        if not raw or not raw.strip():
            continue
        norm = " ".join(raw.split()).casefold()
        known_terms.add(norm)
        article_match = _LEADING_ARTICLE.match(norm)
        if article_match is not None:
            known_terms.add(article_match.group(2))

    after = source_text[end:]
    right_of = _COMPOUND_RIGHT_OF_RE.match(after)
    if right_of is not None:
        expanded_cf = " ".join(f"{matched}{right_of.group(0)}".split()).casefold()
        if not any(
            kt == expanded_cf or kt.startswith(f"{expanded_cf} ")
            for kt in known_terms
        ):
            return True

    before = source_text[:start]
    left_match = _COMPOUND_LEFT_CAP_RE.search(before)
    if left_match is None:
        return False
    left_word = left_match.group(1)
    if left_word.casefold() in _NON_COMPOUND_TITLE_PREFIXES:
        return False
    prefix = before[: left_match.start()]
    prefix_stripped = prefix.rstrip()
    left_at_sentence_start = (
        not prefix_stripped or prefix_stripped[-1] in _SENTENCE_START_PUNCT
    )
    if left_at_sentence_start:
        return False

    expanded_left = f"{left_word} {matched}".strip()
    if expanded_left.casefold() in known_terms:
        return False

    if entry.type in (ConceptType.PLACE, ConceptType.ORGANIZATION):
        return True

    right_cont = _COMPOUND_RIGHT_TITLE_CONT_RE.match(after)
    if (
        right_cont is not None
        and right_cont.group(1).casefold() not in _NON_COMPOUND_TITLE_PREFIXES
    ):
        return True
    return False


def _glossary_mismatch_warnings(
    *,
    block_id: str,
    source_text: str,
    translated_text: str,
    mandatory_glossary: Sequence[GlossarySnapshotEntry],
    covering_glossary: Sequence[GlossarySnapshotEntry] = (),
    block_type: BlockType | None = None,
    is_verse: bool = False,
) -> list[str]:
    """Flags mandatory glossary terms present in `source_text` but missing from `translated_text`."""
    warnings: list[str] = []
    tagged_entries: list[tuple[GlossarySnapshotEntry, bool]] = [
        (entry, True) for entry in mandatory_glossary
    ]
    mandatory_keys = {
        (entry.source_text.strip(), entry.translation, entry.type, entry.status)
        for entry in mandatory_glossary
    }
    for entry in covering_glossary:
        key = (entry.source_text.strip(), entry.translation, entry.type, entry.status)
        if key not in mandatory_keys:
            tagged_entries.append((entry, False))
    term_candidates: list[tuple[str, GlossarySnapshotEntry, bool, bool]] = []
    for entry, is_mandatory in tagged_entries:
        primary = entry.source_text.strip()
        if primary:
            term_candidates.append((primary, entry, is_mandatory, False))
        for raw_alias in getattr(entry, "aliases", ()) or ():
            alias = raw_alias.strip()
            if alias and alias != primary:
                term_candidates.append((alias, entry, is_mandatory, True))
    ordered_terms = sorted(
        term_candidates,
        key=lambda item: (
            -len(item[0]),
            not item[2],
            item[3],
            not item[1].status.is_user_decision,
            item[0],
        ),
    )
    covered_spans: list[tuple[int, int]] = []
    for source_term, entry, is_mandatory, is_alias in ordered_terms:
        if _is_polysemous_glossary_term(entry, source_term):
            continue
        spans = _source_term_spans(source_text, source_term, entry_type=entry.type)
        uncovered = [
            span
            for span in spans
            if not any(
                covered_start <= span[0] and span[1] <= covered_end
                for covered_start, covered_end in covered_spans
            )
            and not _is_compound_homonym_occurrence(
                source_text,
                span,
                entry,
                source_term=source_term,
            )
        ]
        if not uncovered:
            continue
        covered_spans.extend(uncovered)
        if not is_mandatory:
            continue
        is_person_alias = is_alias and entry.type is ConceptType.PERSON
        expected = (
            _person_alias_expected_translation(
                entry.translation,
                canonical_source=entry.source_text,
                matched_alias=source_term,
            )
            if is_person_alias
            else entry.translation
        )
        poem_source_term = "" if is_person_alias else source_term
        if (is_verse or block_type is BlockType.POEM) and _is_multiword_term(
            poem_source_term, expected
        ):
            continue
        if not _translation_contains_term(translated_text, expected):
            glossary_kind = (
                "обязательным глоссарием"
                if entry.status.is_user_decision
                else "предложенным глоссарием"
            )
            warnings.append(
                f"блок {block_id}: расхождение с {glossary_kind} для {source_term!r} "
                f"(ожидалось «{entry.translation}»)"
            )
    return warnings


def _source_term_spans(
    source_text: str,
    term: str,
    *,
    entry_type: ConceptType | None,
) -> list[tuple[int, int]]:
    """Match spans of `term` in `source_text` with hyphen-safe and case/article-aware boundaries."""
    if not term:
        return []
    left = r"(?<!\w)" if term.startswith("-") else r"(?<![\w-])"
    right = r"(?!\w)" if term.endswith("-") else r"(?![\w-])"
    case_sensitive = (entry_type in _CASE_SENSITIVE_CONCEPT_TYPES) or term[0].isupper()
    if case_sensitive:
        article_match = _LEADING_ARTICLE.match(term)
        if article_match is not None:
            article, tail = article_match.group(1), article_match.group(2)
            base = rf"(?i:{re.escape(article)})\s+{re.escape(tail)}"
        elif term[0].islower():
            cap_term = term[0].upper() + term[1:]
            base = rf"(?:{re.escape(term)}|{re.escape(cap_term)})"
        else:
            base = re.escape(term)
        upper_term = term.upper()
        body = rf"(?:{base}|{re.escape(upper_term)})" if upper_term != term else base
        flags = 0
    else:
        body = re.escape(term)
        flags = re.IGNORECASE
    return [
        (match.start(), match.end())
        for match in re.finditer(rf"{left}{body}{right}", source_text, flags)
    ]


def _translation_contains_term(translated_text: str, expected_translation: str) -> bool:
    cleaned = _PARENS.sub(" ", expected_translation)
    alternatives = [part.strip() for part in cleaned.split("/") if part.strip()]
    if not alternatives:
        return True
    for alternative in alternatives:
        words = _TERM_WORD.findall(alternative)
        if not words:
            continue
        significant = [word for word in words if len(word) >= 3] or words
        if all(
            re.search(
                rf"(?<!\w){_word_stem_pattern(word)}(?!\w)",
                translated_text,
                re.IGNORECASE,
            )
            for word in significant
        ):
            return True
    return False


_REFLEXIVE_PARTICIPLE_RE = re.compile(
    r"(?<=щ|ш)(?:ийся|аяся|ееся|иеся|егося|ейся|емуся|уюся|еюся|имся|емся|ихся|имися)$"
)


def _word_stem_pattern(word: str) -> str:
    """Inflection-tolerant Russian/Latin regex pattern for a single glossary word."""
    lower = word.casefold()
    if lower in _IRREGULAR_RUSSIAN_FORMS:
        return _IRREGULAR_RUSSIAN_FORMS[lower]
    is_cyrillic = all("Ѐ" <= ch <= "ӿ" for ch in lower)
    if not is_cyrillic:
        return re.escape(lower)

    stem = lower
    reflexive_match = _REFLEXIVE_PARTICIPLE_RE.search(stem)
    if reflexive_match is not None and reflexive_match.start() >= 4:
        return f"{_escape_yo(stem[: reflexive_match.start()])}[а-яё]{{1,3}}ся"
    if len(stem) >= 5 and stem.endswith(_ADJ_ENDINGS):
        stem = stem[:-2]
    elif len(stem) >= 4 and stem[-1] in "аяоеыиуюьй":
        stem = stem[:-1]

    if len(stem) >= 5 and stem.endswith(("ник", "ниц")):
        return f"{_escape_yo(stem[:-1])}[кц][а-яё]*"
    if len(stem) >= 4 and stem[-2] in "оеё" and stem[-1] in "кцлрнмс":
        prefix = _escape_yo(stem[:-2])
        vowel = "[её]?" if stem[-2] in "её" else f"{re.escape(stem[-2])}?"
        return f"{prefix}{vowel}{re.escape(stem[-1])}[а-яё]*"
    if (
        len(stem) >= 4
        and stem[-2] in _RUSSIAN_CONSONANTS
        and stem[-1] in _RUSSIAN_CONSONANTS
        and stem[-2:] not in ("ст", "зд")
    ):
        return f"{_escape_yo(stem[:-1])}[еёоь]?{re.escape(stem[-1])}[а-яё]*"
    return f"{_escape_yo(stem)}[а-яё]*"


def _escape_yo(text: str) -> str:
    """Escapes regex metacharacters while matching Russian `е` and `ё` interchangeably."""
    return "".join("[её]" if ch in "её" else re.escape(ch) for ch in text)


def _language_key(target_language: str) -> str:
    """Book language code normalized without region or case: `ru-RU` and `RU` both represent Russian."""
    return target_language.strip().lower().split("-")[0]


def _alphabet_share(text: str, *, alphabet: tuple[str, str]) -> float | None:
    """Share of target alphabet characters among text letters; `None` if text contains no letters."""
    first, last = alphabet
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return None
    target = sum(1 for character in letters if first <= character <= last)
    return target / len(letters)


__all__ = [
    "language_violation",
    "note_language_leak_violation",
    "translation_quality_warnings",
]
