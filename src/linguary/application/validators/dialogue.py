"""Russian direct-speech punctuation validation (P2.T1).

Checks Russian translations of prose blocks for structural dialogue punctuation defects:
- hybrid dash+guillemet openings (`— «`, `«—`);
- unmatched / odd guillemets `«` / `»` (while preserving intentional multi-paragraph
  unclosed opening quotes mirrored from the source);
- author narration with a spoken speech verb embedded inside `«…»`;
- stray `— ` inserted between sentences of a single speaker without author narration
  when the source is a single unbroken speech (without flagging ordinary prose dashes);
- paragraph-initial `«…»` followed by an explicit spoken speech verb (`сказал`,
  `спросил`, `крикнул`, `прошептал`, ...), while allowing internal thoughts
  (`«…», — подумал он`).

Validation runs only for Russian (`ru`) and skips `BlockType.POEM`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
import re

from linguary.application.llm_dto import (
    BlockResultResponse,
    SegmentTranslationResponse,
    TranslationResultResponse,
)
from linguary.application.validators.paragraphs import (
    _COMMA_REMARK_CLOSE_RE,
    _ENGLISH_ABBREV_END_RE,
    _LOWERCASE_REMARK_CLOSE_RE,
)
from linguary.application.validators.quotes import (
    _TRAILING_QUOTE_CONTINUATORS,
    _british_single_quote_events,
    _can_be_word_final_apostrophe,
    _is_word_char,
    _is_word_final_apostrophe,
    _outer_unclosed_open,
    _word_before,
    british_ends_with_closing_quote,
    british_quote_counts,
    has_direct_speech_quotes,
    has_unclosed_british_quote,
)
from linguary.application.validators.treatment import (
    joined_segment_translation,
    planned_segment_modes,
)
from linguary.application.verse import detect_verse_stanza_runs
from linguary.domain import (
    BlockTreatment,
    BlockType,
    DocumentBlock,
    InlineAnnotationType,
    TranslationUnit,
    TranslationUnitItem,
)
from linguary.domain.inline_markup import strip_inline_italics

#: Spoken-aloud speech/dialogue verbs (explicitly excluding internal-thought verbs).
_SPOKEN_VERB_ALT = (
    r"(?:"
    r"сказал[аои]?|скаж(?:ет|ут)|говорил[аои]?|говорит|говорят|заговорил[аои]?|проговорил[аои]?|"
    r"спросил[аои]?|спрашивал[аои]?|спрашивает|переспросил[аои]?|"
    r"ответил[аои]?|отвечал[аои]?|отвечает|"
    r"крикнул[аои]?|кричал[аои]?|закричал[аои]?|выкрикнул[аои]?|вскрикнул[аои]?|прокричал[аои]?|"
    r"прошептал[аои]?|шепнул[аои]?|шептал[аои]?|зашептал[аои]?|"
    r"пробормотал[аои]?|бормотал[аои]?|забормотал[аои]?|буркнул[аои]?|пробурчал[аои]?|"
    r"воскликнул[аои]?|произн[ёе]с(?:л[аои])?|"
    r"добавил[аои]?|прибавил[аои]?|продолжил[аои]?|перебил[аои]?|возразил[аои]?|"
    r"заметил[аои]?|пояснил[аои]?|объяснил[аои]?|уточнил[аои]?|сообщил[аои]?|"
    r"объявил[аои]?|заявил[аои]?|подтвердил[аои]?|"
    r"рявкнул[аои]?|гаркнул[аои]?|фыркнул[аои]?|хмыкнул[аои]?|"
    r"выпалил[аои]?|отрезал[аои]?|огрызнул(?:ся|ась|ись)|протянул[аои]?|"
    r"позвал[аои]?|окликнул[аои]?|откликнул(?:ся|ась|ись)|отозвал(?:ся|ась|ись)|"
    r"повторил[аои]?|напомнил[аои]?|предложил[аои]?|попросил[аои]?|"
    r"приказал[аои]?|велел[аои]?|потребовал[аои]?|предупредил[аои]?|пообещал[аои]?|"
    r"пожаловал(?:ся|ась|ись)|простонал[аои]?|прохрипел[аои]?|прошипел[аои]?|"
    r"промычал[аои]?|пропищал[аои]?|пискнул[аои]?|завопил[аои]?|заорал[аои]?|"
    r"проворчал[аои]?|промямлил[аои]?|пролепетал[аои]?|подхватил[аои]?|"
    r"усмехнул(?:ся|ась|ись)|рассмеял(?:ся|ась|ись)|засмеял(?:ся|ась|ись)|хихикнул[аои]?|"
    r"вздохнул[аои]?|ахнул[аои]?|охнул[аои]?"
    r")"
)

#: Internal-thought verbs allowed with guillemets (`«…», — подумал он`).
_THOUGHT_VERB_START = re.compile(
    r"^(?:(?:[А-ЯЁа-яё-]+\s+){0,2})?"
    r"(?:подумал[аои]?|думал[аои]?|думает|решил[аои]?|вспомнил[аои]?|"
    r"почувствовал[аои]?|понял[аои]?|представил[аои]?|сообразил[аои]?|"
    r"догадал(?:ся|ась|ись)|удивил(?:ся|ась|ись)|размышлял[аои]?)\b",
    re.IGNORECASE,
)

#: Words that must not be skipped as subject/adverb prefixes before a spoken verb.
_NON_PREFIX_WORD = (
    r"(?:и|но|а|что|чтобы|когда|если|"
    r"подумал[аои]?|думал[аои]?|решил[аои]?|вспомнил[аои]?|"
    r"почувствовал[аои]?|понял[аои]?|представил[аои]?|сообразил[аои]?)"
)

#: Optional 0..2 subject/adverb words before a spoken verb (e.g. `он`, `тихо`, `мистер Дурсль`).
_PREFIX_WORDS = rf"(?:(?:(?!{_NON_PREFIX_WORD}\b)[А-ЯЁа-яё-]+\s+){{0,2}})"

#: (a) Dialogue hybrid patterns combining dashes and guillemets.
_HYBRID_GUILLEMET_DASH = re.compile(r"«\s*[—–]")
_HYBRID_LEADING_DASH_GUILLEMET = re.compile(r"(?:^|\n)\s*[—–]\s*«")
_HYBRID_PUNCT_DASH_GUILLEMET = re.compile(r"([:.,!?…])\s*[—–]\s*«")
_HYBRID_DASH_GUILLEMET_ATTRIBUTION = re.compile(
    rf"[—–]\s*«([^«»\n]+)»(?:\s*,\s*[—–]\s*|\s+[—–]\s*){_PREFIX_WORDS}{_SPOKEN_VERB_ALT}\b",
    re.IGNORECASE,
)
_MAX_QUOTED_TITLE_WORDS = 6
_MAX_QUOTED_TITLE_CHARS = 60
_SENTENCE_END_PUNCT = re.compile(r"[.!?…]")
_WORD_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?:['’\u2010\u2011-][A-Za-zА-Яа-яЁё0-9]+)*")
_RUSSIAN_HYPHEN_PARTICLE = re.compile(
    r"(?:"
    r"^(?:по|во|кое|из|в)[\u2010\u2011-]"
    r"|[\u2010\u2011-](?:то|либо|нибудь|таки|ка|де|тка|с)$"
    r")",
    re.IGNORECASE,
)
_BRAND_MODEL_DIGIT = re.compile(
    r"(?<!\w)[А-ЯЁA-Z][А-ЯЁа-яёA-Za-z]*(?:[\u2010\u2011-]|\s+)\d+[А-ЯЁа-яёA-Za-z0-9]*(?!\w)"
)
_BRAND_CAPITALIZED_HYPHEN = re.compile(
    r"(?<!\w)[А-ЯЁA-Z][А-ЯЁа-яёA-Za-z]+[\u2010\u2011-][А-ЯЁA-Z][А-ЯЁа-яёA-Za-z]+(?!\w)"
)
_SOURCE_ARTICLE_PROPER_TITLE = re.compile(
    r"^(?:A|An|The|a|an|the)\s+"
    r"([A-Z][A-Za-z0-9'-]+(?:\s+(?:(?:of|and|the|in|on|for|to|at|by)\s+)?[A-Z][A-Za-z0-9'-]+)+)"
)
_TRAILING_ATTRIBUTION_TAIL = re.compile(
    rf"^\s*(?:[,!?…]|\.\.\.)?\s*(?:[—–]\s*{_PREFIX_WORDS}{_SPOKEN_VERB_ALT}\b.*)?$",
    re.IGNORECASE,
)
_MARKDOWN_ITALIC = re.compile(r"\*[^*\n]+\*|(?<!\w)_[^_\n]+_(?!\w)")
_ITALIC_ANNOTATION_TYPES = frozenset(
    {InlineAnnotationType.ITALIC, InlineAnnotationType.EMPHASIS}
)

#: (c) Matched `«…»` span and spoken author-attribution dash inside it.
_GUILLEMET_SPAN = re.compile(r"«([^«»]+)»")
_INNER_AUTHOR_SPEECH = re.compile(
    rf"[—–]\s*{_PREFIX_WORDS}{_SPOKEN_VERB_ALT}\b",
    re.IGNORECASE,
)

#: (d) Stray dialogue dash between sentences of a single speaker.
_STRAY_INLINE_DASH = re.compile(r"[.!?…]\s+[—–]\s+[А-ЯЁ]")
_INLINE_SPEECH_TRANSITION = re.compile(r"([,!?.…])\s+[—–]\s+([А-ЯЁа-яё])")
_LOWERCASE_AUTHOR_DASH = re.compile(r"(?:[,!?…]|\.\.\.)\s*[—–]\s*[а-яё]")
_ABBREVIATION_BEFORE_DASH = re.compile(
    r"(?:"
    r"(?<![A-Za-zА-ЯЁа-яё])(?i:Mr|Mrs|Ms|Dr|St|Prof)\."
    r"|(?<![A-Za-zА-ЯЁа-яё])(?i:т\.\s*д|т\.\s*п|т\.\s*е|н\.\s*э)\."
    r"|(?<![A-Za-zА-ЯЁа-яё])(?i:г|св|др|пр|стр|гл)\."
    r"|(?<![A-Za-zА-ЯЁа-яё])[A-ZА-ЯЁ]\."
    r")$"
)

#: (e) Paragraph-initial `«…»` followed by attribution tail.
_PARAGRAPH_INITIAL_GUILLEMET = re.compile(
    r"^\s*«[^«»]+»(?:\s*,\s*[—–]\s*|\s+[—–]\s*|\s*,\s+)(.+)$"
)
_SPOKEN_ATTRIBUTION_START = re.compile(
    rf"^{_PREFIX_WORDS}{_SPOKEN_VERB_ALT}\b",
    re.IGNORECASE,
)
_SPOKEN_VERB_RE = re.compile(rf"\b{_SPOKEN_VERB_ALT}\b", re.IGNORECASE)
_ATTRIBUTION_TRANSITION = re.compile(r"([,!?.…])\s*[—–]\s+([А-ЯЁа-яё])")
_DIRECT_RESUMED_OPEN_QUOTES = frozenset({"‘", "“", '"'})
_VERSE_STRAIGHT_ELISION_FOLLOW = re.compile(
    r"^(?:em|im|er|un|ave|ome|ouse|bout|cause|course|til|till|fraid|spect|"
    r"tis|twas|twere|twill|twixt|twould|scuse|"
    r"fore|neath|mid|mongst|gainst|cross|round|n|s)(?!\w)",
    re.IGNORECASE,
)


def dialogue_violation(
    payload: TranslationResultResponse,
    *,
    target_language: str,
    unit: TranslationUnit | None = None,
    strict_v3: bool = False,
) -> str | None:
    """Violation description for Russian dialogue punctuation defects, or `None`."""
    if _language_key(target_language) != "ru":
        return None
    items = {item.block.id: item for item in unit.items} if unit is not None else {}
    verse_runs = _verse_runs(unit)
    verse_run_block_ids = frozenset(block.id for run in verse_runs for block in run)
    for block in payload.blocks:
        item = items.get(block.source_block_id)
        if item is not None and item.block.type is BlockType.POEM:
            continue
        text = joined_segment_translation(block)
        if text is None:
            continue
        text = strip_inline_italics(text)
        if not text.strip():
            continue
        source_text = item.block.text if item is not None else None
        violation = _text_dialogue_violation(
            text,
            block_id=block.source_block_id,
            source_text=source_text,
            strict_v3=strict_v3,
            block=block if strict_v3 else None,
            item=item,
            skip_unmatched_guillemets=block.source_block_id in verse_run_block_ids,
        )
        if violation is not None:
            return violation
    if verse_runs:
        return _verse_stanza_dialogue_violation(payload, runs=verse_runs)
    return None


def verse_stanza_dialogue_violation(
    payload: TranslationResultResponse,
    *,
    target_language: str,
    unit: TranslationUnit | None = None,
) -> str | None:
    """Cross-block guillemet balance check across all detected verse stanza runs in `unit`."""
    if _language_key(target_language) != "ru" or unit is None:
        return None
    runs = _verse_runs(unit)
    if not runs:
        return None
    return _verse_stanza_dialogue_violation(payload, runs=runs)


def _verse_runs(
    unit: TranslationUnit | None,
) -> tuple[tuple[DocumentBlock, ...], ...]:
    """All detected verse stanza runs in `unit` (including `BlockType.POEM`)."""
    if unit is None:
        return ()
    return detect_verse_stanza_runs([item.block for item in unit.items])


def _verse_stanza_dialogue_violation(
    payload: TranslationResultResponse,
    *,
    runs: Sequence[tuple[DocumentBlock, ...]],
) -> str | None:
    """Validate cross-block guillemet pairing for every verse stanza run present in full in `payload`."""
    blocks_by_id = {block.source_block_id: block for block in payload.blocks}
    for run in runs:
        if not all(block.id in blocks_by_id for block in run):
            continue
        source_parts: list[str] = []
        translated_parts: list[str] = []
        translated_ids: list[str] = []
        for source_block in run:
            tr_block = blocks_by_id[source_block.id]
            text = joined_segment_translation(tr_block)
            if text is None:
                continue
            cleaned = strip_inline_italics(text)
            if not cleaned.strip():
                continue
            source_parts.append(source_block.text)
            translated_parts.append(cleaned)
            translated_ids.append(source_block.id)
        if not translated_parts:
            continue
        opens_in_unit, closes_inherited = _verse_source_quote_state(source_parts)
        if not _verse_guillemet_balance_valid(
            "\n".join(translated_parts),
            opens_in_unit=opens_in_unit,
            closes_inherited=closes_inherited,
        ):
            span_label = (
                f"блока {translated_ids[0]}"
                if len(translated_ids) == 1
                else f"стихотворной серии {translated_ids[0]}–{translated_ids[-1]}"
            )
            return (
                f"в переводе {span_label} непарное число кавычек « и »: "
                "проверь парность открывающей и закрывающей кавычки по всей строфе"
            )
    return None


def _straight_single_quote_events(text: str) -> list[tuple[str, int]]:
    """Return sorted `('open'|'close', index)` events for straight `'` quotes, skipping apostrophes."""
    if "'" not in text:
        return []
    length = len(text)
    open_positions: list[int] = []
    close_candidates: list[int] = []
    for idx, ch in enumerate(text):
        if ch != "'":
            continue
        prev_is_word = idx > 0 and _is_word_char(text[idx - 1])
        next_is_word = idx + 1 < length and _is_word_char(text[idx + 1])
        if prev_is_word and next_is_word:
            continue
        prev_ch = text[idx - 1] if idx > 0 else ""
        next_ch = text[idx + 1] if idx + 1 < length else ""
        if (
            (not prev_ch or prev_ch.isspace() or prev_ch in '([{—–-“"«')
            and bool(next_ch)
            and not next_ch.isspace()
            and next_ch not in ",;:!?)]}”»"
            and not (next_ch == "." and not text.startswith("...", idx + 1))
        ):
            if (
                next_is_word
                and _VERSE_STRAIGHT_ELISION_FOLLOW.match(text[idx + 1 :]) is not None
            ):
                continue
            open_positions.append(idx)
            continue
        if next_is_word or not prev_ch or prev_ch.isspace():
            continue
        if idx >= 2 and text[idx - 2 : idx + 1].lower() == "'n'":
            continue
        if _is_word_final_apostrophe(text, idx):
            continue
        close_candidates.append(idx)

    events: list[tuple[str, int]] = []
    boundaries = [*open_positions, length]
    seg_start = 0
    for seg_end in boundaries:
        seg_candidates = [idx for idx in close_candidates if seg_start <= idx < seg_end]
        seg_closes: list[int] = []
        has_closer_right = False
        for idx in reversed(seg_candidates):
            if (
                has_closer_right
                and idx > 0
                and _is_word_char(text[idx - 1])
                and (idx + 1 == length or text[idx + 1] in _TRAILING_QUOTE_CONTINUATORS)
                and _can_be_word_final_apostrophe(
                    _word_before(text, idx), allow_plural_s=True, before_punct=False
                )
            ):
                continue
            seg_closes.append(idx)
            has_closer_right = True
        for idx in reversed(seg_closes):
            events.append(("close", idx))
        if seg_end < length:
            events.append(("open", seg_end))
        seg_start = seg_end + 1
    return events


def _straight_double_quote_events(text: str) -> list[tuple[str, int]]:
    """Return sorted `('open'|'close', index)` events for straight `"` quotes."""
    if '"' not in text:
        return []
    length = len(text)
    events: list[tuple[str, int]] = []
    open_depth = 0
    for idx, ch in enumerate(text):
        if ch != '"':
            continue
        prev_ch = text[idx - 1] if idx > 0 else ""
        next_ch = text[idx + 1] if idx + 1 < length else ""
        can_open = (
            (not prev_ch or prev_ch.isspace() or prev_ch in "([{—–-‘'")
            and bool(next_ch)
            and not next_ch.isspace()
            and next_ch not in ")]}’"
        )
        can_close = (
            bool(prev_ch)
            and not prev_ch.isspace()
            and (
                not next_ch
                or next_ch.isspace()
                or next_ch in ",.;:!?…)]}—–-’'"
            )
        )
        if can_open and not can_close:
            kind = "open"
        elif can_close and not can_open:
            kind = "close"
        else:
            kind = "close" if open_depth > 0 else "open"
        if kind == "open":
            open_depth += 1
        elif open_depth > 0:
            open_depth -= 1
        events.append((kind, idx))
    return events


def _analyze_quote_family(
    events: list[tuple[int, str]],
    *,
    line_leading_indices: set[int],
    text_len: int,
    ignore_zero_depth_close: Callable[[int], bool] | None = None,
) -> tuple[bool, bool, list[tuple[int, int]]]:
    """Return `(opens_in_unit, closes_inherited, open_ranges)` for one quote family."""
    if not events:
        return False, False, []
    events.sort(key=lambda item: item[0])
    depth = 0
    closes_inherited = False
    open_ranges: list[tuple[int, int]] = []
    range_start: int | None = None
    for pos, (idx, kind) in enumerate(events):
        if kind == "open":
            if depth > 0 and idx in line_leading_indices:
                closes_before_next_open = 0
                for _next_idx, next_kind in events[pos + 1 :]:
                    if next_kind == "open":
                        break
                    closes_before_next_open += 1
                if closes_before_next_open <= depth:
                    continue
            if depth == 0:
                range_start = idx
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0 and range_start is not None:
                open_ranges.append((range_start, idx))
                range_start = None
        else:
            if ignore_zero_depth_close is not None and ignore_zero_depth_close(idx):
                continue
            closes_inherited = True
            if not open_ranges or open_ranges[-1][1] < idx:
                start = open_ranges[-1][1] + 1 if open_ranges else 0
                open_ranges.append((start, idx))
    opens_in_unit = depth > 0
    if opens_in_unit and range_start is not None:
        open_ranges.append((range_start, text_len))
    return opens_in_unit, closes_inherited, open_ranges


def _verse_source_quote_state(source_texts: Sequence[str]) -> tuple[bool, bool]:
    """Return `(opens_in_unit, closes_inherited)` for a verse stanza's source blocks."""
    joined = "\n".join(source_texts)
    line_leading_indices: set[int] = set()
    offset = 0
    for line in joined.split("\n"):
        stripped_lead = len(line) - len(line.lstrip())
        if stripped_lead < len(line):
            line_leading_indices.add(offset + stripped_lead)
        offset += len(line) + 1

    double_events: list[tuple[int, str]] = []
    guillemet_events: list[tuple[int, str]] = []
    for idx, ch in enumerate(joined):
        if ch == "“":
            double_events.append((idx, "open"))
        elif ch == "”":
            double_events.append((idx, "close"))
        elif ch == "«":
            guillemet_events.append((idx, "open"))
        elif ch == "»":
            guillemet_events.append((idx, "close"))
    for kind, idx in _straight_double_quote_events(joined):
        double_events.append((idx, kind))

    double_opens, double_closes, double_open_ranges = _analyze_quote_family(
        double_events,
        line_leading_indices=line_leading_indices,
        text_len=len(joined),
    )
    guillemet_opens, guillemet_closes, _ = _analyze_quote_family(
        guillemet_events,
        line_leading_indices=line_leading_indices,
        text_len=len(joined),
    )

    def _in_double_range(idx: int) -> bool:
        return any(start <= idx < end for start, end in double_open_ranges)

    def _is_curly_single_elision(idx: int) -> bool:
        return (
            joined[idx] == "‘"
            and _VERSE_STRAIGHT_ELISION_FOLLOW.match(joined[idx + 1 :]) is not None
        )

    raw_single: list[tuple[int, str]] = []
    for kind, idx in _british_single_quote_events(joined):
        if (
            kind == "close"
            and idx >= 2
            and joined[idx - 2 : idx + 1].lower() in ("’n’", "'n’")
        ):
            continue
        if (
            kind == "open"
            and _is_curly_single_elision(idx)
            and (_in_double_range(idx) or (idx > 0 and joined[idx - 1] in '“"'))
        ):
            continue
        raw_single.append((idx, kind))
    for kind, idx in _straight_single_quote_events(joined):
        raw_single.append((idx, kind))
    raw_single.sort(key=lambda item: item[0])

    excess_single_opens = sum(1 for _, kind in raw_single if kind == "open") - sum(
        1 for _, kind in raw_single if kind == "close"
    )
    if excess_single_opens > 0:
        filtered_single: list[tuple[int, str]] = []
        for idx, kind in raw_single:
            if (
                kind == "open"
                and excess_single_opens > 0
                and _is_curly_single_elision(idx)
            ):
                excess_single_opens -= 1
                continue
            filtered_single.append((idx, kind))
        raw_single = filtered_single

    def _ignore_single_zero_depth_close(idx: int) -> bool:
        if idx <= 0 or not _is_word_char(joined[idx - 1]):
            return False
        if not _can_be_word_final_apostrophe(
            _word_before(joined, idx), allow_plural_s=True, before_punct=False
        ):
            return False
        not_at_series_end = bool(joined[idx + 1 :].strip(' \t\r\n.,;:!?…)]}—–-”"»'))
        return _in_double_range(idx) or not_at_series_end

    single_opens, single_closes, _ = _analyze_quote_family(
        raw_single,
        line_leading_indices=line_leading_indices,
        text_len=len(joined),
        ignore_zero_depth_close=_ignore_single_zero_depth_close,
    )
    return (
        double_opens or guillemet_opens or single_opens,
        double_closes or guillemet_closes or single_closes,
    )


def _verse_guillemet_balance_valid(
    text: str,
    *,
    opens_in_unit: bool,
    closes_inherited: bool,
) -> bool:
    """Whether joined Russian verse guillemets balance cleanly given source boundary state."""
    depth = 0
    min_depth = 0
    for character in text:
        if character == "«":
            depth += 1
        elif character == "»":
            depth -= 1
            if depth < min_depth:
                min_depth = depth
    allowed_starts = (0, 1) if closes_inherited else (0,)
    allowed_ends = (0, 1) if opens_in_unit else (0,)
    return any(
        start + min_depth >= 0 and (start + depth) in allowed_ends
        for start in allowed_starts
    )


def _language_key(target_language: str) -> str:
    """Normalized language code without region or case."""
    return target_language.strip().lower().split("-")[0]


def _text_dialogue_violation(
    text: str,
    *,
    block_id: str,
    source_text: str | None,
    strict_v3: bool = False,
    block: BlockResultResponse | None = None,
    item: TranslationUnitItem | None = None,
    skip_unmatched_guillemets: bool = False,
) -> str | None:
    """Applies rules (a)–(e) and strict v3 checks to one translated Russian block."""
    text = strip_inline_italics(text)
    source_block = item.block if item is not None else None
    if _has_dialogue_hybrid(text, source_text=source_text, source_block=source_block):
        return (
            f"в переводе блока {block_id} смешаны тире и кавычки-ёлочки (гибрид «—» и ««»»): "
            "используй для прямой речи тире без ёлочек"
        )
    if not skip_unmatched_guillemets and _has_unmatched_guillemets(
        text, source_text=source_text
    ):
        return (
            f"в переводе блока {block_id} непарное число кавычек « и »: "
            "проверь оформление прямой речи и цитат"
        )
    if _has_author_speech_inside_guillemets(text, source_text=source_text):
        return (
            f"в переводе блока {block_id} слова автора с глаголом речи оказались внутри кавычек «…»: "
            "оформляй прямую речь с ремаркой автора через тире без ёлочек"
        )
    if strict_v3 and block is not None and item is not None:
        seg_violation = _segmented_monologue_violation(block, item=item)
        if seg_violation is not None:
            return seg_violation
        seam_violation = _segmented_dialogue_seam_violation(block, item=item)
        if seam_violation is not None:
            return seam_violation
    if _has_stray_dialogue_dash(text, source_text=source_text):
        return (
            f"в переводе блока {block_id} лишнее тире «— » между предложениями одного говорящего "
            "без слов автора: в цельной реплике не ставь тире перед следующим предложением"
        )
    if strict_v3 and _has_block_inline_dialogue_dash(text, block=block, source_text=source_text):
        return (
            f"в переводе блока {block_id} лишнее тире «— » в строке после точки без переноса строки: "
            "прямую речь после слов автора начинай с новой строки и «— » либо оформляй через двоеточие"
        )
    if strict_v3 and _has_block_post_quote_narrative_dash(
        text, block=block, item=item, source_text=source_text
    ):
        return (
            f"в переводе блока {block_id} самостоятельное авторское предложение после закрытой "
            "реплики отделено тире «— » на той же строке (читается как новая реплика): перенеси "
            "его на новую строку без тире либо встрой как слова автора со строчной буквы"
        )
    if strict_v3 and _has_newline_dash_after_lowercase_attribution(
        text, source_text=source_text
    ):
        return (
            f"в переводе блока {block_id} продолжение прямой речи того же говорящего после "
            "строчной авторской ремарки перенесено на новую строку с «— »: пиши продолжение "
            "речи в ту же строку через точку, пробел и тире «. — »"
        )
    if strict_v3 and _has_missing_resumed_speech_dash(
        text, source_text=source_text
    ):
        return (
            f"в переводе блока {block_id} после строчной авторской ремарки пропущено тире "
            "«— » перед продолжением прямой речи: отделяй продолжение речи через «. — »"
        )
    if _has_guillemet_spoken_dialogue(text):
        return (
            f"в переводе блока {block_id} прямая речь вслух с начала абзаца оформлена в «…» вместо тире: "
            "реплики вслух с глаголом речи начинай с «— », ёлочки оставь только для мыслей"
        )
    return None


def _segmented_monologue_violation(
    block: BlockResultResponse, *, item: TranslationUnitItem
) -> str | None:
    """Under strict v3: rejects leading `—`/`–` on subsequent segments inside one unbroken quote."""
    if len(block.segments) < 2:
        return None
    source_text = item.block.text
    if "\n" in source_text:
        return None
    spans = item.block.segment_spans
    ordered = sorted(block.segments, key=lambda segment: segment.index)
    for prev_seg, curr_seg in pairwise(ordered):
        if not (1 <= prev_seg.index <= len(spans) and 1 <= curr_seg.index <= len(spans)):
            continue
        if not strip_inline_italics(curr_seg.translated_text).lstrip().startswith(("—", "–")):
            continue
        prev_span = spans[prev_seg.index - 1]
        curr_span = spans[curr_seg.index - 1]
        prev_open = _outer_unclosed_open(source_text, prev_span.end)
        if prev_open is not None and prev_open == _outer_unclosed_open(source_text, curr_span.start):
            return (
                f"в переводе блока {block.source_block_id} лишнее тире в начале сегмента {curr_seg.index}: "
                "внутри одной непрерывной реплики тире ставь только в начале первого сегмента"
            )
    return None


def _has_dialogue_hybrid(
    text: str,
    *,
    source_text: str | None = None,
    source_block: DocumentBlock | None = None,
) -> bool:
    """Rule (a): detects `— «` and `«—` dialogue hybrids without flagging quoted titles or parenthetical dashes."""
    if _HYBRID_GUILLEMET_DASH.search(text):
        return True
    for match in _HYBRID_LEADING_DASH_GUILLEMET.finditer(text):
        span = _GUILLEMET_SPAN.match(text, match.end() - 1)
        if span is None or "\n" in span.group(1):
            return True
        line_tail = text[span.end() :].split("\n", 1)[0]
        if not _is_allowed_leading_quoted_title(
            span.group(1),
            source_text=source_text,
            source_block=source_block,
            wraps_full_speech=_tail_has_no_further_speech(line_tail),
        ):
            return True
    has_nested_quotes: bool | None = None
    for match in _HYBRID_PUNCT_DASH_GUILLEMET.finditer(text):
        punct = match.group(1)
        if punct == ":":
            return True
        has_opening_parenthetical_dash = _has_opening_parenthetical_dash(text, match.start())
        if has_nested_quotes is None:
            has_nested_quotes = _source_has_nested_quotes(source_text)
        if not (punct != ":" and (has_opening_parenthetical_dash or has_nested_quotes)):
            return True
    for match in _HYBRID_DASH_GUILLEMET_ATTRIBUTION.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        is_line_leading = not text[line_start : match.start()].strip()
        if is_line_leading and _is_allowed_leading_quoted_title(
            match.group(1),
            source_text=source_text,
            source_block=source_block,
            wraps_full_speech=True,
        ):
            continue
        return True
    return False


def _tail_has_no_further_speech(line_tail: str) -> bool:
    """Whether `line_tail` after `»` contains only punctuation or author attribution (no more speech)."""
    return _TRAILING_ATTRIBUTION_TAIL.match(line_tail) is not None


def _word_count(text: str) -> int:
    return len(_WORD_TOKEN_RE.findall(text))


def _is_brand_or_model_span(inner: str) -> bool:
    """Whether a short quoted span looks like a brand/model name (e.g. `Нимбус-2000`, `Комета-260`)."""
    stripped = inner.strip()
    words = _WORD_TOKEN_RE.findall(stripped)
    if not words or len(words) > 3:
        return False
    if any(_RUSSIAN_HYPHEN_PARTICLE.search(word) for word in words):
        return False
    return bool(
        _BRAND_MODEL_DIGIT.search(stripped) or _BRAND_CAPITALIZED_HYPHEN.search(stripped)
    )


def _source_quote_inners(source_text: str) -> list[tuple[int, int, str]]:
    """Return `(start, end, inner_text)` for each top-level quote span in `source_text`."""
    result: list[tuple[int, int, str]] = []
    for start, end in _top_level_quote_spans(source_text):
        inner_end = end - 1 if end > start + 1 and source_text[end - 1] in _QUOTE_CHARS else end
        result.append((start, end, source_text[start + 1 : inner_end]))
    return result


def _source_has_nested_quotes(source_text: str | None) -> bool:
    """Whether `source_text` contains nested quotes inside a top-level direct-speech quote."""
    if not source_text:
        return False
    return any(
        has_direct_speech_quotes(inner) for _start, _end, inner in _source_quote_inners(source_text)
    )


def _italic_span_matches_quoted_title(
    prefix: str,
    italic_text: str,
    remainder: str,
    *,
    inner_words: int,
    wraps_full_speech: bool,
) -> bool:
    if any(ch.isalnum() for ch in prefix):
        return False
    italic_words = _word_count(italic_text)
    if italic_words == 0 or inner_words > italic_words + 1:
        return False
    covers_whole_quote = not any(ch.isalnum() for ch in remainder)
    if wraps_full_speech:
        return covers_whole_quote
    return italic_words >= 2 or inner_words == 1


def _source_has_matching_italics(
    source_text: str | None,
    source_block: DocumentBlock | None,
    *,
    inner_words: int,
    wraps_full_speech: bool,
) -> bool:
    """Whether `source_text` or `source_block` marks a proportionate leading italic title/quote."""
    if not source_text:
        return False
    quote_inners = _source_quote_inners(source_text)
    spans = (
        [(start + 1, inner) for start, _end, inner in quote_inners]
        if quote_inners
        else [(0, source_text)]
    )
    for base_offset, inner in spans:
        for match in _MARKDOWN_ITALIC.finditer(inner):
            if _italic_span_matches_quoted_title(
                inner[: match.start()],
                match.group(0)[1:-1],
                inner[match.end() :],
                inner_words=inner_words,
                wraps_full_speech=wraps_full_speech,
            ):
                return True
        if source_block is not None:
            inner_end = base_offset + len(inner)
            for ann in source_block.inline_annotations:
                if ann.type not in _ITALIC_ANNOTATION_TYPES:
                    continue
                if ann.end <= base_offset or ann.start >= inner_end:
                    continue
                rel_start = max(0, ann.start - base_offset)
                rel_end = min(len(inner), ann.end - base_offset)
                if _italic_span_matches_quoted_title(
                    inner[:rel_start],
                    inner[rel_start:rel_end],
                    inner[rel_end:],
                    inner_words=inner_words,
                    wraps_full_speech=wraps_full_speech,
                ):
                    return True
    return False


def _source_has_article_proper_title(
    source_text: str | None,
    *,
    inner_words: int,
    wraps_full_speech: bool,
) -> bool:
    """Whether `source_text` starts a quote with an article + multi-word capitalized title proportionate to `inner`."""
    if not source_text:
        return False
    quote_inners = _source_quote_inners(source_text)
    candidates = [inner for _s, _e, inner in quote_inners] if quote_inners else [source_text]
    for candidate in candidates:
        cleaned = candidate.lstrip(" \t\u00a0—–-….,:;!?")
        match = _SOURCE_ARTICLE_PROPER_TITLE.match(cleaned)
        if match is None:
            continue
        title_words = _word_count(match.group(1))
        if inner_words > title_words + 1:
            continue
        covers_whole_quote = not any(ch.isalnum() for ch in cleaned[match.end() :])
        if wraps_full_speech and not covers_whole_quote:
            continue
        return True
    return False


def _is_allowed_leading_quoted_title(
    inner: str,
    *,
    source_text: str | None,
    source_block: DocumentBlock | None,
    wraps_full_speech: bool = True,
) -> bool:
    """Whether `— «inner»` is an allowed brand, title, or nested quote rather than a dialogue hybrid."""
    if _source_has_nested_quotes(source_text):
        return True
    stripped = inner.strip()
    if not stripped or len(stripped) > _MAX_QUOTED_TITLE_CHARS:
        return False
    if _SENTENCE_END_PUNCT.search(stripped):
        return False
    inner_words = _word_count(stripped)
    if inner_words == 0 or inner_words > _MAX_QUOTED_TITLE_WORDS:
        return False
    return bool(
        _is_brand_or_model_span(stripped)
        or _source_has_matching_italics(
            source_text,
            source_block,
            inner_words=inner_words,
            wraps_full_speech=wraps_full_speech,
        )
        or _source_has_article_proper_title(
            source_text,
            inner_words=inner_words,
            wraps_full_speech=wraps_full_speech,
        )
    )


def _has_opening_parenthetical_dash(text: str, match_start: int) -> bool:
    """Whether an opening parenthetical dash precedes `match_start` on the same line."""
    line_start = text.rfind("\n", 0, match_start) + 1
    prefix = text[line_start:match_start]
    dash_pos = max(prefix.rfind("—"), prefix.rfind("–"))
    if dash_pos < 0:
        return False
    before_dash = prefix[:dash_pos].rstrip()
    after_dash = prefix[dash_pos + 1 :].strip()
    if not after_dash:
        return False
    if _SPOKEN_ATTRIBUTION_START.match(after_dash):
        return False
    if not before_dash:
        return after_dash[0].islower()
    if prefix.lstrip().startswith(("—", "–")) and before_dash[-1] in ",.!?…":
        return False
    return before_dash[-1] not in ".!?…:"


def _has_unmatched_guillemets(text: str, *, source_text: str | None) -> bool:
    """Rule (b): detects odd/unmatched `«`/`»`, mirroring multi-paragraph unclosed openings from source."""
    depth = 0
    for character in text:
        if character == "«":
            depth += 1
        elif character == "»":
            depth -= 1
            if depth < 0:
                return True
    if depth == 0:
        return False
    if (
        depth == 1
        and text.lstrip().startswith("«")
        and source_text is not None
        and _source_leaves_opening_quote_unclosed(source_text)
    ):
        return False
    return True


def _source_leaves_opening_quote_unclosed(source: str) -> bool:
    """Whether `source` opens a multi-paragraph quote left unclosed at paragraph end."""
    stripped = source.lstrip()
    if stripped.startswith('"'):
        return source.count('"') % 2 == 1
    if stripped.startswith("“"):
        return source.count("“") > source.count("”")
    if stripped.startswith("‘"):
        return has_unclosed_british_quote(source)
    return False


_QUOTE_CHARS = frozenset({"“", "”", "‘", "’", "«", "»", '"', "'"})


def _top_level_quote_spans(source_text: str) -> list[tuple[int, int]]:
    """Return top-level `(start, end)` spans of direct speech quotes in `source_text`."""
    spans: list[tuple[int, int]] = []
    current_open: tuple[str, int] | None = None
    for idx, ch in enumerate(source_text):
        if ch not in _QUOTE_CHARS:
            continue
        state_after = _outer_unclosed_open(source_text, idx + 1)
        if current_open is None and state_after is not None:
            current_open = state_after
        elif current_open is not None and state_after is None:
            spans.append((current_open[1], idx + 1))
            current_open = None
    if current_open is not None and source_text[current_open[1] + 1 :].strip():
        spans.append((current_open[1], len(source_text)))
    return spans


def _source_has_multiple_separated_quotes(source_text: str) -> bool:
    """Whether `source_text` has at least two top-level quotes separated by author narration."""
    spans = _top_level_quote_spans(source_text)
    if len(spans) < 2:
        return False
    return any(
        any(ch.isalnum() for ch in source_text[prev_end:next_start])
        for (_, prev_end), (next_start, _) in pairwise(spans)
    )


def _is_allowed_embedded_quote_span(
    text: str,
    span_start: int,
    span_end: int,
    *,
    source_text: str | None,
) -> bool:
    """Whether `text[span_start:span_end]` is an allowed embedded `«…»` quote inside narration."""
    if source_text is None or span_start <= 0 or span_end > len(text) or span_start >= span_end:
        return False
    if text[span_start] != "«" or text[span_end - 1] != "»":
        return False
    line_start = text.rfind("\n", 0, span_start) + 1
    prefix_on_line = text[line_start:span_start].strip()
    if not prefix_on_line or not any(ch.isalnum() for ch in prefix_on_line):
        return False
    return _source_has_multiple_separated_quotes(source_text)


def _has_author_speech_inside_guillemets(
    text: str, *, source_text: str | None = None
) -> bool:
    """Rule (c): detects author narration / spoken verb inside `«…»`."""
    for match in _GUILLEMET_SPAN.finditer(text):
        if _is_allowed_embedded_quote_span(
            text, match.start(), match.end(), source_text=source_text
        ):
            continue
        inner = match.group(1)
        if _INNER_AUTHOR_SPEECH.search(inner):
            return True
    return False


def _has_stray_dialogue_dash(text: str, *, source_text: str | None) -> bool:
    """Rule (d): detects stray `— ` between sentences of a single speaker without author narration."""
    if source_text is not None and not _is_single_unbroken_speech(source_text):
        return False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith(("—", "–")):
            continue
        body = line[1:].lstrip()
        match = _STRAY_INLINE_DASH.search(body)
        if match is None:
            continue
        prefix = body[: match.start() + 1]
        if _LOWERCASE_AUTHOR_DASH.search(prefix):
            continue
        return True
    return False


def _has_block_inline_dialogue_dash(
    text: str,
    *,
    block: BlockResultResponse | None,
    source_text: str | None,
) -> bool:
    """Checks non-leading inline dash per segment when `block.segments` is non-empty."""
    if block is not None and block.segments:
        return any(
            _has_inline_dialogue_dash(
                strip_inline_italics(segment.translated_text), source_text=source_text
            )
            for segment in sorted(block.segments, key=lambda segment: segment.index)
        )
    return _has_inline_dialogue_dash(text, source_text=source_text)


def _is_allowed_interrupted_guillemet_dash(
    line: str,
    span_start: int,
    match_start: int,
    *,
    source_text: str | None,
) -> bool:
    """Whether `[.!?…] — [А-ЯЁ]` inside line-initial `«…»` resumes an interrupted thought/quote after lowercase attribution."""
    if source_text is None or span_start != 0 or match_start <= span_start:
        return False
    if not _source_has_multiple_separated_quotes(source_text):
        return False
    prefix = line[span_start + 1 : match_start + 1]
    prev_upper = None
    for prev in _STRAY_INLINE_DASH.finditer(prefix[:-1]):
        prev_upper = prev
    segment = prefix[prev_upper.end() :] if prev_upper is not None else prefix
    return _LOWERCASE_AUTHOR_DASH.search(segment) is not None


def _has_inline_dialogue_dash(text: str, *, source_text: str | None) -> bool:
    """Under strict v3: detects non-leading inline dialogue dash `[.!?…]\\s+[—–]\\s+[А-ЯЁ]`."""
    if source_text is None or not has_direct_speech_quotes(source_text):
        return False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("—", "–")):
            continue
        guillemet_spans = [(span.start(), span.end()) for span in _GUILLEMET_SPAN.finditer(line)]
        allowed_spans = [
            (start, end)
            for start, end in guillemet_spans
            if _is_allowed_embedded_quote_span(line, start, end, source_text=source_text)
        ]
        for match in _STRAY_INLINE_DASH.finditer(line):
            if (
                line[match.start()] == "."
                and _ABBREVIATION_BEFORE_DASH.search(line[: match.start() + 1]) is not None
            ):
                continue
            if any(start < match.start() and match.end() < end for start, end in allowed_spans):
                continue
            if any(
                start < match.start()
                and match.end() < end
                and _is_allowed_interrupted_guillemet_dash(
                    line, start, match.start(), source_text=source_text
                )
                for start, end in guillemet_spans
            ):
                continue
            return True
    return False


_RESUMED_SPEECH_DASH_START = re.compile(r"^[—–]\s+\S")
_GLUED_TRAILING_NARRATION = re.compile(r"([.!?…])\s+([А-ЯЁ][^—–«»\n]*?[.!?…])\s*$")


def _ends_with_sentence_punct(text: str) -> bool:
    return (
        bool(text)
        and text[-1] in ".!?…"
        and not (text[-1] == "." and _ABBREVIATION_BEFORE_DASH.search(text) is not None)
    )


def _starts_with_upper_cyrillic(text: str) -> bool:
    return bool(text) and ("А" <= text[0] <= "Я" or text[0] == "Ё")


def _contiguous_translate_runs(
    block: BlockResultResponse, *, item: TranslationUnitItem
) -> list[list[SegmentTranslationResponse]]:
    """Maximal contiguous runs of `TRANSLATE` segments (never bridging `G`/`R` gaps)."""
    modes = planned_segment_modes(item)
    if not modes or not block.segments:
        return []
    spans = item.block.segment_spans
    by_index = {
        seg.index: seg
        for seg in block.segments
        if 1 <= seg.index <= len(spans) and strip_inline_italics(seg.translated_text).strip()
    }
    runs: list[list[SegmentTranslationResponse]] = []
    current: list[SegmentTranslationResponse] = []
    for index, mode in enumerate(modes, start=1):
        if mode is BlockTreatment.TRANSLATE and index in by_index:
            current.append(by_index[index])
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _segment_opens_direct_speech(source_text: str, start: int, end: int) -> bool:
    return (
        has_direct_speech_quotes(source_text[start:end])
        or _outer_unclosed_open(source_text, end) is not None
    )


def _is_standalone_post_quote_narration_segment(
    source_text: str, start: int, end: int
) -> bool:
    seg_source = source_text[start:end]
    return (
        _outer_unclosed_open(source_text, start) is None
        and _outer_unclosed_open(source_text, end) is None
        and not has_direct_speech_quotes(seg_source)
        and bool(seg_source.lstrip()[:1].isupper())
    )


def _has_single_trailing_post_quote_narration(seg_source: str) -> bool:
    """Whether `seg_source` ends with a single capitalized post-quote authorial sentence."""
    quote_spans = _top_level_quote_spans(seg_source)
    if not quote_spans:
        return False
    tail = seg_source[quote_spans[-1][1] :].strip()
    if not tail or not tail[0].isupper() or _top_level_quote_spans(tail):
        return False
    from linguary.application.validators.paragraphs import (
        _count_post_speech_narrative_sentences,
    )

    return _count_post_speech_narrative_sentences(seg_source) == 1


def _segment_precedes_resumed_speech_in_run(
    segment_index: int,
    runs: list[list[SegmentTranslationResponse]],
    *,
    item: TranslationUnitItem,
) -> bool:
    """Whether `segment_index` is followed inside its contiguous `TRANSLATE` run by resumed speech."""
    source_text = item.block.text
    spans = item.block.segment_spans
    for run in runs:
        for pos, seg in enumerate(run):
            if seg.index != segment_index:
                continue
            cursor = pos + 1
            while cursor < len(run):
                cand_span = spans[run[cursor].index - 1]
                if _is_standalone_post_quote_narration_segment(
                    source_text, cand_span.start, cand_span.end
                ):
                    cursor += 1
                    continue
                return _segment_opens_direct_speech(source_text, cand_span.start, cand_span.end)
            return False
    return False


def _segmented_dialogue_seam_violation(
    block: BlockResultResponse, *, item: TranslationUnitItem
) -> str | None:
    """Narrow detector for glued post-quote narration inside contiguous `TRANSLATE` segment runs.

    Catches `closed speech [.!?…] + space + bare capitalized narration [.!?…] + space + «— »`
    across adjacent `TRANSLATE` segments (never joining across `G`/`R` gaps), while allowing
    valid inline Russian `«— … . — Автор. — …»`.
    """
    if item.block.type is BlockType.POEM or not has_direct_speech_quotes(item.block.text):
        return None
    source_text = item.block.text
    spans = item.block.segment_spans
    for run in _contiguous_translate_runs(block, item=item):
        if len(run) < 2:
            continue
        # 1) 3+-segment seam: closed speech | bare narration (1+ segs) | resumed speech.
        for pos in range(1, len(run) - 1):
            prev_seg, curr_seg = run[pos - 1], run[pos]
            prev_span, curr_span = spans[prev_seg.index - 1], spans[curr_seg.index - 1]
            if not _is_standalone_post_quote_narration_segment(
                source_text, curr_span.start, curr_span.end
            ):
                continue
            prev_source = source_text[prev_span.start : prev_span.end]
            if _outer_unclosed_open(source_text, curr_span.start) is not None or not (
                has_direct_speech_quotes(prev_source)
                or _outer_unclosed_open(source_text, prev_span.start) is not None
            ):
                continue
            end_pos = pos
            while end_pos + 1 < len(run):
                cand_span = spans[run[end_pos + 1].index - 1]
                if _is_standalone_post_quote_narration_segment(
                    source_text, cand_span.start, cand_span.end
                ):
                    end_pos += 1
                else:
                    break
            if end_pos + 1 >= len(run):
                continue
            next_seg = run[end_pos + 1]
            next_span = spans[next_seg.index - 1]
            if not _segment_opens_direct_speech(source_text, next_span.start, next_span.end):
                continue
            prev_tr = strip_inline_italics(prev_seg.translated_text).strip()
            narr_parts = [
                strip_inline_italics(run[i].translated_text).strip()
                for i in range(pos, end_pos + 1)
            ]
            next_tr = strip_inline_italics(next_seg.translated_text).strip()
            if (
                _ends_with_sentence_punct(prev_tr)
                and not prev_tr.endswith("«")
                and _starts_with_upper_cyrillic(narr_parts[0])
                and all("\n" not in part for part in narr_parts)
                and _ends_with_sentence_punct(narr_parts[-1])
                and _RESUMED_SPEECH_DASH_START.match(next_tr) is not None
            ):
                return (
                    f"в переводе блока {block.source_block_id} на стыке сегментов "
                    f"{prev_seg.index}–{next_seg.index} самостоятельное авторское предложение "
                    f"(сегмент {curr_seg.index}) слиплось с репликами без вводного тире «— »: "
                    "начни авторское предложение в сегменте с «— »"
                )
        # 2) 2-segment seam: segment with closed speech + trailing narration | resumed speech.
        for pos in range(len(run) - 1):
            curr_seg, next_seg = run[pos], run[pos + 1]
            curr_span, next_span = spans[curr_seg.index - 1], spans[next_seg.index - 1]
            if not _segment_opens_direct_speech(source_text, next_span.start, next_span.end):
                continue
            curr_source = source_text[curr_span.start : curr_span.end]
            if not _has_single_trailing_post_quote_narration(curr_source):
                continue
            curr_tr = strip_inline_italics(curr_seg.translated_text).strip()
            next_tr = strip_inline_italics(next_seg.translated_text).strip()
            if _RESUMED_SPEECH_DASH_START.match(next_tr) is None or not _ends_with_sentence_punct(
                curr_tr
            ):
                continue
            if "\n" in curr_tr:
                last_line = curr_tr.splitlines()[-1].strip()
                if _starts_with_upper_cyrillic(last_line) and _ends_with_sentence_punct(last_line):
                    return (
                        f"в переводе блока {block.source_block_id} на стыке сегментов "
                        f"{curr_seg.index}–{next_seg.index} авторское предложение на новой строке "
                        f"в сегменте {curr_seg.index} склеивается с «— » следующего сегмента: "
                        "отдели авторское предложение в той же строке вводным тире «— »"
                    )
                continue
            match = _GLUED_TRAILING_NARRATION.search(curr_tr)
            if match is not None and not (
                match.group(1) == "."
                and _ABBREVIATION_BEFORE_DASH.search(curr_tr[: match.start() + 1]) is not None
            ):
                return (
                    f"в переводе блока {block.source_block_id} на стыке сегментов "
                    f"{curr_seg.index}–{next_seg.index} самостоятельное авторское предложение "
                    f"в сегменте {curr_seg.index} слиплось с репликами без вводного тире «— »: "
                    "отдели авторское предложение вводным тире «— »"
                )
    return None


def segmented_dialogue_seam_violation(
    block: BlockResultResponse,
    *,
    item: TranslationUnitItem,
    target_language: str,
) -> str | None:
    """Public narrow detector for glued post-quote narration on contiguous `TRANSLATE` segments."""
    if _language_key(target_language) != "ru":
        return None
    return _segmented_dialogue_seam_violation(block, item=item)


def _has_block_post_quote_narrative_dash(
    text: str,
    *,
    block: BlockResultResponse | None,
    item: TranslationUnitItem | None,
    source_text: str | None,
) -> bool:
    """Under strict v3: checks per segment when `block.segments` is non-empty."""
    if block is not None and block.segments and item is not None:
        spans = item.block.segment_spans
        translate_runs = _contiguous_translate_runs(block, item=item)
        for segment in sorted(block.segments, key=lambda seg: seg.index):
            if not (1 <= segment.index <= len(spans)):
                continue
            span = spans[segment.index - 1]
            seg_source = item.block.text[span.start : span.end]
            seg_translated = strip_inline_italics(segment.translated_text)
            precedes_resumed = _segment_precedes_resumed_speech_in_run(
                segment.index, translate_runs, item=item
            )
            if not (
                precedes_resumed and _has_single_trailing_post_quote_narration(seg_source)
            ) and _has_dash_before_post_quote_narration(
                seg_translated, source_text=seg_source
            ):
                return True
            stripped_tr = seg_translated.lstrip()
            after_dash = stripped_tr[1:].lstrip() if stripped_tr.startswith(("—", "–")) else ""
            if (
                segment.index > 1
                and not has_direct_speech_quotes(seg_source)
                and seg_source.lstrip()[:1].isupper()
                and stripped_tr.startswith(("—", "–"))
                and bool(after_dash[:1].isupper())
                and not precedes_resumed
            ):
                prev_span = spans[segment.index - 2]
                if (
                    has_direct_speech_quotes(item.block.text[prev_span.start : prev_span.end])
                    and _outer_unclosed_open(item.block.text, span.start) is None
                ):
                    return True
        return False
    return _has_dash_before_post_quote_narration(text, source_text=source_text)


def _has_dash_before_post_quote_narration(
    text: str, *, source_text: str | None
) -> bool:
    """Under strict v3: rejects `— ` + capitalized authorial sentence on a dash-led speech line."""
    if source_text is None or not has_direct_speech_quotes(source_text):
        return False
    quote_spans = _top_level_quote_spans(source_text)
    if not quote_spans:
        return False
    speech_segments = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith(("—", "–")):
            continue
        speech_segments += 1
        state = "speech"
        allowed_spans = [
            (span.start(), span.end())
            for span in _GUILLEMET_SPAN.finditer(line)
            if _is_allowed_embedded_quote_span(
                line, span.start(), span.end(), source_text=source_text
            )
        ]
        for match in _INLINE_SPEECH_TRANSITION.finditer(line):
            if any(start < match.start() and match.end() < end for start, end in allowed_spans):
                continue
            punct, next_char = match.group(1), match.group(2)
            if (
                punct == "."
                and _ABBREVIATION_BEFORE_DASH.search(line[: match.start() + 1]) is not None
            ):
                continue
            if state == "speech":
                if next_char.islower():
                    state = "attribution"
                elif punct in ".!?…" and next_char.isupper():
                    return True
            elif state == "attribution":
                if punct in ".!?…" and next_char.isupper():
                    state = "speech"
                    speech_segments += 1
                elif punct == "," and next_char.islower():
                    state = "speech"
    tail = source_text[quote_spans[-1][1] :]
    if tail.strip() and speech_segments > len(quote_spans):
        from linguary.application.validators.paragraphs import (
            _count_post_speech_narrative_sentences,
        )

        if _count_post_speech_narrative_sentences(source_text) > 0 and not _top_level_quote_spans(
            tail
        ):
            return True
    return False


def _count_source_direct_resumed_after_remark(source_text: str) -> int:
    """Count lowercase/comma attribution remarks in `source_text` ending right before an opening quote."""
    count = 0
    length = len(source_text)
    for pattern in (_COMMA_REMARK_CLOSE_RE, _LOWERCASE_REMARK_CLOSE_RE):
        for match in pattern.finditer(source_text):
            after_pos = match.end()
            if _outer_unclosed_open(source_text, after_pos) is not None:
                continue
            idx = after_pos
            while idx < length:
                ch = source_text[idx]
                if ch == "\n" or ch in _DIRECT_RESUMED_OPEN_QUOTES or ch == "«":
                    break
                if ch == "'" and (idx == after_pos or source_text[idx - 1].isspace()):
                    break
                if ch in ".!?…":
                    if ch == "." and idx + 1 < length and source_text[idx + 1] == ".":
                        idx += 1
                        continue
                    if (
                        ch == "."
                        and _ENGLISH_ABBREV_END_RE.search(source_text[after_pos : idx + 1])
                        is not None
                    ):
                        idx += 1
                        continue
                    if _outer_unclosed_open(source_text, idx + 1) is not None:
                        break
                    rest = source_text[idx + 1 :].lstrip()
                    if rest and (
                        rest[0] in _DIRECT_RESUMED_OPEN_QUOTES
                        or (rest[0] == "'" and has_direct_speech_quotes(rest))
                    ):
                        count += 1
                    break
                idx += 1
    return count


def _count_russian_resumed_speech_after_lowercase_attribution(text: str) -> int:
    """Count inline `[.!?…] — [А-ЯЁ]` resumed-speech transitions preceded by a lowercase attribution."""
    resumed = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        prev_end = 0
        for match in _STRAY_INLINE_DASH.finditer(line):
            if (
                line[match.start()] == "."
                and _ABBREVIATION_BEFORE_DASH.search(line[: match.start() + 1]) is not None
            ):
                continue
            segment = line[prev_end : match.start() + 1]
            if _LOWERCASE_AUTHOR_DASH.search(segment) is not None:
                resumed += 1
            prev_end = match.end()
    return resumed


def _has_newline_dash_after_lowercase_attribution(
    text: str, *, source_text: str | None
) -> bool:
    """Under strict v3: rejects `\\n— ` after a lowercase attribution when source resumes speech directly."""
    if source_text is None or "\n" in source_text:
        return False
    direct_resumed = _count_source_direct_resumed_after_remark(source_text)
    if direct_resumed == 0:
        return False
    if _count_russian_resumed_speech_after_lowercase_attribution(text) >= direct_resumed:
        return False
    lines = [raw.strip() for raw in text.splitlines() if raw.strip()]
    if len(lines) < 2:
        return False
    for prev_line, next_line in pairwise(lines):
        if not prev_line.startswith(("—", "–")) or not next_line.startswith(("—", "–")):
            continue
        if prev_line[-1] not in ".!?…":
            continue
        state = "speech"
        for match in _ATTRIBUTION_TRANSITION.finditer(prev_line):
            punct, next_char = match.group(1), match.group(2)
            if (
                punct == "."
                and _ABBREVIATION_BEFORE_DASH.search(prev_line[: match.start() + 1]) is not None
            ):
                continue
            if state == "speech":
                if next_char.islower():
                    state = "attribution"
            elif state == "attribution":
                if (punct in ".!?…" and next_char.isupper()) or (
                    punct == "," and next_char.islower()
                ):
                    state = "speech"
        if state == "attribution":
            return True
    return False


def _attribution_missing_resumed_dash(line: str, attr_start: int) -> bool:
    """Whether a spoken attribution at `attr_start` ends with `[.!?…]` followed by bare uppercase Cyrillic."""
    idx = attr_start
    length = len(line)
    while idx < length:
        ch = line[idx]
        if ch in (":", "«", "—", "–"):
            return False
        if ch in ".!?…":
            if ch == "." and idx + 1 < length and line[idx + 1] == ".":
                idx += 1
                continue
            if (
                ch == "."
                and _ABBREVIATION_BEFORE_DASH.search(line[: idx + 1]) is not None
            ):
                idx += 1
                continue
            remark = line[attr_start : idx + 1]
            if _SPOKEN_VERB_RE.search(remark) is None:
                return False
            after = line[idx + 1 :]
            if not after or not after[0].isspace():
                return False
            stripped_after = after.lstrip()
            return bool(
                stripped_after
                and ("А" <= stripped_after[0] <= "Я" or stripped_after[0] == "Ё")
            )
        idx += 1
    return False


def _has_missing_resumed_speech_dash(
    text: str, *, source_text: str | None
) -> bool:
    """Under strict v3: rejects missing `— ` before resumed speech after a spoken lowercase remark."""
    if source_text is None or "\n" in source_text:
        return False
    direct_resumed = _count_source_direct_resumed_after_remark(source_text)
    if direct_resumed == 0:
        return False
    if _count_russian_resumed_speech_after_lowercase_attribution(text) >= direct_resumed:
        return False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith(("—", "–")):
            continue
        state = "speech"
        for match in _ATTRIBUTION_TRANSITION.finditer(line):
            punct, next_char = match.group(1), match.group(2)
            if (
                punct == "."
                and _ABBREVIATION_BEFORE_DASH.search(line[: match.start() + 1]) is not None
            ):
                continue
            if state == "speech":
                if next_char.islower():
                    state = "attribution"
                    if _attribution_missing_resumed_dash(line, match.end() - 1):
                        return True
            elif state == "attribution":
                if (punct in ".!?…" and next_char.isupper()) or (
                    punct == "," and next_char.islower()
                ):
                    state = "speech"
    return False


def _is_single_unbroken_speech(source: str) -> bool:
    """Whether `source` is one continuous spoken quote without author interruption or second speaker."""
    stripped = source.strip()
    if not stripped:
        return False
    if stripped.startswith('"'):
        count = stripped.count('"')
        return (count == 2 and stripped.endswith('"')) or count == 1
    if stripped.startswith("“"):
        opens = stripped.count("“")
        closes = stripped.count("”")
        return opens == 1 and ((closes == 1 and stripped.endswith("”")) or closes == 0)
    if stripped.startswith("‘"):
        opens, closes = british_quote_counts(stripped)
        return opens == 1 and (
            (closes == 1 and british_ends_with_closing_quote(stripped)) or closes == 0
        )
    return False


def _has_guillemet_spoken_dialogue(text: str) -> bool:
    """Rule (e): detects paragraph-initial `«…»` with an explicit spoken speech verb, allowing thoughts."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("«"):
            continue
        match = _PARAGRAPH_INITIAL_GUILLEMET.match(line)
        if match is None:
            continue
        tail = match.group(1).strip()
        if _THOUGHT_VERB_START.match(tail):
            continue
        if _SPOKEN_ATTRIBUTION_START.match(tail):
            return True
    return False


__all__ = [
    "_outer_unclosed_open",
    "dialogue_violation",
    "segmented_dialogue_seam_violation",
    "verse_stanza_dialogue_violation",
]
