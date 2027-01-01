"""Validation and deterministic prompt composition for chapter illustration moments (`P3.T2`)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from linguary.application.context_builder import textual_blocks
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.document import DocumentSection
from linguary.domain.illustrations import (
    ILLUSTRATION_STYLE_INK_WATERCOLOR,
    ILLUSTRATION_STYLE_MONOCHROME_INK,
    IllustrationReasonCode,
    IllustrationValidationError,
)

if TYPE_CHECKING:
    from linguary.application.illustration_source import IllustrationSourceSnapshot

MONOCHROME_INK_DIRECTIVE = (
    "monochrome ink, clear silhouettes, separated foreground and background, "
    "moderate hatching, no color-dependent information, "
    "4:3 landscape composition, edge-to-edge or soft vignette with no black border or rectangular frame, "
    "no captions or speech bubbles"
)
INK_WATERCOLOR_DIRECTIVE = (
    "classic book illustration in fine ink linework and soft watercolor washes, "
    "clear silhouettes, separated foreground and background, restrained natural palette, "
    "4:3 landscape composition, edge-to-edge or soft vignette with no black border or rectangular frame, "
    "no captions or speech bubbles"
)
_STYLE_DIRECTIVES: Mapping[str, str] = {
    ILLUSTRATION_STYLE_MONOCHROME_INK: MONOCHROME_INK_DIRECTIVE,
    ILLUSTRATION_STYLE_INK_WATERCOLOR: INK_WATERCOLOR_DIRECTIVE,
}


def style_directive_for(style_profile: str) -> str:
    """Return the canonical English directive for a supported illustration style."""
    directive = _STYLE_DIRECTIVES.get(style_profile)
    if directive is None:
        raise IllustrationValidationError(
            IllustrationReasonCode.INVALID_REQUEST,
            f"неподдерживаемый профиль стиля: {style_profile}",
        )
    return directive
_BLOCK_ALIAS_RE = re.compile(r"^b\d+$")
_SEGMENT_ID_RE = re.compile(r"#s\d+$")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_SPEECH_BUBBLE_RE = re.compile(
    r"\b(?:speech|thought|text|comic)[\s-]+(?:balloon|bubble|box|caption)s?\b",
    re.IGNORECASE,
)
_SPEECH_BUBBLE_NEGATION_RE = re.compile(
    r"\b(?:no|without|free\s+of|never|avoid|zero|neither|nor)\b",
    re.IGNORECASE,
)
_WORD_TOKEN_RE = re.compile(r"\w+(?:['-]\w+)*")
_SPEECH_BUBBLE_CLAUSE_RE = re.compile(r"\b(?:and|but|while|where|when|yet)\b", re.IGNORECASE)
_SPEECH_BUBBLE_ARTICLE_RE = re.compile(r"\b(?:a|an)\b", re.IGNORECASE)
_SPEECH_BUBBLE_LIST_SEPARATOR_RE = re.compile(r",|\b(?:or|nor)\b", re.IGNORECASE)
_SPEECH_BUBBLE_PREDICATE_PATTERN = (
    r"(?:surround(?:s|ing|ed)?|float(?:s|ing|ed)?|hover(?:s|ing|ed)?|sit(?:s|ting)?|"
    r"appear(?:s|ing|ed)?|contain(?:s|ing|ed)?|featur(?:e[sd]?|ing)|ris(?:es?|ing)|rose|"
    r"hang(?:s|ing)?|hung|hold(?:s|ing)?|held|carr(?:y|ies|ying|ied)|emit(?:s|ting|ted)?|"
    r"depict(?:s|ing|ed)?)"
)
_SPEECH_BUBBLE_AMBIGUOUS_PREDICATE_PATTERN = r"(?:fram(?:es?|ed|ing)|show(?:s|ing|ed)?|display(?:s|ing|ed)?)"
_SPEECH_BUBBLE_PREDICATE_RE = re.compile(
    r"\b(?:surrounds?|floats?|hovers?|sits?|appears?|contains?|features?|rises?|hangs?|holds?|"
    r"carr(?:y|ies)|emits?|depicts?)\b",
    re.IGNORECASE,
)
_SPEECH_BUBBLE_TRANSITIVE_PARTICIPLE_RE = re.compile(
    r"\b(?:featuring|containing|depicting|displaying|emitting|showing)\b", re.IGNORECASE
)
_SPEECH_BUBBLE_AMBIGUOUS_PREDICATE_RE = re.compile(
    rf"\b{_SPEECH_BUBBLE_AMBIGUOUS_PREDICATE_PATTERN}\b", re.IGNORECASE
)
_SPEECH_BUBBLE_SUBJECT_PREDICATE_RE = re.compile(
    r"\s+(?:(?:is|are|was|were|can|will)\s+)?"
    rf"(?:{_SPEECH_BUBBLE_PREDICATE_PATTERN}|{_SPEECH_BUBBLE_AMBIGUOUS_PREDICATE_PATTERN})\b",
    re.IGNORECASE,
)
_MONOCHROME_COLOR_EN_RE = re.compile(
    r"\b(red|crimson|scarlet|green|emerald|blue|azure|cobalt|yellow|amber|gold|golden|"
    r"orange|purple|violet|pink|magenta|teal|turquoise|beige|brown|chestnut|auburn|"
    r"maroon|olive|khaki|indigo|cyan|lavender|burgundy|sepia|bronze|copper|cream|ochre)\b",
    re.IGNORECASE,
)
_MONOCHROME_COLOR_RU_RE = re.compile(
    r"\b(красн\w*|зелён\w*|зелен\w*|син\w*|голуб\w*|жёлт\w*|желт\w*|оранжев\w*|"
    r"фиолетов\w*|розов\w*|бежев\w*|коричнев\w*|рыж\w*|изумруд\w*|багров\w*|"
    r"бирюзов\w*|золот\w*|пурпур\w*|бордов\w*|лилов\w*|бронзов\w*|медн\w*|"
    r"кремов\w*|охр(?:а|ы|е|у|ой|ист\w*|ов\w*))\b",
    re.IGNORECASE,
)
_MONOCHROME_CHROMATIC_EN_RE = re.compile(
    r"\b(red|crimson|scarlet|green|emerald|blue|azure|cobalt|yellow|amber|gold|golden|"
    r"orange|purple|violet|pink|magenta|teal|turquoise|beige|brown|chestnut|auburn|"
    r"maroon|olive|khaki|indigo|cyan|lavender|burgundy|sepia|cream|ochre)\b",
    re.IGNORECASE,
)
_MONOCHROME_CHROMATIC_RU_RE = re.compile(
    r"\b(красн\w*|зелён\w*|зелен\w*|син\w*|голуб\w*|жёлт\w*|желт\w*|оранжев\w*|"
    r"фиолетов\w*|розов\w*|бежев\w*|коричнев\w*|рыж\w*|изумруд\w*|багров\w*|"
    r"бирюзов\w*|золот\w*|пурпур\w*|бордов\w*|лилов\w*|"
    r"кремов\w*|охр(?:а|ы|е|у|ой|ист\w*|ов\w*))\b",
    re.IGNORECASE,
)
_MONOCHROME_OBJECT_PHRASES_RE = re.compile(
    r"\b(?:ice\s+cream|whipped\s+cream|sour\s+cream|heavy\s+cream|"
    r"olive\s+(?:tree|trees|branch|branches|oil|grove|groves)|"
    r"chestnut\s+(?:tree|trees)|"
    r"orange\s+(?:tree|trees|grove|groves|juice))\b",
    re.IGNORECASE,
)
_ASSUMPTION_PLACEHOLDER_RE = re.compile(
    r"^(?:"
    r"[-–—]+|"
    r"допущени[ейя]\s+(?:нет|отсутству(?:ет|ют)|не\s+требу[ею]тся|не\s+нужн[оы])\b.*|"
    r"нет\s+(?:визуальных\s+|дополнительных\s+)?допущений\b.*|"
    r"без\s+(?:визуальных\s+|дополнительных\s+)?допущений\b.*|"
    r"нет(?:[\s.,;:!?–—-]*$|[\s]*[:–—,-]\s*.*)|"
    r"не\s+требу[ею]тся(?:[\s.,;:!?–—-]*$|[\s]*[:–—,-]\s*.*)|"
    r"отсутству(?:ет|ют)(?:[\s.,;:!?–—-]*$|[\s]*[:–—,-]\s*.*)|"
    r"no\s+(?:visual\s+|additional\s+)?assumptions?\b.*|"
    r"none(?:[\s.,;:!?–—-]*$|[\s]*[:–—,-]\s*.*|\s+(?:needed|required)\b.*)|"
    r"n/?a\.?"
    r")$",
    re.IGNORECASE,
)
_ASSUMPTION_TECHNICAL_KEY_RE = re.compile(
    r"(?:"
    r"\b(?:attire_default|palette_value|description_en|description_ru|"
    r"used_design_keys|depicted_entity_ids|compact_description_en)\b"
    r"|characters\[\]"
    r")",
    re.IGNORECASE,
)
_CLAUSE_STOPWORDS = frozenset(
    {
        "with",
        "from",
        "that",
        "this",
        "have",
        "been",
        "into",
        "over",
        "near",
        "very",
        "wear",
        "wearing",
        "made",
        "like",
    }
)
_FORM_LABEL_FAMILY_PREFIX_RE = re.compile(r"^(?:human|nonhuman)\s*:\s*", re.IGNORECASE)
_EMPTY_FORM_PREFIXES = frozenset({"human", "nonhuman", "person"})
_OPEN_KNEE_LOWER_RE = re.compile(r"\b(?:shorts|skirts?|kilts?|tunics?)\b", re.IGNORECASE)
_BARE_KNEES_CORE = r"(?:has\s+)?(?:very\s+)?(?:knobbly|knobby|bony|bare)\s+knees?"
_BARE_KNEES_LEADING_RE = re.compile(
    rf"(?:[,;]\s*|\s+(?:and|with)\s+)\b{_BARE_KNEES_CORE}\b",
    re.IGNORECASE,
)
_BARE_KNEES_START_RE = re.compile(
    rf"\b{_BARE_KNEES_CORE}\b(?:\s*[,;]\s*|\s+and\s+)?",
    re.IGNORECASE,
)
_NIGHT_DAYLIGHT_CONTRADICTION_RE = re.compile(
    r"\b(?:"
    r"overcast(?:,\s+|\s+)(?:(?!night\b|midnight\b|moon\w*\b|star\w*\b|lantern\b|candle\w*\b|lamp\w*\b|torch\w*\b|hearth\b|fire\w*\b)[\w-]+\s+){0,3}(?:clouds?|sk(?:y|ies)|light(?:ing)?)"
    r"|daylight|daytime\s+(?:light(?:ing)?|sk(?:y|ies)|sun(?:light|shine)?|glow|brightness|exterior)"
    r"|sunlight|sunlit|sunshine|sunbeams?|sun\s+rays?"
    r"|sunny(?!\s+(?:smile|grin|disposition|temperament|personality)\b)"
    r"|bright\s+morning"
    r"|(?:morning|afternoon|midday|noon(?:day)?)\s+(?:light(?:ing)?|sun(?:light|shine)?|sk(?:y|ies)|glow)"
    r"|(?:clear|bright|pale|sunny)\s+blue\s+sk(?:y|ies)"
    r")\b",
    re.IGNORECASE,
)


def has_cyrillic(text: str) -> bool:
    """Return True if the string contains any Cyrillic character."""
    return bool(_CYRILLIC_RE.search(text))


def find_daylight_contradiction_in_night_scene(text: str) -> str | None:
    """Return the first explicit daylight/overcast-day phrase contradicting a night scene, or None."""
    if not text or not text.strip():
        return None
    match = _NIGHT_DAYLIGHT_CONTRADICTION_RE.search(text)
    return match.group(0) if match is not None else None


def _is_negated_speech_bubble(clause_left: str, text: str, term_end: int) -> bool:
    tokens = list(_WORD_TOKEN_RE.finditer(clause_left))[-16:]
    if not tokens:
        return False

    window = clause_left[tokens[0].start():]
    negations = list(_SPEECH_BUBBLE_NEGATION_RE.finditer(window))
    if not negations:
        return False

    negation = negations[-1]
    negation_word = negation.group().casefold()
    tail = window[negation.end():]
    tail_word_count = len(_WORD_TOKEN_RE.findall(tail))
    if _SPEECH_BUBBLE_CLAUSE_RE.search(tail):
        return False
    if _SPEECH_BUBBLE_ARTICLE_RE.search(tail) and (
        "," in tail or tail_word_count > 3 or negation_word not in {"without", "never", "avoid"}
    ):
        return False

    # A comma may introduce a new clause with the bubble term as its subject.
    last_comma = tail.rfind(",")
    if last_comma != -1 and not _SPEECH_BUBBLE_LIST_SEPARATOR_RE.search(tail, last_comma + 1):
        if _SPEECH_BUBBLE_SUBJECT_PREDICATE_RE.match(text, term_end):
            return False

    items = _SPEECH_BUBBLE_LIST_SEPARATOR_RE.split(tail)
    if tail_word_count > 5 and len(items) == 1 and negation_word != "nor":
        return False
    for index, item in enumerate(items):
        words = list(_WORD_TOKEN_RE.finditer(item))
        if len(words) > 5 or _SPEECH_BUBBLE_PREDICATE_RE.search(item):
            return False
        # In the open item, a participle after the subject can introduce the bubble as its object.
        if (
            index == len(items) - 1
            and len(words) > 1
            and _SPEECH_BUBBLE_TRANSITIVE_PARTICIPLE_RE.search(item, words[1].start())
        ):
            return False
        # A final word like "frames" can be a noun before a list separator.
        if words and index < len(items) - 1:
            item = item[:words[-1].start()]
        if _SPEECH_BUBBLE_AMBIGUOUS_PREDICATE_RE.search(item):
            return False
    return True


def find_speech_bubble_term(text: str) -> str | None:
    """Return the first disallowed comic speech/thought bubble term in `text`, or None."""
    if not text or not text.strip():
        return None
    for match in _SPEECH_BUBBLE_RE.finditer(text):
        prefix = text[: match.start()]
        last_sep = max((prefix.rfind(sep) for sep in ".;!?:\n"), default=-1)
        clause_left = prefix[last_sep + 1 :]
        if _is_negated_speech_bubble(clause_left, text, match.end()):
            continue
        return match.group(0)
    return None


def dedupe_texts(items: Iterable[str]) -> tuple[str, ...]:
    """Deduplicate strings by whitespace/punctuation-insensitive casefolded key preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        cleaned = " ".join(str(raw).split()).strip()
        if not cleaned:
            continue
        key = cleaned.rstrip(".;, ").casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return tuple(result)


def filter_non_assumption_placeholders(items: Sequence[str]) -> tuple[str, ...]:
    """Drop empty strings, meta-placeholders, and technical schema-key leaks, then deduplicate."""
    kept: list[str] = []
    for raw in items:
        cleaned = " ".join(str(raw).split()).strip()
        if not cleaned:
            continue
        if _ASSUMPTION_PLACEHOLDER_RE.match(cleaned):
            continue
        if _ASSUMPTION_TECHNICAL_KEY_RE.search(cleaned):
            continue
        kept.append(cleaned)
    return dedupe_texts(kept)


def find_monochrome_color_word(
    text: str,
    *,
    allowed_names: Sequence[str] = (),
    strict_palette: bool = False,
) -> str | None:
    """Find the first disallowed chromatic color word in `text` for `monochrome_ink`.

    Masks full proper names from `allowed_names` case-insensitively on word boundaries and
    individual capitalized >=3-char name tokens case-sensitively so names like *Mr Brown* or
    *The Woman in Green* pass without ever permitting lowercase *brown coat* or *green dress*.
    When `strict_palette=False`, excludes metallic materials (`bronze`/`copper`) and masks
    common physical object idioms (`ice cream`, `olive tree`, `chestnut tree`, `orange tree`).
    """
    if not text or not text.strip():
        return None
    masked = text
    cleaned_names = sorted(
        {
            " ".join(str(n).split()).strip()
            for n in allowed_names
            if n is not None and str(n).strip()
        },
        key=len,
        reverse=True,
    )
    for name in cleaned_names:
        parts = name.split()
        if len(parts) < 2:
            continue
        pattern = r"(?<!\w)" + r"\s+".join(re.escape(p) for p in parts) + r"(?!\w)"
        masked = re.sub(pattern, " ", masked, flags=re.IGNORECASE)

    cap_tokens: set[str] = set()
    for name in cleaned_names:
        for tok in re.findall(r"[^\W\d_]+", name):
            if len(tok) >= 3 and tok[0].isupper():
                cap_tokens.add(tok)
    for tok in sorted(cap_tokens, key=len, reverse=True):
        variants = {tok, tok.upper()}
        pattern = r"(?<!\w)(?:" + "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True)) + r")(?!\w)"
        masked = re.sub(pattern, " ", masked)

    if not strict_palette:
        masked = _MONOCHROME_OBJECT_PHRASES_RE.sub(" ", masked)
        en_re = _MONOCHROME_CHROMATIC_EN_RE
        ru_re = _MONOCHROME_CHROMATIC_RU_RE
    else:
        en_re = _MONOCHROME_COLOR_EN_RE
        ru_re = _MONOCHROME_COLOR_RU_RE

    match = en_re.search(masked) or ru_re.search(masked)
    return match.group(0) if match is not None else None


def monochrome_fact_description(text: str) -> str:
    """Omit unsupported hues while preserving the original fact and object names."""
    if not find_monochrome_color_word(text):
        return text
    parts = re.split(f"({_MONOCHROME_OBJECT_PHRASES_RE.pattern})", text, flags=re.IGNORECASE)
    rendered = "".join(
        part if index % 2 else _MONOCHROME_CHROMATIC_EN_RE.sub("", part)
        for index, part in enumerate(parts)
    )
    rendered = re.sub(r"(?:(?<=\s)|^)-+|-+(?=\s|[,.;:)!?]|$)", "", rendered)
    return " ".join(rendered.split())


def _clause_tokens(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-z]{4,}", text.casefold())
        if tok not in _CLAUSE_STOPWORDS
    ]


def _token_matches_ref(tok: str, ref_tokens: set[str]) -> bool:
    if tok in ref_tokens:
        return True
    if len(tok) >= 4 and (f"{tok}s" in ref_tokens or f"{tok}es" in ref_tokens):
        return True
    if len(tok) >= 5:
        if tok.endswith("s") and tok[:-1] in ref_tokens:
            return True
        if tok.endswith("es") and tok[:-2] in ref_tokens:
            return True
    return False


def _clause_covered_in_text(clause: str, reference_text: str) -> bool:
    norm_clause = " ".join(clause.split()).strip().rstrip(".;").strip().casefold()
    if not norm_clause:
        return True
    norm_ref = " ".join(reference_text.split()).strip().casefold()
    left_b = r"(?<!\w)" if norm_clause[0].isalnum() else ""
    right_b = r"(?!\w)" if norm_clause[-1].isalnum() else ""
    if re.search(f"{left_b}{re.escape(norm_clause)}{right_b}", norm_ref) is not None:
        return True
    tokens = _clause_tokens(norm_clause)
    if len(tokens) < 2:
        return False
    ref_tokens = set(_clause_tokens(norm_ref))
    return all(_token_matches_ref(tok, ref_tokens) for tok in tokens)


def _appearance_reflected_in_prompt(desc_clean: str, prompt_lower: str) -> bool:
    if desc_clean.casefold() in prompt_lower:
        return True
    clauses = [" ".join(piece.split()).strip() for piece in desc_clean.split(";")]
    clauses = [c for c in clauses if c]
    if not clauses:
        return False
    return all(_clause_covered_in_text(clause, prompt_lower) for clause in clauses)


def _as_sequence(raw: Any) -> tuple[Any, ...]:
    return tuple(raw) if isinstance(raw, (list, tuple)) else ()


def _safe_optional_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


@dataclass(frozen=True, slots=True)
class IllustrationVisualPartSource:
    """Textual fact provenance backing a visual part."""

    fact_id: str
    block_id: str | None = None
    start: int | None = None
    end: int | None = None
    quote: str | None = None
    position_key: str | None = None
    source_block_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        optional = (
            ("block_id", self.block_id),
            ("start", self.start),
            ("end", self.end),
            ("quote", self.quote),
            ("position_key", self.position_key),
        )
        return {"fact_id": self.fact_id, **{k: v for k, v in optional if v is not None}}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> IllustrationVisualPartSource:
        raw_block, raw_pos = raw.get("block_id"), raw.get("position_key")
        start = _safe_optional_int(raw.get("start"))
        if start is None:
            start = _safe_optional_int(raw.get("char_start"))
        end = _safe_optional_int(raw.get("end"))
        if end is None:
            end = _safe_optional_int(raw.get("char_end"))
        raw_quote = raw.get("quote")
        return cls(
            fact_id=str(raw["fact_id"]),
            block_id=str(raw_block).strip() or None if raw_block is not None else None,
            start=start,
            end=end,
            quote=str(raw_quote) if raw_quote is not None else None,
            position_key=str(raw_pos).strip() or None if raw_pos is not None else None,
        )


@dataclass(frozen=True, slots=True)
class IllustrationAppearancePart:
    """Atomic visual part with explicit fact vs artistic-assumption provenance."""

    slots: tuple[str, ...]
    description_en: str
    origin: str
    fact_ids: tuple[str, ...] = ()
    assumption_ru: str | None = None
    sources: tuple[IllustrationVisualPartSource, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "slots": list(self.slots),
            "description_en": self.description_en,
            "origin": self.origin,
            "fact_ids": list(self.fact_ids),
            "assumption_ru": self.assumption_ru,
            "sources": [src.to_dict() for src in self.sources],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> IllustrationAppearancePart:
        raw_assumption = raw.get("assumption_ru")
        assumption_ru = (
            str(raw_assumption).strip() or None if raw_assumption is not None else None
        )
        return cls(
            slots=tuple(str(slot) for slot in _as_sequence(raw.get("slots"))),
            description_en=str(raw.get("description_en", "")),
            origin=str(raw.get("origin") or "").strip(),
            fact_ids=tuple(str(fid) for fid in _as_sequence(raw.get("fact_ids"))),
            assumption_ru=assumption_ru,
            sources=tuple(
                IllustrationVisualPartSource.from_dict(src)
                for src in _as_sequence(raw.get("sources"))
                if isinstance(src, Mapping) and src.get("fact_id") is not None
            ),
        )


@dataclass(frozen=True, slots=True)
class IllustrationAppearance:
    """Applicable character or location appearance bound to a moment."""

    entity_id: str
    name_ru: str
    description_ru: str
    description_en: str
    fact_ids: tuple[str, ...] = ()
    assumptions_ru: tuple[str, ...] = ()
    name_en: str | None = None
    form_key: str | None = None
    form_label: str | None = None
    visual_anchor_en: str | None = None
    parts: tuple[IllustrationAppearancePart, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "entity_id": self.entity_id,
            "name_ru": self.name_ru,
            "description_ru": self.description_ru,
            "description_en": self.description_en,
            "fact_ids": list(self.fact_ids),
            "assumptions_ru": list(self.assumptions_ru),
        }
        if self.name_en is not None:
            payload["name_en"] = self.name_en
        if self.form_key is not None:
            payload["form_key"] = self.form_key
        if self.form_label is not None:
            payload["form_label"] = self.form_label
        if self.visual_anchor_en is not None:
            payload["visual_anchor_en"] = self.visual_anchor_en
        if self.parts:
            payload["parts"] = [part.to_dict() for part in self.parts]
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> IllustrationAppearance:
        raw_name_en = raw.get("name_en")
        name_en = str(raw_name_en).strip() or None if raw_name_en is not None else None
        raw_form_key = raw.get("form_key")
        form_key = str(raw_form_key).strip() or None if raw_form_key is not None else None
        raw_form_label = raw.get("form_label")
        form_label = str(raw_form_label).strip() or None if raw_form_label is not None else None
        raw_anchor = raw.get("visual_anchor_en")
        visual_anchor_en = str(raw_anchor).strip() or None if raw_anchor is not None else None
        parts = tuple(
            IllustrationAppearancePart.from_dict(part)
            for part in _as_sequence(raw.get("parts"))
            if isinstance(part, Mapping)
        )
        return cls(
            entity_id=str(raw["entity_id"]),
            name_ru=str(raw["name_ru"]),
            description_ru=str(raw["description_ru"]),
            description_en=str(raw["description_en"]),
            fact_ids=tuple(str(fid) for fid in _as_sequence(raw.get("fact_ids"))),
            assumptions_ru=tuple(str(a) for a in _as_sequence(raw.get("assumptions_ru"))),
            name_en=name_en,
            form_key=form_key,
            form_label=form_label,
            visual_anchor_en=visual_anchor_en,
            parts=parts,
        )


@dataclass(frozen=True, slots=True)
class ValidatedMoment:
    """Validated chapter illustration moment ready for persistence and UI rendering."""

    id: str
    scene_id: str
    title_ru: str
    reason_ru: str
    event_ru: str
    prompt_en: str
    insert_after_block_id: str
    anchors: tuple[SourceAnchor, ...]
    character_descriptions: tuple[IllustrationAppearance, ...] = ()
    location_descriptions: tuple[IllustrationAppearance, ...] = ()
    assumptions_ru: tuple[str, ...] = ()
    caption_en: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "scene_id": self.scene_id,
            "title_ru": self.title_ru,
            "reason_ru": self.reason_ru,
            "event_ru": self.event_ru,
            "prompt_en": self.prompt_en,
            "insert_after_block_id": self.insert_after_block_id,
            "anchors": [
                {
                    "block_id": a.block_id,
                    "start": a.start,
                    "end": a.end,
                    "quote": a.quote,
                }
                for a in self.anchors
            ],
            "character_descriptions": [c.to_dict() for c in self.character_descriptions],
            "location_descriptions": [loc.to_dict() for loc in self.location_descriptions],
            "assumptions_ru": list(self.assumptions_ru),
        }
        if self.caption_en:
            payload["caption_en"] = self.caption_en
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ValidatedMoment:
        return cls(
            id=str(raw["id"]),
            scene_id=str(raw["scene_id"]),
            title_ru=str(raw["title_ru"]),
            reason_ru=str(raw["reason_ru"]),
            event_ru=str(raw["event_ru"]),
            prompt_en=str(raw["prompt_en"]),
            insert_after_block_id=str(raw["insert_after_block_id"]),
            anchors=tuple(
                SourceAnchor(
                    block_id=str(a["block_id"]),
                    start=int(a["start"]),
                    end=int(a["end"]),
                    quote=str(a["quote"]),
                )
                for a in raw.get("anchors", ())
            ),
            character_descriptions=tuple(
                IllustrationAppearance.from_dict(c) for c in raw.get("character_descriptions", ())
            ),
            location_descriptions=tuple(
                IllustrationAppearance.from_dict(loc) for loc in raw.get("location_descriptions", ())
            ),
            assumptions_ru=tuple(str(a) for a in raw.get("assumptions_ru", ())),
            caption_en=str(raw.get("caption_en") or ""),
        )


@dataclass(frozen=True, slots=True)
class ChapterIllustrationPlan:
    """Canonical accepted illustration plan for one chapter."""

    section_id: str
    generation_id: str
    style: str = ILLUSTRATION_STYLE_MONOCHROME_INK
    moments: tuple[ValidatedMoment, ...] = ()
    zero_reason_ru: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "section_id": self.section_id,
            "generation_id": self.generation_id,
            "style": self.style,
            "moments": [m.to_dict() for m in self.moments],
            "zero_reason_ru": self.zero_reason_ru,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ChapterIllustrationPlan:
        return cls(
            section_id=str(raw["section_id"]),
            generation_id=str(raw["generation_id"]),
            style=str(raw.get("style", ILLUSTRATION_STYLE_MONOCHROME_INK)),
            moments=tuple(ValidatedMoment.from_dict(m) for m in raw.get("moments", ())),
            zero_reason_ru=(
                None if raw.get("zero_reason_ru") is None else str(raw["zero_reason_ru"])
            ),
        )


def _verbatim_form_prefix(form_label: Any, *, style_profile: str) -> str | None:
    if not isinstance(form_label, str):
        return None
    cleaned = " ".join(form_label.split()).strip()
    if not cleaned:
        return None
    cleaned = _FORM_LABEL_FAMILY_PREFIX_RE.sub("", cleaned).strip(" ,;:")
    if not cleaned or has_cyrillic(cleaned):
        return None
    if style_profile == ILLUSTRATION_STYLE_MONOCHROME_INK:
        cleaned = monochrome_fact_description(cleaned).strip(" ,;:")
        cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
        cleaned = re.sub(r"\s+,", ",", cleaned).strip(" ,;:")
        if not cleaned or find_monochrome_color_word(
            cleaned, allowed_names=(), strict_palette=False,
        ):
            return None
    if cleaned.casefold() in _EMPTY_FORM_PREFIXES:
        return None
    return cleaned


def _has_covered_lower_slot(item: IllustrationAppearance | Mapping[str, Any]) -> bool:
    raw_parts = item.parts if isinstance(item, IllustrationAppearance) else _as_sequence(item.get("parts"))
    lower_descs: list[str] = []
    for part in raw_parts:
        if isinstance(part, IllustrationAppearancePart):
            slots, desc = part.slots, part.description_en
        elif isinstance(part, Mapping):
            slots = tuple(str(s) for s in _as_sequence(part.get("slots")))
            desc = str(part.get("description_en", ""))
        else:
            continue
        if "lower" in slots and desc.strip():
            lower_descs.append(desc)
    return bool(lower_descs) and not any(_OPEN_KNEE_LOWER_RE.search(desc) for desc in lower_descs)


def _strip_bare_knees_detail(text: str) -> str:
    stripped = _BARE_KNEES_LEADING_RE.sub("", text)
    stripped = _BARE_KNEES_START_RE.sub("", stripped)
    stripped = re.sub(r"\s*([,;])\s*([,;])+", r"\1 ", stripped)
    stripped = re.sub(r"\.\s*\.", ".", stripped)
    stripped = re.sub(r"\s+([,;.!?])", r"\1", stripped)
    stripped = " ".join(stripped.split()).lstrip(" ,;.")
    return stripped or text


def _rendered_appearance_description(item: IllustrationAppearance | Mapping[str, Any]) -> str:
    desc_en = (item.description_en if isinstance(item, IllustrationAppearance) else str(item.get("description_en", ""))).strip()
    if not desc_en:
        return desc_en
    if _has_covered_lower_slot(item):
        return _strip_bare_knees_detail(desc_en)
    return desc_en


def compose_monochrome_prompt(
    scene_composition_en: str,
    appearances: Sequence[IllustrationAppearance | Mapping[str, Any]],
    style_profile: str = ILLUSTRATION_STYLE_MONOCHROME_INK,
    *,
    verbatim_appearances: bool = False,
) -> str:
    """Deterministically compose the final English prompt for the selected style profile.

    Always embeds the actual textual `description_en` of every applicable appearance
    (IDs alone are never accepted) plus the canonical style directive.
    """
    comp = " ".join(scene_composition_en.split()).strip()
    if not comp:
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            "scene_composition_en не может быть пустым",
        )
    comp = re.sub(r"\.{2,}$", ".", comp)
    if comp[-1] not in ".!?":
        comp = f"{comp}."
    directive = style_directive_for(style_profile)

    appearance_lines: list[str] = []
    for index, item in enumerate(appearances, start=1):
        if isinstance(item, IllustrationAppearance):
            raw_name = item.name_en if item.name_en is not None else item.name_ru
            raw_form_label = item.form_label
        else:
            raw_name = item.get("name_en") or item.get("name_ru", "")
            raw_form_label = item.get("form_label")
        desc_en = _rendered_appearance_description(item)
        name = str(raw_name).strip()
        if verbatim_appearances:
            if not desc_en:
                raise IllustrationValidationError(
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID, "пустое обязательное описание",
                )
            form_prefix = _verbatim_form_prefix(raw_form_label, style_profile=style_profile)
            subject_label = f"Subject {index} ({form_prefix})" if form_prefix else f"Subject {index}"
            if desc_en[-1] not in ".!?":
                desc_en += "."
            appearance_lines.append(f"{subject_label}: {desc_en}")
            continue
        desc_clean = " ".join(desc_en.split()).strip()
        if not desc_clean:
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                "применимый образ обязан содержать непустое description_en",
            )
        clauses = [
            " ".join(piece.split()).strip().rstrip(".;").strip()
            for piece in desc_clean.split(";")
        ]
        clauses = [c for c in clauses if c]
        if not clauses:
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                "применимый образ обязан содержать непустое description_en",
            )
        remaining_clauses = [c for c in clauses if not _clause_covered_in_text(c, comp)]
        if remaining_clauses:
            rem_text = "; ".join(remaining_clauses)
            if name and not has_cyrillic(name):
                line = f"{name}: {rem_text}"
            else:
                line = rem_text
            cleaned_line = line.strip().rstrip(".;").strip()
            if cleaned_line:
                appearance_lines.append(cleaned_line)

    parts = [comp]
    if appearance_lines:
        details = " ".join(appearance_lines) if verbatim_appearances else "; ".join(appearance_lines) + "."
        parts.append("Visual details: " + details)
    parts.append(f"Style: {directive}.")
    return " ".join(parts)


compose_illustration_prompt = compose_monochrome_prompt


def resolve_insert_after_block_id(
    requested_block_id: str | None,
    *,
    anchors: Sequence[SourceAnchor],
    scene_end_block_id: str,
    section: DocumentSection,
) -> str:
    """Resolve and validate `insert_after_block_id` strictly within `[last_evidence, scene_end]`."""
    ordered_textual = textual_blocks(section)
    pos_by_id = {b.id: idx for idx, b in enumerate(ordered_textual)}
    if not anchors:
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            "момент обязан содержать хотя бы одну опору",
        )
    for anchor in anchors:
        if anchor.block_id not in pos_by_id:
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"опора ссылается на блок вне текстовых блоков главы: {anchor.block_id}",
            )

    last_evidence_pos = max(pos_by_id[a.block_id] for a in anchors)
    last_evidence_block_id = ordered_textual[last_evidence_pos].id

    if requested_block_id is None or not requested_block_id.strip():
        return last_evidence_block_id

    candidate = requested_block_id.strip()
    if _SEGMENT_ID_RE.search(candidate):
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            f"insert_after_block_id не может указывать на учебный сегмент: {candidate}",
        )
    if candidate not in pos_by_id:
        if _BLOCK_ALIAS_RE.match(candidate):
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"insert_after_block_id не может использовать локальный псевдоним блока: {candidate}",
            )
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            f"insert_after_block_id вне текстовых блоков главы: {candidate}",
        )

    scene_end_pos = pos_by_id.get(scene_end_block_id, len(ordered_textual) - 1)
    cand_pos = pos_by_id[candidate]
    if not (last_evidence_pos <= cand_pos <= scene_end_pos):
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            "insert_after_block_id должен лежать в диапазоне [last_evidence_block, scene.end_block_id]",
        )
    return candidate


def validate_moment(
    moment: ValidatedMoment | Mapping[str, Any],
    *,
    snapshot: IllustrationSourceSnapshot,
    section: DocumentSection,
    scene_start_block_id: str,
    scene_end_block_id: str,
    registry: Mapping[str, Mapping[str, Any]],
    event_position_key: str,
    anchored_appearances: bool = False,
    style_profile: str = ILLUSTRATION_STYLE_MONOCHROME_INK,
    allowed_names: Sequence[str] = (),
) -> ValidatedMoment:
    """Strictly validate an assembled chapter moment before atomic acceptance (`P3.T2`)."""
    parsed = moment if isinstance(moment, ValidatedMoment) else ValidatedMoment.from_dict(moment)
    if not parsed.id.strip() or not parsed.title_ru.strip() or not parsed.reason_ru.strip():
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            "момент должен содержать непустые id, title_ru и reason_ru",
        )
    if not parsed.event_ru.strip() or not parsed.prompt_en.strip():
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            "момент должен содержать непустые event_ru и prompt_en",
        )

    # Verify scene belongs to this chapter in snapshot (if chapter has explicit NARRATIVE scenes).
    entry = next((e for e in snapshot.entries if e.section_id == section.id), None)
    if entry is None or entry.skipped:
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            f"глава {section.id} не входит в иллюстрируемый состав книги",
        )
    if entry.scenes:
        known_scene_ids = {s.id for s in entry.scenes} | {
            f"{section.id}:scene:{idx}" for idx in range(len(entry.scenes))
        }
        if parsed.scene_id not in known_scene_ids:
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"сцена {parsed.scene_id} не принадлежит главе {section.id}",
            )

    ordered_textual = textual_blocks(section)
    textual_by_id = {b.id: b.text for b in ordered_textual}
    pos_by_id = {b.id: idx for idx, b in enumerate(ordered_textual)}
    scene_start_pos = pos_by_id.get(scene_start_block_id, 0)
    scene_end_pos = pos_by_id.get(scene_end_block_id, len(ordered_textual) - 1)

    if not parsed.anchors:
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            "момент обязан содержать проверенные опоры",
        )

    for anchor in parsed.anchors:
        if _SEGMENT_ID_RE.search(anchor.block_id):
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"опора ссылается на учебный сегмент: {anchor.block_id}",
            )
        if anchor.block_id not in textual_by_id:
            if _BLOCK_ALIAS_RE.match(anchor.block_id):
                raise IllustrationValidationError(
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                    f"опора использует локальный псевдоним блока {anchor.block_id}",
                )
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"опора ссылается на чужой или нетекстовый блок {anchor.block_id}",
            )
        try:
            anchor.validate(textual_by_id)
        except Exception as err:
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"некорректная опора блока {anchor.block_id}: {err}",
            ) from err
        apos = pos_by_id[anchor.block_id]
        if not (scene_start_pos <= apos <= scene_end_pos):
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"опора {anchor.block_id} выходит за границы сцены",
            )

    resolved_insert = resolve_insert_after_block_id(
        parsed.insert_after_block_id,
        anchors=parsed.anchors,
        scene_end_block_id=scene_end_block_id,
        section=section,
    )

    directive = style_directive_for(style_profile)
    if directive not in parsed.prompt_en:
        raise IllustrationValidationError(
            IllustrationReasonCode.MODEL_OUTPUT_INVALID,
            f"prompt_en должен содержать канонический блок требований профиля {style_profile}",
        )

    all_appearances = (*parsed.character_descriptions, *parsed.location_descriptions)
    if style_profile == ILLUSTRATION_STYLE_MONOCHROME_INK:
        mask_names = [
            *allowed_names,
            *(n for app in all_appearances for n in (app.name_en, app.name_ru) if n),
        ]
        color_word = find_monochrome_color_word(
            parsed.prompt_en,
            allowed_names=mask_names,
            strict_palette=False,
        )
        if color_word is not None:
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"prompt_en в стиле monochrome_ink не должен содержать хроматический цвет ({color_word})",
            )
    prompt_lower = parsed.prompt_en.casefold()
    for app in all_appearances:
        rendered_desc = _rendered_appearance_description(app)
        desc_clean = " ".join(rendered_desc.split()).strip()
        if not desc_clean:
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"у образа {app.entity_id} отсутствует description_en",
            )
        reflected = (
            rendered_desc in parsed.prompt_en if anchored_appearances
            else _appearance_reflected_in_prompt(desc_clean, prompt_lower)
        )
        if not reflected:
            raise IllustrationValidationError(
                IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                f"prompt_en не содержит текстовое описание образа {app.entity_id} (одних ID недостаточно)",
            )
        for fid in app.fact_ids:
            fact = registry.get(fid)
            if fact is None:
                raise IllustrationValidationError(
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                    f"неизвестный fact_id {fid} в образе {app.entity_id}",
                )
            fpos = str(fact.get("position_key", ""))
            is_back = not anchored_appearances and bool(fact.get("is_back_applicable", False))
            if fpos > event_position_key and not is_back:
                raise IllustrationValidationError(
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID,
                    f"спойлерный будущий факт {fid} ({fpos} > {event_position_key}) запрещён",
                )

    return ValidatedMoment(
        id=parsed.id,
        scene_id=parsed.scene_id,
        title_ru=parsed.title_ru,
        reason_ru=parsed.reason_ru,
        event_ru=parsed.event_ru,
        prompt_en=parsed.prompt_en,
        insert_after_block_id=resolved_insert,
        anchors=parsed.anchors,
        character_descriptions=parsed.character_descriptions,
        location_descriptions=parsed.location_descriptions,
        assumptions_ru=parsed.assumptions_ru,
        caption_en=parsed.caption_en,
    )


__all__ = [
    "INK_WATERCOLOR_DIRECTIVE",
    "MONOCHROME_INK_DIRECTIVE",
    "ChapterIllustrationPlan",
    "IllustrationAppearance",
    "IllustrationAppearancePart",
    "IllustrationVisualPartSource",
    "ValidatedMoment",
    "compose_illustration_prompt",
    "compose_monochrome_prompt",
    "dedupe_texts",
    "filter_non_assumption_placeholders",
    "find_daylight_contradiction_in_night_scene",
    "find_monochrome_color_word",
    "find_speech_bubble_term",
    "has_cyrillic",
    "resolve_insert_after_block_id",
    "style_directive_for",
    "validate_moment",
]
