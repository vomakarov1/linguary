"""Bounded reusable book-wide illustration registry builder (`ALG-02` + `ALG-04`)."""

from __future__ import annotations

import asyncio
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import asdict, dataclass, replace
from typing import Any
from uuid import uuid4

from linguary.application.context_builder import source_text_for_model, textual_blocks
from linguary.application.illustration_anchors import (
    canonical_occurrences,
    occurrence_key,
    resolve_text_evidence,
    text_evidence_repair_reason,
)
from linguary.application.illustration_context import (
    IllustrationContext,
    _collect_book_glossary_terms_ru,
    closed_traits_for_kind,
    collect_book_glossary_entries,
    compact_safe_detail,
    decode_wire_id_aliases,
    encode_wire_id_aliases,
    fit_glossary_terms_to_wire_budget,
    is_context_limit_error,
    is_incompatible_route_error,
    is_transient_error,
    is_truncated_error,
    normalize_name_token,
    pack_items_by_wire_budget,
    resolve_quote_anchor,
)
from linguary.application.illustration_dto import (
    IllustrationAliasResponse,
    IllustrationDesignBatchV2Response,
    IllustrationDesignResponse,
    IllustrationDesignV2Response,
    IllustrationExtractResponse,
    IllustrationExtractV2Response,
    IllustrationFactV2DTO,
    IllustrationMentionV2DTO,
    IllustrationVisualPartDTO,
    VisualSlot,
)
from linguary.application.illustration_source import (
    IllustrationSource,
    IllustrationSourceSnapshot,
    SectionManifestEntry,
)
from linguary.application.illustration_validation import (
    find_monochrome_color_word,
    has_cyrillic,
)
from linguary.application.illustrations import (
    dispatch_scope_task,
    finalize_generation_state_in_tx,
    revoke_active_in_transaction,
    stop_unsupported_generation_in_tx,
)
from linguary.application.llm_rejections import finalize_response, record_rejection
from linguary.application.ports.illustrations import IllustrationRuntimePort, RequestWireSizer
from linguary.application.ports.llm import (
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMResponseKind,
)
from linguary.application.ports.persistence import UnitOfWork
from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
from linguary.application.retry_policy import ResultValidationError, RetryPolicy
from linguary.domain import (
    BlockType,
    DocumentBlock,
    DocumentSection,
    ErrorType,
    ProcessingTask,
    TaskError,
    TaskType,
    glossary_key,
)
from linguary.domain.book_conditions import thaw
from linguary.domain.content_plan import canonical_sha
from linguary.domain.illustration_appearance import (
    BASIC_CLOTHING_SLOTS,
    FORM_KEY_RULES_VERSION,
    LEGACY_HUMAN_FORM_KEY,
    TIME_JUMP_FORM_KEY,
    FormFamily,
    build_form_key,
    compose_visual_anchor_en,
    is_underfootwear_only,
)
from linguary.domain.illustrations import (
    ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
    ILLUSTRATION_POLICY_VERSION,
    ILLUSTRATION_STYLE_MONOCHROME_INK,
    TIMELESS_POSITION_KEY,
    IllustrationAttemptState,
    IllustrationError,
    IllustrationGeneration,
    IllustrationGenerationState,
    IllustrationLimitError,
    IllustrationOwnershipError,
    IllustrationPolicy,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationScope,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettingsRevision,
    RegistryItem,
    format_position_key,
)
from linguary.domain.llm_log import LLMCallStage

_HONORIFICS = frozenset(
    {
        "mr",
        "mrs",
        "miss",
        "ms",
        "dr",
        "prof",
        "professor",
        "sir",
        "lady",
        "lord",
        "captain",
        "capt",
        "uncle",
        "aunt",
        "king",
        "queen",
        "prince",
        "princess",
        "father",
        "mother",
        "brother",
        "sister",
        "st",
        "saint",
        "master",
        "madam",
        "madame",
        "monsieur",
        "господин",
        "госпожа",
        "мистер",
        "миссис",
        "мисс",
        "доктор",
        "профессор",
        "сэр",
        "леди",
        "лорд",
        "капитан",
        "дядя",
        "тётя",
        "тетя",
    }
)
_BLOCKING_STOPWORDS = frozenset(
    {
        "the",
        "of",
        "and",
        "in",
        "at",
        "on",
        "to",
        "a",
        "an",
        "de",
        "la",
        "le",
        "son",
        "daughter",
        "mother",
        "father",
        "brother",
        "sister",
        "wife",
        "husband",
        "man",
        "woman",
        "boy",
        "girl",
        "child",
        "baby",
        "person",
        "people",
        "house",
        "room",
        "street",
        "road",
        "door",
        "building",
        "place",
        "сын",
        "дочь",
        "мать",
        "отец",
        "брат",
        "сестра",
        "жена",
        "муж",
        "мужчина",
        "женщина",
        "мальчик",
        "девочка",
        "ребёнок",
        "ребенок",
        "человек",
        "дом",
        "комната",
        "улица",
        "дорога",
        "дверь",
        "здание",
        "место",
    }
)
_VISUAL_SLOT_ORDER: tuple[VisualSlot, ...] = (
    "silhouette", "hair", "face", "upper", "lower", "footwear", "headwear", "accessory", "mark", "surface",
)
_EXTRACT_RULES_VERSION = 5
_DESIGN_CARD_RULES_VERSION = 3
_DESIGN_BATCH_MAX_CARDS = 8
_DESIGN_REUSE_HISTORY_LIMIT = 10
_QUOTED_SPEECH_RE = re.compile(
    r'"[^"]*"|“[^”]*”|«[^»]*»|‘(?:[^’]|(?<=\w)’(?=\w))*’|(?<!\w)\'(?:[^\']|(?<=\w)\'(?=\w))*\'(?!\w)'
)
_TIME_JUMP_WORDS: Mapping[str, int] = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "a couple of": 2, "a few": 3, "several": 4, "many": 5,
}
_TIME_JUMP_RE = re.compile(
    rf"\b(?:(?P<num>{'|'.join(k.replace(' ', r'\s+') for k in _TIME_JUMP_WORDS)}|[2-9]|[1-9]\d+)\s+(?P<unit>years|decades)"
    r"|(?P<bare>years|a\s+decade|decades))\s+(?P<verb>(?:had\s+|have\s+)?(?:passed|elapsed)|went\s+by|had\s+gone\s+by|later)\b(?!\s+than\b)",
    re.IGNORECASE,
)
_TIME_JUMP_CLASS_RE = re.compile(
    r"\b(?:time[\s_-]*(?:jump|skip|leap|lapse|pass\w*)|years?\s+(?:later|passed)|aged?\s+unknown|unknown\s+age)\b",
    re.IGNORECASE,
)
_BIO_OR_LORE_JUMP_RE = re.compile(
    r"\b(?:born\s+in|(?:1[0-9]|20)\d{2})\b"
    r"|\bsince\s+(?:anyone|no\s+one|nobody)\b"
    r"|\bsince\b[^.!?]{0,60}\b(?:built|founded|constructed|erected)\b",
    re.IGNORECASE,
)
_PROLEPSIS_MODAL_RE = re.compile(r"\b(?:would|might|could)\b", re.IGNORECASE)


def _is_time_jump_form(form: Mapping[str, Any]) -> bool:
    if form.get("family") is not None or form.get("age_band") is not None:
        return False
    if form.get("form_key") == TIME_JUMP_FORM_KEY:
        return True
    if _TIME_JUMP_CLASS_RE.search(str(form.get("form_class_en") or "")):
        return True
    src = form.get("source")
    return isinstance(src, Mapping) and bool(_TIME_JUMP_RE.search(str(src.get("quote") or "")))


def _find_confirmed_time_jumps(document: Any, snapshot: IllustrationSourceSnapshot) -> tuple[tuple[int, int, int, int], ...]:
    """Detect unambiguous forward multi-year narrative time jumps at chapter/scene openings outside dialogue."""
    if document is None:
        return ()
    entry_by_sec = {e.section_id: e for e in snapshot.entries if not e.skipped}
    jumps: list[tuple[int, int, int, int]] = []
    for section in document.ordered_sections:
        if (entry := entry_by_sec.get(section.id)) is None:
            continue
        blocks = textual_blocks(section)
        pos_by_id = {b.id: idx for idx, b in enumerate(blocks)}
        non_heading_indices = [i for i, b in enumerate(blocks) if b.type != BlockType.HEADING]
        opening_indices = set(non_heading_indices[:2])
        for scene in entry.scenes:
            start_idx = pos_by_id.get(scene.start_block_id)
            if start_idx is None:
                continue
            end_idx = pos_by_id.get(scene.end_block_id, len(blocks) - 1)
            for idx in range(start_idx, end_idx + 1):
                if blocks[idx].type != BlockType.HEADING:
                    opening_indices.add(idx)
                    break
        for blk_order, blk in enumerate(blocks):
            if blk_order not in opening_indices:
                continue
            masked = _QUOTED_SPEECH_RE.sub(lambda m: " " * (m.end() - m.start()), source_text_for_model(blk))
            for m in _TIME_JUMP_RE.finditer(masked):
                sent_lo = max(masked.rfind(".", 0, m.start()), masked.rfind("!", 0, m.start()), masked.rfind("?", 0, m.start())) + 1
                tail = re.split(r"[.!?]", masked[m.end() :], maxsplit=1)[0]
                sentence = masked[sent_lo : m.end()] + tail
                if _BIO_OR_LORE_JUMP_RE.search(sentence):
                    continue
                if m.group("verb").casefold() == "later" and _PROLEPSIS_MODAL_RE.search(tail[:90]):
                    continue
                unit = (m.group("unit") or m.group("bare") or "").casefold()
                raw_num = m.group("num")
                qty = (int(norm) if (norm := " ".join(raw_num.casefold().split())).isdigit() else _TIME_JUMP_WORDS.get(norm, 2)) if raw_num else (2 if unit == "decades" else (1 if "decade" in unit else 5))
                jumps.append((entry.order, blk_order, m.start(), qty * (10 if "decade" in unit else 1)))
    return tuple(jumps)


_NONHUMAN_FORM_MODIFIERS = frozenset(
    "black white grey gray silver brown tan tawny beige cream buff fawn chestnut auburn ginger "
    "orange red reddish russet copper golden gold yellow amber sandy blond blonde pale dark "
    "light bright dull muted snowy ivory ebony jet charcoal ash slate green emerald olive blue "
    "indigo violet purple pink tabby striped spotted speckled mottled dappled brindle brindled "
    "calico tortoiseshell pied piebald patchy patched banded ringed flecked streaked marbled "
    "grizzled tuxedo fluffy shaggy sleek scruffy furry feathered scaly tiny small little "
    "miniature short compact slender slim thin lean skinny scrawny gaunt medium big large tall "
    "long huge giant gigantic enormous massive heavy stout plump fat chubby broad thick stocky "
    "sturdy bulky burly slight young juvenile baby infant newborn adult grown mature old aged "
    "elderly ancient".split()
)
_LEADING_ARTICLES = frozenset({"a", "an", "the"})
_HUMAN_EXACT_FORM_LABELS = frozenset({
    "giant", "boy", "girl", "man", "woman", "adult", "child", "adolescent", "elderly", "stranger",
})


def _normalize_exact_human_form_family(family: FormFamily | None, form_class_en: str) -> FormFamily | None:
    norm = normalize_name_token(form_class_en)
    tokens = norm.split()
    if len(tokens) == 2 and tokens[0] in _LEADING_ARTICLES:
        norm = tokens[1]
    if norm in _HUMAN_EXACT_FORM_LABELS:
        return "human"
    return family


def _nonhuman_class_tokens(form_class_en: str) -> tuple[str, ...]:
    toks = tuple(re.sub(r"[^\w\s-]+", " ", form_class_en.casefold()).split())
    return toks[1:] if len(toks) > 1 and toks[0] in _LEADING_ARTICLES else toks


def _consolidate_nonhuman_forms(
    ordered: Sequence[tuple[str | None, Mapping[str, Any]]], *, preserve_custom_keys: bool,
) -> tuple[dict[tuple[str, ...], tuple[str, str]], set[str]]:
    """Map refined+base nonhuman forms within one entity to a shared base key & richest class."""
    by_toks: dict[tuple[str, ...], list[tuple[str, str, str]]] = defaultdict(list)
    for _, raw in ordered:
        if raw.get("family") == "nonhuman" and (rc := str(raw.get("form_class_en") or "").strip()) and (toks := _nonhuman_class_tokens(rc)):
            by_toks[toks].append((rc, str(raw["form_key"]), str(raw["known_at_position_key"])))
    if len(by_toks) < 2 and not any(len({rk for _, rk, _ in v}) > 1 for v in by_toks.values()):
        return {}, set()
    groups: dict[tuple[str, ...], list[tuple[str, ...]]] = defaultdict(list)
    for toks in by_toks:
        bases = [
            c for c in by_toks
            if len(c) < len(toks) and toks[-len(c) :] == c
            and all((p := [s for s in t.split("-") if s]) and all(s in _NONHUMAN_FORM_MODIFIERS for s in p) for t in toks[: -len(c)])
        ]
        groups[min(bases, key=lambda c: (len(c), c)) if bases else toks].append(toks)
    canon, remapped = {}, set()
    for root, members in groups.items():
        items = [(toks, rc, rk, pos) for toks in members for rc, rk, pos in by_toks[toks]]
        if len(members) == 1 and len({rk for _, _, rk, _ in items}) <= 1:
            continue
        base_key = min(by_toks[root], key=lambda it: (it[0].casefold().split()[0] in _LEADING_ARTICLES, it[2], it[1]))[1]
        target_key = base_key if preserve_custom_keys else build_form_key("nonhuman", " ".join(root), None)
        best_toks, best_raw, _, _ = min(items, key=lambda it: (-len(it[0]), it[1].casefold().split()[0] in _LEADING_ARTICLES, -len(it[1]), it[3], it[1].casefold()))
        best_class = re.sub(r"^(?:a|an|the)\s+", "", best_raw, flags=re.IGNORECASE).strip() or " ".join(best_toks)
        for toks in members:
            canon[toks] = (target_key, best_class)
        remapped.update(rk for _, _, rk, _ in items if rk != target_key)
    return canon, remapped


def _canonicalize_form_timeline(
    entries: Sequence[tuple[str | None, Mapping[str, Any]]],
    time_jumps: Sequence[tuple[int, int, int, int]] = (),
    *,
    preserve_custom_keys: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str | None], dict[str, set[str]], dict[str, dict[str, Any]], set[str]]:
    """Normalize chronological form_keys across mentions/forms, inject time-jump barriers, and collect card forms."""
    ordered: list[tuple[str | None, dict[str, Any]]] = []
    remapped_human_exact: set[str] = set()
    for mk, raw in sorted(entries, key=lambda i: (str(i[1]["known_at_position_key"]), i[0] or "")):
        entry = dict(raw)
        if entry.get("family") == "nonhuman":
            form_class = str(entry.get("form_class_en") or "")
            if _normalize_exact_human_form_family("nonhuman", form_class) == "human":
                old_raw_key = str(entry["form_key"])
                new_raw_key = build_form_key("human", form_class or "human", entry.get("age_band"))
                entry["family"] = "human"
                entry["form_key"] = new_raw_key
                if old_raw_key != new_raw_key:
                    remapped_human_exact.add(old_raw_key)
        ordered.append((mk, entry))
    ages_by_key: dict[str, set[str]] = defaultdict(set)
    for _, raw in ordered:
        if raw.get("family") == "human" and raw.get("age_band") is not None:
            ages_by_key[str(raw["form_key"])].add(str(raw["age_band"]))
    colliding = {k for k, ages in ages_by_key.items() if len(ages) > 1}
    nonhuman_canon, remapped_nonhuman = _consolidate_nonhuman_forms(ordered, preserve_custom_keys=preserve_custom_keys)
    normalized: list[dict[str, Any]] = []
    mention_keys: dict[str, str | None] = {}
    keys_at_pos: dict[str, set[str]] = defaultdict(set)
    card_forms: dict[str, dict[str, Any]] = {}
    active_age: str | None = None
    active_key: str | None = None
    ageless_human_key: str | None = None
    last_pos: str | None = None
    barrier_active = False
    valid_positions = {
        str(raw["known_at_position_key"])
        for _, raw in ordered
        if raw.get("family") is not None
    }
    has_valid_form = False
    last_injected_jump_block: str | None = None

    def _min_jump_years(age: str | None) -> int | None:
        return 2 if age == "infant" else (5 if age in {"child", "adolescent"} else None)

    def _maybe_jump(before_pos: str) -> None:
        nonlocal active_age, active_key, ageless_human_key, last_pos, barrier_active, last_injected_jump_block
        min_yrs = _min_jump_years(active_age)
        if min_yrs is None or last_pos is None:
            return
        for j_sec, j_blk, j_char, j_years in time_jumps:
            j_pos = format_position_key(j_sec, j_blk, j_char)
            if j_years >= min_yrs and last_pos < j_pos <= before_pos:
                normalized.append({
                    "form_key": TIME_JUMP_FORM_KEY,
                    "family": None,
                    "form_class_en": "time jump",
                    "age_band": None,
                    "known_at_position_key": j_pos,
                    "delta_years": j_years,
                })
                keys_at_pos[j_pos]
                active_age = active_key = ageless_human_key = last_pos = None
                barrier_active = True
                last_injected_jump_block = f"{j_sec:06d}:{j_blk:06d}:"
                return

    for mk, raw in ordered:
        pos, family, raw_key = str(raw["known_at_position_key"]), raw.get("family"), str(raw["form_key"])
        _maybe_jump(pos)
        form = dict(raw)
        if family is None:
            if _is_time_jump_form(form):
                if active_age == "adult":
                    if mk is not None:
                        mention_keys[mk] = active_key
                    continue
                if (
                    last_injected_jump_block is not None
                    and pos.startswith(last_injected_jump_block)
                    and form.get("delta_years") is None
                ):
                    if mk is not None:
                        mention_keys[mk] = None
                    continue
                if form.get("delta_years") is None and last_pos is not None:
                    min_yrs = _min_jump_years(active_age)
                    if min_yrs is not None:
                        for j_sec, j_blk, j_char, j_years in time_jumps:
                            j_block = f"{j_sec:06d}:{j_blk:06d}:"
                            j_pos = format_position_key(j_sec, j_blk, j_char)
                            if pos.startswith(j_block) and j_years >= min_yrs and last_pos < j_pos:
                                form["delta_years"] = j_years
                                last_injected_jump_block = j_block
                                break
                form["form_key"] = TIME_JUMP_FORM_KEY
                active_age = active_key = ageless_human_key = last_pos = None
                barrier_active = True
            elif has_valid_form or pos in valid_positions:
                if mk is not None:
                    mention_keys[mk] = None
                continue
            keys_at_pos[pos]
            if mk is not None:
                mention_keys[mk] = None
            normalized.append(form)
            continue
        has_valid_form = True
        last_injected_jump_block = None
        if family == "human":
            age = form.get("age_band")
            if age is not None:
                if active_age is None and not barrier_active and ageless_human_key is not None:
                    eff_key = ageless_human_key
                elif preserve_custom_keys and raw_key != LEGACY_HUMAN_FORM_KEY and raw_key not in colliding:
                    eff_key = raw_key
                else:
                    eff_key = build_form_key("human", str(form.get("form_class_en") or "human"), age)
                form["form_key"], active_age, active_key, last_pos, barrier_active = eff_key, age, eff_key, pos, False
                ageless_human_key = None
                card_forms.setdefault(eff_key, form)
                keys_at_pos[pos].add(eff_key)
            elif active_age is not None and active_key is not None:
                form["form_key"], last_pos = active_key, pos
                keys_at_pos[pos].add(active_key)
            else:
                eff_key = raw_key if preserve_custom_keys else build_form_key("human", str(form.get("form_class_en") or "human"), None)
                form["form_key"] = eff_key
                keys_at_pos[pos]
                if not barrier_active:
                    card_forms.setdefault(eff_key, form)
                    keys_at_pos[pos].add(eff_key)
                    ageless_human_key = eff_key
        else:
            eff_key = raw_key
            if (canon_nh := nonhuman_canon.get(_nonhuman_class_tokens(str(form.get("form_class_en") or "")))) is not None:
                eff_key, form["form_class_en"] = canon_nh
                form["form_key"] = eff_key
            card_forms.setdefault(eff_key, form)
            keys_at_pos[pos].add(eff_key)
        if mk is not None:
            mention_keys[mk] = str(form["form_key"])
        normalized.append(form)
    _maybe_jump("999999:999999:99999999")
    return normalized, mention_keys, keys_at_pos, card_forms, colliding | remapped_nonhuman | remapped_human_exact
_VALID_VISUAL_SLOTS: Mapping[str, VisualSlot] = {slot: slot for slot in _VISUAL_SLOT_ORDER}
_CARD_NEUTRAL_COLOR_TOKENS = frozenset({"black", "white", "grey", "gray", "silver"})
_CARD_EXTRA_GENERIC_TOKENS = frozenset(
    "boys girls men women children babies giants infant toddler kid youth adult stranger figure "
    "wizard witch keeper cat owl dog huge elderly tabby striped spotted bearded bald pale plump "
    "skinny slender with from who "
    "великан великаны гигант гиганты мальчики мальчишка девочки мужчины женщины дети малыш младенец "
    "юноша девушка старик старуха незнакомец незнакомка волшебник волшебница ведьма хранитель "
    "люди кот кошка сова старый старая молодой молодая маленький маленькая большой большая "
    "высокий высокая низкий низкая худой худая толстый толстая огромный огромная "
    "полосатый полосатая бородатый лысый бледный пухлый рыжий рыжая седой седая юный юная "
    "из в на с у к от по и или".split()
)
_MAX_EXTRACT_TARGET_BYTES = 12_288
_MAX_EXTRACT_BLOCKS_PER_PAGE = 16
_MAX_EXTRACT_SCENE_UNITS_PER_PAGE = 2
_MAX_EXTRACT_BLOCK_UNITS_PER_PAGE = 16
_MAX_V2_EXTRACT_BLOCKS_PER_PAGE = 128
_MAX_V2_EXTRACT_SCENE_UNITS_PER_PAGE = 24
_MAX_V2_EXTRACT_BLOCK_UNITS_PER_PAGE = 128


def _pack_extract_section_units(
    section_units: Sequence[dict[str, Any]],
    *,
    build_request: Callable[[Sequence[dict[str, Any]]], LLMRequest[Any]],
    sizer: RequestWireSizer,
    target_bytes: int,
    max_units: int,
    max_blocks: int,
) -> tuple[tuple[dict[str, Any], ...], ...]:
    """Pack one section's extract units respecting byte, unit, and block caps."""
    if not section_units:
        return ()
    pages: list[tuple[dict[str, Any], ...]] = []
    current: list[dict[str, Any]] = []
    current_blocks = 0
    for unit in section_units:
        u_blocks = len(unit.get("blocks", ()))
        if current:
            can_append = (
                len(current) < max_units
                and current_blocks + u_blocks <= max_blocks
                and sizer.measure(build_request([*current, unit])).size_bytes <= target_bytes
            )
            if can_append:
                current.append(unit)
                current_blocks += u_blocks
                continue
            pages.append(tuple(current))
            current = []
            current_blocks = 0
        if (
            max_units <= 1
            or u_blocks >= max_blocks
            or sizer.measure(build_request([unit])).size_bytes > target_bytes
        ):
            pages.append((unit,))
        else:
            current = [unit]
            current_blocks = u_blocks
    if current:
        pages.append(tuple(current))
    return tuple(pages)


def _default_id() -> str:
    return str(uuid4())


def _strip_honorifics(normalized: str) -> str:
    tokens = [tok for tok in normalized.split() if tok not in _HONORIFICS]
    return " ".join(tokens)


def _add_token_blocking_keys(
    keys: set[str], kind: str, stripped: str, *, stopwords: AbstractSet[str] = _BLOCKING_STOPWORDS,
) -> None:
    for tok in stripped.split():
        if len(tok) >= 3 and tok not in stopwords:
            keys.add(f"{kind}:tok:{tok}")
            if len(tok) >= 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
                singular = tok[:-1]
                if len(singular) >= 3 and singular not in stopwords:
                    keys.add(f"{kind}:tok:{singular}")


def _blocking_keys_for_mention(
    mention: Mapping[str, Any], *, glossary_links: Mapping[str, str], exclude_generic_person_tokens: bool = True,
) -> set[str]:
    """Build deterministic blocking keys for one mention (same kind only)."""
    kind, raw_name = str(mention["entity_kind"]), str(mention["name"])
    norm = normalize_name_token(raw_name)
    stopwords = (
        _BLOCKING_STOPWORDS | _PERSON_GENERIC_TOKENS
        if exclude_generic_person_tokens and kind == "person"
        else _BLOCKING_STOPWORDS
    )
    keys: set[str] = set()
    if norm and not (exclude_generic_person_tokens and kind == "person" and _is_generic_person_descriptor(raw_name)):
        keys.add(f"{kind}:exact:{norm}")
        stripped = _strip_honorifics(norm)
        if stripped:
            keys.add(f"{kind}:stripped:{stripped}")
        _add_token_blocking_keys(keys, kind, stripped, stopwords=stopwords)
        gkey = glossary_links.get(glossary_key(raw_name))
        if gkey:
            keys.add(f"{kind}:gloss:{gkey}")
    hint = mention.get("alias_of_hint")
    if isinstance(hint, str) and hint.strip():
        hint_norm = normalize_name_token(hint)
        if hint_norm:
            keys.add(f"{kind}:exact:{hint_norm}")
            hint_stripped = _strip_honorifics(hint_norm)
            if hint_stripped:
                keys.add(f"{kind}:stripped:{hint_stripped}")
            _add_token_blocking_keys(keys, kind, hint_stripped, stopwords=stopwords)
            gkey_hint = glossary_links.get(glossary_key(hint))
            if gkey_hint:
                keys.add(f"{kind}:gloss:{gkey_hint}")
    return keys


MAX_CONTEXT_ALIAS_NEIGHBORS = 8
_V2_CONTEXT_BLOCK_WINDOW = 30
_V2_NONHUMAN_TRANSFORM_BLOCK_WINDOW = 15
_V2_LOW_SIGNAL_CONTEXT_NEIGHBORS = 4
_EXACT_GROUP_CLIQUE_MAX = 4
_CROSS_GROUP_REPS_MAX = 2
_HONORIFIC_CANONICAL: Mapping[str, str] = {
    "prof": "professor", "capt": "captain", "st": "saint", "madam": "madame", "тётя": "тетя", "aunty": "auntie",
}
_HOUSEHOLD_TITLES = frozenset({
    "mr", "mrs", "miss", "ms", "lady", "madam", "madame", "monsieur", "master",
    "mother", "father", "brother", "sister", "king", "queen", "prince", "princess",
    "мистер", "миссис", "мисс", "леди", "господин", "госпожа", "мать", "отец", "брат", "сестра",
})
_KINSHIP_GIVEN_TITLES = frozenset({"uncle", "aunt", "auntie", "aunty", "дядя", "тетя"})
_MALE_TITLES = frozenset("mr sir lord monsieur master uncle father brother king prince мистер господин сэр лорд дядя отец брат".split())
_FEMALE_TITLES = frozenset("mrs miss ms lady madam madame aunt auntie aunty mother sister queen princess миссис мисс госпожа леди тетя мать сестра".split())
_PERSON_TITLES = _HONORIFICS | _HOUSEHOLD_TITLES | _KINSHIP_GIVEN_TITLES
_POSSESSIVE_RE = re.compile(r"(?:['’]s\b|s['’](?!\w))", re.IGNORECASE)


def _leading_person_titles(tokens: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    """Extract leading person titles while preserving at least one trailing name token."""
    n = len(tokens)
    idx = 0
    hons: list[str] = []
    conj = False
    while idx < n - 1:
        tok = tokens[idx]
        if tok in _PERSON_TITLES:
            hons.append(_HONORIFIC_CANONICAL.get(tok, tok))
            idx += 1
        elif hons and tok in {"and", "и"} and idx + 1 < n - 1 and tokens[idx + 1] in _PERSON_TITLES:
            conj = True
            idx += 1
        else:
            break
    rest = (("and", *tokens[idx:]) if conj else tuple(tokens[idx:]))
    return tuple(hons), rest, idx


def _title_polarity(hons: Sequence[str]) -> str | None:
    has_m, has_f = any(h in _MALE_TITLES for h in hons), any(h in _FEMALE_TITLES for h in hons)
    return "m" if has_m and not has_f else ("f" if has_f and not has_m else None)


def _is_titled_single_name(raw_name: str, *, kinship: bool) -> bool:
    if not raw_name or _is_generic_person_descriptor(raw_name) or _POSSESSIVE_RE.search(raw_name):
        return False
    norm, hons, stripped, proper = _parse_person_name_parts(raw_name)
    if kinship:
        toks = norm.split()
        return (
            len(toks) == 2 and toks[0] in _KINSHIP_GIVEN_TITLES
            and len(hons) == 1 and hons[0] in _KINSHIP_GIVEN_TITLES
            and len(stripped) == 1 and proper == stripped
            and stripped[0] not in _PERSON_GENERIC_TOKENS and stripped[0] not in _PERSON_TITLES
        )
    return (
        bool(hons) and any(h in _HOUSEHOLD_TITLES for h in hons)
        and not (any(h in _MALE_TITLES for h in hons) and any(h in _FEMALE_TITLES for h in hons))
        and len(stripped) == 1 and len(proper) == 1
    )


def _is_person_epithet_term(raw_name: str) -> bool:
    src = raw_name.strip()
    if not src or _is_generic_person_descriptor(src) or _POSSESSIVE_RE.search(src):
        return False
    parts = [tok for tok in re.findall(r"[^\W\d_]+", src) if tok]
    sig = [t for t in parts if len(t) >= 2 and t.casefold() not in (_INNER_CONNECTOR_WORDS | _BLOCKING_STOPWORDS)]
    cap = sum(1 for t in sig if t[0].isupper())
    return len(parts) >= 2 and len(sig) >= 2 and ((cap >= 2 and ("-" in src or cap == len(sig))) or ("-" in src and len(sig) >= 3 and parts[0][0].isupper()))


def _person_norm(text: str) -> str:
    return normalize_name_token(text).replace("ё", "е")


def _given_tokens_from_links(glossary_links: Mapping[str, str]) -> set[str]:
    given: set[str] = set()
    for k in glossary_links:
        _, hons, _, proper = _parse_person_name_parts(k)
        if not any(h in _HOUSEHOLD_TITLES for h in hons) and len(proper) >= 2:
            given.add(proper[0])
    return given


def _legacy_pre_mr2_person_index(term_concepts: Sequence[Any]) -> tuple[dict[str, str], set[str], dict[str, set[str]]]:
    """Exact flat pre-MR2 `TermConcept`-only person index for legacy `ALIAS` scope fallback."""
    links: dict[str, str] = {}
    amb: set[str] = set()
    tok_map: dict[str, set[str]] = defaultdict(set)
    for c in term_concepts:
        if _enum_str(getattr(c, "type", None)).casefold() != "person" or not (ck := glossary_key(c.canonical_source_text)):
            continue
        if ck in links and links[ck] != c.id:
            amb.add(ck)
        links[ck] = c.id
        for tok in normalize_name_token(c.canonical_source_text).split():
            tok_map[tok].add(c.id)
    for tok, cids in tok_map.items():
        if len(tok) < 3 or tok in _HONORIFICS or tok in _BLOCKING_STOPWORDS or not (tg := glossary_key(tok)):
            continue
        only_cid = next(iter(cids)) if len(cids) == 1 else None
        if only_cid is None or ((ex := links.get(tg)) is not None and ex != only_cid):
            amb.add(tg)
            links.pop(tg, None)
        elif tg not in amb:
            links[tg] = only_cid
    return links, amb, tok_map


def _parse_section_block_order(position_key: Any) -> tuple[int, int] | None:
    """Parse canonical `SSSSSS:BBBBBB:CCCCCCCC` position key into `(section_order, block_order)`."""
    if not isinstance(position_key, str) or not position_key:
        return None
    parts = position_key.split(":")
    if len(parts) != 3 or not all(p.isascii() and p.isdigit() for p in parts):
        return None
    return (int(parts[0]), int(parts[1]))


def _is_anonymous_person_descriptor(name: str) -> bool:
    """Return True if `name` is a tier-0 generic person descriptor without proper names."""
    words = _NAME_WORD_RE.findall(name)
    if not words:
        return False
    if _score_canonical_name(name)[0] != 0:
        return False
    if any(w[0].isupper() for w in words[1:]):
        return False
    if words[0][0].isupper() and words[0].lower() not in _LEADING_GENERIC_WORDS:
        return False
    return True


def _is_generic_person_descriptor(name: str) -> bool:
    if _is_anonymous_person_descriptor(name):
        return True
    tokens = _person_norm(name).split()
    return bool(tokens) and all(tok in _PERSON_GENERIC_TOKENS for tok in tokens)


def _parse_person_name_parts(raw_name: str) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    norm = _person_norm(raw_name)
    tokens = tuple(norm.split())
    hons, stripped, prefix_len = _leading_person_titles(tokens)
    raw_words = _NAME_WORD_RE.findall(raw_name)
    if any(w[0].isupper() for w in raw_words):
        word_tokens = [(tok, w[0].isupper()) for w in raw_words for tok in _person_norm(w).split()]
        _, _, w_prefix_len = _leading_person_titles([tok for tok, _ in word_tokens])
        tail = word_tokens[w_prefix_len:]
        proper = tuple(
            tok for pos, (tok, is_up) in enumerate(tail)
            if is_up and len(tok) >= 2 and tok not in _PERSON_GENERIC_TOKENS
            and (pos == len(tail) - 1 or tok not in _PERSON_TITLES)
        )
    else:
        tail_tokens = tokens[prefix_len:]
        proper = tuple(
            tok for pos, tok in enumerate(tail_tokens)
            if len(tok) >= 2 and tok not in _PERSON_GENERIC_TOKENS
            and (pos == len(tail_tokens) - 1 or tok not in _PERSON_TITLES)
        )
    return norm, hons, stripped, proper


def _person_proper_tokens(names: AbstractSet[str] | Sequence[str]) -> set[str]:
    return {
        t for n in names
        for _, _, st, pr in (_parse_person_name_parts(n),)
        for t in (
            *pr,
            *(
                x for i, x in enumerate(st)
                if len(x) >= 2 and x not in _PERSON_GENERIC_TOKENS and (i == len(st) - 1 or x not in _PERSON_TITLES)
            ),
        )
    }


def _enum_str(value: Any) -> str:
    return str(getattr(value, "value", value) or "")


def _build_person_glossary_index(
    term_concepts: Sequence[Any], entries: Sequence[SectionManifestEntry], mentions: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], set[str], set[str], dict[str, set[str]]]:
    """Consolidate `TermConcept` + verified `snapshot.entries[].narrative.glossary_candidates` (`PERSON`)."""
    mention_kinds: dict[str, set[str]] = defaultdict(set)
    for m in mentions:
        if raw_m := str(m.get("name", "")).strip():
            for k in (glossary_key(raw_m), _person_norm(raw_m)):
                if k:
                    mention_kinds[k].add(str(m.get("entity_kind", "")))

    non_person_terms: set[str] = set()
    raw_entries: dict[str, tuple[str, str, str, bool, bool]] = {}
    epithet_entries: dict[str, tuple[str, str]] = {}
    ambiguous_norms: set[str] = set()
    for concept in term_concepts:
        ckey, norm = glossary_key(concept.canonical_source_text), _person_norm(concept.canonical_source_text)
        if not ckey or not norm:
            continue
        if (ctype := _enum_str(getattr(concept, "type", None)).casefold()) != "person":
            if ctype in {"term", "fictional_concept"} and _is_person_epithet_term(concept.canonical_source_text) and (mention_kinds.get(ckey, set()) | mention_kinds.get(norm, set())) == {"person"}:
                if norm in epithet_entries and epithet_entries[norm][0] != concept.id:
                    ambiguous_norms.add(norm)
                else:
                    epithet_entries[norm] = (concept.id, ckey)
            else:
                non_person_terms.update((ckey, norm))
            continue
        ru_var = concept.variant_for("ru")
        approved = _enum_str(getattr(concept, "status", None)) in {"approved", "locked"} or (
            ru_var is not None and _enum_str(getattr(ru_var, "status", None)) in {"approved", "locked"}
        )
        if norm in raw_entries and raw_entries[norm][0] != concept.id:
            ambiguous_norms.add(norm)
        else:
            raw_entries[norm] = (concept.id, concept.canonical_source_text, ckey, approved, True)

    cand_non_person: set[str] = set()
    cand_persons: dict[str, str] = {}
    for entry in entries:
        if not entry.skipped and entry.narrative is not None:
            for cand in entry.narrative.glossary_candidates:
                src = str(getattr(cand, "source_text", "") or "").strip()
                if not (ckey := glossary_key(src)):
                    continue
                if _enum_str(getattr(cand, "type", None)).casefold() != "person":
                    cand_non_person.add(ckey)
                elif not _is_generic_person_descriptor(src) and not _POSSESSIVE_RE.search(src):
                    cand_persons.setdefault(ckey, src)
    for ckey, src in sorted(cand_persons.items()):
        norm = _person_norm(src)
        if (
            norm and not ({ckey, norm} & non_person_terms)
            and norm not in raw_entries and norm not in epithet_entries
            and norm not in ambiguous_norms and ckey not in cand_non_person
        ):
            raw_entries[norm] = (f"cand:person:{ckey}", src, ckey, False, False)

    parsed = {n: _parse_person_name_parts(e[1]) for n, e in raw_entries.items() if n not in ambiguous_norms}
    full_by_tok: dict[str, set[tuple[str, str]]] = defaultdict(set)
    hon_by_stripped: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    household_single_tokens: set[str] = set()
    kinship_single_tokens: set[str] = set()
    for _, hons, stripped_toks, proper_toks in (
        *(parts for n, parts in parsed.items() if not _POSSESSIVE_RE.search(raw_entries[n][1])),
        *(_parse_person_name_parts(raw) for m in mentions
          if str(m.get("entity_kind", "")) == "person" and (raw := str(m.get("name", "")).strip())
          and not _is_generic_person_descriptor(raw) and not _POSSESSIVE_RE.search(raw)),
    ):
        if hons and stripped_toks:
            hon_by_stripped[" ".join(stripped_toks)].add(hons)
            if len(stripped_toks) == 1:
                if any(h in _HOUSEHOLD_TITLES for h in hons):
                    household_single_tokens.add(stripped_toks[0])
                elif any(h in _KINSHIP_GIVEN_TITLES for h in hons):
                    kinship_single_tokens.add(stripped_toks[0])
        if len(proper_toks) >= 2:
            full_key = (proper_toks[0], proper_toks[-1])
            for tok in proper_toks:
                if len(tok) >= 3:
                    full_by_tok[tok].add(full_key)
    for tok in kinship_single_tokens:
        matching = full_by_tok.get(tok, set())
        if not (len(matching) == 1 and next(iter(matching))[0] == tok):
            household_single_tokens.add(tok)

    ambiguous_stripped = {s for s, hons in hon_by_stripped.items() if len(hons) > 1} | household_single_tokens
    ambiguous_keys = {glossary_key(n) for n in ambiguous_norms if glossary_key(n)}
    comps: dict[Any, list[str]] = defaultdict(list)
    for norm, (_, hons, stripped_toks, proper_toks) in parsed.items():
        if not stripped_toks or (not hons and len(stripped_toks) == 1 and stripped_toks[0] in _PERSON_TITLES):
            continue
        stripped = " ".join(stripped_toks)
        has_household = any(h in _HOUSEHOLD_TITLES for h in hons)
        has_kinship = any(h in _KINSHIP_GIVEN_TITLES for h in hons)
        if len(proper_toks) >= 2:
            full_key = (proper_toks[0], proper_toks[-1])
            comp_key: Any = ("exact", hons, stripped) if (has_household or has_kinship or stripped in ambiguous_stripped) else ("full", full_key)
        elif (
            len(stripped_toks) == 1 and len(stripped_toks[0]) >= 3
            and stripped_toks[0] not in _PERSON_GENERIC_TOKENS
            and not has_household and stripped not in ambiguous_stripped
            and len(full_by_tok.get(stripped_toks[0], ())) <= 1
        ):
            tok = stripped_toks[0]
            matching = full_by_tok.get(tok, set())
            if has_kinship:
                comp_key = ("full", next(iter(matching))) if len(matching) == 1 and next(iter(matching))[0] == tok else ("exact", hons, stripped)
            else:
                comp_key = ("full", next(iter(matching))) if len(matching) == 1 else ("single", tok)
        else:
            comp_key = ("exact", hons, stripped)
        comps[comp_key].append(norm)

    person_links: dict[str, str] = {}
    token_concepts: dict[str, set[str]] = defaultdict(set)
    for comp_key, members in comps.items():
        best_cid = raw_entries[min(members, key=lambda n: (
            0 if raw_entries[n][3] else 1, 0 if raw_entries[n][4] else 1,
            0 if len(parsed[n][3]) >= 2 else (1 if parsed[n][1] else 2), 0 if not parsed[n][1] else 1, raw_entries[n][0],
        ))][0]
        if comp_key[0] == "full":
            first_last = f"{comp_key[1][0]} {comp_key[1][1]}"
            if first_last not in non_person_terms and first_last not in ambiguous_keys:
                person_links[first_last] = best_cid
        for norm in members:
            ckey = raw_entries[norm][2]
            _, hons, stripped_toks, proper_toks = parsed[norm]
            if not hons and len(stripped_toks) == 1 and (len(full_by_tok.get(stripped_toks[0], ())) > 1 or stripped_toks[0] in ambiguous_stripped):
                ambiguous_keys.add(ckey)
                continue
            person_links[ckey] = best_cid
            if norm != ckey:
                person_links[norm] = best_cid
            if hons and stripped_toks:
                canon = " ".join((*hons, *stripped_toks))
                if canon not in ambiguous_keys:
                    person_links.setdefault(canon, best_cid)
            for tok in proper_toks:
                if len(tok) >= 3:
                    token_concepts[tok].add(best_cid)

    for tok in set(token_concepts) | set(full_by_tok) | {s for s in ambiguous_stripped if " " not in s}:
        if len(tok) < 3 or tok in _PERSON_TITLES or tok in _PERSON_GENERIC_TOKENS or not (tok_gkey := glossary_key(tok)) or tok_gkey in non_person_terms:
            continue
        cids = token_concepts.get(tok, set())
        if len(full_by_tok.get(tok, ())) > 1 or tok in ambiguous_stripped or len(cids) > 1:
            ambiguous_keys.add(tok_gkey)
            person_links.pop(tok_gkey, None)
            person_links.pop(tok, None)
        elif len(cids) == 1 and tok_gkey not in ambiguous_keys:
            person_links[tok_gkey] = next(iter(cids))
    for norm, (cid, ckey) in epithet_entries.items():
        if norm not in ambiguous_norms and norm not in raw_entries and not ({ckey, norm} & ambiguous_keys):
            person_links[ckey] = person_links[norm] = cid
    return person_links, ambiguous_keys, ambiguous_stripped, token_concepts


def _resolve_person_concept(
    raw_name: str, *, glossary_links: Mapping[str, str], ambiguous_glossary_keys: AbstractSet[str],
    ambiguous_stripped: AbstractSet[str], person_token_concepts: Mapping[str, AbstractSet[str]],
    allow_honorific_fallback: bool = True, given_tokens: AbstractSet[str] | None = None,
) -> str | None:
    if not raw_name or (_is_generic_person_descriptor(raw_name) if allow_honorific_fallback else _is_anonymous_person_descriptor(raw_name)):
        return None
    gkey = glossary_key(raw_name)
    norm = _person_norm(raw_name) if allow_honorific_fallback else normalize_name_token(raw_name)
    if not gkey or not norm or gkey in ambiguous_glossary_keys or norm in ambiguous_glossary_keys:
        return None
    if (cid := glossary_links.get(gkey) or (glossary_links.get(norm) if allow_honorific_fallback else None)) is not None:
        toks = norm.split()
        return None if len(toks) == 1 and (person_token_concepts.get(toks[0], set()) - {cid}) else cid
    if not allow_honorific_fallback or _POSSESSIVE_RE.search(raw_name):
        return None
    _, hons, stripped_toks, proper_toks = _parse_person_name_parts(raw_name)
    if hons and stripped_toks:
        canon = " ".join((*hons, *stripped_toks))
        if glossary_key(canon) not in ambiguous_glossary_keys and (cid := glossary_links.get(glossary_key(canon)) or glossary_links.get(canon)):
            return cid
    has_household = any(h in _HOUSEHOLD_TITLES for h in hons)
    has_kinship = any(h in _KINSHIP_GIVEN_TITLES for h in hons)
    if has_household:
        return None
    if len(proper_toks) > 2 and not has_kinship:
        first_last = f"{proper_toks[0]} {proper_toks[-1]}"
        if first_last not in ambiguous_stripped and first_last not in ambiguous_glossary_keys and (cid := glossary_links.get(first_last)):
            return cid
    if not (hons and stripped_toks):
        return None
    if has_kinship:
        if len(stripped_toks) != 1:
            return None
        gtoks = _given_tokens_from_links(glossary_links) if given_tokens is None else given_tokens
        if stripped_toks[0] not in gtoks:
            return None
    stripped = " ".join(stripped_toks)
    sg = glossary_key(stripped)
    if stripped not in ambiguous_stripped and not ({stripped, sg} & ambiguous_glossary_keys) and (cid := glossary_links.get(sg) or glossary_links.get(stripped)):
        return None if len(stripped_toks) == 1 and (person_token_concepts.get(stripped_toks[0], set()) - {cid}) else cid
    return None


def _deterministic_v2_person_merges(
    mentions: Sequence[Mapping[str, Any]],
    *,
    glossary_links: Mapping[str, str],
    ambiguous_glossary_keys: AbstractSet[str] = frozenset(),
    ambiguous_stripped: AbstractSet[str] = frozenset(),
    person_token_concepts: Mapping[str, AbstractSet[str]] | None = None,
    fact_counts: Mapping[str, int] | None = None,
    group_by_concept: bool = True,
    skip_buckets_in_pairs: AbstractSet[tuple[str, str]] = frozenset(),
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Deterministically merge person mentions sharing an unambiguous consolidated PERSON concept."""
    token_concepts: Mapping[str, AbstractSet[str]]
    if person_token_concepts is not None:
        token_concepts = person_token_concepts
    else:
        derived: dict[str, set[str]] = defaultdict(set)
        for gk, cid in glossary_links.items():
            if cid:
                for tok in (_person_norm(gk) if group_by_concept else normalize_name_token(gk)).split():
                    derived[tok].add(cid)
        token_concepts = derived
    given_tokens = _given_tokens_from_links(glossary_links) if group_by_concept else frozenset()

    buckets: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    hinted_buckets: dict[tuple[str, ...], list[tuple[Mapping[str, Any], str, str, str | None]]] = defaultdict(list)
    bucket_raw_names: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for mention in mentions:
        if str(mention.get("entity_kind", "")) != "person":
            continue
        raw_name = str(mention.get("name", "")).strip()
        concept_id = _resolve_person_concept(
            raw_name, glossary_links=glossary_links, ambiguous_glossary_keys=ambiguous_glossary_keys,
            ambiguous_stripped=ambiguous_stripped, person_token_concepts=token_concepts,
            allow_honorific_fallback=group_by_concept, given_tokens=given_tokens,
        )
        norm = _person_norm(raw_name) if group_by_concept else normalize_name_token(raw_name)
        if concept_id:
            group_key: tuple[str, ...] = ("concept", concept_id) if group_by_concept else ("legacy", concept_id, norm)
        elif group_by_concept and _is_titled_single_name(raw_name, kinship=True):
            group_key = ("kinship", norm)
        else:
            continue
        bucket_raw_names[group_key].add(raw_name)
        hint = mention.get("alias_of_hint")
        if isinstance(hint, str) and (hint_clean := hint.strip()) and (hint_norm := (_person_norm(hint_clean) if group_by_concept else normalize_name_token(hint_clean))) != norm:
            if not group_by_concept:
                continue
            hint_cid = _resolve_person_concept(hint_clean, glossary_links=glossary_links, ambiguous_glossary_keys=ambiguous_glossary_keys, ambiguous_stripped=ambiguous_stripped, person_token_concepts=token_concepts, given_tokens=given_tokens) if concept_id else None
            if concept_id and hint_cid == concept_id:
                buckets[group_key].append(mention)
            else:
                hinted_buckets[group_key].append((mention, hint_clean, hint_norm, hint_cid))
            continue
        buckets[group_key].append(mention)

    if group_by_concept and hinted_buckets:
        hint_generic = _PERSON_GENERIC_TOKENS | _CARD_EXTRA_GENERIC_TOKENS
        links_by_cid: dict[str, set[str]] = defaultdict(set)
        for gk, cid in glossary_links.items():
            if cid:
                links_by_cid[cid].add(gk)
        for group_key, hinted_entries in hinted_buckets.items():
            def _is_generic_hint(raw_hint: str) -> bool:
                _, h_hons, h_st, _ = _parse_person_name_parts(raw_hint)
                return (
                    _is_generic_person_descriptor(raw_hint)
                    or (not h_hons and len(h_st) == 1 and h_st[0] in _PERSON_TITLES)
                    or all(t in hint_generic for t in h_st if len(t) >= 2)
                )

            if len({hn for _, hc, hn, _ in hinted_entries if not _is_generic_hint(hc)}) > 1:
                if group_key[0] == "kinship":
                    buckets.pop(group_key, None)
                continue
            mention_names = bucket_raw_names[group_key]
            all_names = mention_names | (links_by_cid.get(group_key[1], set()) if group_key[0] == "concept" else set())
            bucket_proper = _person_proper_tokens(all_names)
            is_household = bool(mention_names) and all(_is_titled_single_name(n, kinship=False) for n in mention_names)
            pols = {_title_polarity(_parse_person_name_parts(n)[1]) for n in mention_names} - {None}
            bucket_pol = next(iter(pols)) if len(pols) == 1 else None
            admitted: list[Mapping[str, Any]] = []
            rejected = False
            for mention, hint_clean, _hn, hint_cid in hinted_entries:
                _, hint_hons, hint_stripped, _ = _parse_person_name_parts(hint_clean)
                hint_pol = _title_polarity(hint_hons)
                if bucket_pol is not None and hint_pol is not None and bucket_pol != hint_pol:
                    rejected = True
                    continue
                m_name = str(mention.get("name", "")).strip()
                hint_cid_ok = hint_cid is None or bool(_person_proper_tokens(links_by_cid.get(hint_cid, ())) & bucket_proper)
                if (
                    (is_household and _is_titled_single_name(hint_clean, kinship=True) and hint_cid_ok)
                    or (_is_titled_single_name(m_name, kinship=True) and _is_titled_single_name(hint_clean, kinship=False)
                        and ((m_pol := _title_polarity(_parse_person_name_parts(m_name)[1])) is None or hint_pol is None or m_pol == hint_pol)
                        and (group_key[0] == "kinship" or (hint_stripped and hint_stripped[0] in bucket_proper)))
                    or (hint_cid is None and not _POSSESSIVE_RE.search(hint_clean)
                        and (_is_generic_hint(hint_clean) or all(t in hint_generic or t in bucket_proper for t in hint_stripped if len(t) >= 2)))
                ):
                    admitted.append(mention)
                else:
                    rejected = True
            if group_key[0] == "kinship" and rejected:
                buckets.pop(group_key, None)
            else:
                buckets[group_key].extend(admitted)

    def _rank(m: Mapping[str, Any]) -> tuple[int, int, str, str]:
        mk = str(m["mention_key"])
        return (-(fact_counts.get(mk, 0) if fact_counts else 0), 0 if (not group_by_concept or m.get("form")) else 1, str(m.get("position_key") or ""), mk)

    pre_merged_anchors: dict[str, str] = {}
    same_edges: list[tuple[str, str]] = []
    for group_key in sorted(buckets):
        members = sorted(buckets[group_key], key=_rank)
        if len(members) < 2:
            continue
        if skip_buckets_in_pairs:
            mkeys = {str(m["mention_key"]) for m in members}
            if any(a in mkeys and b in mkeys for a, b in skip_buckets_in_pairs):
                continue
        anchor = str(members[0]["mention_key"])
        pre_merged_anchors[anchor] = anchor
        for member in members[1:]:
            mk = str(member["mention_key"])
            pre_merged_anchors[mk] = anchor
            same_edges.append((anchor, mk) if anchor < mk else (mk, anchor))
    return pre_merged_anchors, same_edges


def _aggregate_cluster_hints(
    mentions: Sequence[Mapping[str, Any]], pre_merged_anchors: Mapping[str, str], mention_by_key: Mapping[str, Mapping[str, Any]],
) -> dict[str, str]:
    """Aggregate distinct non-self `alias_of_hint` values across pre-merged cluster members onto the anchor."""
    hints_by_anchor: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    for m in sorted(mentions, key=lambda x: (str(x.get("position_key") or ""), str(x["mention_key"]))):
        mk = str(m["mention_key"])
        anc = pre_merged_anchors.get(mk, mk)
        if not (raw_hint := str(m.get("alias_of_hint") or "").strip()) or not (hn := _person_norm(raw_hint)):
            continue
        if mk != anc and (anc_m := mention_by_key.get(anc)) is not None and hn == _person_norm(str(anc_m.get("name", ""))):
            continue
        if hn not in seen[anc]:
            seen[anc].add(hn)
            if mk == anc:
                hints_by_anchor[anc].insert(0, raw_hint)
            else:
                hints_by_anchor[anc].append(raw_hint)
    return {anc: "; ".join(vals[:3]) for anc, vals in hints_by_anchor.items() if vals}


def build_alias_candidate_pairs(
    mentions: Sequence[Mapping[str, Any]],
    *,
    glossary_links: Mapping[str, str] | None = None,
    fact_counts: Mapping[str, int] | None = None,
    pre_merged_anchors: Mapping[str, str] | None = None,
    exclude_generic_cross_chapter: bool = True,
    cluster_aware_context: bool = False,
    context_block_window: int | None = None,
    context_neighbors_low_signal: int = MAX_CONTEXT_ALIAS_NEIGHBORS,
) -> tuple[tuple[str, str], ...]:
    """Deterministically generate candidate `(mention_a, mention_b)` pairs via linear blocking.

    Exact-name groups of size `k > _EXACT_GROUP_CLIQUE_MAX` emit a star + chain (`2k - 3` pairs)
    rooted at the highest-ranked anchor (by `fact_counts`, `position_key`, `mention_key`).
    Cross-group buckets connect only bounded representatives plus all mentions with `alias_of_hint`.
    Same name is NEVER automatic identity.
    """
    links = glossary_links or {}
    pre_merged = pre_merged_anchors or {}
    sorted_mentions = sorted(mentions, key=lambda m: str(m["mention_key"]))

    cluster_has_hint, cluster_high_signal, cluster_unpolarized = set(), set(), set()
    cluster_families: dict[str, set[str]] = defaultdict(set)
    cluster_positions: dict[str, list[tuple[int, int]]] = defaultdict(list)
    cluster_pols: dict[str, set[str]] = defaultdict(set)
    cluster_name_keys: dict[str, set[str]] = defaultdict(set)
    cluster_hint_keys: dict[str, set[str]] = defaultdict(set)
    for m in sorted_mentions:
        mk, ekind, raw_name = str(m["mention_key"]), str(m["entity_kind"]), str(m.get("name", ""))
        anc = pre_merged.get(mk, mk)
        has_hint = isinstance(m.get("alias_of_hint"), str) and bool(m["alias_of_hint"].strip())
        if has_hint:
            cluster_has_hint.add(anc)
        if has_hint or (fact_counts or {}).get(mk, 0) > 0 or bool(m.get("form")):
            cluster_high_signal.add(anc)
        if isinstance(form := m.get("form"), Mapping) and (raw_fam := form.get("family")) in {"human", "nonhuman"}:
            fam = _normalize_exact_human_form_family(
                "human" if raw_fam == "human" else "nonhuman",
                str(form.get("form_class_en") or ""),
            )
            if fam is not None:
                cluster_families[anc].add(fam)
        if (parsed_pos := _parse_section_block_order(m.get("position_key"))) is not None:
            cluster_positions[anc].append(parsed_pos)
        if ekind == "person":
            _, hons, stripped_toks, _ = _parse_person_name_parts(raw_name)
            if (pol := _title_polarity(hons)) is not None and stripped_toks:
                cluster_pols[anc].add(pol)
            else:
                cluster_unpolarized.add(anc)
            cluster_name_keys[anc].update(_blocking_keys_for_mention({"entity_kind": ekind, "name": raw_name}, glossary_links=links, exclude_generic_person_tokens=False))
            if has_hint:
                cluster_hint_keys[anc].update(_blocking_keys_for_mention({"entity_kind": ekind, "name": "", "alias_of_hint": m["alias_of_hint"]}, glossary_links=links, exclude_generic_person_tokens=False))

    def _is_excluded_pair(a: str, b: str) -> bool:
        if a not in cluster_unpolarized and b not in cluster_unpolarized and len(pa := cluster_pols.get(a, set())) == 1 and len(pb := cluster_pols.get(b, set())) == 1 and pa != pb:
            return True
        fa, fb = cluster_families.get(a), cluster_families.get(b)
        if (fa == {"nonhuman"} and fb == {"human"}) or (fb == {"nonhuman"} and fa == {"human"}):
            if (cluster_hint_keys.get(a, set()) & cluster_name_keys.get(b, set())) or (cluster_hint_keys.get(b, set()) & cluster_name_keys.get(a, set())):
                return False
            if (pos_a := cluster_positions.get(a)) and (pos_b := cluster_positions.get(b)):
                return not any(sa == sb and abs(ba - bb) <= _V2_NONHUMAN_TRANSFORM_BLOCK_WINDOW for sa, ba in pos_a for sb, bb in pos_b)
        return False

    def _rep_rank(m: Mapping[str, Any]) -> tuple[int, str, str]:
        mk = str(m["mention_key"])
        cnt = fact_counts.get(mk, 0) if fact_counts else 0
        return (-cnt, str(m.get("position_key") or ""), mk)

    groups: dict[tuple[str, str, int | None], list[Mapping[str, Any]]] = defaultdict(list)
    bucket_groups: dict[str, set[tuple[str, str, int | None]]] = defaultdict(set)
    for mention in sorted_mentions:
        ekind, raw_name = str(mention["entity_kind"]), str(mention.get("name", ""))
        sec_part: int | None = None
        if exclude_generic_cross_chapter and ekind == "person" and _is_generic_person_descriptor(raw_name):
            parsed = _parse_section_block_order(mention.get("position_key"))
            sec_part = parsed[0] if parsed is not None else -1
        gkey = (ekind, normalize_name_token(raw_name), sec_part)
        groups[gkey].append(mention)
        for bkey in sorted(_blocking_keys_for_mention(mention, glossary_links=links, exclude_generic_person_tokens=exclude_generic_cross_chapter)):
            bucket_groups[bkey].add(gkey)

    pairs: set[tuple[str, str]] = set()
    reps: dict[tuple[str, str, int | None], list[str]] = {}
    for gkey, members in groups.items():
        ranked = sorted(members, key=_rep_rank)
        is_generic_group = gkey[2] is not None
        intra_keys = list(
            dict.fromkeys(pre_merged.get(str(m["mention_key"]), str(m["mention_key"])) for m in ranked)
        )
        anchor_blk: dict[str, int | None] = {}
        if is_generic_group and context_block_window is not None:
            for m in ranked:
                anc = pre_merged.get(str(m["mention_key"]), str(m["mention_key"]))
                if anc not in anchor_blk:
                    parsed = _parse_section_block_order(m.get("position_key"))
                    anchor_blk[anc] = parsed[1] if parsed is not None else None
        k = len(intra_keys)
        intra_edges = (
            ((intra_keys[i], intra_keys[j]) for i in range(k) for j in range(i + 1, k))
            if k <= _EXACT_GROUP_CLIQUE_MAX
            else (
                *((intra_keys[0], intra_keys[i]) for i in range(1, k)),
                *((intra_keys[i], intra_keys[i + 1]) for i in range(1, k - 1)),
            )
        )
        for a, b in intra_edges:
            if a == b:
                continue
            ba, bb = anchor_blk.get(a), anchor_blk.get(b)
            if (
                is_generic_group and context_block_window is not None
                and a not in cluster_high_signal and b not in cluster_high_signal
                and ba is not None and bb is not None and abs(ba - bb) > context_block_window
            ):
                continue
            pairs.add((a, b) if a < b else (b, a))

        base_reps = [] if is_generic_group else [
            pre_merged.get(str(m["mention_key"]), str(m["mention_key"]))
            for m in ranked[:_CROSS_GROUP_REPS_MAX]
        ]
        hint_reps = [
            pre_merged.get(str(m["mention_key"]), str(m["mention_key"]))
            for m in ranked
            if isinstance(m.get("alias_of_hint"), str) and m["alias_of_hint"].strip()
        ]
        reps[gkey] = list(dict.fromkeys([*base_reps, *hint_reps]))

    hint_linked_anchors: set[str] = set()
    for bkey, members_groups in bucket_groups.items():
        unique_groups = sorted(members_groups)
        if len(unique_groups) < 2:
            continue
        is_strong_bucket = bkey.partition(":")[2].startswith(("exact:", "stripped:", "gloss:"))
        for i in range(len(unique_groups)):
            g1 = unique_groups[i]
            for j in range(i + 1, len(unique_groups)):
                g2 = unique_groups[j]
                if g1[0] != g2[0] or (g1[2] is not None and g2[2] is not None and g1[2] != g2[2]):
                    continue
                for a in reps[g1]:
                    for b in reps[g2]:
                        if a != b:
                            if exclude_generic_cross_chapter and _is_excluded_pair(a, b):
                                continue
                            pairs.add((a, b) if a < b else (b, a))
                            if is_strong_bucket:
                                if a in cluster_has_hint and g2[2] is None:
                                    hint_linked_anchors.add(a)
                                if b in cluster_has_hint and g1[2] is None:
                                    hint_linked_anchors.add(b)

    # Contextual blocking for anonymous tier-0 person descriptors with valid position_key.
    persons_by_section: dict[int, list[tuple[str, int, int, str]]] = defaultdict(list)
    for mention in sorted_mentions:
        if str(mention.get("entity_kind", "")) != "person":
            continue
        parsed = _parse_section_block_order(mention.get("position_key"))
        if parsed is None:
            continue
        sec_ord, blk_ord = parsed
        mkey = str(mention["mention_key"])
        mname = str(mention.get("name", ""))
        tier = 0 if (exclude_generic_cross_chapter and _is_generic_person_descriptor(mname)) else _score_canonical_name(mname)[0]
        mnorm = normalize_name_token(mname)
        persons_by_section[sec_ord].append((mkey, blk_ord, tier, mnorm))

    for mention in sorted_mentions:
        if str(mention.get("entity_kind", "")) != "person":
            continue
        parsed = _parse_section_block_order(mention.get("position_key"))
        if parsed is None:
            continue
        mname = str(mention.get("name", ""))
        if not (_is_generic_person_descriptor(mname) if exclude_generic_cross_chapter else _is_anonymous_person_descriptor(mname)):
            continue
        sec_ord, blk_ord = parsed
        mkey = pre_merged.get(str(mention["mention_key"]), str(mention["mention_key"]))
        if cluster_aware_context and mkey in hint_linked_anchors:
            continue
        mnorm = normalize_name_token(mname)
        m_high = mkey in cluster_high_signal
        max_neighbors = MAX_CONTEXT_ALIAS_NEIGHBORS if (not cluster_aware_context or m_high) else context_neighbors_low_signal
        others: list[tuple[int, int, str, str]] = []
        for okey_raw, o_blk, o_tier, o_norm in persons_by_section[sec_ord]:
            okey = pre_merged.get(okey_raw, okey_raw)
            if okey == mkey or (o_tier == 0 and o_norm == mnorm):
                continue
            dist = abs(o_blk - blk_ord)
            if cluster_aware_context and (
                (o_tier == 0 and (not (m_high and okey in cluster_high_signal) or (context_block_window is not None and dist > context_block_window)))
                or (o_tier >= 1 and not m_high and context_block_window is not None and dist > context_block_window)
            ):
                continue
            if exclude_generic_cross_chapter and _is_excluded_pair(mkey, okey):
                continue
            same_nonhuman = cluster_families.get(mkey) == {"nonhuman"} and cluster_families.get(okey) == {"nonhuman"}
            others.append((0 if (o_tier >= 1 or same_nonhuman) else 1, dist, okey, o_norm))
        others.sort()
        seen_neighbor_norms: set[str] = set()
        seen_neighbor_keys: set[str] = set()
        picked = 0
        for _, _, okey, o_norm in others:
            if okey in seen_neighbor_keys or o_norm in seen_neighbor_norms:
                continue
            seen_neighbor_keys.add(okey)
            seen_neighbor_norms.add(o_norm)
            pairs.add((mkey, okey) if mkey < okey else (okey, mkey))
            picked += 1
            if picked >= max_neighbors:
                break

    return tuple(sorted(pairs))


def resolve_verdict_graph_clusters(
    node_ids: Sequence[str],
    *,
    same_edges: Sequence[tuple[str, str]],
    diff_edges: Sequence[tuple[str, str]],
) -> tuple[tuple[str, ...], ...]:
    """Order-independent deterministic entity clustering from `(same_edges, diff_edges)`.

    Guarantees:
    - No two endpoints of any `diff_edge` are ever merged into the same cluster.
    - Ambiguous bridge edges connecting a node to mutually different nodes are pruned.
    - Output is 100% invariant to input edge order.
    """
    nodes = sorted(set(node_ids))
    node_set = set(nodes)
    diff_set: set[tuple[str, str]] = set()
    for u, v in diff_edges:
        if u in node_set and v in node_set and u != v:
            diff_set.add((u, v) if u < v else (v, u))

    active_same: set[tuple[str, str]] = set()
    for u, v in same_edges:
        if u in node_set and v in node_set and u != v:
            edge = (u, v) if u < v else (v, u)
            if edge not in diff_set:
                active_same.add(edge)

    # Step 1 (symmetric, edge-level): prune only the ambiguous bridge edges (x, a) and (x, b)
    # whenever node x has same_edges to both endpoints of some diff_edge (a, b).
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for u, v in active_same:
        adj[u].add(v)
        adj[v].add(u)

    bridge_edges: set[tuple[str, str]] = set()
    for x in nodes:
        neighbors = sorted(adj[x])
        for i in range(len(neighbors)):
            a = neighbors[i]
            for j in range(i + 1, len(neighbors)):
                b = neighbors[j]
                pair = (a, b) if a < b else (b, a)
                if pair in diff_set:
                    bridge_edges.add((x, a) if x < a else (a, x))
                    bridge_edges.add((x, b) if x < b else (b, x))

    if bridge_edges:
        active_same = active_same - bridge_edges

    # Step 2 (symmetric): compute connected components; if any component still contains
    # a diff_edge (e.g. a longer conflict chain A-B-D-C with A!=C), simultaneously drop
    # all same_edges inside that conflicting component so the partition stays order-independent.
    def _components(edges: set[tuple[str, str]]) -> list[list[str]]:
        graph: dict[str, set[str]] = {n: set() for n in nodes}
        for u, v in edges:
            graph[u].add(v)
            graph[v].add(u)
        visited: set[str] = set()
        comps: list[list[str]] = []
        for n in nodes:
            if n in visited:
                continue
            stack = [n]
            comp: list[str] = []
            while stack:
                curr = stack.pop()
                if curr in visited:
                    continue
                visited.add(curr)
                comp.append(curr)
                for nxt in sorted(graph[curr]):
                    if nxt not in visited:
                        stack.append(nxt)
            comps.append(sorted(comp))
        return comps

    comps = _components(active_same)
    conflicting_nodes: set[str] = set()
    for comp in comps:
        comp_set = set(comp)
        if any(u in comp_set and v in comp_set for u, v in diff_set):
            conflicting_nodes.update(comp_set)

    if conflicting_nodes:
        active_same = {
            (u, v)
            for (u, v) in active_same
            if u not in conflicting_nodes and v not in conflicting_nodes
        }
        comps = _components(active_same)

    return tuple(sorted(tuple(comp) for comp in comps))


def _merge_zero_fact_orphan_clusters(
    clusters: Sequence[tuple[str, ...]],
    mentions_by_id: Mapping[str, Mapping[str, Any]],
    fact_counts: Mapping[str, int],
    diff_edges: Sequence[tuple[str, str]],
) -> tuple[tuple[str, ...], ...]:
    """Fold 0-fact person singletons into the unique matching dominant cluster unless guarded."""
    diff_set: set[tuple[str, str]] = set()
    for u, v in diff_edges:
        if u != v:
            diff_set.add((u, v) if u < v else (v, u))

    # Build an immutable snapshot of dominant person clusters (fact_count >= 1).
    dominant_snapshot: dict[int, tuple[tuple[str, ...], frozenset[str]]] = {}
    dominant_by_name: dict[str, list[int]] = defaultdict(list)
    for idx, cluster in enumerate(clusters):
        if not cluster:
            continue
        if not all(
            str((mentions_by_id.get(k) or {}).get("entity_kind", "")) == "person"
            for k in cluster
        ):
            continue
        if sum(int(fact_counts.get(k, 0)) for k in cluster) < 1:
            continue
        names = frozenset(
            norm
            for k in cluster
            if (
                norm := normalize_name_token(
                    str((mentions_by_id.get(k) or {}).get("name", ""))
                )
            )
        )
        if not names:
            continue
        dominant_snapshot[idx] = (tuple(cluster), names)
        for name in names:
            dominant_by_name[name].append(idx)

    if not dominant_snapshot:
        return tuple(sorted(tuple(c) for c in clusters))

    pending_by_target: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for idx, cluster in enumerate(clusters):
        if len(cluster) != 1 or idx in dominant_snapshot:
            continue
        m_id = cluster[0]
        mention = mentions_by_id.get(m_id)
        if mention is None or str(mention.get("entity_kind", "")) != "person":
            continue
        if int(fact_counts.get(m_id, 0)) != 0:
            continue
        raw_name = str(mention.get("name", "")).strip()
        if not raw_name or _is_anonymous_person_descriptor(raw_name):
            continue
        m_norm = normalize_name_token(raw_name)
        if not m_norm:
            continue
        raw_hint = mention.get("alias_of_hint")
        hint_norm = (
            normalize_name_token(raw_hint)
            if isinstance(raw_hint, str) and raw_hint.strip()
            else ""
        )
        candidates: list[int] = []
        for target_idx in dominant_by_name.get(m_norm, ()):
            target_members, target_names = dominant_snapshot[target_idx]
            if hint_norm and hint_norm not in target_names:
                continue
            if any(
                ((m_id, t_k) if m_id < t_k else (t_k, m_id)) in diff_set
                for t_k in target_members
            ):
                continue
            candidates.append(target_idx)
        if len(candidates) == 1:
            pending_by_target[candidates[0]].append((idx, m_id))

    if not pending_by_target:
        return tuple(sorted(tuple(c) for c in clusters))

    merged_orphan_indices: set[int] = set()
    accepted_by_target: dict[int, list[str]] = {}
    for target_idx, orphan_entries in pending_by_target.items():
        conflicting: set[str] = set()
        for i in range(len(orphan_entries)):
            a = orphan_entries[i][1]
            for j in range(i + 1, len(orphan_entries)):
                b = orphan_entries[j][1]
                edge = (a, b) if a < b else (b, a)
                if edge in diff_set:
                    conflicting.add(a)
                    conflicting.add(b)
        kept = [
            (orphan_idx, m_id)
            for orphan_idx, m_id in orphan_entries
            if m_id not in conflicting
        ]
        if kept:
            accepted_by_target[target_idx] = [m_id for _, m_id in kept]
            merged_orphan_indices.update(orphan_idx for orphan_idx, _ in kept)

    result: list[tuple[str, ...]] = []
    for idx, cluster in enumerate(clusters):
        if idx in merged_orphan_indices:
            continue
        extra = accepted_by_target.get(idx)
        if extra:
            result.append(tuple(sorted((*cluster, *extra))))
        else:
            result.append(tuple(sorted(cluster)))
    return tuple(sorted(result))


def _section_extract_units(
    entry: SectionManifestEntry,
    section: DocumentSection,
) -> list[dict[str, Any]]:
    """Build ordered extract source units (scenes or block chunks) for one illustrable section."""
    blocks = textual_blocks(section)
    block_by_id = {b.id: (idx, b) for idx, b in enumerate(blocks)}
    units: list[dict[str, Any]] = []
    if entry.scenes:
        ordered_ids = [b.id for b in blocks]
        pos_by_id = {bid: idx for idx, bid in enumerate(ordered_ids)}
        for scene_idx, scene in enumerate(entry.scenes):
            s_start = pos_by_id.get(scene.start_block_id, 0)
            s_end = pos_by_id.get(scene.end_block_id, len(blocks) - 1)
            if s_end < s_start:
                s_start, s_end = s_end, s_start
            scene_blocks = blocks[s_start : s_end + 1]
            if not scene_blocks:
                continue
            unit_id = f"{entry.section_id}:scene:{scene_idx}"
            units.append(
                {
                    "source_unit_id": unit_id,
                    "section_id": entry.section_id,
                    "section_order": entry.order,
                    "section_title": entry.title,
                    "scene_id": scene.id,
                    "scene_summary": scene.summary,
                    "location": scene.location,
                    "participants": list(scene.participants),
                    "blocks": [
                        {
                            "block_id": b.id,
                            "block_order": block_by_id[b.id][0],
                            "text": source_text_for_model(b),
                        }
                        for b in scene_blocks
                    ],
                }
            )
    if not units and blocks:
        for idx, b in enumerate(blocks):
            units.append(
                {
                    "source_unit_id": f"{entry.section_id}:block:{b.id}",
                    "section_id": entry.section_id,
                    "section_order": entry.order,
                    "section_title": entry.title,
                    "scene_id": None,
                    "scene_summary": "",
                    "location": "",
                    "participants": [],
                    "blocks": [
                        {
                            "block_id": b.id,
                            "block_order": idx,
                            "text": source_text_for_model(b),
                        }
                    ],
                }
            )
    return units


def _split_extract_unit_blocks(unit: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Split a single multi-block scene unit into two half-units preserving source_unit_id lineage."""
    raw = thaw(unit)
    blocks = list(raw.get("blocks", ()))
    if len(blocks) <= 1:
        return None
    mid = len(blocks) // 2
    base_id = str(raw["source_unit_id"])
    left = {**raw, "source_unit_id": f"{base_id}#L", "blocks": blocks[:mid]}
    right = {**raw, "source_unit_id": f"{base_id}#R", "blocks": blocks[mid:]}
    return [left, right]


def _build_extract_scope_spec(
    *,
    scope_key: str,
    units: Sequence[Mapping[str, Any]],
    depth: int,
    revision: IllustrationSettingsRevision,
    route_id: str,
    book_id: str,
    conditions_id: str | None,
    reusable: IllustrationScope | None = None,
) -> IllustrationScopeSpec:
    expected_unit_ids = [str(u["source_unit_id"]) for u in units]
    ordered_block_ids: list[str] = []
    for u in units:
        for blk in u.get("blocks", ()):
            ordered_block_ids.append(str(blk["block_id"]))
    request_input = {
        "units": [thaw(u) for u in units],
    }
    anchored = revision.settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
    extract_meta = (
        {
            "extract_rules_version": _EXTRACT_RULES_VERSION,
            "form_key_rules_version": FORM_KEY_RULES_VERSION,
            "instructions_sha256": canonical_sha(_V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.EXTRACT]),
        }
        if anchored
        else {}
    )
    input_sha256 = canonical_sha(
        {
            "stage": IllustrationScopeStage.EXTRACT.value,
            **({"contract_version": 2, **extract_meta} if anchored else {}),
            "request_input": request_input,
            "model_reference": revision.settings.model_for_stage(IllustrationScopeStage.EXTRACT),
            "route_id": route_id,
            "policy": revision.settings.policy.to_payload(),
        }
    )
    is_composite = len(units) > 1 or any(len(u.get("blocks", ())) > 1 for u in units)
    section_ids = sorted({str(u["section_id"]) for u in units})
    single_section = section_ids[0] if len(section_ids) == 1 else None
    summary = {
        "depth": depth,
        "is_composite": is_composite,
        "expected_source_unit_ids": expected_unit_ids,
        "ordered_block_ids": ordered_block_ids,
        "request_input": request_input,
        "book_id": book_id,
        "conditions_id": conditions_id,
        **extract_meta,
    }
    if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
        return IllustrationScopeSpec(
            stage=IllustrationScopeStage.EXTRACT,
            scope_key=scope_key,
            input_sha256=input_sha256,
            section_id=single_section,
            summary={**summary, "reused_from_scope_id": reusable.id},
            state=IllustrationScopeState.ACCEPTED,
            payload=reusable.payload,
            output_sha256=reusable.output_sha256,
        )
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.EXTRACT,
        scope_key=scope_key,
        input_sha256=input_sha256,
        section_id=single_section,
        summary=summary,
        state=IllustrationScopeState.PENDING,
    )


def _build_alias_scope_spec(
    *,
    scope_key: str,
    pair_entries: Sequence[Mapping[str, Any]],
    depth: int,
    revision: IllustrationSettingsRevision,
    route_id: str,
    reusable: IllustrationScope | None = None,
    deterministic_same_edges: Sequence[tuple[str, str]] | None = None,
) -> IllustrationScopeSpec:
    expected_pair_ids = [str(p["pair_id"]) for p in pair_entries]
    valid_fact_ids = sorted(
        {
            str(f["fact_id"])
            for p in pair_entries
            for side in ("left", "right")
            for f in p[side].get("facts", ())
        }
    )
    request_input = {"pairs": [thaw(p) for p in pair_entries]}
    input_sha256 = canonical_sha(
        {
            "stage": IllustrationScopeStage.ALIAS.value,
            "request_input": request_input,
            "model_reference": revision.settings.model_for_stage(IllustrationScopeStage.ALIAS),
            "route_id": route_id,
            "policy": revision.settings.policy.to_payload(),
        }
    )
    summary: dict[str, Any] = {
        "depth": depth,
        "is_composite": len(pair_entries) > 1,
        "expected_pair_ids": expected_pair_ids,
        "valid_fact_ids": valid_fact_ids,
        "request_input": request_input,
    }
    if deterministic_same_edges is not None:
        summary["deterministic_same_edges"] = [[a, b] for a, b in deterministic_same_edges]
    if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None:
        return IllustrationScopeSpec(
            stage=IllustrationScopeStage.ALIAS,
            scope_key=scope_key,
            input_sha256=input_sha256,
            summary={**summary, "reused_from_scope_id": reusable.id},
            state=IllustrationScopeState.ACCEPTED,
            payload=reusable.payload,
            output_sha256=reusable.output_sha256,
        )
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.ALIAS,
        scope_key=scope_key,
        input_sha256=input_sha256,
        summary=summary,
        state=IllustrationScopeState.PENDING,
    )


def _extract_pinned_deterministic_edges(alias_scopes: Sequence[IllustrationScope]) -> list[tuple[str, str]] | None:
    """Read pinned deterministic pre-links from persisted `ALIAS` scopes, or `None` for legacy scopes."""
    for scope in sorted(alias_scopes, key=lambda sc: sc.scope_key):
        if "deterministic_same_edges" in scope.summary:
            raw = scope.summary.get("deterministic_same_edges")
            return [(str(p[0]), str(p[1])) for p in raw if isinstance(p, (list, tuple)) and len(p) == 2] if isinstance(raw, (list, tuple)) else []
    return None


def _build_bounded_design_input(
    *,
    entity: Mapping[str, Any],
    facts: Sequence[Mapping[str, Any]],
    sizer: RequestWireSizer,
    book_id: str,
    conditions_id: str | None,
    policy: IllustrationPolicy,
    style: str = ILLUSTRATION_STYLE_MONOCHROME_INK,
    glossary_terms_ru: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Deterministically bound entity facts for DESIGN to `policy.initial_target_bytes`.

    Sends ONLY deduplicated `permanent` facts sorted by `(position_key, fact_id)` whenever
    any exist (counting omitted non-permanent facts in `omitted_episodic_count` /
    `omitted_fact_count`). Only when an entity has no permanent facts at all does it pass
    bounded non-permanent context with `"non_permanent_context_only": True`.
    """
    entity_kind = str(entity["entity_kind"])
    allowed_traits = list(closed_traits_for_kind(entity_kind))

    # Deduplicate by (temporal_scope, description_ru, description_en) keeping earliest position_key.
    seen_desc: set[tuple[str, str, str]] = set()
    deduped: list[Mapping[str, Any]] = []
    for f in sorted(facts, key=lambda x: (str(x["position_key"]), str(x["fact_id"]))):
        sig = (
            str(f["temporal_scope"]),
            str(f["description_ru"]).strip().casefold(),
            str(f["description_en"]).strip().casefold(),
        )
        if sig in seen_desc:
            continue
        seen_desc.add(sig)
        deduped.append(f)

    permanent_facts = [f for f in deduped if str(f["temporal_scope"]) == "permanent"]
    non_permanent_facts = [f for f in deduped if str(f["temporal_scope"]) != "permanent"]
    non_permanent_context_only = bool(not permanent_facts and non_permanent_facts)

    priority = {"permanent": 0, "state_change": 1, "episodic": 2}
    if permanent_facts:
        ordered = permanent_facts
        omitted_episodic = len(non_permanent_facts)
        omitted_total = len(non_permanent_facts)
    else:
        ordered = sorted(
            non_permanent_facts,
            key=lambda x: (
                priority.get(str(x["temporal_scope"]), 3),
                str(x["position_key"]),
                str(x["fact_id"]),
            ),
        )
        omitted_episodic = 0
        omitted_total = 0

    def _compact_fact(f: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "fact_id": str(f["fact_id"]),
            "temporal_scope": str(f["temporal_scope"]),
            "position_key": str(f["position_key"]),
            "description_ru": str(f["description_ru"]),
            "description_en": str(f["description_en"]),
        }

    included: list[dict[str, Any]] = []

    def _make_payload(
        cur_facts: Sequence[Mapping[str, Any]],
        omit_ep: int,
        omit_all: int,
        cur_glossary: Mapping[str, str] | None = None,
        cur_episodic_context: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        raw_aliases = entity.get("aliases") or ()
        bounded_aliases = [
            str(a).strip()
            for a in raw_aliases
            if a is not None and str(a).strip()
        ][:8]
        payload: dict[str, Any] = {
            "entity_id": str(entity["entity_id"]),
            "canonical_name": str(entity["canonical_name"]),
            "aliases": bounded_aliases,
            "entity_kind": entity_kind,
            "style": style,
            "allowed_traits": allowed_traits,
            "non_permanent_context_only": non_permanent_context_only,
            "facts": list(cur_facts),
            "omitted_episodic_count": omit_ep,
            "omitted_fact_count": omit_all,
        }
        if cur_episodic_context:
            payload["episodic_context_only"] = list(cur_episodic_context)
        if cur_glossary:
            payload["glossary_terms_ru"] = {str(k): str(v) for k, v in cur_glossary.items()}
        return payload

    target_bytes = policy.initial_target_bytes
    for idx, fact in enumerate(ordered):
        candidate_fact = _compact_fact(fact)
        remaining = ordered[idx + 1 :]
        rem_ep = sum(1 for r in remaining if r["temporal_scope"] != "permanent")
        payload = _make_payload(
            [*included, candidate_fact],
            omitted_episodic + rem_ep,
            omitted_total + len(remaining),
        )
        req = IllustrationContext.build_for_kind(
            kind=LLMResponseKind.ILLUSTRATION_DESIGN,
            stage=IllustrationScopeStage.DESIGN,
            input_payload=payload,
            book_id=book_id,
            conditions_id=conditions_id,
            policy=policy,
        )
        if sizer.measure(req).size_bytes <= target_bytes:
            included.append(candidate_fact)
        else:
            omitted_total += 1
            if fact["temporal_scope"] != "permanent":
                omitted_episodic += 1

    episodic_context: list[dict[str, Any]] = []
    if len(permanent_facts) == 1:
        earliest_episodic = [
            f for f in non_permanent_facts if str(f.get("temporal_scope", "")) == "episodic"
        ][:2]
        for ep_fact in earliest_episodic:
            cand_ep = _compact_fact(ep_fact)
            ep_payload = _make_payload(
                included,
                omitted_episodic,
                omitted_total,
                cur_episodic_context=[*episodic_context, cand_ep],
            )
            ep_req = IllustrationContext.build_for_kind(
                kind=LLMResponseKind.ILLUSTRATION_DESIGN,
                stage=IllustrationScopeStage.DESIGN,
                input_payload=ep_payload,
                book_id=book_id,
                conditions_id=conditions_id,
                policy=policy,
            )
            if sizer.measure(ep_req).size_bytes <= target_bytes:
                episodic_context.append(cand_ep)

    bounded_glossary: dict[str, str] = {}
    if glossary_terms_ru:
        def _build_gloss_req(cur_glossary: dict[str, str]) -> LLMRequest[Any]:
            return IllustrationContext.build_for_kind(
                kind=LLMResponseKind.ILLUSTRATION_DESIGN,
                stage=IllustrationScopeStage.DESIGN,
                input_payload=_make_payload(
                    included,
                    omitted_episodic,
                    omitted_total,
                    cur_glossary,
                    cur_episodic_context=episodic_context,
                ),
                book_id=book_id,
                conditions_id=conditions_id,
                policy=policy,
            )

        bounded_glossary = fit_glossary_terms_to_wire_budget(
            glossary_terms_ru,
            build_request=_build_gloss_req,
            sizer=sizer,
            target_bytes=target_bytes,
        )

    return _make_payload(
        included,
        omitted_episodic,
        omitted_total,
        bounded_glossary,
        cur_episodic_context=episodic_context,
    )


def _raw_entity_names(entity: Mapping[str, Any]) -> list[str]:
    aliases, alias_tr = entity.get("aliases"), entity.get("alias_translations_ru")
    raw = (
        entity.get("canonical_name"), *(aliases if isinstance(aliases, (list, tuple, set)) else ()),
        entity.get("glossary_translation_ru"), *(alias_tr.values() if isinstance(alias_tr, Mapping) else ()),
    )
    return list(dict.fromkeys(str(n).strip() for n in raw if n is not None and str(n).strip()))


def _card_forbidden_names(names: Sequence[str]) -> tuple[str, ...]:
    preps = (_INNER_CONNECTOR_WORDS - {"the", "a", "an"}) | {"with", "from", "who", "из", "в", "на", "с", "у", "к", "от", "по", "и", "или"}
    generic = _HONORIFICS | _BLOCKING_STOPWORDS | _LEADING_GENERIC_WORDS | _INNER_CONNECTOR_WORDS | _CARD_EXTRA_GENERIC_TOKENS
    wrappers = generic - preps
    forbidden: set[str] = set()

    def _is_color(tok: str) -> bool:
        return tok in _CARD_NEUTRAL_COLOR_TOKENS or bool(find_monochrome_color_word(tok, strict_palette=True))

    for raw in names:
        normalized = normalize_name_token(str(raw).replace("-", " "))
        tokens = normalized.split()
        if not tokens or all(tok in generic for tok in tokens):
            continue
        if len(tokens) > 1 and any(tok in generic for tok in tokens) and not any(tok in _HONORIFICS for tok in tokens) and all(tok in generic or _is_color(tok) for tok in tokens):
            continue
        forbidden.add(normalized)
        lo = next((i for i, tok in enumerate(tokens) if tok not in wrappers), len(tokens))
        hi = len(tokens)
        if "the" in tokens[lo + 1 :]:
            the_idx = tokens.index("the", lo + 1)
            if the_idx + 1 < hi and all(tok in wrappers for tok in tokens[the_idx + 1 :]):
                hi = the_idx
        core = tokens[lo:hi]
        if core and core != tokens and core[0] not in preps and core[-1] not in preps:
            core_text = " ".join(core)
            if len(core) > 1 or not _is_color(core_text):
                forbidden.add(core_text)
    return tuple(sorted(forbidden))


def _has_usable_card_description(description: Any, forbidden_names: Sequence[str]) -> bool:
    cleaned = description.strip() if isinstance(description, str) else ""
    return bool(cleaned and len(cleaned) <= 120 and not has_cyrillic(cleaned) and not _contains_entity_name(cleaned, forbidden_names))


def _contains_entity_name(text: str, names: Sequence[str]) -> bool:
    normalized = f" {normalize_name_token(text.replace('-', ' '))} "
    normalized_names = (normalize_name_token(name.replace("-", " ")) for name in names)
    return any(f" {name} " in normalized for name in normalized_names if name)


def _card_inputs(
    entity: Mapping[str, Any], facts: Sequence[dict[str, Any]], style: str,
) -> list[tuple[str, dict[str, Any], dict[str, str]]]:
    _, _, keys_at_position, forms, colliding = _canonicalize_form_timeline(
        [(None, raw) for raw in entity["forms"]], preserve_custom_keys=True,
    )
    positions = sorted(keys_at_position)
    names = _card_forbidden_names(_raw_entity_names(entity))
    permanent_by_form: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fact in facts:
        if fact["temporal_scope"] != "permanent":
            continue
        form_key = fact["form_key"]
        if positions and (form_key is None or (form_key not in forms and (form_key == LEGACY_HUMAN_FORM_KEY or form_key in colliding))):
            index = max(0, bisect_right(positions, fact["position_key"]) - 1)
            candidates = keys_at_position[positions[index]]
            form_key = next(iter(candidates)) if len(candidates) == 1 else None
        if form_key in forms:
            permanent_by_form[form_key].append(fact)
    inputs: list[tuple[str, dict[str, Any], dict[str, str]]] = []
    for form_key, form in sorted(forms.items()):
        cutoff = form["known_at_position_key"]
        occupied: set[str] = set()
        superseded_clears: set[str] = set()
        cleared_slots: set[str] = set()
        applicable: list[dict[str, Any]] = []
        fact_aliases: dict[str, str] = {}
        ordered_facts = sorted(permanent_by_form.get(form_key, ()), key=lambda f: (str(f["position_key"]), str(f["fact_id"])))
        for fact in reversed(ordered_facts):
            slots = fact["slots"]
            if fact["position_key"] > cutoff or not slots or occupied.intersection(slots):
                continue
            description = fact["description_en"]
            has_safe_description = _has_usable_card_description(description, names)
            if fact["operation"] == "set":
                if cleared_slots.intersection(slots):
                    continue
                if not has_safe_description:
                    superseded_clears.update(slots)
                    continue
            elif superseded_clears.intersection(slots):
                cleared_slots.update(slots)
                continue
            occupied.update(slots)
            alias = f"f{len(fact_aliases) + 1}"
            fact_aliases[alias] = fact["fact_id"]
            part = {"fact_id": alias, "slots": slots, "operation": fact["operation"]}
            if has_safe_description:
                part["description_en"] = description.strip()
            applicable.append(part)
        form_class = form["form_class_en"]
        inputs.append((cutoff, {
            "form_key": form_key, "family": form["family"],
            "form_class_en": None if (not form_class or _contains_entity_name(form_class, names)) else form_class,
            "age_band": form["age_band"], "style": style, "facts": applicable,
        }, fact_aliases))
    return inputs


def _build_design_scope_spec(
    *,
    entity: Mapping[str, Any],
    request_input: Mapping[str, Any],
    revision: IllustrationSettingsRevision,
    route_id: str,
    design_cutoff: str | None = None,
    fact_aliases: Mapping[str, str] | None = None,
) -> IllustrationScopeSpec:
    entity_id = str(entity["entity_id"])
    entity_kind = str(entity["entity_kind"])
    entity_names = _raw_entity_names(entity)
    form_key = request_input.get("form_key")
    scope_key = f"card:{entity_id}:{form_key}" if form_key else f"design:{entity_id}"
    forbidden_names = _card_forbidden_names(entity_names) if form_key else ()
    input_sha256 = canonical_sha(
        {
            "stage": IllustrationScopeStage.DESIGN.value,
            **({
                "card_key": scope_key, "card_rules_version": _DESIGN_CARD_RULES_VERSION,
                "forbidden_names": list(forbidden_names), "fact_aliases": fact_aliases, "cutoff": design_cutoff,
            } if form_key else {}),
            "request_input": thaw(request_input),
            "model_reference": revision.settings.model_for_stage(IllustrationScopeStage.DESIGN),
            "route_id": route_id,
            "style": revision.settings.style,
            "policy": revision.settings.policy.to_payload(),
        }
    )
    summary = {
        "depth": 0,
        "is_composite": False,
        "entity_id": entity_id,
        "entity_kind": entity_kind,
        "entity_names": entity_names,
        "style": revision.settings.style,
        "allowed_traits": list(closed_traits_for_kind(entity_kind)),
        **({"card_rules_version": _DESIGN_CARD_RULES_VERSION} if form_key else {}),
        **({"design_cutoff_position_key": design_cutoff, "fact_aliases": fact_aliases} if design_cutoff else {}),
        "request_input": thaw(request_input),
    }
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.DESIGN,
        scope_key=scope_key,
        input_sha256=input_sha256,
        summary=summary,
        state=IllustrationScopeState.PENDING,
    )


_BATCH_CARD_META_KEYS = frozenset({"card_id", "card_key", "card_input_sha256", "batch_fact_aliases"})


def _single_design_scope_spec_from_entry(entry: Mapping[str, Any], *, depth: int = 0) -> IllustrationScopeSpec:
    summary = {k: thaw(v) for k, v in entry.items() if k not in _BATCH_CARD_META_KEYS}
    summary.setdefault("allowed_traits", list(closed_traits_for_kind(str(entry["entity_kind"]))))
    summary.setdefault("card_rules_version", _DESIGN_CARD_RULES_VERSION)
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.DESIGN, scope_key=str(entry["card_key"]),
        input_sha256=str(entry["card_input_sha256"]), summary={**summary, "depth": depth, "is_composite": False},
    )


def _build_design_batch_wire_cards(
    entries: Sequence[Mapping[str, Any]], *, style: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    wire_cards, summary_cards = [], []
    for idx, entry in enumerate(entries, start=1):
        cid, req, orig = f"c{idx}", entry["request_input"], entry.get("fact_aliases") or {}
        wire_cards.append({
            "card_id": cid, **{k: req[k] for k in ("form_key", "family", "form_class_en", "age_band")},
            "facts": [{**thaw(f), "fact_id": f"{cid}_{f['fact_id']}"} for f in req.get("facts", ())],
        })
        summary_cards.append({
            **thaw(entry), "card_id": cid, "style": str(entry.get("style", style)),
            "card_rules_version": entry.get("card_rules_version", _DESIGN_CARD_RULES_VERSION),
            "fact_aliases": dict(orig), "batch_fact_aliases": {f"{cid}_{a}": str(fid) for a, fid in orig.items()},
        })
    return {"style": style, "cards": wire_cards}, summary_cards


def _build_design_batch_scope_spec(
    *, scope_key: str, entries: Sequence[Mapping[str, Any]], depth: int,
    revision: IllustrationSettingsRevision, route_id: str,
) -> IllustrationScopeSpec:
    style = revision.settings.style
    request_input, summary_cards = _build_design_batch_wire_cards(entries, style=style)
    input_sha256 = canonical_sha({
        "stage": IllustrationScopeStage.DESIGN.value, "contract_version": 3, "card_rules_version": _DESIGN_CARD_RULES_VERSION,
        "cards": [{k: c[k] for k in ("card_id", "card_key", "card_input_sha256")} for c in summary_cards],
        "request_input": request_input, "style": style, "route_id": route_id,
        "model_reference": revision.settings.model_for_stage(IllustrationScopeStage.DESIGN),
        "policy": revision.settings.policy.to_payload(),
    })
    return IllustrationScopeSpec(
        stage=IllustrationScopeStage.DESIGN, scope_key=scope_key, input_sha256=input_sha256,
        summary={"depth": depth, "is_composite": len(summary_cards) > 1, "style": style,
                 "card_rules_version": _DESIGN_CARD_RULES_VERSION, "cards": summary_cards, "request_input": request_input},
    )


@dataclass(frozen=True, slots=True)
class _ValidationResult:
    ok: bool
    payload: Mapping[str, Any] | None = None
    reason_code: str = IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
    repair_reason: str = ""
    repair_details: tuple[str, ...] = ()
    request_split: bool = False


class IllustrationReference:
    """Plans and executes the bounded reference registry stages (`extract`, `alias`, `design`, `seal`)."""

    def __init__(
        self,
        unit_of_work: UnitOfWork,
        *,
        source: IllustrationSource,
        runtime: IllustrationRuntimePort,
        id_factory: Callable[[], str] | None = None,
        notify_work_available: Callable[[], None] | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
        plan_chapter_scopes: Callable[..., bool] | None = None,
    ) -> None:
        self._uow = unit_of_work
        self._source = source
        self._runtime = runtime
        self._id_factory = id_factory or _default_id
        self._notify_work_available = notify_work_available
        self._retry_policy = retry_policy or RetryPolicy(max_attempts=3)
        self._sleep = sleep_fn or asyncio.sleep
        self._plan_chapter_scopes = plan_chapter_scopes

    def plan_scopes(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        snapshot: IllustrationSourceSnapshot,
        *,
        id_factory: Callable[[], str] | None = None,
    ) -> bool:
        """Plan initial bounded `EXTRACT` scopes (or advance already-planned reference stages)."""
        revision = tx.illustrations.get_settings(generation.book_id, generation.settings_id)
        if stop_unsupported_generation_in_tx(
            tx,
            generation,
            policy_version=revision.settings.policy.policy_version if revision is not None else None,
        ):
            return False
        factory = id_factory or self._id_factory
        if generation.registry_sha256 is not None:
            return False
        if revision is None or not revision.settings.enabled:
            return False
        existing_extract = tx.illustrations.list_scopes(
            generation.id, stage=IllustrationScopeStage.EXTRACT
        )
        if existing_extract:
            return self._advance_reference_pipeline(
                tx,
                generation,
                revision,
                snapshot,
                id_factory=factory,
            )

        document = tx.documents.get(generation.book_id)
        if document is None:
            return False
        section_by_id = {sec.id: sec for sec in document.ordered_sections}

        section_unit_groups: list[list[dict[str, Any]]] = []
        for entry in snapshot.entries:
            if entry.skipped:
                continue
            sec = section_by_id.get(entry.section_id)
            if sec is None:
                continue
            sec_units = _section_extract_units(entry, sec)
            if sec_units:
                section_unit_groups.append(sec_units)

        if not section_unit_groups:
            # No textual units -> seal empty registry immediately and plan chapter scopes.
            empty_sha = canonical_sha({"kind": "illustration_registry_v1", "items": []})
            sealed_gen = tx.illustrations.seal_registry(
                generation.book_id, generation.id, registry_sha256=empty_sha
            )
            if self._plan_chapter_scopes is not None:
                return bool(
                    self._plan_chapter_scopes(tx, sealed_gen, snapshot, id_factory=factory)
                )
            return False

        sizer = self._runtime.sizer_for(
            revision,
            LLMCallStage.ILLUSTRATION_REFERENCE,
            scope_stage=IllustrationScopeStage.EXTRACT,
        )
        policy = revision.settings.policy
        route_id = self._runtime.route_id()

        def _build_page_req(page_units: Sequence[dict[str, Any]]) -> LLMRequest[Any]:
            return IllustrationContext.build_for_kind(
                kind=LLMResponseKind.ILLUSTRATION_EXTRACT,
                stage=IllustrationScopeStage.EXTRACT,
                input_payload={"units": list(page_units)},
                book_id=snapshot.book_id,
                conditions_id=snapshot.conditions_id,
                policy=policy,
            )

        anchored = policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
        extract_target_bytes = (
            policy.initial_target_bytes
            if anchored
            else min(policy.initial_target_bytes, _MAX_EXTRACT_TARGET_BYTES)
        )
        max_blocks_per_page = (
            _MAX_V2_EXTRACT_BLOCKS_PER_PAGE if anchored else _MAX_EXTRACT_BLOCKS_PER_PAGE
        )
        pages: list[tuple[dict[str, Any], ...]] = []
        for section_units in section_unit_groups:
            has_scenes = any(u.get("scene_id") is not None for u in section_units)
            if anchored:
                max_units = (
                    _MAX_V2_EXTRACT_SCENE_UNITS_PER_PAGE
                    if has_scenes
                    else _MAX_V2_EXTRACT_BLOCK_UNITS_PER_PAGE
                )
            else:
                max_units = (
                    _MAX_EXTRACT_SCENE_UNITS_PER_PAGE
                    if has_scenes
                    else _MAX_EXTRACT_BLOCK_UNITS_PER_PAGE
                )
            pages.extend(
                _pack_extract_section_units(
                    section_units,
                    build_request=_build_page_req,
                    sizer=sizer,
                    target_bytes=extract_target_bytes,
                    max_units=max_units,
                    max_blocks=max_blocks_per_page,
                )
            )
        specs: list[IllustrationScopeSpec] = []
        for page_idx, page_units in enumerate(pages):
            draft = _build_extract_scope_spec(
                scope_key=f"extract:p{page_idx:04d}",
                units=page_units,
                depth=0,
                revision=revision,
                route_id=route_id,
                book_id=snapshot.book_id,
                conditions_id=snapshot.conditions_id,
            )
            reusable = tx.illustrations.find_reusable_scope(
                generation.book_id,
                stage=IllustrationScopeStage.EXTRACT,
                input_sha256=draft.input_sha256,
            )
            if reusable is not None and self._can_reuse_scope_payload(
                IllustrationScopeStage.EXTRACT, draft.summary, reusable
            ):
                draft = _build_extract_scope_spec(
                    scope_key=f"extract:p{page_idx:04d}",
                    units=page_units,
                    depth=0,
                    revision=revision,
                    route_id=route_id,
                    book_id=snapshot.book_id,
                    conditions_id=snapshot.conditions_id,
                    reusable=reusable,
                )
            specs.append(draft)

        scopes = tx.illustrations.upsert_scopes(generation.id, specs)
        dispatched = False
        for scope in scopes:
            if scope.state is IllustrationScopeState.PENDING:
                dispatch_scope_task(
                    tx,
                    scope,
                    generation_id=generation.id,
                    task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                    id_factory=factory,
                    book_id=generation.book_id,
                )
                dispatched = True

        if not dispatched:
            # All extract scopes were reused -> advance immediately to alias/design/seal!
            if self._advance_reference_pipeline(
                tx, generation, revision, snapshot, id_factory=factory
            ):
                dispatched = True
        return dispatched

    async def run_task(self, task: ProcessingTask) -> None:
        """Execute one `PREPARE_ILLUSTRATION_REFERENCE` scope task using 3-tx `ALG-04`."""
        scope_id = task.scope_id
        if not scope_id:
            return
        book_id = task.book_id
        generation_id = task.operation_id.split(":", 1)[0]

        repair_summary: str | None = None
        repairs_used = 0
        activation_calls_used = 0
        first_call = True
        notify_after = False

        while True:
            # ── TX1: verify preconditions, claim/reserve attempt ──
            with self._uow.transaction() as tx:
                scope = tx.illustrations.get_scope(scope_id)
                if scope is None or scope.generation_id != generation_id:
                    return
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                if (
                    gen is None
                    or head.active_generation_id != gen.id
                    or gen.state is IllustrationGenerationState.REVOKED
                ):
                    if not first_call:
                        self._abort_stale_running_scope(
                            tx,
                            scope,
                            task_id=task.id,
                            book_id=book_id,
                            generation_id=generation_id,
                            reason_code=IllustrationReasonCode.STALE_ATTEMPT.value,
                        )
                    return
                revision = tx.illustrations.get_settings(book_id, gen.settings_id)
                if stop_unsupported_generation_in_tx(
                    tx,
                    gen,
                    policy_version=(
                        revision.settings.policy.policy_version if revision is not None else None
                    ),
                ):
                    return
                if (
                    revision is None
                    or head.settings_id != revision.id
                    or not revision.settings.enabled
                ):
                    if not first_call:
                        stale_code = (
                            IllustrationReasonCode.CHANNEL_DISABLED.value
                            if revision is not None and not revision.settings.enabled
                            else IllustrationReasonCode.SETTINGS_CHANGED.value
                        )
                        self._abort_stale_running_scope(
                            tx,
                            scope,
                            task_id=task.id,
                            book_id=book_id,
                            generation_id=generation_id,
                            reason_code=stale_code,
                        )
                    return

                snapshot = self._source.snapshot(tx, book_id)
                if (
                    not snapshot.compatible
                    or (snapshot.source_sha256 is not None and snapshot.source_sha256 != gen.source_sha256)
                    or (
                        gen.manifest_sha256 is not None
                        and snapshot.manifest_sha256 != gen.manifest_sha256
                    )
                ):
                    revoke_active_in_transaction(
                        tx, book_id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
                    )
                    self._supersede_task(tx, task.id)
                    return

                # Check content-addressed reuse before reserving any call!
                if first_call and scope.state is IllustrationScopeState.PENDING:
                    reusable = tx.illustrations.find_reusable_scope(
                        book_id, stage=scope.stage, input_sha256=scope.input_sha256
                    )
                    if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None and self._can_reuse_scope_payload(scope.stage, scope.summary, reusable):
                        tx.illustrations.accept_scope(
                            scope.id,
                            attempt_id=None,
                            expected_input_sha256=scope.input_sha256,
                            payload=reusable.payload,
                            output_sha256=reusable.output_sha256,
                            summary={**thaw(scope.summary), "reused_from_scope_id": reusable.id},
                        )
                        if self._advance_reference_pipeline(
                            tx, gen, revision, snapshot, id_factory=self._id_factory
                        ):
                            notify_after = True
                        else:
                            finalize_generation_state_in_tx(tx, book_id, gen.id)
                        self._mark_task_succeeded(tx, task.id)
                        break

                policy = revision.settings.policy
                try:
                    if first_call:
                        attempt = tx.illustrations.claim_scope(
                            scope.id,
                            task_id=task.id,
                            expected_generation_id=gen.id,
                            max_calls=policy.max_calls_per_scope_activation,
                        )
                    else:
                        attempt = tx.illustrations.begin_next_attempt(
                            scope.id,
                            task_id=task.id,
                            expected_generation_id=gen.id,
                            max_calls=policy.max_calls_per_scope_activation,
                        )
                except IllustrationOwnershipError:
                    return
                except IllustrationLimitError as limit_err:
                    tx.illustrations.fail_scope(
                        scope.id,
                        attempt_id=None,
                        reason_code=limit_err.reason_code,
                    )
                    self._mark_task_failed(tx, task.id, limit_err.reason_code)
                    self._refresh_generation_state(tx, book_id, gen.id, limit_err.reason_code)
                    return

                if gen.state is IllustrationGenerationState.QUEUED:
                    tx.illustrations.update_generation_state(
                        book_id, gen.id, state=IllustrationGenerationState.RUNNING, reason_code=None
                    )

                block_lookup = self._load_block_lookup(tx, book_id, snapshot)
                gen_number = gen.generation_number
                assigned_model = revision.settings.model_for_stage(scope.stage)

            first_call = False
            activation_calls_used += 1

            # ── Outside TX: build request, measure exact wire bytes, validate route ──
            sizer = self._runtime.sizer_for(
                revision, LLMCallStage.ILLUSTRATION_REFERENCE, scope_stage=scope.stage
            )
            request = IllustrationContext.build(
                scope,
                snapshot,
                revision.settings,
                repair_summary=repair_summary,
                attempt_id=attempt.id,
                generation_number=gen_number,
                assigned_model=assigned_model,
            )
            wire = sizer.measure(request)

            is_composite = bool(scope.summary.get("is_composite", False))
            depth = int(scope.summary.get("depth", 0))
            reserve_for_repair = is_composite or (
                scope.stage is IllustrationScopeStage.DESIGN
                and policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
            )
            size_cap = (
                policy.initial_target_bytes
                if repair_summary is None and reserve_for_repair
                else policy.max_request_bytes
            )
            if wire.size_bytes > size_cap:
                notify_after = self._abort_oversized_or_split(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope=scope,
                    attempt_id=attempt.id,
                    revision=revision,
                    is_composite=is_composite,
                    depth=depth,
                    policy=policy,
                    reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                )
                break

            try:
                client = self._runtime.client_for(
                    revision, LLMCallStage.ILLUSTRATION_REFERENCE, scope_stage=scope.stage
                )
            except IllustrationError as route_err:
                with self._uow.transaction() as tx:
                    tx.illustrations.release_reserved_call(
                        attempt.id, reason_code=route_err.reason_code
                    )
                    tx.illustrations.fail_scope(
                        scope.id, attempt_id=None, reason_code=route_err.reason_code
                    )
                    self._mark_task_failed(tx, task.id, route_err.reason_code)
                    self._refresh_generation_state(tx, book_id, generation_id, route_err.reason_code)
                return

            # ── TX2: pre-send gate ──
            with self._uow.transaction() as tx:
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                if (
                    gen is None
                    or head.active_generation_id != gen.id
                    or head.settings_id != revision.id
                    or gen.state is IllustrationGenerationState.REVOKED
                ):
                    try:
                        tx.illustrations.release_reserved_call(
                            attempt.id, reason_code=IllustrationReasonCode.STALE_ATTEMPT.value
                        )
                    except IllustrationOwnershipError:
                        pass
                    return
                if stop_unsupported_generation_in_tx(
                    tx, gen, policy_version=revision.settings.policy.policy_version
                ):
                    return
                try:
                    tx.illustrations.mark_attempt_sent(
                        attempt.id,
                        request_sha256=wire.sha256,
                        request_meta={
                            "stage": scope.stage.value,
                            "model": assigned_model,
                            "wire_bytes": wire.size_bytes,
                            "repair_turn": repairs_used,
                        },
                    )
                except IllustrationOwnershipError:
                    return

            # ── Outside TX: physical LLM call ──
            response: LLMResponse[Any] | None = None
            validation: _ValidationResult | None = None
            call_error: Exception | None = None
            try:
                response = await client.generate(request)
                if response.truncated:
                    raise LLMResponseFormatError(
                        "ответ модели усечён по лимиту токенов", truncated=True
                    )
                payload_for_validation = response.payload
                if scope.stage is IllustrationScopeStage.EXTRACT:
                    raw_input = scope.summary.get("request_input")
                    if isinstance(raw_input, Mapping):
                        _, alias_to_canonical, _ = encode_wire_id_aliases(scope.stage, raw_input)
                        if alias_to_canonical:
                            payload_for_validation = decode_wire_id_aliases(
                                payload_for_validation, alias_to_canonical
                            )
                if getattr(payload_for_validation, "contract_version", 1) != request.contract_version:
                    validation = _ValidationResult(ok=False, repair_reason="неверная версия контракта ответа")
                else:
                    validation = self._validate_response(scope, payload_for_validation, block_lookup)
            except Exception as err:
                call_error = err

            # Decide outcome before TX3
            if call_error is not None:
                if response is not None:
                    record_rejection(self._uow, response, call_error)
                if is_context_limit_error(call_error):
                    if is_composite:
                        notify_after = self._handle_post_send_split(
                            book_id=book_id,
                            generation_id=generation_id,
                            task_id=task.id,
                            scope=scope,
                            attempt_id=attempt.id,
                            revision=revision,
                            depth=depth,
                            policy=policy,
                            fail_reason=IllustrationReasonCode.CONTEXT_LIMIT.value,
                        )
                        break
                    self._finalize_scope_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    )
                    return

                if is_truncated_error(call_error):
                    if is_composite:
                        notify_after = self._handle_post_send_split(
                            book_id=book_id,
                            generation_id=generation_id,
                            task_id=task.id,
                            scope=scope,
                            attempt_id=attempt.id,
                            revision=revision,
                            depth=depth,
                            policy=policy,
                            fail_reason=IllustrationReasonCode.PROVIDER_TRUNCATED.value,
                        )
                        break
                    if self._can_continue_activation(
                        activation_calls_used, scope.id, book_id, policy
                    ):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.FAILED,
                                outcome={
                                    "reason_code": IllustrationReasonCode.PROVIDER_TRUNCATED.value
                                },
                            )
                        repair_summary = (
                            "Предыдущий ответ был обрезан по длине. "
                            "Верни компактный валидный JSON без повторов и лишних пробелов."
                        )
                        continue
                    self._finalize_scope_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.PROVIDER_TRUNCATED.value,
                    )
                    return

                if is_transient_error(call_error):
                    if self._can_continue_activation(activation_calls_used, scope.id, book_id, policy):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.FAILED,
                                outcome={"reason_code": IllustrationReasonCode.PROVIDER_ERROR.value},
                            )
                        decision = self._retry_policy.decide(
                            call_error, attempts=activation_calls_used
                        )
                        await self._sleep(decision.backoff_seconds)
                        continue
                    self._finalize_scope_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.PROVIDER_ERROR.value,
                    )
                    return

                if isinstance(call_error, LLMResponseFormatError):
                    err_detail = str(call_error)
                    if (
                        repairs_used < policy.max_repair_turns
                        and self._can_continue_activation(activation_calls_used, scope.id, book_id, policy)
                    ):
                        with self._uow.transaction() as tx:
                            tx.illustrations.record_attempt_outcome(
                                attempt.id,
                                state=IllustrationAttemptState.REJECTED,
                                outcome={
                                    "reason_code": IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                                    "detail": compact_safe_detail(err_detail, max_bytes=256),
                                },
                            )
                        repairs_used += 1
                        repair_summary = err_detail
                        continue
                    if scope.stage in {IllustrationScopeStage.EXTRACT, IllustrationScopeStage.DESIGN} and is_composite:
                        notify_after = self._handle_post_send_split(
                            book_id=book_id,
                            generation_id=generation_id,
                            task_id=task.id,
                            scope=scope,
                            attempt_id=attempt.id,
                            revision=revision,
                            depth=depth,
                            policy=policy,
                            fail_reason=IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                            detail=err_detail,
                        )
                        break
                    self._finalize_scope_failure(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope_id=scope.id,
                        attempt_id=attempt.id,
                        reason_code=IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                        detail=err_detail,
                    )
                    return

                fallback_reason = (
                    IllustrationReasonCode.ROUTE_UNAVAILABLE.value
                    if is_incompatible_route_error(call_error)
                    else IllustrationReasonCode.PROVIDER_ERROR.value
                )
                self._finalize_scope_failure(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope_id=scope.id,
                    attempt_id=attempt.id,
                    reason_code=fallback_reason,
                )
                return

            assert validation is not None
            if validation.request_split:
                split_detail = "модель запросила дробление (complete=false)"
                if response is not None:
                    record_rejection(self._uow, response, ResultValidationError(split_detail))
                if is_composite:
                    notify_after = self._handle_post_send_split(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope=scope,
                        attempt_id=attempt.id,
                        revision=revision,
                        depth=depth,
                        policy=policy,
                        fail_reason=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                        detail=split_detail,
                    )
                    break
                self._finalize_scope_failure(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope_id=scope.id,
                    attempt_id=attempt.id,
                    reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    detail=split_detail,
                )
                return

            if not validation.ok:
                non_empty_details = [d for d in validation.repair_details if d and d.strip()]
                detail_text = (
                    f"{validation.repair_reason}: {'; '.join(non_empty_details)}"
                    if non_empty_details
                    else validation.repair_reason
                )
                if response is not None:
                    record_rejection(self._uow, response, ResultValidationError(detail_text))
                if (
                    repairs_used < policy.max_repair_turns
                    and self._can_continue_activation(activation_calls_used, scope.id, book_id, policy)
                ):
                    with self._uow.transaction() as tx:
                        tx.illustrations.record_attempt_outcome(
                            attempt.id,
                            state=IllustrationAttemptState.REJECTED,
                            outcome={
                                "reason_code": validation.reason_code,
                                "detail": compact_safe_detail(detail_text, max_bytes=256),
                            },
                        )
                    repairs_used += 1
                    repair_summary = detail_text
                    continue
                if scope.stage in {IllustrationScopeStage.EXTRACT, IllustrationScopeStage.DESIGN} and is_composite:
                    notify_after = self._handle_post_send_split(
                        book_id=book_id,
                        generation_id=generation_id,
                        task_id=task.id,
                        scope=scope,
                        attempt_id=attempt.id,
                        revision=revision,
                        depth=depth,
                        policy=policy,
                        fail_reason=validation.reason_code,
                        detail=detail_text,
                    )
                    break
                self._finalize_scope_failure(
                    book_id=book_id,
                    generation_id=generation_id,
                    task_id=task.id,
                    scope_id=scope.id,
                    attempt_id=attempt.id,
                    reason_code=validation.reason_code,
                    detail=detail_text,
                )
                return

            # ── TX3: conditional acceptance + pipeline advancement ──
            assert validation.payload is not None
            output_sha256 = canonical_sha(validation.payload)
            with self._uow.transaction() as tx:
                head = tx.illustrations.get_head(book_id)
                gen = tx.illustrations.get_generation(book_id, generation_id)
                cur_revision = tx.illustrations.get_settings(book_id, revision.id)
                stale_reason: str | None = None
                if gen is None or gen.state is IllustrationGenerationState.REVOKED:
                    stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
                elif head.active_generation_id != gen.id or head.settings_id != revision.id:
                    stale_reason = IllustrationReasonCode.SETTINGS_CHANGED.value
                elif cur_revision is None or not cur_revision.settings.enabled:
                    stale_reason = IllustrationReasonCode.CHANNEL_DISABLED.value
                elif cur_revision.settings.policy.policy_version != ILLUSTRATION_POLICY_VERSION:
                    stop_unsupported_generation_in_tx(
                        tx, gen, policy_version=cur_revision.settings.policy.policy_version
                    )
                    stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
                else:
                    cur_snap = self._source.snapshot(tx, book_id)
                    if (
                        not cur_snap.compatible
                        or (cur_snap.source_sha256 is not None and cur_snap.source_sha256 != gen.source_sha256)
                        or (
                            gen.manifest_sha256 is not None
                            and cur_snap.manifest_sha256 != gen.manifest_sha256
                        )
                    ):
                        stale_reason = IllustrationReasonCode.SOURCE_CHANGED.value

                if stale_reason is not None:
                    tx.illustrations.record_attempt_outcome(
                        attempt.id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": stale_reason},
                    )
                    finalize_response(self._uow, response, "stale", transaction=tx)
                    if stale_reason == IllustrationReasonCode.SOURCE_CHANGED.value:
                        revoke_active_in_transaction(
                            tx, book_id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
                        )
                    elif stale_reason != IllustrationReasonCode.STALE_ATTEMPT.value:
                        try:
                            tx.illustrations.fail_scope(
                                scope.id,
                                attempt_id=None,
                                reason_code=stale_reason,
                            )
                        except IllustrationOwnershipError:
                            pass
                        finalize_generation_state_in_tx(
                            tx, book_id, generation_id, fallback_reason=stale_reason
                        )
                    self._supersede_task(tx, task.id)
                    return

                try:
                    tx.illustrations.accept_scope(
                        scope.id,
                        attempt_id=attempt.id,
                        expected_input_sha256=scope.input_sha256,
                        payload=validation.payload,
                        output_sha256=output_sha256,
                        summary=scope.summary,
                    )
                except IllustrationOwnershipError:
                    tx.illustrations.record_attempt_outcome(
                        attempt.id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                    )
                    finalize_response(self._uow, response, "stale", transaction=tx)
                    return

                finalize_response(self._uow, response, "accepted", transaction=tx)

                assert gen is not None
                if self._advance_reference_pipeline(
                    tx, gen, revision, cur_snap, id_factory=self._id_factory
                ):
                    notify_after = True
                else:
                    finalize_generation_state_in_tx(tx, book_id, gen.id)
                self._mark_task_succeeded(tx, task.id)
                break

        if notify_after and self._notify_work_available is not None:
            self._notify_work_available()

    def _can_continue_activation(
        self,
        activation_calls_used: int,
        scope_id: str,
        book_id: str,
        policy: IllustrationPolicy,
    ) -> bool:
        if activation_calls_used >= policy.max_calls_per_scope_activation:
            return False
        with self._uow.transaction() as tx:
            scope = tx.illustrations.get_scope(scope_id)
            if scope is None:
                return False
            gen = tx.illustrations.get_generation(book_id, scope.generation_id)
            if gen is None:
                return False
            return (gen.calls_reserved + gen.calls_sent) < policy.max_calls_per_generation

    def _load_block_lookup(
        self,
        tx: UnitOfWork,
        book_id: str,
        snapshot: IllustrationSourceSnapshot,
    ) -> dict[str, tuple[int, int, DocumentBlock]]:
        document = tx.documents.get(book_id)
        if document is None:
            return {}
        order_by_sec = {e.section_id: e.order for e in snapshot.entries}
        lookup: dict[str, tuple[int, int, DocumentBlock]] = {}
        for sec in document.ordered_sections:
            sec_order = order_by_sec.get(sec.id, sec.order)
            for b_idx, blk in enumerate(textual_blocks(sec)):
                lookup[blk.id] = (sec_order, b_idx, blk)
        return lookup

    def _validate_response(
        self,
        scope: IllustrationScope,
        payload: Any,
        block_lookup: Mapping[str, tuple[int, int, DocumentBlock]],
    ) -> _ValidationResult:
        if scope.stage is IllustrationScopeStage.EXTRACT:
            if not isinstance(payload, (IllustrationExtractResponse, IllustrationExtractV2Response)):
                return _ValidationResult(ok=False, repair_reason="ожидался ответ извлечения")
            return self._validate_extract(scope, payload, block_lookup)
        if scope.stage is IllustrationScopeStage.ALIAS:
            if not isinstance(payload, IllustrationAliasResponse):
                return _ValidationResult(ok=False, repair_reason="ожидался ответ сверки имён")
            return self._validate_alias(scope, payload)
        if scope.stage is IllustrationScopeStage.DESIGN:
            if isinstance(payload, IllustrationDesignBatchV2Response):
                return self._validate_design_batch(scope, payload)
            if isinstance(payload, IllustrationDesignV2Response):
                return self._validate_card(scope, payload)
            if not isinstance(payload, IllustrationDesignResponse):
                return _ValidationResult(ok=False, repair_reason="ожидался ответ черт образа")
            return self._validate_design(scope, payload)
        return _ValidationResult(ok=False, repair_reason="неподдерживаемый этап справочника")

    def _validate_extract(
        self,
        scope: IllustrationScope,
        dto: IllustrationExtractResponse | IllustrationExtractV2Response,
        block_lookup: Mapping[str, tuple[int, int, DocumentBlock]],
    ) -> _ValidationResult:
        if not dto.complete:
            return _ValidationResult(ok=False, request_split=True)

        expected_units = set(str(u) for u in scope.summary.get("expected_source_unit_ids", ()))
        covered_units = set(dto.covered_source_unit_ids)
        if covered_units != expected_units:
            missing = sorted(expected_units - covered_units)
            extra = sorted(covered_units - expected_units)
            return _ValidationResult(
                ok=False,
                repair_reason="неполный или лишний список covered_source_unit_ids при complete=true",
                repair_details=(
                    f"пропущены={missing[:4]}" if missing else "",
                    f"лишние={extra[:4]}" if extra else "",
                ),
            )

        allowed_blocks = set(str(b) for b in scope.summary.get("ordered_block_ids", ()))
        resolved_mentions: list[dict[str, Any]] = []
        mention_ids: set[str] = set()
        for m in dto.mentions:
            if m.mention_id in mention_ids:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"дублируется mention_id {m.mention_id}",
                )
            block_id = m.evidence.block_id if isinstance(m, IllustrationMentionV2DTO) else m.quote_block_id
            if block_id not in allowed_blocks or block_id not in block_lookup:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"упоминание {m.mention_id} ссылается на недопустимый блок {block_id}",
                )
            sec_order, blk_order, blk = block_lookup[block_id]
            if isinstance(m, IllustrationMentionV2DTO):
                res = resolve_text_evidence(blk, m.evidence, section_order=sec_order, block_order=blk_order)
                if res.status != "resolved":
                    return _ValidationResult(
                        ok=False,
                        repair_reason=text_evidence_repair_reason(res, m.evidence, subject=f"Упоминание {m.mention_id}"),
                    )
            else:
                res = resolve_quote_anchor(blk, m.quote, section_order=sec_order, block_order=blk_order)
            if res.status == "ambiguous":
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"цитата для {m.mention_id} повторяется в блоке {block_id}; дай более длинную уникальную подстроку",
                )
            if res.status != "resolved" or res.anchor is None or res.position_key is None:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"цитата для {m.mention_id} не найдена в блоке {block_id}",
                )
            mention_ids.add(m.mention_id)
            mention_key = f"{scope.scope_key}::{m.mention_id}"
            mention = {
                "mention_id": m.mention_id,
                "mention_key": mention_key,
                "name": m.name.strip(),
                "entity_kind": m.entity_kind,
                "alias_of_hint": (m.alias_of_hint.strip() or None) if m.alias_of_hint else None,
                "block_id": res.anchor.block_id,
                "char_start": res.anchor.start,
                "char_end": res.anchor.end,
                "quote": res.anchor.quote,
                "position_key": res.known_at_position_key or res.position_key,
            }
            if isinstance(m, IllustrationMentionV2DTO):
                if not _contains_entity_name(m.evidence.evidence_text, (m.name,)):
                    return _ValidationResult(ok=False, repair_reason=f"название {m.mention_id} должно быть в опорном фрагменте")
                mention["occurrence_key"] = occurrence_key(res.anchor, m.entity_kind)
                if m.form is not None:
                    form_block = m.form.evidence.block_id
                    if form_block not in allowed_blocks or form_block not in block_lookup:
                        return _ValidationResult(ok=False, repair_reason=f"недопустимый блок облика {form_block}")
                    section, order, block = block_lookup[form_block]
                    proof = resolve_text_evidence(block, m.form.evidence, section_order=section, block_order=order)
                    if proof.anchor is None or proof.known_at_position_key is None:
                        return _ValidationResult(
                            ok=False,
                            repair_reason=text_evidence_repair_reason(
                                proof, m.form.evidence, subject=f"Облик упоминания {m.mention_id}",
                            ),
                        )
                    form_class = m.form.form_class_en.strip()
                    if not form_class or has_cyrillic(form_class):
                        return _ValidationResult(ok=False, repair_reason="для облика нужен общий класс на английском")
                    family = _normalize_exact_human_form_family(m.form.family, form_class)
                    raw_form: dict[str, Any] = {
                        "form_key": build_form_key(family, form_class, m.form.age_band),
                        "family": family,
                        "form_class_en": form_class,
                        "age_band": m.form.age_band,
                        "known_at_position_key": max(mention["position_key"], proof.known_at_position_key),
                        "source": asdict(proof.anchor),
                    }
                    if _is_time_jump_form(raw_form):
                        raw_form["form_key"] = TIME_JUMP_FORM_KEY
                        raw_form["known_at_position_key"] = proof.known_at_position_key
                    mention["form"] = raw_form
            resolved_mentions.append(mention)

        forms_by_mention_id = {m["mention_id"]: m["form"] for m in resolved_mentions if "form" in m}
        resolved_facts: list[dict[str, Any]] = []
        fact_ids: set[str] = set()
        for f in dto.facts:
            if f.fact_id in fact_ids:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"дублируется fact_id {f.fact_id}",
                )
            if f.subject_mention_id not in mention_ids:
                return _ValidationResult(
                    ok=False,
                    repair_reason=(
                        f"факт {f.fact_id} ссылается на неизвестный subject_mention_id "
                        f"{f.subject_mention_id}; укажи mention_id из массива mentions этого же ответа"
                    ),
                )
            block_id = f.evidence.block_id if isinstance(f, IllustrationFactV2DTO) else f.quote_block_id
            if block_id not in allowed_blocks or block_id not in block_lookup:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"факт {f.fact_id} ссылается на недопустимый блок {block_id}",
                )
            sec_order, blk_order, blk = block_lookup[block_id]
            if isinstance(f, IllustrationFactV2DTO):
                res = resolve_text_evidence(blk, f.evidence, section_order=sec_order, block_order=blk_order)
                if res.status != "resolved":
                    return _ValidationResult(
                        ok=False,
                        repair_reason=text_evidence_repair_reason(res, f.evidence, subject=f"Факт {f.fact_id}"),
                    )
            else:
                res = resolve_quote_anchor(blk, f.quote, section_order=sec_order, block_order=blk_order)
            if res.status == "ambiguous":
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"цитата факта {f.fact_id} повторяется в блоке {block_id}; дай более длинную уникальную подстроку",
                )
            if res.status != "resolved" or res.anchor is None or res.position_key is None:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"цитата факта {f.fact_id} не найдена в блоке {block_id}",
                )
            if has_cyrillic(f.description_en):
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"description_en факта {f.fact_id} должен быть написан строго на английском языке без кириллицы",
                )
            fact_ids.add(f.fact_id)
            fact_key = f"{scope.scope_key}::{f.fact_id}"
            temporal_scope = f.temporal_scope
            if (
                isinstance(f, IllustrationFactV2DTO)
                and temporal_scope == "state_change"
                and "footwear" in f.slots
                and is_underfootwear_only(f.description_en)
            ):
                temporal_scope = "episodic"
            back_applicable = not isinstance(f, IllustrationFactV2DTO) and f.back_applicable
            future_spoiler = not isinstance(f, IllustrationFactV2DTO) and f.reveals_future_spoiler
            is_back_applicable = temporal_scope == "permanent" and back_applicable and not future_spoiler
            resolved_facts.append(
                {
                    "fact_id": fact_key,
                    "local_fact_id": f.fact_id,
                    "subject_mention_key": f"{scope.scope_key}::{f.subject_mention_id}",
                    "temporal_scope": temporal_scope,
                    "back_applicable": back_applicable,
                    "reveals_future_spoiler": future_spoiler,
                    "is_back_applicable": is_back_applicable,
                    "description_ru": f.description_ru.strip(),
                    "description_en": f.description_en.strip(),
                    "block_id": res.anchor.block_id,
                    "char_start": res.anchor.start,
                    "char_end": res.anchor.end,
                    "quote": res.anchor.quote,
                    "position_key": res.known_at_position_key or res.position_key,
                }
            )
            if isinstance(f, IllustrationFactV2DTO):
                subject_form = forms_by_mention_id.get(f.subject_mention_id)
                resolved_facts[-1].update(
                    slots=list(f.slots), operation=f.operation, known_at_position_key=res.known_at_position_key,
                    form_key=subject_form["form_key"] if subject_form and subject_form.get("family") is not None else None,
                    extract_rules_version=_EXTRACT_RULES_VERSION,
                )

        return _ValidationResult(
            ok=True,
            payload={
                "schema_version": dto.contract_version,
                "covered_source_unit_ids": sorted(covered_units),
                "mentions": resolved_mentions,
                "facts": resolved_facts,
            },
        )

    def _validate_alias(
        self,
        scope: IllustrationScope,
        dto: IllustrationAliasResponse,
    ) -> _ValidationResult:
        expected_ids = set(str(p) for p in scope.summary.get("expected_pair_ids", ()))
        valid_fact_ids = set(str(fid) for fid in scope.summary.get("valid_fact_ids", ()))
        seen: set[str] = set()
        decisions: list[dict[str, Any]] = []
        for dec in dto.decisions:
            if dec.pair_id not in expected_ids:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"неизвестный pair_id {dec.pair_id}",
                )
            if dec.pair_id in seen:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"дублируется pair_id {dec.pair_id}",
                )
            if any(fid not in valid_fact_ids for fid in dec.evidence_fact_ids):
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"неизвестный evidence_fact_id в паре {dec.pair_id}",
                )
            seen.add(dec.pair_id)
            decisions.append(
                {
                    "pair_id": dec.pair_id,
                    "verdict": dec.verdict,
                    "evidence_fact_ids": list(dec.evidence_fact_ids),
                }
            )
        if seen != expected_ids:
            return _ValidationResult(
                ok=False,
                repair_reason="отсутствуют решения для части запрошенных пар",
            )
        decisions.sort(key=lambda d: d["pair_id"])
        return _ValidationResult(
            ok=True,
            payload={"schema_version": 1, "decisions": decisions},
        )

    def _can_reuse_scope_payload(self, stage: IllustrationScopeStage, target: Mapping[str, Any], reusable: IllustrationScope) -> bool:
        if stage is IllustrationScopeStage.EXTRACT and target.get("extract_rules_version") is not None:
            return (
                reusable.payload is not None
                and target.get("extract_rules_version") == _EXTRACT_RULES_VERSION
                and reusable.summary.get("extract_rules_version") == _EXTRACT_RULES_VERSION
                and reusable.summary.get("form_key_rules_version") == target.get("form_key_rules_version")
                and reusable.summary.get("instructions_sha256") == target.get("instructions_sha256")
            )
        req = target.get("request_input")
        is_batch = isinstance(req, Mapping) and isinstance(req.get("cards"), (list, tuple))
        if stage is not IllustrationScopeStage.DESIGN or not (is_batch or (isinstance(req, Mapping) and req.get("form_key"))):
            return True
        validator = self._validate_design_batch if is_batch else self._validate_card
        return (
            reusable.payload is not None and target.get("card_rules_version") == _DESIGN_CARD_RULES_VERSION
            and reusable.summary.get("card_rules_version") == _DESIGN_CARD_RULES_VERSION
            and validator(target, reusable.payload).ok
        )

    @staticmethod
    def _card_dto_from_payload(summary: Mapping[str, Any], payload: Mapping[str, Any]) -> IllustrationDesignV2Response | None:
        request, raw_parts = summary.get("request_input"), payload.get("parts")
        if (not isinstance(request, Mapping) or type(payload.get("schema_version")) is not int or payload.get("schema_version") != 2
                or not isinstance(raw_parts, (list, tuple)) or not raw_parts
                or payload.get("entity_id") != summary.get("entity_id")
                or payload.get("design_cutoff_position_key") != summary.get("design_cutoff_position_key")
                or any(payload.get(k) != request.get(k) for k in ("form_key", "family", "age_band", "form_class_en"))):
            return None
        raw_aliases = summary.get("fact_aliases")
        rev = {str(c): str(a) for a, c in raw_aliases.items()} if isinstance(raw_aliases, Mapping) else {}
        dto_parts: list[IllustrationVisualPartDTO] = []
        for raw in raw_parts:
            if not isinstance(raw, Mapping):
                return None
            slots, fids, desc, orig, assump = (raw.get(k) for k in ("slots", "fact_ids", "description_en", "origin", "assumption_ru"))
            if (not isinstance(slots, (list, tuple)) or not isinstance(fids, (list, tuple)) or not isinstance(desc, str)
                    or orig not in {"source_fact", "design_assumption"} or (assump is not None and not isinstance(assump, str))
                    or any(not isinstance(s, str) or s not in _VALID_VISUAL_SLOTS for s in slots)
                    or any(not isinstance(f, str) or f not in rev for f in fids)):
                return None
            dto_parts.append(IllustrationVisualPartDTO(
                tuple(_VALID_VISUAL_SLOTS[s] for s in slots), desc,
                "source_fact" if orig == "source_fact" else "design_assumption",
                tuple(rev[f] for f in fids), assump,
            ))
        return IllustrationDesignV2Response(str(payload["form_key"]), tuple(dto_parts))

    def _validate_card(
        self,
        scope: IllustrationScope | Mapping[str, Any],
        dto: IllustrationDesignV2Response | Mapping[str, Any],
        *,
        extra_forbidden_names: Sequence[str] = (),
    ) -> _ValidationResult:
        summary = scope.summary if isinstance(scope, IllustrationScope) else scope
        persisted_payload = dto if isinstance(dto, Mapping) else None
        if isinstance(dto, Mapping):
            parsed = self._card_dto_from_payload(summary, dto)
            if parsed is None:
                return _ValidationResult(ok=False, repair_reason="сохранённая карточка не соответствует контракту")
            card_dto = parsed
        else:
            card_dto = dto
        request = summary["request_input"]
        if card_dto.form_key != request["form_key"]:
            return _ValidationResult(ok=False, repair_reason="повтори form_key из запроса")
        if not card_dto.parts:
            return _ValidationResult(ok=False, repair_reason="карточка должна содержать хотя бы одну часть")
        style = str(summary.get("style", request.get("style", ILLUSTRATION_STYLE_MONOCHROME_INK)))
        is_monochrome = style == ILLUSTRATION_STYLE_MONOCHROME_INK
        raw_names = summary.get("entity_names")
        names = _card_forbidden_names(tuple(raw_names) if isinstance(raw_names, (list, tuple, set)) else ())
        extra_forbidden = tuple(dict.fromkeys(n for n in extra_forbidden_names if n))
        all_forbidden_names = tuple(dict.fromkeys((*names, *extra_forbidden))) if extra_forbidden else names
        facts = {fact["fact_id"]: fact for fact in request["facts"]}
        required_facts = {
            fact_id for fact_id, fact in facts.items()
            if fact["operation"] == "set" and _has_usable_card_description(fact.get("description_en"), names)
        }
        reserved_slots = {
            slot for fid, fact in facts.items() if fact["operation"] == "clear" or fid in required_facts for slot in fact["slots"]
        }
        fact_aliases = summary.get("fact_aliases") or {}
        seen_facts: set[str] = set()
        seen_slots: set[str] = set()
        for part in card_dto.parts:
            if (not part.slots or len(part.slots) > 2 or len(set(part.slots)) != len(part.slots)
                    or any(slot not in _VALID_VISUAL_SLOTS for slot in part.slots)
                    or (len(part.slots) == 2 and set(part.slots) != {"upper", "lower"})):
                return _ValidationResult(ok=False, repair_reason="недопустимый набор слотов части карточки")
            description = part.description_en.strip()
            if (not description or len(part.description_en) > 120 or has_cyrillic(description)
                    or _contains_entity_name(description, names)
                    or _contains_entity_name(part.assumption_ru or "", all_forbidden_names)):
                return _ValidationResult(ok=False, repair_reason="используй визуальное описание на английском без имён")
            if is_monochrome and find_monochrome_color_word(description, allowed_names=(), strict_palette=False):
                return _ValidationResult(ok=False, repair_reason="описывай светлоту, контраст и фактуру без названий цветов")
            if seen_slots.intersection(part.slots):
                return _ValidationResult(ok=False, repair_reason="части карточки пересекаются по слотам")
            seen_slots.update(part.slots)
            if part.origin == "design_assumption":
                if extra_forbidden and _contains_entity_name(description, extra_forbidden):
                    return _ValidationResult(ok=False, repair_reason="используй визуальное описание на английском без имён")
                if part.fact_ids or not isinstance(part.assumption_ru, str) or not part.assumption_ru.strip() or len(part.assumption_ru) > 600:
                    return _ValidationResult(ok=False, repair_reason="для допущения требуется пояснение без ссылок на факты")
                if BASIC_CLOTHING_SLOTS.intersection(part.slots):
                    return _ValidationResult(
                        ok=False,
                        repair_reason="допущение запрещено в слотах одежды upper, lower, footwear; используй только подтверждённый source_fact или оставь слот пустым",
                    )
                if reserved_slots.intersection(part.slots):
                    return _ValidationResult(ok=False, repair_reason="допущение занимает слот подтверждённого факта")
            elif part.origin == "source_fact":
                if not part.fact_ids or part.assumption_ru is not None:
                    return _ValidationResult(ok=False, repair_reason="подтверждённый признак должен ссылаться на факты")
                for fact_id in part.fact_ids:
                    if (fact_id not in required_facts or fact_id not in fact_aliases
                            or fact_id in seen_facts or set(facts[fact_id]["slots"]) != set(part.slots)):
                        return _ValidationResult(ok=False, repair_reason="источник части должен подтверждать те же слоты")
                    original = str(facts[fact_id]["description_en"]).strip()
                    needs_palette_rewrite = is_monochrome and bool(
                        find_monochrome_color_word(original, allowed_names=(), strict_palette=False)
                    )
                    if not needs_palette_rewrite and description != original:
                        return _ValidationResult(
                            ok=False,
                            repair_reason=(
                                "копируй монохромное описание факта дословно"
                                if is_monochrome
                                else "копируй описание исходного факта дословно"
                            ),
                        )
                    if extra_forbidden and description != original and _contains_entity_name(description, extra_forbidden):
                        return _ValidationResult(ok=False, repair_reason="используй визуальное описание на английском без имён")
                    seen_facts.add(fact_id)
            else:
                return _ValidationResult(ok=False, repair_reason="недопустимый источник части карточки")
        if not required_facts <= seen_facts:
            return _ValidationResult(ok=False, repair_reason="включи все переданные описания исходных фактов")
        parts = sorted(card_dto.parts, key=lambda part: min(_VISUAL_SLOT_ORDER.index(slot) for slot in part.slots))
        anchor = compose_visual_anchor_en(part.description_en for part in parts)
        if not anchor or len(anchor) > 600:
            return _ValidationResult(ok=False, repair_reason="полный якорь должен занимать от 1 до 600 символов")
        if persisted_payload is not None and persisted_payload.get("visual_anchor_en") != anchor:
            legacy_anchor = ", ".join(part.description_en.strip() for part in parts)
            if legacy_anchor and legacy_anchor[-1] not in ".!?":
                legacy_anchor += "."
            if persisted_payload.get("visual_anchor_en") != legacy_anchor:
                return _ValidationResult(ok=False, repair_reason="якорь сохранённой карточки не совпадает с частями")
        return _ValidationResult(ok=True, payload={
            "schema_version": 2, "entity_id": summary["entity_id"], "form_key": card_dto.form_key,
            "family": request["family"], "age_band": request["age_band"], "form_class_en": request["form_class_en"],
            "design_cutoff_position_key": summary["design_cutoff_position_key"],
            "parts": [
                asdict(replace(part, description_en=part.description_en.strip(),
                               fact_ids=tuple(fact_aliases[fact_id] for fact_id in part.fact_ids)))
                for part in parts
            ],
            "visual_anchor_en": anchor,
        })

    def _validate_design_batch(
        self, scope: IllustrationScope | Mapping[str, Any], dto: IllustrationDesignBatchV2Response | Mapping[str, Any],
    ) -> _ValidationResult:
        summary = scope.summary if isinstance(scope, IllustrationScope) else scope
        summary_cards = summary.get("cards")
        if not isinstance(summary_cards, (list, tuple)) or not summary_cards:
            return _ValidationResult(ok=False, repair_reason="ожидался пакет карточек")
        expected_by_id = {str(e["card_id"]): e for e in summary_cards if isinstance(e, Mapping) and e.get("card_id")}
        if len(expected_by_id) != len(summary_cards):
            return _ValidationResult(ok=False, repair_reason="некорректное описание пакета карточек")
        batch_forbidden = _card_forbidden_names([
            str(n) for e in summary_cards if isinstance(e, Mapping) and isinstance(e.get("entity_names"), (list, tuple, set))
            for n in e["entity_names"]
        ])
        validated: dict[str, Mapping[str, Any]] = {}
        if isinstance(dto, Mapping):
            raw_cards = dto.get("cards")
            if type(dto.get("schema_version")) is not int or dto.get("schema_version") != 3 or not isinstance(raw_cards, (list, tuple)):
                return _ValidationResult(ok=False, repair_reason="сохранённый пакет карточек не соответствует контракту")
            for raw in raw_cards:
                cid = str(raw.get("card_id") or "") if isinstance(raw, Mapping) else ""
                entry, card_pay = expected_by_id.get(cid), raw.get("card") if isinstance(raw, Mapping) else None
                if (entry is None or cid in validated or not isinstance(card_pay, Mapping)
                        or raw.get("card_key") != entry.get("card_key") or raw.get("card_input_sha256") != entry.get("card_input_sha256")):
                    return _ValidationResult(ok=False, repair_reason="сохранённый пакет карточек не соответствует контракту")
                res = self._validate_card(entry, card_pay, extra_forbidden_names=batch_forbidden)
                if not res.ok or res.payload is None:
                    return res
                validated[cid] = res.payload
        else:
            for item in dto.cards:
                if (entry := expected_by_id.get(item.card_id)) is None:
                    return _ValidationResult(ok=False, repair_reason=f"неизвестный card_id {item.card_id}")
                if item.card_id in validated:
                    return _ValidationResult(ok=False, repair_reason=f"дублируется card_id {item.card_id}")
                req = entry["request_input"]
                wire_req = {**thaw(req), "facts": [{**thaw(f), "fact_id": f"{item.card_id}_{f['fact_id']}"} for f in req.get("facts", ())]}
                card_summary = {
                    **thaw(entry), "style": entry.get("style", summary.get("style", ILLUSTRATION_STYLE_MONOCHROME_INK)),
                    "fact_aliases": entry.get("batch_fact_aliases") or {}, "request_input": wire_req,
                }
                res = self._validate_card(card_summary, IllustrationDesignV2Response(item.form_key, item.parts), extra_forbidden_names=batch_forbidden)
                if not res.ok or res.payload is None:
                    return _ValidationResult(ok=False, reason_code=res.reason_code, repair_reason=f"карточка {item.card_id}: {res.repair_reason}", repair_details=res.repair_details)
                validated[item.card_id] = res.payload
        if set(validated) != set(expected_by_id):
            return _ValidationResult(ok=False, repair_reason=f"отсутствуют карточки для card_id: {', '.join(sorted(set(expected_by_id) - set(validated)))}")
        return _ValidationResult(ok=True, payload={
            "schema_version": 3,
            "cards": [{"card_id": str(e["card_id"]), "card_key": str(e["card_key"]), "card_input_sha256": str(e["card_input_sha256"]), "card": validated[str(e["card_id"])]} for e in summary_cards],
        })

    def _validate_design(
        self,
        scope: IllustrationScope,
        dto: IllustrationDesignResponse,
    ) -> _ValidationResult:
        expected_entity_id = str(scope.summary.get("entity_id", ""))
        entity_kind = str(scope.summary.get("entity_kind", ""))
        allowed_traits = set(closed_traits_for_kind(entity_kind))
        if dto.entity_id != expected_entity_id:
            return _ValidationResult(
                ok=False,
                repair_reason=f"entity_id должен быть {expected_entity_id}",
            )
        seen_traits: set[str] = set()
        traits: list[dict[str, Any]] = []
        style = str(scope.summary.get("style", ILLUSTRATION_STYLE_MONOCHROME_INK))
        raw_entity_names = scope.summary.get("entity_names")
        if isinstance(raw_entity_names, (list, tuple)):
            entity_names = [
                str(n).strip() for n in raw_entity_names if n is not None and str(n).strip()
            ]
        else:
            entity_names = []
        if not entity_names:
            fallback_name = scope.summary.get("canonical_name")
            if not fallback_name and isinstance(scope.summary.get("request_input"), Mapping):
                fallback_name = scope.summary["request_input"].get("canonical_name")
            if fallback_name is not None and str(fallback_name).strip():
                entity_names = [str(fallback_name).strip()]
        for item in dto.traits:
            if item.trait not in allowed_traits:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"черта {item.trait} не входит в закрытый набор для типа {entity_kind}",
                )
            if item.trait in seen_traits:
                return _ValidationResult(
                    ok=False,
                    repair_reason=f"дублируется черта {item.trait}",
                )
            prefix_re = re.compile(rf"^{re.escape(item.trait)}\s*:\s*", re.IGNORECASE)
            desc_en = prefix_re.sub("", item.description_en.strip()).strip()
            desc_ru = prefix_re.sub("", item.description_ru.strip()).strip()
            if not desc_en or not desc_ru:
                return _ValidationResult(
                    ok=False,
                    repair_reason=(
                        f"описание черты {item.trait} не может быть пустым после удаления префикса"
                    ),
                )
            if has_cyrillic(desc_en):
                return _ValidationResult(
                    ok=False,
                    repair_reason=(
                        f"description_en черты {item.trait} должен быть написан строго "
                        "на английском языке без кириллицы"
                    ),
                )
            if style == ILLUSTRATION_STYLE_MONOCHROME_INK:
                strict_palette = item.trait == "palette_value"
                color_word = (
                    find_monochrome_color_word(
                        desc_en,
                        allowed_names=entity_names,
                        strict_palette=strict_palette,
                    )
                    or find_monochrome_color_word(
                        desc_ru,
                        allowed_names=entity_names,
                        strict_palette=strict_palette,
                    )
                )
                if color_word is not None:
                    return _ValidationResult(
                        ok=False,
                        repair_reason=(
                            f"для стиля monochrome_ink черта {item.trait} должна описывать "
                            "только тональность, контраст, фактуру и штриховку без названий цветов"
                        ),
                    )
            seen_traits.add(item.trait)
            traits.append(
                {
                    "trait": item.trait,
                    "description_ru": desc_ru,
                    "description_en": desc_en,
                    "assumption_ru": item.assumption_ru.strip(),
                }
            )
        traits.sort(key=lambda t: t["trait"])
        return _ValidationResult(
            ok=True,
            payload={
                "schema_version": 1,
                "entity_id": expected_entity_id,
                "entity_kind": entity_kind,
                "traits": traits,
            },
        )

    def _split_children_for_scope(
        self,
        scope: IllustrationScope,
        revision: IllustrationSettingsRevision,
        depth: int,
    ) -> list[IllustrationScopeSpec] | None:
        route_id = self._runtime.route_id()
        req_input = scope.summary.get("request_input", {})
        if not isinstance(req_input, Mapping):
            return None

        if scope.stage is IllustrationScopeStage.EXTRACT:
            units = list(req_input.get("units", ()))
            if len(units) > 1:
                mid = len(units) // 2
                halves = [units[:mid], units[mid:]]
            elif len(units) == 1:
                split_u = _split_extract_unit_blocks(units[0])
                if split_u is None:
                    return None
                halves = [[split_u[0]], [split_u[1]]]
            else:
                return None
            book_id = str(scope.summary.get("book_id", ""))
            conditions_id = scope.summary.get("conditions_id")
            return [
                _build_extract_scope_spec(
                    scope_key=f"{scope.scope_key}.d{depth + 1}.{idx}",
                    units=half,
                    depth=depth + 1,
                    revision=revision,
                    route_id=route_id,
                    book_id=book_id,
                    conditions_id=str(conditions_id) if conditions_id is not None else None,
                )
                for idx, half in enumerate(halves)
            ]

        if scope.stage is IllustrationScopeStage.ALIAS:
            pairs = list(req_input.get("pairs", ()))
            if len(pairs) <= 1:
                return None
            mid = len(pairs) // 2
            halves = [pairs[:mid], pairs[mid:]]
            return [
                _build_alias_scope_spec(
                    scope_key=f"{scope.scope_key}.d{depth + 1}.{idx}",
                    pair_entries=half,
                    depth=depth + 1,
                    revision=revision,
                    route_id=route_id,
                )
                for idx, half in enumerate(halves)
            ]

        if scope.stage is IllustrationScopeStage.DESIGN:
            cards = scope.summary.get("cards")
            if not isinstance(cards, (list, tuple)) or len(cards) <= 1:
                return None
            mid = len(cards) // 2
            return [
                _single_design_scope_spec_from_entry(half[0], depth=depth + 1) if len(half) == 1
                else _build_design_batch_scope_spec(scope_key=f"{scope.scope_key}.d{depth + 1}.{idx}", entries=half, depth=depth + 1, revision=revision, route_id=route_id)
                for idx, half in enumerate((cards[:mid], cards[mid:]))
            ]

        return None

    def _abort_oversized_or_split(
        self,
        *,
        book_id: str,
        generation_id: str,
        task_id: str,
        scope: IllustrationScope,
        attempt_id: str,
        revision: IllustrationSettingsRevision,
        is_composite: bool,
        depth: int,
        policy: IllustrationPolicy,
        reason_code: str,
    ) -> bool:
        notify = False
        with self._uow.transaction() as tx:
            tx.illustrations.release_reserved_call(attempt_id, reason_code=reason_code)
            if is_composite:
                if depth >= policy.max_split_depth:
                    tx.illustrations.fail_scope(
                        scope.id,
                        attempt_id=None,
                        reason_code=IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                    )
                    self._mark_task_failed(
                        tx, task_id, IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value
                    )
                    self._refresh_generation_state(
                        tx,
                        book_id,
                        generation_id,
                        IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                    )
                    return False
                children = self._split_children_for_scope(scope, revision, depth)
                if children:
                    try:
                        created = tx.illustrations.split_scope(
                            scope.id,
                            attempt_id=None,
                            children=children,
                            max_scopes=policy.max_scopes_per_generation,
                        )
                    except IllustrationLimitError as limit_err:
                        tx.illustrations.fail_scope(
                            scope.id, attempt_id=None, reason_code=limit_err.reason_code
                        )
                        self._mark_task_failed(tx, task_id, limit_err.reason_code)
                        self._refresh_generation_state(
                            tx, book_id, generation_id, limit_err.reason_code
                        )
                        return False
                    for child in created:
                        dispatch_scope_task(
                            tx,
                            child,
                            generation_id=generation_id,
                            task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                            id_factory=self._id_factory,
                            book_id=book_id,
                        )
                        notify = True
                    self._mark_task_succeeded(tx, task_id)
                    return notify

            tx.illustrations.fail_scope(
                scope.id, attempt_id=None, reason_code=reason_code
            )
            self._mark_task_failed(tx, task_id, reason_code)
            self._refresh_generation_state(tx, book_id, generation_id, reason_code)
            return False

    def _handle_post_send_split(
        self,
        *,
        book_id: str,
        generation_id: str,
        task_id: str,
        scope: IllustrationScope,
        attempt_id: str,
        revision: IllustrationSettingsRevision,
        depth: int,
        policy: IllustrationPolicy,
        fail_reason: str,
        detail: str | None = None,
    ) -> bool:
        notify = False
        with self._uow.transaction() as tx:
            head = tx.illustrations.get_head(book_id)
            gen = tx.illustrations.get_generation(book_id, generation_id)
            cur_revision = tx.illustrations.get_settings(book_id, revision.id)
            stale_reason: str | None = None
            if gen is None or gen.state is IllustrationGenerationState.REVOKED:
                stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
            elif head.active_generation_id != gen.id or head.settings_id != revision.id:
                stale_reason = IllustrationReasonCode.SETTINGS_CHANGED.value
            elif cur_revision is None or not cur_revision.settings.enabled:
                stale_reason = IllustrationReasonCode.CHANNEL_DISABLED.value
            elif cur_revision.settings.policy.policy_version != ILLUSTRATION_POLICY_VERSION:
                stop_unsupported_generation_in_tx(
                    tx, gen, policy_version=cur_revision.settings.policy.policy_version
                )
                stale_reason = IllustrationReasonCode.STALE_ATTEMPT.value
            else:
                cur_snap = self._source.snapshot(tx, book_id)
                if (
                    not cur_snap.compatible
                    or (cur_snap.source_sha256 is not None and cur_snap.source_sha256 != gen.source_sha256)
                    or (
                        gen.manifest_sha256 is not None
                        and cur_snap.manifest_sha256 != gen.manifest_sha256
                    )
                ):
                    stale_reason = IllustrationReasonCode.SOURCE_CHANGED.value

            if stale_reason is not None:
                tx.illustrations.record_attempt_outcome(
                    attempt_id,
                    state=IllustrationAttemptState.STALE,
                    outcome={"reason_code": stale_reason},
                )
                if stale_reason == IllustrationReasonCode.SOURCE_CHANGED.value:
                    revoke_active_in_transaction(
                        tx, book_id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
                    )
                elif stale_reason != IllustrationReasonCode.STALE_ATTEMPT.value:
                    try:
                        tx.illustrations.fail_scope(
                            scope.id, attempt_id=None, reason_code=stale_reason
                        )
                    except IllustrationOwnershipError:
                        pass
                    finalize_generation_state_in_tx(
                        tx, book_id, generation_id, fallback_reason=stale_reason
                    )
                self._supersede_task(tx, task_id)
                return False

            if depth >= policy.max_split_depth:
                fail_outcome = (
                    {
                        "reason_code": IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                        "detail": compact_safe_detail(detail, max_bytes=256),
                    }
                    if detail and detail.strip()
                    else None
                )
                try:
                    tx.illustrations.fail_scope(
                        scope.id,
                        attempt_id=attempt_id,
                        reason_code=IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                        outcome=fail_outcome,
                    )
                except IllustrationOwnershipError:
                    tx.illustrations.record_attempt_outcome(
                        attempt_id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                    )
                    return False
                self._mark_task_failed(
                    tx, task_id, IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value
                )
                self._refresh_generation_state(
                    tx,
                    book_id,
                    generation_id,
                    IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                )
                return False
            children = self._split_children_for_scope(scope, revision, depth)
            if not children:
                fail_outcome = (
                    {
                        "reason_code": fail_reason,
                        "detail": compact_safe_detail(detail, max_bytes=256),
                    }
                    if detail and detail.strip()
                    else None
                )
                try:
                    tx.illustrations.fail_scope(
                        scope.id,
                        attempt_id=attempt_id,
                        reason_code=fail_reason,
                        outcome=fail_outcome,
                    )
                except IllustrationOwnershipError:
                    tx.illustrations.record_attempt_outcome(
                        attempt_id,
                        state=IllustrationAttemptState.STALE,
                        outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                    )
                    return False
                self._mark_task_failed(tx, task_id, fail_reason)
                self._refresh_generation_state(tx, book_id, generation_id, fail_reason)
                return False
            try:
                created = tx.illustrations.split_scope(
                    scope.id,
                    attempt_id=attempt_id,
                    children=children,
                    max_scopes=policy.max_scopes_per_generation,
                )
            except IllustrationOwnershipError:
                tx.illustrations.record_attempt_outcome(
                    attempt_id,
                    state=IllustrationAttemptState.STALE,
                    outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                )
                return False
            except IllustrationLimitError as limit_err:
                try:
                    tx.illustrations.fail_scope(
                        scope.id, attempt_id=attempt_id, reason_code=limit_err.reason_code
                    )
                except IllustrationOwnershipError:
                    return False
                self._mark_task_failed(tx, task_id, limit_err.reason_code)
                self._refresh_generation_state(
                    tx, book_id, generation_id, limit_err.reason_code
                )
                return False
            for child in created:
                dispatch_scope_task(
                    tx,
                    child,
                    generation_id=generation_id,
                    task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                    id_factory=self._id_factory,
                    book_id=book_id,
                )
                notify = True
            self._mark_task_succeeded(tx, task_id)
            return notify

    def _finalize_scope_failure(
        self,
        *,
        book_id: str,
        generation_id: str,
        task_id: str,
        scope_id: str,
        attempt_id: str,
        reason_code: str,
        detail: str | None = None,
    ) -> None:
        outcome = (
            {
                "reason_code": reason_code,
                "detail": compact_safe_detail(detail, max_bytes=256),
            }
            if detail and detail.strip()
            else None
        )
        with self._uow.transaction() as tx:
            try:
                tx.illustrations.fail_scope(
                    scope_id,
                    attempt_id=attempt_id,
                    reason_code=reason_code,
                    outcome=outcome,
                )
            except IllustrationOwnershipError:
                tx.illustrations.record_attempt_outcome(
                    attempt_id,
                    state=IllustrationAttemptState.STALE,
                    outcome={"reason_code": IllustrationReasonCode.STALE_ATTEMPT.value},
                )
                return
            self._mark_task_failed(tx, task_id, reason_code)
            self._refresh_generation_state(tx, book_id, generation_id, reason_code)

    def _advance_reference_pipeline(
        self,
        tx: UnitOfWork,
        generation: IllustrationGeneration,
        revision: IllustrationSettingsRevision,
        snapshot: IllustrationSourceSnapshot,
        *,
        id_factory: Callable[[], str],
    ) -> bool:
        """Advance `extract -> alias -> design -> seal` inside an open transaction."""
        if generation.registry_sha256 is not None:
            return False

        all_scopes = tx.illustrations.list_scopes(generation.id)
        extract_leaves = [
            s
            for s in all_scopes
            if s.stage is IllustrationScopeStage.EXTRACT and s.state is not IllustrationScopeState.SPLIT
        ]
        if not extract_leaves or any(s.state is not IllustrationScopeState.ACCEPTED for s in extract_leaves):
            return False

        anchored = revision.settings.policy.policy_version == ILLUSTRATION_CHARACTER_ANCHORS_POLICY

        design_scopes = [s for s in all_scopes if s.stage is IllustrationScopeStage.DESIGN]
        if design_scopes:
            design_leaves = [s for s in design_scopes if s.state is not IllustrationScopeState.SPLIT]
            return self._finalize_design_and_seal(
                tx, generation, snapshot, design_leaves, anchored=anchored, id_factory=id_factory
            )

        # Collect all extracted mentions and facts deterministically.
        mentions: list[dict[str, Any]] = []
        facts: list[dict[str, Any]] = []
        for s in sorted(extract_leaves, key=lambda sc: sc.scope_key):
            payload = s.payload or {}
            for m in payload.get("mentions", ()):
                mentions.append(thaw(m))
            for f in payload.get("facts", ()):
                facts.append(thaw(f))
        mentions.sort(key=lambda m: (str(m["position_key"]), str(m["mention_key"])))
        facts.sort(key=lambda f: (str(f["position_key"]), str(f["fact_id"])))

        alias_scopes = [s for s in all_scopes if s.stage is IllustrationScopeStage.ALIAS]
        alias_leaves = [s for s in alias_scopes if s.state is not IllustrationScopeState.SPLIT]

        glossary_links: dict[str, str] = {}
        glossary_source_keys: set[str] = set()
        approved_glossary_keys: set[str] = set()
        glossary_repo = getattr(tx, "glossary", None)
        list_glossary = getattr(glossary_repo, "list_for_book", None) if glossary_repo is not None else None
        term_concepts = list(list_glossary(generation.book_id)) if callable(list_glossary) else []
        for concept in term_concepts:
            ckey = glossary_key(concept.canonical_source_text)
            if not ckey:
                continue
            glossary_links[ckey] = concept.id
            glossary_source_keys.add(ckey)
            raw_concept_status = getattr(concept, "status", None)
            concept_status = str(getattr(raw_concept_status, "value", raw_concept_status) or "")
            ru_var = concept.variant_for("ru")
            raw_ru_status = getattr(ru_var, "status", None) if ru_var is not None else None
            ru_status = str(getattr(raw_ru_status, "value", raw_ru_status) or "")
            if concept_status in {"approved", "locked"} or ru_status in {"approved", "locked"}:
                approved_glossary_keys.add(ckey)
        glossary_source_keys_frozen = frozenset(glossary_source_keys)
        approved_glossary_keys_frozen = frozenset(approved_glossary_keys)
        glossary_ru_by_key: dict[str, str] = {
            ckey: tr
            for ckey, (_src, tr) in collect_book_glossary_entries(tx, generation.book_id).items()
        }

        fact_counts = Counter(
            str(f["subject_mention_key"]) for f in facts if f.get("subject_mention_key")
        )
        alias_mentions = (
            [m for m in mentions if str(m.get("entity_kind", "")) == "person"]
            if anchored
            else mentions
        )

        pinned_deterministic_edges = _extract_pinned_deterministic_edges(alias_scopes) if alias_scopes else None
        pre_merged_anchors: dict[str, str] = {}
        deterministic_same_edges: list[tuple[str, str]] = list(pinned_deterministic_edges or ())
        candidate_pairs: tuple[tuple[str, str], ...] = ()
        if not alias_scopes:
            if anchored:
                p_links, p_amb, p_amb_stripped, p_tok = _build_person_glossary_index(term_concepts, snapshot.entries, mentions)
                pre_merged_anchors, deterministic_same_edges = _deterministic_v2_person_merges(
                    alias_mentions, glossary_links=p_links, ambiguous_glossary_keys=p_amb,
                    ambiguous_stripped=p_amb_stripped, person_token_concepts=p_tok,
                    fact_counts=fact_counts, group_by_concept=True,
                )
            else:
                p_links = glossary_links
            candidate_pairs = build_alias_candidate_pairs(
                alias_mentions, glossary_links=p_links if anchored else glossary_links,
                fact_counts=fact_counts, pre_merged_anchors=pre_merged_anchors,
                exclude_generic_cross_chapter=True, cluster_aware_context=anchored,
                context_block_window=_V2_CONTEXT_BLOCK_WINDOW if anchored else None,
                context_neighbors_low_signal=_V2_LOW_SIGNAL_CONTEXT_NEIGHBORS if anchored else MAX_CONTEXT_ALIAS_NEIGHBORS,
            )
        if candidate_pairs and not alias_scopes:
            mention_by_key = {str(m["mention_key"]): m for m in mentions}
            cluster_hints = _aggregate_cluster_hints(alias_mentions, pre_merged_anchors, mention_by_key) if anchored and pre_merged_anchors else {}
            facts_by_mention: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for f in facts:
                anc = pre_merged_anchors.get(str(f["subject_mention_key"]), str(f["subject_mention_key"]))
                facts_by_mention[anc].append(
                    {
                        "fact_id": str(f["fact_id"]),
                        "temporal_scope": str(f["temporal_scope"]),
                        "description_ru": str(f["description_ru"]),
                    }
                )
            pair_entries: list[dict[str, Any]] = []
            for a_key, b_key in candidate_pairs:
                ma = mention_by_key[a_key]
                mb = mention_by_key[b_key]
                pair_id = f"pair-{canonical_sha({'a': a_key, 'b': b_key})[:12]}"
                left_side: dict[str, Any] = {
                    "mention_key": a_key,
                    "name": ma["name"],
                    "quote": ma["quote"],
                    "facts": facts_by_mention[a_key][:4],
                }
                left_hint = cluster_hints.get(a_key) or str(ma.get("alias_of_hint") or "").strip()
                if left_hint:
                    left_side["alias_of_hint"] = left_hint
                left_gloss = glossary_links.get(glossary_key(str(ma["name"])))
                if left_gloss is not None:
                    left_side["glossary_concept_id"] = left_gloss

                right_side: dict[str, Any] = {
                    "mention_key": b_key,
                    "name": mb["name"],
                    "quote": mb["quote"],
                    "facts": facts_by_mention[b_key][:4],
                }
                right_hint = cluster_hints.get(b_key) or str(mb.get("alias_of_hint") or "").strip()
                if right_hint:
                    right_side["alias_of_hint"] = right_hint
                right_gloss = glossary_links.get(glossary_key(str(mb["name"])))
                if right_gloss is not None:
                    right_side["glossary_concept_id"] = right_gloss

                pair_entries.append(
                    {
                        "pair_id": pair_id,
                        "entity_kind": ma["entity_kind"],
                        "left": left_side,
                        "right": right_side,
                    }
                )

            policy = revision.settings.policy
            sizer = self._runtime.sizer_for(
                revision,
                LLMCallStage.ILLUSTRATION_REFERENCE,
                scope_stage=IllustrationScopeStage.ALIAS,
            )
            route_id = self._runtime.route_id()

            def _build_alias_req(batch: Sequence[dict[str, Any]]) -> LLMRequest[Any]:
                return IllustrationContext.build_for_kind(
                    kind=LLMResponseKind.ILLUSTRATION_ALIAS,
                    stage=IllustrationScopeStage.ALIAS,
                    input_payload={"pairs": list(batch)},
                    book_id=snapshot.book_id,
                    conditions_id=snapshot.conditions_id,
                    policy=policy,
                )

            chunked = pack_items_by_wire_budget(
                pair_entries,
                build_request=_build_alias_req,
                sizer=sizer,
                target_bytes=policy.initial_target_bytes,
                max_items=policy.identity_candidate_page_size,
            )

            specs: list[IllustrationScopeSpec] = []
            for idx, batch in enumerate(chunked):
                pinned = deterministic_same_edges if idx == 0 else None
                draft = _build_alias_scope_spec(
                    scope_key=f"alias:p{idx:04d}",
                    pair_entries=batch,
                    depth=0,
                    revision=revision,
                    route_id=route_id,
                    deterministic_same_edges=pinned,
                )
                reusable = tx.illustrations.find_reusable_scope(
                    generation.book_id,
                    stage=IllustrationScopeStage.ALIAS,
                    input_sha256=draft.input_sha256,
                )
                if reusable is not None:
                    draft = _build_alias_scope_spec(
                        scope_key=f"alias:p{idx:04d}",
                        pair_entries=batch,
                        depth=0,
                        revision=revision,
                        route_id=route_id,
                        reusable=reusable,
                        deterministic_same_edges=pinned,
                    )
                specs.append(draft)

            created = tx.illustrations.upsert_scopes(generation.id, specs)
            dispatched = False
            for scope in created:
                if scope.state is IllustrationScopeState.PENDING:
                    dispatch_scope_task(
                        tx,
                        scope,
                        generation_id=generation.id,
                        task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                        id_factory=id_factory,
                        book_id=generation.book_id,
                    )
                    dispatched = True
            if dispatched:
                return True
            # All alias scopes were reused -> reload and continue immediately.
            all_scopes = tx.illustrations.list_scopes(generation.id)
            alias_scopes = [s for s in all_scopes if s.stage is IllustrationScopeStage.ALIAS]
            alias_leaves = [s for s in alias_scopes if s.state is not IllustrationScopeState.SPLIT]
            pinned_deterministic_edges = _extract_pinned_deterministic_edges(alias_scopes)

        if alias_leaves and any(s.state is not IllustrationScopeState.ACCEPTED for s in alias_leaves):
            return False

        # All alias decisions are accepted (or none needed) -> build complete verdict graph.
        pair_meta_by_id: dict[str, tuple[str, str]] = {}
        persisted_pairs: set[tuple[str, str]] = set()
        for s in sorted(alias_leaves, key=lambda sc: sc.scope_key):
            req_in = s.summary.get("request_input", {})
            if isinstance(req_in, Mapping):
                for p in req_in.get("pairs", ()):
                    lk, rk = str(p["left"]["mention_key"]), str(p["right"]["mention_key"])
                    pair_meta_by_id[str(p["pair_id"])] = (lk, rk)
                    persisted_pairs.add((lk, rk) if lk < rk else (rk, lk))

        if alias_scopes and pinned_deterministic_edges is None and anchored:
            # Backwards-compatible fallback for legacy pre-MR2 ALIAS scopes without pinned edges.
            leg_links, leg_amb, leg_tok = _legacy_pre_mr2_person_index(term_concepts)
            _, deterministic_same_edges = _deterministic_v2_person_merges(
                alias_mentions, glossary_links=leg_links, ambiguous_glossary_keys=leg_amb,
                person_token_concepts=leg_tok, fact_counts=fact_counts,
                group_by_concept=False, skip_buckets_in_pairs=persisted_pairs,
            )

        same_edges: list[tuple[str, str]] = list(deterministic_same_edges)
        diff_edges: list[tuple[str, str]] = []
        alias_decision_items: list[RegistryItem] = []

        for s in sorted(alias_leaves, key=lambda sc: sc.scope_key):
            payload = s.payload or {}
            for dec in payload.get("decisions", ()):
                pid = str(dec["pair_id"])
                if pid not in pair_meta_by_id:
                    continue
                left_k, right_k = pair_meta_by_id[pid]
                verdict = str(dec["verdict"])
                if verdict == "same_entity":
                    same_edges.append((left_k, right_k))
                elif verdict == "different":
                    diff_edges.append((left_k, right_k))
                item_payload = {
                    "pair_id": pid,
                    "left_mention_key": left_k,
                    "right_mention_key": right_k,
                    "verdict": verdict,
                    "evidence_fact_ids": list(dec.get("evidence_fact_ids", ())),
                }
                alias_decision_items.append(
                    RegistryItem(
                        generation_id=generation.id,
                        kind=IllustrationRegistryKind.ALIAS_DECISION,
                        item_key=pid,
                        entity_id=pid,
                        position_key=TIMELESS_POSITION_KEY,
                        is_back_applicable=False,
                        payload_sha256=canonical_sha(item_payload),
                        payload=item_payload,
                    )
                )

        registry_mentions = alias_mentions if anchored else mentions
        mention_by_key = {str(m["mention_key"]): m for m in registry_mentions}
        clusters = resolve_verdict_graph_clusters(
            [str(m["mention_key"]) for m in registry_mentions],
            same_edges=same_edges,
            diff_edges=diff_edges,
        )
        clusters = _merge_zero_fact_orphan_clusters(
            clusters,
            mention_by_key,
            fact_counts,
            diff_edges,
        )

        time_jumps = (
            _find_confirmed_time_jumps(tx.documents.get(generation.book_id), snapshot)
            if anchored
            else ()
        )
        mention_to_entity: dict[str, str] = {}
        mention_form_keys: dict[str, str | None] = {}
        entities: list[dict[str, Any]] = []
        entity_items: list[RegistryItem] = []
        for cluster in clusters:
            members = [mention_by_key[k] for k in cluster]
            members.sort(key=lambda m: (str(m["position_key"]), str(m["mention_key"])))
            first = members[0]
            kind = str(first["entity_kind"])
            entity_id = f"ent-{canonical_sha({'kind': kind, 'members': list(cluster)})[:12]}"
            for k in cluster:
                mention_to_entity[k] = entity_id
            canonical_name = (
                _choose_canonical_name(
                    members, glossary_source_keys=glossary_source_keys_frozen
                )
                or str(first["name"]).strip()
            )
            alias_first_positions: dict[str, str] = {}
            section_orders_set: set[int] = set()
            for m in members:
                m_name = str(m["name"]).strip()
                m_pos = str(m["position_key"])
                if m_name and (
                    m_name not in alias_first_positions or m_pos < alias_first_positions[m_name]
                ):
                    alias_first_positions[m_name] = m_pos
                sec_part = m_pos.split(":", 1)[0]
                if sec_part.isascii() and sec_part.isdigit():
                    section_orders_set.add(int(sec_part))
            aliases = sorted(
                (name for name in alias_first_positions if name != canonical_name),
                key=lambda n: (alias_first_positions[n], n.casefold()),
            )
            section_orders = sorted(section_orders_set)
            glossary_translation_ru = glossary_ru_by_key.get(glossary_key(canonical_name))
            alias_translations_ru = {
                n: tr
                for n in alias_first_positions
                if (tr := glossary_ru_by_key.get(glossary_key(n)))
            }
            entity_payload: dict[str, Any] = {
                "entity_id": entity_id,
                "entity_kind": kind,
                "canonical_name": canonical_name,
                "aliases": aliases,
                "alias_first_positions": alias_first_positions,
                "section_orders": section_orders,
                "mention_count": len(members),
                "fact_count": sum(fact_counts.get(k, 0) for k in cluster),
                "first_position_key": str(first["position_key"]),
            }
            if anchored:
                occurrences = canonical_occurrences(members)
                entity_forms, entity_mkeys, _, _, _ = _canonicalize_form_timeline(
                    [(str(m["mention_key"]), m["form"]) for m in members if "form" in m], time_jumps,
                )
                mention_form_keys.update(entity_mkeys)
                entity_payload.update(
                    schema_version=2, occurrences=occurrences, mention_count=len(occurrences),
                    forms=entity_forms,
                )
            if glossary_translation_ru:
                entity_payload["glossary_translation_ru"] = glossary_translation_ru
            if alias_translations_ru:
                entity_payload["alias_translations_ru"] = alias_translations_ru
            entities.append(entity_payload)
            entity_items.append(
                RegistryItem(
                    generation_id=generation.id,
                    kind=IllustrationRegistryKind.ENTITY,
                    item_key=entity_id,
                    entity_id=entity_id,
                    position_key=TIMELESS_POSITION_KEY,
                    is_back_applicable=False,
                    payload_sha256=canonical_sha(entity_payload),
                    payload=entity_payload,
                )
            )

        fact_items: list[RegistryItem] = []
        facts_by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in facts:
            subject_mk = str(f["subject_mention_key"])
            eid = mention_to_entity.get(subject_mk)
            if eid is None:
                continue
            fact_payload = {
                "fact_id": str(f["fact_id"]),
                "entity_id": eid,
                "temporal_scope": str(f["temporal_scope"]),
                "back_applicable": bool(f["back_applicable"]),
                "reveals_future_spoiler": bool(f["reveals_future_spoiler"]),
                "is_back_applicable": bool(f["is_back_applicable"]),
                "description_ru": str(f["description_ru"]),
                "description_en": str(f["description_en"]),
                "block_id": str(f["block_id"]),
                "char_start": int(f["char_start"]),
                "char_end": int(f["char_end"]),
                "quote": str(f["quote"]),
                "position_key": str(f["position_key"]),
            }
            if anchored:
                fact_payload.update(
                    schema_version=2, slots=f["slots"], operation=f["operation"],
                    form_key=mention_form_keys.get(subject_mk, f["form_key"]),
                    known_at_position_key=f["known_at_position_key"],
                )
                if type(f.get("extract_rules_version")) is int:
                    fact_payload["extract_rules_version"] = f["extract_rules_version"]
            facts_by_entity[eid].append(fact_payload)
            fact_items.append(
                RegistryItem(
                    generation_id=generation.id,
                    kind=IllustrationRegistryKind.FACT,
                    item_key=str(f["fact_id"]),
                    entity_id=eid,
                    position_key=str(f["position_key"]),
                    is_back_applicable=bool(f["is_back_applicable"]),
                    payload_sha256=canonical_sha(fact_payload),
                    payload=fact_payload,
                )
            )

        if entity_items or fact_items or alias_decision_items:
            tx.illustrations.upsert_registry_items(
                generation.id, [*entity_items, *fact_items, *alias_decision_items]
            )

        # Stage 3: DESIGN for significant entities (recurring, multi-fact, permanent fact, or in glossary)
        design_scopes = [s for s in all_scopes if s.stage is IllustrationScopeStage.DESIGN]
        if anchored:
            design_entities = [
                e for e in entities if e["entity_kind"] == "person" and e["mention_count"] >= 2
            ]
        else:
            design_entities = [
                e
                for e in entities
                if closed_traits_for_kind(str(e["entity_kind"]))
                and (
                    int(e["mention_count"]) >= 2
                    or len(facts_by_entity.get(str(e["entity_id"]), ())) >= 2
                    or any(
                        str(f.get("temporal_scope", "")) == "permanent"
                        for f in facts_by_entity.get(str(e["entity_id"]), ())
                    )
                    or glossary_key(str(e.get("canonical_name") or "")) in approved_glossary_keys_frozen
                )
            ]
        if design_entities and not design_scopes:
            policy = revision.settings.policy
            sizer = self._runtime.sizer_for(
                revision,
                LLMCallStage.ILLUSTRATION_REFERENCE,
                scope_stage=IllustrationScopeStage.DESIGN,
            )
            route_id = self._runtime.route_id()
            design_specs: list[IllustrationScopeSpec] = []
            for ent in sorted(design_entities, key=lambda e: str(e["entity_id"])):
                eid = str(ent["entity_id"])
                ent_facts = facts_by_entity.get(eid, ())
                if anchored:
                    for cutoff, request_input, fact_aliases in _card_inputs(ent, ent_facts, revision.settings.style):
                        design_specs.append(_build_design_scope_spec(
                            entity=ent, request_input=request_input, revision=revision,
                            route_id=route_id, design_cutoff=cutoff, fact_aliases=fact_aliases,
                        ))
                    continue
                design_glossary: dict[str, str] = {}
                if glossary_ru_by_key:
                    allowed_keys: set[str] = set()
                    for n in [ent.get("canonical_name"), *(ent.get("aliases") or ())]:
                        if n is not None and str(n).strip():
                            k = glossary_key(str(n))
                            if k:
                                allowed_keys.add(k)
                    permanent_ent_facts = [
                        f for f in ent_facts if str(f.get("temporal_scope", "")) == "permanent"
                    ]
                    if len(permanent_ent_facts) == 1:
                        episodic_for_ctx = sorted(
                            (f for f in ent_facts if str(f.get("temporal_scope", "")) == "episodic"),
                            key=lambda f: (str(f.get("position_key", "")), str(f.get("fact_id", ""))),
                        )[:2]
                        relevant_facts = [*permanent_ent_facts, *episodic_for_ctx]
                    else:
                        relevant_facts = permanent_ent_facts or list(ent_facts)
                    facts_blob = glossary_key(
                        " ".join(
                            f"{f.get('description_en', '')} {f.get('description_ru', '')} {f.get('quote', '')}"
                            for f in relevant_facts
                        )
                    )
                    if facts_blob:
                        for ckey in glossary_ru_by_key:
                            if ckey not in allowed_keys and re.search(
                                rf"(?<!\w){re.escape(ckey)}(?!\w)", facts_blob
                            ):
                                allowed_keys.add(ckey)
                    if allowed_keys:
                        design_glossary = _collect_book_glossary_terms_ru(
                            tx,
                            generation.book_id,
                            allowed_keys=frozenset(allowed_keys),
                        )
                req_in = _build_bounded_design_input(
                    entity=ent,
                    facts=ent_facts,
                    sizer=sizer,
                    book_id=snapshot.book_id,
                    conditions_id=snapshot.conditions_id,
                    policy=policy,
                    style=revision.settings.style,
                    glossary_terms_ru=design_glossary,
                )
                draft = _build_design_scope_spec(
                    entity=ent,
                    request_input=req_in,
                    revision=revision,
                    route_id=route_id,
                )
                design_specs.append(draft)

            if anchored:
                design_specs = self._plan_anchored_design_specs(
                    tx, generation, revision, snapshot, design_specs, sizer=sizer, route_id=route_id,
                )
            else:
                for index, draft in enumerate(design_specs):
                    reusable = tx.illustrations.find_reusable_scope(
                        generation.book_id, stage=IllustrationScopeStage.DESIGN, input_sha256=draft.input_sha256,
                    )
                    if reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None and self._can_reuse_scope_payload(IllustrationScopeStage.DESIGN, draft.summary, reusable):
                        design_specs[index] = replace(
                            draft, state=IllustrationScopeState.ACCEPTED, payload=reusable.payload,
                            output_sha256=reusable.output_sha256,
                            summary={**draft.summary, "reused_from_scope_id": reusable.id},
                        )

            created = tx.illustrations.upsert_scopes(generation.id, design_specs)
            dispatched = False
            for scope in created:
                if scope.state is IllustrationScopeState.PENDING:
                    dispatch_scope_task(
                        tx,
                        scope,
                        generation_id=generation.id,
                        task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                        id_factory=id_factory,
                        book_id=generation.book_id,
                    )
                    dispatched = True
            if dispatched:
                return True
            design_scopes = [s for s in created if s.state is not IllustrationScopeState.SPLIT]
            if anchored and any(scope.state is IllustrationScopeState.FAILED for scope in design_scopes):
                finalize_generation_state_in_tx(tx, generation.book_id, generation.id)

        return self._finalize_design_and_seal(tx, generation, snapshot, design_scopes, anchored=anchored, id_factory=id_factory)

    def _plan_anchored_design_specs(
        self, tx: UnitOfWork, generation: IllustrationGeneration, revision: IllustrationSettingsRevision,
        snapshot: IllustrationSourceSnapshot, card_specs: Sequence[IllustrationScopeSpec], *,
        sizer: RequestWireSizer, route_id: str,
    ) -> list[IllustrationScopeSpec]:
        if not card_specs:
            return []
        policy = revision.settings.policy
        cached = self._find_reusable_design_cards(tx, generation, revision, card_specs)
        reused_specs, reused_items, missing = [], [], []
        for spec in card_specs:
            if (hit := cached.get(spec.input_sha256)) is not None:
                src_id, pay = hit
                reused_specs.append(replace(
                    spec, state=IllustrationScopeState.ACCEPTED, payload=pay, output_sha256=canonical_sha(thaw(pay)),
                    summary={**thaw(spec.summary), "reused_from_scope_id": src_id},
                ))
                reused_items.append(self._design_registry_item_from_card(generation.id, pay))
            else:
                missing.append(spec)
        if reused_items:
            tx.illustrations.upsert_registry_items(generation.id, reused_items)
        if not missing:
            return reused_specs
        entries = [{**thaw(s.summary), "card_key": s.scope_key, "card_input_sha256": s.input_sha256} for s in missing]

        def _probe(batch: Sequence[Mapping[str, Any]]) -> LLMRequest[Any]:
            req_in: Mapping[str, Any] = batch[0]["request_input"] if len(batch) == 1 else _build_design_batch_wire_cards(batch, style=revision.settings.style)[0]
            return IllustrationContext.build_for_kind(
                kind=LLMResponseKind.ILLUSTRATION_DESIGN, stage=IllustrationScopeStage.DESIGN,
                input_payload=req_in, book_id=snapshot.book_id, conditions_id=snapshot.conditions_id, policy=policy,
            )

        pages = (tuple(entries),) if len(entries) == 1 else pack_items_by_wire_budget(
            entries, build_request=_probe, sizer=sizer, target_bytes=policy.initial_target_bytes, max_items=_DESIGN_BATCH_MAX_CARDS,
        )
        packed, batch_idx = [], 0
        for page in pages:
            if len(page) == 1:
                single = _single_design_scope_spec_from_entry(page[0], depth=0)
                if sizer.measure(_probe(page)).size_bytes > policy.initial_target_bytes:
                    single = replace(single, state=IllustrationScopeState.FAILED, reason_code=IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value)
                packed.append(single)
            else:
                packed.append(_build_design_batch_scope_spec(scope_key=f"design:b{batch_idx:04d}", entries=page, depth=0, revision=revision, route_id=route_id))
                batch_idx += 1
        return [*reused_specs, *packed]

    def _find_reusable_design_cards(
        self, tx: UnitOfWork, generation: IllustrationGeneration, revision: IllustrationSettingsRevision,
        card_specs: Sequence[IllustrationScopeSpec],
    ) -> dict[str, tuple[str, Mapping[str, Any]]]:
        hits: dict[str, tuple[str, Mapping[str, Any]]] = {}
        missing: dict[str, IllustrationScopeSpec] = {}
        for spec in card_specs:
            reusable = tx.illustrations.find_reusable_scope(
                generation.book_id, stage=IllustrationScopeStage.DESIGN, input_sha256=spec.input_sha256,
            )
            if (reusable is not None and reusable.payload is not None and reusable.output_sha256 is not None
                    and self._can_reuse_scope_payload(IllustrationScopeStage.DESIGN, spec.summary, reusable)):
                hits[spec.input_sha256] = (reusable.id, reusable.payload)
            else:
                missing[spec.input_sha256] = spec
        list_history = getattr(tx.illustrations, "list_history", None)
        get_policy = getattr(tx.illustrations, "get_generation_policy_version", None)
        if not missing or not callable(list_history):
            return hits
        target_policy = revision.settings.policy.policy_version
        for hist in list_history(generation.book_id, limit=_DESIGN_REUSE_HISTORY_LIMIT):
            if hist.generation_id == generation.id or (callable(get_policy) and get_policy(generation.book_id, hist.generation_id) != target_policy):
                continue
            for sc in tx.illustrations.list_scopes(hist.generation_id, stage=IllustrationScopeStage.DESIGN, state=IllustrationScopeState.ACCEPTED):
                if sc.payload is None or sc.summary.get("card_rules_version") != _DESIGN_CARD_RULES_VERSION or sc.payload.get("schema_version") != 3:
                    continue
                s_cards, p_cards = sc.summary.get("cards"), sc.payload.get("cards")
                if not isinstance(s_cards, (list, tuple)) or not isinstance(p_cards, (list, tuple)):
                    continue
                sha_by_id = {str(c["card_id"]): str(c["card_input_sha256"]) for c in s_cards if isinstance(c, Mapping) and c.get("card_id") and c.get("card_input_sha256")}
                for item in p_cards:
                    if not isinstance(item, Mapping):
                        continue
                    card_sha = sha_by_id.get(str(item.get("card_id") or ""))
                    card_pay = item.get("card")
                    if card_sha and card_sha in missing and item.get("card_input_sha256") == card_sha and isinstance(card_pay, Mapping) and self._validate_card(missing[card_sha].summary, card_pay).ok:
                        hits[card_sha] = (sc.id, card_pay)
                        del missing[card_sha]
                        if not missing:
                            return hits
        return hits

    @staticmethod
    def _design_registry_item_from_card(
        generation_id: str, card_payload: Mapping[str, Any], *, fallback_item_key: str | None = None,
    ) -> RegistryItem:
        eid, fk = str(card_payload.get("entity_id", "")), card_payload.get("form_key")
        return RegistryItem(
            generation_id=generation_id, kind=IllustrationRegistryKind.DESIGN,
            item_key=f"card:{eid}:{fk}" if fk else (fallback_item_key or f"design:{eid}"),
            entity_id=eid, position_key=str(card_payload["design_cutoff_position_key"]),
            is_back_applicable=False, payload_sha256=canonical_sha(thaw(card_payload)), payload=card_payload,
        )

    def _finalize_design_and_seal(
        self, tx: UnitOfWork, generation: IllustrationGeneration, snapshot: IllustrationSourceSnapshot,
        design_scopes: Sequence[IllustrationScope], *, anchored: bool, id_factory: Callable[[], str],
    ) -> bool:
        design_leaves = [s for s in design_scopes if s.state is not IllustrationScopeState.SPLIT]
        if design_scopes and not design_leaves:
            return False
        if design_leaves and any(s.state is not IllustrationScopeState.ACCEPTED for s in design_leaves):
            return False

        # Persist DESIGN items and seal registry deterministically without any whole-book LLM merge!
        design_items: list[RegistryItem] = []
        for s in sorted(design_leaves, key=lambda sc: sc.scope_key):
            payload = s.payload or {}
            if anchored:
                if payload.get("schema_version") == 3 and isinstance(payload.get("cards"), (list, tuple)):
                    design_items.extend(
                        self._design_registry_item_from_card(generation.id, item["card"])
                        for item in payload["cards"]
                        if isinstance(item, Mapping) and isinstance(item.get("card"), Mapping)
                    )
                else:
                    design_items.append(self._design_registry_item_from_card(generation.id, payload, fallback_item_key=s.scope_key))
                continue
            eid = str(payload.get("entity_id", ""))
            for trait_obj in payload.get("traits", ()):
                trait_name = str(trait_obj["trait"])
                item_key = f"{eid}:{trait_name}"
                d_payload = {
                    "entity_id": eid,
                    "entity_kind": str(payload.get("entity_kind", "")),
                    "trait": trait_name,
                    "description_ru": str(trait_obj["description_ru"]),
                    "description_en": str(trait_obj["description_en"]),
                    "assumption_ru": str(trait_obj["assumption_ru"]),
                }
                design_items.append(
                    RegistryItem(
                        generation_id=generation.id,
                        kind=IllustrationRegistryKind.DESIGN,
                        item_key=item_key,
                        entity_id=eid,
                        position_key=TIMELESS_POSITION_KEY,
                        is_back_applicable=False,
                        payload_sha256=canonical_sha(d_payload),
                        payload=d_payload,
                    )
                )
        if design_items:
            tx.illustrations.upsert_registry_items(generation.id, design_items)

        # Seal registry from canonical ordered hashes of all persisted registry items.
        ordered_hashes: list[dict[str, str]] = []
        offset = 0
        while True:
            page, total = tx.illustrations.query_registry_items(
                generation.id, offset=offset, limit=200
            )
            for item in page:
                ordered_hashes.append(
                    {
                        "kind": item.kind.value,
                        "item_key": item.item_key,
                        "entity_id": item.entity_id,
                        "position_key": item.position_key,
                        "payload_sha256": item.payload_sha256,
                    }
                )
            offset += len(page)
            if offset >= total or not page:
                break

        registry_sha256 = canonical_sha(
            {"kind": "illustration_registry_v2" if anchored else "illustration_registry_v1", "items": ordered_hashes}
        )
        sealed_gen = tx.illustrations.seal_registry(
            generation.book_id, generation.id, registry_sha256=registry_sha256
        )

        if self._plan_chapter_scopes is not None:
            return bool(
                self._plan_chapter_scopes(tx, sealed_gen, snapshot, id_factory=id_factory)
            )
        return False

    @staticmethod
    def _mark_task_succeeded(tx: UnitOfWork, task_id: str) -> None:
        task = tx.tasks.get(task_id)
        if task is None:
            return
        if task.status.value == "pending":
            task = task.start()
        if task.status.value == "running":
            tx.tasks.save(task.succeed())

    @staticmethod
    def _mark_task_failed(tx: UnitOfWork, task_id: str, reason_code: str) -> None:
        task = tx.tasks.get(task_id)
        if task is None:
            return
        if task.status.value == "pending":
            task = task.start()
        if task.status.value == "running":
            err_type = (
                ErrorType.CONFIGURATION
                if reason_code in {
                    IllustrationReasonCode.ROUTE_UNAVAILABLE.value,
                    IllustrationReasonCode.ATOMIC_INPUT_TOO_LARGE.value,
                    IllustrationReasonCode.SPLIT_DEPTH_EXHAUSTED.value,
                    IllustrationReasonCode.SCOPE_LIMIT_EXHAUSTED.value,
                    IllustrationReasonCode.CALL_LIMIT_EXHAUSTED.value,
                }
                else ErrorType.MODEL_OUTPUT
                if reason_code in {
                    IllustrationReasonCode.MODEL_OUTPUT_INVALID.value,
                    IllustrationReasonCode.PROVIDER_TRUNCATED.value,
                }
                else ErrorType.PERMANENT
            )
            tx.tasks.save(task.fail(TaskError(type=err_type, message=reason_code)))

    @staticmethod
    def _supersede_task(tx: UnitOfWork, task_id: str) -> None:
        task = tx.tasks.get(task_id)
        if task is not None and task.status.value in {"pending", "running", "failed"}:
            tx.tasks.save(task.supersede())

    @staticmethod
    def _abort_stale_running_scope(
        tx: UnitOfWork,
        scope: IllustrationScope,
        *,
        task_id: str,
        book_id: str,
        generation_id: str,
        reason_code: str,
    ) -> None:
        if scope.state is IllustrationScopeState.RUNNING:
            try:
                tx.illustrations.fail_scope(
                    scope.id, attempt_id=None, reason_code=reason_code
                )
            except IllustrationOwnershipError:
                pass
            finalize_generation_state_in_tx(
                tx, book_id, generation_id, fallback_reason=reason_code
            )
        IllustrationReference._supersede_task(tx, task_id)

    @staticmethod
    def _refresh_generation_state(
        tx: UnitOfWork,
        book_id: str,
        generation_id: str,
        reason_code: str,
    ) -> None:
        finalize_generation_state_in_tx(
            tx, book_id, generation_id, fallback_reason=reason_code
        )


_LEADING_GENERIC_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "his",
        "her",
        "their",
        "my",
        "our",
        "your",
        "some",
        "one",
        "old",
        "young",
        "little",
        "small",
        "big",
        "large",
        "tall",
        "short",
        "thin",
        "fat",
        "tiny",
        "giant",
        "strange",
        "dark",
    }
)
_INNER_CONNECTOR_WORDS = frozenset(
    {
        "of",
        "in",
        "on",
        "at",
        "by",
        "to",
        "for",
        "and",
        "or",
        "the",
        "a",
        "an",
        "de",
        "van",
        "von",
        "la",
        "le",
        "du",
    }
)
_PERSON_GENERIC_TOKENS = (
    (_BLOCKING_STOPWORDS | _LEADING_GENERIC_WORDS | _INNER_CONNECTOR_WORDS | _CARD_EXTRA_GENERIC_TOKENS)
    - {
        "keeper", "cat", "owl", "dog", "house", "room", "street", "road", "door", "building", "place",
        "кот", "кошка", "сова", "дом", "комната", "улица", "дорога", "дверь", "здание", "место",
    }
)
_NAME_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9'-]+")


def _score_canonical_name(name: str) -> tuple[int, int, int]:
    """Return `(tier, short_len_flag, proper_word_count)` for canonical name ranking."""
    words = _NAME_WORD_RE.findall(name)
    if not words:
        return (0, 0, 0)
    tier = 0
    if 1 <= len(words) <= 5:
        trimmed = words[1:] if len(words) > 1 and words[0].lower() == "the" else words
        content_words = [w for w in trimmed if w.lower() not in _INNER_CONNECTOR_WORDS]
        cond_a = (
            bool(content_words)
            and all(w[0].isupper() for w in content_words)
            and (
                content_words[0].lower() not in _LEADING_GENERIC_WORDS
                or len(content_words) >= 2
            )
        )
        cond_b = any(w[0].isupper() for w in words[1:])
        if cond_a or cond_b:
            tier = 2
        elif words[0][0].isupper() and words[0].lower() not in _LEADING_GENERIC_WORDS:
            tier = 1
    short_len = 1 if len(words) <= 4 else 0
    proper_word_count = sum(
        1 for w in words if w[0].isupper() and w.lower() not in _INNER_CONNECTOR_WORDS
    )
    return (tier, short_len, proper_word_count)


def _choose_canonical_name(
    members: Sequence[Mapping[str, Any]],
    *,
    glossary_source_keys: frozenset[str] = frozenset(),
) -> str:
    """Deterministically choose the best book-neutral canonical name from cluster members."""
    if not members:
        return ""
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for m in members:
        raw_name = str(m.get("name", "")).strip()
        if not raw_name:
            continue
        pos = str(m.get("position_key", ""))
        norm = normalize_name_token(raw_name) or raw_name.casefold()
        grouped[norm].append((raw_name, pos))
    if not grouped:
        return str(members[0].get("name", "")).strip()

    candidates: list[tuple[tuple[int, int, int, int, int, str, str], str]] = []
    for entries in grouped.values():
        spelling_counts: dict[str, int] = defaultdict(int)
        spelling_min_pos: dict[str, str] = {}
        group_min_pos = min(pos for _, pos in entries)
        for spelling, pos in entries:
            spelling_counts[spelling] += 1
            if spelling not in spelling_min_pos or pos < spelling_min_pos[spelling]:
                spelling_min_pos[spelling] = pos
        rep_name = min(
            spelling_counts.keys(),
            key=lambda s: (
                -spelling_counts[s],
                -_score_canonical_name(s)[0],
                spelling_min_pos[s],
                s.casefold(),
            ),
        )
        tier, short_len, proper_word_count = _score_canonical_name(rep_name)
        in_glossary = 1 if glossary_key(rep_name) in glossary_source_keys else 0
        total_count = len(entries)
        sort_key = (
            -tier,
            -in_glossary,
            -total_count,
            -short_len,
            -min(proper_word_count, 3),
            group_min_pos,
            rep_name.casefold(),
        )
        candidates.append((sort_key, rep_name))
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _display_name_at_position(entity: Mapping[str, Any], event_position_key: str) -> str:
    """Return spoiler-free display name for `entity` using only variants seen by `event_position_key`."""
    raw_positions = entity.get("alias_first_positions")
    if isinstance(raw_positions, Mapping) and event_position_key:
        eligible = {
            str(name).strip(): str(pos)
            for name, pos in raw_positions.items()
            if name is not None
            and str(name).strip()
            and isinstance(pos, str)
            and pos
            and pos <= event_position_key
        }
        if eligible:
            canonical = str(entity.get("canonical_name") or "").strip()
            if canonical:
                canonical_norm = normalize_name_token(canonical)
                if canonical in eligible or (
                    canonical_norm
                    and any(normalize_name_token(n) == canonical_norm for n in eligible)
                ):
                    return canonical
            chosen = _choose_canonical_name(
                [{"name": n, "position_key": p} for n, p in eligible.items()]
            )
            if chosen:
                return chosen
    return str(entity.get("canonical_name", ""))


_ANATOMICAL_DESIGN_TRAITS: frozenset[str] = frozenset(
    {"build", "distinctive_mark", "hair", "eyes", "age_appearance"}
)

_TRAIT_PATTERNS: Mapping[str, re.Pattern[str]] = {
    "hair": re.compile(
        r"\b(?:hair|haired|blond|blonde|redhead|curly|braid|braids|beard|bearded|"
        r"mustache|moustache|bald|shaggy|bun)\b"
        r"|\b(?:волос|кудр|кос[аыуе]|бород|усы\b|усов\b|усами\b|лыс|пучок|лохмат)",
        re.IGNORECASE,
    ),
    "eyes": re.compile(
        r"\b(?:eye|eyes|gaze|sleep|asleep|sleeping|awake|woke|waking|closed|opened|open\s+eyes)\b"
        r"|\b(?:глаз|взгляд|спящ|во\s+сне|закрыт\w*\s+глаз|проснул)",
        re.IGNORECASE,
    ),
    "build": re.compile(
        r"\b(?:tall|short|slender|stout|thin|broad|beefy|giant|plump|skinny|stocky|bony|"
        r"woman|man|boy|girl|human|person|cat|dog|owl|bird|animal|creature|quadruped|silhouette|figure)\b"
        r"|\b(?:рост|худощ|крепк|высок|крупн|грузн|великан|худой|худая|тощ|полн|костляв|"
        r"женщин|мужчин|человек|кошк|кот\b|животн)",
        re.IGNORECASE,
    ),
    "age_appearance": re.compile(
        r"\b(?:young|old|elderly|child|boy|girl|teen|teenager|baby|infant|toddler|middle-aged)\b"
        r"|\b(?:молод|стар|ребён|ребен|девоч|мальч|младен|малыш|грудн|пожил)",
        re.IGNORECASE,
    ),
    "attire_default": re.compile(
        r"\b(?:coat|dress|cloak|hat|robe|robes|uniform|suit|boots|trousers|jacket|shirt|tie|scarf|"
        r"blanket|blankets|swaddl\w*|wrapped|shawl|pajamas|pyjamas|nightgown)\b"
        r"|\b(?:плать|плащ|пальт|шляп|костюм|куртк|галстук|шарф|рубаш|манти|сапог|"
        r"одеял|пелёнк|пеленк|свёртк|свертк|пижам)",
        re.IGNORECASE,
    ),
    "distinctive_mark": re.compile(
        r"\b(?:scar|freckle|freckles|tattoo|limp|glasses|spectacles|lightning)\b"
        r"|\b(?:шрам|веснуш|очки|очков|очках|родинк|молни)",
        re.IGNORECASE,
    ),
    "palette_value": re.compile(
        r"\b(?:pale|dark|bright|shadow)\b|\b(?:светл|тёмн|темн|бледн)",
        re.IGNORECASE,
    ),
    "architecture": re.compile(
        r"\b(?:stone|wood|wooden|brick|arch|tower|hall)\b|\b(?:камен|деревян|башн|зал)",
        re.IGNORECASE,
    ),
    "atmosphere": re.compile(
        r"\b(?:dim|mist|fog|warm|gloomy|lamp|lamps|lantern|lanterns|streetlamp|streetlamps|"
        r"lit|unlit|extinguished|darkness|night|dusk|dawn)\b"
        r"|\b(?:туман|мрачн|светл|уютн|фонар|темнот|ночн|сумерк|освещен)",
        re.IGNORECASE,
    ),
}

_ECHO_STOPWORDS_EXACT = frozenset(
    {
        "the",
        "and",
        "for",
        "from",
        "with",
        "into",
        "over",
        "near",
        "his",
        "her",
        "its",
        "she",
        "him",
        "they",
        "them",
        "that",
        "this",
        "not",
        "but",
        "are",
        "was",
        "were",
        "has",
        "had",
        "have",
        "been",
        "out",
        "off",
        "all",
        "one",
        "two",
        "very",
        "too",
        "short",
        "long",
        "dark",
        "light",
        "pale",
        "tall",
        "small",
        "large",
        "heavy",
        "simple",
        "plain",
        "worn",
        "thick",
        "thin",
        "average",
        "neutral",
        "figure",
        "person",
        "house",
        "room",
        "street",
        "wearing",
        "dressed",
        "looking",
        "как",
        "для",
        "при",
        "под",
        "над",
        "без",
        "или",
        "его",
        "её",
        "ее",
        "они",
        "она",
        "оно",
        "это",
        "что",
        "был",
        "была",
        "были",
        "быть",
        "все",
        "всё",
        "так",
        "уже",
        "ещё",
        "еще",
        "нет",
        "там",
        "тут",
        "где",
        "кто",
        "про",
        "чем",
        "тем",
    }
)
_ECHO_STOPWORDS_RU_PREFIXES: tuple[str, ...] = (
    "коротк",
    "длинн",
    "тёмн",
    "темн",
    "светл",
    "высок",
    "прост",
    "обычн",
    "нейтральн",
)
_ECHO_TOKEN_RE = re.compile(r"[a-zа-яё]{3,}")


def _echo_content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for tok in _ECHO_TOKEN_RE.findall(text.casefold()):
        if tok in _ECHO_STOPWORDS_EXACT or tok.startswith(_ECHO_STOPWORDS_RU_PREFIXES):
            continue
        tokens.add(tok)
    return tokens


def resolve_appearance_with_design_fallback(
    explicit_facts: Sequence[Mapping[str, Any]],
    design_traits: Sequence[Mapping[str, Any]],
    *,
    excluded_facts: Sequence[Mapping[str, Any]] = (),
    compact_description_en: str = "",
    compact_description_ru: str = "",
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Combine explicit text facts with design fallback traits; explicit facts always win.

    Any design trait whose visual category is covered by active facts/compact descriptions,
    or whose category/lexical content echoes facts explicitly excluded by FACT_SCOPE (except
    `palette_value`), is suppressed so stale design assumptions never override chronology.
    When any fact in `explicit_facts` or `excluded_facts` carries `temporal_scope == "state_change"`,
    anatomical design traits (`build`, `distinctive_mark`, `hair`, `eyes`, `age_appearance`)
    are suppressed so a previous form never leaks across a transformation.
    """
    explicit_list = [thaw(f) for f in explicit_facts]
    has_state_change = any(
        str(f.get("temporal_scope", "")) == "state_change"
        for f in (*explicit_facts, *excluded_facts)
    )
    explicit_blob = " ".join(
        f"{f.get('description_en', '')} {f.get('description_ru', '')}"
        for f in explicit_list
    )
    active_blob = " ".join(
        part
        for part in (explicit_blob, compact_description_en, compact_description_ru)
        if part and part.strip()
    )
    excluded_blob = " ".join(
        f"{f.get('description_en', '')} {f.get('description_ru', '')}"
        for f in excluded_facts
    )
    has_excluded = bool(excluded_blob.strip())
    active_echo_tokens = _echo_content_tokens(active_blob) if has_excluded else set()
    excluded_echo_tokens = _echo_content_tokens(excluded_blob) if has_excluded else set()

    kept_design: list[dict[str, Any]] = []
    for trait_obj in design_traits:
        trait_name = str(trait_obj.get("trait", ""))
        if has_state_change and trait_name in _ANATOMICAL_DESIGN_TRAITS:
            continue
        pattern = _TRAIT_PATTERNS.get(trait_name)
        if pattern is not None and pattern.search(active_blob):
            continue
        if trait_name != "palette_value" and has_excluded:
            if pattern is not None and pattern.search(excluded_blob):
                continue
            trait_tokens = _echo_content_tokens(
                f"{trait_obj.get('description_en', '')} {trait_obj.get('description_ru', '')}"
            )
            echo_hits = (trait_tokens & excluded_echo_tokens) - active_echo_tokens
            if len(echo_hits) >= 2:
                continue
        kept_design.append(thaw(trait_obj))
    return tuple(explicit_list), tuple(kept_design)


choose_canonical_name = _choose_canonical_name
display_name_at_position = _display_name_at_position


__all__ = [
    "TIMELESS_POSITION_KEY",
    "IllustrationReference",
    "_choose_canonical_name",
    "_display_name_at_position",
    "build_alias_candidate_pairs",
    "choose_canonical_name",
    "display_name_at_position",
    "format_position_key",
    "resolve_appearance_with_design_fallback",
    "resolve_verdict_graph_clusters",
]
