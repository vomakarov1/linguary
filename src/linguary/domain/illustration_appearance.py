"""Resolve chronological visual facts and compatible character cards by slot."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, replace
import re
from typing import Literal

from linguary.domain.content_plan import canonical_sha

type VisualSlot = Literal[
    "silhouette", "hair", "face", "upper", "lower", "footwear",
    "headwear", "accessory", "mark", "surface",
]
type FormFamily = Literal["human", "nonhuman"]
type AgeBand = Literal["infant", "child", "adolescent", "adult"]
type TemporalScope = Literal["permanent", "state_change", "episodic"]
type FactOperation = Literal["set", "clear"]

APPEARANCE_RULES_VERSION = 3
FORM_KEY_RULES_VERSION = 2
VISUAL_SLOT_ORDER = (
    "silhouette", "hair", "face", "upper", "lower", "footwear",
    "headwear", "accessory", "mark", "surface",
)
BASIC_CLOTHING_SLOTS: frozenset[VisualSlot] = frozenset({"upper", "lower", "footwear"})
_FACIAL_HAIR_RE = re.compile(
    r"\b(?:facial\s+hair|beard|bearded|mustache|moustache|mustached|moustached|"
    r"whiskers|goatee|stubble|sideburns|mutton\s*chops)\b",
    re.IGNORECASE,
)
_EXPLICIT_HEAD_HAIR_RE = re.compile(
    r"\b(?:hair|haired|locks|curls|bun|ponytail|bangs|fringe|bald|balding|mane|tresses|"
    r"ringlets|plait|plaits|dreadlocks|pigtail|pigtails|bob|waves|afro|buzzcut)\b",
    re.IGNORECASE,
)
_BRAID_RE = re.compile(r"\b(?:braid|braids)\b", re.IGNORECASE)
_FACIAL_HAIR_PHRASE_RE = re.compile(r"\bfacial\s+hair\b", re.IGNORECASE)


def build_form_key(family: FormFamily | None, form_class_en: str, age_band: AgeBand | None = None) -> str:
    """Compute a deterministic form key; human forms with an explicit age_band get distinct era keys."""
    if family == "human":
        return canonical_sha(("human", "human", age_band) if age_band is not None else ("human", "human"))[:16]
    cleaned = " ".join(re.sub(r"[^\w\s-]+", " ", form_class_en.casefold()).split())
    return canonical_sha((family, cleaned))[:16]


LEGACY_HUMAN_FORM_KEY = build_form_key("human", "human", None)
TIME_JUMP_FORM_KEY = build_form_key(None, "time jump", None)
_HUMAN_ERA_FORM_KEYS: frozenset[str] = frozenset(
    {LEGACY_HUMAN_FORM_KEY, *(build_form_key("human", "human", a) for a in ("infant", "child", "adolescent", "adult"))}
)


def _hair_facets(part: VisualPart) -> frozenset[str]:
    if part.operation == "clear":
        return frozenset({"head", "facial"})
    text = part.description_en
    has_facial = bool(_FACIAL_HAIR_RE.search(text))
    cleaned = _FACIAL_HAIR_PHRASE_RE.sub(" ", text)
    has_head = bool(_EXPLICIT_HEAD_HAIR_RE.search(cleaned)) or (not has_facial and bool(_BRAID_RE.search(cleaned)))
    return frozenset({"facial"}) if has_facial and not has_head else (frozenset({"head"}) if has_head and not has_facial else frozenset({"head", "facial"}))


@dataclass(frozen=True, slots=True)
class VisualPart:
    slots: tuple[VisualSlot, ...]
    description_en: str
    origin: Literal["source_fact", "design_assumption"]
    fact_ids: tuple[str, ...] = ()
    assumption_ru: str | None = None
    temporal_scope: TemporalScope | None = None
    operation: FactOperation = "set"


@dataclass(frozen=True, slots=True)
class FormEvidence:
    form_key: str
    family: FormFamily | None
    age_band: AgeBand | None
    known_at: str
    form_class_en: str | None = None

    def compatible_with(self, other: FormEvidence) -> bool:
        if self.family is None or self.family != other.family:
            return False
        if self.age_band is not None and other.age_band is not None and self.age_band != other.age_band:
            return False
        if self.form_key == other.form_key:
            return True
        return self.family == "human" and (
            self.age_band is None or other.age_band is None
            or self.form_key in _HUMAN_ERA_FORM_KEYS or other.form_key in _HUMAN_ERA_FORM_KEYS
        )


def format_form_label(
    family: str | None,
    form_class_en: str | None = None,
    age_band: str | None = None,
) -> str | None:
    """Build a human-readable form label from family, English form class, and age band."""
    fam = (family or "").strip()
    cls = (form_class_en or "").strip()
    age = (age_band or "").strip()
    desc = cls or fam
    if age and desc:
        desc = f"{desc}, {age}"
    elif age:
        desc = age
    if desc and fam and fam != desc and not desc.startswith(f"{fam},"):
        desc = f"{fam}: {desc}"
    return desc or None


@dataclass(frozen=True, slots=True)
class CharacterCard:
    form: FormEvidence
    parts: tuple[VisualPart, ...]


@dataclass(frozen=True, slots=True)
class ResolvedAppearance:
    parts: tuple[VisualPart, ...]
    form_key: str | None = None
    form_label: str | None = None

    @property
    def visual_anchor_en(self) -> str:
        anchor = ", ".join(part.description_en for part in self.parts if part.description_en)
        return anchor + "." if anchor and anchor[-1] not in ".!?" else anchor


def resolve_character_appearance(
    forms: Sequence[FormEvidence],
    cards: Sequence[CharacterCard],
    facts: Sequence[tuple[str, str | None, VisualPart]],
    *,
    event_position: str,
) -> ResolvedAppearance:
    by_position: dict[str, FormEvidence | None] = {}
    jump_positions: set[str] = set()
    for form in forms:
        if form.known_at <= event_position:
            if form.family is None and form.form_key == TIME_JUMP_FORM_KEY:
                jump_positions.add(form.known_at)
            previous = by_position.setdefault(form.known_at, form)
            if previous is not None:
                if not previous.compatible_with(form):
                    by_position[form.known_at] = None
                elif previous.age_band is None or (
                    previous.form_class_en is None and form.form_class_en is not None
                ):
                    by_position[form.known_at] = replace(
                        previous,
                        form_key=form.form_key if previous.age_band is None and form.age_band is not None else previous.form_key,
                        age_band=previous.age_band or form.age_band,
                        form_class_en=previous.form_class_en or form.form_class_en,
                    )
    positions = sorted(by_position)
    known_human_age: AgeBand | None = None
    known_human_key: str | None = None
    known_human_class: str | None = None
    jump_barrier: str | None = None
    age_barrier: str | None = None
    known_classes: dict[str, str] = {}
    barriers_at: dict[str, tuple[str | None, str | None]] = {}
    for position in positions:
        form = by_position[position]
        if form is None or form.family is None:
            if position in jump_positions and known_human_age != "adult":
                known_human_age = known_human_key = known_human_class = None
                jump_barrier = position
                barriers_at[position] = (jump_barrier, age_barrier)
            else:
                barriers_at[position] = (None, None)
            continue
        if form.family == "human":
            if form.age_band is not None:
                if known_human_age is not None and form.age_band != known_human_age:
                    known_human_class = None
                    age_barrier = position
                known_human_age, known_human_key = form.age_band, form.form_key
                known_human_class = form.form_class_en or known_human_class
                barriers_at[position] = (jump_barrier, age_barrier)
            else:
                new_age = known_human_age
                new_key = known_human_key if known_human_age is not None and known_human_key else form.form_key
                known_human_class = form.form_class_en or known_human_class
                new_class = form.form_class_en or known_human_class
                if new_age != form.age_band or new_key != form.form_key or new_class != form.form_class_en:
                    by_position[position] = replace(form, form_key=new_key, age_band=new_age, form_class_en=new_class)
                barriers_at[position] = (jump_barrier, age_barrier)
        else:
            if form.form_class_en:
                known_classes[form.form_key] = form.form_class_en
            new_class = form.form_class_en or known_classes.get(form.form_key)
            if new_class != form.form_class_en:
                by_position[position] = replace(form, form_class_en=new_class)
            barriers_at[position] = (None, None)
    current = by_position[positions[-1]] if positions else None
    current_jump_barrier, current_age_barrier = barriers_at[positions[-1]] if positions else (None, None)
    card_barrier = max((b for b in (current_jump_barrier, current_age_barrier) if b is not None), default=None)

    form_boundary: str | None = None
    if current is not None and current.family is not None:
        run_start = positions[-1]
        for pos in reversed(positions[:-1]):
            prev_form = by_position[pos]
            if prev_form is None or not prev_form.compatible_with(current):
                form_boundary = run_start
                break
            run_start = pos

    compatible_cards = [
        c for c in cards
        if current is not None and c.form.compatible_with(current) and c.form.known_at <= event_position
        and (card_barrier is None or c.form.known_at >= card_barrier)
    ]
    card = max(
        compatible_cards,
        key=lambda c: (current is not None and c.form.age_band == current.age_band, current is not None and c.form.form_key == current.form_key, c.form.known_at),
    ) if compatible_cards else None
    card_facts = {part.fact_ids: part for part in card.parts if part.fact_ids} if card else {}

    occupied: set[VisualSlot] = set()
    hair_facets: set[str] = set()
    resolved: list[VisualPart] = []
    for position, form_key, part in sorted(facts, key=lambda fact: (fact[0], fact[2].fact_ids), reverse=True):
        if position > event_position:
            continue
        effective = card_facts.get(part.fact_ids, part) if part.operation != "clear" else part
        is_hair = part.slots == ("hair",)
        facets = _hair_facets(effective) if is_hair else frozenset()
        if is_hair:
            if hair_facets >= facets if part.operation == "clear" else bool(hair_facets & facets):
                continue
        elif occupied.issuperset(part.slots) if part.operation == "clear" else bool(occupied.intersection(part.slots)):
            continue
        if current is None or current.family is None:
            if form_key is not None or (positions and position < positions[-1]):
                continue
        else:
            if (current_jump_barrier is not None and position < current_jump_barrier) or (
                part.temporal_scope in {"state_change", "episodic"}
                and form_boundary is not None
                and position < form_boundary
            ):
                continue
            index = bisect_right(positions, position) - 1
            prev_pos = positions[max(0, index)]
            previous = by_position[prev_pos]
            post_jump_fact = (
                current_jump_barrier is not None
                and position >= current_jump_barrier
                and prev_pos in jump_positions
                and (form_key is None or form_key == current.form_key)
            )
            explicit_era = post_jump_fact or (
                form_key is not None
                and form_key == current.form_key
                and current.family == "human"
                and form_key in _HUMAN_ERA_FORM_KEYS
                and form_key != LEGACY_HUMAN_FORM_KEY
            )
            if not explicit_era:
                if (current_age_barrier is not None and position < current_age_barrier) or (
                    form_key is None
                    and form_boundary is not None
                    and position < form_boundary
                    and (index < 0 or previous is None)
                ):
                    continue
                if previous is None or not previous.compatible_with(current):
                    continue
                if form_key is not None and form_key != current.form_key and not (
                    current.family == "human" and (
                        form_key in {previous.form_key, LEGACY_HUMAN_FORM_KEY}
                        or (current.age_band is not None and form_key == build_form_key("human", "human", current.age_band))
                    )
                ):
                    continue
        occupied.update(part.slots)
        hair_facets.update(facets)
        if part.operation != "clear":
            resolved.append(effective)

    if card is not None:
        suppressed_design_slots = occupied | BASIC_CLOTHING_SLOTS
        resolved.extend(
            part for part in card.parts
            if part.origin == "design_assumption"
            and not suppressed_design_slots.intersection(part.slots)
        )
    resolved.sort(key=lambda part: (
        min(VISUAL_SLOT_ORDER.index(slot) for slot in part.slots),
        1 if part.slots == ("hair",) and _hair_facets(part) == frozenset({"facial"}) else 0,
    ))
    chosen_form = (
        card.form
        if card is not None
        else (current if current is not None and current.family is not None else None)
    )
    resolved_form_key = chosen_form.form_key if chosen_form is not None else None
    resolved_form_label = (
        format_form_label(
            chosen_form.family,
            chosen_form.form_class_en or (current.form_class_en if current is not None else None),
            chosen_form.age_band or (current.age_band if current is not None else None),
        )
        if chosen_form is not None
        else None
    )
    return ResolvedAppearance(
        tuple(resolved),
        form_key=resolved_form_key,
        form_label=resolved_form_label,
    )
