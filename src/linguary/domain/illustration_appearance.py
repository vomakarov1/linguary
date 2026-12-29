"""Resolve chronological visual facts and compatible character cards by slot."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

type VisualSlot = Literal[
    "silhouette", "hair", "face", "upper", "lower", "footwear",
    "headwear", "accessory", "mark", "surface",
]
type FormFamily = Literal["human", "nonhuman"]
type AgeBand = Literal["infant", "child", "adolescent", "adult"]
type TemporalScope = Literal["permanent", "state_change", "episodic"]
type FactOperation = Literal["set", "clear"]

APPEARANCE_RULES_VERSION = 2
VISUAL_SLOT_ORDER = (
    "silhouette", "hair", "face", "upper", "lower", "footwear",
    "headwear", "accessory", "mark", "surface",
)
BASIC_CLOTHING_SLOTS: frozenset[VisualSlot] = frozenset({"upper", "lower", "footwear"})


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
        return (
            self.family is not None and self.family == other.family
            and self.form_key == other.form_key
            and (self.age_band is None or other.age_band is None or self.age_band == other.age_band)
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
    for form in forms:
        if form.known_at <= event_position:
            previous = by_position.setdefault(form.known_at, form)
            if previous is not None:
                if not previous.compatible_with(form):
                    by_position[form.known_at] = None
                elif previous.age_band is None or (
                    previous.form_class_en is None and form.form_class_en is not None
                ):
                    by_position[form.known_at] = replace(
                        previous,
                        age_band=previous.age_band or form.age_band,
                        form_class_en=previous.form_class_en or form.form_class_en,
                    )
    positions = sorted(by_position)
    known_ages: dict[str, AgeBand] = {}
    known_classes: dict[str, str] = {}
    for position in positions:
        form = by_position[position]
        if form is None or form.family is None:
            continue
        if form.age_band is not None:
            known_ages[form.form_key] = form.age_band
        if form.form_class_en:
            known_classes[form.form_key] = form.form_class_en
        new_age = form.age_band or known_ages.get(form.form_key)
        new_class = form.form_class_en or known_classes.get(form.form_key)
        if new_age != form.age_band or new_class != form.form_class_en:
            by_position[position] = replace(form, age_band=new_age, form_class_en=new_class)
    current = by_position[positions[-1]] if positions else None
    card = next((
        card for card in cards if current is not None and card.form.compatible_with(current)
        and card.form.known_at <= event_position
    ), None)
    card_facts = {part.fact_ids: part for part in card.parts if part.fact_ids} if card else {}

    form_boundary: str | None = None
    if current is not None and current.family is not None:
        run_start = positions[-1]
        for pos in reversed(positions[:-1]):
            prev_form = by_position[pos]
            if prev_form is None or not prev_form.compatible_with(current):
                form_boundary = run_start
                break
            run_start = pos

    occupied: set[VisualSlot] = set()
    resolved: list[VisualPart] = []
    for position, form_key, part in sorted(facts, key=lambda fact: (fact[0], fact[2].fact_ids), reverse=True):
        if position > event_position:
            continue
        if part.operation == "clear":
            if occupied.issuperset(part.slots):
                continue
        elif occupied.intersection(part.slots):
            continue
        if current is None or current.family is None:
            if form_key is not None or (positions and position < positions[-1]):
                continue
        else:
            if (
                part.temporal_scope in {"state_change", "episodic"}
                and form_boundary is not None
                and position < form_boundary
            ):
                continue
            index = bisect_right(positions, position) - 1
            previous = by_position[positions[max(0, index)]]
            if (
                form_key is None
                and form_boundary is not None
                and position < form_boundary
                and (
                    index < 0
                    or previous is None
                    or (previous.age_band is None and current.age_band is not None)
                )
            ):
                continue
            if ((form_key is not None and form_key != current.form_key)
                    or previous is None or not previous.compatible_with(current)):
                continue
        occupied.update(part.slots)
        if part.operation != "clear":
            resolved.append(card_facts.get(part.fact_ids, part))

    if card is not None:
        suppressed_design_slots = occupied | BASIC_CLOTHING_SLOTS
        resolved.extend(
            part for part in card.parts
            if part.origin == "design_assumption"
            and not suppressed_design_slots.intersection(part.slots)
        )
    resolved.sort(key=lambda part: min(VISUAL_SLOT_ORDER.index(slot) for slot in part.slots))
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
