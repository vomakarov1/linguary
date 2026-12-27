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

VISUAL_SLOT_ORDER = (
    "silhouette", "hair", "face", "upper", "lower", "footwear",
    "headwear", "accessory", "mark", "surface",
)


@dataclass(frozen=True, slots=True)
class VisualPart:
    slots: tuple[VisualSlot, ...]
    description_en: str
    origin: Literal["source_fact", "design_assumption"]
    fact_ids: tuple[str, ...] = ()
    assumption_ru: str | None = None


@dataclass(frozen=True, slots=True)
class FormEvidence:
    form_key: str
    family: FormFamily | None
    age_band: AgeBand | None
    known_at: str

    def compatible_with(self, other: FormEvidence) -> bool:
        return (
            self.family is not None and self.family == other.family
            and self.form_key == other.form_key
            and (self.age_band is None or other.age_band is None or self.age_band == other.age_band)
        )


@dataclass(frozen=True, slots=True)
class CharacterCard:
    form: FormEvidence
    parts: tuple[VisualPart, ...]


@dataclass(frozen=True, slots=True)
class ResolvedAppearance:
    parts: tuple[VisualPart, ...]
    form_key: str | None = None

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
                elif previous.age_band is None:
                    by_position[form.known_at] = form
    positions = sorted(by_position)
    known_ages: dict[str, AgeBand] = {}
    for position in positions:
        form = by_position[position]
        if form is None or form.family is None:
            continue
        if form.age_band is not None:
            known_ages[form.form_key] = form.age_band
        elif form.form_key in known_ages:
            by_position[position] = replace(form, age_band=known_ages[form.form_key])
    current = by_position[positions[-1]] if positions else None
    card = next((
        card for card in cards if current is not None and card.form.compatible_with(current)
        and card.form.known_at <= event_position
    ), None)
    card_facts = {part.fact_ids: part for part in card.parts if part.fact_ids} if card else {}

    occupied: set[VisualSlot] = set()
    resolved: list[VisualPart] = []
    for position, form_key, part in sorted(facts, key=lambda fact: (fact[0], fact[2].fact_ids), reverse=True):
        if position > event_position or occupied.intersection(part.slots):
            continue
        if current is None or current.family is None:
            if form_key is not None or (positions and position < positions[-1]):
                continue
        else:
            index = bisect_right(positions, position) - 1
            previous = by_position[positions[max(0, index)]]
            if ((form_key is not None and form_key != current.form_key)
                    or previous is None or not previous.compatible_with(current)):
                continue
        occupied.update(part.slots)
        resolved.append(card_facts.get(part.fact_ids, part))

    if card is not None:
        resolved.extend(
            part for part in card.parts
            if part.origin == "design_assumption" and not occupied.intersection(part.slots)
        )
    resolved.sort(key=lambda part: min(VISUAL_SLOT_ORDER.index(slot) for slot in part.slots))
    resolved_form_key = (
        card.form.form_key
        if card is not None
        else (current.form_key if current is not None and current.family is not None else None)
    )
    return ResolvedAppearance(tuple(resolved), form_key=resolved_form_key)
