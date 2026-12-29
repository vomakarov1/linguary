"""Shared authentic v2 character-anchor test fixtures matching real producers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from linguary.application.illustration_context import normalize_name_token
from linguary.application.illustration_validation import (
    ChapterIllustrationPlan,
    IllustrationAppearance,
    IllustrationAppearancePart,
    IllustrationVisualPartSource,
    ValidatedMoment,
)
from linguary.domain.content_plan import SourceAnchor, canonical_sha
from linguary.domain.illustration_appearance import format_form_label
from linguary.domain.illustrations import (
    ILLUSTRATION_STYLE_MONOCHROME_INK,
    TIMELESS_POSITION_KEY,
    IllustrationRegistryKind,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    RegistryItem,
    format_position_key,
)


def make_form_key(family: str, form_class_en: str) -> str:
    """Compute the exact 16-char SHA form_key produced by `illustration_reference.py`."""
    identity = "human" if family == "human" else normalize_name_token(form_class_en)
    return canonical_sha((family, identity))[:16]


@dataclass(frozen=True, slots=True)
class SeededV2CardBundle:
    entity_id: str
    human_form_key: str
    human_form_label: str
    cat_form_key: str
    cat_form_label: str
    human_fact_id: str
    cat_fact_id: str
    human_anchor: str
    cat_anchor: str


def seed_v2_mcgonagall_fixture(
    tx: Any,
    *,
    generation_id: str,
    section_id: str,
    section_title: str,
    block_id: str,
    quote: str,
    char_start: int = 0,
    entity_id: str = "ent-mcgonagall",
    canonical_name: str = "Professor McGonagall",
    glossary_translation_ru: str | None = "Профессор Макгонагалл",
    human_assumption_ru: str = "Выбрана строгая тёмная мантия по умолчанию",
    cat_assumption_ru: str = "Полосатая шерсть кошки",
    include_cat_card: bool = True,
    moment_form: str = "human",
    moment_title_ru: str = "Сцена у фонаря",
    include_chapter_scope: bool = True,
) -> SeededV2CardBundle:
    """Persist producer-authentic v2 ENTITY, FACT, DESIGN, and CHAPTER payloads."""
    char_end = char_start + len(quote)
    pos_human = format_position_key(0, 0, char_end)
    pos_cat = format_position_key(0, 0, max(1, char_start + min(5, len(quote))))

    human_fk = make_form_key("human", "woman")
    human_label = format_form_label("human", "woman", "adult")
    assert human_label is not None
    cat_fk = make_form_key("nonhuman", "tabby cat")
    cat_label = format_form_label("nonhuman", "tabby cat", None)
    assert cat_label is not None

    human_fact_id = "extract:p0::f-bun"
    cat_fact_id = "extract:p0::f-cat"
    human_anchor = "dark hair drawn into a tight bun, plain dark wool robe."
    cat_anchor = "tabby fur with square markings, slim alert posture."

    forms: list[dict[str, Any]] = [
        {
            "form_key": human_fk,
            "family": "human",
            "form_class_en": "woman",
            "age_band": "adult",
            "known_at_position_key": pos_human,
            "source": {
                "block_id": block_id,
                "start": char_start,
                "end": char_end,
                "quote": quote,
            },
        }
    ]
    if include_cat_card:
        forms.insert(
            0,
            {
                "form_key": cat_fk,
                "family": "nonhuman",
                "form_class_en": "tabby cat",
                "age_band": None,
                "known_at_position_key": pos_cat,
                "source": {
                    "block_id": block_id,
                    "start": char_start,
                    "end": char_end,
                    "quote": quote,
                },
            },
        )

    ent_payload: dict[str, Any] = {
        "schema_version": 2,
        "entity_id": entity_id,
        "entity_kind": "person",
        "canonical_name": canonical_name,
        "aliases": [canonical_name],
        "alias_first_positions": {canonical_name: pos_cat},
        "occurrences": [
            {
                "occurrence_key": canonical_sha((block_id, char_start, char_end, "person")),
                "block_id": block_id,
                "char_start": char_start,
                "char_end": char_end,
            }
        ],
        "forms": forms,
        "section_orders": [0],
        "mention_count": 2,
        "first_position_key": pos_cat,
    }
    if glossary_translation_ru is not None:
        ent_payload["glossary_translation_ru"] = glossary_translation_ru

    fact_human = {
        "schema_version": 2,
        "fact_id": human_fact_id,
        "entity_id": entity_id,
        "temporal_scope": "permanent",
        "back_applicable": False,
        "reveals_future_spoiler": False,
        "is_back_applicable": False,
        "description_ru": "Тугой пучок волос",
        "description_en": "dark hair drawn into a tight bun",
        "slots": ["hair"],
        "operation": "set",
        "form_key": human_fk,
        "block_id": block_id,
        "char_start": char_start,
        "char_end": char_end,
        "quote": quote,
        "position_key": pos_human,
        "known_at_position_key": pos_human,
    }
    card_human = {
        "schema_version": 2,
        "entity_id": entity_id,
        "form_key": human_fk,
        "family": "human",
        "age_band": "adult",
        "form_class_en": "woman",
        "design_cutoff_position_key": pos_human,
        "visual_anchor_en": human_anchor,
        "parts": [
            {
                "slots": ["hair"],
                "description_en": "dark hair drawn into a tight bun",
                "origin": "source_fact",
                "fact_ids": [human_fact_id],
                "assumption_ru": None,
            },
            {
                "slots": ["upper", "lower"],
                "description_en": "plain dark wool robe",
                "origin": "design_assumption",
                "fact_ids": [],
                "assumption_ru": human_assumption_ru,
            },
        ],
    }

    reg_items = [
        RegistryItem(
            generation_id=generation_id,
            kind=IllustrationRegistryKind.ENTITY,
            item_key=entity_id,
            entity_id=entity_id,
            position_key=TIMELESS_POSITION_KEY,
            is_back_applicable=False,
            payload_sha256=canonical_sha(ent_payload),
            payload=ent_payload,
        ),
        RegistryItem(
            generation_id=generation_id,
            kind=IllustrationRegistryKind.FACT,
            item_key=human_fact_id,
            entity_id=entity_id,
            position_key=pos_human,
            is_back_applicable=False,
            payload_sha256=canonical_sha(fact_human),
            payload=fact_human,
        ),
        RegistryItem(
            generation_id=generation_id,
            kind=IllustrationRegistryKind.DESIGN,
            item_key=f"card:{entity_id}:{human_fk}",
            entity_id=entity_id,
            position_key=pos_human,
            is_back_applicable=False,
            payload_sha256=canonical_sha(card_human),
            payload=card_human,
        ),
    ]

    if include_cat_card:
        fact_cat = {
            "schema_version": 2,
            "fact_id": cat_fact_id,
            "entity_id": entity_id,
            "temporal_scope": "permanent",
            "back_applicable": False,
            "reveals_future_spoiler": False,
            "is_back_applicable": False,
            "description_ru": "Полосатая шерсть с отметинами вокруг глаз",
            "description_en": "tabby fur with square markings",
            "slots": ["surface"],
            "operation": "set",
            "form_key": cat_fk,
            "block_id": block_id,
            "char_start": char_start,
            "char_end": char_end,
            "quote": quote,
            "position_key": pos_cat,
            "known_at_position_key": pos_cat,
        }
        card_cat = {
            "schema_version": 2,
            "entity_id": entity_id,
            "form_key": cat_fk,
            "family": "nonhuman",
            "age_band": None,
            "form_class_en": "tabby cat",
            "design_cutoff_position_key": pos_cat,
            "visual_anchor_en": cat_anchor,
            "parts": [
                {
                    "slots": ["surface"],
                    "description_en": "tabby fur with square markings",
                    "origin": "source_fact",
                    "fact_ids": [cat_fact_id],
                    "assumption_ru": None,
                },
                {
                    "slots": ["silhouette"],
                    "description_en": "slim alert posture",
                    "origin": "design_assumption",
                    "fact_ids": [],
                    "assumption_ru": cat_assumption_ru,
                },
            ],
        }
        reg_items.extend(
            [
                RegistryItem(
                    generation_id=generation_id,
                    kind=IllustrationRegistryKind.FACT,
                    item_key=cat_fact_id,
                    entity_id=entity_id,
                    position_key=pos_cat,
                    is_back_applicable=False,
                    payload_sha256=canonical_sha(fact_cat),
                    payload=fact_cat,
                ),
                RegistryItem(
                    generation_id=generation_id,
                    kind=IllustrationRegistryKind.DESIGN,
                    item_key=f"card:{entity_id}:{cat_fk}",
                    entity_id=entity_id,
                    position_key=pos_cat,
                    is_back_applicable=False,
                    payload_sha256=canonical_sha(card_cat),
                    payload=card_cat,
                ),
            ]
        )

    tx.illustrations.upsert_registry_items(generation_id, reg_items)

    if include_chapter_scope:
        is_cat = moment_form == "cat"
        display_name_ru = glossary_translation_ru or canonical_name
        chosen_fk = cat_fk if is_cat else human_fk
        chosen_label = cat_label if is_cat else human_label
        chosen_anchor = cat_anchor if is_cat else human_anchor
        chosen_fid = cat_fact_id if is_cat else human_fact_id
        chosen_pos = pos_cat if is_cat else pos_human
        chosen_assump = cat_assumption_ru if is_cat else human_assumption_ru
        fact_slots = ("surface",) if is_cat else ("hair",)
        fact_desc = (
            "tabby fur with square markings"
            if is_cat
            else "dark hair drawn into a tight bun"
        )
        assump_slots = ("silhouette",) if is_cat else ("upper", "lower")
        assump_desc = "slim alert posture" if is_cat else "plain dark wool robe"

        appearance = IllustrationAppearance(
            entity_id=entity_id,
            name_ru=display_name_ru,
            description_ru=display_name_ru,
            description_en=chosen_anchor,
            fact_ids=(chosen_fid,),
            assumptions_ru=(chosen_assump,),
            name_en=canonical_name,
            form_key=chosen_fk,
            form_label=chosen_label,
            visual_anchor_en=chosen_anchor,
            parts=(
                IllustrationAppearancePart(
                    slots=fact_slots,
                    description_en=fact_desc,
                    origin="source_fact",
                    fact_ids=(chosen_fid,),
                    assumption_ru=None,
                    sources=(
                        IllustrationVisualPartSource(
                            fact_id=chosen_fid,
                            block_id=block_id,
                            start=char_start,
                            end=char_end,
                            quote=quote,
                            position_key=chosen_pos,
                        ),
                    ),
                ),
                IllustrationAppearancePart(
                    slots=assump_slots,
                    description_en=assump_desc,
                    origin="design_assumption",
                    fact_ids=(),
                    assumption_ru=chosen_assump,
                    sources=(),
                ),
            ),
        )
        chosen_prefix = (
            chosen_label.split(": ", 1)[1] if ": " in chosen_label else chosen_label
        )
        plan = ChapterIllustrationPlan(
            section_id=section_id,
            generation_id=generation_id,
            style=ILLUSTRATION_STYLE_MONOCHROME_INK,
            moments=(
                ValidatedMoment(
                    id="m-v2",
                    scene_id="s0",
                    title_ru=moment_title_ru,
                    reason_ru="Ключевой кадр",
                    event_ru="Персонаж появляется в кадре",
                    prompt_en=(
                        f"Monochrome black-and-white ink illustration. "
                        f"Visual details: Subject 1 ({chosen_prefix}): {chosen_anchor}"
                    ),
                    insert_after_block_id=block_id,
                    anchors=(
                        SourceAnchor(
                            block_id=block_id,
                            start=char_start,
                            end=char_end,
                            quote=quote,
                        ),
                    ),
                    character_descriptions=(appearance,),
                    location_descriptions=(),
                    assumptions_ru=(chosen_assump,),
                ),
            ),
            zero_reason_ru=None,
        )
        payload = plan.to_dict()
        # Sanity invariant: every seeded chapter payload round-trips cleanly.
        assert ChapterIllustrationPlan.from_dict(payload) == plan
        (ch_scope,) = tx.illustrations.upsert_scopes(
            generation_id,
            [
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.CHAPTER,
                    scope_key=f"chapter:{section_id}",
                    section_id=section_id,
                    section_order=0,
                    section_title=section_title,
                    input_sha256=canonical_sha({"seed": generation_id, "section_id": section_id}),
                )
            ],
        )
        tx.illustrations.accept_scope(
            ch_scope.id,
            attempt_id=None,
            expected_input_sha256=ch_scope.input_sha256,
            payload=payload,
            output_sha256=canonical_sha(payload),
            summary={"moment_count": len(plan.moments)},
        )

    return SeededV2CardBundle(
        entity_id=entity_id,
        human_form_key=human_fk,
        human_form_label=human_label,
        cat_form_key=cat_fk,
        cat_form_label=cat_label,
        human_fact_id=human_fact_id,
        cat_fact_id=cat_fact_id,
        human_anchor=human_anchor,
        cat_anchor=cat_anchor,
    )
