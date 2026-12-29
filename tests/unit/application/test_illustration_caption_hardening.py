"""MR Q1 tests: anti-spoiler caption_name, caption_en token validation, and PROMPT/CHAPTER cache checks."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import update

from linguary.adapters.config import (
    AppSettings,
    CheckSettings,
    LLMSettings,
    ReadingSettings,
    StorageSettings,
)
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.illustration_models import IllustrationScopeRow
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.validation import Py3LangidDetector
from linguary.application.analysis_pass_cache import encode_pass
from linguary.application.context_builder import ContextBuilder
from linguary.application.illustration_chapter import (
    IllustrationChapter,
    _build_prompt_scope_spec,
    _can_reuse_render_scope_payload,
    _caption_name_for_moment,
    _chapter_payload_has_anchored_parts,
    _dedupe_forbidden_caption_names,
    _validate_caption_en,
)
from linguary.application.illustration_context import IllustrationContext
from linguary.application.illustration_dto import (
    IllustrationCandidateEventV2DTO,
    IllustrationCandidatesV2Response,
    IllustrationPromptV2Response,
    IllustrationSelectionReasonDTO,
    IllustrationSelectionResponse,
    TextEvidenceDTO,
)
from linguary.application.illustration_reference import _display_name_at_position
from linguary.application.illustration_selection import SelectedMomentCard
from linguary.application.illustration_source import (
    IllustrationSource,
    _pass_model_dependencies,
)
from linguary.application.illustration_validation import IllustrationAppearance
from linguary.application.llm_dto import NarrativeAnalysisResponse, QuotedSceneResponse
from linguary.application.ports.llm import LLMClient, LLMRequest, LLMResponse, LLMResponseKind
from linguary.application.ports.persistence import BookRecord
from linguary.application.prompts.illustrations import _V2_STAGE_INSTRUCTIONS
from linguary.application.retry_policy import RetryPolicy
from linguary.application.token_budget import narrative_max_fragment_blocks_for
from linguary.composition.book_runtime import conditions_payload
from linguary.composition.illustration_runtime import IllustrationRuntime
from linguary.composition.migrations import apply_migrations
from linguary.composition.runtime_settings import RuntimeGeneration, RuntimeSettings
from linguary.domain import (
    AnalysisPassKind,
    AnalysisPassResult,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    SourceReference,
    SupportStatus,
    TaskStatus,
    TaskType,
)
from linguary.domain.book_conditions import BookConditions, thaw
from linguary.domain.content_plan import canonical_sha
from linguary.domain.illustrations import (
    ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
    TIMELESS_POSITION_KEY,
    IllustrationGenerationState,
    IllustrationPolicy,
    IllustrationRegistryKind,
    IllustrationScope,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettings,
    IllustrationSettingsRevision,
    RegistryItem,
    format_position_key,
)
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy


def _block(block_id: str, text: str, order: int, *, section_id: str = "sec-3") -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        section_id=section_id,
        type=BlockType.PARAGRAPH,
        text=text,
        order=order,
        source_reference=SourceReference(f"Text/{section_id}.xhtml", f"p[{order}]"),
        support_status=SupportStatus.SUPPORTED,
    )


def test_caption_name_for_moment_chapter_local_antisp_and_transitions() -> None:
    """Chapter-local anti-spoiler hides globally revealed names until named in the current chapter."""
    hagrid_entity = {
        "entity_id": "ent-hagrid",
        "entity_kind": "person",
        "canonical_name": "Rubeus Hagrid",
        "aliases": ["Hagrid", "giant of a man", "the giant"],
        "alias_first_positions": {
            "Hagrid": format_position_key(0, 50, 10),
            "Rubeus Hagrid": format_position_key(0, 55, 0),
            "giant of a man": format_position_key(3, 1, 2),
            "the giant": format_position_key(3, 2, 0),
        },
    }
    ch4_blocks = [
        _block("b-0", "Rain lashed the small wooden hut on the rock.", 0),
        _block("b-1", "A giant of a man was standing in the doorway. Later he said 'Call me Hagrid.'", 1),
        _block("b-2", "The giant sat down on the sofa and pulled out a teapot.", 2),
        _block("b-3", "Hagrid laughed softly beside the roaring fire.", 3),
        _block("b-4", "The giant handed the boy a crushed box.", 4),
    ]
    order_by_id = {b.id: idx for idx, b in enumerate(ch4_blocks)}

    # Global _display_name_at_position remains untouched and still sees Ch 1 reveal.
    pos_b1_early = format_position_key(3, 1, len("A giant of a man was standing in the doorway."))
    assert _display_name_at_position(hagrid_entity, pos_b1_early) == "Rubeus Hagrid"

    # Before Hagrid is named in Ch 4 (even though "Hagrid" appears later in the SAME block b-1!):
    cap1, forb1 = _caption_name_for_moment(
        hagrid_entity,
        participant_name="giant of a man",
        event_position_key=pos_b1_early,
        section_blocks=ch4_blocks,
        block_order_by_id=order_by_id,
    )
    assert cap1 == "giant of a man"
    assert forb1 == ("Rubeus Hagrid", "Rubeus", "Hagrid")

    # Once "Hagrid" appeared in b-1 (earlier in chapter before b-2): reveals canonical name!
    pos_b2 = format_position_key(3, 2, len("The giant sat down on the sofa"))
    cap2, forb2 = _caption_name_for_moment(
        hagrid_entity,
        participant_name="the giant",
        event_position_key=pos_b2,
        section_blocks=ch4_blocks,
        block_order_by_id=order_by_id,
    )
    assert cap2 == "Rubeus Hagrid"
    assert forb2 == ()

    # Same chapter without prior mention in b-1: b-2 with descriptive "the giant" stays anti-spoiler,
    # while b-4 (after b-3 mentions "Hagrid") switches to canonical name.
    ch4_clean = [
        ch4_blocks[0],
        _block("b-1", "A giant of a man was standing in the doorway.", 1),
        ch4_blocks[2],
        ch4_blocks[3],
        ch4_blocks[4],
    ]
    cap_before, forb_before = _caption_name_for_moment(
        hagrid_entity,
        participant_name="the giant",
        event_position_key=pos_b2,
        section_blocks=ch4_clean,
        block_order_by_id=order_by_id,
    )
    assert cap_before == "the giant"
    assert forb_before == ("Rubeus Hagrid", "Rubeus", "Hagrid")

    pos_b4 = format_position_key(3, 4, len("The giant handed the boy a crushed box."))
    cap_after, forb_after = _caption_name_for_moment(
        hagrid_entity,
        participant_name="the giant",
        event_position_key=pos_b4,
        section_blocks=ch4_clean,
        block_order_by_id=order_by_id,
    )
    assert cap_after == "Rubeus Hagrid"
    assert forb_after == ()

    # When CANDIDATES participant_name already has a proper name, use canonical_name with no forbidden list.
    cap_proper, forb_proper = _caption_name_for_moment(
        hagrid_entity,
        participant_name="Hagrid",
        event_position_key=pos_b1_early,
        section_blocks=ch4_clean,
        block_order_by_id=order_by_id,
    )
    assert cap_proper == "Rubeus Hagrid"
    assert forb_proper == ()

    # Anonymous-only entity produces no forbidden names.
    stranger_entity = {
        "entity_id": "ent-old",
        "entity_kind": "person",
        "canonical_name": "old man",
        "aliases": ["tiny old man"],
    }
    cap_anon, forb_anon = _caption_name_for_moment(
        stranger_entity,
        participant_name="old man",
        event_position_key=pos_b1_early,
        section_blocks=ch4_clean,
        block_order_by_id=order_by_id,
    )
    assert cap_anon == "old man"
    assert forb_anon == ()

    # Honorific title ("Professor") is never added standalone; shared surname overlapping an allowed
    # caption_name ("Mrs Dursley") is omitted while distinct parts ("Vernon Dursley", "Vernon") stay forbidden.
    mc_entity = {
        "entity_id": "ent-mc",
        "entity_kind": "person",
        "canonical_name": "Professor McGonagall",
        "aliases": ["tabby cat"],
    }
    cap_mc, forb_mc = _caption_name_for_moment(
        mc_entity,
        participant_name="tabby cat",
        event_position_key=pos_b1_early,
        section_blocks=ch4_clean,
        block_order_by_id=order_by_id,
    )
    assert cap_mc == "tabby cat"
    assert forb_mc == ("Professor McGonagall", "McGonagall")
    assert "Professor" not in forb_mc

    assert _dedupe_forbidden_caption_names(
        ("Vernon Dursley", "Vernon", "Dursley"),
        allowed_caption_names=("Mrs Dursley", "the big man"),
    ) == ("Vernon Dursley", "Vernon")


def test_caption_name_for_moment_global_antisp_capitalized_descriptors_and_homonyms() -> None:
    """Never bypass global _display_name_at_position, reject capitalized descriptors as proper names,
    and match prior chapter mentions case-sensitively so homonyms & descriptive aliases do not spoil."""
    blocks = [
        _block("b-0", "He stacked dry wood in the dark hearth while the night was black.", 0, section_id="sec-4"),
        _block("b-1", "A goblin, a nervous young man, a snowy owl, and a centaur waited near the door.", 1, section_id="sec-4"),
        _block("b-2", "Hooded stranger stepped forward beside the tall boy and the pale young man.", 2, section_id="sec-4"),
        _block("b-3", "Wood called out loudly as Black stepped into the light and Mr. Dursley frowned.", 3, section_id="sec-4"),
        _block("b-4", "The tall boy and the dark stranger watched quietly beside the gate.", 4, section_id="sec-4"),
    ]
    order_by_id = {b.id: idx for idx, b in enumerate(blocks)}
    pos_b2 = format_position_key(4, 2, len(blocks[2].text))
    pos_b4 = format_position_key(4, 4, len(blocks[4].text))

    # 1. Global anti-spoiler from alias_first_positions MUST NOT be bypassed by capitalized descriptors.
    dumbledore_pre = {
        "entity_id": "ent-albus",
        "entity_kind": "person",
        "canonical_name": "Albus Dumbledore",
        "aliases": ["hooded stranger", "Hooded stranger"],
        "alias_first_positions": {
            "hooded stranger": format_position_key(4, 0, 0),
            "Albus Dumbledore": format_position_key(4, 10, 0),
        },
    }
    cap_albus, forb_albus = _caption_name_for_moment(
        dumbledore_pre,
        participant_name="Hooded stranger",
        event_position_key=pos_b2,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    )
    assert cap_albus == "hooded stranger"
    assert forb_albus == ("Albus Dumbledore", "Albus", "Dumbledore")

    griphook_pre = {
        "entity_id": "ent-grip",
        "entity_kind": "person",
        "canonical_name": "Griphook",
        "aliases": ["the goblin", "Goblin"],
        "alias_first_positions": {
            "the goblin": format_position_key(4, 1, 0),
            "Griphook": format_position_key(4, 10, 0),
        },
    }
    cap_grip, forb_grip = _caption_name_for_moment(
        griphook_pre,
        participant_name="Goblin",
        event_position_key=pos_b2,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    )
    assert cap_grip == "the goblin"
    assert forb_grip == ("Griphook",)

    # Even when alias_first_positions only recorded capitalized "Goblin" before "Griphook":
    griphook_cap_only = {
        **griphook_pre,
        "aliases": ["Goblin"],
        "alias_first_positions": {
            "Goblin": format_position_key(4, 1, 0),
            "Griphook": format_position_key(4, 10, 0),
        },
    }
    cap_grip2, forb_grip2 = _caption_name_for_moment(
        griphook_cap_only,
        participant_name="Goblin",
        event_position_key=pos_b2,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    )
    assert cap_grip2 == "Goblin"
    assert forb_grip2 == ("Griphook",)

    # Global anti-spoiler also holds for single-word capitalized descriptor duplicating a lowercase alias
    # even when the word is not in the role table (e.g. "Centaur" + "the centaur" before "Firenze"):
    firenze_pre = {
        "entity_id": "ent-firenze-pre",
        "entity_kind": "person",
        "canonical_name": "Firenze",
        "aliases": ["the centaur", "Centaur"],
        "alias_first_positions": {
            "the centaur": format_position_key(4, 1, 0),
            "Centaur": format_position_key(4, 1, 5),
            "Firenze": format_position_key(4, 10, 0),
        },
    }
    cap_fir, forb_fir = _caption_name_for_moment(
        firenze_pre,
        participant_name="Centaur",
        event_position_key=pos_b2,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    )
    assert cap_fir == "Centaur"
    assert forb_fir == ("Firenze",)

    # 2. In a later chapter (globally revealed in Ch 1, not yet named in Ch 5), capitalized descriptors
    #    and arbitrary unknown descriptors MUST NOT trigger participant_has_proper.
    later_albus = {
        **dumbledore_pre,
        "alias_first_positions": {
            "Albus Dumbledore": format_position_key(0, 5, 0),
            "Hooded stranger": format_position_key(4, 2, 0),
        },
    }
    for desc in (
        "Hooded stranger",
        "Goblin",
        "The Goblin",
        "Barman",
        "Shopkeeper",
        "Old Shopkeeper",
        "Snowy owl",
        "Boy with a scar",
        "Red-haired boy",
        "Mysterious wanderer",
    ):
        cap_d, forb_d = _caption_name_for_moment(
            later_albus,
            participant_name=desc,
            event_position_key=pos_b2,
            section_blocks=blocks,
            block_order_by_id=order_by_id,
        )
        assert cap_d == desc, desc
        assert forb_d == ("Albus Dumbledore", "Albus", "Dumbledore"), desc

    # Reverse: actual proper-name part of the entity (including ALL CAPS) reveals canonical_name.
    for proper_part in ("Albus", "Dumbledore", "ALBUS"):
        cap_p, forb_p = _caption_name_for_moment(
            later_albus,
            participant_name=proper_part,
            event_position_key=pos_b2,
            section_blocks=blocks,
            block_order_by_id=order_by_id,
        )
        assert cap_p == "Albus Dumbledore" and forb_p == ()

    # 3. Homonyms ("dry wood" vs Oliver Wood / Wood, "night was black" vs Sirius Black / Black):
    #    lowercase common words in prior_text MUST NOT falsely reveal; capitalized / ALL CAPS MUST reveal.
    oliver_ent = {
        "entity_id": "ent-wood",
        "entity_kind": "person",
        "canonical_name": "Oliver Wood",
        "aliases": ["Wood", "tall boy"],
        "alias_first_positions": {
            "Oliver Wood": format_position_key(0, 10, 0),
            "tall boy": format_position_key(4, 2, 0),
        },
    }
    cap_wood_pre, forb_wood_pre = _caption_name_for_moment(
        oliver_ent,
        participant_name="tall boy",
        event_position_key=pos_b2,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    )
    assert cap_wood_pre == "tall boy"
    assert forb_wood_pre == ("Oliver Wood", "Oliver", "Wood")

    # After b-3 ("Wood called out loudly ..."): capitalized "Wood" reveals Oliver Wood!
    cap_wood_post, forb_wood_post = _caption_name_for_moment(
        oliver_ent,
        participant_name="tall boy",
        event_position_key=pos_b4,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    )
    assert cap_wood_post == "Oliver Wood"
    assert forb_wood_post == ()

    # Also verify ALL CAPS ("WOOD") reveals Oliver Wood, while cross-block "Oliver\nWood" does NOT.
    caps_blocks = [
        _block("c-0", "WOOD shouted across the pitch.", 0, section_id="sec-5"),
        _block("c-1", "The tall boy caught the ball.", 1, section_id="sec-5"),
    ]
    cap_allcaps, forb_allcaps = _caption_name_for_moment(
        oliver_ent,
        participant_name="tall boy",
        event_position_key=format_position_key(5, 1, len(caps_blocks[1].text)),
        section_blocks=caps_blocks,
        block_order_by_id={"c-0": 0, "c-1": 1},
    )
    assert cap_allcaps == "Oliver Wood" and forb_allcaps == ()

    split_blocks = [
        _block("s-0", "Someone spoke of Oliver", 0, section_id="sec-5"),
        _block("s-1", "Wood crackled in the stove. The tall boy waited.", 1, section_id="sec-5"),
    ]
    oliver_full_only = {**oliver_ent, "aliases": ["tall boy"]}
    cap_split, forb_split = _caption_name_for_moment(
        oliver_full_only,
        participant_name="tall boy",
        event_position_key=format_position_key(5, 1, len(split_blocks[1].text)),
        section_blocks=split_blocks,
        block_order_by_id={"s-0": 0, "s-1": 1},
    )
    assert cap_split == "tall boy"
    assert forb_split == ("Oliver Wood", "Oliver", "Wood")

    # Sirius Black with lowercase "black" + "black dog" alias: "night was black" stays hidden; "Black" in b-3 reveals!
    sirius_ent = {
        "entity_id": "ent-sirius",
        "entity_kind": "person",
        "canonical_name": "Sirius Black",
        "aliases": ["Black", "black dog", "dark stranger"],
        "alias_first_positions": {
            "Sirius Black": format_position_key(0, 1, 0),
            "dark stranger": format_position_key(4, 2, 0),
        },
    }
    assert _caption_name_for_moment(
        sirius_ent,
        participant_name="dark stranger",
        event_position_key=pos_b2,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    ) == ("dark stranger", ("Sirius Black", "Sirius", "Black"))
    assert _caption_name_for_moment(
        sirius_ent,
        participant_name="dark stranger",
        event_position_key=pos_b4,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    ) == ("Sirius Black", ())

    # Punctuated title ("Mr. Dursley" in b-3) matches canonical "Mr Dursley".
    dursley_ent = {
        "entity_id": "ent-vernon",
        "entity_kind": "person",
        "canonical_name": "Mr Dursley",
        "aliases": ["the big man"],
        "alias_first_positions": {"Mr Dursley": format_position_key(0, 0, 0)},
    }
    assert _caption_name_for_moment(
        dursley_ent,
        participant_name="the big man",
        event_position_key=pos_b4,
        section_blocks=blocks,
        block_order_by_id=order_by_id,
    ) == ("Mr Dursley", ())

    # 4. Capitalized descriptive aliases in entity["aliases"] ("Goblin", "Nervous young man", "Snowy owl",
    #    and lowercase-duplicated "Centaur" alongside "the centaur") MUST NOT trigger reveal on lowercase text in b-1!
    for entity_spec, part_name, expected_forb in (
        (
            {
                "entity_id": "ent-grip-later",
                "entity_kind": "person",
                "canonical_name": "Griphook",
                "aliases": ["Goblin", "the goblin"],
                "alias_first_positions": {"Griphook": format_position_key(0, 1, 0)},
            },
            "the goblin",
            ("Griphook",),
        ),
        (
            {
                "entity_id": "ent-quirrell",
                "entity_kind": "person",
                "canonical_name": "Professor Quirrell",
                "aliases": ["Nervous young man", "pale young man"],
                "alias_first_positions": {"Professor Quirrell": format_position_key(0, 1, 0)},
            },
            "pale young man",
            ("Professor Quirrell", "Quirrell"),
        ),
        (
            {
                "entity_id": "ent-hedwig",
                "entity_kind": "person",
                "canonical_name": "Hedwig",
                "aliases": ["Snowy owl", "white owl"],
                "alias_first_positions": {"Hedwig": format_position_key(0, 1, 0)},
            },
            "white owl",
            ("Hedwig",),
        ),
        (
            {
                "entity_id": "ent-firenze",
                "entity_kind": "person",
                "canonical_name": "Firenze",
                "aliases": ["Centaur", "the centaur"],
                "alias_first_positions": {"Firenze": format_position_key(0, 1, 0)},
            },
            "the centaur",
            ("Firenze",),
        ),
    ):
        cap_r, forb_r = _caption_name_for_moment(
            entity_spec,
            participant_name=part_name,
            event_position_key=pos_b2,
            section_blocks=blocks,
            block_order_by_id=order_by_id,
        )
        assert cap_r == part_name, entity_spec["canonical_name"]
        assert forb_r == expected_forb, entity_spec["canonical_name"]


def test_validate_caption_en_rules_ordering_and_boundaries() -> None:
    """Validate len>90 ordering, anti-spoiler boundaries, narrow Adj+ProperName calque, and 4..12 words."""
    # Order: len > 90 runs BEFORE word count (1 word of 91 chars must report "90").
    err_90 = _validate_caption_en("a" * 91)
    assert err_90 is not None and "90" in err_90

    # Word count boundaries: 3 fails, 4 passes, 12 passes, 13 fails.
    assert _validate_caption_en("A cat waits") is not None
    assert _validate_caption_en("Alice stands beside Bram") is None
    twelve_words = "One two three four five six seven eight nine ten eleven twelve"
    thirteen_words = f"{twelve_words} next"
    assert len(twelve_words) <= 90 and _validate_caption_en(twelve_words) is None
    assert len(thirteen_words) <= 90 and _validate_caption_en(thirteen_words) is not None

    # Anti-spoiler: case-insensitive word-boundary match (including possessive), no substring false positive.
    assert _validate_caption_en(
        "Hagrid knocks on the wooden hut door",
        forbidden_caption_names=("Rubeus Hagrid", "Rubeus", "Hagrid"),
    ) is not None
    assert _validate_caption_en(
        "A giant opens hagrid's heavy wool coat",
        forbidden_caption_names=("Hagrid",),
    ) is not None
    assert _validate_caption_en(
        "A spotted leopard waits near the gate",
        forbidden_caption_names=("Leo",),
    ) is None

    # Narrow Russian calque check: closed emotional/state adjectives + proper name without determiner.
    for bad_calque in (
        "Surprised Harry watches the giant knock",
        "Harry climbs over sleeping Hagrid inside the hut",
        "Angry Vernon shouts at the quiet boy",
        "Harry watches smiling Hagrid beside the fire",
        "Shocked Harry's glasses slip down his nose",
    ):
        err = _validate_caption_en(
            bad_calque,
            participant_proper_names=("Harry", "Hagrid", "Vernon"),
        )
        assert err is not None and "caption_en" in err, bad_calque

    # Allowed natural English forms & non-calque adjectives (tiny/giant/young, determiners, titles, canonical pairs).
    for allowed in (
        "A surprised Harry watches the giant knock",
        "The sleeping Hagrid lies on the sofa",
        "Surprised, Harry watches the giant knock",
        "Two tiny Hogwarts owls carry a letter",
        "Young Harry looks through the dark window",
        "Giant Hagrid bends under the low roof",
        "Harry meets Sleeping Beauty in the tower",
        "Angry Professor McGonagall speaks sharply outside",
        "Harry looks at his angry uncle quietly",
    ):
        err = _validate_caption_en(
            allowed,
            participant_proper_names=(
                "Harry",
                "Hagrid",
                "Hogwarts",
                "Sleeping Beauty",
                "Professor McGonagall",
                "Uncle Vernon",
            ),
        )
        assert err is None, f"unexpected error for {allowed!r}: {err}"


def test_prompt_context_whitelist_spec_omission_and_prompt_instructions() -> None:
    """forbidden_caption_names passes through IllustrationContext whitelist and omits scene_summary/prior_env."""
    policy = IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY)
    now = datetime(2026, 12, 30, tzinfo=UTC)
    rev = IllustrationSettingsRevision(
        id="rev-1",
        book_id="book-1",
        revision=1,
        settings_sha256="a" * 64,
        settings=IllustrationSettings(
            enabled=True, model_reference="m", model_prompts="m", policy=policy
        ),
        created_at=now,
    )
    card = SelectedMomentCard(
        "cand-1", "sec-1", "sec-1:scene:0", "T", "Великан стучит в дверь.", "S", "R", "action",
        format_position_key(1, 0, 30), (), "b-0", ("giant of a man",), (), "b-0", "b-0",
    )
    char = IllustrationAppearance(
        "ent-hagrid", "великан", "великан", "Huge tall frame.", name_en="giant of a man",
    )

    spec_forb = _build_prompt_scope_spec(
        section_id="sec-1", section_order=1, section_title="Ch 2", scope_key="prompt:sec-1:cand-1",
        moment_card=card, characters=[char], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        scene_location_ru="Хижина на скале",
        scene_summary="Хагрид ломает дверь хижины.",
        prior_environment_context="Ночью бушует шторм, а Хагрид приближается.",
        anchor_quotes=["A giant of a man knocked on the door"],
        local_context_blocks=["A giant of a man knocked on the door"],
        caption_names={"ent-hagrid": "giant of a man"},
        forbidden_caption_names=("Hagrid", "Rubeus Hagrid", "Hagrid"),
        revision=rev, route_id="r1",
    )
    req_forb = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_PROMPT,
        stage=IllustrationScopeStage.PROMPT,
        input_payload=spec_forb.summary["request_input"],
        book_id="book-1",
        conditions_id=None,
        policy=policy,
    )
    wire_forb = json.loads(req_forb.input_text)
    assert wire_forb["forbidden_caption_names"] == ["Hagrid", "Rubeus Hagrid"]
    assert "scene_summary" not in spec_forb.summary["request_input"]
    assert "prior_environment_context" not in spec_forb.summary["request_input"]
    assert "scene_summary" not in wire_forb
    assert "prior_environment_context" not in wire_forb
    assert wire_forb["local_context_blocks"] == ["A giant of a man knocked on the door"]
    assert wire_forb["event_ru"] == "Великан стучит в дверь."

    # Without forbidden_caption_names: scene_summary & prior_environment_context stay included, input_sha256 differs.
    spec_open = _build_prompt_scope_spec(
        section_id="sec-1", section_order=1, section_title="Ch 2", scope_key="prompt:sec-1:cand-1",
        moment_card=card, characters=[char], locations=(), allowed_fact_ids=(), allowed_design_keys=(),
        scene_location_ru="Хижина на скале",
        scene_summary="Великан входит в хижину.",
        prior_environment_context="Ночью бушует морской шторм.",
        anchor_quotes=["A giant of a man knocked on the door"],
        local_context_blocks=["A giant of a man knocked on the door"],
        caption_names={"ent-hagrid": "giant of a man"},
        forbidden_caption_names=(),
        revision=rev, route_id="r1",
    )
    wire_open = json.loads(
        IllustrationContext.build_for_kind(
            kind=LLMResponseKind.ILLUSTRATION_PROMPT,
            stage=IllustrationScopeStage.PROMPT,
            input_payload=spec_open.summary["request_input"],
            book_id="book-1",
            conditions_id=None,
            policy=policy,
        ).input_text
    )
    assert "forbidden_caption_names" not in wire_open
    assert wire_open["scene_summary"] == "Великан входит в хижину."
    assert wire_open["prior_environment_context"] == "Ночью бушует морской шторм."
    assert spec_forb.input_sha256 != spec_open.input_sha256

    # PROMPT v2 instructions keep A2/caption_name anchors, add forbidden_caption_names/calque guidance, stay book-neutral.
    prompt_instr = _V2_STAGE_INSTRUCTIONS[IllustrationScopeStage.PROMPT]
    assert "A2" in prompt_instr and "caption_name" in prompt_instr
    assert "forbidden_caption_names" in prompt_instr and "Adj/Participle + Name" in prompt_instr
    for forbidden_tok in (
        "Harry", "Hagrid", "Dursley", "Petunia", "Potter", "Privet Drive", "McGonagall",
        "Dumbledore", "Hogwarts", "Гарри", "Хагрид", "Хогвартс", "Дурсль",
    ):
        assert forbidden_tok not in prompt_instr


def test_can_reuse_render_scope_payload_uses_target_summary_and_keeps_legacy_compat() -> None:
    """_can_reuse_render_scope_payload checks caption_en against target_summary even when reusable.summary is compacted."""
    now = datetime(2026, 12, 30, tzinfo=UTC)
    policy = IllustrationPolicy(policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY)
    base_scope = IllustrationScope(
        id="sc-p-1", generation_id="g1", parent_scope_id=None,
        stage=IllustrationScopeStage.PROMPT, scope_key="prompt:sec-1:c1",
        section_id="sec-1", section_order=1, section_title="Ch 2",
        input_sha256="a" * 64, state=IllustrationScopeState.ACCEPTED,
        task_id=None, reason_code=None, attempt_id=None, output_sha256="b" * 64,
        payload={
            "schema_version": 2,
            "scene_composition_en": "Subject 1 stands beside the wooden door.",
        },
        summary={}, created_at=now, updated_at=now,
    )
    # Legacy compat (test_illustration_chapter.py:4895): missing caption_en without target_summary stays True.
    assert _can_reuse_render_scope_payload(IllustrationScopeStage.PROMPT, policy, base_scope)
    # Missing caption_en WITH target_summary is rejected so real runs do not reuse pre-caption caches.
    assert not _can_reuse_render_scope_payload(
        IllustrationScopeStage.PROMPT, policy, base_scope, target_summary={"characters": []},
    )

    # Compacted reusable.summary={} with spoiler caption_en -> rejected via target_summary!
    spoiler_scope = replace(
        base_scope,
        payload={**dict(base_scope.payload or {}), "caption_en": "Hagrid knocks on the hut door"},
    )
    assert not _can_reuse_render_scope_payload(
        IllustrationScopeStage.PROMPT,
        policy,
        spoiler_scope,
        target_summary={"request_input": {"forbidden_caption_names": ["Hagrid"]}},
    )

    # Compacted reusable.summary={} with calque caption_en -> rejected via target_summary!
    calque_scope = replace(
        base_scope,
        payload={**dict(base_scope.payload or {}), "caption_en": "Surprised Harry watches the giant knock"},
    )
    assert not _can_reuse_render_scope_payload(
        IllustrationScopeStage.PROMPT,
        policy,
        calque_scope,
        target_summary={"request_input": {"characters": [{"name_en": "the boy", "caption_name": "Harry"}]}},
    )

    # Clean caption_en passes against target_summary!
    clean_scope = replace(
        base_scope,
        payload={**dict(base_scope.payload or {}), "caption_en": "A giant of a man knocks on the door"},
    )
    assert _can_reuse_render_scope_payload(
        IllustrationScopeStage.PROMPT,
        policy,
        clean_scope,
        target_summary={
            "request_input": {
                "forbidden_caption_names": ["Hagrid"],
                "characters": [{"name_en": "giant of a man", "caption_name": "giant of a man"}],
            }
        },
    )

    # Direct _chapter_payload_has_anchored_parts rejects missing/short/calque caption_en and accepts clean ones.
    base_moment = {
        "id": "m1",
        "anchors": [{"block_id": "b-0", "start": 0, "end": 10, "quote": "Harry saw"}],
        "character_descriptions": [{
            "entity_id": "ent-harry",
            "name_en": "Harry",
            "name_ru": "Гарри",
            "parts": [{"slots": ["silhouette"], "description_en": "Slender boy", "origin": "design_assumption"}],
        }],
    }
    assert not _chapter_payload_has_anchored_parts({"moments": [base_moment]})
    assert not _chapter_payload_has_anchored_parts({"moments": [{**base_moment, "caption_en": "Too short"}]})
    assert not _chapter_payload_has_anchored_parts(
        {"moments": [{**base_moment, "caption_en": "Surprised Harry watches the door open"}]}
    )
    assert _chapter_payload_has_anchored_parts(
        {"moments": [{**base_moment, "caption_en": "A surprised Harry watches the door open"}]}
    )


class _StubClient(LLMClient):
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.requests: list[LLMRequest[Any]] = []

    async def generate(self, request: LLMRequest[Any]) -> LLMResponse[Any]:
        self.requests.append(request)
        return LLMResponse(
            payload=self._handler(request, len(self.requests)),
            raw_content="",
            model="gpt-5-mini",
            provider="fake",
        )


async def _drain_tasks(
    uow: SqlAlchemyUnitOfWork, book_id: str, chapter: IllustrationChapter, *, generation_id: str
) -> None:
    for _ in range(30):
        with uow.read_transaction() as tx:
            pending = [
                t
                for t in tx.tasks.list_for_book(book_id)
                if t.status is TaskStatus.PENDING
                and t.task_type is TaskType.PREPARE_CHAPTER_ILLUSTRATIONS
                and t.operation_id.startswith(f"{generation_id}:")
            ]
        if not pending:
            return
        for task in pending:
            await chapter.run_task(task)
    raise AssertionError("chapter tasks did not drain")


async def test_e2e_cross_chapter_antisp_retry_and_prompt_chapter_cache_invalidation(
    tmp_path: Path,
) -> None:
    """End-to-end: Ch1->Ch2 anti-spoiler, omission of scene_summary/prior_env, local PROMPT retry on spoiler/calque,
    and rejection of poisoned compacted PROMPT (both call sites) and CHAPTER caches."""
    db_path = tmp_path / "mrq1.db"
    apply_migrations(db_path)
    engine = create_database_engine(db_path)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)

    book_id = "book-mrq1-e2e"
    source_sha = "d" * 64
    sec0_b0 = "Hagrid carried the bundle across the silent lane in the midnight storm."
    sec1_b0 = "Harry stared as a giant of a man knocked down the wooden door."
    sections = (
        DocumentSection(
            id="sec-0",
            document_id=book_id,
            title="Chapter 1",
            order=0,
            source_resource_path="Text/sec-0.xhtml",
            blocks=(_block("b0-0", sec0_b0, 0, section_id="sec-0"),),
        ),
        DocumentSection(
            id="sec-1",
            document_id=book_id,
            title="Chapter 2",
            order=1,
            source_resource_path="Text/sec-1.xhtml",
            blocks=(_block("b1-0", sec1_b0, 0, section_id="sec-1"),),
        ),
    )
    document = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Test Book"),
        source_language="en",
        target_language="ru",
        sections=sections,
    )

    hagrid_start = sec1_b0.index("giant of a man")
    hagrid_end = hagrid_start + len("giant of a man")
    harry_end = len("Harry")
    hagrid_pos_ch1 = format_position_key(0, 0, len("Hagrid"))
    harry_pos_ch2 = format_position_key(1, 0, harry_end)

    hagrid_pay = {
        "schema_version": 2,
        "entity_id": "ent-hagrid",
        "entity_kind": "person",
        "canonical_name": "Rubeus Hagrid",
        "aliases": ["Hagrid", "giant of a man"],
        "alias_first_positions": {
            "Hagrid": format_position_key(0, 0, 0),
            "giant of a man": format_position_key(1, 0, hagrid_start),
        },
        "occurrences": [
            {"occurrence_key": canonical_sha(("b0-0", 0, len("Hagrid"), "person")), "block_id": "b0-0", "char_start": 0, "char_end": len("Hagrid")},
            {"occurrence_key": canonical_sha(("b1-0", hagrid_start, hagrid_end, "person")), "block_id": "b1-0", "char_start": hagrid_start, "char_end": hagrid_end},
        ],
        "forms": [{"form_key": "human:adult", "family": "human", "age_band": "adult", "form_class_en": "giant man", "known_at_position_key": hagrid_pos_ch1}],
        "section_orders": [0, 1],
        "mention_count": 2,
        "first_position_key": format_position_key(0, 0, 0),
    }
    harry_pay = {
        "schema_version": 2,
        "entity_id": "ent-harry",
        "entity_kind": "person",
        "canonical_name": "Harry",
        "aliases": [],
        "alias_first_positions": {"Harry": format_position_key(1, 0, 0)},
        "occurrences": [
            {"occurrence_key": canonical_sha(("b1-0", 0, harry_end, "person")), "block_id": "b1-0", "char_start": 0, "char_end": harry_end},
        ],
        "forms": [{"form_key": "human:child", "family": "human", "age_band": "child", "form_class_en": "boy", "known_at_position_key": harry_pos_ch2}],
        "section_orders": [1],
        "mention_count": 1,
        "first_position_key": format_position_key(1, 0, 0),
    }
    hagrid_card_pay = {
        "schema_version": 2, "entity_id": "ent-hagrid", "form_key": "human:adult",
        "family": "human", "age_band": "adult", "form_class_en": "giant man",
        "design_cutoff_position_key": hagrid_pos_ch1, "visual_anchor_en": "Massive broad frame.",
        "parts": [{"slots": ["silhouette"], "description_en": "Massive broad frame", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Силуэт"}],
    }
    harry_card_pay = {
        "schema_version": 2, "entity_id": "ent-harry", "form_key": "human:child",
        "family": "human", "age_band": "child", "form_class_en": "boy",
        "design_cutoff_position_key": harry_pos_ch2, "visual_anchor_en": "Small slender boy.",
        "parts": [{"slots": ["silhouette"], "description_en": "Small slender boy", "origin": "design_assumption", "fact_ids": [], "assumption_ru": "Силуэт"}],
    }
    base_registry_items = [
        RegistryItem("ph", IllustrationRegistryKind.ENTITY, "ent-hagrid", "ent-hagrid", TIMELESS_POSITION_KEY, False, canonical_sha(hagrid_pay), hagrid_pay),
        RegistryItem("ph", IllustrationRegistryKind.ENTITY, "ent-harry", "ent-harry", TIMELESS_POSITION_KEY, False, canonical_sha(harry_pay), harry_pay),
        RegistryItem("ph", IllustrationRegistryKind.DESIGN, "card:ent-hagrid:human:adult", "ent-hagrid", hagrid_pos_ch1, False, canonical_sha(hagrid_card_pay), hagrid_card_pay),
        RegistryItem("ph", IllustrationRegistryKind.DESIGN, "card:ent-harry:human:child", "ent-harry", harry_pos_ch2, False, canonical_sha(harry_card_pay), harry_card_pay),
    ]

    prompt_wires: list[dict[str, Any]] = []
    prompt_captions_queue: list[str] = [
        "Hagrid knocks down the wooden hut door",        # attempt 1 -> rejected (anti-spoiler)
        "Surprised Harry watches the giant knock",       # attempt 2 -> rejected (calque)
        "Harry watches a giant of a man knock",          # attempt 3 -> accepted!
    ]

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(
                    IllustrationCandidateEventV2DTO(
                        event_id="ev-door",
                        title_ru="Великан в дверях",
                        event_ru="Гарри смотрит на великана, выбившего дверь.",
                        significance_ru="Внезапное появление",
                        event_kind="entry",
                        action=TextEvidenceDTO(blk["block_id"], blk["text"], sec1_b0, 1),
                        participants=(
                            TextEvidenceDTO(blk["block_id"], blk["text"], "Harry", 1),
                            TextEvidenceDTO(blk["block_id"], blk["text"], "giant of a man", 1),
                        ),
                        location_names=(),
                        insert_after_block_id=blk["block_id"],
                    ),
                ),
                zero_reason_ru=None,
                covered_source_unit_ids=(blk["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        prompt_wires.append(data)
        caption = prompt_captions_queue.pop(0) if prompt_captions_queue else "Harry watches a giant of a man knock"
        return IllustrationPromptV2Response(
            "Subject 2 knocks down the wooden door as Subject 1 steps back",
            "Subject 1 in foreground, Subject 2 filling the doorway behind",
            "Small wooden hut interior with splintered door",
            "Horizontal 4:3 medium shot without border",
            "Dim stormlight through the open doorway",
            caption_en=caption,
        )

    epub_file = tmp_path / f"{book_id}.epub"
    epub_file.write_bytes(b"fake-epub-mrq1")
    now = datetime(2026, 12, 30, tzinfo=UTC)
    book = BookRecord(
        id=book_id,
        metadata=BookMetadata(title="Test Book"),
        source_language="en",
        target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW,
        source_epub_path=str(epub_file),
        created_at=now,
    )
    app_settings = AppSettings(
        storage=StorageSettings(data_root=str(tmp_path / "data")),
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.example.invalid/v1",
            api_key="test-key",
            model="gpt-5-mini",
            temperature=0.2,
            max_output_tokens=4096,
            staged_analysis=True,
        ),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        checks=CheckSettings(sequential_analysis=False),
    )

    def _gen_factory(candidate: AppSettings, *, conditions: Any = None) -> RuntimeGeneration:
        del conditions
        return RuntimeGeneration(
            settings=candidate,
            configured_client=None,  # type: ignore[arg-type]
            analysis=None,  # type: ignore[arg-type]
            processing=None,  # type: ignore[arg-type]
            regeneration=None,  # type: ignore[arg-type]
        )

    rt_settings = RuntimeSettings(
        app_settings, _gen_factory(app_settings), revision=1, generation_factory=_gen_factory
    )
    source = IllustrationSource(
        language_detector=Py3LangidDetector(),
        source_digest_fn=lambda _: source_sha,
    )
    client = _StubClient(_handler)
    runtime = IllustrationRuntime(
        runtime_settings=rt_settings,
        rate_limiter=None,
        unit_of_work=uow,
        injected_client=client,
    )

    async def _noop_sleep(_: float) -> None:
        return None

    chapter = IllustrationChapter(
        uow, source=source, runtime=runtime, sleep_fn=_noop_sleep, retry_policy=RetryPolicy(max_attempts=1),
    )

    cond_id = "11111111-1111-4111-8111-111111111111"
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = source_sha
    prompts_version = int(cond_payload["versions"]["prompts"])
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND),
        reader_level="b1",
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])

    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(document)
        tx.work.add_conditions(
            BookConditions(
                id=cond_id,
                book_id=book_id,
                revision=1,
                payload=cond_payload,
                created_at=now,
            )
        )
        for sec, summary_ru, loc_ru, b_id in (
            (sections[0], "Ночью бушует шторм; Хагрид несёт свёрток к хижине.", "Хижина на скале", "b0-0"),
            (sections[1], "Хагрид выбивает дверь хижины перед Гарри.", "Хижина на скале", "b1-0"),
        ):
            nar = NarrativeAnalysisResponse(
                translation_instructions="Сохранять ритм.",
                chapter_summary=f"In {sec.title} the protagonists face a sudden arrival during the midnight storm.",
                glossary_candidates=(),
                context_facts=(),
                scenes=(QuotedSceneResponse(b_id, b_id, summary_ru, loc_ru, ("Harry",), (), (), False),),
            )
            enc = encode_pass(nar)
            enc["input_suggestions"] = []
            enc["input_context"] = {
                "schema_version": 1,
                "sequential_analysis": False,
                "parallel_batch": False,
                "seed_active": False,
                "user_decisions": [],
                "nonbinding_suggestions": [],
                "prompts_version": prompts_version,
            }
            input_sha = ctx_builder.narrative_input_sha256(
                document, sec, (), (), (), model_dependencies=model_deps, max_fragment_blocks=max_frag,
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec.id}",
                    book_id=book_id,
                    section_id=sec.id,
                    pass_kind=AnalysisPassKind.NARRATIVE,
                    scope_key="",
                    input_sha256=input_sha,
                    output_sha256=canonical_sha(enc),
                    conditions_id=cond_id,
                    attempt_id=None,
                    payload=enc,
                )
            )
        policy = IllustrationPolicy(max_repair_turns=2, max_calls_per_scope_activation=4)
        rev = tx.illustrations.save_settings(
            book_id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True, max_per_chapter=2, style="monochrome_ink",
                model_reference="gpt-5-mini", model_prompts="gpt-5-mini", policy=policy,
            ),
        )
        snap = source.snapshot(tx, book_id)
        assert snap.ready and snap.manifest is not None and snap.manifest_sha256 is not None

        def _create_gen(req_key: str) -> str:
            g, _ = tx.illustrations.create_or_get_generation(
                book_id,
                settings_id=rev.id,
                request_key=req_key,
                source_sha256=source_sha,
                source_authority=snap.source_authority or {},
                requested_sections=("sec-1",),
            )
            g = tx.illustrations.seal_manifest(book_id, g.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
            copied = [replace(i, generation_id=g.id) for i in base_registry_items]
            tx.illustrations.upsert_registry_items(g.id, copied)
            g = tx.illustrations.seal_registry(
                book_id, g.id,
                registry_sha256=canonical_sha([(i.kind.value, i.item_key, i.payload_sha256) for i in copied]),
            )
            g = tx.illustrations.update_generation_state(
                book_id, g.id, state=IllustrationGenerationState.QUEUED, reason_code=None
            )
            chapter.plan_chapter_scopes(tx, g, snap)
            return g.id

        gen1_id = _create_gen("req-gen1")

    await _drain_tasks(uow, book_id, chapter, generation_id=gen1_id)

    # 1. Verify wire payload omitted scene_summary + prior_environment_context, sent caption_name & forbidden_caption_names,
    #    and retried locally on spoiler (attempt 1) + calque (attempt 2) before accepting attempt 3!
    assert len(prompt_wires) == 3
    w0 = prompt_wires[0]
    assert w0["participants"]["Subject 1"]["caption_name"] == "Harry"
    assert w0["participants"]["Subject 2"]["caption_name"] == "giant of a man"
    assert w0["forbidden_caption_names"] == ["Rubeus Hagrid", "Rubeus", "Hagrid"]
    assert "scene_summary" not in w0
    assert "prior_environment_context" not in w0
    assert w0["local_context_blocks"] == [sec1_b0]
    assert w0["event_ru"] == "Гарри смотрит на великана, выбившего дверь."

    with uow.read_transaction() as tx:
        ch1 = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-1")[0]
        p1 = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-1")[0]
        assert ch1.state is IllustrationScopeState.ACCEPTED and ch1.payload is not None
        assert ch1.payload["moments"][0]["caption_en"] == "Harry watches a giant of a man knock"
        clean_ch_payload = thaw(ch1.payload)
        clean_p_payload = thaw(p1.payload)
        p1_id = p1.id
        ch1_id = ch1.id

    # 2. Poison p1 with compacted summary_json={} (and keep ch1 poisoned with spoiler, then calque)
    #    so BOTH CHAPTER cache (plan_chapter_scopes) AND PROMPT cache call site 1 (_advance_anchored_chapter_rendering)
    #    are verified to reject poisoned captions without reusing!
    poisoned_p_spoiler = {**clean_p_payload, "caption_en": "Hagrid knocks down the wooden hut door"}
    with uow._session_factory() as session:
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == p1_id)
            .values(payload_json=poisoned_p_spoiler, summary_json={})
        )
        session.commit()

    for bad_caption in (
        "Hagrid knocks down the wooden hut door",
        "Surprised Harry watches the giant knock",
    ):
        poisoned_ch = {
            **clean_ch_payload,
            "moments": [{**clean_ch_payload["moments"][0], "caption_en": bad_caption}],
        }
        with uow._session_factory() as session:
            session.execute(
                update(IllustrationScopeRow)
                .where(IllustrationScopeRow.id == ch1_id)
                .values(payload_json=poisoned_ch)
            )
            session.commit()
        with uow.transaction() as tx:
            tx.illustrations.revoke_generation(book_id, gen1_id, reason_code="replan")
            gen_chk, _ = tx.illustrations.create_or_get_generation(
                book_id,
                settings_id=rev.id,
                request_key=f"req-ch-chk-{bad_caption[:8]}",
                source_sha256=source_sha,
                source_authority=snap.source_authority or {},
                requested_sections=("sec-1",),
            )
            gen_chk = tx.illustrations.seal_manifest(book_id, gen_chk.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
            copied = [replace(i, generation_id=gen_chk.id) for i in base_registry_items]
            tx.illustrations.upsert_registry_items(gen_chk.id, copied)
            gen_chk = tx.illustrations.seal_registry(
                book_id, gen_chk.id,
                registry_sha256=canonical_sha([(i.kind.value, i.item_key, i.payload_sha256) for i in copied]),
            )
            gen_chk = tx.illustrations.update_generation_state(
                book_id, gen_chk.id, state=IllustrationGenerationState.QUEUED, reason_code=None
            )
            chapter.plan_chapter_scopes(tx, gen_chk, snap)
            ch_new = tx.illustrations.list_scopes(gen_chk.id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-1")[0]
            assert ch_new.state is IllustrationScopeState.PENDING
            assert not ch_new.summary.get("reused")
            # Cached CANDIDATES+SELECTION advanced synchronously into _advance_anchored_chapter_rendering (call site 1),
            # which MUST also reject compacted poisoned p1 and dispatch a fresh PENDING PROMPT scope!
            p_new = tx.illustrations.list_scopes(gen_chk.id, stage=IllustrationScopeStage.PROMPT, section_id="sec-1")[0]
            assert p_new.state is IllustrationScopeState.PENDING
            assert p_new.summary.get("reused_from_scope_id") is None
            gen1_id = gen_chk.id

    # 3. Call site 2 (_run_render_scope_task): switch compacted p1 to calque caption_en and execute p2's task ->
    #    MUST NOT reuse poisoned p1, MUST invoke LLM instead!
    poisoned_p_calque = {**clean_p_payload, "caption_en": "Surprised Harry watches the giant knock"}
    with uow._session_factory() as session:
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == p1_id)
            .values(payload_json=poisoned_p_calque, summary_json={})
        )
        session.commit()

    wires_before_p2 = len(prompt_wires)
    await _drain_tasks(uow, book_id, chapter, generation_id=gen1_id)
    assert len(prompt_wires) == wires_before_p2 + 1
    with uow.read_transaction() as tx:
        p2_done = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-1")[0]
        assert p2_done.state is IllustrationScopeState.ACCEPTED
        assert p2_done.summary.get("reused_from_scope_id") is None
        ch2_done = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-1")[0]
        assert ch2_done.state is IllustrationScopeState.ACCEPTED and ch2_done.payload is not None
        assert ch2_done.payload["moments"][0]["caption_en"] == "Harry watches a giant of a man knock"

    # 4. Reverse check: clean Gen 2 CHAPTER payload allows warm plan_chapter_scopes cache HIT!
    with uow.transaction() as tx:
        tx.illustrations.revoke_generation(book_id, gen1_id, reason_code="replan-clean")
        gen_warm, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=rev.id,
            request_key="req-ch-clean-hit",
            source_sha256=source_sha,
            source_authority=snap.source_authority or {},
            requested_sections=("sec-1",),
        )
        gen_warm = tx.illustrations.seal_manifest(book_id, gen_warm.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
        copied = [replace(i, generation_id=gen_warm.id) for i in base_registry_items]
        tx.illustrations.upsert_registry_items(gen_warm.id, copied)
        gen_warm = tx.illustrations.seal_registry(
            book_id, gen_warm.id,
            registry_sha256=canonical_sha([(i.kind.value, i.item_key, i.payload_sha256) for i in copied]),
        )
        gen_warm = tx.illustrations.update_generation_state(
            book_id, gen_warm.id, state=IllustrationGenerationState.QUEUED, reason_code=None
        )
        chapter.plan_chapter_scopes(tx, gen_warm, snap)
        ch_warm = tx.illustrations.list_scopes(gen_warm.id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-1")[0]
        assert ch_warm.state is IllustrationScopeState.ACCEPTED
        assert ch_warm.summary.get("reused") is True
