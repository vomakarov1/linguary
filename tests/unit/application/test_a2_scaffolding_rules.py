"""Unit tests for Stage 3 A2 deterministic stoplist expansions and book_progress scaffolding."""
from __future__ import annotations

import pytest

from linguary.application.analysis_merge import (
    _has_a2_nonlexical_stoplist,
    _has_a2_past_perfect,
    _has_a2_telegraphic_headline,
    _has_b1_phrasal_verb,
    normalize_a2_dialogue_response,
    normalize_pedagogical_response,
)
from linguary.application.llm_dto import (
    PedagogicalAnalysisResponse,
    QuotedDifficultyResponse,
    QuotedSourceAnchorResponse,
    TreatmentPlanItemResponse,
)
from linguary.domain import BlockTreatment, BlockType, DocumentBlock, SourceReference
from linguary.domain.content_plan import RequiredPoint


def _block(block_id: str, text: str, *, order: int = 0) -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        section_id="sec-1",
        order=order,
        type=BlockType.PARAGRAPH,
        text=text,
        source_reference=SourceReference("ch1.xhtml", f"p[{order + 1}]"),
    )


@pytest.mark.parametrize(
    "text",
    [
        "He was reminded of Dudley.",
        "The letter was stolen.",
        "She had already left the room.",
        "GRINGOTTS BREAK-IN LATEST",
        "There was nothing else for it.",
        "That was out of the question.",
        "He finished the work in no time.",
        "He'd already left.",
        "She'd gone home.",
        "He'd already come back.",
    ],
)
def test_a2_nonlexical_stoplist_promotes_bare_blocks_to_translate(text: str) -> None:
    assert _has_a2_nonlexical_stoplist(text) is True

    block = _block("b-1", text)
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(TreatmentPlanItemResponse("b1", BlockTreatment.READ_AS_IS),),
    )
    normalized = normalize_pedagogical_response(
        payload,
        (block,),
        {"b1": block.id},
        reader_level="a2",
        english_help=False,
    )
    assert normalized.treatment_plan[0].treatment is BlockTreatment.TRANSLATE


@pytest.mark.parametrize(
    "text",
    [
        "He rounded on Ron.",
        "They will not get away with this.",
        "Harry could barely make out the sign.",
        "She put off the trip until Monday.",
    ],
)
def test_a2_b1_phrasal_verb_never_left_bare(text: str) -> None:
    assert _has_b1_phrasal_verb(text) is True

    block = _block("b-1", text)
    payload = PedagogicalAnalysisResponse(
        treatment_plan=(TreatmentPlanItemResponse("b1", BlockTreatment.READ_AS_IS),),
    )
    normalized = normalize_pedagogical_response(
        payload,
        (block,),
        {"b1": block.id},
        reader_level="a2",
        english_help=False,
        known_names=("Ron", "Harry"),
    )
    assert isinstance(normalized, PedagogicalAnalysisResponse)
    assert normalized.treatment_plan[0].treatment is not BlockTreatment.READ_AS_IS
    assert normalized.difficulties, "expected auto-vocab lexical hint for B1 phrasal verb"


@pytest.mark.parametrize(
    "text",
    [
        "He was indeed right.",
        "She was wicked.",
        "There were hundred people.",
        "He was tired.",
        "She was surprised.",
        "He was amazed.",
        "She was confused.",
        "The boy was called Tom.",
        "The door was closed.",
        "She had tired eyes.",
        "He had pointed ears.",
        "She had frightened eyes.",
        "He had worried parents.",
        "She had broken glasses.",
        "The shop had closed doors.",
        "They had fixed rules.",
        "The house had locked gates.",
        "The wall had painted birds.",
        "The city had crowded streets.",
        "He had mixed feelings.",
        "The cup had cracked sides.",
        "He had torn clothes.",
        "‘STOP RIGHT THERE!’",
        "‘GET OUT OF HERE!’",
    ],
)
def test_a2_nonlexical_stoplist_avoids_false_positives(text: str) -> None:
    assert _has_a2_nonlexical_stoplist(text) is False


def test_a2_past_perfect_contraction_distinguishes_would_come_from_past_perfect() -> None:
    # `I'd come` = `would come` (caught by `_A2_WOULD_RE`, NOT Past Perfect).
    assert _has_a2_past_perfect("I'd come with you.") is False
    assert _has_a2_past_perfect("I’d come with you.") is False
    assert _has_a2_nonlexical_stoplist("I'd come with you.") is True

    # Unambiguous Past Perfect contractions and `had come` still trigger Past Perfect.
    assert _has_a2_past_perfect("He'd already left.") is True
    assert _has_a2_past_perfect("She'd gone home.") is True
    assert _has_a2_past_perfect("He'd already come back.") is True
    assert _has_a2_past_perfect("He had come back.") is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("GRINGOTTS BREAK-IN LATEST", True),
        ("DAILY PROPHET: BOY LIVES", True),
        ("NEWS: HE IS HERE", True),
        ("MAGIC SHOP OPEN", True),
        ("HE IS HERE", False),
        ("THEY ARE BACK", False),
        ("IT WAS DARK", False),
        ("‘STOP RIGHT THERE!’", False),
    ],
)
def test_a2_telegraphic_headline_branches(text: str, expected: bool) -> None:
    assert _has_a2_telegraphic_headline(text) is expected


def test_a2_passive_with_agentive_by_still_caught() -> None:
    assert _has_a2_nonlexical_stoplist("The door was closed by Hagrid.") is True


def test_book_progress_widens_elementary_reply_window_only_for_pure_a1_replies() -> None:
    # 10-word pure A1 reply (no difficulties, no non-core A2 words, basic reporting verb `said`).
    pure_a1_10_words = "‘Come in and sit by the warm fire,’ he said."
    block_pure = _block("b-pure", pure_a1_10_words, order=0)
    payload_pure = PedagogicalAnalysisResponse(
        treatment_plan=(TreatmentPlanItemResponse("b1", BlockTreatment.TRANSLATE),),
    )

    # Early book (book_progress=0.1 and right below boundary 0.349): threshold remains 8 words -> stays TRANSLATE.
    for progress in (0.1, 0.349):
        early = normalize_a2_dialogue_response(
            payload_pure,
            (block_pure,),
            {"b1": block_pure.id},
            reader_level="a2",
            english_help=False,
            book_progress=progress,
        )
        assert early.treatment_plan[0].treatment is BlockTreatment.TRANSLATE

    # Exact boundary (book_progress=0.35) and mid/late book (0.5): 9-10 word pure A1 reply demotes to READ_AS_IS.
    for progress in (0.35, 0.5):
        mid = normalize_a2_dialogue_response(
            payload_pure,
            (block_pure,),
            {"b1": block_pure.id},
            reader_level="a2",
            english_help=False,
            book_progress=progress,
        )
        assert mid.treatment_plan[0].treatment is BlockTreatment.READ_AS_IS

    # S3-R2-P1-3 guard: 9-10 word reply with a vocabulary difficulty MUST NOT demote to GLOSSARY_ONLY!
    b1_reply_9_words = "‘Put the cauldron near the warm fire,’ he said."
    block_b1 = _block("b-b1", b1_reply_9_words, order=1)
    vocab_diff = QuotedDifficultyResponse(
        id="d-cauldron",
        anchors=(QuotedSourceAnchorResponse("b1", "cauldron"),),
        owner_block_id="b1",
        kind="vocabulary",
        priority="useful",
        help_kind="explanation",
        required_points=(RequiredPoint("p1", "Объяснить слово cauldron."),),
    )
    payload_b1 = PedagogicalAnalysisResponse(
        treatment_plan=(TreatmentPlanItemResponse("b1", BlockTreatment.TRANSLATE),),
        difficulties=(vocab_diff,),
    )
    mid_with_vocab = normalize_pedagogical_response(
        payload_b1,
        (block_b1,),
        {"b1": block_b1.id},
        reader_level="a2",
        english_help=False,
        book_progress=0.5,
    )
    assert mid_with_vocab.treatment_plan[0].treatment is BlockTreatment.TRANSLATE


@pytest.mark.parametrize("reader_level", ["b1", "b2", "c1"])
def test_non_a2_levels_unaffected_by_expanded_a2_stoplist(reader_level: str) -> None:
    blocks = (
        _block("b-1", "He was reminded of Dudley.", order=0),
        _block("b-2", "She had already left the room.", order=1),
        _block("b-3", "GRINGOTTS BREAK-IN LATEST", order=2),
        _block("b-4", "There was nothing else for it.", order=3),
        _block("b-5", "He rounded on Ron.", order=4),
    )
    aliases = {f"b{i + 1}": b.id for i, b in enumerate(blocks)}
    payload = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(f"b{i + 1}", BlockTreatment.READ_AS_IS)
            for i in range(len(blocks))
        ),
    )
    normalized = normalize_pedagogical_response(
        payload,
        blocks,
        aliases,
        reader_level=reader_level,
        english_help=False,
        book_progress=0.5,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.READ_AS_IS
    ] * len(blocks)


@pytest.mark.parametrize(
    "text",
    [
        "The pub had suddenly gone completely still.",
        "She had completely forgotten the key.",
        "He had barely finished his dinner.",
        "They had never actually seen the sea.",
        "He'd gradually changed his mind.",
        "She hadn't immediately answered.",
    ],
)
def test_mr_p4_past_perfect_allows_closed_adverb_list(text: str) -> None:
    assert _has_a2_past_perfect(text) is True
    assert _has_a2_nonlexical_stoplist(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "She had lovely knitted socks.",
        "He had friendly painted eyes.",
        "She had really tired eyes.",
    ],
)
def test_mr_p4_past_perfect_rejects_adjective_modifiers(text: str) -> None:
    assert _has_a2_past_perfect(text) is False
    assert _has_a2_nonlexical_stoplist(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "The room went completely still.",
        "Everyone fell dead silent.",
        "His face turned deathly pale.",
        "The water grew stone cold.",
        "She went utterly blank.",
        "He went all red.",
        "It went totally wrong.",
        "The hall fell quite quiet.",
        "He went suddenly silent.",
    ],
)
def test_mr_p4_state_change_idioms_with_intensifiers(text: str) -> None:
    assert _has_a2_nonlexical_stoplist(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Mr Ollivander moved closer to Harry, his wide, pale eyes shining like moons through the gloom of the shop.",
        "He sat up, his heart beating fast.",
        "‘Oh, yes,’ said Mr Dursley, his heart sinking horribly.",
        "She ran out, her long red hair flying.",
        "The owl flew away, its huge wings beating softly.",
        "They stood still, their dark coats dripping.",
        "I stepped back, my hands shaking.",
        "We walked home, our boots squelching in the mud.",
        "He sat down, his eyes shining, his heart beating fast.",
        "‘Stop!’ cried Harry, his heart beating fast.",
        'He said, "He sat down, his heart beating fast."',
        "Last night, Harry stood by the window, his eyes shining.",
    ],
)
def test_mr_p4_absolute_participle_detected(text: str) -> None:
    from linguary.application.analysis_merge import _a2_absolute_participle_spans

    assert _a2_absolute_participle_spans(text), text
    assert _has_a2_nonlexical_stoplist(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Suddenly, her mother is calling.",
        "Then, his brother was running home.",
        "Later, her dog started barking.",
        "Inside, his father was waiting.",
        "In the morning, her bird was singing.",
        "Yes, my friend is coming.",
        "Oh, your sister is calling.",
        "After the lesson, his important meeting began.",
        "He left the room, his loud snoring began.",
        "He smiled, his singing was terrible.",
        "He paused, his breathing stopped.",
        "He sat down, his feeling grew stronger.",
        "She looked at him, his old painting hung on the wall.",
        "He picked up his bag, his old wedding ring.",
        "He opened the door, his big dog kept barking.",
        "He looked up, her brother and the cat sleeping.",
        "He met John, his shining star.",
        "He smiled. Suddenly, her mother is calling.",
        # Direct speech after reporting remark + introductory phrase/interjection
        'He said, "Suddenly, his mother shouting scared me."',
        'He said, "In the morning, his loud singing woke us."',
        'He said, "Yes, my new swimming pool is ready."',
        'He said, "Oh, my warm sleeping bag is wet."',
        'He said, "Then, his friend working late arrived."',
        "He said, \u2018Suddenly, his mother shouting scared me.\u2019",
        "He said, 'In the morning, his loud singing woke us.'",
        'He said, "Oh, yes, his loud singing woke us."',
        'He said, \u201cShe whispered, \u2018Suddenly, his mother shouting scared me.\u2019\u201d',
        # Introductory phrase after dash
        "He stopped \u2014 suddenly, his dog barking scared me.",
        "He stopped \u2013 in the morning, his dog barking scared me.",
        # Basic A1/A2 -ing nouns (building, shopping, dining) and this/last/every time intros
        "He looked at the house, his old building, and smiled.",
        "He opened the box, his new shopping bag, and smiled.",
        "He showed me the room, his old dining table, and smiled.",
        "Last night, his loud singing woke me.",
        "Every morning, his loud singing wakes us.",
        "This morning, his new building opened.",
        "Last week, his old building fell down.",
    ],
)
def test_mr_p4_absolute_participle_anti_fp_guards(text: str) -> None:
    from linguary.application.analysis_merge import _a2_absolute_participle_spans

    assert _a2_absolute_participle_spans(text) == [], text
    assert _has_a2_nonlexical_stoplist(text) is False, text


@pytest.mark.parametrize(
    "text",
    [
        "He was liking the sound of this.",
        "He's liking it.",
        "Harry's liking this.",
        "I'm hating every minute.",
        "They're needing more help.",
        "She wasn't believing him.",
        "We aren't preferring that.",
        "He isn't knowing the answer.",
        "They weren't liking the rain.",
        "I'm loving it!",
        "She is really loving the new school.",
        "He is understanding the rules now.",
        "They were wanting more food.",
        "He was wanting to leave.",
        "Please note that all pupils' clothes should carry name tags.",
    ],
)
def test_mr_p4_stative_continuous_and_please_note_that_detected(text: str) -> None:
    assert _has_a2_nonlexical_stoplist(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "She is loving and kind.",
        "She is very loving.",
        "She is loving, kind, and gentle.",
        "She is loving to her family.",
        "He is understanding.",
        "He is very understanding about it.",
        "He is understanding and patient.",
        "His work was wanting.",
        "He was wanting in courage.",
        "Harry's loving mother smiled.",
        "Dumbledore's knowing smile faded.",
        "His father's understanding look helped.",
        "Harry's liking for sweets was famous.",
        "The tea was to Harry's liking.",
        "Please write a note.",
    ],
)
def test_mr_p4_stative_continuous_and_please_note_that_avoid_false_positives(text: str) -> None:
    assert _has_a2_nonlexical_stoplist(text) is False


def test_mr_p4_end_to_end_calibration_and_non_a2_isolation() -> None:
    """MR P4: uniform list (#70/#71), #74, #104, #205, #245, work-robes, and Robes calibrate under A2 without FP or non-A2 leak."""
    known_names = (
        "Madam Malkin\u2019s Robes for All Occasions",
        "The Leaky Cauldron",
        "Harry",
        "Mr Ollivander",
    )
    blocks = (
        _block("b-70", "UNIFORM", order=0),
        _block("b-71", "1. Three sets of plain work robes (black)", order=1),
        _block("b-72", "2. One plain pointed hat (black) for day wear", order=2),
        _block("b-73", "3. One pair of protective gloves (dragon hide or similar)", order=3),
        _block("b-74", "Please note that all pupils' clothes should carry name tags.", order=4),
        _block("b-104", "The pub had suddenly gone completely still.", order=5),
        _block("b-205", "He was liking the sound of this.", order=6),
        _block(
            "b-245",
            "Mr Ollivander moved closer to Harry, his wide, pale eyes shining like moons through the gloom of the shop.",
            order=7,
        ),
        _block("b-work-robes", "A boy wore black work-robes.", order=8),
        _block("b-cap-robes", "Robes were black and long.", order=9),
        _block("b-gl-robes", "He wore black robes.", order=10),
        _block("b-fp-1", "Suddenly, her mother is calling.", order=11),
        _block("b-fp-2", "After the lesson, his important meeting began.", order=12),
        _block("b-fp-3", "She is loving and kind.", order=13),
        _block("b-fp-4", "She had lovely knitted socks.", order=14),
        _block("b-fp-5", "She had lovely painted plates.", order=15),
    )
    aliases = {f"b{i + 1}": b.id for i, b in enumerate(blocks)}
    initial_modes = (
        BlockTreatment.READ_AS_IS,     # b1 (#70 UNIFORM)
        BlockTreatment.READ_AS_IS,     # b2 (#71 work robes)
        BlockTreatment.TRANSLATE,      # b3 (#72)
        BlockTreatment.TRANSLATE,      # b4 (#73)
        BlockTreatment.READ_AS_IS,     # b5 (#74 Please note that)
        BlockTreatment.READ_AS_IS,     # b6 (#104 had suddenly gone completely still)
        BlockTreatment.READ_AS_IS,     # b7 (#205 He was liking)
        BlockTreatment.READ_AS_IS,     # b8 (#245 absolute participle)
        BlockTreatment.READ_AS_IS,     # b9 (work-robes)
        BlockTreatment.READ_AS_IS,     # b10 (Robes were...)
        BlockTreatment.GLOSSARY_ONLY,  # b11 (He wore black robes — must not demote to READ_AS_IS)
        BlockTreatment.READ_AS_IS,     # b12 (FP control)
        BlockTreatment.READ_AS_IS,     # b13 (FP control)
        BlockTreatment.READ_AS_IS,     # b14 (FP control)
        BlockTreatment.READ_AS_IS,     # b15 (FP control: non-core 'knitted' -> GLOSSARY_ONLY, NOT TRANSLATE)
        BlockTreatment.READ_AS_IS,     # b16 (FP control: core 'painted' -> READ_AS_IS)
    )
    payload = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(f"b{i + 1}", mode)
            for i, mode in enumerate(initial_modes)
        ),
        difficulties=(
            QuotedDifficultyResponse(
                id="d-robes-gl",
                anchors=(QuotedSourceAnchorResponse("b11", "robes"),),
                owner_block_id="b11",
                kind="vocabulary",
                priority="useful",
                help_kind="lexical_hint",
                required_points=(RequiredPoint("p1", "Дать перевод слова robes."),),
            ),
        ),
    )
    normalized = normalize_pedagogical_response(
        payload,
        blocks,
        aliases,
        reader_level="a2",
        english_help=False,
        known_names=known_names,
    )
    assert [item.treatment for item in normalized.treatment_plan] == [
        BlockTreatment.TRANSLATE,      # b1 (#70 lifted via list header rule)
        BlockTreatment.TRANSLATE,      # b2 (#71 lifted via numbered first-item rule)
        BlockTreatment.TRANSLATE,      # b3
        BlockTreatment.TRANSLATE,      # b4
        BlockTreatment.TRANSLATE,      # b5 (#74)
        BlockTreatment.TRANSLATE,      # b6 (#104)
        BlockTreatment.TRANSLATE,      # b7 (#205)
        BlockTreatment.TRANSLATE,      # b8 (#245)
        BlockTreatment.GLOSSARY_ONLY,  # b9 (work-robes)
        BlockTreatment.GLOSSARY_ONLY,  # b10 (Robes were...)
        BlockTreatment.GLOSSARY_ONLY,  # b11 (He wore black robes — stays GLOSSARY_ONLY)
        BlockTreatment.READ_AS_IS,     # b12 (FP control)
        BlockTreatment.READ_AS_IS,     # b13 (FP control)
        BlockTreatment.READ_AS_IS,     # b14 (FP control)
        BlockTreatment.GLOSSARY_ONLY,  # b15 (FP control: no Past Perfect promotion to TRANSLATE)
        BlockTreatment.READ_AS_IS,     # b16 (FP control: core A2, stays READ_AS_IS)
    ]

    # Unbacked GLOSSARY_ONLY on the 4 detector blocks also promotes to TRANSLATE under A2.
    detector_blocks = (blocks[4], blocks[5], blocks[6], blocks[7])
    detector_aliases = {f"b{i + 1}": b.id for i, b in enumerate(detector_blocks)}
    gl_payload = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(f"b{i + 1}", BlockTreatment.GLOSSARY_ONLY)
            for i in range(len(detector_blocks))
        ),
    )
    gl_promoted = normalize_pedagogical_response(
        gl_payload,
        detector_blocks,
        detector_aliases,
        reader_level="a2",
        english_help=False,
        known_names=known_names,
    )
    assert [item.treatment for item in gl_promoted.treatment_plan] == [
        BlockTreatment.TRANSLATE
    ] * len(detector_blocks)

    # Non-A2 level and english_help=True leave the 4 detector blocks untouched.
    detector_payload = PedagogicalAnalysisResponse(
        treatment_plan=tuple(
            TreatmentPlanItemResponse(f"b{i + 1}", BlockTreatment.READ_AS_IS)
            for i in range(len(detector_blocks))
        ),
    )
    for level, eng_help in (("b1", False), ("a2", True)):
        untouched = normalize_pedagogical_response(
            detector_payload,
            detector_blocks,
            detector_aliases,
            reader_level=level,
            english_help=eng_help,
            known_names=known_names,
        )
        assert [item.treatment for item in untouched.treatment_plan] == [
            BlockTreatment.READ_AS_IS
        ] * len(detector_blocks)

