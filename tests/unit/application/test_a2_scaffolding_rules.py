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
