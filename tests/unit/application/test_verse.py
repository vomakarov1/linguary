"""Tests for verse stanza and strict 2-line couplet detection."""

from __future__ import annotations

from linguary.application.verse import detect_verse_stanza_runs, is_multiline_verse_block
from linguary.domain import (
    BlockType,
    DocumentBlock,
    InlineAnnotation,
    InlineAnnotationType,
    SupportStatus,
)


def _block(
    order: int,
    text: str,
    *,
    block_type: BlockType = BlockType.PARAGRAPH,
    italic: bool = False,
) -> DocumentBlock:
    annotations = (
        (InlineAnnotation(InlineAnnotationType.ITALIC, 0, len(text)),) if italic else ()
    )
    return DocumentBlock(
        id=f"sec-1:b{order}",
        section_id="sec-1",
        order=order,
        type=block_type,
        text=text,
        source_reference=f"ch1.xhtml#p{order}",
        support_status=SupportStatus.SUPPORTED,
        inline_annotations=annotations,
    )


def test_detect_verse_stanza_bridges_end_stopped_lines_and_trailing_quoted_stanza() -> None:
    """Sorting Hat style song captures trailing 4-line stanza (#62-#65) with and without internal enjambment."""
    # Variant A: 2 end-stopped lines followed by an enjambed closing pair inside an unclosed quote.
    blocks_bridged = (
        _block(0, "The hat twitched and opened its brim."),
        _block(1, "‘Oh, you may not think I’m pretty,"),
        _block(2, "But don’t judge on what you see,"),
        _block(3, "I’ll eat myself if you can find"),
        _block(4, "A smarter hat than me."),
        _block(5, "So put me on! Don’t be afraid!"),
        _block(6, "And don’t get in a flap!"),
        _block(7, "You’re in safe hands (though I have none)"),
        _block(8, "For I’m a Thinking Cap!’"),
        _block(9, "The whole hall burst into applause."),
    )
    runs_bridged = detect_verse_stanza_runs(blocks_bridged)
    assert len(runs_bridged) == 1
    assert [b.order for b in runs_bridged[0]] == [1, 2, 3, 4, 5, 6, 7, 8]

    # Variant B: all 4 trailing lines end-stopped, closing the quote opened in the stanza core.
    blocks_tail = (
        _block(0, "The hat twitched and opened its brim."),
        _block(1, "‘Oh, you may not think I’m pretty,"),
        _block(2, "But don’t judge on what you see,"),
        _block(3, "I’ll eat myself if you can find"),
        _block(4, "A smarter hat than me."),
        _block(5, "So put me on! Don’t be afraid!"),
        _block(6, "And don’t get in a flap!"),
        _block(7, "You’re in safe hands today."),
        _block(8, "For I’m a Thinking Cap!’"),
        _block(9, "The whole hall burst into applause."),
    )
    runs_tail = detect_verse_stanza_runs(blocks_tail)
    assert len(runs_tail) == 1
    assert [b.order for b in runs_tail[0]] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_detect_verse_tail_stops_at_speech_verb_or_unclosed_over_limit() -> None:
    """Tail extension never swallows prose with speech verbs or lines > 80 chars."""
    blocks_with_speech = (
        _block(0, "‘Enter, stranger, but take heed"),
        _block(1, "Of what awaits the sin of greed,"),
        _block(2, "Must pay most dearly in their turn."),
        _block(3, "Wait a moment, Harry said aloud."),
        _block(4, "Now close the quote!’"),
    )
    runs = detect_verse_stanza_runs(blocks_with_speech)
    assert len(runs) == 1
    assert [b.order for b in runs[0]] == [0, 1, 2]


def test_detect_strict_two_line_quoted_couplet_and_reject_false_positives() -> None:
    """2-line quoted couplets/spells match; letters, italic notes, dash breaks, and dialogue do not."""
    # Positive: single-quoted spell (#215-#216 pattern).
    spell_single = (
        _block(0, "Ron cleared his throat."),
        _block(1, "‘Sunshine, daisies, butter mellow,"),
        _block(2, "Turn this stupid, fat rat yellow.’"),
        _block(3, "He waved his wand, but nothing happened."),
    )
    runs_single = detect_verse_stanza_runs(spell_single)
    assert len(runs_single) == 1
    assert [b.order for b in runs_single[0]] == [1, 2]

    # Positive: double-quoted couplet without trailing comma on line 1.
    spell_double = (
        _block(0, "“One ring to rule them all"),
        _block(1, "And in the darkness bind them.”"),
    )
    runs_double = detect_verse_stanza_runs(spell_double)
    assert len(runs_double) == 1
    assert [b.order for b in runs_double[0]] == [0, 1]

    # Negative 1: Hogwarts letter / unquoted greeting.
    letter = (
        _block(0, "Dear Mr Potter,"),
        _block(1, "We are pleased to inform you."),
    )
    assert detect_verse_stanza_runs(letter) == ()

    # Negative 2: italic 2-line note without quotes.
    italic_note = (
        _block(0, "Please remember the broomstick,", italic=True),
        _block(1, "Leave it beside the shed.", italic=True),
    )
    assert detect_verse_stanza_runs(italic_note) == ()

    # Negative 3: dialogue interrupted by dash.
    dash_dialogue = (
        _block(0, "‘Wait a minute —"),
        _block(1, "Don’t touch that!’"),
    )
    assert detect_verse_stanza_runs(dash_dialogue) == ()

    # Negative 4: dialogue containing speech verb.
    speech_dialogue = (
        _block(0, "‘Sunshine, daisies, butter mellow,"),
        _block(1, "Ron said loudly.’"),
    )
    assert detect_verse_stanza_runs(speech_dialogue) == ()

    # Negative 5: multi-paragraph prose dialogue repeating the opening quote on line 2.
    multi_para_dialogue = (
        _block(0, "‘Well, I was walking down the road,"),
        _block(1, "‘And then I met an old friend.’"),
    )
    assert detect_verse_stanza_runs(multi_para_dialogue) == ()


def test_detect_verse_supports_quote_blocks_and_never_mixes_quote_with_paragraph() -> None:
    """Multi-block QUOTE stanzas are detected, but QUOTE never merges with PARAGRAPH."""
    quote_stanza = (
        _block(0, "Harry paused before the silver doors."),
        _block(1, "Enter, stranger, but take heed", block_type=BlockType.QUOTE),
        _block(2, "Of what awaits the sin of greed,", block_type=BlockType.QUOTE),
        _block(3, "For those who take, but do not earn,", block_type=BlockType.QUOTE),
        _block(4, "Must pay most dearly in their turn.", block_type=BlockType.QUOTE),
        _block(5, "He stepped inside."),
    )
    runs = detect_verse_stanza_runs(quote_stanza)
    assert len(runs) == 1
    assert [b.order for b in runs[0]] == [1, 2, 3, 4]

    mixed_boundary = (
        _block(0, "Enter, stranger, but take heed", block_type=BlockType.QUOTE),
        _block(1, "Of what awaits the sin of greed,", block_type=BlockType.PARAGRAPH),
        _block(2, "Must pay most dearly in their turn.", block_type=BlockType.PARAGRAPH),
    )
    assert detect_verse_stanza_runs(mixed_boundary) == ()


def test_detect_multiline_verse_blocks_and_reject_prose_letters_and_dialogue() -> None:
    """Single multiline PARAGRAPH/QUOTE verse blocks match; letters, addresses, and dialogue do not."""
    multiline_quote = _block(
        0,
        "Enter, stranger, but take heed\n"
        "Of what awaits the sin of greed,\n"
        "For those who take, but do not earn,\n"
        "Must pay most dearly in their turn.",
        block_type=BlockType.QUOTE,
    )
    multiline_couplet = _block(
        1,
        "‘Sunshine, daisies, butter mellow,\nTurn this stupid, fat rat yellow.’",
        block_type=BlockType.PARAGRAPH,
    )
    multiline_tailed = _block(
        2,
        "‘Oh, you may not think I’m pretty,\n"
        "But don’t judge on what you see,\n"
        "I’ll eat myself if you can find\n"
        "A smarter hat than me.\n"
        "So put me on! Don’t be afraid!\n"
        "And don’t get in a flap!\n"
        "You’re in safe hands today.\n"
        "For I’m a Thinking Cap!’",
        block_type=BlockType.PARAGRAPH,
    )
    assert is_multiline_verse_block(multiline_quote) is True
    assert is_multiline_verse_block(multiline_couplet) is True
    assert is_multiline_verse_block(multiline_tailed) is True
    assert [tuple(b.order for b in run) for run in detect_verse_stanza_runs((multiline_quote,))] == [(0,)]
    assert [tuple(b.order for b in run) for run in detect_verse_stanza_runs((multiline_couplet,))] == [(1,)]

    # Negative controls: letter, address, dialogue, mid-sentence wrapped prose, equipment list.
    negatives = (
        _block(
            10,
            "Dear Mr Potter,\n"
            "Term begins on 1 September.\n"
            "We await your owl.\n"
            "Yours sincerely,\n"
            "Minerva McGonagall",
            block_type=BlockType.QUOTE,
            italic=True,
        ),
        _block(
            11,
            "Mr H. Potter\nThe Cupboard under the Stairs\n4 Privet Drive\nLittle Whinging\nSurrey",
            block_type=BlockType.QUOTE,
        ),
        _block(
            12,
            "‘Hello,’ said Harry.\n‘Hi,’ said Ron.\n‘Come in,’ said Hagrid.",
            block_type=BlockType.PARAGRAPH,
        ),
        _block(
            13,
            "The owl flew across the dark sky\nand landed near the chimney\nwhile the house slept.",
            block_type=BlockType.PARAGRAPH,
        ),
        _block(
            14,
            "One cauldron (pewter, standard size 2)\n"
            "One set glass or crystal phials\n"
            "Three sets of plain work robes (black)",
            block_type=BlockType.QUOTE,
        ),
    )
    for neg in negatives:
        assert is_multiline_verse_block(neg) is False, neg.text
        assert detect_verse_stanza_runs((neg,)) == (), neg.text


def test_detect_verse_rejects_personal_letters_in_single_and_multiblock_quote() -> None:
    """Personal letters with `Dear <Name>,` / `Love,` / `Yours,` / `Best wishes,` never trigger verse."""
    single_block_letters = (
        _block(
            0,
            "Dear Harry,\n"
            "I know you get Friday afternoons off,\n"
            "So would you like to come and have\n"
            "A cup of tea with me around three?\n"
            "Love, Hagrid",
            block_type=BlockType.QUOTE,
            italic=True,
        ),
        _block(
            1,
            "Dear Sirius,\n"
            "Thank you so much for the broomstick,\n"
            "It flies faster than anything else\n"
            "I have ever ridden before.\n"
            "Yours, Harry",
            block_type=BlockType.QUOTE,
        ),
        _block(
            2,
            "Dear Aunt Petunia,\n"
            "We hope this short note finds you well,\n"
            "Please send our regards to Dudley\n"
            "When he returns from school.\n"
            "Best wishes, Vernon",
            block_type=BlockType.QUOTE,
        ),
    )
    for letter in single_block_letters:
        assert is_multiline_verse_block(letter) is False, letter.text
        assert detect_verse_stanza_runs((letter,)) == (), letter.text

    # Multi-block italic QUOTE personal letters must also never be detected as verse stanzas.
    multiblock_hagrid_letter = (
        _block(0, "Dear Harry,", block_type=BlockType.QUOTE, italic=True),
        _block(1, "I know you get Friday afternoons off,", block_type=BlockType.QUOTE, italic=True),
        _block(2, "So would you like to come and have", block_type=BlockType.QUOTE, italic=True),
        _block(3, "A cup of tea with me around three?", block_type=BlockType.QUOTE, italic=True),
        _block(4, "Love, Hagrid", block_type=BlockType.QUOTE, italic=True),
    )
    multiblock_signed_letter = (
        _block(0, "We hope this note finds you well,", block_type=BlockType.QUOTE, italic=True),
        _block(1, "And that the weather stays mild", block_type=BlockType.QUOTE, italic=True),
        _block(2, "Until we meet again next week.", block_type=BlockType.QUOTE, italic=True),
        _block(3, "Best wishes, Vernon", block_type=BlockType.QUOTE, italic=True),
    )
    assert detect_verse_stanza_runs(multiblock_hagrid_letter) == ()
    assert detect_verse_stanza_runs(multiblock_signed_letter) == ()
