"""Unit tests for the unified dialogue quote finite-state machine."""

from __future__ import annotations

from linguary.domain.dialogue_quotes import (
    dialogue_quote_spans,
    has_dialogue_quotes,
    mask_dialogue_quotes,
    strip_dialogue_quotes,
)


def test_closed_british_american_guillemet_quotes() -> None:
    british = "‘Don’t tell ’em about the boys’ room or the Dursleys’ house,’ he said."
    spans = dialogue_quote_spans(british)
    assert [british[s:e] for s, e in spans] == [
        "‘Don’t tell ’em about the boys’ room or the Dursleys’ house,’"
    ]

    american = "“Don’t move,” said Harry. “We’ll stay in the Dursleys’ house.”"
    assert [american[s:e] for s, e in dialogue_quote_spans(american)] == [
        "“Don’t move,”",
        "“We’ll stay in the Dursleys’ house.”",
    ]

    straight = '"Don’t move!" said Harry. "I’m ready."'
    assert [straight[s:e] for s, e in dialogue_quote_spans(straight)] == [
        '"Don’t move!"',
        '"I’m ready."',
    ]

    guillemet = "«Привет!» — сказал он. «Как дела?»"
    assert [guillemet[s:e] for s, e in dialogue_quote_spans(guillemet)] == [
        "«Привет!»",
        "«Как дела?»",
    ]

    # Straight ASCII apostrophes are never treated as dialogue quotes.
    contraction = "He didn't go to the boys' room."
    assert dialogue_quote_spans(contraction) == ()
    assert not has_dialogue_quotes(contraction)


def test_unclosed_multi_paragraph_and_dash_interrupted() -> None:
    # ch007 b46 pattern: multi-paragraph British direct speech without closing quote.
    ch007_b46 = (
        "‘Welcome!’ he said. ‘Welcome to a new year at Hogwarts! "
        "Before we begin our banquet, I would like to say a few words. "
        "And here they are: Nitwit! Blubber! Oddment! Tweak!"
    )
    spans = dialogue_quote_spans(ch007_b46)
    assert len(spans) == 2
    assert ch007_b46[spans[0][0] : spans[0][1]] == "‘Welcome!’"
    assert spans[1] == (ch007_b46.index("‘Welcome to"), len(ch007_b46))

    closed_only = dialogue_quote_spans(ch007_b46, include_unclosed=False)
    assert len(closed_only) == 1
    assert ch007_b46[closed_only[0][0] : closed_only[0][1]] == "‘Welcome!’"

    # ch006 b5 pattern: speech interrupted on an en-dash without closing quote.
    ch006_b5 = "‘Are you really?’ said Hermione. ‘I know all about you, of course –"
    spans_b5 = dialogue_quote_spans(ch006_b5)
    assert len(spans_b5) == 2
    assert ch006_b5[spans_b5[0][0] : spans_b5[0][1]] == "‘Are you really?’"
    assert spans_b5[1] == (ch006_b5.index("‘I know"), len(ch006_b5))

    assert len(dialogue_quote_spans(ch006_b5, include_unclosed=False)) == 1

    # Unclosed straight quote opens after whitespace/punctuation and contains letters,
    # while an unpaired inch mark after a digit does not open an unclosed quote.
    unclosed_straight = 'He said, "Wait a second'
    assert dialogue_quote_spans(unclosed_straight) == ((9, len(unclosed_straight)),)
    assert dialogue_quote_spans(unclosed_straight, include_unclosed=False) == ()
    assert dialogue_quote_spans('The board was 6" wide.') == ()


def test_unclosed_british_quote_with_possessive_and_dialect_apostrophes() -> None:
    # Unclosed British quote containing both plural possessive (Dursleys’) and dialect (-in’).
    text = "‘We left the Dursleys’ house and I’m gettin’ ready for Hogwarts!"
    assert dialogue_quote_spans(text) == ((0, len(text)),)

    # Unclosed British quote with only plural possessive before a noun phrase.
    possessive_only = "‘We left the Dursleys’ house and went to Hogwarts!"
    assert dialogue_quote_spans(possessive_only) == ((0, len(possessive_only)),)

    # Unclosed British quote with dialect word from _DIALECT_APOSTROPHE_WORDS.
    dialect_word = "‘An’ I’ll make yeh a cup o’ tea right now!"
    assert dialogue_quote_spans(dialect_word) == ((0, len(dialect_word)),)

    # Edge case: plural possessive at the very end of the line still yields a single full span.
    trailing_possessive = "‘Oh, it’s the Dursleys’"
    assert dialogue_quote_spans(trailing_possessive) == ((0, len(trailing_possessive)),)

    # Word ending in 's' followed by an authorial remark pronoun/verb closes the quote.
    remark_after_s = "‘Yes’ he said."
    assert dialogue_quote_spans(remark_after_s) == ((0, 5),)
    remark_after_s_verb = "‘Thanks’ whispered Harry."
    assert dialogue_quote_spans(remark_after_s_verb) == ((0, 8),)


def test_mask_and_strip_preserve_length_and_narrative() -> None:
    line = "‘Welcome!’ he said. ‘Welcome to a new year at Hogwarts!"
    masked = mask_dialogue_quotes(line)
    assert len(masked) == len(line)
    assert "he said." in masked
    assert "Welcome" not in masked
    assert "Hogwarts" not in masked

    stripped = strip_dialogue_quotes(line)
    assert "he said." in stripped
    assert "Welcome" not in stripped
    assert "Hogwarts" not in stripped

    plain = "No quotes here at all."
    assert mask_dialogue_quotes(plain) == plain
    assert strip_dialogue_quotes(plain) == plain
    assert not has_dialogue_quotes(plain)
    assert has_dialogue_quotes(line)
