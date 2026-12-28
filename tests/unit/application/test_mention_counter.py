"""Mention counting across the source text of the book."""

from analysis_fakes import make_analysis_document, make_analysis_section

from linguary.application.mention_counter import mention_counter


def test_mentions_case_insensitive_word_bounded() -> None:
    document = make_analysis_document((
        make_analysis_section(texts=("Dracula met DRACULA; draculastic did not.",)),
    ))
    assert mention_counter(document)(("dracula",)) == 2


def test_mentions_sum_spellings_without_overlaps() -> None:
    document = make_analysis_document((
        make_analysis_section(texts=("Mr. Harker met Harker. Mr Harker left.",)),
    ))
    assert mention_counter(document)(("Mr. Harker", "Mr Harker", "Harker")) == 3


def test_mentions_match_regular_english_plurals_with_short_and_non_alpha_guards() -> None:
    document = make_analysis_document((
        make_analysis_section(
            texts=(
                "He paid three Knuts and one Knut for Cauldron Cakes and Liquorice Wands.",
                "Two Ministries and a Ministry spoke to the Dursleys and Dursley.",
                "Witches met a witch near boxes and bushes; classes buzzed with buzzes.",
                "Mrs Smith passed by as Harry'ses bies stayed outside Mr Jones.",
            )
        ),
    ))
    count = mention_counter(document)

    assert count(("Knut",)) == 2
    assert count(("Cauldron Cake",)) == 1
    assert count(("Liquorice Wand",)) == 1
    assert count(("Ministry",)) == 2
    assert count(("Dursley",)) == 2
    assert count(("witch",)) == 2
    assert count(("witch", "witches")) == 2  # no double counting
    assert count(("box",)) == 1
    assert count(("bush",)) == 1
    assert count(("class",)) == 1
    assert count(("buzz",)) == 1

    # Guards: len(last) < 3 or non-alpha must not pluralize.
    assert count(("Mr",)) == 1  # matches "Mr", not "Mrs"
    assert count(("a",)) == 2  # matches "a Ministry" + "a witch", not "as"
    assert count(("by",)) == 1  # matches "by", not "bies"
    assert count(("Harry's",)) == 0  # does not match "Harry'ses"

