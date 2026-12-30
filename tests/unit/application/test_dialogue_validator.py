"""Unit tests for the Russian dialogue punctuation validator (P2.T1)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from processing_fakes import (
    TARGET_LANGUAGE,
    make_block,
    make_block_result,
    make_response,
    make_unit,
    make_validator,
    note_ids,
)

from linguary.application.llm_dto import (
    BlockResultResponse,
    SegmentTranslationResponse,
    TranslationResultResponse,
)
from linguary.application.retry_policy import ResultValidationError
from linguary.application.validators.dialogue import (
    _verse_source_quote_state,
    dialogue_violation,
    verse_stanza_dialogue_violation,
)
from linguary.application.verse import detect_verse_stanza_runs
from linguary.domain import (
    BlockSegment,
    BlockTreatment,
    BlockType,
    DocumentBlock,
    TranslationUnit,
    TreatmentPlan,
    TreatmentPlanItem,
)
from linguary.domain.treatment import strongest_treatment


def _check(
    translated_text: str,
    *,
    source_text: str = '"Hello," he said.',
    target_language: str = "ru",
    block_type: BlockType = BlockType.PARAGRAPH,
    pass_unit: bool = True,
    strict_v3: bool = False,
) -> str | None:
    block = make_block(order=0, text=source_text, type=block_type)
    unit = make_unit((block,))
    payload = make_response(
        (make_block_result(block, translated_text=translated_text),)
    )
    return dialogue_violation(
        payload,
        target_language=target_language,
        unit=unit if pass_unit else None,
        strict_v3=strict_v3,
    )


def test_dialogue_validator_rejects_hybrids_and_narration_in_quotes_but_allows_thoughts_and_poems() -> None:
    """Core P2.T1 contract: catches dialogue defects while allowing thoughts, poems, prose dashes, and non-ru."""
    # (a) Hybrids — « and «—
    assert _check("— «Привет», — сказал он.") is not None
    assert _check("«— Привет», — сказал он.") is not None

    # (b) Odd / unmatched guillemets « / »
    assert _check("«Привет, Гарри.") is not None
    assert _check("Привет, Гарри».") is not None

    # (c) Author narration / spoken verb inside «…»
    assert _check("«Привет, — сказал он, — как дела?»") is not None
    assert _check("«Иди сюда! — крикнул Хагрид.»") is not None

    # (d) Stray — between sentences of a single unbroken speech without author narration
    assert (
        _check(
            "— Я не знаю. — Может быть, завтра.",
            source_text='"I do not know. Maybe tomorrow."',
        )
        is not None
    )

    # (e) Paragraph-initial «…» with explicit spoken speech verb
    assert _check("«Привет», — сказал он.") is not None
    assert _check("«Куда ты идёшь?» — спросил Гарри.") is not None
    assert _check("«Стой!» — крикнул Хагрид.") is not None
    assert _check("«Тише…» — прошептала Гермиона.") is not None

    # Negative cases that MUST be accepted:
    # Internal thoughts in guillemets
    assert _check("«Какая странная сова», — подумал он.", source_text="'What a strange owl,' he thought.") is None
    assert _check("«Что же делать?» — подумал Гарри.", source_text="'What should I do?' Harry wondered.") is None
    assert _check("«Он прав», — решил Гарри.", source_text="'He is right,' Harry decided.") is None

    # Poems are skipped even if they contain unusual punctuation
    assert (
        _check(
            "— «Шляпа поёт», — сказал он.",
            source_text="Oh, you may not think I am pretty,",
            block_type=BlockType.POEM,
        )
        is None
    )

    # Ordinary explanatory prose dash
    assert _check("Он вошёл — и замер.", source_text="He walked in — and froze.") is None

    # Valid Russian dash dialogue
    assert _check("— Привет, — сказал он.") is None
    assert _check("— Привет, — сказал он. — Как дела?", source_text='"Hello," he said. "How are you?"') is None

    # Non-Russian target language is skipped
    assert _check("— «Hello», — he said.", target_language="de") is None


@pytest.mark.parametrize(
    "translated_text",
    [
        pytest.param("— «Иди сюда!»", id="leading-em-dash-guillemet"),
        pytest.param("– «Иди сюда!»", id="leading-en-dash-guillemet"),
        pytest.param("«— Иди сюда!»", id="guillemet-em-dash"),
        pytest.param("« — Иди сюда!»", id="guillemet-space-em-dash"),
        pytest.param("Он ответил: — «Иди сюда!»", id="colon-dash-guillemet"),
        pytest.param("— Да, — сказал он, — «но завтра».", id="comma-dash-guillemet"),
    ],
)
def test_dialogue_validator_catches_hybrid_variants(translated_text: str) -> None:
    assert _check(translated_text) is not None


def test_dialogue_validator_allows_explanatory_dash_before_quoted_title() -> None:
    """Explanatory prose dashes before or around a quoted title are not dialogue hybrids."""
    assert (
        _check(
            "Он открыл первую книгу — «Историю магии».",
            source_text="He opened the first book — A History of Magic.",
        )
        is None
    )
    assert (
        _check(
            "Он открыл первую книгу — «Историю магии» — и начал читать.",
            source_text="He opened the first book — A History of Magic — and began to read.",
        )
        is None
    )
    assert (
        _check(
            "Когда он открыл книгу — «Историю магии», — наступила тишина.",
            source_text="When he opened the book — A History of Magic — silence fell.",
        )
        is None
    )
    # Genuine mid-sentence hybrid with spoken attribution is still caught
    assert (
        _check(
            "Он шагнул вперёд — «Стой!» — крикнул Хагрид.",
            source_text='He stepped forward — "Stop!" shouted Hagrid.',
        )
        is not None
    )


def test_dialogue_validator_allows_embedded_short_quote_in_narration() -> None:
    """Short inline quote inside narration (not starting the paragraph with «) is valid."""
    assert (
        _check(
            "Он тихо сказал: «Привет».",
            source_text='He quietly said, "Hello."',
        )
        is None
    )


def test_dialogue_validator_allows_unclosed_quote_matching_multi_paragraph_source() -> None:
    """Multi-paragraph direct speech left open in source is not falsely rejected as unmatched."""
    assert (
        _check(
            "«Иди туда. И не оглядывайся.",
            source_text='"Go there. And do not look back.',
        )
        is None
    )
    assert (
        _check(
            "«Иди туда, не оглядывайся и жди у ворот мистера Беннета.",
            source_text="‘Go there, don’t look back, and wait by Mr Bennet’s gate.",
        )
        is None
    )
    # Without unit/source, unclosed quote is still caught
    assert _check("«Иди туда. И не оглядывайся.", pass_unit=False) is not None


def test_dialogue_validator_stray_dash_checks_single_unbroken_speech_without_false_positives() -> None:
    """Stray — between sentences of one speaker is caught, while author attribution and prose dashes pass."""
    assert (
        _check(
            "— Подожди здесь. — Я скоро вернусь.",
            source_text="‘Wait here. I’ll be right back.’",
        )
        is not None
    )
    assert (
        _check(
            "— Подожди здесь! — Я скоро вернусь.",
            source_text='"Wait here! I will be right back."',
        )
        is not None
    )
    # Valid explanatory dash inside a single speech (no sentence break before dash)
    assert (
        _check(
            "— Подожди — что ты делаешь?",
            source_text='"Wait — what are you doing?"',
        )
        is None
    )
    # Valid author attribution between sentences
    assert (
        _check(
            "— Подожди здесь, — сказал он. — Я скоро вернусь.",
            source_text='"Wait here," he said. "I will be right back."',
        )
        is None
    )
    # Two separate speeches in original block
    assert (
        _check(
            "— Привет! — Привет!",
            source_text='"Hi!" "Hi!"',
        )
        is None
    )


def test_dialogue_validator_checks_segmented_translations() -> None:
    """Segmented block translations are joined and checked just like whole-block translations."""
    block = make_block(order=0, text='"Hello," he said. "How are you?"')
    unit = make_unit((block,))
    payload = make_response(
        (
            BlockResultResponse(
                source_block_id=block.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=None,
                segments=(
                    SegmentTranslationResponse(index=1, translated_text="— «Привет», — сказал он."),
                    SegmentTranslationResponse(index=2, translated_text="Как дела?"),
                ),
            ),
        )
    )
    assert dialogue_violation(payload, target_language="ru", unit=unit) is not None


def _segmented_unit(
    parts: tuple[str, ...],
    treatments: tuple[BlockTreatment, ...],
) -> tuple[TranslationUnit, DocumentBlock]:
    text = "".join(parts)
    offset = 0
    spans: list[BlockSegment] = []
    for index, part in enumerate(parts):
        spans.append(BlockSegment(offset, offset + len(part), index))
        offset += len(part)
    block = replace(make_block(order=0, text=text), segments=tuple(spans))
    plan = TreatmentPlan(
        section_id=block.section_id,
        items=(
            TreatmentPlanItem(
                block_id=block.id,
                treatment=strongest_treatment(treatments),
                segment_treatments=treatments,
                sentence_indexes=tuple(range(len(treatments))),
            ),
        ),
    )
    return TranslationUnit.of_blocks(id="u-seg", blocks=(block,), plan=plan), block


def test_quotes_helpers_handle_dialect_apostrophes_outer_open_and_direct_speech() -> None:
    """Shared British quote helpers parse adjacent/final dialect apostrophes, outer open quote, and direct speech."""
    from linguary.application.validators.quotes import (
        _outer_unclosed_open,
        british_quote_counts,
        has_direct_speech_quotes,
        has_unclosed_british_quote,
    )

    unclosed_dialect = "‘An’ he was killin’ ’em, an’ I couldn’ stop ’im."
    assert has_unclosed_british_quote(unclosed_dialect) is True
    assert has_unclosed_british_quote("‘An’ he was killin’ ’em.’") is False
    assert (
        has_unclosed_british_quote(
            "‘An’ ’em, o’ course, don’ know las’ night ol’ Hagrid jus’ mus’ be tellin’ ’em."
        )
        is True
    )
    assert has_unclosed_british_quote("‘Look at the boys’ coats in the hall.") is True
    assert has_unclosed_british_quote("‘Go there’, he said.") is False

    # Inline single-quoted words/nested quotes before lowercase continuation must still close cleanly.
    inline_word = "The word ‘magic’ was forbidden."
    assert british_quote_counts(inline_word) == (1, 1)
    assert has_unclosed_british_quote(inline_word) is False
    assert _outer_unclosed_open(inline_word, len(inline_word)) is None

    nested_inline = "‘It’s called ‘quidditch’ and you fly,’ said Wood."
    assert british_quote_counts(nested_inline) == (2, 2)
    assert has_unclosed_british_quote(nested_inline) is False
    assert _outer_unclosed_open(nested_inline, len(nested_inline)) is None

    # Capitalized proper names ending in `-in` are not treated as dialect `-in’` stems.
    for proper_name in ("Martin", "Kevin", "Justin", "Colin", "Austin", "Darwin"):
        proper_quote = f"‘Ask {proper_name}’, she said."
        assert british_quote_counts(proper_quote) == (1, 1)
        assert has_unclosed_british_quote(proper_quote) is False
        assert _outer_unclosed_open(proper_quote, len(proper_quote)) is None

    # Known elided auxiliaries remain apostrophes in unclosed quotes.
    unclosed_aux = "‘I couldn’ believe he wouldn’ go, an’ didn’ say why."
    assert british_quote_counts(unclosed_aux) == (1, 0)
    assert has_unclosed_british_quote(unclosed_aux) is True

    monologue = "‘An’ he was killin’ ’em. Tell Harry.’"
    assert _outer_unclosed_open(monologue, 0) is None
    mid = len("‘An’ he was killin’ ’em.")
    assert _outer_unclosed_open(monologue, mid) is not None
    assert _outer_unclosed_open(monologue, mid) == _outer_unclosed_open(monologue, mid + 1)
    assert _outer_unclosed_open(monologue, len(monologue)) is None

    # Split inside `killin’ ’em` must still see ` ’em` ahead and not close at `killin’`.
    before_em = len("‘An’ he was killin’")
    assert _outer_unclosed_open(monologue, before_em) == _outer_unclosed_open(monologue, mid)

    # Nested quote preserves the outer opening mark/offset.
    nested = '‘He told me, “Wait here. Don’t go.” And left.’'
    inside_inner = len('‘He told me, “Wait here.')
    after_inner = len('‘He told me, “Wait here. Don’t go.”')
    assert _outer_unclosed_open(nested, inside_inner) == _outer_unclosed_open(nested, after_inner)

    # Different speeches produce distinct open markers.
    two_speeches = "‘First part one. First part two.’ ‘Second part one. Second part two.’"
    end_first = len("‘First part one.")
    start_second = len("‘First part one. First part two.’ ‘Second part one.")
    open_first = _outer_unclosed_open(two_speeches, end_first)
    open_second = _outer_unclosed_open(two_speeches, start_second)
    assert open_first is not None and open_second is not None and open_first != open_second

    # Direct speech detection: quotes vs bare apostrophes.
    assert has_direct_speech_quotes("‘Hello.’") is True
    assert has_direct_speech_quotes("“Hello.”") is True
    assert has_direct_speech_quotes('"Hello."') is True
    assert has_direct_speech_quotes("'Hello,' he said.") is True
    assert has_direct_speech_quotes("Harry's owl flew away.") is False
    assert has_direct_speech_quotes("Harry’s owl flew away.") is False
    assert has_direct_speech_quotes("The boys’ coats were wet.") is False
    assert has_direct_speech_quotes("Tell ’em it's fine.") is False
    assert has_direct_speech_quotes("'Tis Harry's owl.") is False


def test_dialogue_validator_handles_british_dialect_apostrophes_and_unclosed_monologues() -> None:
    """British dialect apostrophes (`killin’ ’em`, `An’ ’em`) work in unclosed and closed quotes."""
    unclosed = "‘An’ he was killin’ ’em, an’ I couldn’ stop ’im."
    assert _check("«Ну вот, он их убивал, а я не мог его остановить.", source_text=unclosed) is None
    assert _check("— Ну вот, он их убивал. — Я не мог его остановить.", source_text=unclosed) is not None

    closed = "‘An’ he was killin’ ’em. Tell Harry.’"
    assert _check("«Ну вот, он их убивал. Скажи Гарри.", source_text=closed) is not None
    assert _check("— Ну вот, он их убивал. — Скажи Гарри.", source_text=closed) is not None


def test_dialogue_validator_strict_v3_rejects_leading_dash_in_segmented_monologue() -> None:
    """Under strict_v3=True, consecutive translated segments inside one unclosed quote cannot repeat leading dash."""
    # [T, T] with preceding READ_AS_IS narration (`[R, T, T]`): Rule (d) does not cover it, strict_v3 does.
    parts_rtt = ("He smiled. ", "‘I’m tellin’ yeh, Harry.", " An’ a thumpin’ good’un.’")
    unit_rtt, block_rtt = _segmented_unit(
        parts_rtt, (BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE)
    )
    bad_rtt = make_response(
        (
            BlockResultResponse(
                source_block_id=block_rtt.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=None,
                segments=(
                    SegmentTranslationResponse(index=2, translated_text="— Говорю тебе, Гарри."),
                    SegmentTranslationResponse(index=3, translated_text="— И чертовски хороший."),
                ),
            ),
        )
    )
    assert dialogue_violation(bad_rtt, target_language="ru", unit=unit_rtt, strict_v3=False) is None
    assert dialogue_violation(bad_rtt, target_language="ru", unit=unit_rtt, strict_v3=True) is not None

    # En-dash `–` in non-first segment is also rejected, even when segments are unsorted.
    bad_en_dash = make_response(
        (
            BlockResultResponse(
                source_block_id=block_rtt.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=None,
                segments=(
                    SegmentTranslationResponse(index=3, translated_text=" – И чертовски хороший."),
                    SegmentTranslationResponse(index=2, translated_text="— Говорю тебе, Гарри."),
                ),
            ),
        )
    )
    assert dialogue_violation(bad_en_dash, target_language="ru", unit=unit_rtt, strict_v3=True) is not None

    # Plain continuation without leading dash passes.
    good_rtt = make_response(
        (
            BlockResultResponse(
                source_block_id=block_rtt.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=None,
                segments=(
                    SegmentTranslationResponse(index=2, translated_text="— Говорю тебе, Гарри."),
                    SegmentTranslationResponse(index=3, translated_text="И чертовски хороший."),
                ),
            ),
        )
    )
    assert dialogue_violation(good_rtt, target_language="ru", unit=unit_rtt, strict_v3=True) is None

    # [T, G, T] across a GLOSSARY_ONLY middle segment in the same unclosed quote.
    parts_tgt = ("‘First,’ he said, ‘second part.", " Easy middle.", " Third part.’")
    unit_tgt, block_tgt = _segmented_unit(
        parts_tgt, (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE)
    )
    bad_tgt = make_response(
        (
            BlockResultResponse(
                source_block_id=block_tgt.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=None,
                segments=(
                    SegmentTranslationResponse(index=1, translated_text="— Первая, — сказал он, вторая часть."),
                    SegmentTranslationResponse(index=3, translated_text="— Третья часть."),
                ),
            ),
        )
    )
    assert dialogue_violation(bad_tgt, target_language="ru", unit=unit_tgt, strict_v3=False) is None
    assert dialogue_violation(bad_tgt, target_language="ru", unit=unit_tgt, strict_v3=True) is not None

    # [T, G, T] across two DIFFERENT quotes is allowed to start the second speech with `— `.
    parts_diff = ("‘First part one.", " First part two.’ ‘Second part one.", " Second part two.’")
    unit_diff, block_diff = _segmented_unit(
        parts_diff, (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE)
    )
    ok_diff = make_response(
        (
            BlockResultResponse(
                source_block_id=block_diff.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=None,
                segments=(
                    SegmentTranslationResponse(index=1, translated_text="— Первая часть."),
                    SegmentTranslationResponse(index=3, translated_text="— Вторая часть."),
                ),
            ),
        )
    )
    assert dialogue_violation(ok_diff, target_language="ru", unit=unit_diff, strict_v3=True) is None

    # Blocks containing `\n` in source_text are not falsely rejected by the segmented check.
    parts_nl = ("He smiled.\n‘First line.\n", "Second line.’")
    unit_nl, block_nl = _segmented_unit(
        parts_nl, (BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE)
    )
    ok_nl = make_response(
        (
            BlockResultResponse(
                source_block_id=block_nl.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=None,
                segments=(
                    SegmentTranslationResponse(index=1, translated_text="Он улыбнулся.\n— Первая строка."),
                    SegmentTranslationResponse(index=2, translated_text="— Вторая строка."),
                ),
            ),
        )
    )
    assert dialogue_violation(ok_nl, target_language="ru", unit=unit_nl, strict_v3=True) is None


@pytest.mark.parametrize(
    ("source_text", "translated_text"),
    [
        pytest.param('Harry walked in. "Hello!"', "Гарри вошёл. — Привет!", id="period-double-quote"),
        pytest.param("Harry walked in. ‘Hello!’", "Гарри вошёл. – Привет!", id="en-dash-british"),
        pytest.param("He blinked… “Wait!”", "Он моргнул… — Подожди!", id="ellipsis-curly-quote"),
        pytest.param("What? 'Stop!'", "Что? — Стой!", id="question-matched-single"),
        pytest.param('It was me. "Hello!"', "Это была я. — Привет!", id="lowercase-single-letter-before-dot"),
        pytest.param('Mr. D. smiled. "Hello!"', "Мистер Д. — Гарри знал его. — Привет!", id="second-match-after-abbrev"),
    ],
)
def test_dialogue_validator_strict_v3_catches_non_leading_inline_dash_with_source_quotes(
    source_text: str, translated_text: str
) -> None:
    """Under strict_v3=True, non-leading inline dialogue dash fires when source has direct speech quotes."""
    assert _check(translated_text, source_text=source_text, strict_v3=False) is None
    assert _check(translated_text, source_text=source_text, strict_v3=True) is not None


@pytest.mark.parametrize(
    ("source_text", "translated_text"),
    [
        pytest.param("Harry's owl blinked. What happened?", "Сова Гарри моргнула. — Что случилось?", id="bare-straight-apostrophe"),
        pytest.param("Harry’s owl blinked. What happened?", "Сова Гарри моргнула. — Что случилось?", id="bare-curly-apostrophe"),
        pytest.param("The boys’ coats fell. What happened?", "Пальто мальчиков упали. — Что случилось?", id="bare-plural-apostrophe"),
        pytest.param("'Tis Harry's owl. What happened?", "Это сова Гарри. — Что случилось?", id="elision-and-apostrophe"),
        pytest.param('Harry walked in. "Hello!"', "Гарри вошёл.\n— Привет!", id="newline-before-dash"),
        pytest.param('Mr. Dursley smiled. "Hi!"', "Мистер Mr. — Гарри вздрогнул.", id="abbrev-mr"),
        pytest.param('Mrs. Dursley smiled. "Hi!"', "Mrs. — Гарри вздрогнул.", id="abbrev-mrs"),
        pytest.param('Ms. Dursley smiled. "Hi!"', "Ms. — Гарри вздрогнул.", id="abbrev-ms"),
        pytest.param('Dr. Brown smiled. "Hi!"', "Dr. — Гарри вздрогнул.", id="abbrev-dr"),
        pytest.param('St. Jude was near. "Hi!"', "St. — Гарри вздрогнул.", id="abbrev-st"),
        pytest.param('Prof. McGonagall spoke. "Hi!"', "Prof. — Гарри вздрогнул.", id="abbrev-prof"),
        pytest.param('Etc. "Hi!"', "И т. д. — Гарри вздрогнул.", id="abbrev-td"),
        pytest.param('Etc. "Hi!"', "И т. п. — Гарри вздрогнул.", id="abbrev-tp"),
        pytest.param('That is. "Hi!"', "Т. е. — Гарри вздрогнул.", id="abbrev-te"),
        pytest.param('AD. "Hi!"', "До н. э. — Гарри вздрогнул.", id="abbrev-ne"),
        pytest.param('Year 1991. "Hi!"', "В 1991 г. — Гарри вздрогнул.", id="abbrev-g"),
        pytest.param('Saint. "Hi!"', "Св. — Георгий победил.", id="abbrev-sv"),
        pytest.param('Others. "Hi!"', "И др. — Гарри вздрогнул.", id="abbrev-dr-ru"),
        pytest.param('Example. "Hi!"', "См. пр. — Гарри вздрогнул.", id="abbrev-pr"),
        pytest.param('Page. "Hi!"', "На стр. — Гарри вздрогнул.", id="abbrev-str"),
        pytest.param('Chapter. "Hi!"', "В гл. — Гарри вздрогнул.", id="abbrev-gl"),
        pytest.param('Mr. J. K. spoke. "Hi!"', "Дж. К. — Гарри вздрогнул.", id="single-capital-initial-ru"),
        pytest.param('J. K. spoke. "Hi!"', "J. — Гарри вздрогнул.", id="single-capital-initial-en"),
    ],
)
def test_dialogue_validator_strict_v3_allows_non_quote_prose_and_abbreviations(
    source_text: str, translated_text: str
) -> None:
    """Under strict_v3=True, bare apostrophes, leading-dash lines, and English/Russian abbreviations pass."""
    assert _check(translated_text, source_text=source_text, strict_v3=True) is None


def test_dialogue_validator_strict_v3_checks_inline_dash_per_segment_without_joining_across_gaps() -> None:
    """Segmented [T, G, T] / [T, R, T] narration followed by a dialogue segment is not falsely rejected."""
    parts = ("Harry walked in.", " The giant smiled.", ' "Hello!" he said.')
    for middle_mode in (BlockTreatment.GLOSSARY_ONLY, BlockTreatment.READ_AS_IS):
        unit, block = _segmented_unit(
            parts, (BlockTreatment.TRANSLATE, middle_mode, BlockTreatment.TRANSLATE)
        )
        ok_payload = make_response(
            (
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text=None,
                    segments=(
                        SegmentTranslationResponse(index=1, translated_text="Он вошёл."),
                        SegmentTranslationResponse(index=3, translated_text="— Привет! — сказал он."),
                    ),
                ),
            )
        )
        assert dialogue_violation(ok_payload, target_language="ru", unit=unit, strict_v3=True) is None

        bad_payload = make_response(
            (
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text=None,
                    segments=(
                        SegmentTranslationResponse(index=1, translated_text="Он вошёл."),
                        SegmentTranslationResponse(index=3, translated_text="Он улыбнулся. — Привет!"),
                    ),
                ),
            )
        )
        assert dialogue_violation(bad_payload, target_language="ru", unit=unit, strict_v3=True) is not None


def test_dialogue_validator_allows_embedded_quote_in_narrative_and_rejects_line_initial_guillemet() -> None:
    """WP4: embedded `«…»` with author speech/dash inside mixed narrative passes strict_v3, line-initial fails."""
    b35_source = (
        "“We were on a mountain road…” Only this wasn’t a mountain road, "
        "and the trees weren’t even gray. “A dead forest,” Dad had said, pointing. “It happens.”"
    )
    b35_single_leading_dash = (
        "— Мы ехали по горной дороге… — сказала она. "
        "Но это была не горная дорога, и деревья даже не были серыми. "
        "«Мёртвый лес, — сказал папа, показывая рукой. — Так бывает.»"
    )
    b35_single_narrative_line = (
        "«Мы ехали по горной дороге…» "
        "Но это была не горная дорога, и деревья даже не были серыми. "
        "«Мёртвый лес, — сказал папа, показывая рукой. — Так бывает.»"
    )
    b35_two_line = (
        "— Мы ехали по горной дороге…\n"
        "Но это была не горная дорога, и деревья даже не были серыми. "
        "«Мёртвый лес, — сказал папа, показывая рукой. — Так бывает.»"
    )

    assert _check(b35_single_leading_dash, source_text=b35_source, strict_v3=True) is None
    assert _check(b35_single_narrative_line, source_text=b35_source, strict_v3=True) is None
    assert _check(b35_two_line, source_text=b35_source, strict_v3=True) is None

    # British single quotes with contractions in source also work universally.
    b35_british_source = (
        "‘We were on a mountain road…’ Only this wasn’t a mountain road, "
        "and the trees weren’t even gray. ‘A dead forest,’ Dad had said, pointing. ‘It happens.’"
    )
    assert _check(b35_two_line, source_text=b35_british_source, strict_v3=True) is None

    # Line-initial spoken dialogue inside `«…»` is still rejected even with multi-quote source.
    assert _check("«Привет, — сказал он.»", source_text=b35_source, strict_v3=True) is not None
    assert _check("   «Привет, — сказал он.»", source_text=b35_source, strict_v3=True) is not None
    assert (
        _check(
            "— Мы ехали по горной дороге…\n«Мёртвый лес, — сказал папа, показывая рукой. — Так бывает.»",
            source_text=b35_source,
            strict_v3=True,
        )
        is not None
    )

    # Without >= 2 author-separated quotes in source (or without source), embedded author speech is rejected.
    assert (
        _check(
            "Он вошёл. «Привет, — сказал он.»",
            source_text='He walked in. "Hello," he said.',
            strict_v3=True,
        )
        is not None
    )
    assert (
        _check(
            "Он вспомнил. «Привет, — сказал он. — Пока!»",
            source_text='"Hi!" "Bye!"',
            strict_v3=True,
        )
        is not None
    )
    assert _check(b35_single_leading_dash, pass_unit=False, strict_v3=True) is not None

    # Inline dialogue dash outside the embedded `«…»` span is still rejected under strict_v3.
    assert (
        _check(
            "Но это была не горная дорога. — Так бывает.",
            source_text=b35_source,
            strict_v3=True,
        )
        is not None
    )
    assert (
        _check(
            "Но это была не горная дорога. — Пошли! «Мёртвый лес, — сказал папа, показывая рукой. — Так бывает.»",
            source_text=b35_source,
            strict_v3=True,
        )
        is not None
    )


def test_dialogue_validator_allows_ollivander_1_line_and_3_line_and_rejects_2_line_inline_dash() -> None:
    """WP4: speech + post-speech authorial sentence + speech passes in 1-line and 3-line forms under strict_v3."""
    ollivander_source = (
        "‘Well, now – Mr Potter. Let me see.’ "
        "He pulled a long tape measure with silver markings out of his pocket. "
        "‘Which is your wand arm?’"
    )
    one_line = (
        "— Что ж, мистер Поттер. Посмотрим. "
        "— Он вынул из кармана длинную рулетку с серебряными делениями. "
        "— Какой рукой вы держите палочку?"
    )
    three_line = (
        "— Что ж, мистер Поттер. Посмотрим.\n"
        "Он вынул из кармана длинную рулетку с серебряными делениями.\n"
        "— Какой рукой вы держите палочку?"
    )
    two_line_bad = (
        "— Что ж, мистер Поттер. Посмотрим.\n"
        "Он вынул из кармана длинную рулетку. — Какой рукой вы держите палочку?"
    )

    assert _check(one_line, source_text=ollivander_source, strict_v3=True) is not None
    assert _check(three_line, source_text=ollivander_source, strict_v3=True) is None
    assert _check(two_line_bad, source_text=ollivander_source, strict_v3=True) is not None


def test_wp6_post_quote_narrative_dash_rejected_and_newline_allowed() -> None:
    """WP6: rejects dash before capitalized post-quote authorial sentence; allows newline & legitimate 2-speech lines."""
    bad_cases = (
        (
            "‘Good boy, Dudley!’ He ruffled Dudley’s hair.",
            "— Молодчина, Дадли! — Он взъерошил Дадли волосы.",
        ),
        (
            "‘Stop it,’ he said. ‘He might be sick.’ Then he ran out.",
            "— Прекрати, — сказал он. — Его может стошнить. — Потом он выбежал.",
        ),
        (
            "‘Letter-bombs?’ He chuckled at his own joke.",
            "— Письма-бомбы? — Он хихикнул над собственной шуткой.",
        ),
        (
            "‘Hello,’ he said. Then he ran.",
            "— Привет, — сказал он. — Потом он убежал.",
        ),
        (
            "‘Hello!’ he cried. Then he ran.",
            "— Привет! — крикнул он. — Потом он убежал.",
        ),
        (
            "‘Hello,’ he said. He didn’t move.",
            "— Привет, — сказал он. — Он не двинулся.",
        ),
        (
            "‘Hello,’ Harry said. He ruffled Dudley’s hair.",
            "— Привет, — сказал Гарри. — Он взъерошил Дадли волосы.",
        ),
    )
    for src, bad_tr in bad_cases:
        assert _check(bad_tr, source_text=src, strict_v3=True) is not None, f"missed: {bad_tr}"

    good_cases = (
        (
            "‘Good boy, Dudley!’ He ruffled Dudley’s hair.",
            "— Молодчина, Дадли!\nОн взъерошил Дадли волосы.",
        ),
        (
            "‘Hello,’ he said. Then he ran.",
            "— Привет, — сказал он.\nПотом он убежал.",
        ),
        (
            "‘Hello,’ Harry said. He didn’t move.",
            "— Привет, — сказал Гарри.\nОн не двинулся.",
        ),
        (
            "‘Look at that!’ he yelled. ‘Look!’ Aunt Petunia gasped.",
            "— Посмотри на это! — крикнул он. — Посмотри! — ахнула тётя Петуния.",
        ),
        (
            "‘First,’ he said. ‘Second.’",
            "— Первая, — сказал он. — Вторая.",
        ),
    )
    for src, good_tr in good_cases:
        assert _check(good_tr, source_text=src, strict_v3=True) is None, f"false positive: {good_tr}"


def test_mr_q2_contiguous_translate_segment_seam_catches_glued_narration_and_allows_inline_dash() -> None:
    """MR Q2: catches glued post-quote narration (fe908f49), allows `— … . — Автор. — …` and [T, G, T]."""
    t, g, r = BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY, BlockTreatment.READ_AS_IS

    def _run(parts: tuple[str, ...], modes: tuple[BlockTreatment, ...], trs: tuple[str, ...], *, strict_v3: bool = True) -> str | None:
        unit, block = _segmented_unit(parts, modes)
        segments = tuple(
            SegmentTranslationResponse(index=idx, translated_text=text)
            for idx, (mode, text) in enumerate(zip(modes, trs, strict=True), start=1)
            if mode is BlockTreatment.TRANSLATE
        )
        payload = make_response(
            (
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=strongest_treatment(modes),
                    translated_text=None,
                    segments=segments,
                ),
            )
        )
        return dialogue_violation(payload, target_language="ru", unit=unit, strict_v3=strict_v3)

    # 1) 4-segment fe908f49: glued narration fails strict_v3; dashed & lowercase inline forms pass.
    parts_4 = (
        "‘Nah – can’t spell it.",
        " All right – Voldemort.’",
        " Hagrid shuddered.",
        " ‘Don’ make me say it again.’",
    )
    assert (
        _run(
            parts_4,
            (t, t, t, t),
            (
                "— Не-а, не знаю, как пишется.",
                "Ладно — <i>Волдеморт</i>.",
                "Хагрид вздрогнул.",
                "— Не заставляй меня повторять это снова.",
            ),
        )
        is not None
    )
    assert (
        _run(
            parts_4,
            (t, t, t, t),
            (
                "— Не-а, не знаю, как пишется.",
                "Ладно — <i>Волдеморт</i>.",
                "— Хагрид вздрогнул.",
                "— Не заставляй меня повторять это снова.",
            ),
        )
        is None
    )
    assert (
        _run(
            parts_4,
            (t, t, t, t),
            (
                "— Не-а, не знаю, как пишется.",
                "Ладно — <i>Волдеморт</i>.",
                "— вздрогнул Хагрид.",
                "— Не заставляй меня повторять это снова.",
            ),
        )
        is None
    )

    # 2) 3-segment fe908f49: glued narration fails; dashed inline form passes without a retry loop.
    parts_3 = (
        "‘All right – Voldemort.’",
        " Hagrid shuddered.",
        " ‘Don’ make me say it again.’",
    )
    assert (
        _run(
            parts_3,
            (t, t, t),
            ("— Ладно — <i>Волдеморт</i>.", "Хагрид вздрогнул.", "— Не заставляй меня повторять это снова."),
        )
        is not None
    )
    assert (
        _run(
            parts_3,
            (t, t, t),
            ("— Ладно — <i>Волдеморт</i>.", "— Хагрид вздрогнул.", "— Не заставляй меня повторять это снова."),
        )
        is None
    )

    # 3) 2-segment seam where closed speech + narration precede a resumed-speech segment:
    #    glued narration and newline-into-dash are rejected, while inline `— Автор.` passes without retry trap.
    parts_2 = (
        "‘All right – Voldemort.’ Hagrid shuddered.",
        " ‘Don’ make me say it again.’",
    )
    assert (
        _run(
            parts_2,
            (t, t),
            ("— Ладно — <i>Волдеморт</i>. Хагрид вздрогнул.", "— Не заставляй меня повторять это снова."),
        )
        is not None
    )
    assert (
        _run(
            parts_2,
            (t, t),
            ("— Ладно — <i>Волдеморт</i>.\nХагрид вздрогнул.", "— Не заставляй меня повторять это снова."),
        )
        is not None
    )
    assert (
        _run(
            parts_2,
            (t, t),
            ("— Ладно — <i>Волдеморт</i>. — Хагрид вздрогнул.", "— Не заставляй меня повторять это снова."),
        )
        is None
    )
    assert (
        _run(
            parts_2,
            (t, t),
            ("— Ладно — <i>Волдеморт</i>, — вздрогнул Хагрид.", "— Не заставляй меня повторять это снова."),
        )
        is None
    )
    # Without resumed speech in segment 2, inline dash before post-quote narration is still rejected.
    parts_2_no_resume = (
        "‘All right – Voldemort.’ Hagrid shuddered.",
        " The room fell silent.",
    )
    assert (
        _run(
            parts_2_no_resume,
            (t, t),
            ("— Ладно — <i>Волдеморт</i>. — Хагрид вздрогнул.", "В комнате стало тихо."),
        )
        is not None
    )
    assert (
        _run(
            parts_2_no_resume,
            (t, t),
            ("— Ладно — <i>Волдеморт</i>.\nХагрид вздрогнул.", "В комнате стало тихо."),
        )
        is None
    )

    # 4) Must NOT join across G/R gaps ([T, G, T] and [T, R, T] pass).
    assert _run(parts_3, (t, g, t), ("— Ладно — Волдеморт.", "", "— Не заставляй…")) is None
    assert _run(parts_3, (t, r, t), ("— Ладно — Волдеморт.", "", "— Не заставляй…")) is None

    # 5) Multi-sentence unbroken speech followed by a second speech (no narration in source) passes.
    parts_no_narr = ("‘Wait here.", " Don’t move.’", " ‘Okay!’")
    assert _run(parts_no_narr, (t, t, t), ("— Жди здесь.", "Не двигайся.", "— Ладно!")) is None

    # 6) Trailing post-quote dash without resumed speech is still rejected.
    parts_trailing = ("‘Good boy, Dudley!’", " He ruffled Dudley’s hair.")
    assert (
        _run(
            parts_trailing,
            (t, t),
            ("— Молодчина, Дадли!", "— Он взъерошил Дадли волосы."),
        )
        is not None
    )


def _verse_unit_and_payload(
    source_lines: tuple[str, ...],
    translated_lines: tuple[str, ...],
    *,
    block_type: BlockType = BlockType.PARAGRAPH,
) -> tuple[TranslationUnit, tuple[DocumentBlock, ...], TranslationResultResponse]:
    blocks = tuple(
        make_block(order=idx, text=line, type=block_type)
        for idx, line in enumerate(source_lines)
    )
    unit = make_unit(blocks)
    payload = make_response(
        tuple(
            make_block_result(block, translated_text=tr)
            for block, tr in zip(blocks, translated_lines, strict=True)
        )
    )
    return unit, blocks, payload


def test_mr_q3_verse_stanza_cross_block_guillemet_pairing_without_deadlock() -> None:
    """MR Q3: multi-block PARAGRAPH/QUOTE verse stanzas accept paired `«`..`»` and reject missing/extra quotes."""
    source_stanza = (
        "‘Oh, you may not think I’m pretty,",
        "But don’t judge on what you see,",
        "I’ll eat myself if you can find",
        "For I’m a Thinking Cap!’",
    )
    valid_tr = (
        "«О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "Ведь я — Волшебная Шляпа!»",
    )
    missing_close_tr = (
        "«О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "Ведь я — Волшебная Шляпа!",
    )
    extra_close_tr = (
        "О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "Ведь я — Волшебная Шляпа!»",
    )
    reversed_tr = (
        "О, пусть на вид я некрасива»",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "«Ведь я — Волшебная Шляпа!",
    )
    unquoted_tr = (
        "О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "Ведь я — Волшебная Шляпа!",
    )

    for block_type in (BlockType.PARAGRAPH, BlockType.QUOTE):
        unit, _blocks, ok_payload = _verse_unit_and_payload(
            source_stanza, valid_tr, block_type=block_type
        )
        assert dialogue_violation(ok_payload, target_language="ru", unit=unit) is None
        assert (
            verse_stanza_dialogue_violation(ok_payload, target_language="ru", unit=unit)
            is None
        )
        # Single-block calls from per-block loops must NOT deadlock on opening `«` or closing `»`.
        for block_res in ok_payload.blocks:
            single = replace(ok_payload, blocks=(block_res,))
            assert dialogue_violation(single, target_language="ru", unit=unit) is None

        # Plain verse translation without guillemets is also valid.
        _, _, plain_payload = _verse_unit_and_payload(
            source_stanza, unquoted_tr, block_type=block_type
        )
        assert dialogue_violation(plain_payload, target_language="ru", unit=unit) is None

        # Missing `»`, orphan `»`, and reversed `»...«` are rejected.
        for bad_tr in (missing_close_tr, extra_close_tr, reversed_tr):
            _, _, bad_payload = _verse_unit_and_payload(
                source_stanza, bad_tr, block_type=block_type
            )
            violation = dialogue_violation(bad_payload, target_language="ru", unit=unit)
            assert violation is not None, (block_type, bad_tr)
            assert "кавычек « и »" in violation

    # 2-line quoted couplet also balances across blocks and catches missing `»`.
    couplet_src = (
        "‘Sunshine, daisies, butter mellow,",
        "Turn this stupid, fat rat yellow.’",
    )
    couplet_unit, _, couplet_ok = _verse_unit_and_payload(
        couplet_src,
        ("«Солнце, ромашки, масло мягкое,", "Преврати эту глупую крысу в жёлтую!»"),
    )
    assert dialogue_violation(couplet_ok, target_language="ru", unit=couplet_unit) is None
    _, _, couplet_bad = _verse_unit_and_payload(
        couplet_src,
        ("«Солнце, ромашки, масло мягкое,", "Преврати эту глупую крысу в жёлтую!"),
    )
    assert dialogue_violation(couplet_bad, target_language="ru", unit=couplet_unit) is not None

    # Other dialogue rules (e.g. `— «` hybrid) still apply inside verse stanza runs.
    hybrid_tr = (
        "— «О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "Ведь я — Волшебная Шляпа!»",
    )
    unit, _, hybrid_payload = _verse_unit_and_payload(source_stanza, hybrid_tr)
    assert dialogue_violation(hybrid_payload, target_language="ru", unit=unit) is not None


def test_mr_q3_verse_stanza_unit_split_opens_in_unit_and_closes_inherited() -> None:
    """MR Q3: unit-split stanzas allow `net=+1` in Unit 1 and `net=-1` in Unit 2 while blocking invalid balances."""
    # Unit 1: opens `‘` at b1, leaves quote unclosed at b4.
    unit1_src = (
        "‘Oh, you may not think I’m pretty,",
        "But don’t judge on what you see,",
        "I’ll eat myself if you can find",
        "A smarter hat than me.",
    )
    # Allowed in Unit 1: net == +1 (mirrored open), net == 0 (unquoted or closed).
    for ok_tr in (
        ("«О, пусть на вид я некрасива,", "Но не суди по виду,", "Я съем себя, коль ты найдёшь", "Умнее шляпы, чем я."),
        ("О, пусть на вид я некрасива,", "Но не суди по виду,", "Я съем себя, коль ты найдёшь", "Умнее шляпы, чем я."),
        ("«О, пусть на вид я некрасива,", "Но не суди по виду,", "Я съем себя, коль ты найдёшь", "Умнее шляпы, чем я.»"),
    ):
        u1, _, p1 = _verse_unit_and_payload(unit1_src, ok_tr)
        assert dialogue_violation(p1, target_language="ru", unit=u1) is None, ok_tr

    # Rejected in Unit 1: net == +2, net == -1, reversed `»...«`.
    for bad_tr in (
        ("«О, пусть «на вид я некрасива,", "Но не суди по виду,", "Я съем себя, коль ты найдёшь", "Умнее шляпы, чем я."),
        ("О, пусть на вид я некрасива,", "Но не суди по виду,", "Я съем себя, коль ты найдёшь", "Умнее шляпы, чем я.»"),
        ("О, пусть на вид я некрасива»", "Но не суди по виду,", "Я съем себя, коль ты найдёшь", "«Умнее шляпы, чем я."),
    ):
        u1, _, p1 = _verse_unit_and_payload(unit1_src, bad_tr)
        assert dialogue_violation(p1, target_language="ru", unit=u1) is not None, bad_tr

    # Unit 2: inherits open quote from Unit 1, closes `’` on the last line.
    unit2_src = (
        "So put me on and do not fear",
        "What lies ahead in every hall",
        "You’re in safe hands (though I have none)",
        "For I’m a Thinking Cap!’",
    )
    # Allowed in Unit 2: net == -1 (closing inherited quote, with or without inner `«…»`), net == 0 (plain).
    for ok_tr in (
        ("Так надевай меня смелей", "Что ждёт тебя в любом краю", "В надёжных ты руках сейчас", "Ведь я — Волшебная Шляпа!»"),
        ("Так надевай меня смелей", "Зовут меня «волшебный дар»", "В надёжных ты руках сейчас", "Ведь я — Волшебная Шляпа!»"),
        ("Так надевай меня смелей", "Что ждёт тебя в любом краю", "В надёжных ты руках сейчас", "Ведь я — Волшебная Шляпа!"),
    ):
        u2, _, p2 = _verse_unit_and_payload(unit2_src, ok_tr)
        assert dialogue_violation(p2, target_language="ru", unit=u2) is None, ok_tr

    # Rejected in Unit 2: net == +1 (unclosed open), net == -2, reversed `»...«`, `»...»...«`.
    for bad_tr in (
        ("«Так надевай меня смелей", "Что ждёт тебя в любом краю", "В надёжных ты руках сейчас", "Ведь я — Волшебная Шляпа!"),
        ("Так надевай меня смелей»", "Что ждёт тебя в любом краю", "В надёжных ты руках сейчас", "Ведь я — Волшебная Шляпа!»"),
        ("Так надевай меня смелей»", "Что ждёт тебя в любом краю", "В надёжных ты руках сейчас", "«Ведь я — Волшебная Шляпа!"),
        ("Так надевай меня смелей»", "Что ждёт тебя в любом краю»", "В надёжных ты руках сейчас", "«Ведь я — Волшебная Шляпа!"),
    ):
        u2, _, p2 = _verse_unit_and_payload(unit2_src, bad_tr)
        assert dialogue_violation(p2, target_language="ru", unit=u2) is not None, bad_tr


@pytest.mark.parametrize(
    ("open_q", "close_q", "apostrophe"),
    [
        pytest.param("‘", "’", "’", id="british-curly-single"),
        pytest.param("“", "”", "’", id="curly-double-with-curly-apostrophe"),
        pytest.param('"', '"', "'", id="straight-double-with-straight-apostrophe"),
        pytest.param("'", "'", "'", id="straight-single-with-apostrophes-and-elisions"),
    ],
)
def test_mr_q3_verse_source_quote_styles_protect_apostrophes_and_elisions(
    open_q: str, close_q: str, apostrophe: str
) -> None:
    """All English quote styles ignore contractions/elisions (`don't`, `I'm`, `o'clock`, `'em`, `boys'`)."""
    a = apostrophe
    complete_src = (
        f"{open_q}Oh, you may not think I{a}m pretty,",
        f"But don{a}t judge at ten o{a}clock,",
        f"We{a}ll tell {a}em how the boys{a} hats gleam",
        f"For I{a}m a Thinking Cap!{close_q}",
    )
    ok_tr = (
        "«О, пусть на вид я некрасива,",
        "Но не суди в десятый час,",
        "Мы скажем им, как шляпы светят,",
        "Ведь я — Волшебная Шляпа!»",
    )
    missing_close = (*ok_tr[:-1], "Ведь я — Волшебная Шляпа!")
    u_all, _, p_ok = _verse_unit_and_payload(complete_src, ok_tr)
    _, _, p_miss = _verse_unit_and_payload(complete_src, missing_close)
    assert dialogue_violation(p_ok, target_language="ru", unit=u_all) is None
    assert dialogue_violation(p_miss, target_language="ru", unit=u_all) is not None

    # Split Unit 1 (only opening quote + apostrophes/elisions).
    u1_src = (
        f"{open_q}Oh, you may not think I{a}m pretty,",
        f"But don{a}t judge at ten o{a}clock,",
        f"We{a}ll tell {a}em how the boys{a} hats gleam",
        "And never mind the rest.",
    )
    u1, _, p_u1 = _verse_unit_and_payload(u1_src, missing_close)
    assert dialogue_violation(p_u1, target_language="ru", unit=u1) is None

    # Split Unit 2 (apostrophes/elisions + closing quote on last line).
    u2_src = (
        f"So don{a}t you fret at ten o{a}clock",
        f"We{a}ll tell {a}em where the boys{a} hats lie",
        f"You{a}re safe with me right through the night",
        f"For I{a}m a Thinking Cap!{close_q}",
    )
    close_only_tr = (
        "Так не грусти в десятый час,",
        "Мы скажем им, где шляпы ждут,",
        "Ты под защитой этой ночью,",
        "Ведь я — Волшебная Шляпа!»",
    )
    u2, _, p_u2 = _verse_unit_and_payload(u2_src, close_only_tr)
    assert dialogue_violation(p_u2, target_language="ru", unit=u2) is None


def test_mr_q3_verse_repeated_stanza_opener_still_requires_closing_guillemet() -> None:
    """Multi-stanza English poem repeating `‘` at stanza 2 start still catches missing `»` at end."""
    source = (
        "‘Oh, you may not think I’m pretty,",
        "But don’t judge on what you see,",
        "I’ll eat myself if you can find",
        "A smarter hat than me.",
        "‘So put me on and do not fear",
        "What lies ahead in every hall",
        "You’re in safe hands (though I have none)",
        "For I’m a Thinking Cap!’",
    )
    missing_close = (
        "«О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "Умнее шляпы, чем я.",
        "Так надевай меня смелей",
        "Что ждёт тебя в любом краю",
        "В надёжных ты руках сейчас",
        "Ведь я — Волшебная Шляпа!",
    )
    ok_tr = (*missing_close[:-1], "Ведь я — Волшебная Шляпа!»")
    u_ok, _, p_ok = _verse_unit_and_payload(source, ok_tr)
    u_bad, _, p_bad = _verse_unit_and_payload(source, missing_close)
    assert dialogue_violation(p_ok, target_language="ru", unit=u_ok) is None
    assert dialogue_violation(p_bad, target_language="ru", unit=u_bad) is not None


def test_mr_q3_translation_result_validator_enforces_verse_guillemets_end_to_end() -> None:
    """End-to-end through `TranslationResultValidator.validate()`: complete stanza, missing `»`, Unit 1, Unit 2."""
    validator = make_validator()

    def _run_validate(
        unit: TranslationUnit, payload: TranslationResultResponse
    ) -> tuple[object, ...]:
        return validator.validate(
            payload,
            unit=unit,
            target_language=TARGET_LANGUAGE,
            note_id_factory=note_ids(),
            validation_policy="v3",
        )

    complete_src = (
        "‘Oh, you may not think I’m pretty,",
        "But don’t judge on what you see,",
        "I’ll eat myself if you can find",
        "For I’m a Thinking Cap!’",
    )
    valid_tr = (
        "«О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "Ведь я — Волшебная Шляпа!»",
    )
    missing_close_tr = (*valid_tr[:-1], "Ведь я — Волшебная Шляпа!")

    # 1. Valid multi-block verse stanza passes full TranslationResultValidator.validate() without deadlock.
    unit_ok, _, payload_ok = _verse_unit_and_payload(complete_src, valid_tr)
    results = _run_validate(unit_ok, payload_ok)
    assert [r.translated_text for r in results] == list(valid_tr)

    # 2. Missing closing `»` is rejected end-to-end with `dialogue_punctuation` (scope="unit").
    unit_bad, _, payload_bad = _verse_unit_and_payload(complete_src, missing_close_tr)
    with pytest.raises(ResultValidationError) as exc_info:
        _run_validate(unit_bad, payload_bad)
    assert exc_info.value.violation is not None
    assert exc_info.value.violation.rule_code == "dialogue_punctuation"
    assert exc_info.value.violation.scope == "unit"

    # 3. Split Unit 1 (`opens_in_unit`) passes end-to-end.
    unit1_src = (
        "‘Oh, you may not think I’m pretty,",
        "But don’t judge on what you see,",
        "I’ll eat myself if you can find",
        "A smarter hat than me.",
    )
    unit1_tr = (
        "«О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Я съем себя, коль ты найдёшь",
        "Умнее шляпы, чем я.",
    )
    u1, _, p1 = _verse_unit_and_payload(unit1_src, unit1_tr)
    assert len(_run_validate(u1, p1)) == 4

    # 4. Split Unit 2 (`closes_inherited`) passes end-to-end.
    unit2_src = (
        "So put me on and do not fear",
        "What lies ahead in every hall",
        "You’re in safe hands (though I have none)",
        "For I’m a Thinking Cap!’",
    )
    unit2_tr = (
        "Так надевай меня смелей",
        "Что ждёт тебя в любом краю",
        "В надёжных ты руках сейчас",
        "Ведь я — Волшебная Шляпа!»",
    )
    u2, _, p2 = _verse_unit_and_payload(unit2_src, unit2_tr)
    assert len(_run_validate(u2, p2)) == 4

    # 5. historical=True skips dialogue validation (including cross-block verse checks).
    historical_results = validator.validate(
        payload_bad,
        unit=unit_bad,
        target_language=TARGET_LANGUAGE,
        note_id_factory=note_ids(),
        historical=True,
        validation_policy="v3",
    )
    assert len(historical_results) == 4


def test_mr_q3_poem_block_type_stanzas_enforce_guillemets_while_skipping_prose_rules() -> None:
    """BlockType.POEM multi-block stanzas enforce cross-block `«…»` balance while skipping prose rules."""
    validator = make_validator()
    source = (
        "‘Oh, you may not think I’m pretty,",
        "But don’t judge on what you see,",
        "For I’m a Thinking Cap!’",
    )
    # Prose rule (a) `«—` is skipped on BlockType.POEM, while balanced `«…»` passes.
    valid_with_poem_dash = (
        "«— О, пусть на вид я некрасива,",
        "Но не суди по внешнему виду,",
        "Ведь я — Волшебная Шляпа!»",
    )
    missing_close = (*valid_with_poem_dash[:-1], "Ведь я — Волшебная Шляпа!")

    unit_ok, _, payload_ok = _verse_unit_and_payload(
        source, valid_with_poem_dash, block_type=BlockType.POEM
    )
    assert dialogue_violation(payload_ok, target_language="ru", unit=unit_ok) is None
    results = validator.validate(
        payload_ok,
        unit=unit_ok,
        target_language=TARGET_LANGUAGE,
        note_id_factory=note_ids(),
        validation_policy="v3",
    )
    assert len(results) == 3

    unit_bad, _, payload_bad = _verse_unit_and_payload(
        source, missing_close, block_type=BlockType.POEM
    )
    assert dialogue_violation(payload_bad, target_language="ru", unit=unit_bad) is not None
    with pytest.raises(ResultValidationError) as exc_info:
        validator.validate(
            payload_bad,
            unit=unit_bad,
            target_language=TARGET_LANGUAGE,
            note_id_factory=note_ids(),
            validation_policy="v3",
        )
    assert exc_info.value.violation is not None
    assert exc_info.value.violation.rule_code == "dialogue_punctuation"
    assert exc_info.value.violation.scope == "unit"


def test_mr_q3_repeated_stanza_openers_in_multiline_blocks_and_final_single_line() -> None:
    """Repeated line-leading openers across multiline stanzas or a 1-line final block still catch missing `»`."""
    # 1. Two multiline blocks where stanza 2 repeats `‘` and closes `’`.
    two_multiline_src = (
        "‘Oh, you may not think I’m pretty,\n"
        "But don’t judge on what you see,\n"
        "I’ll eat myself if you can find\n"
        "A smarter hat than me.",
        "‘So put me on and do not fear\n"
        "What lies ahead in every hall\n"
        "You’re in safe hands (though I have none)\n"
        "For I’m a Thinking Cap!’",
    )
    two_multiline_ok = (
        "«О, пусть на вид я некрасива,\n"
        "Но не суди по внешнему виду,\n"
        "Я съем себя, коль ты найдёшь\n"
        "Умнее шляпы, чем я.",
        "Так надевай меня смелей\n"
        "Что ждёт тебя в любом краю\n"
        "В надёжных ты руках сейчас\n"
        "Ведь я — Волшебная Шляпа!»",
    )
    two_multiline_bad = (
        two_multiline_ok[0],
        two_multiline_ok[1].removesuffix("»"),
    )
    u_ok, b_ok, p_ok = _verse_unit_and_payload(two_multiline_src, two_multiline_ok)
    _, _, p_bad = _verse_unit_and_payload(two_multiline_src, two_multiline_bad)
    assert len(detect_verse_stanza_runs(b_ok)) == 1
    assert _verse_source_quote_state(two_multiline_src) == (False, False)
    assert dialogue_violation(p_ok, target_language="ru", unit=u_ok) is None
    assert dialogue_violation(p_bad, target_language="ru", unit=u_ok) is not None

    # 2. Single multiline block containing 2 stanzas with repeated `‘`.
    single_multiline_src = (
        "‘Oh, you may not think I’m pretty,\n"
        "A smarter hat than me.\n"
        "‘So put me on and do not fear\n"
        "For I’m a Thinking Cap!’",
    )
    single_multiline_ok = (
        "«О, пусть на вид я некрасива,\n"
        "Умнее шляпы, чем я.\n"
        "Так надевай меня смелей\n"
        "Ведь я — Волшебная Шляпа!»",
    )
    single_multiline_bad = (single_multiline_ok[0].removesuffix("»"),)
    u1_ok, b1_ok, p1_ok = _verse_unit_and_payload(single_multiline_src, single_multiline_ok)
    _, _, p1_bad = _verse_unit_and_payload(single_multiline_src, single_multiline_bad)
    assert len(detect_verse_stanza_runs(b1_ok)) == 1
    assert _verse_source_quote_state(single_multiline_src) == (False, False)
    assert dialogue_violation(p1_ok, target_language="ru", unit=u1_ok) is None
    assert dialogue_violation(p1_bad, target_language="ru", unit=u1_ok) is not None

    # 3. Multi-block stanza with a 1-line final refrain block repeating `‘` and closing `’`.
    refrain_src = (
        "‘Oh, you may not think I’m pretty,",
        "But don’t judge on what you see,",
        "A smarter hat than me.",
        "‘Thinking Cap!’",
    )
    refrain_ok = (
        "«О, пусть на вид я некрасива,",
        "Но не суди по виду,",
        "Умнее шляпы, чем я.",
        "Волшебная Шляпа!»",
    )
    refrain_bad = (*refrain_ok[:-1], "Волшебная Шляпа!")
    ur_ok, br_ok, pr_ok = _verse_unit_and_payload(
        refrain_src, refrain_ok, block_type=BlockType.POEM
    )
    _, _, pr_bad = _verse_unit_and_payload(
        refrain_src, refrain_bad, block_type=BlockType.POEM
    )
    assert len(detect_verse_stanza_runs(br_ok)) == 1
    assert _verse_source_quote_state(refrain_src) == (False, False)
    assert dialogue_violation(pr_ok, target_language="ru", unit=ur_ok) is None
    assert dialogue_violation(pr_bad, target_language="ru", unit=ur_ok) is not None

    # 4. True nested single quote at line start (`‘He said,\n‘Go!’ and left.’`) keeps depth == 2 -> 1 -> 0.
    nested_src = (
        "‘He sang aloud beside the door,",
        "‘Go!’ and vanished in the dark,",
        "Beyond the silent hill.’",
    )
    nested_ok = (
        "«Он спел у каменных дверей:",
        "«Иди!» — и скрылся в темноте",
        "За тихим склоном гор.»",
    )
    nested_bad = (*nested_ok[:-1], "За тихим склоном гор.")
    un_ok, bn_ok, pn_ok = _verse_unit_and_payload(
        nested_src, nested_ok, block_type=BlockType.POEM
    )
    _, _, pn_bad = _verse_unit_and_payload(
        nested_src, nested_bad, block_type=BlockType.POEM
    )
    assert len(detect_verse_stanza_runs(bn_ok)) == 1
    assert _verse_source_quote_state(nested_src) == (False, False)
    assert dialogue_violation(pn_ok, target_language="ru", unit=un_ok) is None
    assert dialogue_violation(pn_bad, target_language="ru", unit=un_ok) is not None


def test_mr_q3_apostrophes_elisions_and_nested_straight_quotes_do_not_leak_state() -> None:
    """Possessives (`boys’\\nHats`, `wizards’,`), `’n’`, `“‘Tis...”`, `'neath/'fore/'round`, and `'\"Stop!\"...'`."""
    # 1. `boys’\nHats` inside `“...”` and `boys'\nHats` inside `"..."` must NOT set `closes_inherited=True`.
    for open_q, close_q, apos in (("“", "”", "’"), ('"', '"', "'")):
        src = (
            f"{open_q}Along the silent corridor",
            f"We saw the boys{apos}",
            "Hats gleaming in the night,",
            f"And marched into the hall.{close_q}",
        )
        stray_close = (
            "Вдоль тихих тёмных стен",
            "Мы видели их шляпы",
            "В сиянии ночном,",
            "И вышли в главный зал.»",
        )
        u, blocks, p_stray = _verse_unit_and_payload(src, stray_close)
        assert len(detect_verse_stanza_runs(blocks)) == 1, src
        assert _verse_source_quote_state(src) == (False, False), src
        assert dialogue_violation(p_stray, target_language="ru", unit=u) is not None

    # 2. `wizards’,` and `rock ’n’ roll` in unquoted verse must NOT set `closes_inherited=True`.
    for src in (
        (
            "The wizards’,",
            "Who guarded ancient stone,",
            "Kept watch through all the night.",
        ),
        (
            "They sang of rock ’n’ roll",
            "Beneath the silver moon,",
            "Until the morning broke.",
        ),
    ):
        stray_close = (
            "О старой песне звёзд",
            "Под серебром луны,",
            "До самого утра.»",
        )
        u, blocks, p_stray = _verse_unit_and_payload(src, stray_close)
        assert len(detect_verse_stanza_runs(blocks)) == 1, src
        assert _verse_source_quote_state(src) == (False, False), src
        assert dialogue_violation(p_stray, target_language="ru", unit=u) is not None, src

    # 3. `“‘Tis...”` and poetic elisions (`'neath`, `'fore`, `'round`) must NOT set `opens_in_unit=True`.
    for src in (
        (
            "“‘Tis the season to be bold,",
            "And march across the moor,",
            "Until the winter fades!”",
        ),
        (
            "We wandered ’neath the willow tree,",
            "And paused 'fore dawn had come,",
            "While shadows gathered 'round the hill.",
        ),
        (
            "We wandered 'neath the willow tree,",
            "And paused 'fore dawn had come,",
            "While shadows gathered 'round the hill.",
        ),
    ):
        unclosed_open = (
            "«Бродили мы под ивой старой,",
            "Остановились до рассвета,",
            "Пока сгущались тени там.",
        )
        u, blocks, p_open = _verse_unit_and_payload(src, unclosed_open)
        assert len(detect_verse_stanza_runs(blocks)) == 1, src
        assert _verse_source_quote_state(src) == (False, False), src
        assert dialogue_violation(p_open, target_language="ru", unit=u) is not None, src

    # 4. Nested `'"Stop!"...'` — complete stanza catches missing `»`, Unit 1 allows `net == +1`.
    nested_complete = (
        '\'"Stop!" he sang into the dark,',
        "And marched across the silent hall,",
        "Until the echo died away.'",
    )
    nested_ok_tr = (
        "«„Стой!“ — пропел он в темноту,",
        "Прошёл сквозь тихий зал,",
        "Пока не стихло эхо там.»",
    )
    nested_miss_tr = (*nested_ok_tr[:-1], "Пока не стихло эхо там.")
    uc, bc, pc_ok = _verse_unit_and_payload(
        nested_complete, nested_ok_tr, block_type=BlockType.POEM
    )
    _, _, pc_miss = _verse_unit_and_payload(
        nested_complete, nested_miss_tr, block_type=BlockType.POEM
    )
    assert len(detect_verse_stanza_runs(bc)) == 1
    assert _verse_source_quote_state(nested_complete) == (False, False)
    assert dialogue_violation(pc_ok, target_language="ru", unit=uc) is None
    assert dialogue_violation(pc_miss, target_language="ru", unit=uc) is not None

    nested_unit1 = (
        '\'"Stop!" he sang into the dark,',
        "And marched across the silent hall,",
        "Until the echo died away.",
    )
    uu1, bu1, pu1 = _verse_unit_and_payload(
        nested_unit1, nested_miss_tr, block_type=BlockType.POEM
    )
    assert len(detect_verse_stanza_runs(bu1)) == 1
    assert _verse_source_quote_state(nested_unit1) == (True, False)
    assert dialogue_violation(pu1, target_language="ru", unit=uu1) is None

    # 5. Double quote wrapping single quote `"'Hello!'..."` (Unit 1 and complete).
    dbl_single_unit1 = (
        "\"'Hello!' he sang into the dark,",
        "And marched across the silent hall,",
        "Until the echo died away.",
    )
    uds, bds, pds = _verse_unit_and_payload(
        dbl_single_unit1, nested_miss_tr, block_type=BlockType.POEM
    )
    assert len(detect_verse_stanza_runs(bds)) == 1
    assert _verse_source_quote_state(dbl_single_unit1) == (True, False)
    assert dialogue_violation(pds, target_language="ru", unit=uds) is None


def test_mr_q3_mixed_read_as_is_stanza_and_middle_slice_closes_and_opens() -> None:
    """Mixed stanza with a READ_AS_IS block and middle slice (`closes_inherited` + `opens_in_unit`) work cleanly."""
    # 1. Mixed stanza with a middle READ_AS_IS block.
    blocks = (
        make_block(order=0, text="‘Oh, you may not think I’m pretty,"),
        make_block(order=1, text="A simple line to read,"),
        make_block(order=2, text="I’ll eat myself if you can find"),
        make_block(order=3, text="For I’m a Thinking Cap!’"),
    )
    unit = make_unit(
        blocks,
        treatments=(
            BlockTreatment.TRANSLATE,
            BlockTreatment.READ_AS_IS,
            BlockTreatment.TRANSLATE,
            BlockTreatment.TRANSLATE,
        ),
    )
    ok_payload = make_response(
        (
            make_block_result(blocks[0], translated_text="«О, пусть на вид я некрасива,"),
            make_block_result(
                blocks[1], treatment=BlockTreatment.READ_AS_IS, translated_text=None
            ),
            make_block_result(blocks[2], translated_text="Я съем себя, коль ты найдёшь"),
            make_block_result(blocks[3], translated_text="Ведь я — Волшебная Шляпа!»"),
        )
    )
    bad_payload = make_response(
        (
            *ok_payload.blocks[:-1],
            make_block_result(blocks[3], translated_text="Ведь я — Волшебная Шляпа!"),
        )
    )
    assert dialogue_violation(ok_payload, target_language="ru", unit=unit) is None
    assert dialogue_violation(bad_payload, target_language="ru", unit=unit) is not None

    # 2. Middle slice closing an inherited quote and opening a new unclosed quote (`closes_inherited` + `opens_in_unit`).
    middle_src = (
        "Thus ended our first ancient song",
        "Beneath the silver moon!’",
        "‘Now listen to the second tale",
        "Of shadows on the hill.",
    )
    # Valid: closes inherited `»` and opens new `«` (`net == 0`, `min_depth == -1`).
    middle_ok = (
        "Так кончилась седая песнь",
        "Под серебром луны!»",
        "«Теперь послушай новый сказ",
        "Про тени на холме.",
    )
    # Invalid: two unmatched closing `»` (`min_depth == -2`).
    middle_bad = (
        "Так кончилась седая песнь»",
        "Под серебром луны!»",
        "«Теперь послушай новый сказ",
        "Про тени на холме.",
    )
    um, _, pm_ok = _verse_unit_and_payload(middle_src, middle_ok)
    _, _, pm_bad = _verse_unit_and_payload(middle_src, middle_bad)
    assert dialogue_violation(pm_ok, target_language="ru", unit=um) is None
    assert dialogue_violation(pm_bad, target_language="ru", unit=um) is not None



