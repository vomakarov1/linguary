"""Reading units projected from one block's display parts."""

from __future__ import annotations

import pytest

from linguary.application.layout.notes import LayoutNote
from linguary.application.layout.units import LayoutUnit, NumberedNote, block_units
from linguary.domain import (
    BlockProcessingResult,
    BlockSegment,
    BlockTreatment,
    BlockType,
    DocumentBlock,
    SourceReference,
)
from linguary.domain.treatment import strongest_treatment


def _block(
    text: str,
    segments: tuple[BlockSegment, ...] = (),
    *,
    block_type: BlockType = BlockType.PARAGRAPH,
) -> DocumentBlock:
    """A block whose only varying input is text, segments, and type."""
    return DocumentBlock.create(
        document_id="book-1",
        section_id="section-1",
        type=block_type,
        order=0,
        text=text,
        source_reference=SourceReference(
            resource_path="chapter.xhtml",
            structural_path="/body/p[1]",
        ),
        segments=segments,
    )


def _spans(*lengths: int) -> tuple[str, tuple[BlockSegment, ...]]:
    """Contiguous spans of the given lengths."""
    segments: list[BlockSegment] = []
    offset = 0
    for index, length in enumerate(lengths):
        segments.append(BlockSegment(offset, offset + length, index))
        offset += length
    return "a" * offset, tuple(segments)


def _note(marker_end: int | None, body: str) -> LayoutNote:
    """A note whose only varying input is the marker and the body."""
    return LayoutNote(
        labels=(),
        term=None,
        ipa=None,
        variant=None,
        body=(body,),
        marker_end=marker_end,
        origin="language_note",
        difficulty_kinds=(),
    )


def _speaker_note(name: str) -> NumberedNote:
    """The unnumbered note used when a speaker has no translation."""
    return NumberedNote(
        None,
        LayoutNote(
            labels=(),
            term=None,
            ipa=None,
            variant=None,
            body=(f"Говорит {name}",),
            marker_end=None,
            origin="speaker",
            difficulty_kinds=(),
        ),
    )


def _result(
    block: DocumentBlock,
    treatments: tuple[BlockTreatment, ...],
    translations: tuple[str | None, ...],
) -> BlockProcessingResult:
    """A result whose block translation is the join of its segment translations."""
    pieces = [text for text in translations if text and text.strip()]
    translated = " ".join(pieces) if pieces else None
    return BlockProcessingResult(
        block.id,
        strongest_treatment(treatments),
        translated_text=translated,
        segment_treatments=treatments,
        segment_translations=translations,
    )


def test_split_block_marks_continuation_and_end() -> None:
    """One part ends the paragraph. Later parts continue, and only the last ends it."""
    text, segments = _spans(10, 10, 10, 10)
    block = _block(text, segments)
    snapshot = (block.id, block.text, block.segments)

    units = block_units(
        block,
        None,
        (
            BlockTreatment.TRANSLATE,
            BlockTreatment.TRANSLATE,
            BlockTreatment.READ_AS_IS,
            BlockTreatment.GLOSSARY_ONLY,
        ),
        (),
        {},
    )

    assert units == (
        LayoutUnit(block.id, 0, 20, None, None, (), False, False, False),
        LayoutUnit(block.id, 20, 30, None, None, (), True, False, False),
        LayoutUnit(block.id, 30, 40, None, None, (), True, True, False),
    )
    assert (block.id, block.text, block.segments) == snapshot

    whole = _block("Hello.")
    assert block_units(whole, None, (None,), (), {}) == (
        LayoutUnit(whole.id, 0, len(whole.text), None, None, (), False, True, False),
    )
    with pytest.raises(ValueError, match="число режимов 0 не совпадает с числом сегментов 1"):
        block_units(whole, None, (), (), {})


def test_translation_only_under_translated_part() -> None:
    """A part joins its own translated segments and does not copy the block translation."""
    text, segments = _spans(10, 10, 10)
    block = _block(text, segments)
    treatments = (
        BlockTreatment.TRANSLATE,
        BlockTreatment.READ_AS_IS,
        BlockTreatment.TRANSLATE,
    )
    result = _result(block, treatments, ("Альфа.", None, "Гамма."))
    assert result.translated_text == "Альфа. Гамма."

    split = block_units(block, result, treatments, (), {})

    assert [(unit.start, unit.end, unit.translation) for unit in split] == [
        (0, 10, "Альфа."),
        (10, 20, None),
        (20, 30, "Гамма."),
    ]

    joined_text, joined_segments = _spans(20, 20, 20)
    joined_block = _block(joined_text, joined_segments)
    joined_treatments = (
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.READ_AS_IS,
    )
    joined = _result(joined_block, joined_treatments, ("Раз.", "Два.", None))
    assert joined.translated_text == "Раз. Два."
    assert [
        (unit.start, unit.end, unit.translation)
        for unit in block_units(joined_block, joined, joined_treatments, (), {})
    ] == [
        (0, 40, "Раз. Два."),
        (40, 60, None),
    ]

def test_one_span_translated_text_is_the_unit_translation() -> None:
    """A TRANSLATE result with only `translated_text` keeps that string once.

    One span uses the recorded fallback. Several spans with no segment
    translations show the same string once, on a unit that covers the block.
    """
    block = _block("Legacy sentence.")
    result = BlockProcessingResult(
        block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Целиком.",
    )
    units = block_units(block, result, (BlockTreatment.TRANSLATE,), (), {})

    assert result.segment_translations == ()
    assert units[0].translation == "Целиком."

    text, segments = _spans(300, 300)
    split = _block(text, segments)
    whole = BlockProcessingResult(
        split.id,
        BlockTreatment.TRANSLATE,
        translated_text="Целиком на блок.",
    )
    parts = block_units(
        split,
        whole,
        (BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE),
        (),
        {},
    )
    assert whole.segment_translations == ()
    assert [(unit.start, unit.end, unit.translation, unit.continues, unit.ends_paragraph) for unit in parts] == [
        (0, len(text), "Целиком на блок.", False, True),
    ]


def test_note_in_marker_part_numbering_restarts() -> None:
    """Marked note numbering restarts from 1 inside each display part (`lg-cont` included)."""
    text, segments = _spans(10, 10, 10)
    block = _block(text, segments)
    treatments = (
        BlockTreatment.READ_AS_IS,
        BlockTreatment.GLOSSARY_ONLY,
        BlockTreatment.TRANSLATE,
    )
    loose = _note(None, "loose")
    third = _note(28, "third")
    second = _note(18, "second")
    first = _note(12, "first")

    units = block_units(block, None, treatments, (loose, third, second, first), {})

    assert [unit.continues for unit in units] == [False, True, True]
    assert [unit.notes for unit in units] == [
        (),
        (NumberedNote(1, first), NumberedNote(2, second)),
        (NumberedNote(1, third), NumberedNote(None, loose)),
    ]

    boundary = _note(10, "boundary")
    inside = _note(11, "inside")
    placed = block_units(block, None, treatments, (inside, boundary), {})
    assert [unit.notes for unit in placed] == [
        (NumberedNote(1, boundary),),
        (NumberedNote(1, inside),),
        (),
    ]


def test_display_translation_and_note_body_normalize_typography_safely() -> None:
    """Russian display projection normalizes ellipsis, cutoff dashes, and U+0301 safely."""
    block = _block("Original sentence for display checks.")
    treatments = (BlockTreatment.TRANSLATE,)
    raw_translation = (
        "— ... я видел П-П-Поттера в 10–15 шагах ... и за\u0301мок!\n"
        "Что?.. Неужели!.. Он вошёл — и сказал: « ... Вол– ».\n"
        "— Я имел в виду, Вол– — перебил его Хагрид.\n"
        "— … — прошептал он, — не\u0301—"
    )
    result = _result(block, treatments, (raw_translation,))
    note = LayoutNote(
        labels=("Речь персонажа.",),
        term="Vol– / за\u0301мок...",
        ipa="/ˈvɒl.də.mɔːt\u0301/",
        variant="UK",
        body=(
            "Обры\u0301в речи ... «Вол–» (ср. П-П-Поттер и 10–15).",
            "Что?.. Неужели!.. — … — пауза ...  и продолжение.",
        ),
        marker_end=8,
        origin="glossary_hint",
        difficulty_kinds=("speech_style",),
    )

    ru_units = block_units(block, result, treatments, (note,), {}, target_language="ru")

    assert len(ru_units) == 1
    assert ru_units[0].translation == (
        "— …я видел П-П-Поттера в 10–15 шагах… и замок!\n"
        "Что?.. Неужели!.. Он вошёл — и сказал: «…Вол…».\n"
        "— Я имел в виду, Вол… — перебил его Хагрид.\n"
        "— … — прошептал он, — не…"
    )
    assert len(ru_units[0].notes) == 1
    normalized_note = ru_units[0].notes[0].note
    assert normalized_note.term == "Vol– / за\u0301мок..."
    assert normalized_note.ipa == "/ˈvɒl.də.mɔːt\u0301/"
    assert normalized_note.body == (
        "Обрыв речи… «Вол…» (ср. П-П-Поттер и 10–15).",
        "Что?.. Неужели!.. — … — пауза… и продолжение.",
    )

    en_units = block_units(block, result, treatments, (note,), {}, target_language="en")
    assert en_units[0].translation == raw_translation
    assert en_units[0].notes[0].note == note

    none_units = block_units(block, result, treatments, (note,), {}, target_language=None)
    assert none_units[0].translation == raw_translation
    assert none_units[0].notes[0].note == note


def test_inferred_speaker_prefixes_matching_dialogue_line() -> None:
    """The unit containing the line start keeps the name off the translation."""
    text, segments = _spans(200, 200, 200)
    block = _block(text, segments)
    treatments = (
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
        BlockTreatment.TRANSLATE,
    )
    result = _result(block, treatments, ("Первая.", "Вторая.", "Третья."))

    units = block_units(
        block,
        result,
        treatments,
        (),
        {(50, 500): "Мышь", (200, 250): "Алиса"},
    )

    assert units == (
        LayoutUnit(block.id, 0, 200, "Первая.", "Мышь", (), False, False, False),
        LayoutUnit(block.id, 200, 400, "Вторая.", "Алиса", (), True, False, False),
        LayoutUnit(block.id, 400, 600, "Третья.", None, (), True, True, False),
    )


def test_speaker_without_translation_unnumbered_note() -> None:
    """No translation adds «Говорит …» unnumbered. A translated line does not."""
    text, segments = _spans(10, 10)
    block = _block(text, segments)
    treatments = (BlockTreatment.TRANSLATE, BlockTreatment.READ_AS_IS)
    result = _result(block, treatments, ("Реплика.", None))
    loose = _note(None, "loose")
    marked = _note(4, "marked")

    units = block_units(
        block,
        result,
        treatments,
        (loose, marked),
        {(2, 9): "Алиса", (12, 19): "Шляпник"},
    )

    assert units == (
        LayoutUnit(
            block.id,
            0,
            10,
            "Реплика.",
            "Алиса",
            (NumberedNote(1, marked),),
            False,
            False,
            False,
        ),
        LayoutUnit(
            block.id,
            10,
            20,
            None,
            "Шляпник",
            (NumberedNote(None, loose), _speaker_note("Шляпник")),
            True,
            True,
            False,
        ),
    )


def test_poem_unit_keeps_lines() -> None:
    """Every unit of a poem keeps lines. The same text as a paragraph does not."""
    text, segments = _spans(10, 10)
    treatments = (BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE)
    poem = _block(text, segments, block_type=BlockType.POEM)
    assert poem.type is BlockType.POEM
    result = _result(poem, treatments, (None, "Строка."))

    units = block_units(poem, result, treatments, (), {})

    assert [(unit.lines, unit.translation) for unit in units] == [
        (True, None),
        (True, "Строка."),
    ]
    paragraph = _block(text, segments, block_type=BlockType.PARAGRAPH)
    plain = block_units(
        paragraph,
        _result(paragraph, treatments, (None, "Строка.")),
        treatments,
        (),
        {},
    )
    assert [unit.lines for unit in plain] == [False, False]

    poem_flagged = block_units(
        paragraph,
        _result(paragraph, treatments, (None, "Строка.")),
        treatments,
        (),
        {},
        is_poem=True,
    )
    assert [unit.lines for unit in poem_flagged] == [True, True]


def test_normalize_outer_note_quotes_only_in_russian_display_notes() -> None:
    """A4.2: Russian `note.body` converts outer paired `""`/`“”` to `«»` safely; translations stay untouched."""
    from linguary.application.layout.units import _normalize_outer_note_quotes

    assert (
        _normalize_outer_note_quotes('Слово "snigger" означает "хихикать", а “nod” — “кивать”.')
        == "Слово «snigger» означает «хихикать», а «nod» — «кивать»."
    )
    # Quotes inside existing `«…»` stay intact (`depth > 0`).
    nested = 'Фраза «сказать "привет" и “пока”» остаётся без изменений.'
    assert _normalize_outer_note_quotes(nested) == nested
    # Inch mark after digit does NOT open a quote, while quoted number `"6"` normalizes cleanly.
    assert (
        _normalize_outer_note_quotes('Рост 6" и слово "tall", а число "6" в кавычках.')
        == 'Рост 6" и слово «tall», а число «6» в кавычках.'
    )
    # Unpaired straight quotes anywhere in the note leave straight quotes untouched (no inverted «…»).
    assert _normalize_outer_note_quotes('Одна " непарная кавычка.') == 'Одна " непарная кавычка.'
    unbalanced_single = 'Заметка с " опечаткой и "слово" здесь'
    assert _normalize_outer_note_quotes(unbalanced_single) == unbalanced_single
    unbalanced_multiline = 'Первая "непарная\nВторая "пара" и "ок"'
    assert _normalize_outer_note_quotes(unbalanced_multiline) == unbalanced_multiline
    assert _normalize_outer_note_quotes("Одна “ непарная кавычка.") == "Одна “ непарная кавычка."
    assert _normalize_outer_note_quotes('Пустые "" и “” и "   " и "ok".') == 'Пустые "" и “” и "   " и «ok».'
    assert (
        _normalize_outer_note_quotes('"первая строка\nвторая строка" и "ок"')
        == '"первая строка\nвторая строка" и «ок»'
    )
    assert (
        _normalize_outer_note_quotes("“первая строка\nвторая строка” и “ок”")
        == "“первая строка\nвторая строка” и «ок»"
    )
    assert (
        _normalize_outer_note_quotes('"до «внутри» после" и "ок"')
        == '"до «внутри» после" и «ок»'
    )
    assert (
        _normalize_outer_note_quotes("“до «внутри» после” и “ок”")
        == "“до «внутри» после” и «ок»"
    )
    # Outer quotes wrapping opposite inner quote type convert outer only and stay idempotent.
    converted = _normalize_outer_note_quotes('“внешнее "внутреннее"” и "внешнее “внутреннее”"')
    assert converted == '«внешнее "внутреннее"» и «внешнее “внутреннее”»'
    assert _normalize_outer_note_quotes(converted) == converted

    # Through `block_units`: only Russian `note.body` normalizes; translation, term, ipa, and non-ru stay untouched.
    block = _block("Original text.")
    treatments = (BlockTreatment.TRANSLATE,)
    raw_translation = 'Он сказал "привет" и “пока”.'
    result = _result(block, treatments, (raw_translation,))
    note = LayoutNote(
        labels=(),
        term='word "raw"',
        ipa='/wɜːd "rɔː"/',
        variant="uk",
        body=(
            'Слово "word" значит “слово”; рост 6" не меняется.',
            'Вложенные «слова "внутри"» сохраняются.',
        ),
        marker_end=8,
        origin="glossary_hint",
        difficulty_kinds=(),
    )

    ru_units = block_units(block, result, treatments, (note,), {}, target_language="ru")
    assert ru_units[0].translation == raw_translation
    ru_note = ru_units[0].notes[0].note
    assert ru_note.term == 'word "raw"'
    assert ru_note.ipa == '/wɜːd "rɔː"/'
    assert ru_note.body == (
        'Слово «word» значит «слово»; рост 6" не меняется.',
        'Вложенные «слова "внутри"» сохраняются.',
    )

    en_units = block_units(block, result, treatments, (note,), {}, target_language="en")
    assert en_units[0].notes[0].note == note


def test_long_monolithic_translated_paragraph_splits_into_balanced_contiguous_units() -> None:
    """Monolithic translated paragraph (`src >= 400`, 4 EN <-> 4 RU) splits into 2 balanced units."""
    en_text = (
        "Mr Dursley was the director of a firm called Grunnings, which made drills. "
        "He was a big, beefy man with hardly any neck, although he did have a very large moustache. "
        "Mrs Dursley was thin and blonde and had nearly twice the usual amount of neck, "
        "which came in very useful as she spent so much of her time craning over garden fences, "
        "spying on the neighbours. "
        "The Dursleys had a small son called Dudley and in their opinion there was no finer boy anywhere."
    )
    assert len(en_text) >= 400
    ru_text = (
        "Мистер Дурсль был директором фирмы «Граннингс», которая производила дрели. "
        "Это был крупный мясистый мужчина почти без шеи, зато с очень пышными усами. "
        "Миссис Дурсль была худой блондинкой с шеей почти вдвое длиннее обычной, "
        "что оказывалось весьма кстати, поскольку она подолгу вытягивала её поверх садовых заборов, "
        "шпионя за соседями. "
        "У Дурслей был маленький сын по имени Дадли, и, по их мнению, лучшего мальчика на свете не было."
    )
    block = _block(en_text)
    treatments = (BlockTreatment.TRANSLATE,)
    result = BlockProcessingResult(block.id, BlockTreatment.TRANSLATE, translated_text=ru_text)

    first_cut = en_text.index("Mrs Dursley")
    # Include a note inside part 0, a note right at the cut boundary, and a note inside part 1.
    note_p0 = _note(en_text.index("drills") + len("drills"), "дрели")
    note_boundary = _note(first_cut, "граница")
    note_p1 = _note(en_text.index("neighbours") + len("neighbours"), "соседи")

    units = block_units(
        block,
        result,
        treatments,
        (note_p0, note_boundary, note_p1),
        {},
        source_language="en",
        target_language="ru",
    )

    assert len(units) == 2
    assert units[0].start == 0
    assert units[0].end == units[1].start
    assert units[1].end == len(en_text)
    assert units[0].continues is False and units[0].ends_paragraph is False
    assert units[1].continues is True and units[1].ends_paragraph is True
    assert units[0].translation is not None and "усами." in units[0].translation
    assert units[1].translation is not None and units[1].translation.startswith("Миссис Дурсль")
    assert [item.note.body[0] for item in units[0].notes] == ["дрели", "граница"]
    assert [item.number for item in units[0].notes] == [1, 2]
    assert [item.note.body[0] for item in units[1].notes] == ["соседи"]
    assert [item.number for item in units[1].notes] == [1]


def test_long_paragraph_split_thresholds_rx3() -> None:
    """RX-3: compact 260-char opening + note (<900, <340) and 355-char block stay whole; 360-char with tot>=900 splits."""
    # 1. Compact 2-sentence opening (~260 EN + ~301 RU + ~220 note => tot ~781 < 900, src < 340).
    open_en = (
        "Mr and Mrs Dursley, of number four, Privet Drive, were proud to say that they were perfectly normal, "
        "thank you very much. "
        "They were the last people you'd expect to be involved in anything strange or mysterious, "
        "because they just didn't hold with such nonsense."
    )
    assert 240 <= len(open_en) < 340
    open_ru = (
        "Мистер и миссис Дурсль из дома номер четыре по Тисовой улице с гордостью заявляли, "
        "что они, слава богу, совершенно нормальные люди. "
        "Они были последними, от кого можно было ожидать участия в чём-то странном или таинственном, "
        "потому что они просто не терпели никакой подобной ерунды."
    )
    open_block = _block(open_en)
    open_res = BlockProcessingResult(open_block.id, BlockTreatment.TRANSLATE, translated_text=open_ru)
    open_note = _note(len(open_en) - 1, "Длинная языковая заметка " + "о деталях и стиле " * 11 + ".")
    open_units = block_units(
        open_block,
        open_res,
        (BlockTreatment.TRANSLATE,),
        (open_note,),
        {},
        source_language="en",
        target_language="ru",
    )
    assert len(open_units) == 1

    # 2. Lively 355-char paragraph (`src < 400`, `tot < 900`) stays whole.
    lively_en = (
        "He hurried down the narrow lane while the autumn wind rattled the wooden shutters along every front porch. "
        "Two bright lanterns flickered beside the iron gate as the carriage rounded the misty corner. "
        "Inside the warm hall, the guests paused their chatter and listened closely to the footsteps approaching outside."
    )
    assert 310 <= len(lively_en) < 400
    lively_ru = (
        "Он поспешил вниз по узкому переулку, пока осенний ветер стучал деревянными ставнями вдоль каждого крыльца. "
        "Два ярких фонаря мерцали у железных ворот, когда карета свернула за туманный угол. "
        "Внутри тёплого холла гости прервали беседу и прислушались к шагам, приближавшимся снаружи."
    )
    assert len(lively_en) + len(lively_ru) < 900
    lively_block = _block(lively_en)
    lively_res = BlockProcessingResult(lively_block.id, BlockTreatment.TRANSLATE, translated_text=lively_ru)
    assert (
        len(
            block_units(
                lively_block,
                lively_res,
                (BlockTreatment.TRANSLATE,),
                (),
                {},
                source_language="en",
                target_language="ru",
            )
        )
        == 1
    )

    # 3. 360-char EN paragraph (`src >= 340` and `tot >= 900`) splits into 2 units.
    heavy_en = (
        "He stood at the quiet window watching the grey rain drift across the empty courtyard and darken the ancient stone walls for nearly an hour before anyone spoke. "
        "At last the heavy oak door creaked open slowly and a tall figure stepped inside carrying a brass lamp, a leather satchel, and a thick bundle of sealed letters from the northern hills."
    )
    assert 340 <= len(heavy_en) < 400
    heavy_ru = (
        "Он стоял у тихого окна, наблюдая, как серый дождь тянется над пустым двором и делает тёмными древние каменные стены почти целый час, прежде чем кто-либо произнёс хоть слово. "
        "Наконец тяжёлая дубовая дверь медленно скрипнула и открылась, и внутрь шагнула высокая фигура с медной лампой, кожаной сумкой и толстой пачкой запечатанных писем с северных холмов."
    )
    heavy_note = _note(len(heavy_en) - 1, "Подробное пояснение редкой конструкции и образной лексики " * 5 + ".")
    assert len(heavy_en) + len(heavy_ru) + len(heavy_note.body[0]) >= 900
    heavy_block = _block(heavy_en)
    heavy_res = BlockProcessingResult(heavy_block.id, BlockTreatment.TRANSLATE, translated_text=heavy_ru)
    heavy_units = block_units(
        heavy_block,
        heavy_res,
        (BlockTreatment.TRANSLATE,),
        (heavy_note,),
        {},
        source_language="en",
        target_language="ru",
    )
    assert len(heavy_units) == 2
    assert heavy_units[0].end == heavy_units[1].start


def test_long_paragraph_split_guards_mismatch_skew_annotations_and_untranslated() -> None:
    """Aborts split on sentence-count mismatch, share skew, LINK/FOOTNOTE_REFERENCE cut, or untranslated blocks."""
    from linguary.domain import InlineAnnotation, InlineAnnotationType

    # 1. Sentence count mismatch (`len(en) != len(ru)`).
    en_3 = (
        "The first long sentence describes the quiet harbour under pale morning clouds and distant gulls circling overhead. "
        "The second long sentence describes the wooden boats rocking gently against the mossy granite pier in the rising tide. "
        "The third long sentence describes the old lighthouse keeper climbing the spiral staircase with his brass oil lantern."
    )
    assert len(en_3) >= 340
    ru_2 = (
        "Первое длинное предложение описывает тихую гавань под бледными утренними облаками, далёких чаек и деревянные лодки у гранитного пирса. "
        "Второе длинное предложение описывает старого смотрителя маяка, поднимающегося по винтовой лестнице с медным фонарём."
    )
    blk_mis = _block(en_3)
    res_mis = BlockProcessingResult(blk_mis.id, BlockTreatment.TRANSLATE, translated_text=ru_2)
    assert (
        len(
            block_units(
                blk_mis,
                res_mis,
                (BlockTreatment.TRANSLATE,),
                (),
                {},
                source_language="en",
                target_language="ru",
            )
        )
        == 1
    )

    # 2. Proportionality skew (2+1 == 1+2 == 3 sentences, sharp en_cum_share vs ru_cum_share drift).
    en_skew = (
        "Short sentence one here. "
        "Short sentence two here. "
        "The third sentence is enormously long and carries almost the entire descriptive weight of this four-hundred-character paragraph with vivid details about corridors, flickering torches, echoing footsteps, carved stone arches, and heavy velvet curtains swaying in the cold draft."
    )
    # Pad so en_skew >= 400 while sentences 1+2 are tiny and sentence 3 is huge.
    en_skew = en_skew + " Still more descriptive words trailing off across the dark hall until dawn finally broke over the quiet castle towers."
    assert len(en_skew) >= 400
    ru_skew = (
        "Первое предложение невероятно длинное и перетягивает на себя почти весь объём перевода с множеством подробностей про коридоры, факелы, эхо шагов, резные каменные арки, тяжёлые бархатные занавеси и холодный сквозняк до самого рассвета над тихими башнями замка. "
        "Короткое второе. "
        "Короткое третье."
    )
    blk_skew = _block(en_skew)
    res_skew = BlockProcessingResult(blk_skew.id, BlockTreatment.TRANSLATE, translated_text=ru_skew)
    assert (
        len(
            block_units(
                blk_skew,
                res_skew,
                (BlockTreatment.TRANSLATE,),
                (),
                {},
                source_language="en",
                target_language="ru",
            )
        )
        == 1
    )

    # 3. LINK / FOOTNOTE_REFERENCE crossing the only possible split boundary.
    en_2 = (
        "First sentence is well over two hundred characters long so that splitting between the two sentences would normally produce two clean halves without any trouble at all in this test paragraph. "
        "Second sentence is also well over two hundred characters long so that splitting between the two sentences would normally produce two clean halves without any trouble at all in this test paragraph."
    )
    ru_2_eq = (
        "Первое предложение также достаточно длинное, более двухсот символов, чтобы разбиение между двумя предложениями в обычном случае без проблем дало две ровные половины этого тестового абзаца. "
        "Второе предложение также достаточно длинное, более двухсот символов, чтобы разбиение между двумя предложениями в обычном случае без проблем дало две ровные половины этого тестового абзаца."
    )
    boundary = en_2.index("Second sentence")
    for ann_type in (InlineAnnotationType.LINK, InlineAnnotationType.FOOTNOTE_REFERENCE):
        blk_ann = DocumentBlock.create(
            document_id="book-1",
            section_id="section-1",
            type=BlockType.PARAGRAPH,
            order=0,
            text=en_2,
            source_reference=SourceReference("chapter.xhtml", "/body/p[1]"),
            inline_annotations=(
                InlineAnnotation(ann_type, boundary - 10, boundary + 10, "#target"),
            ),
        )
        res_ann = BlockProcessingResult(blk_ann.id, BlockTreatment.TRANSLATE, translated_text=ru_2_eq)
        assert (
            len(
                block_units(
                    blk_ann,
                    res_ann,
                    (BlockTreatment.TRANSLATE,),
                    (),
                    {},
                    source_language="en",
                    target_language="ru",
                )
            )
            == 1
        )

    # 4. Long GLOSSARY_ONLY / READ_AS_IS without translation (`>= 400` chars) stays whole.
    from linguary.domain import GlossaryHint

    for mode in (BlockTreatment.GLOSSARY_ONLY, BlockTreatment.READ_AS_IS):
        blk_untr = _block(en_2)
        hints = (GlossaryHint("sentence", "предложение"),) if mode is BlockTreatment.GLOSSARY_ONLY else ()
        res_untr = BlockProcessingResult(blk_untr.id, mode, glossary_hints=hints)
        assert (
            len(
                block_units(
                    blk_untr,
                    res_untr,
                    (mode,),
                    (),
                    {},
                    source_language="en",
                    target_language="ru",
                )
            )
            == 1
        )


def test_merge_unbalanced_guillemets_on_multisegment_block_preserves_glossary_only() -> None:
    """Unclosed `«` across 2 or 3 translated segments merges cleanly; never merges with GLOSSARY_ONLY."""
    from linguary.domain import GlossaryHint

    # 2-part quote across 2 translated segments.
    text2, segs2 = _spans(200, 200)
    blk2 = _block(text2, segs2)
    tr2 = (BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE)
    res2 = _result(blk2, tr2, ("Он сказал: «Первая часть.", "Вторая часть.»"))
    units2 = block_units(blk2, res2, tr2, (), {}, target_language="ru")
    assert len(units2) == 1
    assert units2[0].start == 0 and units2[0].end == 400
    assert units2[0].translation == "Он сказал: «Первая часть. Вторая часть.»"

    # 3-part quote (`«…` / `середина` / `…»`).
    text3, segs3 = _spans(200, 200, 200)
    blk3 = _block(text3, segs3)
    tr3 = (BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE)
    res3 = _result(blk3, tr3, ("«Начало речи.", "Середина без кавычек.", "Конец речи.»"))
    units3 = block_units(blk3, res3, tr3, (), {}, target_language="ru")
    assert len(units3) == 1
    assert units3[0].start == 0 and units3[0].end == 600
    assert units3[0].translation == "«Начало речи. Середина без кавычек. Конец речи.»"

    # Unclosed `«` followed by untranslated GLOSSARY_ONLY MUST NOT merge them!
    text_mix, segs_mix = _spans(200, 200)
    blk_mix = _block(text_mix, segs_mix)
    tr_mix = (BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY)
    res_mix = BlockProcessingResult(
        blk_mix.id,
        BlockTreatment.TRANSLATE,
        translated_text="«Незакрытая реплика.",
        glossary_hints=(GlossaryHint("aaa", "пример"),),
        segment_treatments=tr_mix,
        segment_translations=("«Незакрытая реплика.", None),
    )
    units_mix = block_units(blk_mix, res_mix, tr_mix, (), {}, target_language="ru")
    assert len(units_mix) == 2
    assert units_mix[0].translation == "«Незакрытая реплика."
    assert units_mix[1].translation is None


def test_normalize_display_note_apostrophes_paired_quotes_and_gloss_period() -> None:
    """RU notes normalize English apostrophes in term/ipa_form/body, preserve `'dogs'`, strip 2-part gloss `.`, keep non-ru untouched."""
    block = _block("He tried to pull one's leg near Dursleys' house while rabbitin' about 'dogs'.")
    treatments = (BlockTreatment.TRANSLATE,)
    result = _result(block, treatments, ("Перевод.",))

    note = LayoutNote(
        labels=(),
        term="to pull one's leg / Dursleys' / rabbitin'",
        ipa="/ˈrækɪt'/",
        variant="uk",
        body=(
            "сбивать с толку.",
            "В речи Хагрида rabbitin' и Dursleys' (ср. 'dogs' и 'train', а также one's).",
        ),
        marker_end=15,
        origin="glossary_hint",
        difficulty_kinds=(),
        ipa_form="rabbitin'",
    )
    short_label_note = LayoutNote(
        labels=(),
        term="test",
        ipa=None,
        variant=None,
        body=("тестовая помета",),
        marker_end=25,
        origin="glossary_hint",
        difficulty_kinds=(),
    )
    standalone_note = LayoutNote(
        labels=("Произношение.",),
        term="Dursleys'",
        ipa="/ˈdɜːzliz/",
        variant="uk",
        body=(),
        marker_end=35,
        origin="pronunciation",
        difficulty_kinds=(),
        is_standalone_ipa=True,
    )

    ru_units = block_units(
        block,
        result,
        treatments,
        (note, short_label_note, standalone_note),
        {},
        target_language="ru",
    )
    ru_main = ru_units[0].notes[0].note
    assert ru_main.term == "to pull one’s leg / Dursleys’ / rabbitin’"
    assert ru_main.ipa_form == "rabbitin’"
    assert ru_main.ipa == "/ˈrækɪt'/"
    assert ru_main.body == (
        "сбивать с толку",
        "В речи Хагрида rabbitin’ и Dursleys’ (ср. 'dogs' и 'train', а также one’s).",
    )
    assert ru_units[0].notes[1].note.body == ("тестовая помета",)
    assert ru_units[0].notes[2].note.term == "Dursleys’"

    # MAJ-6 regression: single-word quoted speech with punctuation & dialect elisions before possessive s'
    from linguary.application.layout.units import _normalize_english_apostrophes

    assert _normalize_english_apostrophes("'Hello,' he said.") == "'Hello,' he said."
    assert (
        _normalize_english_apostrophes("I saw 'im at the Dursleys' house.")
        == "I saw ’im at the Dursleys’ house."
    )
    assert (
        _normalize_english_apostrophes("'Cause he went to the Dursleys' house.")
        == "’Cause he went to the Dursleys’ house."
    )

    # Non-Russian (`en` / `None`) returns notes completely unchanged, including `one's`.
    for lang in ("en", None):
        other_units = block_units(
            block,
            result,
            treatments,
            (note, short_label_note, standalone_note),
            {},
            target_language=lang,
        )
        assert other_units[0].notes[0].note == note
        assert other_units[0].notes[1].note == short_label_note
        assert other_units[0].notes[2].note == standalone_note


def test_long_paragraph_split_with_inline_italics_and_footnotes() -> None:
    """`_split_long_translated_part` uses visual lengths without `<i>`/`</i>` distortion, blocks cross-sentence italics, and preserves `[^1]` inside `<i>…</i>`."""
    # 1. Tag overhead alone must NOT push a paragraph across the `total_chars >= 900` threshold.
    en_border = (
        "He stood at the quiet window watching the grey rain drift across the empty stone courtyard and darken the ancient walls before anyone spoke a single word. "
        "At last the heavy oak door creaked open slowly and a tall figure stepped inside carrying a brass oil lamp, a satchel, and sealed letters from the northern hills."
    )
    assert 310 <= len(en_border) < 400
    plain_ru_s1 = (
        "Он стоял у тихого окна, глядя, как серый дождь тянется над пустым каменным двором и "
        "делает тёмными древние стены, прежде чем кто-либо произнёс слово. "
    )
    plain_ru_s2 = (
        "Наконец тяжёлая дубовая дверь медленно скрипнула, и внутрь шагнула высокая фигура с "
        "медной лампой, сумкой и запечатанными письмами с северных холмов."
    )
    plain_ru = plain_ru_s1 + plain_ru_s2
    note_border = _note(len(en_border) - 1, "Заметка средней длины для проверки порога. " * 5)
    plain_total = len(en_border) + len(plain_ru) + len(note_border.body[0])
    assert plain_total < 900
    # Wrap individual words in `<i>...</i>` so raw len(translation) pushes raw total > 900.
    tagged_ru = " ".join(f"<i>{word}</i>" for word in plain_ru_s1.split()) + " " + " ".join(
        f"<i>{word}</i>" for word in plain_ru_s2.split()
    )
    assert len(en_border) + len(tagged_ru) + len(note_border.body[0]) >= 900

    blk_border = _block(en_border)
    res_border = BlockProcessingResult(
        blk_border.id, BlockTreatment.TRANSLATE, translated_text=tagged_ru
    )
    assert (
        len(
            block_units(
                blk_border,
                res_border,
                (BlockTreatment.TRANSLATE,),
                (note_border,),
                {},
                source_language="en",
                target_language="ru",
            )
        )
        == 1
    )

    # 2. Genuinely long paragraph (>=400 EN) with dense `<i>…</i>` in sentence 1 splits cleanly
    #    without `ru_cum_share` / `ratio_chunk` distortion, AND `[^1]` inside `<i>…</i>` stays intact.
    en_long = (
        "First sentence describes the quiet harbour under pale clouds and distant gulls circling high above the stone pier in the morning mist. "
        "Second sentence describes the wooden boats rocking gently against the mossy granite pier while fishermen checked their heavy nets. "
        "Third sentence describes the old lighthouse keeper climbing the narrow spiral staircase slowly with his bright brass oil lantern in hand."
    )
    assert len(en_long) >= 400
    ru_s1_words = (
        "Первое предложение описывает тихую гавань под бледными облаками и далёких чаек, "
        "круживших высоко над каменным пирсом в утреннем тумане."
    )
    ru_s1_tagged = " ".join(f"<i>{w}</i>" for w in ru_s1_words.split())
    ru_s2_with_fn = (
        "<i>Второе предложение описывает деревянные лодки[^1] у гранитного пирса,</i> "
        "пока рыбаки проверяли свои тяжёлые сети."
    )
    ru_s3_plain = (
        "Третье предложение описывает старого смотрителя маяка, медленно поднимающегося "
        "по винтовой лестнице с ярким медным фонарём в руке."
    )
    ru_long = f"{ru_s1_tagged} {ru_s2_with_fn} {ru_s3_plain}"
    blk_long = _block(en_long)
    res_long = BlockProcessingResult(
        blk_long.id, BlockTreatment.TRANSLATE, translated_text=ru_long
    )
    units_long = block_units(
        blk_long,
        res_long,
        (BlockTreatment.TRANSLATE,),
        (),
        {},
        source_language="en",
        target_language="ru",
    )
    assert len(units_long) == 2
    assert all(unit.translation is not None for unit in units_long)
    joined_tr = " ".join(unit.translation or "" for unit in units_long)
    assert "<i>Второе предложение описывает деревянные лодки[^1] у гранитного пирса,</i>" in joined_tr

    # 3. `<i>…</i>` spanning across sentence boundary prevents splitting across that boundary.
    ru_cross = f"<i>{ru_s1_words} Второе предложение описывает деревянные лодки у гранитного пирса, пока рыбаки проверяли свои тяжёлые сети. {ru_s3_plain}</i>"
    res_cross = BlockProcessingResult(
        blk_long.id, BlockTreatment.TRANSLATE, translated_text=ru_cross
    )
    units_cross = block_units(
        blk_long,
        res_cross,
        (BlockTreatment.TRANSLATE,),
        (),
        {},
        source_language="en",
        target_language="ru",
    )
    assert len(units_cross) == 1
    assert units_cross[0].translation == ru_cross


def test_normalize_display_translation_handles_closing_italic_tag() -> None:
    """`_normalize_display_translation` normalizes cutoff/dangling dashes and trailing ellipsis spaces before `</i>`."""
    from linguary.application.layout.units import _normalize_display_translation

    assert _normalize_display_translation("<i>Вол—</i>", "ru") == "<i>Вол…</i>"
    assert _normalize_display_translation("«<i>Вол—</i>»", "ru") == "«<i>Вол…</i>»"
    assert (
        _normalize_display_translation("<i>Вол—</i> — перебил его Хагрид.", "ru")
        == "<i>Вол…</i> — перебил его Хагрид."
    )
    assert (
        _normalize_display_translation("<i>Вол—</i>, он замолчал.", "ru")
        == "<i>Вол…</i>, он замолчал."
    )
    assert _normalize_display_translation("<i>не —</i>", "ru") == "<i>не…</i>"
    assert _normalize_display_translation("<i>не — </i>", "ru") == "<i>не…</i>"
    assert _normalize_display_translation("<i>пауза… </i>", "ru") == "<i>пауза…</i>"
    assert (
        _normalize_display_translation("<i>пауза… </i>\nСледующая строка", "ru")
        == "<i>пауза…</i>\nСледующая строка"
    )
    # Normal mid-sentence italic followed by other words must NOT trigger cutoff conversion.
    assert (
        _normalize_display_translation("<i>слово—</i> другое", "ru")
        == "<i>слово—</i> другое"
    )
    assert (
        _normalize_display_translation("<i>Он сказал —</i> и ушёл.", "ru")
        == "<i>Он сказал —</i> и ушёл."
    )


