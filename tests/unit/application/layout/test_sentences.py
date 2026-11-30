"""Unit tests for the pure aligned sentence splitter (`application.layout.sentences`)."""

from __future__ import annotations

import ast
import inspect
from itertools import pairwise
from pathlib import Path

import pytest

from linguary.application.layout import sentences
from linguary.application.layout.sentences import (
    has_balanced_guillemets,
    has_balanced_italics,
    has_balanced_quotes,
    split_aligned_sentence_spans,
)


def _slices(text: str, *, language: str) -> list[str]:
    spans = split_aligned_sentence_spans(text, language=language)
    assert "".join(text[start:end] for start, end in spans) == text
    for prev, nxt in pairwise(spans):
        assert prev[1] == nxt[0]
    return [text[start:end] for start, end in spans]


def test_empty_and_single_sentence() -> None:
    assert split_aligned_sentence_spans("", language="en") == ()
    assert split_aligned_sentence_spans("   ", language="en") == ((0, 3),)
    assert _slices("Just one sentence.", language="en") == ["Just one sentence."]
    assert _slices("Одно предложение.", language="ru") == ["Одно предложение."]


def test_en_mr_dursley_paragraph_splits_into_four_sentences() -> None:
    text = (
        "Mr Dursley was the director of a firm called Grunnings, which made drills. "
        "He was a big, beefy man with hardly any neck, although he did have a very large moustache. "
        "Mrs Dursley was thin and blonde and had nearly twice the usual amount of neck, "
        "which came in very useful as she spent so much of her time craning over garden fences, "
        "spying on the neighbours. "
        "The Dursleys had a small son called Dudley and in their opinion there was no finer boy anywhere."
    )
    parts = _slices(text, language="en")
    assert len(parts) == 4
    assert parts[0].startswith("Mr Dursley was the director")
    assert parts[1].startswith("He was a big, beefy man")
    assert parts[2].startswith("Mrs Dursley was thin and blonde")
    assert parts[3].startswith("The Dursleys had a small son")


def test_en_mr_dursley_paragraph_with_us_periods_splits_into_four_sentences() -> None:
    text = (
        "Mr. Dursley was the director of a firm called Grunnings, which made drills. "
        "He was a big, beefy man with hardly any neck, although he did have a very large moustache. "
        "Mrs. Dursley was thin and blonde and had nearly twice the usual amount of neck, "
        "which came in very useful as she spent so much of her time craning over garden fences, "
        "spying on the neighbors. "
        "The Dursleys had a small son called Dudley and in their opinion there was no finer boy anywhere."
    )
    parts = _slices(text, language="en-US")
    assert len(parts) == 4


@pytest.mark.parametrize(
    "text",
    [
        "Mr. Dursley went to work.",
        "Mrs. Dursley watched the street.",
        "Ms. Granger read the book.",
        "Dr. Watson took notes.",
        "Prof. McGonagall arrived early.",
        "St. Mungo was founded long ago.",
        "Sr. Manager signed the form.",
        "Jr. Partner joined later.",
        "Rev. Smith spoke softly.",
        "Gen. Grant gave the order.",
        "Col. Brandon stood silent.",
        "Capt. Hook smiled grimly.",
        "Sgt. Pepper led the band.",
        "Use tools, e.g. Python or Rust.",
        "That means, i.e. Every single one.",
        "They lived at No. 4 Privet Drive.",
        "He woke at 7 a.m. Today was Monday.",
        "Dinner was at 8 p.m. Everyone arrived.",
        "We packed books, quills, etc. All fit in the trunk.",
        "Grunnings Ltd. Made fine drills.",
        "Acme Inc. Opened a new branch.",
        "Potter Co. Sold brooms.",
        "Read Vol. 2 carefully.",
        "Open Ch. 3 right now.",
        "Compare cats vs. Dogs.",
        "See p. 42 for details.",
        "See pp. 42-45 for notes.",
        "J. K. Rowling wrote the novel.",
        "H. G. Wells imagined time travel.",
        "I. A. Richards taught rhetoric.",
        "Pi is approximately 3.14 in school.",
        '"Wait!" Harry said.',
        '"Hello!" said Alice.',
        "‘Wait!’ Harry shouted.",
        "‘Wait!’ Mr. Dursley shouted.",
        "‘Halt!’ Sir Walter cried.",
        "‘Come!’ Lord Byron said.",
        "‘Wait!’ Lady Jane whispered.",
        "‘Stop!’ said Hagrid.",
    ],
)
def test_en_protections_do_not_split(text: str) -> None:
    assert len(_slices(text, language="en")) == 1


def test_en_full_title_words_split_at_sentence_end() -> None:
    """Full words `sir`, `lord`, `lady` are not abbreviations and end sentences normally."""
    assert _slices("Yes, sir. He turned away.", language="en") == [
        "Yes, sir. ",
        "He turned away.",
    ]
    assert _slices("Yes, my lord. She nodded.", language="en") == [
        "Yes, my lord. ",
        "She nodded.",
    ]
    assert _slices("Good evening, my lady. He bowed.", language="en") == [
        "Good evening, my lady. ",
        "He bowed.",
    ]


def test_en_quotes_british_apostrophes_and_colloquial_in() -> None:
    # Colloquial g-drop outside quotes
    parts = _slices("He was rabbitin’ about dragons. Harry listened.", language="en")
    assert parts == ["He was rabbitin’ about dragons. ", "Harry listened."]

    # Colloquial g-drop inside British single quotes must not break quote depth
    parts = _slices(
        "‘He was rabbitin’ about dragons. Harry listened.’ Then he left.",
        language="en",
    )
    assert parts == [
        "‘He was rabbitin’ about dragons. Harry listened.’ ",
        "Then he left.",
    ]

    # Plural possessive inside British single quotes
    parts = _slices(
        "‘He visited the Dursleys’ house. It was neat.’ Next morning arrived.",
        language="en",
    )
    assert parts == [
        "‘He visited the Dursleys’ house. It was neat.’ ",
        "Next morning arrived.",
    ]

    # Colloquial g-drop immediately before closing quote punctuation
    parts = _slices("‘Stop rabbitin’!’ Harry yelled. Next came silence.", language="en")
    assert parts == ["‘Stop rabbitin’!’ Harry yelled. ", "Next came silence."]

    # British single quotes closing after short word "in" and noun "train"
    parts = _slices("‘Come on in’ Harry said. ‘We have tea.’", language="en")
    assert parts == ["‘Come on in’ Harry said. ", "‘We have tea.’"]

    parts = _slices("‘He took the train’ and ‘went home’. Next sentence.", language="en")
    assert parts == ["‘He took the train’ and ‘went home’. ", "Next sentence."]

    # Attribution followed by a new dialogue sentence
    parts = _slices("‘Wait!’ Harry shouted. ‘Come back!’", language="en")
    assert parts == ["‘Wait!’ Harry shouted. ", "‘Come back!’"]

    # Double quotes attribution vs separate declarative sentence after period
    parts = _slices('"Stop!" Alice said. "Don\'t move."', language="en")
    assert parts == ['"Stop!" Alice said. ', '"Don\'t move."']

    parts = _slices('"Wait!" "Come back!"', language="en")
    assert parts == ['"Wait!" ', '"Come back!"']

    parts = _slices("“First. Second.” Third.", language="en")
    assert parts == ["“First. Second.” ", "Third."]

    parts = _slices('"He left." Harry said nothing.', language="en")
    assert parts == ['"He left." ', "Harry said nothing."]

    # Leading apostrophe and contractions
    parts = _slices("’Tis true. He didn’t hesitate.", language="en")
    assert parts == ["’Tis true. ", "He didn’t hesitate."]

    # Pronoun "I." at end of sentence DOES split, decimal at end of sentence DOES split
    parts = _slices("Who did it? Not I. He ran away.", language="en")
    assert parts == ["Who did it? ", "Not I. ", "He ran away."]

    parts = _slices("Pi is 3.14. That is enough.", language="en")
    assert parts == ["Pi is 3.14. ", "That is enough."]


def test_ru_mr_dursley_paragraph_splits_into_four_sentences() -> None:
    text = (
        "Мистер Дурсль был директором фирмы «Граннингс», которая производила дрели. "
        "Он был крупным, мясистым мужчиной почти без шеи, хотя у него были очень большие усы. "
        "Миссис Дурсль была худой и светловолосой, и шея у неё была почти вдвое длиннее обычной, "
        "что оказалось очень кстати, поскольку она проводила массу времени, вытягивая шею через "
        "садовые заборы и шпионя за соседями. "
        "У Дурслей был маленький сын по имени Дадли, и, по их мнению, лучшего мальчика не было нигде на свете."
    )
    parts = _slices(text, language="ru")
    assert len(parts) == 4
    assert parts[0].startswith("Мистер Дурсль")
    assert parts[1].startswith("Он был крупным")
    assert parts[2].startswith("Миссис Дурсль")
    assert parts[3].startswith("У Дурслей был маленький сын")


@pytest.mark.parametrize(
    "text",
    [
        "г-н Дурсль уехал на работу.",
        "г-н. Дурсль уехал на работу.",
        "г-жа Дурсль выглянула в окно.",
        "г-жа. Дурсль выглянула в окно.",
        "Мы зашли в г. Лондон.",
        "Больница св. Мунго находилась рядом.",
        "Лекцию читал проф. Дамблдор.",
        "Пришёл д-р. Ватсон.",
        "Утром м-р. Дурсль надел галстук.",
        "Позже м-с. Дурсль накрыла стол.",
        "Билет стоил 5 тыс. Фунтов.",
        "Население превысило 2 млн. Человек.",
        "Они пришли, т. е. Все собрались.",
        "Они пришли, т.е. Все собрались.",
        "Книги, тетради и др. Предметы лежали на столе.",
        "Школа им. Пушкина стояла у парка.",
        "Он жил на ул. Тисовая.",
        "Адрес был такой: ул. Тисовая, д. 4.",
        "Письмо пришло в кв. 5.",
        "Ответ указан на стр. 12.",
        "Смотрите гл. 3 в конце книги.",
        "Подробности см. Приложение.",
        "А. С. Пушкин родился в Москве.",
        "Дж. К. Роулинг написала серию книг.",
        "Я. П. Полонский писал стихи.",
        "— Привет! — сказал он.",
        "«Привет!» — сказал он.",
        "Он сказал: «Первое. Второе.»",
        "Он купил книги, перья и т. д. и пошёл домой.",
        "Он купил книги, перья и т. д., а затем ушёл.",
        "Он купил книги, перья и т. п.; остальное оставил.",
    ],
)
def test_ru_protections_do_not_split(text: str) -> None:
    assert len(_slices(text, language="ru-RU")) == 1


def test_ru_td_tp_splits_before_capitalized_new_sentence() -> None:
    parts = _slices(
        "Он купил книги, перья и т. д. На следующий день он уехал.",
        language="ru",
    )
    assert parts == [
        "Он купил книги, перья и т. д. ",
        "На следующий день он уехал.",
    ]

    parts = _slices(
        "Они видели сов, котов и т. п. Гарри очень удивился.",
        language="ru",
    )
    assert parts == [
        "Они видели сов, котов и т. п. ",
        "Гарри очень удивился.",
    ]

    parts = _slices("Он собрал вещи и т.д. Потом вышел.", language="ru")
    assert parts == ["Он собрал вещи и т.д. ", "Потом вышел."]


def test_ru_dialogue_nested_guillemets_and_pronoun_ya() -> None:
    parts = _slices("— Привет! — сказал он. — Как дела?", language="ru")
    assert parts == ["— Привет! — сказал он. ", "— Как дела?"]

    parts = _slices("Он сказал: «Первое. Второе.» Третье предложение.", language="ru")
    assert parts == ["Он сказал: «Первое. Второе.» ", "Третье предложение."]

    parts = _slices("Кто это сделал? Я. Потом он ушёл.", language="ru")
    assert parts == ["Кто это сделал? ", "Я. ", "Потом он ушёл."]

    parts = _slices("Он жил на ул. Тисовая, д. 4. Дом был чистым.", language="ru")
    assert parts == ["Он жил на ул. Тисовая, д. 4. ", "Дом был чистым."]


def test_footnote_markers_are_never_split() -> None:
    parts = _slices("First sentence.[^1] Second sentence.", language="en")
    assert parts == ["First sentence.[^1] ", "Second sentence."]

    parts = _slices("Первое предложение.[^12] Второе предложение.", language="ru")
    assert parts == ["Первое предложение.[^12] ", "Второе предложение."]

    parts = _slices("First sentence. [^12] Second sentence.", language="en")
    assert parts == ["First sentence. [^12] ", "Second sentence."]

    assert _slices("Only one sentence.[^3]", language="en") == ["Only one sentence.[^3]"]
    assert _slices("Only one sentence. [^3]", language="en") == ["Only one sentence. [^3]"]
    assert _slices("One sentence. ", language="en") == ["One sentence. "]
    assert _slices("One sentence. <i>", language="en") == ["One sentence. <i>"]

    parts = _slices("Text with [^1] inside. Next sentence.", language="en")
    assert parts == ["Text with [^1] inside. ", "Next sentence."]


def test_italics_boundaries_and_protection_inside_open_italics() -> None:
    # Must NOT split inside open <i>...</i>
    assert _slices("<i>Первое. Второе.</i>", language="ru") == ["<i>Первое. Второе.</i>"]
    assert _slices("<i>«Первое!» Второе.</i>", language="ru") == ["<i>«Первое!» Второе.</i>"]
    assert _slices("«<i>Первое!</i> Второе.»", language="ru") == ["«<i>Первое!</i> Второе.»"]

    # Must split when </i> closes at sentence boundary or <i> opens next sentence
    assert _slices("<i>Первое предложение!</i> Второе предложение.", language="ru") == [
        "<i>Первое предложение!</i> ",
        "Второе предложение.",
    ]
    assert _slices("Первое предложение. <i>Второе предложение.</i>", language="ru") == [
        "Первое предложение. ",
        "<i>Второе предложение.</i>",
    ]
    assert _slices("<i>Первое.</i> <i>Второе.</i>", language="ru") == [
        "<i>Первое.</i> ",
        "<i>Второе.</i>",
    ]
    assert _slices("<i>«Первое!»</i> Второе.", language="ru") == [
        "<i>«Первое!»</i> ",
        "Второе.",
    ]
    assert _slices("«<i>Первое!</i>» Второе.", language="ru") == [
        "«<i>Первое!</i>» ",
        "Второе.",
    ]
    assert _slices("<i>Первое. Второе.</i> Третье.", language="ru") == [
        "<i>Первое. Второе.</i> ",
        "Третье.",
    ]

    # Footnote markers adjacent to </i> or inside open <i>...</i>
    assert _slices("<i>Первое предложение.[^1]</i> Второе предложение.", language="ru") == [
        "<i>Первое предложение.[^1]</i> ",
        "Второе предложение.",
    ]
    assert _slices("<i>Первое предложение.</i>[^1] Второе предложение.", language="ru") == [
        "<i>Первое предложение.</i>[^1] ",
        "Второе предложение.",
    ]
    assert _slices("<i>Первое.[^1] Второе.</i> Третье.", language="ru") == [
        "<i>Первое.[^1] Второе.</i> ",
        "Третье.",
    ]

    # Dialogue dashes and abbreviations combined with <i>...</i>
    assert _slices("Первое предложение. <i>— Второе предложение.</i>", language="ru") == [
        "Первое предложение. ",
        "<i>— Второе предложение.</i>",
    ]
    assert _slices("Первое предложение. — <i>Второе предложение.</i>", language="ru") == [
        "Первое предложение. ",
        "— <i>Второе предложение.</i>",
    ]
    assert _slices("<i>Привет!</i> — сказал он. Второе предложение.", language="ru") == [
        "<i>Привет!</i> — сказал он. ",
        "Второе предложение.",
    ]
    assert _slices("<i>Первое предложение</i>. Второе предложение.", language="ru") == [
        "<i>Первое предложение</i>. ",
        "Второе предложение.",
    ]
    assert _slices("<i>Mr.</i> Dursley went home.", language="en") == [
        "<i>Mr.</i> Dursley went home."
    ]
    assert _slices("<i>г.</i> Лондон был рядом.", language="ru") == [
        "<i>г.</i> Лондон был рядом."
    ]


def test_ellipses_parentheses_dashes_and_other_languages() -> None:
    assert _slices("Wait... Are you sure?", language="en") == ["Wait... ", "Are you sure?"]
    assert _slices("Wait… Are you sure?", language="en") == ["Wait… ", "Are you sure?"]
    assert _slices("Wait… he paused.", language="en") == ["Wait… he paused."]
    assert _slices("First. (Second sentence.)", language="en") == [
        "First. ",
        "(Second sentence.)",
    ]
    assert _slices("First. — ", language="ru") == ["First. — "]
    assert _slices("First. — ...", language="ru") == ["First. — ..."]
    assert _slices("First. , second", language="en") == ["First. , second"]
    assert _slices("Hallo Welt. Wie geht es?", language="de") == [
        "Hallo Welt. ",
        "Wie geht es?",
    ]


def test_has_balanced_guillemets() -> None:
    assert has_balanced_guillemets("") is True
    assert has_balanced_guillemets("Обычный текст") is True
    assert has_balanced_guillemets("«Привет»") is True
    assert has_balanced_guillemets("«А «Б» В»") is True
    assert has_balanced_guillemets("«Начало") is False
    assert has_balanced_guillemets("Конец»") is False
    assert has_balanced_guillemets("»«") is False
    assert has_balanced_guillemets("«А «Б»") is False


def test_has_balanced_quotes() -> None:
    assert has_balanced_quotes("") is True
    assert has_balanced_quotes("«Привет»") is True
    assert has_balanced_quotes("«А «Б» В»") is True
    assert has_balanced_quotes("“Hello”") is True
    assert has_balanced_quotes('"Wait!" Harry said.') is True
    assert has_balanced_quotes("‘Wait!’ Harry shouted.") is True
    assert has_balanced_quotes("He was rabbitin’ about dragons.") is True
    assert has_balanced_quotes("He visited the Dursleys’ house.") is True
    assert has_balanced_quotes("’Tis true, he didn’t go.") is True
    assert has_balanced_quotes("‘He was rabbitin’ about dragons.’") is True
    assert has_balanced_quotes("‘He visited the Dursleys’ house.’") is True
    assert has_balanced_quotes("‘Stop rabbitin’!’") is True
    assert has_balanced_quotes("‘Come on in’") is True
    assert has_balanced_quotes("‘He took the train’") is True
    assert has_balanced_quotes("‘She called them ‘friends’ yesterday.’") is True
    assert has_balanced_quotes("“He said, ‘Don’t go to the Dursleys’ house.’”") is True

    # Unbalanced cases
    assert has_balanced_quotes("«Начало") is False
    assert has_balanced_quotes("Конец»") is False
    assert has_balanced_quotes("“Unclosed") is False
    assert has_balanced_quotes("Unopened”") is False
    assert has_balanced_quotes("”Reversed“") is False
    assert has_balanced_quotes('"Unclosed') is False
    assert has_balanced_quotes("‘Unclosed") is False
    assert has_balanced_quotes("Hello’") is False
    assert has_balanced_quotes("Wait!’") is False


def test_has_balanced_italics() -> None:
    assert has_balanced_italics("") is True
    assert has_balanced_italics("Обычный текст") is True
    assert has_balanced_italics("<i>текст</i>") is True
    assert has_balanced_italics("<i>а</i> и <i>б</i>") is True
    assert has_balanced_italics("<i>внешний <i>внутренний</i></i>") is True
    assert has_balanced_italics("<I>верхний регистр</I>") is True
    assert has_balanced_italics("<i>незакрытый") is False
    assert has_balanced_italics("закрытый</i>") is False
    assert has_balanced_italics("</i><i>") is False


def test_clean_architecture_no_adapter_or_outer_imports() -> None:
    source_path = Path(inspect.getsourcefile(sentences) or "")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    forbidden_prefixes = ("linguary.adapters", "linguary.web", "linguary.cli")
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(
        name.startswith(forbidden_prefixes) for name in imported
    ), f"Forbidden outer-layer import(s) found: {imported}"
