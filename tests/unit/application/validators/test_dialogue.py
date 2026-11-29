"""WP3 unit tests for Russian dialogue hybrid and parenthetical-dash validation."""

from __future__ import annotations

from dataclasses import replace

import pytest

from linguary.application.llm_dto import BlockResultResponse, TranslationResultResponse
from linguary.application.validators.dialogue import dialogue_violation
from linguary.domain import (
    BlockTreatment,
    BlockType,
    DocumentBlock,
    InlineAnnotation,
    InlineAnnotationType,
    SourceReference,
    TranslationUnit,
    TreatmentPlan,
)


def _check(
    translated_text: str,
    *,
    source_text: str | None = '"Hello," he said.',
    inline_annotations: tuple[InlineAnnotation, ...] = (),
    strict_v3: bool = False,
) -> str | None:
    block = DocumentBlock.create(
        document_id="book-wp3",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=source_text or "",
        source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
    )
    if inline_annotations:
        block = replace(block, inline_annotations=inline_annotations)
    unit = (
        TranslationUnit.of_blocks(
            id="u-1",
            blocks=(block,),
            plan=TreatmentPlan.of_treatments(
                block.section_id, ((block.id, BlockTreatment.TRANSLATE),)
            ),
        )
        if source_text is not None
        else None
    )
    payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                source_block_id=block.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=translated_text,
            ),
        )
    )
    return dialogue_violation(
        payload,
        target_language="ru",
        unit=unit,
        strict_v3=strict_v3,
    )


@pytest.mark.parametrize(
    ("translated_text", "source_text"),
    [
        pytest.param(
            "— «Нимбус-2000»!",
            "'A Nimbus Two Thousand!'",
            id="brand-with-digit-hyphen-and-article",
        ),
        pytest.param(
            "— «Нимбус-2000»! — воскликнул Рон.",
            "'A Nimbus Two Thousand!' Ron exclaimed.",
            id="brand-with-exclamation-and-attribution",
        ),
        pytest.param(
            "— «Нимбус-2000», — прошептал Гарри.",
            "'A Nimbus Two Thousand,' Harry whispered.",
            id="brand-with-comma-and-attribution",
        ),
        pytest.param(
            "— «Нимбус-2000»!",
            "'Nimbus Two Thousand!'",
            id="brand-with-digit-hyphen-without-article",
        ),
        pytest.param(
            "— «Комета-260»",
            "'Comet Two Sixty'",
            id="comet-260-brand",
        ),
        pytest.param(
            "— «Ежедневный пророк»!",
            "'The Daily Prophet!'",
            id="title-from-source-article-and-capwords",
        ),
        pytest.param(
            "— «Ежедневный пророк» написал об этом, — сказал он.",
            "'The Daily Prophet wrote about it,' he said.",
            id="leading-article-title-followed-by-more-speech",
        ),
        pytest.param(
            "— «Квиддич» — это игра, — сказал он.",
            "‘“Quidditch” is a game,’ he said.",
            id="nested-quotes-in-source",
        ),
        pytest.param(
            "— «Олух! Пузырь! Остаток! Уловка!» — сказал Дамблдор.",
            "‘“Nitwit! Blubber! Oddment! Tweak!”’ said Dumbledore.",
            id="dumbledore-nested-quote-with-punctuation",
        ),
        pytest.param(
            "— «История магии»!",
            "'*History of Magic*!'",
            id="markdown-italic-in-source-quote",
        ),
        pytest.param(
            "— «История магии» — скучный предмет, — сказал Рон.",
            "'*History of Magic* is boring,' Ron said.",
            id="leading-markdown-italic-title-followed-by-more-speech",
        ),
    ],
)
def test_dialogue_allows_leading_dash_before_quoted_title_brand_or_nested_quote(
    translated_text: str, source_text: str
) -> None:
    assert _check(translated_text, source_text=source_text, strict_v3=False) is None
    assert _check(translated_text, source_text=source_text, strict_v3=True) is None


def test_dialogue_allows_leading_dash_guillemet_when_source_has_inline_italic_annotation() -> None:
    source = "'History of Magic!'"
    italic = InlineAnnotation(
        type=InlineAnnotationType.ITALIC,
        start=1,
        end=len("History of Magic") + 1,
    )
    assert (
        _check(
            "— «История магии»!",
            source_text=source,
            inline_annotations=(italic,),
            strict_v3=True,
        )
        is None
    )


def test_dialogue_rejects_leading_dash_guillemet_when_inline_italic_is_only_single_emphasis() -> None:
    source = "'You must come,' he said."
    italic = InlineAnnotation(
        type=InlineAnnotationType.ITALIC,
        start=source.index("must"),
        end=source.index("must") + len("must"),
    )
    assert (
        _check(
            "— «Ты должен прийти», — сказал он.",
            source_text=source,
            inline_annotations=(italic,),
            strict_v3=False,
        )
        is not None
    )
    assert (
        _check(
            "— «Ты должен прийти», — сказал он.",
            source_text=source,
            inline_annotations=(italic,),
            strict_v3=True,
        )
        is not None
    )


@pytest.mark.parametrize(
    ("translated_text", "source_text"),
    [
        pytest.param(
            "— «Гарри Поттер»! — воскликнул он.",
            "'Harry Potter!' he exclaimed.",
            id="character-name-hybrid-exclamation",
        ),
        pytest.param(
            "— «Гарри Поттер», — воскликнул он.",
            "'Harry Potter,' he exclaimed.",
            id="character-name-hybrid-comma",
        ),
        pytest.param(
            "— «Гарри Поттер»!",
            "'Harry Potter!'",
            id="character-name-hybrid-standalone",
        ),
        pytest.param(
            "— «Привет!» — крикнули Дурсли.",
            '"Hello!" The Dursleys shouted.',
            id="article-proper-noun-outside-quote-does-not-excuse-hybrid",
        ),
        pytest.param(
            "— «Мальчик!» — крикнул он.",
            '"The boy!" he shouted.',
            id="lowercase-noun-after-article-does-not-excuse-hybrid",
        ),
        pytest.param(
            "— «Кто-нибудь видел мою книгу?» — спросил он.",
            "'Has anyone seen my book?' he asked.",
            id="russian-particle-hyphen-with-question-mark",
        ),
        pytest.param(
            "— «Кто-нибудь видел мою книгу», — спросил он.",
            "'Has anyone seen my book,' he asked.",
            id="russian-particle-nibud-without-end-punct",
        ),
        pytest.param(
            "— «Всё-таки по-моему это правда», — сказал он.",
            "'Still, in my opinion it is true,' he said.",
            id="russian-particles-taki-and-po-prefix",
        ),
        pytest.param(
            "— «Во-первых, нет», — ответил он.",
            "'First of all, no,' he replied.",
            id="russian-vo-prefix-hyphen",
        ),
        pytest.param(
            "— «Что-то случилось», — прошептал он.",
            "'Something happened,' he whispered.",
            id="russian-to-particle-hyphen",
        ),
        pytest.param(
            "— «Скажи-ка мне», — попросил он.",
            "'Tell me,' he asked.",
            id="russian-ka-particle-hyphen",
        ),
        pytest.param(
            "— «Где-либо здесь», — сказал он.",
            "'Somewhere here,' he said.",
            id="russian-libo-particle-hyphen",
        ),
        pytest.param(
            "— «Мистер Дёрсли пришёл», — сказал он.",
            "'Mr Dursley came,' he said.",
            id="plain-dialogue-sentence-with-attribution",
        ),
        pytest.param(
            "— «Я вчера видел Дурслей», — сказал Гарри.",
            "'I saw the Dursleys yesterday,' Harry said.",
            id="mid-sentence-the-dursleys-must-not-excuse-hybrid",
        ),
        pytest.param(
            "— «Дурсли пришли сюда», — сказал Гарри.",
            "'The Dursleys came here,' Harry said.",
            id="leading-the-dursleys-single-proper-noun-must-not-excuse-hybrid",
        ),
        pytest.param(
            "— «Ежедневный пророк пришёл», — сказал он.",
            "'The Daily Prophet came,' he said.",
            id="article-title-plus-verb-wrapped-as-full-speech-hybrid",
        ),
        pytest.param(
            "— «Ты должен прийти», — сказал он.",
            "'You *must* come,' he said.",
            id="mid-sentence-markdown-italic-emphasis-must-not-excuse-hybrid",
        ),
        pytest.param(
            "— «Ты должен прийти», — сказал он.",
            "'*You* must come,' he said.",
            id="leading-single-word-italic-emphasis-must-not-excuse-hybrid",
        ),
    ],
)
def test_dialogue_still_rejects_true_leading_dash_guillemet_hybrids(
    translated_text: str, source_text: str
) -> None:
    assert _check(translated_text, source_text=source_text, strict_v3=False) is not None
    assert _check(translated_text, source_text=source_text, strict_v3=True) is not None


@pytest.mark.parametrize(
    ("translated_text", "source_text"),
    [
        pytest.param(
            "— например, … — «Привет»",
            "for example, ... — Hello",
            id="line-initial-parenthetical-ellipsis-dash-guillemet",
        ),
        pytest.param(
            "Он вспомнил — например, вчера, — «Привет».",
            'He recalled — for instance, yesterday — "Hello."',
            id="mid-sentence-parenthetical-comma-dash-guillemet",
        ),
        pytest.param(
            "Когда они вошли, — а вошли они тихо, — «История магии» лежала на столе.",
            "When they entered — and they entered quietly — A History of Magic lay on the table.",
            id="subordinate-clause-parenthetical-dash-guillemet",
        ),
        pytest.param(
            "— Да, — сказал он, — «Завтра» — вот что он написал.",
            "“Yes,” he said, “ ‘Tomorrow’ is what he wrote.”",
            id="comma-dash-guillemet-with-nested-quotes-in-source",
        ),
    ],
)
def test_dialogue_allows_parenthetical_dash_and_nested_quotes_after_non_colon_punct(
    translated_text: str, source_text: str
) -> None:
    assert _check(translated_text, source_text=source_text, strict_v3=False) is None
    assert _check(translated_text, source_text=source_text, strict_v3=True) is None


@pytest.mark.parametrize(
    ("translated_text", "source_text"),
    [
        pytest.param(
            "Он сказал: — «Привет».",
            'He said, "Hello."',
            id="colon-dash-guillemet-plain",
        ),
        pytest.param(
            "Он сказал: — «Привет».",
            "He said, “She shouted ‘Hello’.”",
            id="colon-dash-guillemet-even-with-nested-quotes-in-source",
        ),
        pytest.param(
            "Он сказал — и добавил: — «Привет».",
            "He said — and added: “She shouted ‘Hello’.”",
            id="colon-dash-guillemet-even-with-earlier-dash-and-nested-quotes",
        ),
        pytest.param(
            "— Да, — сказал он, — «но завтра».",
            '"Yes," he said, "but tomorrow."',
            id="dialogue-attribution-comma-dash-guillemet-without-nested-quotes",
        ),
        pytest.param(
            "— Привет! — «Как дела?»",
            '"Hello!" "How are you?"',
            id="two-speech-lines-exclamation-dash-guillemet",
        ),
    ],
)
def test_dialogue_rejects_colon_dash_guillemet_and_non_parenthetical_hybrids(
    translated_text: str, source_text: str
) -> None:
    assert _check(translated_text, source_text=source_text, strict_v3=False) is not None
    assert _check(translated_text, source_text=source_text, strict_v3=True) is not None
