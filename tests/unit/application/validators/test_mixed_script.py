"""WP3 unit tests for formula Cyrillic tail exceptions in `mixed_script.py`."""

from __future__ import annotations

import pytest

from linguary.application.llm_dto import (
    BlockResultResponse,
    LanguageNoteResponse,
    TranslationResultResponse,
)
from linguary.application.validators.mixed_script import note_language_leak_violation
from linguary.domain import BlockTreatment


def _check_note(note_text: str) -> str | None:
    payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                source_block_id="b-1",
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Обычный русский перевод предложения.",
            ),
        ),
        language_notes=(
            LanguageNoteResponse(
                source_block_id="b-1",
                original_excerpt="formula",
                note=note_text,
            ),
        ),
    )
    return note_language_leak_violation(payload, target_language="ru")


@pytest.mark.parametrize(
    "note_text",
    [
        pytest.param("Формула «the P + 1-го» описывает порядок.", id="the-P-plus-1-go"),
        pytest.param("Схема «from P + 1-го» передаёт сдвиг.", id="from-P-plus-1-go"),
        pytest.param("Запись «P + 1-го» встречается в условии.", id="bare-P-plus-1-go"),
        pytest.param("Модель «have + 3-я форма глагола» для перфекта.", id="have-plus-3-ya-forma"),
        pytest.param("Конструкция «used to + инфинитив» для привычки.", id="used-to-plus-infinitive"),
    ],
)
def test_note_language_leak_allows_spaced_plus_formula_with_cyrillic_ending(
    note_text: str,
) -> None:
    assert _check_note(note_text) is None


@pytest.mark.parametrize(
    "note_text",
    [
        pytest.param(
            "Оборот «A+ student и учитель» смешивает два языка.",
            id="grade-a-plus-student-and-cyrillic",
        ),
        pytest.param(
            "Оборот «A + student и учитель» смешивает два языка.",
            id="spaced-plus-latin-then-cyrillic",
        ),
        pytest.param(
            "Оборот «A+ 1-го student» без пробела перед плюсом.",
            id="unspaced-plus-digits-cyrillic",
        ),
        pytest.param(
            "Оборот «A+ учитель и student» без пробела перед плюсом.",
            id="unspaced-plus-cyrillic-then-latin",
        ),
    ],
)
def test_note_language_leak_rejects_non_formula_plus_leaks(note_text: str) -> None:
    assert _check_note(note_text) is not None


@pytest.mark.parametrize(
    "note_text",
    [
        pytest.param('Фраза "the boy ‘выжил’ here" означает чудо.', id="straight-double-with-single-cyrillic"),
        pytest.param('Фраза “the boy "выжил" here” означает чудо.', id="curly-double-with-straight-cyrillic"),
    ],
)
def test_note_language_leak_rejects_nested_cyrillic_inside_english_quotes(
    note_text: str,
) -> None:
    assert _check_note(note_text) is not None
