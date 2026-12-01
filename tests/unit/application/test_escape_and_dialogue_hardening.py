"""Unit tests for WS-1 hardening: literal escapes, paragraphs.py, and dialogue.py strict_v3."""

from __future__ import annotations

from dataclasses import replace

import pytest
from processing_fakes import (
    TARGET_LANGUAGE,
    make_block,
    make_block_result,
    make_hint,
    make_note,
    make_response,
    make_unit,
    make_validator,
    note_ids,
)

from linguary.application.llm_dto import (
    BlockResultResponse,
    FragmentAssistanceResponse,
    SegmentTranslationResponse,
    TranslationResultResponse,
)
from linguary.application.retry_policy import ResultValidationError
from linguary.application.validators.dialogue import dialogue_violation
from linguary.application.validators.paragraphs import paragraph_violation
from linguary.domain import (
    BlockSegment,
    BlockTreatment,
    BlockType,
    DocumentBlock,
    TranslationUnit,
    TreatmentPlan,
    TreatmentPlanItem,
)


def _validate(
    payload: TranslationResultResponse,
    *,
    unit: TranslationUnit,
    historical: bool = False,
    english_help: bool = False,
    validation_policy: str = "v3",
):
    return make_validator().validate(
        payload,
        unit=unit,
        target_language=TARGET_LANGUAGE,
        note_id_factory=note_ids(),
        historical=historical,
        english_help=english_help,
        validation_policy=validation_policy,
    )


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
                treatment=BlockTreatment.TRANSLATE,
                segment_treatments=treatments,
                sentence_indexes=tuple(range(len(treatments))),
            ),
        ),
    )
    return TranslationUnit.of_blocks(id="u-seg", blocks=(block,), plan=plan), block


def _check_dialogue(
    translated_text: str,
    *,
    source_text: str,
    target_language: str = "ru",
    block_type: BlockType = BlockType.PARAGRAPH,
    strict_v3: bool = True,
) -> str | None:
    block = replace(make_block(order=0, text=source_text), type=block_type)
    unit = make_unit((block,))
    payload = make_response((make_block_result(block, translated_text=translated_text),))
    return dialogue_violation(
        payload,
        target_language=target_language,
        unit=unit,
        strict_v3=strict_v3,
    )


@pytest.mark.parametrize("historical", [False, True])
def test_literal_escape_sequence_blocks_backslash_n_before_dash(historical: bool) -> None:
    """Case c2929e8b: literal `\\n` before a dash is rejected with `literal_escape_sequence`."""
    source = (
        "He looked round the quiet room. "
        "‘As there is little foolish wand-waving here, many of you will hardly believe this is magic.’"
    )
    leaked = (
        "Он оглядел погрузившуюся в тишину комнату. "
        "\\n— Поскольку глупого размахивания палочкой здесь почти не будет, "
        "многие из вас вряд ли поверят, что это магия."
    )
    block = make_block(order=0, text=source)
    unit = make_unit((block,))
    payload = make_response((make_block_result(block, translated_text=leaked),))

    with pytest.raises(ResultValidationError) as exc_info:
        _validate(payload, unit=unit, historical=historical, validation_policy="v1")

    error = exc_info.value
    assert error.violation is not None
    assert error.violation.rule_code == "literal_escape_sequence"
    assert error.violation.scope == "local"
    assert error.violation.block_ids == (block.id,)
    assert error.violation.safe_message == (
        "В ответе обнаружена буквальная escape-последовательность (\\n, \\r или \\t)"
    )


def test_literal_escape_checks_segments_hints_notes_excerpt_assistances_and_whole_token_source_guard() -> None:
    """Literal `\\n`/`\\r`/`\\t` are blocked across all 7 fields while exact source tokens are spared."""
    # 1a) segment.translated_text
    seg_unit, seg_block = _segmented_unit(
        ("First part of the speech. ", "Second part of the speech."),
        (BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE),
    )
    seg_payload = make_response(
        (
            BlockResultResponse(
                source_block_id=seg_block.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=None,
                segments=(
                    SegmentTranslationResponse(index=1, translated_text="Первая часть речи."),
                    SegmentTranslationResponse(index=2, translated_text="Вторая\\tчасть речи."),
                ),
            ),
        )
    )
    with pytest.raises(ResultValidationError) as seg_err:
        _validate(seg_payload, unit=seg_unit, validation_policy="v1")
    assert seg_err.value.violation is not None
    assert seg_err.value.violation.rule_code == "literal_escape_sequence"

    # 1b) hint.translation
    base_block = make_block(order=0, text="She opened the wooden gate slowly.")
    base_unit = make_unit((base_block,))
    hint_tr_payload = make_response(
        (
            make_block_result(
                base_block,
                translated_text="Она медленно открыла деревянную калитку.",
                glossary_hints=(
                    make_hint(original="gate", translation="калитка\\r", note="небольшие ворота"),
                ),
            ),
        )
    )
    with pytest.raises(ResultValidationError) as hint_tr_err:
        _validate(hint_tr_payload, unit=base_unit, validation_policy="v1")
    assert hint_tr_err.value.violation is not None
    assert hint_tr_err.value.violation.rule_code == "literal_escape_sequence"

    # 1c) hint.note
    hint_note_payload = make_response(
        (
            make_block_result(
                base_block,
                translated_text="Она медленно открыла деревянную калитку.",
                glossary_hints=(
                    make_hint(
                        original="gate",
                        translation="калитка",
                        note="небольшие\\tворота во дворе",
                    ),
                ),
            ),
        )
    )
    with pytest.raises(ResultValidationError) as hint_note_err:
        _validate(hint_note_payload, unit=base_unit, validation_policy="v1")
    assert hint_note_err.value.violation is not None
    assert hint_note_err.value.violation.rule_code == "literal_escape_sequence"

    # 1d) note.note
    note_body_payload = make_response(
        (
            make_block_result(
                base_block,
                translated_text="Она медленно открыла деревянную калитку.",
            ),
        ),
        language_notes=(
            make_note(
                base_block,
                original_excerpt="wooden gate",
                note="Здесь\\nобозначает садовую калитку.",
                translated_excerpt="деревянную калитку",
            ),
        ),
    )
    with pytest.raises(ResultValidationError) as note_body_err:
        _validate(note_body_payload, unit=base_unit, validation_policy="v1")
    assert note_body_err.value.violation is not None
    assert note_body_err.value.violation.rule_code == "literal_escape_sequence"

    # 1e) note.translated_excerpt
    note_excerpt_payload = make_response(
        (
            make_block_result(
                base_block,
                translated_text="Она медленно открыла деревянную калитку.",
            ),
        ),
        language_notes=(
            make_note(
                base_block,
                original_excerpt="wooden gate",
                note="Здесь обозначает садовую калитку.",
                translated_excerpt="деревянную\\rкалитку",
            ),
        ),
    )
    with pytest.raises(ResultValidationError) as note_excerpt_err:
        _validate(note_excerpt_payload, unit=base_unit, validation_policy="v1")
    assert note_excerpt_err.value.violation is not None
    assert note_excerpt_err.value.violation.rule_code == "literal_escape_sequence"

    # 1f) fragment_assistances[].text (english_help=True, scope="unit")
    assist_payload = TranslationResultResponse(
        blocks=(
            make_block_result(
                base_block,
                translated_text="Она медленно открыла деревянную калитку.",
            ),
        ),
        fragment_assistances=(
            FragmentAssistanceResponse(
                difficulty_id="diff-1",
                point_ids=("p1",),
                kind="russian_explanation",
                text="Краткое пояснение\\tс утечкой табуляции.",
            ),
        ),
    )
    with pytest.raises(ResultValidationError) as assist_err:
        _validate(assist_payload, unit=base_unit, english_help=True, validation_policy="v1")
    assert assist_err.value.violation is not None
    assert assist_err.value.violation.rule_code == "literal_escape_sequence"
    assert assist_err.value.violation.scope == "unit"

    # 2) Whole-token source guard: C:\new in source permits C:\new once, but never masks `\n— ...`
    path_block = make_block(order=0, text="He typed C:\\new into the terminal window.")
    path_unit = make_unit((path_block,))

    allowed_payload = make_response(
        (
            make_block_result(
                path_block,
                translated_text="Он ввёл C:\\new в окно терминала.",
            ),
        )
    )
    results = _validate(allowed_payload, unit=path_unit, validation_policy="v1")
    assert results[0].translated_text == "Он ввёл C:\\new в окно терминала."

    masked_leak_payload = make_response(
        (
            make_block_result(
                path_block,
                translated_text="Он ввёл C:\\new в окно терминала. \\n— Поскольку это важно.",
            ),
        )
    )
    with pytest.raises(ResultValidationError) as masked_err:
        _validate(masked_leak_payload, unit=path_unit, validation_policy="v1")
    assert masked_err.value.violation is not None
    assert masked_err.value.violation.rule_code == "literal_escape_sequence"

    bare_escape_payload = make_response(
        (
            make_block_result(
                path_block,
                translated_text="Он ввёл C:\\new и \\n перенос.",
            ),
        )
    )
    with pytest.raises(ResultValidationError) as bare_err:
        _validate(bare_escape_payload, unit=path_unit, validation_policy="v1")
    assert bare_err.value.violation is not None
    assert bare_err.value.violation.rule_code == "literal_escape_sequence"

    excess_count_payload = make_response(
        (
            make_block_result(
                path_block,
                translated_text="Он ввёл C:\\new и снова C:\\new в окно терминала.",
            ),
        )
    )
    with pytest.raises(ResultValidationError) as count_err:
        _validate(excess_count_payload, unit=path_unit, validation_policy="v1")
    assert count_err.value.violation is not None
    assert count_err.value.violation.rule_code == "literal_escape_sequence"


def test_paragraphs_allows_em_en_dash_interrupted_speech_and_two_author_inserts() -> None:
    """Cases fb53293b, 24d93e59 (interrupted dash quotes) and 5f190f11 (2 author inserts, 5 lines)."""
    # fb53293b: en-dash right before closing quote
    src_fb = "‘I need to concen–’ He caught sight of the owl on the sill."
    tr_fb = "— Мне нужно сосредото…\nОн заметил сову на подоконнике."
    assert paragraph_violation("fb53293b", source_text=src_fb, translated_text=tr_fb) is None

    # 24d93e59: space + en-dash before closing quote
    src_24 = "‘The best thing in the whole world –’ And he was off down the hall."
    tr_24 = "— Лучшее на всём белом свете…\nИ он умчался по коридору."
    assert paragraph_violation("24d93e59", source_text=src_24, translated_text=tr_24) is None

    # em-dash before closing quote
    src_em = "‘Wait—’ She slammed the heavy oak door."
    tr_em = "— Подожди…\nОна захлопнула тяжёлую дубовую дверь."
    assert paragraph_violation("em-dash", source_text=src_em, translated_text=tr_em) is None

    # 5f190f11: 2 pairs of speech -> author -> speech (5 lines total, 4 extra lines)
    src_5f = (
        "‘Look at this.’ He held up the silver key. "
        "‘Where did you find it?’ She stepped closer. "
        "‘Under the old stone.’"
    )
    tr_5f = (
        "— Посмотри на это.\n"
        "Он поднял серебряный ключ.\n"
        "— Где ты его нашёл?\n"
        "Она подошла ближе.\n"
        "— Под старым камнем."
    )
    assert paragraph_violation("5f190f11", source_text=src_5f, translated_text=tr_5f) is None

    # Absorbing an extra 6th line beyond max_extra is still rejected
    tr_5f_absorbed = tr_5f + "\nПотом они вышли в сад."
    assert paragraph_violation("5f190f11", source_text=src_5f, translated_text=tr_5f_absorbed) is not None

    # 3 author inserts with resumed quotes (7 lines, 3 non-dash extra lines) also allowed
    src_three = (
        "‘One.’ He nodded. ‘Two.’ She sighed. ‘Three.’ He smiled. ‘Four.’"
    )
    tr_three = (
        "— Раз.\n"
        "Он кивнул.\n"
        "— Два.\n"
        "Она вздохнула.\n"
        "— Три.\n"
        "Он улыбнулся.\n"
        "— Четыре."
    )
    assert paragraph_violation("three-pairs", source_text=src_three, translated_text=tr_three) is None


def test_dialogue_strict_v3_newline_dash_after_lowercase_attribution_respects_source_structure() -> None:
    """Rejects `\\n— ` after lowercase remark when source resumes speech directly; spares authorial sentences."""
    src_direct = "‘Hogwarts, dear?’ she said, when Harry started to speak. ‘Got the lot here.’"
    bad_tr = (
        "— В Хогвартс, дорогой? — сказала она, когда Гарри начал было говорить.\n"
        "— У нас тут всё найдётся."
    )
    good_tr = (
        "— В Хогвартс, дорогой? — сказала она, когда Гарри начал было говорить. "
        "— У нас тут всё найдётся."
    )

    assert _check_dialogue(bad_tr, source_text=src_direct, strict_v3=False) is None
    assert _check_dialogue(bad_tr, source_text=src_direct, strict_v3=True) is not None
    assert _check_dialogue(good_tr, source_text=src_direct, strict_v3=True) is None

    # Guard rails: non-ru, POEM, and multi-paragraph source are skipped
    assert _check_dialogue(bad_tr, source_text=src_direct, target_language="de", strict_v3=True) is None
    assert _check_dialogue(bad_tr, source_text=src_direct, block_type=BlockType.POEM, strict_v3=True) is None
    assert (
        _check_dialogue(
            bad_tr,
            source_text="‘Hogwarts, dear?’ she said.\n‘Got the lot here.’",
            strict_v3=True,
        )
        is None
    )

    # Standalone authorial sentence between quotes in source -> 0 false positives
    src_authorial = "‘Hello,’ he said. He turned away. ‘Goodbye.’"
    tr_authorial = "— Привет, — сказал он. Он отвернулся.\n— Прощай."
    assert _check_dialogue(tr_authorial, source_text=src_authorial, strict_v3=True) is None


def test_dialogue_strict_v3_missing_resumed_speech_dash_handles_abbreviations_and_colon() -> None:
    """Rejects missing `— ` after lowercase spoken remark when source resumes directly; handles Mr. and colons."""
    # 1) Case e79b213f / b6eb4c52: missing `— ` after spoken lowercase remark
    src_quirrell = "‘He is with me,’ said Quirrell quietly. ‘I met him when I was travelling.’"
    bad_quirrell = "— Он со мной, — тихо сказал Квиррелл. Я встретил его во время путешествия."
    good_quirrell = "— Он со мной, — тихо сказал Квиррелл. — Я встретил его во время путешествия."

    assert _check_dialogue(bad_quirrell, source_text=src_quirrell, strict_v3=False) is None
    assert _check_dialogue(bad_quirrell, source_text=src_quirrell, strict_v3=True) is not None
    assert _check_dialogue(good_quirrell, source_text=src_quirrell, strict_v3=True) is None

    # 2) Abbreviation `Mr.` in source attribution must not hide the resumed quote
    src_abbrev = "‘Hello,’ said Mr. Dursley. ‘Go away.’"
    bad_abbrev = "— Привет, — сказал мистер Дёрсли. Уходите."
    good_abbrev = "— Привет, — сказал мистер Дёрсли. — Уходите."

    assert _check_dialogue(bad_abbrev, source_text=src_abbrev, strict_v3=True) is not None
    assert _check_dialogue(good_abbrev, source_text=src_abbrev, strict_v3=True) is None

    # 3) Colon + guillemets and standalone authorial sentence in source pass
    colon_tr = "— Привет, — сказал он и добавил: «Уходите»."
    assert _check_dialogue(colon_tr, source_text=src_abbrev, strict_v3=True) is None

    src_authorial = "‘Hello,’ he said. He turned away. ‘Goodbye.’"
    tr_authorial = "— Привет, — сказал он. Он отвернулся."
    assert _check_dialogue(tr_authorial, source_text=src_authorial, strict_v3=True) is None
