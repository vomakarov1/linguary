"""Unit tests for inline italic `<i>…</i>` support across all 9 validators (Task 2)."""

from __future__ import annotations

import pytest

from linguary.application.llm_dto import (
    BlockResultResponse,
    FragmentAssistanceResponse,
    GlossaryHintResponse,
    LanguageNoteResponse,
    SegmentTranslationResponse,
    TranslationResultResponse,
)
from linguary.application.retry_policy import ResultValidationError
from linguary.application.validators.content_plan import (
    resolve_fragment_assistances,
    validate_note_sources,
)
from linguary.application.validators.dialogue import dialogue_violation
from linguary.application.validators.language import (
    language_violation,
    translation_quality_warnings,
)
from linguary.application.validators.mixed_script import (
    mixed_script_violation,
    mixed_script_word,
)
from linguary.application.validators.paragraphs import paragraph_violation
from linguary.application.validators.repetition import repetition_warning
from linguary.application.validators.result import TranslationResultValidator
from linguary.application.validators.tails import normalized_tail
from linguary.domain import (
    BlockProcessingResult,
    BlockSegment,
    BlockTreatment,
    BlockType,
    ConceptType,
    DocumentBlock,
    GlossarySnapshotEntry,
    InlineAnnotation,
    InlineAnnotationType,
    LanguageNote,
    ResultWarningKind,
    SourceReference,
    TermStatus,
    TranslationUnit,
    TreatmentPlan,
    TreatmentPlanItem,
)
from linguary.domain.content_plan import (
    ContentPlan,
    Difficulty,
    RequiredPoint,
    SourceAnchor,
)


def _validator() -> TranslationResultValidator:
    return TranslationResultValidator(
        target_language_min_share=0.6,
        language_check_min_length=5,
        repetition_ngram_size=3,
        repetition_min_repeats=3,
    )


def _note_ids():
    counter = 0

    def factory() -> str:
        nonlocal counter
        counter += 1
        return f"ln-ch01-{counter:03d}"

    return factory


def _make_block(
    text: str,
    *,
    order: int = 0,
    block_type: BlockType = BlockType.PARAGRAPH,
    inline_annotations: tuple[InlineAnnotation, ...] = (),
    segments: tuple[BlockSegment, ...] = (),
) -> DocumentBlock:
    return DocumentBlock.create(
        document_id="book-italics",
        section_id="sec-1",
        type=block_type,
        order=order,
        text=text,
        source_reference=SourceReference("ch1.xhtml", f"/body/p[{order + 1}]"),
        inline_annotations=inline_annotations,
        segments=segments,
    )


def _make_unit(
    block: DocumentBlock,
    *,
    treatment: BlockTreatment = BlockTreatment.TRANSLATE,
    segment_treatments: tuple[BlockTreatment, ...] = (),
) -> TranslationUnit:
    if segment_treatments:
        plan = TreatmentPlan(
            section_id=block.section_id,
            items=(
                TreatmentPlanItem(
                    block_id=block.id,
                    treatment=treatment,
                    segment_treatments=segment_treatments,
                    sentence_indexes=tuple(seg.sentence_index for seg in block.segments),
                ),
            ),
        )
    else:
        plan = TreatmentPlan.of_treatments(
            block.section_id,
            ((block.id, treatment),),
        )
    return TranslationUnit.of_blocks(id="u-italics", blocks=(block,), plan=plan)


class TestTailsNormalizationWithItalics:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("<i>Он сказал:—</i>", "<i>Он сказал:</i>"),
            ("<i>Он сказал: — </i>", "<i>Он сказал:</i>"),
            ("<i>Подожди....</i>", "<i>Подожди…</i>"),
            ("<i>Подожди.....</i>", "<i>Подожди…</i>"),
            ("Он сказал:—", "Он сказал:"),
            ("Подожди....", "Подожди…"),
        ],
    )
    def test_preserves_closing_italic_tag(self, raw: str, expected: str) -> None:
        assert normalized_tail(raw) == expected


class TestRepetitionWithItalics:
    def test_italic_tags_are_not_counted_as_repeated_word_i(self) -> None:
        assert (
            repetition_warning(
                "<i>Нет</i>, <i>нет</i>, <i>нет</i>",
                ngram_size=3,
                min_repeats=3,
            )
            is None
        )

    def test_real_repetition_inside_italics_is_still_detected(self) -> None:
        warning = repetition_warning(
            "<i>очень тихий дом</i> <i>очень тихий дом</i> <i>очень тихий дом</i>",
            ngram_size=3,
            min_repeats=3,
        )
        assert warning is not None
        assert "очень тихий дом" in warning


class TestLanguageAndGluedPunctuation:
    def test_language_violation_strips_italics_before_min_length_check(self) -> None:
        block = _make_block(
            "OK",
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 2),),
        )
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="<i>OK</i>",
                ),
            )
        )
        # len("<i>OK</i>") == 9 > 5, but plain "OK" has len 2 <= 5 -> must NOT be rejected.
        assert (
            language_violation(
                payload,
                target_language="ru",
                min_share=0.6,
                min_length=5,
            )
            is None
        )

    def test_quality_warnings_strip_italics_before_all_checks(self) -> None:
        harry = GlossarySnapshotEntry(
            source_text="Harry Potter",
            translation="Гарри Поттер",
            type=ConceptType.PERSON,
            status=TermStatus.APPROVED,
        )
        wand = GlossarySnapshotEntry(
            source_text="wand",
            translation="палочка",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
        )
        source = "Harry Potter took a dozen wand cases and talked about You-Know-Who."
        translated = (
            "<i>Х.</i> Поттер взял со <i>собой</i> <i>десяток</i> прутьев, "
            "<i>что</i>-бы поговорить о <i>Сам-Знаешь-Кто</i>."
        )
        block = _make_block(source)
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text=translated,
                ),
            )
        )
        warnings = translation_quality_warnings(
            payload,
            unit=unit,
            target_language="ru",
            mandatory_glossary=(harry, wand),
        )
        joined = "\n".join(warnings)
        assert "десяток" in joined
        assert "что-бы" in joined
        assert "со собой" in joined
        assert "Сам-Знаешь-Кто" in joined
        assert "Х. Поттер" in joined
        assert "'wand'" in joined

        # Glossary term split by <i>…</i> matches cleanly without false mismatch warning
        matched_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text=(
                        "<i>Гарри Поттер</i> взял дюжину футляров для <i>палоч</i>ки "
                        "и поговорил о том самом волшебнике."
                    ),
                ),
            )
        )
        assert (
            translation_quality_warnings(
                matched_payload,
                unit=unit,
                target_language="ru",
                mandatory_glossary=(harry, wand),
            )
            == ()
        )

    @pytest.mark.parametrize(
        "translated",
        [
            "— Вы что?Хагрид выглядел ошеломлённым.— Слушайте сюда...",
            "Хагрид замолчал.Гарри посмотрел на него.",
            "— Стой!— крикнул он в темноту.",
            "— Подожди…— прошептал мальчик.",
            "— Подожди…Гарри уже ушёл.",
        ],
    )
    def test_glued_punctuation_emits_non_blocking_quality_warning(
        self, translated: str
    ) -> None:
        block = _make_block("Wait! Hagrid looked stunned. Listen here.")
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text=translated,
                ),
            )
        )
        warnings = translation_quality_warnings(payload, unit=unit, target_language="ru")
        assert len(warnings) >= 1
        assert any("склейка" in w.lower() or "пробел" in w.lower() for w in warnings)

    @pytest.mark.parametrize(
        "translated",
        [
            "— Вы что? Хагрид выглядел ошеломлённым. — Слушайте сюда…",
            "Письмо подписал А.Б. Поттер.",
            "Книгу написала Дж.К. Роулинг.",
            "Инициалы А.Б. и Дж.К. стоят в начале.",
            "И так далее и т.д. в тексте.",
        ],
    )
    def test_glued_punctuation_does_not_false_positive_on_initials_or_valid_prose(
        self, translated: str
    ) -> None:
        block = _make_block("A.B. Potter and J.K. Rowling wrote a note.")
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text=translated,
                ),
            )
        )
        warnings = translation_quality_warnings(payload, unit=unit, target_language="ru")
        assert warnings == ()


class TestMixedScriptAndParagraphsAndDialogueWithItalics:
    def test_mixed_script_detects_split_across_italic_tag_and_ignores_clean_italics(
        self,
    ) -> None:
        assert mixed_script_word("<i>Привет</i>, мир!") is None
        assert mixed_script_word("Selen<i>ой</i> Роу") == "Selenой"

        block = _make_block("Selena Rowe")
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="Selen<i>ой</i> Роу.",
                ),
            )
        )
        assert mixed_script_violation(payload) is not None

    def test_paragraph_violation_handles_italic_dialogue_lines_and_poems(self) -> None:
        src = "'Hello!' He stood up."
        block = _make_block(src)
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="<i>— Привет!</i>\n<i>Он встал.</i>",
                ),
            )
        )
        assert paragraph_violation(payload, unit=unit, strict_line_preservation=True) is None

        poem = _make_block("First line\n\nSecond line", block_type=BlockType.POEM)
        poem_unit = _make_unit(poem)
        poem_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=poem.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="<i>Первая строка</i>\n\n<i>Вторая строка</i>",
                ),
            )
        )
        assert (
            paragraph_violation(poem_payload, unit=poem_unit, strict_line_preservation=True)
            is None
        )

    def test_dialogue_violation_checks_each_segment_with_stripped_italics(self) -> None:
        source = "‘Never say that. Stop right there.’"
        seg1 = BlockSegment(0, 17, 0)
        seg2 = BlockSegment(17, len(source), 1)
        block = _make_block(
            source,
            segments=(seg1, seg2),
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 1, 34),),
        )
        unit = _make_unit(
            block,
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE),
        )
        valid_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    segments=(
                        SegmentTranslationResponse(1, "<i>— Никогда так не говори.</i>"),
                        SegmentTranslationResponse(2, "<i>Стой прямо здесь.</i>"),
                    ),
                ),
            )
        )
        assert (
            dialogue_violation(
                valid_payload, target_language="ru", unit=unit, strict_v3=True
            )
            is None
        )

        # Stray leading dash wrapped in <i> on second segment inside one unbroken quote
        bad_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    segments=(
                        SegmentTranslationResponse(1, "<i>— Никогда так не говори.</i>"),
                        SegmentTranslationResponse(2, "<i>— Стой прямо здесь.</i>"),
                    ),
                ),
            )
        )
        assert (
            dialogue_violation(
                bad_payload, target_language="ru", unit=unit, strict_v3=True
            )
            is not None
        )

        # Post-quote narrative dash wrapped in <i> on second segment is caught under strict_v3
        narrative_src = "‘Hello!’ He stood up quickly."
        n_seg1 = BlockSegment(0, 9, 0)
        n_seg2 = BlockSegment(9, len(narrative_src), 1)
        n_block = _make_block(narrative_src, segments=(n_seg1, n_seg2))
        n_unit = _make_unit(
            n_block,
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE),
        )
        n_bad_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=n_block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    segments=(
                        SegmentTranslationResponse(1, "— Привет!"),
                        SegmentTranslationResponse(2, "<i>— Он быстро встал.</i>"),
                    ),
                ),
            )
        )
        assert (
            dialogue_violation(
                n_bad_payload, target_language="ru", unit=n_unit, strict_v3=True
            )
            is not None
        )


class TestResultValidatorInlineItalics:
    def test_accepts_valid_italics_on_terminal_punctuation_and_dialogue_dashes(
        self,
    ) -> None:
        for text, tr in (
            ("Wait for me!", "<i>Подожди меня!</i>"),
            ("‘Never!’", "<i>— Никогда!</i>"),
            ("‘Never!’", "— <i>Никогда!</i>"),
        ):
            block = _make_block(
                text,
                inline_annotations=(
                    InlineAnnotation(InlineAnnotationType.ITALIC, 0, len(text)),
                ),
            )
            unit = _make_unit(block)
            payload = TranslationResultResponse(
                blocks=(
                    BlockResultResponse(
                        source_block_id=block.id,
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text=tr,
                    ),
                )
            )
            results = _validator().validate(
                payload,
                unit=unit,
                target_language="ru",
                note_id_factory=_note_ids(),
                validation_policy="v3",
            )
            assert results[0].translated_text == tr
            assert results[0].warnings == ()

    def test_rejects_missing_terminal_punctuation_inside_italics(self) -> None:
        block = _make_block(
            "Wait for me!",
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 12),),
        )
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="<i>Подожди меня</i>",
                ),
            )
        )
        with pytest.raises(ResultValidationError) as exc_info:
            _validator().validate(
                payload,
                unit=unit,
                target_language="ru",
                note_id_factory=_note_ids(),
            )
        assert exc_info.value.violation is not None
        assert exc_info.value.violation.rule_code == "terminal_punctuation"

    @pytest.mark.parametrize(
        "bad_translation",
        [
            "<script>alert(1)</script> Привет.",
            '<i onclick="alert(1)">Привет.</i>',
            "<i>   </i>",
            "<i>Незакрытый курсив.",
            "<i>Вложенный <i>курсив</i>.</i>",
            "<i>Перенос\nстроки.</i>",
        ],
    )
    def test_rejects_invalid_inline_markup_before_content_violation(
        self, bad_translation: str
    ) -> None:
        # Multi-segment block with whole translated_text triggers content_violation if
        # invalid_inline_markup did not run first!
        source = "Hello there. Wait for me."
        block = _make_block(
            source,
            segments=(BlockSegment(0, 13, 0), BlockSegment(13, len(source), 1)),
            inline_annotations=(
                InlineAnnotation(InlineAnnotationType.ITALIC, 0, len(source)),
            ),
        )
        unit = _make_unit(
            block,
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE),
        )
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text=bad_translation,
                ),
            )
        )
        with pytest.raises(ResultValidationError) as exc_info:
            _validator().validate(
                payload,
                unit=unit,
                target_language="ru",
                note_id_factory=_note_ids(),
            )
        assert exc_info.value.violation is not None
        assert exc_info.value.violation.rule_code == "invalid_inline_markup"

    def test_rejects_invalid_inline_markup_in_segment_translation(self) -> None:
        source = "Hello there. Wait for me."
        block = _make_block(
            source,
            segments=(BlockSegment(0, 13, 0), BlockSegment(13, len(source), 1)),
            inline_annotations=(
                InlineAnnotation(InlineAnnotationType.ITALIC, 13, len(source)),
            ),
        )
        unit = _make_unit(
            block,
            segment_treatments=(BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
        )
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    segments=(
                        SegmentTranslationResponse(2, "<i>Подожди меня."),
                    ),
                ),
            )
        )
        with pytest.raises(ResultValidationError) as exc_info:
            _validator().validate(
                payload,
                unit=unit,
                target_language="ru",
                note_id_factory=_note_ids(),
            )
        assert exc_info.value.violation is not None
        assert exc_info.value.violation.rule_code == "invalid_inline_markup"
        assert "сегмента 2" in str(exc_info.value)

    def test_historical_true_skips_inline_markup_rejection(self) -> None:
        block = _make_block("Old text with angle brackets.")
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="Старый текст с <тег> и <i>незакрытым.",
                ),
            )
        )
        results = _validator().validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
            historical=True,
        )
        assert len(results) == 1
        assert "<тег>" in (results[0].translated_text or "")

    def test_strips_italics_deterministically_when_block_has_no_source_italics(
        self,
    ) -> None:
        block = _make_block("Never say that again.")
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="<i>Никогда</i> больше так не говори.",
                ),
            )
        )
        results = _validator().validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
        )
        assert results[0].translated_text == "Никогда больше так не говори."
        assert results[0].warnings == ()

    def test_allow_italics_is_computed_strictly_per_translate_segment(self) -> None:
        # Italic is ONLY in segment 1 (READ_AS_IS); segment 2 (TRANSLATE) has NO source italic!
        source = "Hello there. Wait for me right now."
        seg1 = BlockSegment(0, 13, 0)
        seg2 = BlockSegment(13, len(source), 1)
        block = _make_block(
            source,
            segments=(seg1, seg2),
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 5),),
        )
        unit = _make_unit(
            block,
            segment_treatments=(BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
        )
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    segments=(
                        SegmentTranslationResponse(2, "<i>Подожди</i> меня прямо сейчас."),
                    ),
                ),
            )
        )
        results = _validator().validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
        )
        assert results[0].segment_translations == (None, "Подожди меня прямо сейчас.")
        assert results[0].translated_text == "Подожди меня прямо сейчас."
        assert results[0].warnings == ()

    def test_warns_non_blocking_when_translate_block_loses_all_source_italics(
        self,
    ) -> None:
        block = _make_block(
            "Never say that again.",
            inline_annotations=(InlineAnnotation(InlineAnnotationType.EMPHASIS, 0, 5),),
        )
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="Никогда больше так не говори.",
                ),
            )
        )
        results = _validator().validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
        )
        assert results[0].translated_text == "Никогда больше так не говори."
        assert any(
            w.kind is ResultWarningKind.QUALITY and "курсив" in w.message.lower()
            for w in results[0].warnings
        )

    def test_warns_non_blocking_when_translate_segment_loses_source_italics(
        self,
    ) -> None:
        source = "Hello there. Wait for me right now."
        seg1 = BlockSegment(0, 13, 0)
        seg2 = BlockSegment(13, len(source), 1)
        block = _make_block(
            source,
            segments=(seg1, seg2),
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 13, 17),),
        )
        unit = _make_unit(
            block,
            segment_treatments=(BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
        )
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    segments=(
                        SegmentTranslationResponse(2, "Подожди меня прямо сейчас."),
                    ),
                ),
            )
        )
        results = _validator().validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
        )
        assert any(
            w.kind is ResultWarningKind.QUALITY and "курсив" in w.message.lower()
            for w in results[0].warnings
        )

    def test_strips_italics_from_hints_notes_and_fragment_assistances(self) -> None:
        block = _make_block(
            "Never say that again.",
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 5),),
        )
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="<i>Никогда</i> больше так не говори.",
                    glossary_hints=(
                        GlossaryHintResponse(
                            original="<i>Never</i>",
                            translation="<i>никогда</i>",
                            note="<i>усиление</i> отрицания",
                        ),
                    ),
                ),
            ),
            language_notes=(
                LanguageNoteResponse(
                    source_block_id=block.id,
                    original_excerpt="<i>Never</i> say",
                    note="<i>Эмфатическое</i> ударение на наречии.",
                    translated_excerpt="<i>Никогда</i> больше",
                ),
            ),
        )
        results = _validator().validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
        )
        hint = results[0].glossary_hints[0]
        assert hint.original == "Never"
        assert hint.translation == "никогда"
        assert hint.note == "усиление отрицания"

        note = results[0].language_notes[0]
        assert note.original_excerpt == "Never say"
        assert note.note == "Эмфатическое ударение на наречии."
        assert note.translated_excerpt == "Никогда больше"

    def test_strips_italics_from_fragment_assistances_in_validation_and_resolution(
        self,
    ) -> None:
        block = _make_block("He muttered something strange.")
        unit = _make_unit(block, treatment=BlockTreatment.READ_AS_IS)
        # 1) Service message split across <i> in fragment_assistances is still caught in result.py!
        leaked_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.READ_AS_IS,
                ),
            ),
            fragment_assistances=(
                FragmentAssistanceResponse(
                    difficulty_id="d1",
                    point_ids=("p1",),
                    kind="sentence_rephrase",
                    text="As an <i>AI language model</i>, I cannot help.",
                ),
            ),
        )
        with pytest.raises(ResultValidationError) as exc_info:
            _validator().validate(
                leaked_payload,
                unit=unit,
                target_language="ru",
                note_id_factory=_note_ids(),
                validation_policy="v2",
            )
        assert exc_info.value.violation is not None
        assert exc_info.value.violation.rule_code == "service_message_leak"

        # 2) Clean fragment assistance with <i> is stripped in resolve_fragment_assistances
        clean_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.READ_AS_IS,
                ),
            ),
            fragment_assistances=(
                FragmentAssistanceResponse(
                    difficulty_id="d1",
                    point_ids=("p1",),
                    kind="sentence_rephrase",
                    text="He spoke <i>quietly</i> in a strange way.",
                ),
            ),
        )
        results = _validator().validate(
            clean_payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
            validation_policy="v2",
        )
        plan = ContentPlan(
            difficulties=(
                Difficulty(
                    id="d1",
                    owner_block_id=block.id,
                    kind="vocabulary",
                    anchors=(SourceAnchor(block.id, 3, 11, "muttered"),),
                    priority="useful",
                    help_kind="explanation",
                    required_points=(RequiredPoint("p1", "meaning"),),
                ),
            ),
            version=3,
            profile="content-plan-v3",
        )
        resolved = resolve_fragment_assistances(
            plan,
            clean_payload,
            results,
            {block.id: block.text},
            owner_block_ids=(block.id,),
            validators_version=4,
            blocks=(block,),
        )
        assert resolved[block.id][0].text == "He spoke quietly in a strange way."

        # 3) Unresolved fragment assistance with text=None passes normalization cleanly
        unresolved_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.READ_AS_IS,
                ),
            ),
            fragment_assistances=(
                FragmentAssistanceResponse(
                    difficulty_id="d1",
                    point_ids=("p1",),
                    kind="unresolved",
                    text=None,
                ),
            ),
        )
        unresolved_results = _validator().validate(
            unresolved_payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
            validation_policy="v2",
        )
        assert len(unresolved_results) == 1


class TestContentPlanNoteSourcesWithItalics:
    def test_translated_excerpt_matches_across_italic_tag_boundaries(self) -> None:
        source = "He said never again to the boy."
        block = _make_block(
            source,
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 8, 13),),
        )
        result = BlockProcessingResult(
            block_id=block.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Он сказал <i>никогда</i> больше мальчику.",
            language_notes=(
                LanguageNote(
                    id="ln-1",
                    block_id=block.id,
                    original_excerpt="said never again",
                    note="Усиленный запрет в косвенной речи.",
                    translated_excerpt="сказал никогда больше",
                ),
            ),
        )
        validate_note_sources(
            (result,),
            {block.id: source},
            blocks={block.id: block},
            check_translated_excerpt=True,
        )


class TestInlineItalicsGuardrailsAndP0Regression:
    def test_missing_italics_warning_skipped_when_historical_or_english_help(self) -> None:
        block = _make_block(
            "Never say that again.",
            inline_annotations=(InlineAnnotation(InlineAnnotationType.ITALIC, 0, 5),),
        )
        unit = _make_unit(block)
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id=block.id,
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="Никогда больше так не говори.",
                ),
            )
        )

        # historical=True skips _missing_italics_warning
        hist_results = _validator().validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
            historical=True,
        )
        assert not any("курсив" in w.message.lower() for w in hist_results[0].warnings)

        # english_help=True via validate() skips _missing_italics_warning
        eh_results = _validator().validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
            english_help=True,
        )
        assert not any("курсив" in w.message.lower() for w in eh_results[0].warnings)

        # english_help=True via validator __init__ skips _missing_italics_warning
        eh_validator = TranslationResultValidator(
            target_language_min_share=0.6,
            language_check_min_length=5,
            repetition_ngram_size=3,
            repetition_min_repeats=3,
            english_help=True,
        )
        eh_init_results = eh_validator.validate(
            payload,
            unit=unit,
            target_language="ru",
            note_id_factory=_note_ids(),
        )
        assert not any("курсив" in w.message.lower() for w in eh_init_results[0].warnings)

    def test_invalid_inline_markup_is_splittable_failure_rule(self) -> None:
        from linguary.adapters.db.work_state import _SPLITTABLE_FAILURE_RULES, _is_splittable_violation

        assert "invalid_inline_markup" in _SPLITTABLE_FAILURE_RULES
        assert _is_splittable_violation({"rule_code": "invalid_inline_markup"}) is True

    @pytest.mark.asyncio
    async def test_block_processing_v3_restore_strips_inline_italics_from_hints_and_notes(
        self,
    ) -> None:
        from contextlib import contextmanager
        from types import SimpleNamespace
        from typing import Any, cast

        from linguary.application.block_processing import TranslationCall
        from linguary.application.context_builder import TranslationContext
        from linguary.application.llm_dto import HelpEvidenceResponse
        from linguary.application.ports.llm import LLMRequest, LLMResponse
        from linguary.application.retry_policy import RetryPolicy
        from linguary.application.validators.result import expectation_for_unit

        source = "Never[^1] touch that cursed cauldron."
        block = _make_block(
            source,
            inline_annotations=(
                InlineAnnotation(InlineAnnotationType.ITALIC, 0, 5),
                InlineAnnotation(
                    InlineAnnotationType.FOOTNOTE_REFERENCE, 5, 9, target="#fn1"
                ),
            ),
        )
        unit = _make_unit(block)
        plan = ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=(
                Difficulty(
                    id="d1",
                    owner_block_id=block.id,
                    kind="wordplay",
                    anchors=(SourceAnchor(block.id, 0, 5, "Never"),),
                    priority="useful",
                    help_kind="explanation",
                    required_points=(RequiredPoint("p1", "Усиление запрета."),),
                ),
            ),
        )
        request = LLMRequest.for_translation(
            instructions="Translate.",
            input_text="Translate.",
            block_aliases=(("b1", block.id),),
        )
        context = TranslationContext(
            section_id=block.section_id,
            unit_id=unit.id,
            request=request,
            block_ids_by_alias={"b1": block.id},
            expectation=expectation_for_unit(unit, target_language="ru"),
            content_plan=plan,
        )
        raw_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id="b1",
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="<i>Никогда</i>[^1] не трогай этот проклятый котёл.",
                    glossary_hints=(
                        GlossaryHintResponse(
                            original="<i>Never</i>[^1]",
                            translation="<i>никогда</i>",
                            note="<i>сильный</i> запрет",
                        ),
                    ),
                ),
            ),
            language_notes=(
                LanguageNoteResponse(
                    source_block_id="b1",
                    original_excerpt="<i>Never</i>[^1] touch",
                    note="Усиление запрета в предупреждении.",
                    translated_excerpt="<i>Никогда</i>[^1] не трогай",
                ),
            ),
            content_evidence=(
                HelpEvidenceResponse(
                    difficulty_id="d1",
                    point_id="p1",
                    artifact_kind="language_note.note",
                    source_block_id="b1",
                    artifact_index=0,
                    body_excerpt="Усиление запрета в предупреждении.",
                ),
            ),
        )

        class _StubClient:
            async def generate(self, request):
                return LLMResponse(
                    payload=raw_payload,
                    raw_content="{}",
                    provider="fake",
                    model="fake-m",
                )

        class _StubUoW:
            @contextmanager
            def transaction(self):
                yield SimpleNamespace(
                    runs=SimpleNamespace(active_for_book=lambda _b: None),
                    work=SimpleNamespace(result_bindings=lambda _r, block_ids=None: {}),
                )

        async def _noop_sleep(_seconds: float) -> None:
            return None

        call = TranslationCall(
            unit_of_work=cast(Any, _StubUoW()),
            llm_client=cast(Any, _StubClient()),
            retry_policy=RetryPolicy(max_attempts=1),
            validator=_validator(),
            sleep=_noop_sleep,
        )
        res = await call.request(
            context,
            unit=unit,
            target_language="ru",
            note_ids=_note_ids(),
            source_texts={block.id: source},
        )
        saved = res.results[0]
        assert saved.translated_text == "<i>Никогда</i>[^1] не трогай этот проклятый котёл."
        # Footnote marker [^1] preserved, but <i>/</i> NEVER restored into hints or notes!
        assert saved.glossary_hints[0].original == "Never[^1]"
        assert "<i>" not in saved.glossary_hints[0].original
        assert saved.language_notes[0].original_excerpt == "Never[^1] touch"
        assert saved.language_notes[0].translated_excerpt == "Никогда[^1] не трогай"
        assert "<i>" not in saved.language_notes[0].original_excerpt
        assert "<i>" not in (saved.language_notes[0].translated_excerpt or "")
