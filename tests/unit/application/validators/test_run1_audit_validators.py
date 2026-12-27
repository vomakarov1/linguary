"""Unit tests for Run 1 audit hardening of WS-1 validators."""

from __future__ import annotations

from pathlib import Path

import pytest

from linguary.application.llm_dto import (
    BlockResultResponse,
    LanguageNoteResponse,
    TranslationResultResponse,
)
from linguary.application.reader_text import (
    ReaderTextError,
    _split_sentences,
    validate_a2_summary,
)
from linguary.application.retry_policy import ResultValidationError, violation_of
from linguary.application.validators.content_plan import (
    _original_excerpt_spans,
    artifact_key,
    resolve_content_coverage,
    resolve_response_evidence,
    validate_note_sources,
    validate_saved_content_coverage,
)
from linguary.application.validators.language import translation_quality_warnings
from linguary.application.validators.mixed_script import (
    _has_cyrillic_in_english_quote,
    note_language_leak_violation,
)
from linguary.domain import (
    BlockProcessingResult,
    BlockSegment,
    BlockTreatment,
    BlockType,
    ConceptType,
    DocumentBlock,
    GlossaryHint,
    GlossarySnapshotEntry,
    LanguageNote,
    SourceReference,
    TermStatus,
    TranslationUnit,
    TreatmentPlan,
)
from linguary.domain.content_plan import (
    ContentEvidence,
    ContentPlan,
    Difficulty,
    HelpEvidence,
    RequiredPoint,
    SourceAnchor,
)


class _EnDetector:
    def probability_for_language(self, text: str, language_code: str) -> float | None:
        return 1.0


def test_a2_summary_plural_nouns_and_present_simple_guards() -> None:
    detector = _EnDetector()
    # Run 1 false positives and newly supported irregular/PP forms must pass:
    s1 = "One strange Tuesday, owls, shooting stars, and whispers about You-Know-Who worried Mr Dursley."
    s4 = "Loud knocks woke Dudley, and Uncle Vernon ran in with a gun."
    s_read_past = "He had read the old letter at No. 4 Privet Drive and had woken early."
    s_read_pp = "He has read the old letter and has woken early."
    s_obj_plural = "He heard loud whispers in the dark."
    s_trans_looks = "The strange looks worried him."
    for ok in (s1, s4, s_read_past, s_read_pp, s_obj_plural, s_trans_looks):
        validate_a2_summary(
            ok,
            source_texts=(ok,),
            source_language="en",
            language_detector=detector,
        )

    # Real Present Simple MUST STILL FAIL:
    for bad in (
        "Ron knocks on closed doors.",
        "Harry watches scared children.",
        "Harry looks tired.",
        "The boy watches scared children.",
        "The old man looks tired.",
        "The boy looks scared.",
        "The boy looks worried.",
        "The boy looks surprised.",
        "The boy looks lost.",
        "The boy looks worried about his friend.",
        "He ran and looks scared.",
        "He opened the door and knocks until someone answered.",
        "He sat down and reads after the bell rang.",
        "Harry knocks to let Ron in.",
        "Harry opened the door and knocks on closed doors.",
        "Harry picks a red rose.",
    ):
        with pytest.raises(ReaderTextError) as exc_info:
            validate_a2_summary(
                bad,
                source_texts=(bad,),
                source_language="en",
                language_detector=detector,
            )
        assert exc_info.value.reason_code == "a2_summary_present_tense_not_allowed", bad
        violation = violation_of(exc_info.value)
        assert violation.scope == "unit"
        assert "a2_summary_present_tense_not_allowed" in violation.safe_message
        assert len(violation.safe_message) <= 240


def test_split_sentences_protects_abbreviations_and_lowercase_ellipsis() -> None:
    assert len(_split_sentences("He lived at No. 4 Privet Drive.")) == 1
    assert len(_split_sentences("He brought pets, e.g. owls and cats.")) == 1
    assert len(_split_sentences("He loved magic, i.e. spells and potions.")) == 1
    assert len(_split_sentences("He waited... and then ran inside.")) == 1
    assert len(_split_sentences("He waited… and then ran inside.")) == 1
    assert len(_split_sentences("He waited... Then he ran inside.")) == 2
    assert len(_split_sentences("He shouted No. Then he ran inside.")) == 2


def test_reader_text_error_scope_and_safe_message_truncation() -> None:
    long_detail = "подробность " * 40
    unit_err = ReaderTextError("a2_summary_too_many_sentences", detail=long_detail)
    assert unit_err.violation is not None
    assert unit_err.violation.scope == "unit"
    assert unit_err.violation.block_ids == ()
    assert unit_err.violation.safe_message.startswith("a2_summary_too_many_sentences: ")
    assert len(unit_err.violation.safe_message) <= 240

    local_err = ReaderTextError("required_help_erased", kind="language_note.note", block_id="b1", detail="пусто")
    assert local_err.violation is not None
    assert local_err.violation.scope == "local"
    assert local_err.violation.block_ids == ("b1",)
    assert local_err.violation.safe_message == "required_help_erased: пусто"


def test_gapped_original_excerpt_passes_all_content_plan_validators() -> None:
    source = "’Scuse me, he said. Only I got here late, an ’undred miles away."
    excerpt = "’Scuse me … Only I got … an ’undred"
    spans = _original_excerpt_spans(source, excerpt)
    assert spans is not None and len(spans) == 3
    assert spans[0][0] < spans[1][0] < spans[2][0]

    # Literal ellipsis present verbatim in source still resolves as single span:
    literal = _original_excerpt_spans("He whispered, 'Wait…' and stopped.", "Wait…")
    assert literal is not None and len(literal) == 1

    # Boundary guards: 1-char part, >max_parts, gap > max_gap_chars, reversed order
    assert _original_excerpt_spans(source, "a … an ’undred") is None
    assert _original_excerpt_spans(source, "’Scuse … me … Only … got … ’undred") is None
    assert _original_excerpt_spans(source, "’Scuse me … an ’undred", max_gap_chars=10) is None
    assert _original_excerpt_spans(source, "an ’undred … ’Scuse me") is None

    note = LanguageNote(
        id="n1",
        block_id="b1",
        original_excerpt=excerpt,
        note="Разговорное сокращение гласных и согласных в речи персонажа.",
        translated_excerpt="Извините … Только я … сотню",
    )
    result = BlockProcessingResult(
        "b1",
        BlockTreatment.TRANSLATE,
        translated_text="Извините, сказал он. Только я приехал поздно, за сотню миль отсюда.",
        language_notes=(note,),
    )
    validate_note_sources((result,), {"b1": source}, check_translated_excerpt=True)

    # Reversed order or missing part MUST fail:
    bad_note = LanguageNote(
        id="n2",
        block_id="b1",
        original_excerpt="an ’undred … ’Scuse me",
        note="Порядок нарушен.",
    )
    bad_result = BlockProcessingResult(
        "b1",
        BlockTreatment.TRANSLATE,
        translated_text="Извините.",
        language_notes=(bad_note,),
    )
    with pytest.raises(ResultValidationError, match="цитата языковой заметки отсутствует"):
        validate_note_sources((bad_result,), {"b1": source})

    # Mixed block: gapped original_excerpt in TRANSLATE segment still validates translated_excerpt:
    mixed_source = f"The storm raged outside. {source}"
    cut = mixed_source.index("’Scuse")
    mixed_block = DocumentBlock.create(
        document_id="book-1",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=mixed_source,
        source_reference=SourceReference("sec-1.xhtml", "/body/p[1]"),
        segments=(
            BlockSegment(0, cut, 0),
            BlockSegment(cut, len(mixed_source), 1),
        ),
    )
    mixed_ok = BlockProcessingResult(
        mixed_block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Извините, сказал он. Только я приехал поздно, за сотню миль отсюда.",
        glossary_hints=(GlossaryHint("storm", "буря"),),
        segment_treatments=(BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE),
        segment_translations=(None, "Извините, сказал он. Только я приехал поздно, за сотню миль отсюда."),
        language_notes=(
            LanguageNote(
                "n3",
                mixed_block.id,
                excerpt,
                "Разговорное произношение персонажа.",
                "Извините … Только я … сотню",
            ),
        ),
    )
    validate_note_sources(
        (mixed_ok,),
        {mixed_block.id: mixed_source},
        blocks={mixed_block.id: mixed_block},
        check_translated_excerpt=True,
    )
    mixed_bad_tr = BlockProcessingResult(
        mixed_block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Извините, сказал он. Только я приехал поздно, за сотню миль отсюда.",
        glossary_hints=(GlossaryHint("storm", "буря"),),
        segment_treatments=(BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE),
        segment_translations=(None, "Извините, сказал он. Только я приехал поздно, за сотню миль отсюда."),
        language_notes=(
            LanguageNote(
                "n4",
                mixed_block.id,
                excerpt,
                "Разговорное произношение персонажа.",
                "выдуманный перевод цитаты",
            ),
        ),
    )
    with pytest.raises(ResultValidationError) as mixed_exc:
        validate_note_sources(
            (mixed_bad_tr,),
            {mixed_block.id: mixed_source},
            blocks={mixed_block.id: mixed_block},
            check_translated_excerpt=True,
        )
    assert mixed_exc.value.violation is not None
    assert mixed_exc.value.violation.rule_code == "note_translated_excerpt_missing"

    # Points 3, 4, 5: _quote_matches_anchor, _validate_artifact_source, resolve_response_evidence
    anchor_start = source.index("Only I got here late")
    anchor_end = anchor_start + len("Only I got here late")
    diff = Difficulty(
        id="d-dialect",
        anchors=(SourceAnchor("b1", anchor_start, anchor_end, "Only I got here late"),),
        owner_block_id="b1",
        kind="speech_style",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint("p1", "объяснить разговорное сокращение речи"),),
    )
    plan = ContentPlan(version=3, profile="content-plan-v3", difficulties=(diff,), context_facts=())
    auto_ev = resolve_response_evidence(
        plan,
        TranslationResultResponse(
            language_notes=(
                LanguageNoteResponse("b1", excerpt, note.note, note.translated_excerpt),
            ),
        ),
        (result,),
        (),
        owner_block_ids=("b1",),
        source_texts={"b1": source},
    )
    assert len(auto_ev.evidence) == 1
    checked, unresolved = resolve_content_coverage(
        plan,
        (result,),
        (),
        auto_ev,
        owner_block_ids=("b1",),
        source_texts={"b1": source},
        validators_version=4,
    )
    assert len(checked) == 1
    assert unresolved["b1"] == ()

    # Unrelated anchor outside gapped span must NOT match:
    extended_source = f"{source} The kettle boiled loudly."
    kettle_start = extended_source.index("The kettle boiled")
    unrelated_diff = Difficulty(
        id="d-unrelated",
        anchors=(SourceAnchor("b1", kettle_start, kettle_start + len("The kettle boiled"), "The kettle boiled"),),
        owner_block_id="b1",
        kind="speech_style",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint("p1", "объяснить"),),
    )
    unrelated_plan = ContentPlan(
        version=3, profile="content-plan-v3", difficulties=(unrelated_diff,), context_facts=()
    )
    unrelated_ev = resolve_response_evidence(
        unrelated_plan,
        TranslationResultResponse(
            language_notes=(LanguageNoteResponse("b1", excerpt, note.note, note.translated_excerpt),),
        ),
        (result,),
        (),
        owner_block_ids=("b1",),
        source_texts={"b1": extended_source},
    )
    assert unrelated_ev.evidence == ()


def test_gapped_original_excerpt_allows_long_paragraph_gaps() -> None:
    long_source = (
        "‘Nah – can’t spell it. All right – Voldemort.’ Hagrid shuddered. "
        "‘Don’ make me say it again. Anyway, this – this wizard, about twenty years ago now, "
        "started lookin’ fer followers. Got ’em, too – some were afraid, some just wanted a bit o’ "
        "his power, ’cause he was gettin’ himself power, all right. Dark days, Harry. Didn’t know "
        "who ter trust, didn’t dare get friendly with strange wizards or witches … Terrible things "
        "happened. He was takin’ over. ’Course, some stood up to him – an’ he killed ’em. Horribly. "
        "One o’ the only safe places left was Hogwarts. Reckon Dumbledore’s the only one "
        "You-Know-Who was afraid of."
    )
    excerpt = "Nah … fer … Reckon"
    spans = _original_excerpt_spans(long_source, excerpt)
    assert spans is not None and len(spans) == 3
    assert spans[2][0] - spans[1][1] > 160

    note = LanguageNote(
        id="n1",
        block_id="b1",
        original_excerpt=excerpt,
        note="Разговорные сокращения в речи персонажа.",
        translated_excerpt="Не-а … искать … Сдаётся мне",
    )
    result = BlockProcessingResult(
        "b1",
        BlockTreatment.TRANSLATE,
        translated_text="— Не-а. Стал искать сторонников. Сдаётся мне, Дамблдор был единственным.",
        language_notes=(note,),
    )
    validate_note_sources((result,), {"b1": long_source}, check_translated_excerpt=True)

    missing_note = LanguageNote(
        id="n2",
        block_id="b1",
        original_excerpt="missing phrase",
        note="Нет в тексте.",
    )
    missing_result = BlockProcessingResult(
        "b1",
        BlockTreatment.TRANSLATE,
        translated_text="Перевод.",
        language_notes=(missing_note,),
    )
    with pytest.raises(ResultValidationError, match="не найдена «missing phrase»"):
        validate_note_sources((missing_result,), {"b1": long_source})

    # Wide gapped quote (>160-char gap) must bind d1 (speech_style on `Nah`/`fer`/`Reckon`)
    # without falsely absorbing an unrelated critical d2 (`stood up to him`) inside the gap!
    d1_start = long_source.index("Nah")
    d1 = Difficulty(
        id="d1-speech",
        anchors=(SourceAnchor("b1", d1_start, d1_start + len("Nah"), "Nah"),),
        owner_block_id="b1",
        kind="speech_style",
        priority="useful",
        help_kind="explanation",
        required_points=(RequiredPoint("p1", "объяснить разговорную речь Хагрида"),),
    )
    d2_start = long_source.index("stood up to him")
    d2 = Difficulty(
        id="d2-idiom",
        anchors=(SourceAnchor("b1", d2_start, d2_start + len("stood up to him"), "stood up to him"),),
        owner_block_id="b1",
        kind="idiom",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint("p2", "объяснить оборот stand up to someone"),),
    )
    wide_plan = ContentPlan(version=3, profile="content-plan-v3", difficulties=(d1, d2), context_facts=())
    wide_ev = resolve_response_evidence(
        wide_plan,
        TranslationResultResponse(
            language_notes=(
                LanguageNoteResponse("b1", excerpt, note.note, note.translated_excerpt),
            ),
        ),
        (result,),
        (),
        owner_block_ids=("b1",),
        source_texts={"b1": long_source},
    )
    assert [ev.difficulty_id for ev in wide_ev.evidence] == ["d1-speech"]
    checked, unresolved = resolve_content_coverage(
        wide_plan,
        (result,),
        (),
        wide_ev,
        owner_block_ids=("b1",),
        source_texts={"b1": long_source},
        validators_version=4,
    )
    assert [ev.difficulty_id for ev in checked] == ["d1-speech"]
    assert [item.difficulty_id for item in unresolved["b1"]] == ["d2-idiom"]


def test_translate_explanation_forbids_glossary_hint_live_but_allows_saved_db() -> None:
    source = "I could do with a cup of tea right now."
    diff = Difficulty(
        id="d1",
        anchors=(SourceAnchor("b1", 2, 15, "could do with"),),
        owner_block_id="b1",
        kind="idiom",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint("p1", "объяснить оборот could do with"),),
    )
    plan = ContentPlan(version=3, profile="content-plan-v3", difficulties=(diff,), context_facts=())
    hint = GlossaryHint(
        original="could do with",
        translation="не помешало бы",
        note="Оборот «could do with» означает «не помешало бы», а не дословное «мог бы сделать с».",
    )
    key = artifact_key(
        "glossary_hint.note",
        "b1",
        {"original": hint.original, "translation": hint.translation, "note": hint.note},
    )
    ev = ContentEvidence(
        plan.sha256,
        (HelpEvidence("d1", "p1", "glossary_hint.note", "b1", key, hint.note or ""),),
        version=3,
        structural_coverage="complete",
    )
    result = BlockProcessingResult(
        "b1",
        BlockTreatment.TRANSLATE,
        translated_text="Мне бы сейчас не помешала чашка чая.",
        glossary_hints=(hint,),
        content_evidence=ev,
    )
    # Live validation rejects glossary_hint.note for explanation on pure TRANSLATE:
    with pytest.raises(ResultValidationError) as exc_info:
        resolve_content_coverage(
            plan,
            (result,),
            (),
            ev,
            owner_block_ids=("b1",),
            source_texts={"b1": source},
            validators_version=4,
        )
    assert exc_info.value.violation is not None
    assert exc_info.value.violation.rule_code == "translate_explanation_must_be_language_note"

    # Auto-binding skips glossary_hint.note for explanation on pure TRANSLATE:
    auto_ev = resolve_response_evidence(
        plan,
        TranslationResultResponse(),
        (result,),
        (),
        owner_block_ids=("b1",),
        source_texts={"b1": source},
    )
    assert auto_ev.evidence == ()

    # Saved DB re-export (Run 1 compatibility) MUST PASS:
    checked = validate_saved_content_coverage(
        plan,
        (result,),
        (),
        owner_block_ids=("b1",),
        source_texts={"b1": source},
        validators_version=4,
    )
    assert len(checked) == 1

    # GLOSSARY_ONLY block still permits glossary_hint.note for explanation:
    glossary_result = BlockProcessingResult(
        "b1",
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(hint,),
        content_evidence=ev,
    )
    g_checked, g_unresolved = resolve_content_coverage(
        plan,
        (glossary_result,),
        (),
        ev,
        owner_block_ids=("b1",),
        source_texts={"b1": source},
        validators_version=4,
    )
    assert len(g_checked) == 1
    assert g_unresolved["b1"] == ()


def test_mixed_script_allows_nested_quotes_and_language_py_has_no_hp_literal() -> None:
    valid_notes = (
        ("мальчик „the boy who lived“", "Здесь прозвище «мальчик „the boy who lived“» звучит торжественно."),
        ('мальчик "the boy who lived"', 'Здесь прозвище «мальчик "the boy who lived"» звучит торжественно.'),
        ("мальчик ‘the boy who lived’", "Здесь прозвище «мальчик ‘the boy who lived’» звучит торжественно."),
        ("мальчик “the boy who lived”", "Здесь прозвище «мальчик “the boy who lived”» звучит торжественно."),
    )
    for inner, note_text in valid_notes:
        assert _has_cyrillic_in_english_quote(inner, allow_nested=True) is False
        payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id="b1",
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="Обычный русский перевод.",
                ),
            ),
            language_notes=(LanguageNoteResponse("b1", "boy who lived", note_text),),
        )
        assert note_language_leak_violation(payload, target_language="ru") is None

    # Mixed script INSIDE a nested quote MUST STILL BE REJECTED:
    bad_nested_inner = "мальчик „the boy who lived и кот“"
    bad_nested = f"Здесь прозвище «{bad_nested_inner}» звучит странно."
    assert _has_cyrillic_in_english_quote(bad_nested_inner, allow_nested=True) is True
    bad_payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                source_block_id="b1",
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Обычный русский перевод.",
            ),
        ),
        language_notes=(LanguageNoteResponse("b1", "boy who lived", bad_nested),),
    )
    assert note_language_leak_violation(bad_payload, target_language="ru") is not None

    # MAJ-5 regression: Cyrillic nested inside English outer quotes ("..." / “...”) or English «...» MUST BE REJECTED:
    for leaked_note in (
        'Фраза "the boy ‘выжил’ here" означает чудо.',
        'Фраза “the boy "выжил" here” означает чудо.',
        "Фраза «the boy ‘выжил’ here» означает чудо.",
    ):
        leaked_payload = TranslationResultResponse(
            blocks=(
                BlockResultResponse(
                    source_block_id="b1",
                    treatment=BlockTreatment.TRANSLATE,
                    translated_text="Обычный русский перевод.",
                ),
            ),
            language_notes=(LanguageNoteResponse("b1", "the boy here", leaked_note),),
        )
        assert note_language_leak_violation(leaked_payload, target_language="ru") is not None, leaked_note

    # Book-neutral compound -Кто epithet check in language.py:
    lang_src = Path("src/linguary/application/validators/language.py").read_text(encoding="utf-8")
    assert "сам-знаешь-кто" not in lang_src.casefold()

    block = DocumentBlock.create(
        document_id="book-1",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text="They spoke near That-Certain-One.",
        source_reference=SourceReference("sec-1.xhtml", "/body/p[1]"),
    )
    unit = TranslationUnit.of_blocks(
        id="u1",
        blocks=(block,),
        plan=TreatmentPlan.of_treatments("sec-1", ((block.id, BlockTreatment.TRANSLATE),)),
    )
    for phrase in (
        "Они говорили о Тот-Самый-Кто.",
        "Они стояли рядом с Тот-Самый-Кто.",
        "Спор между Тот-Самый-Кто и стражей.",
    ):
        tr_payload = TranslationResultResponse(
            blocks=(BlockResultResponse(block.id, BlockTreatment.TRANSLATE, translated_text=phrase),)
        )
        warnings = translation_quality_warnings(tr_payload, unit=unit, target_language="ru")
        assert any("несклоняемое составное прозвище «Тот-Самый-Кто»" in w for w in warnings), phrase

    # Explicit indeclinable note in mandatory_glossary suppresses the warning:
    indeclinable_entry = GlossarySnapshotEntry(
        source_text="That-Certain-One",
        translation="Тот-Самый-Кто",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="не склоняется",
    )
    tr_payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                block.id,
                BlockTreatment.TRANSLATE,
                translated_text="Они говорили о Тот-Самый-Кто.",
            ),
        )
    )
    assert (
        translation_quality_warnings(
            tr_payload,
            unit=unit,
            target_language="ru",
            mandatory_glossary=(indeclinable_entry,),
        )
        == ()
    )
