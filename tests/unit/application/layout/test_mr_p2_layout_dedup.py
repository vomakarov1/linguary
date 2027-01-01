"""MR P2 layout tests: pure-gloss synonym dedup, speech_style protection from modal_perfect, and 12 grammar rules."""

from __future__ import annotations

from collections.abc import Sequence

from linguary.application.layout.book import (
    _GRAMMAR_PATTERN_RULES,
    BookLayout,
    LayoutInputs,
    _grammar_note_rule,
    build_book_layout,
)
from linguary.application.layout.notes import LayoutNote
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookMetadata,
    CanonicalDocument,
    ChapterAnalysis,
    DocumentBlock,
    DocumentSection,
    GlossaryHint,
    LanguageNote,
    SourceReference,
    TreatmentPlan,
)
from linguary.domain.content_plan import (
    ContentEvidence,
    ContentPlan,
    Difficulty,
    HelpEvidence,
    RequiredPoint,
    SourceAnchor,
    artifact_key,
)

DOCUMENT_ID = "book-p2-layout"


def _block(section_id: str, order: int, text: str) -> DocumentBlock:
    return DocumentBlock.create(
        document_id=DOCUMENT_ID,
        section_id=section_id,
        type=BlockType.PARAGRAPH,
        order=order,
        text=text,
        source_reference=SourceReference(f"{section_id}.xhtml", f"/body/p[{order + 1}]"),
    )


def _section(section_id: str, order: int, title: str, blocks: Sequence[DocumentBlock]) -> DocumentSection:
    return DocumentSection(
        id=section_id,
        document_id=DOCUMENT_ID,
        title=title,
        order=order,
        source_resource_path=f"{section_id}.xhtml",
        blocks=tuple(blocks),
    )


def _document(sections: Sequence[DocumentSection]) -> CanonicalDocument:
    return CanonicalDocument(
        id=DOCUMENT_ID,
        metadata=BookMetadata(title="Test Story", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=tuple(sections),
    )


def _anchor(block: DocumentBlock, quote: str) -> SourceAnchor:
    start = block.text.index(quote)
    return SourceAnchor(block.id, start, start + len(quote), quote)


def _notes_for(layout: BookLayout, section_id: str, block_id: str) -> tuple[LayoutNote, ...]:
    return tuple(
        item.note
        for unit in layout.chapters[section_id].units[block_id]
        for item in unit.notes
    )


def _note_evidence(difficulty: Difficulty, note: LanguageNote) -> HelpEvidence:
    key = artifact_key(
        "language_note.note",
        note.block_id,
        {
            "original_excerpt": note.original_excerpt,
            "note": note.note,
            "translated_excerpt": note.translated_excerpt,
        },
    )
    return HelpEvidence(
        difficulty.id,
        difficulty.required_points[0].id,
        "language_note.note",
        note.block_id,
        key,
        note.note,
    )


def test_pure_gloss_synonyms_dedup_for_to_verb_and_single_word_while_preserving_notes_and_pos_shifts() -> None:
    """Pure synonyms (`to chuckle`: усмехнуться/засмеяться/рассмеяться, `shabby`: потёртый/обшарпанный) count into `state.count` and suppress on 2nd-3rd occurrences; non-pure notes, POS shifts, disambiguated multi-word senses, and sole GLOSSARY_ONLY rescue stay intact."""
    c1_b0 = _block("c1", 0, "He began to chuckle at the shabby coat while waiting as rain fell.")
    c1_b1 = _block("c1", 1, "She was present with a heavy trunk.")
    c1_fillers = [_block("c1", 2 + i, f"Ch1 filler {i}.") for i in range(22)]

    c2_b0 = _block("c2", 0, "She started to chuckle near the lantern in a shabby hat, as it was cold.")
    c2_b1 = _block("c2", 1, "He stepped forward to present the fallen trunk.")
    c2_fillers = [_block("c2", 2 + i, f"Ch2 filler {i}.") for i in range(22)]

    c3_b0 = _block("c3", 0, "They heard him chuckle beside the goblet.")
    c3_b1 = _block("c3", 1, "He had to chuckle softly.")
    c3_fillers = [_block("c3", 2 + i, f"Ch3 filler {i}.") for i in range(22)]

    c4_b0 = _block("c4", 0, "Again he began to chuckle near the cauldron.")

    results: dict[str, BlockProcessingResult] = {
        c1_b0.id: BlockProcessingResult(
            c1_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("to chuckle", "усмехнуться"),
                GlossaryHint("shabby", "потёртый"),
                GlossaryHint("as", "пока", "Здесь союз as обозначает одновременность действий."),
            ),
        ),
        c1_b1.id: BlockProcessingResult(
            c1_b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("present", "присутствующий"),
                GlossaryHint("trunk", "сундук"),
            ),
        ),
        c2_b0.id: BlockProcessingResult(
            c2_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("to chuckle", "засмеяться"),  # 2nd pure synonym -> suppressed (count=2)
                GlossaryHint("shabby", "обшарпанный"),     # 2nd pure single-word synonym -> suppressed
                GlossaryHint("lantern", "фонарь"),
                GlossaryHint("as", "потому что", "Здесь союз as вводит причину."),  # is_pure=False -> kept!
            ),
        ),
        c2_b1.id: BlockProcessingResult(
            c2_b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("to present", "представлять, вручать"),  # POS shift (`to_verb` vs `single_word`) -> kept!
                GlossaryHint("trunk", "ствол дерева"),                # multi-word distinct sense -> kept!
            ),
        ),
        c3_b0.id: BlockProcessingResult(
            c3_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("to chuckle", "рассмеяться"),  # 3rd pure synonym -> suppressed (count=3)
                GlossaryHint("goblet", "кубок"),
            ),
        ),
        c3_b1.id: BlockProcessingResult(
            c3_b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            # Sole GLOSSARY_ONLY hint must still be rescued compact so block is not left empty.
            glossary_hints=(GlossaryHint("to chuckle", "хихикнуть"),),
        ),
        c4_b0.id: BlockProcessingResult(
            c4_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                # Even an exact repeat in Ch4 (gap=3 > 2 from Ch1) is suppressed because count >= 3!
                GlossaryHint("to chuckle", "усмехнуться"),
                GlossaryHint("cauldron", "котёл"),
            ),
        ),
    }
    for blk in (*c1_fillers, *c2_fillers, *c3_fillers):
        results[blk.id] = BlockProcessingResult(blk.id, BlockTreatment.READ_AS_IS)

    sections = (
        _section("c1", 0, "Chapter 1", (c1_b0, c1_b1, *c1_fillers)),
        _section("c2", 1, "Chapter 2", (c2_b0, c2_b1, *c2_fillers)),
        _section("c3", 2, "Chapter 3", (c3_b0, c3_b1, *c3_fillers)),
        _section("c4", 3, "Chapter 4", (c4_b0,)),
    )
    layout = build_book_layout(LayoutInputs(_document(sections), results, (), (), reader_level="a2"))

    assert [n.term for n in _notes_for(layout, "c1", c1_b0.id)] == ["to chuckle", "shabby", "as"]
    # Ch2: pure synonyms `to chuckle` & `shabby` suppressed; `lantern` and non-pure `as` (with note) preserved!
    c2_b0_notes = _notes_for(layout, "c2", c2_b0.id)
    assert [n.term for n in c2_b0_notes] == ["lantern", "as"]
    assert c2_b0_notes[1].body == ("потому что", "Здесь союз as вводит причину.")
    # Ch2 b1: POS shift (`present` -> `to present`) and disambiguated multi-word sense (`trunk -> ствол дерева`) preserved!
    assert [(n.term, n.body) for n in _notes_for(layout, "c2", c2_b1.id)] == [
        ("to present", ("представлять, вручать",)),
        ("trunk", ("ствол дерева",)),
    ]
    # Ch3 b0: 3rd pure synonym `рассмеяться` suppressed while `goblet` stays.
    assert [n.term for n in _notes_for(layout, "c3", c3_b0.id)] == ["goblet"]
    # Ch3 b1: sole GLOSSARY_ONLY hint rescued so the untranslated block keeps help.
    assert [(n.term, n.body) for n in _notes_for(layout, "c3", c3_b1.id)] == [
        ("to chuckle", ("хихикнуть",)),
    ]
    # Ch4 b0: suppressed (count already >= 3 and Ch3 rescue updated last_shown_chapter).
    assert [n.term for n in _notes_for(layout, "c4", c4_b0.id)] == ["cauldron"]


def test_speech_style_and_dialect_decoding_protected_from_modal_perfect() -> None:
    """Linked `speech_style` and dialect-decoding (`«...» → «...»`) notes are never classified as `modal_perfect`."""
    b1 = _block("c1", 0, "He must have left early.")
    b3 = _block("c3", 0, "She could have warned us.")
    b5 = _block("c5", 0, "They would have noticed the door.")
    b6_linked = _block("c6", 0, "‘Shouldn't have lost me temper,’ the keeper sighed.")
    b6_unlinked = _block("c6", 1, "‘Shouldn'ta lost me temper,’ he muttered.")
    b6_unlinked_arrow = _block("c6", 2, "‘Yeh'd've seen the owl,’ he added.")
    b7_real_mp = _block("c7", 0, "You shouldn't have opened that box.")

    d_speech = Difficulty(
        "d-speech-me",
        (_anchor(b6_linked, "Shouldn't have lost me temper"),),
        b6_linked.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p1", "Просторечное «me» вместо «my»."),),
    )
    plan_c6 = ContentPlan(version=3, profile="content-plan-v3", difficulties=(d_speech,))
    analysis_c6 = ChapterAnalysis.create(
        id="an-c6",
        section_id="c6",
        treatment_plan=TreatmentPlan.of_treatments(
            "c6",
            (
                (b6_linked.id, BlockTreatment.TRANSLATE),
                (b6_unlinked.id, BlockTreatment.TRANSLATE),
                (b6_unlinked_arrow.id, BlockTreatment.TRANSLATE),
            ),
        ),
        translation_instructions="Keep tone.",
        chapter_summary="Summary.",
        expected_block_ids=[b6_linked.id, b6_unlinked.id, b6_unlinked_arrow.id],
        content_plan=plan_c6,
    )

    n_linked = LanguageNote(
        "ln-ch06-linked",
        b6_linked.id,
        "Shouldn't have lost me temper",
        "В речи героя «me» употребляется вместо «my» (shouldn't have lost my temper).",
    )
    n_unlinked = LanguageNote(
        "ln-ch06-unlinked",
        b6_unlinked.id,
        "Shouldn'ta lost me temper",
        "Разговорное сокращение: «shouldn'ta» → «shouldn't have», «me» → «my».",
    )
    n_unlinked_arrow = LanguageNote(
        "ln-ch06-arrow",
        b6_unlinked_arrow.id,
        "Yeh'd've seen",
        "Диалектная форма: «yeh'd've» → «you would have».",
    )
    n_real_mp = LanguageNote(
        "ln-ch07-mp",
        b7_real_mp.id,
        "shouldn't have opened",
        "Конструкция shouldn't have + V3: не следовало открывать.",
    )

    # Direct rule checks: dialect-decoding notes do NOT classify as modal_perfect; real modal_perfect does.
    assert _grammar_note_rule(n_unlinked) is None
    assert _grammar_note_rule(n_unlinked_arrow) is None
    assert _grammar_note_rule(n_real_mp) == ("modal_perfect", 3, 2)

    sections = (
        _section("c1", 0, "Chapter 1", (b1,)),
        _section("c2", 1, "Chapter 2", (_block("c2", 0, "Quiet chapter."),)),
        _section("c3", 2, "Chapter 3", (b3,)),
        _section("c4", 3, "Chapter 4", (_block("c4", 0, "Quiet chapter."),)),
        _section("c5", 4, "Chapter 5", (b5,)),
        _section("c6", 5, "Chapter 6", (b6_linked, b6_unlinked, b6_unlinked_arrow)),
        _section("c7", 6, "Chapter 7", (b7_real_mp,)),
    )
    results = {
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-1", b1.id, "must have left", "Конструкция must have + V3."),),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-3", b3.id, "could have warned", "Конструкция could have + V3."),),
        ),
        b5.id: BlockProcessingResult(
            b5.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-5", b5.id, "would have noticed", "Конструкция would have + V3."),),
        ),
        b6_linked.id: BlockProcessingResult(
            b6_linked.id,
            BlockTreatment.TRANSLATE,
            translated_text="Не стоило мне выходить из себя.",
            language_notes=(n_linked,),
            content_evidence=ContentEvidence(plan_c6.sha256, (_note_evidence(d_speech, n_linked),)),
        ),
        b6_unlinked.id: BlockProcessingResult(
            b6_unlinked.id,
            BlockTreatment.TRANSLATE,
            translated_text="Зря я вышел из себя.",
            language_notes=(n_unlinked,),
        ),
        b6_unlinked_arrow.id: BlockProcessingResult(
            b6_unlinked_arrow.id,
            BlockTreatment.TRANSLATE,
            translated_text="Ты бы увидел сову.",
            language_notes=(n_unlinked_arrow,),
        ),
        b7_real_mp.id: BlockProcessingResult(
            b7_real_mp.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(n_real_mp,),
        ),
    }

    layout = build_book_layout(
        LayoutInputs(_document(sections), results, (analysis_c6,), (), reader_level="a2")
    )

    # First 3 modal_perfect notes stay (cap=3).
    assert len(_notes_for(layout, "c1", b1.id)) == 1
    assert len(_notes_for(layout, "c3", b3.id)) == 1
    assert len(_notes_for(layout, "c5", b5.id)) == 1
    # All 3 speech_style / dialect-decoding notes in Ch6 MUST survive despite modal_perfect cap=3!
    assert len(_notes_for(layout, "c6", b6_linked.id)) == 1
    assert len(_notes_for(layout, "c6", b6_unlinked.id)) == 1
    assert len(_notes_for(layout, "c6", b6_unlinked_arrow.id)) == 1
    # Genuine 4th modal_perfect in Ch7 is STILL suppressed!
    assert _notes_for(layout, "c7", b7_real_mp.id) == ()


def test_grammar_rules_thirteen_keys_tag_question_and_causative_make_caps_and_non_matches() -> None:
    """`_GRAMMAR_PATTERN_RULES` has 13 rules: `tag_question` (cap=2, gap=2) and `causative_make` (cap=1) enforce caps without false positives."""
    assert len(_GRAMMAR_PATTERN_RULES) == 13
    assert _grammar_note_rule.__doc__ is not None and "13" in _grammar_note_rule.__doc__

    # Positive matches & negative non-matches for `tag_question` and `causative_make`.
    assert _grammar_note_rule(
        LanguageNote("tq-1", "b", "It's cold, isn't it?", "Холодно, не так ли?")
    ) == ("tag_question", 2, 2)
    assert _grammar_note_rule(
        LanguageNote("tq-2", "b", "didn't you?", "Разделительный вопрос (вопрос с хвостиком).")
    ) == ("tag_question", 2, 2)
    assert _grammar_note_rule(
        LanguageNote("tq-neg", "b", "Well, do you know him?", "Обычный общий вопрос.")
    ) is None

    assert _grammar_note_rule(
        LanguageNote("cm-1", "b", "made him jump", "После глагола make используется инфинитив без «to».")
    ) == ("causative_make", 1, 2)
    assert _grammar_note_rule(
        LanguageNote("cm-2", "b", "makes me feel", "«Makes me feel» — заставляет меня чувствовать.")
    ) == ("causative_make", 1, 2)
    assert _grammar_note_rule(
        LanguageNote("cm-3", "b", "make someone do", "Конструкция make + объект + V1: заставить сделать.")
    ) == ("causative_make", 1, 2)
    assert _grammar_note_rule(LanguageNote("let", "b", "let him go", "Инфинитив без to.")) == ("causative_let", 1, 2)
    assert _grammar_note_rule(LanguageNote("let", "b", "let the children go", "Разрешение.")) == ("causative_let", 1, 2)
    assert _grammar_note_rule(
        LanguageNote("let", "b", "let him finish", "После let используется инфинитив без частицы «to»")
    ) == ("causative_let", 1, 2)
    for non_causative in (
        LanguageNote("nc-1", "b", "make out", "Фразовый глагол make out здесь значит «разобрать»."),
        LanguageNote("nc-2", "b", "make up", "Фразовый глагол make up — помириться."),
        LanguageNote("nc-3", "b", "make sure", "Оборот make sure — убедиться."),
        *(LanguageNote("let", "b", phrase, "Фразовый глагол.") for phrase in ("let out", "let down", "let up", "let him alone", "let him past")),
    ):
        assert _grammar_note_rule(non_causative) is None, non_causative

    # End-to-end cap verification across chapters 1..5.
    ch_blocks: dict[int, tuple[DocumentBlock, DocumentBlock]] = {}
    sections: list[DocumentSection] = []
    results: dict[str, BlockProcessingResult] = {}
    tag_excerpts = {
        1: "It's cold, isn't it?",
        2: "You saw him, didn't you?",
        3: "She won't come, will she?",
        4: "They left early, didn't they?",
        5: "We are ready, aren't we?",
    }
    causative_excerpts = {
        1: "made him jump",
        2: "made her laugh",
        3: "makes them wait",
        4: "made me drop it",
        5: "making him hurry",
    }
    for ch in range(1, 6):
        b_tq = _block(f"c{ch}", 0, f"Dialogue: {tag_excerpts[ch]}")
        b_cm = _block(f"c{ch}", 1, f"Action: He {causative_excerpts[ch]}.")
        ch_blocks[ch] = (b_tq, b_cm)
        sections.append(_section(f"c{ch}", ch - 1, f"Chapter {ch}", (b_tq, b_cm)))
        results[b_tq.id] = BlockProcessingResult(
            b_tq.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(
                LanguageNote(f"ln-tq-{ch}", b_tq.id, tag_excerpts[ch], "Разделительный вопрос (tag question)."),
            ),
        )
        results[b_cm.id] = BlockProcessingResult(
            b_cm.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(
                LanguageNote(
                    f"ln-cm-{ch}",
                    b_cm.id,
                    causative_excerpts[ch],
                    "Конструкция make + объект + глагол без to (заставлять).",
                ),
            ),
        )

    layout = build_book_layout(LayoutInputs(_document(sections), results, (), (), reader_level="a2"))

    # `tag_question` (cap=2, min_gap=2): Ch1 shown (1), Ch2 suppressed (gap=1), Ch3 shown (2), Ch4 & Ch5 suppressed (cap=2).
    assert [len(_notes_for(layout, f"c{ch}", ch_blocks[ch][0].id)) for ch in range(1, 6)] == [1, 0, 1, 0, 0]
    # `causative_make` (cap=1): Ch1 shown (1), Ch2..Ch5 all suppressed.
    assert [len(_notes_for(layout, f"c{ch}", ch_blocks[ch][1].id)) for ch in range(1, 6)] == [1, 0, 0, 0, 0]


def test_pure_gloss_synonym_dedup_preserves_a1_primary_to_secondary_sense_transitions() -> None:
    """Polysemous A1 primary <-> secondary transitions (`to look`: смотреть -> выглядеть; `present`: подарок -> присутствующий) are never suppressed as synonyms."""
    # Case A: reader_level="a2" — Ch1 sole GLOSSARY_ONLY `to look — смотреть` survives as fallback,
    # and Ch2 TRANSLATE `to look — выглядеть` MUST NOT be suppressed by same_pos_pure_synonym!
    a2_c1 = _block("c1", 0, "He paused to look at the garden gate.")
    a2_c2 = _block("c2", 0, "The old house did not look welcoming at all.")
    a2_layout = build_book_layout(
        LayoutInputs(
            _document((_section("c1", 0, "Chapter 1", (a2_c1,)), _section("c2", 1, "Chapter 2", (a2_c2,)))),
            {
                a2_c1.id: BlockProcessingResult(
                    a2_c1.id,
                    BlockTreatment.GLOSSARY_ONLY,
                    glossary_hints=(GlossaryHint("to look", "смотреть"),),
                ),
                a2_c2.id: BlockProcessingResult(
                    a2_c2.id,
                    BlockTreatment.TRANSLATE,
                    translated_text="Старый дом совсем не выглядел приветливым.",
                    glossary_hints=(GlossaryHint("to look", "выглядеть"),),
                ),
            },
            (),
            (),
            reader_level="a2",
        )
    )
    assert [(n.term, n.body) for n in _notes_for(a2_layout, "c1", a2_c1.id)] == [
        ("to look", ("смотреть",)),
    ]
    assert [(n.term, n.body) for n in _notes_for(a2_layout, "c2", a2_c2.id)] == [
        ("to look", ("выглядеть",)),
    ]

    # Case B: reader_level=None — `present — подарок` (primary) -> `present — присутствующий` (secondary)
    # and reverse secondary -> primary (`to look — выглядеть` -> `to look — смотреть`) both preserved!
    b_c1 = _block("n1", 0, "He held a wrapped present and did not look tired.")
    b_c2 = _block("n2", 0, "She was present at the hall and paused to look around.")
    base_layout = build_book_layout(
        LayoutInputs(
            _document((_section("n1", 0, "Chapter 1", (b_c1,)), _section("n2", 1, "Chapter 2", (b_c2,)))),
            {
                b_c1.id: BlockProcessingResult(
                    b_c1.id,
                    BlockTreatment.TRANSLATE,
                    translated_text="Он держал подарок и не выглядел усталым.",
                    glossary_hints=(
                        GlossaryHint("present", "подарок"),
                        GlossaryHint("to look", "выглядеть"),
                    ),
                ),
                b_c2.id: BlockProcessingResult(
                    b_c2.id,
                    BlockTreatment.TRANSLATE,
                    translated_text="Она присутствовала в зале и остановилась посмотреть вокруг.",
                    glossary_hints=(
                        GlossaryHint("present", "присутствующий"),
                        GlossaryHint("to look", "смотреть"),
                    ),
                ),
            },
            (),
            (),
            reader_level=None,
        )
    )
    assert [(n.term, n.body) for n in _notes_for(base_layout, "n2", b_c2.id)] == [
        ("present", ("присутствующий",)),
        ("to look", ("смотреть",)),
    ]


def test_standard_contractions_still_classify_as_modal_perfect_and_respect_cap() -> None:
    """Standard EN contractions (`must've`, `could've`, `would've`, `should've`, `might've`, `shouldn't`) are NOT dialect decoding and stay subject to `modal_perfect` cap=3."""
    standard_notes = (
        LanguageNote("mp-1", "b", "must've been", "Сокращение «must've» = «must have»: наверняка был."),
        LanguageNote("mp-2", "b", "could've told", "«could've» → «could have» + V3: мог бы сказать."),
        LanguageNote("mp-3", "b", "would've gone", "«would've» = «would have» + V3: пошёл бы."),
        LanguageNote("mp-4", "b", "should've known", "«should've» → «should have» + V3: следовало знать."),
        LanguageNote("mp-5", "b", "might've left", "«might've» = «might have» + V3: возможно, ушёл."),
        LanguageNote("mp-6", "b", "shouldn't have done", "«shouldn't» = «should not» + have + V3: не следовало делать."),
    )
    for note in standard_notes:
        assert _grammar_note_rule(note) == ("modal_perfect", 3, 2), note

    # Verify cap=3 enforcement end-to-end across chapters 1, 3, 5, 7 with `'ve` expansion notes.
    b1 = _block("c1", 0, "He must've been late.")
    b3 = _block("c3", 0, "She could've told us.")
    b5 = _block("c5", 0, "They would've gone home.")
    b7 = _block("c7", 0, "You should've known better.")
    sections = (
        _section("c1", 0, "Chapter 1", (b1,)),
        _section("c2", 1, "Chapter 2", (_block("c2", 0, "Filler."),)),
        _section("c3", 2, "Chapter 3", (b3,)),
        _section("c4", 3, "Chapter 4", (_block("c4", 0, "Filler."),)),
        _section("c5", 4, "Chapter 5", (b5,)),
        _section("c6", 5, "Chapter 6", (_block("c6", 0, "Filler."),)),
        _section("c7", 6, "Chapter 7", (b7,)),
    )
    results = {
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-1", b1.id, "must've been", "«must've» = «must have» + V3."),),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-3", b3.id, "could've told", "«could've» → «could have» + V3."),),
        ),
        b5.id: BlockProcessingResult(
            b5.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-5", b5.id, "would've gone", "«would've» = «would have» + V3."),),
        ),
        b7.id: BlockProcessingResult(
            b7.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-7", b7.id, "should've known", "«should've» → «should have» + V3."),),
        ),
    }
    layout = build_book_layout(LayoutInputs(_document(sections), results, (), (), reader_level="a2"))
    assert len(_notes_for(layout, "c1", b1.id)) == 1
    assert len(_notes_for(layout, "c3", b3.id)) == 1
    assert len(_notes_for(layout, "c5", b5.id)) == 1
    assert _notes_for(layout, "c7", b7.id) == ()


def test_tag_question_matches_wont_cant_shant_and_protects_speech_style_from_tag_and_double_negative() -> None:
    """`tag_question` matches `won't`/`can't`/`shan't`, skips dialectal `, ... yeh?` decoding without explicit tag cue, and `is_protected` notes bypass grammar caps (`tag_question`, `double_negative`)."""
    # (1) Irregular contracted auxiliaries in tag questions match `tag_question`.
    for excerpt in (
        "You'll come, won't you?",
        "You can swim, can't you?",
        "We shall see, shan't we?",
    ):
        assert _grammar_note_rule(
            LanguageNote("tq-irr", "b", excerpt, "Короткий уточняющий вопрос в конце фразы.")
        ) == ("tag_question", 2, 2), excerpt

    # (2) Unlinked dialectal `, ... yeh?` with dialect decoding and no explicit tag-question mention is NOT `tag_question`.
    assert (
        _grammar_note_rule(
            LanguageNote("sp-yeh-1", "b", "You know him, don't yeh?", "Диалектная форма: «yeh» → «you».")
        )
        is None
    )
    assert (
        _grammar_note_rule(
            LanguageNote("sp-yeh-2", "b", "You know him, don't yeh?", "Просторечное «yeh» вместо «you».")
        )
        is None
    )
    # Explicit tag-question explanation on `, ... yeh?` still classifies as `tag_question`.
    assert _grammar_note_rule(
        LanguageNote("tq-yeh-exp", "b", "You know him, don't yeh?", "Разделительный вопрос с диалектным «yeh» → «you».")
    ) == ("tag_question", 2, 2)

    # (3) Linked `speech_style` notes survive even after `tag_question` (cap=2) and `double_negative` (cap=3) caps are exhausted!
    b1 = _block("c1", 0, "You'll come, won't you? He didn't know nothing.")
    b3 = _block("c3", 0, "You can swim, can't you? She didn't say nothing.")
    b5 = _block("c5", 0, "They didn't see nobody.")
    b6_tq = _block("c6", 0, "‘You know him, don't yeh?’ the keeper asked.")
    b6_dn = _block("c6", 1, "‘I didn't do nothing wrong,’ the boy muttered.")

    d_sp_tq = Difficulty(
        "d-sp-tq",
        (_anchor(b6_tq, "You know him, don't yeh?"),),
        b6_tq.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p1", "Разговорное «yeh» вместо «you»."),),
    )
    d_sp_dn = Difficulty(
        "d-sp-dn",
        (_anchor(b6_dn, "didn't do nothing"),),
        b6_dn.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p1", "Просторечная речь персонажа."),),
    )
    plan_c6 = ContentPlan(version=3, profile="content-plan-v3", difficulties=(d_sp_tq, d_sp_dn))
    analysis_c6 = ChapterAnalysis.create(
        id="an-c6-prot",
        section_id="c6",
        treatment_plan=TreatmentPlan.of_treatments(
            "c6",
            ((b6_tq.id, BlockTreatment.TRANSLATE), (b6_dn.id, BlockTreatment.TRANSLATE)),
        ),
        translation_instructions="Keep tone.",
        chapter_summary="Summary.",
        expected_block_ids=[b6_tq.id, b6_dn.id],
        content_plan=plan_c6,
    )
    n_sp_tq = LanguageNote(
        "ln-sp-tq",
        b6_tq.id,
        "You know him, don't yeh?",
        "Разделительный вопрос в разговорной речи: «yeh» → «you».",
    )
    n_sp_dn = LanguageNote(
        "ln-sp-dn",
        b6_dn.id,
        "didn't do nothing",
        "Двойное отрицание как черта просторечия героя.",
    )
    sections = (
        _section("c1", 0, "Chapter 1", (b1,)),
        _section("c2", 1, "Chapter 2", (_block("c2", 0, "Filler."),)),
        _section("c3", 2, "Chapter 3", (b3,)),
        _section("c4", 3, "Chapter 4", (_block("c4", 0, "Filler."),)),
        _section("c5", 4, "Chapter 5", (b5,)),
        _section("c6", 5, "Chapter 6", (b6_tq, b6_dn)),
    )
    results = {
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(
                LanguageNote("ln-tq-1", b1.id, "You'll come, won't you?", "Разделительный вопрос."),
                LanguageNote("ln-dn-1", b1.id, "didn't know nothing", "Двойное отрицание."),
            ),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(
                LanguageNote("ln-tq-2", b3.id, "You can swim, can't you?", "Разделительный вопрос."),
                LanguageNote("ln-dn-2", b3.id, "didn't say nothing", "Двойное отрицание."),
            ),
        ),
        b5.id: BlockProcessingResult(
            b5.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-dn-3", b5.id, "didn't see nobody", "Двойное отрицание."),),
        ),
        b6_tq.id: BlockProcessingResult(
            b6_tq.id,
            BlockTreatment.TRANSLATE,
            translated_text="Ты же его знаешь, да?",
            language_notes=(n_sp_tq,),
            content_evidence=ContentEvidence(plan_c6.sha256, (_note_evidence(d_sp_tq, n_sp_tq),)),
        ),
        b6_dn.id: BlockProcessingResult(
            b6_dn.id,
            BlockTreatment.TRANSLATE,
            translated_text="Я ничего плохого не делал.",
            language_notes=(n_sp_dn,),
            content_evidence=ContentEvidence(plan_c6.sha256, (_note_evidence(d_sp_dn, n_sp_dn),)),
        ),
    }
    layout = build_book_layout(
        LayoutInputs(_document(sections), results, (analysis_c6,), (), reader_level="a2")
    )
    assert len(_notes_for(layout, "c6", b6_tq.id)) == 1
    assert len(_notes_for(layout, "c6", b6_dn.id)) == 1
