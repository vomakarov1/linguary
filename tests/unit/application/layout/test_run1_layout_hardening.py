"""TDD hardening tests for Run 1 audit defects in `layout/book.py` and `layout/notes.py` (WS-4)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pytest

from linguary.application.layout.book import (
    _OPAQUE_A1_IPA_EXCEPTIONS,
    LayoutInputs,
    build_book_layout,
    standalone_ipa_limit_for_section,
)
from linguary.application.layout.notes import _gapped_span, block_notes
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookMetadata,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    GlossaryHint,
    LanguageNote,
    SourceReference,
    TermConcept,
    TermStatus,
    TermVariant,
    TreatmentPlan,
)
from linguary.domain.content_plan import (
    ContentEvidence,
    ContentPlan,
    ContextFact,
    Difficulty,
    HelpEvidence,
    RequiredPoint,
    SourceAnchor,
    artifact_key,
)
from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

DOCUMENT_ID = "book-ws4"


def _block(
    section_id: str,
    order: int,
    text: str,
    *,
    kind: BlockType = BlockType.PARAGRAPH,
) -> DocumentBlock:
    return DocumentBlock.create(
        document_id=DOCUMENT_ID,
        section_id=section_id,
        type=kind,
        order=order,
        text=text,
        source_reference=SourceReference(f"{section_id}.xhtml", f"/body/p[{order + 1}]"),
    )


def _section(
    section_id: str,
    order: int,
    title: str,
    blocks: Sequence[DocumentBlock],
) -> DocumentSection:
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
        metadata=BookMetadata(title="Hardening Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=tuple(sections),
    )


def _anchor(block: DocumentBlock, quote: str) -> SourceAnchor:
    start = block.text.index(quote)
    return SourceAnchor(block.id, start, start + len(quote), quote)


def _concept(concept_id: str, source: str, translation: str) -> TermConcept:
    return TermConcept(
        id=concept_id,
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text=source,
        status=TermStatus.APPROVED,
        variants=(TermVariant(concept_id, "ru", translation, TermStatus.APPROVED),),
    )


def _analysis(
    analysis_id: str,
    section_id: str,
    *,
    plan: ContentPlan | None = None,
) -> ChapterAnalysis:
    return ChapterAnalysis(
        id=analysis_id,
        section_id=section_id,
        coverage_status=CoverageStatus.COMPLETE,
        treatment_plan=TreatmentPlan(section_id),
        translation_instructions="",
        chapter_summary="Краткий пересказ главы.",
        content_plan=plan,
    )


def _pron(block: DocumentBlock, word: str, ipa: str, hint_id: str) -> PronunciationAssistance:
    start = block.text.index(word)
    return PronunciationAssistance(
        SourceAnchor(block.id, start, start + len(word), word),
        word,
        ipa,
        "uk",
        hint_id,
        PronunciationEvidence(
            "synthetic", "v1", f"e-{hint_id}", "s-1", "word", word, ipa, "Synthetic"
        ),
    )


def _notes_for(layout, section_id: str, block_id: str):
    return tuple(
        item.note
        for unit in layout.chapters[section_id].units[block_id]
        for item in unit.notes
    )


def test_standalone_ipa_limit_and_opaque_a1_whitelist() -> None:
    assert standalone_ipa_limit_for_section(297) == 2
    assert standalone_ipa_limit_for_section(3_500) == 15
    assert standalone_ipa_limit_for_section(0) == 0
    # Must include opaque A1 traps, MUST NOT include basic high-frequency A1 words:
    for opaque in (
        "laugh",
        "clothes",
        "island",
        "queue",
        "sword",
        "cupboard",
        "guess",
        "scissors",
        "handkerchief",
        "sign",
    ):
        assert opaque in _OPAQUE_A1_IPA_EXCEPTIONS
    for banned in (
        "eight",
        "another",
        "together",
        "school",
        "because",
        "cat",
        "book",
        "would",
        "could",
        "should",
        "people",
        "two",
        "know",
        "knew",
        "write",
        "wrote",
        "walk",
        "talk",
        "friend",
        "woman",
        "women",
        "daughter",
        "eye",
        "eyes",
        "half",
        "hour",
        "listen",
        "heard",
        "buy",
        "build",
        "built",
    ):
        assert banned not in _OPAQUE_A1_IPA_EXCEPTIONS


def test_cross_sentence_gapped_span_matches_dialect_quote() -> None:
    block = "’Scuse me, he said. Only I got here late, an ’undred miles away."
    span = _gapped_span(block, "’Scuse me … Only I got … an ’undred")
    assert span is not None
    assert block[span[0] : span[1]].startswith("’Scuse me")
    assert block[span[0] : span[1]].endswith("an ’undred")

    # Reversed order must not match:
    assert _gapped_span(block, "an ’undred … ’Scuse me") is None
    # Excessive gap (> 160 chars) must not match:
    far_block = "’Scuse me, he said. " + ("plain filler words " * 15) + "an ’undred miles."
    assert _gapped_span(far_block, "’Scuse me … an ’undred") is None


def test_critical_grammar_note_bypasses_cross_chapter_min_gap_and_logs_on_cap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Case (1): `priority='critical'` (`ln-ch02-003`) is not dropped in ch2 by `min_gap=2`, while cap/same-chapter logs."""
    b1 = _block("c1", 0, "I should have known that earlier.")
    b2_crit = _block("c2", 0, "How could he have forgotten the key?")
    b2_noncrit = _block("c2", 1, "She might have left the room.")
    b3_crit = _block("c3", 0, "They must have seen the sign.")
    b4_crit_over_cap = _block("c4", 0, "He would have heard the bell.")

    def _make_crit_plan(blk: DocumentBlock, quote: str, diff_id: str, priority: str) -> tuple[ContentPlan, Difficulty]:
        diff = Difficulty(
            diff_id,
            (_anchor(blk, quote),),
            blk.id,
            "grammar",
            priority,
            "explanation",
            (RequiredPoint(f"p-{diff_id}", "Explain modal perfect"),),
        )
        return ContentPlan(version=3, profile="content-plan-v3", difficulties=(diff,)), diff

    p1, d1 = _make_crit_plan(b1, "should have known", "d-mp-1", "critical")
    d2_crit = Difficulty(
        "d-mp-2",
        (_anchor(b2_crit, "could he have forgotten"),),
        b2_crit.id,
        "grammar",
        "critical",
        "explanation",
        (RequiredPoint("p-d-mp-2", "Explain modal perfect question"),),
    )
    d2_useful = Difficulty(
        "d-mp-2u",
        (_anchor(b2_noncrit, "might have left"),),
        b2_noncrit.id,
        "grammar",
        "useful",
        "explanation",
        (RequiredPoint("p-d-mp-2u", "Explain modal perfect"),),
    )
    p2 = ContentPlan(version=3, profile="content-plan-v3", difficulties=(d2_crit, d2_useful))
    p3, d3 = _make_crit_plan(b3_crit, "must have seen", "d-mp-3", "critical")
    p4, d4 = _make_crit_plan(b4_crit_over_cap, "would have heard", "d-mp-4", "critical")

    def _ln_result(
        blk: DocumentBlock,
        note_id: str,
        excerpt: str,
        text: str,
        plan: ContentPlan,
        diff: Difficulty,
    ) -> BlockProcessingResult:
        ln = LanguageNote(note_id, blk.id, excerpt, text)
        key = artifact_key(
            "language_note.note",
            blk.id,
            {"original_excerpt": ln.original_excerpt, "note": ln.note, "translated_excerpt": ln.translated_excerpt},
        )
        return BlockProcessingResult(
            blk.id,
            BlockTreatment.TRANSLATE,
            translated_text="Перевод блока.",
            language_notes=(ln,),
            content_evidence=ContentEvidence(
                plan.sha256,
                (HelpEvidence(diff.id, diff.required_points[0].id, "language_note.note", blk.id, key, ln.note),),
            ),
        )

    results = {
        b1.id: _ln_result(b1, "ln-ch01-001", "should have known", "Модальный глагол should have + V3.", p1, d1),
        b2_crit.id: _ln_result(
            b2_crit, "ln-ch02-003", "could he have forgotten", "Конструкция could have + V3 в вопросе.", p2, d2_crit
        ),
        b2_noncrit.id: _ln_result(
            b2_noncrit, "ln-ch02-004", "might have left", "Конструкция might have + V3.", p2, d2_useful
        ),
        b3_crit.id: _ln_result(b3_crit, "ln-ch03-001", "must have seen", "Конструкция must have + V3.", p3, d3),
        b4_crit_over_cap.id: _ln_result(
            b4_crit_over_cap, "ln-ch04-001", "would have heard", "Конструкция would have + V3.", p4, d4
        ),
    }
    sections = (
        _section("c1", 0, "Chapter 1", (b1,)),
        _section("c2", 1, "Chapter 2", (b2_crit, b2_noncrit)),
        _section("c3", 2, "Chapter 3", (b3_crit,)),
        _section("c4", 3, "Chapter 4", (b4_crit_over_cap,)),
    )
    analyses = (
        _analysis("a1", "c1", plan=p1),
        _analysis("a2", "c2", plan=p2),
        _analysis("a3", "c3", plan=p3),
        _analysis("a4", "c4", plan=p4),
    )

    with caplog.at_level(logging.WARNING, logger="linguary.application.layout.book"):
        layout = build_book_layout(LayoutInputs(_document(sections), results, analyses, (), reader_level="a2"))

    # Critical ln-ch02-003 MUST be preserved in ch2 despite ch2 - ch1 = 1 < min_gap(2).
    assert len(_notes_for(layout, "c1", b1.id)) == 1
    assert len(_notes_for(layout, "c2", b2_crit.id)) == 1
    assert "could have + V3" in _notes_for(layout, "c2", b2_crit.id)[0].body[0]
    # Non-critical duplicate in same chapter 2 is suppressed.
    assert _notes_for(layout, "c2", b2_noncrit.id) == ()
    # 3rd critical note in ch3 stays (cap=3).
    assert len(_notes_for(layout, "c3", b3_crit.id)) == 1
    # 4th critical note exceeds cap=3 -> suppressed AND logged as `critical_note_suppressed`.
    assert _notes_for(layout, "c4", b4_crit_over_cap.id) == ()
    assert any("critical_note_suppressed" in rec.message for rec in caplog.records)


def test_glossary_hint_keeps_note_on_meaning_change_and_protects_secondary_a1_meaning() -> None:
    """Cases (2) & (3): `as` keeps note when meaning shifts («пока» -> «потому что»); `to look — выглядеть` is not dropped."""
    c1_b0 = _block("c1", 0, "He waited as the train pulled in.")
    c1_fillers = [_block("c1", idx, f"Chapter one filler {idx}.") for idx in range(1, 24)]
    c2_b0 = _block("c2", 0, "He stayed inside, as it was raining heavily.")
    c2_fillers = [_block("c2", idx, f"Chapter two filler {idx}.") for idx in range(1, 24)]
    c3_b0 = _block("c3", 0, "She smiled, as the room was warm.")
    c3_look_sec = _block("c3", 1, "The old house did not look welcoming at all.")
    c3_look_prim = _block("c3", 2, "He paused to look at the tall tower beside the cauldron.")

    as_while = GlossaryHint("as", "пока", "Здесь союз as обозначает одновременность действий.")
    as_because = GlossaryHint("as", "потому что", "Здесь союз as вводит причину действия.")
    as_because_repeat = GlossaryHint("as", "потому что", "Повтор того же причинного значения.")
    look_seem = GlossaryHint("to look", "выглядеть")
    look_watch = GlossaryHint("to look", "смотреть")
    cauldron_h = GlossaryHint("cauldron", "котёл")

    results: dict[str, BlockProcessingResult] = {
        c1_b0.id: BlockProcessingResult(c1_b0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(as_while,)),
        c2_b0.id: BlockProcessingResult(c2_b0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(as_because,)),
        c3_b0.id: BlockProcessingResult(c3_b0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(as_because_repeat,)),
        c3_look_sec.id: BlockProcessingResult(
            c3_look_sec.id,
            BlockTreatment.TRANSLATE,
            translated_text="Старый дом совсем не выглядел приветливым.",
            glossary_hints=(look_seem,),
        ),
        c3_look_prim.id: BlockProcessingResult(
            c3_look_prim.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(look_watch, cauldron_h),
        ),
    }
    for blk in (*c1_fillers, *c2_fillers):
        results[blk.id] = BlockProcessingResult(blk.id, BlockTreatment.READ_AS_IS)

    sections = (
        _section("c1", 0, "Chapter 1", (c1_b0, *c1_fillers)),
        _section("c2", 1, "Chapter 2", (c2_b0, *c2_fillers)),
        _section("c3", 2, "Chapter 3", (c3_b0, c3_look_sec, c3_look_prim)),
    )
    layout = build_book_layout(LayoutInputs(_document(sections), results, (), (), reader_level="a2"))

    # Ch1: first meaning («пока») shown full.
    assert _notes_for(layout, "c1", c1_b0.id)[0].body == (
        "пока",
        "Здесь союз as обозначает одновременность действий.",
    )
    # Ch2: meaning shifted («пока» -> «потому что») -> note MUST be preserved!
    assert _notes_for(layout, "c2", c2_b0.id)[0].body == (
        "потому что",
        "Здесь союз as вводит причину действия.",
    )
    # Ch3: meaning repeated («потому что» again) -> note IS stripped as normal 3rd occurrence.
    assert _notes_for(layout, "c3", c3_b0.id)[0].body == ("потому что",)

    # Case (3): secondary contextual `to look — выглядеть` survives A1 filter on TRANSLATE.
    sec_notes = _notes_for(layout, "c3", c3_look_sec.id)
    assert [(n.term, n.body) for n in sec_notes] == [("to look", ("выглядеть",))]
    # Primary `to look — смотреть` is still dropped when another non-A1 hint (`cauldron`) exists.
    prim_notes = _notes_for(layout, "c3", c3_look_prim.id)
    assert [n.term for n in prim_notes] == ["cauldron"]


def test_could_do_with_on_translate_drops_term_and_capitalizes_kept_note() -> None:
    """Case (4): `could do with` on TRANSLATE renders with `term=None` and capitalized `kept_note`."""
    blk = _block("c3", 0, "I could do with a cup of tea right now.")
    hint_run1 = GlossaryHint(
        "could do with",
        "не помешало бы",
        "Дословный смысл «мог бы сделать с…» здесь не подходит: оборот «could do with» означает «не помешало бы».",
    )
    hint_lowercase_after_strip = GlossaryHint(
        "could do with",
        "не помешало бы",
        "не помешало бы — оборот «could do with» означает «не помешало бы».",
    )

    res1 = BlockProcessingResult(
        blk.id,
        BlockTreatment.TRANSLATE,
        translated_text="Мне бы сейчас не помешала чашка чая.",
        glossary_hints=(hint_run1,),
    )
    notes1 = block_notes(blk, res1, None, ())
    assert len(notes1) == 1
    assert notes1[0].term is None
    assert notes1[0].body == (hint_run1.note,)

    res2 = BlockProcessingResult(
        blk.id,
        BlockTreatment.TRANSLATE,
        translated_text="Мне бы сейчас не помешала чашка чая.",
        glossary_hints=(hint_lowercase_after_strip,),
    )
    notes2 = block_notes(blk, res2, None, ())
    assert len(notes2) == 1
    assert notes2[0].term is None
    assert notes2[0].body == ("Оборот «could do with» означает «не помешало бы».",)


def test_speaker_anti_spoiler_vocative_and_short_name_synthesis() -> None:
    """Case (5a): forward-only speaker suppressed, vocative suppresses in pair, `Harry Potter` -> `Гарри`."""
    # Blocks:
    # 0: narrative with >= 2 standalone non-possessive `Harry` (> 1 `Harry Potter`), plus Vernon & Petunia dialogue setup.
    # 1: ‘AAAAARRRGH!’ with forward-only anchor pointing to block 2 -> MUST suppress spoiler speaker.
    # 2: Later reveal block.
    # 3..5: 2-speaker pair Petunia / Vernon: turn 3 has vocative `, Vernon.` -> MUST suppress `Говорит Петуния`.
    # 6: Unattributed line by Harry Potter -> MUST render `Говорит Гарри` (synthesized short name!).
    b0 = _block(
        "c1",
        0,
        "Harry Potter stood near the window. Harry blinked twice. Harry stepped back quietly.",
    )
    b_scream = _block("c1", 1, "‘AAAAARRRGH!’")
    b_reveal = _block("c1", 2, "Dudley leaped up from the sofa in terror.")
    b_p1 = _block("c1", 3, "‘Did you hear that?’")
    b_v1 = _block("c1", 4, "‘Probably the wind.’")
    b_p2_voc = _block("c1", 5, "‘Don’t be silly, Vernon.’")
    b_nar_break = _block(
        "c1",
        6,
        "A long silence fell over the room. Rain beat against the panes. The clock struck midnight.",
    )
    b_p_no_pair = _block("c1", 7, "‘Don’t be silly, Vernon.’")
    b_harry_line = _block("c1", 8, "‘Wait for me!’")

    scream_subj = _anchor(b_scream, "‘AAAAARRRGH!’")
    scream_future_ev = _anchor(b_reveal, "Dudley leaped up")
    facts = (
        ContextFact(
            "f-spoiler",
            "speaker",
            (scream_future_ev,),
            scream_subj,
            value="Dudley Dursley",
            certainty="inferred",
        ),
        ContextFact("f-p1", "speaker", (_anchor(b_p1, b_p1.text),), _anchor(b_p1, b_p1.text), "Petunia Dursley", "inferred"),
        ContextFact("f-v1", "speaker", (_anchor(b_v1, b_v1.text),), _anchor(b_v1, b_v1.text), "Vernon Dursley", "inferred"),
        ContextFact(
            "f-p2",
            "speaker",
            (_anchor(b_p2_voc, b_p2_voc.text),),
            _anchor(b_p2_voc, b_p2_voc.text),
            "Petunia Dursley",
            "inferred",
        ),
        ContextFact(
            "f-p-nopair",
            "speaker",
            (_anchor(b_p_no_pair, b_p_no_pair.text),),
            _anchor(b_p_no_pair, b_p_no_pair.text),
            "Petunia Dursley",
            "inferred",
        ),
        ContextFact(
            "f-harry",
            "speaker",
            (_anchor(b_harry_line, b_harry_line.text),),
            _anchor(b_harry_line, b_harry_line.text),
            "Harry Potter",
            "inferred",
        ),
    )
    concepts = (
        _concept("c-harry", "Harry Potter", "Гарри Поттер"),
        _concept("c-dudley", "Dudley Dursley", "Дадли Дёрсли"),
        _concept("c-petunia", "Petunia Dursley", "Петуния Дёрсли"),
        _concept("c-vernon", "Vernon Dursley", "Вернон Дёрсли"),
    )
    sec = _section(
        "c1",
        0,
        "Chapter 1",
        (b0, b_scream, b_reveal, b_p1, b_v1, b_p2_voc, b_nar_break, b_p_no_pair, b_harry_line),
    )
    plan = ContentPlan(version=3, profile="content-plan-v3", context_facts=facts)
    layout = build_book_layout(
        LayoutInputs(_document((sec,)), {}, (_analysis("a1", "c1", plan=plan),), concepts, reader_level="a2")
    )
    units = layout.chapters["c1"].units

    # Forward-only anti-spoiler suppresses `‘AAAAARRRGH!’`.
    assert units[b_scream.id][0].speaker is None
    assert units[b_scream.id][0].notes == ()

    # Pair Petunia <-> Vernon: turns 1 & 2 shown; turn 3 has vocative `, Vernon.` -> suppressed!
    # (`Vernon` appeared standalone twice vs 0 `Vernon Dursley`, so short-name synthesis resolves `Вернон`.)
    assert units[b_p1.id][0].speaker == "Петуния Дёрсли"
    assert units[b_v1.id][0].speaker == "Вернон"
    assert units[b_p2_voc.id][0].speaker is None

    # After 3-sentence narrative breaks the pair (`pair is None`), vocative alone must NOT suppress!
    assert units[b_p_no_pair.id][0].speaker == "Петуния Дёрсли"

    # Synthesized short name: `Harry Potter` with 2 standalone `Harry` (> 1 `Harry Potter`) -> `Гарри`.
    assert units[b_harry_line.id][0].speaker == "Гарри"
    assert units[b_harry_line.id][0].notes[0].note.body == ("Говорит Гарри",)


def test_mixed_chapter_standalone_ipa_read_as_is_priority_opaque_a1_and_prior_chapter_penalty() -> None:
    """Case (5b): mixed chapter gives READ_AS_IS (score>=2) priority without score=0 displacing score=7;
    opaque A1 passes while banned A1 drops; prior-chapter words get -2 penalty; short chapter scales to 2."""
    # Chapter 1 introduces `colonel` in prose (without giving it IPA) so ch2 penalizes `colonel`.
    ch1_intro = _block("c1", 0, "The old colonel waited quietly by the gate.")

    # Chapter 2 (short chapter ~220 words -> limit = 2):
    # - `eight`, `another`, `together`, `school`, `because`, `would`, `should`, `people`: banned A1 -> MUST be filtered out.
    # - `laugh`: in `_OPAQUE_A1_IPA_EXCEPTIONS` (score=5) on READ_AS_IS -> eligible!
    # - `bunk`: score=0 on READ_AS_IS -> MUST NOT displace `moustache` (score=7) on TRANSLATE!
    # - `moustache`: score=7 on TRANSLATE -> MUST win over `bunk` (score=0)!
    # - `colonel`: score=5 on TRANSLATE, seen in ch1 prose -> penalized by -2 (effective=3), loses to `laugh` (5+2=7) & `moustache` (7)!
    filler = " ".join(["calm"] * 45)
    b_banned = _block("c2", 0, f"Eight another together school because would should people {filler}.")
    b_read_zero = _block("c2", 1, f"A wooden bunk stood nearby {filler}.")
    b_read_opaque = _block("c2", 2, f"She let out a loud laugh {filler}.")
    b_tr_hard = _block("c2", 3, f"He stroked his thick moustache {filler}.")
    b_tr_prior = _block("c2", 4, f"The brave colonel bowed {filler}.")

    results: dict[str, BlockProcessingResult] = {
        ch1_intro.id: BlockProcessingResult(ch1_intro.id, BlockTreatment.READ_AS_IS),
        b_banned.id: BlockProcessingResult(
            b_banned.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pron(b_banned, "Eight", "eɪt", "p-eight"),
                _pron(b_banned, "another", "əˈnʌðə", "p-another"),
                _pron(b_banned, "together", "təˈɡɛðə", "p-together"),
                _pron(b_banned, "school", "skuːl", "p-school"),
                _pron(b_banned, "because", "bɪˈkɒz", "p-because"),
                _pron(b_banned, "would", "wʊd", "p-would"),
                _pron(b_banned, "should", "ʃʊd", "p-should"),
                _pron(b_banned, "people", "ˈpiːpəl", "p-people"),
            ),
        ),
        b_read_zero.id: BlockProcessingResult(
            b_read_zero.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_pron(b_read_zero, "bunk", "bʌŋk", "p-bunk"),),
        ),
        b_read_opaque.id: BlockProcessingResult(
            b_read_opaque.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_pron(b_read_opaque, "laugh", "lɑːf", "p-laugh"),),
        ),
        b_tr_hard.id: BlockProcessingResult(
            b_tr_hard.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он погладил свои густые усы.",
            pronunciation_assistances=(_pron(b_tr_hard, "moustache", "məˈstɑːʃ", "p-moustache"),),
        ),
        b_tr_prior.id: BlockProcessingResult(
            b_tr_prior.id,
            BlockTreatment.TRANSLATE,
            translated_text="Храбрый полковник поклонился.",
            pronunciation_assistances=(_pron(b_tr_prior, "colonel", "ˈkɜːnəl", "p-colonel"),),
        ),
    }
    sections = (
        _section("c1", 0, "Chapter 1", (ch1_intro,)),
        _section("c2", 1, "Chapter 2", (b_banned, b_read_zero, b_read_opaque, b_tr_hard, b_tr_prior)),
    )
    layout = build_book_layout(LayoutInputs(_document(sections), results, (), (), reader_level="a2"))

    ch2_standalone_terms = [
        item.note.term
        for grouped in layout.chapters["c2"].units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa
    ]
    # Short chapter (~250 words) -> limit = 2; winners must be `laugh` (opaque A1 READ_AS_IS) and `moustache` (score=7 TRANSLATE).
    assert len(ch2_standalone_terms) == 2
    assert set(ch2_standalone_terms) == {"laugh", "moustache"}
    assert "bunk" not in ch2_standalone_terms
    assert "colonel" not in ch2_standalone_terms
    for banned in ("eight", "another", "together", "school", "because", "would", "should", "people"):
        assert banned not in ch2_standalone_terms


def test_mixed_chapter_five_quintiles_read_as_is_slot_and_zero_score_guard() -> None:
    """In a full-length mixed chapter (limit=15, base_quota=3), READ_AS_IS with score>=2 gets
    a guaranteed quintile slot, while READ_AS_IS with score=0 never displaces score=7 TRANSLATE."""
    filler = " ".join(["calmly"] * 60)
    # 50 blocks (10 per quintile, ~3100 words -> limit=15, base_quota=3):
    # Quintile 0 (blocks 0..9):
    #   - 3 TRANSLATE words with score=7 (`moustache`, `champagne`, `chameleon`)
    #   - 1 READ_AS_IS word with score=2 (`abrupt`) -> MUST get guaranteed 1st slot in Q0!
    # Quintile 1 (blocks 10..19):
    #   - 3 TRANSLATE words with score=7 (`chauffeur`, `silhouette`, `technique`) — wait, use score>=5/7 invariant words
    #   - 1 READ_AS_IS word with score=0 (`bunk`) -> MUST NOT displace any of the 3 TRANSLATE words in Q1!
    # Quintiles 2..4 (blocks 20..49):
    #   - 3 TRANSLATE words each (9 words total) -> all 9 selected so total across Q0..Q4 = 15 (no leftover slots).
    q0_tr = [("moustache", "məˈstɑːʃ"), ("champagne", "ʃæmˈpeɪn"), ("chameleon", "kəˈmiːliən")]
    q1_tr = [("choreograph", "ˈkɒriəɡrɑːf"), ("courageous", "kəˈreɪdʒəs"), ("chauffeur", "ˈʃəʊfə")]
    q2_tr = [("colonel", "ˈkɜːnəl"), ("draught", "drɑːft"), ("queue", "kjuː")]
    q3_tr = [("cupboard", "ˈkʌbəd"), ("whistle", "ˈwɪsəl"), ("aisle", "aɪl")]
    q4_tr = [("salmon", "ˈsæmən"), ("biscuit", "ˈbɪskɪt"), ("sword", "sɔːd")]

    blocks: list[DocumentBlock] = []
    results: dict[str, BlockProcessingResult] = {}

    def _add_tr(idx: int, word: str, ipa: str) -> None:
        blk = _block("ch1", idx, f"Translated line with {word} inside {filler}.")
        blocks.append(blk)
        results[blk.id] = BlockProcessingResult(
            blk.id,
            BlockTreatment.TRANSLATE,
            translated_text="Переведённая строка.",
            pronunciation_assistances=(_pron(blk, word, ipa, f"tr-{idx}"),),
        )

    def _add_read(idx: int, word: str | None = None, ipa: str | None = None) -> None:
        text = f"Simple line with {word} inside {filler}." if word else f"Plain filler line {idx} {filler}."
        blk = _block("ch1", idx, text)
        blocks.append(blk)
        prons = (_pron(blk, word, ipa, f"rd-{idx}"),) if (word and ipa) else ()
        results[blk.id] = BlockProcessingResult(blk.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=prons)

    # Quintile 0: 3 hard TRANSLATE + 1 READ_AS_IS (`abrupt`, score=2) + 6 fillers
    for i, (w, ipa) in enumerate(q0_tr):
        _add_tr(i, w, ipa)
    _add_read(3, "abrupt", "əˈbrʌpt")
    for i in range(4, 10):
        _add_read(i)

    # Quintile 1: 3 hard TRANSLATE + 1 READ_AS_IS (`bunk`, score=0) + 6 fillers
    for i, (w, ipa) in enumerate(q1_tr):
        _add_tr(10 + i, w, ipa)
    _add_read(13, "bunk", "bʌŋk")
    for i in range(14, 20):
        _add_read(i)

    # Quintiles 2..4: 3 hard TRANSLATE + 7 fillers each
    for q_idx, pool in ((2, q2_tr), (3, q3_tr), (4, q4_tr)):
        base = q_idx * 10
        for i, (w, ipa) in enumerate(pool):
            _add_tr(base + i, w, ipa)
        for i in range(3, 10):
            _add_read(base + i)

    sec = _section("ch1", 0, "Chapter 1", blocks)
    layout = build_book_layout(LayoutInputs(_document((sec,)), results, (), (), reader_level="a2"))
    chosen_terms = {
        item.note.term
        for grouped in layout.chapters["ch1"].units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa and item.note.term is not None
    }
    assert len(chosen_terms) == 15
    # Q0: `abrupt` (READ_AS_IS, score=2) wins its guaranteed quintile slot!
    assert "abrupt" in chosen_terms
    # Q1: `bunk` (READ_AS_IS, score=0) MUST NOT displace any of the 3 hard TRANSLATE words!
    assert "bunk" not in chosen_terms
    assert {w for w, _ in q1_tr} <= chosen_terms


def test_mr6_standalone_ipa_selection_exceptions_silent_mb_and_internationalisms() -> None:
    """MR 6: `climbing`, `scissors`, `handkerchief`, `sign` are selected; `daughter` and `amigo`/`amigos` are dropped."""
    filler = " ".join(["calmly"] * 300)
    b0 = _block("c1", 0, f"He kept climbing with scissors and a handkerchief by the sign {filler}.")
    b1 = _block("c1", 1, f"Her daughter waved to an amigo and his amigos near the casino {filler}.")
    b2 = _block("c1", 2, f"The lumber and timber sat beside the museum and hotel {filler}.")
    results = {
        b0.id: BlockProcessingResult(
            b0.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pron(b0, "climbing", "ˈklaɪmɪŋ", "p-climb"),
                _pron(b0, "scissors", "ˈsɪzəz", "p-sciss"),
                _pron(b0, "handkerchief", "ˈhæŋkətʃɪf", "p-handk"),
                _pron(b0, "sign", "saɪn", "p-sign"),
            ),
        ),
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pron(b1, "daughter", "ˈdɔːtə", "p-daughter"),
                _pron(b1, "amigo", "əˈmiːɡəʊ", "p-amigo"),
                _pron(b1, "amigos", "əˈmiːɡəʊz", "p-amigos"),
                _pron(b1, "casino", "kəˈsiːnəʊ", "p-casino"),
            ),
        ),
        b2.id: BlockProcessingResult(
            b2.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pron(b2, "lumber", "ˈlʌmbə", "p-lumber"),
                _pron(b2, "timber", "ˈtɪmbə", "p-timber"),
            ),
        ),
    }
    layout = build_book_layout(
        LayoutInputs(_document((_section("c1", 0, "Chapter 1", (b0, b1, b2)),)), results, (), (), reader_level="a2")
    )
    chosen_terms = {
        item.note.term
        for grouped in layout.chapters["c1"].units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa
    }
    assert chosen_terms == {"climbing", "scissors", "handkerchief", "sign"}



@pytest.mark.parametrize("word", "owl ceiling through though thought enough heart giant answer buried honour Draught".split())
async def test_real_dictionary_a2_targets_reach_standalone_layout(word: str) -> None:
    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource

    block = _block("c", 0, f"We noticed {word} today.")
    entry, = (await IpaDictPronunciationSource().lookup(word.casefold(), "uk")).entries
    result = BlockProcessingResult(block.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(
        PronunciationAssistance(SourceAnchor(block.id, 11, 11 + len(word), word),
                                entry.form, entry.ipa, "uk", "hint", entry.evidence),
    ))
    layout = build_book_layout(LayoutInputs(
        _document((_section("c", 0, "Chapter", (block,)),)), {block.id: result}, (), (), "a2",
    ))
    assert [n.term.casefold() for n in _notes_for(layout, "c", block.id) if n.is_standalone_ipa] == [word.casefold()]


@pytest.mark.parametrize("count,chapters,expected", [(4, 1, False), (5, 1, True), (2, 2, True)])
async def test_low_score_approved_term_uses_book_mentions(count, chapters, expected):
    from dataclasses import replace

    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource

    entry, = (await IpaDictPronunciationSource().lookup("sickle", "uk")).entries
    blocks = [
        _block(f"c{i}", 0, "They found " + " and ".join(["Sickle"] * (count - chapters + 1 if i == 0 else 1)) + ".")
        for i in range(chapters)
    ]
    sections = tuple(_section(f"c{i}", i, f"Chapter {i}", (block,)) for i, block in enumerate(blocks))
    first = blocks[0]
    result = BlockProcessingResult(first.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(
        PronunciationAssistance(SourceAnchor(first.id, 11, 17, "Sickle"), entry.form, entry.ipa, "uk", "hint", entry.evidence),
    ))
    concept = replace(_concept("term", "Sickle", "серп"), type=ConceptType.TERM)
    layout = build_book_layout(LayoutInputs(_document(sections), {first.id: result}, (), (concept,), "a2"))
    assert any(n.is_standalone_ipa for n in _notes_for(layout, "c0", first.id)) is expected


async def test_low_score_approved_terms_have_a_book_wide_limit():
    from dataclasses import replace

    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource

    words = "cat dog pig hen fox bun ram cob rod bed pen tin bin cup gum lip".split()
    sections = []
    results = {}
    concepts = []
    source = IpaDictPronunciationSource()
    for i, word in enumerate(words):
        term = word.title()
        block = _block(word, 0, " ".join([term] * 5))
        sections.append(_section(word, i, f"Chapter {i}", (block,)))
        entry, = (await source.lookup(word, "uk")).entries
        results[block.id] = BlockProcessingResult(block.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(
            PronunciationAssistance(SourceAnchor(block.id, 0, len(word), term), entry.form, entry.ipa, "uk", word, entry.evidence),
        ))
        concepts.append(replace(_concept(word, term, "термин"), type=ConceptType.TERM))
    layout = build_book_layout(LayoutInputs(_document(sections), results, (), concepts, "a2"))
    shown = [note for section in sections for note in _notes_for(layout, section.id, section.blocks[0].id)
             if note.is_standalone_ipa]
    assert len(shown) == 15


@pytest.mark.parametrize("count,opponent_score,wins", [(4, 3, False), (5, 3, True), (14, 4, False), (15, 4, True)])
def test_frequency_bonus_at_five_and_fifteen_mentions(count, opponent_score, wins):
    from linguary.application.layout.book import _select_chapter_standalone_ipa, _StandaloneCandidate
    from linguary.application.pronunciation_projection import PronunciationOccurrence

    def candidate(block_id, quote, ipa, score, mentions, index):
        occurrence = PronunciationOccurrence(block_id, block_id, 0, len(quote), quote, ipa, "uk", "Dictionary", None, True)
        return _StandaloneCandidate(index, block_id, occurrence, quote, score, book_occurrences=mentions)

    candidates = [candidate("early", "cat", "/kæt/", opponent_score, 1, 0),
                  candidate("later", "owl", "/aʊl/", 3, count, 1)]
    chosen = _select_chapter_standalone_ipa(candidates, total_blocks=2, limit=1)
    assert (("later", 0, 3) in chosen) is wins


@pytest.mark.parametrize(("canonical", "expected"), [("Sickle", False), ("sickle", True)])
async def test_ordinary_term_counts_only_glossary_case_across_chapters(canonical, expected):
    from dataclasses import replace

    from linguary.adapters.pronunciation.source import IpaDictPronunciationSource
    from linguary.application.block_processing import _backfill_opaque_proper_name_pronunciations
    from linguary.application.validators.pronunciation import PronunciationSelection
    from linguary.domain.processing import GlossarySnapshot, GlossarySnapshotEntry

    blocks = (_block("c0", 0, "One Sickle."), _block("c1", 0, "One sickle, two sickle, three sickle, four sickle."))
    sections = tuple(_section(f"c{i}", i, f"Chapter {i}", (block,)) for i, block in enumerate(blocks))
    concept = replace(_concept("term", canonical, "монета"), type=ConceptType.TERM)
    glossary = GlossarySnapshot((GlossarySnapshotEntry(canonical, "монета", ConceptType.TERM, TermStatus.APPROVED),))
    selection = await _backfill_opaque_proper_name_pronunciations(
        PronunciationSelection(), source=IpaDictPronunciationSource(), variant="uk", scope_id="run",
        texts={block.id: block.text for block in blocks}, glossary=glossary,
    )
    results = {block.id: BlockProcessingResult(block.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=tuple(
        item for item in selection.accepted if item.anchor.block_id == block.id
    )) for block in blocks}
    layout = build_book_layout(LayoutInputs(_document(sections), results, (), (concept,), "a2"))
    shown = [n for section in sections for n in _notes_for(layout, section.id, section.blocks[0].id) if n.is_standalone_ipa]
    assert bool(shown) is expected
