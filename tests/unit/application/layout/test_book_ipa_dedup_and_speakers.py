"""Regression tests for book-wide/intra-chapter IPA dedup, LayoutFeatures, dialogue quotes, and speakers."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from linguary.application.layout.book import (
    LayoutInputs,
    _part_explicitly_names_speaker,
    _part_self_identifies_speaker,
    _speaker_name,
    _strip_quoted_speech,
    build_book_layout,
)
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
    GlossaryCandidate,
    SourceReference,
    TermConcept,
    TermStatus,
    TermVariant,
    TreatmentPlan,
)
from linguary.domain.content_plan import (
    ContentPlan,
    ContextFact,
    Difficulty,
    RequiredPoint,
    SourceAnchor,
)
from linguary.domain.learning import FragmentAssistance
from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

_BOOK_ID = "book-ipa-speakers"


def _block(
    section_id: str,
    order: int,
    text: str,
    *,
    kind: BlockType = BlockType.PARAGRAPH,
) -> DocumentBlock:
    return DocumentBlock.create(
        document_id=_BOOK_ID,
        section_id=section_id,
        type=kind,
        order=order,
        text=text,
        source_reference=SourceReference(f"{section_id}.xhtml", f"/body/p[{order + 1}]"),
    )


def _section(section_id: str, order: int, title: str, blocks: Sequence[DocumentBlock]) -> DocumentSection:
    return DocumentSection(
        id=section_id,
        document_id=_BOOK_ID,
        title=title,
        order=order,
        source_resource_path=f"{section_id}.xhtml",
        blocks=tuple(blocks),
    )


def _document(sections: Sequence[DocumentSection]) -> CanonicalDocument:
    return CanonicalDocument(
        id=_BOOK_ID,
        metadata=BookMetadata(title="Test Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=tuple(sections),
    )


def _anchor(block: DocumentBlock, quote: str) -> SourceAnchor:
    start = block.text.index(quote)
    return SourceAnchor(block.id, start, start + len(quote), quote)


def _difficulty(block: DocumentBlock, quote: str, diff_id: str, kind: str = "vocabulary") -> Difficulty:
    return Difficulty(
        diff_id,
        (_anchor(block, quote),),
        block.id,
        kind,
        "useful",
        "lexical_hint",
        (RequiredPoint(f"p-{diff_id}", "Explain the word"),),
    )


def _assistance(diff: Difficulty, text: str, kind: str = "lexical_hint") -> FragmentAssistance:
    return FragmentAssistance(
        diff.id,
        tuple(point.id for point in diff.required_points),
        kind,
        text,
        diff.anchors,
    )


def _pronunciation(
    block: DocumentBlock,
    word: str,
    ipa: str,
    hint_id: str,
    *,
    variant: str = "uk",
) -> PronunciationAssistance:
    return PronunciationAssistance(
        _anchor(block, word),
        word,
        ipa,
        variant,
        hint_id,
        PronunciationEvidence(
            "synthetic",
            "v1",
            f"e-{hint_id}",
            "s-1",
            "word",
            word,
            ipa,
            "Synthetic",
        ),
    )


def _candidate(analysis_id: str, cand_id: str, source: str, translation: str) -> GlossaryCandidate:
    return GlossaryCandidate(
        id=cand_id,
        analysis_id=analysis_id,
        source_text=source,
        type=ConceptType.PERSON,
        suggested_translation=translation,
        confidence=0.9,
        model_flagged_review=False,
        requires_review=False,
        description="",
    )


def _fact(
    fact_id: str,
    block: DocumentBlock,
    quote: str,
    value: str,
    certainty: str = "inferred",
) -> ContextFact:
    anchor = _anchor(block, quote)
    return ContextFact(fact_id, "speaker", (anchor,), anchor, value=value, certainty=certainty)


def _analysis(
    analysis_id: str,
    section_id: str,
    *,
    candidates: Sequence[GlossaryCandidate] = (),
    difficulties: Sequence[Difficulty] = (),
    facts: Sequence[ContextFact] = (),
) -> ChapterAnalysis:
    plan = (
        ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=tuple(difficulties),
            context_facts=tuple(facts),
        )
        if (difficulties or facts)
        else None
    )
    return ChapterAnalysis(
        id=analysis_id,
        section_id=section_id,
        coverage_status=CoverageStatus.COMPLETE,
        treatment_plan=TreatmentPlan(section_id),
        translation_instructions="",
        chapter_summary="Summary.",
        glossary_candidates=tuple(candidates),
        content_plan=plan,
    )


def _all_notes(layout, section_id: str, block_id: str):
    return tuple(
        item.note
        for unit in layout.chapters[section_id].units[block_id]
        for item in unit.notes
    )


def test_build_book_layout_deduplicates_ipa_across_chapters_and_within_same_chapter() -> None:
    """Attached + standalone IPA share one book-wide `seen_ipa_lemmas` set and prevent Pass 1 -> Pass 2 races."""
    # Chapter 1:
    # - b1_though has single-word FragmentAssistance on `though` + IPA `/ðəʊ/`
    # - b1_ghost_early has unmatched `ghosts` -> enters Pass 1 chapter_candidates
    # - b1_ghost_late (same chapter!) attaches `ghosts` IPA to a single-word FragmentAssistance
    b1_though = _block("ch1", 0, "He smiled, though he felt tired.")
    b1_ghost_early = _block("ch1", 1, "Strange ghosts drifted along the corridor.")
    b1_ghost_late = _block("ch1", 2, "Everyone watched the ghosts silently.")

    # Chapter 2 and Chapter 3 repeat `though` on single-word FragmentAssistance.
    b2_though = _block("ch2", 0, "She waited, though nobody came.")
    b3_though = _block("ch3", 0, "They ran, though the path was dark.")

    d1_though = _difficulty(b1_though, "though", "d1-though")
    d1_ghost = _difficulty(b1_ghost_late, "ghosts", "d1-ghost")
    d2_though = _difficulty(b2_though, "though", "d2-though")
    d3_though = _difficulty(b3_though, "though", "d3-though")

    doc = _document(
        (
            _section("ch1", 0, "Chapter 1", (b1_though, b1_ghost_early, b1_ghost_late)),
            _section("ch2", 1, "Chapter 2", (b2_though,)),
            _section("ch3", 2, "Chapter 3", (b3_though,)),
        )
    )
    results = {
        b1_though.id: BlockProcessingResult(
            b1_though.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(d1_though, "even if, however"),),
            pronunciation_assistances=(_pronunciation(b1_though, "though", "ðˈəʊ", "p-th-1"),),
        ),
        b1_ghost_early.id: BlockProcessingResult(
            b1_ghost_early.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pronunciation(b1_ghost_early, "ghosts", "ɡˈəʊsts", "p-gh-1"),
            ),
        ),
        b1_ghost_late.id: BlockProcessingResult(
            b1_ghost_late.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(d1_ghost, "spirits of dead people"),),
            pronunciation_assistances=(
                _pronunciation(b1_ghost_late, "ghosts", "ɡˈəʊsts", "p-gh-2"),
            ),
        ),
        b2_though.id: BlockProcessingResult(
            b2_though.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(d2_though, "even if, however"),),
            pronunciation_assistances=(_pronunciation(b2_though, "though", "ðˈəʊ", "p-th-2"),),
        ),
        b3_though.id: BlockProcessingResult(
            b3_though.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(d3_though, "though meaning although"),),
            pronunciation_assistances=(_pronunciation(b3_though, "though", "ðˈəʊ", "p-th-3"),),
        ),
    }
    analyses = (
        _analysis("a1", "ch1", difficulties=(d1_though, d1_ghost)),
        _analysis("a2", "ch2", difficulties=(d2_though,)),
        _analysis("a3", "ch3", difficulties=(d3_though,)),
    )

    layout = build_book_layout(
        LayoutInputs(doc, results, analyses, (), reader_level="a2", english_help=True)
    )

    # `though` gets IPA only in Chapter 1, and carries `body_language="en"` from source_language.
    ch1_though_notes = _all_notes(layout, "ch1", b1_though.id)
    assert len(ch1_though_notes) == 1
    assert ch1_though_notes[0].ipa == "/ðəʊ/"
    assert ch1_though_notes[0].body_language == "en"

    ch2_though_notes = _all_notes(layout, "ch2", b2_though.id)
    assert len(ch2_though_notes) == 1
    assert ch2_though_notes[0].ipa is None
    assert ch2_though_notes[0].body_language == "en"

    ch3_though_notes = _all_notes(layout, "ch3", b3_though.id)
    assert len(ch3_though_notes) == 1
    assert ch3_though_notes[0].ipa is None

    # Intra-chapter Pass 1 -> Pass 2 race: `ghosts` is NOT shown standalone in b1_ghost_early
    # because b1_ghost_late attached `ghosts` IPA later in the same chapter.
    assert _all_notes(layout, "ch1", b1_ghost_early.id) == ()
    ch1_ghost_late_notes = _all_notes(layout, "ch1", b1_ghost_late.id)
    assert len(ch1_ghost_late_notes) == 1
    assert ch1_ghost_late_notes[0].ipa == "/ɡəʊsts/"
    assert ch1_ghost_late_notes[0].is_standalone_ipa is False

    # Count total IPA appearances across the whole book: 1 for `though`, 1 for `ghosts`.
    all_ipa_notes = [
        item.note
        for chapter in layout.chapters.values()
        for grouped in chapter.units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.ipa
    ]
    assert len(all_ipa_notes) == 2


def test_build_book_layout_features_has_poems_false_when_untranslated() -> None:
    """`has_poems` is True ONLY when at least one poem unit actually has a non-empty translation."""
    poem_block = _block("ch1", 0, "Oh, you may not think I am pretty", kind=BlockType.POEM)
    ipa_block = _block("ch1", 1, "A mysterious colonel arrived.")
    doc = _document((_section("ch1", 0, "Chapter 1", (poem_block, ipa_block)),))

    untranslated_results = {
        poem_block.id: BlockProcessingResult(
            poem_block.id,
            BlockTreatment.READ_AS_IS,
            translated_text=None,
        ),
        ipa_block.id: BlockProcessingResult(
            ipa_block.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_pronunciation(ipa_block, "colonel", "kˈɜːnəl", "p-col"),),
        ),
    }
    untranslated_layout = build_book_layout(
        LayoutInputs(doc, untranslated_results, (), (), reader_level="a2", english_help=True)
    )
    assert untranslated_layout.chapters["ch1"].units[poem_block.id][0].lines is True
    assert untranslated_layout.features.has_poems is False
    assert untranslated_layout.features.english_help is True
    assert untranslated_layout.features.ipa_variants == frozenset({"uk"})

    translated_results = {
        poem_block.id: BlockProcessingResult(
            poem_block.id,
            BlockTreatment.TRANSLATE,
            translated_text="Переведённая строка",
            segment_treatments=(BlockTreatment.TRANSLATE,),
            segment_translations=("Переведённая строка",),
        ),
    }
    translated_layout = build_book_layout(
        LayoutInputs(doc, translated_results, (), (), reader_level="a2", english_help=False)
    )
    assert translated_layout.features.has_poems is True
    assert translated_layout.features.english_help is False


def test_speaker_name_uses_short_name_for_candidate_by_key_without_user_concept() -> None:
    """Auto-approved PERSON candidates without TermConcept shorten uniquely without surname collisions."""
    ch1_nar = _block(
        "ch1",
        0,
        "Hagrid arrived on a motorbike. Hagrid wiped his eyes. Hagrid handed over the bundle. "
        "Dursley frowned. Dursley shouted. Dursley slammed the door. Dursley paced.",
    )
    ch1_dlg_hagrid = _block("ch1", 1, "‘Yeh’re a wizard, Harry.’")
    ch1_dlg_vernon = _block("ch1", 2, "‘Stop talking nonsense!’")
    ch1_dlg_petunia = _block("ch1", 3, "‘We swore we’d put a stop to it.’")
    doc = _document(
        (
            _section(
                "ch1",
                0,
                "Chapter 1",
                (ch1_nar, ch1_dlg_hagrid, ch1_dlg_vernon, ch1_dlg_petunia),
            ),
        )
    )
    candidates = (
        _candidate("a1", "c-rubeus", "Rubeus Hagrid", "Рубеус Хагрид"),
        _candidate("a1", "c-hagrid", "Hagrid", "Хагрид"),
        _candidate("a1", "c-vernon", "Vernon Dursley", "Вернон Дёрсли"),
        _candidate("a1", "c-petunia", "Petunia Dursley", "Петуния Дёрсли"),
        _candidate("a1", "c-dursley", "Dursley", "Дёрсли"),
    )
    facts = (
        _fact("f-hagrid", ch1_dlg_hagrid, ch1_dlg_hagrid.text, "Rubeus Hagrid"),
        _fact("f-vernon", ch1_dlg_vernon, ch1_dlg_vernon.text, "Vernon Dursley"),
        _fact("f-petunia", ch1_dlg_petunia, ch1_dlg_petunia.text, "Petunia Dursley"),
    )
    analyses = (_analysis("a1", "ch1", candidates=candidates, facts=facts),)
    concepts: tuple[TermConcept, ...] = ()

    # Direct `_speaker_name` checks with empty `concepts`:
    assert _speaker_name("Rubeus Hagrid", concepts, analyses, "ru", document=doc, section_order=0) == "Хагрид"
    assert _speaker_name("Vernon Dursley", concepts, analyses, "ru", document=doc, section_order=0) == "Вернон Дёрсли"
    assert _speaker_name("Petunia Dursley", concepts, analyses, "ru", document=doc, section_order=0) == "Петуния Дёрсли"

    # End-to-end layout check:
    layout = build_book_layout(LayoutInputs(doc, {}, analyses, concepts, reader_level="a2"))
    units = layout.chapters["ch1"].units
    assert units[ch1_dlg_hagrid.id][0].speaker == "Хагрид"
    assert units[ch1_dlg_hagrid.id][0].notes[0].note.body == ("Говорит Хагрид",)
    assert units[ch1_dlg_vernon.id][0].speaker == "Вернон Дёрсли"
    assert units[ch1_dlg_petunia.id][0].speaker == "Петуния Дёрсли"


def test_speaker_self_intro_and_consecutive_roll_call_suppression_no_blinking() -> None:
    """`introduced meself` suppresses self-intro; 4 consecutive roll-call lines keep only #1 without blinking."""
    assert (
        _part_self_identifies_speaker(
            "‘True, I haven’t introduced meself. Rubeus Hagrid, Keeper of Keys.’",
            ("Rubeus Hagrid", "Hagrid"),
        )
        is True
    )

    intro = _block("ch1", 0, "‘True, I haven’t introduced meself. Rubeus Hagrid, Keeper of Keys.’")
    roll_1 = _block("ch1", 1, "‘Bones, Susan!’")
    roll_2 = _block("ch1", 2, "‘Boot, Terry!’")
    roll_3 = _block("ch1", 3, "‘Brocklehurst, Mandy!’")
    roll_4 = _block("ch1", 4, "‘Brown, Lavender!’")
    long_nar = _block(
        "ch1",
        5,
        "Lavender ran up to the stool. The hat slipped over her ears. The whole hall waited quietly.",
    )
    roll_5 = _block("ch1", 6, "‘Bulstrode, Millicent!’")
    alt_1 = _block("ch1", 7, "‘Wait!’")
    alt_2 = _block("ch1", 8, "‘No!’")
    alt_3 = _block("ch1", 9, "‘Why?’")

    doc = _document(
        (
            _section(
                "ch1",
                0,
                "Chapter 7",
                (intro, roll_1, roll_2, roll_3, roll_4, long_nar, roll_5, alt_1, alt_2, alt_3),
            ),
        )
    )
    candidates = (
        _candidate("a1", "c-hagrid", "Rubeus Hagrid", "Рубеус Хагрид"),
        _candidate("a1", "c-mcgonagall", "Professor McGonagall", "профессор Макгонагалл"),
        _candidate("a1", "c-harry", "Harry", "Гарри"),
        _candidate("a1", "c-ron", "Ron", "Рон"),
    )
    facts = (
        _fact("f-intro", intro, intro.text, "Rubeus Hagrid"),
        _fact("f-r1", roll_1, roll_1.text, "Professor McGonagall"),
        _fact("f-r2", roll_2, roll_2.text, "Professor McGonagall"),
        _fact("f-r3", roll_3, roll_3.text, "Professor McGonagall"),
        _fact("f-r4", roll_4, roll_4.text, "Professor McGonagall"),
        _fact("f-r5", roll_5, roll_5.text, "Professor McGonagall"),
        _fact("f-a1", alt_1, alt_1.text, "Harry"),
        _fact("f-a2", alt_2, alt_2.text, "Ron"),
        _fact("f-a3", alt_3, alt_3.text, "Harry"),
    )
    analyses = (_analysis("a1", "ch1", candidates=candidates, facts=facts),)

    layout = build_book_layout(LayoutInputs(doc, {}, analyses, (), reader_level="a2", english_help=True))
    units = layout.chapters["ch1"].units

    # Self-intro suppressed.
    assert units[intro.id][0].speaker is None
    assert units[intro.id][0].notes == ()

    # Roll call: only 1st line gets speaker; 2nd, 3rd, and 4th are suppressed without blinking!
    assert units[roll_1.id][0].speaker == "профессор Макгонагалл"
    assert units[roll_1.id][0].notes[0].note.body == ("Говорит профессор Макгонагалл",)
    assert units[roll_2.id][0].speaker is None
    assert units[roll_2.id][0].notes == ()
    assert units[roll_3.id][0].speaker is None
    assert units[roll_3.id][0].notes == ()
    assert units[roll_4.id][0].speaker is None
    assert units[roll_4.id][0].notes == ()

    # Long narrative (> 2 sentences) resets `last_announced_speaker`, so roll_5 announces again.
    assert units[roll_5.id][0].speaker == "профессор Макгонагалл"
    assert units[roll_5.id][0].notes[0].note.body == ("Говорит профессор Макгонагалл",)

    # Alternating dialogue A -> B -> A preserves all 3 speaker labels.
    assert units[alt_1.id][0].speaker == "Гарри"
    assert units[alt_2.id][0].speaker == "Рон"
    assert units[alt_3.id][0].speaker == "Гарри"


def test_strip_quoted_speech_uses_domain_dialogue_quotes() -> None:
    """Unclosed multi-paragraph British quote containing `Dursleys’` is stripped cleanly."""
    unclosed = "‘The Dursleys’ house was dark and Vernon never smiled at the boy"
    assert _strip_quoted_speech(unclosed).strip() == ""
    assert (
        _part_explicitly_names_speaker(
            unclosed,
            ("Vernon Dursley", "Vernon"),
            "Vernon Dursley",
        )
        is False
    )


def test_mr5_a2_deprioritizes_simple_standalone_ipa_while_preserving_attached_manual_labels_and_key() -> None:
    """MR 5: A2 deprioritizes confirmed simple standalone words, keeps attached/manual/labels, and cleans ipa_key."""
    from linguary.domain import GlossaryHint
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    )

    filler = " ".join(["calm"] * 45)
    # Mixed short A2 chapter (limit=2):
    # - `appear` (score=4, A2 core) & `disappear` (score=5, A2 core) on READ_AS_IS -> deprioritized!
    # - `marshmallow` (score=5, non-core) & `creature` (score=2, non-core) on TRANSLATE -> WIN the 2 slots!
    # - `scented` (auto-picked unstressed UK /sɛntɪd/) -> excluded from projection!
    # - `mirror` (A2 core, attached to GlossaryHint) -> preserved as attached IPA!
    # - `direction` (A2 core, explicit glossary_approved) -> preserved as explicit user decision!
    # - `daydress` (UK /ˈdeɪdres/ -> /ˈdeɪdrɛs/) attached -> verifies /ɛ/ + /eɪ/ without standalone /e/ in ipa_key!
    controls = " ".join(["appear disappear might news school wasn't few"] * 15)
    b0_read = _block("ch1", 0, f"A scented ghost will appear and disappear beside direction {controls}.")
    b1_tr = _block("ch1", 1, f"A strange creature roasted a marshmallow {filler}.")
    b2_att = _block("ch1", 2, f"She checked her mirror in a silk daydress {filler}.")

    gl_direction = PronunciationAssistance(
        _anchor(b0_read, "direction"),
        "direction",
        "dɪˈrɛkʃən",
        "uk",
        "p-gl-dir",
        PronunciationEvidence(
            GLOSSARY_PRONUNCIATION_SOURCE_ID,
            GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            "glossary:direction:uk",
            None,
            None,
            "direction",
            "dɪˈrɛkʃən",
            GLOSSARY_PRONUNCIATION_ATTRIBUTION,
            kind="glossary_approved",
        ),
    )

    doc = _document((_section("ch1", 0, "Chapter 1", (b0_read, b1_tr, b2_att)),))
    results = {
        b0_read.id: BlockProcessingResult(
            b0_read.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pronunciation(b0_read, "scented", "sɛntɪd", "p-scented"),
                _pronunciation(b0_read, "appear", "əˈpɪə", "p-appear"),
                _pronunciation(b0_read, "disappear", "ˌdɪsəˈpɪə", "p-disappear"),
                *(_pronunciation(b0_read, word, ipa, f"p-{word}") for word, ipa in (
                    ("might", "maɪt"), ("news", "njuːz"), ("school", "skuːl"), ("wasn't", "ˈwɒzənt"), ("few", "fjuː"),
                )),
                gl_direction,
            ),
        ),
        b1_tr.id: BlockProcessingResult(
            b1_tr.id,
            BlockTreatment.TRANSLATE,
            translated_text="Странное существо поджарило зефир.",
            pronunciation_assistances=(
                _pronunciation(b1_tr, "creature", "ˈkriːtʃə", "p-creature"),
                _pronunciation(b1_tr, "marshmallow", "mɑːʃˈmæləʊ", "p-marshmallow"),
            ),
        ),
        b2_att.id: BlockProcessingResult(
            b2_att.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("mirror", "зеркало"),
                GlossaryHint("daydress", "повседневное платье"),
            ),
            pronunciation_assistances=(
                _pronunciation(b2_att, "mirror", "ˈmɪrə", "p-mirror"),
                _pronunciation(b2_att, "daydress", "ˈdeɪdres", "p-daydress"),
            ),
        ),
    }

    a2_layout = build_book_layout(LayoutInputs(doc, results, (), (), reader_level="a2"))
    standalone = [
        (item.note.term, item.note.ipa, item.note.labels, item.note.variant)
        for grouped in a2_layout.chapters["ch1"].units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa
    ]
    assert standalone == [
        ("direction", "/dɪˈrɛkʃən/", ("Произношение.",), "uk"),
        ("creature", "/ˈkriːtʃə/", ("Произношение.",), "uk"),
        ("marshmallow", "/ˌmɑːʃˈmæləʊ/", ("Произношение.",), "uk"),
    ]
    assert a2_layout.features.ipa_variants == frozenset({"uk"})

    # Attached IPA on simple A2 word (`mirror`) and DRESS-normalized `daydress` are both preserved.
    attached = [
        (note.term, note.ipa, note.is_standalone_ipa)
        for note in _all_notes(a2_layout, "ch1", b2_att.id)
    ]
    assert attached == [
        ("mirror", "/ˈmɪrə/", False),
        ("daydress", "/ˈdeɪdrɛs/", False),
    ]

    # IPA reference built strictly from displayed UK transcriptions: no standalone `e`, updated `ə` copy.
    key_by_symbol = {item.symbol: item for item in a2_layout.ipa_key}
    assert "e" not in key_by_symbol
    assert {"ɛ", "eɪ", "ə"} <= set(key_by_symbol)
    assert (
        key_by_symbol["ə"].description
        == "слабый безударный звук между «а» и «э» (как первое «о» в «молоко»)"
    )

    # Non-A2 reader level does NOT apply the A2 simple-word penalty (`disappear` + `appear` on READ_AS_IS outrank `creature`).
    b1_layout = build_book_layout(LayoutInputs(doc, results, (), (), reader_level="b1"))
    b1_standalone_terms = {
        item.note.term
        for grouped in b1_layout.chapters["ch1"].units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa
    }
    assert "disappear" in b1_standalone_terms
    assert "scented" not in b1_standalone_terms


def test_mr5_a2_simple_word_in_sparse_quintile_does_not_steal_slot_from_harder_quintile() -> None:
    """In a 50-block A2 chapter, a low-effective-score simple A2 word in Q0 yields to non-core words in Q1..Q4."""
    filler = " ".join(["calmly"] * 60)
    non_core_words = [
        ("moustache", "məˈstɑːʃ"),
        ("champagne", "ʃæmˈpeɪn"),
        ("chameleon", "kəˈmiːliən"),
        ("choreograph", "ˈkɒriəɡrɑːf"),
        ("courageous", "kəˈreɪdʒəs"),
        ("chauffeur", "ˈʃəʊfə"),
        ("colonel", "ˈkɜːnəl"),
        ("draught", "drɑːft"),
        ("marshmallow", "mɑːʃˈmæləʊ"),
        ("whistle", "ˈwɪsəl"),
        ("aisle", "aɪl"),
        ("salmon", "ˈsæmən"),
        ("sword", "sɔːd"),
        ("fascinating", "ˈfæsɪˌneɪtɪŋ"),
        ("creature", "ˈkriːtʃə"),
    ]
    blocks: list[DocumentBlock] = []
    results: dict[str, BlockProcessingResult] = {}
    # Q0 (blocks 0..9): only 1 confirmed simple A2 word (`appear`, score=4, eff=1) on READ_AS_IS.
    b_q0 = _block("ch1", 0, f"A shadow might appear here {filler}.")
    blocks.append(b_q0)
    results[b_q0.id] = BlockProcessingResult(
        b_q0.id,
        BlockTreatment.READ_AS_IS,
        pronunciation_assistances=(_pronunciation(b_q0, "appear", "əˈpɪə", "p-q0-appear"),),
    )
    for idx in range(1, 10):
        blk = _block("ch1", idx, f"Plain line {idx} {filler}.")
        blocks.append(blk)
        results[blk.id] = BlockProcessingResult(blk.id, BlockTreatment.READ_AS_IS)
    # Q1..Q4 (blocks 10..49): 15 non-core words distributed across Q1..Q4 (4, 4, 4, 3).
    word_iter = iter(non_core_words)
    for q_idx, count in ((1, 4), (2, 4), (3, 4), (4, 3)):
        base = q_idx * 10
        for offset in range(10):
            idx = base + offset
            if offset < count:
                word, ipa = next(word_iter)
                blk = _block("ch1", idx, f"Translated line with {word} inside {filler}.")
                blocks.append(blk)
                results[blk.id] = BlockProcessingResult(
                    blk.id,
                    BlockTreatment.TRANSLATE,
                    translated_text="Перевод.",
                    pronunciation_assistances=(_pronunciation(blk, word, ipa, f"p-nc-{idx}"),),
                )
            else:
                blk = _block("ch1", idx, f"Filler {idx} {filler}.")
                blocks.append(blk)
                results[blk.id] = BlockProcessingResult(blk.id, BlockTreatment.READ_AS_IS)

    layout = build_book_layout(
        LayoutInputs(_document((_section("ch1", 0, "Chapter 1", blocks),)), results, (), (), reader_level="a2")
    )
    chosen = {
        item.note.term
        for grouped in layout.chapters["ch1"].units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa
    }
    assert chosen == {word for word, _ in non_core_words}
    assert "appear" not in chosen


def test_mr5_titled_speaker_names_from_concept_note_and_cumulative_narrative_turn_reset() -> None:
    """MR 5: `_speaker_index` resolves Uncle/Aunt/Auntie from approved concept `note`, and
    `SpeakerTurnTracker` accumulates narrative sentences across blocks before resetting."""
    from linguary.domain import ConceptType, TermConcept, TermStatus, TermVariant

    c_mr = TermConcept(
        id="c-mr",
        book_id=_BOOK_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Mr Dursley",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-mr", "ru", "мистер Дёрсли", TermStatus.APPROVED),),
        note="Мужской род; Vernon → «Вернон»; полное имя Vernon Dursley → «Вернон Дёрсли».",
    )
    c_mrs = TermConcept(
        id="c-mrs",
        book_id=_BOOK_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Mrs Dursley",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-mrs", "ru", "миссис Дёрсли", TermStatus.APPROVED),),
        note="Женский род; Petunia → Петуния; фамилия не склоняется.",
    )
    c_marge = TermConcept(
        id="c-marge",
        book_id=_BOOK_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Mrs Marge",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-marge", "ru", "миссис Мардж", TermStatus.APPROVED),),
        note="В семье: Auntie Marge → «Тётя Мардж».",
    )
    c_harry = TermConcept(
        id="c-harry",
        book_id=_BOOK_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Harry",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-harry", "ru", "Гарри", TermStatus.APPROVED),),
    )
    concepts = (c_mr, c_mrs, c_marge, c_harry)

    # 1. Direct `_speaker_name` resolution for Uncle/Aunt/Auntie without polluting shared surname `Dursley`.
    assert _speaker_name("Uncle Vernon", concepts, (), "ru") == "дядя Вернон"
    assert _speaker_name("Aunt Petunia", concepts, (), "ru") == "тётя Петуния"
    assert _speaker_name("Auntie Marge", concepts, (), "ru") == "тётя Мардж"
    assert _speaker_name("Auntie Petunia", concepts, (), "ru") == "тётя Петуния"
    assert _speaker_name("Dursley", concepts, (), "ru") is None

    # 2. Layout: titled speakers + cumulative 2 + 1 narrative reset vs 1 + 1 suppression.
    b_vern = _block("ch2", 0, "‘Get in the car!’")
    b_pet = _block("ch2", 1, "‘Comb your hair!’")
    b_h1 = _block("ch2", 2, "‘Hello,’ said Harry.")
    b_nar_2 = _block("ch2", 3, "The snake jabbed its tail at a little sign next to the glass. Harry peered at it.")
    b_nar_1 = _block("ch2", 4, "Boa Constrictor, Brazil.")
    b_h2 = _block("ch2", 5, "‘Was it nice there?’")
    b_short_1 = _block("ch2", 6, "The snake blinked.")
    b_short_2 = _block("ch2", 7, "It looked back.")
    b_h3 = _block("ch2", 8, "‘I see.’")

    doc = _document(
        (_section("ch2", 0, "Chapter 2", (b_vern, b_pet, b_h1, b_nar_2, b_nar_1, b_h2, b_short_1, b_short_2, b_h3)),)
    )
    facts = (
        _fact("f-v", b_vern, b_vern.text, "Uncle Vernon"),
        _fact("f-p", b_pet, b_pet.text, "Aunt Petunia"),
        _fact("f-h2", b_h2, b_h2.text, "Harry"),
        _fact("f-h3", b_h3, b_h3.text, "Harry"),
    )
    layout = build_book_layout(
        LayoutInputs(doc, {}, (_analysis("a-ch2", "ch2", facts=facts),), concepts, reader_level="a2")
    )
    units = layout.chapters["ch2"].units

    assert units[b_vern.id][0].speaker == "дядя Вернон"
    assert units[b_vern.id][0].notes[0].note.body == ("Говорит дядя Вернон",)
    assert units[b_pet.id][0].speaker == "тётя Петуния"
    assert units[b_pet.id][0].notes[0].note.body == ("Говорит тётя Петуния",)
    # After 2 + 1 = 3 (> 2) narrative sentences, `last_speaker` resets -> `Говорит Гарри` is restored!
    assert units[b_h2.id][0].speaker == "Гарри"
    assert units[b_h2.id][0].notes[0].note.body == ("Говорит Гарри",)
    # After 1 + 1 = 2 (<= 2) narrative sentences, same speaker stays suppressed (no blinking)!
    assert units[b_h3.id][0].speaker is None
    assert units[b_h3.id][0].notes == ()

    # 3. Surname declension notes on titled concepts must NEVER leak shared surname `Dursley` into `_speaker_name`.
    surname_concepts = (
        TermConcept(
            id="c-mr-s",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Mr Dursley",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-mr-s", "ru", "мистер Дёрсли", TermStatus.APPROVED),),
            note="Мужской род; фамилия Dursley (Дёрсли) не склоняется; Dursley → «Дёрсли»; Vernon → «Вернон».",
        ),
        TermConcept(
            id="c-mrs-s",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Mrs Dursley",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-mrs-s", "ru", "миссис Дёрсли", TermStatus.APPROVED),),
            note="Женский род; Dursley — Дёрсли; Дёрсли (Dursley); Petunia → «Петуния».",
        ),
        TermConcept(
            id="c-unc-s",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Uncle Vernon",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-unc-s", "ru", "дядя Вернон", TermStatus.APPROVED),),
            note="Фамилия Dursley (Дёрсли) не склоняется; Dursley → «Дёрсли».",
        ),
        TermConcept(
            id="c-vern-s",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Vernon Dursley",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-vern-s", "ru", "Вернон Дёрсли", TermStatus.APPROVED),),
            note="Фамилия Dursley (Дёрсли) не склоняется.",
        ),
    )
    assert _speaker_name("Dursley", surname_concepts, (), "ru") is None
    assert _speaker_name("Дёрсли", surname_concepts, (), "ru") is None
    assert _speaker_name("Uncle Vernon", surname_concepts, (), "ru") == "дядя Вернон"
    assert _speaker_name("Aunt Petunia", surname_concepts, (), "ru") == "тётя Петуния"

    # 4. Precision boundaries for `shared_surnames` vs `household_surname_keys`:
    # (a) Full name + titled single person (`Albus Dumbledore` + `Professor Dumbledore`,
    # `Severus Snape (Snape)` + `Professor Snape`) keep their standalone short surname.
    dumbledore_concepts = (
        TermConcept(
            id="c-albus",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Albus Dumbledore",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-albus", "ru", "Альбус Дамблдор", TermStatus.APPROVED),),
            note="Dumbledore (Дамблдор).",
        ),
        TermConcept(
            id="c-prof-d",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Professor Dumbledore",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-prof-d", "ru", "профессор Дамблдор", TermStatus.APPROVED),),
        ),
        TermConcept(
            id="c-severus",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Severus Snape (Snape)",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-severus", "ru", "Северус Снейп (Снейп)", TermStatus.APPROVED),),
        ),
        TermConcept(
            id="c-prof-s",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Professor Snape",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-prof-s", "ru", "профессор Снейп", TermStatus.APPROVED),),
        ),
    )
    assert _speaker_name("Dumbledore", dumbledore_concepts, (), "ru") == "Дамблдор"
    assert _speaker_name("Snape", dumbledore_concepts, (), "ru") == "Снейп"

    # (b) 3-word household title (`Mr Vernon Dursley`) blocks only trailing surname `Dursley`, not given name `Vernon`.
    three_word_mr = (
        TermConcept(
            id="c-mr-vd",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Mr Vernon Dursley",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-mr-vd", "ru", "мистер Вернон Дёрсли", TermStatus.APPROVED),),
            note="Vernon → «Вернон»; Dursley (Дёрсли).",
        ),
    )
    assert _speaker_name("Uncle Vernon", three_word_mr, (), "ru") == "дядя Вернон"
    assert _speaker_name("Dursley", three_word_mr, (), "ru") is None

    # (c) Single `Mr Dursley` (household title) blocks `Dursley`; single `Professor Dumbledore` allows `Dumbledore`.
    single_mr = (
        TermConcept(
            id="c-mr-only",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Mr Dursley",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-mr-only", "ru", "мистер Дёрсли", TermStatus.APPROVED),),
            note="Dursley (Дёрсли); фамилия Dursley (Дёрсли) не склоняется.",
        ),
    )
    assert _speaker_name("Dursley", single_mr, (), "ru") is None
    single_prof = (
        TermConcept(
            id="c-prof-only",
            book_id=_BOOK_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Professor Dumbledore",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-prof-only", "ru", "профессор Дамблдор", TermStatus.APPROVED),),
            note="Dumbledore → «Дамблдор».",
        ),
    )
    assert _speaker_name("Dumbledore", single_prof, (), "ru") == "Дамблдор"

    # (d) Single `Draco Malfoy` resolves `Malfoy`, while `Draco Malfoy` + `Lucius Malfoy` blocks shared `Malfoy`.
    c_draco = TermConcept(
        id="c-draco",
        book_id=_BOOK_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Draco Malfoy",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-draco", "ru", "Драко Малфой", TermStatus.APPROVED),),
        note="Malfoy (Малфой).",
    )
    c_lucius = TermConcept(
        id="c-lucius",
        book_id=_BOOK_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Lucius Malfoy",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-lucius", "ru", "Люциус Малфой", TermStatus.APPROVED),),
    )
    assert _speaker_name("Malfoy", (c_draco,), (), "ru") == "Малфой"
    assert _speaker_name("Malfoy", (c_draco, c_lucius), (), "ru") is None



@pytest.mark.parametrize(("evidence_section", "evidence_order", "cue", "subject", "support", "person", "expected"), [
    ("ch1", 1, "‘Ready,’ said May at last.", "‘Ready,’", "said May", "May Finch", "Мэй"),
    ("ch1", 1, '"Ready", said May.', '"Ready"', "said May", "May Finch", "Мэй"),
    ("ch1", 1, "May said softly, ‘Ready.’", "‘Ready.’", "May said softly", "May Finch", "Мэй"),
    ("ch1", 1, "May quietly said, ‘Ready.’", "‘Ready.’", "May quietly said", "May Finch", "Мэй"),
    ("ch1", 1, "May whispered to herself, ‘Ready.’", "‘Ready.’", "May whispered", "May Finch", "Мэй"),
    (
        "ch1", 1, "Asked May 1 if she had seen the letter, she answered, ‘No one told me.’",
        "‘No one told me.’", "Asked May 1", "May Finch", "Мэй Финч",
    ),
    (
        "ch1", 1, "“Spring Notes” said May was often rainy. ‘Well, exactly,’ she answered.",
        "‘Well, exactly,’", "said May", "May Finch", "Мэй Финч",
    ),
    (
        "ch1", 1, "The witness said May, then corrected herself: ‘June.’",
        "‘June.’", "said May", "May Finch", "Мэй Финч",
    ),
    ("ch1", 1, "May confess under pressure. ‘Ready.’", "‘Ready.’", "May confess", "May Finch", "Мэй Финч"),
    ("ch1", 3, "‘Ready,’ said May.", "‘Ready,’", "said May", "May Finch", "Мэй Финч"),
    ("ch2", 0, "‘Ready,’ said May.", "‘Ready,’", "said May", "May Finch", "Мэй Финч"),
    ("ch1", 1, "‘Ready,’ said May.", "‘Ready,’", "said May", "May Lane", "Мэй Финч"),
    ("ch1", 1, "‘Ready,’ said May Lane.", "‘Ready,’", "said May Lane", "May Finch", "Мэй Финч"),
    ("ch1", 1, "We waited until May. ‘Ready.’", "‘Ready.’", "until May", "May Finch", "Мэй Финч"),
    ("ch1", 1, '"May said she was ready," he replied.', '"May said she was ready,"', "May said", "May Finch", "Мэй Финч"),
    ("ch1", 1, "‘Ready,’ said Maya.", "‘Ready,’", "said Maya", "May Finch", "Мэй Финч"),
])
def test_ambiguous_first_name_needs_independent_speaker_evidence(
    evidence_section, evidence_order, cue, subject, support, person, expected,
):
    narrative = _block(
        "ch1", 0, "May Finch opened the door. May I stay? May I listen? May I speak? He may return.",
    )
    dialogue = _block("ch1", 2, "‘The road is closed,’ came a voice from the kitchen.")
    evidence = _block(evidence_section, evidence_order, cue)
    sections = [
        _section("ch1", 0, "Chapter 1", (narrative, dialogue, evidence) if evidence_section == "ch1" else (narrative, dialogue)),
    ]
    first = _fact("display", dialogue, "‘The road is closed,’", "May Finch")
    proof = ContextFact(
        "proof", "speaker", (_anchor(evidence, support),), _anchor(evidence, subject),
        value=person, certainty="inferred",
    )
    candidate = _candidate("a1", "may-finch", "May Finch", "Мэй Финч")
    facts = (first, proof) if evidence_section == "ch1" else (first,)
    analyses = [_analysis("a1", "ch1", candidates=(candidate,), facts=facts)]
    if evidence_section == "ch2":
        sections.append(_section("ch2", 1, "Chapter 2", (evidence,)))
        analyses.append(_analysis("a2", "ch2", facts=(proof,)))
    doc = _document(sections)

    layout = build_book_layout(LayoutInputs(doc, {}, analyses, (), reader_level="a2"))

    unit = layout.chapters["ch1"].units[dialogue.id][0]
    assert unit.speaker == expected
    assert unit.notes[0].note.body == (f"Говорит {expected}",)


def test_synthesized_short_name_does_not_repeat_the_same_speaker():
    narrative = _block("ch1", 0, "May Finch opened the door. May I stay? May I listen? May I speak? He may return.")
    explicit = _block("ch1", 1, "‘I was going to tell you,’ said May.")
    dialogue = _block("ch1", 2, "‘The road is closed.’")
    doc = _document((_section("ch1", 0, "Chapter 1", (narrative, explicit, dialogue)),))
    fact = ContextFact(
        "display", "speaker", (_anchor(explicit, "said May"),), _anchor(dialogue, "‘The road is closed.’"),
        value="May Finch", certainty="inferred",
    )
    candidate = _candidate("a1", "may-finch", "May Finch", "Мэй Финч")
    analyses = (_analysis("a1", "ch1", candidates=(candidate,), facts=(fact,)),)

    layout = build_book_layout(LayoutInputs(doc, {}, analyses, (), reader_level="a2"))

    unit = layout.chapters["ch1"].units[dialogue.id][0]
    assert unit.speaker is None
    assert not unit.notes


@pytest.mark.parametrize(("name", "target", "note", "narration", "expected"), [
    (
        "Thomas Blackwood", "Томас Блэквуд", "",
        "Thomas Blackwood arrived. Thomas waited. Thomas walked slowly. Thomas knocked.",
        "Томас",
    ),
    (
        "May Finch", "Мэй Финч", "May (Мэй).",
        "May Finch arrived. May I? May I stay? May I listen? He may return.",
        "Мэй",
    ),
])
def test_unambiguous_or_approved_short_name_remains_available(name, target, note, narration, expected):
    narrative = _block("ch1", 0, narration)
    dialogue = _block("ch1", 1, "‘The road is closed,’ came a voice from the kitchen.")
    doc = _document((_section("ch1", 0, "Chapter 1", (narrative, dialogue)),))
    analyses = (_analysis("a1", "ch1", facts=(_fact("display", dialogue, "‘The road is closed,’", name),)),)
    concept = TermConcept(
        "person", _BOOK_ID, ConceptType.PERSON, name, TermStatus.APPROVED,
        variants=(TermVariant("person", "ru", target, TermStatus.APPROVED),), note=note,
    )

    layout = build_book_layout(LayoutInputs(doc, {}, analyses, (concept,), reader_level="a2"))

    unit = layout.chapters["ch1"].units[dialogue.id][0]
    assert unit.speaker == expected
    assert unit.notes[0].note.body == (f"Говорит {expected}",)
