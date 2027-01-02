"""Unit tests for WS-2: safe hint lemmatization, false-friend prefixes, IPA casing,
orphan anchoring, speech_style dedup, SpeakerTurnTracker roll-call suppression,
Russian note typography, and A2/A1 core vocab invariants.
"""

from __future__ import annotations

from linguary.application.a2_core_vocab import (
    _A1_IRREGULAR_TO_BASE,
    A1_TRIVIAL_HINT_WORDS,
    A2_CORE_VOCABULARY,
    is_core_a2_word,
    is_trivial_a1_hint,
)
from linguary.application.layout.book import LayoutInputs, build_book_layout
from linguary.application.layout.notes import (
    LayoutNote,
    _pronunciation_draft,
    _regular_ed_stem,
    _russian_past_to_infinitive,
    _strip_duplicate_kind_prefixes,
    block_notes,
    find_hint_marker_end,
)
from linguary.application.layout.units import block_units
from linguary.application.pronunciation_projection import PronunciationOccurrence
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
    Scene,
    SourceAnchor,
    artifact_key,
)

DOCUMENT_ID = "book-1"


def _block(text: str, *, section_id: str = "s1", order: int = 0) -> DocumentBlock:
    return DocumentBlock.create(
        document_id=DOCUMENT_ID,
        section_id=section_id,
        type=BlockType.PARAGRAPH,
        order=order,
        text=text,
        source_reference=SourceReference(f"{section_id}.xhtml", f"/body/p[{order + 1}]"),
    )


def _section(
    section_id: str,
    order: int,
    title: str,
    blocks: tuple[DocumentBlock, ...],
) -> DocumentSection:
    return DocumentSection(
        id=section_id,
        document_id=DOCUMENT_ID,
        title=title,
        order=order,
        source_resource_path=f"{section_id}.xhtml",
        blocks=blocks,
    )


def _document(sections: tuple[DocumentSection, ...]) -> CanonicalDocument:
    return CanonicalDocument(
        id=DOCUMENT_ID,
        metadata=BookMetadata(title="Test Book", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=sections,
    )


def _anchor(block: DocumentBlock, quote: str) -> SourceAnchor:
    start = block.text.index(quote)
    return SourceAnchor(block.id, start, start + len(quote), quote)


def _concept(
    concept_id: str,
    source_text: str,
    translation: str,
    *,
    concept_type: ConceptType = ConceptType.PERSON,
    note: str = "",
) -> TermConcept:
    return TermConcept(
        id=concept_id,
        book_id=DOCUMENT_ID,
        canonical_source_text=source_text,
        type=concept_type,
        status=TermStatus.APPROVED,
        note=note,
        variants=(TermVariant(concept_id, "ru", translation, TermStatus.APPROVED),),
    )


def _analysis(
    analysis_id: str,
    section_id: str,
    *,
    candidates: tuple[GlossaryCandidate, ...] = (),
    plan: ContentPlan | None = None,
) -> ChapterAnalysis:
    return ChapterAnalysis(
        id=analysis_id,
        section_id=section_id,
        coverage_status=CoverageStatus.INCOMPLETE,
        treatment_plan=TreatmentPlan(section_id),
        translation_instructions="Держи имена.",
        chapter_summary="Кратко.",
        glossary_candidates=candidates,
        content_plan=plan,
    )


def _candidate(
    analysis_id: str,
    candidate_id: str,
    source_text: str,
    translation: str,
) -> GlossaryCandidate:
    return GlossaryCandidate(
        id=candidate_id,
        analysis_id=analysis_id,
        source_text=source_text,
        type=ConceptType.PERSON,
        suggested_translation=translation,
        confidence=0.9,
        model_flagged_review=False,
        requires_review=True,
    )


def _pron(block: DocumentBlock, quote: str, ipa: str, variant: str = "uk") -> PronunciationOccurrence:
    start = block.text.index(quote)
    return PronunciationOccurrence(
        hint_id=f"h-{quote}-{start}",
        block_id=block.id,
        start=start,
        end=start + len(quote),
        quote=quote,
        ipa=ipa,
        variant=variant,
        source_label="lexicon",
        source_ref=None,
        is_primary=True,
    )


def _hint_key(kind: str, hint: GlossaryHint, block_id: str) -> str:
    content = {"original": hint.original, "translation": hint.translation, "note": hint.note}
    return artifact_key(kind, block_id, content)


def _note_key(note: LanguageNote) -> str:
    content = {
        "original_excerpt": note.original_excerpt,
        "note": note.note,
        "translated_excerpt": note.translated_excerpt,
    }
    return artifact_key("language_note.note", note.block_id, content)


def test_broomshed_not_corrupted_while_real_ed_verbs_still_lemmatize() -> None:
    """Non-verb `-ed` nouns/adjectives stay untouched while genuine `-ed` verbs still lemmatize."""
    broomshed_block = _block("He kept them in the broomshed.")
    broomshed_res = BlockProcessingResult(
        block_id=broomshed_block.id,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint("broomshed", "сарай для хранения мётел"),),
    )
    broomshed_notes = block_notes(broomshed_block, broomshed_res, None, ())
    assert broomshed_notes[0].term == "broomshed"
    assert broomshed_notes[0].body == ("сарай для хранения мётел",)

    for non_verb in (
        "broomshed",
        "woodshed",
        "flowerbed",
        "hatred",
        "wicked",
        "crooked",
        "ragged",
        "naked",
        "moustached",
        "spectacled",
        "hundred",
    ):
        assert _regular_ed_stem(non_verb) is None, f"unexpected stem for {non_verb}"

    verb_cases = (
        ("rushed", "бросился", "to rush", "броситься"),
        ("pushed", "толкнул", "to push", "толкнуть"),
        ("finished", "закончил", "to finish", "закончить"),
        ("vanished", "испарился", "to vanish", "испариться"),
        ("grabbed", "схватил", "to grab", "схватить"),
        ("sobbed", "всхлипнул", "to sob", "всхлипнуть"),
        ("climbed", "взобрался", "to climb", "взобраться"),
        ("spotted", "заметил", "to spot", "заметить"),
        ("frightened", "испугал", "to frighten", "испугать"),
    )
    for original, ru_past, expected_term, expected_inf in verb_cases:
        blk = _block(f"Then he {original} quickly.")
        res = BlockProcessingResult(
            block_id=blk.id,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint(original, ru_past),),
        )
        notes = block_notes(blk, res, None, ())
        assert notes[0].term == expected_term, original
        assert notes[0].body == (expected_inf,), original

    # Ambivalent participle with adjectival Russian gloss stays an adjective.
    adj_blk = _block("A spotted owl sat nearby.")
    adj_res = BlockProcessingResult(
        block_id=adj_blk.id,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint("spotted", "пятнистый"),),
    )
    adj_notes = block_notes(adj_blk, adj_res, None, ())
    assert adj_notes[0].term == "spotted"
    assert adj_notes[0].body == ("пятнистый",)


def test_russian_past_to_infinitive_blocks_noun_phrases_prepositions_and_false_past_nouns() -> None:
    """Only clause-head Russian past verbs convert to infinitives; nouns and PP heads stay intact."""
    assert _russian_past_to_infinitive("сарай для хранения мётел") == "сарай для хранения мётел"
    assert _russian_past_to_infinitive("деревянный стул у канала") == "деревянный стул у канала"
    assert _russian_past_to_infinitive("бокал у причала") == "бокал у причала"
    assert _russian_past_to_infinitive("с трудом поднялся") == "с трудом поднялся"
    assert _russian_past_to_infinitive("сигнал, факел и портал") == "сигнал, факел и портал"
    assert _russian_past_to_infinitive("большое окно выходило в сад") == "большое окно выходило в сад"
    assert _russian_past_to_infinitive("неловко взобрался на стену") == "неловко взобраться на стену"
    assert _russian_past_to_infinitive("не сразу понял") == "не сразу понять"


def test_strip_duplicate_kind_prefixes_handles_body_index_1_and_false_friend_translator() -> None:
    """Duplicate kind prefixes are stripped in body[0] and body[1], including «Ложный друг переводчика» and dashes."""
    labels = ("Ложный друг.",)
    assert _strip_duplicate_kind_prefixes(
        ("на самом деле", "Ложный друг переводчика: означает «на деле», а не «актуально»."),
        labels,
    ) == (("на самом деле", "Означает «на деле», а не «актуально»."), labels)

    for sep in (" — ", " – ", " - ", ". ", ": "):
        cleaned = _strip_duplicate_kind_prefixes(
            ("на самом деле", f"Ложный друг переводчика{sep}означает «на деле»."),
            labels,
        )
        assert cleaned == (("на самом деле", "Означает «на деле»."), labels), sep

    blk = _block("He was actually quite calm.")
    hint = GlossaryHint(
        "actually",
        "на самом деле",
        "Ложный друг переводчика: означает «на деле», а не «актуально».",
    )
    diff = Difficulty(
        "d-ff",
        (_anchor(blk, "actually"),),
        blk.id,
        "false_friend",
        "useful",
        "lexical_hint",
        (RequiredPoint("p-ff", "Explain false friend"),),
    )
    plan = ContentPlan(version=3, profile="content-plan-v3", difficulties=(diff,))
    evidence = ContentEvidence(
        plan.sha256,
        (
            HelpEvidence(
                diff.id,
                "p-ff",
                "glossary_hint.translation",
                blk.id,
                _hint_key("glossary_hint.translation", hint, blk.id),
                hint.translation,
            ),
        ),
    )
    res = BlockProcessingResult(
        block_id=blk.id,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(hint,),
        content_evidence=evidence,
    )
    notes = block_notes(blk, res, plan, ())
    assert notes[0].labels == ("Ложный друг.",)
    assert notes[0].body == ("на самом деле", "Означает «на деле», а не «актуально».")


def test_standalone_ipa_lowercases_common_words_and_preserves_days_and_languages() -> None:
    """Standalone IPA lowercases sentence-initial common words while keeping proper calendar/language words and ALL CAPS."""
    blk = _block("Comb Caught Although Wednesday English French Christmas I BOOM.")
    for raw, expected in (
        ("Comb", "comb"),
        ("Caught", "caught"),
        ("Although", "although"),
        ("Wednesday", "Wednesday"),
        ("English", "English"),
        ("French", "French"),
        ("Christmas", "Christmas"),
        ("I", "I"),
        ("BOOM", "BOOM"),
    ):
        draft = _pronunciation_draft(_pron(blk, raw, "/test/"))
        assert draft.term == expected, raw

    names_blk = _block("Yvonne Hermione Seamus Potter.")
    for name in ("Yvonne", "Hermione", "Seamus", "Potter"):
        start = names_blk.text.index(name)
        occ = PronunciationOccurrence(
            f"ph-{name}", names_blk.id, start, start + len(name), name,
            "/test/", "uk", "Synthetic", None, True, preserve_case=True,
        )
        assert _pronunciation_draft(occ).term == name


def test_infinitive_anchor_matches_real_hp1_orphans_gave_me_a_lift_and_wasnt_having_much_more_luck() -> None:
    """Real HP1 orphan phrases anchor cleanly via indirect object pronoun and quantity fillers."""
    lift_text = "‘Would it be all right if you gave me a lift?’"
    lift_end = find_hint_marker_end(lift_text, "to give a lift")
    assert lift_end == lift_text.index("lift") + len("lift")
    lift_blk = _block(lift_text)
    lift_notes = block_notes(
        lift_blk,
        BlockProcessingResult(
            block_id=lift_blk.id,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to give a lift", "подвезти"),),
        ),
        None,
        (),
    )
    assert lift_notes[0].marker_end == lift_end

    luck_text = "Ron, at the next table, wasn’t having much more luck."
    luck_end = find_hint_marker_end(luck_text, "to have luck")
    assert luck_end == luck_text.index("luck") + len("luck")
    luck_blk = _block(luck_text)
    luck_notes = block_notes(
        luck_blk,
        BlockProcessingResult(
            block_id=luck_blk.id,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to have luck", "везти, иметь успех"),),
        ),
        None,
        (),
    )
    assert luck_notes[0].marker_end == luck_end


def test_repeated_speech_style_caps_hagrid_without_any_inferred_or_explicit_speaker_facts() -> None:
    """6 Hagrid speech_style difficulties across alias/no-fact blocks cap at <= 4 with empty inferred_by_block."""
    b0 = _block("‘Yeh’re a wizard,’ said Hagrid.", order=0)
    b1 = _block("‘Blimey, look at that,’ Rubeus Hagrid grunted.", order=1)
    b2 = _block("‘Codswallop!’ said Hagrid loudly.", order=2)
    b3 = _block("Hagrid shook his great shaggy head.", order=3)
    b4 = _block("‘Crikey, never seen the like!’", order=4)
    b5 = _block("‘Gallopin’ Gorgons!’ muttered Hagrid.", order=5)
    b6 = _block("‘Ruddy marvellous,’ said Rubeus Hagrid.", order=6)
    blocks = (b0, b1, b2, b3, b4, b5, b6)

    quotes = (
        (b0, "Yeh’re", "d-s0"),
        (b1, "Blimey", "d-s1"),
        (b2, "Codswallop", "d-s2"),
        (b4, "Crikey", "d-s3"),
        (b5, "Gallopin’ Gorgons", "d-s4"),
        (b6, "Ruddy", "d-s5"),
    )
    difficulties = tuple(
        Difficulty(
            diff_id,
            (_anchor(blk, quote),),
            blk.id,
            "speech_style",
            "useful",
            "explanation",
            (RequiredPoint(f"p-{diff_id}", "Explain dialect"),),
        )
        for blk, quote, diff_id in quotes
    )
    # Mix: explicit "Hagrid" on b0, explicit "Rubeus Hagrid" on b1, ZERO speaker facts on b2/b4/b5/b6,
    # and ZERO inferred facts anywhere in the book!
    explicit_only_facts = (
        ContextFact("f0", "speaker", (_anchor(b0, "Yeh’re"),), _anchor(b0, "Yeh’re"), "Hagrid", "explicit"),
        ContextFact("f1", "speaker", (_anchor(b1, "Blimey"),), _anchor(b1, "Blimey"), "Rubeus Hagrid", "explicit"),
    )
    scene = Scene("sc-1", 0, b0.id, b6.id, "Hut")
    concepts = (_concept("c-hagrid", "Rubeus Hagrid", "Рубеус Хагрид", note="Hagrid (Хагрид)"),)
    section = _section("s1", 0, "Chapter 4", blocks)
    doc = _document((section,))

    for facts in (explicit_only_facts, ()):
        plan = ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=difficulties,
            context_facts=facts,
            scenes=(scene,),
        )
        results: dict[str, BlockProcessingResult] = {}
        for blk, quote, diff_id in quotes:
            note = LanguageNote(f"n-{diff_id}", blk.id, quote, f"Разговорная форма {quote}.")
            results[blk.id] = BlockProcessingResult(
                block_id=blk.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text="Перевод реплики.",
                language_notes=(note,),
                content_evidence=ContentEvidence(
                    plan.sha256,
                    (
                        HelpEvidence(
                            diff_id,
                            f"p-{diff_id}",
                            "language_note.note",
                            blk.id,
                            _note_key(note),
                            note.note,
                        ),
                    ),
                ),
            )
        analysis = _analysis(
            "a1",
            section.id,
            candidates=(_candidate("a1", "c-h1", "Hagrid", "Хагрид"),),
            plan=plan,
        )
        layout = build_book_layout(
            LayoutInputs(doc, results, (analysis,), concepts, reader_level="a2")
        )
        speech_notes = [
            nn.note
            for unit_list in layout.chapters[section.id].units.values()
            for unit in unit_list
            for nn in unit.notes
            if "speech_style" in nn.note.difficulty_kinds
        ]
        assert len(speech_notes) <= 4, f"expected <= 4 speech_style notes, got {len(speech_notes)}"


def test_speaker_turn_tracker_suppresses_roll_call_and_survives_missing_explicit_facts() -> None:
    """Alternating A,B,A,B,A,B suppresses turns 4-6 until 3rd speaker C; explicit `said Nora` without facts preserves Nora."""
    a1 = _block("‘Wait!’", order=0)
    b1 = _block("‘No!’", order=1)
    short_nar = _block("He stepped forward.", order=2)
    a2 = _block("‘Why?’", order=3)
    b2 = _block("‘Because.’", order=4)
    a3 = _block("‘Stop!’", order=5)
    b3 = _block("‘Never!’", order=6)
    c1 = _block("‘Enough, both of you!’", order=7)
    nora_attr = _block("‘Come along,’ said Nora.", order=8)
    nora_follow = _block("‘Hurry up!’", order=9)

    section = _section(
        "s1",
        0,
        "Chapter 1",
        (a1, b1, short_nar, a2, b2, a3, b3, c1, nora_attr, nora_follow),
    )
    doc = _document((section,))
    concepts = (
        _concept("c-a", "Arthur", "Артур"),
        _concept("c-b", "Bram", "Брэм"),
        _concept("c-c", "Clara", "Клара"),
        _concept("c-n", "Nora", "Нора"),
    )
    # Note: nora_attr deliberately has NO speaker ContextFact at all (simulating WS-5.5)!
    facts = (
        ContextFact("f1", "speaker", (_anchor(a1, a1.text),), _anchor(a1, a1.text), "Arthur", "inferred"),
        ContextFact("f2", "speaker", (_anchor(b1, b1.text),), _anchor(b1, b1.text), "Bram", "inferred"),
        ContextFact("f3", "speaker", (_anchor(a2, a2.text),), _anchor(a2, a2.text), "Arthur", "inferred"),
        ContextFact("f4", "speaker", (_anchor(b2, b2.text),), _anchor(b2, b2.text), "Bram", "inferred"),
        ContextFact("f5", "speaker", (_anchor(a3, a3.text),), _anchor(a3, a3.text), "Arthur", "inferred"),
        ContextFact("f6", "speaker", (_anchor(b3, b3.text),), _anchor(b3, b3.text), "Bram", "inferred"),
        ContextFact("f7", "speaker", (_anchor(c1, c1.text),), _anchor(c1, c1.text), "Clara", "inferred"),
        ContextFact(
            "f8",
            "speaker",
            (_anchor(nora_follow, nora_follow.text),),
            _anchor(nora_follow, nora_follow.text),
            "Nora",
            "inferred",
        ),
    )
    plan = ContentPlan(version=3, profile="content-plan-v3", context_facts=facts)
    analysis = _analysis("a1", section.id, plan=plan)
    layout = build_book_layout(LayoutInputs(doc, {}, (analysis,), concepts, reader_level="a2"))
    units = layout.chapters[section.id].units

    # Turns 1-3 shown despite short 1-sentence narrative.
    assert units[a1.id][0].speaker == "Артур"
    assert units[b1.id][0].speaker == "Брэм"
    assert units[a2.id][0].speaker == "Артур"
    # Turns 4-6 suppressed in alternating roll-call.
    assert units[b2.id][0].speaker is None
    assert units[a3.id][0].speaker is None
    assert units[b3.id][0].speaker is None
    # 3rd speaker Clara breaks alternation and announces.
    assert units[c1.id][0].speaker == "Клара"
    # Attributed `said Nora` (with empty block_all_facts) records Nora, suppressing next short Nora line.
    assert units[nora_attr.id][0].speaker is None
    assert units[nora_follow.id][0].speaker is None


def test_russian_note_body_normalizes_ascii_ellipsis_to_typographic() -> None:
    """Russian notes normalize ASCII `...` to `…`, while English `body_language='en'` notes stay untouched."""
    blk = _block("Wait for the next part.")
    res = BlockProcessingResult(
        block_id=blk.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Жди следующей части.",
    )
    ru_default_note = LayoutNote(
        labels=(),
        term="wait",
        ipa=None,
        variant=None,
        body=("часть 1 ... часть 2",),
        marker_end=4,
        origin="glossary_hint",
        difficulty_kinds=(),
        body_language=None,
    )
    ru_explicit_note = LayoutNote(
        labels=(),
        term=None,
        ipa=None,
        variant=None,
        body=("Начало ... и конец.",),
        marker_end=8,
        origin="language_note",
        difficulty_kinds=(),
        body_language="ru",
    )
    en_note = LayoutNote(
        labels=(),
        term=None,
        ipa=None,
        variant=None,
        body=('Means "wait ... and see".',),
        marker_end=12,
        origin="assistance",
        difficulty_kinds=(),
        body_language="en",
    )

    units = block_units(
        blk,
        res,
        (BlockTreatment.TRANSLATE,),
        (ru_default_note, ru_explicit_note, en_note),
        {},
        source_language="en",
        target_language="ru",
    )
    projected = [nn.note for nn in units[0].notes]
    assert projected[0].body == ("часть 1… часть 2",)
    assert projected[1].body == ("Начало… и конец.",)
    assert projected[2].body == ('Means "wait ... and see".',)


def test_a2_core_vocab_subset_invariant_and_exclusions() -> None:
    """Expanded A1/A2 vocab preserves subset/size invariants and excludes `portrait`/`nervous`."""
    assert A1_TRIVIAL_HINT_WORDS <= A2_CORE_VOCABULARY
    assert 2_500 <= len(A2_CORE_VOCABULARY) <= 3_100
    assert set(_A1_IRREGULAR_TO_BASE.values()) <= A1_TRIVIAL_HINT_WORDS

    for word in (
        "nothing",
        "against",
        "ourselves",
        "among",
        "worry",
        "touch",
        "imagine",
        "sign",
        "cover",
        "promise",
        "agree",
        "hide",
        "seem",
        "piece",
        "course",
        "view",
        "silver",
        "excited",
        "ahead",
        "dangerous",
        "forward",
        "built",
        "higher",
        "troll",
        "corridor",
        "turban",
        "jupiter",
    ):
        assert is_trivial_a1_hint(word) is True, f"expected trivial A1 hint: {word}"

    # `mirror` remains A2-only (not A1) to preserve RX-5 first-appearance GLOSSARY_ONLY contract.
    assert is_core_a2_word("mirror") is True
    assert is_trivial_a1_hint("mirror") is False

    # Multi-sense nouns matching new A1 verbs remain protected with leading articles.
    assert is_trivial_a1_hint("a sign") is False
    assert is_trivial_a1_hint("the cover") is False

    # Explicitly excluded words stay non-core and non-trivial.
    for excluded in ("portrait", "portraits", "nervous"):
        assert is_trivial_a1_hint(excluded) is False, excluded
        assert is_core_a2_word(excluded) is False, excluded
