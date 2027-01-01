"""Unit tests for MR P3: book-neutral chapter speech guide, anti-spoiler titles, and footnote sync."""

from __future__ import annotations

from collections.abc import Sequence

from linguary.application.analysis_merge import (
    COLLOQUIAL_SPEECH_CONTRACTIONS,
    LEXICAL_DIALECT_SLANG_WORDS,
    PHONETIC_DIALECT_WORDS,
    _DIALECT_WORDS,
)
from linguary.application.layout.book import (
    ChapterLayout,
    LayoutInputs,
    _repeated_speech_style_ids,
    build_book_layout,
)
from linguary.application.layout.legend import LayoutFeatures, legend_lines
from linguary.application.layout.speech_guide import (
    DEFAULT_SPEECH_GUIDE_TITLE,
    SPEECH_GUIDE_MAX_ENTRIES,
    build_chapter_speech_guide,
    difficulty_speech_markers,
    extract_speech_style_pairs,
    is_valid_in_reduction,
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
from linguary.domain.learning import FragmentAssistance

DOC_ID = "book-p3"


def _block(
    section_id: str,
    order: int,
    text: str,
    *,
    kind: BlockType = BlockType.PARAGRAPH,
) -> DocumentBlock:
    return DocumentBlock.create(
        document_id=DOC_ID,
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
        document_id=DOC_ID,
        title=title,
        order=order,
        source_resource_path=f"{section_id}.xhtml",
        blocks=tuple(blocks),
    )


def _document(
    sections: Sequence[DocumentSection],
    *,
    source_language: str = "en",
    target_language: str = "ru",
) -> CanonicalDocument:
    return CanonicalDocument(
        id=DOC_ID,
        metadata=BookMetadata(title="Harbor Tales", authors=("A. Writer",)),
        source_language=source_language,
        target_language=target_language,
        sections=tuple(sections),
    )


def _anchor(block: DocumentBlock, quote: str) -> SourceAnchor:
    start = block.text.index(quote)
    return SourceAnchor(block.id, start, start + len(quote), quote)


def _speech_diff(
    block: DocumentBlock,
    quote: str,
    difficulty_id: str,
    point_desc: str = "Пояснить просторечные формы.",
) -> Difficulty:
    return Difficulty(
        difficulty_id,
        (_anchor(block, quote),),
        block.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint(f"p-{difficulty_id}", point_desc),),
    )


def _speaker_fact(
    fact_id: str,
    block: DocumentBlock,
    quote: str,
    speaker: str,
    certainty: str = "explicit",
) -> ContextFact:
    anchor = _anchor(block, quote)
    return ContextFact(fact_id, "speaker", (anchor,), anchor, speaker, certainty)


def _plan(
    *difficulties: Difficulty,
    facts: Sequence[ContextFact] = (),
) -> ContentPlan:
    return ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=tuple(difficulties),
        context_facts=tuple(facts),
    )


def _analysis(
    analysis_id: str,
    section_id: str,
    *,
    plan: ContentPlan | None = None,
    candidates: Sequence[GlossaryCandidate] = (),
) -> ChapterAnalysis:
    return ChapterAnalysis(
        id=analysis_id,
        section_id=section_id,
        coverage_status=CoverageStatus.COMPLETE,
        treatment_plan=TreatmentPlan(section_id),
        translation_instructions="",
        chapter_summary="",
        glossary_candidates=tuple(candidates),
        content_plan=plan,
    )


def _concept(concept_id: str, source: str, translation: str) -> TermConcept:
    return TermConcept(
        id=concept_id,
        book_id=DOC_ID,
        type=ConceptType.PERSON,
        canonical_source_text=source,
        status=TermStatus.APPROVED,
        variants=(TermVariant(concept_id, "ru", translation, TermStatus.APPROVED),),
    )


def test_exported_dialect_constants_separate_phonetic_from_slang() -> None:
    """`analysis_merge` separates phonetic contractions from `shan't`/lexical slang while keeping `_DIALECT_WORDS` intact."""
    assert {"yeh", "yer", "ter", "fer", "summat", "meself", "mighta"} <= PHONETIC_DIALECT_WORDS
    assert {"shan't", "blimey", "codswallop"} <= LEXICAL_DIALECT_SLANG_WORDS
    assert not (PHONETIC_DIALECT_WORDS & LEXICAL_DIALECT_SLANG_WORDS)
    assert {"dunno", "gotta", "outta"} <= COLLOQUIAL_SPEECH_CONTRACTIONS
    assert (PHONETIC_DIALECT_WORDS | LEXICAL_DIALECT_SLANG_WORDS | {"dunno"}) <= _DIALECT_WORDS


def test_in_reduction_verb_stemming_and_anti_fp() -> None:
    """`-in'` validation stems verbs (`comin→come`, `gettin→get`, `askin→ask`) and rejects real `-in` nouns."""
    for valid in (
        "comin",
        "gettin",
        "askin",
        "goin",
        "doin",
        "bein",
        "havin",
        "lyin",
        "runnin",
        "deliverin",
        "mutterin",
        "knittin",
        "nothin",
        "somethin",
        "everythin",
        "anythin",
        "mornin",
    ):
        assert is_valid_in_reduction(valid) is True, valid

    for invalid in (
        "in",
        "again",
        "goblin",
        "malkin",
        "captain",
        "cousin",
        "cabin",
        "certain",
        "mountain",
        "within",
        "begin",
        "rain",
        "basin",
        "raisin",
        "latin",
        "robin",
        "curtain",
    ):
        assert is_valid_in_reduction(invalid) is False, invalid


def test_speech_guide_thresholds_and_core_detections() -> None:
    """Guide activates at `>= 4` dialect lines and `>= 3` new markers, finding `comin'`/`gettin'`/`askin'`/`fer`."""
    # Only 3 lines with 4 markers -> below line threshold.
    three_lines = _section(
        "ch-short",
        0,
        "Chapter 1",
        (
            _block("ch-short", 0, "‘I’m comin’ fer yeh, gettin’ ready,’ he said."),
            _block("ch-short", 1, "‘Not askin’ fer nothin’,’ he added."),
            _block("ch-short", 2, "‘O’ course, an’ tell ’em ter wait.’"),
        ),
    )
    assert build_chapter_speech_guide(three_lines) is None

    # 4 lines but only 2 unambiguous markers -> below marker threshold.
    two_markers = _section(
        "ch-two",
        0,
        "Chapter 1",
        (
            _block("ch-two", 0, "‘Comin’ fer supper,’ he said."),
            _block("ch-two", 1, "‘Gettin’ fer the boat,’ he said."),
            _block("ch-two", 2, "‘Askin’ fer news,’ he said."),
            _block("ch-two", 3, "‘Waitin’ fer morning,’ he said."),
        ),
    )
    assert build_chapter_speech_guide(two_markers) is None

    # 4 lines + 3 unambiguous markers (`-in'`, `fer`, `yeh`) + supplementary `dunno`.
    four_lines = _section(
        "ch-ok",
        0,
        "Chapter 1",
        (
            _block("ch-ok", 0, "‘I’m comin’ fer yeh,’ the boatman called."),
            _block("ch-ok", 1, "‘Gettin’ cold out here, comin’ fast, dunno why.’"),
            _block("ch-ok", 2, "‘Askin’ fer yeh at the dock.’"),
            _block("ch-ok", 3, "‘Yeh better hurry fer the tide.’"),
        ),
    )
    guide = build_chapter_speech_guide(four_lines)
    assert guide is not None
    assert guide.title == DEFAULT_SPEECH_GUIDE_TITLE
    by_key = {entry.marker_key: entry for entry in guide.entries}
    assert {"-in'", "fer", "yeh", "dunno"} <= set(by_key)
    assert by_key["-in'"].form == "-in’"
    assert by_key["-in'"].standard == "-ing"
    assert by_key["-in'"].example == "comin’ → coming"
    assert by_key["fer"].standard == "for"
    assert by_key["yeh"].standard == "you"
    assert by_key["dunno"].standard == "don’t know"

    # Non-English source never triggers English phonetic rules.
    assert build_chapter_speech_guide(four_lines, source_language="de") is None


def test_speech_guide_anti_fp_controls() -> None:
    """Rejects `shan't`, lexical slang, `give me tea`, `‘Come in’`, `‘again’`, `‘goblin’`, `o'clock`, `goblin’s`, `gotta`/`outta`/`dunno`, and relative-clause `you was`."""
    controls = _section(
        "ch-fp",
        0,
        "Chapter 1",
        (
            _block("ch-fp", 0, "‘Come in’ she said. ‘I shan’t wait at four o’clock!’"),
            _block("ch-fp", 1, "‘Give me tea, please. Blimey, what codswallop!’"),
            _block("ch-fp", 2, "‘Not again’ he sighed, holding the goblin’s key at Malkin’s shop."),
            _block("ch-fp", 3, "‘It was a goblin’ he whispered. ‘What I told you was true.’"),
            _block("ch-fp", 4, "‘I gotta go outta here, dunno what I don’t know.’"),
            # Narrative-only dialect (outside dialogue quotes) must not count.
            _block("ch-fp", 5, "He was comin’ fer yeh in the dark without speaking."),
        ),
    )
    assert build_chapter_speech_guide(controls) is None

    # Even when a chapter DOES trigger via genuine dialect, `shan't`/`blimey`/`codswallop`/`me` stay out.
    mixed = _section(
        "ch-mixed",
        0,
        "Chapter 1",
        (
            _block("ch-mixed", 0, "‘I shan’t go, blimey, codswallop! Give me tea, yeh hear?’"),
            _block("ch-mixed", 1, "‘Come in’ he said. ‘I’m comin’ fer yeh at four o’clock.’"),
            _block("ch-mixed", 2, "‘Tell ’em I’m gettin’ ready fer the boat.’"),
            _block("ch-mixed", 3, "‘Askin’ fer yeh, an’ I shouldn’ta waited.’"),
        ),
    )
    guide = build_chapter_speech_guide(mixed)
    assert guide is not None
    keys = {entry.marker_key for entry in guide.entries}
    assert {"yeh", "fer", "-in'", "'em", "an'", "shouldn'ta"} <= keys
    assert not (keys & {"shan't", "blimey", "codswallop", "me", "o'"})


def test_speech_reductions_and_nested_single_quotes() -> None:
    def markers(text: str) -> frozenset[str]:
        block = _block("ch", 0, text)
        return difficulty_speech_markers(_speech_diff(block, text, "d"))

    assert markers("D’yeh know ’cept this, more’n that, abou’ tea? Jus’ go teh bed, ’pposed to.") == {
        "d'yeh", "'cept", "more'n", "abou'", "jus'", "teh", "'pposed",
    }
    assert markers("D’you sorta have a lotta time? Kinda. ’Course. C’mon, firs’ we wait.") == {
        "d'you", "sorta", "lotta", "kinda", "'course", "c'mon", "firs'",
    }
    assert markers("\"'Cause he's runnin' away!\"") == {"'cause", "-in'"}
    assert markers("“’Cause he’s runnin’ away!”") == {"'cause", "-in'"}
    assert markers("“I heard ‘Wait!’ and firs’ we stopped.”") == {"firs'"}
    for quoted in (
        "\"'cause and effect'\"",
        "\"'course of study'\"",
        "\"the 'cause' of it\"",
        "“‘cause and effect’”",
        "“’cause and effect!’”",
        "\"'Wait for the firs' and left.\"",
        "“‘Wait for the firs’ and left.”",
    ):
        assert markers(quoted) == frozenset(), quoted


def test_speech_quote_guards_in_difficulty_and_chapter_scans() -> None:
    cases = (
        ("“He said 'cause and effect (really)' and left.”", "'cause", False),
        ("“He said 'course of study (advanced)' and left.”", "'course", False),
        ("“He said ‘Wait (please)’ and firs’ we listened.”", "firs'", True),
        ("“’Cause the dogs’ bowls were empty.”", "'cause", True),
        ("“They called it 'course for dogs' and left.”", "'course", False),
        ("“The phrase 'cause for dogs’ owners', which I had misheard, was odd.”", "'cause", False),
        ("“’Cause he left. They read 'cause and effect'.”", "'cause", True),
        ("“’Course she left. They read 'course of study'.”", "'course", True),
        ("“’Cause they wrote 'cause and effect', I stayed.”", "'cause", True),
        ("“They called it 'cause and effect. A primer' and left.”", "'cause", False),
        ("“’Course they wrote 'course of study', I waited.”", "'course", True),
        ("“They called it 'course of study. A primer' and left.”", "'course", False),
    )
    background = tuple(_block("ch", index, "“Yeh waitin’ fer me?”") for index in range(4))
    for text, key, expected in cases:
        block = _block("ch", 4, text)
        difficulty = _speech_diff(block, text, "d-quotes")
        assert (key in difficulty_speech_markers(difficulty)) is expected, text
        guide = build_chapter_speech_guide(_section("ch", 0, "Chapter 1", (*background, block)))
        assert guide is not None
        assert sum(entry.count for entry in guide.entries if entry.marker_key == key) == int(expected), text


def test_supplementary_reductions_cannot_trigger_a_guide() -> None:
    section = _section(
        "ch", 1, "Chapter 2",
        tuple(
            _block("ch", index, line)
            for index, line in enumerate(
                ("“I sorta see.”", "“It’s kinda late.”", "“’Cause I said so.”", "“Firs’ we wait.”")
            )
        ),
    )
    assert build_chapter_speech_guide(section, previously_shown_markers=frozenset({"yeh"})) is None


def test_speech_guide_merges_llm_pairs_sorts_caps_and_tracks_novelty() -> None:
    """LLM `me = my` merges cleanly, entries sort by frequency, and later chapters choose a full guide or a continuation."""
    assert extract_speech_style_pairs(
        "Просторечные формы: «me» используется вместо «my», «shan't» = «shall not», «don't» = «do not»."
    ) == (("me", "me", "my", False),)
    assert extract_speech_style_pairs("Вместо «my» герой говорит «me».") == ()

    blocks = (
        _block("ch1", 0, "‘Yeh, fer sure, fer yeh, ter tell ’em an’ o’ course!’"),
        _block("ch1", 1, "‘I’m comin’ fer yeh, shouldn’ta lost me temper, wouldn’ta done it.’"),
        _block("ch1", 2, "‘Couldn’ta seen summat meself, mighta known, yer right!’"),
        _block("ch1", 3, "‘We was waitin’ fer yeh las’ night, don’ know, dunno why!’"),
    )
    d_me = _speech_diff(
        blocks[1],
        "shouldn’ta lost me temper",
        "d-me",
        "Пояснить сокращения: shouldn'ta = shouldn't have и «me» вместо «my».",
    )
    note_me = LanguageNote("n-me", blocks[1].id, "me temper", "Просторечное «me» → «my».")
    plan = _plan(d_me)
    results = {
        blocks[1].id: BlockProcessingResult(
            blocks[1].id,
            BlockTreatment.TRANSLATE,
            translated_text="Не стоило мне выходить из себя.",
            language_notes=(note_me,),
            content_evidence=ContentEvidence(
                plan.sha256,
                (
                    HelpEvidence(
                        d_me.id,
                        d_me.required_points[0].id,
                        "language_note.note",
                        blocks[1].id,
                        artifact_key(
                            "language_note.note",
                            blocks[1].id,
                            {
                                "original_excerpt": note_me.original_excerpt,
                                "note": note_me.note,
                                "translated_excerpt": note_me.translated_excerpt,
                            },
                        ),
                        note_me.note,
                    ),
                ),
            ),
        ),
    }
    ch1 = _section("ch1", 0, "Chapter 1", blocks)
    guide1 = build_chapter_speech_guide(ch1, plan=plan, results=results)
    assert guide1 is not None
    assert len(guide1.entries) == SPEECH_GUIDE_MAX_ENTRIES
    # Most frequent markers (`fer`, `yeh`) rank at the top.
    assert guide1.entries[0].marker_key in {"fer", "yeh"}
    # Frequency ordering is non-increasing among unambiguous entries.
    counts = [entry.count for entry in guide1.entries]
    assert counts == sorted(counts, reverse=True)
    # Cut-off markers are NOT included in `explained_markers`.
    emitted_keys = {entry.marker_key for entry in guide1.entries}
    assert "dunno" not in emitted_keys
    assert "dunno" not in guide1.explained_markers

    # In a simpler chapter (<= 10 markers), LLM `me = my` appears directly in the guide.
    simple_blocks = (
        _block("ch-llm", 0, "‘Yeh’re comin’ fer tea.’"),
        _block("ch-llm", 1, "‘Shouldn’ta lost me temper.’"),
        _block("ch-llm", 2, "‘Comin’ fer yeh now.’"),
        _block("ch-llm", 3, "‘Yeh wait fer me.’"),
    )
    d_simple = _speech_diff(
        simple_blocks[1],
        "Shouldn’ta lost me temper",
        "d-s-me",
        "Пояснить «me» = «my» и «shouldn'ta» = «shouldn't have».",
    )
    guide_llm = build_chapter_speech_guide(
        _section("ch-llm", 0, "Chapter 1", simple_blocks),
        plan=_plan(d_simple),
    )
    assert guide_llm is not None
    llm_by_key = {e.marker_key: e for e in guide_llm.entries}
    assert "me" in llm_by_key
    assert (llm_by_key["me"].form, llm_by_key["me"].standard) == ("me", "my")

    # One new marker plus reminders from this chapter makes a continuation.
    ch2_repeat = _section(
        "ch2",
        1,
        "Chapter 2",
        (
            _block("ch2", 0, "‘Yeh’re comin’ fer summat.’"),
            _block("ch2", 1, "‘Fer yeh again.’"),
            _block("ch2", 2, "‘Comin’ right now.’"),
            _block("ch2", 3, "‘Yeh know fer sure.’"),
        ),
    )
    continuation = build_chapter_speech_guide(
        ch2_repeat, previously_shown_markers=guide_llm.explained_markers
    )
    assert continuation is not None
    assert continuation.is_continuation
    assert [entry.marker_key for entry in continuation.entries] == ["summat", "fer", "yeh", "-in'"]
    assert continuation.explained_markers == {
        "summat", "-in'", "fer", "yeh", "yeh're", "yeh've", "yeh'll", "yeh'd", "yeh'd've",
    }
    assert "справа" in continuation.intro
    assert build_chapter_speech_guide(
        _section("ch2", 1, "Chapter 2", ch2_repeat.blocks[:3]),
        previously_shown_markers=guide_llm.explained_markers,
    ) is None

    # Introducing >= 3 genuinely new markers in Chapter 2 emits ONLY the new markers.
    ch2_new = _section(
        "ch2-new",
        1,
        "Chapter 2",
        (
            _block("ch2-new", 0, "‘Summat happened ter meself.’"),
            _block("ch2-new", 1, "‘O’ course, tell ’em ter wait.’"),
            _block("ch2-new", 2, "‘Summat strange, o’ course.’"),
            _block("ch2-new", 3, "‘Tell ’em meself, ter be sure.’"),
        ),
    )
    guide2 = build_chapter_speech_guide(
        ch2_new, previously_shown_markers=guide_llm.explained_markers
    )
    assert guide2 is not None
    assert not guide2.is_continuation
    ch2_keys = {e.marker_key for e in guide2.entries}
    assert {"summat", "ter", "meself", "o'", "'em"} <= ch2_keys
    assert not (ch2_keys & {"yeh", "fer", "-in'", "me", "shouldn'ta"})


def test_speech_guide_continuation_caps_reminders_and_prioritizes_new_entries() -> None:
    dialogue = "“Yeh waitin’ fer yer tea? Tell ’em ter bring summat meself.”"
    seen = frozenset({"yeh", "-in'", "fer", "yer", "'em", "ter", "summat", "meself", "musta"})

    def continuation(last_line: str) -> list[str]:
        blocks = tuple(_block("ch", index, line) for index, line in enumerate((dialogue,) * 4 + (last_line,)))
        guide = build_chapter_speech_guide(
            _section("ch", 1, "Chapter 2", blocks),
            previously_shown_markers=seen,
        )
        assert guide is not None
        assert guide.is_continuation
        return [entry.marker_key for entry in guide.entries]

    reminders = continuation("“I’m waitin’ fer yeh.”")
    assert len(reminders) == 6
    assert reminders[:3] == ["-in'", "fer", "yeh"]
    assert set(reminders) <= seen - {"musta"}
    with_new = continuation("“I’m waitin’ fer yeh. I kinda dunno. Sorta gotta go, ’cause I wanna.”")
    assert len(with_new) == 8
    assert set(with_new[:6]) == {"kinda", "dunno", "sorta", "gotta", "'cause", "wanna"}
    assert with_new[6:] == reminders[:2]


def test_anti_spoiler_title_requires_prior_chapter_and_pre_dialect_naming() -> None:
    """Title stays neutral by default; names one speaker only if named in prior chapters AND before first dialect line."""
    ch1 = _section(
        "ch1",
        0,
        "Chapter 1",
        (_block("ch1", 0, "Barnaby Pike stood by the lantern at the harbor gate."),),
    )
    # Chapter 2: Barnaby IS known from Ch1, but in Ch2 he speaks dialect BEFORE being named -> NEUTRAL!
    ch2_blocks = (
        _block("ch2", 0, "A huge shadow knocked on the wooden door."),
        _block("ch2", 1, "‘I’m comin’ fer yeh,’ boomed the stranger."),
        _block("ch2", 2, "‘An’ gettin’ a cup o’ tea ter warm up.’"),
        _block("ch2", 3, "‘Don’t tell ’em fer sure.’"),
        _block("ch2", 4, "‘Yeh’re safe,’ said Barnaby at last."),
    )
    d2 = _speech_diff(ch2_blocks[4], "Yeh’re", "d2", "Речь Барнаби: yeh're = you're.")
    f2 = _speaker_fact("f2", ch2_blocks[4], "‘Yeh’re safe,’", "Barnaby Pike")
    ch2 = _section("ch2", 1, "Chapter 2", ch2_blocks)

    # Chapter 3: Barnaby IS named in Ch1 AND in Ch3 block 0 BEFORE the first dialect line -> NAMED!
    ch3_blocks = (
        _block("ch3", 0, "Next morning, Barnaby sat by the fire polishing his boots."),
        _block("ch3", 1, "‘Summat odd happened meself,’ said Barnaby."),
        _block("ch3", 2, "‘Mighta been a storm, shouldn’ta stayed.’"),
        _block("ch3", 3, "‘We was lucky, summat saved us.’"),
        _block("ch3", 4, "‘Couldn’ta done it meself.’"),
    )
    d3 = _speech_diff(ch3_blocks[1], "Summat", "d3", "Речь Барнаби: summat = something.")
    f3 = _speaker_fact("f3", ch3_blocks[1], "‘Summat odd happened meself,’", "Barnaby Pike")
    ch3 = _section("ch3", 2, "Chapter 3", ch3_blocks)

    # Chapter 4: Two speakers in the same chapter -> falls back to NEUTRAL!
    ch4_blocks = (
        _block("ch4", 0, "Barnaby and Clara met on the pier."),
        _block("ch4", 1, "‘Wouldn’ta guessed, yerself!’ said Barnaby."),
        _block("ch4", 2, "‘Shoulda left las’ night,’ said Clara."),
        _block("ch4", 3, "‘Coulda waited, don’ know,’ said Barnaby."),
        _block("ch4", 4, "‘Musta seen it, yerself!’ said Clara."),
    )
    d4a = _speech_diff(ch4_blocks[1], "Wouldn’ta", "d4a", "Речь Барнаби.")
    d4b = _speech_diff(ch4_blocks[2], "Shoulda", "d4b", "Речь Клары.")
    f4a = _speaker_fact("f4a", ch4_blocks[1], "‘Wouldn’ta guessed, yerself!’", "Barnaby Pike")
    f4b = _speaker_fact("f4b", ch4_blocks[2], "‘Shoulda left las’ night,’", "Clara")
    ch4 = _section("ch4", 3, "Chapter 4", ch4_blocks)

    doc = _document((ch1, ch2, ch3, ch4))
    analyses = (
        _analysis(
            "a1",
            ch1.id,
            candidates=(
                GlossaryCandidate("gc-b", "a1", "Barnaby Pike", ConceptType.PERSON, "Барнаби Пайк", 0.9, False, True),
            ),
        ),
        _analysis("a2", ch2.id, plan=_plan(d2, facts=(f2,))),
        _analysis("a3", ch3.id, plan=_plan(d3, facts=(f3,))),
        _analysis("a4", ch4.id, plan=_plan(d4a, d4b, facts=(f4a, f4b))),
    )
    concepts = (
        _concept("c-barnaby", "Barnaby Pike", "Барнаби Пайк"),
        _concept("c-clara", "Clara", "Клара"),
    )
    layout = build_book_layout(
        LayoutInputs(doc, {}, analyses, concepts, reader_level="a2")
    )

    assert layout.chapters[ch1.id].speech_guides == ()
    assert len(layout.chapters[ch2.id].speech_guides) == 1
    assert layout.chapters[ch2.id].speech_guides[0].title == DEFAULT_SPEECH_GUIDE_TITLE

    assert len(layout.chapters[ch3.id].speech_guides) == 1
    assert layout.chapters[ch3.id].speech_guides[0].title.startswith("Особенности разговорной речи: ")
    assert "Барнаби" in layout.chapters[ch3.id].speech_guides[0].title

    assert len(layout.chapters[ch4.id].speech_guides) == 1
    assert layout.chapters[ch4.id].speech_guides[0].title == DEFAULT_SPEECH_GUIDE_TITLE

    assert "speech_guide" in layout.features.sections
    assert any("Особенности разговорной речи" in line for line in layout.legend)


def test_speech_guide_syncs_with_repeated_speech_style_and_merges_nameless_first_note() -> None:
    """Guides drop covered `speech_style` notes while keeping uncovered slang; nameless first note links to later named note."""
    # Part 1: Guide covers `yeh`, `fer`, `-in'`, `o'`, so covered `d_covered` drops while uncovered slang `d_slang` stays!
    b0 = _block("ch1", 0, "‘Couldn’t make us a cup o’ tea, could yeh?’")
    b1 = _block("ch1", 1, "‘I’m comin’ fer yeh right now.’")
    b2 = _block("ch1", 2, "‘Gettin’ cold out fer sure.’")
    b3 = _block("ch1", 3, "‘Blimey, yeh’re askin’ fer trouble!’ said Barnaby.")
    d_covered = _speech_diff(b0, "cup o’ tea, could yeh", "d-cov", "o' = of, yeh = you.")
    d_slang = _speech_diff(b3, "Blimey, yeh’re", "d-slang", "Пояснить восклицание blimey и yeh're = you're.")
    assert difficulty_speech_markers(d_covered) == frozenset({"o'", "yeh"})
    assert difficulty_speech_markers(d_slang) == frozenset({"blimey", "yeh"})

    plan1 = _plan(d_covered, d_slang, facts=(_speaker_fact("f-b3", b3, "‘Blimey, yeh’re askin’ fer trouble!’", "Barnaby"),))
    sec1 = _section("ch1", 0, "Chapter 1", (b0, b1, b2, b3))
    results1 = {
        b0.id: BlockProcessingResult(
            b0.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(
                FragmentAssistance(
                    d_covered.id,
                    (d_covered.required_points[0].id,),
                    "russian_explanation",
                    "Сокращения o' и yeh.",
                    (d_covered.anchors[0],),
                ),
            ),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(
                FragmentAssistance(
                    d_slang.id,
                    (d_slang.required_points[0].id,),
                    "russian_explanation",
                    "Восклицание blimey.",
                    (d_slang.anchors[0],),
                ),
            ),
        ),
    }
    layout1 = build_book_layout(
        LayoutInputs(
            _document((sec1,)),
            results1,
            (_analysis("a1", sec1.id, plan=plan1),),
            (_concept("c-b", "Barnaby", "Барнаби"),),
            reader_level="a2",
        )
    )
    assert len(layout1.chapters[sec1.id].speech_guides) == 1
    # Covered note on b0 was dropped because the chapter-front speech guide already explains o' and yeh.
    b0_notes = [item.note for unit in layout1.chapters[sec1.id].units[b0.id] for item in unit.notes if item.note.origin != "speaker"]
    assert b0_notes == []
    # Uncovered slang note on b3 (`blimey`) survived!
    b3_notes = [item.note for unit in layout1.chapters[sec1.id].units[b3.id] for item in unit.notes if item.note.origin != "speaker"]
    assert [note.body for note in b3_notes] == [("Восклицание blimey.",)]

    # Part 2: Without a speech guide (< 4 lines), nameless first `speech_style` note merges with later named note by marker overlap.
    n0 = _block("ch-nom", 0, "‘Could yeh fetch a cup o’ tea?’")
    n1 = _block("ch-nom", 1, "‘Yeh’re right, o’ course,’ said Barnaby.")
    d_early_nameless = _speech_diff(n0, "yeh fetch a cup o’ tea", "d-early", "o' = of, yeh = you.")
    d_later_named = _speech_diff(n1, "Yeh’re right, o’ course", "d-later", "Повтор o' и yeh.")
    f_named = _speaker_fact("f-named", n1, "‘Yeh’re right, o’ course,’", "Barnaby")
    sec_nom = _section("ch-nom", 0, "Chapter 1", (n0, n1))
    plan_nom = _plan(d_early_nameless, d_later_named, facts=(f_named,))
    dropped = _repeated_speech_style_ids(
        _document((sec_nom,)),
        (_analysis("a-nom", sec_nom.id, plan=plan_nom),),
        (f_named,),
        concepts=(_concept("c-b", "Barnaby", "Барнаби"),),
    )
    assert "d-early" not in dropped.get(sec_nom.id, frozenset())
    assert "d-later" in dropped.get(sec_nom.id, frozenset())


def test_only_current_chapter_guide_can_replace_inline_speech_style() -> None:
    first = _section(
        "ch-first", 0, "Chapter 1",
        tuple(_block("ch-first", index, "“Yeh was waitin’ fer me, ter be sure.”") for index in range(4)),
    )
    sparse_block = _block("ch-sparse", 0, "“Yeh should wait.”")
    sparse = _section("ch-sparse", 1, "Chapter 2", (sparse_block,))
    difficulty = _speech_diff(sparse_block, "Yeh", "d-yeh", "yeh = you.")
    result = BlockProcessingResult(
        sparse_block.id,
        BlockTreatment.READ_AS_IS,
        fragment_assistances=(
            FragmentAssistance(
                difficulty.id,
                (difficulty.required_points[0].id,),
                "russian_explanation",
                "Разговорное yeh соответствует you.",
                difficulty.anchors,
            ),
        ),
    )
    layout = build_book_layout(
        LayoutInputs(
            _document((first, sparse)),
            {sparse_block.id: result},
            (_analysis("a-sparse", sparse.id, plan=_plan(difficulty)),),
            (),
            reader_level="a2",
        )
    )
    assert "yeh" in layout.chapters[first.id].speech_guides[0].explained_markers
    assert layout.chapters[sparse.id].speech_guides == ()
    notes = [
        item.note.body
        for unit in layout.chapters[sparse.id].units[sparse_block.id]
        for item in unit.notes
    ]
    assert ("Разговорное yeh соответствует you.",) in notes


def test_legend_speech_guide_section_order_and_chapter_layout_default() -> None:
    """`speech_guide` appears in legend only when present; `ChapterLayout` keeps trailing default."""
    positional = ChapterLayout("sec-1", 1, {}, (), ())
    assert positional.speech_guides == ()

    without = legend_lines(
        LayoutFeatures(
            has_translation=True,
            has_notes=False,
            labels=frozenset(),
            has_ipa=False,
            has_poems=False,
            has_speakers=False,
            sections=frozenset({"previously"}),
        )
    )
    assert "Особенности разговорной речи" not in "\n".join(without)

    with_guide = legend_lines(
        LayoutFeatures(
            has_translation=True,
            has_notes=False,
            labels=frozenset(),
            has_ipa=False,
            has_poems=False,
            has_speakers=False,
            sections=frozenset({"previously", "speech_guide", "before_you_read"}),
        )
    )
    sections_line = with_guide[-1]
    assert "«Особенности разговорной речи» — памятка по нестандартным сокращениям в диалогах" in sections_line
    assert sections_line.index("Previously in…") < sections_line.index("Особенности разговорной речи")
    assert sections_line.index("Особенности разговорной речи") < sections_line.index("Before You Read")


def test_llm_pair_parsing_russian_phrasings_in_folding_and_slang_rejection() -> None:
    """Supports Russian LLM phrasings & 2-word `you was`, folds `snivellin'` into `-in'`, and rejects lexical slang."""
    for phrasing in (
        "Просторечное «me» — «my».",
        "Просторечное «me» – «my».",
        "«me» в значении «my».",
        "«me» (вместо «my»).",
        "«me» (вместо my).",
        "«me» вместо притяжательного «my».",
        "«me» вместо притяжательного местоимения «my».",
    ):
        assert extract_speech_style_pairs(phrasing) == (("me", "me", "my", False),), phrasing

    assert extract_speech_style_pairs("Разговорное «us» вместо личного «me».") == (
        ("us", "us", "me", False),
    )
    assert extract_speech_style_pairs("«you was» = «you were»") == (
        ("you/we was", "you was", "you were", False),
    )
    assert extract_speech_style_pairs("you was = you were") == (
        ("you/we was", "you was", "you were", False),
    )
    assert extract_speech_style_pairs("«snivellin’» = «snivelling»") == (
        ("-in'", "-in’", "-ing", False),
    )
    assert extract_speech_style_pairs("«cos» = «because», «bin» = «been», «’tis» = «it is»") == (
        ("cos", "cos", "because", False),
        ("bin", "bin", "been", False),
        ("'tis", "’tis", "it is", False),
    )

    # Lexical slang outside `LEXICAL_DIALECT_SLANG_WORDS` is rejected and never counts toward >= 3 threshold.
    for slang_text in (
        "«reckon» = «think»",
        "«proper» = «real»",
        "«bloke» = «man»",
        "«fella» = «man»",
        "«cuppa» = «tea»",
    ):
        assert extract_speech_style_pairs(slang_text) == (), slang_text

    # Only 2 unambiguous markers (`yeh`, `fer`) + 3 lexical slang LLM pairs -> must NOT trigger guide.
    slang_blocks = (
        _block("ch-slang", 0, "‘Yeh reckon that’s proper, fer sure?’"),
        _block("ch-slang", 1, "‘That bloke knows fer certain, yeh see.’"),
        _block("ch-slang", 2, "‘Yeh better ask fer help.’"),
        _block("ch-slang", 3, "‘Fer yeh I’ll wait.’"),
    )
    d_slang = _speech_diff(
        slang_blocks[0],
        "Yeh reckon that’s proper",
        "d-sl",
        "«yeh» = «you», «reckon» = «think», «proper» = «real», «bloke» = «man».",
    )
    assert (
        build_chapter_speech_guide(
            _section("ch-slang", 0, "Chapter 1", slang_blocks),
            plan=_plan(d_slang),
        )
        is None
    )

    # `«snivellin’» = «snivelling»` merges into existing `-in'` row without duplicating it.
    in_blocks = (
        _block("ch-in", 0, "‘Stop snivellin’, yeh’re havin’ a laugh fer sure.’"),
        _block("ch-in", 1, "‘I’m comin’ fer yeh right now.’"),
        _block("ch-in", 2, "‘Havin’ tea fer supper.’"),
        _block("ch-in", 3, "‘Yeh wait fer me.’"),
    )
    d_snivel = _speech_diff(
        in_blocks[0],
        "snivellin’",
        "d-sniv",
        "«snivellin’» = «snivelling».",
    )
    guide_in = build_chapter_speech_guide(
        _section("ch-in", 0, "Chapter 1", in_blocks),
        plan=_plan(d_snivel),
    )
    assert guide_in is not None
    in_entries = [e for e in guide_in.entries if e.marker_key == "-in'" or "snivellin" in e.form]
    assert len(in_entries) == 1
    assert in_entries[0].marker_key == "-in'"


def test_me_and_us_explanations_never_lost_from_both_guide_and_footnotes() -> None:
    """`me = my` and `us = me` either appear in the speech guide OR survive in chapter footnotes (never lost from both)."""
    # Scenario A: Russian-only gloss (`«me» означает «мой»`, `«us» в значении «мне»`) does not enter EN-EN guide,
    # so `difficulty_speech_markers` preserves `me`/`us` and BOTH footnotes survive `guide_dropped`!
    a0 = _block("ch-a", 0, "‘Couldn’t make us a cup o’ tea, could yeh?’")
    a1 = _block("ch-a", 1, "‘Shouldn’ta lost me temper, fer sure.’")
    a2 = _block("ch-a", 2, "‘I’m havin’ a look fer yeh, comin’ soon.’")
    a3 = _block("ch-a", 3, "‘Yeh wait fer a cup o’ tea.’")
    d_us = _speech_diff(
        a0,
        "Couldn’t make us a cup o’ tea, could yeh?",
        "d-us",
        "Пояснить просторечие: «o’» = «of», «yeh» = «you», а «us» здесь означает «мне».",
    )
    d_me = _speech_diff(
        a1,
        "Shouldn’ta lost me temper",
        "d-me",
        "Пояснить «shouldn’ta» = «shouldn’t have» и просторечное «me» в значении «мой».",
    )
    f_a0 = _speaker_fact("fa0", a0, "‘Couldn’t make us a cup o’ tea, could yeh?’", "Barnaby")
    f_a1 = _speaker_fact("fa1", a1, "‘Shouldn’ta lost me temper, fer sure.’", "Barnaby")
    plan_a = _plan(d_us, d_me, facts=(f_a0, f_a1))
    sec_a = _section("ch-a", 0, "Chapter 1", (a0, a1, a2, a3))
    results_a = {
        a0.id: BlockProcessingResult(
            a0.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(
                FragmentAssistance(
                    d_us.id,
                    (d_us.required_points[0].id,),
                    "russian_explanation",
                    "Здесь «us» означает «мне».",
                    (d_us.anchors[0],),
                ),
            ),
        ),
        a1.id: BlockProcessingResult(
            a1.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(
                FragmentAssistance(
                    d_me.id,
                    (d_me.required_points[0].id,),
                    "russian_explanation",
                    "Просторечное «me» означает «мой».",
                    (d_me.anchors[0],),
                ),
            ),
        ),
    }
    layout_a = build_book_layout(
        LayoutInputs(
            _document((sec_a,)),
            results_a,
            (_analysis("an-a", sec_a.id, plan=plan_a),),
            (_concept("c-b", "Barnaby", "Барнаби"),),
            reader_level="a2",
        )
    )
    assert len(layout_a.chapters[sec_a.id].speech_guides) == 1
    guide_a_keys = {e.marker_key for e in layout_a.chapters[sec_a.id].speech_guides[0].entries}
    assert "me" not in guide_a_keys and "us" not in guide_a_keys
    # Both uncovered `us` and `me` notes survived (respecting `_SPEECH_STYLE_BOOK_CAP = 2`)!
    a0_notes = [i.note for u in layout_a.chapters[sec_a.id].units[a0.id] for i in u.notes if i.note.origin != "speaker"]
    a1_notes = [i.note for u in layout_a.chapters[sec_a.id].units[a1.id] for i in u.notes if i.note.origin != "speaker"]
    assert [n.body for n in a0_notes] == [("Здесь «us» означает «мне».",)]
    assert [n.body for n in a1_notes] == [("Просторечное «me» означает «мой».",)]

    # Scenario B: Generic `required_points`, `me = my` ONLY in `LanguageNote.note`, and > 10 higher-frequency markers
    # push `me` past `SPEECH_GUIDE_MAX_ENTRIES = 10` -> `_repeated_speech_style_ids` sees `results` and keeps the note,
    # even when another speech_style note already exists for the same speaker (`effective_lexemes` retains `me`).
    b0 = _block("ch-b", 0, "‘Yeh, fer sure, fer yeh, ter tell ’em, ter tell ’em an’ an’ o’ course, o’ course!’")
    b1 = _block("ch-b", 1, "‘Comin’ fer yeh, comin’ fast, shouldn’ta shouldn’ta, wouldn’ta wouldn’ta, blimey!’")
    b2 = _block("ch-b", 2, "‘Couldn’ta couldn’ta, summat summat, meself meself, mighta mighta, yer yer!’")
    b3 = _block("ch-b", 3, "‘Shouldn’ta lost me temper!’")
    d_b_slang = _speech_diff(b1, "blimey", "d-b-slang", "Пояснить разговорное восклицание blimey.")
    # Anchor spans `"Shouldn’ta lost me temper"` with generic required_points while note explains `«me» — «my»`.
    d_b_me = Difficulty(
        "d-b-me",
        (_anchor(b3, "Shouldn’ta lost me temper"),),
        b3.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p-b-me", "Пояснить разговорную речь персонажа."),),
    )
    f_b1 = _speaker_fact("fb1", b1, "‘Comin’ fer yeh, comin’ fast, shouldn’ta shouldn’ta, wouldn’ta wouldn’ta, blimey!’", "Barnaby")
    f_b3 = _speaker_fact("fb3", b3, "‘Shouldn’ta lost me temper!’", "Barnaby")
    plan_b = _plan(d_b_slang, d_b_me, facts=(f_b1, f_b3))
    sec_b = _section("ch-b", 0, "Chapter 1", (b0, b1, b2, b3))
    note_b_me = LanguageNote("n-b-me", b3.id, "me temper", "В просторечии «me» — «my».")
    results_b = {
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(
                FragmentAssistance(
                    d_b_slang.id,
                    (d_b_slang.required_points[0].id,),
                    "russian_explanation",
                    "Восклицание blimey.",
                    (d_b_slang.anchors[0],),
                ),
            ),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.TRANSLATE,
            translated_text="— Не стоило мне выходить из себя!",
            language_notes=(note_b_me,),
            content_evidence=ContentEvidence(
                plan_b.sha256,
                (
                    HelpEvidence(
                        d_b_me.id,
                        d_b_me.required_points[0].id,
                        "language_note.note",
                        b3.id,
                        artifact_key(
                            "language_note.note",
                            b3.id,
                            {
                                "original_excerpt": note_b_me.original_excerpt,
                                "note": note_b_me.note,
                                "translated_excerpt": note_b_me.translated_excerpt,
                            },
                        ),
                        note_b_me.note,
                    ),
                ),
            ),
        ),
    }
    layout_b = build_book_layout(
        LayoutInputs(
            _document((sec_b,)),
            results_b,
            (_analysis("an-b", sec_b.id, plan=plan_b),),
            (_concept("c-b", "Barnaby", "Барнаби"),),
            reader_level="a2",
        )
    )
    guide_b = layout_b.chapters[sec_b.id].speech_guides[0]
    assert len(guide_b.entries) == SPEECH_GUIDE_MAX_ENTRIES
    assert "me" not in guide_b.explained_markers
    b3_notes = [i.note for u in layout_b.chapters[sec_b.id].units[b3.id] for i in u.notes if i.note.origin != "speaker"]
    assert [n.body for n in b3_notes] == [("В просторечии «me» — «my».",)]

    # Scenario C: When anchor contains only a guide-covered marker plus stopword `me` (`"yeh me"`),
    # `_speech_style_lexemes` drops `me`, so `effective_lexemes` MUST union `speech_markers` to keep the 2nd note!
    c0 = _block("ch-c", 0, "‘Blimey, yeh!’")
    c1 = _block("ch-c", 1, "‘Yeh me!’")
    dc0 = _speech_diff(c0, "Blimey, yeh", "dc0", "Восклицание blimey.")
    dc1 = _speech_diff(c1, "Yeh me", "dc1", "Просторечное «me» (вместо «my»).")
    fc0 = _speaker_fact("fc0", c0, "‘Blimey, yeh!’", "Barnaby")
    fc1 = _speaker_fact("fc1", c1, "‘Yeh me!’", "Barnaby")
    sec_c = _section("ch-c", 0, "Chapter 1", (c0, c1))
    dropped_c = _repeated_speech_style_ids(
        _document((sec_c,)),
        (_analysis("an-c", sec_c.id, plan=_plan(dc0, dc1, facts=(fc0, fc1))),),
        (fc0, fc1),
        concepts=(_concept("c-b", "Barnaby", "Барнаби"),),
        guide_explained_by_section={sec_c.id: frozenset({"yeh"})},
    )
    assert "dc0" not in dropped_c.get(sec_c.id, frozenset())
    assert "dc1" not in dropped_c.get(sec_c.id, frozenset())


def test_speech_guide_max_entries_fourteen_covers_colloquials_sorted_by_frequency() -> None:
    """MR P1: `SPEECH_GUIDE_MAX_ENTRIES == 14` retains rarer chapter markers (`dunno`, `gotta`, `outta`, `summat`, `meself`) sorted by frequency."""
    assert SPEECH_GUIDE_MAX_ENTRIES == 14

    blocks = (
        _block("ch4", 0, "‘Yeh, fer sure, fer yeh, ter tell ’em an’ o’ course!’"),
        _block("ch4", 1, "‘Comin’ fer yeh, shouldn’ta lost it, gotta get outta here!’"),
        _block("ch4", 2, "‘Summat happened meself, dunno why, yer right!’"),
        _block("ch4", 3, "‘We was waitin’ fer yeh, couldn’ta known, wouldn’ta stayed, mighta left!’"),
    )
    guide = build_chapter_speech_guide(_section("ch4", 0, "Chapter 4", blocks))
    assert guide is not None
    assert len(guide.entries) == 14
    counts = [entry.count for entry in guide.entries]
    assert counts == sorted(counts, reverse=True)
    emitted_keys = {entry.marker_key for entry in guide.entries}
    # All 5 markers previously truncated at cap=10 now fit within cap=14.
    assert {"dunno", "gotta", "outta", "summat", "meself"} <= emitted_keys
    # Overflowing 15th+ lower-frequency markers stay excluded from `explained_markers`.
    assert "mighta" not in emitted_keys
    assert "mighta" not in guide.explained_markers


