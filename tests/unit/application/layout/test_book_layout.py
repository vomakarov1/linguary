"""Book layout projected from stored chapters, and the shared input loader.

No model is called and nothing is written. A block without a result stays one
unit. A repeated speech-style note is decided by speaker and reading order.
Front matter and notes-only sections keep their units and lose the extras.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from linguary.application.errors import ApplicationError
from linguary.application.layout.book import (
    BookLayout,
    ChapterLayout,
    LayoutInputs,
    build_book_layout,
    build_layout_inputs,
)
from linguary.application.layout.ipa_reference import ipa_key
from linguary.application.layout.legend import LayoutFeatures, legend_lines
from linguary.application.layout.parts import PART_MAX_CHARS
from linguary.domain import (
    BlockProcessingResult,
    BlockSegment,
    BlockTreatment,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    GlossaryCandidate,
    GlossaryHint,
    GlossarySnapshot,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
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
from linguary.domain.learning import BeforeYouReadEntry, FragmentAssistance
from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

DOCUMENT_ID = "book-1"


def _block(
    section_id: str,
    order: int,
    text: str,
    *,
    kind: BlockType = BlockType.PARAGRAPH,
    segments: tuple[BlockSegment, ...] = (),
) -> DocumentBlock:
    """One block. The resource path keeps its identifier unique per section."""
    return DocumentBlock.create(
        document_id=DOCUMENT_ID,
        section_id=section_id,
        type=kind,
        order=order,
        text=text,
        source_reference=SourceReference(f"{section_id}.xhtml", f"/body/p[{order + 1}]"),
        segments=segments,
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


def _document(
    sections: Sequence[DocumentSection],
    *,
    target_language: str = "ru",
) -> CanonicalDocument:
    return CanonicalDocument(
        id=DOCUMENT_ID,
        metadata=BookMetadata(title="Wonderland", authors=("Carroll",)),
        source_language="en",
        target_language=target_language,
        sections=tuple(sections),
    )


def _anchor(block: DocumentBlock, quote: str, start: int | None = None) -> SourceAnchor:
    """An anchor whose quote sits at `start` in this block."""
    if start is None:
        start = block.text.find(quote)
    assert start >= 0
    return SourceAnchor(block.id, start, start + len(quote), quote)


def _difficulty(
    block: DocumentBlock,
    quote: str,
    kind: str,
    difficulty_id: str,
    *,
    help_kind: str = "explanation",
) -> Difficulty:
    anchor = _anchor(block, quote)
    return Difficulty(
        difficulty_id,
        (anchor,),
        block.id,
        kind,
        "useful",
        help_kind,
        (RequiredPoint(f"p-{difficulty_id}", "Explain the point"),),
    )


def _assistance(difficulty: Difficulty, text: str, kind: str) -> FragmentAssistance:
    return FragmentAssistance(
        difficulty.id,
        tuple(point.id for point in difficulty.required_points),
        kind,
        text,
        difficulty.anchors,
    )


def _plan(*difficulties: Difficulty, facts: tuple[ContextFact, ...] = ()) -> ContentPlan:
    """A v3 plan when it carries speaker facts, otherwise the stored default."""
    if facts:
        return ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=difficulties,
            context_facts=facts,
        )
    return ContentPlan(difficulties=difficulties)


def _analysis(
    analysis_id: str,
    section_id: str,
    *,
    candidates: Sequence[GlossaryCandidate] = (),
    plan: ContentPlan | None = None,
    before: Sequence[BeforeYouReadEntry] = (),
    chapter_summary: str = "Кратко.",
) -> ChapterAnalysis:
    return ChapterAnalysis(
        id=analysis_id,
        section_id=section_id,
        coverage_status=CoverageStatus.INCOMPLETE,
        treatment_plan=TreatmentPlan(section_id),
        translation_instructions="Держи имена.",
        chapter_summary=chapter_summary,
        glossary_candidates=tuple(candidates),
        before_you_read=tuple(before),
        content_plan=plan,
    )


def _candidate(
    analysis_id: str,
    candidate_id: str,
    source: str,
    translation: str,
    *,
    description: str = "",
) -> GlossaryCandidate:
    return GlossaryCandidate(
        id=candidate_id,
        analysis_id=analysis_id,
        source_text=source,
        type=ConceptType.PERSON,
        suggested_translation=translation,
        confidence=0.9,
        model_flagged_review=False,
        requires_review=True,
        description=description,
    )


def _concept(concept_id: str, source: str, translation: str, status: TermStatus) -> TermConcept:
    return TermConcept(
        id=concept_id,
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text=source,
        status=status,
        variants=(TermVariant(concept_id, "ru", translation, status),),
    )


def _fact(
    fact_id: str,
    block: DocumentBlock,
    quote: str,
    value: str | None,
    certainty: str,
    *,
    kind: str = "speaker",
) -> ContextFact:
    anchor = _anchor(block, quote)
    return ContextFact(fact_id, kind, (anchor,), anchor, value=value, certainty=certainty)


def _inputs(
    document: CanonicalDocument,
    results: dict[str, BlockProcessingResult] | None = None,
    analyses: Sequence[ChapterAnalysis] = (),
    concepts: Sequence[TermConcept] = (),
    *,
    reader_level: str | None = None,
    english_help: bool = False,
) -> LayoutInputs:
    return LayoutInputs(
        document,
        {} if results is None else results,
        tuple(analyses),
        tuple(concepts),
        reader_level,
        english_help,
    )


def _notes(layout: BookLayout, block_id: str) -> tuple:
    found = []
    for chapter in layout.chapters.values():
        for unit in chapter.units.get(block_id, ()):
            found.extend(item.note for item in unit.notes)
    return tuple(found)


def _labels(layout: BookLayout, block_id: str) -> tuple[str, ...]:
    return tuple(label for note in _notes(layout, block_id) for label in note.labels)


class _Ctx:
    """Context manager that yields the unit of work the repositories live on."""

    def __init__(self, unit_of_work: _UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    def __enter__(self) -> _UnitOfWork:
        return self._unit_of_work

    def __exit__(self, *args: object) -> bool:
        return False


class _Books:
    def __init__(self, unit_of_work: _UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    def get(self, book_id: str) -> object:
        self._unit_of_work.calls.append(f"books.get:{book_id}")
        if book_id != DOCUMENT_ID:
            return None
        return self._unit_of_work.book


class _Documents:
    def __init__(self, unit_of_work: _UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    def get(self, book_id: str) -> CanonicalDocument | None:
        self._unit_of_work.calls.append(f"documents.get:{book_id}")
        if book_id != DOCUMENT_ID:
            return None
        return self._unit_of_work.document


class _Runs:
    def __init__(self, unit_of_work: _UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    def active_for_book(self, book_id: str) -> ProcessingRun | None:
        self._unit_of_work.calls.append(f"runs.active_for_book:{book_id}")
        return self._unit_of_work.run


class _Results:
    def __init__(self, unit_of_work: _UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    def list_for_run(self, run_id: str) -> tuple[BlockProcessingResult, ...]:
        self._unit_of_work.calls.append(f"results.list_for_run:{run_id}")
        return self._unit_of_work.result_rows


class _Analyses:
    def __init__(self, unit_of_work: _UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    def list_for_book(self, book_id: str) -> tuple[ChapterAnalysis, ...]:
        self._unit_of_work.calls.append(f"analyses.list_for_book:{book_id}")
        return self._unit_of_work.analysis_rows


class _Glossary:
    def __init__(self, unit_of_work: _UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    def list_for_book(self, book_id: str) -> tuple[TermConcept, ...]:
        self._unit_of_work.calls.append(f"glossary.list_for_book:{book_id}")
        return self._unit_of_work.concept_rows


class _Work:
    def __init__(self, unit_of_work: _UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    def latest_conditions(self, book_id: str) -> object:
        self._unit_of_work.calls.append(f"work.latest_conditions:{book_id}")
        return self._unit_of_work.conditions


class _UnitOfWork:
    """Fake unit of work. Repositories are available inside the transaction."""

    def __init__(
        self,
        *,
        book: object,
        document: CanonicalDocument | None,
        run: ProcessingRun | None,
        results: tuple[BlockProcessingResult, ...],
        analyses: tuple[ChapterAnalysis, ...],
        concepts: tuple[TermConcept, ...],
        conditions: object,
        readable: bool,
    ) -> None:
        self.book = book
        self.document = document
        self.run = run
        self.result_rows = results
        self.analysis_rows = analyses
        self.concept_rows = concepts
        self.conditions = conditions
        self.calls: list[str] = []
        self.books = _Books(self)
        self.documents = _Documents(self)
        self.runs = _Runs(self)
        self.results = _Results(self)
        self.analyses = _Analyses(self)
        self.glossary = _Glossary(self)
        self.work = _Work(self)
        if readable:
            self.read_transaction = self._read  # type: ignore[method-assign]

    def transaction(self) -> _Ctx:
        self.calls.append("transaction")
        return _Ctx(self)

    def _read(self) -> _Ctx:
        self.calls.append("read_transaction")
        return _Ctx(self)


def _unit_of_work(
    *,
    book: object,
    document: CanonicalDocument | None,
    run: ProcessingRun | None = None,
    results: tuple[BlockProcessingResult, ...] = (),
    analyses: tuple[ChapterAnalysis, ...] = (),
    concepts: tuple[TermConcept, ...] = (),
    conditions: object = None,
    readable: bool = True,
) -> _UnitOfWork:
    return _UnitOfWork(
        book=book,
        document=document,
        run=run,
        results=results,
        analyses=analyses,
        concepts=concepts,
        conditions=conditions,
        readable=readable,
    )


def _book() -> object:
    return SimpleNamespace(
        id=DOCUMENT_ID,
        status=BookStatus.PROCESSING,
        metadata=BookMetadata(title="Wonderland"),
        source_language="en",
        target_language="ru",
        source_epub_path="/tmp/book.epub",
        created_at=datetime(2026, 11, 13, tzinfo=UTC),
    )


def _run() -> ProcessingRun:
    return ProcessingRun(
        "run-1",
        DOCUMENT_ID,
        ProcessingRunStatus.ACTIVE,
        GlossarySnapshot(),
        LLMSettingsSnapshot("local", "test-model"),
    )


def test_structure_only_layout_whole_blocks_no_notes() -> None:
    """No result keeps every block whole, including a long multi-segment one.

    A whole `translated_text` with no segment translations is shown once on a
    unit that covers the block. Neither block grows notes.
    """
    plain = _block("chapter", 0, "Just the words.")
    long_text = "a" * 300 + "b" * 300
    bare = _block(
        "chapter",
        1,
        long_text,
        segments=(BlockSegment(0, 300, 0), BlockSegment(300, 600, 1)),
    )
    repeated = _block(
        "chapter",
        2,
        long_text,
        segments=(BlockSegment(0, 300, 0), BlockSegment(300, 600, 1)),
    )
    section = _section("chapter", 0, "Chapter 1", (plain, bare, repeated))
    repeated_result = BlockProcessingResult(
        repeated.id,
        BlockTreatment.TRANSLATE,
        translated_text="готовый перевод",
    )
    layout = build_book_layout(_inputs(_document((section,)), {repeated.id: repeated_result}))

    assert isinstance(layout, BookLayout)
    chapter = layout.chapters[section.id]
    assert isinstance(chapter, ChapterLayout)
    assert chapter.number == 1
    assert tuple(chapter.units) == (plain.id, bare.id, repeated.id)
    whole = chapter.units[plain.id]
    assert len(whole) == 1
    assert (whole[0].start, whole[0].end) == (0, len(plain.text))
    assert whole[0].translation is None
    assert whole[0].notes == ()
    assert whole[0].speaker is None
    assert whole[0].continues is False and whole[0].ends_paragraph is True
    untouched = chapter.units[bare.id]
    assert len(untouched) == 1
    assert (untouched[0].start, untouched[0].end, untouched[0].translation, untouched[0].notes) == (
        0,
        600,
        None,
        (),
    )
    shown = chapter.units[repeated.id]
    assert [(unit.start, unit.end, unit.translation) for unit in shown] == [
        (0, 600, "готовый перевод"),
    ]
    assert shown[0].notes == ()
    assert (shown[0].continues, shown[0].ends_paragraph) == (False, True)
    assert layout.features == LayoutFeatures(
        True, False, frozenset(), False, False, False, frozenset(), fades_translation=False
    )
    assert layout.legend == (
        "Абзац оригинала всегда идёт первым.",
        "Строка с линией слева — перевод этой части абзаца. "
        "Переведены не все абзацы: остальные вы читаете сами, с подсказками или без них. "
        "Старайтесь сначала прочитать абзац оригинала целиком и только потом сверяться с переводом.",
    )
    assert layout.ipa_key == ()
    assert layout.who_is_who == ()


def test_repeated_speech_style_same_speaker_dropped() -> None:
    """The later speech style of one speaker leaves no note. The plan stays.

    `a-drawl` sorts before `z-drawl`, and the second fact is only inferred.
    Reading order still keeps the earlier explicit occurrence, label and body.
    The stored plans are the same objects and still contain both difficulties.
    """
    spoken = "“Softly,” Alice drawled softly."
    spoken_inferred = "“Softly,” she drawled softly."
    first = _block("one", 0, spoken)
    second = _block("two", 0, spoken_inferred)
    early = _difficulty(first, "drawled", "speech_style", "z-drawl")
    late = _difficulty(second, "drawled", "speech_style", "a-drawl")
    early_fact = _fact("f-explicit", first, spoken, "Alice", "explicit")
    late_fact = _fact("f-inferred", second, spoken_inferred, "Alice", "inferred")
    first_plan = _plan(early, facts=(early_fact,))
    second_plan = _plan(late, facts=(late_fact,))
    first_section = _section("one", 0, "Chapter 1", (first,))
    second_section = _section("two", 1, "Chapter 2", (second,))
    analyses = (
        _analysis("a-one", first_section.id, plan=first_plan),
        _analysis("a-two", second_section.id, plan=second_plan),
    )
    results = {
        first.id: BlockProcessingResult(
            first.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(early, "первое появление", "russian_explanation"),),
        ),
        second.id: BlockProcessingResult(
            second.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(late, "повтор", "russian_explanation"),),
        ),
    }
    layout = build_book_layout(_inputs(
        _document((first_section, second_section)),
        results,
        analyses,
        concepts=(_concept("c-alice", "Alice", "Алиса", TermStatus.APPROVED),),
    ))

    assert analyses[0].content_plan is first_plan
    assert analyses[1].content_plan is second_plan
    assert [item.id for item in first_plan.difficulties] == ["z-drawl"]
    assert [item.id for item in second_plan.difficulties] == ["a-drawl"]
    assert _labels(layout, first.id) == ("Речь персонажа.",)
    assert _labels(layout, second.id) == ()
    kept = [note for note in _notes(layout, first.id) if note.origin != "speaker"]
    dropped = [note for note in _notes(layout, second.id) if note.origin != "speaker"]
    assert kept[0].labels == ("Речь персонажа.",)
    assert kept[0].difficulty_kinds == ("speech_style",)
    assert kept[0].body == ("первое появление",)
    assert dropped == []
    assert tuple(note.body for note in _notes(layout, second.id)) == (("Говорит Алиса",),)
    assert layout.chapters[first_section.id].units[first.id][0].speaker is None
    assert layout.chapters[second_section.id].units[second.id][0].speaker == "Алиса"


def test_repeated_speech_style_id_scoped_to_its_chapter() -> None:
    """A difficulty id is unique only inside one plan.

    Both chapters use ``d1`` for Alice's speech style, so the later note is
    dropped in chapter 2 and the earlier note stays. Chapter 1's grammar
    difficulty uses ``d3``, the same id as chapter 2's other dropped style.
    That grammar note stays.
    """
    first = _block("one", 0, "Alice drawled softly.")
    grammar_block = _block("one", 1, "She had a curious dream.")
    repeated = _block("two", 0, "Alice drawled softly.")
    again = _block("two", 1, "Alice drawled once more.")
    early = _difficulty(first, "drawled", "speech_style", "d1")
    grammar = _difficulty(grammar_block, "curious", "grammar", "d3")
    late = _difficulty(repeated, "drawled", "speech_style", "d1")
    late_style = _difficulty(again, "drawled", "speech_style", "d3")
    early_fact = _fact("f-early", first, "Alice drawled softly.", "Alice", "explicit")
    late_fact = _fact("f-late", repeated, "Alice drawled softly.", "Alice", "inferred")
    again_fact = _fact("f-again", again, "Alice drawled once more.", "Alice", "explicit")
    first_plan = _plan(early, grammar, facts=(early_fact,))
    second_plan = _plan(late, late_style, facts=(late_fact, again_fact))
    first_section = _section("one", 0, "Chapter 1", (first, grammar_block))
    second_section = _section("two", 1, "Chapter 2", (repeated, again))
    analyses = (
        _analysis("a-one", first_section.id, plan=first_plan),
        _analysis("a-two", second_section.id, plan=second_plan),
    )
    results = {
        first.id: BlockProcessingResult(
            first.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(early, "первое появление", "russian_explanation"),),
        ),
        grammar_block.id: BlockProcessingResult(
            grammar_block.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(grammar, "странное время", "sentence_rephrase"),),
        ),
        repeated.id: BlockProcessingResult(
            repeated.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(late, "повтор", "russian_explanation"),),
        ),
        again.id: BlockProcessingResult(
            again.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(late_style, "ещё стиль", "russian_explanation"),),
        ),
    }
    layout = build_book_layout(_inputs(
        _document((first_section, second_section)),
        results,
        analyses,
    ))

    assert analyses[0].content_plan is first_plan
    assert analyses[1].content_plan is second_plan
    assert [item.id for item in first_plan.difficulties] == ["d1", "d3"]
    assert [item.id for item in second_plan.difficulties] == ["d1", "d3"]
    kept = [note for note in _notes(layout, first.id) if note.origin != "speaker"]
    grammar_notes = [note for note in _notes(layout, grammar_block.id) if note.origin != "speaker"]
    assert kept[0].labels == ("Речь персонажа.",)
    assert kept[0].body == ("первое появление",)
    assert grammar_notes[0].labels == ()
    assert grammar_notes[0].difficulty_kinds == ("grammar",)
    assert grammar_notes[0].body == ("странное время",)
    assert [note for note in _notes(layout, repeated.id) if note.origin != "speaker"] == []
    assert [note for note in _notes(layout, again.id) if note.origin != "speaker"] == []
    assert layout.who_is_who == ()
    assert layout.chapters[first_section.id].review == ()
    assert layout.chapters[second_section.id].review == ()
    assert "review" not in layout.features.sections
    assert layout.features.has_speakers is False


def test_speech_style_without_speaker_not_dropped() -> None:
    """Speakerless speech styles deduplicate identical lexemes while keeping distinct lexemes."""
    rough = _block("one", 0, "The sailor spoke roughly today.")
    again = _block("one", 1, "The sailor spoke roughly again.")
    other = _block("one", 2, "The sailor growled gruffly later.")
    named = _block("one", 3, "“Yes,” she nodded once.")
    first = _difficulty(rough, "roughly", "speech_style", "z-rough")
    second = _difficulty(again, "roughly", "speech_style", "a-rough")
    distinct = _difficulty(other, "gruffly", "speech_style", "b-gruff")
    fact = _fact("f-alice", named, "“Yes,”", "Alice", "inferred")
    plan = _plan(first, second, distinct, facts=(fact,))
    section = _section("one", 0, "Chapter 1", (rough, again, other, named))
    results = {
        rough.id: BlockProcessingResult(
            rough.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(first, "грубо", "russian_explanation"),),
        ),
        again.id: BlockProcessingResult(
            again.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(second, "снова грубо", "russian_explanation"),),
        ),
        other.id: BlockProcessingResult(
            other.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(distinct, "хрипло", "russian_explanation"),),
        ),
        named.id: BlockProcessingResult(named.id, BlockTreatment.READ_AS_IS),
    }
    layout = build_book_layout(_inputs(
        _document((section,)),
        results,
        (_analysis(
            "a-one",
            section.id,
            candidates=(_candidate("a-one", "cand-alice", "Alice", "Алиса"),),
            plan=plan,
        ),),
    ))

    assert _labels(layout, rough.id) == ("Речь персонажа.",)
    assert _notes(layout, again.id) == ()
    assert _labels(layout, other.id) == ("Речь персонажа.",)
    assert layout.chapters[section.id].units[named.id][0].speaker == "Алиса"
    assert layout.chapters[section.id].units[rough.id][0].speaker is None
    assert plan.difficulties[0].id == "a-rough"


def test_explicit_speaker_not_shown_on_unit() -> None:
    """A unit label is only an inferred speaker. An explicit fact on the same line is not.

    Both lines open with a quote and the name is an approved glossary decision.
    """
    line = "“Wait,” she said."
    explicit = _block("one", 0, line)
    inferred = _block("one", 1, line)
    explicit_fact = _fact("f-explicit", explicit, line, "Alice", "explicit")
    inferred_fact = _fact("f-inferred", inferred, line, "Alice", "inferred")
    plan = _plan(facts=(explicit_fact, inferred_fact))
    section = _section("one", 0, "Chapter 1", (explicit, inferred))
    layout = build_book_layout(_inputs(
        _document((section,)),
        analyses=(_analysis("a-one", section.id, plan=plan),),
        concepts=(_concept("c-alice", "Alice", "Алиса", TermStatus.APPROVED),),
    ))
    units = layout.chapters[section.id].units

    assert units[explicit.id][0].speaker is None
    assert units[explicit.id][0].notes == ()
    assert units[inferred.id][0].speaker == "Алиса"
    assert units[inferred.id][0].notes[0].note.body == ("Говорит Алиса",)


def test_unmatched_speaker_not_shown() -> None:
    """Unknown, gender, and an unresolved English name are not speakers.

    An approved decision replaces the source name. A suggested variant does not,
    and the English source is not shown in its place.
    """
    alice = _block("one", 0, "“Wait,” she said.")
    hatter = _block("one", 1, "“Wait,” he said.")
    unknown = _block("one", 2, "“Wait,” said someone.")
    alice_fact = _fact("f-alice", alice, "“Wait,” she said.", "Alice", "inferred")
    hatter_fact = _fact("f-hatter", hatter, "“Wait,” he said.", "Hatter", "inferred")
    unknown_anchor = _anchor(unknown, "“Wait,” said someone.")
    unknown_fact = ContextFact(
        "f-unknown",
        "speaker",
        (unknown_anchor,),
        unknown_anchor,
        value=None,
        certainty="unknown",
    )
    gender = _fact("f-gender", unknown, "“Wait,” said someone.", "female", "explicit", kind="gender")
    plan = _plan(facts=(alice_fact, hatter_fact, unknown_fact, gender))
    section = _section("one", 0, "Chapter 1", (alice, hatter, unknown))
    concepts = (
        _concept("c-alice", "Alice", "Алиса", TermStatus.APPROVED),
        _concept("c-hatter", "Hatter", "Шляпник", TermStatus.SUGGESTED),
    )
    layout = build_book_layout(_inputs(
        _document((section,)),
        analyses=(_analysis("a-one", section.id, plan=plan),),
        concepts=concepts,
    ))
    units = layout.chapters[section.id].units

    assert units[alice.id][0].speaker == "Алиса"
    assert units[hatter.id][0].speaker is None
    assert units[unknown.id][0].speaker is None
    assert units[unknown.id][0].notes == ()
    assert units[hatter.id][0].speaker != "Шляпник"
    assert all(unit.speaker != "female" for block_units in units.values() for unit in block_units)
    assert "f-alice" in {fact.id for fact in plan.context_facts}
    assert units[alice.id][0].notes[0].number is None
    assert units[alice.id][0].notes[0].note.body == ("Говорит Алиса",)
    assert layout.features.has_speakers is True
    assert layout.features.has_notes is False
    assert "Маленькая цифра после слова" not in "\n".join(layout.legend)


def test_speaker_name_resolved_from_candidate_and_title_prefix_and_parentheses() -> None:
    """A Russian label comes from a decision, a person candidate, or a title plus the rest.

    The whole value, the text before parentheses, and the text inside them are all keys.
    A front-matter candidate and a Latin suggestion are not used. Another target language
    does not invent a Russian title.
    """
    line = "“Hello,” said the person."
    names = (
        "Alice",
        "Bob",
        "Mr. Kent",
        "Mrs. Kent",
        "Miss Kent",
        "Ms. Kent",
        "Uncle Kent",
        "Aunt Kent",
        "Professor Kent",
        "Dr. Kent",
        "Sir Kent",
        "Madam Kent",
        "Lord Kent",
        "Mr. Smith",
        "Petunia Dursley (Mrs Dursley)",
        "Vernon Dursley (Uncle Vernon)",
        "Nobody",
        "Carl",
        "Ghost",
    )
    blocks = tuple(_block("one", index, line) for index in range(len(names)))
    facts = tuple(
        _fact(f"f-{index}", block, "“Hello,”", name, "inferred")
        for index, (block, name) in enumerate(zip(blocks, names, strict=True))
    )
    section = _section("one", 1, "Chapter 1", blocks)
    front_block = _block("front", 0, "Table of contents.")
    front = _section("front", 0, "Contents", (front_block,))
    candidates = (
        _candidate("a-one", "cand-alice", "Alice", "Элис"),
        _candidate("a-one", "cand-bob", "Bob", "Бобби"),
        _candidate("a-one", "cand-kent", "Kent", "Кент"),
        _candidate("a-one", "cand-petunia", "Petunia Dursley", "Петуния Дерсли"),
        _candidate("a-one", "cand-vernon", "Vernon", "Вернон"),
        _candidate("a-one", "cand-carl", "Carl", "Carl"),
    )
    analyses = (
        _analysis(
            "a-front",
            front.id,
            candidates=(_candidate("a-front", "cand-ghost", "Ghost", "Призрак"),),
        ),
        _analysis("a-one", section.id, candidates=candidates, plan=_plan(facts=facts)),
    )
    concepts = (
        _concept("c-bob", "Bob", "Роберт", TermStatus.APPROVED),
        _concept("c-smith", "Mr. Smith", "господин Смит", TermStatus.LOCKED),
    )
    layout = build_book_layout(_inputs(
        _document((front, section)),
        analyses=analyses,
        concepts=concepts,
    ))
    shown = {
        name: layout.chapters[section.id].units[block.id][0].speaker
        for name, block in zip(names, blocks, strict=True)
    }

    assert shown["Alice"] == "Элис"
    assert shown["Bob"] == "Роберт"
    assert shown["Mr. Kent"] == "мистер Кент"
    assert shown["Mrs. Kent"] == "миссис Кент"
    assert shown["Miss Kent"] == "мисс Кент"
    assert shown["Ms. Kent"] == "мис Кент"
    assert shown["Uncle Kent"] == "дядя Кент"
    assert shown["Aunt Kent"] == "тётя Кент"
    assert shown["Professor Kent"] == "профессор Кент"
    assert shown["Dr. Kent"] == "доктор Кент"
    assert shown["Sir Kent"] == "сэр Кент"
    assert shown["Madam Kent"] == "мадам Кент"
    assert shown["Lord Kent"] == "лорд Кент"
    assert shown["Mr. Smith"] == "господин Смит"
    assert shown["Petunia Dursley (Mrs Dursley)"] == "Петуния Дерсли"
    assert shown["Vernon Dursley (Uncle Vernon)"] == "дядя Вернон"
    assert shown["Nobody"] is None
    assert shown["Carl"] is None
    assert shown["Ghost"] is None

    titled = _block("de", 0, line)
    plain = _block("de", 1, line)
    german_section = _section("de", 0, "Chapter 1", (titled, plain))
    german_layout = build_book_layout(_inputs(
        _document((german_section,), target_language="de"),
        analyses=(_analysis(
            "a-de",
            german_section.id,
            candidates=(
                _candidate("a-de", "cand-kent", "Kent", "Кент"),
                _candidate("a-de", "cand-alice", "Alice", "Alicia"),
            ),
            plan=_plan(facts=(
                _fact("f-title", titled, "“Hello,”", "Mr. Kent", "inferred"),
                _fact("f-plain", plain, "“Hello,”", "Alice", "inferred"),
            )),
        ),),
    ))
    german_units = german_layout.chapters[german_section.id].units
    assert german_units[titled.id][0].speaker is None
    assert german_units[plain.id][0].speaker == "Alicia"


def test_secondary_anchor_does_not_attach_speaker_to_other_block() -> None:
    """Only the subject anchor labels its block. A secondary anchor does not."""
    spoken = _block("one", 0, "“Hello,” she said.")
    other = _block("one", 1, "“Hello,” he said.")
    subject = _anchor(spoken, "“Hello,” she said.")
    secondary = _anchor(other, "“Hello,” he said.")
    fact = ContextFact(
        "f-alice",
        "speaker",
        (subject, secondary),
        subject,
        value="Alice",
        certainty="inferred",
    )
    section = _section("one", 0, "Chapter 1", (spoken, other))
    layout = build_book_layout(_inputs(
        _document((section,)),
        analyses=(_analysis(
            "a-one",
            section.id,
            candidates=(_candidate("a-one", "cand-alice", "Alice", "Алиса"),),
            plan=_plan(facts=(fact,)),
        ),),
    ))
    units = layout.chapters[section.id].units

    assert units[spoken.id][0].speaker == "Алиса"
    assert units[other.id][0].speaker is None


def test_mid_paragraph_quote_does_not_attach_speaker_to_narrative_unit() -> None:
    """A quote inside a narrative part is not a label. An opening line and a continued quote are.

    A dash opens a line the same way a quote does. A dash later in the paragraph does not.
    """
    narrative = _block("one", 0, "The boy looked around. “Hello,” he said.")
    opening = _block("one", 1, "“Hello,” he said.")
    dashed = _block("one", 2, "— Hello, she said.")
    buried = _block("one", 3, "She paused — Hello, she said.")
    continued_text = "He shouted, “Hello there, friend."
    cut = continued_text.index("there")
    continued = _block(
        "one",
        4,
        continued_text,
        segments=(BlockSegment(0, cut, 0), BlockSegment(cut, len(continued_text), 1)),
    )
    facts = (
        _fact("f-narrative", narrative, "“Hello,”", "Alice", "inferred"),
        _fact("f-opening", opening, "“Hello,”", "Alice", "inferred"),
        _fact("f-dashed", dashed, "— Hello, she said.", "Alice", "inferred"),
        _fact("f-buried", buried, "Hello", "Alice", "inferred"),
        _fact("f-continued", continued, "Hello", "Alice", "inferred"),
    )
    section = _section("one", 0, "Chapter 1", (narrative, opening, dashed, buried, continued))
    continued_result = BlockProcessingResult(
        continued.id,
        BlockTreatment.TRANSLATE,
        translated_text="там.",
        segment_treatments=(BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
        segment_translations=(None, "там."),
    )
    layout = build_book_layout(_inputs(
        _document((section,)),
        {continued.id: continued_result},
        analyses=(_analysis(
            "a-one",
            section.id,
            candidates=(_candidate("a-one", "cand-alice", "Alice", "Алиса"),),
            plan=_plan(facts=facts),
        ),),
    ))
    units = layout.chapters[section.id].units
    continued_units = units[continued.id]

    assert units[narrative.id][0].speaker is None
    assert units[opening.id][0].speaker == "Алиса"
    assert units[dashed.id][0].speaker == "Алиса"
    assert units[buried.id][0].speaker is None
    assert [(unit.start, unit.speaker) for unit in continued_units] == [
        (0, None),
        (cut, "Алиса"),
    ]


def test_name_before_speech_verb_stays_inside_the_opening_remark() -> None:
    """A capital after the quote stays in the remark when a speech verb follows.

    The anchor is the name, not the reply. “Hello,” Harry said. and
    “Hello,” I said. keep the label. “Hello!” Harry left. starts the next
    sentence, and so does a name after that remark has already ended.
    A period before the closing quote ends the sentence, so a speech verb in
    the following sentence does not attach to the first quote.
    """
    said_first = _block("one", 0, "“Hello,” said Harry.")
    name_first = _block("one", 1, "“Hello,” Harry said.")
    pronoun = _block("one", 2, "“Hello,” I said.")
    asked = _block("one", 3, "“Hello?” Harry asked.")
    titled = _block("one", 4, "“Hello,” Mr. Dursley said.")
    left = _block("one", 5, "“Hello!” Harry left.")
    later = _block("one", 6, "“Hello,” Harry said. Harry left.")
    mumbled = _block("one", 7, "‘Funny stuff on the news,’ Mr Dursley mumbled.")
    yelled = _block("one", 8, "‘Mine!’ Dudley yelled.")
    gasped = _block("one", 9, "‘Oh!’ I gasped.")
    roared = _block("one", 10, "‘Out!’ Uncle Vernon roared.")
    period_next = _block(
        "one",
        11,
        "‘Wait here.’ Harry walked to the door and asked, ‘Who is it?’",
    )
    dumbledore = _block(
        "one",
        12,
        "‘It’s lucky it’s dark. I haven’t blushed so much since Madam Pomfrey "
        "told me she liked my new earmuffs.’",
    )
    possessive = _block(
        "one",
        13,
        "‘Check the boys’ room and get ’em now.’ Look at them.",
    )
    split_quote = "‘Wait for me in the hall,’ "
    split_remark = "she demanded from the stairs."
    split_text = split_quote + split_remark
    split_cut = len(split_quote)
    split_block = _block(
        "one",
        14,
        split_text,
        segments=(BlockSegment(0, split_cut, 0), BlockSegment(split_cut, len(split_text), 0)),
    )
    word_close = _block("one", 15, "‘Boys’ he didn’t say. Someone left.")
    called_boys_text = "He called them ‘boys’ and didn’t wait. Then he spoke."
    called_boys_cut = called_boys_text.index("Then")
    called_boys = _block(
        "one",
        16,
        called_boys_text,
        segments=(
            BlockSegment(0, called_boys_cut, 0),
            BlockSegment(called_boys_cut, len(called_boys_text), 1),
        ),
    )
    unclosed_many_text = "‘" + " ".join(["don’t"] * 28) + " wait."
    unclosed_many = _block("one", 17, unclosed_many_text)
    facts = (
        _fact("f-said-first", said_first, "Harry", "Harry", "inferred"),
        _fact("f-name-first", name_first, "Harry", "Harry", "inferred"),
        _fact("f-pronoun", pronoun, "I", "Alice", "inferred"),
        _fact("f-asked", asked, "Harry", "Harry", "inferred"),
        _fact("f-titled", titled, "Dursley", "Dursley", "inferred"),
        _fact("f-left", left, "Harry", "Harry", "inferred"),
        _fact("f-later", later, "Harry left", "Harry", "inferred"),
        _fact("f-mumbled", mumbled, "Mr Dursley mumbled", "Mr. Dursley", "inferred"),
        _fact("f-yelled", yelled, "Dudley yelled", "Dudley", "inferred"),
        _fact("f-gasped", gasped, "I gasped", "Alice", "inferred"),
        _fact("f-roared", roared, "Uncle Vernon roared", "Uncle Vernon", "inferred"),
        _fact("f-period-next", period_next, "Harry walked to the door and asked", "Harry", "inferred"),
        _fact("f-dumbledore", dumbledore, "I haven’t blushed so much", "Dumbledore", "inferred"),
        _fact("f-possessive", possessive, "get ’em now", "Harry", "inferred"),
        _fact("f-split", split_block, "she demanded", "Alice", "inferred"),
        _fact("f-word-close", word_close, "Someone left", "Harry", "inferred"),
        _fact("f-called-boys", called_boys, "Then he spoke", "Harry", "inferred"),
        _fact("f-unclosed-many", unclosed_many, "wait", "Harry", "inferred"),
    )
    section = _section(
        "one",
        0,
        "Chapter 1",
        (
            said_first,
            name_first,
            pronoun,
            asked,
            titled,
            left,
            later,
            mumbled,
            yelled,
            gasped,
            roared,
            period_next,
            dumbledore,
            possessive,
            split_block,
            word_close,
            called_boys,
            unclosed_many,
        ),
    )
    split_result = BlockProcessingResult(
        split_block.id,
        BlockTreatment.TRANSLATE,
        translated_text="— Подожди меня в холле,",
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.READ_AS_IS),
        segment_translations=("— Подожди меня в холле,", None),
    )
    called_boys_result = BlockProcessingResult(
        called_boys.id,
        BlockTreatment.TRANSLATE,
        translated_text="Затем он заговорил.",
        segment_treatments=(BlockTreatment.READ_AS_IS, BlockTreatment.TRANSLATE),
        segment_translations=(None, "Затем он заговорил."),
    )
    layout = build_book_layout(_inputs(
        _document((section,)),
        {split_block.id: split_result, called_boys.id: called_boys_result},
        analyses=(_analysis(
            "a-one",
            section.id,
            candidates=(
                _candidate("a-one", "cand-harry", "Harry", "Гарри"),
                _candidate("a-one", "cand-alice", "Alice", "Алиса"),
                _candidate("a-one", "cand-dursley", "Dursley", "Дёрсли"),
                _candidate("a-one", "cand-dudley", "Dudley", "Дадли"),
                _candidate("a-one", "cand-vernon", "Vernon", "Вернон"),
                _candidate("a-one", "cand-dumbledore", "Dumbledore", "Дамблдор"),
            ),
            plan=_plan(facts=facts),
        ),),
    ))
    units = layout.chapters[section.id].units

    from linguary.application.layout.book import _part_shows_speaker, _shown_parts

    def _in_opening_remark(block: DocumentBlock, fact: ContextFact) -> bool:
        return any(
            _part_shows_speaker(block.text, part, fact.subject_anchor.start)
            for part in _shown_parts(block, (BlockTreatment.READ_AS_IS,), None)
        )

    assert _in_opening_remark(said_first, facts[0]) is True
    assert _in_opening_remark(name_first, facts[1]) is True
    assert _in_opening_remark(asked, facts[3]) is True
    assert _in_opening_remark(titled, facts[4]) is True
    assert _in_opening_remark(left, facts[5]) is False
    assert _in_opening_remark(later, facts[6]) is False
    assert _in_opening_remark(mumbled, facts[7]) is True
    assert _in_opening_remark(yelled, facts[8]) is True
    assert _in_opening_remark(roared, facts[10]) is True
    assert _in_opening_remark(period_next, facts[11]) is False

    # Blocks whose narrative already explicitly names the speaker suppress redundant «Говорит X».
    assert units[said_first.id][0].speaker is None
    assert units[name_first.id][0].speaker is None
    assert units[pronoun.id][0].speaker == "Алиса"
    assert units[asked.id][0].speaker is None
    assert units[titled.id][0].speaker == "Дёрсли"
    assert units[left.id][0].speaker is None
    assert units[later.id][0].speaker is None
    assert units[mumbled.id][0].speaker is None
    assert units[yelled.id][0].speaker is None
    assert units[gasped.id][0].speaker == "Алиса"
    assert units[roared.id][0].speaker is None
    assert units[period_next.id][0].speaker is None
    assert units[dumbledore.id][0].speaker == "Дамблдор"
    assert units[possessive.id][0].speaker == "Гарри"
    assert units[split_block.id][0].speaker == "Алиса"
    assert units[word_close.id][0].speaker is None
    assert [unit.speaker for unit in units[called_boys.id]] == [None, None]
    assert units[unclosed_many.id][0].speaker == "Гарри"


def test_collapsed_whole_block_translation_hides_mid_paragraph_speaker() -> None:
    """One shown translation of a narrative paragraph does not keep a later quote's speaker.

    Segment cuts would open a later part on the quote, but the block is shown as one
    unit from the narrative start.
    """
    narrative = "The boy looked around. "
    quote = "“Hello,” he said."
    filler = "word " * ((PART_MAX_CHARS // 5) + 2)
    text = narrative + filler + quote
    cut = len(narrative + filler)
    assert text[cut:].startswith("“")
    assert len(text) > PART_MAX_CHARS
    block = _block(
        "one",
        0,
        text,
        segments=(BlockSegment(0, cut, 0), BlockSegment(cut, len(text), 1)),
    )
    fact = _fact("f-alice", block, "“Hello,”", "Alice", "inferred")
    section = _section("one", 0, "Chapter 1", (block,))
    result = BlockProcessingResult(
        block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Один перевод абзаца.",
    )
    layout = build_book_layout(_inputs(
        _document((section,)),
        {block.id: result},
        analyses=(_analysis(
            "a-one",
            section.id,
            candidates=(_candidate("a-one", "cand-alice", "Alice", "Алиса"),),
            plan=_plan(facts=(fact,)),
        ),),
    ))
    units = layout.chapters[section.id].units[block.id]

    assert [(unit.start, unit.end, unit.speaker) for unit in units] == [
        (0, len(text), None),
    ]


def test_features_collected_for_legend() -> None:
    """Flags, labels, IPA, and section keys come from the finished projection.

    `english_help` hides the lexical-hint label, so it is not a legend label.
    `previously` is set because chapter 1 (non-last content chapter) has a summary.
    Before You Read counts only as a section key.
    """
    poem = _block("one", 0, "Twinkle, twinkle, little bat.", kind=BlockType.POEM)
    grammar_block = _block("one", 1, "She had a curious dream.")
    wordplay_block = _block("one", 2, "The mouse's tale was long.")
    pronounced = _block("one", 3, "The colonel sat.")
    speaker_block = _block("one", 4, "“Hello,” she said.")
    hinted = _block("one", 5, "Past prose.")
    current = _block("two", 0, "She saw a lantern.")
    grammar = _difficulty(grammar_block, "curious", "grammar", "d-grammar")
    wordplay = _difficulty(
        wordplay_block, "tale", "wordplay", "d-wordplay", help_kind="lexical_hint"
    )
    speaker = _fact("f-alice", speaker_block, "“Hello,” she said.", "Alice", "inferred")
    plan = _plan(grammar, wordplay, facts=(speaker,))
    first = _section(
        "one",
        0,
        "Chapter 1",
        (poem, grammar_block, wordplay_block, pronounced, speaker_block, hinted),
    )
    second = _section("two", 1, "Chapter 2", (current,))
    pronunciation = PronunciationAssistance(
        _anchor(pronounced, "colonel"),
        "colonel",
        "kˈɜːnəl",
        "uk",
        "hint-colonel",
        PronunciationEvidence(
            "synthetic-private",
            "private-version",
            "entry-1",
            "private-sense",
            "noun",
            "colonel",
            "kˈɜːnəl",
            "Invented test data",
        ),
    )
    translated = "Мерцай."
    hello = "Алиса сказала привет."
    results = {
        poem.id: BlockProcessingResult(
            poem.id,
            BlockTreatment.TRANSLATE,
            translated_text=translated,
            segment_treatments=(BlockTreatment.TRANSLATE,),
            segment_translations=(translated,),
        ),
        grammar_block.id: BlockProcessingResult(
            grammar_block.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(grammar, "странное время", "sentence_rephrase"),),
        ),
        wordplay_block.id: BlockProcessingResult(
            wordplay_block.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(wordplay, "каламбур", "lexical_hint"),),
        ),
        pronounced.id: BlockProcessingResult(
            pronounced.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(pronunciation,),
        ),
        speaker_block.id: BlockProcessingResult(
            speaker_block.id,
            BlockTreatment.TRANSLATE,
            translated_text=hello,
            segment_treatments=(BlockTreatment.TRANSLATE,),
            segment_translations=(hello,),
        ),
        hinted.id: BlockProcessingResult(
            hinted.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("lantern", "фонарь"),),
        ),
    }
    analyses = (
        _analysis(
            "a-one",
            first.id,
            candidates=(_candidate("a-one", "cand-alice", "Alice", "Элис", description="девочка"),),
            plan=plan,
        ),
        _analysis(
            "a-two",
            second.id,
            before=(BeforeYouReadEntry("lantern", "Снова встретится."),),
        ),
    )
    concepts = (_concept("c-alice", "Alice", "Алиса", TermStatus.APPROVED),)
    layout = build_book_layout(_inputs(
        _document((first, second)),
        results,
        analyses,
        concepts,
        reader_level="a2",
        english_help=True,
    ))

    speaker_unit = layout.chapters[first.id].units[speaker_block.id][0]
    assert layout.chapters[first.id].units[poem.id][0].lines is True
    assert layout.chapters[first.id].units[poem.id][0].translation == translated
    assert speaker_unit.speaker == "Алиса"
    assert all(item.note.origin != "speaker" for item in speaker_unit.notes)
    grammar_notes = [note for note in _notes(layout, grammar_block.id) if note.origin != "speaker"]
    assert grammar_notes[0].labels == ()
    assert grammar_notes[0].difficulty_kinds == ("grammar",)
    assert grammar_notes[0].body == ("странное время",)
    assert _labels(layout, wordplay_block.id) == ()
    assert any(note.ipa == "/ˈkɜːnəl/" for note in _notes(layout, pronounced.id))
    assert layout.features == LayoutFeatures(
        has_translation=True,
        has_notes=True,
        labels=frozenset(),
        has_ipa=True,
        has_poems=True,
        has_speakers=False,
        sections=frozenset({"previously", "before_you_read"}),
        fades_translation=False,
        ipa_variants=frozenset({"uk"}),
        has_standalone_ipa=True,
        english_help=True,
    )
    assert "previously" in layout.features.sections
    assert "review" not in layout.features.sections
    assert layout.legend[0] == "Абзац оригинала всегда идёт первым."
    assert "короткое напоминание на языке оригинала перед главой" in "\n".join(layout.legend)
    assert "Говорит" not in "\n".join(layout.legend)
    assert layout.ipa_key == ipa_key(("/ˈkɜːnəl/",))
    assert layout.legend == legend_lines(layout.features)
    assert layout.who_is_who == ()
    assert layout.chapters[first.id].who_is_who == ()
    assert layout.chapters[second.id].review == ()
    assert layout.chapters[second.id].who_is_who == ()


def test_front_matter_has_no_extras() -> None:
    """Front matter and notes keep units, no number, and no who-is-who or review.

    The notes page between the chapters does not move chapter 2 off distance 1.
    A person introduced on the contents page is not a book entry.
    """
    front_block = _block("front", 0, "Table of contents.")
    past = _block("one", 0, "Past prose.")
    note = _block("notes", 0, "A footnote.", kind=BlockType.FOOTNOTE)
    current = _block("two", 0, "She saw a lantern.")
    front = _section("front", 0, "Contents", (front_block,))
    first = _section("one", 1, "Chapter 1", (past,))
    notes = _section("notes", 2, "Notes", (note,))
    second = _section("two", 3, "Chapter 2", (current,))
    analyses = (
        _analysis(
            "a-front",
            front.id,
            candidates=(_candidate("a-front", "cand-bob", "Bob", "Боб", description="из оглавления"),),
        ),
        _analysis(
            "a-one",
            first.id,
            candidates=(_candidate("a-one", "cand-alice", "Alice", "Элис", description="девочка"),),
        ),
    )
    results = {
        past.id: BlockProcessingResult(
            past.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("lantern", "фонарь"),),
        ),
    }
    layout = build_book_layout(_inputs(
        _document((front, first, notes, second)),
        results,
        analyses,
        reader_level="a2",
    ))

    assert tuple(layout.chapters) == (front.id, first.id, notes.id, second.id)
    assert layout.chapters[front.id].number is None
    assert layout.chapters[notes.id].number is None
    assert layout.chapters[first.id].number == 1
    assert layout.chapters[second.id].number == 2
    assert layout.chapters[front.id].who_is_who == ()
    assert layout.chapters[notes.id].who_is_who == ()
    assert layout.chapters[front.id].review == ()
    assert layout.chapters[notes.id].review == ()
    assert layout.chapters[first.id].who_is_who == ()
    assert layout.chapters[first.id].review == ()
    assert layout.chapters[second.id].review == ()
    assert layout.who_is_who == ()
    front_unit = layout.chapters[front.id].units[front_block.id][0]
    note_unit = layout.chapters[notes.id].units[note.id][0]
    assert (front_unit.start, front_unit.end, front_unit.notes) == (0, len(front_block.text), ())
    assert (note_unit.start, note_unit.end, note_unit.notes) == (0, len(note.text), ())
    assert "previously" in layout.features.sections
    assert "who_is_who" not in layout.features.sections
    assert "review" not in layout.features.sections
    assert layout.features.sections == frozenset({"previously"})


def test_book_layout_omits_who_is_who_and_review() -> None:
    """Book assembly drops who-is-who and «Повторим». Speakers are untranslated notes.

    A2 without English help also omits `before_you_read`. A2 with English help,
    another level, and an unset level keep that key. A translated replica keeps
    the name on the unit and does not set `has_speakers`. An untranslated
    replica adds «Говорит …» and does.
    """
    block = _block("one", 0, "Past prose.")
    section = _section("one", 0, "Chapter 1", (block,))
    analysis = _analysis(
        "a-one",
        section.id,
        candidates=(_candidate("a-one", "cand-alice", "Alice", "Элис", description="девочка"),),
        before=(BeforeYouReadEntry("lantern", "Снова встретится."),),
    )
    document = _document((section,))

    def sections(level: str | None, *, english_help: bool) -> frozenset[str]:
        layout = build_book_layout(_inputs(
            document,
            analyses=(analysis,),
            reader_level=level,
            english_help=english_help,
        ))
        assert layout.chapters[section.id].who_is_who == ()
        assert layout.chapters[section.id].review == ()
        assert layout.who_is_who == ()
        assert "who_is_who" not in layout.features.sections
        assert "review" not in layout.features.sections
        assert layout.features.has_speakers is False
        return layout.features.sections

    assert sections("a2", english_help=False) == frozenset()
    assert sections("a2", english_help=True) == frozenset({"before_you_read"})
    assert sections("b1", english_help=False) == frozenset({"before_you_read"})
    assert sections(None, english_help=False) == frozenset({"before_you_read"})

    spoken = "“Hello,” she said."
    translated = _block("talk", 0, spoken)
    plain = _block("talk", 1, spoken)
    fact_translated = _fact("f-tr", translated, spoken, "Alice", "inferred")
    fact_plain = _fact("f-plain", plain, spoken, "Alice", "inferred")
    talk = _section("talk", 0, "Chapter 1", (translated, plain))
    hello = "Алиса сказала привет."
    translated_result = BlockProcessingResult(
        translated.id,
        BlockTreatment.TRANSLATE,
        translated_text=hello,
        segment_treatments=(BlockTreatment.TRANSLATE,),
        segment_translations=(hello,),
    )
    both = build_book_layout(_inputs(
        _document((talk,)),
        {translated.id: translated_result},
        analyses=(_analysis(
            "a-talk",
            talk.id,
            candidates=(_candidate("a-talk", "cand-alice", "Alice", "Элис"),),
            plan=_plan(facts=(fact_translated, fact_plain)),
        ),),
        concepts=(_concept("c-alice", "Alice", "Алиса", TermStatus.APPROVED),),
    ))
    translated_unit = both.chapters[talk.id].units[translated.id][0]
    plain_unit = both.chapters[talk.id].units[plain.id][0]
    assert translated_unit.speaker == "Алиса"
    assert translated_unit.notes == ()
    assert plain_unit.speaker == "Алиса"
    assert plain_unit.notes[0].note.origin == "speaker"
    assert plain_unit.notes[0].note.body == ("Говорит Алиса",)
    assert both.features.has_speakers is True
    assert both.who_is_who == ()
    assert both.chapters[talk.id].review == ()
    assert "review" not in both.features.sections

    only_translated = build_book_layout(_inputs(
        _document((_section("talk", 0, "Chapter 1", (translated,)),)),
        {translated.id: translated_result},
        analyses=(_analysis(
            "a-talk",
            talk.id,
            plan=_plan(facts=(fact_translated,)),
        ),),
        concepts=(_concept("c-alice", "Alice", "Алиса", TermStatus.APPROVED),),
    ))
    assert only_translated.chapters[talk.id].units[translated.id][0].speaker == "Алиса"
    assert only_translated.features.has_speakers is False


def test_build_layout_inputs_unifies_data_loading() -> None:
    """One read loads the document, the active run, analyses, and conditions.

    The run may still be active and the analysis incomplete. No active run
    leaves the results empty. Missing conditions leave the level unset and
    English help off. A missing book or document is a Russian error. Without
    `read_transaction`, the write transaction is the boundary.
    """
    plain = _block("chapter", 0, "Just the words.")
    section = _section("chapter", 0, "Chapter 1", (plain,))
    document = _document((section,))
    stored = BlockProcessingResult(plain.id, BlockTreatment.READ_AS_IS)
    extra = BlockProcessingResult("outside", BlockTreatment.READ_AS_IS)
    analysis = _analysis("partial", section.id)
    concept = _concept("c-alice", "Alice", "Алиса", TermStatus.APPROVED)
    assert analysis.coverage_status is CoverageStatus.INCOMPLETE
    assert analysis.content_plan is None
    loaded = _unit_of_work(
        book=_book(),
        document=document,
        run=_run(),
        results=(extra, stored),
        analyses=(analysis,),
        concepts=(concept,),
        conditions=SimpleNamespace(payload={"reader_level": "b1", "english_help": True}),
    )
    inputs = build_layout_inputs(loaded, DOCUMENT_ID)

    assert inputs.document is document
    assert inputs.results == {stored.block_id: stored, extra.block_id: extra}
    assert inputs.analyses == (analysis,)
    assert inputs.concepts == (concept,)
    assert inputs.reader_level == "b1"
    assert inputs.english_help is True
    assert loaded.calls[0] == "read_transaction"
    assert "transaction" not in loaded.calls
    assert f"results.list_for_run:{_run().id}" in loaded.calls
    assert f"runs.active_for_book:{DOCUMENT_ID}" in loaded.calls
    assert loaded.book.status is BookStatus.PROCESSING

    quiet = _unit_of_work(
        book=_book(),
        document=document,
        run=None,
        results=(stored,),
        analyses=(analysis,),
        concepts=(concept,),
        conditions=SimpleNamespace(payload={"reader_level": "c1"}),
    )
    without_run = build_layout_inputs(quiet, DOCUMENT_ID)
    assert without_run.results == {}
    assert without_run.reader_level == "c1"
    assert without_run.english_help is False
    assert without_run.analyses == (analysis,)
    assert not any(call.startswith("results.list_for_run:") for call in quiet.calls)

    bare = _unit_of_work(book=_book(), document=document, conditions=None)
    defaults = build_layout_inputs(bare, DOCUMENT_ID)
    assert defaults.reader_level is None
    assert defaults.english_help is False
    assert defaults.results == {}

    missing_book = _unit_of_work(book=None, document=document)
    with pytest.raises(ApplicationError, match="книги book-1 нет в хранилище"):
        build_layout_inputs(missing_book, DOCUMENT_ID)

    missing_document = _unit_of_work(book=_book(), document=None)
    with pytest.raises(ApplicationError, match="книга book-1 не импортирована"):
        build_layout_inputs(missing_document, DOCUMENT_ID)

    writing = _unit_of_work(book=_book(), document=document, readable=False)
    assert build_layout_inputs(writing, DOCUMENT_ID).document is document
    assert writing.calls[0] == "transaction"
    assert not hasattr(_UnitOfWork, "read_transaction") or "read_transaction" not in writing.calls


def test_repeated_speech_style_drops_language_notes_and_hints_backed_by_evidence() -> None:
    """Repeated speech_style removes Russian language_notes and glossary_hints, not only assistances."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    first = _block("one", 0, "‘Yeh’ll be late,’ Hagrid said.")
    second = _block("two", 0, "‘Yeh’ll see,’ Hagrid said.")
    early = _difficulty(first, "Yeh’ll", "speech_style", "d-early")
    late = _difficulty(second, "Yeh’ll", "speech_style", "d-late")
    kept_grammar = _difficulty(second, "see", "grammar", "d-gram")
    first_fact = _fact("f1", first, first.text, "Hagrid", "explicit")
    second_fact = _fact("f2", second, second.text, "Hagrid", "explicit")
    first_plan = _plan(early, facts=(first_fact,))
    second_plan = _plan(late, kept_grammar, facts=(second_fact,))
    first_section = _section("one", 0, "Chapter 1", (first,))
    second_section = _section("two", 1, "Chapter 2", (second,))

    early_note = LanguageNote("n1", first.id, "Yeh’ll", "Просторечное yeh = you.")
    late_note = LanguageNote("n2", second.id, "Yeh’ll", "Повтор про yeh = you.")
    kept_note = LanguageNote("n3", second.id, "see", "Будущее время.")
    late_hint = GlossaryHint("Yeh’ll", "ты будешь", "Повтор про диалект.")

    def _note_key(note: LanguageNote) -> str:
        return artifact_key(
            "language_note.note",
            note.block_id,
            {
                "original_excerpt": note.original_excerpt,
                "note": note.note,
                "translated_excerpt": note.translated_excerpt,
            },
        )

    def _hint_key(block_id: str, hint: GlossaryHint) -> str:
        return artifact_key(
            "glossary_hint.note",
            block_id,
            {"original": hint.original, "translation": hint.translation, "note": hint.note},
        )

    results = {
        first.id: BlockProcessingResult(
            first.id,
            BlockTreatment.TRANSLATE,
            translated_text="— Мы опоздали, — сказал Хагрид.",
            language_notes=(early_note,),
            content_evidence=ContentEvidence(
                first_plan.sha256,
                (
                    HelpEvidence(
                        early.id,
                        early.required_points[0].id,
                        "language_note.note",
                        first.id,
                        _note_key(early_note),
                        early_note.note,
                    ),
                ),
            ),
        ),
        second.id: BlockProcessingResult(
            second.id,
            BlockTreatment.TRANSLATE,
            translated_text="— Сам увидишь, — сказал Хагрид.",
            glossary_hints=(late_hint,),
            language_notes=(late_note, kept_note),
            content_evidence=ContentEvidence(
                second_plan.sha256,
                (
                    HelpEvidence(
                        late.id,
                        late.required_points[0].id,
                        "language_note.note",
                        second.id,
                        _note_key(late_note),
                        late_note.note,
                    ),
                    HelpEvidence(
                        late.id,
                        late.required_points[0].id,
                        "glossary_hint.note",
                        second.id,
                        _hint_key(second.id, late_hint),
                        late_hint.note or "",
                    ),
                    HelpEvidence(
                        kept_grammar.id,
                        kept_grammar.required_points[0].id,
                        "language_note.note",
                        second.id,
                        _note_key(kept_note),
                        kept_note.note,
                    ),
                ),
            ),
        ),
    }

    layout = build_book_layout(
        _inputs(
            _document((first_section, second_section)),
            results,
            (
                _analysis("a1", first_section.id, plan=first_plan),
                _analysis("a2", second_section.id, plan=second_plan),
            ),
        )
    )

    first_notes = _notes(layout, first.id)
    second_notes = _notes(layout, second.id)
    assert len(first_notes) == 1
    assert first_notes[0].labels == ("Речь персонажа.",)
    assert [note.body for note in second_notes] == [("Будущее время.",)]
    assert [note.labels for note in second_notes] == [()]


def test_repeated_speech_style_on_glossary_only_keeps_translation_and_shared_evidence() -> None:
    """GLOSSARY_ONLY does not crash with BlockResultError; shared evidence and unbacked notes stay."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    first = _block("one", 0, "‘An’ yeh’ll be late,’ Hagrid said.")
    second = _block("two", 0, "‘Yeh’ll see,’ Hagrid said.")
    third = _block("two", 1, "‘An’ don’t forget,’ Hagrid said.")
    early = _difficulty(first, "An’ yeh’ll", "speech_style", "d-early")
    late_glossary = _difficulty(second, "Yeh’ll", "speech_style", "d-late-g", help_kind="lexical_hint")
    late_shared_style = _difficulty(third, "An’", "speech_style", "d-late-s")
    kept_idiom = _difficulty(third, "don’t forget", "idiom", "d-keep-idiom")
    first_plan = _plan(early, facts=(_fact("f1", first, first.text, "Hagrid", "explicit"),))
    second_plan = _plan(
        late_glossary,
        late_shared_style,
        kept_idiom,
        facts=(
            _fact("f2", second, second.text, "Hagrid", "explicit"),
            _fact("f3", third, third.text, "Hagrid", "explicit"),
        ),
    )
    first_section = _section("one", 0, "Chapter 1", (first,))
    second_section = _section("two", 1, "Chapter 2", (second, third))

    yeh_hint = GlossaryHint("Yeh’ll", "ты будешь", "Повтор про диалект Хагрида.")
    shared_note = LanguageNote("n-shared", third.id, "don’t forget", "Устойчивое напоминание.")
    unbacked_note = LanguageNote("n-unbacked", third.id, "An’", "Заметка без evidence.")

    def _hint_tr_key(block_id: str, hint: GlossaryHint) -> str:
        return artifact_key(
            "glossary_hint.translation",
            block_id,
            {"original": hint.original, "translation": hint.translation, "note": hint.note},
        )

    def _note_key(note: LanguageNote) -> str:
        return artifact_key(
            "language_note.note",
            note.block_id,
            {
                "original_excerpt": note.original_excerpt,
                "note": note.note,
                "translated_excerpt": note.translated_excerpt,
            },
        )

    results = {
        first.id: BlockProcessingResult(
            first.id,
            BlockTreatment.TRANSLATE,
            translated_text="— Мы опоздали, — сказал Хагрид.",
            language_notes=(LanguageNote("n1", first.id, "We was", "Просторечие."),),
        ),
        second.id: BlockProcessingResult(
            second.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(yeh_hint,),
            content_evidence=ContentEvidence(
                second_plan.sha256,
                (
                    HelpEvidence(
                        late_glossary.id,
                        late_glossary.required_points[0].id,
                        "glossary_hint.translation",
                        second.id,
                        _hint_tr_key(second.id, yeh_hint),
                        yeh_hint.translation,
                    ),
                ),
            ),
        ),
        third.id: BlockProcessingResult(
            third.id,
            BlockTreatment.TRANSLATE,
            translated_text="— И не забудь, — сказал Хагрид.",
            language_notes=(shared_note, unbacked_note),
            content_evidence=ContentEvidence(
                second_plan.sha256,
                (
                    HelpEvidence(
                        late_shared_style.id,
                        late_shared_style.required_points[0].id,
                        "language_note.note",
                        third.id,
                        _note_key(shared_note),
                        shared_note.note,
                    ),
                    HelpEvidence(
                        kept_idiom.id,
                        kept_idiom.required_points[0].id,
                        "language_note.note",
                        third.id,
                        _note_key(shared_note),
                        shared_note.note,
                    ),
                ),
            ),
        ),
    }

    layout = build_book_layout(
        _inputs(
            _document((first_section, second_section)),
            results,
            (
                _analysis("a1", first_section.id, plan=first_plan),
                _analysis("a2", second_section.id, plan=second_plan),
            ),
        )
    )

    second_notes = _notes(layout, second.id)
    assert len(second_notes) == 1
    assert second_notes[0].term == "Yeh’ll"
    assert second_notes[0].body == ("ты будешь",)
    assert second_notes[0].labels == ()

    third_notes = _notes(layout, third.id)
    assert [note.body for note in third_notes] == [
        ("Заметка без evidence.",),
        ("Устойчивое напоминание.",),
    ]


def test_display_translation_typography_applies_only_to_russian_target_language() -> None:
    """German quotes and spaced en-dashes are normalized for Russian display, preserved for German."""
    block = _block("one", 0, "He said hello.")
    section = _section("one", 0, "Chapter 1", (block,))
    raw_text = (
        "Сказал: „Привет“ и „Ещё” – потом «Он назвал его „волшебником“» "
        "и „обрыв и „Точка“ и требовать\u00adся."
    )
    result = BlockProcessingResult(block.id, BlockTreatment.TRANSLATE, translated_text=raw_text)

    ru_layout = build_book_layout(
        _inputs(_document((section,), target_language="ru"), {block.id: result})
    )
    ru_translation = ru_layout.chapters[section.id].units[block.id][0].translation
    assert ru_translation == (
        "Сказал: «Привет» и «Ещё» — потом «Он назвал его „волшебником“» "
        "и „обрыв и «Точка» и требоваться."
    )

    de_text = "Er sagte: „Hallo“ – und „Welt” – und tren\u00adnen."
    de_result = BlockProcessingResult(block.id, BlockTreatment.TRANSLATE, translated_text=de_text)
    de_layout = build_book_layout(
        _inputs(_document((section,), target_language="de"), {block.id: de_result})
    )
    de_translation = de_layout.chapters[section.id].units[block.id][0].translation
    assert de_translation == "Er sagte: „Hallo“ – und „Welt” – und trennen."


def test_book_layout_includes_previously_only_with_multiple_content_chapters() -> None:
    """`previously` appears only with >= 2 content chapters and a non-last chapter summary."""
    front = _section("front", 0, "Contents", (_block("front", 0, "Table of contents."),))
    ch1 = _section("ch1", 1, "Chapter 1", (_block("ch1", 0, "First chapter text."),))
    notes = _section("notes", 2, "Notes", (_block("notes", 0, "Footnote.", kind=BlockType.FOOTNOTE),))
    ch2 = _section("ch2", 3, "Chapter 2", (_block("ch2", 0, "Second chapter text."),))

    # Only 1 content chapter (+ front matter + notes-only) -> no `previously`.
    single = build_book_layout(_inputs(
        _document((front, ch1, notes)),
        analyses=(
            _analysis("a-front", front.id, chapter_summary="Оглавление."),
            _analysis("a-ch1", ch1.id, chapter_summary="Первая глава."),
            _analysis("a-notes", notes.id, chapter_summary="Примечания."),
        ),
    ))
    assert "previously" not in single.features.sections
    assert "что было раньше" not in "\n".join(single.legend)

    # 2 content chapters, but only the LAST content chapter has a non-empty summary -> no `previously`.
    only_last_summary = build_book_layout(_inputs(
        _document((ch1, ch2)),
        analyses=(
            _analysis("a-ch1", ch1.id, chapter_summary="   "),
            _analysis("a-ch2", ch2.id, chapter_summary="Итог последней главы."),
        ),
    ))
    assert "previously" not in only_last_summary.features.sections
    assert "что было раньше" not in "\n".join(only_last_summary.legend)

    # 2 content chapters, first (non-last) content chapter has a non-empty summary -> `previously` set.
    multi = build_book_layout(_inputs(
        _document((front, ch1, notes, ch2)),
        analyses=(
            _analysis("a-ch1", ch1.id, chapter_summary="Гарри получает письмо."),
            _analysis("a-ch2", ch2.id, chapter_summary=""),
        ),
    ))
    assert "previously" in multi.features.sections
    assert "who_is_who" not in multi.features.sections
    assert "review" not in multi.features.sections
    assert "«Previously in…» — короткое напоминание на языке оригинала перед главой" in "\n".join(
        multi.legend
    )


def test_book_layout_three_stage_vocabulary_deduplication_and_11_grammar_caps() -> None:
    """3-stage book-wide glossary deduplication and 11 grammar pattern caps work without mutating results."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    # Build 7 content chapters with spacing blocks so we can control both 20-block window and chapter gaps.
    ch1_blocks = [
        _block("c1", 0, "He wore a heavy cloak."),
        _block("c1", 1, "The cloak swirled near a lantern."),
        _block("c1", 2, "Another cloak hung nearby."),
    ]
    # Add 22 filler blocks in ch1 so block index jumps > 20 before ch2.
    ch1_blocks.extend(_block("c1", idx, f"Filler sentence {idx}.") for idx in range(3, 25))
    ch2_blocks = [
        _block("c2", 0, "He grabbed the cloak in the hall."),
        _block("c2", 1, "She saw the cloak on the chair."),
    ]
    ch2_blocks.extend(_block("c2", idx, f"Filler c2 {idx}.") for idx in range(2, 24))
    ch3_blocks = [
        _block("c3", 0, "The cloak fluttered in the wind."),
    ]
    ch3_blocks.extend(_block("c3", idx, f"Filler c3 {idx}.") for idx in range(1, 23))
    ch4_blocks = [
        _block("c4", 0, "A cloak and a wand lay there."),
        _block("c4", 1, "Only the cloak remained."),
    ]
    ch5_blocks = [_block("c5", 0, "Quiet chapter five.")]
    ch6_blocks = [_block("c6", 0, "Quiet chapter six.")]
    ch7_blocks = [_block("c7", 0, "Quiet chapter seven.")]
    ch8_blocks = [_block("c8", 0, "The cloak appeared again after a long break.")]

    # Attach grammar language notes across chapters 1, 2, 3, 5, 7 to test closed regex keys
    # had_better and would_rather each appear once.
    grammar_cases = (
        ("used_to", "used to live", "Конструкция used to обозначает привычку в прошлом."),
        ("had_better", "had better leave", "Конструкция had better: лучше бы уйти."),
        ("cant_help_ing", "couldn't help smiling", "Конструкция couldn't help + -ing: не мог не улыбнуться."),
        ("would_rather", "would rather stay", "Конструкция would rather: предпочёл бы остаться."),
        ("modal_perfect", "must have been", "Модальный глагол must have + V3: наверняка был."),
        ("past_perfect", "had already left", "Past Perfect: действие случилось раньше в прошлом."),
        ("wish_past", "I wish I were", "После wish используется прошедшее время were."),
        ("passive_infinitive", "to be seen", "Пассивный инфинитив to be + V3: быть увиденным."),
        ("double_negative", "didn't know nothing", "Двойное отрицание в просторечной речи."),
        ("preposition_stranding", "talking to", "Предлог в конце вопроса (preposition stranding)."),
    )

    grammar_blocks: dict[tuple[int, str], DocumentBlock] = {}
    extra_sections: dict[int, list[DocumentBlock]] = {1: ch1_blocks, 2: ch2_blocks, 3: ch3_blocks, 4: ch4_blocks, 5: ch5_blocks, 6: ch6_blocks, 7: ch7_blocks, 8: ch8_blocks}
    results: dict[str, BlockProcessingResult] = {}

    # Vocabulary hints for `cloak`:
    cloak_hint_1 = GlossaryHint("cloak", "плащ", "Длинная накидка с капюшоном.")
    lantern_hint = GlossaryHint("lantern", "фонарь", "Переносной фонарь.")
    cloak_hint_2_tr = GlossaryHint("cloak", "плащ", "Повтор в переведённом блоке.")
    cloak_hint_2_gl = GlossaryHint("cloak", "плащ", "Пояснение должно исчезнуть при 2-3-м появлении.")
    cloak_hint_3_gl = GlossaryHint("cloak", "плащ", "Пояснение при 3-м появлении.")
    cloak_hint_4_with_other = GlossaryHint("cloak", "плащ", "4-е появление с другой подсказкой.")
    wand_hint = GlossaryHint("wand", "палочка", "Волшебная палочка.")
    cloak_hint_4_sole = GlossaryHint("cloak", "плащ", "Единственная подсказка в GLOSSARY_ONLY.")
    cloak_hint_reset = GlossaryHint("cloak", "плащ", "Возвращение после перерыва > 3 глав.")

    # Attach HelpEvidence on c2_blocks[1] (stripped hint) to verify artifact_key preservation through book.py.
    c2_gl_block = ch2_blocks[1]
    c2_diff = _difficulty(c2_gl_block, "cloak", "vocabulary", "d-cloak-c2")
    c2_plan = _plan(c2_diff)
    c2_hint_key = artifact_key(
        "glossary_hint.note",
        c2_gl_block.id,
        {"original": cloak_hint_2_gl.original, "translation": cloak_hint_2_gl.translation, "note": cloak_hint_2_gl.note},
    )

    # c1[0]: 1st appearance of cloak -> FULL
    results[ch1_blocks[0].id] = BlockProcessingResult(
        ch1_blocks[0].id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_hint_1,),
    )
    # c1[1]: within 20 blocks, GLOSSARY_ONLY with another hint -> cloak suppressed, lantern kept
    results[ch1_blocks[1].id] = BlockProcessingResult(
        ch1_blocks[1].id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_hint_1, lantern_hint),
    )
    # c1[2]: within 20 blocks, GLOSSARY_ONLY with ONLY cloak -> MUST keep >= 1 compact hint!
    results[ch1_blocks[2].id] = BlockProcessingResult(
        ch1_blocks[2].id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_hint_1,),
    )
    # c2[0]: > 20 blocks later, 2nd appearance in TRANSLATE -> suppressed!
    results[ch2_blocks[0].id] = BlockProcessingResult(
        ch2_blocks[0].id,
        BlockTreatment.TRANSLATE,
        translated_text="Он схватил плащ в прихожей.",
        glossary_hints=(cloak_hint_2_tr,),
    )
    # c2[1]: > 20 blocks from last shown (c1[2]), 3rd appearance in GLOSSARY_ONLY -> stripped (translation only, artifact_key kept!)
    results[c2_gl_block.id] = BlockProcessingResult(
        c2_gl_block.id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_hint_2_gl,),
        content_evidence=ContentEvidence(
            c2_plan.sha256,
            (
                HelpEvidence(
                    c2_diff.id,
                    c2_diff.required_points[0].id,
                    "glossary_hint.note",
                    c2_gl_block.id,
                    c2_hint_key,
                    cloak_hint_2_gl.note or "",
                ),
            ),
        ),
    )
    # c3[0]: > 20 blocks later, 4th appearance (last shown c2, gap=1 <= 3) in TRANSLATE -> suppressed!
    results[ch3_blocks[0].id] = BlockProcessingResult(
        ch3_blocks[0].id,
        BlockTreatment.TRANSLATE,
        translated_text="Плащ развевался на ветру.",
        glossary_hints=(cloak_hint_3_gl,),
    )
    # c4[0]: 4th+ appearance (last shown c2, gap=2 <= 3) in GLOSSARY_ONLY with another hint -> cloak suppressed, wand kept
    results[ch4_blocks[0].id] = BlockProcessingResult(
        ch4_blocks[0].id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_hint_4_with_other, wand_hint),
    )
    # c4[1]: 4th+ appearance in GLOSSARY_ONLY with ONLY cloak -> fallback keeps >= 1 compact hint!
    results[ch4_blocks[1].id] = BlockProcessingResult(
        ch4_blocks[1].id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_hint_4_sole,),
    )
    # c8[0]: after > 3 chapters gap (8 - 4 = 4 > 3) -> reset, shown FULL again!
    results[ch8_blocks[0].id] = BlockProcessingResult(
        ch8_blocks[0].id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_hint_reset,),
    )

    # Add grammar notes in chapters 1, 2, 3, 5, 7 (plus a duplicate in ch1 for used_to).
    for ch_num in (1, 2, 3, 5, 7):
        bucket = extra_sections[ch_num]
        for g_key, excerpt, explanation in grammar_cases:
            blk = _block(f"c{ch_num}", len(bucket), f"Sample {excerpt} text.")
            bucket.append(blk)
            grammar_blocks[(ch_num, g_key)] = blk
            results[blk.id] = BlockProcessingResult(
                blk.id,
                BlockTreatment.READ_AS_IS,
                language_notes=(LanguageNote(f"ln-{ch_num}-{g_key}", blk.id, excerpt, explanation),),
            )
    # Add an extra same-chapter used_to in ch1 to verify same-chapter suppression (gap 0 < 2).
    same_ch_used_to = _block("c1", len(ch1_blocks), "He used to walk.")
    ch1_blocks.append(same_ch_used_to)
    results[same_ch_used_to.id] = BlockProcessingResult(
        same_ch_used_to.id,
        BlockTreatment.READ_AS_IS,
        language_notes=(LanguageNote("ln-c1-used-dup", same_ch_used_to.id, "used to walk", "Конструкция used to — привычка."),),
    )

    sections = tuple(
        _section(f"c{n}", n - 1, f"Chapter {n}", extra_sections[n])
        for n in range(1, 9)
    )
    analyses = (_analysis("a-c2", "c2", plan=c2_plan),)
    layout = build_book_layout(_inputs(_document(sections), results, analyses))

    # --- Vocabulary assertions ---
    # c1[0]: 1st appearance -> full translation + note
    assert [(n.term, n.body) for n in _notes(layout, ch1_blocks[0].id)] == [
        ("cloak", ("плащ", "Длинная накидка с капюшоном.")),
    ]
    # c1[1]: within 20 blocks -> cloak suppressed, lantern kept full
    assert [(n.term, n.body) for n in _notes(layout, ch1_blocks[1].id)] == [
        ("lantern", ("фонарь", "Переносной фонарь.")),
    ]
    # c1[2]: within 20 blocks, sole hint in untranslated GLOSSARY_ONLY -> rescued as compact (translation only)
    assert [(n.term, n.body) for n in _notes(layout, ch1_blocks[2].id)] == [
        ("cloak", ("плащ",)),
    ]
    # c2[0]: 2nd appearance in TRANSLATE -> suppressed
    assert _notes(layout, ch2_blocks[0].id) == ()
    # c2[1]: 3rd appearance in GLOSSARY_ONLY -> stripped note, preserved artifact_key -> difficulty_kinds=("vocabulary",)
    c2_notes = _notes(layout, c2_gl_block.id)
    assert [(n.term, n.body, n.difficulty_kinds) for n in c2_notes] == [
        ("cloak", ("плащ",), ("vocabulary",)),
    ]
    # c3[0]: 4th appearance in TRANSLATE (gap <= 3) -> suppressed
    assert _notes(layout, ch3_blocks[0].id) == ()
    # c4[0]: 4th+ in GLOSSARY_ONLY with wand -> cloak suppressed, wand kept
    assert [(n.term, n.body) for n in _notes(layout, ch4_blocks[0].id)] == [
        ("wand", ("палочка", "Волшебная палочка.")),
    ]
    # c4[1]: 4th+ in GLOSSARY_ONLY with ONLY cloak -> fallback keeps compact translation
    assert [(n.term, n.body) for n in _notes(layout, ch4_blocks[1].id)] == [
        ("cloak", ("плащ",)),
    ]
    # c8[0]: gap 8 - 4 = 4 > 3 chapters -> reset, shown full again!
    assert [(n.term, n.body) for n in _notes(layout, ch8_blocks[0].id)] == [
        ("cloak", ("плащ", "Возвращение после перерыва > 3 глав.")),
    ]
    # Stored results are never mutated.
    assert results[c2_gl_block.id].glossary_hints == (cloak_hint_2_gl,)
    assert results[ch2_blocks[0].id].glossary_hints == (cloak_hint_2_tr,)

    # --- Grammar keys assertions ---
    # Same-chapter duplicate of used_to is suppressed.
    assert _notes(layout, same_ch_used_to.id) == ()
    # Cap-2 keys (used_to, cant_help_ing): min gap 2 ->
    # shown in ch1 (1), suppressed ch2, shown ch3 (2), suppressed ch5 & ch7.
    for g_key, _, _ in grammar_cases[:4]:
        assert len(_notes(layout, grammar_blocks[(1, g_key)].id)) == 1, g_key
        assert len(_notes(layout, grammar_blocks[(2, g_key)].id)) == 0, g_key
        assert len(_notes(layout, grammar_blocks[(3, g_key)].id)) == int(g_key in {"used_to", "cant_help_ing"}), g_key
        assert len(_notes(layout, grammar_blocks[(5, g_key)].id)) == 0, g_key
        assert len(_notes(layout, grammar_blocks[(7, g_key)].id)) == 0, g_key
    # Cap-3 keys (unified modal_perfect and remaining 5 keys): min gap 2 ->
    # shown in ch1 (1), suppressed ch2 (gap 1), shown ch3 (2), shown ch5 (3), suppressed ch7 (cap 3).
    for g_key, _, _ in grammar_cases[4:]:
        assert len(_notes(layout, grammar_blocks[(1, g_key)].id)) == 1, g_key
        assert len(_notes(layout, grammar_blocks[(2, g_key)].id)) == 0, g_key
        assert len(_notes(layout, grammar_blocks[(3, g_key)].id)) == 1, g_key
        assert len(_notes(layout, grammar_blocks[(5, g_key)].id)) == 1, g_key
        assert len(_notes(layout, grammar_blocks[(7, g_key)].id)) == 0, g_key


def test_book_layout_keeps_first_two_speech_style_and_unique_idioms() -> None:
    """First 2 speech_style notes in speaker's first scene/chapter stay, plus unique dialect lexemes later."""
    from linguary.domain.content_plan import Scene

    b1 = _block("one", 0, "‘Yeh’re a wizard,’ Hagrid said.")
    b2 = _block("one", 1, "‘Yeh’ll see,’ Hagrid said.")
    b3 = _block("one", 2, "‘Yeh’d better hurry,’ Hagrid said.")
    b4 = _block("one", 3, "‘Gallopin’ Gorgons!’ Hagrid cried.")
    b5 = _block("two", 0, "‘Yeh know what I mean,’ Hagrid said.")
    b6 = _block("two", 1, "‘Codswallop!’ Hagrid barked.")
    b7 = _block("three", 0, "‘Codswallop again!’ Hagrid laughed.")

    d1 = _difficulty(b1, "Yeh’re", "speech_style", "d-s1")
    d2 = _difficulty(b2, "Yeh’ll", "speech_style", "d-s2")
    d3 = _difficulty(b3, "Yeh’d", "speech_style", "d-s3")
    d4 = _difficulty(b4, "Gallopin’ Gorgons", "speech_style", "d-s4")
    d5 = _difficulty(b5, "Yeh", "speech_style", "d-s5")
    d6 = _difficulty(b6, "Codswallop", "speech_style", "d-s6")
    d7 = _difficulty(b7, "Codswallop", "speech_style", "d-s7")

    p1 = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(d1, d2, d3, d4),
        context_facts=(
            _fact("f1", b1, b1.text, "Hagrid", "explicit"),
            _fact("f2", b2, b2.text, "Hagrid", "explicit"),
            _fact("f3", b3, b3.text, "Hagrid", "explicit"),
            _fact("f4", b4, b4.text, "Hagrid", "explicit"),
        ),
        scenes=(
            Scene("sc-1", 0, b1.id, b4.id, "Hagrid arrives at the hut."),
        ),
    )
    p2 = _plan(
        d5,
        d6,
        facts=(
            _fact("f5", b5, b5.text, "Hagrid", "explicit"),
            _fact("f6", b6, b6.text, "Hagrid", "explicit"),
        ),
    )
    p3 = _plan(d7, facts=(_fact("f7", b7, b7.text, "Hagrid", "explicit"),))

    s1 = _section("one", 0, "Chapter 1", (b1, b2, b3, b4))
    s2 = _section("two", 1, "Chapter 2", (b5, b6))
    s3 = _section("three", 2, "Chapter 3", (b7,))

    results = {
        blk.id: BlockProcessingResult(
            blk.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(diff, f"пояснение {diff.id}", "russian_explanation"),),
        )
        for blk, diff in ((b1, d1), (b2, d2), (b3, d3), (b4, d4), (b5, d5), (b6, d6), (b7, d7))
    }

    layout = build_book_layout(
        _inputs(
            _document((s1, s2, s3)),
            results,
            (
                _analysis("a1", s1.id, plan=p1),
                _analysis("a2", s2.id, plan=p2),
                _analysis("a3", s3.id, plan=p3),
            ),
        )
    )

    # First 1 in Hagrid's first scene stays (`_SPEECH_STYLE_FIRST_SCENE_KEEP = 1`).
    assert _labels(layout, b1.id) == ("Речь персонажа.",)
    # 2nd and 3rd in first scene repeat `yeh` -> dropped!
    assert _notes(layout, b2.id) == ()
    assert _notes(layout, b3.id) == ()
    # 4th in first scene has unique dialect idiom (`Gallopin' Gorgons`) -> kept (#2, hits `_SPEECH_STYLE_BOOK_CAP = 2`).
    assert _labels(layout, b4.id) == ("Речь персонажа.",)
    # Chapter 2 & 3: both repeated `Yeh` and later `Codswallop` are dropped after `_SPEECH_STYLE_BOOK_CAP = 2`.
    assert _notes(layout, b5.id) == ()
    assert _notes(layout, b6.id) == ()
    assert _notes(layout, b7.id) == ()


def test_vocab_dedup_no_translate_flip_or_double_count_and_mixed_segment_preserved() -> None:
    """Covers review findings 1, 2, and 3:
    1) Suppressed TRANSLATE never flips to full on the next block and adjacent TRANSLATE
       blocks do not double-count occurrences to starve a following GLOSSARY_ONLY block.
    2) Mixed TRANSLATE + GLOSSARY_ONLY blocks strip (not suppress) 2nd-3rd hints on the
       untranslated segment and rescue >= 1 hint on the untranslated segment inside windows.
    3) Russian preposition_stranding phrasing naming the preposition (e.g. «to», about, (with))
       is matched and capped without requiring the English label.
    """
    from linguary.domain import LanguageNote

    # --- Scenario 1a & 1b: adjacent TRANSLATE blocks + Ch1 -> Ch2 -> Ch5 reset ---
    c1_blocks = [_block("c1", 0, "He grabbed the cloak and the lantern.")]
    c1_blocks.extend(_block("c1", i, f"Filler c1 {i}.") for i in range(1, 23))

    c2_tr_1 = _block("c2", 0, "The cloak billowed.")
    c2_tr_2 = _block("c2", 1, "Another cloak passed.")
    c2_gl_after = _block("c2", 2, "A cloak lay near a wand.")
    c2_tr_lantern = _block("c2", 3, "The lantern flickered.")
    c2_blocks = [c2_tr_1, c2_tr_2, c2_gl_after, c2_tr_lantern]
    c2_blocks.extend(_block("c2", i, f"Filler c2 {i}.") for i in range(4, 26))

    # Mixed segment block in ch3: segment 0 = TRANSLATE ("He opened the goblet."),
    # segment 1 = GLOSSARY_ONLY (" The lantern glowed.")
    mixed_text_1 = "He opened the goblet. The lantern glowed."
    cut_1 = mixed_text_1.index(" The lantern")
    c3_mixed_strip = _block(
        "c3",
        0,
        mixed_text_1,
        segments=(
            BlockSegment(0, cut_1, 0),
            BlockSegment(cut_1, len(mixed_text_1), 1),
        ),
    )
    c3_spacer = _block("c3", 1, "A quiet pause in the hall.")
    # Mixed block within 20-block window after c3_mixed_strip (distance 2, non-adjacent):
    # segment 0 = TRANSLATE with brand-new hint "quill", segment 1 = GLOSSARY_ONLY with "lantern" (within window!)
    mixed_text_2 = "He held a quill. The lantern shone."
    cut_2 = mixed_text_2.index(" The lantern")
    c3_mixed_rescue = _block(
        "c3",
        2,
        mixed_text_2,
        segments=(
            BlockSegment(0, cut_2, 0),
            BlockSegment(cut_2, len(mixed_text_2), 1),
        ),
    )
    c3_blocks = [c3_mixed_strip, c3_spacer, c3_mixed_rescue]

    c4_blocks = [_block("c4", 0, "Quiet chapter four.")]

    # Ch 5: "cauldron" was shown in Ch 1 (count=1), suppressed in Ch 2 (count=2),
    # and now appears in two adjacent TRANSLATE blocks in Ch 5 (gap 5 - 1 = 4 > 3),
    # followed by two GLOSSARY_ONLY blocks in Ch 5.
    # TRANSLATE blocks must NOT reintroduce; first GLOSSARY_ONLY reintroduces once cleanly
    # and the second GLOSSARY_ONLY block with another hint stays suppressed (no suppress->full flip!).
    c5_tr_1 = _block("c5", 0, "A cauldron gleamed.")
    c5_tr_2 = _block("c5", 1, "The cauldron fell.")
    c5_gl_1 = _block("c5", 2, "The cauldron bubbled.")
    c5_gl_2 = _block("c5", 3, "A cauldron and a goblet shone.")
    c5_blocks = [c5_tr_1, c5_tr_2, c5_gl_1, c5_gl_2]

    c6_blocks = [_block("c6", 0, "Quiet chapter six.")]
    c7_blocks = [_block("c7", 0, "Quiet chapter seven.")]

    # Add Ch 1 & Ch 2 goblet + cauldron blocks for Scenario 1a & 2.
    c1_goblet = _block("c1", len(c1_blocks), "He lifted a goblet and a cauldron.")
    c1_blocks.insert(1, c1_goblet)
    c2_goblet = _block("c2", len(c2_blocks), "She took the goblet and the cauldron.")
    c2_blocks.insert(4, c2_goblet)

    # Russian preposition_stranding notes without English label across chapters 1, 2, 3, 5, 7.
    prep_samples = (
        (1, c1_blocks, "talking to", "Предлог «to» стоит в конце вопроса."),
        (2, c2_blocks, "thinking about", "Предлог about вынесен в конец предложения."),
        (3, c3_blocks, "playing with", "Предлог (with) остаётся в конце."),
        (5, c5_blocks, "looking for", "Предлог for обычно ставится в конце вопроса."),
        (7, c7_blocks, "staring at", "Предлог «at» стоит в конце фразы."),
    )
    prep_blocks: dict[int, DocumentBlock] = {}
    results: dict[str, BlockProcessingResult] = {}

    for ch_num, bucket, excerpt, note_text in prep_samples:
        blk = _block(f"c{ch_num}", len(bucket), f"Who is she {excerpt}?")
        bucket.append(blk)
        prep_blocks[ch_num] = blk
        results[blk.id] = BlockProcessingResult(
            blk.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote(f"ln-prep-{ch_num}", blk.id, excerpt, note_text),),
        )

    cloak_h = GlossaryHint("cloak", "плащ", "Длинная накидка.")
    lantern_h = GlossaryHint("lantern", "фонарь", "Переносной фонарь.")
    wand_h = GlossaryHint("wand", "палочка", "Волшебная палочка.")
    goblet_h = GlossaryHint("goblet", "кубок", "Большая чаша.")
    cauldron_h = GlossaryHint("cauldron", "котёл", "Большой металлический котёл.")
    quill_h = GlossaryHint("quill", "перо", "Писчее перо.")

    results[c1_blocks[0].id] = BlockProcessingResult(
        c1_blocks[0].id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_h, lantern_h),
    )
    results[c1_goblet.id] = BlockProcessingResult(
        c1_goblet.id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(goblet_h, cauldron_h),
    )
    # Adjacent TRANSLATE blocks in Ch 2 for cloak: must NOT double-count!
    results[c2_tr_1.id] = BlockProcessingResult(
        c2_tr_1.id,
        BlockTreatment.TRANSLATE,
        translated_text="Плащ развевался.",
        glossary_hints=(cloak_h,),
    )
    results[c2_tr_2.id] = BlockProcessingResult(
        c2_tr_2.id,
        BlockTreatment.TRANSLATE,
        translated_text="Другой плащ мелькнул.",
        glossary_hints=(cloak_h,),
    )
    # Following GLOSSARY_ONLY block with wand + cloak: cloak is 3rd (not 4th!), so shown stripped!
    results[c2_gl_after.id] = BlockProcessingResult(
        c2_gl_after.id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cloak_h, wand_h),
    )
    results[c2_tr_lantern.id] = BlockProcessingResult(
        c2_tr_lantern.id,
        BlockTreatment.TRANSLATE,
        translated_text="Фонарь мигнул.",
        glossary_hints=(lantern_h,),
    )
    results[c2_goblet.id] = BlockProcessingResult(
        c2_goblet.id,
        BlockTreatment.TRANSLATE,
        translated_text="Она взяла кубок и котёл.",
        glossary_hints=(goblet_h, cauldron_h),
    )
    # Mixed block 1: segment 0 TRANSLATE ("goblet" -> 3rd occurrence in TRANSLATE -> suppressed),
    # segment 1 GLOSSARY_ONLY ("lantern" -> 3rd occurrence in GLOSSARY_ONLY -> stripped!).
    results[c3_mixed_strip.id] = BlockProcessingResult(
        c3_mixed_strip.id,
        BlockTreatment.TRANSLATE,
        translated_text="Он открыл кубок.",
        glossary_hints=(goblet_h, lantern_h),
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
        segment_translations=("Он открыл кубок.", None),
    )
    # Mixed block 2 (within 20-block window of lantern):
    # segment 0 TRANSLATE ("quill" -> 1st, shown), segment 1 GLOSSARY_ONLY ("lantern" -> rescued compact!).
    results[c3_mixed_rescue.id] = BlockProcessingResult(
        c3_mixed_rescue.id,
        BlockTreatment.TRANSLATE,
        translated_text="Он держал перо.",
        glossary_hints=(quill_h, lantern_h),
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
        segment_translations=("Он держал перо.", None),
    )
    # Scenario 1a in Ch 5: cauldron was shown in Ch 1 (count=1), suppressed in Ch 2 (count=2), gap 5-1=4 > 3.
    # TRANSLATE blocks do not reintroduce; GLOSSARY_ONLY reintroduces once without suppress->full flip.
    results[c5_tr_1.id] = BlockProcessingResult(
        c5_tr_1.id,
        BlockTreatment.TRANSLATE,
        translated_text="Котёл сверкнул.",
        glossary_hints=(cauldron_h,),
    )
    results[c5_tr_2.id] = BlockProcessingResult(
        c5_tr_2.id,
        BlockTreatment.TRANSLATE,
        translated_text="Котёл упал.",
        glossary_hints=(cauldron_h,),
    )
    results[c5_gl_1.id] = BlockProcessingResult(
        c5_gl_1.id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cauldron_h,),
    )
    results[c5_gl_2.id] = BlockProcessingResult(
        c5_gl_2.id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(cauldron_h, goblet_h),
    )

    sections = (
        _section("c1", 0, "Chapter 1", c1_blocks),
        _section("c2", 1, "Chapter 2", c2_blocks),
        _section("c3", 2, "Chapter 3", c3_blocks),
        _section("c4", 3, "Chapter 4", c4_blocks),
        _section("c5", 4, "Chapter 5", c5_blocks),
        _section("c6", 5, "Chapter 6", c6_blocks),
        _section("c7", 6, "Chapter 7", c7_blocks),
    )
    layout = build_book_layout(_inputs(_document(sections), results))

    # Finding 1b: adjacent TRANSLATE blocks did not double-count; c2_gl_after keeps stripped cloak + full wand.
    assert _notes(layout, c2_tr_1.id) == ()
    assert _notes(layout, c2_tr_2.id) == ()
    assert [(n.term, n.body) for n in _notes(layout, c2_gl_after.id)] == [
        ("cloak", ("плащ",)),
        ("wand", ("палочка", "Волшебная палочка.")),
    ]

    # Finding 1a: Ch 5 TRANSLATE blocks do NOT reintroduce cauldron; Ch 5 GLOSSARY_ONLY
    # reintroduces cauldron once cleanly and does not flip suppress->full on the next block.
    assert _notes(layout, c5_tr_1.id) == ()
    assert _notes(layout, c5_tr_2.id) == ()
    assert [(n.term, n.body) for n in _notes(layout, c5_gl_1.id)] == [
        ("cauldron", ("котёл", "Большой металлический котёл.")),
    ]
    assert [n.term for n in _notes(layout, c5_gl_2.id)] == ["goblet"]

    # Finding 2: Mixed-segment blocks preserve hints on untranslated GLOSSARY_ONLY segments.
    assert [(n.term, n.body) for n in _notes(layout, c3_mixed_strip.id)] == [
        ("lantern", ("фонарь",)),
    ]
    assert [(n.term, n.body) for n in _notes(layout, c3_mixed_rescue.id)] == [
        ("quill", ("перо", "Писчее перо.")),
        ("lantern", ("фонарь",)),
    ]

    # Finding 3: Russian preposition_stranding notes naming the preposition are capped (cap 3, gap >= 2).
    assert len(_notes(layout, prep_blocks[1].id)) == 1
    assert len(_notes(layout, prep_blocks[2].id)) == 0
    assert len(_notes(layout, prep_blocks[3].id)) == 1
    assert len(_notes(layout, prep_blocks[5].id)) == 1
    assert len(_notes(layout, prep_blocks[7].id)) == 0


def test_gringotts_paragraph_stanza_sets_lines_and_has_poems() -> None:
    """Implicit enjambed verse stanza in PARAGRAPH blocks sets `unit.lines=True` and `has_poems=True`."""
    intro = _block("c1", 0, "Words were carved beside the doors:")
    stanza = (
        _block("c1", 1, "Enter, stranger, but take heed"),
        _block("c1", 2, "Of what awaits the sin of greed,"),
        _block("c1", 3, "For those who take, but do not earn,"),
        _block("c1", 4, "Must pay most dearly in their turn."),
    )
    outro = _block("c1", 5, "Harry looked up at the doors.")
    section = _section("c1", 0, "Chapter 1", (intro, *stanza, outro))
    results = {
        b.id: BlockProcessingResult(b.id, BlockTreatment.TRANSLATE, translated_text=f"Перевод {i}.")
        for i, b in enumerate(stanza, start=1)
    }
    layout = build_book_layout(_inputs(_document((section,)), results, reader_level="a2"))
    units = layout.chapters[section.id].units

    assert units[intro.id][0].lines is False
    assert all(units[b.id][0].lines is True for b in stanza)
    assert units[outro.id][0].lines is False
    assert layout.features.has_poems is True


def test_fades_translation_threshold_by_content_word_count() -> None:
    """`fades_translation` is True only for A2 without english_help, >= 2 content chapters, and >= 25_000 words before last."""
    ten_words = "word " * 10
    big_block_15k = "word " * 15_000
    big_block_10k = "word " * 10_000
    block_9999 = "word " * 9_999

    def _build(
        sections: tuple[DocumentSection, ...],
        *,
        reader_level: str | None = "a2",
        english_help: bool = False,
    ) -> BookLayout:
        first_block = sections[0].ordered_blocks[0]
        results = {
            first_block.id: BlockProcessingResult(
                first_block.id, BlockTreatment.TRANSLATE, translated_text="слово"
            )
        }
        return build_book_layout(
            _inputs(
                _document(sections),
                results,
                reader_level=reader_level,
                english_help=english_help,
            )
        )

    # 1 content chapter with >= 25_000 words -> False
    single_ch = _section("ch1", 0, "Chapter 1", (_block("ch1", 0, big_block_15k + big_block_10k),))
    assert _build((single_ch,)).features.fades_translation is False

    # 2 content chapters: 24_999 words before last -> False
    ch1_under = _section("ch1", 0, "Chapter 1", (_block("ch1", 0, big_block_15k + block_9999),))
    ch2_tail = _section("ch2", 1, "Chapter 2", (_block("ch2", 0, ten_words),))
    assert _build((ch1_under, ch2_tail)).features.fades_translation is False

    # Front matter + notes-only words do NOT count toward the 25_000 threshold
    front = _section("front", 0, "Title", (_block("front", 0, big_block_15k + big_block_15k),))
    ch1_small = _section("ch1", 1, "Chapter 1", (_block("ch1", 0, ten_words),))
    notes = _section(
        "notes",
        2,
        "Notes",
        (_block("notes", 0, big_block_15k, kind=BlockType.FOOTNOTE),),
    )
    ch2_small = _section("ch2", 3, "Chapter 2", (_block("ch2", 0, ten_words),))
    assert _build((front, ch1_small, notes, ch2_small)).features.fades_translation is False

    # Exactly 25_000 words across ch1 + ch2 before ch3 (last) -> True when translation fades
    ch1_15k = _section("ch1", 0, "Chapter 1", (_block("ch1", 0, big_block_15k),))
    ch2_10k = _section("ch2", 1, "Chapter 2", (_block("ch2", 0, big_block_10k),))
    ch3_last = _section("ch3", 2, "Chapter 3", (_block("ch3", 0, ten_words),))
    assert _build((ch1_15k, ch2_10k, ch3_last)).features.fades_translation is True
    assert _build((ch1_15k, ch2_10k, ch3_last), reader_level="b2").features.fades_translation is False
    assert _build((ch1_15k, ch2_10k, ch3_last), english_help=True).features.fades_translation is False

    # Uniform 100% translation across early and late chapters -> False (honest legend!)
    uniform_results = {
        sec.ordered_blocks[0].id: BlockProcessingResult(
            sec.ordered_blocks[0].id, BlockTreatment.TRANSLATE, translated_text="слово"
        )
        for sec in (ch1_15k, ch2_10k, ch3_last)
    }
    uniform_layout = build_book_layout(
        _inputs(_document((ch1_15k, ch2_10k, ch3_last)), uniform_results, reader_level="a2")
    )
    assert uniform_layout.features.fades_translation is False


def test_wp6_strip_duplicate_kind_label_dangling_dash_and_unified_modal_perfect() -> None:
    """WP6: strips duplicated KIND_LABELS prefix, converts trailing dangling dash to ellipsis, and unifies modal_perfect."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    b_speech = _block("c1", 0, "‘Yeh’re a wizard, Harry.’")
    b_dash = _block("c1", 1, "‘Wait, I was going to—’")
    b_modal_1 = _block("c1", 2, "He must have known about the stone.")
    b_modal_2 = _block("c1", 3, "She could have told him earlier.")
    d_speech = _difficulty(b_speech, "Yeh’re", "speech_style", "d-speech")
    plan = _plan(d_speech)
    ln_speech = LanguageNote(
        "ln-speech",
        b_speech.id,
        "Yeh’re",
        "Речь персонажа: разговорное сокращение от «you are».",
    )
    ev = ContentEvidence(
        plan.sha256,
        (
            HelpEvidence(
                d_speech.id,
                d_speech.required_points[0].id,
                "language_note.note",
                b_speech.id,
                artifact_key(
                    "language_note.note",
                    b_speech.id,
                    {
                        "original_excerpt": ln_speech.original_excerpt,
                        "note": ln_speech.note,
                        "translated_excerpt": ln_speech.translated_excerpt,
                    },
                ),
                ln_speech.note,
            ),
        ),
    )
    results = {
        b_speech.id: BlockProcessingResult(
            b_speech.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(ln_speech,),
            content_evidence=ev,
        ),
        b_dash.id: BlockProcessingResult(
            b_dash.id,
            BlockTreatment.TRANSLATE,
            translated_text="— Подожди, я хотел сказать —",
        ),
        b_modal_1.id: BlockProcessingResult(
            b_modal_1.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(
                LanguageNote("ln-m1", b_modal_1.id, "must have known", "must have + V3: наверняка знал."),
            ),
        ),
        b_modal_2.id: BlockProcessingResult(
            b_modal_2.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(
                LanguageNote("ln-m2", b_modal_2.id, "could have told", "could have + V3: могла бы сказать."),
            ),
        ),
    }
    sec = _section("c1", 0, "Chapter 1", (b_speech, b_dash, b_modal_1, b_modal_2))
    layout = build_book_layout(
        _inputs(_document((sec,)), results, (_analysis("a1", "c1", plan=plan),), reader_level="a2")
    )

    speech_note = _notes(layout, b_speech.id)[0]
    assert speech_note.labels == ("Речь персонажа.",)
    assert speech_note.body == ("Разговорное сокращение от «you are».",)

    dash_unit = layout.chapters[sec.id].units[b_dash.id][0]
    assert dash_unit.translation == "— Подожди, я хотел сказать…"

    # Unified modal_perfect: second modal perfect in the same chapter is suppressed.
    assert len(_notes(layout, b_modal_1.id)) == 1
    assert _notes(layout, b_modal_2.id) == ()


def test_a2_dedup_filters_trivial_a1_hints_per_segment_with_fallbacks_and_protections() -> None:
    """A1 hint filtering inside `_deduplicate_glossary_hints` for `reader_level == 'a2'`."""
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    def _hint_ev(diff: Difficulty, block_id: str, hint: GlossaryHint) -> HelpEvidence:
        key = artifact_key(
            "glossary_hint.translation",
            block_id,
            {"original": hint.original, "translation": hint.translation, "note": hint.note},
        )
        return HelpEvidence(
            diff.id,
            diff.required_points[0].id,
            "glossary_hint.translation",
            block_id,
            key,
            hint.translation,
        )

    # 1. TRANSLATE block: unprotected A1 hints are suppressed and do NOT pollute history;
    #    non-empty `hint.note` and non-`vocabulary` difficulty kinds are protected.
    tr_block = _block(
        "c1",
        0,
        "He smiled at the hamburger while reading cold banana signs and odd park rules.",
    )
    # 2. GLOSSARY_ONLY block with A1 + B1 -> A1 dropped, B1 kept.
    gl_with_b1 = _block("c1", 1, "She smiled while holding the cloak.")
    gl_spacer_1 = _block("c1", 2, "The wind rattled the shutters.")
    # 3. GLOSSARY_ONLY block with A1 + repeated B1 (within 20 blocks, distance 2 -> rescued!) ->
    #    A1 dropped BEFORE history/rescue, repeated B1 rescued as compact!
    gl_rescue_b1 = _block("c1", 3, "He ate a hamburger under the cloak.")
    # 4. GLOSSARY_ONLY block with ONLY A1 hints -> keeps 1 fallback, drops extra.
    gl_only_a1 = _block("c1", 4, "He smiled at the hamburger.")
    gl_spacer_2 = _block("c1", 5, "A clock ticked softly.")
    # 5. Another GLOSSARY_ONLY block within 20 blocks (distance 2) with the same sole A1 hint ->
    #    still keeps 1 fallback via rescue.
    gl_only_a1_repeat = _block("c1", 6, "He smiled again.")
    # 6. Mixed block [TRANSLATE (B1 wand + A1 hamburger), GLOSSARY_ONLY (ONLY A1 danced + telescopes)]:
    #    TRANSLATE drops A1 & keeps B1 wand; GLOSSARY_ONLY segment keeps 1 A1 fallback (danced) and drops telescopes!
    mix_1_text = "He held a wand and ate a hamburger. She danced by telescopes."
    mix_1_cut = mix_1_text.index(" She danced")
    mix_1 = _block(
        "c1",
        7,
        mix_1_text,
        segments=(
            BlockSegment(0, mix_1_cut, 0),
            BlockSegment(mix_1_cut, len(mix_1_text), 1),
        ),
    )
    gl_spacer_3 = _block("c1", 8, "Footsteps echoed outside.")
    # 7. Mixed block [TRANSLATE (A1 airport), GLOSSARY_ONLY (A1 hamburger + repeated B1 wand -> rescued!)]:
    #    TRANSLATE drops airport; GLOSSARY_ONLY drops hamburger and rescues wand!
    mix_2_text = "They walked to the airport. The wand glowed."
    mix_2_cut = mix_2_text.index(" The wand")
    mix_2 = _block(
        "c1",
        9,
        mix_2_text,
        segments=(
            BlockSegment(0, mix_2_cut, 0),
            BlockSegment(mix_2_cut, len(mix_2_text), 1),
        ),
    )
    # 8. Mixed block with 2 GLOSSARY_ONLY segments:
    #    seg 0 GLOSSARY_ONLY (only A1 laughed) -> keeps laughed fallback;
    #    seg 1 TRANSLATE (A1 computer) -> drops computer;
    #    seg 2 GLOSSARY_ONLY (A1 hotel + B1 lantern) -> drops hotel, keeps lantern!
    mix_3_text = "She laughed. He used a computer. He saw a hotel lantern."
    mix_3_c1 = mix_3_text.index(" He used")
    mix_3_c2 = mix_3_text.index(" He saw")
    mix_3 = _block(
        "c1",
        10,
        mix_3_text,
        segments=(
            BlockSegment(0, mix_3_c1, 0),
            BlockSegment(mix_3_c1, mix_3_c2, 1),
            BlockSegment(mix_3_c2, len(mix_3_text), 2),
        ),
    )
    # 9. GLOSSARY_ONLY block verifying all 8 non-vocabulary difficulty kinds protect A1 hints,
    #    while `vocabulary` kind does NOT protect an A1 hint when a B1 hint exists.
    prot_block = _block(
        "c1",
        11,
        "A doctor, bank, park, film, music, sport, taxi, coffee, and telephone stood by a cauldron.",
    )
    # 10. Later GLOSSARY_ONLY block in ch2 (> 20 blocks later) with `hamburger`:
    #     verify `hamburger` was NEVER added to history by earlier filtered blocks -> shown full!
    filler_blocks = [_block("c1", idx, f"Filler {idx}.") for idx in range(12, 35)]
    ch2_block = _block("c2", 0, "A hamburger sat on a desk.")

    non_vocab_kinds = (
        ("doctor", "idiom"),
        ("bank", "false_friend"),
        ("park", "cultural_reference"),
        ("film", "wordplay"),
        ("music", "parody"),
        ("sport", "speech_style"),
        ("taxi", "grammar"),
        ("coffee", "semantic_relation"),
    )
    tr_cold_diff = _difficulty(tr_block, "cold", "wordplay", "d-tr-wordplay", help_kind="lexical_hint")
    tr_park_diff = _difficulty(tr_block, "park", "vocabulary", "d-tr-vocab", help_kind="lexical_hint")
    prot_diffs = tuple(
        _difficulty(prot_block, word, kind, f"d-prot-{kind}", help_kind="lexical_hint")
        for word, kind in non_vocab_kinds
    )
    prot_vocab_diff = _difficulty(
        prot_block, "telephone", "vocabulary", "d-prot-vocab", help_kind="lexical_hint"
    )
    plan = _plan(tr_cold_diff, tr_park_diff, *prot_diffs, prot_vocab_diff)

    tr_h_smile = GlossaryHint("smiled", "улыбнулся")
    tr_h_burger = GlossaryHint("hamburger", "гамбургер")
    tr_h_banana_note = GlossaryHint("banana", "банан", "Здесь: жаргонное прозвище.")
    tr_h_cold_wordplay = GlossaryHint("cold", "холодный")
    tr_h_park_vocab = GlossaryHint("park", "парк")

    prot_hints = tuple(GlossaryHint(word, f"пер-{word}") for word, _ in non_vocab_kinds)
    prot_tel_vocab = GlossaryHint("telephone", "телефон")
    prot_cauldron = GlossaryHint("cauldron", "котёл", "Большой котёл.")

    results = {
        tr_block.id: BlockProcessingResult(
            tr_block.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он улыбнулся гамбургеру.",
            glossary_hints=(
                tr_h_smile,
                tr_h_burger,
                tr_h_banana_note,
                tr_h_cold_wordplay,
                tr_h_park_vocab,
            ),
            content_evidence=ContentEvidence(
                plan.sha256,
                (
                    _hint_ev(tr_cold_diff, tr_block.id, tr_h_cold_wordplay),
                    _hint_ev(tr_park_diff, tr_block.id, tr_h_park_vocab),
                ),
            ),
        ),
        gl_with_b1.id: BlockProcessingResult(
            gl_with_b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("smiled", "улыбнулась"),
                GlossaryHint("cloak", "плащ", "Длинная накидка."),
            ),
        ),
        gl_rescue_b1.id: BlockProcessingResult(
            gl_rescue_b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("hamburger", "гамбургер"),
                GlossaryHint("cloak", "плащ", "Повтор плаща в окне."),
            ),
        ),
        gl_only_a1.id: BlockProcessingResult(
            gl_only_a1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("smiled", "улыбнулся"),
                GlossaryHint("hamburger", "гамбургер"),
            ),
        ),
        gl_only_a1_repeat.id: BlockProcessingResult(
            gl_only_a1_repeat.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("smiled", "улыбнулся"),),
        ),
        mix_1.id: BlockProcessingResult(
            mix_1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он держал палочку и ел гамбургер.",
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
            segment_translations=("Он держал палочку и ел гамбургер.", None),
            glossary_hints=(
                GlossaryHint("wand", "палочка", "Волшебная палочка."),
                GlossaryHint("hamburger", "гамбургер"),
                GlossaryHint("danced", "танцевала"),
                GlossaryHint("telescopes", "телескопы"),
            ),
        ),
        mix_2.id: BlockProcessingResult(
            mix_2.id,
            BlockTreatment.TRANSLATE,
            translated_text="Они пошли в аэропорт.",
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
            segment_translations=("Они пошли в аэропорт.", None),
            glossary_hints=(
                GlossaryHint("airport", "аэропорт"),
                GlossaryHint("hamburger", "гамбургер"),
                GlossaryHint("wand", "палочка", "Снова палочка."),
            ),
        ),
        mix_3.id: BlockProcessingResult(
            mix_3.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он пользовался компьютером.",
            segment_treatments=(
                BlockTreatment.GLOSSARY_ONLY,
                BlockTreatment.TRANSLATE,
                BlockTreatment.GLOSSARY_ONLY,
            ),
            segment_translations=(None, "Он пользовался компьютером.", None),
            glossary_hints=(
                GlossaryHint("laughed", "смеялась"),
                GlossaryHint("computer", "компьютер"),
                GlossaryHint("hotel", "отель"),
                GlossaryHint("lantern", "фонарь", "Переносной фонарь."),
            ),
        ),
        prot_block.id: BlockProcessingResult(
            prot_block.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(*prot_hints, prot_tel_vocab, prot_cauldron),
            content_evidence=ContentEvidence(
                plan.sha256,
                (
                    *(
                        _hint_ev(diff, prot_block.id, hint)
                        for diff, hint in zip(prot_diffs, prot_hints, strict=True)
                    ),
                    _hint_ev(prot_vocab_diff, prot_block.id, prot_tel_vocab),
                ),
            ),
        ),
        ch2_block.id: BlockProcessingResult(
            ch2_block.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("hamburger", "гамбургер", "Первое появление в истории."),),
        ),
    }

    sections = (
        _section(
            "c1",
            0,
            "Chapter 1",
            (
                tr_block,
                gl_with_b1,
                gl_spacer_1,
                gl_rescue_b1,
                gl_only_a1,
                gl_spacer_2,
                gl_only_a1_repeat,
                mix_1,
                gl_spacer_3,
                mix_2,
                mix_3,
                prot_block,
                *filler_blocks,
            ),
        ),
        _section("c2", 1, "Chapter 2", (ch2_block,)),
    )
    doc = _document(sections)
    analyses = (_analysis("a-c1", "c1", plan=plan),)

    a2_layout = build_book_layout(_inputs(doc, results, analyses, reader_level="a2"))

    # 1. TRANSLATE keeps only wordplay-protected `cold` and note-protected `banana` (sorted by marker)
    assert [n.term for n in _notes(a2_layout, tr_block.id)] == ["cold", "banana"]
    # 2. GLOSSARY_ONLY drops `smiled`, keeps `cloak`
    assert [n.term for n in _notes(a2_layout, gl_with_b1.id)] == ["cloak"]
    # 3. GLOSSARY_ONLY drops `hamburger` BEFORE rescue, rescues `cloak` as compact
    assert [(n.term, n.body) for n in _notes(a2_layout, gl_rescue_b1.id)] == [
        ("cloak", ("плащ",)),
    ]
    # 4 & 5. GLOSSARY_ONLY with ONLY A1 keeps 1 fallback (`smiled` -> `to smile`), drops `hamburger`
    assert [n.term for n in _notes(a2_layout, gl_only_a1.id)] == ["to smile"]
    assert [n.term for n in _notes(a2_layout, gl_only_a1_repeat.id)] == ["to smile"]
    # 6. Mixed block: TRANSLATE keeps B1 `wand` & drops `hamburger`;
    #    GLOSSARY_ONLY seg has ONLY A1 -> keeps `to dance` fallback, drops `telescopes`!
    assert [n.term for n in _notes(a2_layout, mix_1.id)] == ["wand", "to dance"]
    # 7. Mixed block: TRANSLATE drops `airport`, GLOSSARY_ONLY drops `hamburger` and rescues `wand`!
    assert [(n.term, n.body) for n in _notes(a2_layout, mix_2.id)] == [
        ("wand", ("палочка",)),
    ]
    # 8. Mixed block with 2 GLOSSARY_ONLY segments: seg 0 keeps `to laugh` fallback, seg 1 drops `computer`,
    #    seg 2 drops `hotel` and keeps `lantern`!
    assert [n.term for n in _notes(a2_layout, mix_3.id)] == ["to laugh", "lantern"]
    # 9. All 8 non-vocabulary kinds survive alongside B1 `cauldron`, while `vocabulary` `telephone` is dropped
    assert [n.term for n in _notes(a2_layout, prot_block.id)] == [
        *(word for word, _ in non_vocab_kinds),
        "cauldron",
    ]
    # 10. Filtered `hamburger` did NOT consume occurrence 1 in history, so ch2 shows full note!
    assert [(n.term, n.body) for n in _notes(a2_layout, ch2_block.id)] == [
        ("hamburger", ("гамбургер", "Первое появление в истории.")),
    ]

    # Non-A2 reader_level does NOT strip A1 hints!
    b2_layout = build_book_layout(_inputs(doc, results, analyses, reader_level="b2"))
    assert [n.term for n in _notes(b2_layout, tr_block.id)] == [
        "to smile",
        "hamburger",
        "cold",
        "banana",
        "park",
    ]
    b2_single = build_book_layout(
        _inputs(_document((_section("c1", 0, "Chapter 1", (gl_with_b1,)),)), {gl_with_b1.id: results[gl_with_b1.id]}, reader_level="b2")
    )
    assert [n.term for n in _notes(b2_single, gl_with_b1.id)] == ["to smile", "cloak"]


def test_a2_dedup_mixed_read_as_is_and_glossary_only_segments_do_not_collapse_buckets() -> None:
    """Mixed `(READ_AS_IS, GLOSSARY_ONLY, GLOSSARY_ONLY)` keeps per-segment buckets despite `treatment == GLOSSARY_ONLY`."""
    text = "A taxi waited. She smiled. He held a lantern in the hotel."
    c1 = text.index(" She smiled")
    c2 = text.index(" He held")
    block = _block(
        "c1",
        0,
        text,
        segments=(
            BlockSegment(0, c1, 0),
            BlockSegment(c1, c2, 1),
            BlockSegment(c2, len(text), 2),
        ),
    )
    result = BlockProcessingResult(
        block.id,
        BlockTreatment.GLOSSARY_ONLY,
        segment_treatments=(
            BlockTreatment.READ_AS_IS,
            BlockTreatment.GLOSSARY_ONLY,
            BlockTreatment.GLOSSARY_ONLY,
        ),
        segment_translations=(None, None, None),
        glossary_hints=(
            GlossaryHint("taxi", "такси"),
            GlossaryHint("smiled", "улыбнулась"),
            GlossaryHint("hotel", "отель"),
            GlossaryHint("lantern", "фонарь", "Переносной фонарь."),
        ),
    )
    doc = _document((_section("c1", 0, "Chapter 1", (block,)),))
    layout = build_book_layout(_inputs(doc, {block.id: result}, reader_level="a2"))

    assert [n.term for n in _notes(layout, block.id)] == ["to smile", "lantern"]


def test_book_layout_deduplicates_cultural_reference_and_short_term_notes_without_collapsing_sentences() -> None:
    """`cultural_reference` and short term notes (<=4 words) collapse to cap=1 via vocabulary_dedup_key; long sentences stay."""
    from linguary.application.layout.book import _deduplicate_grammar_notes
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    def _note_ev(diff: Difficulty, note: LanguageNote) -> HelpEvidence:
        key = artifact_key(
            "language_note.note",
            note.block_id,
            {
                "original_excerpt": note.original_excerpt,
                "note": note.note,
                "translated_excerpt": note.translated_excerpt,
            },
        )
        return HelpEvidence(diff.id, diff.required_points[0].id, "language_note.note", note.block_id, key, note.note)

    # 4 cultural_reference notes across 4 chapters: Muggles / Muggle / Muggles / Muggles -> only 1st stays
    b1 = _block("c1", 0, "They didn't want to mix with Muggles.")
    b2 = _block("c2", 0, "He is just a Muggle, she thought.")
    b3 = _block("c3", 0, "Even Muggles noticed the strange owls.")
    b4 = _block("c4", 0, "Never tell Muggles about magic.")

    # Long (>4 words) cultural_reference appearing twice -> collapsed by Difficulty.kind == "cultural_reference"
    b1_long_cult = _block("c1", 1, "He received the Order of Merlin, First Class.")
    b3_long_cult = _block("c3", 1, "Mentioning the Order of Merlin, First Class again.")

    # Unrelated long full-sentence notes (>4 words, not cultural_reference) -> NEVER collapsed!
    long_sentence = "She had never seen anything quite like this before."
    b1_sent = _block("c1", 2, long_sentence)
    b2_sent = _block("c2", 1, long_sentence)

    d1 = _difficulty(b1, "Muggles", "cultural_reference", "d-m1")
    d2 = _difficulty(b2, "Muggle", "cultural_reference", "d-m2")
    d3 = _difficulty(b3, "Muggles", "cultural_reference", "d-m3")
    d4 = _difficulty(b4, "Muggles", "cultural_reference", "d-m4")
    d1_lc = _difficulty(b1_long_cult, "Order of Merlin, First Class", "cultural_reference", "d-om1")
    d3_lc = _difficulty(b3_long_cult, "Order of Merlin, First Class", "cultural_reference", "d-om3")
    d1_sent = _difficulty(b1_sent, long_sentence, "grammar", "d-s1")
    d2_sent = _difficulty(b2_sent, long_sentence, "grammar", "d-s2")

    p1 = _plan(d1, d1_lc, d1_sent)
    p2 = _plan(d2, d2_sent)
    p3 = _plan(d3, d3_lc)
    p4 = _plan(d4)

    n1 = LanguageNote("ln-1", b1.id, "Muggles", "Маглы — люди без магических способностей.")
    n2 = LanguageNote("ln-2", b2.id, "Muggle", "Магл — человек без волшебных способностей.")
    n3 = LanguageNote("ln-3", b3.id, "Muggles", "Снова о маглах.")
    n4 = LanguageNote("ln-4", b4.id, "Muggles", "Ещё одно упоминание маглов.")
    n1_lc = LanguageNote("ln-5", b1_long_cult.id, "Order of Merlin, First Class", "Высшая награда волшебного мира.")
    n3_lc = LanguageNote("ln-6", b3_long_cult.id, "Order of Merlin, First Class", "Повтор про орден Мерлина.")
    n1_sent = LanguageNote("ln-7", b1_sent.id, long_sentence, "Первая длинная грамматическая заметка.")
    n2_sent = LanguageNote("ln-8", b2_sent.id, long_sentence, "Вторая длинная грамматическая заметка.")

    results = {
        b1.id: BlockProcessingResult(
            b1.id, BlockTreatment.READ_AS_IS, language_notes=(n1,),
            content_evidence=ContentEvidence(p1.sha256, (_note_ev(d1, n1),)),
        ),
        b2.id: BlockProcessingResult(
            b2.id, BlockTreatment.READ_AS_IS, language_notes=(n2,),
            content_evidence=ContentEvidence(p2.sha256, (_note_ev(d2, n2),)),
        ),
        b3.id: BlockProcessingResult(
            b3.id, BlockTreatment.READ_AS_IS, language_notes=(n3,),
            content_evidence=ContentEvidence(p3.sha256, (_note_ev(d3, n3),)),
        ),
        b4.id: BlockProcessingResult(
            b4.id, BlockTreatment.READ_AS_IS, language_notes=(n4,),
            content_evidence=ContentEvidence(p4.sha256, (_note_ev(d4, n4),)),
        ),
        b1_long_cult.id: BlockProcessingResult(
            b1_long_cult.id, BlockTreatment.READ_AS_IS, language_notes=(n1_lc,),
            content_evidence=ContentEvidence(p1.sha256, (_note_ev(d1_lc, n1_lc),)),
        ),
        b3_long_cult.id: BlockProcessingResult(
            b3_long_cult.id, BlockTreatment.READ_AS_IS, language_notes=(n3_lc,),
            content_evidence=ContentEvidence(p3.sha256, (_note_ev(d3_lc, n3_lc),)),
        ),
        b1_sent.id: BlockProcessingResult(
            b1_sent.id, BlockTreatment.READ_AS_IS, language_notes=(n1_sent,),
            content_evidence=ContentEvidence(p1.sha256, (_note_ev(d1_sent, n1_sent),)),
        ),
        b2_sent.id: BlockProcessingResult(
            b2_sent.id, BlockTreatment.READ_AS_IS, language_notes=(n2_sent,),
            content_evidence=ContentEvidence(p2.sha256, (_note_ev(d2_sent, n2_sent),)),
        ),
    }

    sections = (
        _section("c1", 0, "Chapter 1", (b1, b1_long_cult, b1_sent)),
        _section("c2", 1, "Chapter 2", (b2, b2_sent)),
        _section("c3", 2, "Chapter 3", (b3, b3_long_cult)),
        _section("c4", 3, "Chapter 4", (b4,)),
    )
    analyses = (
        _analysis("a1", "c1", plan=p1),
        _analysis("a2", "c2", plan=p2),
        _analysis("a3", "c3", plan=p3),
        _analysis("a4", "c4", plan=p4),
    )

    layout = build_book_layout(_inputs(_document(sections), results, analyses))

    assert len(_notes(layout, b1.id)) == 1
    assert _notes(layout, b2.id) == ()
    assert _notes(layout, b3.id) == ()
    assert _notes(layout, b4.id) == ()
    assert len(_notes(layout, b1_long_cult.id)) == 1
    assert _notes(layout, b3_long_cult.id) == ()
    assert len(_notes(layout, b1_sent.id)) == 1
    assert len(_notes(layout, b2_sent.id)) == 1

    # Direct helper check with plan parameter, plus short-term (<=4 words) dedup with plan=None
    history: dict = {}
    assert _deduplicate_grammar_notes(
        results[b1.id], dropped_difficulty_ids=frozenset(), chapter_num=1, history=history, plan=p1
    ) == frozenset()
    assert _deduplicate_grammar_notes(
        results[b2.id], dropped_difficulty_ids=frozenset(), chapter_num=2, history=history, plan=p2
    ) == frozenset({0})

    short_term_1 = BlockProcessingResult(
        b1.id, BlockTreatment.READ_AS_IS,
        language_notes=(LanguageNote("ln-st1", b1.id, "Privet Drive", "Улица в пригороде."),),
    )
    short_term_2 = BlockProcessingResult(
        b2.id, BlockTreatment.READ_AS_IS,
        language_notes=(LanguageNote("ln-st2", b2.id, "Privet Drive", "Снова про улицу."),),
    )
    assert _deduplicate_grammar_notes(
        short_term_1, dropped_difficulty_ids=frozenset(), chapter_num=1, history=history, plan=None
    ) == frozenset()
    assert _deduplicate_grammar_notes(
        short_term_2, dropped_difficulty_ids=frozenset(), chapter_num=2, history=history, plan=None
    ) == frozenset({0})
    assert _deduplicate_grammar_notes(
        results[b1_sent.id], dropped_difficulty_ids=frozenset(), chapter_num=1, history=history, plan=None
    ) == frozenset()
    assert _deduplicate_grammar_notes(
        results[b2_sent.id], dropped_difficulty_ids=frozenset(), chapter_num=2, history=history, plan=None
    ) == frozenset()


def test_mixed_segment_hint_anchor_consistent_between_dedup_and_layout_units() -> None:
    """`_hint_segment_index`, `_hint_is_glossary_only`, `_glossary_only_bucket`, and `block_notes` agree."""
    from linguary.application.layout.book import (
        _glossary_only_bucket,
        _hint_is_glossary_only,
        _hint_segment_index,
    )
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    def _hint_ev(diff: Difficulty, block_id: str, hint: GlossaryHint) -> HelpEvidence:
        key = artifact_key(
            "glossary_hint.translation",
            block_id,
            {"original": hint.original, "translation": hint.translation, "note": hint.note},
        )
        return HelpEvidence(
            diff.id, diff.required_points[0].id, "glossary_hint.translation", block_id, key, hint.translation
        )

    # Prior block puts `cliff` into local dedup window (distance 2) so rescue depends on GLOSSARY_ONLY classification.
    prior_block = _block("c1", 0, "They saw a cliff ahead.")
    spacer_block = _block("c1", 1, "The trail narrowed gently.")
    seg0 = "They fell from the base of the cliff. "
    seg1 = "Now they lay at the base of the cliff."
    mixed_text = seg0 + seg1
    mixed_block = _block(
        "c1",
        2,
        mixed_text,
        segments=(
            BlockSegment(0, len(seg0), 0),
            BlockSegment(len(seg0), len(mixed_text), 1),
        ),
    )

    # Unanchored hint `cliff` must bind to GLOSSARY_ONLY segment 1 (and be rescued compactly).
    cliff_hint = GlossaryHint("cliff", "обрыв", "Крутой склон.")
    mixed_res = BlockProcessingResult(
        mixed_block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Они упали со скалы.",
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
        segment_translations=("Они упали со скалы.", None),
        glossary_hints=(cliff_hint,),
    )
    prior_res = BlockProcessingResult(
        prior_block.id,
        BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint("cliff", "обрыв", "Первое пояснение."),),
    )

    assert _hint_segment_index(mixed_block, mixed_res, cliff_hint, plan=None) == 1
    assert _hint_is_glossary_only(mixed_block, mixed_res, cliff_hint, requires_hints=True, plan=None) is True

    doc = _document((_section("c1", 0, "Chapter 1", (prior_block, spacer_block, mixed_block)),))
    layout = build_book_layout(
        _inputs(doc, {prior_block.id: prior_res, mixed_block.id: mixed_res}, reader_level="a2")
    )
    units = layout.chapters["c1"].units[mixed_block.id]
    assert len(units) == 2
    assert units[0].notes == ()
    assert len(units[1].notes) == 1
    assert units[1].notes[0].note.term == "cliff"
    assert units[1].notes[0].note.body == ("обрыв",)
    assert units[1].notes[0].note.marker_end == mixed_text.rfind("cliff") + len("cliff")

    # Explicit Difficulty anchor in segment 0 keeps hint on segment 0 (TRANSLATE) in both dedup and notes.
    seg0_anchor = SourceAnchor(
        mixed_block.id,
        mixed_text.index("base of the cliff"),
        mixed_text.index("base of the cliff") + len("base of the cliff"),
        "base of the cliff",
    )
    diff_seg0 = Difficulty(
        "d-cliff-0",
        (seg0_anchor,),
        mixed_block.id,
        "vocabulary",
        "useful",
        "lexical_hint",
        (RequiredPoint("p-cliff-0", "Explain cliff"),),
    )
    plan_seg0 = _plan(diff_seg0)
    anchored_hint = GlossaryHint("cliff", "обрыв", "Важный образ.")
    anchored_res = BlockProcessingResult(
        mixed_block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Они упали со скалы.",
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
        segment_translations=("Они упали со скалы.", None),
        glossary_hints=(anchored_hint,),
        content_evidence=ContentEvidence(
            plan_seg0.sha256,
            (_hint_ev(diff_seg0, mixed_block.id, anchored_hint),),
        ),
    )
    assert _hint_segment_index(mixed_block, anchored_res, anchored_hint, plan=plan_seg0) == 0
    assert (
        _hint_is_glossary_only(mixed_block, anchored_res, anchored_hint, requires_hints=True, plan=plan_seg0)
        is False
    )
    anchored_doc = _document((_section("c1", 0, "Chapter 1", (mixed_block,)),))
    anchored_layout = build_book_layout(
        _inputs(
            anchored_doc,
            {mixed_block.id: anchored_res},
            (_analysis("a-c1", "c1", plan=plan_seg0),),
            reader_level="a2",
        )
    )
    anchored_units = anchored_layout.chapters["c1"].units[mixed_block.id]
    assert len(anchored_units[0].notes) == 1
    assert anchored_units[0].notes[0].note.marker_end == mixed_text.index("cliff") + len("cliff")
    assert anchored_units[1].notes == ()

    # Multi-GLOSSARY_ONLY bucket honors explicit anchor via `_glossary_only_bucket(..., plan=...)`.
    s0 = "He stared at the cliff. "
    s1 = "The cliff rose high. "
    s2 = "The cliff felt cold."
    tri_text = s0 + s1 + s2
    tri_block = _block(
        "c1",
        2,
        tri_text,
        segments=(
            BlockSegment(0, len(s0), 0),
            BlockSegment(len(s0), len(s0) + len(s1), 1),
            BlockSegment(len(s0) + len(s1), len(tri_text), 2),
        ),
    )
    s2_start = tri_text.rfind("cliff")
    diff_s2 = Difficulty(
        "d-cliff-2",
        (SourceAnchor(tri_block.id, s2_start, s2_start + len("cliff"), "cliff"),),
        tri_block.id,
        "vocabulary",
        "useful",
        "lexical_hint",
        (RequiredPoint("p-cliff-2", "Explain cliff"),),
    )
    plan_s2 = _plan(diff_s2)
    tri_hint = GlossaryHint("cliff", "обрыв")
    tri_res = BlockProcessingResult(
        tri_block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Он смотрел на обрыв.",
        segment_treatments=(
            BlockTreatment.TRANSLATE,
            BlockTreatment.GLOSSARY_ONLY,
            BlockTreatment.GLOSSARY_ONLY,
        ),
        segment_translations=("Он смотрел на обрыв.", None, None),
        glossary_hints=(tri_hint,),
        content_evidence=ContentEvidence(
            plan_s2.sha256,
            (_hint_ev(diff_s2, tri_block.id, tri_hint),),
        ),
    )
    assert _glossary_only_bucket(tri_block, tri_res, tri_hint, plan=plan_s2) == 2


def test_common_short_speaker_name_non_spoiler_and_preserves_titled_names() -> None:
    """Common short names switch only once dominant in `<= section.order`; titled names never shorten."""
    from linguary.application.layout.book import _extract_short_name_pair

    ch1_nar = _block("c1", 0, "Alexandra looked around. Alexandra sighed. Alexandra stood up.")
    ch1_dlg = _block("c1", 1, "“Wait for me.”")
    ch2_nar = _block("c2", 0, "Allie ran fast. Allie jumped. Allie laughed. Allie waved. Allie stopped.")
    ch2_dlg = _block("c2", 1, "“Over here!”")
    ch2_vernon = _block(
        "c2",
        2,
        "Vernon shouted. Vernon frowned. Vernon paced. Vernon yelled. Vernon glared.",
    )
    ch2_vernon_dlg = _block("c2", 3, "“Get inside!”")

    f1 = _fact("f-ch1", ch1_dlg, "“Wait for me.”", "Alexandra", "inferred")
    f2 = _fact("f-ch2", ch2_dlg, "“Over here!”", "Alexandra", "inferred")
    f3 = _fact("f-vernon", ch2_vernon_dlg, "“Get inside!”", "Uncle Vernon", "inferred")

    alex_concept = TermConcept(
        id="c-alex",
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Alexandra",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-alex", "ru", "Александра", TermStatus.APPROVED),),
        note="Краткое обиходное имя: Allie (Элли).",
    )
    vernon_concept = TermConcept(
        id="c-vernon",
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Uncle Vernon",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-vernon", "ru", "дядя Вернон", TermStatus.APPROVED),),
        note="Кратко: Vernon (Вернон).",
    )

    sections = (
        _section("c1", 0, "Chapter 1", (ch1_nar, ch1_dlg)),
        _section("c2", 1, "Chapter 2", (ch2_nar, ch2_dlg, ch2_vernon, ch2_vernon_dlg)),
    )
    doc = _document(sections)
    analyses = (
        _analysis("a1", "c1", plan=_plan(facts=(f1,))),
        _analysis("a2", "c2", plan=_plan(facts=(f2, f3))),
    )
    layout = build_book_layout(_inputs(doc, {}, analyses, (alex_concept, vernon_concept)))

    # Chapter 1: Allie has NOT appeared yet -> no spoiler! Must show Александра.
    ch1_unit = layout.chapters["c1"].units[ch1_dlg.id][0]
    assert ch1_unit.speaker == "Александра"
    assert ch1_unit.notes[0].note.body == ("Говорит Александра",)

    # Chapter 2: cumulative count(Allie)=5 > count(Alexandra)=3 -> switches to Элли.
    ch2_unit = layout.chapters["c2"].units[ch2_dlg.id][0]
    assert ch2_unit.speaker == "Элли"
    assert ch2_unit.notes[0].note.body == ("Говорит Элли",)

    # Titled canonical form `Uncle Vernon` is NEVER shortened even when `Vernon` is more frequent.
    vernon_unit = layout.chapters["c2"].units[ch2_vernon_dlg.id][0]
    assert vernon_unit.speaker == "дядя Вернон"
    assert vernon_unit.notes[0].note.body == ("Говорит дядя Вернон",)
    assert _extract_short_name_pair(vernon_concept, analyses, "ru") is None

    # Verify extraction from (a) parentheses in canonical_source_text and (c) candidate match in note.
    paren_concept = TermConcept(
        id="c-paren",
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Alexandra (Allie)",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-paren", "ru", "Александра (Элли)", TermStatus.APPROVED),),
    )
    assert _extract_short_name_pair(paren_concept, (), "ru") == ("Allie", "Элли")

    cand_concept = TermConcept(
        id="c-cand",
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Alexandra",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-cand", "ru", "Александра", TermStatus.APPROVED),),
        note="В тексте обычно называют Allie.",
    )
    cand_analyses = (
        _analysis("a-cand", "c1", candidates=(_candidate("a-cand", "cand-allie", "Allie", "Элли"),)),
    )
    assert _extract_short_name_pair(cand_concept, cand_analyses, "ru") == ("Allie", "Элли")

    abbr_concept = TermConcept(
        id="c-abbr",
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Alexandra",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-abbr", "ru", "Александра", TermStatus.APPROVED),),
        note="Allie (сокращ. Элли).",
    )
    assert _extract_short_name_pair(abbr_concept, (), "ru") == ("Allie", "Элли")

    # Direct `fact.value == "Allie"` also resolves via the parent concept's short-name pair.
    from linguary.application.layout.book import _speaker_name

    assert _speaker_name("Allie", (alex_concept,), (), "ru", document=doc, section_order=1) == "Элли"

    # Multi-word canonical_source_text counts properly (re.escape must not break spaces!).
    mw_ch1 = _block(
        "mw1",
        0,
        "Alexandra Johnson walked in. Alexandra Johnson paused. Alexandra Johnson smiled. Allie nodded.",
    )
    mw_ch1_dlg = _block("mw1", 1, "“Hello.”")
    mw_ch2 = _block("mw2", 0, "Allie ran. Allie jumped. Allie called out.")
    mw_ch2_dlg = _block("mw2", 1, "“Look!”")
    mw_doc = _document(
        (
            _section("mw1", 0, "Chapter 1", (mw_ch1, mw_ch1_dlg)),
            _section("mw2", 1, "Chapter 2", (mw_ch2, mw_ch2_dlg)),
        )
    )
    mw_concept = TermConcept(
        id="c-alex-full",
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Alexandra Johnson",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-alex-full", "ru", "Александра Джонсон", TermStatus.APPROVED),),
        note="Краткое имя: Allie (Элли).",
    )
    # Chapter 1: Alexandra Johnson=3, Allie=1 -> stays Александра Джонсон.
    assert (
        _speaker_name(
            "Alexandra Johnson", (mw_concept,), (), "ru", document=mw_doc, section_order=0
        )
        == "Александра Джонсон"
    )
    # Chapter 2: cumulative Allie=4 > Alexandra Johnson=3 -> switches to Элли.
    assert (
        _speaker_name(
            "Alexandra Johnson", (mw_concept,), (), "ru", document=mw_doc, section_order=1
        )
        == "Элли"
    )

    # Explicit TermConcept("Allie") appearing AFTER TermConcept("Alexandra", note="...Allie (Элли)")
    # keeps its explicit user translation regardless of concept order.
    explicit_allie = TermConcept(
        id="c-allie-explicit",
        book_id=DOCUMENT_ID,
        type=ConceptType.PERSON,
        canonical_source_text="Allie",
        status=TermStatus.APPROVED,
        variants=(TermVariant("c-allie-explicit", "ru", "Алли", TermStatus.APPROVED),),
    )
    assert (
        _speaker_name(
            "Allie", (alex_concept, explicit_allie), (), "ru", document=doc, section_order=1
        )
        == "Алли"
    )
    assert (
        _speaker_name(
            "Allie", (explicit_allie, alex_concept), (), "ru", document=doc, section_order=1
        )
        == "Алли"
    )


def test_self_identifies_speaker_suppresses_intro_line_but_keeps_generic_phrase() -> None:
    """Self-introduction lines suppress «Говорит …», including short names; generic nouns never suppress."""
    from linguary.application.layout.book import _part_self_identifies_speaker

    assert _part_self_identifies_speaker("“My name’s Nick.”", ("Nick",)) is True
    assert _part_self_identifies_speaker("“My name's Allie.”", ("Alexandra", "Allie")) is True
    assert _part_self_identifies_speaker("“Call me Allie.”", ("Alexandra", "Allie")) is True
    assert _part_self_identifies_speaker("“I'm the boy who stayed behind.”", ("the", "boy", "Nick")) is False
    assert _part_self_identifies_speaker("“I'm the boy who stayed behind.”", ("the boy",)) is False

    nick_intro = _block("c1", 0, "“My name’s Nick.”")
    generic_line = _block("c1", 1, "“I'm the boy who stayed behind.”")
    allie_intro = _block("c1", 2, "“My name’s Allie.”")
    nick_other = _block("c1", 3, "“Let’s go.”")

    facts = (
        _fact("f-nick-intro", nick_intro, "“My name’s Nick.”", "Nick", "inferred"),
        _fact("f-allie-intro", allie_intro, "“My name’s Allie.”", "Alexandra", "inferred"),
        _fact("f-generic", generic_line, "“I'm the boy who stayed behind.”", "Nick (the boy)", "inferred"),
        _fact("f-nick-other", nick_other, "“Let’s go.”", "Nick", "inferred"),
    )
    concepts = (
        _concept("c-nick", "Nick", "Ник", TermStatus.APPROVED),
        TermConcept(
            id="c-alex",
            book_id=DOCUMENT_ID,
            type=ConceptType.PERSON,
            canonical_source_text="Alexandra",
            status=TermStatus.APPROVED,
            variants=(TermVariant("c-alex", "ru", "Александра", TermStatus.APPROVED),),
            note="Краткое имя: Allie (Элли).",
        ),
    )
    section = _section("c1", 0, "Chapter 1", (nick_intro, generic_line, allie_intro, nick_other))
    doc = _document((section,))
    layout = build_book_layout(
        _inputs(doc, {}, (_analysis("a1", "c1", plan=_plan(facts=facts)),), concepts)
    )
    units = layout.chapters["c1"].units

    assert units[nick_intro.id][0].speaker is None
    assert units[nick_intro.id][0].notes == ()
    assert units[allie_intro.id][0].speaker is None
    assert units[allie_intro.id][0].notes == ()
    assert units[generic_line.id][0].speaker == "Ник"
    assert units[generic_line.id][0].notes[0].note.body == ("Говорит Ник",)
    assert units[nick_other.id][0].speaker == "Ник"
    assert units[nick_other.id][0].notes[0].note.body == ("Говорит Ник",)


def test_speech_style_subject_anchor_block_fallback_in_pattern_and_book_cap() -> None:
    """WP7: speaker matching uses subject_anchor + single-speaker block fallback, normalizes -in', and caps at 4 per book."""
    from linguary.application.layout.book import _speech_style_lexemes
    from linguary.domain.content_plan import Scene

    # 1. `-in'` normalization keeps companion lexemes (`yer`).
    probe_block = _block("probe", 0, "‘Yer deliverin’ that parcel, flyin’ high.’")
    d_probe = _difficulty(probe_block, "Yer deliverin’", "speech_style", "d-probe")
    assert _speech_style_lexemes(d_probe) == frozenset({"yer", "-in'"})

    # 2. Binding via `subject_anchor` (even when `fact.anchors` points at reporting clause),
    #    block-level single-speaker fallback (when anchor is outside both fact spans),
    #    `-in'` deduplication (`flyin'` vs `payin'`), and `_SPEECH_STYLE_BOOK_CAP = 2`.
    b1 = _block("c1", 0, "‘Flyin’ over Bristol,’ Hagrid said softly.")
    b2 = _block("c1", 1, "‘Payin’ for it meself.’ He grinned. ‘Blimey!’")
    b3 = _block("c2", 0, "‘Codswallop!’ Hagrid barked.")
    b4 = _block("c2", 1, "‘Crikey, look at that!’ Hagrid laughed.")
    b5 = _block("c3", 0, "‘Gorgons alive!’ Hagrid roared.")

    # `Flyin'` is #1 kept (`_SPEECH_STYLE_FIRST_SCENE_KEEP = 1`, lexeme `-in'`).
    d1 = _difficulty(b1, "Flyin’", "speech_style", "d1")
    # `Payin'` is in b2, repeats `-in'` from d1; fact only anchors `‘Blimey!’` in b2 (block fallback!) -> dropped by `-in'` overlap even while speaker_kept == 1 < 2.
    d2_in = _difficulty(b2, "Payin’", "speech_style", "d2-in")
    # `Blimey` is unique (#2 kept — hits `_SPEECH_STYLE_BOOK_CAP = 2`).
    d2_unique = _difficulty(b2, "Blimey", "speech_style", "d2-unique")
    # `Codswallop`, `Crikey`, `Gorgons` are 3rd..5th unique lexemes -> dropped by `_SPEECH_STYLE_BOOK_CAP = 2`!
    d3 = _difficulty(b3, "Codswallop", "speech_style", "d3")
    d4 = _difficulty(b4, "Crikey", "speech_style", "d4")
    d5 = _difficulty(b5, "Gorgons", "speech_style", "d5")

    # Non-overlapping `fact.anchors` (reporting clause) vs `fact.subject_anchor` (the quote itself).
    f1 = ContextFact(
        "f1",
        "speaker",
        (_anchor(b1, "Hagrid said softly."),),
        _anchor(b1, "‘Flyin’ over Bristol,’"),
        "Hagrid",
        "explicit",
    )
    # Block-level fallback: `subject_anchor` is only `‘Blimey!’`, so `Payin’` does not overlap it.
    f2 = ContextFact(
        "f2",
        "speaker",
        (_anchor(b2, "He grinned."),),
        _anchor(b2, "‘Blimey!’"),
        "Hagrid",
        "inferred",
    )
    f3 = _fact("f3", b3, b3.text, "Hagrid", "explicit")
    f4 = _fact("f4", b4, b4.text, "Hagrid", "explicit")
    f5 = _fact("f5", b5, b5.text, "Hagrid", "explicit")

    p1 = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(d1, d2_in, d2_unique),
        context_facts=(f1, f2),
        scenes=(Scene("sc-1", 0, b1.id, b2.id, "Scene 1"),),
    )
    p2 = _plan(d3, d4, facts=(f3, f4))
    p3 = _plan(d5, facts=(f5,))

    s1 = _section("c1", 0, "Chapter 1", (b1, b2))
    s2 = _section("c2", 1, "Chapter 2", (b3, b4))
    s3 = _section("c3", 2, "Chapter 3", (b5,))

    results = {
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(d1, "пояснение d1", "russian_explanation"),),
        ),
        b2.id: BlockProcessingResult(
            b2.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(
                _assistance(d2_in, "пояснение d2-in", "russian_explanation"),
                _assistance(d2_unique, "пояснение d2-unique", "russian_explanation"),
            ),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(d3, "пояснение d3", "russian_explanation"),),
        ),
        b4.id: BlockProcessingResult(
            b4.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(d4, "пояснение d4", "russian_explanation"),),
        ),
        b5.id: BlockProcessingResult(
            b5.id,
            BlockTreatment.READ_AS_IS,
            fragment_assistances=(_assistance(d5, "пояснение d5", "russian_explanation"),),
        ),
    }
    layout = build_book_layout(
        _inputs(
            _document((s1, s2, s3)),
            results,
            (
                _analysis("a1", s1.id, plan=p1),
                _analysis("a2", s2.id, plan=p2),
                _analysis("a3", s3.id, plan=p3),
            ),
        )
    )

    assert _labels(layout, b1.id) == ("Речь персонажа.",)
    b2_bodies = [n.body for n in _notes(layout, b2.id) if n.origin != "speaker"]
    assert b2_bodies == [("пояснение d2-unique",)]
    assert [n for n in _notes(layout, b3.id) if n.origin != "speaker"] == []
    assert [n for n in _notes(layout, b4.id) if n.origin != "speaker"] == []
    assert [n for n in _notes(layout, b5.id) if n.origin != "speaker"] == []


def test_speech_style_fallback_does_not_ignore_multispeaker_owner_block() -> None:
    """If owner block has 2 speakers and a sibling anchor block has 1 speaker, fallback stays ambiguous."""
    from linguary.application.layout.book import _repeated_speech_style_ids
    from linguary.domain.content_plan import Scene

    b0 = _block("c1", 0, "First Harry line.")
    b1 = _block("c1", 1, "Second Harry line.")
    b2 = _block("c1", 2, "Owner line with two speakers.")
    b3 = _block("c1", 3, "Sibling line with one speaker.")
    a0 = SourceAnchor(b0.id, 0, 5, "First")
    a1 = SourceAnchor(b1.id, 0, 6, "Second")
    a2a = SourceAnchor(b2.id, 0, 5, "Owner")
    a2b = SourceAnchor(b2.id, 6, 10, "line")
    a3 = SourceAnchor(b3.id, 0, 7, "Sibling")
    f0 = ContextFact("f0", "speaker", (a0,), a0, "Harry", "explicit")
    f1 = ContextFact("f1", "speaker", (a1,), a1, "Harry", "explicit")
    f2a = ContextFact("f2a", "speaker", (a2a,), a2a, "Hagrid", "explicit")
    f2b = ContextFact("f2b", "speaker", (a2b,), a2b, "Harry", "explicit")
    f3 = ContextFact("f3", "speaker", (a3,), a3, "Harry", "explicit")
    d0 = Difficulty(
        "d-h0",
        (SourceAnchor(b0.id, 6, 11, "Harry"),),
        b0.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p-h0", "Explain"),),
    )
    d1 = Difficulty(
        "d-h1",
        (SourceAnchor(b1.id, 7, 12, "Harry"),),
        b1.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p-h1", "Explain"),),
    )
    # 3rd difficulty in the same scene: anchored on b2 (2 speakers) + b3 (1 speaker Harry).
    # Without the fix, b2 is skipped and d-ambig is misattributed to Harry -> dropped as 3rd in scene 1!
    d_ambig = Difficulty(
        "d-ambig",
        (SourceAnchor(b2.id, 11, 15, "with"), SourceAnchor(b3.id, 8, 12, "line")),
        b2.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p-ambig", "Explain"),),
    )
    plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(d0, d1, d_ambig),
        context_facts=(f0, f1, f2a, f2b, f3),
        scenes=(Scene("sc-1", 0, b0.id, b3.id, "Scene 1"),),
    )
    sec = _section("c1", 0, "Ch 1", (b0, b1, b2, b3))
    dropped = _repeated_speech_style_ids(
        _document((sec,)),
        (_analysis("a1", sec.id, plan=plan),),
        plan.context_facts,
    )
    assert "d-ambig" not in dropped.get(sec.id, frozenset())


def test_same_chapter_hint_and_unlinked_note_dedup_beyond_20_blocks() -> None:
    """A4.4: same-chapter repeats beyond 20 blocks suppress without burning count; unlinked notes don't duplicate hints."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    # Chapter 1:
    # - b0: 1st appearance of `the reptile house` and `ink` (FULL).
    # - b1: unlinked short-term LanguageNote for `reptile house` (same chapter -> suppressed!)
    #       AND cultural_reference LanguageNote for `ink` (linked cultural_reference -> kept!).
    # - b2..b24: 23 filler blocks (> 20-block local window).
    # - b25 (dist 25 > 20, SAME chapter 1): `reptile house` + `wand` in GLOSSARY_ONLY ->
    #       `reptile house` suppressed (no count burn!), `wand` shown FULL.
    # - b26 (dist 26 > 20, SAME chapter 1): sole `ink` in GLOSSARY_ONLY ->
    #       rescued compact (translation only) without burning count!
    # - b27 (dist 27 > 20, SAME chapter 1): `reptile house` in TRANSLATE -> suppressed.
    # - b28..b50: 23 filler blocks so chapter 2 is > 20 blocks away from rescued `ink`.
    # Chapter 2:
    # - c2_0: `reptile house` in GLOSSARY_ONLY -> 2nd cross-chapter occurrence, shown compact (stripped note).
    # - c2_1: `ink` in GLOSSARY_ONLY -> 2nd cross-chapter occurrence, shown compact (stripped note).
    # - c2_2: unlinked short-term LanguageNote for `wand` (hint was in ch1, NOT ch2 -> kept!).
    c1_b0 = _block("c1", 0, "They entered the reptile house and spilled ink.")
    c1_b1 = _block("c1", 1, "Inside the reptile house, dark ink stained the sign.")
    c1_fillers_1 = [_block("c1", idx, f"Filler one {idx}.") for idx in range(2, 25)]
    c1_b25 = _block("c1", 25, "The reptile house hid a wand.")
    c1_b26 = _block("c1", 26, "Drops of ink remained.")
    c1_b27 = _block("c1", 27, "He left the reptile house.")
    c1_fillers_2 = [_block("c1", idx, f"Filler two {idx}.") for idx in range(28, 51)]

    c2_b0 = _block("c2", 0, "He remembered the reptile house.")
    c2_b1 = _block("c2", 1, "He bought fresh ink.")
    c2_b2 = _block("c2", 2, "He picked up the wand.")

    reptile_h1 = GlossaryHint("the reptile house", "террариум", "Павильон с рептилиями.")
    reptile_h2 = GlossaryHint("reptile house", "террариум", "Повтор в той же главе.")
    reptile_h3 = GlossaryHint("reptile house", "террариум", "Повтор в следующей главе.")
    ink_h1 = GlossaryHint("ink", "чернила", "Жидкость для письма пером.")
    ink_h2 = GlossaryHint("ink", "чернила", "Повтор чернил в той же главе.")
    ink_h3 = GlossaryHint("ink", "чернила", "Повтор чернил во второй главе.")
    wand_h = GlossaryHint("wand", "палочка", "Волшебная палочка.")

    unlinked_reptile_note = LanguageNote("ln-rep", c1_b1.id, "reptile house", "Террариум в зоопарке.")
    cultural_ink_note = LanguageNote("ln-ink-cult", c1_b1.id, "ink", "В волшебном мире пишут перьями и чернилами.")
    c2_wand_note = LanguageNote("ln-wand-c2", c2_b2.id, "wand", "Палочка выбирает волшебника.")

    ink_cult_diff = _difficulty(c1_b1, "ink", "cultural_reference", "d-ink-cult")
    c1_plan = _plan(ink_cult_diff)
    ink_note_key = artifact_key(
        "language_note.note",
        c1_b1.id,
        {
            "original_excerpt": cultural_ink_note.original_excerpt,
            "note": cultural_ink_note.note,
            "translated_excerpt": cultural_ink_note.translated_excerpt,
        },
    )

    results = {
        c1_b0.id: BlockProcessingResult(
            c1_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(reptile_h1, ink_h1),
        ),
        c1_b1.id: BlockProcessingResult(
            c1_b1.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(unlinked_reptile_note, cultural_ink_note),
            content_evidence=ContentEvidence(
                c1_plan.sha256,
                (
                    HelpEvidence(
                        ink_cult_diff.id,
                        ink_cult_diff.required_points[0].id,
                        "language_note.note",
                        c1_b1.id,
                        ink_note_key,
                        cultural_ink_note.note,
                    ),
                ),
            ),
        ),
        c1_b25.id: BlockProcessingResult(
            c1_b25.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(reptile_h2, wand_h),
        ),
        c1_b26.id: BlockProcessingResult(
            c1_b26.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(ink_h2,),
        ),
        c1_b27.id: BlockProcessingResult(
            c1_b27.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он вышел из террариума.",
            glossary_hints=(reptile_h2,),
        ),
        c2_b0.id: BlockProcessingResult(
            c2_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(reptile_h3,),
        ),
        c2_b1.id: BlockProcessingResult(
            c2_b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(ink_h3,),
        ),
        c2_b2.id: BlockProcessingResult(
            c2_b2.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(c2_wand_note,),
        ),
    }

    sections = (
        _section("c1", 0, "Chapter 1", (c1_b0, c1_b1, *c1_fillers_1, c1_b25, c1_b26, c1_b27, *c1_fillers_2)),
        _section("c2", 1, "Chapter 2", (c2_b0, c2_b1, c2_b2)),
    )
    layout = build_book_layout(
        _inputs(_document(sections), results, (_analysis("a-c1", "c1", plan=c1_plan),))
    )

    # c1_b0: first appearances shown FULL.
    assert [(n.term, n.body) for n in _notes(layout, c1_b0.id)] == [
        ("the reptile house", ("террариум", "Павильон с рептилиями.")),
        ("ink", ("чернила", "Жидкость для письма пером.")),
    ]
    # c1_b1: unlinked short-term `reptile house` suppressed by same-chapter hint; cultural `ink` kept.
    assert [(n.origin, n.body) for n in _notes(layout, c1_b1.id)] == [
        ("language_note", ("В волшебном мире пишут перьями и чернилами.",)),
    ]
    # c1_b25 (> 20 blocks later, SAME chapter): `reptile house` suppressed, `wand` shown FULL.
    assert [(n.term, n.body) for n in _notes(layout, c1_b25.id)] == [
        ("wand", ("палочка", "Волшебная палочка.")),
    ]
    # c1_b26 (> 20 blocks later, SAME chapter, sole GLOSSARY_ONLY hint): rescued compact.
    assert [(n.term, n.body) for n in _notes(layout, c1_b26.id)] == [
        ("ink", ("чернила",)),
    ]
    # c1_b27 (> 20 blocks later, SAME chapter, TRANSLATE): suppressed.
    assert _notes(layout, c1_b27.id) == ()
    # c2_b0 & c2_b1 (NEXT chapter): 2nd compact occurrence still shown (same-chapter repeats didn't burn count).
    assert [(n.term, n.body) for n in _notes(layout, c2_b0.id)] == [
        ("reptile house", ("террариум",)),
    ]
    assert [(n.term, n.body) for n in _notes(layout, c2_b1.id)] == [
        ("ink", ("чернила",)),
    ]
    # c2_b2 (NEXT chapter): unlinked short-term `wand` note not suppressed by ch1 hint.
    assert [(n.origin, n.body) for n in _notes(layout, c2_b2.id)] == [
        ("language_note", ("Палочка выбирает волшебника.",)),
    ]

    # Same-block complementary GlossaryHint + unlinked LanguageNote on the same word are BOTH kept.
    same_blk = _block("c1", 99, "Alice was very tired.")
    same_doc = _document((_section("c1", 0, "Chapter 1", (same_blk,)),))
    same_res = BlockProcessingResult(
        same_blk.id,
        BlockTreatment.TRANSLATE,
        translated_text="Алиса очень устала.",
        glossary_hints=(GlossaryHint("tired", "уставать"),),
        language_notes=(
            LanguageNote("n-same", same_blk.id, "tired", "Разговорная заметка."),
        ),
    )
    same_layout = build_book_layout(_inputs(same_doc, {same_blk.id: same_res}))
    assert [n.origin for n in _notes(same_layout, same_blk.id)] == [
        "glossary_hint",
        "language_note",
    ]


def test_joint_speaker_renders_plural_note_in_deterministic_order_without_merging_single_lines() -> None:
    """Joint speakers render 'Говорят A и B' deterministically, keep str speaker, and never merge joint=False lines."""
    from linguary.web.schemas import ResultUnitResponse

    intro = _block("one", 0, "Harry Potter looked at Ron Weasley and Hermione Granger.")
    chorus = _block("one", 1, "‘Hermione!’ they said together.")
    trio = _block("one", 2, "‘Wait!’ they all cried.")
    two_singles = _block("one", 3, "‘Stop!’ he said. ‘No!’ she replied.")

    chorus_anchor = _anchor(chorus, "‘Hermione!’")
    # Deliberately give Ron an ID that sorts before Harry in ContentPlan.context_facts.
    joint_ron = ContextFact(
        "00-ron", "speaker", (chorus_anchor,), chorus_anchor, "Ron Weasley", "inferred", joint=True
    )
    joint_harry = ContextFact(
        "zz-harry", "speaker", (chorus_anchor,), chorus_anchor, "Harry Potter", "inferred", joint=True
    )

    trio_anchor = _anchor(trio, "‘Wait!’")
    trio_facts = (
        ContextFact("01-hermione", "speaker", (trio_anchor,), trio_anchor, "Hermione Granger", "inferred", joint=True),
        ContextFact("02-ron", "speaker", (trio_anchor,), trio_anchor, "Ron Weasley", "inferred", joint=True),
        ContextFact("03-harry", "speaker", (trio_anchor,), trio_anchor, "Harry Potter", "inferred", joint=True),
    )

    # Two distinct non-joint speaker lines inside the same single-unit block.
    single_1_anchor = _anchor(two_singles, "‘Stop!’")
    single_2_anchor = _anchor(two_singles, "‘No!’")
    single_1 = ContextFact("s1", "speaker", (single_1_anchor,), single_1_anchor, "Harry Potter", "inferred")
    single_2 = ContextFact("s2", "speaker", (single_2_anchor,), single_2_anchor, "Hermione Granger", "inferred")

    plan = _plan(facts=(joint_ron, joint_harry, *trio_facts, single_1, single_2))
    section = _section("one", 0, "Chapter 1", (intro, chorus, trio, two_singles))
    concepts = (
        _concept("c-harry", "Harry Potter", "Гарри Поттер", TermStatus.APPROVED),
        _concept("c-ron", "Ron Weasley", "Рон", TermStatus.APPROVED),
        _concept("c-hermione", "Hermione Granger", "Гермиона", TermStatus.APPROVED),
    )
    layout = build_book_layout(
        _inputs(
            _document((section,)),
            analyses=(_analysis("a-one", section.id, plan=plan),),
            concepts=concepts,
        )
    )
    units = layout.chapters[section.id].units

    # Pair joint speech: ordered by first mention in chapter (Harry Potter before Ron Weasley).
    chorus_unit = units[chorus.id][0]
    assert isinstance(chorus_unit.speaker, str)
    assert chorus_unit.speaker == "Гарри Поттер и Рон"
    assert chorus_unit.notes[0].number is None
    assert chorus_unit.notes[0].note.body == ("Говорят Гарри Поттер и Рон",)
    dto = ResultUnitResponse.of_unit(chorus_unit, chorus.text)
    assert dto.speaker == "Гарри Поттер и Рон"

    # Trio joint speech: 3+ names formatted with comma + 'и'.
    trio_unit = units[trio.id][0]
    assert trio_unit.speaker == "Гарри Поттер, Рон и Гермиона"
    assert trio_unit.notes[0].note.body == ("Говорят Гарри Поттер, Рон и Гермиона",)

    # Two separate joint=False lines in one unit NEVER merge into "Говорят ...".
    single_unit = units[two_singles.id][0]
    assert single_unit.speaker == "Гарри Поттер"
    assert single_unit.notes[0].note.body == ("Говорит Гарри Поттер",)

    # Fallback deterministic order by casefold when neither speaker appears in chapter text.
    unmentioned = _block("two", 0, "‘Harry Potter,’ chorused the twins.")
    unm_anchor = _anchor(unmentioned, "‘Harry Potter,’")
    unm_plan = _plan(
        facts=(
            ContextFact("zz-fred", "speaker", (unm_anchor,), unm_anchor, "Fred", "inferred", joint=True),
            ContextFact("00-george", "speaker", (unm_anchor,), unm_anchor, "George", "inferred", joint=True),
        )
    )
    unm_section = _section("two", 0, "Chapter 2", (unmentioned,))
    unm_layout = build_book_layout(
        _inputs(
            _document((unm_section,)),
            analyses=(_analysis("a-two", unm_section.id, plan=unm_plan),),
            concepts=(
                _concept("c-fred", "Fred", "Фред", TermStatus.APPROVED),
                _concept("c-george", "George", "Джордж", TermStatus.APPROVED),
            ),
        )
    )
    unm_unit = unm_layout.chapters[unm_section.id].units[unmentioned.id][0]
    assert unm_unit.speaker == "Джордж и Фред"
    assert unm_unit.notes[0].note.body == ("Говорят Джордж и Фред",)


def test_wp5_explicitly_named_speaker_suppresses_redundant_note_with_counterexample_guards() -> None:
    """WP5.4: subject naming in narrative suppresses «Говорит X», while surnamesake/possessive/preposition/quoted apostrophe keep it."""
    from linguary.application.layout.book import _part_explicitly_names_speaker, _strip_quoted_speech

    # Direct helper checks.
    assert _strip_quoted_speech("‘The Dursleys’ car is outside,’ he said.").strip() == "he said."
    assert _part_explicitly_names_speaker("‘Oh.’ Dudley sat down heavily.", ("Dudley", "Dudley Dursley"), "Dudley Dursley") is True
    assert _part_explicitly_names_speaker("‘Don’t be silly,’ she said, looking at Mr Dursley.", ("Petunia Dursley", "Mrs Dursley"), "Petunia Dursley") is False
    assert _part_explicitly_names_speaker("‘Don’t be silly,’ she said. Mr Dursley frowned.", ("Petunia Dursley", "Mrs Dursley"), "Petunia Dursley") is False
    assert _part_explicitly_names_speaker("‘Where is it?’ he asked. Harry’s aunt didn’t answer.", ("Harry Potter", "Harry"), "Harry Potter") is False
    assert _part_explicitly_names_speaker("‘Oh,’ he muttered, looking at Dudley.", ("Dudley", "Dudley Dursley"), "Dudley") is False
    assert _part_explicitly_names_speaker("‘The Dursleys’ car is outside,’ he said.", ("Vernon Dursley", "Dursley"), "Vernon Dursley") is False

    # End-to-end build_book_layout verification.
    b_suppressed = _block("one", 0, "‘Oh.’ Dudley sat down heavily.")
    b_surnamesake = _block("one", 1, "‘Don’t be silly,’ she said, looking at Mr Dursley.")
    b_possessive = _block("one", 2, "‘Where is it?’ he asked. Harry’s aunt didn’t answer.")
    b_preposition = _block("one", 3, "‘Oh,’ he muttered, looking at Dudley.")
    b_quoted_apos = _block("one", 4, "‘The Dursleys’ car is outside,’ he said.")

    facts = (
        _fact("f-dudley-sat", b_suppressed, "‘Oh.’", "Dudley Dursley", "inferred"),
        _fact("f-petunia", b_surnamesake, "‘Don’t be silly,’", "Petunia Dursley", "inferred"),
        _fact("f-harry-poss", b_possessive, "‘Where is it?’", "Harry Potter", "inferred"),
        _fact("f-dudley-prep", b_preposition, "‘Oh,’", "Dudley Dursley", "inferred"),
        _fact("f-vernon-apos", b_quoted_apos, "‘The Dursleys’ car is outside,’", "Vernon Dursley", "inferred"),
    )
    section = _section("one", 0, "Chapter 1", (b_suppressed, b_surnamesake, b_possessive, b_preposition, b_quoted_apos))
    concepts = (
        _concept("c-dudley", "Dudley Dursley", "Дадли", TermStatus.APPROVED),
        _concept("c-petunia", "Petunia Dursley", "Петуния Дёрсли", TermStatus.APPROVED),
        _concept("c-harry", "Harry Potter", "Гарри Поттер", TermStatus.APPROVED),
        _concept("c-vernon", "Vernon Dursley", "Вернон Дёрсли", TermStatus.APPROVED),
    )
    layout = build_book_layout(
        _inputs(
            _document((section,)),
            analyses=(_analysis("a-one", section.id, plan=_plan(facts=facts)),),
            concepts=concepts,
        )
    )
    units = layout.chapters[section.id].units

    assert units[b_suppressed.id][0].speaker is None
    assert units[b_suppressed.id][0].notes == ()
    assert units[b_surnamesake.id][0].speaker == "Петуния Дёрсли"
    assert units[b_surnamesake.id][0].notes[0].note.body == ("Говорит Петуния Дёрсли",)
    assert units[b_possessive.id][0].speaker == "Гарри Поттер"
    assert units[b_possessive.id][0].notes[0].note.body == ("Говорит Гарри Поттер",)
    assert units[b_preposition.id][0].speaker == "Дадли"
    assert units[b_preposition.id][0].notes[0].note.body == ("Говорит Дадли",)
    assert units[b_quoted_apos.id][0].speaker == "Вернон Дёрсли"
    assert units[b_quoted_apos.id][0].notes[0].note.body == ("Говорит Вернон Дёрсли",)


def test_standalone_ipa_lemma_dedup_a1_filter_and_chapter_budget() -> None:
    """WP1: standalone IPA deduplicates by lemma, skips trivial A1, caps at 15/ch; attached bypasses."""
    from linguary.application.layout.book import MAX_STANDALONE_IPA_PER_CHAPTER

    assert MAX_STANDALONE_IPA_PER_CHAPTER == 15

    words = [f"quux{chr(ord('a') + idx)}" for idx in range(18)]
    neutral_pad = " " + " ".join(["quietly"] * 155)
    b_ch1_lemma = _block("one", 0, "He would whisper, whispered, whispering softly.")
    b_ch1_a1 = _block("one", 1, "The cat read a book.")
    b_ch1_attached = _block("one", 2, "The cat yawned loudly.")
    b_ch1_budget = tuple(
        _block("one", 3 + i, f"Rare {w} appeared{neutral_pad}.") for i, w in enumerate(words)
    )
    b_ch2 = _block("two", 0, f"Another whisper and {words[16]} and {words[17]} arrived.")

    sec1 = _section("one", 0, "Chapter 1", (b_ch1_lemma, b_ch1_a1, b_ch1_attached, *b_ch1_budget))
    sec2 = _section("two", 1, "Chapter 2", (b_ch2,))

    def _p(blk: DocumentBlock, word: str, ipa: str, hint_id: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            hint_id,
            PronunciationEvidence(
                "synthetic", "v1", f"e-{hint_id}", "s-1", "noun", word, ipa, "Synthetic"
            ),
        )

    results: dict[str, BlockProcessingResult] = {
        b_ch1_lemma.id: BlockProcessingResult(
            b_ch1_lemma.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _p(b_ch1_lemma, "whisper", "wˈɪspɐ", "h-wh1"),
                _p(b_ch1_lemma, "whispered", "wˈɪspəd", "h-wh2"),
                _p(b_ch1_lemma, "whispering", "wˈɪspəɹɪŋ", "h-wh3"),
            ),
        ),
        b_ch1_a1.id: BlockProcessingResult(
            b_ch1_a1.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _p(b_ch1_a1, "cat", "kˈæt", "h-cat"),
                _p(b_ch1_a1, "book", "bˈʊk", "h-book"),
            ),
        ),
        b_ch1_attached.id: BlockProcessingResult(
            b_ch1_attached.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("cat", "кот"),
                GlossaryHint("to yawn", "зевать"),
            ),
            pronunciation_assistances=(
                _p(b_ch1_attached, "cat", "kˈæt", "h-cat-att"),
                _p(b_ch1_attached, "yawned", "jˈɔːnd", "h-yawn-att"),
            ),
        ),
    }
    for idx, (blk, w) in enumerate(zip(b_ch1_budget, words, strict=True)):
        results[blk.id] = BlockProcessingResult(
            blk.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_p(blk, w, "kəˈnɜːl", f"h-q{idx}"),),
        )
    results[b_ch2.id] = BlockProcessingResult(
        b_ch2.id,
        BlockTreatment.READ_AS_IS,
        pronunciation_assistances=(
            _p(b_ch2, "whisper", "wˈɪspɐ", "h-wh-ch2"),
            _p(b_ch2, words[16], "kəˈnɜːl", "h-q16-ch2"),
            _p(b_ch2, words[17], "kəˈnɜːl", "h-q17-ch2"),
        ),
    )

    layout = build_book_layout(_inputs(_document((sec1, sec2)), results=results))

    # Only the first inflection of whisper is kept, labeled Произношение.
    lemma_notes = _notes(layout, b_ch1_lemma.id)
    assert len(lemma_notes) == 1
    assert lemma_notes[0].term == "whisper"
    assert lemma_notes[0].ipa == "/ˈwɪspə/"
    assert lemma_notes[0].labels == ("Произношение.",)
    assert lemma_notes[0].is_standalone_ipa is True

    # Trivial A1 standalone IPA notes are dropped.
    assert _notes(layout, b_ch1_a1.id) == ()

    # Attached IPA on hints bypasses A1 stoplist and records ipa_form when inflected.
    attached_notes = _notes(layout, b_ch1_attached.id)
    assert len(attached_notes) == 2
    assert attached_notes[0].term == "cat" and attached_notes[0].ipa == "/kæt/"
    assert attached_notes[0].ipa_form is None and attached_notes[0].is_standalone_ipa is False
    assert attached_notes[1].term == "to yawn" and attached_notes[1].ipa == "/jɔːnd/"
    assert attached_notes[1].ipa_form == "yawned" and attached_notes[1].is_standalone_ipa is False

    # Chapter 1 standalone total is capped at MAX_STANDALONE_IPA_PER_CHAPTER = 15 (1 whisper + 14 quux).
    ch1_standalone = [
        item.note
        for grouped in layout.chapters[sec1.id].units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa
    ]
    assert len(ch1_standalone) == MAX_STANDALONE_IPA_PER_CHAPTER

    # Chapter 2 skips whisper and words[16] (already shown in ch1), while words[17]
    # (dropped by the ch1 quintile budget) remains eligible and is shown once in ch2.
    ch2_notes = _notes(layout, b_ch2.id)
    assert [note.term for note in ch2_notes] == [words[17]]
    assert ch2_notes[0].is_standalone_ipa is True


def test_standalone_ipa_quintile_distribution_and_phonetic_difficulty_ranking() -> None:
    """50-block chapter with 30 standalone IPA candidates (6/quintile) selects 3 per quintile by difficulty."""
    from linguary.application.layout.book import MAX_STANDALONE_IPA_PER_CHAPTER
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    hard_pool = [
        ("colonel", "kˈɜːnəl"),
        ("moustache", "məstˈɑːʃ"),
        ("draught", "dɹˈɑːft"),
        ("queue", "kjˈuː"),
        ("cupboard", "kˈʌbəd"),
        ("whistle", "wˈɪsəl"),
        ("aisle", "ˈaɪl"),
        ("salmon", "sˈæmən"),
        ("biscuit", "bˈɪskɪt"),
        ("sword", "sˈɔːd"),
        ("debt", "dˈɛt"),
        ("doubt", "dˈaʊt"),
        ("castle", "kˈɑːsəl"),
        ("knitting", "nˈɪtɪŋ"),
        ("bury", "bˈɛɹi"),
    ]
    easy_pool = [
        ("lantern", "lˈæntən"),
        ("sunset", "sˈʌnsɛt"),
        ("goblet", "ɡˈɒblət"),
        ("cauldron", "kˈɔːldɹən"),
        ("parchment", "pˈɑːtʃmənt"),
        ("mantel", "mˈæntəl"),
        ("bunk", "bˈʌŋk"),
        ("plump", "plˈʌmp"),
        ("crust", "kɹˈʌst"),
        ("brisk", "bɹˈɪsk"),
        ("clump", "klˈʌmp"),
        ("plank", "plˈæŋk"),
        ("tramp", "tɹˈæmp"),
        ("flank", "flˈæŋk"),
        ("frost", "fɹˈɒst"),
    ]

    blocks: list[DocumentBlock] = []
    results: dict[str, BlockProcessingResult] = {}
    hard_by_quintile: dict[int, set[str]] = {q: set() for q in range(5)}

    def _p(blk: DocumentBlock, word: str, ipa: str, hint_id: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            hint_id,
            PronunciationEvidence(
                "synthetic", "v1", f"e-{hint_id}", "s-1", "noun", word, ipa, "Synthetic"
            ),
        )

    neutral_pad = " " + " ".join(["calmly"] * 55)
    for block_idx in range(50):
        q = block_idx // 10
        offset = block_idx % 10
        if offset < 3:
            word, ipa = easy_pool[q * 3 + offset]
            blk = _block("ch1", block_idx, f"Plain sentence with {word} inside{neutral_pad}.")
            results[blk.id] = BlockProcessingResult(
                blk.id,
                BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(_p(blk, word, ipa, f"easy-{block_idx}"),),
            )
        elif offset < 6:
            word, ipa = hard_pool[q * 3 + (offset - 3)]
            hard_by_quintile[q].add(word)
            blk = _block("ch1", block_idx, f"Tricky sentence with {word} inside{neutral_pad}.")
            results[blk.id] = BlockProcessingResult(
                blk.id,
                BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(_p(blk, word, ipa, f"hard-{block_idx}"),),
            )
        else:
            blk = _block("ch1", block_idx, f"Filler sentence number {block_idx}{neutral_pad}.")
            results[blk.id] = BlockProcessingResult(blk.id, BlockTreatment.READ_AS_IS)
        blocks.append(blk)

    sec = _section("ch1", 0, "Chapter 1", tuple(blocks))
    layout = build_book_layout(_inputs(_document((sec,)), results=results))

    chosen_by_quintile: dict[int, set[str]] = {q: set() for q in range(5)}
    for block_idx, blk in enumerate(blocks):
        for note in _notes(layout, blk.id):
            if note.is_standalone_ipa and note.term is not None:
                chosen_by_quintile[block_idx // 10].add(note.term)

    total_chosen = sum(len(words) for words in chosen_by_quintile.values())
    assert total_chosen == MAX_STANDALONE_IPA_PER_CHAPTER
    for q in range(5):
        assert len(chosen_by_quintile[q]) == 3
        assert chosen_by_quintile[q] == hard_by_quintile[q]


def test_repeated_verbs_capped_across_15_chapters_and_never_reintroduced_on_translate() -> None:
    """`to gasp`/`to stare` across ch 1, 2, 5, 9, 13, 17 show <= 3 times and never return on TRANSLATE."""
    gasp_h = GlossaryHint("to gasp", "ахнуть", "Громко вдохнуть от удивления.")
    stare_h = GlossaryHint("to stare", "уставиться", "Смотреть пристально.")
    chapter_anchors = {
        2: GlossaryHint("goblet", "кубок", "Большая чаша."),
        9: GlossaryHint("cauldron", "котёл", "Металлический котёл."),
        13: GlossaryHint("parchment", "пергамент", "Лист пергамента."),
        17: GlossaryHint("lantern", "фонарь", "Ручной фонарь."),
    }

    results: dict[str, BlockProcessingResult] = {}
    sections: list[DocumentSection] = []
    tracked_blocks: dict[int, DocumentBlock] = {}
    translate_recheck_blocks: dict[int, DocumentBlock] = {}

    for ch_num in range(1, 18):
        blks: list[DocumentBlock] = []
        if ch_num == 1:
            blk = _block(f"c{ch_num}", 0, "He gasped and stared at the door.")
            results[blk.id] = BlockProcessingResult(
                blk.id,
                BlockTreatment.TRANSLATE,
                translated_text="Он ахнул и уставился на дверь.",
                glossary_hints=(gasp_h, stare_h),
            )
            blks.append(blk)
            tracked_blocks[ch_num] = blk
        elif ch_num == 2:
            other_h = chapter_anchors[ch_num]
            blk = _block(f"c{ch_num}", 0, f"She gasped and stared beside the {other_h.original}.")
            results[blk.id] = BlockProcessingResult(
                blk.id,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(gasp_h, stare_h, other_h),
            )
            blks.append(blk)
            tracked_blocks[ch_num] = blk
        elif ch_num == 5:
            blk = _block(f"c{ch_num}", 0, "They gasped and stared at the ceiling.")
            results[blk.id] = BlockProcessingResult(
                blk.id,
                BlockTreatment.TRANSLATE,
                translated_text="Они ахнули и уставились в потолок.",
                glossary_hints=(gasp_h, stare_h),
            )
            blks.append(blk)
            tracked_blocks[ch_num] = blk
        elif ch_num in (9, 13, 17):
            other_h = chapter_anchors[ch_num]
            tr_blk = _block(f"c{ch_num}", 0, "He gasped and stared in translation.")
            results[tr_blk.id] = BlockProcessingResult(
                tr_blk.id,
                BlockTreatment.TRANSLATE,
                translated_text="Он ахнул и уставился в переводе.",
                glossary_hints=(gasp_h, stare_h),
            )
            gl_blk = _block(f"c{ch_num}", 1, f"She gasped and stared beside the {other_h.original}.")
            results[gl_blk.id] = BlockProcessingResult(
                gl_blk.id,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(gasp_h, stare_h, other_h),
            )
            blks.extend([tr_blk, gl_blk])
            translate_recheck_blocks[ch_num] = tr_blk
            tracked_blocks[ch_num] = gl_blk
        else:
            # Pad enough filler blocks to stay outside the 20-block local window.
            for idx in range(25):
                f_blk = _block(f"c{ch_num}", idx, f"Filler paragraph {ch_num}-{idx}.")
                results[f_blk.id] = BlockProcessingResult(f_blk.id, BlockTreatment.READ_AS_IS)
                blks.append(f_blk)
        # Ensure gap > 20 blocks between chapter 1 and chapter 2 as well.
        if ch_num in (1, 2, 5):
            for idx in range(1, 23):
                f_blk = _block(f"c{ch_num}", idx, f"Chapter {ch_num} filler {idx}.")
                results[f_blk.id] = BlockProcessingResult(f_blk.id, BlockTreatment.READ_AS_IS)
                blks.append(f_blk)
        sections.append(_section(f"c{ch_num}", ch_num - 1, f"Chapter {ch_num}", tuple(blks)))

    layout = build_book_layout(_inputs(_document(tuple(sections)), results=results))

    # Never shown again on TRANSLATE after chapter 1.
    assert _notes(layout, tracked_blocks[5].id) == ()
    for ch_num in (9, 13, 17):
        assert _notes(layout, translate_recheck_blocks[ch_num].id) == ()

    # Count total appearances of `to gasp` and `to stare` across the whole book.
    gasp_shown_chapters: list[int] = []
    stare_shown_chapters: list[int] = []
    for ch_num, blk in tracked_blocks.items():
        terms = {n.term for n in _notes(layout, blk.id)}
        if "to gasp" in terms:
            gasp_shown_chapters.append(ch_num)
        if "to stare" in terms:
            stare_shown_chapters.append(ch_num)

    assert gasp_shown_chapters == [1, 2, 9]
    assert stare_shown_chapters == [1, 2, 9]


def test_late_chapter_core_a2_suppression_respects_rx5_translate_vs_glossary_only() -> None:
    """In ch 6+ for A2, single-word `is_core_a2_word` drops unconditionally on TRANSLATE,
    but on GLOSSARY_ONLY only when `key in history` (first appearances of homonyms stay!)."""
    mirror_bare = GlossaryHint("mirror", "зеркало")
    mirror_verb = GlossaryHint("to mirror", "отражать")
    mirror_art = GlossaryHint("the mirror", "зеркало")
    goblet_h = GlossaryHint("goblet", "кубок")
    first_time_core = (
        GlossaryHint("boils", "нарывы"),
        GlossaryHint("to duck", "пригнуться"),
        GlossaryHint("to jam", "заклинить"),
        GlossaryHint("to inch", "медленно продвигаться"),
        GlossaryHint("jumper", "свитер"),
        GlossaryHint("to manage", "справляться"),
    )

    results: dict[str, BlockProcessingResult] = {}
    sections: list[DocumentSection] = []
    blocks_by_key: dict[str, DocumentBlock] = {}

    for ch_num in range(1, 18):
        blks: list[DocumentBlock] = []
        if ch_num == 6:
            tr_blk = _block("c6", 0, "The mirror seemed to mirror the mirror beside the goblet.")
            results[tr_blk.id] = BlockProcessingResult(
                tr_blk.id,
                BlockTreatment.TRANSLATE,
                translated_text="Зеркало отражало зеркало рядом с кубком.",
                glossary_hints=(mirror_bare, mirror_verb, mirror_art, goblet_h),
            )
            blks.append(tr_blk)
            blocks_by_key["ch6_tr"] = tr_blk
        elif ch_num == 7:
            gl_new = _block(
                "c7",
                0,
                "He had boils, had to duck, tried to jam the bolt, had to inch past, tore his jumper, and tried to manage beside a goblet.",
            )
            results[gl_new.id] = BlockProcessingResult(
                gl_new.id,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(*first_time_core, goblet_h),
            )
            blks.append(gl_new)
            blocks_by_key["ch7_gl_first"] = gl_new
        elif ch_num == 12:
            gl_mirror_first = _block("c12", 0, "Harry stood before the mirror beside a goblet.")
            results[gl_mirror_first.id] = BlockProcessingResult(
                gl_mirror_first.id,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(mirror_bare, goblet_h),
            )
            blks.append(gl_mirror_first)
            blocks_by_key["ch12_gl_mirror_first"] = gl_mirror_first
        elif ch_num == 17:
            gl_mirror_repeat = _block("c17", 0, "The mirror gleamed beside the goblet.")
            results[gl_mirror_repeat.id] = BlockProcessingResult(
                gl_mirror_repeat.id,
                BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=(mirror_bare, goblet_h),
            )
            blks.append(gl_mirror_repeat)
            blocks_by_key["ch17_gl_mirror_repeat"] = gl_mirror_repeat
        else:
            f_blk = _block(f"c{ch_num}", 0, f"Plain chapter {ch_num}.")
            results[f_blk.id] = BlockProcessingResult(f_blk.id, BlockTreatment.READ_AS_IS)
            blks.append(f_blk)
        sections.append(_section(f"c{ch_num}", ch_num - 1, f"Chapter {ch_num}", tuple(blks)))

    layout = build_book_layout(
        _inputs(_document(tuple(sections)), results=results, reader_level="a2")
    )

    # Ch 6 TRANSLATE: all three forms (`mirror`, `to mirror`, `the mirror`) are dropped; `goblet` kept.
    assert [n.term for n in _notes(layout, blocks_by_key["ch6_tr"].id)] == ["goblet"]

    # Ch 7 GLOSSARY_ONLY: first appearances of core A2 homonyms/verbs NOT in history are preserved!
    ch7_terms = {n.term for n in _notes(layout, blocks_by_key["ch7_gl_first"].id)}
    assert {"boils", "to duck", "to jam", "to inch", "jumper", "to manage"} <= ch7_terms

    # Ch 12 GLOSSARY_ONLY: first appearance of `mirror` (was pre-suppressed in ch 6 so NOT in history) is kept!
    ch12_terms = {n.term for n in _notes(layout, blocks_by_key["ch12_gl_mirror_first"].id)}
    assert "mirror" in ch12_terms

    # Ch 17 GLOSSARY_ONLY: `mirror` IS in history (from ch 12) -> dropped as late-chapter core A2 when goblet is present!
    ch17_terms = {n.term for n in _notes(layout, blocks_by_key["ch17_gl_mirror_repeat"].id)}
    assert "mirror" not in ch17_terms
    assert "goblet" in ch17_terms


def test_glossary_only_smart_reserve_respects_other_visible_help_per_segment() -> None:
    """`GLOSSARY_ONLY` reserve skips rescue for both `count>=3` and recent `count<3` when
    the segment already has visible LanguageNote/FragmentAssistance, but keeps reserve when
    the LanguageNote belongs to an adjacent TRANSLATE segment or has empty body."""
    from linguary.domain import LanguageNote
    from linguary.domain.learning import FragmentAssistance

    gasp_h = GlossaryHint("to gasp", "ахнуть", "Вдохнуть от удивления.")
    cloak_h = GlossaryHint("cloak", "плащ", "Длинная накидка.")
    satchel_h = GlossaryHint("satchel", "ранец", "Кожаная сумка.")

    # Chapter 1: introduce `to gasp` (count=1), `cloak` (count=1), and `satchel` (count=1).
    # Then right within the 20-block local window (count=1 < 3):
    # - b_recent_with_ln: GLOSSARY_ONLY with `cloak` + visible LanguageNote -> NO rescue of `cloak`.
    # - b_recent_with_fa: GLOSSARY_ONLY with `cloak` + visible FragmentAssistance -> NO rescue of `cloak`.
    # - b_recent_no_help: GLOSSARY_ONLY with `cloak` + empty-body LanguageNote -> RESCUES `cloak` compact!
    # - b_mixed_seg: seg 0 TRANSLATE (has LanguageNote), seg 1 GLOSSARY_ONLY (`satchel`, no note in seg 1) -> RESCUES `satchel`!
    b_intro = _block("c1", 0, "He gasped, wrapped his cloak, and lifted his satchel.")
    b_recent_with_ln = _block("c1", 1, "She pulled her cloak tighter and murmured softly.")
    b_recent_with_fa = _block("c1", 2, "He dropped his cloak near the marble arch.")
    b_recent_no_help = _block("c1", 3, "A dark cloak hung on the hook.")
    mixed_text = "He spoke quite oddly in the hall. She clutched her satchel tightly."
    mixed_cut = mixed_text.index(" She clutched")
    b_mixed_seg = _block(
        "c1",
        4,
        mixed_text,
        segments=(BlockSegment(0, mixed_cut, 0), BlockSegment(mixed_cut, len(mixed_text), 1)),
    )

    fa_anchor = _anchor(b_recent_with_fa, "marble arch")
    fa_diff = _difficulty(b_recent_with_fa, "marble arch", "idiom", "d-fa-1")
    fa_plan = _plan(fa_diff)

    c1_fillers = [_block("c1", 5 + i, f"Chapter 1 filler {i}.") for i in range(22)]

    # Chapter 2 & 3: bring `to gasp` to count=3 (`ch1:1`, `ch2:2`, `ch3:3`), then ch4 4th repeat (`count>=3`)
    # on GLOSSARY_ONLY with a visible LanguageNote -> NO rescue of `to gasp`!
    b_c2_gasp = _block("c2", 0, "Ron gasped at the chess board.")
    c2_fillers = [_block("c2", 1 + i, f"Chapter 2 filler {i}.") for i in range(22)]
    b_c3_gasp = _block("c3", 0, "Hermione gasped at the spell.")
    c3_fillers = [_block("c3", 1 + i, f"Chapter 3 filler {i}.") for i in range(22)]
    b_c4_gasp_with_ln = _block("c4", 0, "Harry gasped at the strange riddle on the wall.")

    results: dict[str, BlockProcessingResult] = {
        b_intro.id: BlockProcessingResult(
            b_intro.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он ахнул, закутался в плащ и поднял ранец.",
            glossary_hints=(gasp_h, cloak_h, satchel_h),
        ),
        b_recent_with_ln.id: BlockProcessingResult(
            b_recent_with_ln.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(cloak_h,),
            language_notes=(
                LanguageNote("ln-recent", b_recent_with_ln.id, "murmured softly", "Глагол murmur передаёт тихий шёпот."),
            ),
        ),
        b_recent_with_fa.id: BlockProcessingResult(
            b_recent_with_fa.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(cloak_h,),
            fragment_assistances=(
                FragmentAssistance(
                    fa_diff.id,
                    (fa_diff.required_points[0].id,),
                    "russian_explanation",
                    "Мраморная арка — архитектурный акцент.",
                    (fa_anchor,),
                ),
            ),
        ),
        b_recent_no_help.id: BlockProcessingResult(
            b_recent_no_help.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(cloak_h,),
            # Empty-body note (only stripped reference phrase) must NOT block rescue.
            language_notes=(
                LanguageNote("ln-empty", b_recent_no_help.id, "dark", "Языковая справка"),
            ),
        ),
        b_mixed_seg.id: BlockProcessingResult(
            b_mixed_seg.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он говорил довольно странно в зале.",
            glossary_hints=(satchel_h,),
            language_notes=(
                LanguageNote("ln-seg0", b_mixed_seg.id, "quite oddly", "Наречие quite здесь усиливает значение."),
            ),
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
            segment_translations=("Он говорил довольно странно в зале.", None),
        ),
        b_c2_gasp.id: BlockProcessingResult(
            b_c2_gasp.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(gasp_h,),
        ),
        b_c3_gasp.id: BlockProcessingResult(
            b_c3_gasp.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(gasp_h,),
        ),
        b_c4_gasp_with_ln.id: BlockProcessingResult(
            b_c4_gasp_with_ln.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(gasp_h,),
            language_notes=(
                LanguageNote("ln-c4", b_c4_gasp_with_ln.id, "strange riddle", "Слово riddle означает загадку."),
            ),
        ),
    }
    for f_blk in (*c1_fillers, *c2_fillers, *c3_fillers):
        results[f_blk.id] = BlockProcessingResult(f_blk.id, BlockTreatment.READ_AS_IS)

    sections = (
        _section(
            "c1",
            0,
            "Chapter 1",
            (b_intro, b_recent_with_ln, b_recent_with_fa, b_recent_no_help, b_mixed_seg, *c1_fillers),
        ),
        _section("c2", 1, "Chapter 2", (b_c2_gasp, *c2_fillers)),
        _section("c3", 2, "Chapter 3", (b_c3_gasp, *c3_fillers)),
        _section("c4", 3, "Chapter 4", (b_c4_gasp_with_ln,)),
    )
    layout = build_book_layout(
        _inputs(_document(sections), results=results, analyses=(_analysis("a1", "c1", plan=fa_plan),))
    )

    # Recent `count < 3` with visible LanguageNote or FragmentAssistance: NO rescue of `cloak`.
    assert [n.origin for n in _notes(layout, b_recent_with_ln.id)] == ["language_note"]
    assert [n.origin for n in _notes(layout, b_recent_with_fa.id)] == ["assistance"]

    # Empty-body LanguageNote does NOT count as visible help -> `cloak` IS rescued compact!
    assert [(n.origin, n.term, n.body) for n in _notes(layout, b_recent_no_help.id)] == [
        ("glossary_hint", "cloak", ("плащ",)),
    ]

    # Multi-segment block: LanguageNote in seg 0 (TRANSLATE) does NOT suppress rescue in seg 1 (GLOSSARY_ONLY)!
    mixed_units = layout.chapters["c1"].units[b_mixed_seg.id]
    assert len(mixed_units) == 2
    assert [item.note.origin for item in mixed_units[0].notes] == ["language_note"]
    assert [(item.note.origin, item.note.term, item.note.body) for item in mixed_units[1].notes] == [
        ("glossary_hint", "satchel", ("ранец",)),
    ]

    # 4th repeat (`count >= 3`) on GLOSSARY_ONLY with visible LanguageNote: NO rescue of `to gasp`!
    assert [n.origin for n in _notes(layout, b_c4_gasp_with_ln.id)] == ["language_note"]


def test_build_book_layout_mr1_false_friend_dedup_a1_ipa_irregular_verb_and_quote_verse() -> None:
    """MR 1 integration: false_friend & short lexical dedup, A1 IPA filtering, irregular verb gloss, and QUOTE verse."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    def _note_ev(diff: Difficulty, note: LanguageNote) -> HelpEvidence:
        key = artifact_key(
            "language_note.note",
            note.block_id,
            {
                "original_excerpt": note.original_excerpt,
                "note": note.note,
                "translated_excerpt": note.translated_excerpt,
            },
        )
        return HelpEvidence(diff.id, diff.required_points[0].id, "language_note.note", note.block_id, key, note.note)

    def _pron(blk: DocumentBlock, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                "synthetic", "v1", f"e-{pid}", "s-1", "word", word, ipa, "Synthetic"
            ),
        )

    # Chapter 1: multiline QUOTE verse, irregular verb `clung`, `false_friend` `realise`,
    # short idiom `could do with`, polysemous `smart`, wordplay `Diagon Alley`, and A1 IPA traps.
    c1_verse = _block(
        "c1",
        0,
        "Enter, stranger, but take heed\n"
        "Of what awaits the sin of greed,\n"
        "For those who take, but do not earn,\n"
        "Must pay most dearly in their turn.",
        kind=BlockType.QUOTE,
    )
    c1_clung = _block("c1", 1, "Harry clung to the broom as people would walk past two owls.")
    c1_ff = _block("c1", 2, "He did not realise how smart his coat looked, and he could do with tea.")
    c1_wp = _block("c1", 3, "Welcome to Diagon Alley, where a queue formed.")

    # Chapter 2: repeated `false_friend` `realised`, repeated idiom `could do with`,
    # different-sense `smarting` (vocab), repeated wordplay `Diagon Alley` (must stay!),
    # and standalone A1 words `should`, `through`, `though`, `half`, `know`.
    c2_ff = _block("c2", 0, "She suddenly realised he could do with a coat while his cheek was smarting.")
    c2_wp = _block("c2", 1, "They walked back to Diagon Alley though two people should know half through the queue.")

    d1_ff = _difficulty(c1_ff, "realise", "false_friend", "d1-ff")
    d1_idiom = _difficulty(c1_ff, "could do with", "idiom", "d1-idiom")
    d1_smart = _difficulty(c1_ff, "smart", "vocabulary", "d1-smart")
    d1_wp = _difficulty(c1_wp, "Diagon Alley", "wordplay", "d1-wp")
    d2_ff = _difficulty(c2_ff, "realised", "false_friend", "d2-ff")
    d2_idiom = _difficulty(c2_ff, "could do with", "idiom", "d2-idiom")
    d2_smart = _difficulty(c2_ff, "smarting", "vocabulary", "d2-smart")
    d2_wp = _difficulty(c2_wp, "Diagon Alley", "wordplay", "d2-wp")

    p1 = _plan(d1_ff, d1_idiom, d1_smart, d1_wp)
    p2 = _plan(d2_ff, d2_idiom, d2_smart, d2_wp)

    n1_ff = LanguageNote("ln1-ff", c1_ff.id, "realise", "realise — понимать, а не «реализовывать».", "понимать")
    n1_idiom = LanguageNote("ln1-id", c1_ff.id, "could do with", "could do with — не помешало бы.", "не помешало бы")
    n1_smart = LanguageNote("ln1-sm", c1_ff.id, "smart", "В британском английском smart — нарядный.", "нарядный")
    n1_wp = LanguageNote("ln1-wp", c1_wp.id, "Diagon Alley", "Созвучно с diagonally — «по диагонали».")

    n2_ff = LanguageNote("ln2-ff", c2_ff.id, "realised", "realised — осознала, а не «реализовала».", "осознала")
    n2_idiom = LanguageNote("ln2-id", c2_ff.id, "could do with", "Оборот could do with — не помешал бы.", "не помешал бы")
    n2_smart = LanguageNote("ln2-sm", c2_ff.id, "smarting", "Глагол to smart — саднить, щипать.", "саднила")
    n2_wp = LanguageNote("ln2-wp", c2_wp.id, "Diagon Alley", "Повтор игры слов с diagonally.")

    results = {
        c1_verse.id: BlockProcessingResult(
            c1_verse.id,
            BlockTreatment.TRANSLATE,
            translated_text="Войди, чужак, но помни впредь,\nЧто ждёт за алчность грозный суд,\nВедь те, кто взял, не смев успеть,\nРасплату тяжкую найдут.",
        ),
        c1_clung.id: BlockProcessingResult(
            c1_clung.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to cling", "цепляться"),),
            pronunciation_assistances=(
                _pron(c1_clung, "people", "ˈpiːpəl", "p-people"),
                _pron(c1_clung, "would", "wʊd", "p-would"),
                _pron(c1_clung, "walk", "wɔːk", "p-walk"),
                _pron(c1_clung, "two", "tuː", "p-two"),
            ),
        ),
        c1_ff.id: BlockProcessingResult(
            c1_ff.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он не мог понять, каким нарядным было пальто, и ему бы не помешало бы чаю.",
            language_notes=(n1_ff, n1_idiom, n1_smart),
            content_evidence=ContentEvidence(
                p1.sha256,
                (_note_ev(d1_ff, n1_ff), _note_ev(d1_idiom, n1_idiom), _note_ev(d1_smart, n1_smart)),
            ),
        ),
        c1_wp.id: BlockProcessingResult(
            c1_wp.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(n1_wp,),
            content_evidence=ContentEvidence(p1.sha256, (_note_ev(d1_wp, n1_wp),)),
            pronunciation_assistances=(_pron(c1_wp, "queue", "kjuː", "p-queue"),),
        ),
        c2_ff.id: BlockProcessingResult(
            c2_ff.id,
            BlockTreatment.TRANSLATE,
            translated_text="Она вдруг осознала, что ему не помешал бы плащ, а щека саднила.",
            language_notes=(n2_ff, n2_idiom, n2_smart),
            content_evidence=ContentEvidence(
                p2.sha256,
                (_note_ev(d2_ff, n2_ff), _note_ev(d2_idiom, n2_idiom), _note_ev(d2_smart, n2_smart)),
            ),
        ),
        c2_wp.id: BlockProcessingResult(
            c2_wp.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(n2_wp,),
            content_evidence=ContentEvidence(p2.sha256, (_note_ev(d2_wp, n2_wp),)),
            pronunciation_assistances=(
                _pron(c2_wp, "though", "ðəʊ", "p-though"),
                _pron(c2_wp, "should", "ʃʊd", "p-should"),
                _pron(c2_wp, "know", "nəʊ", "p-know"),
                _pron(c2_wp, "half", "hɑːf", "p-half"),
                _pron(c2_wp, "through", "θruː", "p-through"),
            ),
        ),
    }
    sections = (
        _section("c1", 0, "Chapter 1", (c1_verse, c1_clung, c1_ff, c1_wp)),
        _section("c2", 1, "Chapter 2", (c2_ff, c2_wp)),
    )
    analyses = (_analysis("a1", "c1", plan=p1), _analysis("a2", "c2", plan=p2))

    layout = build_book_layout(
        LayoutInputs(_document(sections), results, analyses, (), reader_level="a2")
    )

    # 1. Multiline QUOTE verse rendered as poem unit with translation.
    verse_units = layout.chapters["c1"].units[c1_verse.id]
    assert len(verse_units) == 1
    assert verse_units[0].lines is True
    assert verse_units[0].translation is not None

    # 2. Irregular verb gloss pairs `to cling` with `clung`; high-frequency A1 words dropped from standalone IPA.
    clung_notes = _notes(layout, c1_clung.id)
    assert [(n.term, n.body) for n in clung_notes] == [("to cling (clung)", ("цепляться",))]

    # 3. `realise`/`realised` (false_friend) and `could do with` (idiom) shown once;
    #    different-sense `smart` («нарядный») vs `smarting` («саднила») both stay;
    #    `wordplay` (`Diagon Alley`) is never collapsed.
    assert len(_notes(layout, c1_ff.id)) == 3
    c2_ff_notes = _notes(layout, c2_ff.id)
    assert [n.body for n in c2_ff_notes] == [("Глагол to smart — саднить, щипать.",)]
    assert len(_notes(layout, c1_wp.id)) == 2  # wordplay + standalone IPA `queue`
    assert [n.term for n in _notes(layout, c1_wp.id) if n.is_standalone_ipa] == ["queue"]
    assert [n.body for n in _notes(layout, c2_wp.id) if not n.is_standalone_ipa] == [("Повтор игры слов с diagonally.",)]

    # 4. None of the filtered high-frequency A1 words appear as standalone IPA anywhere in the book.
    standalone_terms = {
        item.note.term
        for chapter in layout.chapters.values()
        for grouped in chapter.units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa
    }
    assert standalone_terms == {"queue", "though", "through"}


def test_lexical_note_dedup_preserves_distinct_senses_on_read_as_is_and_with_ru_stopwords() -> None:
    """Short `vocabulary`/`idiom` notes keep a 2nd distinct sense even with `translated_excerpt=None` or shared Russian stopwords."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    def _note_ev(diff: Difficulty, note: LanguageNote) -> HelpEvidence:
        key = artifact_key(
            "language_note.note",
            note.block_id,
            {
                "original_excerpt": note.original_excerpt,
                "note": note.note,
                "translated_excerpt": note.translated_excerpt,
            },
        )
        return HelpEvidence(diff.id, diff.required_points[0].id, "language_note.note", note.block_id, key, note.note)

    # Case 1: READ_AS_IS / GLOSSARY_ONLY (`translated_excerpt=None`) — distinct senses of `smart` and `make out`,
    # plus same-sense repeat of `could do with` (still collapsed via `note.note` stems).
    c1_read = _block("c1", 0, "He wore a smart coat and could do with tea, unable to make out the sign.")
    c2_read = _block("c2", 0, "His cheek was smarting, he could do with rest, and she tried to make out a story.")
    # Case 2: TRANSLATE with multi-word `translated_excerpt` sharing Russian pronoun stopword `его`!
    c1_tr = _block("c1", 1, "He could not make out his writing.")
    c2_tr = _block("c2", 1, "He tried to make out a clever excuse.")

    d1_smart = _difficulty(c1_read, "smart", "vocabulary", "d1-smart")
    d1_cdw = _difficulty(c1_read, "could do with", "idiom", "d1-cdw")
    d1_mo_r = _difficulty(c1_read, "make out", "idiom", "d1-mo-r")
    d2_smart = _difficulty(c2_read, "smarting", "vocabulary", "d2-smart")
    d2_cdw = _difficulty(c2_read, "could do with", "idiom", "d2-cdw")
    d2_mo_r = _difficulty(c2_read, "make out", "idiom", "d2-mo-r")
    d1_pick = _difficulty(c1_tr, "make out", "idiom", "d1-pick")
    d2_pick = _difficulty(c2_tr, "make out", "idiom", "d2-pick")

    # Separate book for Case 1 (READ_AS_IS / GLOSSARY_ONLY, `translated_excerpt=None`).
    p1_r = _plan(d1_smart, d1_cdw, d1_mo_r)
    p2_r = _plan(d2_smart, d2_cdw, d2_mo_r)
    n1_smart = LanguageNote("n1-sm", c1_read.id, "smart", "В британском английском слово smart здесь означает «нарядный, опрятный».")
    n1_cdw = LanguageNote("n1-cdw", c1_read.id, "could do with", "Оборот could do with означает «не помешало бы».")
    n1_mo_r = LanguageNote("n1-mo", c1_read.id, "make out", "Фразовый глагол make out здесь значит «разобрать, разглядеть».")
    n2_smart = LanguageNote("n2-sm", c2_read.id, "smarting", "Глагол smart здесь означает «саднить, щипать от боли».")
    n2_cdw = LanguageNote("n2-cdw", c2_read.id, "could do with", "Выражение could do with — «не помешало бы», пригодилось бы.")
    n2_mo_r = LanguageNote("n2-mo", c2_read.id, "make out", "Фразовый глагол make out здесь значит «выдумать, сочинить».")

    layout_read = build_book_layout(
        LayoutInputs(
            _document((_section("c1", 0, "Chapter 1", (c1_read,)), _section("c2", 1, "Chapter 2", (c2_read,)))),
            {
                c1_read.id: BlockProcessingResult(
                    c1_read.id,
                    BlockTreatment.READ_AS_IS,
                    language_notes=(n1_smart, n1_cdw, n1_mo_r),
                    content_evidence=ContentEvidence(
                        p1_r.sha256,
                        (_note_ev(d1_smart, n1_smart), _note_ev(d1_cdw, n1_cdw), _note_ev(d1_mo_r, n1_mo_r)),
                    ),
                ),
                c2_read.id: BlockProcessingResult(
                    c2_read.id,
                    BlockTreatment.GLOSSARY_ONLY,
                    glossary_hints=(GlossaryHint("cheek", "щека"),),
                    language_notes=(n2_smart, n2_cdw, n2_mo_r),
                    content_evidence=ContentEvidence(
                        p2_r.sha256,
                        (_note_ev(d2_smart, n2_smart), _note_ev(d2_cdw, n2_cdw), _note_ev(d2_mo_r, n2_mo_r)),
                    ),
                ),
            },
            (_analysis("a1", "c1", plan=p1_r), _analysis("a2", "c2", plan=p2_r)),
            (),
            reader_level="a2",
        )
    )
    assert len(_notes(layout_read, c1_read.id)) == 3
    c2_read_bodies = [n.body[0] for n in _notes(layout_read, c2_read.id) if n.origin == "language_note"]
    assert len(c2_read_bodies) == 2
    assert any("саднить" in body for body in c2_read_bodies)
    assert any("выдумать" in body for body in c2_read_bodies)
    assert not any("помешало" in body for body in c2_read_bodies)

    # Separate book for Case 2 (TRANSLATE with shared stopword `его` in `translated_excerpt`).
    p1_t = _plan(d1_pick)
    p2_t = _plan(d2_pick)
    n1_tr = LanguageNote("n1-tr", c1_tr.id, "make out", "Разобрать почерк.", "не мог его разобрать")
    n2_tr = LanguageNote("n2-tr", c2_tr.id, "make out", "Выдумать оправдание.", "он его выдумал")
    layout_tr = build_book_layout(
        LayoutInputs(
            _document((_section("c1", 0, "Chapter 1", (c1_tr,)), _section("c2", 1, "Chapter 2", (c2_tr,)))),
            {
                c1_tr.id: BlockProcessingResult(
                    c1_tr.id,
                    BlockTreatment.TRANSLATE,
                    translated_text="Он не мог его разобрать.",
                    language_notes=(n1_tr,),
                    content_evidence=ContentEvidence(p1_t.sha256, (_note_ev(d1_pick, n1_tr),)),
                ),
                c2_tr.id: BlockProcessingResult(
                    c2_tr.id,
                    BlockTreatment.TRANSLATE,
                    translated_text="Он его выдумал.",
                    language_notes=(n2_tr,),
                    content_evidence=ContentEvidence(p2_t.sha256, (_note_ev(d2_pick, n2_tr),)),
                ),
            },
            (_analysis("a1", "c1", plan=p1_t), _analysis("a2", "c2", plan=p2_t)),
            (),
            reader_level="a2",
        )
    )
    assert [n.body for n in _notes(layout_tr, c1_tr.id)] == [("Разобрать почерк.",)]
    assert [n.body for n in _notes(layout_tr, c2_tr.id)] == [("Выдумать оправдание.",)]

    # Case 3: when no Russian content stems survive stopword filtering, do not suppress 2nd sense (cap stays 2).
    c3_en = _block("c3", 0, "He tried to make out again.")
    d3_en = _difficulty(c3_en, "make out", "idiom", "d3-en")
    p1_en = _plan(d1_pick)
    p2_en = _plan(d2_pick)
    p3_en = _plan(d3_en)
    n1_en = LanguageNote("n1-en", c1_tr.id, "make out", "See clearly.")
    n2_en = LanguageNote("n2-en", c2_tr.id, "make out", "Invent a claim.")
    n3_en = LanguageNote("n3-en", c3_en.id, "make out", "Third repetition capped.")
    layout_en = build_book_layout(
        LayoutInputs(
            _document(
                (
                    _section("c1", 0, "Chapter 1", (c1_tr,)),
                    _section("c2", 1, "Chapter 2", (c2_tr,)),
                    _section("c3", 2, "Chapter 3", (c3_en,)),
                )
            ),
            {
                c1_tr.id: BlockProcessingResult(
                    c1_tr.id, BlockTreatment.READ_AS_IS, language_notes=(n1_en,),
                    content_evidence=ContentEvidence(p1_en.sha256, (_note_ev(d1_pick, n1_en),)),
                ),
                c2_tr.id: BlockProcessingResult(
                    c2_tr.id, BlockTreatment.READ_AS_IS, language_notes=(n2_en,),
                    content_evidence=ContentEvidence(p2_en.sha256, (_note_ev(d2_pick, n2_en),)),
                ),
                c3_en.id: BlockProcessingResult(
                    c3_en.id, BlockTreatment.READ_AS_IS, language_notes=(n3_en,),
                    content_evidence=ContentEvidence(p3_en.sha256, (_note_ev(d3_en, n3_en),)),
                ),
            },
            (_analysis("a1", "c1", plan=p1_en), _analysis("a2", "c2", plan=p2_en), _analysis("a3", "c3", plan=p3_en)),
            (),
            reader_level="a2",
        )
    )
    assert len(_notes(layout_en, c1_tr.id)) == 1
    assert len(_notes(layout_en, c2_tr.id)) == 1
    assert _notes(layout_en, c3_en.id) == ()


def test_glossary_approved_ipa_overrides_earlier_unselected_lexicon_candidate_of_same_lemma() -> None:
    """MR 5b blocker 3: early lexicon `potter` in block 1 must not block `glossary_approved` `Potter` in block 2."""
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
        PronunciationAssistance,
        PronunciationEvidence,
    )

    b1 = _block("c1", 0, "The potter shaped a bowl on the wheel.")
    b2 = _block("c1", 1, "Potter walked into the great hall.")
    b3 = _block("c1", 2, "Potter sat down quietly.")

    lex_start = b1.text.index("potter")
    lex_potter = PronunciationAssistance(
        SourceAnchor(b1.id, lex_start, lex_start + len("potter"), "potter"),
        "potter",
        "ˈpɒtə",
        "uk",
        "ph-lex-potter",
        PronunciationEvidence(
            source_id="wiktionary-kaikki",
            source_version="wiktionary-kaikki@2026-10-30:parser-1",
            entry_id="uk:1:potter",
            sense_id=None,
            part_of_speech=None,
            dictionary_form="potter",
            dictionary_ipa="ˈpɒtə",
            attribution="Wiktionary / Kaikki",
            kind="lexicon_form",
            license_id="CC-BY-SA-4.0",
            source_uri="https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz",
        ),
    )

    gl_evidence = PronunciationEvidence(
        source_id=GLOSSARY_PRONUNCIATION_SOURCE_ID,
        source_version=GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
        entry_id="glossary:Potter:uk",
        sense_id=None,
        part_of_speech=None,
        dictionary_form="Potter",
        dictionary_ipa="ˈpəʊtə",
        attribution=GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        kind="glossary_approved",
    )
    gl_potter_b2 = PronunciationAssistance(
        SourceAnchor(b2.id, 0, len("Potter"), "Potter"),
        "Potter",
        "ˈpəʊtə",
        "uk",
        "ph-gl-potter",
        gl_evidence,
    )
    gl_potter_b3 = PronunciationAssistance(
        SourceAnchor(b3.id, 0, len("Potter"), "Potter"),
        "Potter",
        "ˈpəʊtə",
        "uk",
        "ph-gl-potter",
        gl_evidence,
    )

    layout = build_book_layout(
        LayoutInputs(
            _document((_section("c1", 0, "Chapter 1", (b1, b2, b3)),)),
            {
                b1.id: BlockProcessingResult(
                    b1.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(lex_potter,)
                ),
                b2.id: BlockProcessingResult(
                    b2.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(gl_potter_b2,)
                ),
                b3.id: BlockProcessingResult(
                    b3.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(gl_potter_b3,)
                ),
            },
            (_analysis("a1", "c1"),),
            (),
            reader_level="a2",
        )
    )

    # Earlier unselected lexicon `potter` in b1 is purged once `glossary_approved` `Potter` in b2 claims the lemma.
    assert _notes(layout, b1.id) == ()
    b2_notes = _notes(layout, b2.id)
    assert len(b2_notes) == 1
    assert b2_notes[0].is_standalone_ipa is True
    assert b2_notes[0].term == "Potter"
    assert b2_notes[0].ipa == "/ˈpəʊtə/"
    # Subsequent mention in b3 is deduplicated by seen_ipa_lemmas.
    assert _notes(layout, b3.id) == ()


def test_cross_channel_language_note_suppresses_later_glossary_hint_with_rescue_and_same_block_safety() -> None:
    """MR 4: earlier short lexical LanguageNote in the same chapter suppresses later GlossaryHint,
    while preserving `glossary_only_rescue_by_bucket`, same-block complementary notes, and next-chapter hints."""
    from linguary.domain import LanguageNote

    # Chapter 1:
    # - b0: short lexical LanguageNote on `whispered` & `muttered` (puts term:whisper, term:mutter in grammar_history)
    # - b1: TRANSLATE with GlossaryHint `to whisper` -> suppressed
    # - b2: GLOSSARY_ONLY with `to whisper` + `cauldron` -> `to whisper` suppressed, `cauldron` kept
    # - b3: GLOSSARY_ONLY with sole `to whisper` (no other help) -> rescued compact (note stripped)
    # - b4: GLOSSARY_ONLY with sole `to whisper` + visible LanguageNote on `lantern` -> NOT rescued
    # - b5: same block has BOTH GlossaryHint `gleam` and complementary unlinked LanguageNote `gleam` -> BOTH kept
    # Chapter 2:
    # - c2_b0: GLOSSARY_ONLY with `to mutter` (explained by LanguageNote only in ch1) -> kept FULL
    c1_b0 = _block("c1", 0, "He whispered and muttered softly.")
    c1_b1 = _block("c1", 1, "She began to whisper in the hall.")
    c1_b2 = _block("c1", 2, "They whispered near the cauldron.")
    c1_b3 = _block("c1", 3, "He whispered again.")
    c1_b4 = _block("c1", 4, "She whispered beside the brass lantern.")
    c1_b5 = _block("c1", 5, "A faint gleam crossed the floor.")
    c2_b0 = _block("c2", 0, "He began to mutter to himself.")

    whisper_h = GlossaryHint("to whisper", "шептаться", "Говорить очень тихо.")
    cauldron_h = GlossaryHint("cauldron", "котёл", "Большой котёл.")
    mutter_h = GlossaryHint("to mutter", "бормотать", "Говорить невнятно себе под нос.")

    results = {
        c1_b0.id: BlockProcessingResult(
            c1_b0.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(
                LanguageNote("ln-wh", c1_b0.id, "whispered", "Глагол to whisper — шептаться."),
                LanguageNote("ln-mut", c1_b0.id, "muttered", "Глагол to mutter — бормотать."),
            ),
        ),
        c1_b1.id: BlockProcessingResult(
            c1_b1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Она начала шептаться в зале.",
            glossary_hints=(whisper_h,),
        ),
        c1_b2.id: BlockProcessingResult(
            c1_b2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(whisper_h, cauldron_h),
        ),
        c1_b3.id: BlockProcessingResult(
            c1_b3.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(whisper_h,),
        ),
        c1_b4.id: BlockProcessingResult(
            c1_b4.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(whisper_h,),
            language_notes=(
                LanguageNote("ln-lan", c1_b4.id, "brass lantern", "Латунный фонарь в коридоре."),
            ),
        ),
        c1_b5.id: BlockProcessingResult(
            c1_b5.id,
            BlockTreatment.TRANSLATE,
            translated_text="Слабый отблеск скользнул по полу.",
            glossary_hints=(GlossaryHint("gleam", "отблеск"),),
            language_notes=(
                LanguageNote("ln-gleam", c1_b5.id, "gleam", "Поэтический оттенок мягкого света."),
            ),
        ),
        c2_b0.id: BlockProcessingResult(
            c2_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(mutter_h,),
        ),
    }
    sections = (
        _section("c1", 0, "Chapter 1", (c1_b0, c1_b1, c1_b2, c1_b3, c1_b4, c1_b5)),
        _section("c2", 1, "Chapter 2", (c2_b0,)),
    )
    layout = build_book_layout(_inputs(_document(sections), results=results, reader_level="a2"))

    assert _notes(layout, c1_b1.id) == ()
    assert [(n.term, n.body) for n in _notes(layout, c1_b2.id)] == [
        ("cauldron", ("котёл", "Большой котёл.")),
    ]
    assert [(n.origin, n.term, n.body) for n in _notes(layout, c1_b3.id)] == [
        ("glossary_hint", "to whisper", ("шептаться",)),
    ]
    assert [n.origin for n in _notes(layout, c1_b4.id)] == ["language_note"]
    assert [n.origin for n in _notes(layout, c1_b5.id)] == ["glossary_hint", "language_note"]
    assert [(n.term, n.body) for n in _notes(layout, c2_b0.id)] == [
        ("to mutter", ("бормотать", "Говорить невнятно себе под нос.")),
    ]


def test_chapter_ipa_transfers_to_first_visible_glossary_hint_across_suppressed_rescued_and_unmatched_later_blocks() -> None:
    """MR 4: later verified IPA in the same chapter moves onto the first visible `glossary_hint`,
    clears rescued repeat IPA, suppresses duplicate standalone IPA, and respects prior-chapter/earlier-note IPA."""
    from linguary.domain import LanguageNote

    def _p(blk: DocumentBlock, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                "synthetic", "v1", f"e-{pid}", "s-1", "word", word, ipa, "Synthetic"
            ),
        )

    # Chapter 1:
    # Variant 1 (suppressed repeat, matching block surface form): b0 has `whispered` with `to whisper` (no IPA);
    #           b1 has suppressed `whispered` + IPA `whispered`.
    # Variant 2 (rescued repeat, matching exact base form): b2 has `to shiver` (no IPA);
    #           b3 has rescued sole `to shiver` + IPA on `shiver`.
    # Variant 3 (ordinary later block): b4 shows `cauldron` (no IPA); b5 is READ_AS_IS with standalone IPA `cauldron`.
    # Earlier-note guard: b6 has single-word LanguageNote `lantern` WITH IPA; b7 has rescued hint `lantern`; b8 has IPA.
    # Prior-chapter guard seed: b9 shows `goblet` with IPA in Chapter 1.
    b0 = _block("c1", 0, "He whispered quietly in the hall.")
    b1 = _block("c1", 1, "She whispered near the parchment.")
    b2 = _block("c1", 2, "He began to shiver in the draft.")
    b2_sp = _block("c1", 3, "A breeze stirred the curtain.")
    b3 = _block("c1", 4, "She tried not to shiver once more.")
    b4 = _block("c1", 5, "A heavy cauldron stood in the corner.")
    b5 = _block("c1", 6, "The cauldron bubbled slowly.")
    b6 = _block("c1", 7, "A lantern hung from the beam.")
    b6_sp = _block("c1", 8, "Shadows danced on the stone.")
    b7 = _block("c1", 9, "The lantern flickered.")
    b8 = _block("c1", 10, "Another lantern glowed nearby.")
    b9 = _block("c1", 11, "He raised the silver goblet.")

    # Chapter 2:
    # - c2_b0: `whisper` standalone IPA must NOT reappear (already in seen_ipa_lemmas via Variant 1 transfer!)
    # - c2_b1 & c2_b2: `goblet` hint without IPA + later `goblet` IPA must NOT re-attach (already shown in Chapter 1!)
    c2_b0 = _block("c2", 0, "A soft whisper echoed down the stairs.")
    c2_b1 = _block("c2", 1, "She lifted a golden goblet.")
    c2_b2 = _block("c2", 2, "The goblet shone brightly.")

    whisper_h = GlossaryHint("to whisper", "шептаться", "Говорить очень тихо.")
    parchment_h = GlossaryHint("parchment", "пергамент")
    shiver_h = GlossaryHint("to shiver", "дрожать", "Трястись от холода.")
    cauldron_h = GlossaryHint("cauldron", "котёл")
    lantern_h = GlossaryHint("lantern", "фонарь")
    goblet_h = GlossaryHint("goblet", "кубок")

    results = {
        b0.id: BlockProcessingResult(
            b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(whisper_h,),
        ),
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("whispered", "шептал"), parchment_h),
            pronunciation_assistances=(_p(b1, "whispered", "wˈɪspəd", "p-wh"),),
        ),
        b2.id: BlockProcessingResult(
            b2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(shiver_h,),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(shiver_h,),
            pronunciation_assistances=(_p(b3, "shiver", "ʃˈɪvə", "p-sh"),),
        ),
        b4.id: BlockProcessingResult(
            b4.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(cauldron_h,),
        ),
        b5.id: BlockProcessingResult(
            b5.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_p(b5, "cauldron", "kˈɔːldɹən", "p-caul"),),
        ),
        b6.id: BlockProcessingResult(
            b6.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-lan", b6.id, "lantern", "Переносной фонарь."),),
            pronunciation_assistances=(_p(b6, "lantern", "lˈæntən", "p-lan6"),),
        ),
        b7.id: BlockProcessingResult(
            b7.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(lantern_h,),
        ),
        b8.id: BlockProcessingResult(
            b8.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_p(b8, "lantern", "lˈæntən", "p-lan8"),),
        ),
        b9.id: BlockProcessingResult(
            b9.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(goblet_h,),
            pronunciation_assistances=(_p(b9, "goblet", "ɡˈɒblət", "p-gob1"),),
        ),
        c2_b0.id: BlockProcessingResult(
            c2_b0.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_p(c2_b0, "whisper", "wˈɪspə", "p-wh-c2"),),
        ),
        c2_b1.id: BlockProcessingResult(
            c2_b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(goblet_h,),
        ),
        c2_b2.id: BlockProcessingResult(
            c2_b2.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_p(c2_b2, "goblet", "ɡˈɒblət", "p-gob2"),),
        ),
    }

    sections = (
        _section("c1", 0, "Chapter 1", (b0, b1, b2, b2_sp, b3, b4, b5, b6, b6_sp, b7, b8, b9)),
        _section("c2", 1, "Chapter 2", (c2_b0, c2_b1, c2_b2)),
    )
    layout = build_book_layout(_inputs(_document(sections), results=results, reader_level="a2"))

    # Variant 1: suppressed repeat's matching surface form IPA transferred to b0 (`to whisper`), b1 keeps only `parchment`.
    b0_notes = _notes(layout, b0.id)
    assert len(b0_notes) == 1
    assert (b0_notes[0].term, b0_notes[0].ipa, b0_notes[0].variant, b0_notes[0].ipa_form) == (
        "to whisper",
        "/ˈwɪspəd/",
        "uk",
        "whispered",
    )
    assert [(n.term, n.ipa) for n in _notes(layout, b1.id)] == [("parchment", None)]

    # Variant 2: rescued repeat's matching base form IPA transferred to b2 (`to shiver`), b3 stays compact without IPA.
    b2_notes = _notes(layout, b2.id)
    assert len(b2_notes) == 1
    assert (b2_notes[0].term, b2_notes[0].ipa, b2_notes[0].variant, b2_notes[0].ipa_form) == (
        "to shiver",
        "/ˈʃɪvə/",
        "uk",
        "shiver",
    )
    b3_notes = _notes(layout, b3.id)
    assert len(b3_notes) == 1
    assert (b3_notes[0].term, b3_notes[0].body, b3_notes[0].ipa, b3_notes[0].variant, b3_notes[0].ipa_form) == (
        "to shiver",
        ("дрожать",),
        None,
        None,
        None,
    )

    # Variant 3: later READ_AS_IS standalone IPA moved to b4 (`cauldron`), b5 has no standalone IPA.
    b4_notes = _notes(layout, b4.id)
    assert len(b4_notes) == 1
    assert (b4_notes[0].term, b4_notes[0].ipa, b4_notes[0].ipa_form) == (
        "cauldron",
        "/ˈkɔːldrən/",
        None,
    )
    assert _notes(layout, b5.id) == ()

    # Earlier LanguageNote guard: b6 keeps IPA, b7 rescued hint and b8 stay without IPA.
    assert [n.ipa for n in _notes(layout, b6.id)] == ["/ˈlæntən/"]
    assert [(n.term, n.ipa) for n in _notes(layout, b7.id)] == [("lantern", None)]
    assert _notes(layout, b8.id) == ()

    # Chapter 2 guards: `whisper` is in seen_ipa_lemmas, and prior-chapter `goblet` never re-attaches.
    assert _notes(layout, c2_b0.id) == ()
    assert [(n.term, n.ipa) for n in _notes(layout, c2_b1.id)] == [("goblet", None)]
    assert _notes(layout, c2_b2.id) == ()
    assert layout.features.has_ipa is True
    assert layout.features.has_standalone_ipa is False


def test_chapter_ipa_transfer_rejects_alien_inflections_non_hint_notes_irregular_poison_and_proper_case() -> None:
    """MR 4 hardening: strict wordform matching, no double parens, no stealing from LanguageNote/Assistance,
    no erasing `unlucky` or `/krept/`, and no stealing `glossary_approved` proper-name IPA onto common nouns."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    )

    def _p(blk: DocumentBlock, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                "synthetic", "v1", f"e-{pid}", "s-1", "word", word, ipa, "Synthetic"
            ),
        )

    # 1. Blocker 1: alien inflections (`whispered` vs `whispering`, `a mutter` vs `muttered`,
    #    `a whisper` vs `whispered`) & `to weep (wept)` double-parens guard.
    b_wh_ed = _block("s1", 0, "He whispered softly in the dark.")
    b_wh_ing = _block("s1", 1, "She kept whispering behind the curtain.")
    b_noun_wh = _block("s1", 2, "Only a mutter reached the doorway.")
    b_verb_wh = _block("s1", 3, "Someone muttered again.")
    b_wept_only = _block("s1", 4, "He wept silently in the hall.")
    b_weep_later = _block("s1", 5, "She tried not to weep near the door.")

    layout_b1 = build_book_layout(
        _inputs(
            _document((_section("s1", 0, "Chapter 1", (b_wh_ed, b_wh_ing, b_noun_wh, b_verb_wh, b_wept_only, b_weep_later)),)),
            results={
                b_wh_ed.id: BlockProcessingResult(
                    b_wh_ed.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("to whisper", "шептаться"),)
                ),
                b_wh_ing.id: BlockProcessingResult(
                    b_wh_ing.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(_p(b_wh_ing, "whispering", "wˈɪspəɹɪŋ", "p-ing"),)
                ),
                b_noun_wh.id: BlockProcessingResult(
                    b_noun_wh.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("a mutter", "бормотание"),)
                ),
                b_verb_wh.id: BlockProcessingResult(
                    b_verb_wh.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(_p(b_verb_wh, "muttered", "mˈʌtəd", "p-ed"),)
                ),
                b_wept_only.id: BlockProcessingResult(
                    b_wept_only.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("to weep", "рыдать"),)
                ),
                b_weep_later.id: BlockProcessingResult(
                    b_weep_later.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(_p(b_weep_later, "weep", "wˈiːp", "p-weep"),)
                ),
            },
            reader_level="a2",
        )
    )
    assert [(n.term, n.ipa, n.ipa_form) for n in _notes(layout_b1, b_wh_ed.id)] == [("to whisper", None, None)]
    assert [(n.term, n.ipa, n.ipa_form) for n in _notes(layout_b1, b_noun_wh.id)] == [("a mutter", None, None)]
    assert [(n.term, n.ipa, n.ipa_form) for n in _notes(layout_b1, b_wept_only.id)] == [("to weep (wept)", None, None)]

    # Matching irregular form `wept` DOES transfer onto `to weep (wept)` cleanly without double parentheses.
    b_wept_1 = _block("s1b", 0, "He wept quietly across the room.")
    b_wept_2 = _block("s1b", 1, "She wept after him.")
    layout_wept_ok = build_book_layout(
        _inputs(
            _document((_section("s1b", 0, "Chapter 1", (b_wept_1, b_wept_2)),)),
            results={
                b_wept_1.id: BlockProcessingResult(
                    b_wept_1.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("to weep", "рыдать"),)
                ),
                b_wept_2.id: BlockProcessingResult(
                    b_wept_2.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(_p(b_wept_2, "wept", "wˈɛpt", "p-wept-ok"),)
                ),
            },
            reader_level="a2",
        )
    )
    assert [(n.term, n.ipa, n.ipa_form) for n in _notes(layout_wept_ok, b_wept_1.id)] == [("to weep (wept)", "/wɛpt/", None)]
    assert _notes(layout_wept_ok, b_wept_2.id) == ()

    # 2. Blocker 2 & 3: `worthy` never clears `unworthy`, never steals from LanguageNote/Assistance,
    #    and transferring `weep` never clears `/wɛpt/` or poisons `seen_ipa_lemmas`.
    b_worthy_0 = _block("s2", 0, "He felt worthy of the task.")
    b_unworthy_1 = _block("s2", 1, "She seemed unworthy that day.")
    b_worthy_2 = _block("s2", 2, "What a worthy effort indeed.")
    b_nimble_0 = _block("s2", 3, "It was a nimble leap.")
    b_nimble_ln = _block("s2", 4, "Her nimble hands moved fast.")
    b_sturdy_0 = _block("s2", 5, "A sturdy oak stood there.")
    b_sturdy_fa = _block("s2", 6, "The sturdy door held.")
    b_weep_0 = _block("s2", 7, "He began to weep along the wall.")
    b_weep_sp = _block("s2", 8, "Rain tapped against the glass.")
    b_wept_1b = _block("s2", 9, "She wept down the steps.")
    b_weep_2 = _block("s2", 10, "The child tried not to weep.")
    b_potter_common = _block("s2", 11, "The potter shaped a clay bowl.")
    b_potter_proper = _block("s2", 12, "Potter walked into the great hall.")
    b_ch2_wept = _block("s3", 0, "Later he wept across the yard.")

    d_nimble = _difficulty(b_nimble_ln, "nimble", "vocabulary", "d-nimble")
    d_sturdy = _difficulty(b_sturdy_fa, "sturdy", "vocabulary", "d-sturdy")
    s2_plan = _plan(d_nimble, d_sturdy)
    ln_nimble = LanguageNote("ln-nim", b_nimble_ln.id, "nimble", "Быстрый и проворный.")
    ln_nimble_key = artifact_key(
        "language_note.note",
        ln_nimble.block_id,
        {
            "original_excerpt": ln_nimble.original_excerpt,
            "note": ln_nimble.note,
            "translated_excerpt": ln_nimble.translated_excerpt,
        },
    )
    gl_potter = PronunciationAssistance(
        SourceAnchor(b_potter_proper.id, 0, len("Potter"), "Potter"),
        "Potter",
        "ˈpəʊtə",
        "uk",
        "ph-gl-potter",
        PronunciationEvidence(
            source_id=GLOSSARY_PRONUNCIATION_SOURCE_ID,
            source_version=GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            entry_id="glossary:Potter:uk",
            sense_id=None,
            part_of_speech=None,
            dictionary_form="Potter",
            dictionary_ipa="ˈpəʊtə",
            attribution=GLOSSARY_PRONUNCIATION_ATTRIBUTION,
            kind="glossary_approved",
        ),
    )

    layout_b234 = build_book_layout(
        _inputs(
            _document((
                _section("s2", 0, "Chapter 1", (
                    b_worthy_0, b_unworthy_1, b_worthy_2,
                    b_nimble_0, b_nimble_ln,
                    b_sturdy_0, b_sturdy_fa,
                    b_weep_0, b_weep_sp, b_wept_1b, b_weep_2,
                    b_potter_common, b_potter_proper,
                )),
                _section("s3", 1, "Chapter 2", (b_ch2_wept,)),
            )),
            results={
                b_worthy_0.id: BlockProcessingResult(
                    b_worthy_0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("worthy", "достойный"),)
                ),
                b_unworthy_1.id: BlockProcessingResult(
                    b_unworthy_1.id,
                    BlockTreatment.GLOSSARY_ONLY,
                    glossary_hints=(GlossaryHint("unworthy", "недостойный"),),
                    pronunciation_assistances=(_p(b_unworthy_1, "unworthy", "ʌnwˈɜːði", "p-unworthy"),),
                ),
                b_worthy_2.id: BlockProcessingResult(
                    b_worthy_2.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(_p(b_worthy_2, "worthy", "wˈɜːði", "p-worthy"),)
                ),
                b_nimble_0.id: BlockProcessingResult(
                    b_nimble_0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("nimble", "ловкий"),)
                ),
                b_nimble_ln.id: BlockProcessingResult(
                    b_nimble_ln.id,
                    BlockTreatment.READ_AS_IS,
                    language_notes=(ln_nimble,),
                    content_evidence=ContentEvidence(
                        s2_plan.sha256,
                        (
                            HelpEvidence(
                                d_nimble.id,
                                d_nimble.required_points[0].id,
                                "language_note.note",
                                b_nimble_ln.id,
                                ln_nimble_key,
                                ln_nimble.note,
                            ),
                        ),
                    ),
                    pronunciation_assistances=(_p(b_nimble_ln, "nimble", "nˈɪmbəl", "p-nimble"),),
                ),
                b_sturdy_0.id: BlockProcessingResult(
                    b_sturdy_0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("sturdy", "крепкий"),)
                ),
                b_sturdy_fa.id: BlockProcessingResult(
                    b_sturdy_fa.id,
                    BlockTreatment.READ_AS_IS,
                    fragment_assistances=(_assistance(d_sturdy, "strong and solid", "lexical_hint"),),
                    pronunciation_assistances=(_p(b_sturdy_fa, "sturdy", "stˈɜːdi", "p-sturdy"),),
                ),
                b_weep_0.id: BlockProcessingResult(
                    b_weep_0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("to weep", "рыдать"),)
                ),
                b_wept_1b.id: BlockProcessingResult(
                    b_wept_1b.id,
                    BlockTreatment.GLOSSARY_ONLY,
                    glossary_hints=(GlossaryHint("to weep", "рыдать"),),
                    pronunciation_assistances=(_p(b_wept_1b, "wept", "wˈɛpt", "p-wept"),),
                ),
                b_weep_2.id: BlockProcessingResult(
                    b_weep_2.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(_p(b_weep_2, "weep", "wˈiːp", "p-weep2"),)
                ),
                b_potter_common.id: BlockProcessingResult(
                    b_potter_common.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("potter", "гончар"),)
                ),
                b_potter_proper.id: BlockProcessingResult(
                    b_potter_proper.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(gl_potter,)
                ),
                b_ch2_wept.id: BlockProcessingResult(
                    b_ch2_wept.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=(_p(b_ch2_wept, "wept", "wˈɛpt", "p-wept-c2"),)
                ),
            },
            analyses=(_analysis("a-s2", "s2", plan=s2_plan),),
            reader_level="a2",
        )
    )

    # Blocker 2: `worthy` gets `/ˈwɜːði/` while `unworthy` keeps `/ʌnˈwɜːði/`; LanguageNote & FragmentAssistance keep their IPA.
    assert [(n.term, n.ipa) for n in _notes(layout_b234, b_worthy_0.id)] == [("worthy", "/ˈwɜːði/")]
    assert [(n.term, n.ipa) for n in _notes(layout_b234, b_unworthy_1.id)] == [("unworthy", "/ʌnˈwɜːði/")]
    assert _notes(layout_b234, b_worthy_2.id) == ()
    assert [(n.term, n.ipa) for n in _notes(layout_b234, b_nimble_0.id)] == [("nimble", None)]
    assert [(n.origin, n.ipa) for n in _notes(layout_b234, b_nimble_ln.id)] == [("language_note", "/ˈnɪmbəl/")]
    assert [(n.term, n.ipa) for n in _notes(layout_b234, b_sturdy_0.id)] == [("sturdy", None)]
    assert [(n.origin, n.ipa) for n in _notes(layout_b234, b_sturdy_fa.id)] == [("assistance", "/ˈstɜːdi/")]

    # Blocker 3: transferring `weep` to b_weep_0 does NOT erase `/wɛpt/` on b_wept_1b, and ch2 skips already-shown `wept`.
    assert [(n.term, n.ipa, n.ipa_form) for n in _notes(layout_b234, b_weep_0.id)] == [("to weep", "/wiːp/", "weep")]
    assert [(n.term, n.ipa, n.ipa_form) for n in _notes(layout_b234, b_wept_1b.id)] == [("to weep (wept)", "/wɛpt/", None)]
    assert _notes(layout_b234, b_weep_2.id) == ()
    assert _notes(layout_b234, b_ch2_wept.id) == ()

    # Blocker 4: `glossary_approved` `"Potter"` is NOT stolen onto common noun `"potter"`.
    assert [(n.term, n.ipa) for n in _notes(layout_b234, b_potter_common.id)] == [("potter", None)]
    assert [(n.is_standalone_ipa, n.ipa) for n in _notes(layout_b234, b_potter_proper.id)] == [(True, "/ˈpəʊtə/")]


def test_ws3_standalone_ipa_min_score_stoplist_and_glossary_proper_name_priority() -> None:
    """WS-3: score>=2 enforced before len<=limit; basic/transparent words dropped; recurring glossary P-names get +2 and keep case."""
    from linguary.application.layout.book import _OPAQUE_A1_IPA_EXCEPTIONS
    from linguary.domain.pronunciation import (
        GLOSSARY_PRONUNCIATION_ATTRIBUTION,
        GLOSSARY_PRONUNCIATION_SOURCE_ID,
        GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    )

    for removed in ("wrong", "once", "whole"):
        assert removed not in _OPAQUE_A1_IPA_EXCEPTIONS

    def _lex(blk: DocumentBlock, word: str, ipa: str, pid: str, *, proper: bool = False) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                source_id="wiktionary-kaikki",
                source_version="wiktionary-kaikki@2026-10-30:parser-1",
                entry_id=f"uk:1:{word}",
                sense_id=None,
                part_of_speech="proper_noun" if proper else None,
                dictionary_form=word,
                dictionary_ipa=ipa,
                attribution="Wiktionary",
                kind="lexicon_form",
                license_id="CC-BY-SA-4.0",
                source_uri="https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz",
            ),
        )

    # 1) Small chapter (len <= limit=2): score<2 common word is dropped, while score<2 glossary_approved still passes.
    b_low = _block("s-low", 0, "A wooden desk and a small bunk beside Ron.")
    gl_ron = PronunciationAssistance(
        SourceAnchor(b_low.id, b_low.text.index("Ron"), b_low.text.index("Ron") + 3, "Ron"),
        "Ron",
        "rɒn",
        "uk",
        "ph-gl-ron",
        PronunciationEvidence(
            GLOSSARY_PRONUNCIATION_SOURCE_ID,
            GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            "glossary:Ron:uk",
            None,
            None,
            "Ron",
            "rɒn",
            GLOSSARY_PRONUNCIATION_ATTRIBUTION,
            kind="glossary_approved",
        ),
    )
    low_layout = build_book_layout(
        _inputs(
            _document((_section("s-low", 0, "Chapter 1", (b_low,)),)),
            results={
                b_low.id: BlockProcessingResult(
                    b_low.id,
                    BlockTreatment.READ_AS_IS,
                    pronunciation_assistances=(
                        _lex(b_low, "desk", "dɛsk", "p-desk"),
                        _lex(b_low, "bunk", "bʌŋk", "p-bunk"),
                        gl_ron,
                    ),
                )
            },
            reader_level="a2",
        )
    )
    assert [(n.term, n.ipa) for n in _notes(low_layout, b_low.id)] == [("Ron", "/rɒn/")]

    # 2) Stoplist drops wrong/once/whole/umbrella/trolley/galoshes/events/shook/sight;
    #    short chapter (limit=2) prefers approved/locked glossary P-names Hermione (5+2=7) & Seamus (3+2=5)
    #    over non-glossary Yvonne (4) & score-4 common word `fascinating` (4).
    filler = " ".join(["calm"] * 45)
    b_stop = _block(
        "s-pri", 0,
        f"Wrong once whole umbrella trolley galoshes events shook sight {filler}.",
    )
    b_yvonne = _block("s-pri", 1, f"Yvonne met fascinating strangers {filler}.")
    b_names = _block("s-pri", 2, f"Hermione greeted Seamus warmly {filler}.")
    concepts = (
        TermConcept(
            "c-herm", DOCUMENT_ID, ConceptType.PERSON, "Hermione Granger", TermStatus.APPROVED,
            (TermVariant("c-herm", "ru", "Гермиона Грейнджер", TermStatus.APPROVED),),
        ),
        TermConcept(
            "c-seamus", DOCUMENT_ID, ConceptType.PERSON, "Seamus Finnigan", TermStatus.LOCKED,
            (TermVariant("c-seamus", "ru", "Шеймус Финниган", TermStatus.LOCKED),),
        ),
        TermConcept(
            "c-yvonne", DOCUMENT_ID, ConceptType.PERSON, "Yvonne", TermStatus.SUGGESTED,
            (TermVariant("c-yvonne", "ru", "Ивонна", TermStatus.SUGGESTED),),
        ),
    )
    pri_layout = build_book_layout(
        _inputs(
            _document((_section("s-pri", 0, "Chapter 1", (b_stop, b_yvonne, b_names)),)),
            results={
                b_stop.id: BlockProcessingResult(
                    b_stop.id,
                    BlockTreatment.READ_AS_IS,
                    pronunciation_assistances=(
                        _lex(b_stop, "Wrong", "rɒŋ", "p-wrong"),
                        _lex(b_stop, "once", "wʌns", "p-once"),
                        _lex(b_stop, "whole", "həʊl", "p-whole"),
                        _lex(b_stop, "umbrella", "ʌmˈbrɛlə", "p-umb"),
                        _lex(b_stop, "trolley", "ˈtrɒli", "p-trol"),
                        _lex(b_stop, "galoshes", "ɡəˈlɒʃɪz", "p-gal"),
                        _lex(b_stop, "events", "ɪˈvɛnts", "p-ev"),
                        _lex(b_stop, "shook", "ʃʊk", "p-shook"),
                        _lex(b_stop, "sight", "saɪt", "p-sight"),
                    ),
                ),
                b_yvonne.id: BlockProcessingResult(
                    b_yvonne.id,
                    BlockTreatment.READ_AS_IS,
                    pronunciation_assistances=(
                        _lex(b_yvonne, "Yvonne", "ɪˈvɒn", "p-yvonne", proper=True),
                        _lex(b_yvonne, "fascinating", "ˈfæsɪneɪtɪŋ", "p-fasc"),
                    ),
                ),
                b_names.id: BlockProcessingResult(
                    b_names.id,
                    BlockTreatment.READ_AS_IS,
                    pronunciation_assistances=(
                        _lex(b_names, "Hermione", "həˈmaɪəni", "p-herm", proper=True),
                        _lex(b_names, "Seamus", "ˈʃeɪməs", "p-seamus", proper=True),
                    ),
                ),
            },
            concepts=concepts,
            reader_level="a2",
        )
    )
    assert _notes(pri_layout, b_stop.id) == ()
    chosen = [
        (item.note.term, item.note.ipa)
        for grouped in pri_layout.chapters["s-pri"].units.values()
        for unit in grouped
        for item in unit.notes
        if item.note.is_standalone_ipa
    ]
    assert chosen == [("Hermione", "/həˈmaɪəni/"), ("Seamus", "/ˈʃeɪməs/")]

    # 3) When chapter budget allows, non-glossary UK P-name Yvonne also keeps capitalization.
    b_yvonne_only = _block("s-yv", 0, f"Yvonne met strangers {filler}.")
    yvonne_only = build_book_layout(
        _inputs(
            _document((_section("s-yv", 0, "Chapter 1", (b_yvonne_only,)),)),
            results={
                b_yvonne_only.id: BlockProcessingResult(
                    b_yvonne_only.id,
                    BlockTreatment.READ_AS_IS,
                    pronunciation_assistances=(_lex(b_yvonne_only, "Yvonne", "ɪˈvɒn", "p-yvonne-only", proper=True),),
                ),
            },
            reader_level="a2",
        )
    )
    assert [(n.term, n.ipa) for n in _notes(yvonne_only, b_yvonne_only.id)] == [("Yvonne", "/ɪˈvɒn/")]


def test_ws4_present_primary_gift_suppressed_while_secondary_senses_preserved() -> None:
    """WS-4: `present — подарок` is suppressed as trivial A1 while secondary senses stay visible."""
    b_gift = _block("c1", 0, "He wrapped a present and some presents for his son.")
    b_sec1 = _block("c1", 1, "She was present at the meeting.")
    b_sec2 = _block("c2", 0, "He was ready to present the award.")
    s1 = _section("c1", 0, "Chapter 1", (b_gift, b_sec1))
    s2 = _section("c2", 1, "Chapter 2", (b_sec2,))
    results = {
        b_gift.id: BlockProcessingResult(
            b_gift.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он завернул подарок для сына.",
            glossary_hints=(
                GlossaryHint("present", "подарок"),
                GlossaryHint("presents", "подарки"),
                GlossaryHint("son", "сын"),
            ),
        ),
        b_sec1.id: BlockProcessingResult(
            b_sec1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Она присутствовала на собрании.",
            glossary_hints=(GlossaryHint("present", "присутствующий"),),
        ),
        b_sec2.id: BlockProcessingResult(
            b_sec2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to present", "представлять, вручать"),),
        ),
    }
    layout = build_book_layout(_inputs(_document((s1, s2)), results, reader_level="a2"))
    assert _notes(layout, b_gift.id) == ()
    assert [n.term for n in _notes(layout, b_sec1.id)] == ["present"]
    assert [n.term for n in _notes(layout, b_sec2.id)] == ["to present"]


def test_ws4_grammar_note_dedup_folds_uk_us_ise_ize_and_short_wrappers() -> None:
    """WS-4: `_deduplicate_grammar_notes` folds `-ise`/`-ize` & false-friend wrappers without colliding general idioms."""
    from linguary.domain import LanguageNote

    b1 = _block(
        "c1",
        0,
        "He didn't realise what actually happened; she realises the matter, doesn't matter, I'm afraid, not really, not likely.",
    )
    b1_hint = _block("c1", 1, "Dark matter filled the hall, though it doesn't matter now.")
    b2 = _block(
        "c2",
        0,
        "Later she realizes it. Actually, I saw the matter, felt afraid, really, likely.",
    )
    n1_realise = LanguageNote("n1", b1.id, "didn't realise", "Ложный друг: «понять, осознать».")
    n1_actually = LanguageNote("n2", b1.id, "actually", "Ложный друг: «на самом деле».")
    n1_realises = LanguageNote("n3", b1.id, "recognises", "«Узнаёт».")
    n1_dm = LanguageNote("n4", b1.id, "doesn't matter", "«Не имеет значения».")
    n1_afraid = LanguageNote("n5", b1.id, "I'm afraid", "Вежливое «боюсь, что…».")
    n1_nr = LanguageNote("n6", b1.id, "not really", "«Не совсем».")
    n1_nl = LanguageNote("n7", b1.id, "not likely", "«Как бы не так!»")

    # Same chapter: GlossaryHint("matter", "вещество") MUST NOT suppress LanguageNote("doesn't matter")!
    b1_b2 = _block("c1", 2, "It doesn't matter at all.")
    n_dm_after_hint = LanguageNote("n-dm-h", b1_b2.id, "doesn't matter", "«Не важно».")

    n2_realizes = LanguageNote("n8", b2.id, "realizes", "Повтор: «осознаёт».")
    n2_actually = LanguageNote("n9", b2.id, "Actually, I...", "Повтор: «на самом деле».")
    n2_recognizes = LanguageNote("n10", b2.id, "recognizes", "Повтор: «узнаёт».")
    n2_matter = LanguageNote("n11", b2.id, "the matter", "«В чём дело».")
    n2_afraid = LanguageNote("n12", b2.id, "afraid", "«Испуганный».")
    n2_really = LanguageNote("n13", b2.id, "really", "«Действительно».")
    n2_likely = LanguageNote("n14", b2.id, "likely", "«Вероятно».")

    s1 = _section("c1", 0, "Chapter 1", (b1, b1_hint, b1_b2))
    s2 = _section("c2", 1, "Chapter 2", (b2,))
    results = {
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он не осознал, что на самом деле случилось.",
            language_notes=(n1_realise, n1_actually, n1_realises, n1_dm, n1_afraid, n1_nr, n1_nl),
        ),
        b1_hint.id: BlockProcessingResult(
            b1_hint.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("matter", "вещество"),),
        ),
        b1_b2.id: BlockProcessingResult(
            b1_b2.id,
            BlockTreatment.TRANSLATE,
            translated_text="Это совсем не важно.",
            language_notes=(n_dm_after_hint,),
        ),
        b2.id: BlockProcessingResult(
            b2.id,
            BlockTreatment.TRANSLATE,
            translated_text="Позже она осознала это.",
            language_notes=(n2_realizes, n2_actually, n2_recognizes, n2_matter, n2_afraid, n2_really, n2_likely),
        ),
    }
    layout = build_book_layout(_inputs(_document((s1, s2)), results, reader_level="a2"))
    # `realizes`, `Actually, I...`, and `recognizes` deduplicate against Ch1;
    # `the matter`, `afraid`, `really`, `likely` MUST all stay visible!
    c2_bodies = [n.body for n in _notes(layout, b2.id)]
    assert c2_bodies == [
        ("«В чём дело».",),
        ("«Испуганный».",),
        ("«Действительно».",),
        ("«Вероятно».",),
    ]

    # Verify separately that GlossaryHint("matter") in the same chapter does NOT drop LanguageNote("doesn't matter").
    bh0 = _block("h1", 0, "Dark matter filled the hall.")
    bh1 = _block("h1", 1, "It doesn't matter at all.")
    sh = _section("h1", 0, "Chapter 1", (bh0, bh1))
    h_layout = build_book_layout(
        _inputs(
            _document((sh,)),
            {
                bh0.id: BlockProcessingResult(
                    bh0.id,
                    BlockTreatment.GLOSSARY_ONLY,
                    glossary_hints=(GlossaryHint("matter", "вещество"),),
                ),
                bh1.id: BlockProcessingResult(
                    bh1.id,
                    BlockTreatment.TRANSLATE,
                    translated_text="Это совсем не важно.",
                    language_notes=(LanguageNote("nh1", bh1.id, "doesn't matter", "«Не имеет значения»."),),
                ),
            },
            reader_level="a2",
        )
    )
    assert [n.body for n in _notes(h_layout, bh1.id)] == [("«Не имеет значения».",)]

    # Verify `realises` and `realizes` (and `realise`/`realized`) fold to the exact same key.
    from linguary.application.layout.book import _fold_uk_us_vocab_key

    assert {
        _fold_uk_us_vocab_key(form)
        for form in ("realise", "realises", "realised", "realising", "realize", "realizes", "realized", "realizing")
    } == {"realize"}


def test_ws4_speech_style_required_points_fallback_and_book_cap_two() -> None:
    """WS-4: speakerless speech_style recovers speaker from `required_points` (EN or RU) and caps at 2."""
    from linguary.application.layout.book import _repeated_speech_style_ids
    from linguary.domain import ConceptType, TermConcept

    b1 = _block("c1", 0, "‘Yeh’re late!’")
    b2 = _block("c2", 0, "‘Blimey, look!’")
    b3 = _block("c3", 0, "‘Codswallop!’")
    d1 = Difficulty(
        "d-rp1",
        (_anchor(b1, "Yeh’re"),),
        b1.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p1", "Пояснить просторечную речь Хагрида: yeh're = you're."),),
    )
    d2 = Difficulty(
        "d-rp2",
        (_anchor(b2, "Blimey"),),
        b2.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p2", "Explain Hagrid's colloquial exclamation."),),
    )
    d3 = Difficulty(
        "d-rp3",
        (_anchor(b3, "Codswallop"),),
        b3.id,
        "speech_style",
        "useful",
        "explanation",
        (RequiredPoint("p3", "Снова речь Хагрида: codswallop."),),
    )
    s1 = _section("c1", 0, "Ch 1", (b1,))
    s2 = _section("c2", 1, "Ch 2", (b2,))
    s3 = _section("c3", 2, "Ch 3", (b3,))
    concept = TermConcept(
        id="c-hag",
        book_id="book-1",
        type=ConceptType.PERSON,
        canonical_source_text="Rubeus Hagrid",
        variants=(),
    )
    a1 = _analysis("a1", s1.id, candidates=(_candidate("a1", "cand-hag", "Rubeus Hagrid", "Рубеус Хагрид"),), plan=_plan(d1))
    a2 = _analysis("a2", s2.id, plan=_plan(d2))
    a3 = _analysis("a3", s3.id, plan=_plan(d3))

    dropped = _repeated_speech_style_ids(
        _document((s1, s2, s3)),
        (a1, a2, a3),
        (),
        concepts=(concept,),
    )
    assert "d-rp1" not in dropped.get(s1.id, frozenset())
    assert "d-rp2" not in dropped.get(s2.id, frozenset())
    assert "d-rp3" in dropped.get(s3.id, frozenset())


def test_mr4_approved_proper_name_pure_gloss_filter_preserves_explanations_homonyms_and_reserve() -> None:
    """MR 4: pure translation glosses of approved PERSON/PLACE/ORG names drop (hints & notes),
    preserving explanations, common-noun homonyms, unapproved/term entries, and GLOSSARY_ONLY reserve despite IPA."""
    from linguary.domain import LanguageNote
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    def _p(blk: DocumentBlock, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word, ipa, "uk", pid,
            PronunciationEvidence("synthetic", "v1", f"e-{pid}", "s-1", "word", word, ipa, "Synthetic"),
        )

    b_tr = _block("c1", 0, "Professor Dumbledore stood at Hogwarts near Diagon Alley beside a potter and a Muggle from Hogsmeade.")
    b_gl_with_other = _block("c1", 1, "Hogwarts had a large cauldron near Dumbledore's office.")
    b_gl_sole_ipa = _block("c1", 2, "Hogwarts loomed in the mist.")

    concepts = (
        TermConcept(
            "c-hog", DOCUMENT_ID, ConceptType.PLACE, "Hogwarts", TermStatus.APPROVED,
            (TermVariant("c-hog", "ru", "Хогвартс", TermStatus.APPROVED),),
        ),
        TermConcept(
            "c-dum", DOCUMENT_ID, ConceptType.PERSON, "Albus Dumbledore", TermStatus.APPROVED,
            (TermVariant("c-dum", "ru", "Альбус Дамблдор", TermStatus.APPROVED),),
        ),
        TermConcept(
            "c-diag", DOCUMENT_ID, ConceptType.PLACE, "Diagon Alley", TermStatus.APPROVED,
            (TermVariant("c-diag", "ru", "Косой переулок", TermStatus.APPROVED),),
        ),
        TermConcept(
            "c-pot", DOCUMENT_ID, ConceptType.PERSON, "Harry Potter", TermStatus.APPROVED,
            (TermVariant("c-pot", "ru", "Гарри Поттер", TermStatus.APPROVED),),
        ),
        TermConcept(
            "c-sugg", DOCUMENT_ID, ConceptType.PLACE, "Hogsmeade", TermStatus.SUGGESTED,
            (TermVariant("c-sugg", "ru", "Хогсмид", TermStatus.SUGGESTED),),
        ),
        TermConcept(
            "c-term", DOCUMENT_ID, ConceptType.FICTIONAL_CONCEPT, "Muggle", TermStatus.APPROVED,
            (TermVariant("c-term", "ru", "магл", TermStatus.APPROVED),),
        ),
    )

    results = {
        b_tr.id: BlockProcessingResult(
            b_tr.id,
            BlockTreatment.TRANSLATE,
            translated_text="Профессор Дамблдор стоял в Хогвартсе рядом с Косым переулком, гончаром и маглом из Хогсмида.",
            glossary_hints=(
                GlossaryHint("Hogwarts", "Хогвартс"),
                GlossaryHint("Professor Dumbledore", "профессор Дамблдор"),
                GlossaryHint("Diagon Alley", "Косой переулок", "Игра слов: звучит как diagonally («по диагонали»)."),
                GlossaryHint("potter", "гончар"),
                GlossaryHint("Hogsmeade", "Хогсмид"),
                GlossaryHint("Muggle", "магл"),
            ),
            language_notes=(
                LanguageNote("ln-hog-pure", b_tr.id, "Hogwarts", "Hogwarts — Хогвартс."),
                LanguageNote("ln-hog-cult", b_tr.id, "Hogwarts", "Хогвартс — старинная школа чародейства в Шотландии."),
            ),
        ),
        b_gl_with_other.id: BlockProcessingResult(
            b_gl_with_other.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("Hogwarts", "Хогвартс"),
                GlossaryHint("Dumbledore's", "Дамблдора"),
                GlossaryHint("cauldron", "котёл"),
            ),
        ),
        b_gl_sole_ipa.id: BlockProcessingResult(
            b_gl_sole_ipa.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("Hogwarts", "Хогвартс"),),
            pronunciation_assistances=(_p(b_gl_sole_ipa, "Hogwarts", "ˈhɒɡwɔːts", "p-hog"),),
        ),
    }

    sec = _section("c1", 0, "Chapter 1", (b_tr, b_gl_with_other, b_gl_sole_ipa))
    layout = build_book_layout(_inputs(_document((sec,)), results=results, concepts=concepts, reader_level="a2"))

    # Pure approved-name glosses (`Hogwarts`, `Professor Dumbledore`, pure `ln-hog-pure`) dropped;
    # wordplay explanation (`Diagon Alley`), homonym (`potter`), suggested (`Hogsmeade`), term (`Muggle`),
    # and cultural explanation (`ln-hog-cult`) all stay!
    tr_notes = _notes(layout, b_tr.id)
    tr_terms = [n.term for n in tr_notes if n.origin == "glossary_hint"]
    assert tr_terms == ["Diagon Alley", "potter", "Muggle", "Hogsmeade"]
    tr_ln_bodies = [n.body for n in tr_notes if n.origin == "language_note"]
    assert tr_ln_bodies == [("Хогвартс — старинная школа чародейства в Шотландии.",)]

    # GLOSSARY_ONLY with another real hint drops approved-name pure glosses (`Hogwarts`, `Dumbledore's`) and keeps `cauldron`.
    assert [n.term for n in _notes(layout, b_gl_with_other.id)] == ["cauldron"]

    # MR P1: sole approved proper-name pure gloss is NOT rescued via `keep_idx` fallback.
    sole_notes = _notes(layout, b_gl_sole_ipa.id)
    assert sole_notes == ()


def test_mr4_pure_gloss_two_chapter_window_sense_preservation_cross_channel_and_ipa_reserve() -> None:
    """MR 4: pure translation glosses suppress repeats in current + 2 previous chapters across hints,
    LanguageNotes, and FragmentAssistance, while preserving distinct senses, explanations, Ch+3 return,
    and GLOSSARY_ONLY fallback reserve (never counting standalone IPA as help)."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key
    from linguary.domain.learning import FragmentAssistance
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    def _p(blk: DocumentBlock, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word, ipa, "uk", pid,
            PronunciationEvidence("synthetic", "v1", f"e-{pid}", "s-1", "word", word, ipa, "Synthetic"),
        )

    c1_b0 = _block("c1", 0, "He packed a cauldron, a trunk, and a quill.")
    c1_b1 = _block("c1", 1, "She held a brass satchel on the step.")
    c1_fillers = [_block("c1", 2 + i, f"Ch1 filler {i}.") for i in range(22)]

    c2_b0 = _block("c2", 0, "A cauldron sat beside a goblet, and a tree trunk stood outside.")
    c2_b1 = _block("c2", 1, "A leather satchel rested near a lantern.")
    c2_b2 = _block("c2", 2, "The cauldron bubbled quietly.")
    c2_b3 = _block("c2", 3, "He dropped the cauldron, snapped a quill, and examined the goblet.")
    c2_fillers = [_block("c2", 4 + i, f"Ch2 filler {i}.") for i in range(22)]

    c3_b0 = _block("c3", 0, "Another cauldron gleamed beside the tree trunk and a broom.")
    c3_fillers = [_block("c3", 1 + i, f"Ch3 filler {i}.") for i in range(22)]

    c4_b0 = _block("c4", 0, "A new quill lay next to a silver cloak.")

    d_c2_vocab = _difficulty(c2_b3, "quill", "vocabulary", "d-c2-quill")
    d_c2_cult = _difficulty(c2_b3, "cauldron", "cultural_reference", "d-c2-cult")
    d_c2_fa = _difficulty(c2_b3, "goblet", "vocabulary", "d-c2-gob")
    c2_plan = _plan(d_c2_vocab, d_c2_cult, d_c2_fa)
    ln_c2_pure = LanguageNote("ln-c2-pure", c2_b3.id, "quill", "«quill» — перо.")
    ln_c2_cult = LanguageNote("ln-c2-cult", c2_b3.id, "cauldron", "Оловянный котёл — обязательный предмет первокурсника.")
    ln_c2_pure_key = artifact_key(
        "language_note.note",
        c2_b3.id,
        {"original_excerpt": ln_c2_pure.original_excerpt, "note": ln_c2_pure.note, "translated_excerpt": None},
    )
    ln_c2_cult_key = artifact_key(
        "language_note.note",
        c2_b3.id,
        {"original_excerpt": ln_c2_cult.original_excerpt, "note": ln_c2_cult.note, "translated_excerpt": None},
    )

    results: dict[str, BlockProcessingResult] = {
        c1_b0.id: BlockProcessingResult(
            c1_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("cauldron", "котёл"),
                GlossaryHint("trunk", "сундук"),
                GlossaryHint("quill", "перо"),
            ),
        ),
        c1_b1.id: BlockProcessingResult(
            c1_b1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Она держала сумку на ступеньке.",
            language_notes=(LanguageNote("ln-satchel", c1_b1.id, "satchel", "«satchel» — ранец, школьная сумка."),),
        ),
        c2_b0.id: BlockProcessingResult(
            c2_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("cauldron", "котёл"),       # ch2 - ch1 = 1 <= 2 pure repeat -> suppressed!
                GlossaryHint("goblet", "кубок"),         # first needed hint -> kept!
                GlossaryHint("trunk", "ствол дерева"),   # different sense -> preserved!
            ),
        ),
        c2_b1.id: BlockProcessingResult(
            c2_b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("satchel", "ранец"),        # ch2 - ch1 = 1 <= 2 cross-channel from LanguageNote -> suppressed!
                GlossaryHint("lantern", "фонарь"),       # first needed hint -> kept!
            ),
        ),
        c2_b2.id: BlockProcessingResult(
            c2_b2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("cauldron", "котёл"),),  # sole hint + standalone IPA -> MUST keep reserve!
            pronunciation_assistances=(_p(c2_b2, "cauldron", "ˈkɔːldrən", "p-c2-caul"),),
        ),
        c2_b3.id: BlockProcessingResult(
            c2_b3.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он уронил котёл, сломал перо и осмотрел кубок.",
            # Cross-chapter pure vocabulary-linked LanguageNote repeating Ch1 hint `quill` -> suppressed!
            # Linked cultural LanguageNote on `cauldron` -> preserved!
            # Same-block GlossaryHint + FragmentAssistance on `goblet` -> duplicate hint eliminated!
            glossary_hints=(GlossaryHint("goblet", "кубок"),),
            language_notes=(ln_c2_pure, ln_c2_cult),
            fragment_assistances=(
                FragmentAssistance(d_c2_fa.id, (d_c2_fa.required_points[0].id,), "russian_explanation", "Кубок — большая чаша.", d_c2_fa.anchors),
            ),
            content_evidence=ContentEvidence(
                c2_plan.sha256,
                (
                    HelpEvidence(d_c2_vocab.id, d_c2_vocab.required_points[0].id, "language_note.note", c2_b3.id, ln_c2_pure_key, ln_c2_pure.note),
                    HelpEvidence(d_c2_cult.id, d_c2_cult.required_points[0].id, "language_note.note", c2_b3.id, ln_c2_cult_key, ln_c2_cult.note),
                ),
            ),
        ),
        c3_b0.id: BlockProcessingResult(
            c3_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("cauldron", "котёл"),       # ch3 - ch2 = 1 <= 2 pure repeat -> suppressed!
                GlossaryHint("trunk", "ствол дерева"),   # ch3 - ch2 = 1 <= 2 pure repeat of new sense -> suppressed!
                GlossaryHint("broom", "метла"),          # first needed hint -> kept!
            ),
        ),
        c4_b0.id: BlockProcessingResult(
            c4_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("quill", "перо"),           # ch4 - ch1 = 3 > 2 -> allowed again on GLOSSARY_ONLY!
                GlossaryHint("cloak", "плащ"),
            ),
        ),
    }
    for blk in (*c1_fillers, *c2_fillers, *c3_fillers):
        results[blk.id] = BlockProcessingResult(blk.id, BlockTreatment.READ_AS_IS)

    sections = (
        _section("c1", 0, "Chapter 1", (c1_b0, c1_b1, *c1_fillers)),
        _section("c2", 1, "Chapter 2", (c2_b0, c2_b1, c2_b2, c2_b3, *c2_fillers)),
        _section("c3", 2, "Chapter 3", (c3_b0, *c3_fillers)),
        _section("c4", 3, "Chapter 4", (c4_b0,)),
    )
    layout = build_book_layout(
        _inputs(_document(sections), results=results, analyses=(_analysis("a-c2", "c2", plan=c2_plan),), reader_level="a2")
    )

    assert [n.term for n in _notes(layout, c1_b0.id)] == ["cauldron", "trunk", "quill"]
    assert [(n.term, n.body) for n in _notes(layout, c2_b0.id)] == [
        ("goblet", ("кубок",)),
        ("trunk", ("ствол дерева",)),
    ]
    assert [n.term for n in _notes(layout, c2_b1.id)] == ["lantern"]
    # Sole GLOSSARY_ONLY hint preserved as reserve even though IPA attached/present.
    assert [(n.origin, n.term, n.body) for n in _notes(layout, c2_b2.id)] == [
        ("glossary_hint", "cauldron", ("котёл",)),
    ]
    # Pure cross-channel LanguageNote `ln-c2-pure` and duplicate `goblet` hint eliminated; cultural note + assistance kept!
    c2_b3_notes = _notes(layout, c2_b3.id)
    assert [(n.origin, n.body) for n in c2_b3_notes] == [
        ("language_note", ("Оловянный котёл — обязательный предмет первокурсника.",)),
        ("assistance", ("Кубок — большая чаша.",)),
    ]
    assert [n.term for n in _notes(layout, c3_b0.id)] == ["broom"]
    assert [n.term for n in _notes(layout, c4_b0.id)] == ["quill", "cloak"]


def test_mr4_review_hardening_pure_gloss_proper_homonyms_polysemous_a1_stemmer_and_mixed_note_reserve() -> None:
    """MR 4 review hardening: <headword>—<explanation> preservation, quoted pure gloss detection,
    proper-name capitalization/titled-person/trailing-apostrophe guards, polysemous A1 guards,
    Russian inflectional stemmer without 4-char collisions, and mixed GLOSSARY_ONLY sole-note reserve."""
    from dataclasses import replace

    from linguary.application.layout.book import _sense_clauses_match
    from linguary.application.layout.notes import is_pure_translation_gloss_hint
    from linguary.domain import BlockSegment, LanguageNote
    from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence

    def _p(blk: DocumentBlock, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word, ipa, "uk", pid,
            PronunciationEvidence("synthetic", "v1", f"e-{pid}", "s-1", "word", word, ipa, "Synthetic"),
        )

    # 1. Pure gloss vs real <headword> — <explanation> hints.
    assert is_pure_translation_gloss_hint(
        GlossaryHint("Diagon Alley", "Косой переулок", "Diagon Alley — игра слов с английским diagonally («по диагонали»)."),
        "b1", (), {}, frozenset(),
    ) is False
    assert is_pure_translation_gloss_hint(
        GlossaryHint("Hogwarts", "Хогвартс", "Hogwarts — старинная школа чародейства в Шотландии."),
        "b1", (), {}, frozenset(),
    ) is False
    assert is_pure_translation_gloss_hint(
        GlossaryHint("cauldron", "котёл", "cauldron — большой чугунный котёл для зелий, а не обычная кастрюля."),
        "b1", (), {}, frozenset(),
    ) is False
    for pure_hint in (
        GlossaryHint("cauldron", "котёл", "cauldron — котёл."),
        GlossaryHint("Hogwarts", "Хогвартс", "«Hogwarts» — Хогвартс."),
        GlossaryHint("cauldron", "котёл", "Здесь «cauldron» — котёл."),
    ):
        assert is_pure_translation_gloss_hint(pure_hint, "b1", (), {}, frozenset()) is True, pure_hint

    # 2. Russian inflectional stemmer & shorter-clause subset sense matching.
    for a, b in (
        ("котёл", "котла"),
        ("замок", "замка"),
        ("сова", "совы"),
        ("перо", "пера"),
        ("лес", "леса"),
        ("огонь", "огня"),
        ("палец", "пальца"),
        ("сундук", "большой сундук"),
    ):
        assert _sense_clauses_match(a, b) is True, (a, b)
    for a, b in (
        ("перерыв", "перелом"),
        ("порог", "порок"),
        ("ствол", "створка"),
        ("рука", "рукав"),
        ("двор", "дворец"),
        ("большой сундук", "большой ствол"),
        ("волшебное заклинание", "волшебный талисман"),
    ):
        assert _sense_clauses_match(a, b) is False, (a, b)

    # 3. Approved proper-name homonyms, titled single-name PERSONs, trailing apostrophe, 3-letter genitive,
    #    polysemous A1 secondary senses, contrasting note stems, and mixed GLOSSARY_ONLY sole-note reserve.
    concepts = (
        TermConcept("c-hog", DOCUMENT_ID, ConceptType.PLACE, "Hogwarts", TermStatus.APPROVED, (TermVariant("c-hog", "ru", "Хогвартс", TermStatus.APPROVED),)),
        TermConcept("c-diag", DOCUMENT_ID, ConceptType.PLACE, "Diagon Alley", TermStatus.APPROVED, (TermVariant("c-diag", "ru", "Косой переулок", TermStatus.APPROVED),)),
        TermConcept("c-lily", DOCUMENT_ID, ConceptType.PERSON, "Lily Potter", TermStatus.APPROVED, (TermVariant("c-lily", "ru", "Лили Поттер", TermStatus.APPROVED),)),
        TermConcept("c-lav", DOCUMENT_ID, ConceptType.PERSON, "Lavender Brown", TermStatus.APPROVED, (TermVariant("c-lav", "ru", "Лаванда Браун", TermStatus.APPROVED),)),
        TermConcept("c-mark", DOCUMENT_ID, ConceptType.PERSON, "Mark Evans", TermStatus.APPROVED, (TermVariant("c-mark", "ru", "Марк Эванс", TermStatus.APPROVED),)),
        TermConcept("c-ruby", DOCUMENT_ID, ConceptType.PERSON, "Ruby Smith", TermStatus.APPROVED, (TermVariant("c-ruby", "ru", "Руби Смит", TermStatus.APPROVED),)),
        TermConcept("c-ron", DOCUMENT_ID, ConceptType.PERSON, "Ron Weasley", TermStatus.APPROVED, (TermVariant("c-ron", "ru", "Рон Уизли", TermStatus.APPROVED),)),
        TermConcept("c-james", DOCUMENT_ID, ConceptType.PERSON, "James Potter", TermStatus.APPROVED, (TermVariant("c-james", "ru", "Джеймс Поттер", TermStatus.APPROVED),)),
        TermConcept("c-vern", DOCUMENT_ID, ConceptType.PERSON, "Uncle Vernon", TermStatus.APPROVED, (TermVariant("c-vern", "ru", "дядя Вернон", TermStatus.APPROVED),)),
        TermConcept("c-quir", DOCUMENT_ID, ConceptType.PERSON, "Professor Quirrell", TermStatus.APPROVED, (TermVariant("c-quir", "ru", "профессор Квиррелл", TermStatus.APPROVED),)),
        TermConcept("c-hooch", DOCUMENT_ID, ConceptType.PERSON, "Madam Hooch", TermStatus.APPROVED, (TermVariant("c-hooch", "ru", "мадам Трюк", TermStatus.APPROVED),)),
        TermConcept("c-sir", DOCUMENT_ID, ConceptType.PERSON, "Sirius Black", TermStatus.APPROVED, (TermVariant("c-sir", "ru", "Сириус Блэк (крёстный)", TermStatus.APPROVED),)),
    )
    b_names = _block(
        "c1", 0,
        "Vernon met Quirrell, Hooch, Sirius, Ron's owl, James' cloak, Hogwarts' gate, Diagon Alley, "
        "a lily, lavender, a mark, and a ruby.",
    )
    b_poly = _block(
        "c1", 1,
        "He put a boot in the car boot at boot camp, weighed a stone near the bridge, cut a lock, "
        "met a count in the wood, drew a plane, had a gift, nursed a bird, skirted a wall, wore a throw, "
        "used pull, lost bottle, played bowl, found a pocket, clocked a clock, and corrected a pocket.",
    )
    b_trunk_note = _block("c1", 2, "He carried a heavy trunk, a goblet, and a cauldron.")
    s1_mix = "He stepped down the corridor. "
    s2_mix_hog = "Hogwarts stood ahead."
    b_mix_hog_note = replace(
        _block("c1", 3, s1_mix + s2_mix_hog),
        segments=(BlockSegment(0, len(s1_mix), 0), BlockSegment(len(s1_mix), len(s1_mix) + len(s2_mix_hog), 1)),
    )
    c1_fillers = [_block("c1", 4 + i, f"Ch1 filler {i}.") for i in range(22)]

    s2_mix_caul = "The cauldron bubbled."
    b_c2_mix_caul = replace(
        _block("c2", 0, s1_mix + s2_mix_caul),
        segments=(BlockSegment(0, len(s1_mix), 0), BlockSegment(len(s1_mix), len(s1_mix) + len(s2_mix_caul), 1)),
    )
    b_c2_trunk = _block("c2", 1, "A thick tree trunk stood near a goblet.")

    results = {
        b_names.id: BlockProcessingResult(
            b_names.id,
            BlockTreatment.TRANSLATE,
            translated_text="Вернон встретил Квиррелла, Трюк, Сириуса, сову Рона, плащ Джеймса, ворота Хогвартса, Косой переулок, лилию, лаванду, марку и рубин.",
            glossary_hints=(
                GlossaryHint("Vernon", "Вернон"),
                GlossaryHint("Quirrell", "Квиррелл"),
                GlossaryHint("Hooch", "Трюк"),
                GlossaryHint("Sirius", "Сириус"),
                GlossaryHint("Ron's", "Рона"),
                GlossaryHint("James'", "Джеймса"),
                GlossaryHint("Hogwarts'", "Хогвартса"),
                GlossaryHint("Diagon Alley", "Косой переулок", "Diagon Alley — игра слов с английским diagonally («по диагонали»)."),
                GlossaryHint("lily", "лилия"),
                GlossaryHint("lavender", "лаванда"),
                GlossaryHint("mark", "марка"),
                GlossaryHint("ruby", "рубин"),
            ),
        ),
        b_poly.id: BlockProcessingResult(
            b_poly.id,
            BlockTreatment.TRANSLATE,
            translated_text="Перевод абзаца с многозначными словами.",
            glossary_hints=(
                GlossaryHint("boot", "багажник"),
                GlossaryHint("boot camp", "учебный лагерь"),
                GlossaryHint("stone", "стоун"),
                GlossaryHint("bridge", "переносица"),
                GlossaryHint("lock", "прядь волос"),
                GlossaryHint("count", "граф"),
                GlossaryHint("wood", "роща"),
                GlossaryHint("plane", "плоскость"),
                GlossaryHint("gift", "дар"),
                GlossaryHint("nurse", "выхаживать"),
                GlossaryHint("skirt", "огибать"),
                GlossaryHint("throw", "накидка"),
                GlossaryHint("pull", "влияние"),
                GlossaryHint("bottle", "смелость"),
                GlossaryHint("bowl", "боулз"),
                GlossaryHint("pocket", "очаг"),
                GlossaryHint("clock", "заметить"),
                GlossaryHint("correct", "исправить"),
                # Primary A1 senses MUST still drop:
                GlossaryHint("boot", "ботинок"),
                GlossaryHint("pocket", "карман"),
                GlossaryHint("clock", "часы"),
            ),
        ),
        b_trunk_note.id: BlockProcessingResult(
            b_trunk_note.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("cauldron", "котёл"), GlossaryHint("goblet", "кубок")),
            language_notes=(
                LanguageNote("ln-trunk", b_trunk_note.id, "trunk", "«trunk» — дорожный сундук (не путать со стволом дерева)."),
            ),
        ),
        b_mix_hog_note.id: BlockProcessingResult(
            b_mix_hog_note.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он прошёл по коридору.",
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
            segment_translations=("Он прошёл по коридору.", None),
            glossary_hints=(GlossaryHint("corridor", "коридор"),),
            language_notes=(LanguageNote("ln-hog-sole", b_mix_hog_note.id, "Hogwarts", "«Hogwarts» — Хогвартс."),),
            pronunciation_assistances=(_p(b_mix_hog_note, "Hogwarts", "ˈhɒɡwɔːts", "p-hog-mix"),),
        ),
        b_c2_mix_caul.id: BlockProcessingResult(
            b_c2_mix_caul.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он прошёл по коридору.",
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
            segment_translations=("Он прошёл по коридору.", None),
            glossary_hints=(GlossaryHint("corridor", "коридор"),),
            language_notes=(LanguageNote("ln-caul-sole", b_c2_mix_caul.id, "cauldron", "«cauldron» — котёл."),),
            pronunciation_assistances=(_p(b_c2_mix_caul, "cauldron", "ˈkɔːldrən", "p-caul-mix"),),
        ),
        b_c2_trunk.id: BlockProcessingResult(
            b_c2_trunk.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("trunk", "ствол дерева"),  # NOT poisoned by Ch1 contrast note `(не путать со стволом дерева)`!
                GlossaryHint("goblet", "кубок", "goblet — большой металлический кубок для пиров, а не обычный стакан."),
            ),
        ),
    }
    for blk in c1_fillers:
        results[blk.id] = BlockProcessingResult(blk.id, BlockTreatment.READ_AS_IS)

    sections = (
        _section("c1", 0, "Chapter 1", (b_names, b_poly, b_trunk_note, b_mix_hog_note, *c1_fillers)),
        _section("c2", 1, "Chapter 2", (b_c2_mix_caul, b_c2_trunk)),
    )
    layout = build_book_layout(_inputs(_document(sections), results=results, concepts=concepts, reader_level="a2"))

    # Proper-name pure glosses (`Vernon`, `Quirrell`, `Hooch`, `Sirius`, `Ron's`, `James'`, `Hogwarts'`) dropped;
    # `<headword> — <explanation>` (`Diagon Alley`) and lowercase homonyms (`lily`, `lavender`, `mark`, `ruby`) preserved!
    assert [n.term for n in _notes(layout, b_names.id)] == ["Diagon Alley", "lily", "lavender", "mark", "ruby"]

    # Polysemous A1 secondary senses preserved; primary A1 senses (`ботинок`, `карман`, `часы`) dropped!
    poly_pairs = [(n.term, n.body) for n in _notes(layout, b_poly.id)]
    assert ("boot", ("багажник",)) in poly_pairs
    assert ("boot camp", ("учебный лагерь",)) in poly_pairs
    assert ("stone", ("стоун",)) in poly_pairs
    assert ("bridge", ("переносица",)) in poly_pairs
    assert ("lock", ("прядь волос",)) in poly_pairs
    assert ("clock", ("заметить",)) in poly_pairs
    assert ("pocket", ("очаг",)) in poly_pairs
    assert not any(body in {("ботинок",), ("карман",), ("часы",)} for _, body in poly_pairs)

    # Mixed GLOSSARY_ONLY segment preserves its sole LanguageNote despite approved-name / pure-repeat + standalone IPA!
    assert [n.body for n in _notes(layout, b_mix_hog_note.id) if n.origin == "language_note"] == [("«Hogwarts» — Хогвартс.",)]
    assert [n.body for n in _notes(layout, b_c2_mix_caul.id) if n.origin == "language_note"] == [("«cauldron» — котёл.",)]

    # Contrasting Ch1 note on `trunk` did NOT suppress Ch2 `trunk -> ствол дерева`,
    # and `<headword> — <explanation>` on `goblet` was NOT misclassified as a pure gloss!
    assert [n.term for n in _notes(layout, b_c2_trunk.id)] == ["trunk", "goblet"]


def test_mr5_intra_chapter_aspect_pair_pure_gloss_dedup_and_sole_rescue() -> None:
    """MR 5: same-chapter pure glosses in one Russian verb aspect family dedup when other help exists,
    while sole GLOSSARY_ONLY hints keep their compact fallback via `glossary_only_rescue_by_bucket`."""
    from linguary.domain import LanguageNote

    b0 = _block("c1", 0, "She began to whisper in the hall.")
    b1 = _block("c1", 1, "He whispered beside the cauldron.")
    b2 = _block("c1", 2, "They stood whispering near the lantern.")
    b3 = _block("c1", 3, "They were whispering again.")
    b4 = _block("c1", 4, "He muttered softly and frowned.")
    b5 = _block("c1", 5, "She muttered beside the goblet.")
    b6 = _block("c1", 6, "He looked at the trunk.")
    b7 = _block("c1", 7, "He looked pale beside the trunk.")

    results = {
        b0.id: BlockProcessingResult(
            b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to whisper", "шептать"),),
        ),
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("whispered", "прошептать"),
                GlossaryHint("cauldron", "котёл"),
            ),
        ),
        b2.id: BlockProcessingResult(
            b2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("whispering", "перешёптываться"),),
            language_notes=(LanguageNote("ln-lan", b2.id, "lantern", "Большой фонарь."),),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("whispering", "перешёптываться", "Перешёптываться."),),
        ),
        b4.id: BlockProcessingResult(
            b4.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(LanguageNote("ln-mut", b4.id, "muttered", "Глагол to mutter — бормотать."),),
        ),
        b5.id: BlockProcessingResult(
            b5.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("muttered", "пробормотать"),
                GlossaryHint("goblet", "кубок"),
            ),
        ),
        b6.id: BlockProcessingResult(
            b6.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("to look", "смотреть"),
                GlossaryHint("trunk", "сундук"),
            ),
        ),
        b7.id: BlockProcessingResult(
            b7.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("looked", "выглядеть"),
                GlossaryHint("trunk", "ствол дерева"),
            ),
        ),
    }
    doc = _document((_section("c1", 0, "Chapter 1", (b0, b1, b2, b3, b4, b5, b6, b7)),))
    layout = build_book_layout(_inputs(doc, results=results, reader_level="a2"))

    assert [(n.term, n.body) for n in _notes(layout, b0.id)] == [("to whisper", ("шептать",))]
    # b1 has `cauldron` -> aspect-related `прошептать` suppressed!
    assert [n.term for n in _notes(layout, b1.id)] == ["cauldron"]
    # b2 has visible LanguageNote `lantern` -> aspect-related `перешёптываться` suppressed!
    assert [n.origin for n in _notes(layout, b2.id)] == ["language_note"]
    # b3 is sole GLOSSARY_ONLY hint with no other help -> rescued compact (note stripped)!
    assert [(n.origin, n.term, n.body) for n in _notes(layout, b3.id)] == [
        ("glossary_hint", "whispering", ("перешёптываться",)),
    ]
    # b5: cross-channel LanguageNote `бормотать` suppresses same-chapter aspect-related `пробормотать`!
    assert [n.term for n in _notes(layout, b5.id)] == ["goblet"]
    # b7: distinct senses (`выглядеть` vs `смотреть`, `ствол дерева` vs `сундук`) are NOT suppressed!
    assert [(n.term, n.body) for n in _notes(layout, b7.id)] == [
        ("to look", ("выглядеть",)),
        ("trunk", ("ствол дерева",)),
    ]

    # Direct verb aspect-pair checks: true aspect pairs (incl. root-initial `с-`) match;
    # meaning-changing prefixed verbs and non-verbs MUST NOT match!
    from linguary.application.layout.book import _ru_words_aspect_related

    for a, b in (
        ("шептать", "прошептать"),
        ("шептать", "перешёптываться"),
        ("прошептать", "перешёптываться"),
        ("бормотать", "пробормотать"),
        ("смотреть", "посмотреть"),
        ("скрипеть", "проскрипеть"),
        ("свистеть", "просвистеть"),
        ("прятать", "спрятать"),
        ("слышать", "услышать"),
    ):
        assert _ru_words_aspect_related(a, b) is True, (a, b)

    for a, b in (
        ("ставить", "заставить"),
        ("держать", "задержать"),
        ("держать", "выдержать"),
        ("ступать", "отступить"),
        ("пустить", "отпустить"),
        ("служить", "заслужить"),
        ("спросить", "попросить"),
        ("уступить", "поступить"),
        ("свет", "рассвет"),
        ("поворот", "переворот"),
        ("ручка", "выручка"),
        ("берег", "сберёг"),
    ):
        assert _ru_words_aspect_related(a, b) is False, (a, b)

    # End-to-end cross-channel check: non-verb LanguageNote (`свет`) does NOT suppress `рассвет`,
    # and meaning-changing verb (`держать` vs `задержать`) stays preserved, while `скрипеть`/`проскрипеть` deduplicates.
    n0 = _block("c1", 0, "A bright glow shone as the gate creaked and he held the rope.")
    n1 = _block("c1", 1, "At dawn glow, the door creaked while they held the suspect near the cauldron.")
    n_results = {
        n0.id: BlockProcessingResult(
            n0.id,
            BlockTreatment.READ_AS_IS,
            language_notes=(
                LanguageNote("ln-glow", n0.id, "glow", "«glow» — свет."),
                LanguageNote("ln-creak", n0.id, "creaked", "Глагол to creak — скрипеть."),
                LanguageNote("ln-hold", n0.id, "held", "Глагол to hold — держать."),
            ),
        ),
        n1.id: BlockProcessingResult(
            n1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("glow", "рассвет"),
                GlossaryHint("creaked", "проскрипеть"),
                GlossaryHint("held", "задержать"),
                GlossaryHint("cauldron", "котёл"),
            ),
        ),
    }
    n_layout = build_book_layout(_inputs(_document((_section("c1", 0, "Chapter 1", (n0, n1)),)), results=n_results, reader_level="a2"))
    assert [(n.term, n.body) for n in _notes(n_layout, n1.id)] == [
        ("glow", ("рассвет",)),
        ("held", ("задержать",)),
        ("cauldron", ("котёл",)),
    ]


def test_chapter_ipa_transfer_prefers_base_headword_over_earlier_inflected_form_for_to_verb() -> None:
    """MR 6: `_transfer_chapter_ipa_to_first_glossary_hints` prioritizes base `shiver` over earlier `shivered`."""
    def _p(blk: DocumentBlock, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                "synthetic", "v1", f"e-{pid}", "s-1", "verb", word, ipa, "Synthetic"
            ),
        )

    b0 = _block("c1", 0, "He shivered in the icy hallway.")
    b1 = _block("c1", 1, "She shivered beside the window.")
    b2 = _block("c1", 2, "Try not to shiver in the cold.")
    layout = build_book_layout(
        _inputs(
            _document((_section("c1", 0, "Chapter 1", (b0, b1, b2)),)),
            results={
                b0.id: BlockProcessingResult(
                    b0.id,
                    BlockTreatment.GLOSSARY_ONLY,
                    glossary_hints=(GlossaryHint("to shiver", "дрожать"),),
                ),
                b1.id: BlockProcessingResult(
                    b1.id,
                    BlockTreatment.READ_AS_IS,
                    pronunciation_assistances=(_p(b1, "shivered", "ˈʃɪvəd", "p-shivered"),),
                ),
                b2.id: BlockProcessingResult(
                    b2.id,
                    BlockTreatment.READ_AS_IS,
                    pronunciation_assistances=(_p(b2, "shiver", "ˈʃɪvə", "p-shiver"),),
                ),
            },
            reader_level="a2",
        )
    )
    assert [(n.term, n.ipa, n.variant, n.ipa_form) for n in _notes(layout, b0.id)] == [
        ("to shiver", "/ˈʃɪvə/", "uk", "shiver")
    ]
    assert _notes(layout, b1.id) == ()
    assert _notes(layout, b2.id) == ()


def test_mr_p1_false_friend_dedup_across_adverbs_wrappers_pairs_and_channels() -> None:
    """MR P1: `nervous`/`nervously`/`very nervously`/`that nervous`/`excited and nervous` explain `false_friend` once per book, preserving idioms and B1-B2 `-ly` words."""
    from linguary.domain import LanguageNote
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    def _note_ev(diff: Difficulty, note: LanguageNote) -> HelpEvidence:
        key = artifact_key(
            "language_note.note",
            note.block_id,
            {
                "original_excerpt": note.original_excerpt,
                "note": note.note,
                "translated_excerpt": note.translated_excerpt,
            },
        )
        return HelpEvidence(diff.id, diff.required_points[0].id, "language_note.note", note.block_id, key, note.note)

    def _hint_ev(diff: Difficulty, block_id: str, hint: GlossaryHint) -> HelpEvidence:
        key = artifact_key(
            "glossary_hint.note",
            block_id,
            {"original": hint.original, "translation": hint.translation, "note": hint.note},
        )
        return HelpEvidence(diff.id, diff.required_points[0].id, "glossary_hint.note", block_id, key, hint.note or "")

    # Direction A: Ch1 GlossaryHint(`nervously`, linked to false_friend) -> Ch5/Ch6 hints & LanguageNotes
    c1_b0 = _block("c1", 0, "He laughed nervously at the door.")
    c5_b0 = _block("c5", 0, "He spoke very nervously while waiting.")
    c5_b1 = _block("c5", 1, "I feel excited and nervous today.")
    c6_b0 = _block("c6", 0, "He had never been that nervous, and could hardly face elderly, deadly, repeatedly, admittedly strange men.")
    c6_b1 = _block("c6", 1, "She looked nervous, though it doesn't matter so far.")

    d1_ff = _difficulty(c1_b0, "nervously", "false_friend", "d1-ff", help_kind="lexical_hint")
    d5_ff_h = _difficulty(c5_b0, "very nervously", "false_friend", "d5-ff-h", help_kind="lexical_hint")
    d5_ff_n = _difficulty(c5_b1, "excited and nervous", "false_friend", "d5-ff-n")
    d6_ff_h = _difficulty(c6_b0, "that nervous", "false_friend", "d6-ff-h", help_kind="lexical_hint")
    d6_ff_n = _difficulty(c6_b1, "nervous", "false_friend", "d6-ff-n")

    h1 = GlossaryHint("nervously", "взволнованно", "Ложный друг: «взволнованно», а не «нервно».")
    h5 = GlossaryHint("very nervously", "очень взволнованно", "Ложный друг: не «нервно».")
    n5 = LanguageNote("ln-c5", c5_b1.id, "excited and nervous", "Ложный друг: «nervous» — взволнованный, а не «нервный».")
    h6 = GlossaryHint("that nervous", "такой взволнованный", "Не путайте с русским словом «нервный».")
    n6 = LanguageNote("ln-c6", c6_b1.id, "nervous", "Ложный друг: «nervous» — взволнованный.")

    plan_c1 = _plan(d1_ff)
    plan_c5 = _plan(d5_ff_h, d5_ff_n)
    plan_c6 = _plan(d6_ff_h, d6_ff_n)

    sections = (
        _section("c1", 0, "Chapter 1", (c1_b0,)),
        _section("c2", 1, "Chapter 2", (_block("c2", 0, "Quiet."),)),
        _section("c3", 2, "Chapter 3", (_block("c3", 0, "Quiet."),)),
        _section("c4", 3, "Chapter 4", (_block("c4", 0, "Quiet."),)),
        _section("c5", 4, "Chapter 5", (c5_b0, c5_b1)),
        _section("c6", 5, "Chapter 6", (c6_b0, c6_b1)),
    )
    results = {
        c1_b0.id: BlockProcessingResult(
            c1_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(h1,),
            content_evidence=ContentEvidence(plan_c1.sha256, (_hint_ev(d1_ff, c1_b0.id, h1),)),
        ),
        c5_b0.id: BlockProcessingResult(
            c5_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(h5,),
            content_evidence=ContentEvidence(plan_c5.sha256, (_hint_ev(d5_ff_h, c5_b0.id, h5),)),
        ),
        c5_b1.id: BlockProcessingResult(
            c5_b1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Сегодня я чувствую волнение и нетерпение.",
            language_notes=(n5,),
            content_evidence=ContentEvidence(plan_c5.sha256, (_note_ev(d5_ff_n, n5),)),
        ),
        c6_b0.id: BlockProcessingResult(
            c6_b0.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он никогда так не волновался.",
            glossary_hints=(
                h6,
                GlossaryHint("hardly", "едва ли"),
                GlossaryHint("elderly", "пожилой"),
                GlossaryHint("deadly", "смертельный"),
                GlossaryHint("repeatedly", "неоднократно"),
                GlossaryHint("admittedly", "по общему признанию"),
            ),
            content_evidence=ContentEvidence(plan_c6.sha256, (_hint_ev(d6_ff_h, c6_b0.id, h6),)),
        ),
        c6_b1.id: BlockProcessingResult(
            c6_b1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Она выглядела взволнованной, но пока это не важно.",
            glossary_hints=(GlossaryHint("so far", "пока что"),),
            language_notes=(n6, LanguageNote("ln-dm", c6_b1.id, "doesn't matter", "Не имеет значения.")),
            content_evidence=ContentEvidence(plan_c6.sha256, (_note_ev(d6_ff_n, n6),)),
        ),
    }
    analyses = (
        _analysis("a-c1", "c1", plan=plan_c1),
        _analysis("a-c5", "c5", plan=plan_c5),
        _analysis("a-c6", "c6", plan=plan_c6),
    )
    layout_a = build_book_layout(_inputs(_document(sections), results, analyses, reader_level="a2"))

    # Exactly 1 false-friend explanation of nervous/nervously across the entire book!
    ff_notes_a = [
        n
        for sec in sections
        for blk in sec.ordered_blocks
        for n in _notes(layout_a, blk.id)
        if "nervous" in (n.term or "").casefold() or "нервн" in " ".join(n.body).casefold()
    ]
    assert len(ff_notes_a) == 1
    assert ff_notes_a[0].term == "nervously"
    # B1-B2 -ly adverbs in Chapter 6 MUST NOT be suppressed as core A2 words!
    assert [n.term for n in _notes(layout_a, c6_b0.id)] == [
        "hardly",
        "elderly",
        "deadly",
        "repeatedly",
        "admittedly",
    ]
    # General idioms (`so far`, `doesn't matter`) remain untouched.
    assert [(n.origin, n.term, n.body) for n in _notes(layout_a, c6_b1.id)] == [
        ("language_note", None, ("Не имеет значения.",)),
        ("glossary_hint", "so far", ("пока что",)),
    ]

    # Direction B: Ch1 LanguageNote(`excited and nervous`) -> Ch5 GlossaryHint(`very nervously`) & Ch6 GlossaryHint(`that nervous`)
    r_b = {
        c1_b0.id: BlockProcessingResult(
            c1_b0.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он взволнованно рассмеялся.",
            language_notes=(
                LanguageNote("ln-b1", c1_b0.id, "excited and nervous", "Ложный друг: «nervous» — взволнованный, а не «нервный»."),
            ),
        ),
        c5_b0.id: BlockProcessingResult(
            c5_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(h5,),
        ),
        c6_b0.id: BlockProcessingResult(
            c6_b0.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(h6,),
        ),
    }
    layout_b = build_book_layout(_inputs(_document(sections), r_b, reader_level="a2"))
    assert len(_notes(layout_b, c1_b0.id)) == 1
    assert _notes(layout_b, c5_b0.id) == ()
    assert _notes(layout_b, c6_b0.id) == ()


def test_mr_p1_glossary_only_rescue_adjacent_third_repeat_and_same_note_bypass() -> None:
    """MR P1: `glossary_only_rescue` blocks adjacent blocks (`gap <= 1`) and 3rd+ short-window repeats; same-chapter identical `note` tightens different-sense bypass."""
    # Part 1: `to grunt` x3 consecutive + 4th at distance 2 -> b0 shown, b1 blocked (gap=1), b2 rescued (2nd, gap=2), b4 blocked (3rd in short window)
    g0 = _block("c1", 0, "He began to grunt softly.")
    g1 = _block("c1", 1, "The man gave a loud grunt.")
    g2 = _block("c1", 2, "He grunted again at the gate.")
    g3 = _block("c1", 3, "Rain tapped the roof.")
    g4 = _block("c1", 4, "He grunted once more.")

    # Part 2: `loads of` x2 in same chapter with synonym glosses and identical non-empty note
    l0 = _block("c1", 5, "There were loads of owls outside.")
    l1 = _block("c1", 6, "She had loads of books to carry.")
    l2 = _block("c1", 7, "A breeze swept the yard.")
    l3 = _block("c1", 8, "They brought loads of sweets.")

    # Part 3: `plump` followed by wrapped `very plump` (synonym pure gloss) in same chapter
    p0 = _block("c1", 9, "A plump woman stood on the platform.")
    p1 = _block("c1", 10, "She looked very plump in her coat.")

    # Part 4: distinct senses without identical note (`trunk`: сундук vs ствол дерева) still stay distinct!
    t0 = _block("c1", 11, "He lifted his trunk onto the cart.")
    t1 = _block("c1", 12, "She leaned against a thick tree trunk.")

    grunt_h = GlossaryHint("to grunt", "хрюкать, ворчать", "Издавать ворчливый звук.")
    loads_note = "Разговорное выражение со значением «очень много»."
    results = {
        g0.id: BlockProcessingResult(g0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(grunt_h,)),
        g1.id: BlockProcessingResult(g1.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(grunt_h,)),
        g2.id: BlockProcessingResult(g2.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(grunt_h,)),
        g3.id: BlockProcessingResult(g3.id, BlockTreatment.READ_AS_IS),
        g4.id: BlockProcessingResult(g4.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(grunt_h,)),
        l0.id: BlockProcessingResult(
            l0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("loads of", "куча", loads_note),)
        ),
        l1.id: BlockProcessingResult(
            l1.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("loads of", "полно", loads_note),)
        ),
        l2.id: BlockProcessingResult(l2.id, BlockTreatment.READ_AS_IS),
        l3.id: BlockProcessingResult(
            l3.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("loads of", "масса", loads_note),)
        ),
        p0.id: BlockProcessingResult(
            p0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("plump", "пухлый"),)
        ),
        p1.id: BlockProcessingResult(
            p1.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("very plump", "очень полный"),)
        ),
        t0.id: BlockProcessingResult(
            t0.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("trunk", "сундук"),)
        ),
        t1.id: BlockProcessingResult(
            t1.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("trunk", "ствол дерева"),)
        ),
    }
    sec = _section("c1", 0, "Chapter 1", (g0, g1, g2, g3, g4, l0, l1, l2, l3, p0, p1, t0, t1))
    layout = build_book_layout(_inputs(_document((sec,)), results, reader_level="a2"))

    # `to grunt`: g0 full, g1 blocked (gap=1), g2 rescued compact (2nd, gap=2), g4 blocked (3rd in short window).
    assert [(n.term, n.body) for n in _notes(layout, g0.id)] == [("to grunt", ("хрюкать, ворчать", "Издавать ворчливый звук."))]
    assert _notes(layout, g1.id) == ()
    assert [(n.term, n.body) for n in _notes(layout, g2.id)] == [("to grunt", ("хрюкать, ворчать",))]
    assert _notes(layout, g4.id) == ()

    # `loads of`: l0 full, l1 blocked (same note + gap=1), l3 rescued compact WITHOUT repeating identical note!
    assert [(n.term, n.body) for n in _notes(layout, l0.id)] == [("loads of", ("куча", loads_note))]
    assert _notes(layout, l1.id) == ()
    assert [(n.term, n.body) for n in _notes(layout, l3.id)] == [("loads of", ("масса",))]

    # `plump` -> wrapped `very plump` (adjacent, synonym): suppressed!
    assert [(n.term, n.body) for n in _notes(layout, p0.id)] == [("plump", ("пухлый",))]
    assert _notes(layout, p1.id) == ()

    # Genuine distinct senses without note (`trunk`) remain preserved.
    assert [(n.term, n.body) for n in _notes(layout, t0.id)] == [("trunk", ("сундук",))]
    assert [(n.term, n.body) for n in _notes(layout, t1.id)] == [("trunk", ("ствол дерева",))]


def test_mr_p1_fillers_and_compound_approved_proper_names_skip_keep_idx_rescue() -> None:
    """MR P1: pure fillers and approved compound proper-name pure glosses are not rescued via `keep_idx`; expressive interjections and ordinary A1 fallbacks stay."""
    from linguary.domain import ConceptType, TermConcept, TermStatus, TermVariant

    concepts = (
        TermConcept(
            "c-albus",
            DOCUMENT_ID,
            ConceptType.PERSON,
            "Albus Percival Wulfric Brian Dumbledore",
            TermStatus.APPROVED,
            (TermVariant("c-albus", "ru", "Альбус Дамблдор", TermStatus.APPROVED),),
        ),
        TermConcept(
            "c-minerva",
            DOCUMENT_ID,
            ConceptType.PERSON,
            "Professor Minerva McGonagall",
            TermStatus.APPROVED,
            (TermVariant("c-minerva", "ru", "проф. Минерва Макгонагалл", TermStatus.APPROVED),),
        ),
        TermConcept(
            "c-vernon",
            DOCUMENT_ID,
            ConceptType.PERSON,
            "Mr. Vernon Dursley",
            TermStatus.APPROVED,
            (TermVariant("c-vernon", "ru", "дядя Вернон", TermStatus.APPROVED),),
        ),
    )

    b_filler = _block("c1", 0, "‘Er, um, uh,’ he stammered.")
    b_filler_note = _block("c1", 1, "‘Er, wait a second.’")
    b_expressive = _block("c1", 2, "‘Shoo! Phew!’ she whispered.")
    b_a1_sole = _block("c1", 3, "He smiled quietly.")
    b_albus = _block("c1", 4, "Albus Dumbledore greeted them.")
    b_minerva = _block("c1", 5, "Minerva nodded to McGonagall.")
    b_vernon = _block("c1", 6, "Vernon frowned at Uncle Vernon's car.")

    results = {
        b_filler.id: BlockProcessingResult(
            b_filler.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("er", "э-э"), GlossaryHint("um", "эм"), GlossaryHint("uh", "э")),
        ),
        b_filler_note.id: BlockProcessingResult(
            b_filler_note.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("er", "э-э", "Передаёт заминку персонажа."),),
        ),
        b_expressive.id: BlockProcessingResult(
            b_expressive.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("shoo", "кыш"), GlossaryHint("phew", "фух")),
        ),
        b_a1_sole.id: BlockProcessingResult(
            b_a1_sole.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("smiled", "улыбнулся"),),
        ),
        b_albus.id: BlockProcessingResult(
            b_albus.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("Albus Dumbledore", "Альбус Дамблдор"), GlossaryHint("Dumbledore", "Дамблдор")),
        ),
        b_minerva.id: BlockProcessingResult(
            b_minerva.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("Minerva", "Минерва"), GlossaryHint("McGonagall", "Макгонагалл")),
        ),
        b_vernon.id: BlockProcessingResult(
            b_vernon.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("Vernon", "Вернон"), GlossaryHint("Uncle Vernon", "дядя Вернон")),
        ),
    }
    sec = _section("c1", 0, "Chapter 1", (b_filler, b_filler_note, b_expressive, b_a1_sole, b_albus, b_minerva, b_vernon))
    layout = build_book_layout(_inputs(_document((sec,)), results=results, concepts=concepts, reader_level="a2"))

    # Bare fillers dropped without keep_idx rescue; note-protected filler preserved.
    assert _notes(layout, b_filler.id) == ()
    assert [n.term for n in _notes(layout, b_filler_note.id)] == ["er"]
    # Expressive interjections and ordinary A1 sole hint preserved!
    assert [n.term for n in _notes(layout, b_expressive.id)] == ["shoo", "phew"]
    assert [n.term for n in _notes(layout, b_a1_sole.id)] == ["to smile"]
    # Compound approved proper names with differing token counts dropped without keep_idx rescue!
    assert _notes(layout, b_albus.id) == ()
    assert _notes(layout, b_minerva.id) == ()
    assert _notes(layout, b_vernon.id) == ()


def test_mr_p1_review_regressions_bare_hint_false_friend_polysemy_and_proper_name_alignment() -> None:
    """MR P1 review regressions:
    1) Bare GlossaryHint in Ch1 does NOT suppress the only `false_friend` LanguageNote in the same chapter;
    2) Polysemous `_FALSE_FRIEND_WRAPPER_CORES` word (`familiar`: знакомый vs фамильяр) keeps both senses;
    3) Capitalized `Проф. Минерва Макгонагалл` aligns `Minerva McGonagall`, while `The Fat Lady` -> `Полная Дама` never registers `fat`.
    """
    from linguary.domain import ConceptType, LanguageNote, TermConcept, TermStatus, TermVariant
    from linguary.domain.content_plan import ContentEvidence, HelpEvidence, artifact_key

    def _note_ev(diff: Difficulty, note: LanguageNote) -> HelpEvidence:
        key = artifact_key(
            "language_note.note",
            note.block_id,
            {
                "original_excerpt": note.original_excerpt,
                "note": note.note,
                "translated_excerpt": note.translated_excerpt,
            },
        )
        return HelpEvidence(diff.id, diff.required_points[0].id, "language_note.note", note.block_id, key, note.note)

    # 1. Bare GlossaryHint("nervous", "взволнованный") in Ch1 MUST NOT suppress the sole false_friend LanguageNote in Ch1;
    #    a 2nd false_friend LanguageNote afterwards IS suppressed.
    b_bare = _block("c1", 0, "He looked nervous before the test.")
    b_ff1 = _block("c1", 1, "She felt nervous on the train.")
    b_ff2 = _block("c1", 2, "He was still nervous inside.")
    d_ff1 = _difficulty(b_ff1, "nervous", "false_friend", "d-ff1")
    d_ff2 = _difficulty(b_ff2, "nervous", "false_friend", "d-ff2")
    n_ff1 = LanguageNote("ln-ff1", b_ff1.id, "nervous", "«nervous» — взволнованный.")
    n_ff2 = LanguageNote("ln-ff2", b_ff2.id, "nervous", "Повтор: «nervous» — взволнованный.")
    plan_c1 = _plan(d_ff1, d_ff2)

    # 2. Polysemous `familiar` (`знакомый` vs `фамильяр` with ordinary notes, not false_friend) keeps BOTH senses!
    b_fam1 = _block("c1", 3, "A familiar voice called from the hall.")
    b_fam2 = _block("c1", 4, "Every witch kept a familiar beside her.")

    # 3. Capitalized `Проф.` strips cleanly (`Minerva McGonagall` -> `Минерва Макгонагалл`),
    #    and `The Fat Lady` -> `Полная Дама` does NOT register `fat` as an approved proper name!
    concepts = (
        TermConcept(
            "c-prof-mc",
            DOCUMENT_ID,
            ConceptType.PERSON,
            "Professor Minerva McGonagall",
            TermStatus.APPROVED,
            (TermVariant("c-prof-mc", "ru", "Проф. Минерва Макгонагалл", TermStatus.APPROVED),),
        ),
        TermConcept(
            "c-fat-lady",
            DOCUMENT_ID,
            ConceptType.PERSON,
            "The Fat Lady",
            TermStatus.APPROVED,
            (TermVariant("c-fat-lady", "ru", "Полная Дама", TermStatus.APPROVED),),
        ),
    )
    b_prof = _block("c1", 5, "Minerva McGonagall entered the room.")
    b_fat_lady = _block("c1", 6, "The Fat Lady guarded the portrait hole.")
    b_fat_word = _block("c1", 7, "Fat cats slept beside the hearth.")

    results = {
        b_bare.id: BlockProcessingResult(
            b_bare.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("nervous", "взволнованный"),),
        ),
        b_ff1.id: BlockProcessingResult(
            b_ff1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Она волновалась в поезде.",
            language_notes=(n_ff1,),
            content_evidence=ContentEvidence(plan_c1.sha256, (_note_ev(d_ff1, n_ff1),)),
        ),
        b_ff2.id: BlockProcessingResult(
            b_ff2.id,
            BlockTreatment.TRANSLATE,
            translated_text="Он всё ещё волновался внутри.",
            language_notes=(n_ff2,),
            content_evidence=ContentEvidence(plan_c1.sha256, (_note_ev(d_ff2, n_ff2),)),
        ),
        b_fam1.id: BlockProcessingResult(
            b_fam1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("familiar", "знакомый", "Привычный, хорошо известный."),),
        ),
        b_fam2.id: BlockProcessingResult(
            b_fam2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("familiar", "фамильяр", "Волшебное животное-спутник."),),
        ),
        b_prof.id: BlockProcessingResult(
            b_prof.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("Minerva McGonagall", "Минерва Макгонагалл"),),
        ),
        b_fat_lady.id: BlockProcessingResult(
            b_fat_lady.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("The Fat Lady", "Полная Дама"),),
        ),
        b_fat_word.id: BlockProcessingResult(
            b_fat_word.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("Fat", "Полная"),),
        ),
    }
    sec = _section("c1", 0, "Chapter 1", (b_bare, b_ff1, b_ff2, b_fam1, b_fam2, b_prof, b_fat_lady, b_fat_word))
    layout = build_book_layout(
        _inputs(_document((sec,)), results=results, analyses=(_analysis("a-c1", "c1", plan=plan_c1),), concepts=concepts, reader_level="a2")
    )

    # 1. Bare hint did NOT kill the only false_friend LanguageNote, while the 2nd false_friend note WAS suppressed.
    assert [(n.origin, n.body) for n in _notes(layout, b_ff1.id)] == [("language_note", ("«nervous» — взволнованный.",))]
    assert _notes(layout, b_ff2.id) == ()

    # 2. Both senses of polysemous `familiar` survive.
    assert [(n.term, n.body) for n in _notes(layout, b_fam1.id)] == [("familiar", ("знакомый", "Привычный, хорошо известный."))]
    assert [(n.term, n.body) for n in _notes(layout, b_fam2.id)] == [("familiar", ("фамильяр", "Волшебное животное-спутник."))]

    # 3. `Проф. Минерва Макгонагалл` drops `Minerva McGonagall`, `The Fat Lady` drops full name, and `"fat"` is NOT registered!
    assert _notes(layout, b_prof.id) == ()
    assert _notes(layout, b_fat_lady.id) == ()
    assert [(n.term, n.body) for n in _notes(layout, b_fat_word.id)] == [("Fat", ("Полная",))]
    from linguary.application.layout.book import _approved_proper_name_translations

    approved = _approved_proper_name_translations(concepts, "ru")
    assert "fat" not in approved
    assert "Минерва Макгонагалл" in approved["minerva mcgonagall"]
    assert "Полная Дама" in approved["the fat lady"]


def test_mr_q4_standalone_ipa_two_tier_gloss_fallback_no_cross_chapter_hint_reuse_and_english_help() -> None:
    """MR Q4: Tier-1 LLM gloss + Tier-2 approved glossary (names/possessive/plural/old DB), no Tier-3 hint reuse, empty in english_help."""
    from linguary.domain import GlossarySnapshot, GlossarySnapshotEntry

    def _p(
        blk: DocumentBlock,
        word: str,
        ipa: str,
        pid: str,
        *,
        proper: bool = False,
        gloss: str | None = None,
    ) -> PronunciationAssistance:
        start = blk.text.index(word)
        pos = "proper_noun" if proper else None
        ev = PronunciationEvidence(
            "wiktionary-kaikki",
            "wiktionary-kaikki@2026-10-30:parser-1",
            f"uk:1:{word}",
            None,
            pos,
            word,
            ipa,
            "Wiktionary / Kaikki",
            kind="lexicon_form",
            license_id="CC-BY-SA-4.0",
            source_uri="https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz",
        )
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            ev,
            gloss=gloss,
        )

    filler = " ".join(["quiet"] * 350)
    c1_b0 = _block("c1", 0, f"A mysterious owl flew from Surrey. {filler}")
    c1_b1 = _block("c1", 1, f"Hermione’s book lay beside Seamus and the Phoenixes. {filler}")
    c1_b2 = _block("c1", 2, f"He felt a cold draught from the window. {filler}")
    c2_b0 = _block("c2", 0, f"She drank a strange draught with Unapproved and brown. {filler}")

    def _tc(cid: str, kind: ConceptType, src: str, tr: str, status: TermStatus) -> TermConcept:
        return TermConcept(
            id=cid,
            book_id="book-1",
            type=kind,
            canonical_source_text=src,
            status=status,
            variants=(TermVariant(cid, "ru", tr, status),),
        )

    concepts = (
        _tc("c-hermione", ConceptType.PERSON, "Hermione Granger", "Гермиона Грейнджер", TermStatus.APPROVED),
        _tc("c-surrey", ConceptType.PLACE, "Surrey", "Суррей", TermStatus.LOCKED),
        _tc("c-phoenix", ConceptType.FICTIONAL_CONCEPT, "Phoenix", "феникс", TermStatus.APPROVED),
        _tc("c-brown", ConceptType.PERSON, "Brown", "Браун", TermStatus.APPROVED),
        _tc("c-unapp", ConceptType.PERSON, "Unapproved", "Неутверждённый", TermStatus.SUGGESTED),
    )
    snapshot = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Seamus Finnigan",
                translation="Симус Финниган",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
            ),
        )
    )
    results = {
        c1_b0.id: BlockProcessingResult(
            c1_b0.id,
            BlockTreatment.TRANSLATE,
            translated_text="Таинственная сова прилетела из Суррея.",
            pronunciation_assistances=(
                _p(c1_b0, "mysterious", "mɪˈstɪəriəs", "p-myst", gloss="таинственный"),
                # Simulates old DB entry without `proper_noun` POS (preserve_case=False, capitalized quote)
                _p(c1_b0, "Surrey", "ˈsʌri", "p-surrey", proper=False, gloss=None),
            ),
        ),
        c1_b1.id: BlockProcessingResult(
            c1_b1.id,
            BlockTreatment.TRANSLATE,
            translated_text="Книга Гермионы лежала рядом с Симусом и фениксами.",
            pronunciation_assistances=(
                _p(c1_b1, "Hermione’s", "həˈmaɪəniz", "p-herm", proper=True, gloss=None),
                _p(c1_b1, "Seamus", "ˈʃeɪməs", "p-seam", proper=True, gloss=None),
                _p(c1_b1, "Phoenixes", "ˈfiːnɪksɪz", "p-phx", proper=False, gloss=None),
            ),
        ),
        c1_b2.id: BlockProcessingResult(
            c1_b2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("draught", "сквозняк"),),
        ),
        c2_b0.id: BlockProcessingResult(
            c2_b0.id,
            BlockTreatment.TRANSLATE,
            translated_text="Она выпила странное зелье.",
            pronunciation_assistances=(
                # Homonym `draught` in Ch2 must NOT reuse Ch1's glossary_hint `"сквозняк"` (no Tier 3!).
                _p(c2_b0, "draught", "drɑːft", "p-draught", proper=False, gloss=None),
                _p(c2_b0, "Unapproved", "ˌʌnəˈpruːvd", "p-unapp", proper=True, gloss=None),
                # Lowercase `brown` must NOT pick up approved PERSON `Brown -> Браун`.
                _p(c2_b0, "brown", "braʊn", "p-brown", proper=False, gloss=None),
            ),
        ),
    }
    doc = _document((_section("c1", 0, "Chapter 1", (c1_b0, c1_b1, c1_b2)), _section("c2", 1, "Chapter 2", (c2_b0,))))
    layout = build_book_layout(
        LayoutInputs(
            document=doc,
            results=results,
            analyses=(),
            concepts=concepts,
            reader_level="a2",
            english_help=False,
            glossary_snapshot=snapshot,
        )
    )
    b0_standalone = {n.term: n.body for n in _notes(layout, c1_b0.id) if n.is_standalone_ipa}
    assert b0_standalone == {
        "mysterious": ("таинственный",),
        "surrey": ("Суррей",),
    }

    b1_standalone = {n.term: n.body for n in _notes(layout, c1_b1.id) if n.is_standalone_ipa}
    assert b1_standalone == {
        "Hermione’s": ("Гермиона",),
        "Seamus": ("Симус",),
        "phoenixes": ("феникс",),
    }

    c2_standalone = {n.term: n.body for n in _notes(layout, c2_b0.id) if n.is_standalone_ipa}
    assert c2_standalone["draught"] == ()
    assert c2_standalone["Unapproved"] == ()
    # Also verify directly that lowercase `brown` gets None from Tier-2 glossary lookup.
    from linguary.application.layout.book import _build_standalone_ipa_glossary_lookup
    from linguary.application.pronunciation_projection import PronunciationOccurrence

    gloss_lookup = _build_standalone_ipa_glossary_lookup(concepts, "ru", glossary_snapshot=snapshot)
    assert gloss_lookup(
        PronunciationOccurrence("h-b", c2_b0.id, 0, 5, "brown", "/braʊn/", "uk", "S", None, True, preserve_case=False)
    ) is None
    assert gloss_lookup(
        PronunciationOccurrence("h-B", c2_b0.id, 0, 5, "Brown", "/braʊn/", "uk", "S", None, True, preserve_case=True)
    ) == "Браун"

    # Regression: `"the <Proper Name>"` entries (`the Bloody Baron`, `the Fat Friar`, `the Leaky Cauldron`)
    # must stay proper-only so lowercase common words (`bloody`, `friar`, `cauldron`) never leak capitalized glosses.
    titled_concepts = (
        _tc("c-baron", ConceptType.PERSON, "the Bloody Baron", "Кровавый Барон", TermStatus.APPROVED),
        _tc("c-friar", ConceptType.PERSON, "the Fat Friar", "Толстый Монах", TermStatus.APPROVED),
    )
    titled_snapshot = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="the Leaky Cauldron",
                translation="Дырявый котёл",
                type=ConceptType.PLACE,
                status=TermStatus.APPROVED,
                aliases=("the Cauldron",),
            ),
        )
    )
    titled_lookup = _build_standalone_ipa_glossary_lookup(
        titled_concepts, "ru", glossary_snapshot=titled_snapshot
    )
    for common_word in ("bloody", "friar", "cauldron"):
        assert titled_lookup(
            PronunciationOccurrence(
                f"h-{common_word}", c2_b0.id, 0, len(common_word), common_word,
                "/test/", "uk", "S", None, True, preserve_case=False,
            )
        ) is None
    for proper_word, expected_ru in (
        ("Bloody", "Кровавый"),
        ("Baron", "Барон"),
        ("Friar", "Монах"),
        ("Cauldron", "Дырявый котёл"),
    ):
        assert titled_lookup(
            PronunciationOccurrence(
                f"h-{proper_word}", c2_b0.id, 0, len(proper_word), proper_word,
                "/test/", "uk", "S", None, True, preserve_case=True,
            )
        ) == expected_ru

    # Under `english_help=True`, standalone IPA never receives Russian glosses.
    eh_layout = build_book_layout(
        LayoutInputs(
            document=doc,
            results=results,
            analyses=(),
            concepts=concepts,
            reader_level="a2",
            english_help=True,
            glossary_snapshot=snapshot,
        )
    )
    for blk in (c1_b0, c1_b1, c2_b0):
        for note in _notes(eh_layout, blk.id):
            if note.is_standalone_ipa:
                assert note.body == ()









def test_false_friend_and_grammar_glosses_suppress_later_explanations() -> None:
    from linguary.domain import LanguageNote

    canonical = "«realise» — «осознать», а не «реализовать»."
    hints = (
        GlossaryHint("realise", "осознать", canonical),
        GlossaryHint("made him jump", "заставил подпрыгнуть", "После make ставится инфинитив без to."),
    )
    phrases = ("realise", "without realising", "realising this for the first time", "realized", "realise")
    sections = []
    results = {}
    blocks = []
    for index, phrase in enumerate(phrases):
        section_id = f"ch-{index}"
        block = _block(section_id, 0, f"They {phrase}. That made him jump.")
        blocks.append(block)
        sections.append(_section(section_id, index, f"Chapter {index + 1}", (block,)))
        if index in (0, 4):
            results[block.id] = BlockProcessingResult(
                block.id, BlockTreatment.GLOSSARY_ONLY,
                glossary_hints=hints if index == 0 else (GlossaryHint(phrase, "осознать"),),
            )
        else:
            results[block.id] = BlockProcessingResult(
                block.id, BlockTreatment.TRANSLATE, translated_text="Он осознал это.",
                language_notes=(
                    LanguageNote("lex", block.id, phrase, canonical),
                    LanguageNote("gr", block.id, "made him jump", "После make ставится инфинитив без to."),
                ),
            )
    layout = build_book_layout(_inputs(_document(tuple(sections)), results))
    assert len(_notes(layout, blocks[0].id)) == 2
    assert all(not _notes(layout, block.id) for block in blocks[1:])


def test_reflexive_stems_cognates_and_verbal_noun_limits() -> None:
    from linguary.application.layout.book import _is_false_friend_note_text, _verbal_noun_pair
    from linguary.application.layout.notes import ru_inflection_stem

    assert {ru_inflection_stem(form) for form in ("оказаться", "оказался", "оказалась", "оказалось", "оказались")} == {"оказ"}
    assert ru_inflection_stem("взялся") == ru_inflection_stem("взялась") == "взя"
    assert ru_inflection_stem("домовой") != ru_inflection_stem("дом")
    assert _is_false_friend_note_text('"accurate" – "точный", а не "аккуратный".')
    for source, wrong in (("rest", "рост"), ("bark", "брак"), ("trunk", "багажник")):
        assert not _is_false_friend_note_text(f"«{source}» — «значение», а не «{wrong}».")
    assert _verbal_noun_pair("проворчать", "ворчание")
    for left, right in (("часть", "счастье"), ("след", "наследство"), ("порт", "спорт")):
        assert not _verbal_noun_pair(left, right)


def test_known_grunt_is_not_rescued_again_in_whole_glossary_only_blocks() -> None:
    from linguary.application.layout.book import _deduplicate_glossary_hints

    history = {}
    for chapter, seq, translation, hidden in (
        (4, 1, "проворчать", False),
        (5, 23, "проворчать", False),
        (6, 48, "проворчать", False),
        (6, 50, "ворчание", True),
        (6, 52, "проворчать", True),
    ):
        block = _block(f"c{chapter}", seq, "They heard a grunt.")
        result = BlockProcessingResult(
            block.id, BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to grunt", translation, "Звук недовольства."),),
        )
        suppressed, _ = _deduplicate_glossary_hints(
            block, result, dropped_difficulty_ids=frozenset(), history=history,
            block_seq=seq, chapter_num=chapter,
        )
        assert (0 in suppressed) == hidden


def test_mixed_segment_rescues_only_translation_of_known_verbal_noun() -> None:
    from linguary.application.layout.book import _deduplicate_glossary_hints

    history = {}
    for chapter, seq in ((4, 1), (5, 23), (6, 48)):
        block = _block(f"c{chapter}", seq, "He began to grunt.")
        result = BlockProcessingResult(
            block.id, BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to grunt", "проворчать", "Низкий звук."),),
        )
        _deduplicate_glossary_hints(
            block, result, dropped_difficulty_ids=frozenset(), history=history, block_seq=seq, chapter_num=chapter,
        )
    text = "He slept. A grunt."
    block = _block("c6", 50, text, segments=(BlockSegment(0, 9, 0), BlockSegment(9, len(text), 1)))
    result = BlockProcessingResult(
        block.id, BlockTreatment.TRANSLATE, translated_text="Он спал.",
        glossary_hints=(GlossaryHint("grunt", "ворчание", "Другое пояснение."),),
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
        segment_translations=("Он спал.", None),
    )
    assert _deduplicate_glossary_hints(
        block, result, dropped_difficulty_ids=frozenset(), history=history, block_seq=50, chapter_num=6,
    ) == (frozenset(), frozenset({0}))


def test_false_friend_note_prefers_its_named_term_over_familiar_excerpt_word() -> None:
    from linguary.application.layout.book import _deduplicate_grammar_notes
    from linguary.domain import LanguageNote

    history = {}
    for chapter, excerpt, note in (
        (1, "actually", "Ложный друг: actually означает «на самом деле»."),
        (2, "actually read the magazine", "Ложный друг: magazine здесь означает «журнал», а не «магазин»."),
    ):
        result = BlockProcessingResult(
            "b", BlockTreatment.TRANSLATE, translated_text="Перевод.",
            language_notes=(LanguageNote("n", "b", excerpt, note),),
        )
        assert not _deduplicate_grammar_notes(
            result, dropped_difficulty_ids=frozenset(), history=history, chapter_num=chapter, block_seq=chapter,
        )
    assert "term:magazine" in history


@pytest.mark.parametrize("hint_first", [False, True])
@pytest.mark.parametrize("numbering", [
    "По британской нумерации этажей отсчёт начинается с нуля.",
    "В Британии этаж на уровне улицы называют «ground floor», а этаж над ним — «first floor».",
    "В Британии этаж на уровне земли называется «ground floor» и соответствует первому этажу, «third floor» — четвёртому.",
], ids=["numbering", "street-level", "equivalents"])
def test_floor_numbering_keeps_first_visible_explanation_across_chapters(hint_first: bool, numbering: str) -> None:
    from linguary.domain import LanguageNote

    missing = _block("c1", 0, "Take the stairs.")
    first = _block("c1", 1, "Meet on the ground floor.")
    later = _block("c2", 0, "She went to the first floor.")
    plain = _block("c2", 1, "On the second floor he scrubbed the floor.")
    doc = _document((
        _section("c1", 0, "Chapter 1", (missing, first)),
        _section("c2", 1, "Chapter 2", (later, plain)),
    ))
    mapping = "Ground floor — 1-й этаж, а first floor — 2-й."
    results = {
        missing.id: BlockProcessingResult(
            missing.id, BlockTreatment.TRANSLATE, "Поднимись по лестнице.",
            glossary_hints=(GlossaryHint("third floor", "четвёртый этаж", mapping),),
        ),
        first.id: BlockProcessingResult(
            first.id, BlockTreatment.TRANSLATE, "Встретимся на первом этаже.",
            glossary_hints=(GlossaryHint("ground floor", "первый этаж", numbering),) if hint_first else (),
            language_notes=() if hint_first else (LanguageNote("n1", first.id, "ground floor", numbering),),
        ),
        later.id: BlockProcessingResult(
            later.id, BlockTreatment.TRANSLATE, "Она пошла на второй этаж.",
            glossary_hints=() if hint_first else (GlossaryHint("first floor", "второй этаж", mapping),),
            language_notes=(LanguageNote("n2", later.id, "first floor", mapping),) if hint_first else (),
        ),
        plain.id: BlockProcessingResult(
            plain.id, BlockTreatment.TRANSLATE, "На третьем этаже он вымыл пол.",
            glossary_hints=(GlossaryHint("second floor", "третий этаж"),),
            language_notes=(LanguageNote("n3", plain.id, "scrubbed the floor", "Вымыл пол."),),
        ),
    }
    inputs = _inputs(doc, results, reader_level="a2")
    layout = build_book_layout(inputs)
    assert not _notes(layout, missing.id)
    assert any(numbering in n.body for n in _notes(layout, first.id))
    assert [n.body for n in _notes(layout, later.id)] == ([] if hint_first else [("второй этаж",)])
    assert [n.body for n in _notes(layout, plain.id)] == [("третий этаж",), ("Вымыл пол.",)]
    assert build_book_layout(inputs) == layout


def test_repeated_floor_explanation_preserves_sole_help_in_untranslated_segment() -> None:
    from linguary.domain import LanguageNote

    first = _block("c1", 0, "Take the lift from the ground floor to the first floor.")
    text = "Take the stairs. The second floor has a lift."
    cut = text.index(" The")
    mixed = _block("c2", 0, text, segments=(BlockSegment(0, cut, 0), BlockSegment(cut, len(text), 1)))
    sole = _block("c2", 1, "They left the second floor.")
    shared = _block("c2", 2, "The attic was on the third floor.")
    doc = _document((
        _section("c1", 0, "Chapter 1", (first,)),
        _section("c2", 1, "Chapter 2", (mixed, sole, shared)),
    ))
    explanation = "В Британии этажи нумеруют с нуля."
    results = {
        first.id: BlockProcessingResult(
            first.id, BlockTreatment.TRANSLATE, "Поднимись на лифте с первого этажа на второй.",
            language_notes=(
                LanguageNote("n1", first.id, "ground floor", "Ground floor — 1-й этаж, а first floor — 2-й."),
                LanguageNote("n2", first.id, "lift", "Лифт."),
            ),
        ),
        mixed.id: BlockProcessingResult(
            mixed.id, BlockTreatment.TRANSLATE, "Поднимись по лестнице.",
            segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
            segment_translations=("Поднимись по лестнице.", None),
            glossary_hints=(GlossaryHint("stairs", "лестница"),),
            language_notes=(
                LanguageNote("n3", mixed.id, "second floor", explanation),
                LanguageNote("n4", mixed.id, "lift", "Лифт."),
            ),
        ),
        sole.id: BlockProcessingResult(
            sole.id, BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("second floor", "третий этаж", explanation), GlossaryHint("cellar", "подвал")),
        ),
        shared.id: BlockProcessingResult(
            shared.id, BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("attic", "чердак"), GlossaryHint("third floor", "четвёртый этаж", explanation)),
        ),
    }
    layout = build_book_layout(_inputs(doc, results, reader_level="a2"))
    assert [(n.marker_end, n.body) for n in _notes(layout, mixed.id) if n.marker_end > cut] == [
        (text.index(" has"), (explanation,)),
    ]
    assert [n.body for n in _notes(layout, sole.id)] == [("третий этаж", explanation)]
    assert [n.body for n in _notes(layout, shared.id)] == [("чердак",), ("четвёртый этаж",)]


@pytest.mark.parametrize("text", [
    "Первый этаж британского дома.", "В Британии нумеруют квартиры по порядку.", "В Британии здесь 1 комната.",
], ids=["house", "flats", "number"])
def test_floor_numbering_requires_a_comparison_and_uses_reading_order(text: str) -> None:
    from linguary.domain import LanguageNote

    plain = _block("c1", 0, "Meet on the ground floor.")
    pair = _block("c1", 1, "From the first floor to the second floor.")
    last = _block("c1", 2, "The room is on the third floor.")
    doc = _document((_section("c1", 0, "Chapter 1", (plain, pair, last)),))
    numbering = "В Британии этажи нумеруют с нуля."
    mapping = "Ground floor — 1-й этаж, а first floor — 2-й."
    results = {
        plain.id: BlockProcessingResult(
            plain.id, BlockTreatment.TRANSLATE, "Встретимся на первом этаже.",
            language_notes=(LanguageNote("n1", plain.id, "ground floor", text),),
        ),
        pair.id: BlockProcessingResult(
            pair.id, BlockTreatment.TRANSLATE, "Со второго этажа на третий.",
            glossary_hints=(
                GlossaryHint("second floor", "третий этаж", mapping),
                GlossaryHint("first floor", "второй этаж", numbering),
            ),
        ),
        last.id: BlockProcessingResult(
            last.id, BlockTreatment.GLOSSARY_ONLY, glossary_hints=(GlossaryHint("stairs", "лестница"),),
            language_notes=(LanguageNote("n2", last.id, "third floor", mapping),),
        ),
    }
    layout = build_book_layout(_inputs(doc, results, reader_level="a2"))
    assert [n.body for n in _notes(layout, pair.id)] == [("второй этаж", numbering), ("третий этаж",)]
    assert [n.body for n in _notes(layout, last.id)] == [(mapping,)]
