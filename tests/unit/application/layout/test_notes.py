"""Notes projected for one block: markers, labels, and merged anchors."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest

from linguary.application.explained_expressions import expression_words
from linguary.application.layout.notes import KIND_LABELS, LayoutNote, block_notes
from linguary.application.layout.units import block_units
from linguary.application.pronunciation_projection import PronunciationOccurrence
from linguary.domain import (
    BlockSegment,
    BlockTreatment,
    BlockType,
    DocumentBlock,
    GlossaryHint,
    LanguageNote,
    SourceReference,
)
from linguary.domain.content_plan import (
    DIFFICULTY_KINDS,
    ContentEvidence,
    ContentPlan,
    Difficulty,
    HelpEvidence,
    RequiredPoint,
    SourceAnchor,
    artifact_key,
)
from linguary.domain.learning import FragmentAssistance
from linguary.domain.processing import BlockProcessingResult


def _block(text: str) -> DocumentBlock:
    """A paragraph whose only varying input is the source text."""
    return DocumentBlock.create(
        document_id="book-1",
        section_id="section-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=text,
        source_reference=SourceReference(
            resource_path="chapter.xhtml",
            structural_path="/body/p[1]",
        ),
    )


def _end(text: str, quote: str) -> int:
    """End offset of the first exact occurrence."""
    start = text.find(quote)
    assert start >= 0
    return start + len(quote)


def _anchor(block: DocumentBlock, quote: str, start: int | None = None) -> SourceAnchor:
    """An anchor whose quote sits at `start` in this block."""
    if start is None:
        start = block.text.find(quote)
    return SourceAnchor(block.id, start, start + len(quote), quote)


def _difficulty(
    block_id: str,
    anchors: tuple[SourceAnchor, ...],
    kind: str,
    *,
    difficulty_id: str | None = None,
    help_kind: str = "explanation",
) -> Difficulty:
    """One difficulty owned by `block_id`."""
    chosen = difficulty_id or f"d-{kind}"
    return Difficulty(
        chosen,
        anchors,
        block_id,
        kind,
        "useful",
        help_kind,
        (RequiredPoint(f"p-{chosen}", "Explain the point"),),
    )


def _plan(*difficulties: Difficulty) -> ContentPlan:
    return ContentPlan(difficulties=difficulties)


def _result(
    block: DocumentBlock,
    *,
    treatment: BlockTreatment = BlockTreatment.READ_AS_IS,
    translation: str | None = None,
    hints: tuple[GlossaryHint, ...] = (),
    notes: tuple[LanguageNote, ...] = (),
    assistances: tuple[FragmentAssistance, ...] = (),
    evidence: ContentEvidence | tuple[()] = (),
) -> BlockProcessingResult:
    return BlockProcessingResult(
        block.id,
        treatment,
        translated_text=translation,
        glossary_hints=hints,
        language_notes=notes,
        fragment_assistances=assistances,
        content_evidence=evidence,
    )


def _assistance(
    difficulty: Difficulty,
    text: str | None,
    kind: str = "sentence_rephrase",
    anchors: tuple[SourceAnchor, ...] | None = None,
) -> FragmentAssistance:
    return FragmentAssistance(
        difficulty.id,
        tuple(point.id for point in difficulty.required_points),
        kind,
        text,
        difficulty.anchors if anchors is None else anchors,
    )


def _pron(
    block: DocumentBlock,
    quote: str,
    ipa: str,
    variant: Literal["uk", "us"],
    *,
    start: int | None = None,
    block_id: str | None = None,
) -> PronunciationOccurrence:
    if start is None:
        start = block.text.find(quote)
    return PronunciationOccurrence(
        hint_id=f"h-{quote}-{start}",
        block_id=block.id if block_id is None else block_id,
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


def _hint_notes(text: str, *hints: GlossaryHint) -> tuple[LayoutNote, ...]:
    """Glossary notes for `text`, with no plan and no pronunciation."""
    block = _block(text)
    return block_notes(
        block,
        _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=hints),
        None,
        (),
    )


def _span_end(text: str, surface: str) -> int:
    """Exclusive end of the first `surface` fragment."""
    return text.index(surface) + len(surface)


def _note_key(note: LanguageNote) -> str:
    content = {
        "original_excerpt": note.original_excerpt,
        "note": note.note,
        "translated_excerpt": note.translated_excerpt,
    }
    return artifact_key("language_note.note", note.block_id, content)


def test_hint_marker_after_first_occurrence() -> None:
    """A hint marker is the end of the first exact `original`, not a later copy."""
    text = "Keep the tale, not that tale."
    block = _block(text)
    tale = GlossaryHint("tale", "сказка", "история")
    keep = GlossaryHint("Keep", "держать")
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(tale, keep),
    )

    notes = block_notes(block, result, None, ())

    assert notes == (
        LayoutNote((), "Keep", None, None, ("держать",), _end(text, "Keep"), "glossary_hint", ()),
        LayoutNote(
            (),
            "tale",
            None,
            None,
            ("сказка", "история"),
            _end(text, "tale"),
            "glossary_hint",
            (),
        ),
    )
    assert notes[1].marker_end == 13
    assert notes[1].marker_end != text.rfind("tale") + len("tale")


def test_note_without_occurrence_has_no_marker() -> None:
    """Grounded hints without exact span and unmatched language notes stay after marked notes; phantom hints drop."""
    text = "The tale is told."
    block = _block(text)
    missing_hint = GlossaryHint("missing", "нет")
    stem_hint = GlossaryHint("tales", "сказки")
    present = LanguageNote("n-tale", block.id, "tale", "Про сказку.")
    absent = LanguageNote("n-absent", block.id, "never-seen", "Нет в тексте.")
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(missing_hint, stem_hint),
        notes=(present, absent),
    )

    notes = block_notes(block, result, None, ())

    assert notes == (
        LayoutNote((), None, None, None, ("Про сказку.",), _end(text, "tale"), "language_note", ()),
        LayoutNote((), "tales", None, None, ("сказки",), None, "glossary_hint", ()),
        LayoutNote((), None, None, None, ("Нет в тексте.",), None, "language_note", ()),
    )


def test_unresolved_assistance_omitted() -> None:
    """Unresolved help is dropped. A resolved marker is the last anchor end in this block."""
    text = "alpha beta gamma"
    block = _block(text)
    alpha = _anchor(block, "alpha")
    gamma = _anchor(block, "gamma")
    foreign = SourceAnchor("other-block", 0, 20, "z" * 20)
    beta = _anchor(block, "beta")
    resolved = _difficulty(block.id, (gamma, alpha), "grammar", difficulty_id="d-grammar")
    pending = _difficulty(block.id, (beta,), "wordplay", difficulty_id="d-wordplay")
    ready = _assistance(
        resolved,
        "Готовое объяснение.",
        anchors=(gamma, foreign, alpha),
    )
    skipped = _assistance(pending, None, kind="unresolved", anchors=(beta,))
    result = _result(block, assistances=(skipped, ready))

    notes = block_notes(block, result, _plan(resolved, pending), ())

    assert notes == (
        LayoutNote(
            (),
            None,
            None,
            None,
            ("Готовое объяснение.",),
            gamma.end,
            "assistance",
            ("grammar",),
            body_language="en",
        ),
    )
    assert gamma.end == 16
    assert gamma.end > alpha.end
    assert foreign.end > gamma.end


def test_language_reference_phrase_stripped_anywhere() -> None:
    """`Языковая справка:` is removed before `Языковая справка`, anywhere in a body piece."""
    text = "word phrase here"
    block = _block(text)
    hint = GlossaryHint("word", "Языковая справка:", "  Языковая справка  значение")
    note = LanguageNote(
        "n-phrase",
        block.id,
        "phrase",
        "До Языковая справка: середина, затем Языковая справка конец. "
        "Префикс Языковая справка:хвост. языковая справка",
    )
    difficulty = _difficulty(block.id, (_anchor(block, "here"),), "idiom")
    assistance = _assistance(
        difficulty,
        "Языковая справка без двоеточия и Языковая справка: с ним.",
    )
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(hint,),
        notes=(note,),
        assistances=(assistance,),
    )

    notes = block_notes(block, result, None, ())

    assert notes == (
        LayoutNote((), "word", None, None, ("значение",), _end(text, "word"), "glossary_hint", ()),
        LayoutNote(
            (),
            None,
            None,
            None,
            ("До  середина, затем  конец. Префикс хвост. языковая справка",),
            _end(text, "phrase"),
            "language_note",
            (),
        ),
        LayoutNote(
            (),
            None,
            None,
            None,
            ("без двоеточия и  с ним.",),
            _end(text, "here"),
            "assistance",
            (),
            body_language="en",
        ),
    )


def test_kind_label_from_help_evidence() -> None:
    """A label comes from the difficulty whose artifact key matches the hint or note."""
    assert tuple(KIND_LABELS) == (
        "wordplay",
        "grammar",
        "idiom",
        "cultural_reference",
        "semantic_relation",
        "false_friend",
        "speech_style",
        "parody",
        "vocabulary",
    )
    assert dict(KIND_LABELS) == {
        "wordplay": "Игра слов.",
        "grammar": None,
        "idiom": None,
        "cultural_reference": None,
        "semantic_relation": None,
        "false_friend": "Ложный друг.",
        "speech_style": "Речь персонажа.",
        "parody": "Пародия.",
        "vocabulary": None,
    }
    assert set(KIND_LABELS) == DIFFICULTY_KINDS

    text = "goose river culture bridge"
    block = _block(text)
    goose = GlossaryHint("goose", "гусыня", "не дурак")
    river = GlossaryHint("river", "река")
    culture = GlossaryHint("culture", "культура", "не то")
    bridge = LanguageNote("n-bridge", block.id, "bridge", "Мост в переносном смысле.", "мост")
    false_friend = _difficulty(block.id, (_anchor(block, "goose"),), "false_friend", difficulty_id="d-false")
    vocabulary = _difficulty(block.id, (_anchor(block, "river"),), "vocabulary", difficulty_id="d-vocab")
    cultural = _difficulty(
        block.id, (_anchor(block, "culture"),), "cultural_reference", difficulty_id="d-culture"
    )
    sense = _difficulty(
        block.id, (_anchor(block, "bridge"),), "semantic_relation", difficulty_id="d-sense"
    )
    plan = _plan(false_friend, vocabulary, cultural, sense)
    evidence = ContentEvidence(
        plan.sha256,
        (
            HelpEvidence(
                false_friend.id,
                false_friend.required_points[0].id,
                "glossary_hint.translation",
                block.id,
                _hint_key("glossary_hint.translation", goose, block.id),
                goose.translation,
            ),
            HelpEvidence(
                vocabulary.id,
                vocabulary.required_points[0].id,
                "glossary_hint.note",
                block.id,
                _hint_key("glossary_hint.note", river, block.id),
                river.translation,
            ),
            HelpEvidence(
                cultural.id,
                cultural.required_points[0].id,
                "glossary_hint.note",
                block.id,
                "wrong-key",
                culture.translation,
            ),
            HelpEvidence(
                sense.id,
                sense.required_points[0].id,
                "language_note.note",
                block.id,
                _note_key(bridge),
                bridge.note,
            ),
        ),
    )
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(goose, river, culture),
        notes=(bridge,),
        evidence=evidence,
    )

    notes = block_notes(block, result, plan, ())

    assert notes == (
        LayoutNote(
            ("Ложный друг.",),
            "goose",
            None,
            None,
            ("гусыня", "не дурак"),
            _end(text, "goose"),
            "glossary_hint",
            ("false_friend",),
        ),
        LayoutNote(
            (),
            "river",
            None,
            None,
            ("река",),
            _end(text, "river"),
            "glossary_hint",
            ("vocabulary",),
        ),
        LayoutNote(
            (),
            "culture",
            None,
            None,
            ("культура", "не то"),
            _end(text, "culture"),
            "glossary_hint",
            (),
        ),
        LayoutNote(
            (),
            None,
            None,
            None,
            ("Мост в переносном смысле.",),
            _end(text, "bridge"),
            "language_note",
            ("semantic_relation",),
        ),
    )


def test_english_help_lexical_hint_has_no_label() -> None:
    """In English help, `lexical_hint` assistance has no label. Other assistance keeps its kind."""
    text = "Alice remarked the goose"
    block = _block(text)
    lexical = _difficulty(
        block.id,
        (_anchor(block, "remarked"),),
        "false_friend",
        difficulty_id="a-friend",
        help_kind="lexical_hint",
    )
    grammar = _difficulty(
        block.id,
        (_anchor(block, "goose"),),
        "grammar",
        difficulty_id="b-grammar",
    )
    lexical_help = _assistance(lexical, "похоже на замечание, значит другое", kind="lexical_hint")
    other_help = _assistance(grammar, "гусыня, не «дура»")
    result = _result(block, assistances=(lexical_help, other_help))
    plan = _plan(lexical, grammar)

    hidden = block_notes(block, result, plan, (), english_help=True)
    shown = block_notes(block, result, plan, (), english_help=False)

    assert hidden == (
        LayoutNote(
            (),
            None,
            None,
            None,
            ("похоже на замечание, значит другое",),
            _end(text, "remarked"),
            "assistance",
            ("false_friend",),
            body_language="en",
        ),
        LayoutNote(
            (),
            None,
            None,
            None,
            ("гусыня, не «дура»",),
            _end(text, "goose"),
            "assistance",
            ("grammar",),
            body_language="en",
        ),
    )
    assert shown[0].labels == ("Ложный друг.",)
    assert shown[1].labels == ()


def test_pronunciation_merged_into_matching_hint() -> None:
    """A pronunciation whose quote equals a hint fills that hint and does not add a note."""
    text = "tale, then tale and tail"
    block = _block(text)
    hint = GlossaryHint("tale", "сказка")
    result = _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(hint,))
    first = _pron(block, "tale", "/teɪl/", "uk", start=text.find("tale", 1))
    extra = _pron(block, "tale", "/tɛl/", "us", start=0)
    tail = _pron(block, "tail", "/teɪl/", "us")
    foreign = _pron(block, "ghost", "/ɡəʊst/", "uk", start=0, block_id="other-block")

    notes = block_notes(block, result, None, (first, extra, tail, foreign))

    assert notes == (
        LayoutNote((), "tale", "/teɪl/", "uk", ("сказка",), _end(text, "tale"), "glossary_hint", ()),
        LayoutNote(
            ("Произношение.",),
            "tail",
            "/teɪl/",
            "us",
            (),
            _end(text, "tail"),
            "pronunciation",
            (),
            is_standalone_ipa=True,
        ),
    )
    assert notes[0].marker_end == 4
    assert first.end == 15


def test_attached_pronunciation_records_ipa_form_only_when_inflected() -> None:
    """`to yawn` with surface `yawned` carries `ipa_form='yawned'`; matching base form keeps `None`."""
    text = "He yawned loudly, then let out a yawn."
    block = _block(text)
    inflected_hint = GlossaryHint("to yawn", "зевать")
    base_hint = GlossaryHint("yawn", "зевок")
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(inflected_hint, base_hint),
    )
    yawned_pron = _pron(block, "yawned", "/jɔːnd/", "uk")
    yawn_pron = _pron(block, "yawn", "/jɔːn/", "uk", start=text.rfind("yawn"))

    notes = block_notes(block, result, None, (yawned_pron, yawn_pron))
    assert len(notes) == 2
    assert notes[0].term == "to yawn"
    assert notes[0].ipa == "/jɔːnd/"
    assert notes[0].ipa_form == "yawned"
    assert notes[0].is_standalone_ipa is False
    assert notes[1].term == "yawn"
    assert notes[1].ipa == "/jɔːn/"
    assert notes[1].ipa_form is None


def test_irregular_verb_hint_pairs_surface_form_without_duplicating_ipa_form() -> None:
    """Single-word irregular verbs display `to <base> (<surface>)` without duplicating `ipa_form`."""
    from linguary.adapters.epub.layout_render import render_unit
    from linguary.adapters.epub.writer import _SectionState, _element
    from linguary.application.layout.units import LayoutUnit, NumberedNote
    from linguary.domain import DocumentSection

    cases = (
        ("Harry clung to the broom.", "to cling", "цепляться", "clung", "to cling (clung)"),
        ("He crept down the stairs.", "to creep", "красться", "crept", "to creep (crept)"),
        ("We swore we would stop it.", "to swear", "клясться", "swore", "to swear (swore)"),
        ("The dragon fled into the night.", "to flee", "бежать", "fled", "to flee (fled)"),
        ("He lay awake in the dark.", "to lie", "лежать", "lay", "to lie (lay)"),
        # Transparent / regular / base forms stay plain infinitive:
        ("The fire burned all night.", "to burn", "гореть", "burned", "to burn"),
        ("She was writing a letter.", "to write", "писать", "writing", "to write"),
        ("He goes to school.", "to go", "ходить", "goes", "to go"),
        ("Hold on and cling tight.", "to cling", "цепляться", "cling", "to cling"),
    )
    for text, original, translation, surface, expected_term in cases:
        block = _block(text)
        notes = block_notes(
            block,
            _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(GlossaryHint(original, translation),)),
            None,
            (),
        )
        assert len(notes) == 1
        assert notes[0].term == expected_term
        assert notes[0].marker_end == _end(text, surface)

    # With attached IPA for `clung`: `ipa_form` stays None so EPUB does not duplicate `(clung /klʌŋ/)`.
    text = "Harry clung to the broom."
    block = _block(text)
    clung_notes = block_notes(
        block,
        _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(GlossaryHint("to cling", "цепляться"),)),
        None,
        (_pron(block, "clung", "/klʌŋ/", "uk"),),
    )
    assert len(clung_notes) == 1
    assert clung_notes[0].term == "to cling (clung)"
    assert clung_notes[0].ipa == "/klʌŋ/"
    assert clung_notes[0].ipa_form is None

    host = _element("div")
    unit = LayoutUnit(
        block_id=block.id,
        start=0,
        end=len(text),
        translation=None,
        speaker=None,
        notes=(NumberedNote(1, clung_notes[0]),),
        continues=False,
        ends_paragraph=True,
        lines=False,
    )
    section = DocumentSection(block.section_id, "b1", "Ch 1", 0, "ch1.xhtml", (block,))
    render_unit(
        host,
        block,
        unit,
        state=_SectionState(section=section, href="ch1.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
    )
    rendered_note = "".join(next(el for el in host.iter() if el.tag.endswith("li")).itertext())
    assert "to cling (clung) /klʌŋ/ — цепляться" in rendered_note
    assert rendered_note.count("clung") == 1

    # Base-form infinitive `to <base>` with matching `quote == <base>` sets `ipa_form="<base>"`
    # and renders `to guess (guess /ɡɛs/)` instead of attaching `/ɡɛs/` directly after `to guess`.
    guess_text = "Can you guess the answer?"
    guess_block = _block(guess_text)
    guess_notes = block_notes(
        guess_block,
        _result(
            guess_block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(GlossaryHint("to guess", "угадать"),),
        ),
        None,
        (_pron(guess_block, "guess", "/ɡɛs/", "uk"),),
    )
    assert len(guess_notes) == 1
    assert (guess_notes[0].term, guess_notes[0].ipa, guess_notes[0].ipa_form) == (
        "to guess",
        "/ɡɛs/",
        "guess",
    )
    guess_host = _element("div")
    guess_unit = LayoutUnit(
        block_id=guess_block.id,
        start=0,
        end=len(guess_text),
        translation=None,
        speaker=None,
        notes=(NumberedNote(1, guess_notes[0]),),
        continues=False,
        ends_paragraph=True,
        lines=False,
    )
    guess_section = DocumentSection(guess_block.section_id, "b1", "Ch 1", 0, "ch1.xhtml", (guess_block,))
    render_unit(
        guess_host,
        guess_block,
        guess_unit,
        state=_SectionState(section=guess_section, href="ch1.xhtml", number=1),
        source_language="en",
        target_language="ru",
        show_ipa_variant=False,
    )
    rendered_guess = "".join(next(el for el in guess_host.iter() if el.tag.endswith("li")).itertext())
    assert "to guess (guess /ɡɛs/) — угадать" in rendered_guess


def test_identical_anchor_difficulties_merge_labels() -> None:
    """Equal anchor tuples are one note. Labels follow plan order and skip vocabulary."""
    text = "Curiouser and curiouser, said Alice."
    block = _block(text)
    shared = _anchor(block, "Curiouser and curiouser")
    nearby = _anchor(block, "Alice")
    grammar = _difficulty(block.id, (shared,), "grammar", difficulty_id="a-grammar")
    vocabulary = _difficulty(block.id, (shared,), "vocabulary", difficulty_id="b-vocabulary")
    wordplay = _difficulty(block.id, (shared,), "wordplay", difficulty_id="c-wordplay")
    idiom = _difficulty(block.id, (nearby,), "idiom", difficulty_id="d-idiom")
    assistances = (
        _assistance(wordplay, "Нарочно ломает слово."),
        _assistance(idiom, "Это не идиома рядом."),
        _assistance(vocabulary, "Любопытнее."),
        _assistance(grammar, "Неправильная степень сравнения."),
    )
    result = _result(block, assistances=assistances)

    notes = block_notes(block, result, _plan(grammar, vocabulary, wordplay, idiom), ())

    assert notes == (
        LayoutNote(
            ("Игра слов.",),
            None,
            None,
            None,
            ("Нарочно ломает слово.", "Любопытнее.", "Неправильная степень сравнения."),
            shared.end,
            "assistance",
            ("grammar", "vocabulary", "wordplay"),
            body_language="en",
        ),
        LayoutNote(
            (),
            None,
            None,
            None,
            ("Это не идиома рядом.",),
            nearby.end,
            "assistance",
            ("idiom",),
            body_language="en",
        ),
    )
    assert all("," not in label for note in notes for label in note.labels)


def test_editorial_self_check_and_redundant_agreement_hint_note_stripped() -> None:
    """Self-check tails drop off. A hint note that only restates agreement is discarded."""
    text = "Yes the phrase holds here"
    block = _block(text)
    agreement = GlossaryHint(
        "Yes",
        "да",
        "разговорное подтверждение чужих слов кивком",
    )
    refers = GlossaryHint(
        "holds",
        "держит",
        "говорящий соглашается и ссылается на реплику собеседника",
    )
    kept = GlossaryHint(
        "phrase",
        "фраза",
        "устойчивый оборот; вариант стоит проверить",
    )
    note = LanguageNote(
        "n-here",
        block.id,
        "here",
        "Середина. Вариант стоит проверить. Конец; вариант стоит проверить",
    )
    difficulty = _difficulty(block.id, (_anchor(block, "the"),), "grammar")
    assistance = _assistance(difficulty, "Артикль не переводится. Вариант стоит проверить.")
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(agreement, refers, kept),
        notes=(note,),
        assistances=(assistance,),
    )

    notes = block_notes(block, result, _plan(difficulty), ())

    assert notes == (
        LayoutNote((), "Yes", None, None, ("да",), _end(text, "Yes"), "glossary_hint", ()),
        LayoutNote(
            (),
            None,
            None,
            None,
            ("Артикль не переводится",),
            _end(text, "the"),
            "assistance",
            ("grammar",),
            body_language="en",
        ),
        LayoutNote(
            (),
            "phrase",
            None,
            None,
            ("фраза", "устойчивый оборот"),
            _end(text, "phrase"),
            "glossary_hint",
            (),
        ),
        LayoutNote(
            (),
            "holds",
            None,
            None,
            ("держит",),
            _end(text, "holds"),
            "glossary_hint",
            (),
        ),
        LayoutNote(
            (),
            None,
            None,
            None,
            ("Середина. Вариант стоит проверить. Конец",),
            _end(text, "here"),
            "language_note",
            (),
        ),
    )


def test_translate_block_drops_redundant_sentence_term_and_translation_in_note() -> None:
    """A translated block hides a long sentence and a translation already quoted in the note."""
    rumbling = "A low rumbling sound had broken the silence around them."
    passage = (
        "not knowing he was special, not knowing he was famous, not knowing he would be "
        "woken in a few hours by Mrs Dursley's scream as she opened the front door to put "
        "out the milk bottles"
    )
    thanks = "thank you very much"
    five = "silence around them at night"
    six = "silence around them at the night"
    assert len(expression_words(rumbling)) == 10
    assert len(expression_words(passage)) > 5
    assert len(expression_words(thanks)) == 4
    assert len(expression_words(five)) == 5
    assert len(expression_words(six)) == 6
    text = " ".join((rumbling, passage, thanks, five, six))
    block = _block(text)
    rumbling_hint = GlossaryHint(rumbling, "Низкий рокот нарушил тишину.", "Звук шёл из-за двери.")
    passage_hint = GlossaryHint(passage, "не зная, что он особенный", "Гарри ещё не знает о себе.")
    thanks_hint = GlossaryHint(
        thanks,
        "уж поверьте",
        "Ироничная присказка со значением «Уж Поверьте», а не благодарность.",
    )
    five_hint = GlossaryHint(five, "коротко", "Пояснение к короткой фразе.")
    six_hint = GlossaryHint(six, "чуть длиннее", "Пояснение к фразе из шести слов.")
    result = _result(
        block,
        treatment=BlockTreatment.TRANSLATE,
        translation="Полный перевод абзаца.",
        hints=(rumbling_hint, passage_hint, thanks_hint, five_hint, six_hint),
    )

    notes = block_notes(block, result, None, ())

    assert [note.term for note in notes] == [None, None, thanks, five, None]
    assert notes[0].body == ("Звук шёл из-за двери.",)
    assert "Низкий рокот" not in "".join(notes[0].body)
    assert notes[0].marker_end == _end(text, rumbling.rstrip("."))
    assert notes[1].body == ("Гарри ещё не знает о себе.",)
    assert notes[1].marker_end == _end(text, passage)
    assert notes[2].body == (
        "Ироничная присказка со значением «Уж Поверьте», а не благодарность.",
    )
    assert "".join(notes[2].body).casefold().count("уж поверьте") == 1
    assert notes[3].body == ("коротко", "Пояснение к короткой фразе.")
    assert notes[4].body == ("Пояснение к фразе из шести слов.",)
    assert "чуть длиннее" not in "".join(notes[4].body)
    glossary_block = _block(rumbling)
    glossary = _result(
        glossary_block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(rumbling_hint,),
    )
    kept = block_notes(glossary_block, glossary, None, ())
    assert kept[0].term == rumbling
    assert kept[0].body == ("Низкий рокот нарушил тишину.", "Звук шёл из-за двери.")


def test_verb_glossary_hint_normalized_to_infinitive_and_redundant_definition_dropped() -> None:
    """Past-tense verbs become `to` infinitives; a repeated headword gloss and speech label go."""
    text = "They sniggered then nodded vigorously and spoke stiffly."
    block = _block(text)
    sniggered = GlossaryHint(
        "sniggered",
        "хихикнули, засмеялись с ехидством",
        "Snigger — хихикать, смеяться с ехидством",
    )
    nodded = GlossaryHint("nodded", "кивнула", "Nod — кивнуть")
    vigorously = GlossaryHint("vigorously", "энергично", "Vigorously — энергично, сильно")
    stiffly = GlossaryHint("stiffly", "сухо", "Помета к глаголу речи: сказала сдержанно")
    vocabulary = _difficulty(
        block.id, (_anchor(block, "sniggered"),), "vocabulary", difficulty_id="d-snigger"
    )
    plan = _plan(vocabulary)
    evidence = ContentEvidence(
        plan.sha256,
        (
            HelpEvidence(
                vocabulary.id,
                vocabulary.required_points[0].id,
                "glossary_hint.translation",
                block.id,
                _hint_key("glossary_hint.translation", sniggered, block.id),
                sniggered.translation,
            ),
        ),
    )
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(sniggered, nodded, vigorously, stiffly),
        evidence=evidence,
    )
    pronunciation = _pron(block, "sniggered", "/ˈsnɪɡəd/", "uk")

    notes = block_notes(block, result, plan, (pronunciation,))

    assert [note.term for note in notes] == ["to snigger", "to nod", "vigorously", "stiffly"]
    assert notes[0].body == ("хихикать, засмеяться с ехидством",)
    assert "Snigger" not in "".join(notes[0].body)
    assert notes[0].marker_end == _end(text, "sniggered")
    assert notes[0].ipa == "/ˈsnɪɡəd/"
    assert notes[0].difficulty_kinds == ("vocabulary",)
    assert notes[0].labels == ()
    assert notes[1].body == ("кивнуть",)
    assert notes[1].marker_end == _end(text, "nodded")
    assert notes[2].body == ("энергично",)
    assert "Vigorously" not in "".join(notes[2].body)
    assert notes[3].body == ("сухо", "сказала сдержанно")
    assert "Помета" not in "".join(notes[3].body)
    samples = (
        ("gasped", "ахнула", "to gasp", "ахнуть"),
        ("moaned", "простонал", "to moan", "простонать"),
        ("sniffed", "шмыгнула", "to sniff", "шмыгнуть"),
        ("peered", "всмотрелась", "to peer", "всмотреться"),
        ("winked", "подмигнула", "to wink", "подмигнуть"),
        ("groaned", "охнул", "to groan", "охнуть"),
        ("chuckled", "хихикнул", "to chuckle", "хихикать"),
        ("shuffled away", "поплёлся прочь", "to shuffle away", "поплестись прочь"),
        ("walked off", "пошёл прочь", "to walk off", "пойти прочь"),
        ("walked off", "пошел прочь", "to walk off", "пойти прочь"),
        ("shuffled away", "поплелся", "to shuffle away", "поплестись"),
        ("heaved", "тяжело вздохнул", "to heave", "тяжело вздохнуть"),
        ("glanced", "заглянул в зеркало", "to glance", "заглянуть в зеркало"),
        ("nudged", "толкнул локтем", "to nudge", "толкнуть локтем"),
        ("squeezed", "спустился в подвал", "to squeeze", "спуститься в подвал"),
        ("paused", "подал сигнал", "to pause", "подать сигнал"),
        ("escaped", "услышал выстрел", "to escape", "услышать выстрел"),
        ("hesitated", "замешкался", "to hesitate", "замешкаться"),
        ("bewildered", "озадаченный, растерянный", "bewildered", "озадаченный, растерянный"),
        ("frightened", "испуганный", "frightened", "испуганный"),
        ("wicked", "злой, коварный", "wicked", "злой, коварный"),
        ("pointed", "остроконечный", "pointed", "остроконечный"),
        ("hundred", "сотня", "hundred", "сотня"),
    )
    for original, translation, term, infinitive in samples:
        sample_text = f"Then {original} here."
        sample_block = _block(sample_text)
        sample = block_notes(
            sample_block,
            _result(
                sample_block,
                treatment=BlockTreatment.GLOSSARY_ONLY,
                hints=(GlossaryHint(original, translation),),
            ),
            None,
            (),
        )
        assert sample[0].term == term
        assert sample[0].body == (infinitive,)
        assert sample[0].marker_end == _end(sample_text, original)
    played = "They sniggered."
    played_block = _block(played)
    played_hint = GlossaryHint("sniggered", "хихикнули", "Snigger — толкование")
    wordplay = _difficulty(
        played_block.id,
        (_anchor(played_block, "sniggered"),),
        "wordplay",
        difficulty_id="d-play",
    )
    played_plan = _plan(wordplay)
    played_result = _result(
        played_block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(played_hint,),
        evidence=ContentEvidence(
            played_plan.sha256,
            (
                HelpEvidence(
                    wordplay.id,
                    wordplay.required_points[0].id,
                    "glossary_hint.note",
                    played_block.id,
                    _hint_key("glossary_hint.note", played_hint, played_block.id),
                    played_hint.note or "",
                ),
                HelpEvidence(
                    wordplay.id,
                    wordplay.required_points[0].id,
                    "glossary_hint.translation",
                    played_block.id,
                    _hint_key("glossary_hint.translation", played_hint, played_block.id),
                    played_hint.translation,
                ),
            ),
        ),
    )
    preserved = block_notes(played_block, played_result, played_plan, ())
    assert preserved[0].term == "sniggered"
    assert preserved[0].body == ("хихикнули", "Snigger — толкование")
    assert preserved[0].labels == ("Игра слов.",)


def test_infinitive_wordplay_hint_keeps_gloss_and_label() -> None:
    """A linked wordplay difficulty keeps a bare-headword gloss on `to` + verb."""
    text = "None of them noticed a large tawny owl flutter past the window."
    block = _block(text)
    hint = GlossaryHint("to flutter", "пролететь", "flutter — толкование")
    wordplay = _difficulty(
        block.id,
        (_anchor(block, "flutter"),),
        "wordplay",
        difficulty_id="d-flutter",
    )
    plan = _plan(wordplay)
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(hint,),
        evidence=ContentEvidence(
            plan.sha256,
            (
                HelpEvidence(
                    wordplay.id,
                    wordplay.required_points[0].id,
                    "glossary_hint.note",
                    block.id,
                    _hint_key("glossary_hint.note", hint, block.id),
                    hint.note or "",
                ),
                HelpEvidence(
                    wordplay.id,
                    wordplay.required_points[0].id,
                    "glossary_hint.translation",
                    block.id,
                    _hint_key("glossary_hint.translation", hint, block.id),
                    hint.translation,
                ),
            ),
        ),
    )

    notes = block_notes(block, result, plan, ())

    assert notes[0].term == "to flutter"
    assert notes[0].body == ("пролететь", "flutter — толкование")
    assert notes[0].labels == ("Игра слов.",)
    assert notes[0].marker_end == _span_end(text, "flutter")

    from linguary.application.llm_dto import HelpEvidenceResponse, TranslationResultResponse
    from linguary.application.validators.content_plan import (
        resolve_content_coverage,
        resolve_response_evidence,
    )

    resolved_evidence = resolve_response_evidence(
        plan,
        TranslationResultResponse(
            content_evidence=(
                HelpEvidenceResponse(
                    wordplay.id,
                    wordplay.required_points[0].id,
                    "glossary_hint.note",
                    block.id,
                    0,
                    "flutter — толкование",
                ),
            ),
        ),
        (result,),
        (),
        owner_block_ids=(block.id,),
    )
    checked, unresolved = resolve_content_coverage(
        plan,
        (result,),
        (),
        resolved_evidence,
        owner_block_ids=(block.id,),
        source_texts={block.id: text},
        validators_version=4,
    )
    assert len(checked) == 1
    assert unresolved[block.id] == ()


def test_infinitive_and_case_insensitive_glossary_hints_find_marker_end_in_text() -> None:
    """`to` + verb marks the inflected phrase. A different case still needs a word boundary."""
    flutter = "None of them noticed a large tawny owl flutter past the window."
    flutter_block = _block(flutter)
    flutter_hint = GlossaryHint("to flutter", "пролететь", "flutter — промелькнуть")
    flutter_notes = block_notes(
        flutter_block,
        _result(
            flutter_block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(flutter_hint,),
        ),
        None,
        (_pron(flutter_block, "to flutter", "/ˈflʌtə/", "uk", start=0),),
    )
    assert flutter_notes == (
        LayoutNote(
            (),
            "to flutter",
            "/ˈflʌtə/",
            "uk",
            ("пролететь",),
            _span_end(flutter, "flutter"),
            "glossary_hint",
            (),
        ),
    )

    hugged = "And the old man hugged Mr Dursley around the middle and walked off."
    assert [
        (note.term, note.marker_end) for note in _hint_notes(
            hugged,
            GlossaryHint("to hug", "обнять"),
            GlossaryHint("to walk off", "уйти"),
        )
    ] == [
        ("to hug", _span_end(hugged, "hugged")),
        ("to walk off", _span_end(hugged, "walked off")),
    ]

    bowed = "Dumbledore bowed his head. Professor McGonagall gasped."
    assert [
        (note.term, note.marker_end) for note in _hint_notes(
            bowed,
            GlossaryHint("to bow one's head", "склонить голову"),
            GlossaryHint("to gasp", "ахнуть"),
        )
    ] == [
        ("to bow one's head", _span_end(bowed, "bowed his head")),
        ("to gasp", _span_end(bowed, "gasped")),
    ]

    grab = "Harry made a grab for the letter but Uncle Vernon knocked his hand out of the way."
    assert [
        (note.term, note.marker_end) for note in _hint_notes(
            grab,
            GlossaryHint("to make a grab for", "схватить"),
            GlossaryHint("to knock out of the way", "отвести в сторону"),
        )
    ] == [
        ("to make a grab for", _span_end(grab, "made a grab for")),
        ("to knock out of the way", _span_end(grab, "knocked his hand out of the way")),
    ]

    upright = "The whole shack shivered and Harry sat bolt upright, staring at the door."
    upright_notes = _hint_notes(upright, GlossaryHint("to sit bolt upright", "сесть прямо"))
    assert upright_notes[0].term == "to sit bolt upright"
    assert upright_notes[0].marker_end == _span_end(upright, "sat bolt upright")
    assert upright[upright_notes[0].marker_end] == ","

    thrown_to = "Hagrid threw it to Harry."
    thrown_to_notes = _hint_notes(thrown_to, GlossaryHint("to throw to", "бросить"))
    assert thrown_to_notes[0].term == "to throw to"
    assert thrown_to_notes[0].marker_end == _span_end(thrown_to, "threw it to")
    assert thrown_to[thrown_to_notes[0].marker_end] == " "

    write_down = "Could you write it down?"
    write_down_notes = _hint_notes(write_down, GlossaryHint("to write down", "записать"))
    assert write_down_notes[0].term == "to write down"
    assert write_down_notes[0].marker_end == _span_end(write_down, "write it down")
    assert write_down[write_down_notes[0].marker_end] == "?"

    surprise = "To his surprise, Hagrid chuckled."
    surprise_notes = _hint_notes(surprise, GlossaryHint("to his surprise", "к его удивлению"))
    assert surprise_notes[0].term == "to his surprise"
    assert surprise_notes[0].marker_end == _span_end(surprise, "To his surprise")
    assert surprise[surprise_notes[0].marker_end] == ","

    buried = "He walked INTO his surprise party."
    assert _hint_notes(buried, GlossaryHint("to his surprise", "к его удивлению"))[0].marker_end is None

    look = "Harry threw Uncle Vernon a dirty look."
    look_notes = _hint_notes(look, GlossaryHint("to throw a dirty look at", "сердитый взгляд"))
    assert look_notes[0].term == "to throw a dirty look at"
    assert look_notes[0].marker_end == _span_end(look, "threw Uncle Vernon a dirty look")

    samples = (
        ("The owl flutters past.", "to flutter", "flutters", "to flutter"),
        ("Hagrid held the door.", "to hold", "held", "to hold (held)"),
        ("Harry took the letter.", "to take", "took", "to take (took)"),
        ("The stone was thrown aside.", "to throw", "thrown", "to throw (thrown)"),
        ("It was written there.", "to write", "written", "to write (written)"),
        ("The light was fading fast.", "to fade", "fading", "to fade"),
        ("Harry nodded once.", "to nod", "nodded", "to nod"),
        ("Dudley snivelled loudly.", "to snivel", "snivelled", "to snivel"),
        ("They expelled the boy.", "to expel", "expelled", "to expel"),
    )
    for text, original, surface, expected_term in samples:
        sample = _hint_notes(text, GlossaryHint(original, "форма"))
        assert sample[0].term == expected_term
        assert sample[0].marker_end == _span_end(text, surface)

    # Surface pronunciation quote ("flutter", "To his surprise") pairs with infinitive/folded hint.
    surface_flutter_notes = block_notes(
        flutter_block,
        _result(
            flutter_block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(flutter_hint,),
        ),
        None,
        (_pron(flutter_block, "flutter", "/ˈflʌtə/", "uk"),),
    )
    assert len(surface_flutter_notes) == 1
    assert surface_flutter_notes[0].term == "to flutter"
    assert surface_flutter_notes[0].ipa == "/ˈflʌtə/"

    surprise_block = _block(surprise)
    surprise_paired = block_notes(
        surprise_block,
        _result(
            surprise_block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(GlossaryHint("to his surprise", "к его удивлению"),),
        ),
        None,
        (_pron(surprise_block, "To his surprise", "/səˈpraɪz/", "uk"),),
    )
    assert len(surprise_paired) == 1
    assert surprise_paired[0].term == "to his surprise"
    assert surprise_paired[0].ipa == "/səˈpraɪz/"

    # Shifted-object matching requires an actual indirect object before the phrase middle.
    grab_twice = "Harry made a grab, then he made a grab for the letter."
    grab_twice_notes = _hint_notes(grab_twice, GlossaryHint("to make a grab for", "схватить"))
    assert grab_twice_notes[0].marker_end == _span_end(grab_twice, "made a grab for")


def test_hint_note_strips_unquoted_leading_translation_duplicate() -> None:
    """A note that repeats the translation before punctuation does not show it twice."""
    text = "Dumbledore mentioned the London Underground."
    block = _block(text)
    hint = GlossaryHint(
        "the London Underground",
        "Лондонское метро",
        "Лондонское метро. Дамблдор шутит, что шрам у него на колене похож на схему линий метро.",
    )
    difficulty = _difficulty(
        block.id,
        (_anchor(block, "the London Underground"),),
        "cultural_reference",
        difficulty_id="d-tube",
    )
    plan = _plan(difficulty)
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(hint,),
        evidence=ContentEvidence(
            plan.sha256,
            (
                HelpEvidence(
                    difficulty.id,
                    difficulty.required_points[0].id,
                    "glossary_hint.note",
                    block.id,
                    _hint_key("glossary_hint.note", hint, block.id),
                    hint.note or "",
                ),
            ),
        ),
    )

    notes = block_notes(block, result, plan, ())

    assert notes[0].body == (
        "Лондонское метро",
        "Дамблдор шутит, что шрам у него на колене похож на схему линий метро.",
    )
    assert "Лондонское метро — Лондонское метро" not in " — ".join(notes[0].body)
    assert notes[0].difficulty_kinds == ("cultural_reference",)
    assert notes[0].marker_end == _span_end(text, "the London Underground")

    same = _hint_notes("line", GlossaryHint("line", "Лондонское метро", "Лондонское метро"))
    assert same[0].body == ("Лондонское метро",)
    shouted = _hint_notes(
        "tube",
        GlossaryHint("tube", "Лондонское метро", "лондонское метро! Схема линий."),
    )
    assert shouted[0].body == ("Лондонское метро", "Схема линий.")
    dashed = _hint_notes(
        "map",
        GlossaryHint("map", "Лондонское метро", "Лондонское метро — схема линий."),
    )
    assert dashed[0].body == ("Лондонское метро", "Схема линий.")
    for mark in (".", "!", "?", "—", "–", "-", ":", ";"):
        marked = _hint_notes(
            "stop",
            GlossaryHint("stop", "Лондонское метро", f"Лондонское метро{mark} дальше"),
        )
        assert marked[0].body == ("Лондонское метро", "дальше")
    prefix = _hint_notes("station", GlossaryHint("station", "метро", "метрополитен в Лондоне."))
    assert prefix[0].body == ("метро", "Метрополитен в Лондоне.")


def test_body_strips_unconfirmed_wordplay_disclaimer_and_fixes_are_there_ellipsis() -> None:
    """An unconfirmed wordplay disclaimer drops out. The wrong tag label becomes Are there."""
    text = "Diagon Alley filled with showers of owls."
    block = _block(text)
    diagon = GlossaryHint(
        "Diagon Alley",
        "Косой переулок",
        "Название похоже на diagonally. "
        "Это можно заметить как возможную игру слов, но текст книги не подтверждает её прямо. "
        "Читается как diagonally, но текст книги не подтверждает её прямо.",
    )
    owls = GlossaryHint(
        "showers of owls",
        "потоки сов",
        "Вопрос построен без is it: Going to be any more showers of owls tonight, Harry?",
    )
    ellipsis = LanguageNote(
        "n-owls",
        block.id,
        "owls",
        "Вопрос построен без is it, поэтому перевод добавляет «разве».",
    )
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(diagon, owls),
        notes=(ellipsis,),
    )

    notes = block_notes(block, result, None, ())

    assert [note.body for note in notes] == [
        ("Косой переулок", "Название похоже на diagonally. Читается как diagonally."),
        (
            "потоки сов",
            "Вопрос построен без Are there: Going to be any more showers of owls tonight, Harry?",
        ),
        ("Вопрос построен без Are there, поэтому перевод добавляет «разве».",),
    ]
    flat = " ".join(" ".join(note.body) for note in notes)
    assert "не подтверждает её прямо" not in flat
    assert "без is it" not in flat


def test_hint_markers_match_apostrophes_irregular_verbs_short_doubling_and_gaps() -> None:
    """Straight apostrophes, irregular verbs, 3-letter doubled verbs, and gapped quotes all get markers."""
    cases = (
        ("‘The Potters, that’s right, that’s what I heard –’", "that's right", "верно", "that’s right"),
        ("‘The Potters, that’s right, that’s what I heard –’", "that's what I heard", "вот что я услышал", "that’s what I heard"),
        ("‘What’s up?’ said Hagrid.", "What's up?", "Что случилось?", "What’s up"),
        ("‘Years an’ years ago.’", "Years an' years ago", "Много-много лет назад", "Years an’ years ago"),
        ("He was back in the room.", "to be back", "вернуться", "was back"),
        ("The giant shook his head.", "to shake", "трясти", "shook"),
        ("Uncle Vernon found his voice.", "to find one's voice", "обрести дар речи", "found his voice"),
        ("Aunt Petunia gave a gasp.", "to give a gasp", "ахнуть", "gave a gasp"),
        ("He heard a tapping at the window.", "to tap", "стучать", "tapping"),
        ("‘But what does a Ministry of Magic do?’", "what does … do", "чем занимается …", "what does a Ministry of Magic do"),
    )
    for text, original, translation, matched_span in cases:
        block = _block(text)
        result = _result(
            block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(GlossaryHint(original, translation),),
        )
        notes = block_notes(block, result, None, ())
        assert notes[0].marker_end == _end(text, matched_span), (original, text)


def test_hint_strips_duplicate_headword_declension_directives_and_soft_hyphen() -> None:
    """Duplicate headwords in translation, leaked declension directives, and soft hyphens are cleaned."""
    text = "He singled out Little Whinging, Marge, and Mr Potter."
    block = _block(text)
    hints = (
        GlossaryHint("to single out", "to single out — выделить, отделить"),
        GlossaryHint("Little Whinging", "Литл-Уинджинг", "Название города; не склонять."),
        GlossaryHint("Marge", "Мардж", "Имя не склоняется."),
        GlossaryHint("Mr Potter", "мистер Поттер", "При слове «мистер» фамилия Поттер не склоняется."),
    )
    soft_hyphen_note = LanguageNote("n-soft", block.id, "singled out", "Может требовать\u00adся пояснение.")
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=hints,
        notes=(soft_hyphen_note,),
    )

    notes = block_notes(block, result, None, ())
    by_term = {note.term: note.body for note in notes if note.term}
    assert by_term["to single out"] == ("выделить, отделить",)
    assert by_term["Little Whinging"] == ("Литл-Уинджинг", "Название города.")
    assert by_term["Marge"] == ("Мардж",)
    assert by_term["Mr Potter"] == ("мистер Поттер",)
    note_bodies = [note.body for note in notes if note.origin == "language_note"]
    assert note_bodies == [("Может требоваться пояснение.",)]


def test_same_verb_and_find_end_reject_false_positives_and_cross_sentence_gaps() -> None:
    """Irregular/short verbs do not match unrelated nouns; gapped quotes stay in one sentence."""
    # False-positive verb matches must NOT bind markers.
    false_pairs = (
        ("He lay in bed in the dark.", "to be"),
        ("Wild bees buzzed loudly.", "to be"),
        ("Thank God for that.", "to go"),
        ("The cold wind blew hard.", "to win"),
        ("A tiny seed fell down.", "to see"),
        ("A brass band played nearby.", "to ban"),
        ("He walked into the ward.", "to war"),
        ("The bard sang softly.", "to bar"),
        ("She’d already left the room.", "he'd"),
        ("He didn’t shout!", "out!"),
        ("She’s right?", "he’s?"),
        ("‘hello’", "‘he"),
        ("He was hoping for rain.", "to hop"),
        ("She stared across the hall.", "to star"),
        ("They scared the birds away.", "to scar"),
        ("He taped the box shut.", "to tap"),
        ("‘I don’t know.’", "don'"),
    )
    from linguary.application.layout.notes import find_hint_marker_end, hint_grounded_in_text

    for text, original in false_pairs:
        block = _block(text)
        result = _result(
            block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(GlossaryHint(original, "перевод"),),
        )
        assert find_hint_marker_end(text, original) is None, (original, text)
        assert hint_grounded_in_text(text, original) is False, (original, text)
        assert block_notes(block, result, None, ()) == (), (original, text)

    # Trailing-apostrophe truncation (`don'`) skips `don’t` and matches standalone `don’`.
    trunc_text = "‘I don’t know — don’ ask me.’"
    trunc_block = _block(trunc_text)
    trunc_res = _result(
        trunc_block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(GlossaryHint("don'", "не"),),
    )
    assert block_notes(trunc_block, trunc_res, None, ())[0].marker_end == trunc_text.rfind("don’") + len("don’")

    # Regular/dual-paradigm verb forms (including US/UK spelling and vowel+o) bind markers cleanly.
    verb_pairs = (
        ("He sniveled quietly.", "to snivel", "sniveled"),
        ("He snivelled quietly.", "to snivel", "snivelled"),
        ("He lied to Harry.", "to lie", "lied"),
        ("He shined his boots.", "to shine", "shined"),
        ("She waked at dawn.", "to wake", "waked"),
        ("He had stridden across.", "to stride", "stridden"),
        ("They expelled him.", "to expel", "expelled"),
        ("She hugged him.", "to hug", "hugged"),
        ("He nodded twice.", "to nod", "nodded"),
        ("The light faded fast.", "to fade", "faded"),
        ("The dove coos softly.", "to coo", "coos"),
        ("He hopped over the wall.", "to hop", "hopped"),
    )
    for text, original, matched in verb_pairs:
        block = _block(text)
        result = _result(
            block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(GlossaryHint(original, "перевод"),),
        )
        assert block_notes(block, result, None, ())[0].marker_end == _end(text, matched), (
            original,
            text,
        )

    # Gapped quote must NOT jump across a sentence period, but DOES handle inline punctuation/quotes.
    two_sentences = "He did not. Later he went to the shop."
    gap_block = _block(two_sentences)
    gap_res = _result(
        gap_block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(GlossaryHint("not … to", "не … чтобы"),),
    )
    assert find_hint_marker_end(two_sentences, "not … to") is None
    assert hint_grounded_in_text(two_sentences, "not … to") is False
    assert block_notes(gap_block, gap_res, None, ()) == ()

    quoted_gap = "‘But what does ‘Ministry of Magic’ do?’"
    q_block = _block(quoted_gap)
    q_res = _result(
        q_block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(GlossaryHint("what does … do", "чем занимается"),),
    )
    assert block_notes(q_block, q_res, None, ())[0].marker_end == _end(
        quoted_gap, "what does ‘Ministry of Magic’ do"
    )


def test_headword_stripping_preserves_hyphenated_compounds_and_empty_notes_drop_before_numbering() -> None:
    """Hyphenated compounds stay intact; leading translation strips cleanly; empty notes vanish."""
    text = "She wore a mini skirt and singled out Potter."
    block = _block(text)
    hints = (
        GlossaryHint("mini", "mini-юбка"),
        GlossaryHint("to single out", "to single out — выделить", "Выделить. Особо отметить."),
        GlossaryHint("singled out", "to single out — выделил", "Выделил. Второе замечание."),
        GlossaryHint("Potter", "Поттер", "Уменьшительная форма. Фамилия Поттер не склоняется."),
    )
    empty_note = LanguageNote("n-empty", block.id, "Potter", "Имя не склоняется.")
    real_note = LanguageNote("n-real", block.id, "singled out", "Фразовый глагол.")
    wordplay_diff = _difficulty(block.id, (_anchor(block, "Potter"),), "wordplay", difficulty_id="d-empty-wp")
    wp_plan = _plan(wordplay_diff)
    wp_evidence = ContentEvidence(
        wp_plan.sha256,
        (
            HelpEvidence(
                wordplay_diff.id,
                wordplay_diff.required_points[0].id,
                "language_note.note",
                block.id,
                artifact_key(
                    "language_note.note",
                    empty_note.block_id,
                    {
                        "original_excerpt": empty_note.original_excerpt,
                        "note": empty_note.note,
                        "translated_excerpt": empty_note.translated_excerpt,
                    },
                ),
                empty_note.note,
            ),
        ),
    )
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=hints,
        notes=(empty_note, real_note),
        evidence=wp_evidence,
    )

    notes = block_notes(block, result, wp_plan, ())
    single_out_notes = [note.body for note in notes if note.term == "to single out"]
    assert single_out_notes == [
        ("выделить", "Особо отметить."),
        ("выделить", "Второе замечание."),
    ]
    by_term = {note.term: note.body for note in notes if note.term}
    assert by_term["mini"] == ("mini-юбка",)
    assert by_term["Potter"] == ("Поттер", "Уменьшительная форма.")
    # Empty LanguageNote is dropped even if it carried a kind label (wordplay), leaving only real_note.
    lang_notes = [note for note in notes if note.origin == "language_note"]
    assert [note.body for note in lang_notes] == [("Фразовый глагол.",)]


def test_block_notes_respects_suppressed_and_stripped_indices_preserving_artifact_key() -> None:
    """Suppressed indices are skipped; stripped hints drop note text yet keep artifact_key linkage."""
    text = "The goose met the lantern by the cloak."
    block = _block(text)
    goose = GlossaryHint("goose", "гусыня", "Не путать со значением «глупец».")
    lantern = GlossaryHint("lantern", "фонарь", "Переносной фонарь с ручкой.")
    cloak = GlossaryHint("cloak", "плащ", "Длинная накидка с капюшоном.")
    kept_note = LanguageNote("n-kept", block.id, "met", "Прошедшее время от meet.")
    suppressed_note = LanguageNote("n-drop", block.id, "by", "Предлог места.")

    false_friend = _difficulty(
        block.id,
        (_anchor(block, "goose"),),
        "false_friend",
        difficulty_id="d-goose",
    )
    vocab = _difficulty(
        block.id,
        (_anchor(block, "lantern"),),
        "vocabulary",
        difficulty_id="d-lantern",
    )
    plan = _plan(false_friend, vocab)
    evidence = ContentEvidence(
        plan.sha256,
        (
            HelpEvidence(
                false_friend.id,
                false_friend.required_points[0].id,
                "glossary_hint.note",
                block.id,
                _hint_key("glossary_hint.note", goose, block.id),
                goose.note or "",
            ),
            HelpEvidence(
                vocab.id,
                vocab.required_points[0].id,
                "glossary_hint.translation",
                block.id,
                _hint_key("glossary_hint.translation", lantern, block.id),
                lantern.translation,
            ),
        ),
    )
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(goose, lantern, cloak),
        notes=(kept_note, suppressed_note),
        evidence=evidence,
    )

    notes = block_notes(
        block,
        result,
        plan,
        (),
        suppressed_hint_indices=frozenset({2}),
        stripped_hint_indices=frozenset({0}),
        suppressed_note_indices=frozenset({1}),
    )

    assert [note.term for note in notes] == ["goose", None, "lantern"]
    # Stripped hint dropped explanatory note text, yet preserved artifact_key -> labels & kinds.
    assert notes[0].body == ("гусыня",)
    assert notes[0].labels == ("Ложный друг.",)
    assert notes[0].difficulty_kinds == ("false_friend",)
    # Kept language note remains; suppressed language note is omitted.
    assert notes[1].origin == "language_note"
    assert notes[1].body == ("Прошедшее время от meet.",)
    # Non-stripped hint keeps full translation and note; suppressed hint (index 2) is omitted.
    assert notes[2].body == ("фонарь", "Переносной фонарь с ручкой.")
    assert notes[2].difficulty_kinds == ("vocabulary",)
    # Stored BlockProcessingResult is never mutated.
    assert result.glossary_hints == (goose, lantern, cloak)
    assert result.language_notes == (kept_note, suppressed_note)


def test_suppressed_hint_does_not_leak_paired_pronunciation_as_standalone_note() -> None:
    """Pronunciations matching a suppressed glossary hint do not become standalone IPA notes."""
    text = "The cloak rustled near the owl."
    block = _block(text)
    cloak = GlossaryHint("cloak", "плащ", "Длинная накидка.")
    rustled = GlossaryHint("to rustle", "шуршать")
    result = _result(
        block,
        treatment=BlockTreatment.TRANSLATE,
        translation="Плащ зашуршал рядом с совой.",
        hints=(cloak, rustled),
    )
    pron_cloak = _pron(block, "cloak", "/kləʊk/", "uk")
    pron_rustled = _pron(block, "rustled", "/ˈrʌsəld/", "uk")
    pron_owl = _pron(block, "owl", "/aʊl/", "uk")

    notes = block_notes(
        block,
        result,
        None,
        (pron_cloak, pron_rustled, pron_owl),
        suppressed_hint_indices=frozenset({0}),
    )

    assert [note.term for note in notes] == ["to rustle", "owl"]
    assert notes[0].origin == "glossary_hint"
    assert notes[0].ipa == "/ˈrʌsəld/"
    assert notes[1].origin == "pronunciation"
    assert notes[1].ipa == "/aʊl/"
    assert all(note.term != "cloak" for note in notes)


def test_vocabulary_dedup_key_strips_sibilant_es_without_overstripping_silent_e() -> None:
    """Sibilant `-es` plurals/3sg deduplicate with their base forms while `-ce/-se/-ge` keep `-e`."""
    from linguary.application.layout.notes import vocabulary_dedup_key

    assert vocabulary_dedup_key("watches") == vocabulary_dedup_key("watch") == "watch"
    assert vocabulary_dedup_key("boxes") == vocabulary_dedup_key("box") == "box"
    assert vocabulary_dedup_key("glasses") == vocabulary_dedup_key("glass") == "glass"
    assert vocabulary_dedup_key("wishes") == vocabulary_dedup_key("wish") == "wish"
    assert vocabulary_dedup_key("buzzes") == vocabulary_dedup_key("buzz") == "buzz"
    # Silent-e stems (`closes`, `faces`, `pages`) must keep their trailing `e`.
    assert vocabulary_dedup_key("closes") == vocabulary_dedup_key("close") == "close"
    assert vocabulary_dedup_key("faces") == vocabulary_dedup_key("face") == "face"
    assert vocabulary_dedup_key("pages") == vocabulary_dedup_key("page") == "page"


def test_mixed_segment_hint_anchor_prefers_glossary_only_segment_and_respects_explicit_anchor() -> None:
    """`find_hint_marker_end` prioritizes explicit anchors, then `GLOSSARY_ONLY`/`READ_AS_IS` spans."""
    from linguary.application.layout.notes import find_hint_marker_end
    from linguary.domain import BlockSegment

    seg0 = "They fell from the base of the cliff. "
    seg1 = "Now they lay at the base of the cliff."
    text = seg0 + seg1
    seg0_span = (0, len(seg0))
    seg1_span = (len(seg0), len(text))
    seg0_cliff_end = text.index("cliff") + len("cliff")
    seg1_cliff_end = text.rfind("cliff") + len("cliff")

    # Priority 2: no explicit anchor -> prefers GLOSSARY_ONLY segment span.
    assert (
        find_hint_marker_end(text, "cliff", preferred_spans=(seg1_span,))
        == seg1_cliff_end
    )
    # Priority 1: explicit anchor in segment 0 overrides preferred_spans and locates word inside anchor.
    wide_anchor_start = text.index("base of the cliff")
    wide_anchor_end = wide_anchor_start + len("base of the cliff")
    assert (
        find_hint_marker_end(
            text,
            "cliff",
            anchor_spans=((wide_anchor_start, wide_anchor_end),),
            preferred_spans=(seg1_span,),
        )
        == seg0_cliff_end
    )
    # Priority 1 fallback: when `original` is not verbatim inside anchor, fall back to anchor end.
    assert (
        find_hint_marker_end(
            text,
            "sheer drop",
            anchor_spans=((wide_anchor_start, wide_anchor_end),),
            preferred_spans=(seg1_span,),
        )
        == wide_anchor_end
    )
    # Fallback to full text when preferred span does not contain the word.
    assert (
        find_hint_marker_end(text, "fell", preferred_spans=(seg1_span,))
        == text.index("fell") + len("fell")
    )

    # End-to-end via block_notes on a mixed [TRANSLATE, GLOSSARY_ONLY] block:
    block = DocumentBlock.create(
        document_id="book-1",
        section_id="section-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=text,
        source_reference=SourceReference(resource_path="chapter.xhtml", structural_path="/body/p[1]"),
        segments=(
            BlockSegment(seg0_span[0], seg0_span[1], 0),
            BlockSegment(seg1_span[0], seg1_span[1], 1),
        ),
    )
    unanchored_hint = GlossaryHint("cliff", "обрыв")
    unanchored_result = BlockProcessingResult(
        block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Они упали с обрыва.",
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
        segment_translations=("Они упали с обрыва.", None),
        glossary_hints=(unanchored_hint,),
    )
    unanchored_notes = block_notes(block, unanchored_result, None, ())
    assert len(unanchored_notes) == 1
    assert unanchored_notes[0].marker_end == seg1_cliff_end

    # When linked to an explicit Difficulty in segment 0 (TRANSLATE), stays inside segment 0.
    anchored_hint = GlossaryHint("cliff", "обрыв", "Сложный образ.")
    diff = _difficulty(
        block.id,
        (SourceAnchor(block.id, wide_anchor_start, wide_anchor_end, "base of the cliff"),),
        "vocabulary",
        difficulty_id="d-cliff-seg0",
    )
    plan = _plan(diff)
    anchored_result = BlockProcessingResult(
        block.id,
        BlockTreatment.TRANSLATE,
        translated_text="Они упали с обрыва.",
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.GLOSSARY_ONLY),
        segment_translations=("Они упали с обрыва.", None),
        glossary_hints=(anchored_hint,),
        content_evidence=ContentEvidence(
            plan.sha256,
            (
                HelpEvidence(
                    diff.id,
                    diff.required_points[0].id,
                    "glossary_hint.translation",
                    block.id,
                    _hint_key("glossary_hint.translation", anchored_hint, block.id),
                    anchored_hint.translation,
                ),
            ),
        ),
    )
    anchored_notes = block_notes(block, anchored_result, plan, ())
    assert len(anchored_notes) == 1
    assert anchored_notes[0].marker_end == seg0_cliff_end


def test_tautological_gloss_dropped_and_real_notes_kept() -> None:
    """Tautological 1-3 word filler glosses are stripped after translation normalization."""
    from linguary.application.layout.notes import _is_tautological_gloss

    assert _is_tautological_gloss("взрослые", "взрослые люди") is True
    assert _is_tautological_gloss("взрослого", "взрослого человека") is True
    assert _is_tautological_gloss("взрослые", "взрослых людей.") is True
    assert _is_tautological_gloss("исчезнуть", "исчезновение, действие") is True
    assert _is_tautological_gloss("взрослые", "взрослые, обычно с точки зрения ребёнка") is False
    assert _is_tautological_gloss("сказка", "история") is False
    assert _is_tautological_gloss("вещь", "странная вещь") is False

    text = "The grown-ups never understood the grown-up world and nodded."
    block = _block(text)
    h1 = GlossaryHint("grown-ups", "взрослые", "взрослые люди")
    h2 = GlossaryHint("grown-up", "взрослого", "взрослого человека")
    h3 = GlossaryHint(
        "world",
        "мир",
        "мир — в книге так называют пограничье между жизнью и смертью",
    )
    # `hint.translation` carries a leading headword and past-tense form; tautology check runs after L779.
    h4 = GlossaryHint("nodded", "to nod — кивнула", "кивнуть, действие")
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(h1, h2, h3, h4),
    )
    notes = block_notes(block, result, None, ())
    by_term = {note.term: note.body for note in notes}
    assert by_term["grown-ups"] == ("взрослые",)
    assert by_term["grown-up"] == ("взрослого",)
    assert by_term["world"] == (
        "мир",
        "в книге так называют пограничье между жизнью и смертью",
    )
    assert by_term["to nod"] == ("кивнуть",)

    # Signaled difficulties (e.g. wordplay) preserve their note even if short.
    wp_text = "The grown-ups laughed."
    wp_block = _block(wp_text)
    wp_hint = GlossaryHint("grown-ups", "взрослые", "взрослые люди")
    wp_diff = _difficulty(wp_block.id, (_anchor(wp_block, "grown-ups"),), "wordplay", difficulty_id="d-wp")
    wp_plan = _plan(wp_diff)
    wp_result = _result(
        wp_block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(wp_hint,),
        evidence=ContentEvidence(
            wp_plan.sha256,
            (
                HelpEvidence(
                    wp_diff.id,
                    wp_diff.required_points[0].id,
                    "glossary_hint.note",
                    wp_block.id,
                    _hint_key("glossary_hint.note", wp_hint, wp_block.id),
                    wp_hint.note or "",
                ),
            ),
        ),
    )
    wp_notes = block_notes(wp_block, wp_result, wp_plan, ())
    assert wp_notes[0].body == ("взрослые", "взрослые люди")


def test_resultative_particles_match_object_split_infinitive_phrases() -> None:
    """WP7: resultative particles like `open`/`shut`/`free` match object-split phrases (`flicked it open` <-> `to flick open`)."""
    from linguary.application.layout.notes import _infinitive_end, find_hint_marker_end

    cases = (
        ("He flicked it open and looked inside.", "to flick open", "flicked it open"),
        ("She pulled the door shut.", "to pull shut", "pulled the door shut"),
        ("They set the bird free.", "to set free", "set the bird free"),
        ("He wiped the glass clean.", "to wipe clean", "wiped the glass clean"),
        ("She flung the window wide.", "to fling wide", "flung the window wide"),
    )
    for text, original, matched in cases:
        expected_end = _end(text, matched)
        assert _infinitive_end(text, original) == expected_end
        assert find_hint_marker_end(text, original) == expected_end
        block = _block(text)
        result = _result(
            block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(GlossaryHint(original, "перевод"),),
        )
        assert block_notes(block, result, None, ())[0].marker_end == expected_end


def test_vocabulary_dedup_key_strips_leading_articles() -> None:
    """WP5: leading a/an/the are normalized so `the reptile house` deduplicates with `reptile house`."""
    from linguary.application.layout.notes import vocabulary_dedup_key

    assert vocabulary_dedup_key("the reptile house") == vocabulary_dedup_key("reptile house")
    assert vocabulary_dedup_key("a wand") == vocabulary_dedup_key("wand")
    assert vocabulary_dedup_key("an owl") == vocabulary_dedup_key("owl")
    assert vocabulary_dedup_key("to the door") != vocabulary_dedup_key("door")
    assert vocabulary_dedup_key("a bit") != vocabulary_dedup_key("to bite")
    assert vocabulary_dedup_key("a few") != vocabulary_dedup_key("few")
    assert vocabulary_dedup_key("the same") != vocabulary_dedup_key("same")


def test_match_fixed_handles_reflexive_and_object_slots_without_final_wildcard() -> None:
    """A4.1: `oneself` and internal object slots match cleanly; final `something` is strictly literal."""
    from linguary.application.layout.notes import _infinitive_end, find_hint_marker_end

    positive_cases = (
        ("He allowed himself a small smile.", "to allow oneself", "allowed himself"),
        ("She braced herself for the storm.", "to brace oneself for", "braced herself for"),
        ("They enjoyed themselves at the feast.", "to enjoy oneself", "enjoyed themselves"),
        ("He did not want to put Harry off.", "to put someone off", "put Harry off"),
        ("That put Uncle Vernon off his tea.", "to put someone off", "put Uncle Vernon off"),
        ("She talked him into going.", "to talk sb into", "talked him into"),
        ("She talked the old man into it.", "to talk sb into", "talked the old man into"),
        ("He made the story up on the spot.", "to make sth up", "made the story up"),
        ("She told him right away.", "to tell someone", "told him"),
        ("He asked somebody nearby.", "to ask somebody", "asked somebody"),
        ("They warned us early.", "to warn sb", "warned us"),
        ("She did it quickly.", "to do sth", "did it"),
        ("He noticed that immediately.", "to notice sth", "noticed that"),
        ("Harry was onto something big.", "to be onto something", "was onto something"),
    )
    for text, original, matched in positive_cases:
        expected_end = _end(text, matched)
        assert _infinitive_end(text, original) == expected_end, (original, text)
        assert find_hint_marker_end(text, original) == expected_end, (original, text)
        notes = _hint_notes(text, GlossaryHint(original, "перевод"))
        assert notes[0].marker_end == expected_end, (original, text)

    negative_cases = (
        ("He climbed onto the roof.", "to be onto something", False),
        ("He was onto the roof in seconds.", "to be onto something", False),
        ("She was onto it immediately.", "to be onto something", False),
        ("He braced himself.", "to brace oneself for", True),
        ("He allowed the boy to stay.", "to allow oneself", True),
        ("She talked the very tall old man into it.", "to talk sb into", True),
        ("He told the crowd quietly.", "to tell someone", False),
        ("She did the dishes.", "to do sth", False),
        ("He put him on the chair.", "to put someone off", False),
    )
    from linguary.application.layout.notes import hint_grounded_in_text

    for text, original, expected_grounded in negative_cases:
        assert _infinitive_end(text, original) is None, (original, text)
        assert find_hint_marker_end(text, original) is None, (original, text)
        assert hint_grounded_in_text(text, original) is expected_grounded, (original, text)
        notes = _hint_notes(text, GlossaryHint(original, "перевод"))
        if expected_grounded:
            assert len(notes) == 1 and notes[0].marker_end is None, (original, text)
        else:
            assert notes == (), (original, text)


def test_note_quotes_translation_recognizes_guillemets_straight_and_curly_quotes() -> None:
    """A4.2: `_note_quotes_translation` deduplicates translation quoted in `«»`, `""`, or `“”`."""
    from linguary.application.layout.notes import _note_quotes_translation

    assert _note_quotes_translation("Идиома со значением «Уж поверьте».", "уж поверьте") is True
    assert _note_quotes_translation('Идиома со значением "Уж поверьте".', "уж поверьте") is True
    assert _note_quotes_translation("Идиома со значением “Уж поверьте”.", "уж поверьте") is True
    assert _note_quotes_translation("Идиома без повтора.", "уж поверьте") is False

    text = "thank you very much indeed"
    block = _block(text)
    for note_text in (
        'Ироничная присказка со значением "уж поверьте", а не благодарность.',
        "Ироничная присказка со значением “уж поверьте”, а не благодарность.",
    ):
        hint = GlossaryHint("thank you very much", "уж поверьте", note_text)
        result = _result(
            block,
            treatment=BlockTreatment.TRANSLATE,
            translation="Полный перевод.",
            hints=(hint,),
        )
        notes = block_notes(block, result, None, ())
        assert notes[0].body == (note_text,)


def test_wp5_suppress_hints_covered_by_notes_preserves_ipa_and_glossary_segment_invariant() -> None:
    """WP5.3: compact covering notes suppress duplicate hints, long unrelated notes do not, IPA stays, and GLOSSARY_ONLY segments keep >= 1 item."""
    from dataclasses import replace

    from linguary.domain import BlockSegment

    # 1. Duplicate hints suppressed under compact notes (<= 6 words).
    cases = (
        (
            "Fancy seeing you here!",
            GlossaryHint("Fancy", "надо же"),
            ("n1", "Fancy seeing", "Восклицание удивления: «надо же увидеть!»."),
        ),
        (
            "How very wrong he was.",
            GlossaryHint("wrong", "неправый"),
            ("n2", "How very wrong he was.", "Восклицательная инверсия: как же он ошибался."),
        ),
        (
            "Make Harry get it.",
            GlossaryHint("to get", "принести"),
            ("n3", "Make Harry get it.", "Конструкция make someone do something: «заставь Гарри принести это»."),
        ),
    )
    for text, hint, (note_id, excerpt, note_text) in cases:
        block = _block(text)
        note = LanguageNote(note_id, block.id, excerpt, note_text)
        result = _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(hint,), notes=(note,))
        projected = block_notes(block, result, None, ())
        assert [item.origin for item in projected] == ["language_note"], text

    # 2. Long unrelated note (> 6 words, no shared difficulty_id, does not cover translation) does NOT suppress hint.
    long_text = "She held a tarnished brass lantern in her trembling hand while walking slowly."
    long_block = _block(long_text)
    long_hint = GlossaryHint("tarnished", "потускневший")
    long_note = LanguageNote(
        "n-long",
        long_block.id,
        "held a tarnished brass lantern in her trembling hand",
        "Длинное замечание про стиль описания сцены без упоминания словаря.",
    )
    long_res = _result(
        long_block,
        treatment=BlockTreatment.TRANSLATE,
        translation="Она держала потускневший латунный фонарь.",
        hints=(long_hint,),
        notes=(long_note,),
    )
    long_projected = block_notes(long_block, long_res, None, ())
    assert [item.origin for item in long_projected] == ["glossary_hint", "language_note"]

    # 3. Suppressed hint with IPA on a multi-word covering note keeps IPA as standalone pronunciation (no header glue).
    ipa_text = "Fancy seeing you here!"
    ipa_block = _block(ipa_text)
    ipa_hint = GlossaryHint("Fancy", "надо же")
    ipa_note = LanguageNote("n-ipa", ipa_block.id, "Fancy seeing", "Восклицание удивления.")
    ipa_occ = _pron(ipa_block, "Fancy", "ˈfænsi", "uk")
    ipa_res = _result(
        ipa_block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(ipa_hint,),
        notes=(ipa_note,),
    )
    ipa_projected = block_notes(ipa_block, ipa_res, None, (ipa_occ,))
    assert [(item.origin, item.term, item.ipa, item.ipa_form) for item in ipa_projected] == [
        ("pronunciation", "fancy", "ˈfænsi", None),
        ("language_note", None, None, None),
    ]
    assert ipa_projected[0].is_standalone_ipa is True
    assert ipa_projected[1].is_standalone_ipa is False

    # 4. Segment-level GLOSSARY_ONLY invariant: if covering note marker lands outside the GLOSSARY_ONLY segment,
    #    the sole hint in that GLOSSARY_ONLY segment is NOT suppressed.
    s1 = "He held a cauldron. "
    s2 = "It was heavy."
    seg_text = s1 + s2
    seg_block = replace(
        _block(seg_text),
        segments=(
            BlockSegment(0, len(s1), 0),
            BlockSegment(len(s1), len(seg_text), 1),
        ),
    )
    seg_hint = GlossaryHint("cauldron", "котёл")
    # Note excerpt spans across s1 into s2 so its marker_end lands inside s2 (outside GLOSSARY_ONLY s1).
    cross_note = LanguageNote(
        "n-cross",
        seg_block.id,
        "cauldron. It was heavy.",
        "Пояснение про котёл и его вес.",
    )
    seg_res = BlockProcessingResult(
        block_id=seg_block.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Он был тяжёлым.",
        segment_treatments=(BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE),
        segment_translations=(None, "Он был тяжёлым."),
        glossary_hints=(seg_hint,),
        language_notes=(cross_note,),
    )
    seg_projected = block_notes(seg_block, seg_res, None, ())
    assert [item.origin for item in seg_projected] == ["glossary_hint", "language_note"]


def test_wp5_trim_terminal_punctuation_places_sup_before_period_and_protects_apostrophes_and_abbrevs() -> None:
    """WP5.3: `_trim_terminal_punctuation` moves markers before `.`/`!`/`?`/`…` while protecting `flyin’`, `Dursleys’`, and `Mr.`."""
    from linguary.application.layout.notes import _trim_terminal_punctuation

    # 1. `How very wrong he was.` -> marker before `.`
    t1 = "How very wrong he was."
    assert _trim_terminal_punctuation(t1, 0, len(t1)) == len("How very wrong he was")
    b1 = _block(t1)
    r1 = _result(b1, notes=(LanguageNote("n1", b1.id, t1, "Инверсия."),))
    assert block_notes(b1, r1, None, ())[0].marker_end == len("How very wrong he was")

    # 2. Dialect & possessive trailing apostrophes (`flyin’`, `Dursleys’`) are NEVER stripped.
    t2 = "as we was flyin’ over Bristol"
    s2 = t2.index("as we was flyin’")
    e2 = s2 + len("as we was flyin’")
    assert _trim_terminal_punctuation(t2, s2, e2) == e2
    t2b = "The Dursleys’ car"
    assert _trim_terminal_punctuation(t2b, 0, len("The Dursleys’")) == len("The Dursleys’")

    # 3. Abbreviations (`Mr.`, `Mrs.`, `a.m.`, single initial `M.`) keep their period.
    for abbrev in ("Mr.", "Mrs.", "Ms.", "Dr.", "St.", "Prof.", "at 7 a.m.", "at 9 p.m.", "M."):
        assert _trim_terminal_punctuation(abbrev, 0, len(abbrev)) == len(abbrev), abbrev

    # 4. Closing quote + period (`‘No.’`) trims both `’` and `.`.
    t4 = "‘No.’"
    assert _trim_terminal_punctuation(t4, 0, len(t4)) == len("‘No")

    # 5. Punctuation-only anchor keeps original `end` (lower-bound guard).
    assert _trim_terminal_punctuation("...", 0, 3) == 3
    assert _trim_terminal_punctuation("‘.’", 0, 3) == 3


def test_ipa_merges_into_enclosing_phrasal_hint_and_prevents_double_superscript() -> None:
    """`blurted` IPA inside `to blurt out` merges into the single glossary hint with `ipa_form`."""
    text = "He blurted out the secret."
    block = _block(text)
    hint = GlossaryHint("to blurt out", "выпалить, сболтнуть")
    occ = _pron(block, "blurted", "/ˈblɜːtɪd/", "uk")
    result = _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(hint,))

    notes = block_notes(block, result, None, (occ,))

    assert len(notes) == 1
    assert notes[0].origin == "glossary_hint"
    assert notes[0].term == "to blurt out"
    assert notes[0].ipa == "/ˈblɜːtɪd/"
    assert notes[0].variant == "uk"
    assert notes[0].ipa_form == "blurted"
    assert notes[0].marker_end == _end(text, "blurted out")
    assert notes[0].is_standalone_ipa is False


def test_ipa_merges_into_language_note_and_fragment_assistance() -> None:
    """Single-word `LanguageNote` / `FragmentAssistance` absorb matching IPA; multi-word phrases never glue it."""
    # 1a. Multi-word `LanguageNote` keeps single-word IPA as standalone pronunciation without gluing into header.
    text_ln = "Harry would go to Stonewall High, the local comprehensive school."
    block_ln = _block(text_ln)
    ln_multi = LanguageNote(
        "n-comp-multi",
        block_ln.id,
        "comprehensive school",
        "Государственная общеобразовательная школа в Великобритании.",
    )
    occ_comp = _pron(block_ln, "comprehensive", "/ˌkɒmprɪˈhɛnsɪv/", "uk")
    notes_ln_multi = block_notes(block_ln, _result(block_ln, notes=(ln_multi,)), None, (occ_comp,))

    assert [n.origin for n in notes_ln_multi] == ["pronunciation", "language_note"]
    assert notes_ln_multi[0].term == "comprehensive"
    assert notes_ln_multi[0].ipa == "/ˌkɒmprɪˈhɛnsɪv/"
    assert notes_ln_multi[1].ipa is None
    assert notes_ln_multi[1].ipa_form is None

    # 1b. Single-word `LanguageNote` merges matching IPA cleanly.
    ln_single = LanguageNote(
        "n-comp-single",
        block_ln.id,
        "comprehensive",
        "В Великобритании — государственная общеобразовательная школа.",
    )
    notes_ln = block_notes(block_ln, _result(block_ln, notes=(ln_single,)), None, (occ_comp,))

    assert len(notes_ln) == 1
    assert notes_ln[0].origin == "language_note"
    assert notes_ln[0].term is None
    assert notes_ln[0].ipa == "/ˌkɒmprɪˈhɛnsɪv/"
    assert notes_ln[0].variant == "uk"
    assert notes_ln[0].ipa_form == "comprehensive"
    assert notes_ln[0].is_standalone_ipa is False

    # 2. Single-word `russian_explanation` FragmentAssistance merges matching IPA; duplicate quote on same span does not leak.
    text_fa = "He studied at a comprehensive school, comprehensive indeed."
    block_fa = _block(text_fa)
    anchor_fa = _anchor(block_fa, "comprehensive")
    diff_fa = _difficulty(block_fa.id, (anchor_fa,), "cultural_reference", difficulty_id="d-fa")
    assist = _assistance(diff_fa, "Британская общеобразовательная школа.", kind="russian_explanation")
    occ_first = _pron(block_fa, "comprehensive", "/ˌkɒmprɪˈhɛnsɪv/", "uk", start=text_fa.find("comprehensive"))
    occ_dup_same = _pron(block_fa, "comprehensive", "/ˌkɑːmprəˈhɛnsɪv/", "us", start=text_fa.find("comprehensive"))
    res_fa = _result(block_fa, assistances=(assist,))
    notes_fa = block_notes(block_fa, res_fa, _plan(diff_fa), (occ_first, occ_dup_same))

    assert len(notes_fa) == 1
    assert notes_fa[0].origin == "assistance"
    assert notes_fa[0].term is None
    assert notes_fa[0].ipa == "/ˌkɒmprɪˈhɛnsɪv/"
    assert notes_fa[0].variant == "uk"
    assert notes_fa[0].ipa_form == "comprehensive"
    assert notes_fa[0].is_standalone_ipa is False
    assert notes_fa[0].body_language == "ru"

    # 3. Multi-word `sentence_rephrase` FragmentAssistance never glues single-word IPA into its header.
    anchor_rephrase = _anchor(block_fa, "comprehensive school")
    diff_rephrase = _difficulty(block_fa.id, (anchor_rephrase,), "cultural_reference", difficulty_id="d-rep")
    assist_rephrase = _assistance(diff_rephrase, "A local state secondary school.", kind="sentence_rephrase")
    res_rephrase = _result(block_fa, assistances=(assist_rephrase,))
    notes_rephrase = block_notes(block_fa, res_rephrase, _plan(diff_rephrase), (occ_first,))

    assert [n.origin for n in notes_rephrase] == ["pronunciation", "assistance"]
    assert notes_rephrase[1].ipa is None
    assert notes_rephrase[1].ipa_form is None
    assert notes_rephrase[1].body_language == "en"


def test_long_translate_hint_with_term_none_sets_ipa_form_from_pronunciation_quote() -> None:
    """A long (>5 words) TRANSLATE hint (`term=None`) carries `ipa_form = pronunciation.quote`."""
    phrase = "a very peculiar comprehensive school nearby"
    text = f"He attended {phrase} in Surrey."
    block = _block(text)
    hint = GlossaryHint(
        phrase,
        "весьма странная общеобразовательная школа поблизости",
        "В Великобритании так называют обычную государственную школу.",
    )
    occ = _pron(block, "comprehensive", "/ˌkɒmprɪˈhɛnsɪv/", "uk")
    result = _result(
        block,
        treatment=BlockTreatment.TRANSLATE,
        translation="Он ходил в весьма странную школу поблизости в Суррее.",
        hints=(hint,),
    )

    notes = block_notes(block, result, None, (occ,))

    assert len(notes) == 1
    assert notes[0].origin == "glossary_hint"
    assert notes[0].term is None
    assert notes[0].ipa == "/ˌkɒmprɪˈhɛnsɪv/"
    assert notes[0].variant == "uk"
    assert notes[0].ipa_form == "comprehensive"


def test_note_from_collapses_ipa_tuple_atomically_from_first_owner() -> None:
    """`_note_from` takes `(ipa, variant, ipa_form)` atomically from the first draft with `ipa`."""
    from linguary.application.layout.notes import _Draft, _note_from

    block = _block("The comprehensive school stood nearby.")
    shared = (_anchor(block, "comprehensive school"),)
    first = _Draft(
        label_ids=(),
        kind_ids=(),
        term="comprehensive",
        ipa="/ˌkɒmprɪˈhɛnsɪv/",
        variant="uk",
        body=("общеобразовательный",),
        marker_end=shared[0].end,
        origin="glossary_hint",
        anchors=shared,
        ipa_form=None,
    )
    second = _Draft(
        label_ids=(),
        kind_ids=(),
        term=None,
        ipa="/skuːl/",
        variant="us",
        body=("Государственная школа.",),
        marker_end=shared[0].end,
        origin="language_note",
        anchors=shared,
        ipa_form="school",
    )

    merged = _note_from((first, second), None)

    assert merged.ipa == "/ˌkɒmprɪˈhɛnsɪv/"
    assert merged.variant == "uk"
    assert merged.ipa_form is None


def test_pass2_skips_empty_body_notes_and_assistances_leaving_standalone_ipa() -> None:
    """`LanguageNote`/`FragmentAssistance` with empty `_body(...)` is skipped in Pass 2 (`S1-R2-P1-1`)."""
    text = "The comprehensive school had a cauldron."
    block = _block(text)
    empty_ln = LanguageNote("n-empty", block.id, "comprehensive", "Языковая справка:")
    diff = _difficulty(block.id, (_anchor(block, "cauldron"),), "vocabulary", difficulty_id="d-cauld")
    empty_assist = _assistance(diff, "Имя не склоняется.")
    occ_comp = _pron(block, "comprehensive", "/ˌkɒmprɪˈhɛnsɪv/", "uk")
    occ_cauld = _pron(block, "cauldron", "/ˈkɔːldrən/", "uk")
    result = _result(block, notes=(empty_ln,), assistances=(empty_assist,))

    notes = block_notes(block, result, _plan(diff), (occ_comp, occ_cauld))

    assert [(n.origin, n.term, n.ipa, n.is_standalone_ipa) for n in notes] == [
        ("pronunciation", "comprehensive", "/ˌkɒmprɪˈhɛnsɪv/", True),
        ("pronunciation", "cauldron", "/ˈkɔːldrən/", True),
    ]


def test_note_draft_filters_dropped_difficulty_ids_and_uses_active_anchors_and_fallback_marker() -> None:
    """`_note_draft` filters `dropped_difficulty_ids` before `_note_span_in_block`, uses active anchors, and Pass 2 sets fallback `occ.end`."""
    from linguary.application.layout.notes import _Draft, _PronunciationTarget, _attach_pronunciations

    text = "The comprehensive hall was silent."
    block = _block(text)
    # 1. Direct `block_notes(..., dropped_difficulty_ids=...)` with unfiltered `plan`:
    #    note excerpt is missing from text, linked to one active (foreign anchor) + one dropped (local anchor).
    dropped_diff = _difficulty(
        block.id,
        (_anchor(block, "comprehensive"),),
        "wordplay",
        difficulty_id="d-dropped",
    )
    active_diff = _difficulty(
        "other-block",
        (SourceAnchor("other-block", 0, 5, "other"),),
        "grammar",
        difficulty_id="d-active",
    )
    plan = _plan(dropped_diff, active_diff)
    ln_dropped = LanguageNote("n-mix", block.id, "absent excerpt", "Активное пояснение.")
    ev_dropped = ContentEvidence(
        plan.sha256,
        (
            HelpEvidence(
                dropped_diff.id,
                dropped_diff.required_points[0].id,
                "language_note.note",
                block.id,
                _note_key(ln_dropped),
                ln_dropped.note,
            ),
            HelpEvidence(
                active_diff.id,
                active_diff.required_points[0].id,
                "language_note.note",
                block.id,
                _note_key(ln_dropped),
                ln_dropped.note,
            ),
        ),
    )
    res_dropped = _result(block, notes=(ln_dropped,), evidence=ev_dropped)
    projected_dropped = block_notes(
        block,
        res_dropped,
        plan,
        (),
        dropped_difficulty_ids=frozenset({dropped_diff.id}),
    )
    assert len(projected_dropped) == 1
    assert projected_dropped[0].marker_end is None
    assert projected_dropped[0].labels == ()
    assert projected_dropped[0].difficulty_kinds == ("grammar",)

    # 2. Active difficulty anchor supplies `marker_end` when `original_excerpt` is not found by `_find_span`,
    #    and overlapping IPA merges into that language note without losing the marker.
    active_local = _difficulty(
        block.id,
        (_anchor(block, "comprehensive hall"),),
        "cultural_reference",
        difficulty_id="d-active-local",
    )
    plan_local = _plan(active_local)
    ln_local = LanguageNote("n-anchor", block.id, "non-verbatim excerpt", "Описание зала.")
    ev_local = ContentEvidence(
        plan_local.sha256,
        (
            HelpEvidence(
                active_local.id,
                active_local.required_points[0].id,
                "language_note.note",
                block.id,
                _note_key(ln_local),
                ln_local.note,
            ),
        ),
    )
    occ = _pron(block, "comprehensive", "/ˌkɒmprɪˈhɛnsɪv/", "uk")
    res_local = _result(block, notes=(ln_local,), evidence=ev_local)
    projected_local = block_notes(block, res_local, plan_local, (occ,))
    # Multi-word active anchor `comprehensive hall` keeps `comprehensive` IPA separate instead of gluing it.
    assert [item.origin for item in projected_local] == ["pronunciation", "language_note"]
    assert projected_local[0].term == "comprehensive"
    assert projected_local[1].marker_end == _end(text, "comprehensive hall")
    assert projected_local[1].ipa is None
    assert projected_local[1].ipa_form is None

    # 3. Defensive fallback: if a Pass 2 single-word target has `marker_end=None`, attaching `occ` sets `marker_end = occ.end`.
    unmarked_target = _PronunciationTarget(
        draft=_Draft(
            label_ids=(),
            kind_ids=(),
            term=None,
            ipa=None,
            variant=None,
            body=("Заметка без маркера.",),
            marker_end=None,
            origin="language_note",
            anchors=None,
        ),
        spans=((text.index("comprehensive"), _end(text, "comprehensive")),),
    )
    unmatched = _attach_pronunciations([], [unmarked_target], (occ,), block.id)
    assert unmatched == ()
    assert unmarked_target.draft.ipa == "/ˌkɒmprɪˈhɛnsɪv/"
    assert unmarked_target.draft.marker_end == occ.end


def test_second_overlapping_ipa_or_same_marker_end_is_absorbed_without_double_note() -> None:
    """Multi-word `ticket barrier` keeps inner IPAs separate; single-word `removed` absorbs duplicate UK/US IPA."""
    text = "He crossed the ticket barrier and was removed."
    block = _block(text)
    ln_barrier = LanguageNote("n-tb", block.id, "ticket barrier", "Турникет на вокзале.")
    ln_removed = LanguageNote("n-rm", block.id, "removed", "Убран, снят.")
    occ_ticket = _pron(block, "ticket", "/ˈtɪkɪt/", "uk")
    occ_barrier = _pron(block, "barrier", "/ˈbærɪə/", "uk")
    occ_removed_1 = _pron(block, "removed", "/rɪˈmuːvd/", "uk")
    occ_removed_2 = _pron(block, "removed", "/rɪˈmuːvd/", "us")
    result = _result(block, notes=(ln_barrier, ln_removed))

    notes = block_notes(
        block,
        result,
        None,
        (occ_ticket, occ_barrier, occ_removed_1, occ_removed_2),
    )

    assert len(notes) == 4
    assert [(n.origin, n.term, n.ipa, n.ipa_form, n.is_standalone_ipa) for n in notes] == [
        ("pronunciation", "ticket", "/ˈtɪkɪt/", None, True),
        ("language_note", None, None, None, False),
        ("pronunciation", "barrier", "/ˈbærɪə/", None, True),
        ("language_note", None, "/rɪˈmuːvd/", "removed", False),
    ]


def test_contextual_anchors_determiners_possessives_and_colloquial_in_without_breaking_quotes() -> None:
    """Contextual anchors match `to dampen spirits`, `Dursleys’ house`, `rabbitin’`, preserving British quotes `‘…’`."""
    from linguary.application.layout.notes import _hint_matches_pronunciation, find_hint_marker_end

    # Determiner and plural possessive fillers inside `_match_phrase`:
    t_dampen = "Nothing could dampen his spirits."
    assert find_hint_marker_end(t_dampen, "to dampen spirits") == _end(t_dampen, "spirits")

    t_dursleys = "He visited the Dursleys’ house."
    assert find_hint_marker_end(t_dursleys, "to visit house") == _end(t_dursleys, "house")

    # Colloquial `-in’` participle anchor:
    t_rabbit = "He was rabbitin’ about dragons."
    assert find_hint_marker_end(t_rabbit, "to rabbit") == _end(t_rabbit, "rabbitin’")

    # British single quotes must NOT be consumed by `_SURFACE_WORD` or `-in’`:
    t_come_in = "‘Come on in’"
    assert find_hint_marker_end(t_come_in, "to come in") == _end(t_come_in, "Come on in")
    assert t_come_in[find_hint_marker_end(t_come_in, "to come in") or 0] == "’"

    t_train = "‘He took the train’"
    assert find_hint_marker_end(t_train, "to train") == _end(t_train, "train")
    assert t_train[find_hint_marker_end(t_train, "to train") or 0] == "’"

    # Unrelated `-in` nouns (`cabin`, `robin`) do NOT match verbs:
    assert find_hint_marker_end("He sat in the cabin.", "to cab") is None
    assert find_hint_marker_end("‘cabin’", "to cab") is None
    assert find_hint_marker_end("A robin sang.", "to rob") is None
    assert find_hint_marker_end("‘robin’", "to rob") is None

    # `_hint_matches_pronunciation` supports `-in’` and determiner/possessive fillers via `text=stripped_quote`:
    assert _hint_matches_pronunciation("to rabbit", "rabbitin’") is True
    assert _hint_matches_pronunciation("to rabbit", "rabbitin") is False
    assert _hint_matches_pronunciation("to dampen spirits", "dampen his spirits") is True
    assert _hint_matches_pronunciation("to visit house", "visit the Dursleys’ house") is True

    # Pass 3 (`excluded_hints`) also consumes colloquial `-in’` pronunciations for suppressed hints:
    block_r = _block(t_rabbit)
    suppressed_rabbit = GlossaryHint("to rabbit", "болтать")
    occ_rabbit = _pron(block_r, "rabbitin’", "/ˈræbɪtɪn/", "uk")
    res_r = _result(block_r, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(suppressed_rabbit,))
    notes_r = block_notes(
        block_r,
        res_r,
        None,
        (occ_rabbit,),
        suppressed_hint_indices=frozenset({0}),
    )
    assert notes_r == ()


def test_leading_kind_labels_promoted_from_note_body_into_labels() -> None:
    """Leading `KIND_LABELS` prefixes without `difficulty_id` are promoted into `note.labels`."""
    cases = (
        ("Речь персонажа. Разговорное сокращение.", "Речь персонажа.", "Разговорное сокращение."),
        ("Игра слов: двойной смысл.", "Игра слов.", "Двойной смысл."),
        ("Ложный друг. Не путать с русским словом.", "Ложный друг.", "Не путать с русским словом."),
        ("Пародия. Комическая переделка цитаты.", "Пародия.", "Комическая переделка цитаты."),
    )
    for raw_note, expected_label, expected_body in cases:
        block = _block("He spoke quickly.")
        ln = LanguageNote("n-kind", block.id, "spoke", raw_note)
        result = _result(block, notes=(ln,))
        notes = block_notes(block, result, None, ())
        assert len(notes) == 1
        assert notes[0].labels == (expected_label,)
        assert notes[0].body == (expected_body,)


def test_merged_note_removes_repeated_prefixes_from_later_fragments() -> None:
    block = _block("Actually, I ain't sure.")
    shared = _anchor(block, "Actually, I ain't")
    speech = _difficulty(block.id, (shared,), "speech_style")
    false_friend = _difficulty(block.id, (shared,), "false_friend")
    grammar = _difficulty(block.id, (shared,), "grammar")
    repeated_speech = _difficulty(block.id, (shared,), "speech_style", difficulty_id="d-speech-repeat")
    quoted = "«Речь персонажа: образец» — название рубрики."
    kind = "russian_explanation"
    assistances = (
        _assistance(speech, "Речь персонажа: разговорное ain't.", kind=kind),
        _assistance(false_friend, "Ложный друг переводчика: actually означает «на самом деле».", kind=kind),
        _assistance(grammar, f"речь персонажа — Ложный друг переводчика: {quoted}", kind=kind),
        _assistance(repeated_speech, "Речь персонажа.", kind=kind),
    )
    plan = _plan(speech, false_friend, grammar, repeated_speech)

    (note,) = block_notes(block, _result(block, assistances=assistances), plan, ())

    assert note.labels == ("Ложный друг.", "Речь персонажа.")
    assert note.body == ("Разговорное ain't.", "actually означает «на самом деле».", quoted)
    assert note.marker_end == shared.end


def test_legacy_notes_keep_one_label_and_preserve_unlabelled_text() -> None:
    block = _block("She spoke after the alarm.")
    legacy = LanguageNote("speech", block.id, "spoke", "Речь персонажа. Речь персонажа: сбивчивая фраза.")
    unlabelled = LanguageNote("alarm", block.id, "alarm", "Речь персонажа сбивчива из-за ложной тревоги.")

    speech, alarm = block_notes(block, _result(block, notes=(legacy, unlabelled)), None, ())

    assert speech.labels == ("Речь персонажа.",)
    assert speech.body == ("Сбивчивая фраза.",)
    assert alarm.labels == ()
    assert alarm.body == (unlabelled.note,)


def test_glossary_translation_matching_a_label_stays_in_the_body() -> None:
    block = _block("It was a pun.")
    anchor = _anchor(block, "pun")
    difficulty = _difficulty(block.id, (anchor,), "wordplay")
    plan = _plan(difficulty)
    hint = GlossaryHint("pun", "Игра слов.")
    artifact = "glossary_hint.translation"
    evidence = HelpEvidence(
        difficulty.id,
        difficulty.required_points[0].id,
        artifact,
        block.id,
        _hint_key(artifact, hint, block.id),
        hint.translation,
    )
    result = _result(
        block,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        hints=(hint,),
        evidence=ContentEvidence(plan.sha256, (evidence,)),
    )

    (note,) = block_notes(block, result, plan, ())

    assert note.body == (hint.translation,)
    assert note.labels == ()
    assert note.marker_end == anchor.end


def test_legacy_note_with_only_repeated_label_keeps_one_body_fragment() -> None:
    block = _block("It was a pun.")
    legacy = LanguageNote("wordplay", block.id, "pun", "Игра слов. Игра слов.")

    (note,) = block_notes(block, _result(block, notes=(legacy,)), None, ())

    assert note.body == ("Игра слов.",)
    assert note.labels == ()
    assert note.marker_end == _end(block.text, "pun")


def test_collect_block_notes_and_standalone_candidates_separates_base_and_unmatched() -> None:
    """`collect_block_notes_and_standalone_candidates` splits base notes and non-overlapping standalone IPA."""
    from linguary.application.layout.notes import (
        collect_block_notes_and_standalone_candidates,
        finalize_block_notes_with_standalone,
    )

    text = "He blurted out a comprehensive secret near the cauldron."
    block = _block(text)
    hint = GlossaryHint("to blurt out", "выпалить")
    ln = LanguageNote("n-comp", block.id, "comprehensive", "Полный, всесторонний.")
    occ_blurted = _pron(block, "blurted", "/ˈblɜːtɪd/", "uk")
    occ_comp = _pron(block, "comprehensive", "/ˌkɒmprɪˈhɛnsɪv/", "uk")
    occ_cauldron = _pron(block, "cauldron", "/ˈkɔːldrən/", "uk")
    result = _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(hint,), notes=(ln,))

    base_notes, candidates = collect_block_notes_and_standalone_candidates(
        block,
        result,
        None,
        (occ_blurted, occ_comp, occ_cauldron),
    )

    assert len(base_notes) == 2
    assert [(n.origin, n.ipa, n.ipa_form) for n in base_notes] == [
        ("glossary_hint", "/ˈblɜːtɪd/", "blurted"),
        ("language_note", "/ˌkɒmprɪˈhɛnsɪv/", "comprehensive"),
    ]
    assert candidates == (occ_cauldron,)

    finalized = finalize_block_notes_with_standalone(base_notes, candidates)
    assert len(finalized) == 3
    assert finalized[-1].origin == "pronunciation"
    assert finalized[-1].term == "cauldron"
    assert finalized[-1].is_standalone_ipa is True


def test_pass2_only_merges_span_overlap_for_compact_notes_or_exact_marker_end() -> None:
    """Pass 2 keeps inner IPA in `unmatched` for all multi-word notes/assistances, merging only 1-word matches."""
    from linguary.application.layout.notes import collect_block_notes_and_standalone_candidates

    # 1. Long multi-word LanguageNote (9 words): neither inner (`meadow`) nor tail (`colonel`) glues into header.
    long_phrase = "He walked quickly across the wide meadow toward colonel."
    block_long = _block(long_phrase)
    ln_long = LanguageNote("n-long", block_long.id, long_phrase, "Длинная грамматическая заметка.")
    occ_inner = _pron(block_long, "meadow", "/ˈmɛdəʊ/", "uk")
    occ_end = _pron(block_long, "colonel", "/ˈkɜːnəl/", "uk")
    occ_end_dup = _pron(block_long, "colonel", "/ˈkɜːrnəl/", "us")
    res_long = _result(block_long, notes=(ln_long,))

    base_long, unmatched_long = collect_block_notes_and_standalone_candidates(
        block_long,
        res_long,
        None,
        (occ_inner, occ_end, occ_end_dup),
    )
    assert len(base_long) == 1
    assert base_long[0].origin == "language_note"
    assert base_long[0].ipa is None
    assert base_long[0].ipa_form is None
    assert unmatched_long == (occ_inner, occ_end, occ_end_dup)

    # 2. Long FragmentAssistance (7 words > 6): inner IPA stays in `unmatched` and is not eaten.
    fa_text = "She calmly walked past the bright cauldron."
    block_fa = _block(fa_text)
    long_anchor = _anchor(block_fa, "She calmly walked past the bright cauldron")
    diff_fa = _difficulty(block_fa.id, (long_anchor,), "grammar", difficulty_id="d-long-fa")
    assist_long = _assistance(diff_fa, "Пояснение длинной конструкции.")
    occ_mid = _pron(block_fa, "calmly", "/ˈkɑːmli/", "uk")
    res_fa = _result(block_fa, assistances=(assist_long,))

    base_fa, unmatched_fa = collect_block_notes_and_standalone_candidates(
        block_fa,
        res_fa,
        _plan(diff_fa),
        (occ_mid,),
    )
    assert len(base_fa) == 1
    assert base_fa[0].ipa is None
    assert unmatched_fa == (occ_mid,)

    # 3. Compact multi-word LanguageNote (`<= 6` words) also refuses to glue inner IPA; 1-word LanguageNote merges it.
    compact_text = "He saw a very quiet meadow today."
    block_compact = _block(compact_text)
    ln_compact = LanguageNote(
        "n-compact",
        block_compact.id,
        "a very quiet meadow today",
        "Компактная заметка из пяти слов.",
    )
    occ_compact = _pron(block_compact, "meadow", "/ˈmɛdəʊ/", "uk")
    base_compact, unmatched_compact = collect_block_notes_and_standalone_candidates(
        block_compact,
        _result(block_compact, notes=(ln_compact,)),
        None,
        (occ_compact,),
    )
    assert len(base_compact) == 1
    assert base_compact[0].ipa is None
    assert base_compact[0].ipa_form is None
    assert unmatched_compact == (occ_compact,)

    ln_single = LanguageNote("n-single", block_compact.id, "meadow", "Луг.")
    base_single, unmatched_single = collect_block_notes_and_standalone_candidates(
        block_compact,
        _result(block_compact, notes=(ln_single,)),
        None,
        (occ_compact,),
    )
    assert len(base_single) == 1
    assert base_single[0].ipa == "/ˈmɛdəʊ/"
    assert base_single[0].ipa_form == "meadow"
    assert unmatched_single == ()


def test_ws4_tautological_gloss_and_selective_body1_casing() -> None:
    """WS-4: tightened tautology check and selective Cyrillic-only capitalization of sentence `body[1]`."""
    from linguary.application.layout.notes import _is_tautological_gloss

    assert _is_tautological_gloss("взрослые", "это взрослые люди.") is True
    assert _is_tautological_gloss("взрослые", "просто взрослые люди.") is True
    assert _is_tautological_gloss("исчезнуть", "означает исчезнуть.") is True
    assert _is_tautological_gloss("исчезнуть", "значит исчезнуть.") is True
    assert _is_tautological_gloss("нахмуриться, насупиться", "нахмуриться.") is True
    assert _is_tautological_gloss("устать", "сильно устать") is False
    assert _is_tautological_gloss("вещь", "странная вещь") is False
    # Adjectives `простой`/`значительный`/`значимый` must NOT be misclassified as filler stems.
    assert _is_tautological_gloss("камень", "простой камень.") is False
    assert _is_tautological_gloss("история", "простая история.") is False
    assert _is_tautological_gloss("роль", "значительная роль.") is False
    assert _is_tautological_gloss("успех", "значимый успех.") is False

    # Full Cyrillic sentence ending in .!? -> capitalized; Latin headwords, quoted headwords & short appositives -> untouched.
    sent = _hint_notes("actually", GlossaryHint("actually", "на самом деле", "указывает на контраст."))
    assert sent[0].body == ("на самом деле", "Указывает на контраст.")
    yo_sent = _hint_notes("shiver", GlossaryHint("shiver", "дрожать", "ёжится от холода."))
    assert yo_sent[0].body == ("дрожать", "Ёжится от холода.")
    latin_head = _hint_notes("still", GlossaryHint("still", "неподвижный", "still означает также «всё ещё»."))
    assert latin_head[0].body == ("неподвижный", "still означает также «всё ещё».")
    latin_inf = _hint_notes("present", GlossaryHint("present", "вручить", "to present — представлять, вручать."))
    assert latin_inf[0].body == ("вручить", "to present — представлять, вручать.")
    quoted = _hint_notes("actually", GlossaryHint("actually", "на самом деле", "«actually» — не «актуально»."))
    assert quoted[0].body == ("на самом деле", "Не «актуально».")
    appositive = _hint_notes("tale", GlossaryHint("tale", "сказка", "история"))
    assert appositive[0].body == ("сказка", "история")


def test_mr5_false_friend_tag_promoted_from_glossary_hint_body1_and_suppressed_in_english_help() -> None:
    """MR 5: `Ложный друг.` detects warnings in `body[1]` of `GlossaryHint`, never on `english_help` EN bodies."""
    # 1. GlossaryHint with warning phrasing in `body[1]` (no difficulty link) gets `Ложный друг.` badge.
    block = _block("She adjusted her spectacles carefully.")
    for warning_text in (
        "Не путайте с русским словом «спектакль».",
        "Не путайте со словом «спектакль».",
        "Не путайте с «спектакль».",
        "Не путайте с русским «спектакль».",
    ):
        hint_warn = GlossaryHint("spectacles", "очки", warning_text)
        notes_warn = block_notes(block, _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(hint_warn,)), None, ())
        assert len(notes_warn) == 1
        assert notes_warn[0].labels == ("Ложный друг.",), warning_text
        assert notes_warn[0].body == ("очки", warning_text)

    # 2. GlossaryHint with explicit `Ложный друг переводчика:` prefix in `body[1]` strips prefix & promotes label.
    hint_pref = GlossaryHint("spectacles", "очки", "Ложный друг переводчика: не путайте со «спектакль».")
    notes_pref = block_notes(block, _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(hint_pref,)), None, ())
    assert notes_pref[0].labels == ("Ложный друг.",)
    assert notes_pref[0].body == ("очки", "Не путайте со «спектакль».")

    # 3. `english_help` (`body_language == source_language`): MUST NOT attach Russian `Ложный друг.`.
    eh_block = _block("She wore spectacles in the hall.")
    diff = _difficulty(eh_block.id, (_anchor(eh_block, "spectacles"),), "vocabulary", difficulty_id="d-eh")
    assist_en = FragmentAssistance(
        diff.id,
        (diff.required_points[0].id,),
        "lexical_hint",
        "Ложный друг: glasses; не путайте с «спектакль».",
        diff.anchors,
    )
    eh_notes = block_notes(
        eh_block,
        _result(eh_block, treatment=BlockTreatment.READ_AS_IS, assistances=(assist_en,)),
        _plan(diff),
        (),
        english_help=True,
        source_language="en",
        target_language="ru",
    )
    assert len(eh_notes) == 1
    assert eh_notes[0].body_language == "en"
    assert "Ложный друг." not in eh_notes[0].labels

    # 4. Non-false-friend polysemy, English-word, and grammar notes MUST NOT get `Ложный друг.`.
    gram_block = _block("He lay down beside the trunk for hours.")
    non_ff_notes = (
        LanguageNote("n-1", gram_block.id, "trunk", "Не путайте со стволом дерева."),
        LanguageNote("n-2", gram_block.id, "trunk", "Не путайте со значением «глупец»."),
        LanguageNote("n-3", gram_block.id, "lay", "Не путайте с «to lay» (класть)."),
        LanguageNote("n-4", gram_block.id, "lay", "Не путайте с «Past Perfect»."),
        LanguageNote("n-5", gram_block.id, "lay", "Не путайте со словом «to lie»."),
        LanguageNote("n-6", gram_block.id, "lay", "Не путайте с прошедшим временем."),
        LanguageNote("n-7", gram_block.id, "for", "Не путайте с предлогом «for»."),
        LanguageNote("n-8", gram_block.id, "lay", "Не путайте с выражением «used to»."),
        LanguageNote("n-9", gram_block.id, "trunk", "«trunk» — сундук (не путать со стволом дерева)."),
    )
    gram_notes = block_notes(gram_block, _result(gram_block, notes=non_ff_notes), None, ())
    assert len(gram_notes) == len(non_ff_notes)
    assert all("Ложный друг." not in note.labels for note in gram_notes)


def test_hint_grounded_in_text_strict_stem_and_multiword_rules() -> None:
    """MR P1: `hint_grounded_in_text` supports `_find_span` + strict all-content-word stems and rejects phantoms."""
    from linguary.application.layout.notes import hint_grounded_in_text

    # Exact, case/apostrophe, quoted, and infinitive/phrasal verb matches via `_find_span`.
    assert hint_grounded_in_text("as he counted stitches", "stitches") is True
    assert hint_grounded_in_text("as he counted stitches", "‘stitches’") is True
    assert hint_grounded_in_text("A cup o’ tea.", "o'") is True
    assert hint_grounded_in_text("‘I don’t know — don’ ask me.’", "don'") is True
    assert hint_grounded_in_text("He flung the door open.", "to fling") is True
    assert hint_grounded_in_text("It went off.", "to go off") is True
    assert hint_grounded_in_text("He made it out in the fog.", "to make out") is True

    # Strict stem fallback (singular/plural, irregular nouns, possessives, multi-word all-match).
    assert hint_grounded_in_text("as he counted stitches", "stitch") is True
    assert hint_grounded_in_text("Three sets of plain work robes", "robe") is True
    assert hint_grounded_in_text("Three sets of plain work robes", "work robe") is True
    assert hint_grounded_in_text("Sharp knives lay on the table.", "knife") is True
    assert hint_grounded_in_text("Two mice ran away.", "mouse") is True
    assert hint_grounded_in_text("The apothecary’s shop was dark.", "apothecaries") is True

    # Multi-word strict `all` requirement (unlike `any` in `_hint_matches_glossary_texts`).
    assert hint_grounded_in_text("He carried silver coins.", "silver stitches") is False
    assert hint_grounded_in_text("Three sets of plain work robes", "dress robes") is False

    # Real HP1 #62 phantom case + morphological/punctuation false positives + empty inputs.
    assert hint_grounded_in_text("He was knitting a bright yellow circus tent.", "stitches") is False
    assert hint_grounded_in_text("She went home.", "to go off") is False
    assert hint_grounded_in_text("‘I don’t know.’", "don'") is False
    assert hint_grounded_in_text("He was hoping for rain.", "to hop") is False
    assert hint_grounded_in_text("She stared across the hall.", "to star") is False
    assert hint_grounded_in_text("They scared the birds away.", "to scar") is False
    assert hint_grounded_in_text("He taped the box shut.", "to tap") is False
    assert hint_grounded_in_text("He actually knew the truth.", "act") is False
    assert hint_grounded_in_text("She could hardly breathe.", "hard") is False
    assert hint_grounded_in_text("", "stitches") is False
    assert hint_grounded_in_text("as he counted stitches", "   ") is False


def test_block_notes_drops_phantom_glossary_hints_but_preserves_anchored_and_stemmed() -> None:
    """MR P1 render guard: phantom hints drop without unmarked footnote; explicit anchors and stems survive."""
    knitting_block = _block("He was knitting a bright yellow circus tent.")
    phantom = GlossaryHint("stitches", "петли")
    grounded = GlossaryHint("knitting", "вязание")

    # 1. TRANSLATE block: phantom `stitches` is dropped while grounded `knitting` remains.
    tr_notes = block_notes(
        knitting_block,
        _result(
            knitting_block,
            treatment=BlockTreatment.TRANSLATE,
            translation="Он вязал ярко-жёлтый цирковой шатёр.",
            hints=(phantom, grounded),
        ),
        None,
        (),
    )
    assert [n.term for n in tr_notes] == ["knitting"]

    # 2. GLOSSARY_ONLY block with ONLY a phantom hint yields no notes (rendered cleanly without `<ol class="lg-notes">`).
    gl_notes = block_notes(
        knitting_block,
        _result(
            knitting_block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(phantom,),
        ),
        None,
        (),
    )
    assert gl_notes == ()

    # 3. Explicit `ContentPlan` anchor gives `span is not None` and preserves the hint even when `original` diverges.
    anchor = _anchor(knitting_block, "knitting")
    diff = _difficulty(knitting_block.id, (anchor,), "vocabulary", difficulty_id="d-knit")
    plan = _plan(diff)
    ev = ContentEvidence(
        plan.sha256,
        (
            HelpEvidence(
                diff.id,
                diff.required_points[0].id,
                "glossary_hint.translation",
                knitting_block.id,
                _hint_key("glossary_hint.translation", phantom, knitting_block.id),
                phantom.translation,
            ),
        ),
    )
    anchored_notes = block_notes(
        knitting_block,
        _result(
            knitting_block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(phantom,),
            evidence=ev,
        ),
        plan,
        (),
    )
    assert len(anchored_notes) == 1
    assert anchored_notes[0].marker_end == anchor.end

    # 4. Stem-grounded hint without exact span (`stitch` in `counted stitches`) survives with `marker_end=None`.
    stitches_block = _block("as he counted stitches")
    stem_notes = block_notes(
        stitches_block,
        _result(
            stitches_block,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            hints=(GlossaryHint("stitch", "петля"),),
        ),
        None,
        (),
    )
    assert len(stem_notes) == 1
    assert stem_notes[0].term == "stitch"
    assert stem_notes[0].marker_end is None


def test_adverb_dedup_key_folds_only_safe_suffixes_without_changing_vocabulary_dedup_key() -> None:
    """MR P1: `adverb_dedup_key` folds `-ously`/`-fully`/`-lessly` without touching `vocabulary_dedup_key` or `is_core_a2_word`."""
    from linguary.application.a2_core_vocab import is_core_a2_word
    from linguary.application.layout.notes import adverb_dedup_key, vocabulary_dedup_key

    for adverb, adjective in (
        ("nervously", "nervous"),
        ("furiously", "furious"),
        ("anxiously", "anxious"),
        ("carefully", "careful"),
        ("awfully", "awful"),
        ("carelessly", "careless"),
        ("helplessly", "helpless"),
    ):
        assert adverb_dedup_key(adverb) == adjective
        assert vocabulary_dedup_key(adverb) == adverb

    assert adverb_dedup_key("fully") == "fully"
    assert adverb_dedup_key("to glance nervously") == "glance nervous"

    # Non-transparent -ly adverbs MUST stay untouched and MUST NOT become `is_core_a2_word == True`.
    for word in ("hardly", "elderly", "deadly", "repeatedly", "admittedly", "shortly", "namely"):
        assert adverb_dedup_key(word) == word
        assert vocabulary_dedup_key(word) == word
        assert is_core_a2_word(word) is False


def test_standalone_ipa_draft_two_tier_gloss_and_english_help_suppression() -> None:
    """MR Q4: standalone IPA uses Tier-1 `occ.gloss`, falls back to Tier-2 `gloss_lookup`, and stays empty under `english_help`."""
    from dataclasses import replace
    from linguary.application.layout.notes import finalize_block_notes_with_standalone

    text = "A mysterious colonel met Hermione."
    block = _block(text)
    myst = replace(_pron(block, "mysterious", "/mɪˈstɪəriəs/", "uk"), gloss="таинственный")
    colonel = _pron(block, "colonel", "/ˈkɜːnəl/", "uk")
    hermione = replace(_pron(block, "Hermione", "/həˈmaɪəni/", "uk"), preserve_case=True, gloss="ученица")

    def lookup(occ):
        return {"mysterious": "загадочный", "Hermione": "Гермиона"}.get(occ.quote)

    bilingual = finalize_block_notes_with_standalone(
        (), (myst, colonel, hermione), english_help=False, gloss_lookup=lookup
    )
    assert [(n.term, n.body) for n in bilingual] == [
        ("mysterious", ("таинственный",)),
        ("colonel", ()),
        ("Hermione", ("Гермиона",)),
    ]

    eh_notes = finalize_block_notes_with_standalone(
        (), (myst, colonel, hermione), english_help=True, gloss_lookup=lookup
    )
    assert [(n.term, n.body) for n in eh_notes] == [
        ("mysterious", ()),
        ("colonel", ()),
        ("Hermione", ()),
    ]









@pytest.mark.parametrize(("anchor_quote", "anchored", "ipa_position", "rejects", "hidden", "keeps_gloss"), [
    ("rare ruby", False, 0, True, False, False),
    ("rare ruby", False, 0, False, False, True),
    ("rare ruby", False, 0, "word_prefix", False, True),
    ("rare ruby", False, 0, "negated", False, True),
    ("rare ruby", False, 0, "incorrect", False, True),
    ("rare ruby", False, 0, "context_prefix", False, False),
    ("rare ruby", False, 0, "other_context", False, True),
    ("rare ruby", False, 0, "other_expression", False, True),
    ("rare ruby", False, 0, "same_expression", False, False),
    ("rare ruby", True, 0, True, False, True),
    ("rare ruby", "rare", 1, True, False, False),
    ("rare ruby", "rare gem", 0, True, False, True),
    ("rare ruby", "another rare ruby", 1, True, False, False),
    ("rare ruby", False, 1, True, False, True),
    ("took … for granted", False, 0, True, False, True),
    ("rare ruby", True, 1, True, True, True),
])
def test_standalone_ipa_keeps_gloss_unless_visible_note_rejects_that_occurrence(
    anchor_quote, anchored, ipa_position, rejects, hidden, keeps_gloss,
):
    if anchor_quote.startswith("took"):
        text = "He took the rare ruby for granted."
    elif anchored == "rare gem":
        text = "A rare ruby. Then another rare gem."
    elif anchored or ipa_position:
        text = "A rare ruby. Then another rare ruby."
    else:
        text = "A rare ruby."
    block = _block(text)
    explanation = (
        "Слово «rare» здесь означает «необычный», а не «РЕДКИЙ»."
        if rejects else "Грамматический пример с прилагательным «rare» и переводом «редкий»."
    )
    gloss = "редкий"
    if rejects == "word_prefix":
        explanation = "«rare» означает «необычный», нетипичный."
        gloss = "типичный"
    elif rejects == "negated":
        explanation = "Нельзя сказать, что «rare» означает «необычный», а не «редкий»."
    elif rejects == "incorrect":
        explanation = "Неверное толкование: «rare» означает «необычный», а не «редкий»."
    elif rejects == "context_prefix":
        explanation = "В данном контексте «rare» означает «необычный», а не «редкий»."
    elif rejects == "other_context":
        explanation = "«Rare» означает «необычный», а не «редкий» только в сочетании «a rare treat»."
    elif rejects in {"other_expression", "same_expression"}:
        expression = "a rare treat" if rejects == "other_expression" else "rare ruby"
        explanation = (
            f"Устойчивое выражение «{expression}» означает «необычный подарок»: "
            "слово «rare» означает «необычный», а не «редкий»."
        )
    note = LanguageNote("n-rare", block.id, anchor_quote, explanation)
    at = text.rindex("rare") if ipa_position else text.index("rare")
    occurrence = replace(_pron(block, "rare", "/reə/", "uk"), start=at, end=at + 4, gloss=gloss)
    plan = None
    evidence = ()
    if anchored:
        quote = anchored if isinstance(anchored, str) else anchor_quote
        offset = text.rindex(quote)
        anchor = SourceAnchor(block.id, offset, offset + len(quote), quote)
        difficulty = _difficulty(block.id, (anchor,), "idiom")
        plan = _plan(difficulty)
        evidence = ContentEvidence(plan.sha256, (
            HelpEvidence(difficulty.id, difficulty.required_points[0].id, "language_note.note", block.id, _note_key(note), explanation),
        ))
    result = _result(block, treatment=BlockTreatment.READ_AS_IS, notes=(note,), evidence=evidence)
    notes = block_notes(block, result, plan, (occurrence,), suppressed_note_indices=frozenset({0}) if hidden else frozenset())
    unit, = block_units(block, result, (BlockTreatment.READ_AS_IS,), notes, {})
    ipa, = (item for item in unit.notes if item.note.is_standalone_ipa)
    assert (ipa.note.term, ipa.note.ipa, ipa.note.marker_end) == ("rare", "/reə/", at + 4)
    assert ipa.note.body == ((gloss,) if keeps_gloss else ())
    regular = [item for item in unit.notes if not item.note.is_standalone_ipa]
    if hidden:
        assert not regular
    else:
        visible, = regular
        assert visible.note.body == (explanation,)
        assert visible.number == (1 if visible.note.marker_end is not None else None)


@pytest.mark.parametrize("context", ["«украшение, просто для красоты»", "это украшение для красоты"])
def test_quoted_headword_and_leading_translation_reappear_once_in_the_note(context):
    block = _block("The decoration remained.")
    hint = GlossaryHint(
        "decoration", "украшение",
        f"Ложный друг: «decoration» — {context}, а не «декорация».",
    )
    result = _result(block, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(hint,))
    occurrence = _pron(block, "decoration", "/ˌdekəˈreɪʃən/", "uk")
    note, = block_notes(block, result, None, (occurrence,))
    assert note.labels == ("Ложный друг.",)
    assert (note.term, note.ipa) == ("decoration", "/ˌdekəˈreɪʃən/")
    assert note.body == (f"{context}, а не «декорация».",)

def test_ipa_gloss_stays_when_rejecting_note_is_in_another_reading_part():
    left = "He feared a rare "
    right = "ruby was missing."
    block = replace(_block(left + right), segments=(
        BlockSegment(0, len(left), 0),
        BlockSegment(len(left), len(left + right), 1),
    ))
    modes = (BlockTreatment.READ_AS_IS, BlockTreatment.GLOSSARY_ONLY)
    note = LanguageNote("n-rare-ruby", block.id, "rare ruby", "«rare» означает «особый», а не «редкий».")
    result = BlockProcessingResult(
        block.id, BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint("missing", "пропавший"),), language_notes=(note,),
        segment_treatments=modes, segment_translations=(None, None),
    )
    occurrence = replace(_pron(block, "rare", "/reə/", "uk"), gloss="редкий")
    notes = block_notes(block, result, None, (occurrence,))

    source, glossary = block_units(block, result, modes, notes, {})

    ipa, = source.notes
    assert ipa.note.is_standalone_ipa and ipa.note.body == ("редкий",)
    assert [item.number for item in glossary.notes] == [1, 2]
    assert [item.note.body for item in glossary.notes] == [(note.note,), ("пропавший",)]

def test_note_at_second_occurrence_cannot_replace_the_first_parts_only_hint():
    first = "A rare ruby. "
    second = "A rare ruby again."
    block = replace(_block(first + second), segments=(
        BlockSegment(0, len(first), 0),
        BlockSegment(len(first), len(first + second), 1),
    ))
    modes = (BlockTreatment.GLOSSARY_ONLY, BlockTreatment.READ_AS_IS)
    quote = "rare ruby"
    start = block.text.rindex(quote)
    anchor = SourceAnchor(block.id, start, start + len(quote), quote)
    difficulty = _difficulty(block.id, (anchor,), "idiom")
    plan = _plan(difficulty)
    note = LanguageNote("second-ruby", block.id, quote, "Необычный рубин.")
    result = BlockProcessingResult(
        block.id, BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint("rare", "редкий"),),
        language_notes=(note,),
        content_evidence=ContentEvidence(plan.sha256, (
            HelpEvidence(difficulty.id, difficulty.required_points[0].id, "language_note.note", block.id, _note_key(note), note.note),
        )),
        segment_treatments=modes,
        segment_translations=(None, None),
    )
    notes = block_notes(block, result, plan, ())

    first_unit, second_unit = block_units(block, result, modes, notes, {})

    assert [(item.number, item.note.body) for item in first_unit.notes] == [(1, ("редкий",))]
    assert [(item.number, item.note.body) for item in second_unit.notes] == [(1, (note.note,))]
