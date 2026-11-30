"""Unit tests for Plan B Task 2: IPA attachment guards, `seen_ipa_lemmas`, `body_language`, rephrase dedup, and anti-hybrid speech labels."""

from __future__ import annotations

from typing import Literal

from linguary.application.layout.notes import (
    block_notes,
    collect_block_notes_and_standalone_candidates,
)
from linguary.application.pronunciation_projection import PronunciationOccurrence
from linguary.domain import (
    BlockTreatment,
    BlockType,
    DocumentBlock,
    GlossaryHint,
    LanguageNote,
    SourceReference,
)
from linguary.domain.content_plan import (
    ContentPlan,
    Difficulty,
    RequiredPoint,
    SourceAnchor,
)
from linguary.domain.learning import FragmentAssistance
from linguary.domain.processing import BlockProcessingResult


def _block(text: str, *, order: int = 0) -> DocumentBlock:
    return DocumentBlock.create(
        document_id="book-1",
        section_id="section-1",
        type=BlockType.PARAGRAPH,
        order=order,
        text=text,
        source_reference=SourceReference(
            resource_path="chapter.xhtml",
            structural_path=f"/body/p[{order + 1}]",
        ),
    )


def _anchor(block: DocumentBlock, quote: str, start: int | None = None) -> SourceAnchor:
    pos = block.text.find(quote) if start is None else start
    assert pos >= 0, f"{quote!r} not found in {block.text!r}"
    return SourceAnchor(block.id, pos, pos + len(quote), quote)


def _difficulty(
    block_id: str,
    anchors: tuple[SourceAnchor, ...],
    kind: str = "vocabulary",
    *,
    difficulty_id: str,
    help_kind: str = "explanation",
) -> Difficulty:
    return Difficulty(
        difficulty_id,
        anchors,
        block_id,
        kind,
        "useful",
        help_kind,
        (RequiredPoint(f"p-{difficulty_id}", "Explain in context"),),
    )


def _assistance(
    difficulty: Difficulty,
    text: str,
    *,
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
    variant: Literal["uk", "us"] = "uk",
    *,
    start: int | None = None,
    is_primary: bool = True,
) -> PronunciationOccurrence:
    pos = block.text.find(quote) if start is None else start
    assert pos >= 0, f"{quote!r} not found in {block.text!r}"
    return PronunciationOccurrence(
        hint_id=f"h-{quote}-{pos}",
        block_id=block.id,
        start=pos,
        end=pos + len(quote),
        quote=quote,
        ipa=ipa,
        variant=variant,
        source_label="lexicon",
        source_ref=None,
        is_primary=is_primary,
    )


def _result(
    block: DocumentBlock,
    *,
    treatment: BlockTreatment = BlockTreatment.READ_AS_IS,
    hints: tuple[GlossaryHint, ...] = (),
    notes: tuple[LanguageNote, ...] = (),
    assistances: tuple[FragmentAssistance, ...] = (),
) -> BlockProcessingResult:
    return BlockProcessingResult(
        block.id,
        treatment,
        translated_text=None,
        glossary_hints=hints,
        language_notes=notes,
        fragment_assistances=assistances,
        content_evidence=(),
    )


def test_multiword_assistance_never_attaches_single_word_ipa_as_headword() -> None:
    """Multi-word `FragmentAssistance` and any `sentence_rephrase` never glue a single-word IPA; 1-word hints attach and keep `body_language`."""
    # 1. 6-word lexical_hint: `giant` must NOT become false headword.
    t1 = "It was twanging like a giant elastic band in the hall."
    b1 = _block(t1)
    d1 = _difficulty(b1.id, (_anchor(b1, "twanging like a giant elastic band"),), difficulty_id="d1")
    a1 = _assistance(
        d1,
        "making a sharp shaking sound like a pulled string; a thin rubber ring that stretches",
        kind="lexical_hint",
    )
    occ_giant = _pron(b1, "giant", "/ˈdʒaɪənt/")
    base1, unmatched1 = collect_block_notes_and_standalone_candidates(
        b1, _result(b1, assistances=(a1,)), ContentPlan(difficulties=(d1,)), (occ_giant,), english_help=True
    )
    assert len(base1) == 1
    assert base1[0].ipa is None
    assert base1[0].ipa_form is None
    assert base1[0].body_language == "en"
    assert unmatched1 == (occ_giant,)

    # 2. 3-word lexical_hint where `folk` ends EXACTLY at `marker_end`: must bypass `_occ_overlaps_target:917`!
    t2 = "Those cunning folk know many tricks."
    b2 = _block(t2)
    d2 = _difficulty(b2.id, (_anchor(b2, "Those cunning folk"),), difficulty_id="d2")
    a2 = _assistance(d2, "clever and tricky people", kind="lexical_hint")
    occ_folk = _pron(b2, "folk", "/fəʊk/")
    base2, unmatched2 = collect_block_notes_and_standalone_candidates(
        b2, _result(b2, assistances=(a2,)), ContentPlan(difficulties=(d2,)), (occ_folk,), english_help=True
    )
    assert len(base2) == 1
    assert base2[0].ipa is None
    assert base2[0].ipa_form is None
    assert unmatched2 == (occ_folk,)

    # 3. `sentence_rephrase` (multi-word and even 1-word) NEVER attaches IPA.
    t3 = "Harry knew what he said instead was wrong."
    b3 = _block(t3)
    d3 = _difficulty(b3.id, (_anchor(b3, "what he said instead was"),), difficulty_id="d3")
    a3 = _assistance(d3, "Harry planned to say something different.", kind="sentence_rephrase")
    occ_instead = _pron(b3, "instead", "/ɪnˈstɛd/")
    base3, unmatched3 = collect_block_notes_and_standalone_candidates(
        b3, _result(b3, assistances=(a3,)), ContentPlan(difficulties=(d3,)), (occ_instead,), english_help=True
    )
    assert len(base3) == 1
    assert base3[0].ipa is None
    assert base3[0].ipa_form is None
    assert unmatched3 == (occ_instead,)

    d3_single = _difficulty(b3.id, (_anchor(b3, "instead"),), difficulty_id="d3-single")
    a3_single = _assistance(d3_single, "He said another thing.", kind="sentence_rephrase")
    base3s, unmatched3s = collect_block_notes_and_standalone_candidates(
        b3, _result(b3, assistances=(a3_single,)), ContentPlan(difficulties=(d3_single,)), (occ_instead,), english_help=True
    )
    assert len(base3s) == 1
    assert base3s[0].ipa is None
    assert unmatched3s == (occ_instead,)

    # 4. Single-word `lexical_hint` (including trailing comma `"marmalade,"` on anchor) attaches IPA and keeps `body_language="en"`.
    t4 = "He spread marmalade, butter, and jam on his toast."
    b4 = _block(t4)
    d4 = _difficulty(b4.id, (_anchor(b4, "marmalade,"),), difficulty_id="d4")
    a4 = _assistance(d4, "a sweet jam made from oranges", kind="lexical_hint")
    occ_marm = _pron(b4, "marmalade", "/ˈmɑːməleɪd/")
    base4, unmatched4 = collect_block_notes_and_standalone_candidates(
        b4, _result(b4, assistances=(a4,)), ContentPlan(difficulties=(d4,)), (occ_marm,), english_help=True
    )
    assert len(base4) == 1
    assert base4[0].ipa == "/ˈmɑːməleɪd/"
    assert base4[0].ipa_form == "marmalade"
    assert base4[0].body_language == "en"
    assert unmatched4 == ()

    # 5. Single-word `russian_explanation` attaches IPA and keeps `body_language="ru"`.
    d5 = _difficulty(b4.id, (_anchor(b4, "marmalade"),), kind="false_friend", difficulty_id="d5")
    a5 = _assistance(d5, "Апельсиновый джем, а не русский мармелад.", kind="russian_explanation")
    base5, unmatched5 = collect_block_notes_and_standalone_candidates(
        b4, _result(b4, assistances=(a5,)), ContentPlan(difficulties=(d5,)), (occ_marm,), english_help=True
    )
    assert len(base5) == 1
    assert base5[0].ipa == "/ˈmɑːməleɪd/"
    assert base5[0].ipa_form == "marmalade"
    assert base5[0].body_language == "ru"
    assert unmatched5 == ()


def test_multi_anchor_assistance_never_binds_ipa_from_distant_left_anchor() -> None:
    """Multi-anchor assistance only exposes the rightmost anchor at `marker_end`, preventing left-anchor IPA misbinding."""
    # Case 1: knickerbockers -> boaters
    t1 = "Boys wore orange knickerbockers and flat straw hats called boaters."
    b1 = _block(t1)
    anc_knick = _anchor(b1, "knickerbockers")
    anc_boaters = _anchor(b1, "boaters")
    d1 = _difficulty(b1.id, (anc_knick, anc_boaters), difficulty_id="d1")
    a1 = _assistance(d1, "short wide trousers and flat straw hats", kind="lexical_hint")
    occ_knick = _pron(b1, "knickerbockers", "/ˈnɪkəˌbɒkəz/")
    base1, unmatched1 = collect_block_notes_and_standalone_candidates(
        b1, _result(b1, assistances=(a1,)), ContentPlan(difficulties=(d1,)), (occ_knick,), english_help=True
    )
    assert len(base1) == 1
    assert base1[0].ipa is None
    assert base1[0].ipa_form is None
    assert base1[0].marker_end == anc_boaters.end
    assert unmatched1 == (occ_knick,)

    # Case 2: whacked -> thrown
    t2 = "The ball was whacked hard across the field and thrown back."
    b2 = _block(t2)
    d2 = _difficulty(b2.id, (_anchor(b2, "whacked"), _anchor(b2, "thrown")), difficulty_id="d2")
    a2 = _assistance(d2, "hit hard and tossed back", kind="lexical_hint")
    occ_whacked = _pron(b2, "whacked", "/wækt/")
    base2, unmatched2 = collect_block_notes_and_standalone_candidates(
        b2, _result(b2, assistances=(a2,)), ContentPlan(difficulties=(d2,)), (occ_whacked,), english_help=True
    )
    assert len(base2) == 1
    assert base2[0].ipa is None
    assert base2[0].ipa_form is None
    assert unmatched2 == (occ_whacked,)

    # Case 3: mentioned -> that would have been
    t3 = "He mentioned something quietly, and that would have been enough."
    b3 = _block(t3)
    d3 = _difficulty(
        b3.id,
        (_anchor(b3, "mentioned"), _anchor(b3, "that would have been")),
        difficulty_id="d3",
    )
    a3 = _assistance(d3, "spoke briefly about something; it would be enough", kind="lexical_hint")
    occ_mentioned = _pron(b3, "mentioned", "/ˈmɛnʃənd/")
    base3, unmatched3 = collect_block_notes_and_standalone_candidates(
        b3, _result(b3, assistances=(a3,)), ContentPlan(difficulties=(d3,)), (occ_mentioned,), english_help=True
    )
    assert len(base3) == 1
    assert base3[0].ipa is None
    assert base3[0].ipa_form is None
    assert unmatched3 == (occ_mentioned,)

    # Contrast: IPA on the rightmost 1-word anchor (`boaters`) directly before marker DOES attach.
    occ_boaters = _pron(b1, "boaters", "/ˈbəʊtəz/")
    base1b, unmatched1b = collect_block_notes_and_standalone_candidates(
        b1,
        _result(b1, assistances=(a1,)),
        ContentPlan(difficulties=(d1,)),
        (occ_knick, occ_boaters),
        english_help=True,
    )
    assert len(base1b) == 1
    assert base1b[0].ipa == "/ˈbəʊtəz/"
    assert base1b[0].ipa_form == "boaters"
    assert unmatched1b == (occ_knick,)


def test_seen_ipa_lemmas_deduplicates_attached_ipa_and_does_not_leak_unmatched() -> None:
    """Shared `seen_ipa_lemmas` deduplicates attached IPA across blocks and marks seen lemmas `used` before Pass 1."""
    seen: set[str] = set()

    b1 = _block("He stayed though it was late.", order=0)
    d1 = _difficulty(b1.id, (_anchor(b1, "though"),), difficulty_id="d1")
    a1 = _assistance(d1, "even if, although", kind="lexical_hint")
    occ1 = _pron(b1, "though", "/ðəʊ/")
    base1, unmatched1 = collect_block_notes_and_standalone_candidates(
        b1,
        _result(b1, assistances=(a1,)),
        ContentPlan(difficulties=(d1,)),
        (occ1,),
        english_help=True,
        seen_ipa_lemmas=seen,
    )
    assert len(base1) == 1
    assert base1[0].ipa == "/ðəʊ/"
    assert base1[0].ipa_form == "though"
    assert unmatched1 == ()
    assert "though" in seen

    # Second block with the same lemma: neither re-attached nor leaked into `unmatched`.
    b2 = _block("She smiled though she was tired.", order=1)
    d2 = _difficulty(b2.id, (_anchor(b2, "though"),), difficulty_id="d2")
    a2 = _assistance(d2, "however, although", kind="lexical_hint")
    occ2 = _pron(b2, "though", "/ðəʊ/", is_primary=False)
    base2, unmatched2 = collect_block_notes_and_standalone_candidates(
        b2,
        _result(b2, assistances=(a2,)),
        ContentPlan(difficulties=(d2,)),
        (occ2,),
        english_help=True,
        seen_ipa_lemmas=seen,
    )
    assert len(base2) == 1
    assert base2[0].ipa is None
    assert base2[0].ipa_form is None
    assert unmatched2 == ()

    # Same-block repeated inflection (`ghost` + `ghosts`): attaching `ghost` marks `ghosts` used too.
    b3 = _block("A ghost walked past the other ghosts in the corridor.", order=2)
    hint_ghost = GlossaryHint("ghost", "привидение")
    occ_ghost = _pron(b3, "ghost", "/ɡəʊst/")
    occ_ghosts = _pron(b3, "ghosts", "/ɡəʊsts/", is_primary=False)
    base3, unmatched3 = collect_block_notes_and_standalone_candidates(
        b3,
        _result(b3, treatment=BlockTreatment.GLOSSARY_ONLY, hints=(hint_ghost,)),
        None,
        (occ_ghost, occ_ghosts),
        seen_ipa_lemmas=seen,
    )
    assert len(base3) == 1
    assert base3[0].ipa == "/ɡəʊst/"
    assert unmatched3 == ()
    assert "ghost" in seen

    # `block_notes` also forwards `seen_ipa_lemmas`.
    b4 = _block("Another ghost appeared nearby.", order=3)
    occ4 = _pron(b4, "ghost", "/ɡəʊst/", is_primary=False)
    projected4 = block_notes(b4, _result(b4), None, (occ4,), seen_ipa_lemmas=seen)
    assert projected4 == ()


def test_assistance_sets_body_language_and_strips_hybrid_russian_speech_label() -> None:
    """`body_language` tracks source/target languages and Russian `Речь персонажа.` is hidden/stripped on English assistances."""
    t = "‘Could yeh make us a cuppa, then? Aye, sensible folk.’"
    b = _block(t)
    d_speech_en = _difficulty(
        b.id, (_anchor(b, "Could yeh make us a cuppa"),), kind="speech_style", difficulty_id="d-sp-en"
    )
    d_speech_lex = _difficulty(
        b.id, (_anchor(b, "cuppa"),), kind="speech_style", difficulty_id="d-sp-lex"
    )
    d_speech_ru = _difficulty(
        b.id, (_anchor(b, "Aye"),), kind="speech_style", difficulty_id="d-sp-ru"
    )
    d_ff = _difficulty(
        b.id, (_anchor(b, "sensible"),), kind="false_friend", difficulty_id="d-ff"
    )
    plan = ContentPlan(difficulties=(d_speech_en, d_speech_lex, d_speech_ru, d_ff))

    a_rephrase = _assistance(
        d_speech_en,
        "Речь персонажа. Could you make me a cup of tea, please?",
        kind="sentence_rephrase",
    )
    a_lex = _assistance(
        d_speech_lex,
        "Речь персонажа: a cup of tea",
        kind="lexical_hint",
    )
    a_ru_speech = _assistance(
        d_speech_ru,
        "Разговорное «да» в британских диалектах.",
        kind="russian_explanation",
    )
    a_ru_ff = _assistance(
        d_ff,
        "«sensible» значит «разумный», а не «чувствительный».",
        kind="russian_explanation",
    )
    res = _result(b, assistances=(a_rephrase, a_lex, a_ru_speech, a_ru_ff))

    for eh in (False, True):
        notes = block_notes(b, res, plan, (), english_help=eh, source_language="en", target_language="ru")
        by_body = {n.body[0]: n for n in notes}

        rephrase_note = by_body["Could you make me a cup of tea, please?"]
        assert rephrase_note.labels == ()
        assert rephrase_note.body_language == "en"
        assert rephrase_note.difficulty_kinds == ("speech_style",)

        lex_note = by_body["a cup of tea"]
        assert lex_note.labels == ()
        assert lex_note.body_language == "en"
        assert lex_note.difficulty_kinds == ("speech_style",)

        ru_speech_note = by_body["Разговорное «да» в британских диалектах."]
        assert ru_speech_note.labels == ("Речь персонажа.",)
        assert ru_speech_note.body_language == "ru"

        ru_ff_note = by_body["«sensible» значит «разумный», а не «чувствительный»."]
        assert ru_ff_note.labels == ("Ложный друг.",)
        assert ru_ff_note.body_language == "ru"


def test_duplicate_sentence_rephrases_collapsed_while_protecting_lexical_hint_and_russian_explanation() -> None:
    """Duplicate `sentence_rephrase` notes collapse to 1 before IPA attachment; ordinary `lexical_hint` and `russian_explanation` stay intact."""
    # 1. 4 overlapping rephrases of one sentence collapse to 1.
    t1 = "‘I’ve always wanted to shake your hand — I’m all of a flutter, really I am.’"
    b1 = _block(t1)
    d1a = _difficulty(b1.id, (_anchor(b1, "I’ve always wanted"),), difficulty_id="d1a")
    d1b = _difficulty(b1.id, (_anchor(b1, "shake your hand"),), difficulty_id="d1b")
    d1c = _difficulty(b1.id, (_anchor(b1, "all of a flutter"),), difficulty_id="d1c")
    d1d = _difficulty(b1.id, (_anchor(b1, "really I am"),), difficulty_id="d1d")
    assistances_4 = (
        _assistance(d1a, "I have always wanted to shake your hand—I feel very excited and nervous."),
        _assistance(d1b, "I have always wanted to shake your hand—I feel very excited and nervous!"),
        _assistance(d1c, "I always wanted to shake your hand and I feel excited and nervous."),
        _assistance(d1d, "I have always wanted to shake your hand because I feel excited and nervous right now."),
    )
    notes1 = block_notes(
        b1,
        _result(b1, assistances=assistances_4),
        ContentPlan(difficulties=(d1a, d1b, d1c, d1d)),
        (),
        english_help=True,
    )
    assert len(notes1) == 1

    # 2. Verbatim duplicate differing only by final `.` vs `!` keeps the first by `marker_end`.
    t2 = "‘I’ve always wanted to shake your hand, I’m all of a flutter!’"
    b2 = _block(t2)
    a2_first = _anchor(b2, "wanted")
    a2_second = _anchor(b2, "flutter")
    d2a = _difficulty(b2.id, (a2_first,), difficulty_id="d2a")
    d2b = _difficulty(b2.id, (a2_second,), difficulty_id="d2b")
    notes2 = block_notes(
        b2,
        _result(
            b2,
            assistances=(
                _assistance(d2a, "I have always wanted to shake your hand—I feel very excited and nervous."),
                _assistance(d2b, "I have always wanted to shake your hand—I feel very excited and nervous!"),
            ),
        ),
        ContentPlan(difficulties=(d2a, d2b)),
        (),
        english_help=True,
    )
    assert len(notes2) == 1
    assert notes2[0].marker_end == a2_first.end

    # 3. Ordinary 10-word `lexical_hint` (lowercase, no terminal punct) and `russian_explanation` are NEVER deleted.
    t3 = "Mr. Dursley made drills in a factory, and he was sensible about his business."
    b3 = _block(t3)
    d3_rephrase = _difficulty(
        b3.id, (_anchor(b3, "made drills in a factory"),), difficulty_id="d3-rep"
    )
    d3_lex = _difficulty(b3.id, (_anchor(b3, "drills"),), difficulty_id="d3-lex")
    d3_err_lex = _difficulty(b3.id, (_anchor(b3, "factory"),), difficulty_id="d3-err-lex")
    d3_ru = _difficulty(
        b3.id, (_anchor(b3, "sensible"),), kind="false_friend", difficulty_id="d3-ru"
    )
    plan3 = ContentPlan(difficulties=(d3_rephrase, d3_lex, d3_err_lex, d3_ru))
    rep = _assistance(
        d3_rephrase,
        "Mr. Dursley owned a company that made tools and machines for making round holes in wood, metal, or walls.",
        kind="sentence_rephrase",
    )
    good_lex = _assistance(
        d3_lex,
        "tools or machines that make round holes in wood, metal, or walls",
        kind="lexical_hint",
    )
    # Erroneously full-sentence `lexical_hint` (>=10 words, uppercase start, terminal `.`) with high overlap -> suppressed!
    bad_lex = _assistance(
        d3_err_lex,
        "Mr. Dursley owned a company that made tools and machines for making round holes in wood or walls.",
        kind="lexical_hint",
    )
    ru_expl = _assistance(
        d3_ru,
        "«sensible» значит «разумный», а не «чувствительный».",
        kind="russian_explanation",
    )
    occ_factory = _pron(b3, "factory", "/ˈfæktəri/")
    base3, unmatched3 = collect_block_notes_and_standalone_candidates(
        b3,
        _result(b3, assistances=(rep, good_lex, bad_lex, ru_expl)),
        plan3,
        (occ_factory,),
        english_help=True,
    )
    bodies3 = [n.body[0] for n in base3]
    assert len(base3) == 3
    assert rep.text in bodies3
    assert good_lex.text in bodies3
    assert ru_expl.text in bodies3
    assert bad_lex.text not in bodies3
    # Because `bad_lex` (anchored on 1-word `factory`) was suppressed BEFORE IPA attachment, `factory` is NOT grabbed!
    assert all(n.ipa is None for n in base3)
    assert unmatched3 == (occ_factory,)

    # 4. Different sentences in the same block are NOT deduplicated; `Mr.` is NOT treated as a sentence boundary.
    t4 = "He smiled softly. She smiled softly too."
    b4 = _block(t4)
    d4a = _difficulty(b4.id, (_anchor(b4, "He smiled softly."),), difficulty_id="d4a")
    d4b = _difficulty(b4.id, (_anchor(b4, "She smiled softly too."),), difficulty_id="d4b")
    notes4 = block_notes(
        b4,
        _result(
            b4,
            assistances=(
                _assistance(d4a, "They looked very happy and smiled quietly together."),
                _assistance(d4b, "They looked very happy and smiled quietly together."),
            ),
        ),
        ContentPlan(difficulties=(d4a, d4b)),
        (),
        english_help=True,
    )
    assert len(notes4) == 2

    t5 = "He met Mr. Dursley in the street and shook his hand."
    b5 = _block(t5)
    d5a = _difficulty(b5.id, (_anchor(b5, "He met"),), difficulty_id="d5a")
    d5b = _difficulty(b5.id, (_anchor(b5, "shook his hand"),), difficulty_id="d5b")
    notes5 = block_notes(
        b5,
        _result(
            b5,
            assistances=(
                _assistance(d5a, "He met the man on the street and greeted him warmly."),
                _assistance(d5b, "He met the man on the street and greeted him warmly!"),
            ),
        ),
        ContentPlan(difficulties=(d5a, d5b)),
        (),
        english_help=True,
    )
    assert len(notes5) == 1


def test_language_note_ipa_merges_only_for_exact_single_word() -> None:
    """Single-word `LanguageNote` merges matching IPA; multi-word notes (`sherbet lemon`, `hadn’t the heart`) keep IPA separate."""
    # 1. Single-word LanguageNote merges exact word IPA, never out-of-span IPA.
    text = "Fancy seeing you near the cauldron!"
    block = _block(text)
    ln_single = LanguageNote("n-fancy", block.id, "Fancy", "Надо же!")
    occ_fancy = _pron(block, "Fancy", "/ˈfænsi/")
    occ_cauldron = _pron(block, "cauldron", "/ˈkɔːldrən/")
    base, unmatched = collect_block_notes_and_standalone_candidates(
        block, _result(block, notes=(ln_single,)), None, (occ_fancy, occ_cauldron)
    )
    assert len(base) == 1
    assert base[0].origin == "language_note"
    assert base[0].ipa == "/ˈfænsi/"
    assert base[0].ipa_form == "Fancy"
    assert unmatched == (occ_cauldron,)

    # 2. Multi-word LanguageNote (`sherbet lemon`) never glues `sherbet /ˈʃɜːbɪt/` into the note header.
    text_sl = "Would you care for a sherbet lemon?"
    block_sl = _block(text_sl)
    ln_sl = LanguageNote(
        "n-sherbet",
        block_sl.id,
        "sherbet lemon",
        "В Великобритании так называют лимонный леденец с шипучкой внутри.",
    )
    occ_sherbet = _pron(block_sl, "sherbet", "/ˈʃɜːbɪt/")
    base_sl, unmatched_sl = collect_block_notes_and_standalone_candidates(
        block_sl, _result(block_sl, notes=(ln_sl,)), None, (occ_sherbet,)
    )
    assert len(base_sl) == 1
    assert base_sl[0].ipa is None
    assert base_sl[0].ipa_form is None
    assert unmatched_sl == (occ_sherbet,)

    # 3. Multi-word grammar LanguageNote (`didn’t have the heart`) never glues `heart /hɑːt/` even at marker_end.
    text_heart = "He didn’t have the heart to wake him."
    block_heart = _block(text_heart)
    ln_heart = LanguageNote(
        "n-heart",
        block_heart.id,
        "didn’t have the heart",
        "Идиома: «не хватило духу / рука не поднялась».",
    )
    occ_heart = _pron(block_heart, "heart", "/hɑːt/")
    base_heart, unmatched_heart = collect_block_notes_and_standalone_candidates(
        block_heart, _result(block_heart, notes=(ln_heart,)), None, (occ_heart,)
    )
    assert len(base_heart) == 1
    assert base_heart[0].ipa is None
    assert base_heart[0].ipa_form is None
    assert unmatched_heart == (occ_heart,)
