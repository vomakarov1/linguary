"""Comprehensive regression tests for MR Q3: UK IPA accuracy, A2 attached filtering,
long-chapter scaling, glossary-hint enrichment (`apothecary’s`), `TERM`/`FICTIONAL_CONCEPT`
Guard 2 & `-s` plural matching (`Knuts`), and legend `mysterious` variant sync."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import zipfile

from lxml import etree  # ty: ignore[missing-module-member]
import pytest

from linguary.adapters.epub.book_pages import legend_document
from linguary.adapters.epub.writer import EpubExportWriter, EpubWriteRequest
from linguary.adapters.pronunciation.source import IpaDictPronunciationSource
from linguary.application.block_processing import (
    TranslationCall,
    _glossary_allowed_term_keys,
)
from linguary.application.layout.book import (
    _OPAQUE_A1_IPA_EXCEPTIONS,
    LayoutInputs,
    build_book_layout,
    standalone_ipa_limit_for_section,
)
from linguary.application.llm_dto import (
    PronunciationAnchorResponse,
    PronunciationCandidateResponse,
    PronunciationContextResponse,
)
from linguary.application.ports.pronunciation import SourceLookupResult
from linguary.application.pronunciation_projection import project_pronunciations
from linguary.application.validators.pronunciation import (
    PronunciationSelection,
    is_complete_pronunciation_form,
    match_glossary_pronunciations,
    preserve_unavailable,
    resolve_pronunciation_anchor,
    verify_candidates,
)
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookMetadata,
    CanonicalDocument,
    ConceptType,
    DocumentBlock,
    DocumentSection,
    GlossaryHint,
    GlossarySnapshot,
    GlossarySnapshotEntry,
    SourceReference,
    TermStatus,
)
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.errors import DomainError
from linguary.domain.pronunciation import (
    GLOSSARY_PRONUNCIATION_ATTRIBUTION,
    GLOSSARY_PRONUNCIATION_SOURCE_ID,
    GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
    PronunciationAssistance,
    PronunciationEvidence,
)
from linguary.domain.pronunciation_normalize import (
    ipa_sanity_issues,
    normalize_display_ipa,
    phonetic_difficulty_score,
    validate_learner_ipa,
)

DOCUMENT_ID = "book-mr-q3"


def _block(section_id: str, order: int, text: str) -> DocumentBlock:
    return DocumentBlock.create(
        document_id=DOCUMENT_ID,
        section_id=section_id,
        type=BlockType.PARAGRAPH,
        order=order,
        text=text,
        source_reference=SourceReference(f"{section_id}.xhtml", f"/body/p[{order + 1}]"),
    )


def _section(section_id: str, order: int, title: str, blocks: tuple[DocumentBlock, ...]) -> DocumentSection:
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
        metadata=BookMetadata(title="MR Q3 Synthetic Book", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=sections,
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


def _v2_cand(block_id: str, quote: str) -> PronunciationCandidateResponse:
    return PronunciationCandidateResponse(
        anchor=PronunciationAnchorResponse(block_id=block_id, quote=quote),
        form=quote,
        context=PronunciationContextResponse(None, None, None, is_proper_name=False),
        selection_reason="unpredictable_spelling",
    )


class _DummyUow:
    def __init__(self, stored: dict[str, BlockProcessingResult] | None = None) -> None:
        self._stored = stored or {}

    def transaction(self):
        stored = self._stored

        class _ResultsRepo:
            def get(self, _run_id: str, block_id: str):
                return stored.get(block_id)

            def list_for_run(self, _run_id: str):
                return tuple(stored.values())

        class _Tx:
            results = _ResultsRepo()

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        return _Tx()


# ---------------------------------------------------------------------------
# 1. UK `-ing` hard `/ɡ/` (`ɪŋɡ$` -> `ɪŋ`) & `uk_ing_hard_g` sanity check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_ipa", "variant", "form", "expected"),
    [
        ("/ˈdɛfənɪŋɡ/", "uk", None, "/ˈdɛfənɪŋ/"),
        ("/ˈdɛfənɪŋɡ/", "uk", "deafening", "/ˈdɛfənɪŋ/"),
        ("/kɪŋɡ/", "uk", None, "/kɪŋ/"),
        ("/kɪŋɡ/", "uk", "king", "/kɪŋ/"),
        ("/ˈbɑːkɪŋɡ/", "uk", "Barking", "/ˈbɑːkɪŋ/"),
        ("/ˈkæŋɡəlɪŋɡ/", "uk", "kangling", "/ˈkæŋɡəlɪŋ/"),
        ("/ˈwiːkˈlɪŋɡ/", "uk", "weakling", "/ˈwiːkˈlɪŋ/"),
        # Non-final ŋɡ and US variant must remain intact (monosyllabic stress mark stripped).
        ("/ˈfɪŋɡə/", "uk", "finger", "/ˈfɪŋɡə/"),
        ("/ˌænəˈmeɪtɪŋɡ/", "us", "animating", "/ˌænəˈmeɪtɪŋɡ/"),
        ("/ˈlɪŋɡ/", "us", "lingg", "/lɪŋɡ/"),
    ],
)
def test_uk_ing_hard_g_normalization_and_us_preservation(
    raw_ipa: str, variant: str, form: str | None, expected: str
) -> None:
    normalized = normalize_display_ipa(raw_ipa, variant=variant, form=form)
    assert normalized == expected
    if variant == "uk":
        assert "uk_ing_hard_g" not in ipa_sanity_issues(normalized, variant="uk")


def test_uk_ing_hard_g_sanity_issue_and_validator() -> None:
    assert "uk_ing_hard_g" in ipa_sanity_issues("/ˈdɛfənɪŋɡ/", variant="uk")
    assert "uk_ing_hard_g" in ipa_sanity_issues("/kɪŋɡ/", variant="uk")
    assert "uk_ing_hard_g" not in ipa_sanity_issues("/ˈfɪŋɡə/", variant="uk")
    assert "uk_ing_hard_g" not in ipa_sanity_issues("/kɪŋɡ/", variant="us")
    assert "uk_ing_hard_g" not in ipa_sanity_issues("/ˈdɛfənɪŋ/", variant="uk")
    with pytest.raises(DomainError):
        validate_learner_ipa("/kɪŋɡ/", variant="uk")


# ---------------------------------------------------------------------------
# 2 & 3. A2 glossary-attached IPA filtering, `au`/`ew` scoring & stoplist cleanup
# ---------------------------------------------------------------------------


def test_au_ew_opaque_spelling_and_opaque_a1_stoplist_cleanup() -> None:
    assert phonetic_difficulty_score("cauldron", "/ˈkɔːldrən/") == 3
    assert phonetic_difficulty_score("pewter", "/ˈpjuːtə/") == 3
    assert phonetic_difficulty_score("brew", "/bruː/") == 3
    assert phonetic_difficulty_score("sew", "/səʊ/") == 0
    assert phonetic_difficulty_score("desk", "/dɛsk/") == 0

    for removed in ("bought", "brought", "caught", "knee", "answer", "listen"):
        assert removed not in _OPAQUE_A1_IPA_EXCEPTIONS
    for kept in ("laugh", "clothes", "island", "taught", "knife", "knock"):
        assert kept in _OPAQUE_A1_IPA_EXCEPTIONS


def test_a2_attached_hint_ipa_filtering_and_non_a2_preservation() -> None:
    b_a1 = _block("c1", 0, "That great huge laugh cost what she bought.")
    b_a2 = _block("c1", 1, "She checked the post, mirror, daydress, and bronze bowl.")
    b_tr_src = _block("c1", 2, "The post arrived at the apothecary’s.")
    b_tr_later = _block("c1", 3, "He read the post near the apothecary.")

    gl_post = PronunciationAssistance(
        SourceAnchor(b_a2.id, b_a2.text.index("post"), b_a2.text.index("post") + 4, "post"),
        "post",
        "pəʊst",
        "uk",
        "ph-gl-post",
        PronunciationEvidence(
            GLOSSARY_PRONUNCIATION_SOURCE_ID,
            GLOSSARY_PRONUNCIATION_SOURCE_VERSION,
            "glossary:post:uk",
            None,
            None,
            "post",
            "pəʊst",
            GLOSSARY_PRONUNCIATION_ATTRIBUTION,
            kind="glossary_approved",
        ),
    )

    results = {
        b_a1.id: BlockProcessingResult(
            b_a1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("great", "огромный", "Здесь: внушительный."),
                GlossaryHint("huge", "огромный", "Очень большой."),
                GlossaryHint("laugh", "смех", "Громкий смех."),
                GlossaryHint("bought", "купила", "Прошедшее время buy."),
            ),
            pronunciation_assistances=(
                _pron(b_a1, "great", "ɡreɪt", "p-great"),
                _pron(b_a1, "huge", "hjuːdʒ", "p-huge"),
                _pron(b_a1, "laugh", "lɑːf", "p-laugh"),
                _pron(b_a1, "bought", "bɔːt", "p-bought"),
            ),
        ),
        b_a2.id: BlockProcessingResult(
            b_a2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("post", "почта"),
                GlossaryHint("mirror", "зеркало"),
                GlossaryHint("daydress", "повседневное платье"),
                GlossaryHint("bronze", "бронзовый"),
            ),
            pronunciation_assistances=(
                _pron(b_a2, "post", "pəʊst", "p-post"),
                _pron(b_a2, "mirror", "ˈmɪrə", "p-mirror"),
                _pron(b_a2, "daydress", "ˈdeɪdrɛs", "p-daydress"),
                _pron(b_a2, "bronze", "brɒnz", "p-bronze"),
            ),
        ),
        b_tr_src.id: BlockProcessingResult(
            b_tr_src.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("post", "почта"),
                GlossaryHint("apothecary’s", "аптекаря"),
            ),
        ),
        b_tr_later.id: BlockProcessingResult(
            b_tr_later.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pron(b_tr_later, "post", "pəʊst", "p-post-later"),
                _pron(b_tr_later, "apothecary", "əˈpɒθəkəri", "p-apoth-later"),
            ),
        ),
    }
    doc = _document((_section("c1", 0, "Chapter 1", (b_a1, b_a2, b_tr_src, b_tr_later)),))

    a2_layout = build_book_layout(LayoutInputs(doc, results, (), (), reader_level="a2"))

    def _by_term(layout, blk_id: str) -> dict[str, tuple[str | None, str | None, bool]]:
        return {
            item.note.term: (item.note.ipa, item.note.ipa_form, item.note.is_standalone_ipa)
            for unit in layout.chapters["c1"].units[blk_id]
            for item in unit.notes
            if item.note.term is not None
        }

    # Under A2: `great`, `huge`, `bought` (trivial A1 / removed exception) and `post` (core A2 score=0) drop attached IPA
    # without leaking standalone IPA; `laugh` (opaque A1 exception), `mirror` (score=2), `daydress` and `bronze` (non-A2) keep IPA.
    b_a1_notes = _by_term(a2_layout, b_a1.id)
    assert "laugh" in b_a1_notes and b_a1_notes["laugh"] == ("/lɑːf/", None, False)
    for dropped_term in ("great", "huge", "bought"):
        if dropped_term in b_a1_notes:
            assert b_a1_notes[dropped_term][0] is None
            assert b_a1_notes[dropped_term][2] is False

    b_a2_notes = _by_term(a2_layout, b_a2.id)
    assert b_a2_notes["post"] == (None, None, False)
    assert b_a2_notes["mirror"] == ("/ˈmɪrə/", None, False)
    assert b_a2_notes["daydress"] == ("/ˈdeɪdrɛs/", None, False)
    assert b_a2_notes["bronze"] == ("/brɒnz/", None, False)

    # Chapter transfer under A2 skips `post`, while transferring `apothecary` onto `apothecary’s`.
    b_tr_src_notes = _by_term(a2_layout, b_tr_src.id)
    assert b_tr_src_notes["apothecary’s"] == ("/əˈpɒθəkəri/", "apothecary", False)
    assert "post" not in b_tr_src_notes or b_tr_src_notes["post"][0] is None

    # Explicit user-approved glossary IPA (`glossary_approved`) still attaches even on `post` under A2.
    gl_results = dict(results)
    gl_results[b_a2.id] = replace(
        results[b_a2.id],
        pronunciation_assistances=(gl_post, *results[b_a2.id].pronunciation_assistances[1:]),
    )
    a2_gl_layout = build_book_layout(LayoutInputs(doc, gl_results, (), (), reader_level="a2"))
    assert _by_term(a2_gl_layout, b_a2.id)["post"] == ("/pəʊst/", None, False)

    # Non-A2 (`reader_level=None` and `reader_level="b1"`) preserves attached IPA on `great` and `post`.
    for level in (None, "b1"):
        non_a2_layout = build_book_layout(LayoutInputs(doc, results, (), (), reader_level=level))
        assert _by_term(non_a2_layout, b_a1.id)["great"] == ("/ɡreɪt/", None, False)
        assert _by_term(non_a2_layout, b_a2.id)["post"] == ("/pəʊst/", None, False)


# ---------------------------------------------------------------------------
# 4. Long-chapter standalone IPA scaling (> 3,500 words -> up to 24)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word_count", "expected_limit"),
    [
        (0, 0),
        (200, 2),
        (1_800, 10),
        (2_700, 15),
        (3_500, 15),
        (3_501, 15),
        (3_849, 15),
        (3_850, 16),
        (4_200, 17),
        (6_600, 23),
        (6_650, 24),
        (10_000, 24),
    ],
)
def test_standalone_ipa_limit_scaling_boundaries(word_count: int, expected_limit: int) -> None:
    assert standalone_ipa_limit_for_section(word_count) == expected_limit


def test_long_chapter_standalone_ipa_selects_up_to_24_while_3500_stays_15() -> None:
    words = [f"quux{chr(ord('a') + idx)}ough" for idx in range(26)]

    def _run(pad_per_block: int) -> int:
        pad = " " + " ".join(["calmly"] * pad_per_block)
        blocks = tuple(_block("ch", idx, f"Rare {word} appeared{pad}.") for idx, word in enumerate(words))
        results = {
            blk.id: BlockProcessingResult(
                blk.id,
                BlockTreatment.READ_AS_IS,
                pronunciation_assistances=(_pron(blk, word, "kəˈnɜːl", f"p-{idx}"),),
            )
            for idx, (blk, word) in enumerate(zip(blocks, words, strict=True))
        }
        doc = _document((_section("ch", 0, "Chapter 1", blocks),))
        layout = build_book_layout(LayoutInputs(doc, results, (), (), reader_level="a2"))
        return sum(
            1
            for grouped in layout.chapters["ch"].units.values()
            for unit in grouped
            for item in unit.notes
            if item.note.is_standalone_ipa
        )

    # 26 * ~133 words = ~3,458 words <= 3,500 -> capped at 15.
    assert _run(130) == 15
    # 26 * ~263 words = ~6,838 words >= 6,650 -> scales to 24.
    assert _run(260) == 24


# ---------------------------------------------------------------------------
# 5. Possessive base span (`apothecary’s`), hint enrichment, Guard 2 (`Knuts`) & `-s` plural
# ---------------------------------------------------------------------------


def test_complete_form_and_anchor_resolution_for_terminal_possessive_only() -> None:
    for apostrophe in ("'", "’", "‘", "ʼ"):
        text = f"At the apothecary{apostrophe}s door."
        start = text.index("apothecary")
        assert is_complete_pronunciation_form(text, start, start + len("apothecary")) is True
    assert is_complete_pronunciation_form("APOTHECARY'S", 0, 10) is True

    # Non-possessive apostrophes/hyphens/suffixes stay rejected.
    for text, start, end in (
        ("zorp't", 0, 4),
        ("read'only", 0, 4),
        ("zorps", 0, 4),
        ("azorp", 1, 5),
        ("zorp\u0301", 0, 4),
        ("a-zorp", 2, 6),
        ("zorp's's", 0, 4),
        ("zorp'st", 0, 4),
        ("zorp's-hat", 0, 4),
        ("azorp's", 1, 5),
    ):
        assert is_complete_pronunciation_form(text, start, end) is False, (text, start, end)

    # Case-insensitive fallback anchor resolution finds capitalized base before terminal possessive.
    anchor = resolve_pronunciation_anchor(
        PronunciationAnchorResponse(block_id="b1", quote="apothecary"),
        {"b1": "Apothecary’s shelves were full."},
    )
    assert anchor == SourceAnchor("b1", 0, 10, "Apothecary")


@pytest.mark.asyncio
async def test_resolve_pronunciation_anchor_prefers_whole_word_over_possessive_prefix_and_blocks_overlap() -> None:
    """Whole-word spans take priority over `'s`-prefixes and `used_spans` blocks overlapping spans."""
    text_both = "The colonel's coat was torn. He saw the colonel."
    anchor = resolve_pronunciation_anchor(
        PronunciationAnchorResponse(block_id="b1", quote="colonel"),
        {"b1": text_both},
    )
    assert anchor == SourceAnchor("b1", 40, 47, "colonel")

    # Single possessive word: `word's` + `word` in either order must never produce overlapping anchors.
    single_text = "The butcher's knife was sharp."
    used_forward: set[tuple[str, int, int]] = set()
    first_poss = resolve_pronunciation_anchor(
        PronunciationAnchorResponse(block_id="b1", quote="butcher's"),
        {"b1": single_text},
        used_spans=used_forward,
    )
    assert first_poss == SourceAnchor("b1", 4, 13, "butcher's")
    with pytest.raises(DomainError):
        resolve_pronunciation_anchor(
            PronunciationAnchorResponse(block_id="b1", quote="butcher"),
            {"b1": single_text},
            used_spans=used_forward,
        )

    used_reverse: set[tuple[str, int, int]] = set()
    first_base = resolve_pronunciation_anchor(
        PronunciationAnchorResponse(block_id="b1", quote="butcher"),
        {"b1": single_text},
        used_spans=used_reverse,
    )
    assert first_base == SourceAnchor("b1", 4, 11, "butcher")
    with pytest.raises(DomainError):
        resolve_pronunciation_anchor(
            PronunciationAnchorResponse(block_id="b1", quote="butcher's"),
            {"b1": single_text},
            used_spans=used_reverse,
        )

    # Real UK dictionary (`women's` + `women`): single word rejects overlap; two words bind cleanly.
    source = IpaDictPronunciationSource()
    sel_single = await verify_candidates(
        [_v2_cand("b1", "women's"), _v2_cand("b1", "women")],
        source=source,
        texts={"b1": "The women's hall was quiet."},
        variant="uk",
        scope_id="run-overlap",
    )
    assert [(item.anchor.start, item.anchor.end, item.anchor.quote) for item in sel_single.accepted] == [
        (4, 11, "women's"),
    ]
    assert [(skip.candidate.anchor.quote, skip.reason) for skip in sel_single.skipped] == [
        ("women", "invalid_anchor"),
    ]

    two_words_text = "The women's hall held many women."
    sel_two_forward = await verify_candidates(
        [_v2_cand("b1", "women's"), _v2_cand("b1", "women")],
        source=source,
        texts={"b1": two_words_text},
        variant="uk",
        scope_id="run-overlap",
    )
    assert [(item.anchor.start, item.anchor.end, item.anchor.quote) for item in sel_two_forward.accepted] == [
        (4, 11, "women's"),
        (27, 32, "women"),
    ]
    assert sel_two_forward.skipped == ()

    sel_two_reverse = await verify_candidates(
        [_v2_cand("b1", "women"), _v2_cand("b1", "women's")],
        source=source,
        texts={"b1": two_words_text},
        variant="uk",
        scope_id="run-overlap",
    )
    assert sorted(
        (item.anchor.start, item.anchor.end, item.anchor.quote) for item in sel_two_reverse.accepted
    ) == [
        (4, 11, "women's"),
        (27, 32, "women"),
    ]
    assert sel_two_reverse.skipped == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["unavailable_status", "exception"])
async def test_with_pronunciations_preserves_enriched_hint_on_targeted_source_failure(
    failure_mode: str,
) -> None:
    """Merging `hint_selection.unavailable_anchors` lets `preserve_unavailable` keep previously
    enriched hint IPA when `source.lookup` fails transiently only for that hint on regeneration."""
    real_source = IpaDictPronunciationSource()
    b1 = _block("ch1", 0, "The colonel visited the apothecary’s.")
    apoth_found = await real_source.lookup("apothecary", "uk")
    assert apoth_found.status == "found"
    apoth_entry = apoth_found.entries[0]
    apoth_start = b1.text.index("apothecary")
    previous_apoth = PronunciationAssistance(
        SourceAnchor(b1.id, apoth_start, apoth_start + len("apothecary"), "apothecary"),
        apoth_entry.form,
        apoth_entry.ipa,
        "uk",
        "ph-prev-apoth",
        apoth_entry.evidence,
    )
    stored_result = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint("apothecary’s", "аптекаря"),),
        pronunciation_assistances=(previous_apoth,),
    )

    class _TargetedFlakySource:
        configured = True

        async def lookup(self, form: str, variant: str) -> SourceLookupResult:
            if form.casefold() == "apothecary":
                if failure_mode == "exception":
                    raise TimeoutError("transient hint lookup outage")
                return SourceLookupResult.unavailable("transient hint lookup outage")
            return await real_source.lookup(form, variant)

    call = TranslationCall(
        unit_of_work=_DummyUow({b1.id: stored_result}),  # type: ignore[arg-type]
        llm_client=None,  # type: ignore[arg-type]
        retry_policy=None,  # type: ignore[arg-type]
        validator=None,  # type: ignore[arg-type]
        sleep=None,  # type: ignore[arg-type]
        pronunciation_source=_TargetedFlakySource(),  # type: ignore[arg-type]
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )
    context = SimpleNamespace(request=SimpleNamespace(pronunciation_candidates_version=2))
    unit = SimpleNamespace(items=(SimpleNamespace(block=b1),))
    mapped = SimpleNamespace(pronunciation_candidates=(_v2_cand(b1.id, "colonel"),))
    regenerated = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint("apothecary’s", "аптекаря"),),
    )

    results, _skips, reason = await call._with_pronunciations(
        context,
        mapped,
        (regenerated,),
        unit=unit,
        run_id="run-regen",
        glossary=None,
    )
    assert reason is None
    updated, = results
    assert [(item.form, item.anchor.quote, item.ipa) for item in updated.pronunciation_assistances] == [
        ("colonel", "colonel", "ˈkɜːnəl"),
        ("apothecary", "apothecary", "əˈpɒθəkəri"),
    ]


@pytest.mark.asyncio
async def test_glossary_hint_auto_enrichment_end_to_end_through_layout_and_epub(
    tmp_path: Path,
) -> None:
    """End-to-end: `apothecary’s` enriches via `verify_candidates` (`score >= 4`),
    survives `preserve_unavailable` & projection, attaches to gloss in layout and EPUB,
    while `cauldron` (`score=3`), homograph `row`, phantom hints, and multi-word hints are filtered."""
    source = IpaDictPronunciationSource()
    b1 = _block(
        "ch1",
        0,
        "They visited the apothecary’s to buy a mysterious cauldron, five Knuts, and stood in a row.",
    )
    glossary = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Knut",
                translation="кнат",
                type=ConceptType.FICTIONAL_CONCEPT,
                status=TermStatus.APPROVED,
                pronunciation_ipa=None,
            ),
        )
    )
    call = TranslationCall(
        unit_of_work=_DummyUow(),  # type: ignore[arg-type]
        llm_client=None,  # type: ignore[arg-type]
        retry_policy=None,  # type: ignore[arg-type]
        validator=None,  # type: ignore[arg-type]
        sleep=None,  # type: ignore[arg-type]
        pronunciation_source=source,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )
    context = SimpleNamespace(request=SimpleNamespace(pronunciation_candidates_version=2))
    unit = SimpleNamespace(items=(SimpleNamespace(block=b1),))
    # LLM supplies `mysterious` (score=2, must survive!), `Knuts` (approved TERM/FICTIONAL_CONCEPT,
    # must pass Guard 2!), and misses `apothecary’s` (emits unfound possessive `apothecary’s`).
    mapped = SimpleNamespace(
        pronunciation_candidates=(
            _v2_cand(b1.id, "mysterious"),
            _v2_cand(b1.id, "Knuts"),
            _v2_cand(b1.id, "apothecary’s"),
        )
    )
    raw_result = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(
            GlossaryHint("apothecary’s", "аптекаря"),
            GlossaryHint("cauldron", "котёл"),
            GlossaryHint("row", "ряд"),
            GlossaryHint("phantomword", "фантом"),
            GlossaryHint("five Knuts", "пять кнатов"),
        ),
    )

    enriched_results, _skips, reason = await call._with_pronunciations(
        context,
        mapped,
        (raw_result,),
        unit=unit,
        run_id="run-q3",
        glossary=glossary,
    )
    assert reason is None
    enriched, = enriched_results
    by_form = {item.form: item for item in enriched.pronunciation_assistances}
    assert set(by_form) == {"apothecary", "mysterious", "knuts"}
    assert by_form["apothecary"].anchor.quote == "apothecary"
    assert by_form["apothecary"].ipa == "əˈpɒθəkəri"
    assert by_form["knuts"].anchor.quote == "Knuts"
    assert by_form["knuts"].ipa == "kəˈnʌts"
    # LLM's `mysterious` (score=2) is NOT dropped by hint enrichment's `>= 4` threshold.
    assert by_form["mysterious"].anchor.quote == "mysterious"

    # Survives `preserve_unavailable` during transient source outage.
    preserved = preserve_unavailable(
        PronunciationSelection(unavailable=True),
        enriched.pronunciation_assistances,
        texts={b1.id: b1.text},
        variant="uk",
    )
    assert {item.form for item in preserved} == {"apothecary", "mysterious", "knuts"}

    # Survives `project_pronunciations` -> `build_book_layout` -> `EpubExportWriter`.
    projected = project_pronunciations((b1,), {b1.id: enriched})
    assert {(p.quote, p.ipa) for p in projected} == {
        ("apothecary", "/əˈpɒθəkəri/"),
        ("mysterious", "/mɪˈstɪəriəs/"),
        ("Knuts", "/kəˈnʌts/"),
    }

    doc = _document((_section("ch1", 0, "Chapter 1", (b1,)),))
    layout = build_book_layout(
        LayoutInputs(doc, {b1.id: enriched}, (), (), reader_level="a2")
    )
    apoth_note = next(
        item.note
        for unit_obj in layout.chapters["ch1"].units[b1.id]
        for item in unit_obj.notes
        if item.note.term == "apothecary’s"
    )
    assert apoth_note.ipa == "/əˈpɒθəkəri/"
    assert apoth_note.ipa_form == "apothecary"
    assert apoth_note.is_standalone_ipa is False

    epub_path = tmp_path / "mr-q3-apothecary.epub"
    EpubExportWriter().write(
        EpubWriteRequest(
            document=doc,
            target_path=str(epub_path),
            block_results={b1.id: enriched},
            layout=layout,
        )
    )
    with zipfile.ZipFile(epub_path) as zf:
        ch_name = next(name for name in zf.namelist() if name.endswith("ch1.xhtml"))
        ch_text = "".join(etree.fromstring(zf.read(ch_name)).itertext())
        legend_name = next(name for name in zf.namelist() if name.endswith("legend.xhtml"))
        legend_text = "".join(etree.fromstring(zf.read(legend_name)).itertext())
    assert "apothecary’s (apothecary /əˈpɒθəkəri/)" in ch_text
    assert "mysterious /mɪˈstɪəriəs/" in legend_text


@pytest.mark.asyncio
async def test_guard2_allows_approved_term_and_fictional_concept_singular_and_plural() -> None:
    source = IpaDictPronunciationSource()
    texts = {
        "b1": "He paid five Knuts and one Knut at the Leaky Cauldron.",
    }
    glossary = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Knut",
                translation="кнат",
                type=ConceptType.FICTIONAL_CONCEPT,
                status=TermStatus.APPROVED,
            ),
            GlossarySnapshotEntry(
                source_text="Leaky Cauldron",
                translation="Дырявый котёл",
                type=ConceptType.PLACE,
                status=TermStatus.APPROVED,
            ),
            GlossarySnapshotEntry(
                source_text="DraftTerm",
                translation="черновик",
                type=ConceptType.TERM,
                status=TermStatus.SUGGESTED,
            ),
        )
    )
    allowed_terms = _glossary_allowed_term_keys(glossary)
    assert allowed_terms == frozenset({"knut"})

    accepted_sel = await verify_candidates(
        [_v2_cand("b1", "Knuts"), _v2_cand("b1", "Knut"), _v2_cand("b1", "Cauldron")],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-knuts",
        proper_name_phrases={"leaky cauldron"},
        allowed_term_keys=allowed_terms,
    )
    assert [(item.anchor.quote, item.form, item.ipa) for item in accepted_sel.accepted] == [
        ("Knuts", "knuts", "kəˈnʌts"),
        ("Knut", "knut", "kəˈnʌt"),
    ]
    assert [(skip.candidate.anchor.quote, skip.reason) for skip in accepted_sel.skipped] == [
        ("Cauldron", "proper_name"),
    ]

    # Without `allowed_term_keys`, mid-sentence capitalized `Knuts`/`Knut` are still blocked by Guard 2.
    blocked_sel = await verify_candidates(
        [_v2_cand("b1", "Knuts"), _v2_cand("b1", "Knut")],
        source=source,
        texts=texts,
        variant="uk",
        scope_id="run-knuts",
    )
    assert blocked_sel.accepted == ()
    assert [skip.reason for skip in blocked_sel.skipped] == ["proper_name", "proper_name"]


def test_match_glossary_pronunciations_supports_regular_s_plural_for_terms_only() -> None:
    snapshot = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Knut",
                translation="кнат",
                type=ConceptType.FICTIONAL_CONCEPT,
                status=TermStatus.APPROVED,
                pronunciation_ipa="/kəˈnʌt/",
            ),
            GlossarySnapshotEntry(
                source_text="Galleon",
                translation="галлеон",
                type=ConceptType.FICTIONAL_CONCEPT,
                status=TermStatus.LOCKED,
                pronunciation_ipa="/ˈɡæliən/",
            ),
            GlossarySnapshotEntry(
                source_text="Mage",
                translation="маг",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
                pronunciation_ipa="/meɪdʒ/",
            ),
            GlossarySnapshotEntry(
                source_text="McGonagall",
                translation="Макгонагалл",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
                pronunciation_ipa="/məˈɡɒnəɡəl/",
            ),
        )
    )
    texts = {
        "b1": "Five Knuts, two Galleons, three Mages, and one Knut — not McGonagalls.",
    }
    matched = match_glossary_pronunciations(
        snapshot, texts=texts, variant="uk", scope_id="run-pl"
    )
    assert [(item.anchor.quote, item.form, item.ipa) for item in matched] == [
        ("Knuts", "Knuts", "kəˈnʌts"),
        ("Galleons", "Galleons", "ˈɡæliənz"),
        ("Mages", "Mages", "meɪdʒɪz"),
        ("Knut", "Knut", "kəˈnʌt"),
    ]


# ---------------------------------------------------------------------------
# 6. Legend `mysterious` IPA variant sync (UK vs US vs empty `ipa_variants=()`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("english_help,has_translation", [(False, True), (True, False)])
@pytest.mark.parametrize(
    ("ipa_variants", "expected_ipa"),
    [
        (frozenset({"uk"}), "mysterious /mɪˈstɪəriəs/"),
        (frozenset({"us"}), "mysterious /mɪˈstɪərɪəs/"),
        ((), "mysterious /mɪˈstɪərɪəs/"),
        (frozenset(), "mysterious /mɪˈstɪərɪəs/"),
    ],
)
def test_legend_document_mysterious_ipa_matches_variant_and_empty_fallback(
    english_help: bool,
    has_translation: bool,
    ipa_variants,
    expected_ipa: str,
) -> None:
    doc = legend_document(
        ("Строка памятки.",),
        language="ru",
        stylesheet="../linguary.css",
        source_language="en",
        include_example=True,
        english_help=english_help,
        has_translation=has_translation,
        has_standalone_ipa=True,
        ipa_variants=ipa_variants,
    )
    ipa_groups = [
        el
        for el in doc.iter()
        if el.tag.endswith("}li") and "lg-ipa-group" in (el.get("class") or "").split()
    ]
    assert len(ipa_groups) == 1
    expected_text = expected_ipa if english_help else f"{expected_ipa} — таинственный"
    assert "".join(ipa_groups[0].itertext()) == expected_text


# ---------------------------------------------------------------------------
# 7. MR Q1: deterministic opaque P-name backfill, failure isolation, cognates,
#    Surrey case preservation, wa/qua scoring, and standalone derivative cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["unavailable_status", "exception"])
async def test_mr_q1_backfill_opaque_p_names_and_isolate_transient_failures(
    failure_mode: str,
) -> None:
    """Backfills strictly opaque dictionary `P`-names (`Hermione`, `Seamus`, `Edinburgh`),
    skips transparent `P`-names, `P_HOMO`, and common words (`wand`/`knees`), and isolates
    transient backfill failures without poisoning `selection.unavailable`."""
    real_source = IpaDictPronunciationSource()
    b1 = _block(
        "ch1",
        0,
        "Hermione’s friend Seamus visited Edinburgh while Vernon walked to London with Minerva, Elizabeth, and Charlotte holding a wand on his knees.",
    )
    call = TranslationCall(
        unit_of_work=_DummyUow(),  # type: ignore[arg-type]
        llm_client=None,  # type: ignore[arg-type]
        retry_policy=None,  # type: ignore[arg-type]
        validator=None,  # type: ignore[arg-type]
        sleep=None,  # type: ignore[arg-type]
        pronunciation_source=real_source,
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )
    context = SimpleNamespace(request=SimpleNamespace(pronunciation_candidates_version=2))
    unit = SimpleNamespace(items=(SimpleNamespace(block=b1),))
    mapped = SimpleNamespace(pronunciation_candidates=())
    raw = BlockProcessingResult(block_id=b1.id, treatment=BlockTreatment.READ_AS_IS)

    results, _skips, reason = await call._with_pronunciations(
        context, mapped, (raw,), unit=unit, run_id="run-mr-q1", glossary=None
    )
    assert reason is None
    updated, = results
    assert [
        (item.form, item.anchor.quote, item.ipa, item.evidence.part_of_speech)
        for item in updated.pronunciation_assistances
    ] == [
        ("Hermione", "Hermione", "həˈmaɪəni", "proper_noun"),
        ("Seamus", "Seamus", "ˈʃeɪməs", "proper_noun"),
        ("Edinburgh", "Edinburgh", "ˈɛdɪnbrə", "proper_noun"),
    ]

    # Now verify backfill outage isolation: Hermione lookup fails, colonel succeeds,
    # previously stored Hermione is preserved via unavailable_anchors while stale wand clears.
    b2 = _block("ch1", 1, "The colonel spoke to Hermione about a wand.")
    herm_found = await real_source.lookup("Hermione", "uk")
    wand_found = await real_source.lookup("wand", "uk")
    assert herm_found.status == "found" and wand_found.status == "found"
    herm_start = b2.text.index("Hermione")
    wand_start = b2.text.index("wand")
    prev_herm = PronunciationAssistance(
        SourceAnchor(b2.id, herm_start, herm_start + len("Hermione"), "Hermione"),
        "Hermione", herm_found.entries[0].ipa, "uk", "ph-prev-herm", herm_found.entries[0].evidence,
    )
    prev_wand = PronunciationAssistance(
        SourceAnchor(b2.id, wand_start, wand_start + len("wand"), "wand"),
        "wand", wand_found.entries[0].ipa, "uk", "ph-prev-wand", wand_found.entries[0].evidence,
    )
    stored_b2 = BlockProcessingResult(
        block_id=b2.id,
        treatment=BlockTreatment.READ_AS_IS,
        pronunciation_assistances=(prev_herm, prev_wand),
    )

    class _FlakyProperSource:
        configured = True

        async def lookup(self, form: str, variant: str) -> SourceLookupResult:
            if form == "Hermione":
                if failure_mode == "exception":
                    raise TimeoutError("transient proper backfill failure")
                return SourceLookupResult.unavailable("transient proper backfill failure")
            return await real_source.lookup(form, variant)

    flaky_call = TranslationCall(
        unit_of_work=_DummyUow({b2.id: stored_b2}),  # type: ignore[arg-type]
        llm_client=None,  # type: ignore[arg-type]
        retry_policy=None,  # type: ignore[arg-type]
        validator=None,  # type: ignore[arg-type]
        sleep=None,  # type: ignore[arg-type]
        pronunciation_source=_FlakyProperSource(),  # type: ignore[arg-type]
        pronunciation_help_enabled=True,
        pronunciation_variant="uk",
    )
    regen_results, _skips, regen_reason = await flaky_call._with_pronunciations(
        context,
        SimpleNamespace(pronunciation_candidates=(_v2_cand(b2.id, "colonel"),)),
        (BlockProcessingResult(block_id=b2.id, treatment=BlockTreatment.READ_AS_IS),),
        unit=SimpleNamespace(items=(SimpleNamespace(block=b2),)),
        run_id="run-mr-q1-regen",
        glossary=None,
    )
    assert regen_reason is None
    regen, = regen_results
    # `colonel` accepted, `Hermione` preserved by anchor, unchecked `wand` NOT falsely preserved!
    assert [item.form for item in regen.pronunciation_assistances] == ["colonel", "Hermione"]

    # Coverage is tracked per block: Hermione accepted in Block 2 does NOT block backfilling Block 1.
    u_b1 = _block("ch1", 2, "Hermione arrived first.")
    u_b2 = _block("ch1", 3, "Hermione spoke later.")
    unit_results, _, _ = await call._with_pronunciations(
        context,
        SimpleNamespace(pronunciation_candidates=(_v2_cand(u_b2.id, "Hermione"),)),
        (
            BlockProcessingResult(block_id=u_b1.id, treatment=BlockTreatment.READ_AS_IS),
            BlockProcessingResult(block_id=u_b2.id, treatment=BlockTreatment.READ_AS_IS),
        ),
        unit=SimpleNamespace(items=(SimpleNamespace(block=u_b1), SimpleNamespace(block=u_b2))),
        run_id="run-mr-q1-per-block",
        glossary=None,
    )
    assert [
        (res.block_id, [p.form for p in res.pronunciation_assistances])
        for res in unit_results
    ] == [
        (u_b1.id, ["Hermione"]),
        (u_b2.id, ["Hermione"]),
    ]


def test_mr_q1_transparent_derivative_preserves_opaque_stressed_and_voicing_shift_words() -> None:
    """Regression for MR Q1 review: `_is_transparent_standalone_derivative` preserves stress,
    skips `un-` stems, respects `is_a2`, avoids voicing-shift false cuts (`deserve`/`preserve`),
    and `_select_chapter_standalone_ipa` rejects low-effective-score A2 words even when `len <= limit`."""
    from linguary.adapters.pronunciation.source import _load_index
    from linguary.application.layout.book import _is_transparent_standalone_derivative
    from linguary.domain.pronunciation_normalize import normalize_display_ipa

    uk_index, _ = _load_index("uk")
    protected = (
        "unheard", "fastening", "reviewing", "answering", "wrapped", "weighings",
        "deserve", "preserve", "frightened", "heightened", "embarrassed", "exhausted",
        "laughing", "coughing", "sighing", "roughness", "thoroughness", "righteousness",
    )
    for word in protected:
        ipa = normalize_display_ipa(uk_index[word][0][0], variant="uk", form=word)
        assert _is_transparent_standalone_derivative(word, ipa, is_a2=True) is False, (word, ipa)

    # `goodness` & `depressed` are cut in A2; `depressed` is NOT cut when `is_a2=False` (B1/B2).
    assert _is_transparent_standalone_derivative("goodness", "/ˈɡʊdnɪs/", is_a2=True) is True
    assert _is_transparent_standalone_derivative("depressed", "/dɪˈprɛst/", is_a2=True) is True
    assert _is_transparent_standalone_derivative("depressed", "/dɪˈprɛst/", is_a2=False) is False

    # End-to-end A2 layout with budget = 8 (1,450 words -> 1450 // 180 == 8):
    # - `fastening`, `reviewing`, `wrapped`, `deserve`, `preserve`, `frightened`, `coughing`,
    #   `roughness` all survive standalone selection;
    # - `fighting`, `goodness`, `depressed` are hard-cut, and `appear` (`eff=1`) yields to all 8!
    filler = " ".join(["calm"] * 1_440)
    b1 = _block(
        "ch1", 0,
        f"He saw fastening reviewing wrapped deserve preserve frightened coughing roughness appear fighting goodness depressed {filler}.",
    )
    kept_words = (
        "fastening", "reviewing", "wrapped", "deserve", "preserve",
        "frightened", "coughing", "roughness",
    )
    prons = tuple(
        _pron(b1, w, uk_index[w][0][0], f"p-{w}")
        for w in (*kept_words, "appear", "fighting", "goodness", "depressed")
    )
    doc = _document((_section("ch1", 0, "Chapter 1", (b1,)),))
    layout = build_book_layout(
        LayoutInputs(
            doc,
            {b1.id: BlockProcessingResult(b1.id, BlockTreatment.READ_AS_IS, pronunciation_assistances=prons)},
            (),
            (),
            reader_level="a2",
        )
    )
    standalone_terms = {
        item.note.term
        for unit_obj in layout.chapters["ch1"].units[b1.id]
        for item in unit_obj.notes
        if item.note.is_standalone_ipa and item.note.term is not None
    }
    assert standalone_terms == set(kept_words)

    # `_transfer_chapter_ipa_to_first_glossary_hints` resolves `to kneel (knelt)` without `"to "` prefix.
    b_t1 = _block("ch2", 0, "He had to kneel before the altar.")
    b_t2 = _block("ch2", 1, "She began to kneel near the door.")
    b_t3 = _block("ch2", 2, "He was kneeling quietly.")
    t_doc = _document((_section("ch2", 0, "Chapter 2", (b_t1, b_t2, b_t3)),))
    t_results = {
        b_t1.id: BlockProcessingResult(
            b_t1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to kneel (knelt)", "становиться на колени"),),
            pronunciation_assistances=(_pron(b_t1, "kneel", "niːl", "p-kneel1"),),
        ),
        b_t2.id: BlockProcessingResult(
            b_t2.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(GlossaryHint("to kneel", "преклонять колени"),),
        ),
        b_t3.id: BlockProcessingResult(
            b_t3.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_pron(b_t3, "kneeling", "ˈniːlɪŋ", "p-kneeling"),),
        ),
    }
    t_layout = build_book_layout(LayoutInputs(t_doc, t_results, (), (), reader_level="a2"))
    t_b2_notes = [
        item.note
        for unit_obj in t_layout.chapters["ch2"].units[b_t2.id]
        for item in unit_obj.notes
    ]
    assert all(n.ipa is None for n in t_b2_notes)


def test_mr_q1_layout_cognate_dedup_standalone_derivative_cleanup_and_surrey_case() -> None:
    """Layout deduplicates same-core cognates (`sweaty`/`sweating`, `laughed`/`laughter`,
    `weight`/`weighing`, `guard`/`bodyguards`), keeps `photography` distinct from `photograph`,
    cuts transparent standalone derivatives (`fighting`, `goodness`, `depressed`, `want`/`watch`/
    `wash`/`was`/`what`), preserves `wand`, `Surrey` capitalization, and attached `bronze`."""
    # Enough chapter words (~1,850 -> limit=10) so budget never hides the cognate/derivative rules.
    filler = " ".join(["calm"] * 600)
    b1 = _block("ch1", 0, f"He felt sweaty, laughed loudly, checked the weight and guard, and held bronze {filler}.")
    b2 = _block("ch1", 1, f"Still sweating with laughter, weighing bodyguards near a wand {filler}.")
    b3 = _block("ch1", 2, f"A photograph inspired photography while fighting goodness depressed want watch wash was what {filler}.")
    b4 = _block("ch1", 3, "4 Privet Drive\nLittle Whinging\nSurrey")

    def _proper(blk: DocumentBlock, word: str, ipa: str, pid: str) -> PronunciationAssistance:
        start = blk.text.index(word)
        return PronunciationAssistance(
            SourceAnchor(blk.id, start, start + len(word), word),
            word,
            ipa,
            "uk",
            pid,
            PronunciationEvidence(
                "wiktionary-kaikki", "wiktionary-kaikki@2026-10-30:parser-1", f"uk:1:{word}",
                None, "proper_noun", word, ipa, "Wiktionary", kind="lexicon_form",
                license_id="CC-BY-SA-4.0",
                source_uri="https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz",
            ),
        )

    results = {
        b1.id: BlockProcessingResult(
            b1.id,
            BlockTreatment.GLOSSARY_ONLY,
            glossary_hints=(
                GlossaryHint("sweaty", "потный"),
                GlossaryHint("bronze", "бронзовый"),
            ),
            pronunciation_assistances=(
                _pron(b1, "sweaty", "ˈswɛti", "p-sweaty"),
                _pron(b1, "laughed", "lɑːft", "p-laughed"),
                _pron(b1, "weight", "weɪt", "p-weight"),
                _pron(b1, "guard", "ɡɑːd", "p-guard"),
                _pron(b1, "bronze", "brɒnz", "p-bronze"),
            ),
        ),
        b2.id: BlockProcessingResult(
            b2.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pron(b2, "sweating", "ˈswɛtɪŋ", "p-sweating"),
                _pron(b2, "laughter", "ˈlɑːftə", "p-laughter"),
                _pron(b2, "weighing", "ˈweɪɪŋ", "p-weighing"),
                _pron(b2, "bodyguards", "ˈbɒdɪɡɑːdz", "p-bodyguards"),
                _pron(b2, "wand", "wɒnd", "p-wand"),
            ),
        ),
        b3.id: BlockProcessingResult(
            b3.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(
                _pron(b3, "photograph", "ˈfəʊtəˌɡrɑːf", "p-photo"),
                _pron(b3, "photography", "fəˈtɒɡrəfi", "p-photography"),
                _pron(b3, "fighting", "ˈfaɪtɪŋ", "p-fighting"),
                _pron(b3, "goodness", "ˈɡʊdnɪs", "p-goodness"),
                _pron(b3, "depressed", "dɪˈprɛst", "p-depressed"),
                _pron(b3, "want", "wɒnt", "p-want"),
                _pron(b3, "watch", "wɒtʃ", "p-watch"),
                _pron(b3, "wash", "wɒʃ", "p-wash"),
                _pron(b3, "was", "wɒz", "p-was"),
                _pron(b3, "what", "wɒt", "p-what"),
            ),
        ),
        b4.id: BlockProcessingResult(
            b4.id,
            BlockTreatment.READ_AS_IS,
            pronunciation_assistances=(_proper(b4, "Surrey", "ˈsʌri", "p-surrey"),),
        ),
    }

    doc = _document((_section("ch1", 0, "Chapter 1", (b1, b2, b3, b4)),))
    layout = build_book_layout(LayoutInputs(doc, results, (), (), reader_level="a2"))

    attached = {
        item.note.term: item.note.ipa
        for unit_obj in layout.chapters["ch1"].units[b1.id]
        for item in unit_obj.notes
        if not item.note.is_standalone_ipa and item.note.term is not None
    }
    assert attached["sweaty"] == "/ˈswɛti/"
    assert attached["bronze"] == "/brɒnz/"

    standalone = {
        item.note.term: item.note.ipa
        for grouped in layout.chapters["ch1"].units.values()
        for unit_obj in grouped
        for item in unit_obj.notes
        if item.note.is_standalone_ipa and item.note.term is not None
    }
    # Kept: first of each cognate pair (`laughed`, `weight`, `guard`), `wand`, `photography`, and capitalized `Surrey`.
    assert standalone["laughed"] == "/lɑːft/"
    assert standalone["weight"] == "/weɪt/"
    assert standalone["guard"] == "/ɡɑːd/"
    assert standalone["wand"] == "/wɒnd/"
    assert standalone["photography"] == "/fəˈtɒɡrəfi/"
    assert standalone["Surrey"] == "/ˈsʌri/"
    assert "surrey" not in standalone
    # Deduplicated cognates & cut transparent standalone derivatives / A1 words.
    for omitted in (
        "sweating", "laughter", "weighing", "bodyguards",
        "fighting", "goodness", "depressed",
        "want", "watch", "wash", "was", "what",
    ):
        assert omitted not in standalone, omitted
