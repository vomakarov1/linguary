"""Unit tests for symmetric `-ник/-ниц` feminitives and compound homonym filtering (WS-4.3)."""

from __future__ import annotations

import re

import pytest

from linguary.application.llm_dto import BlockResultResponse, TranslationResultResponse
from linguary.application.validators.language import (
    _word_stem_pattern,
    translation_quality_warnings,
)
from linguary.domain import (
    BlockTreatment,
    BlockType,
    ConceptType,
    DocumentBlock,
    GlossarySnapshotEntry,
    SourceReference,
    TermStatus,
    TranslationUnit,
    TreatmentPlan,
)


def _warnings(
    source: str,
    translated: str,
    glossary: tuple[GlossarySnapshotEntry, ...],
    *,
    covering_glossary: tuple[GlossarySnapshotEntry, ...] = (),
) -> tuple[str, ...]:
    block = DocumentBlock.create(
        document_id="book-homonym",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=source,
        source_reference=SourceReference("ch1.xhtml", "/html/body/p[1]"),
    )
    unit = TranslationUnit.of_blocks(
        id="u-1",
        blocks=(block,),
        plan=TreatmentPlan.of_treatments(
            block.section_id, ((block.id, BlockTreatment.TRANSLATE),)
        ),
    )
    payload = TranslationResultResponse(
        blocks=(
            BlockResultResponse(
                source_block_id=block.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=translated,
            ),
        )
    )
    return translation_quality_warnings(
        payload,
        unit=unit,
        target_language="ru",
        mandatory_glossary=glossary,
        covering_glossary=covering_glossary,
    )


@pytest.mark.parametrize(
    ("glossary_word", "inflected_form"),
    [
        pytest.param("охотник", "охотница", id="nik-to-nitsa-nom"),
        pytest.param("охотник", "охотницей", id="nik-to-nitsa-ins"),
        pytest.param("охотник", "охотниц", id="nik-to-nitsa-gen-pl"),
        pytest.param("охотница", "охотник", id="nitsa-to-nik-nom"),
        pytest.param("охотница", "охотника", id="nitsa-to-nik-gen"),
        pytest.param("охотница", "охотники", id="nitsa-to-nik-pl"),
    ],
)
def test_word_stem_pattern_matches_nik_nitsa_both_directions(
    glossary_word: str,
    inflected_form: str,
) -> None:
    pattern = rf"(?<!\w){_word_stem_pattern(glossary_word)}(?!\w)"
    assert re.search(pattern, inflected_form, re.IGNORECASE) is not None


def test_homonym_filter_respects_sentence_start_and_does_not_pollute_covered_spans() -> None:
    forest = GlossarySnapshotEntry(
        source_text="Forest",
        translation="Лес",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
    )
    keeper = GlossarySnapshotEntry(
        source_text="Keeper",
        translation="вратарь",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )

    # 1. Forest -> Лес: compound proper place "in the Black Forest" produces 0 warnings.
    assert (
        _warnings(
            "He grew up in the Black Forest.",
            "Он вырос в Шварцвальде.",
            (forest,),
        )
        == ()
    )

    # True occurrences of Forest (including sentence-start prefixes) MUST still warn.
    for source in (
        "The trees in the Forest was dark.",
        "Forest was dark.",
        "Then Forest grew dark.",
        "Is Forest closed?",
    ):
        warns = _warnings(source, "Роща была тёмной.", (forest,))
        assert any("'Forest'" in w for w in warns), f"expected warning for {source!r}"

    # 2. Keeper -> вратарь: compound titles/homonyms produce 0 warnings.
    assert (
        _warnings(
            "Hagrid was Keeper of Keys and Grounds.",
            "Хагрид был хранителем ключей и угодий.",
            (keeper,),
        )
        == ()
    )
    assert (
        _warnings(
            "He opened A Dragon Keeper's Guide.",
            "Он открыл «Руководство по уходу за драконами».",
            (keeper,),
        )
        == ()
    )

    # True occurrences of Keeper MUST still warn.
    for source in (
        "Was Keeper ready?",
        "Wood was Keeper for Gryffindor.",
    ):
        warns = _warnings(source, "Защитник был готов.", (keeper,))
        assert any("'Keeper'" in w for w in warns), f"expected warning for {source!r}"

    # 3. Skipped homonym span is NOT added to covered_spans and does NOT mask
    #    another entry matching the same span (e.g. PERSON "Forest" after skipped PLACE "Forest").
    forest_person = GlossarySnapshotEntry(
        source_text="Forest",
        translation="Форест",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    warns_person = _warnings(
        "He met them in the Black Forest.",
        "Он встретил их в Шварцвальде.",
        (forest, forest_person),
    )
    assert len(warns_person) == 1
    assert "Форест" in warns_person[0]
