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


def test_polysemous_lowercase_glossary_terms_and_context_notes_filter_without_masking() -> None:
    """WS-2.1: polysemous lowercase TERM/FICTIONAL_CONCEPT skip drift warnings without masking peers."""
    house_term = GlossarySnapshotEntry(
        source_text="house",
        translation="факультет",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    point_fc = GlossarySnapshotEntry(
        source_text="point",
        translation="очко",
        type=ConceptType.FICTIONAL_CONCEPT,
        status=TermStatus.APPROVED,
    )
    hogwarts_house = GlossarySnapshotEntry(
        source_text="Hogwarts house",
        translation="факультет Хогвартса",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
        aliases=("house",),
    )
    context_note_term = GlossarySnapshotEntry(
        source_text="owl",
        translation="почтовая сова",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
        note="Переводить как «почтовая сова», а не просто «птица» только в значении почты.",
    )
    plain_owl = GlossarySnapshotEntry(
        source_text="owl",
        translation="сова",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
        note="Ночная птица.",
    )
    house_org = GlossarySnapshotEntry(
        source_text="House",
        translation="Дом",
        type=ConceptType.ORGANIZATION,
        status=TermStatus.APPROVED,
    )

    # 1. Polysemous curated lowercase TERM / FICTIONAL_CONCEPT produce 0 warnings on ordinary prose.
    assert (
        _warnings(
            "He went to the house and saw the point.",
            "Он пошёл домой и понял суть.",
            (house_term, point_fc),
        )
        == ()
    )

    # 2. Alias "house" is skipped, while full multi-word "Hogwarts house" still warns.
    assert _warnings("They left the house.", "Они вышли из дома.", (hogwarts_house,)) == ()
    warns_multi = _warnings(
        "Each Hogwarts house had a table.",
        "У каждого отряда был свой стол.",
        (hogwarts_house,),
    )
    assert len(warns_multi) == 1 and "'Hogwarts house'" in warns_multi[0]

    # 3. Context-dependent note skips lowercase TERM; plain note preserves warning on non-polysemous word.
    assert _warnings("An owl flew past.", "Мимо пролетела птица.", (context_note_term,)) == ()
    warns_owl = _warnings("An owl flew past.", "Мимо пролетела птица.", (plain_owl,))
    assert len(warns_owl) == 1 and "'owl'" in warns_owl[0]

    # 4. Skipped lowercase TERM "house" does NOT mask ORGANIZATION "House" on the same span.
    warns_org = _warnings(
        "The House voted unanimously.",
        "Собрание проголосовало единогласно.",
        (house_term, house_org),
    )
    assert len(warns_org) == 1 and "Дом" in warns_org[0]

