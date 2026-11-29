"""WP3 unit tests for `covering_glossary` and fleeting-vowel stems in `language.py` / `result.py`."""

from __future__ import annotations

import re

import pytest

from linguary.application.llm_dto import BlockResultResponse, TranslationResultResponse
from linguary.application.validators.language import (
    _word_stem_pattern,
    translation_quality_warnings,
)
from linguary.application.validators.result import TranslationResultValidator
from linguary.domain import (
    BlockTreatment,
    BlockType,
    ConceptType,
    DocumentBlock,
    GlossarySnapshotEntry,
    ResultWarningKind,
    SourceReference,
    TermStatus,
    TranslationUnit,
    TreatmentPlan,
)


def _unit_and_payload(
    source: str, translated: str
) -> tuple[TranslationUnit, TranslationResultResponse]:
    block = DocumentBlock.create(
        document_id="book-wp3",
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=source,
        source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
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
    return unit, payload


def test_covering_glossary_masks_shorter_mandatory_term_without_warning_on_suggested_terms() -> None:
    keeper = GlossarySnapshotEntry(
        source_text="Keeper",
        translation="вратарь",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    keeper_of_keys = GlossarySnapshotEntry(
        source_text="Keeper of the Keys",
        translation="Хранитель ключей",
        type=ConceptType.TERM,
        status=TermStatus.SUGGESTED,
    )
    potions = GlossarySnapshotEntry(
        source_text="Potions",
        translation="Зельеварение",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    magical_drafts = GlossarySnapshotEntry(
        source_text="Magical Drafts and Potions",
        translation="Магические отвары и зелья",
        type=ConceptType.TERM,
        status=TermStatus.SUGGESTED,
    )
    owl = GlossarySnapshotEntry(
        source_text="Owl",
        translation="сова",
        type=ConceptType.TERM,
        status=TermStatus.SUGGESTED,
    )

    mandatory = (keeper, potions)
    all_entries = (keeper, keeper_of_keys, potions, magical_drafts, owl)

    source = (
        "Hagrid was Keeper of the Keys and brought Magical Drafts and Potions with an Owl."
    )
    translated = (
        "Хагрид был Хранителем ключей и принёс «Магические отвары и зелья» с филином."
    )
    unit, payload = _unit_and_payload(source, translated)

    # Without covering_glossary, shorter approved terms trigger false mismatches.
    legacy_warnings = translation_quality_warnings(
        payload,
        unit=unit,
        target_language="ru",
        mandatory_glossary=mandatory,
    )
    assert any("'Keeper'" in w for w in legacy_warnings)
    assert any("'Potions'" in w for w in legacy_warnings)

    # With covering_glossary, longer suggested terms cover the spans and Owl does not warn.
    covered_warnings = translation_quality_warnings(
        payload,
        unit=unit,
        target_language="ru",
        mandatory_glossary=mandatory,
        covering_glossary=all_entries,
    )
    assert covered_warnings == ()

    # Separate uncovered occurrence of Keeper STILL produces a warning even when all_entries includes Keeper.
    mixed_source = "Hagrid was Keeper of the Keys, and Wood was the Gryffindor Keeper."
    mixed_translated = "Хагрид был Хранителем ключей, а Вуд был защитником Гриффиндора."
    mixed_unit, mixed_payload = _unit_and_payload(mixed_source, mixed_translated)
    mixed_warnings = translation_quality_warnings(
        mixed_payload,
        unit=mixed_unit,
        target_language="ru",
        mandatory_glossary=mandatory,
        covering_glossary=all_entries,
    )
    assert len(mixed_warnings) == 1
    assert "'Keeper'" in mixed_warnings[0]

    # Same contract works end-to-end through TranslationResultValidator.validate().
    validator = TranslationResultValidator(
        target_language_min_share=0.5,
        language_check_min_length=80,
        repetition_ngram_size=3,
        repetition_min_repeats=3,
    )
    results = validator.validate(
        payload,
        unit=unit,
        target_language="ru",
        note_id_factory=lambda: "ln-ch01-001",
        mandatory_glossary=mandatory,
        covering_glossary=all_entries,
    )
    assert results[0].warnings == ()

    mixed_results = validator.validate(
        mixed_payload,
        unit=mixed_unit,
        target_language="ru",
        note_id_factory=lambda: "ln-ch01-001",
        mandatory_glossary=mandatory,
        covering_glossary=all_entries,
    )
    assert len(mixed_results[0].warnings) == 1
    assert mixed_results[0].warnings[0].kind is ResultWarningKind.QUALITY
    assert "'Keeper'" in mixed_results[0].warnings[0].message


@pytest.mark.parametrize(
    ("glossary_word", "inflected_form"),
    [
        pytest.param("камень", "камней", id="kamen-kamnei"),
        pytest.param("камни", "камень", id="kamni-kamen"),
        pytest.param("песня", "песен", id="pesnya-pesen"),
        pytest.param("земля", "земель", id="zemlya-zemel"),
        pytest.param("башня", "башен", id="bashnya-bashen"),
        pytest.param("метла", "мётел", id="metla-myotel"),
        pytest.param("волшебный", "волшебен", id="volshebnyi-volsheben"),
    ],
)
def test_word_stem_pattern_matches_fleeting_vowels(
    glossary_word: str, inflected_form: str
) -> None:
    pattern = rf"(?<!\w){_word_stem_pattern(glossary_word)}(?!\w)"
    assert re.search(pattern, inflected_form, re.IGNORECASE) is not None


@pytest.mark.parametrize(
    ("glossary_word", "inflected_form"),
    [
        pytest.param("выдающиеся", "выдающихся", id="reflexive-participle-genitive"),
        pytest.param("выдающиеся", "выдающимся", id="reflexive-participle-dative"),
        pytest.param("выдающиеся", "выдающеюся", id="reflexive-participle-archaic-inst"),
        pytest.param("учащийся", "учащихся", id="reflexive-participle-boundary-start-4"),
        pytest.param("улыбавшийся", "улыбавшегося", id="past-reflexive-participle"),
    ],
)
def test_word_stem_pattern_matches_reflexive_participles_and_preserves_content_plan_matcher(
    glossary_word: str, inflected_form: str
) -> None:
    from linguary.application.validators.content_plan import _cyrillic_inflection_matches

    stem_pat = _word_stem_pattern(glossary_word)
    assert stem_pat.endswith("[а-яё]{1,3}ся")
    assert re.search(rf"(?<!\w){stem_pat}(?!\w)", inflected_form, re.IGNORECASE) is not None
    assert _cyrillic_inflection_matches(inflected_form, glossary_word) is True
    assert _cyrillic_inflection_matches("выдающихся мастеров", "выдающиеся мастера") is True
    # Past reflexive participle must NOT trigger fleeting-vowel insertion (`улыбавешегося`).
    assert re.search(rf"(?<!\w){_word_stem_pattern('улыбавшийся')}(?!\w)", "улыбавешегося") is None
    # Short words with start < 4 must not be over-stemmed.
    assert not _word_stem_pattern("мящийся").endswith("[а-яё]{1,3}ся")


@pytest.mark.parametrize(
    ("glossary_word", "non_matching_form"),
    [
        pytest.param("мост", "мосет", id="st-cluster-excluded"),
        pytest.param("дрозд", "дрозед", id="zd-cluster-excluded"),
        pytest.param("магл", "магглом", id="double-g-muggle-still-rejected"),
    ],
)
def test_word_stem_pattern_excludes_st_zd_clusters_and_preserves_muggle_check(
    glossary_word: str, non_matching_form: str
) -> None:
    pattern = rf"(?<!\w){_word_stem_pattern(glossary_word)}(?!\w)"
    assert re.search(pattern, non_matching_form, re.IGNORECASE) is None
