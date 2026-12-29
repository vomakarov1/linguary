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
    source: str,
    translated: str,
    *,
    block_type: BlockType = BlockType.PARAGRAPH,
) -> tuple[TranslationUnit, TranslationResultResponse]:
    block = DocumentBlock.create(
        document_id="book-wp3",
        section_id="sec-1",
        type=block_type,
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
    sorting = GlossarySnapshotEntry(
        source_text="Sorting",
        translation="Распределение",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    sorting_hat = GlossarySnapshotEntry(
        source_text="the Sorting Hat",
        translation="Распределяющая шляпа",
        type=ConceptType.TERM,
        status=TermStatus.SUGGESTED,
    )
    owl = GlossarySnapshotEntry(
        source_text="Owl",
        translation="сова",
        type=ConceptType.TERM,
        status=TermStatus.SUGGESTED,
    )

    mandatory = (keeper, potions, sorting)
    all_entries = (
        keeper,
        keeper_of_keys,
        potions,
        magical_drafts,
        sorting,
        sorting_hat,
        owl,
    )

    source = (
        "Hagrid was Keeper of the Keys and brought Magical Drafts and Potions "
        "and the Sorting Hat with an Owl."
    )
    translated = (
        "Хагрид был Хранителем ключей и принёс «Магические отвары и зелья» "
        "и волшебную шляпу с филином."
    )
    unit, payload = _unit_and_payload(source, translated)

    # Without covering_glossary, non-compound-title shorter approved terms trigger false mismatches,
    # while compound title `Keeper of the Keys` is already filtered by the compound-title guard.
    legacy_warnings = translation_quality_warnings(
        payload,
        unit=unit,
        target_language="ru",
        mandatory_glossary=mandatory,
    )
    assert not any("'Keeper'" in w for w in legacy_warnings)
    assert any("'Potions'" in w for w in legacy_warnings)
    assert any("'Sorting'" in w for w in legacy_warnings)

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


def test_compound_title_of_the_noun_suppressed_while_standalone_keeper_warns() -> None:
    """MR 6: `<Title> of the <Noun>` (including `Keeper of the Keys`) is suppressed; standalone `Keeper` warns."""
    keeper = GlossarySnapshotEntry(
        source_text="Keeper",
        translation="вратарь",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    master = GlossarySnapshotEntry(
        source_text="Master",
        translation="наставник",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )

    for source, translated, glossary in (
        (
            "Hagrid was Keeper of the Keys and Grounds.",
            "Хагрид был Хранителем ключей и угодий.",
            (keeper,),
        ),
        (
            "Hagrid was Keeper of the Keys.",
            "Хагрид был Хранителем ключей.",
            (keeper,),
        ),
        (
            "KEEPER OF THE KEYS",
            "ХРАНИТЕЛЬ КЛЮЧЕЙ",
            (keeper,),
        ),
        (
            "She met the Master of the Tower.",
            "Она встретила Смотрителя башни.",
            (master,),
        ),
        (
            "He spoke to the Master of an Ancient Order.",
            "Он говорил с главой древнего ордена.",
            (master,),
        ),
    ):
        unit, payload = _unit_and_payload(source, translated)
        assert (
            translation_quality_warnings(
                payload,
                unit=unit,
                target_language="ru",
                mandatory_glossary=glossary,
            )
            == ()
        ), f"unexpected warning for {source!r}"

    # Standalone `Keeper` (including lowercase noun after `of the` and cross-line verse `Keeper\nOf ...`) MUST still warn.
    for source in (
        "Wood was the Gryffindor Keeper.",
        "Wood was Keeper for Gryffindor.",
        "Was Keeper ready?",
        "He was the best Keeper of the season.",
        "He was Keeper of the keys.",
        "Wood is our Keeper\nOf the Gryffindor side!",
        "Wood is our Keeper\nOf Hogwarts and the sky!",
    ):
        unit, payload = _unit_and_payload(
            source,
            "Защитник вышел на поле.",
            block_type=BlockType.POEM if "\n" in source else BlockType.PARAGRAPH,
        )
        warns = translation_quality_warnings(
            payload,
            unit=unit,
            target_language="ru",
            mandatory_glossary=(keeper,),
        )
        assert len(warns) == 1 and "'Keeper'" in warns[0], f"missing warning for {source!r}"

    # When the entry itself lists `Keeper of the Keys` (with or without a leading article),
    # the compound-title filter MUST NOT suppress the entry's own alias check.
    for canonical_source in (
        "Keeper of the Keys and Grounds",
        "The Keeper of the Keys and Grounds",
    ):
        keeper_with_alias = GlossarySnapshotEntry(
            source_text=canonical_source,
            translation="Хранитель ключей и угодий",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
            aliases=("Keeper",),
        )
        short_unit, short_payload = _unit_and_payload(
            "Hagrid was Keeper of the Keys.",
            "Хагрид был сторожем.",
        )
        own_alias_warns = translation_quality_warnings(
            short_payload,
            unit=short_unit,
            target_language="ru",
            mandatory_glossary=(keeper_with_alias,),
        )
        assert (
            len(own_alias_warns) == 1 and "'Keeper'" in own_alias_warns[0]
        ), f"own alias suppressed for {canonical_source!r}"

    # Skipped `Keeper of the Keys` span does NOT mask a peer PERSON entry `Keeper`.
    keeper_person = GlossarySnapshotEntry(
        source_text="Keeper",
        translation="Кипер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    peer_unit, peer_payload = _unit_and_payload(
        "Hagrid was Keeper of the Keys.",
        "Хагрид был Хранителем ключей.",
    )
    peer_warns = translation_quality_warnings(
        peer_payload,
        unit=peer_unit,
        target_language="ru",
        mandatory_glossary=(keeper, keeper_person),
    )
    assert len(peer_warns) == 1 and "Кипер" in peer_warns[0]


def test_poem_softens_multiword_literal_warning_preserving_covering_single_words_and_prose() -> None:
    """MR 6: `BlockType.POEM` softens only multi-word literal-match warnings without losing nested covering."""
    sorting_hat = GlossarySnapshotEntry(
        source_text="The Sorting Hat",
        translation="Распределяющая шляпа",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    sorting = GlossarySnapshotEntry(
        source_text="Sorting",
        translation="Распределение",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    forest = GlossarySnapshotEntry(
        source_text="the Forest",
        translation="Лес",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
    )
    hogwarts = GlossarySnapshotEntry(
        source_text="Hogwarts",
        translation="Хогвартс",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
    )
    headmaster = GlossarySnapshotEntry(
        source_text="Headmaster",
        translation="директор школы",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    person_full = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        aliases=("Harry",),
    )
    person_titled = GlossarySnapshotEntry(
        source_text="Albus Dumbledore",
        translation="Альбус Дамблдор",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        aliases=("Professor Dumbledore", "Dumbledore"),
    )
    glossary = (
        sorting_hat,
        sorting,
        forest,
        hogwarts,
        headmaster,
        person_full,
        person_titled,
    )

    # 1. POEM: multi-word `The Sorting Hat` softened AND still covers nested `Sorting`.
    poem_unit, poem_payload = _unit_and_payload(
        "Put on the Sorting Hat and hear my song,\nFor I will tell you where you all belong.",
        "Надень колпак и песню слушай в тишине,\nОтвет о том, где место вам, доверен мне.",
        block_type=BlockType.POEM,
    )
    assert (
        translation_quality_warnings(
            poem_payload,
            unit=poem_unit,
            target_language="ru",
            mandatory_glossary=glossary,
        )
        == ()
    )

    # 2. POEM: separate uncovered single-word `Sorting`, `Hogwarts`, `the Forest`, and PERSON alias `Harry` STILL warn.
    poem_single_unit, poem_single_payload = _unit_and_payload(
        "Put on the Sorting Hat before the Sorting night,\n"
        "In Hogwarts near the Forest, Harry saw the light.",
        "Надень колпак перед обрядом в тишине,\n"
        "У замка возле рощи мальчик в стороне.",
        block_type=BlockType.POEM,
    )
    poem_single_warns = translation_quality_warnings(
        poem_single_payload,
        unit=poem_single_unit,
        target_language="ru",
        mandatory_glossary=glossary,
    )
    assert not any("'The Sorting Hat'" in w for w in poem_single_warns)
    assert any("'Sorting'" in w for w in poem_single_warns)
    assert any("'Hogwarts'" in w for w in poem_single_warns)
    assert any("'the Forest'" in w for w in poem_single_warns)
    assert any("'Harry'" in w for w in poem_single_warns)

    # 2b. POEM: titled PERSON alias (`Professor Dumbledore`) collapses to single-word surname and still warns if missing.
    poem_titled_miss_unit, poem_titled_miss_payload = _unit_and_payload(
        "Professor Dumbledore stood in the hall.",
        "Старый мудрец стоял в тишине.",
        block_type=BlockType.POEM,
    )
    titled_miss_warns = translation_quality_warnings(
        poem_titled_miss_payload,
        unit=poem_titled_miss_unit,
        target_language="ru",
        mandatory_glossary=glossary,
    )
    assert len(titled_miss_warns) == 1 and "'Professor Dumbledore'" in titled_miss_warns[0]

    poem_titled_ok_unit, poem_titled_ok_payload = _unit_and_payload(
        "Professor Dumbledore stood in the hall.",
        "Дамблдор в зале стоял в тишине.",
        block_type=BlockType.POEM,
    )
    assert (
        translation_quality_warnings(
            poem_titled_ok_payload,
            unit=poem_titled_ok_unit,
            target_language="ru",
            mandatory_glossary=glossary,
        )
        == ()
    )

    # 3. POEM: single-word source with multi-word Russian translation (`Headmaster` -> `директор школы`) is softened.
    poem_head_unit, poem_head_payload = _unit_and_payload(
        "The Headmaster stood beside the golden door.",
        "Директор встал у золотых дверей.",
        block_type=BlockType.POEM,
    )
    assert (
        translation_quality_warnings(
            poem_head_payload,
            unit=poem_head_unit,
            target_language="ru",
            mandatory_glossary=(headmaster,),
        )
        == ()
    )

    # 4. POEM: non-glossary quality warnings (`dozen` -> `десяток`, `что-бы`) remain active.
    poem_quality_unit, poem_quality_payload = _unit_and_payload(
        "He brought a dozen stars to shine tonight.",
        "Принёс десяток звёзд, что-бы сиять в ночи.",
        block_type=BlockType.POEM,
    )
    poem_quality_warns = translation_quality_warnings(
        poem_quality_payload,
        unit=poem_quality_unit,
        target_language="ru",
        mandatory_glossary=glossary,
    )
    assert any("dozen" in w for w in poem_quality_warns)
    assert any("что-бы" in w for w in poem_quality_warns)

    # 5. PROSE (`PARAGRAPH`, `QUOTE`, `HEADING`): multi-word `The Sorting Hat` MUST still warn.
    for prose_type in (BlockType.PARAGRAPH, BlockType.QUOTE, BlockType.HEADING):
        prose_unit, prose_payload = _unit_and_payload(
            "Put on the Sorting Hat and hear my song.",
            "Надень колпак и послушай мою песню.",
            block_type=prose_type,
        )
        prose_warns = translation_quality_warnings(
            prose_payload,
            unit=prose_unit,
            target_language="ru",
            mandatory_glossary=(sorting_hat, sorting),
        )
        assert len(prose_warns) == 1 and "'The Sorting Hat'" in prose_warns[0], prose_type
