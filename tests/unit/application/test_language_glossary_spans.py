"""WP6 tests for longest-match and case/article/hyphen-aware glossary mismatch warnings."""

from __future__ import annotations

from processing_fakes import make_block, make_block_result, make_response, make_unit

from linguary.application.validators.language import translation_quality_warnings
from linguary.domain import BlockType, ConceptType, GlossarySnapshotEntry, TermStatus


def _warnings(
    source: str,
    translated: str,
    glossary: tuple[GlossarySnapshotEntry, ...],
    *,
    block_type: BlockType = BlockType.PARAGRAPH,
) -> tuple[str, ...]:
    block = make_block(order=0, text=source, type=block_type)
    unit = make_unit((block,))
    payload = make_response((make_block_result(block, translated_text=translated),))
    return translation_quality_warnings(
        payload,
        unit=unit,
        target_language="ru",
        mandatory_glossary=glossary,
    )


def test_glossary_validator_respects_case_and_hyphen_boundaries_for_moon_and_bill() -> None:
    """Proper names `Moon` and `Bill` do not trigger on `half-moon`, `full moon`, or `a bill`."""
    glossary = (
        GlossarySnapshotEntry(
            source_text="Moon",
            translation="Мун",
            type=ConceptType.PERSON,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="Bill",
            translation="Билл",
            type=ConceptType.PERSON,
            status=TermStatus.APPROVED,
        ),
    )

    assert (
        _warnings(
            "He wore half-moon spectacles under the full moon and paid a bill.",
            "Он носил очки-половинки под полной луной и оплатил счёт.",
            glossary,
        )
        == ()
    )
    assert (
        _warnings(
            "HE WORE HALF-MOON SPECTACLES AND PAID A DUCK-BILL.",
            "ОН НОСИЛ ОЧКИ-ПОЛОВИНКИ И УВИДЕЛ УТКОНОСА.",
            glossary,
        )
        == ()
    )

    moon_missing = _warnings("Professor McGonagall called Moon next.", "Профессор Макгонагалл позвала Луну.", glossary)
    assert any("'Moon'" in w and "Мун" in w for w in moon_missing)
    assert _warnings("Professor McGonagall called Moon next.", "Профессор Макгонагалл позвала Мун.", glossary) == ()

    moon_allcaps = _warnings("MOON stepped forward.", "ЛУНА шагнула вперёд.", glossary)
    assert any("'Moon'" in w for w in moon_allcaps)
    assert _warnings("MOON stepped forward.", "МУН шагнул вперёд.", glossary) == ()

    bill_missing = _warnings("Bill was working in Egypt.", "Счёт работал в Египте.", glossary)
    assert any("'Bill'" in w and "Билл" in w for w in bill_missing)
    assert _warnings("Bill was working in Egypt.", "Билл работал в Египте.", glossary) == ()

    bill_allcaps = _warnings("BILL shouted from the door.", "СЧЁТ крикнул от двери.", glossary)
    assert any("'Bill'" in w for w in bill_allcaps)


def test_glossary_validator_longest_match_and_leading_article_case_insensitivity() -> None:
    """`The Sorting Hat` matches `the Sorting Hat` and masks nested `Sorting`, unless `Sorting` appears separately."""
    glossary = (
        GlossarySnapshotEntry(
            source_text="Sorting",
            translation="Распределение",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="The Sorting Hat",
            translation="Распределяющая шляпа",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="the Great Hall",
            translation="Большой зал",
            type=ConceptType.PLACE,
            status=TermStatus.APPROVED,
        ),
    )

    # Leading article is case-insensitive (`the Sorting Hat` matches `The Sorting Hat`,
    # `The Great Hall` matches `the Great Hall`), and longer span masks nested `Sorting`.
    assert (
        _warnings(
            "He put on the Sorting Hat inside The Great Hall.",
            "Он надел Распределяющую шляпу в Большом зале.",
            glossary,
        )
        == ()
    )
    assert (
        _warnings(
            "THE SORTING HAT spoke in THE GREAT HALL.",
            "РАСПРЕДЕЛЯЮЩАЯ ШЛЯПА заговорила в БОЛЬШОМ ЗАЛЕ.",
            glossary,
        )
        == ()
    )

    # Lowercase tail does not trigger case-sensitive term.
    assert (
        _warnings(
            "They found the sorting hat in the great hall.",
            "Они нашли старую шляпу в огромной комнате.",
            glossary,
        )
        == ()
    )

    # Different leading article does not match `The Sorting Hat`.
    assert (
        _warnings(
            "He saw a Great Hall.",
            "Он увидел огромный зал.",
            glossary,
        )
        == ()
    )

    # Separate uncovered occurrence of `Sorting` still warns.
    separate = _warnings(
        "The Sorting Hat sang before the Sorting.",
        "Распределяющая шляпа спела перед церемонией.",
        glossary,
    )
    assert len(separate) == 1
    assert "'Sorting'" in separate[0]
    assert "'The Sorting Hat'" not in separate[0]

    # When `The Sorting Hat` itself drifts, embedded `Sorting` does not emit a duplicate warning.
    longer_drift = _warnings(
        "He put on the Sorting Hat.",
        "Он надел Волшебный колпак.",
        glossary,
    )
    assert len(longer_drift) == 1
    assert "'The Sorting Hat'" in longer_drift[0]


def test_glossary_validator_preserves_hyphenated_terms_and_lowercase_non_proper_terms() -> None:
    """Hyphenated terms like `You-Know-Who` still match, while lowercase common terms stay case-insensitive."""
    glossary = (
        GlossarySnapshotEntry(
            source_text="You-Know-Who",
            translation="Сам-Знаешь-Кто",
            type=ConceptType.PERSON,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="quidditch",
            translation="квиддич",
            type=ConceptType.FICTIONAL_CONCEPT,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="moon",
            translation="луна",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
        ),
    )

    missing_ykw = _warnings("They feared You-Know-Who.", "Они боялись Тёмного Лорда.", glossary)
    assert any("'You-Know-Who'" in w for w in missing_ykw)
    assert _warnings("They feared You-Know-Who.", "Они боялись Сам-Знаешь-Кого.", glossary) == ()
    assert _warnings("They feared YOU-KNOW-WHO.", "Они боялись Сам-Знаешь-Кого.", glossary) == ()
    assert _warnings("An anti-You-Know-Who league formed.", "Сформировалась лига сопротивления.", glossary) == ()

    # Lowercase non-proper term matches any casing in source.
    missing_q = _warnings("Quidditch was his favourite sport.", "Игра на мётлах была его любимым спортом.", glossary)
    assert any("'quidditch'" in w for w in missing_q)
    assert _warnings("Quidditch was his favourite sport.", "Квиддич был его любимым спортом.", glossary) == ()

    # Lowercase common term still respects hyphen boundaries.
    assert _warnings("He wore half-moon glasses.", "Он носил очки-половинки.", glossary) == ()
    missing_moon = _warnings("The full Moon rose.", "Полное светило взошло.", glossary)
    assert any("'moon'" in w for w in missing_moon)

    # Lowercase-initial PERSON/PLACE/ORGANIZATION entries also match sentence-initial capitalization.
    proper_lower = (
        GlossarySnapshotEntry(
            source_text="van Helsing",
            translation="ван Хельсинг",
            type=ConceptType.PERSON,
            status=TermStatus.APPROVED,
        ),
    )
    missing_vh = _warnings("Van Helsing walked in.", "Профессор вошёл в комнату.", proper_lower)
    assert any("'van Helsing'" in w for w in missing_vh)
    assert _warnings("Van Helsing walked in.", "Ван Хельсинг вошёл в комнату.", proper_lower) == ()


def test_glossary_validator_poem_softens_multiword_spans_without_unmasking_nested_terms() -> None:
    """MR 6: in `BlockType.POEM`, softened multi-word spans still cover nested shorter terms."""
    glossary = (
        GlossarySnapshotEntry(
            source_text="Sorting",
            translation="Распределение",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="The Sorting Hat",
            translation="Распределяющая шляпа",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="the Great Hall",
            translation="Большой зал",
            type=ConceptType.PLACE,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="O'Brien",
            translation="О’Брайен",
            type=ConceptType.PERSON,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="You-Know-Who",
            translation="Сам-Знаешь-Кто",
            type=ConceptType.PERSON,
            status=TermStatus.APPROVED,
        ),
    )

    # Multi-word terms in POEM are softened and still mask nested `Sorting`.
    assert (
        _warnings(
            "Inside the Great Hall sang the Sorting Hat.",
            "Под сводом зала пел волшебный наш колпак.",
            glossary,
            block_type=BlockType.POEM,
        )
        == ()
    )

    # Same text in PARAGRAPH still warns on both multi-word terms (and still masks nested `Sorting`).
    prose = _warnings(
        "Inside the Great Hall sang the Sorting Hat.",
        "Под сводом зала пел волшебный наш колпак.",
        glossary,
        block_type=BlockType.PARAGRAPH,
    )
    assert len(prose) == 2
    assert any("'The Sorting Hat'" in w for w in prose)
    assert any("'the Great Hall'" in w for w in prose)
    assert not any("'Sorting'" in w for w in prose)

    # Single-token apostrophe/hyphenated terms in POEM are NOT treated as multi-word and still warn.
    poem_single = _warnings(
        "O'Brien spoke of You-Know-Who beside the Sorting Hat.",
        "Путник вспомнил Тёмного Лорда рядом с волшебным колпаком.",
        glossary,
        block_type=BlockType.POEM,
    )
    assert any('"O\'Brien"' in w for w in poem_single)
    assert any("'You-Know-Who'" in w for w in poem_single)
    assert not any("'The Sorting Hat'" in w for w in poem_single)
    assert not any("'Sorting'" in w for w in poem_single)


def test_glossary_validator_softens_multiword_terms_in_detected_verse_stanzas_and_multiline_blocks() -> None:
    """MR Q3: PARAGRAPH/QUOTE verse stanzas and multiline verse blocks get POEM multi-word softening."""
    glossary = (
        GlossarySnapshotEntry(
            source_text="Sorting",
            translation="Распределение",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="The Sorting Hat",
            translation="Распределяющая шляпа",
            type=ConceptType.TERM,
            status=TermStatus.APPROVED,
        ),
        GlossarySnapshotEntry(
            source_text="Hogwarts",
            translation="Хогвартс",
            type=ConceptType.PLACE,
            status=TermStatus.APPROVED,
        ),
    )

    # 1. Multi-block PARAGRAPH verse stanza: multi-word `The Sorting Hat` is softened and still masks `Sorting`,
    #    while single-word `Hogwarts` still warns and prose outside the stanza still warns on multi-word terms.
    for verse_type in (BlockType.PARAGRAPH, BlockType.QUOTE):
        prose_before = make_block(
            order=0,
            text="The Sorting Hat sat on the stool in silence.",
            type=BlockType.PARAGRAPH,
        )
        line1 = make_block(
            order=1,
            text="‘Oh, you may not think I’m pretty,",
            type=verse_type,
        )
        line2 = make_block(
            order=2,
            text="So put on the Sorting Hat and hear",
            type=verse_type,
        )
        line3 = make_block(
            order=3,
            text="What Hogwarts holds for every soul",
            type=verse_type,
        )
        line4 = make_block(
            order=4,
            text="And never have a fear!’",
            type=verse_type,
        )
        unit = make_unit((prose_before, line1, line2, line3, line4))
        payload = make_response(
            (
                make_block_result(prose_before, translated_text="Колпак сидел на табурете молча."),
                make_block_result(line1, translated_text="«О, пусть на вид я некрасива,"),
                make_block_result(line2, translated_text="Надень колпак и внемли мне,"),
                make_block_result(line3, translated_text="Что замок держит для души,"),
                make_block_result(line4, translated_text="Забудь про страхи в тишине!»"),
            )
        )
        warnings = translation_quality_warnings(
            payload,
            unit=unit,
            target_language="ru",
            mandatory_glossary=glossary,
        )
        # Prose block 0 still warns on `The Sorting Hat`.
        assert any(prose_before.id in w and "'The Sorting Hat'" in w for w in warnings), verse_type
        # Verse line 2 (`The Sorting Hat` softened + masks `Sorting`) emits NO warning.
        assert not any(line2.id in w for w in warnings), (verse_type, warnings)
        # Verse line 3 (single-word `Hogwarts` missing) STILL warns.
        assert any(line3.id in w and "'Hogwarts'" in w for w in warnings), (verse_type, warnings)

        # Single-block payload (as called by TranslationResultValidator._result) still sees the full unit stanza.
        single_line2 = make_response(
            (make_block_result(line2, translated_text="Надень колпак и внемли мне,"),)
        )
        assert (
            translation_quality_warnings(
                single_line2,
                unit=unit,
                target_language="ru",
                mandatory_glossary=glossary,
            )
            == ()
        )

    # 2. Single multiline QUOTE verse block (`is_multiline_verse_block`) softens multi-word terms.
    multiline = make_block(
        order=0,
        text=(
            "Enter, stranger, hear the Sorting Hat\n"
            "Of what awaits the sin of greed,\n"
            "For those who take, but do not earn,\n"
            "Must pay most dearly in their turn."
        ),
        type=BlockType.QUOTE,
    )
    multiline_unit = make_unit((multiline,))
    multiline_payload = make_response(
        (
            make_block_result(
                multiline,
                translated_text=(
                    "Войди, чужак, послушай мой колпак,\n"
                    "Что ждёт того, кто алчностью томим,\n"
                    "Кто лишь берёт, не потрудившись сам,\n"
                    "Заплатит сполна делам своим."
                ),
            ),
        )
    )
    assert (
        translation_quality_warnings(
            multiline_payload,
            unit=multiline_unit,
            target_language="ru",
            mandatory_glossary=glossary,
        )
        == ()
    )

    # 3. Single-line non-verse QUOTE block with multi-word term STILL warns.
    prose_quote = _warnings(
        "The Sorting Hat will decide your fate.",
        "Волшебный колпак решит твою судьбу.",
        glossary,
        block_type=BlockType.QUOTE,
    )
    assert len(prose_quote) == 1 and "'The Sorting Hat'" in prose_quote[0]


