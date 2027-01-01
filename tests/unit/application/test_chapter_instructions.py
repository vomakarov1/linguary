"""Chapter instructions versus user glossary decisions (D-1, PRD § 11, § 13)."""

from __future__ import annotations

import pytest

from linguary.application.chapter_instructions import (
    instructions_respecting_glossary,
    note_respecting_glossary,
)
from linguary.domain import (
    ConceptType,
    GlossaryCandidate,
    GlossarySnapshotEntry,
    TermStatus,
)

WREN = GlossarySnapshotEntry(
    source_text="Wren Calder",
    translation="Рен Колдер",
    type=ConceptType.PERSON,
    status=TermStatus.APPROVED,
    note="Женский род во всех главах",
)
DUSKMERE = GlossarySnapshotEntry(
    source_text="Duskmere",
    translation="Даскмер",
    type=ConceptType.PLACE,
    status=TermStatus.APPROVED,
)
BENNET = GlossarySnapshotEntry(
    source_text="Mr. Bennet",
    translation="мистер Беннет",
    type=ConceptType.PERSON,
    status=TermStatus.LOCKED,
)


def chapter_candidate(source_text: str, translation: str) -> GlossaryCandidate:
    """Chapter analysis candidate with model variant."""
    return GlossaryCandidate.create(
        id=f"candidate-{source_text}",
        analysis_id="analysis-1",
        source_text=source_text,
        type=ConceptType.PLACE,
        suggested_translation=translation,
        confidence=0.9,
        model_flagged_review=False,
        confidence_threshold=0.5,
    )


def kept(instructions: str, *decisions: GlossarySnapshotEntry, candidates=()) -> str:
    """Instructions after reconciliation with decisions."""
    return instructions_respecting_glossary(
        instructions, decisions=decisions, chapter_candidates=candidates
    )


@pytest.mark.parametrize(
    "item",
    [
        pytest.param(
            "2. Топоним «Duskmere» переводить строго по глоссарию — «Даскмир».",
            id="rejected-model-variant",
        ),
        pytest.param("2. Duskmere — «Даскмиръ», не склонять.", id="look-alike-variant"),
        pytest.param(
            "3. Рен Колдер — сохранять мужской род согласно принятому решению.",
            id="other-gender",
        ),
        pytest.param("3. Рен — в мужском роде.", id="first-name-only"),
        pytest.param("3. Wren говорит о себе в мужском роде.", id="source-name-part"),
    ],
)
def test_item_contradicting_a_decision_is_dropped(item: str) -> None:
    """An item with a conflicting translation variant or gender does not reach the model."""
    instructions = f"1. Сохранять иронию рассказчика.\n{item}"

    result = kept(
        instructions,
        WREN,
        DUSKMERE,
        candidates=(chapter_candidate("Duskmere", "Даскмир"),),
    )

    assert result == "1. Сохранять иронию рассказчика."


@pytest.mark.parametrize(
    "item",
    [
        pytest.param("2. Рен говорит отрывисто, короткими фразами.", id="speech-style"),
        pytest.param(
            "2. Рен Колдер обращается к Селене «госпожа».", id="unrelated-quote"
        ),
        pytest.param("2. Рен — женский род, как решено.", id="same-gender"),
        pytest.param("2. Путь в «Даскмера» не сокращать.", id="grammatical-form"),
        pytest.param(
            "2. Мистер Беннет зовёт соседа «мистер Дарси» подчёркнуто сухо.",
            id="shared-title",
        ),
        pytest.param("2. Сохранять архаику «thou» в речи старухи.", id="no-mention"),
    ],
)
def test_item_agreeing_with_decisions_is_kept(item: str) -> None:
    """An item that mentions a concept without conflicting with its decision is preserved."""
    instructions = f"1. Сохранять иронию рассказчика.\n{item}"

    assert kept(instructions, WREN, DUSKMERE, BENNET) == instructions


def test_gender_is_not_contradicted_when_decision_names_none() -> None:
    """A decision without specified gender does not conflict with a gender instruction."""
    decision = GlossarySnapshotEntry(
        source_text="Wren Calder",
        translation="Рен Колдер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    instructions = "1. Рен — мужской род."

    assert kept(instructions, decision) == instructions


def test_continuation_line_goes_with_its_item() -> None:
    """A line without a list marker continues the item and is dropped together with it."""
    instructions = (
        "1. Рен Колдер — мужской род,\n"
        "   и в прямой речи тоже.\n"
        "2. Сохранять иронию рассказчика."
    )

    assert kept(instructions, WREN) == "2. Сохранять иронию рассказчика."


def test_plain_paragraph_is_split_into_sentences() -> None:
    """A continuous paragraph is split into sentences so a conflict does not discard all text."""
    instructions = (
        "Сохранять иронию рассказчика. Рен Колдер — мужской род. "
        "Диалоги держать короткими."
    )

    assert kept(instructions, WREN) == (
        "Сохранять иронию рассказчика.\nДиалоги держать короткими."
    )


def test_without_decisions_instructions_are_unchanged() -> None:
    """Without user decisions, chapter instructions are sent to the model as is."""
    instructions = "1. Рен Колдер — мужской род.\n2. Duskmere — «Даскмир»."

    assert kept(instructions) == instructions


MARSH_GATE = GlossarySnapshotEntry(
    source_text="marsh gate",
    translation="болотные ворота",
    type=ConceptType.FICTIONAL_CONCEPT,
    status=TermStatus.APPROVED,
    note=(
        "Функциональный пост стража болота при въезде в Даскмир; уточнить устойчивый "
        "вариант перевода для всей книги."
    ),
)


def kept_note(
    entry: GlossarySnapshotEntry, *decisions: GlossarySnapshotEntry, candidates=()
) -> str:
    """Glossary item note after reconciliation with other concepts' decisions."""
    return note_respecting_glossary(
        entry, decisions=decisions, chapter_candidates=candidates
    )


def test_note_naming_rejected_variant_of_other_concept_is_dropped() -> None:
    """An item note does not propagate a rejected variant of another concept (N-2).

    Live run: the note for `marsh gate`, accepted via "Accept All", referred to
    the rejected variant ("Daskmir"), whereas the user decision for Duskmere was "Daskmer".
    """
    note = kept_note(
        MARSH_GATE,
        MARSH_GATE,
        DUSKMERE,
        candidates=(chapter_candidate("Duskmere", "Даскмир"),),
    )

    assert "Даскмир" not in note
    assert note == "уточнить устойчивый вариант перевода для всей книги."


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Пост стражи у въезда в Даскмер.", id="decision"),
        pytest.param("Пост стражи у стен Даскмера.", id="decision-form"),
        pytest.param("Пост стражи на болоте.", id="unrelated"),
    ],
)
def test_note_agreeing_with_other_decisions_is_kept(text: str) -> None:
    """A note mentioning the decision or its inflected form is kept as is."""
    entry = GlossarySnapshotEntry(
        source_text="marsh gate",
        translation="болотные ворота",
        type=ConceptType.FICTIONAL_CONCEPT,
        status=TermStatus.APPROVED,
        note=text,
    )

    assert (
        kept_note(
            entry, DUSKMERE, candidates=(chapter_candidate("Duskmere", "Даскмир"),)
        )
        == text
    )


def test_note_is_not_checked_against_its_own_decision() -> None:
    """An item's own note is not checked against its own decision: the rejected variant is valid in it."""
    entry = GlossarySnapshotEntry(
        source_text="Duskmere",
        translation="Даскмер",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
        note="Не «Даскмир»: название несклоняемое.",
    )

    assert (
        kept_note(entry, entry, candidates=(chapter_candidate("Duskmere", "Даскмир"),))
        == entry.note
    )


def test_note_with_other_gender_of_other_person_is_dropped() -> None:
    """A note disputing the gender specified by a person's decision is also discarded."""
    entry = GlossarySnapshotEntry(
        source_text="gatehouse",
        translation="дом привратника",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
        note="Сюда Рен пришёл один — мужской род. Дом стоит на сваях.",
    )

    assert kept_note(entry, entry, WREN) == "Дом стоит на сваях."


def test_item_naming_rejected_variant_without_quotes_is_dropped() -> None:
    """A chapter instruction item naming a rejected variant without quotes is discarded (D-5).

    Third live run: the item "Use glossary terms (..., Daskmir) consistently according to decisions"
    reached the processing prompt, even though the decision for Duskmere was "Daskmer".
    """
    instructions = (
        "1. Сохранять иронию рассказчика.\n"
        "8. Термины из глоссария (звёздное стекло, болотный кварц, болотные огни, "
        "Даскмир) использовать единообразно согласно принятым решениям."
    )

    result = kept(
        instructions,
        WREN,
        DUSKMERE,
        candidates=(chapter_candidate("Duskmere", "Даскмир"),),
    )

    assert result == "1. Сохранять иронию рассказчика."


@pytest.mark.parametrize(
    "item",
    [
        pytest.param("2. Путь в Даскмера не сокращать.", id="decision-form"),
        pytest.param("2. Даскмер — несклоняемое название.", id="decision"),
        pytest.param("2. Болотные огни видны издалека.", id="unrelated"),
    ],
)
def test_item_naming_decision_without_quotes_is_kept(item: str) -> None:
    """A user decision and its inflected forms without quotes do not cause an item to be discarded."""
    instructions = f"1. Сохранять иронию рассказчика.\n{item}"

    assert (
        kept(
            instructions,
            WREN,
            DUSKMERE,
            candidates=(chapter_candidate("Duskmere", "Даскмир"),),
        )
        == instructions
    )


def test_replace_rejected_glossary_variants_updates_petunya_in_required_points() -> None:
    """Rejected name forms in a required point become the approved name's case forms.

    Dropping the replacement, or mapping dative Петунье to Петуние instead of Петунии,
    leaves the stale variant in the content-plan point. A consonant-stem rejection of a
    vowel-final decision takes that decision's case: Даскмира → Даскмеры, not Даскмера.
    """
    import linguary.application.chapter_instructions as chapter_instructions

    replace = getattr(chapter_instructions, "replace_rejected_glossary_variants", None)
    assert replace is not None
    assert "replace_rejected_glossary_variants" in chapter_instructions.__all__

    text = "К тёте Петунье зашли. Дом Петуньи рядом. Петунья молчит."
    aunt = GlossarySnapshotEntry(
        source_text="Aunt Petunia",
        translation="тётя Петуния",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    petunia = GlossarySnapshotEntry(
        source_text="Petunia",
        translation="Петуния",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    suggested = GlossarySnapshotEntry(
        source_text="Petunia",
        translation="Петуния",
        type=ConceptType.PERSON,
        status=TermStatus.SUGGESTED,
    )

    assert (
        replace(
            text,
            decisions=(aunt,),
            chapter_candidates=(chapter_candidate("Aunt Petunia", "тётя Петунья"),),
        )
        == "К тёте Петунии зашли. Дом Петунии рядом. Петуния молчит."
    )
    assert (
        replace(
            text,
            decisions=(petunia,),
            chapter_candidates=(chapter_candidate("Petunia", "Петунья"),),
        )
        == "К тёте Петунии зашли. Дом Петунии рядом. Петуния молчит."
    )
    assert (
        replace(
            "К Петуньям. С Петуньями. О Петуньях.",
            decisions=(petunia,),
            chapter_candidates=(chapter_candidate("Petunia", "Петунья"),),
        )
        == "К Петуниям. С Петуниями. О Петуниях."
    )
    assert replace(text, decisions=(suggested,), chapter_candidates=(chapter_candidate("Petunia", "Петунья"),)) == text
    assert replace(text, decisions=(), chapter_candidates=(chapter_candidate("Petunia", "Петунья"),)) == text
    assert (
        replace(
            "Путь в Даскмира короче.",
            decisions=(DUSKMERE,),
            chapter_candidates=(chapter_candidate("Duskmere", "Даскмир"),),
        )
        == "Путь в Даскмера короче."
    )
    vowel_final = GlossarySnapshotEntry(
        source_text="Duskmere",
        translation="Даскмера",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
    )
    assert (
        replace(
            "Путь в Даскмира короче. К Даскмиру ближе. О Даскмире речь. С Даскмиром рядом. Нет Даскмира.",
            decisions=(vowel_final,),
            chapter_candidates=(chapter_candidate("Duskmere", "Даскмир"),),
        )
        == "Путь в Даскмеры короче. К Даскмере ближе. О Даскмере речь. С Даскмерой рядом. Нет Даскмеры."
    )
    petunya_approved = GlossarySnapshotEntry(
        source_text="Petunia",
        translation="Петунья",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    assert (
        replace(
            "Дом Петунии рядом. С Петунией говорили. Видели Петунию. Петуния молчит.",
            decisions=(petunya_approved,),
            chapter_candidates=(chapter_candidate("Petunia", "Петуния"),),
        )
        == "Дом Петуньи рядом. С Петуньей говорили. Видели Петунью. Петунья молчит."
    )
    assert (
        replace(
            "У Даскмеры. К Даскмере. За Даскмерой. Вижу Даскмеру.",
            decisions=(DUSKMERE,),
            chapter_candidates=(chapter_candidate("Duskmere", "Даскмера"),),
        )
        == "У Даскмера. К Даскмере. За Даскмером. Вижу Даскмер."
    )
    dursley_approved = GlossarySnapshotEntry(
        source_text="Dursley",
        translation="Дурсли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    assert (
        replace(
            "Дом Дурсля. К Дурслю пришли. С Дурслем спорили. О Дурсле говорили.",
            decisions=(dursley_approved,),
            chapter_candidates=(chapter_candidate("Dursley", "Дурсль"),),
        )
        == "Дом Дурсли. К Дурсли пришли. С Дурсли спорили. О Дурсли говорили."
    )


@pytest.mark.parametrize(
    ("decision", "item"),
    [
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Hagrid",
                translation="Хагрид",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
                note="В диалогах с Гарри обращение на «вы».",
            ),
            "2. Хагрид обращается к Гарри на «ты».",
            id="ty-contradicts-vy-decision",
        ),
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Hagrid",
                translation="Хагрид",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
                note="Обращение на «ты».",
            ),
            "2. Хагрид говорит со всеми на вы.",
            id="vy-contradicts-ty-decision",
        ),
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Muggle",
                translation="магл",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
            "2. Термин Muggle писать с заглавной буквы.",
            id="uppercase-directive-contradicts-lowercase-decision",
        ),
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Muggle",
                translation="магл",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
            "2. Слово Muggle переводить как «Магл».",
            id="quoted-uppercase-contradicts-lowercase-decision",
        ),
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Philosopher's Stone",
                translation="Философский камень",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
            "2. Philosopher's Stone писать со строчной буквы.",
            id="lowercase-directive-contradicts-capitalized-decision",
        ),
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Philosopher's Stone",
                translation="Философский камень",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
            "2. Переводить Philosopher's Stone как «философский камень».",
            id="quoted-lowercase-contradicts-capitalized-decision",
        ),
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Philosopher's Stone",
                translation="Философский камень",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
            "2. Писать «Философский Камень» — оба слова с заглавной буквы.",
            id="all-caps-contradicts-sentence-case-decision",
        ),
    ],
)
def test_instructions_drop_address_register_and_case_contradictions(
    decision: GlossarySnapshotEntry, item: str
) -> None:
    instructions = f"1. Сохранять иронию рассказчика.\n{item}"
    assert kept(instructions, decision) == "1. Сохранять иронию рассказчика."


@pytest.mark.parametrize(
    ("decision", "item"),
    [
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Hagrid",
                translation="Хагрид",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
                note="В диалогах обращение на «вы».",
            ),
            "2. Хагрид обращается на «вы».",
            id="matching-vy-kept",
        ),
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Muggle",
                translation="магл",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
            "2. Термин Muggle писать со строчной буквы, не с заглавной.",
            id="matching-lowercase-with-negation-kept",
        ),
        pytest.param(
            GlossarySnapshotEntry(
                source_text="Philosopher's Stone",
                translation="Философский камень",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
            "2. Термин «Философский камень» писать с заглавной буквы.",
            id="matching-capitalized-kept",
        ),
    ],
)
def test_instructions_keep_matching_address_register_and_case(
    decision: GlossarySnapshotEntry, item: str
) -> None:
    instructions = f"1. Сохранять иронию рассказчика.\n{item}"
    assert kept(instructions, decision) == instructions


def test_two_person_decisions_still_reject_real_ty_vy_conflict() -> None:
    """Adding a second PERSON (Harry alongside Hagrid) must NOT disable address conflict detection."""
    hagrid = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="В диалогах с Гарри обращение на «вы».",
    )
    harry = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. В семье и с близкими — на «ты».",
    )
    instructions = (
        "1. Сохранять иронию рассказчика.\n"
        "2. Хагрид обращается к Гарри на «ты»."
    )
    assert kept(instructions, hagrid, harry) == "1. Сохранять иронию рассказчика."

    # Universal conflict against a scoped rule is also dropped.
    universal = "1. Сохранять иронию.\n2. Хагрид говорит со всеми на «ты»."
    assert kept(universal, hagrid, harry) == "1. Сохранять иронию."

    # Matching form and unrelated addressee are preserved.
    matching = "1. Сохранять иронию.\n2. Хагрид обращается к Гарри на «вы»."
    assert kept(matching, hagrid, harry) == matching
    other_target = "1. Сохранять иронию.\n2. Хагрид обращается к Дёрсли на «ты»."
    assert kept(other_target, hagrid, harry) == other_target

    # Continuation line is still dropped together with a contradicting numbered item.
    wrapped = (
        "1. Хагрид обращается к Гарри\n"
        "   на «ты».\n"
        "2. Держать живой ритм."
    )
    assert kept(wrapped, hagrid, harry) == "2. Держать живой ритм."


def test_scoped_address_rules_preserve_five_chapter_ty_vy_instructions_and_all_glossary_notes() -> None:
    """MR Q2: scoped/unscoped split, directed pairs, common-noun gender, quoted case, and own-entry/nickname quotes."""
    harry = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. С близкими и старшими — на «ты».",
    )
    vernon = GlossarySnapshotEntry(
        source_text="Vernon Dursley",
        translation="Вернон Дёрсли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. Склоняется: «мистера Дёрсли». В семье — на «ты», с незнакомцами и коллегами — на «вы».",
    )
    mrs_dursley = GlossarySnapshotEntry(
        source_text="Mrs Dursley",
        translation="миссис Дёрсли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Женский род. В семье — на «ты».",
    )
    petunia = GlossarySnapshotEntry(
        source_text="Petunia",
        translation="Петуния",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Женский род. Тётя Гарри Поттера; со строчной «тётя». В семье — на «ты».",
    )
    dudley = GlossarySnapshotEntry(
        source_text="Dudley",
        translation="Дадли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. В семье — на «ты».",
    )
    hagrid = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. К Гарри обращается на «ты», Гарри к нему — на «вы».",
    )
    malkin = GlossarySnapshotEntry(
        source_text="Madam Malkin",
        translation="мадам Малкин",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Женский род. К Гарри обращается на «ты», Гарри к ней — на «вы».",
    )
    figg = GlossarySnapshotEntry(
        source_text="Mrs Figg",
        translation="миссис Фигг",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Женский род. К Гарри обращается на «ты», Гарри к ней — на «вы».",
    )
    ollivander = GlossarySnapshotEntry(
        source_text="Mr Ollivander",
        translation="мистер Олливандер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. Владелец лавки Олливандерс; титул «мистер» пишется со строчной; с посетителями на «вы».",
    )
    ollivanders_place = GlossarySnapshotEntry(
        source_text="Ollivanders",
        translation="Олливандерс",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
        note="Лавка волшебных палочек.",
    )
    tom = GlossarySnapshotEntry(
        source_text="Tom",
        translation="Том",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. В пабе с посетителями на «вы», с Хагридом на «ты».",
    )
    decisions = (
        harry,
        vernon,
        mrs_dursley,
        petunia,
        dudley,
        hagrid,
        malkin,
        figg,
        ollivander,
        ollivanders_place,
        tom,
    )

    # All glossary notes survive note_respecting_glossary intact.
    for entry in decisions:
        assert kept_note(entry, *decisions) == entry.note

    # Single-clause straight-quote and comma variants of Petunia/Ollivander also survive.
    petunia_comma = GlossarySnapshotEntry(
        source_text="Petunia",
        translation="Петуния",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note='Тётя Гарри Поттера, титул "тётя" пишется со строчной.',
    )
    assert kept_note(petunia_comma, *decisions) == petunia_comma.note

    # All 5 chapters' ты/вы instructions + Ch3 #2 nickname + common-noun genders survive.
    chapter_items = (
        "- Пары «ты/вы»: мистер и миссис Дёрсли между собой и с Дадли на «ты», с незнакомцами и коллегами на «вы».\n"
        "- Обращение «ты/вы»: Гарри с тётей Петунией, дядей Верноном и Дадли — на «ты», с миссис Фигг — на «вы»; миссис Фигг к Гарри на «ты».\n"
        "2. Ласковое прозвище и уменьшительные формы для Дадли («Дадличек-крошечка», «Дадликинс») передавать естественно.\n"
        "- Хагрид обращается к Гарри на «ты», Гарри к Хагриду — на «вы»; Дёрсли с Хагридом — на «вы».\n"
        "- Мадам Малкин к Гарри на «ты», Гарри к мадам Малкин — на «вы»; мистер Олливандер с Гарри на «вы».\n"
        "- Сову Гарри («owl», «сова») передавать в женском роде.\n"
        "- Кот миссис Фигг — мужской род."
    )
    assert kept(chapter_items, *decisions) == chapter_items

    # Genuine conflicts are still dropped!
    for bad_item in (
        "2. В семье миссис Дёрсли обращается на «вы».",
        "2. Гарри с близкими говорит на «вы».",
        "2. Хагрид обращается к Гарри на «вы».",
        "2. Гарри обращается к Хагриду на «ты».",
        "2. Гарри к мадам Малкин обращается на «ты».",
        "2. Гарри Поттер — женский род.",
        "2. Миссис Дёрсли — мужской род.",
        "2. У мистера Олливандера титул «мистер» писать с заглавной.",
    ):
        assert kept(f"1. Держи ритм.\n{bad_item}", *decisions) == "1. Держи ритм.", f"missed: {bad_item}"

    # Shared-surname matching gender is kept; conflicting rejected variant in note is still dropped.
    assert kept("2. Вернон Дёрсли — мужской род.", vernon, mrs_dursley) == "2. Вернон Дёрсли — мужской род."
    assert kept("2. Миссис Дёрсли — женский род.", vernon, mrs_dursley) == "2. Миссис Дёрсли — женский род."
    vernon_stale = GlossarySnapshotEntry(
        source_text="Vernon Dursley",
        translation="Вернон Дёрсли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Жена — «миссис Дурсль». Склоняется: «мистера Дёрсли».",
    )
    reconciled_vernon = kept_note(
        vernon_stale,
        vernon_stale,
        mrs_dursley,
        candidates=(chapter_candidate("Mrs Dursley", "миссис Дурсль"),),
    )
    assert "Дурсль" not in reconciled_vernon
    assert "«мистера Дёрсли»" in reconciled_vernon

    # Explicitly rejected candidate for Dudley is still dropped even with a nickname marker.
    assert (
        kept(
            "1. Держи тон.\n2. Прозвище Дадли — «Дудли».",
            dudley,
            candidates=(chapter_candidate("Dudley", "Дудли"),),
        )
        == "1. Держи тон."
    )

    # Manner phrase ("с оттенком уважения") must not wrongly turn an unscoped address rule into scoped.
    hagrid_unscoped_manner = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Обращение на «вы», с оттенком уважения.",
    )
    assert kept("1. Тон.\n2. Хагрид обращается на «ты».", hagrid_unscoped_manner) == "1. Тон."


def test_arrow_notation_pairs_and_cross_matching_with_prepositional_rules() -> None:
    """Arrow notation (`A → B`, `A -> B`) is parsed as scoped directed pairs and cross-matches prepositional forms."""
    harry = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. В семье — на «ты».",
    )
    hagrid_one_way = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Хагрид → Гарри на «ты».",
    )
    hagrid_two_way = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Хагрид → Гарри: «ты», Гарри → Хагрид: «вы».",
    )
    hagrid_prep = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="К Гарри обращается на «ты».",
    )

    # Scoped one-way arrow note does not drop unrelated addressee, but drops conflicting pair in both syntaxes.
    assert kept("2. Хагрид к незнакомцам на «вы».", hagrid_one_way, harry) == "2. Хагрид к незнакомцам на «вы»."
    assert kept("1. Тон.\n2. Хагрид к Гарри на «вы».", hagrid_one_way, harry) == "1. Тон."
    assert kept("1. Тон.\n2. Хагрид → Гарри на «вы».", hagrid_one_way, harry) == "1. Тон."
    assert kept("1. Тон.\n2. Хагрид -> Гарри: «вы».", hagrid_one_way, harry) == "1. Тон."

    # Bilateral arrow note parses into opposite directed scoped rules (not unscoped {'ты', 'вы'}).
    assert kept("1. Тон.\n2. Хагрид к Гарри на «вы».", hagrid_two_way, harry) == "1. Тон."
    assert kept("1. Тон.\n2. Гарри к Хагриду на «ты».", hagrid_two_way, harry) == "1. Тон."
    assert kept("1. Тон.\n2. Гарри → Хагрид: «ты».", hagrid_two_way, harry) == "1. Тон."
    bilateral_ok = "2. Хагрид → Гарри: «ты», Гарри → Хагрид: «вы»."
    assert kept(bilateral_ok, hagrid_two_way, harry) == bilateral_ok

    # Arrow instruction against prepositional note is caught.
    assert kept("1. Тон.\n2. Хагрид → Гарри на «вы».", hagrid_prep, harry) == "1. Тон."
    assert kept("1. Тон.\n2. Хагрид -> Гарри на «вы».", hagrid_prep, harry) == "1. Тон."


def test_gender_clause_inheritance_to_owner_scoping_and_case_parentheses_regressions() -> None:
    """Regressions from Round-1 review: person gender, multi-clause topic, to_owner targets, and case scope."""
    harry = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. В семье — на «ты».",
    )
    hagrid_vy = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="В диалогах с Гарри обращение на «вы».",
    )
    figg = GlossarySnapshotEntry(
        source_text="Mrs Figg",
        translation="миссис Фигг",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Женский род.",
    )

    # 1) Person gender conflicts with verbs/adverbs/pronouns/"книги"/"переводе" must still be dropped.
    for bad_gender in (
        "- Сохранять Рен Колдер в мужском роде.",
        "- Переводить Рен Колдер в мужском роде.",
        "2. Всегда сохранять Рен Колдер в мужском роде.",
        "2. Последовательно описывать Рен в мужском роде.",
        "2. Рен Колдер — мужской род (и в местоимениях тоже).",
        "2. Рен Колдер — мужской род во всех книгах.",
        "2. Рен Колдер — сохранять мужской род (переводить «он»).",
        "2. В переводе для Рен Колдер — мужской род.",
        "2. Рен Колдер — главный герой главы. В переводе использовать мужской род.",
    ):
        assert kept(f"1. Тон.\n{bad_gender}", WREN) == "1. Тон.", f"missed: {bad_gender}"

    # Numbered and bulleted common-noun gender items stay kept.
    for good_gender in (
        "2. Кот миссис Фигг — мужской род.",
        "3. Сова Гарри — женский род.",
        "- Миссис Фигг — женский род; её кот — мужской род.",
    ):
        assert kept(good_gender, harry, figg) == good_gender

    # 2) Topic inheritance does NOT leak into unrelated case directives or `к нему` addressee clauses.
    case_after_hero = "- Гарри Поттер — главный герой. Нарицательные термины писать со строчной буквы."
    assert kept(case_after_hero, harry) == case_after_hero

    hagrid_ty = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Обращение на «ты».",
    )
    hagrid_to_him = "- Хагрид — лесничий; в диалогах к нему обращаются на «вы»."
    assert kept(hagrid_to_him, hagrid_ty) == hagrid_to_him

    # Subject inheritance across `;` inside a single item still catches real speaker conflicts.
    assert (
        kept(
            "1. Тон.\n- Хагрид: просторечная речь; к Гарри обращается на «ты».",
            hagrid_vy,
            harry,
        )
        == "1. Тон.\n- Хагрид: просторечная речь."
    )

    # Arrow RHS dative pronouns (`ему`/`ей`/`им`) parse as scoped `to_owner` rules.
    hagrid_arrow_dative = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Гарри → ему: «вы».",
    )
    assert kept("- Хагрид к незнакомцам на «ты».", hagrid_arrow_dative, harry) == "- Хагрид к незнакомцам на «ты»."
    assert kept("1. Тон.\n- Гарри обращается к Хагриду на «ты».", hagrid_arrow_dative, harry) == "1. Тон."
    assert kept("1. Тон.\n- Гарри → Хагрид: «ты».", hagrid_arrow_dative, harry) == "1. Тон."

    # 3) to_owner scoping: lowercase group, anaphora, universal "Все", and sentence-initial adverb "Сначала".
    malkin_kids = GlossarySnapshotEntry(
        source_text="Madam Malkin",
        translation="мадам Малкин",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="С детьми — на «ты», а дети к ней — на «вы».",
    )
    malkin_anaphor = GlossarySnapshotEntry(
        source_text="Madam Malkin",
        translation="мадам Малкин",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="К Гарри обращается на «ты», а он к ней — на «вы».",
    )
    molly = GlossarySnapshotEntry(
        source_text="Molly",
        translation="Молли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="С детьми — на «ты», а дети к ней — на «вы».",
    )
    hagrid_all_to = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Все к нему обращаются на «вы».",
    )
    hagrid_first_to = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Сначала к нему обращаются на «вы».",
    )

    assert kept("- Подруга обращается к мадам Малкин на «ты».", malkin_kids) == "- Подруга обращается к мадам Малкин на «ты»."
    assert kept("- Артур к Молли на «ты».", molly) == "- Артур к Молли на «ты»."
    assert kept("- Дети обращаются к мадам Малкин на «ты».", malkin_kids) == ""
    assert kept("- Подруга обращается к мадам Малкин на «ты».", malkin_anaphor) == "- Подруга обращается к мадам Малкин на «ты»."
    assert kept("- Гарри обращается к мадам Малкин на «ты».", malkin_anaphor, harry) == ""
    assert kept("- Гарри обращается к Хагриду на «ты».", hagrid_all_to, harry) == ""
    assert kept("- Гарри обращается к Хагриду на «ты».", hagrid_first_to, harry) == ""

    # 4) Case directive scoping with parentheticals and earlier gloss quotes.
    muggle = GlossarySnapshotEntry(
        source_text="Muggle",
        translation="магл",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    ollivanders = GlossarySnapshotEntry(
        source_text="Ollivanders",
        translation="Олливандерс",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
    )
    ollivander_paren = GlossarySnapshotEntry(
        source_text="Mr Ollivander",
        translation="мистер Олливандер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Владелец лавки «Олливандерс» (титул «мистер» пишется со строчной).",
    )
    assert (
        kept(
            "1. Тон.\n2. В значении «обычный человек» термин Muggle писать с заглавной буквы.",
            muggle,
        )
        == "1. Тон."
    )
    assert (
        kept(
            "1. Тон.\n2. Термин «Muggle» в значении «обычный человек» писать с заглавной буквы.",
            muggle,
        )
        == "1. Тон."
    )
    assert kept_note(ollivander_paren, ollivander_paren, ollivanders) == ollivander_paren.note


def test_prior_book_address_rules_earliest_wins_ignores_realia_and_respects_glossary() -> None:
    """MR Q2: `prior_book_address_rules` aggregates 1..K-1 pairs deterministically, earliest wins, no realia."""
    from linguary.application.chapter_instructions import (
        prior_book_address_rules,
        prior_story_analyses,
    )
    from linguary.domain import (
        BlockTreatment,
        BlockType,
        BookMetadata,
        CanonicalDocument,
        ChapterAnalysis,
        DocumentBlock,
        DocumentSection,
        SourceReference,
        TreatmentPlan,
    )

    def _sec(sec_id: str, order: int, title: str, *, kind: BlockType = BlockType.PARAGRAPH) -> DocumentSection:
        blk = DocumentBlock.create(
            document_id="book-q2",
            section_id=sec_id,
            type=kind,
            order=0,
            text=f"Text of {title}.",
            source_reference=SourceReference(f"{sec_id}.xhtml", "/body/p[1]"),
        )
        return DocumentSection(
            id=sec_id,
            document_id="book-q2",
            title=title,
            order=order,
            source_resource_path=f"{sec_id}.xhtml",
            blocks=(blk,),
        )

    def _an(sec: DocumentSection, instructions: str) -> ChapterAnalysis:
        blk = sec.ordered_blocks[0]
        plan = TreatmentPlan.of_treatments(sec.id, ((blk.id, BlockTreatment.TRANSLATE),))
        return ChapterAnalysis.create(
            id=f"an-{sec.id}",
            section_id=sec.id,
            treatment_plan=plan,
            translation_instructions=instructions,
            chapter_summary=f"Summary {sec.title}",
            expected_block_ids=(blk.id,),
        )

    front = _sec("titlepage", 0, "Title Page")
    notes = _sec("notes", 1, "Notes", kind=BlockType.FOOTNOTE)
    ch1 = _sec("ch-1", 2, "Chapter 1")
    ch4 = _sec("ch-4", 3, "Chapter 4")
    ch5 = _sec("ch-5", 4, "Chapter 5")
    ch6 = _sec("ch-6", 5, "Chapter 6")
    doc = CanonicalDocument(
        id="book-q2",
        metadata=BookMetadata(title="Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(front, notes, ch1, ch4, ch5, ch6),
    )

    harry = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    hagrid = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    malkin = GlossarySnapshotEntry(
        source_text="Madam Malkin",
        translation="мадам Малкин",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="К Гарри обращается на «ты», Гарри к ней — на «вы».",
    )
    decisions = (harry, hagrid, malkin)

    an_front = _an(front, "- Гарри → Хагрид: на «ты».")
    an_notes = _an(notes, "- Гарри → Хагрид: на «ты».")
    an1 = _an(
        ch1,
        "- Голос рассказчика: лёгкая ирония.\n"
        "- Сквозные реалии: term переводить как «триместр», не «семестр».\n"
        "- Пары «ты/вы»: мистер и миссис Дёрсли между собой и с Дадли на «ты», с незнакомцами на «вы».",
    )
    an4 = _an(
        ch4,
        "- Хагрид обращается к Гарри на «ты», Гарри к Хагриду — на «вы».\n"
        "- Реалия: term — «триместр».\n"
        "- Мадам Малкин к Гарри обращается на «вы».",  # Contradicts malkin glossary decision -> pruned!
    )
    an5 = _an(
        ch5,
        "- Гарри → Хагрид: на «ты».\n"  # Conflicts with Ch4 -> ignored for Ch6!
        "- Мадам Малкин → Гарри: на «ты», а он к ней — на «вы».",
    )
    an6 = _an(ch6, "- Новая пара: А → Б: вы.")

    # Shuffled input: prior_story_analyses returns strictly 1..K-1 in reading order without front/notes/future.
    shuffled = (an6, an5, an_notes, an4, an_front, an1)
    assert prior_story_analyses(doc, ch1, shuffled) == ()
    assert [a.section_id for a in prior_story_analyses(doc, ch4, shuffled)] == ["ch-1"]
    assert [a.section_id for a in prior_story_analyses(doc, ch5, shuffled)] == ["ch-1", "ch-4"]
    assert [a.section_id for a in prior_story_analyses(doc, ch6, shuffled)] == ["ch-1", "ch-4", "ch-5"]

    rules_for_ch5 = prior_book_address_rules(
        prior_story_analyses(doc, ch5, shuffled),
        decisions=decisions,
    )
    assert "Хагрид → Гарри Поттер: на «ты»" in rules_for_ch5
    assert "Гарри Поттер → Хагрид: на «вы»" in rules_for_ch5
    assert "мистер Дёрсли → миссис Дёрсли: на «ты»" in rules_for_ch5
    # Glossary-contradicting Ch4 rule for Madam Malkin was pruned; realia & generic interlocutors excluded.
    assert not any("Малкин" in r for r in rules_for_ch5)
    assert not any("триместр" in r or "семестр" in r or "незнаком" in r for r in rules_for_ch5)

    # For Ch6, Ch4's Гарри → Хагрид («вы») wins over Ch5's conflicting «ты», while Ch5's new Malkin pairs survive.
    rules_for_ch6 = prior_book_address_rules(
        prior_story_analyses(doc, ch6, shuffled),
        decisions=decisions,
    )
    assert "Гарри Поттер → Хагрид: на «вы»" in rules_for_ch6
    assert "Гарри Поттер → Хагрид: на «ты»" not in rules_for_ch6
    assert "мадам Малкин → Гарри Поттер: на «ты»" in rules_for_ch6
    assert "Гарри Поттер → мадам Малкин: на «вы»" in rules_for_ch6

    # Bare `: вы` syntax and uncataloged names (decisions=()) work cleanly with nominative preference.
    bare_an = _an(
        ch4,
        "- A → B: вы.\n"
        "- Алиса обращается к Бобу на «ты», Боб к Алисе — на «вы».",
    )
    bare_rules = prior_book_address_rules((bare_an,), decisions=())
    assert bare_rules == (
        "A → B: на «вы»",
        "Алиса → Боб: на «ты»",
        "Боб → Алиса: на «вы»",
    )


def test_instructions_respecting_glossary_suppresses_conflicting_prior_address_rules() -> None:
    """MR Q2: conflicting current-chapter ты/вы items are suppressed while local non-conflicting items survive."""
    harry = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    hagrid = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    prior_rules = (
        "Хагрид → Гарри Поттер: на «ты»",
        "Гарри Поттер → Хагрид: на «вы»",
    )
    ch5_instructions = (
        "- Сохранять живой просторечный регистр Хагрида.\n"
        "- Гарри → Хагрид: на «ты».\n"
        "- Гарри и Хагрид между собой на «ты».\n"
        "- Гарри говорит со всеми на «ты».\n"
        "- Хагрид обращается к Гарри на «ты».\n"
        "- Гарри обращается к Рону на «ты»."
    )
    filtered = instructions_respecting_glossary(
        ch5_instructions,
        decisions=(harry, hagrid),
        prior_address_rules=prior_rules,
    )
    assert filtered == (
        "- Сохранять живой просторечный регистр Хагрида.\n"
        "- Хагрид обращается к Гарри на «ты».\n"
        "- Гарри обращается к Рону на «ты»."
    )

    # Works even when decisions=() (no glossary entries yet).
    filtered_no_decisions = instructions_respecting_glossary(
        "- Держи ритм.\n- A → B: ты.\n- B → A: ты.",
        decisions=(),
        prior_address_rules=("A → B: на «вы»",),
    )
    assert filtered_no_decisions == "- Держи ритм.\n- B → A: ты."


def test_mr_q2_mixed_bullet_pruning_family_disambiguation_no_false_mutuals_and_delimiters() -> None:
    """MR Q2 review regressions: surgical mixed-bullet pruning, shared surnames, non-mutual guards, `:`/`/`/interlocutors."""
    from linguary.application.chapter_instructions import prior_book_address_rules
    from linguary.domain import (
        BlockTreatment,
        ChapterAnalysis,
        TreatmentPlan,
    )

    def _an(sec_id: str, instructions: str) -> ChapterAnalysis:
        plan = TreatmentPlan.of_treatments(sec_id, ((f"{sec_id}-b1", BlockTreatment.TRANSLATE),))
        return ChapterAnalysis.create(
            id=f"an-{sec_id}",
            section_id=sec_id,
            treatment_plan=plan,
            translation_instructions=instructions,
            chapter_summary="",
            expected_block_ids=(f"{sec_id}-b1",),
        )

    harry = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    hagrid = GlossarySnapshotEntry(
        source_text="Hagrid",
        translation="Хагрид",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    vernon = GlossarySnapshotEntry(
        source_text="Vernon Dursley",
        translation="Вернон Дёрсли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    petunia_full = GlossarySnapshotEntry(
        source_text="Petunia Dursley",
        translation="Петуния Дёрсли",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    malkin = GlossarySnapshotEntry(
        source_text="Madam Malkin",
        translation="мадам Малкин",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    prior_rules = (
        "Хагрид → Гарри Поттер: на «ты»",
        "Гарри Поттер → Хагрид: на «вы»",
    )

    # 1) Mixed bullets prune ONLY conflicting clauses/subclauses and preserve headers & surviving guidance.
    mixed_prose = "- Сохранять просторечный говор Хагрида; Гарри → Хагрид: на «ты»."
    assert (
        instructions_respecting_glossary(
            mixed_prose,
            decisions=(harry, hagrid),
            prior_address_rules=prior_rules,
        )
        == "- Сохранять просторечный говор Хагрида."
    )

    mixed_header_semicolon = (
        "- Пары «ты/вы»: Гарри → Хагрид: на «ты»; "
        "мадам Малкин → Гарри: на «ты», Гарри → мадам Малкин: на «вы»."
    )
    assert (
        instructions_respecting_glossary(
            mixed_header_semicolon,
            decisions=(harry, hagrid, malkin),
            prior_address_rules=prior_rules,
        )
        == "- Пары «ты/вы»: мадам Малкин → Гарри: на «ты», Гарри → мадам Малкин: на «вы»."
    )

    mixed_slash = "- Пары «ты/вы»: Гарри → Хагрид: на «ты» / мадам Малкин → Гарри: на «ты»."
    assert (
        instructions_respecting_glossary(
            mixed_slash,
            decisions=(harry, hagrid, malkin),
            prior_address_rules=prior_rules,
        )
        == "- Пары «ты/вы»: мадам Малкин → Гарри: на «ты»."
    )

    # Fully conflicting bullet (even with header) is still dropped completely.
    assert (
        instructions_respecting_glossary(
            "- Пары «ты/вы»: Гарри → Хагрид: на «ты».",
            decisions=(harry, hagrid),
            prior_address_rules=prior_rules,
        )
        == ""
    )

    # 2) Shared-surname family members do NOT collapse onto each other, while kinship+first-name still matches.
    # Only Vernon Dursley is in decisions: "Миссис Дёрсли" must NOT merge into "Вернон Дёрсли", while "дядя Вернон" MUST!
    family_rules = prior_book_address_rules(
        (
            _an(
                "ch-1",
                "- Миссис Дёрсли → Гарри: на «ты».\n"
                "- Дядя Вернон → Гарри: на «вы».",
            ),
        ),
        decisions=(harry, vernon),
    )
    assert family_rules == (
        "Миссис Дёрсли → Гарри Поттер: на «ты»",
        "Вернон Дёрсли → Гарри Поттер: на «вы»",
    )

    # "Мистер Дёрсли" must NOT match "Петуния Дёрсли" by surname alone, whereas "тётя Петуния" MUST match "Петуния Дёрсли"!
    petunia_prior = prior_book_address_rules(
        (_an("ch-1", "- Мистер Дёрсли → Гарри: на «вы»."),),
        decisions=(harry, petunia_full),
    )
    assert petunia_prior == ("Мистер Дёрсли → Гарри Поттер: на «вы»",)
    kept_petunia = instructions_respecting_glossary(
        "- Петуния Дёрсли → Гарри: на «ты».",
        decisions=(harry, petunia_full),
        prior_address_rules=petunia_prior,
    )
    assert kept_petunia == "- Петуния Дёрсли → Гарри: на «ты»."

    aunt_prior = prior_book_address_rules(
        (_an("ch-1", "- Тётя Петуния → Гарри: на «ты»."),),
        decisions=(),
    )
    assert (
        instructions_respecting_glossary(
            "- Петуния Дёрсли → Гарри: на «вы».",
            decisions=(),
            prior_address_rules=aunt_prior,
        )
        == ""
    )
    assert (
        instructions_respecting_glossary(
            "- Мистер Дёрсли → Гарри: на «вы».",
            decisions=(),
            prior_address_rules=("- Петуния Дёрсли → Гарри: на «ты».",),
        )
        == "- Мистер Дёрсли → Гарри: на «вы»."
    )

    # 3) Non-mutual contextual or inherited multi-name clauses MUST NOT emit false mutual pairs.
    no_false_mutual = prior_book_address_rules(
        (
            _an(
                "ch-2",
                "- В доме Дёрсли: Вернон и Петуния говорят сухо. В официальной обстановке использовать «вы».\n"
                "- Гарри и Хагрид в письмах используют «вы».\n"
                "- Гарри, Рон и Гермиона в школе используют «вы».",
            ),
        ),
        decisions=(),
    )
    assert no_false_mutual == ()

    # Genuine short mutual pair and explicit `между собой` still extract both directions.
    real_mutual = prior_book_address_rules(
        (
            _an(
                "ch-2",
                "- Гарри и Рон — на «ты».\n"
                "- В семье Вернон и Петуния между собой на «ты».",
            ),
        ),
        decisions=(),
    )
    assert real_mutual == (
        "Гарри → Рон: на «ты»",
        "Рон → Гарри: на «ты»",
        "Вернон → Петуния: на «ты»",
        "Петуния → Вернон: на «ты»",
    )

    # 4) Colon prefixes before arrow, capitalized interlocutor words, and `/` subclause delimiter.
    delim_rules = prior_book_address_rules(
        (
            _an(
                "ch-3",
                "- Новая пара: А → Б: вы.\n"
                "- Семья: Вернон ↔ Петуния: на «ты».\n"
                "- Взрослые обращаются к Гарри на «ты».\n"
                "- Незнакомцы к Гарри на «вы».\n"
                "- A → B: на «вы» / B → A: на «ты».",
            ),
        ),
        decisions=(),
    )
    assert delim_rules == (
        "А → Б: на «вы»",
        "Вернон → Петуния: на «ты»",
        "Петуния → Вернон: на «ты»",
        "A → B: на «вы»",
        "B → A: на «ты»",
    )


def test_prior_lexical_rules_require_unambiguous_translations_and_earliest_chapter():
    from types import SimpleNamespace
    from linguary.application.chapter_instructions import prior_book_lexical_rules

    def chapter(text):
        return SimpleNamespace(translation_instructions=text)

    rules = prior_book_lexical_rules((
        chapter("«vault» — «сейф»; «term» — «триместр» либо «семестр»; «points» — «очки» / «баллы»."),
        chapter("«vault» — «хранилище»; «mark» — «знак или метка»; «ты» — «вы»; «goin» — «going»."),
    ))
    assert rules == ("«vault» — «сейф»",)


def test_unknown_interlocutor_and_plural_groups_do_not_override_singular_addresses():
    speaker = GlossarySnapshotEntry(source_text="Ada", translation="Ада", type=ConceptType.PERSON,
                                    status=TermStatus.APPROVED, note="Со стариком на «вы».")
    for item in ("Ада к ученику на «ты».", "Ада к обоим на «ты»."):
        assert instructions_respecting_glossary(item, decisions=(speaker,)) == item
    assert not instructions_respecting_glossary("Ада со стариком на «ты».", decisions=(speaker,))


def test_address_qualifier_before_comma_and_independent_sentences():
    from dataclasses import replace
    speaker = GlossarySnapshotEntry(source_text="Ada", translation="Ада", type=ConceptType.PERSON,
                                    status=TermStatus.APPROVED, note="Если нужно, с преподавателями на «вы».")
    good = "Ада с учеником на «ты»."
    assert instructions_respecting_glossary(good, decisions=(speaker,)) == good
    speaker = replace(speaker, note="Со стариком на «вы».")
    for ending in ("Сохраняй просторечие.", "Передай реплику «И. И. Иванов. Верно?» точно."):
        text = f"- Ада со стариком на «ты». {ending}"
        assert instructions_respecting_glossary(text, decisions=(speaker,)) == f"- {ending}"


def test_preserve_valid_clause_and_following_sentence_in_same_bullet():
    speaker = GlossarySnapshotEntry(source_text="Ada", translation="Ада", type=ConceptType.PERSON,
                                    status=TermStatus.APPROVED, note="Со стариком на «вы».")
    text = "- Ада: просторечная речь; со стариком на «ты». Сохраняй темп."
    assert instructions_respecting_glossary(text, decisions=(speaker,)) == (
        "- Ада: просторечная речь. Сохраняй темп."
    )


@pytest.mark.parametrize("suggested", (False, True))
@pytest.mark.parametrize(("item", "expected"), (
    ("1. Алекс к Бобу на «ты». «vault» — «хранилище».", "1. Алекс к Бобу на «ты»."),
    ("1. «vault» — «хранилище». Алекс к Бобу на «ты».", "1. Алекс к Бобу на «ты»."),
    ("1. «vault» — «хранилище», «term» — «триместр».", "1. «term» — «триместр»."),
    ("1. «term» — «триместр», «vault» — «хранилище».", "1. «term» — «триместр»."),
    ("1. Цитируй «Да; конечно. Верно?». «vault» — «хранилище».", "1. Цитируй «Да; конечно. Верно?»."),
))
def test_lexical_conflicts_preserve_independent_instructions(item, expected, suggested):
    term = GlossarySnapshotEntry(source_text="vault", translation="сейф", type=ConceptType.TERM,
                                 status=TermStatus.SUGGESTED)
    assert instructions_respecting_glossary(
        item, decisions=(), prior_lexical_rules=() if suggested else ("«vault» — «сейф»",),
        suggested_terms=(term,) if suggested else (),
    ) == expected
