"""TDD tests for Plan A Task 5: A2 English Help prompts, dialect wiring, anti-spoiler, and RU/EN validator."""

from __future__ import annotations

import pytest

from linguary.application.llm_dto import FragmentAssistanceResponse, TranslationResultResponse
from linguary.application.prompts import (
    build_v9_prompt_templates,
    english_help_translation_prompt,
    monolithic_v5_prompt,
    narrative_prompt,
    note_discipline_rules,
    pedagogical_english_help_prompt,
    pedagogical_prompt,
)
from linguary.application.retry_policy import ResultValidationError
from linguary.application.validators.content_plan import resolve_fragment_assistances
from linguary.domain import BlockProcessingResult, BlockTreatment
from linguary.domain.content_plan import ContentPlan, Difficulty, RequiredPoint, SourceAnchor

_BOOK_SPECIFIC_FORBIDDEN_TOKENS = (
    "Petunia",
    "Dursley",
    "Dursleys",
    "Potters",
    "Гринготтс",
    "Квиррелл",
    "Невилл",
    "Макгонагалл",
    "магл",
    "Волан-де-Морт",
    "Дурсль",
    "Дёрсли",
    "Гарри",
    "Альбус",
    "Хогвартс",
    "Everlost",
    "Hightower",
    "McGuffin",
    "Tibbles",
    "Snowy",
    "Mr Paws",
    "Tufty",
    "no boy with a scar",
    "not saying the spell isn’t brilliant",
    "португальский для Бразилии",
    "Прайвет-драйв",
    "said Harry",
    "Хагрид",
    "Hagrid",
)


def test_pedagogical_english_help_prompt_contains_budget_and_fits_3800_chars() -> None:
    prompt_a2 = pedagogical_english_help_prompt("en", "a2")
    prompt_b2 = pedagogical_english_help_prompt("en", "b2")

    assert len(prompt_a2) <= 3_800, f"Pedagogical EH A2 too large: {len(prompt_a2)}"
    assert len(prompt_b2) <= 3_800, f"Pedagogical EH B2 too large: {len(prompt_b2)}"

    # Budget ceilings: <=1 explanation per sentence, paragraph budget up to 7, 1 short required_point for lexical_hint
    assert '≤1 help_kind="explanation"' in prompt_a2
    assert "≤7" in prompt_a2
    assert "≤2–3" in prompt_a2
    assert "≤4–5" in prompt_a2
    assert "≤8 слов" in prompt_a2
    assert "critical > useful" in prompt_a2

    # Lexical B1+ priority & skip A1-A2 / internationalisms / prior explained
    assert "интернационализмы" in prompt_a2
    assert "B1+" in prompt_a2

    # Narrow speech_style (no official letters/narrator) + dialect intro summary
    assert "speech_style" in prompt_a2
    assert "писем" in prompt_a2
    assert "авторскую речь" in prompt_a2 or "авторская речь" in prompt_a2
    assert "первом развёрнутом появлении" in prompt_a2
    assert "3–5" in prompt_a2

    # Book-neutrality invariant
    for token in _BOOK_SPECIFIC_FORBIDDEN_TOKENS:
        assert token not in prompt_a2, f"Forbidden token {token!r} in pedagogical EH A2"
        assert token not in prompt_b2, f"Forbidden token {token!r} in pedagogical EH B2"


def test_narrative_prompt_contains_disguise_prank_anti_spoiler_rule() -> None:
    narr = narrative_prompt("en", "ru")
    mono = monolithic_v5_prompt("en", "ru", "a2", scope="chapter")

    for text in (narr, mono):
        assert 'certainty="unknown"' in text
        assert "маскировк" in text
        assert "розыгрыш" in text
        assert "разоблачения" in text


def test_english_help_translation_prompt_and_v9_pack_forward_uk_dialect() -> None:
    eh_uk = english_help_translation_prompt("a2", source_dialect="uk")
    v9_uk = build_v9_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        english_help=True,
        source_dialect="uk",
    )["english_help_processing"]
    eh_us = english_help_translation_prompt("a2", source_dialect="us")
    eh_neutral = english_help_translation_prompt("a2")

    assert eh_uk == v9_uk

    for text in (eh_uk, v9_uk):
        # UK spelling and vocabulary markers
        for uk_marker in ("colour", "honour", "centre", "travelling", "practised", "realised", "sweets", "crisps", "rubbish bin"):
            assert uk_marker in text, f"Missing UK dialect marker {uk_marker!r}"
        # A1-A2 vocabulary & grammar bans
        assert "A1–A2" in text
        assert "Past Perfect" in text
        assert "3rd Conditional" in text
        assert "if ... were" in text or "if … were" in text
        # lexical_hint & sentence_rephrase formatting and length limits
        assert "2–12 слов" in text
        assert "со строчной" in text
        assert "≤22 слов" in text
        # Anti-circularity & ellipsis/title precision
        assert "past form of" in text
        assert "эллипсис" in text
        assert "титул" in text
        # Mandatory concise russian_explanation for false_friend, wordplay, parody
        assert "false_friend" in text
        assert "одной короткой фразой без воды" in text
        assert "wordplay" in text
        assert "parody" in text
        assert "russian_explanation" in text
        assert "sensible" in text
        # Book-neutrality
        for token in _BOOK_SPECIFIC_FORBIDDEN_TOKENS:
            assert token not in text, f"Forbidden token {token!r} in english_help_processing"

    from linguary.application.prompts.translation import translation_prompt

    bilingual_a2 = translation_prompt("en", "ru", "a2", scope="unit")
    assert "В false_friend («Ложный друг.») пиши одной короткой фразой без воды" in bilingual_a2
    assert "«„pretend“ — „притворяться, делать вид“, а не „претендовать“»" in bilingual_a2

    # US dialect forwards American markers; neutral omits UK-specific markers
    assert "color" in eh_us
    assert "candy" in eh_us
    assert "rubbish bin" not in eh_us
    assert "colour" not in eh_neutral
    assert "rubbish bin" not in eh_neutral


def test_monolithic_and_staged_reader_chapter_summary_stay_in_sync() -> None:
    ped_a2 = pedagogical_prompt("en", "ru", "a2")
    ped_eh_a2 = pedagogical_english_help_prompt("en", "a2")
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter")
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment")

    for text in (ped_a2, ped_eh_a2, mono_a2, mono_a2_frag):
        assert "B1–C1" in text
        assert "small old house" in text
        assert "small boat" in text
        assert "did not allow" in text
        assert "Previously in Chapter" in text
        assert "Present Simple" in text
        assert "«ёлочки»" in text
        assert "без перевода на ru" in text

    for text in (ped_a2, ped_eh_a2):
        assert "reader_chapter_summary" in text
        assert "стандартные кавычки языка оригинала" in text


def test_note_discipline_bans_heavy_academic_terms() -> None:
    rules_a2 = note_discipline_rules("a2", source_language="en", target_language="ru")
    rules_b2 = note_discipline_rules("b2", source_language="en", target_language="ru")

    for rules in (rules_a2, rules_b2):
        assert "страдательная конструкция" in rules
        assert "нереальное прошлое" in rules
        assert "косвенный вопрос" in rules
        assert "прямой порядок слов" in rules


@pytest.mark.parametrize(
    ("difficulty_kind", "expected_rule_code"),
    [
        ("false_friend", "false_friend_requires_target_language"),
        ("wordplay", "wordplay_requires_target_language"),
        ("parody", "parody_requires_target_language"),
    ],
)
@pytest.mark.parametrize("validators_version", [3, 4])
def test_resolve_fragment_assistances_requires_russian_for_false_friend_wordplay_parody_on_v3_and_v4(
    difficulty_kind: str,
    expected_rule_code: str,
    validators_version: int,
) -> None:
    text = "He gave a sensible reply to the pun."
    plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(
            Difficulty(
                "d1",
                (SourceAnchor("b1", 10, 18, "sensible"),),
                "b1",
                difficulty_kind,
                "critical",
                "explanation",
                (RequiredPoint("p1", "Explain the meaning clearly"),),
            ),
        ),
    )
    read_as_is = (BlockProcessingResult("b1", BlockTreatment.READ_AS_IS),)
    source_texts = {"b1": text}

    # sentence_rephrase is rejected with the specific rule_code on validators_version 3 and 4
    bad_payload = TranslationResultResponse(
        fragment_assistances=(
            FragmentAssistanceResponse("d1", ("p1",), "sentence_rephrase", "He gave a wise reply."),
        )
    )
    with pytest.raises(ResultValidationError) as exc_info:
        resolve_fragment_assistances(
            plan,
            bad_payload,
            read_as_is,
            source_texts,
            owner_block_ids=("b1",),
            validators_version=validators_version,
        )
    assert exc_info.value.violation is not None
    assert exc_info.value.violation.rule_code == expected_rule_code
    assert exc_info.value.violation.block_ids == ("b1",)

    # lexical_hint is also rejected with the specific rule_code
    bad_lex_payload = TranslationResultResponse(
        fragment_assistances=(
            FragmentAssistanceResponse("d1", ("p1",), "lexical_hint", "wise and practical"),
        )
    )
    with pytest.raises(ResultValidationError) as lex_exc:
        resolve_fragment_assistances(
            plan,
            bad_lex_payload,
            read_as_is,
            source_texts,
            owner_block_ids=("b1",),
            validators_version=validators_version,
        )
    assert lex_exc.value.violation is not None
    assert lex_exc.value.violation.rule_code == expected_rule_code

    # russian_explanation passes
    ru_payload = TranslationResultResponse(
        fragment_assistances=(
            FragmentAssistanceResponse("d1", ("p1",), "russian_explanation", "«sensible» значит «разумный», а не «чувствительный»."),
        )
    )
    resolved_ru = resolve_fragment_assistances(
        plan,
        ru_payload,
        read_as_is,
        source_texts,
        owner_block_ids=("b1",),
        validators_version=validators_version,
    )
    assert resolved_ru["b1"][0].kind == "russian_explanation"

    # unresolved passes
    unresolved_payload = TranslationResultResponse(
        fragment_assistances=(
            FragmentAssistanceResponse("d1", ("p1",), "unresolved", None),
        )
    )
    resolved_un = resolve_fragment_assistances(
        plan,
        unresolved_payload,
        read_as_is,
        source_texts,
        owner_block_ids=("b1",),
        validators_version=validators_version,
    )
    assert resolved_un["b1"][0].kind == "unresolved"

    # legacy validators_version=1 does NOT reject sentence_rephrase
    resolved_legacy = resolve_fragment_assistances(
        plan,
        bad_payload,
        read_as_is,
        source_texts,
        owner_block_ids=("b1",),
        validators_version=1,
    )
    assert resolved_legacy["b1"][0].kind == "sentence_rephrase"
