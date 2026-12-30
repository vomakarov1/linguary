"""Tests for WS-1.4, WS-5.5, and WS-6 prompt, context_builder, and correction_runtime hardening."""

from __future__ import annotations

from analysis_fakes import make_analysis_document, make_analysis_section

from linguary.application.analysis_merge import ChapterFragment
from linguary.application.context_builder import ContextBuilder
from linguary.application.prompts import (
    compact_treatment_guidance,
    dialogue_and_style_rules,
    monolithic_v5_prompt,
    narrative_prompt,
    note_discipline_rules,
    pedagogical_prompt,
    translation_prompt,
)
from linguary.composition.correction_runtime import (
    CORRECTION_PROMPT_V2,
    CORRECTION_REVIEW_PROMPT,
)
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

_AUDIT_BOOK_SPECIFIC_FORBIDDEN_TOKENS = (
    "said Harry",
    "Dumbledore",
    "Chocolate Frog",
    "House points",
    "wand",
    "Quidditch",
    "Hogwarts",
    "Petunia",
    "Dursley",
    "Гринготтс",
    "Квиррелл",
    "Невилл",
    "Макгонагалл",
    "магл",
    "Волан-де-Морт",
    "Гарри",
    "Альбус",
    "Хогвартс",
)


def test_zero_literal_backslash_n_across_translation_and_both_correction_prompts() -> None:
    dialogue_rules = dialogue_and_style_rules(target_language="ru")
    for text in (
        dialogue_rules,
        CORRECTION_PROMPT_V2,
        CORRECTION_REVIEW_PROMPT,
    ):
        assert "\\n" not in text
        assert "в ту же строку" in text
        assert "самостоятельное авторское предложение с прописной буквы" in text

    assert "продолжение авторского текста со строчной буквы" in dialogue_rules
    assert "Вы/вы" in dialogue_rules
    assert "рифм" in dialogue_rules

    for prompt in (CORRECTION_PROMPT_V2, CORRECTION_REVIEW_PROMPT):
        assert "причаст" in prompt
        assert "тавтолог" in prompt
        assert "«…»" in prompt

    assert "видимые переносы строк" in CORRECTION_REVIEW_PROMPT
    assert "видимые переносы \\n" not in CORRECTION_REVIEW_PROMPT


def test_note_discipline_typographic_ellipsis_and_full_anchor_rule() -> None:
    text = note_discipline_rules("a2", source_language="en", target_language="ru")
    assert "«...»" not in text
    assert "«…»" in text
    assert "Ложный друг переводчика:" in text
    assert "original_excerpt" in text
    assert "6–12" in text
    assert "британской/американской" in text


def test_analysis_prompts_stay_under_budget_with_margin_and_book_neutral() -> None:
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    narr = narrative_prompt("en", "ru", sound)
    narr_vis = narrative_prompt("en", "ru", sound, extract_scene_visual_facts=True)
    ped_a2 = pedagogical_prompt("en", "ru", "a2")
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter", name_policy=sound)
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)
    trans_a2 = translation_prompt("en", "ru", "a2", scope="unit", name_policy=sound)
    dialogue_ru = dialogue_and_style_rules(target_language="ru")
    note_a2 = note_discipline_rules("a2", source_language="en", target_language="ru")

    # 1) Hard budget margins (SPEC § 1)
    assert len(mono_a2) <= 14_700, f"mono_a2 exceeded margin: {len(mono_a2)}"
    assert len(mono_a2_frag) <= 14_700, f"mono_a2_frag exceeded margin: {len(mono_a2_frag)}"
    assert len(narr) <= 9_800, f"narr exceeded budget: {len(narr)}"
    assert len(narr_vis) <= 9_800, f"narr_vis exceeded budget: {len(narr_vis)}"
    assert len(ped_a2) <= 9_500, f"ped_a2 exceeded budget: {len(ped_a2)}"
    assert len(trans_a2) <= 14_500, f"trans_a2 exceeded budget: {len(trans_a2)}"

    # 2) Strict book neutrality across all prompts
    for label, text in (
        ("narr", narr),
        ("ped_a2", ped_a2),
        ("mono_a2", mono_a2),
        ("mono_a2_frag", mono_a2_frag),
        ("dialogue_ru", dialogue_ru),
        ("note_a2", note_a2),
        ("CORRECTION_PROMPT_V2", CORRECTION_PROMPT_V2),
        ("CORRECTION_REVIEW_PROMPT", CORRECTION_REVIEW_PROMPT),
    ):
        for token in _AUDIT_BOOK_SPECIFIC_FORBIDDEN_TOKENS:
            assert token not in text, f"Forbidden book token {token!r} found in {label}"

    # 3) Preserved anchor substrings
    for text in (ped_a2, mono_a2, mono_a2_frag):
        assert "small old house" in text
        assert "без переносов строк (\\n)" in text

    # 4) Both Previously in… places (pedagogical_prompt & monolithic_v5_prompt) are synchronized
    for text in (ped_a2, mono_a2, mono_a2_frag):
        assert "термины мира/глоссария и заголовка главы" in text
        assert "любую лексику уровня B1–C1 заменяй простыми словами" in text
        assert "знакомых героев" in text.lower() and "однозначно" in text and "«the boy/man»" in text and "«he/she»" in text

    # 5) Compact context_facts rules: no explicit speaker for explicitly named attribution,
    #    pronoun attributions use certainty="inferred", ambiguous pronoun_referent & once-per-chapter gender.
    for text in (narr, mono_a2, mono_a2_frag):
        assert "said Nora" in text
        assert "asked Arthur" in text
        assert "he said" in text
        assert 'certainty="inferred"' in text
        assert "НЕ добавляй speaker" in text
        assert "один раз на главу" in text

    # 6) WS-6 A2 pedagogy rules: READ_AS_IS stop-list, mixed segments, language_notes balance, glossary hygiene.
    a2_guidance = compact_treatment_guidance("a2")
    assert "size up" in a2_guidance
    assert "in a small voice" in a2_guidance
    assert "Shaking," in a2_guidance
    assert "Lucky this" in a2_guidance
    assert "≤10 слов" in a2_guidance
    assert "How wrong he was" not in a2_guidance
    assert "восклицательная инверсия" not in a2_guidance
    assert "глагольная инверсия (Never had he..., On went...)" in a2_guidance
    assert "восклицания ≤15 слов" in a2_guidance
    assert "каждое B1-слово покрывай lexical_hint" in a2_guidance

    for text in (ped_a2, mono_a2_frag):
        assert "≥2 сегментов" in text
        assert "не более 1 заметки на главу" in text
        assert "pretend" in text and "realise" in text and "nervous" in text
        assert "portrait" in text
        assert "обманчивым идиомам и бытовым культурным реалиям" in text

    assert "обманчивые идиомы и бытовые культурные реалии" in note_a2
    assert "разговорно-просторечное звучание диалектных реплик без сглаживания" in dialogue_ru

    for text in (narr, mono_a2):
        assert "дубл" in text.lower()
        assert "единый регистр" in text


def test_context_builder_fragment_dynamic_note_matches_compact_context_facts() -> None:
    section = make_analysis_section(
        section_id="sec-compact-cf",
        title="Chapter 2",
        order=1,
        texts=("First line.", "Second line.", "Third line.", "Fourth line."),
    )
    doc = make_analysis_document((section,))
    builder = ContextBuilder(content_plan_profile="content-plan-v3", reader_level="a2")
    frag = ChapterFragment(order=1, blocks=section.blocks[2:])

    ctx = builder.for_chapter_narrative_analysis(doc, section, fragment=frag, fragment_count=2)
    text = ctx.request.input_text
    assert "равномерно с первого до последнего диалогового блока" in text
    assert "не пропуская начало нового фрагмента" in text
    assert "неатрибутированных" in text or "неоднозначных" in text


def test_ws4_prompt_rules_dynamic_verse_and_synchronized_correction_checklists() -> None:
    """WS-4: no 'искусственной имитации', tightened speech_style, dynamic verse rules, synced correction prompts."""
    from linguary.application.context_builder import (
        _POEM_TRANSLATION_RULE,
        _VERSE_PARAGRAPH_TRANSLATION_RULE,
        _chapter_digest,
    )
    from linguary.domain import BlockTreatment, ChapterAnalysis, GlossarySnapshot, TreatmentPlan

    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    narr = narrative_prompt("en", "ru", sound)
    ped_a2 = pedagogical_prompt("en", "ru", "a2")
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)

    assert "без искусственной имитации" not in narr
    assert "без искусственной имитации" not in mono_a2_frag
    assert "не обычная ирония" in ped_a2
    assert "не обычная ирония" in mono_a2_frag

    section = make_analysis_section(section_id="sec-d", title="Ch 1", order=0, texts=("Hello.",))
    an = ChapterAnalysis.create(
        id="an-d",
        section_id=section.id,
        treatment_plan=TreatmentPlan.of_treatments(section.id, ((section.blocks[0].id, BlockTreatment.TRANSLATE),)),
        translation_instructions="- Держи живой тон.",
        chapter_summary="Summary.",
        expected_block_ids=(section.blocks[0].id,),
    )
    digest = _chapter_digest(an, GlossarySnapshot(), ())
    assert "искусственной имитации" not in digest
    assert "сохранённые указания главы подчинены этому принципу" in digest

    for verse_rule in (_VERSE_PARAGRAPH_TRANSLATION_RULE, _POEM_TRANSLATION_RULE):
        assert "стихотворного размера" in verse_rule
        assert "естественных рифм" in verse_rule
        assert "громоздкий термин глоссария" in verse_rule
        assert "лишних многоточий" in verse_rule

    for prompt in (CORRECTION_PROMPT_V2, CORRECTION_REVIEW_PROMPT):
        assert "\\n" not in prompt
        assert "условиям книги" not in prompt
        assert "условия книги" not in prompt
        assert "After all" in prompt
        assert "locked out of" in prompt
        assert "каламбуров" in prompt
        assert "говорящих кличек" in prompt
        assert "названия книг" in prompt
        assert "открывающее тире" in prompt
        assert "диалект" in prompt
        assert "стихотворн" in prompt and "размер" in prompt
        assert "лишни" in prompt and "многоточ" in prompt
        assert "громоздкого термина глоссария" in prompt


def test_mr5_analysis_prompts_subject_accuracy_a2_first_occurrence_and_budget_headroom() -> None:
    """MR 5: subject verification in both summaries, A2 first-occurrence/anti-spoiler rules, and budget headroom."""
    from linguary.application.prompts.analysis import pedagogical_english_help_prompt

    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    narr = narrative_prompt("en", "ru", sound)
    ped_a2 = pedagogical_prompt("en", "ru", "a2")
    ped_eh_a2 = pedagogical_english_help_prompt("en", "a2")
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter", name_policy=sound)
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)

    # Budget holds with comfortable headroom for downstream MR 7.
    assert len(mono_a2_frag) <= 14_700
    assert len(mono_a2) <= 14_700
    assert len(ped_eh_a2) <= 3_800

    # Both narrative chapter_summary and reader_chapter_summary enforce factual subject checks.
    for text in (narr, ped_a2, ped_eh_a2, mono_a2, mono_a2_frag):
        assert "фактического субъекта каждого события" in text
        assert "не приписывай герою то, чего он не видел" in text

    # A2 pedagogical instructions cover first-occurrence traps (incl. TRANSLATE), first-occurrence term, anti-spoiler.
    for text in (ped_a2, mono_a2, mono_a2_frag):
        assert "вкл. TRANSLATE" in text
        assert "must have + V3" in text
        assert "tag question" in text
        assert "couldn't help + -ing" in text
        assert "новый термин при первом вхождении" in text
        assert "не спойлери слова и факты" in text

    # Synchronized Russian correction rules without backslash-n or book tokens.
    for prompt in (CORRECTION_PROMPT_V2, CORRECTION_REVIEW_PROMPT):
        assert "\\n" not in prompt
        assert "по-прежнему + сов. вид" in prompt
        assert "дождался, пока" in prompt
        for token in _AUDIT_BOOK_SPECIFIC_FORBIDDEN_TOKENS:
            assert token not in prompt


def test_mr7_context_facts_compact_quotes_and_certainty_split_within_budget() -> None:
    """MR 7: compact anchor quotes (2-6 words), explicit vs inferred split, preserved speaker/inferred, and budget <= 14 700."""
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    narr = narrative_prompt("en", "ru", sound)
    narr_vis = narrative_prompt("en", "ru", sound, extract_scene_visual_facts=True)
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter", name_policy=sound)
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)

    assert len(mono_a2_frag) <= 14_700, f"mono_a2_frag exceeded budget: {len(mono_a2_frag)}"
    assert len(mono_a2) <= 14_700, f"mono_a2 exceeded budget: {len(mono_a2)}"
    assert len(narr) <= 9_800, f"narr exceeded budget: {len(narr)}"
    assert len(narr_vis) <= 9_800, f"narr_vis exceeded budget: {len(narr_vis)}"

    for text in (narr, narr_vis, mono_a2, mono_a2_frag):
        # Compact quotes for both subject_anchor.quote and anchors[].quote
        assert "subject_anchor.quote" in text
        assert "anchors[].quote" in text
        assert "2–6 слов" in text
        assert "не целый абзац" in text

        # Clear explicit vs inferred split and unknown joint=false guidance
        assert 'certainty="explicit"' in text
        assert "прямо названо в тексте" in text
        assert 'certainty="inferred"' in text
        assert "безатрибутивной реплике" in text
        assert "не explicit" in text
        assert "value=null и joint=false" in text

        # Mandatory speaker/inferred rules remain intact for downstream `Говорит …`
        assert "неатрибутированной речи" in text
        assert "he said" in text
        assert "she whispered" in text
        assert "НЕ добавляй speaker" in text

        for token in _AUDIT_BOOK_SPECIFIC_FORBIDDEN_TOKENS:
            assert token not in text, f"Forbidden token {token!r} found in prompt"


def test_mr_q2_directed_ty_vy_pairs_in_prompts_stay_within_budget_and_book_neutral() -> None:
    """MR Q2: analysis, shared dialogue, and correction prompts enforce directed A→B / B→A address pairs."""
    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    narr = narrative_prompt("en", "ru", sound)
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter", name_policy=sound)
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)
    dialogue_ru = dialogue_and_style_rules(target_language="ru")

    assert len(mono_a2_frag) <= 14_700, f"mono_a2_frag exceeded budget: {len(mono_a2_frag)}"
    assert len(mono_a2) <= 14_700, f"mono_a2 exceeded budget: {len(mono_a2)}"

    for text in (narr, mono_a2, mono_a2_frag):
        assert "A→B и B→A" in text
        assert "для активных пар" in text
    assert "A→B и B→A" in dialogue_ru
    assert "\\n" not in dialogue_ru

    for prompt in (CORRECTION_PROMPT_V2, CORRECTION_REVIEW_PROMPT):
        assert "говорящий → адресат" in prompt
        assert "внутри сцены" in prompt
        assert "\\n" not in prompt
        for token in _AUDIT_BOOK_SPECIFIC_FORBIDDEN_TOKENS:
            assert token not in prompt


def test_mr_p2_british_floors_rule_only_in_pedagogical_prompt_and_preserves_mono_budget() -> None:
    """MR P2: British floor recounting cultural note lives only in pedagogical_prompt without touching mono budget."""
    from linguary.application.prompts.analysis import pedagogical_english_help_prompt

    sound = NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND)
    ped_a2 = pedagogical_prompt("en", "ru", "a2")
    ped_eh_a2 = pedagogical_english_help_prompt("en", "a2")
    mono_a2 = monolithic_v5_prompt("en", "ru", "a2", scope="chapter", name_policy=sound)
    mono_a2_frag = monolithic_v5_prompt("en", "ru", "a2", scope="fragment", name_policy=sound)
    note_a2 = note_discipline_rules("a2", source_language="en", target_language="ru")

    # Floor-recounting cultural note is required on first occurrence in pedagogical_prompt.
    assert "первом в книге пересчёте британских этажей" in ped_a2
    assert "ground floor" in ped_a2 and "first floor" in ped_a2 and "+1" in ped_a2
    assert 'kind="cultural_reference"' in ped_a2
    assert len(ped_a2) <= 9_500

    # Must not leak into monolithic_v5_prompt, english_help prompt, or prompts/shared.py.
    assert "первом в книге пересчёте британских этажей" not in mono_a2
    assert "первом в книге пересчёте британских этажей" not in mono_a2_frag
    assert "первом в книге пересчёте британских этажей" not in ped_eh_a2
    assert "первом в книге пересчёте британских этажей" not in note_a2

    # Preserves exact monolithic prompt headroom (48-char margin: 14 652 <= 14 700).
    assert len(mono_a2_frag) == 14_652
    assert len(mono_a2_frag) <= 14_700
    assert len(mono_a2) <= 14_700

    for token in _AUDIT_BOOK_SPECIFIC_FORBIDDEN_TOKENS:
        assert token not in ped_a2




