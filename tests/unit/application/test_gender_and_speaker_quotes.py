"""Unit tests for _extract_gender, speaker-quote consumers, english_help budget, and verse helper."""

from __future__ import annotations

import pytest

from linguary.application.analysis_merge import (
    MAX_ENGLISH_HELP_DIFFICULTIES_PER_BLOCK,
    AnalysisMergeError,
    _collect_speaker_subject_anchor_issues,
    _extract_gender,
    _inner_quote_text,
    _opening_remark,
    _opening_remark_pronoun_gender,
    _quotes_later_block,
    validate_content_plan,
)
from linguary.application.llm_dto import (
    ChapterAnalysisResponse,
    QuotedContentPlanResponse,
    QuotedContextFactResponse,
    QuotedDifficultyResponse,
    QuotedSourceAnchorResponse,
    TreatmentPlanItemResponse,
)
from linguary.application.verse import _is_closed_dialogue_line
from linguary.domain import BlockTreatment
from linguary.domain.content_plan import RequiredPoint


def test_speaker_subject_anchor_accepts_unclosed_and_dash_interrupted_speech() -> None:
    ch007_b46 = (
        "‘Welcome!’ he said. ‘Welcome to a new year at Hogwarts! "
        "Before we begin our banquet, I would like to say a few words. "
        "And here they are: Nitwit! Blubber! Oddment! Tweak!"
    )
    ch006_b5 = "‘Are you really?’ said Hermione. ‘I know all about you, of course –"
    aliases = {"b46": "sec:b46", "b5": "sec:b5"}
    texts = {"sec:b46": ch007_b46, "sec:b5": ch006_b5}
    aliases_by_block = {"sec:b46": "b46", "sec:b5": "b5"}

    fact_b46 = QuotedContextFactResponse(
        id="cf-1",
        kind="speaker",
        anchors=(QuotedSourceAnchorResponse("b46", "he said"),),
        subject_anchor=QuotedSourceAnchorResponse("b46", "Welcome to a new year"),
        value="Albus Dumbledore",
        certainty="explicit",
    )
    fact_b5 = QuotedContextFactResponse(
        id="cf-2",
        kind="speaker",
        anchors=(QuotedSourceAnchorResponse("b5", "said Hermione"),),
        subject_anchor=QuotedSourceAnchorResponse("b5", "I know all about you"),
        value="Hermione Granger",
        certainty="explicit",
    )

    details, block_ids = _collect_speaker_subject_anchor_issues(
        (fact_b46, fact_b5), (), aliases, texts, aliases_by_block
    )
    assert details == []
    assert block_ids == []

    # Anchoring on narrative 'he said' outside quotes is still rejected.
    bad_fact = QuotedContextFactResponse(
        id="cf-bad",
        kind="speaker",
        anchors=(QuotedSourceAnchorResponse("b46", "he said"),),
        subject_anchor=QuotedSourceAnchorResponse("b46", "he said"),
        value="Albus Dumbledore",
        certainty="explicit",
    )
    bad_details, bad_block_ids = _collect_speaker_subject_anchor_issues(
        (bad_fact,), (), aliases, texts, aliases_by_block
    )
    assert len(bad_details) == 1
    assert bad_block_ids == ["sec:b46"]

    # Opening remark helpers work cleanly on unclosed speech without slicing past end.
    assert "he said" in _opening_remark(ch007_b46)
    assert _opening_remark_pronoun_gender(ch007_b46) == "male"
    assert _opening_remark("‘Are you ready?") == ""
    assert _opening_remark_pronoun_gender("‘Are you ready?") is None

    # Speech point quotes helper works without NameError on closed quotes.
    assert _quotes_later_block(
        "Слово ‘gettin’ ready’ встречается позже",
        [("hello",), ("gettin", "ready")],
        owner_index=0,
    )


def test_inner_quote_text_preserves_unclosed_trailing_char() -> None:
    unclosed = "‘Are you ready?"
    assert _inner_quote_text(unclosed, 0, len(unclosed)) == "Are you ready?"

    closed = "‘Hello!’"
    assert _inner_quote_text(closed, 0, len(closed)) == "Hello!"

    nested_at_end = '‘He whispered "run"'
    assert _inner_quote_text(nested_at_end, 0, len(nested_at_end)) == 'He whispered "run"'


@pytest.mark.parametrize(
    ("note", "expected"),
    [
        # Abbreviated gender notes from Run 1 with meta-mentions.
        (
            "Жен., титул «профессор» склоняется в мужском роде по норме («профессора Макгонагалл»)",
            "female",
        ),
        ("Муж., титул «профессор» склоняется в мужском роде", "male"),
        ("М. р., скл.", "male"),
        ("Ж. р., нескл.", "female"),
        ("Сред., склоняется", "neuter"),
        ("Ср. р.", "neuter"),
        ("Муж. (крыса-самец, кличка «Короста» по форме жен. р.)", "male"),
        # Common/dual gender and meta-mentions without gender prefix -> None.
        ("Общий род (муж./жен.), склоняется", None),
        ("муж./жен., склоняется", None),
        ("М./ж.", None),
        ("common gender", None),
        ("male/female", None),
        ("Титул «профессор» склоняется в мужском роде", None),
        ("Слово в женском роде", None),
        ("Кличка «Короста» по форме жен. р.", None),
        # Negative everyday Russian phrases MUST stay None.
        ("мужской монастырь", None),
        ("средний возраст", None),
        ("средняя школа", None),
        ("человек среднего роста", None),
        ("город без пометы", None),
        ("М. Роулинг", None),
        ("Ср. англ. оригинал", None),
        # Backward compatibility with existing forms.
        ("женский род", "female"),
        ("мужской пол", "male"),
        ("мужского рода", "male"),
        ("женский", "female"),
        ("мужской", "male"),
        ("средний", "neuter"),
        ("женский (она)", "female"),
        ("имя собств., женский род, не склоняется", "female"),
        ("титул и фамилия, мужского рода", "male"),
        ("сущ., средний род", "neuter"),
        ("male", "male"),
        ("female", "female"),
        ("neuter", "neuter"),
        # Contradictory fallback -> None.
        ("персонаж, мужской род или женский род", None),
        ("", None),
        (None, None),
    ],
)
def test_extract_gender_abbreviations_meta_mentions_common_and_negative_phrases(
    note: str | None,
    expected: str | None,
) -> None:
    assert _extract_gender(note) == expected


def _english_help_payload(
    difficulties: tuple[QuotedDifficultyResponse, ...],
) -> ChapterAnalysisResponse:
    return ChapterAnalysisResponse(
        translation_instructions="Keep original style.",
        chapter_summary="Summary.",
        treatment_plan=(TreatmentPlanItemResponse("b1", BlockTreatment.READ_AS_IS),),
        content_plan=QuotedContentPlanResponse(difficulties=difficulties),
    )


def _diff(
    diff_id: str,
    quote: str,
    *,
    kind: str = "idiom",
    help_kind: str = "explanation",
) -> QuotedDifficultyResponse:
    return QuotedDifficultyResponse(
        id=diff_id,
        anchors=(QuotedSourceAnchorResponse("b1", quote),),
        owner_block_id="b1",
        kind=kind,
        priority="useful",
        help_kind=help_kind,
        required_points=(RequiredPoint("p1", "Meaning in context"),),
    )


def test_english_help_difficulty_budget_allows_distant_clauses_and_rejects_overlap_or_3_per_sentence() -> None:
    assert MAX_ENGLISH_HELP_DIFFICULTIES_PER_BLOCK == 8
    aliases = {"b1": "sec:b1"}

    def run_validate(text: str, diffs: tuple[QuotedDifficultyResponse, ...]):
        return validate_content_plan(
            _english_help_payload(diffs),
            aliases,
            {"sec:b1": text},
            visible_texts_by_alias={"b1": text},
            english_help=True,
        )

    # 1. More than 8 difficulties in one block -> english_help_block_budget.
    nine_words = "alpha bravo charlie delta echo foxtrot golf hotel india."
    nine_diffs = tuple(
        _diff(f"d{i}", word, kind="vocabulary", help_kind="lexical_hint")
        for i, word in enumerate(nine_words.rstrip(".").split(), start=1)
    )
    with pytest.raises(AnalysisMergeError) as over_exc:
        run_validate(nine_words, nine_diffs)
    assert over_exc.value.violation is not None
    assert over_exc.value.violation.rule_code == "english_help_block_budget"

    # Exactly 8 lexical hints is allowed.
    run_validate(nine_words, nine_diffs[:8])

    # 2. Two explanations in the same sentence within <= 50 chars (or overlapping) -> rejected.
    close_text = "He kicked the bucket while biting the bullet in silence."
    with pytest.raises(AnalysisMergeError) as close_exc:
        run_validate(
            close_text,
            (
                _diff("d1", "kicked the bucket", kind="idiom", help_kind="explanation"),
                _diff("d2", "biting the bullet", kind="idiom", help_kind="explanation"),
            ),
        )
    assert close_exc.value.violation is not None
    assert close_exc.value.violation.rule_code == "english_help_explanation_collision"

    # Overlapping explanations in the same sentence -> rejected.
    with pytest.raises(AnalysisMergeError) as overlap_exc:
        run_validate(
            close_text,
            (
                _diff("d1", "kicked the bucket while", kind="idiom", help_kind="explanation"),
                _diff("d2", "bucket while biting", kind="idiom", help_kind="explanation"),
            ),
        )
    assert overlap_exc.value.violation is not None
    assert overlap_exc.value.violation.rule_code == "english_help_explanation_collision"

    # Exempt kinds (wordplay / false_friend / cultural_reference) are NOT rejected for proximity.
    run_validate(
        close_text,
        (
            _diff("d1", "kicked the bucket", kind="idiom", help_kind="explanation"),
            _diff("d2", "biting the bullet", kind="wordplay", help_kind="explanation"),
        ),
    )

    # Abbreviations like Mr. / Prof. / initials do NOT split a sentence.
    abbrev_text = "He told Mr. Smith and Prof. J. Brown to hold their horses."
    with pytest.raises(AnalysisMergeError) as abbrev_exc:
        run_validate(
            abbrev_text,
            (
                _diff("d1", "told Mr.", kind="idiom", help_kind="explanation"),
                _diff("d2", "hold their horses", kind="idiom", help_kind="explanation"),
            ),
        )
    assert abbrev_exc.value.violation is not None
    assert abbrev_exc.value.violation.rule_code == "english_help_explanation_collision"

    # 3. Three explanations in one long sentence (even if pairwise > 50 chars apart) -> rejected.
    three_clause_text = (
        "First idiom here, "
        + "and then many ordinary simple words filled the middle part of the clause, "
        + "second idiom here, "
        + "and once again many ordinary simple words filled the next part of the clause, "
        + "third idiom here."
    )
    with pytest.raises(AnalysisMergeError) as three_exc:
        run_validate(
            three_clause_text,
            (
                _diff("d1", "First idiom here", kind="idiom", help_kind="explanation"),
                _diff("d2", "second idiom here", kind="idiom", help_kind="explanation"),
                _diff("d3", "third idiom here", kind="idiom", help_kind="explanation"),
            ),
        )
    assert three_exc.value.violation is not None
    assert three_exc.value.violation.rule_code == "english_help_explanation_collision"

    # 4. Two distant (> 50 chars) non-overlapping explanations in one long sentence -> allowed.
    run_validate(
        three_clause_text,
        (
            _diff("d1", "First idiom here", kind="idiom", help_kind="explanation"),
            _diff("d2", "second idiom here", kind="idiom", help_kind="explanation"),
        ),
    )

    # 5. Two explanations in DIFFERENT sentences inside an unclosed quote -> allowed!
    unclosed_two_sentences = "‘First sentence here. Second sentence here."
    run_validate(
        unclosed_two_sentences,
        (
            _diff("d1", "First sentence here", kind="idiom", help_kind="explanation"),
            _diff("d2", "Second sentence here", kind="idiom", help_kind="explanation"),
        ),
    )


def test_verse_is_closed_dialogue_line_uses_domain_parser() -> None:
    assert _is_closed_dialogue_line("‘Wait a minute,’ he said.") is True
    assert _is_closed_dialogue_line("‘We left the Dursleys’ house,’ she whispered.") is True
    assert _is_closed_dialogue_line("‘Oh, you may not think I’m pretty,") is False
    assert _is_closed_dialogue_line("‘We left the Dursleys’ house and I’m gettin’ ready") is False
