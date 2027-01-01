"""Unit tests for flat compact pronunciation candidates v2 wire schema, payload mapping, and prompts."""

from __future__ import annotations

import pytest
from llm_payload_factories import as_content, translation_payload
from pydantic import ValidationError

from linguary.adapters.llm.fake import FakeLLMClient, FakeReply
from linguary.adapters.llm.json_schema import strict_json_schema
from linguary.adapters.llm.openai_compatible import _body as openai_request_body
from linguary.adapters.llm.payloads import _to_dto, parse_payload, schema_for
from linguary.adapters.llm.schemas import CompactPronunciationCandidateSchema
from linguary.adapters.config.settings import LLMSettings
from linguary.application.llm_dto import (
    PronunciationAnchorResponse,
    PronunciationCandidateResponse,
    PronunciationContextResponse,
)
from linguary.application.ports.llm import (
    LLMError,
    LLMRequest,
    LLMResponseFormatError,
    LLMResponseKind,
)
from linguary.application.prompts import (
    build_v9_prompt_templates,
    pronunciation_candidates_compact_rule,
    pronunciation_candidates_rule,
)


def _compact_payload(contract_version: int, candidates: object) -> dict:
    data = translation_payload(pronunciation_candidates=candidates)
    if contract_version >= 2:
        data["content_evidence"] = []
    if contract_version == 4:
        data["fragment_assistances"] = []
    return data


@pytest.mark.parametrize("contract_version", [1, 2, 3, 4])
def test_v2_strict_json_schema_has_flat_block_id_and_quote_only(contract_version: int) -> None:
    base_schema = strict_json_schema(
        schema_for(LLMResponseKind.TRANSLATION_RESULT, contract_version=contract_version)
    )
    v2_schema = strict_json_schema(
        schema_for(
            LLMResponseKind.TRANSLATION_RESULT,
            contract_version=contract_version,
            pronunciation_candidates_version=2,
        )
    )

    assert set(v2_schema["properties"]) == set(base_schema["properties"]) | {
        "pronunciation_candidates"
    }
    assert set(v2_schema["required"]) == set(base_schema["required"]) | {
        "pronunciation_candidates"
    }
    assert v2_schema["additionalProperties"] is False

    items = v2_schema["properties"]["pronunciation_candidates"]["items"]
    ref_name = items["$ref"].rsplit("/", 1)[-1]
    assert ref_name == "CompactPronunciationCandidateSchema"
    candidate_def = v2_schema["$defs"][ref_name]
    assert set(candidate_def["properties"]) == {"block_id", "quote", "gloss"}
    assert set(candidate_def["required"]) == {"block_id", "quote", "gloss"}
    assert candidate_def["additionalProperties"] is False
    for forbidden in ("anchor", "context", "selection_reason", "form"):
        assert forbidden not in candidate_def["properties"]
    for unused_def in (
        "PronunciationAnchorSchema",
        "PronunciationContextSchema",
        "PronunciationCandidateSchema",
    ):
        assert unused_def not in v2_schema.get("$defs", {})


@pytest.mark.parametrize("contract_version", [1, 2, 3, 4])
def test_v2_parse_payload_maps_flat_candidate_and_skips_malformed_items(
    contract_version: int,
) -> None:
    malformed = [
        None,
        "thoroughly",
        42,
        [],
        {},
        {"block_id": "", "quote": "thoroughly"},
        {"block_id": "b1", "quote": ""},
        {"block_id": "b1", "quote": "thoroughly", "ipa": "/forbidden/"},
        {"block_id": "b1", "quote": "thoroughly", "selection_reason": "unpredictable_spelling"},
        {"anchor": {"block_id": "b1", "quote": "thoroughly"}},
    ]
    data = _compact_payload(
        contract_version,
        [
            {"block_id": "b1", "quote": "thoroughly"},
            *malformed,
            {"block_id": "b2", "quote": " colonel "},
        ],
    )

    result = parse_payload(
        LLMResponseKind.TRANSLATION_RESULT,
        as_content(data),
        contract_version=contract_version,
        pronunciation_candidates_version=2,
    )

    assert len(result.blocks) == 2
    assert result.pronunciation_candidates == (
        PronunciationCandidateResponse(
            anchor=PronunciationAnchorResponse(block_id="b1", quote="thoroughly"),
            form="thoroughly",
            context=PronunciationContextResponse(None, None, None, is_proper_name=False),
            selection_reason="unpredictable_spelling",
        ),
        PronunciationCandidateResponse(
            anchor=PronunciationAnchorResponse(block_id="b2", quote=" colonel "),
            form=" colonel ",
            context=PronunciationContextResponse(None, None, None, is_proper_name=False),
            selection_reason="unpredictable_spelling",
        ),
    )


@pytest.mark.parametrize("contract_version", [1, 2, 3, 4])
def test_v2_direct_to_dto_maps_compact_candidates(contract_version: int) -> None:
    schema_cls = schema_for(
        LLMResponseKind.TRANSLATION_RESULT,
        contract_version=contract_version,
        pronunciation_candidates_version=2,
    )
    validated = schema_cls.model_validate(
        _compact_payload(contract_version, [{"block_id": "b1", "quote": "chaos"}])
    )

    dto = _to_dto(validated)
    assert dto.pronunciation_candidates == (
        PronunciationCandidateResponse(
            anchor=PronunciationAnchorResponse(block_id="b1", quote="chaos"),
            form="chaos",
            context=PronunciationContextResponse(None, None, None, is_proper_name=False),
            selection_reason="unpredictable_spelling",
        ),
    )


@pytest.mark.parametrize("bad_value", [None, {}, "chaos", 1, True, "missing"])
def test_v2_requires_pronunciation_candidates_list(bad_value: object) -> None:
    data = _compact_payload(4, bad_value)
    if bad_value == "missing":
        del data["pronunciation_candidates"]
    with pytest.raises(LLMResponseFormatError):
        parse_payload(
            LLMResponseKind.TRANSLATION_RESULT,
            as_content(data),
            contract_version=4,
            pronunciation_candidates_version=2,
        )


@pytest.mark.parametrize("field", ["ipa", "source", "url", "hint_id", "variant", "form", "context"])
def test_compact_candidate_schema_forbids_extra_fields(field: str) -> None:
    with pytest.raises(ValidationError):
        CompactPronunciationCandidateSchema.model_validate(
            {"block_id": "b1", "quote": "chaos", field: "forbidden"}
        )


def test_llm_request_accepts_v1_and_v2_and_rejects_invalid_versions() -> None:
    for valid in (None, 1, 2):
        req = LLMRequest(
            kind=LLMResponseKind.TRANSLATION_RESULT,
            instructions="Translate",
            input_text="Hello",
            pronunciation_candidates_version=valid,
        )
        assert req.pronunciation_candidates_version == valid

    for invalid in (0, 3, -1, True, False, "1", "2"):
        with pytest.raises(LLMError):
            LLMRequest(
                kind=LLMResponseKind.TRANSLATION_RESULT,
                instructions="Translate",
                input_text="Hello",
                pronunciation_candidates_version=invalid,  # type: ignore[arg-type]
            )

    with pytest.raises(LLMError):
        LLMRequest(
            kind=LLMResponseKind.CHAPTER_ANALYSIS,
            instructions="Analyze",
            input_text="Hello",
            pronunciation_candidates_version=2,
        )

    with pytest.raises(LLMResponseFormatError):
        schema_for(LLMResponseKind.CHAPTER_ANALYSIS, pronunciation_candidates_version=2)


def test_build_v9_prompt_templates_pronunciation_v2_and_disabled_behavior() -> None:
    v2_templates = build_v9_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        pronunciation_help_enabled=True,
        pronunciation_candidates_version=2,
    )
    assert v2_templates["pronunciation_candidates_version"] == 2
    assert v2_templates["pronunciation_processing"] == pronunciation_candidates_compact_rule("a2")
    rule = v2_templates["pronunciation_processing"]
    assert "block_id" in rule
    assert "quote" in rule
    assert "0–2" in rule
    assert "имена собственные" in rule.lower()
    assert "топоним" in rule.lower()
    assert "названия организаций" in rule.lower()
    assert "A1" in rule
    for homograph in ("read", "tear", "bow", "wind", "row"):
        assert homograph in rule

    v1_templates = build_v9_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        pronunciation_help_enabled=True,
        pronunciation_candidates_version=1,
    )
    assert v1_templates["pronunciation_candidates_version"] == 1
    assert v1_templates["pronunciation_processing"] == pronunciation_candidates_rule("a2")

    disabled = build_v9_prompt_templates(
        source_language="en",
        target_language="ru",
        reader_level="a2",
        pronunciation_help_enabled=False,
        pronunciation_candidates_version=2,
    )
    assert "pronunciation_candidates_version" not in disabled
    assert "pronunciation_processing" not in disabled

    for bad_version in (0, 3, True, False, "2"):
        with pytest.raises(ValueError, match="неизвестный режим кандидатов произношения"):
            build_v9_prompt_templates(
                source_language="en",
                target_language="ru",
                reader_level="a2",
                pronunciation_help_enabled=True,
                pronunciation_candidates_version=bad_version,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("contract_version", [1, 2, 3, 4])
def test_openai_compatible_body_wires_compact_pronunciation_v2_schema(
    contract_version: int,
) -> None:
    request = LLMRequest(
        kind=LLMResponseKind.TRANSLATION_RESULT,
        instructions="Translate",
        input_text="Paragraph",
        contract_version=contract_version,
        pronunciation_candidates_version=2,
    )
    settings = LLMSettings(model="gpt-test", api_key="sk-test")

    body = openai_request_body(request, settings=settings)

    schema = body["response_format"]["json_schema"]["schema"]
    items = schema["properties"]["pronunciation_candidates"]["items"]
    ref_name = items["$ref"].rsplit("/", 1)[-1]
    assert ref_name == "CompactPronunciationCandidateSchema"
    candidate_def = schema["$defs"][ref_name]
    assert set(candidate_def["properties"]) == {"block_id", "quote", "gloss"}
    assert set(candidate_def["required"]) == {"block_id", "quote", "gloss"}
    assert "PronunciationContextSchema" not in schema.get("$defs", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("contract_version", [1, 2, 3, 4])
async def test_fake_llm_client_parses_compact_pronunciation_v2_candidates(
    contract_version: int,
) -> None:
    payload = _compact_payload(
        contract_version,
        [{"block_id": "b1", "quote": "thoroughly"}],
    )
    client = FakeLLMClient([FakeReply.of_payload(payload)])
    request = LLMRequest(
        kind=LLMResponseKind.TRANSLATION_RESULT,
        instructions="Translate",
        input_text="Paragraph",
        contract_version=contract_version,
        pronunciation_candidates_version=2,
    )

    response = await client.generate(request)

    assert response.payload.pronunciation_candidates == (
        PronunciationCandidateResponse(
            anchor=PronunciationAnchorResponse(block_id="b1", quote="thoroughly"),
            form="thoroughly",
            context=PronunciationContextResponse(None, None, None, is_proper_name=False),
            selection_reason="unpredictable_spelling",
        ),
    )


def test_v2_and_v1_gloss_empty_string_coerced_to_none_without_dropping_candidate() -> None:
    """MR Q4: empty/blank `gloss` coerces to `None` instead of dropping candidates via ValidationError."""
    v2_data = _compact_payload(
        4,
        [
            {"block_id": "b1", "quote": "mysterious", "gloss": "  таинственный  "},
            {"block_id": "b1", "quote": "colonel", "gloss": ""},
            {"block_id": "b2", "quote": "chaos", "gloss": "   "},
            {"block_id": "b2", "quote": "queue", "gloss": None},
            {"block_id": "b2", "quote": "subtle"},
        ],
    )
    v2_parsed = parse_payload(
        LLMResponseKind.TRANSLATION_RESULT,
        as_content(v2_data),
        contract_version=4,
        pronunciation_candidates_version=2,
    )
    assert [(c.anchor.quote, c.gloss) for c in v2_parsed.pronunciation_candidates] == [
        ("mysterious", "таинственный"),
        ("colonel", None),
        ("chaos", None),
        ("queue", None),
        ("subtle", None),
    ]

    v1_ctx = {
        "meaning_in_context": None,
        "part_of_speech": "adjective",
        "grammatical_form": "base",
        "is_proper_name": False,
    }
    v1_data = _compact_payload(
        4,
        [
            {
                "anchor": {"block_id": "b1", "quote": "mysterious"},
                "context": v1_ctx,
                "selection_reason": "unpredictable_stress",
                "gloss": "таинственный",
            },
            {
                "anchor": {"block_id": "b2", "quote": "colonel"},
                "context": v1_ctx,
                "selection_reason": "unpredictable_spelling",
                "gloss": "",
            },
        ],
    )
    v1_parsed = parse_payload(
        LLMResponseKind.TRANSLATION_RESULT,
        as_content(v1_data),
        contract_version=4,
        pronunciation_candidates_version=1,
    )
    assert [(c.anchor.quote, c.gloss) for c in v1_parsed.pronunciation_candidates] == [
        ("mysterious", "таинственный"),
        ("colonel", None),
    ]

    v2_rule = pronunciation_candidates_compact_rule("a2")
    assert '{"block_id": "bN", "quote": "слово", "gloss": "..."} — без других полей.' in v2_rule
    assert "english_help" in v2_rule
    v1_rule = pronunciation_candidates_rule("a2")
    assert "gloss" in v1_rule and "english_help" in v1_rule


def test_dictionary_gloss_and_english_to_russian_homograph_rule():
    from linguary.application.prompts.shared import note_discipline_rules
    from linguary.application.validators.pronunciation import sanitize_pronunciation_gloss

    for rule in (pronunciation_candidates_rule, pronunciation_candidates_compact_rule):
        assert "базовое словарное значение в начальной форме" in rule("a2")
    for src, tgt in (("en", "ru"), ("ru", "en"), ("en", "de")):
        notes = note_discipline_rules("b1", source_language=src, target_language=tgt)
        assert ("произносится как «red»" in notes) == (src == "en" and tgt == "ru")
    for word, gloss in (("straight", "прямо"), ("plain", "просто"), ("utter", "совсем")):
        assert sanitize_pronunciation_gloss(f"— «{gloss}».", word) == gloss
        assert sanitize_pronunciation_gloss(gloss, "precious") is None
