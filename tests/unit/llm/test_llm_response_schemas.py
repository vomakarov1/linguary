"""Structured model response schemas: what the adapter boundary rejects."""

from __future__ import annotations

import pytest
from llm_payload_factories import analysis_payload, as_content, block_payload, translation_payload
from pydantic import ValidationError

from linguary.adapters.llm.json_schema import strict_json_schema
from linguary.adapters.llm.payloads import schema_for
from linguary.application.ports.llm import LLMResponseKind, LLMResponseFormatError
from linguary.adapters.llm.schemas import (
    BlockResultSchema,
    ChapterAnalysisSchema,
    TranslationResultSchema,
)
from linguary.domain import BlockTreatment


def test_old_analysis_schema_unchanged() -> None:
    old = schema_for(LLMResponseKind.CHAPTER_ANALYSIS)
    assert old is ChapterAnalysisSchema
    assert "name_translation_assessment" not in old.model_json_schema()["$defs"]["GlossaryCandidateSchema"]["properties"]


@pytest.mark.parametrize("version", [1, 2, 3])
def test_name_analysis_extension_for_versions_1_2_3(version: int) -> None:
    model = schema_for(LLMResponseKind.CHAPTER_ANALYSIS, contract_version=version, name_translation_policy_version=1)
    candidate = next(node for node in _walk(strict_json_schema(model)) if isinstance(node, dict) and "name_translation_assessment" in node.get("properties", {}))
    assert "name_translation_assessment" in candidate["required"]
    assert candidate["properties"]["name_translation_assessment"]
    assessment = next(node for node in _walk(strict_json_schema(model)) if isinstance(node, dict) and "opaque_name" in node.get("properties", {}))
    assert "opaque_name" in assessment["required"]
    with pytest.raises(LLMResponseFormatError):
        schema_for(LLMResponseKind.CHAPTER_ANALYSIS, contract_version=version, name_translation_policy_version=2)


def test_english_help_v4_unchanged() -> None:
    assert schema_for(LLMResponseKind.TRANSLATION_RESULT, contract_version=4, name_translation_policy_version=1) is schema_for(LLMResponseKind.TRANSLATION_RESULT, contract_version=4)


def test_correct_analysis_response_passes_schema() -> None:
    """Valid chapter analysis response passes schema validation."""
    schema = ChapterAnalysisSchema.model_validate_json(as_content(analysis_payload()))

    assert [item.source_block_id for item in schema.treatment_plan] == ["block-1", "block-2"]


def test_correct_translation_response_passes_schema() -> None:
    """Valid block group processing response passes schema validation."""
    schema = TranslationResultSchema.model_validate_json(as_content(translation_payload()))

    assert [block.source_block_id for block in schema.blocks] == ["block-1", "block-2"]


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("не json вовсе", id="not-json"),
        pytest.param('{"blocks": [', id="truncated-json"),
        pytest.param("[]", id="json-array-instead-of-object"),
    ],
)
def test_invalid_json_is_rejected(content: str) -> None:
    """A response that is not a JSON object is rejected by the schema."""
    with pytest.raises(ValidationError):
        TranslationResultSchema.model_validate_json(content)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            block_payload(source_block_id=""), id="empty-block-id"
        ),
        pytest.param(
            {key: value for key, value in block_payload().items() if key != "source_block_id"},
            id="missing-block-id",
        ),
    ],
)
def test_block_result_without_block_id_is_rejected(payload: dict[str, object]) -> None:
    """A result without a block identifier cannot be stored and is rejected by the schema."""
    with pytest.raises(ValidationError):
        BlockResultSchema.model_validate(payload)


@pytest.mark.parametrize(
    "treatment",
    [
        pytest.param("PRESERVE_ONLY", id="non-textual-treatment"),
        pytest.param("DROP_WITH_WARNING", id="dropped-treatment"),
        pytest.param("translate", id="wrong-case"),
        pytest.param("REWRITE", id="unknown-treatment"),
    ],
)
def test_unknown_treatment_is_rejected(treatment: str) -> None:
    """The model cannot choose a treatment outside the three textual ones."""
    with pytest.raises(ValidationError):
        BlockResultSchema.model_validate(block_payload(treatment=treatment))


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(block_payload(translated_text=None), id="null-translation"),
        pytest.param(block_payload(translated_text="   "), id="blank-translation"),
    ],
)
def test_translate_without_translation_is_rejected(payload: dict[str, object]) -> None:
    """For 'TRANSLATE' treatment, a full translation is required (PRD § 15)."""
    with pytest.raises(ValidationError):
        BlockResultSchema.model_validate(payload)


def test_read_as_is_with_glossary_hints_is_rejected() -> None:
    """A 'READ_AS_IS' block receives neither translation nor glossary hints (PRD § 15)."""
    payload = block_payload(
        treatment="READ_AS_IS",
        translated_text=None,
        glossary_hints=[{"original": "sir", "translation": "сэр", "note": None}],
    )

    with pytest.raises(ValidationError):
        BlockResultSchema.model_validate(payload)


def test_read_as_is_without_content_passes_schema() -> None:
    """A 'READ_AS_IS' block without translation or hints is valid."""
    schema = BlockResultSchema.model_validate(
        block_payload(treatment="READ_AS_IS", translated_text=None, glossary_hints=[])
    )

    assert schema.translated_text is None


def test_glossary_only_without_hints_is_rejected() -> None:
    """For 'GLOSSARY_ONLY' treatment, glossary hints are required (PRD § 15)."""
    payload = block_payload(
        treatment="GLOSSARY_ONLY", translated_text=None, glossary_hints=[]
    )

    with pytest.raises(ValidationError):
        BlockResultSchema.model_validate(payload)


def test_glossary_only_with_full_translation_is_rejected() -> None:
    """Full translation is allowed only for 'TRANSLATE' (PRD § 15)."""
    payload = block_payload(
        treatment="GLOSSARY_ONLY",
        translated_text="Полный перевод",
        glossary_hints=[{"original": "entailed", "translation": "заповедный", "note": None}],
    )

    with pytest.raises(ValidationError):
        BlockResultSchema.model_validate(payload)


@pytest.mark.parametrize(
    "confidence",
    [pytest.param(-0.1, id="below-range"), pytest.param(1.5, id="above-range")],
)
def test_glossary_candidate_confidence_range_is_enforced(confidence: float) -> None:
    """Glossary candidate confidence must be in the 0..1 range (DTO-02)."""
    payload = analysis_payload()
    payload["glossary_candidates"][0]["confidence"] = confidence

    with pytest.raises(ValidationError):
        ChapterAnalysisSchema.model_validate(payload)


def test_unexpected_field_is_rejected() -> None:
    """An unexpected field indicates the model did not adhere to the schema."""
    with pytest.raises(ValidationError):
        ChapterAnalysisSchema.model_validate(analysis_payload(commentary="я старалась"))


def test_schema_treatments_match_textual_domain_treatments() -> None:
    """Schema treatments match textual domain treatments.

    A mismatch would indicate the model is offered a treatment missing from the domain,
    or that a new textual treatment was not added to the schema.
    """
    domain_treatments = {
        treatment.value for treatment in BlockTreatment if treatment.is_textual
    }

    assert _treatment_values() == domain_treatments


def _treatment_values() -> set[str]:
    """Treatment values declared in the block result schema."""
    schema = BlockResultSchema.model_json_schema()
    field = schema["properties"]["treatment"]
    if "$ref" in field:
        field = schema["$defs"][field["$ref"].rsplit("/", maxsplit=1)[-1]]
    return set(field["enum"])


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(ChapterAnalysisSchema, id="chapter-analysis"),
        pytest.param(TranslationResultSchema, id="translation-result"),
    ],
)
def test_strict_json_schema_has_no_value_constraints(model: type) -> None:
    """The provider schema defines structure without value constraints.

    Support varies among compatible servers, and strict mode in some of them
    rejects such requests entirely.
    """
    rendered = repr(strict_json_schema(model))

    assert "minLength" not in rendered
    assert "minItems" not in rendered
    assert "minimum" not in rendered


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(ChapterAnalysisSchema, id="chapter-analysis"),
        pytest.param(TranslationResultSchema, id="translation-result"),
    ],
)
def test_strict_json_schema_forbids_additional_properties(model: type) -> None:
    """Each schema object forbids additional properties, as required by strict output."""
    schema = strict_json_schema(model)
    objects = [
        node
        for node in _walk(schema)
        if isinstance(node, dict) and node.get("type") == "object"
    ]

    assert objects
    assert all(node.get("additionalProperties") is False for node in objects)
    assert all(set(node.get("required", [])) == set(node.get("properties", {})) for node in objects)


def test_treatment_plan_item_asks_only_for_block_and_treatment() -> None:
    """Treatment plan item contains only block and treatment, without justification (QA-13).

    Treatment reasons were not stored anywhere, while each added output tokens
    to the analysis response, directly impacting latency.
    """
    schema = strict_json_schema(ChapterAnalysisSchema)
    plan_items = [
        node
        for node in _walk(schema)
        if isinstance(node, dict)
        and set(node.get("properties", {})) >= {"source_block_id", "treatment"}
        and "translated_text" not in node.get("properties", {})
    ]

    assert plan_items
    assert all(
        set(node["properties"]) == {"source_block_id", "treatment"} for node in plan_items
    )


def test_treatment_plan_item_with_reason_is_rejected() -> None:
    """A response with the legacy reason field violates the schema and is rejected."""
    payload = analysis_payload()
    payload["treatment_plan"][0]["reason"] = "обычный повествовательный абзац"

    with pytest.raises(ValidationError):
        ChapterAnalysisSchema.model_validate_json(as_content(payload))


def _walk(node: object) -> list[object]:
    """All schema nodes, including nested definitions."""
    found = [node]
    if isinstance(node, dict):
        for value in node.values():
            found.extend(_walk(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_walk(item))
    return found


def test_v1_schema_unchanged():
    import hashlib
    import json
    from linguary.adapters.llm.payloads import schema_for
    from linguary.application.ports.llm import LLMResponseKind
    expected = {'chapter_analysis': '9c354997070f86d64b9ec7fb9ef3d741b76f7f2a08c84bf6bb8eccf9c9622b88', 'translation_result': '85cdddc508275c54c92f92cc5e39b7f9a5cbb0a0388051c093d7ad5329ba25f9', 'quality_review': 'c84bbec81eb8da5eef55c2ea704d74d116253b2557d9a93d78e03c856934f22e'}
    for kind in map(LLMResponseKind, expected):
        wire = strict_json_schema(schema_for(kind))
        assert hashlib.sha256(json.dumps(wire, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == expected[kind.value]


def test_v2_preserves_exact_source_substrings():
    from linguary.adapters.llm.schemas import SourceAnchorSchema, HelpEvidenceSchema
    anchor = SourceAnchorSchema(block_id='b1', start=0, end=5, quote='Echo ')
    assert anchor.quote == 'Echo '
    evidence = HelpEvidenceSchema(difficulty_id='d', point_id='p', source_block_id='b1', artifact_kind='language_note.note', artifact_index=0, body_excerpt=' two meanings ')
    assert evidence.body_excerpt == ' two meanings '


@pytest.mark.parametrize('version', [1, 2, 3, 4])
def test_pronunciation_provider_schema_stays_strict(version):
    schema = strict_json_schema(schema_for(LLMResponseKind.TRANSLATION_RESULT,
        contract_version=version, pronunciation_candidates_version=1))
    objects = [node for node in _walk(schema) if isinstance(node, dict) and node.get('type') == 'object']
    assert objects and all(node['additionalProperties'] is False for node in objects)
    assert all(set(node['required']) == set(node['properties']) for node in objects)
    candidate = schema['$defs']['PronunciationCandidateSchema']
    assert set(candidate['properties']) == {'anchor', 'context', 'selection_reason', 'gloss'}
    assert set(candidate['required']) == {'anchor', 'context', 'selection_reason', 'gloss'}
    assert schema['properties']['pronunciation_candidates']['items'] == {'$ref': '#/$defs/PronunciationCandidateSchema'}


@pytest.mark.parametrize('version,def_name', [(3, 'ContextFactSchema'), (5, 'QuotedContextFactSchema')])
def test_strict_json_schema_includes_context_fact_value_in_required(version: int, def_name: str) -> None:
    schema = strict_json_schema(
        schema_for(LLMResponseKind.CHAPTER_ANALYSIS, contract_version=version)
    )
    objects = [node for node in _walk(schema) if isinstance(node, dict) and node.get('type') == 'object']
    assert objects
    assert all(set(node['required']) == set(node['properties']) for node in objects)
    fact_schema = schema['$defs'][def_name]
    assert 'value' in fact_schema['properties']
    assert 'value' in fact_schema['required']


def test_pronunciation_candidate_schema_omits_form_and_falls_back_to_anchor_quote() -> None:
    from linguary.adapters.llm.payloads import parse_payload
    from linguary.adapters.llm.schemas import PronunciationCandidateSchema

    schema = strict_json_schema(
        schema_for(
            LLMResponseKind.TRANSLATION_RESULT,
            contract_version=1,
            pronunciation_candidates_version=1,
        )
    )
    candidate_def = schema['$defs']['PronunciationCandidateSchema']
    assert 'form' not in candidate_def['properties']
    assert 'form' not in candidate_def['required']

    raw_candidate = {
        'anchor': {'block_id': 'block-1', 'quote': ' Worcester '},
        'context': {
            'meaning_in_context': None,
            'part_of_speech': 'proper noun',
            'grammatical_form': 'singular',
            'is_proper_name': True,
        },
        'selection_reason': 'unpredictable_spelling',
    }
    payload = translation_payload(pronunciation_candidates=[raw_candidate])
    parsed = parse_payload(
        LLMResponseKind.TRANSLATION_RESULT,
        as_content(payload),
        contract_version=1,
        pronunciation_candidates_version=1,
    )
    assert len(parsed.pronunciation_candidates) == 1
    assert parsed.pronunciation_candidates[0].form == ' Worcester '
    assert parsed.pronunciation_candidates[0].anchor.quote == ' Worcester '

    with pytest.raises(ValidationError):
        PronunciationCandidateSchema.model_validate(raw_candidate | {'form': 'other'})


def test_v5_schema_omits_constant_fields_while_v1_schema_unchanged() -> None:
    import hashlib
    import json
    from linguary.adapters.llm.payloads import parse_payload

    for name_policy_version in (None, 1):
        v5_model = schema_for(
            LLMResponseKind.CHAPTER_ANALYSIS,
            contract_version=5,
            name_translation_policy_version=name_policy_version,
        )
        v5_schema = strict_json_schema(v5_model)
        objects = [
            node
            for node in _walk(v5_schema)
            if isinstance(node, dict) and node.get("type") == "object"
        ]
        assert objects
        assert all(node.get("additionalProperties") is False for node in objects)
        assert all(set(node["required"]) == set(node["properties"]) for node in objects)

        plan_def = v5_schema["$defs"]["QuotedContentPlanSchema"]
        assert "version" not in plan_def["properties"]
        assert "profile" not in plan_def["properties"]
        assert "version" not in plan_def["required"]
        assert "profile" not in plan_def["required"]
        assert set(plan_def["properties"]) == {"difficulties", "context_facts"}

        fact_def = v5_schema["$defs"]["QuotedContextFactSchema"]
        assert "id" not in fact_def["properties"]
        assert "id" not in fact_def["required"]
        assert set(fact_def["properties"]) == {
            "kind",
            "anchors",
            "subject_anchor",
            "value",
            "certainty",
            "joint",
        }

    v3_schema = strict_json_schema(
        schema_for(LLMResponseKind.CHAPTER_ANALYSIS, contract_version=3)
    )
    assert {"version", "profile"} <= set(v3_schema["$defs"]["ContentPlanV3Schema"]["properties"])
    assert "id" in v3_schema["$defs"]["ContextFactSchema"]["properties"]

    raw_v5 = analysis_payload(
        content_plan={
            "difficulties": [
                {
                    "id": "d1",
                    "anchors": [{"block_id": "block-1", "quote": "truth"}],
                    "owner_block_id": "block-1",
                    "kind": "vocabulary",
                    "priority": "useful",
                    "help_kind": "explanation",
                    "required_points": [{"id": "p1", "description": "Explain word"}],
                }
            ],
            "context_facts": [
                {
                    "kind": "speaker",
                    "anchors": [{"block_id": "block-1", "quote": "Mr. Bennet"}],
                    "subject_anchor": {"block_id": "block-1", "quote": "Mr. Bennet"},
                    "value": "Mr. Bennet",
                    "certainty": "explicit",
                },
                {
                    "id": "   ",
                    "kind": "gender",
                    "anchors": [{"block_id": "block-2", "quote": "Mr. Bennet"}],
                    "subject_anchor": {"block_id": "block-2", "quote": "Mr. Bennet"},
                    "value": "male",
                    "certainty": "inferred",
                },
            ],
        }
    )
    parsed = parse_payload(
        LLMResponseKind.CHAPTER_ANALYSIS,
        as_content(raw_v5),
        contract_version=5,
    )
    assert parsed.content_plan is not None
    assert parsed.content_plan.version == 3
    assert parsed.content_plan.profile == "content-plan-v3"
    assert [f.id for f in parsed.content_plan.context_facts] == ["cf-1", "cf-2"]

    expected_v1 = {
        "chapter_analysis": "9c354997070f86d64b9ec7fb9ef3d741b76f7f2a08c84bf6bb8eccf9c9622b88",
        "translation_result": "85cdddc508275c54c92f92cc5e39b7f9a5cbb0a0388051c093d7ad5329ba25f9",
        "quality_review": "c84bbec81eb8da5eef55c2ea704d74d116253b2557d9a93d78e03c856934f22e",
    }
    for kind_name, expected_sha in expected_v1.items():
        wire = strict_json_schema(schema_for(LLMResponseKind(kind_name)))
        actual_sha = hashlib.sha256(
            json.dumps(wire, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert actual_sha == expected_sha




@pytest.mark.parametrize('kind_name,version', [
    ('chapter_analysis_narrative', 2), ('chapter_analysis_narrative', True),
    ('chapter_analysis_pedagogical', 0), ('chapter_analysis_pedagogical', 3),
    ('chapter_analysis_pedagogical', True),
])
def test_staged_schema_rejects_unknown_contract_versions(kind_name, version):
    with pytest.raises(LLMResponseFormatError):
        schema_for(LLMResponseKind(kind_name), contract_version=version)


@pytest.mark.parametrize('summary', [None, '', '   '])
def test_pedagogical_a2_schema_requires_nonempty_reader_summary(summary):
    model = schema_for(LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL, contract_version=2)
    data = {'treatment_plan': [], 'before_you_read': [], 'difficulties': [], 'before_you_read_evidence': []}
    if summary is not None:
        data['reader_chapter_summary'] = summary
    with pytest.raises(ValidationError):
        model.model_validate(data)


def test_pedagogical_b2_schema_forbids_reader_summary():
    model = schema_for(LLMResponseKind.CHAPTER_ANALYSIS_PEDAGOGICAL)
    with pytest.raises(ValidationError):
        model.model_validate({'treatment_plan': [], 'before_you_read': [], 'difficulties': [],
                             'before_you_read_evidence': [], 'reader_chapter_summary': 'unexpected'})


@pytest.mark.parametrize('name_policy', [None, 1])
@pytest.mark.parametrize('kind_name,version', [
    ('chapter_analysis_narrative', 1), ('chapter_analysis_pedagogical', 1),
    ('chapter_analysis_pedagogical', 2),
])
def test_staged_provider_schemas_are_strict(kind_name, version, name_policy):
    wire = strict_json_schema(schema_for(LLMResponseKind(kind_name), contract_version=version,
                                        name_translation_policy_version=name_policy))
    objects = [node for node in _walk(wire) if isinstance(node, dict) and node.get('type') == 'object']
    assert objects
    assert all(node.get('additionalProperties') is False for node in objects)
    assert all(set(node['required']) == set(node['properties']) for node in objects)


@pytest.mark.parametrize('field', ['start_block_id', 'end_block_id', 'summary'])
def test_scene_schema_rejects_empty_required_fields(field):
    from linguary.adapters.llm.schemas import QuotedSceneSchema
    data = {'start_block_id': 'b1', 'end_block_id': 'b2', 'summary': 'A scene.', field: ' '}
    with pytest.raises(ValidationError):
        QuotedSceneSchema.model_validate(data)


@pytest.mark.parametrize('field', ['subject', 'detail'])
def test_visual_fact_schema_rejects_empty_description(field):
    from linguary.adapters.llm.schemas import QuotedSceneVisualFactSchema
    data = {'anchor': {'block_id': 'b1', 'quote': 'Holmes'}, 'subject': 'Holmes', 'detail': 'coat', field: ' '}
    with pytest.raises(ValidationError):
        QuotedSceneVisualFactSchema.model_validate(data)


def test_quoted_context_fact_inferred_falls_back_to_subject_anchor_when_anchors_empty():
    import json
    from linguary.adapters.llm.json_schema import strict_json_schema
    from linguary.adapters.llm.payloads import parse_payload
    from linguary.adapters.llm.schemas import NarrativeAnalysisSchema, QuotedContextFactSchema
    from linguary.application.ports.llm import LLMResponseKind

    inferred = QuotedContextFactSchema.model_validate(
        {
            "kind": "speaker",
            "anchors": [],
            "subject_anchor": {"block_id": "b1", "quote": "‘What’s his name again?’"},
            "value": "Mr Dursley",
            "certainty": "inferred",
        }
    )
    assert len(inferred.anchors) == 1
    assert inferred.anchors[0].block_id == "b1"
    assert inferred.anchors[0].quote == "‘What’s his name again?’"

    # End-to-end through parse_payload for narrative analysis.
    narrative_json = json.dumps(
        {
            "translation_instructions": "Keep tone.",
            "chapter_summary": "Summary.",
            "glossary_candidates": [],
            "context_facts": [
                {
                    "kind": "speaker",
                    "anchors": [],
                    "subject_anchor": {"block_id": "b1", "quote": "‘What’s his name again?’"},
                    "value": "Mr Dursley",
                    "certainty": "inferred",
                }
            ],
            "scenes": [],
        }
    )
    parsed = parse_payload(LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE, narrative_json)
    assert len(parsed.context_facts) == 1
    assert len(parsed.context_facts[0].anchors) == 1

    # Strict JSON schema still requires `anchors` on QuotedContextFactSchema.
    schema = strict_json_schema(NarrativeAnalysisSchema)
    cf_def = schema["$defs"]["QuotedContextFactSchema"]
    assert "anchors" in cf_def["required"]

    # Explicit, unknown, invalid subject_anchor, or inferred with value=None are still rejected.
    for bad_payload in (
        {
            "kind": "speaker",
            "anchors": [],
            "subject_anchor": {"block_id": "b1", "quote": "‘What’s his name again?’"},
            "value": "Mr Dursley",
            "certainty": "explicit",
        },
        {
            "kind": "speaker",
            "anchors": [],
            "subject_anchor": {"block_id": "b1", "quote": "‘What’s his name again?’"},
            "value": None,
            "certainty": "unknown",
        },
        {
            "kind": "speaker",
            "anchors": [],
            "subject_anchor": {"block_id": "b1", "quote": "‘What’s his name again?’"},
            "value": None,
            "certainty": "inferred",
        },
        {
            "kind": "speaker",
            "anchors": [],
            "subject_anchor": {"block_id": "b1", "quote": "   "},
            "value": "Mr Dursley",
            "certainty": "inferred",
        },
    ):
        with pytest.raises(ValidationError):
            QuotedContextFactSchema.model_validate(bad_payload)


def test_difficulty_kind_schema_lists_vocabulary_first() -> None:
    from linguary.adapters.llm.json_schema import strict_json_schema
    from linguary.adapters.llm.schemas import PedagogicalAnalysisSchema

    schema = strict_json_schema(PedagogicalAnalysisSchema)
    defs = schema.get("$defs", {})
    kind_enum = defs["QuotedDifficultySchema"]["properties"]["kind"]["enum"]
    assert kind_enum[0] == "vocabulary"
    assert set(kind_enum) == {
        "vocabulary",
        "grammar",
        "idiom",
        "cultural_reference",
        "speech_style",
        "false_friend",
        "semantic_relation",
        "wordplay",
        "parody",
    }


def test_quoted_context_fact_joint_schema_validation_and_payload() -> None:
    import json
    from linguary.adapters.llm.json_schema import strict_json_schema
    from linguary.adapters.llm.payloads import parse_payload
    from linguary.adapters.llm.schemas import NarrativeAnalysisSchema, QuotedContextFactSchema
    from linguary.application.ports.llm import LLMResponseKind

    schema = strict_json_schema(NarrativeAnalysisSchema)
    cf_def = schema["$defs"]["QuotedContextFactSchema"]
    assert "joint" in cf_def["properties"]
    assert "joint" in cf_def["required"]

    valid_joint = QuotedContextFactSchema.model_validate(
        {
            "kind": "speaker",
            "anchors": [{"block_id": "b1", "quote": "they said together."}],
            "subject_anchor": {"block_id": "b1", "quote": "‘Hermione!’"},
            "value": "Harry Potter",
            "certainty": "inferred",
            "joint": True,
        }
    )
    assert valid_joint.joint is True

    default_joint = QuotedContextFactSchema.model_validate(
        {
            "kind": "speaker",
            "anchors": [{"block_id": "b1", "quote": "said Harry."}],
            "subject_anchor": {"block_id": "b1", "quote": "‘Hi,’"},
            "value": "Harry Potter",
            "certainty": "explicit",
        }
    )
    assert default_joint.joint is False

    for normalized_payload in (
        {
            "kind": "speaker",
            "anchors": [{"block_id": "b1", "quote": "they said"}],
            "subject_anchor": {"block_id": "b1", "quote": "‘Hi,’"},
            "value": None,
            "certainty": "unknown",
            "joint": True,
        },
        {
            "kind": "speaker",
            "anchors": [{"block_id": "b1", "quote": "they said"}],
            "subject_anchor": {"block_id": "b1", "quote": "‘Hi,’"},
            "value": "",
            "certainty": "inferred",
            "joint": True,
        },
        {
            "kind": "speaker",
            "anchors": [{"block_id": "b1", "quote": "they said"}],
            "subject_anchor": {"block_id": "b1", "quote": "‘Hi,’"},
            "value": "   ",
            "certainty": "inferred",
            "joint": True,
        },
    ):
        normalized = QuotedContextFactSchema.model_validate(normalized_payload)
        assert normalized.joint is False

    for bad_payload in (
        {
            "kind": "gender",
            "anchors": [{"block_id": "b1", "quote": "he"}],
            "subject_anchor": {"block_id": "b1", "quote": "he"},
            "value": "male",
            "certainty": "explicit",
            "joint": True,
        },
        {
            "kind": "gender",
            "anchors": [{"block_id": "b1", "quote": "he"}],
            "subject_anchor": {"block_id": "b1", "quote": "he"},
            "value": None,
            "certainty": "unknown",
            "joint": True,
        },
        {
            "kind": "pronoun_referent",
            "anchors": [{"block_id": "b1", "quote": "he"}],
            "subject_anchor": {"block_id": "b1", "quote": "he"},
            "value": "Harry",
            "certainty": "inferred",
            "joint": True,
        },
        {
            "kind": "pronoun_referent",
            "anchors": [{"block_id": "b1", "quote": "he"}],
            "subject_anchor": {"block_id": "b1", "quote": "he"},
            "value": None,
            "certainty": "unknown",
            "joint": True,
        },
        {
            "kind": "speaker",
            "anchors": [{"block_id": "b1", "quote": "they said"}],
            "subject_anchor": {"block_id": "b1", "quote": "‘Hi,’"},
            "value": "Harry",
            "certainty": "inferred",
            "joint": 1,
        },
        {
            "kind": "speaker",
            "anchors": [{"block_id": "b1", "quote": "they said"}],
            "subject_anchor": {"block_id": "b1", "quote": "‘Hi,’"},
            "value": None,
            "certainty": "unknown",
            "joint": 1,
        },
    ):
        with pytest.raises(ValidationError):
            QuotedContextFactSchema.model_validate(bad_payload)

    narrative_json = json.dumps(
        {
            "translation_instructions": "Keep tone.",
            "chapter_summary": "Summary.",
            "glossary_candidates": [],
            "context_facts": [
                {
                    "kind": "speaker",
                    "anchors": [{"block_id": "b1", "quote": "they said together."}],
                    "subject_anchor": {"block_id": "b1", "quote": "‘Hermione!’"},
                    "value": "Harry Potter",
                    "certainty": "inferred",
                    "joint": True,
                },
                {
                    "kind": "speaker",
                    "anchors": [{"block_id": "b2", "quote": "voices cried out."}],
                    "subject_anchor": {"block_id": "b2", "quote": "‘Watch out!’"},
                    "value": None,
                    "certainty": "unknown",
                    "joint": True,
                },
            ],
            "scenes": [],
        }
    )
    parsed = parse_payload(LLMResponseKind.CHAPTER_ANALYSIS_NARRATIVE, narrative_json)
    assert [f.joint for f in parsed.context_facts] == [True, False]
    assert parsed.context_facts[1].certainty == "unknown"
    assert parsed.context_facts[1].value is None

