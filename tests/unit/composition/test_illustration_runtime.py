"""Unit tests for `IllustrationRuntime` and `IllustrationWireSizer` (`P2.T2`)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from linguary.adapters.config import AppSettings, LLMSettings
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.adapters.llm.openai_compatible import serialize_request
from linguary.adapters.llm.rate_limit import LLMRateLimiter
from linguary.application.illustration_context import is_incompatible_route_error
from linguary.application.ports.llm import (
    LLMConfigurationError,
    LLMProviderError,
    LLMRequest,
    LLMResponseKind,
)
from linguary.composition.illustration_runtime import IllustrationRuntime
from linguary.composition.migrations import apply_migrations
from linguary.composition.runtime_settings import RuntimeGeneration, RuntimeSettings
from linguary.domain import LLMCallStage
from linguary.domain.illustrations import (
    IllustrationConflictError,
    IllustrationPolicy,
    IllustrationReasonCode,
    IllustrationSettings,
    IllustrationSettingsRevision,
    IllustrationValidationError,
)


class _DummyConfigured:
    async def aclose(self) -> None:
        return None


def _make_runtime_settings(llm: LLMSettings) -> RuntimeSettings:
    app_settings = AppSettings(llm=llm)

    def _factory(candidate: AppSettings, *, conditions=None):
        del conditions
        return RuntimeGeneration(
            settings=candidate,
            configured_client=_DummyConfigured(),  # type: ignore[arg-type]
            analysis=None,  # type: ignore[arg-type]
            processing=None,  # type: ignore[arg-type]
            regeneration=None,  # type: ignore[arg-type]
        )

    return RuntimeSettings(app_settings, _factory(app_settings), revision=1, generation_factory=_factory)


def _revision(
    *,
    model_reference: str | None = "anthropic/claude-sonnet-4",
    model_prompts: str | None = "openai/gpt-5",
    policy: IllustrationPolicy | None = None,
) -> IllustrationSettingsRevision:
    settings = IllustrationSettings(
        enabled=True,
        max_per_chapter=3,
        model_reference=model_reference,
        model_prompts=model_prompts,
        policy=policy or IllustrationPolicy(),
    )
    return IllustrationSettingsRevision(
        id=str(uuid4()),
        book_id="book-1",
        revision=1,
        settings_sha256=settings.sha256(),
        settings=settings,
        created_at=datetime(2026, 11, 1, tzinfo=UTC),
    )


async def test_illustration_runtime_sizer_without_key_route_unavailable_injected_client_dynamic_settings_pool_and_aclose(
    tmp_path: Path,
) -> None:
    db = tmp_path / "rt.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    limiter = LLMRateLimiter(None, max_concurrency=2)

    # 1. Without API key: sizer_for works, client_for raises route_unavailable.
    no_key_llm = LLMSettings(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-5-mini",
        api_key=None,
        reasoning_effort="high",
    )
    rt_settings = _make_runtime_settings(no_key_llm)
    runtime = IllustrationRuntime(
        runtime_settings=rt_settings,
        rate_limiter=limiter,
        unit_of_work=uow,
    )
    rev = _revision()
    assert runtime.is_provider_ready() is False
    assert runtime.default_model() == "openai/gpt-5-mini"

    sizer = runtime.sizer_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    req = LLMRequest(
        kind=LLMResponseKind.ILLUSTRATION_EXTRACT,
        instructions="Extract facts.",
        input_text="Alice stepped into the quiet hall.",
    )
    snap = sizer.measure(req)
    assert snap.size_bytes > 0
    assert len(snap.sha256) == 64

    with pytest.raises(IllustrationConflictError) as err:
        runtime.client_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert err.value.reason_code == IllustrationReasonCode.ROUTE_UNAVAILABLE.value

    # 2. Dynamically updating RuntimeSettings with an API key enables client_for, reuses pool,
    #    isolates reasoning_effort, and cleanly closes pooled + evicted clients on aclose().
    with_key_llm = replace(no_key_llm, api_key="sk-test-1")
    rt_settings.publish(rt_settings.prepare(AppSettings(llm=with_key_llm)), revision=2)
    assert runtime.is_provider_ready() is True

    c1 = runtime.client_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    c2 = runtime.client_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert len(runtime._pool) == 1
    pooled_client = next(iter(runtime._pool.values()))
    assert pooled_client._allow_explicit_prompt_cache is False
    assert pooled_client._settings.reasoning_effort is None
    assert pooled_client._settings.temperature is None
    assert pooled_client._settings.max_output_tokens == 16384
    assert c1._inner.inner is c2._inner.inner  # type: ignore[attr-defined]

    # Updating transport key rotates pool and tracks retired client for aclose().
    rt_settings.publish(
        rt_settings.prepare(AppSettings(llm=replace(with_key_llm, api_key="sk-test-2"))),
        revision=3,
    )
    runtime.client_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert len(runtime._retired) == 1
    await runtime.aclose()
    assert len(runtime._pool) == 0
    assert len(runtime._retired) == 0

    # 3. Injected FakeLLMClient works without api_key.
    fake = FakeLLMClient(
        [
            FakeReply(
                content=json.dumps(
                    {
                        "contract_version": 1,
                        "moment_id": "m1",
                        "scene_composition_en": "Ink drawing.",
                        "depicted_entity_ids": [],
                        "used_fact_ids": [],
                        "used_design_keys": [],
                        "assumptions_ru": [],
                    }
                )
            )
        ]
    )
    injected_rt = IllustrationRuntime(
        runtime_settings=_make_runtime_settings(no_key_llm),
        rate_limiter=limiter,
        unit_of_work=uow,
        injected_client=fake,
    )
    assert injected_rt.is_provider_ready() is True
    client = injected_rt.client_for(rev, LLMCallStage.ILLUSTRATION_CHAPTER)
    resp = await client.generate(
        LLMRequest(
            kind=LLMResponseKind.ILLUSTRATION_PROMPT,
            instructions="Compose.",
            input_text="Details.",
        )
    )
    assert resp.payload.moment_id == "m1"
    await injected_rt.aclose()


def test_illustration_policy_defaults_backward_compat_and_temperature_validation() -> None:
    default_policy = IllustrationPolicy()
    assert (
        default_policy.max_request_bytes,
        default_policy.identity_candidate_page_size,
        default_policy.selection_fan_in,
    ) == (40_960, 64, 40)
    assert default_policy.initial_target_bytes == 39_760
    omitted = IllustrationPolicy.from_payload({})
    assert (omitted.max_request_bytes, omitted.identity_candidate_page_size, omitted.selection_fan_in) == (
        24_576, 16, 8,
    )
    assert default_policy.temperature is None
    assert default_policy.max_completion_tokens == 16384
    assert default_policy.max_repair_turns == 2
    assert default_policy.to_payload()["temperature"] is None
    assert default_policy.to_payload()["max_completion_tokens"] == 16384
    assert default_policy.to_payload()["max_repair_turns"] == 2

    legacy = IllustrationPolicy.from_payload(
        {"temperature": 0.2, "max_completion_tokens": 4096}
    )
    assert legacy.temperature == 0.2
    assert legacy.max_completion_tokens == 4096
    assert legacy.max_repair_turns == 2

    explicit_one = IllustrationPolicy.from_payload({"max_repair_turns": 1})
    assert explicit_one.max_repair_turns == 1

    zero_temp = IllustrationPolicy.from_payload({"temperature": 0.0})
    assert zero_temp.temperature == 0.0
    assert zero_temp.max_completion_tokens == 16384

    for bad_temp in (-0.1, 2.5, True, "0.2", float("nan"), float("inf")):
        with pytest.raises(IllustrationValidationError):
            IllustrationPolicy(temperature=bad_temp)  # type: ignore[arg-type]


async def test_illustration_runtime_model_compatibility_reasoning_inheritance_and_pool_keys(
    tmp_path: Path,
) -> None:
    db = tmp_path / "rt-compat.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    limiter = LLMRateLimiter(None, max_concurrency=2)

    primary_llm = LLMSettings(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="deepseek/deepseek-v4.1-flash-1017",
        api_key="sk-test",
        temperature=None,
        max_output_tokens=32768,
        reasoning_effort="low",
    )
    rt_settings = _make_runtime_settings(primary_llm)
    runtime = IllustrationRuntime(
        runtime_settings=rt_settings,
        rate_limiter=limiter,
        unit_of_work=uow,
    )

    # 1. Same model as primary: inherits reasoning_effort and max_output_tokens, omits temperature.
    same_rev = _revision(
        model_reference="deepseek/deepseek-v4.1-flash-1017",
        model_prompts="openai/gpt-4.1-mini",
    )
    req = LLMRequest(
        kind=LLMResponseKind.ILLUSTRATION_EXTRACT,
        instructions="Extract facts.",
        input_text="Alice stepped in.",
    )
    same_sizer = runtime.sizer_for(same_rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    wire_same = json.loads(
        serialize_request(
            req,
            same_sizer.settings,  # type: ignore[attr-defined]
            include_openrouter_provider=True,
            explicit_cache=False,
        )
    )
    assert "temperature" not in wire_same
    assert wire_same["max_completion_tokens"] == 32768
    assert same_sizer.settings.reasoning_effort == "low"  # type: ignore[attr-defined]

    # 2. Different model from primary: reasoning_effort and reasoning_max_tokens are None.
    diff_sizer = runtime.sizer_for(same_rev, LLMCallStage.ILLUSTRATION_CHAPTER)
    assert diff_sizer.settings.reasoning_effort is None  # type: ignore[attr-defined]
    assert diff_sizer.settings.reasoning_max_tokens is None  # type: ignore[attr-defined]
    assert diff_sizer.settings.max_output_tokens == 32768  # type: ignore[attr-defined]

    # 3. Non-OpenRouter URL with reasoning_max_tokens: does not inherit and sizer does not crash.
    non_or_llm = LLMSettings(
        provider="openai_compatible",
        base_url="https://api.openai.com/v1",
        model="deepseek/deepseek-v4.1-flash-1017",
        api_key="sk-test",
        max_output_tokens=32768,
        reasoning_effort=None,
        reasoning_max_tokens=4096,
    )
    rt_settings.publish(rt_settings.prepare(AppSettings(llm=non_or_llm)), revision=2)
    non_or_sizer = runtime.sizer_for(same_rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert non_or_sizer.settings.reasoning_max_tokens is None  # type: ignore[attr-defined]
    assert non_or_sizer.measure(req).size_bytes > 0

    # 4. OpenRouter with reasoning_max_tokens >= effective_max_tokens resets reasoning_max_tokens.
    bad_budget_llm = LLMSettings(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="deepseek/deepseek-v4.1-flash-1017",
        api_key="sk-test",
        max_output_tokens=None,
        reasoning_effort=None,
        reasoning_max_tokens=16384,
    )
    rt_settings.publish(rt_settings.prepare(AppSettings(llm=bad_budget_llm)), revision=3)
    bad_budget_sizer = runtime.sizer_for(same_rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert bad_budget_sizer.settings.reasoning_max_tokens is None  # type: ignore[attr-defined]

    # Valid OpenRouter reasoning_max_tokens < effective_max_tokens IS inherited for same model.
    ok_budget_llm = replace(bad_budget_llm, max_output_tokens=32768, reasoning_max_tokens=4096)
    rt_settings.publish(rt_settings.prepare(AppSettings(llm=ok_budget_llm)), revision=4)
    ok_budget_sizer = runtime.sizer_for(same_rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert ok_budget_sizer.settings.reasoning_max_tokens == 4096  # type: ignore[attr-defined]

    # 5. Changing policy.temperature creates separate pool entry; changing base max_output_tokens retires old clients.
    runtime.client_for(same_rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    rev_temp = _revision(
        model_reference="deepseek/deepseek-v4.1-flash-1017",
        model_prompts="openai/gpt-4.1-mini",
        policy=IllustrationPolicy(temperature=0.3),
    )
    runtime.client_for(rev_temp, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert len(runtime._pool) == 2
    assert len(runtime._retired) == 0

    rt_settings.publish(
        rt_settings.prepare(AppSettings(llm=replace(ok_budget_llm, max_output_tokens=16384))),
        revision=5,
    )
    runtime.client_for(same_rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert len(runtime._pool) == 1
    assert len(runtime._retired) == 2
    await runtime.aclose()


def test_is_incompatible_route_error_classification() -> None:
    def _provider_err(msg: str, status_code: int | None = None) -> LLMProviderError:
        err = LLMProviderError(msg)
        if status_code is not None:
            err.status_code = status_code  # type: ignore[attr-defined]
        return err

    assert is_incompatible_route_error(LLMConfigurationError("missing key")) is True
    assert is_incompatible_route_error(
        _provider_err(
            "провайдер отверг запрос: 404 - No endpoints found that can handle the requested parameters",
            status_code=404,
        )
    ) is True
    assert is_incompatible_route_error(
        _provider_err("провайдер отверг запрос: 404 - No endpoints found")
    ) is True
    assert is_incompatible_route_error(
        _provider_err("400 - unsupported parameter: temperature", status_code=400)
    ) is True
    # Context limit errors and numeric token counts must NOT false-positive.
    assert is_incompatible_route_error(
        _provider_err("context_length exceeded: 404 tokens over limit", status_code=400)
    ) is False
    assert is_incompatible_route_error(
        _provider_err("rate limit exceeded after 404 tokens", status_code=429)
    ) is False
    assert is_incompatible_route_error(
        _provider_err("generic error with 404 tokens in prompt", status_code=400)
    ) is False


async def test_stage_max_completion_tokens_and_reasoning_max_tokens_stage_cap(
    tmp_path: Path,
) -> None:
    from linguary.application.illustration_context import (
        MIN_ILLUSTRATION_STAGE_COMPLETION_TOKENS,
        IllustrationContext,
        _stage_max_completion_tokens,
    )
    from linguary.domain.illustrations import IllustrationScopeStage

    assert MIN_ILLUSTRATION_STAGE_COMPLETION_TOKENS == 6144
    default_policy = IllustrationPolicy()
    for small_stage in (
        IllustrationScopeStage.DESIGN,
        IllustrationScopeStage.FACT_SCOPE,
        IllustrationScopeStage.PROMPT,
    ):
        assert _stage_max_completion_tokens(small_stage, default_policy) == 6144
    for large_stage in (
        IllustrationScopeStage.SELECTION,
        IllustrationScopeStage.ALIAS,
        IllustrationScopeStage.CANDIDATES,
    ):
        assert _stage_max_completion_tokens(large_stage, default_policy) == 8192

    assert _stage_max_completion_tokens(IllustrationScopeStage.EXTRACT, default_policy) == 12288

    tight_policy = IllustrationPolicy(max_completion_tokens=4096)
    assert _stage_max_completion_tokens(IllustrationScopeStage.DESIGN, tight_policy) == 4096
    assert _stage_max_completion_tokens(IllustrationScopeStage.EXTRACT, tight_policy) == 4096

    design_req = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_DESIGN,
        stage=IllustrationScopeStage.DESIGN,
        input_payload={"entity_id": "ent-1"},
        book_id="book-1",
        conditions_id=None,
        policy=default_policy,
    )
    assert design_req.max_completion_tokens == 6144

    extract_req = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_EXTRACT,
        stage=IllustrationScopeStage.EXTRACT,
        input_payload={"units": []},
        book_id="book-1",
        conditions_id=None,
        policy=default_policy,
    )
    assert extract_req.max_completion_tokens == 12288

    # OpenRouter with base_llm.reasoning_max_tokens=8192 (or 6144) must clear reasoning_max_tokens
    # so serialize_request on DESIGN (max_completion_tokens=6144) never raises LLMConfigurationError.
    db = tmp_path / "rt-stage-cap.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    limiter = LLMRateLimiter(None, max_concurrency=2)
    or_llm = LLMSettings(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="deepseek/deepseek-v4.1-flash-1017",
        api_key="sk-test",
        max_output_tokens=32768,
        reasoning_effort=None,
        reasoning_max_tokens=8192,
    )
    rt_settings = _make_runtime_settings(or_llm)
    runtime = IllustrationRuntime(
        runtime_settings=rt_settings,
        rate_limiter=limiter,
        unit_of_work=uow,
    )
    rev = _revision(
        model_reference="deepseek/deepseek-v4.1-flash-1017",
        model_prompts="deepseek/deepseek-v4.1-flash-1017",
        policy=default_policy,
    )
    sizer = runtime.sizer_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert sizer.settings.reasoning_max_tokens is None  # type: ignore[attr-defined]
    wire = json.loads(
        serialize_request(
            design_req,
            sizer.settings,  # type: ignore[attr-defined]
            include_openrouter_provider=True,
            explicit_cache=False,
        )
    )
    assert wire["max_completion_tokens"] == 6144
    assert "reasoning" not in wire

    # Boundary: reasoning_max_tokens == 6144 must also be cleared.
    rt_settings.publish(
        rt_settings.prepare(AppSettings(llm=replace(or_llm, reasoning_max_tokens=6144))),
        revision=2,
    )
    sizer_eq = runtime.sizer_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert sizer_eq.settings.reasoning_max_tokens is None  # type: ignore[attr-defined]
    assert sizer_eq.measure(design_req).size_bytes > 0

    # Valid reasoning_max_tokens < min(effective_max_tokens, policy.max_completion_tokens, 6144) is kept.
    rt_settings.publish(
        rt_settings.prepare(AppSettings(llm=replace(or_llm, reasoning_max_tokens=4096))),
        revision=3,
    )
    sizer_ok = runtime.sizer_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert sizer_ok.settings.reasoning_max_tokens == 4096  # type: ignore[attr-defined]
    assert sizer_ok.measure(design_req).size_bytes > 0

    # Low policy.max_completion_tokens=4096 clears reasoning_max_tokens=4096 too.
    rev_tight = _revision(
        model_reference="deepseek/deepseek-v4.1-flash-1017",
        model_prompts="deepseek/deepseek-v4.1-flash-1017",
        policy=tight_policy,
    )
    sizer_tight = runtime.sizer_for(rev_tight, LLMCallStage.ILLUSTRATION_REFERENCE)
    assert sizer_tight.settings.reasoning_max_tokens is None  # type: ignore[attr-defined]
    tight_design_req = IllustrationContext.build_for_kind(
        kind=LLMResponseKind.ILLUSTRATION_DESIGN,
        stage=IllustrationScopeStage.DESIGN,
        input_payload={"entity_id": "ent-1"},
        book_id="book-1",
        conditions_id=None,
        policy=tight_policy,
    )
    assert sizer_tight.measure(tight_design_req).size_bytes > 0
    await runtime.aclose()


def test_illustration_settings_stage_model_overrides_fallback_validation_and_legacy_sha() -> None:
    from linguary.domain.content_plan import canonical_sha
    from linguary.domain.illustrations import ILLUSTRATION_STAGE_MODEL_FIELDS, IllustrationScopeStage

    legacy_payload = {
        "schema_version": 1,
        "enabled": True,
        "max_per_chapter": 3,
        "style": "monochrome_ink",
        "model_reference": "ref-base",
        "model_prompts": "prompts-base",
        "languages": {"descriptions": "ru", "prompts": "en"},
        "policy": IllustrationPolicy().to_payload(),
    }
    base = IllustrationSettings(
        enabled=True,
        max_per_chapter=3,
        model_reference="ref-base",
        model_prompts="prompts-base",
    )
    # Omitting None stage overrides preserves exact legacy payload and settings_sha256.
    assert base.to_payload() == legacy_payload
    assert base.sha256() == canonical_sha(legacy_payload)
    assert base.stage_model_overrides() == {}
    assert IllustrationSettings.from_payload(legacy_payload) == base

    for stage in (
        IllustrationScopeStage.EXTRACT,
        IllustrationScopeStage.ALIAS,
        IllustrationScopeStage.DESIGN,
    ):
        assert base.model_for_stage(stage) == "ref-base"
    for stage in (
        IllustrationScopeStage.CANDIDATES,
        IllustrationScopeStage.SELECTION,
        IllustrationScopeStage.PROMPT,
        IllustrationScopeStage.FACT_SCOPE,
        IllustrationScopeStage.CHAPTER,
    ):
        assert base.model_for_stage(stage) == "prompts-base"

    # Explicit overrides normalize whitespace, empty string -> None, round-trip via payload, and alter SHA.
    overridden = IllustrationSettings(
        enabled=True,
        max_per_chapter=3,
        model_reference="ref-base",
        model_prompts="prompts-base",
        model_extract="  model-extract  ",
        model_alias="   ",
        model_design="model-design",
        model_candidates="model-candidates",
        model_selection=None,
        model_prompt="model-prompt",
    )
    assert overridden.model_extract == "model-extract"
    assert overridden.model_alias is None
    assert overridden.model_for_stage(IllustrationScopeStage.EXTRACT) == "model-extract"
    assert overridden.model_for_stage(IllustrationScopeStage.ALIAS) == "ref-base"
    assert overridden.model_for_stage(IllustrationScopeStage.DESIGN) == "model-design"
    assert overridden.model_for_stage(IllustrationScopeStage.CANDIDATES) == "model-candidates"
    assert overridden.model_for_stage(IllustrationScopeStage.SELECTION) == "prompts-base"
    assert overridden.model_for_stage(IllustrationScopeStage.PROMPT) == "model-prompt"
    assert overridden.model_for_stage(IllustrationScopeStage.FACT_SCOPE) == "prompts-base"
    assert overridden.model_for_stage(IllustrationScopeStage.CHAPTER) == "prompts-base"
    assert overridden.stage_model_overrides() == {
        "extract": "model-extract",
        "design": "model-design",
        "candidates": "model-candidates",
        "prompt": "model-prompt",
    }
    assert overridden.stage_model_overrides(
        frozenset({IllustrationScopeStage.CANDIDATES, IllustrationScopeStage.SELECTION, IllustrationScopeStage.PROMPT})
    ) == {"candidates": "model-candidates", "prompt": "model-prompt"}

    payload = overridden.to_payload()
    assert "model_alias" not in payload
    assert "model_selection" not in payload
    assert payload["model_extract"] == "model-extract"
    assert payload["model_prompt"] == "model-prompt"
    assert IllustrationSettings.from_payload(payload) == overridden
    assert overridden.sha256() != base.sha256()

    # Clearing all stage overrides restores exact legacy SHA.
    cleared = replace(overridden, **{f: None for f in ILLUSTRATION_STAGE_MODEL_FIELDS})
    assert cleared.sha256() == base.sha256()

    # Invalid control chars in any stage model field are rejected.
    with pytest.raises(IllustrationValidationError):
        IllustrationSettings(
            enabled=True,
            model_reference="ref-base",
            model_prompts="prompts-base",
            model_extract="bad\nmodel",
        )


async def test_illustration_runtime_routes_per_stage_models_and_falls_back_when_unset(
    tmp_path: Path,
) -> None:
    from linguary.domain.illustrations import IllustrationScopeStage

    db = tmp_path / "rt-stage.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    limiter = LLMRateLimiter(None, max_concurrency=2)

    llm = LLMSettings(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="m-extract",
        api_key="sk-stage-test",
        reasoning_effort="low",
    )
    runtime = IllustrationRuntime(
        runtime_settings=_make_runtime_settings(llm),
        rate_limiter=limiter,
        unit_of_work=uow,
    )
    settings = IllustrationSettings(
        enabled=True,
        max_per_chapter=3,
        model_reference="m-ref",
        model_prompts="m-prompts",
        model_extract="m-extract",
        model_alias="m-alias",
        model_candidates="m-candidates",
        model_prompt="m-prompt",
    )
    rev = IllustrationSettingsRevision(
        id=str(uuid4()),
        book_id="book-stage",
        revision=1,
        settings_sha256=settings.sha256(),
        settings=settings,
        created_at=datetime(2026, 12, 28, tzinfo=UTC),
    )

    # Sizer + client route each scope_stage to its explicit override or stage-group fallback.
    expectations = [
        (LLMCallStage.ILLUSTRATION_REFERENCE, None, "m-ref", None),
        (LLMCallStage.ILLUSTRATION_CHAPTER, None, "m-prompts", None),
        (LLMCallStage.ILLUSTRATION_REFERENCE, IllustrationScopeStage.EXTRACT, "m-extract", "low"),
        (LLMCallStage.ILLUSTRATION_REFERENCE, IllustrationScopeStage.ALIAS, "m-alias", None),
        (LLMCallStage.ILLUSTRATION_REFERENCE, IllustrationScopeStage.DESIGN, "m-ref", None),
        (LLMCallStage.ILLUSTRATION_CHAPTER, IllustrationScopeStage.CANDIDATES, "m-candidates", None),
        (LLMCallStage.ILLUSTRATION_CHAPTER, IllustrationScopeStage.SELECTION, "m-prompts", None),
        (LLMCallStage.ILLUSTRATION_CHAPTER, IllustrationScopeStage.PROMPT, "m-prompt", None),
    ]
    for call_stage, scope_stage, expected_model, expected_reasoning in expectations:
        sizer = runtime.sizer_for(rev, call_stage, scope_stage=scope_stage)
        assert sizer.settings.model == expected_model  # type: ignore[attr-defined]
        assert sizer.settings.reasoning_effort == expected_reasoning  # type: ignore[attr-defined]

        client = runtime.client_for(rev, call_stage, scope_stage=scope_stage)
        logged = client._inner  # type: ignore[attr-defined]
        assert logged.model == expected_model
        assert logged.inner._settings.model == expected_model

    # 6 distinct models used across the checks -> 6 pooled transport clients.
    assert len(runtime._pool) == 6
    await runtime.aclose()

