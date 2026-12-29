"""CLI integration tests for `linguary illustrations {settings|prepare|retry|status|show|registry}` (`P4.T1`, `CLI-01`)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from linguary.adapters.config import AppSettings, CheckSettings, LLMSettings, StorageSettings
from linguary.application.analysis_pass_cache import encode_pass
from linguary.application.context_builder import ContextBuilder
from linguary.application.illustration_source import _pass_model_dependencies
from linguary.application.llm_dto import NarrativeAnalysisResponse, QuotedSceneResponse
from linguary.application.ports.persistence import BookRecord
from linguary.application.token_budget import narrative_max_fragment_blocks_for
from linguary.cli.app import main
from linguary.composition import build_application
from linguary.composition.book_runtime import conditions_payload
from linguary.domain import (
    AnalysisPassKind,
    AnalysisPassResult,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    SourceReference,
    SupportStatus,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import canonical_sha
from linguary.domain.illustrations import (
    TIMELESS_POSITION_KEY,
    IllustrationReasonCode,
    IllustrationRegistryKind,
    IllustrationScopeStage,
    RegistryItem,
)
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy
from linguary.web.routes.result import block_anchor


def _write_config(tmp_path: Path) -> tuple[Path, Path]:
    data_root = tmp_path / "data"
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f"""
[storage]
data_root = "{data_root.as_posix()}"

[llm]
provider = "openai_compatible"
base_url = "https://api.openai.com/v1"
model = "gpt-5-mini"
api_key = "sk-test-secret-key"
staged_analysis = true

[checks]
sequential_analysis = false
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return cfg, data_root


def _seed_cli_book(tmp_path: Path, data_root: Path, book_id: str = "book-cli") -> str:
    settings = AppSettings(
        storage=StorageSettings(data_root=str(data_root)),
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.openai.com/v1",
            model="gpt-5-mini",
            api_key="sk-test-secret-key",
            staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
    )
    app = build_application(settings=settings)
    try:
        epub_path = tmp_path / f"{book_id}.epub"
        raw = b"cli-epub-content"
        epub_path.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        cond_id = str(uuid4())
        sec_id = f"{book_id}-sec-0"
        blk_id = f"{book_id}:blk:0"
        sec = DocumentSection(
            id=sec_id,
            document_id=book_id,
            title="Chapter 1",
            order=0,
            source_resource_path="Text/ch1.xhtml",
            blocks=(
                DocumentBlock(
                    id=blk_id,
                    section_id=sec_id,
                    type=BlockType.PARAGRAPH,
                    order=0,
                    text="Alice stepped into the candlelit hall.",
                    source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                    support_status=SupportStatus.SUPPORTED,
                ),
            ),
        )
        doc = CanonicalDocument(
            id=book_id,
            metadata=BookMetadata(title="CLI Novel"),
            source_language="en",
            target_language="ru",
            sections=(sec,),
        )
        book = BookRecord(
            id=book_id,
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.GLOSSARY_REVIEW,
            source_epub_path=str(epub_path),
            created_at=datetime(2026, 11, 1, tzinfo=UTC),
        )
        cond_payload = conditions_payload(book, app.settings, revision=1, profile="content-plan-v3")
        cond_payload["source_sha256"] = digest
        prompts_version = int(cond_payload["versions"]["prompts"])
        ctx_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            name_translation_policy=NameTranslationPolicy(
                version=1, strategy=NameTranslationStrategy(app.settings.reading.name_translation_strategy)
            ),
            reader_level=app.settings.reading.normalized_level,
        )
        with app.unit_of_work.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            tx.work.add_conditions(
                BookConditions(
                    id=cond_id,
                    book_id=book_id,
                    revision=1,
                    payload=cond_payload,
                    created_at=datetime(2026, 11, 1, tzinfo=UTC),
                )
            )
            narrative = NarrativeAnalysisResponse(
                translation_instructions="Сохранять спокойный ритм.",
                chapter_summary="Alice enters the candlelit stone hall alone.",
                glossary_candidates=(),
                context_facts=(),
                scenes=(
                    QuotedSceneResponse(
                        start_block_id=blk_id,
                        end_block_id=blk_id,
                        summary="Сцена в зале.",
                        location="Зал",
                        participants=(),
                        visual_facts=(),
                        visual_assumptions=(),
                        continues_previous_scene=False,
                    ),
                ),
            )
            encoded = encode_pass(narrative)
            encoded["input_suggestions"] = []
            encoded["input_context"] = {
                "schema_version": 1,
                "sequential_analysis": False,
                "parallel_batch": False,
                "seed_active": False,
                "user_decisions": [],
                "nonbinding_suggestions": [],
                "prompts_version": prompts_version,
            }
            input_sha = ctx_builder.narrative_input_sha256(
                doc,
                sec,
                (),
                (),
                (),
                model_dependencies=_pass_model_dependencies(cond_payload),
                max_fragment_blocks=narrative_max_fragment_blocks_for(
                    cond_payload["llm_parameters"]
                ),
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec_id}",
                    book_id=book_id,
                    section_id=sec_id,
                    pass_kind=AnalysisPassKind.NARRATIVE,
                    scope_key="",
                    input_sha256=input_sha,
                    output_sha256=canonical_sha(encoded),
                    conditions_id=cond_id,
                    attempt_id=None,
                    payload=encoded,
                )
            )
        return blk_id
    finally:
        asyncio.run(app.aclose())


def test_cli_illustrations_settings_partial_flags_prepare_retry_status_show_registry_json_dto_source_url_and_safe_errors(
    tmp_path: Path, capsys: Any
) -> None:
    cfg, data_root = _write_config(tmp_path)
    blk_id = _seed_cli_book(tmp_path, data_root, "book-cli")

    # 1. Partial settings updates: enable + set models
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "settings",
            "book-cli",
            "--expected-revision",
            "0",
            "--enable",
            "--max-per-chapter",
            "2",
            "--model-reference",
            "gpt-5-mini",
            "--model-prompts",
            "gpt-5-mini",
            "--json",
        ]
    )
    assert rc == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["settings_revision"] == 1
    assert out1["settings"]["enabled"] is True
    assert out1["settings"]["max_per_chapter"] == 2
    assert out1["settings"]["model_reference"] == "gpt-5-mini"

    # 2. Partial update changing ONLY max-per-chapter preserves enabled and models!
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "settings",
            "book-cli",
            "--expected-revision",
            "1",
            "--max-per-chapter",
            "3",
            "--json",
        ]
    )
    assert rc == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["settings_revision"] == 2
    assert out2["settings"]["enabled"] is True
    assert out2["settings"]["max_per_chapter"] == 3
    assert out2["settings"]["model_reference"] == "gpt-5-mini"
    assert out2["settings"]["model_prompts"] == "gpt-5-mini"

    # 3. Prepare (auto-reading current revision when --expected-revision omitted)
    rc = main(["--config", str(cfg), "illustrations", "prepare", "book-cli", "--json"])
    assert rc == 0
    out_prep = json.loads(capsys.readouterr().out)
    gen_id = out_prep["active_generation_id"]
    assert gen_id is not None
    assert out_prep["chapter_headers"][0]["source_url"] == f"/books/book-cli/result#{block_anchor(blk_id)}"

    # 4. Status + Show
    rc = main(["--config", str(cfg), "illustrations", "status", "book-cli", "--json"])
    assert rc == 0
    out_status = json.loads(capsys.readouterr().out)
    assert out_status["active_generation_id"] == gen_id

    rc = main(
        ["--config", str(cfg), "illustrations", "show", "book-cli", "book-cli-sec-0", "--json"]
    )
    assert rc == 0
    out_show = json.loads(capsys.readouterr().out)
    assert out_show["selected_chapter"]["section_id"] == "book-cli-sec-0"

    # 5. Registry (seed 1 entity and read via CLI --json)
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="sk-test-secret-key"),
        )
    )
    try:
        with app.unit_of_work.transaction() as tx:
            ent_payload = {
                "entity_id": "ent-alice",
                "entity_kind": "person",
                "canonical_name": "Alice",
                "aliases": ["Alice"],
            }
            tx.illustrations.upsert_registry_items(
                gen_id,
                [
                    RegistryItem(
                        generation_id=gen_id,
                        kind=IllustrationRegistryKind.ENTITY,
                        item_key="ent-alice",
                        entity_id="ent-alice",
                        position_key=TIMELESS_POSITION_KEY,
                        is_back_applicable=False,
                        payload_sha256=canonical_sha(ent_payload),
                        payload=ent_payload,
                    )
                ],
            )
            # Also fail extract scope so we can test retry!
            sc = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)[0]
            tx.illustrations.fail_scope(
                sc.id, attempt_id=None, reason_code=IllustrationReasonCode.PROVIDER_ERROR.value
            )
    finally:
        asyncio.run(app.aclose())

    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "registry",
            "book-cli",
            "--kind",
            "entity",
            "--json",
        ]
    )
    assert rc == 0
    out_reg = json.loads(capsys.readouterr().out)
    assert out_reg["generation_id"] == gen_id
    assert len(out_reg["items"]) == 1
    assert out_reg["items"][0]["entity_id"] == "ent-alice"

    # 6. Retry via CLI
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "retry",
            "book-cli",
            "--expected-generation",
            gen_id,
            "--json",
        ]
    )
    assert rc == 0
    out_retry = json.loads(capsys.readouterr().out)
    assert out_retry["active_generation_id"] == gen_id

    # 7. Safe error handling on DomainError (no Python traceback, no secret key leak, JSON stderr)
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "status",
            "missing-book",
            "--json",
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err) == {"detail": {"reason_code": "book_not_found"}}
    assert "Traceback" not in captured.err
    assert "sk-test-secret-key" not in captured.err

    # 8. Clearing model to null when disabling via empty string --model-reference ""
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "settings",
            "book-cli",
            "--expected-revision",
            "2",
            "--disable",
            "--model-reference",
            "",
            "--model-prompts",
            "",
            "--json",
        ]
    )
    assert rc == 0
    out_cleared = json.loads(capsys.readouterr().out)
    assert out_cleared["settings"]["enabled"] is False
    assert out_cleared["settings"]["model_reference"] is None
    assert out_cleared["settings"]["model_prompts"] is None


def test_cli_illustrations_validation_errors_paused_warning_and_text_output(
    tmp_path: Path, capsys: Any
) -> None:
    cfg, data_root = _write_config(tmp_path)
    _seed_cli_book(tmp_path, data_root, "book-cli-v")

    # 1. Invalid --offset / --limit rejected with exit code 1 + invalid_request
    for argv in (
        ["--config", str(cfg), "illustrations", "status", "book-cli-v", "--offset", "-1", "--json"],
        ["--config", str(cfg), "illustrations", "status", "book-cli-v", "--limit", "51", "--json"],
        ["--config", str(cfg), "illustrations", "registry", "book-cli-v", "--limit", "101", "--json"],
        [
            "--config",
            str(cfg),
            "illustrations",
            "settings",
            "book-cli-v",
            "--expected-revision",
            "0",
            "--model-reference",
            "gpt-5\nmini",
            "--json",
        ],
    ):
        rc = main(argv)
        assert rc == 1
        cap = capsys.readouterr()
        assert cap.out == ""
        assert json.loads(cap.err) == {"detail": {"reason_code": "invalid_request"}}

    # 2. Human-readable (non-JSON) text output works for settings + status
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "settings",
            "book-cli-v",
            "--expected-revision",
            "0",
            "--enable",
            "--model-reference",
            "gpt-5-mini",
            "--model-prompts",
            "gpt-5-mini",
        ]
    )
    assert rc == 0
    text_out = capsys.readouterr().out
    assert "Book: book-cli-v" in text_out
    assert "Enabled: True" in text_out

    # 3. Paused book warning goes to stderr while --json stdout stays pure JSON
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="sk-test-secret-key"),
        )
    )
    try:
        with app.unit_of_work.transaction() as tx:
            cond = tx.work.latest_conditions("book-cli-v")
            assert cond is not None
            tx.work.set_book_paused("book-cli-v", cond.id, True)
    finally:
        asyncio.run(app.aclose())

    rc = main(["--config", str(cfg), "illustrations", "prepare", "book-cli-v", "--json"])
    assert rc == 0
    cap = capsys.readouterr()
    parsed = json.loads(cap.out)
    assert parsed["state"] == "paused"
    assert parsed["reason_code"] == "book_paused"
    assert "паузе" in cap.err.lower() or "paused" in cap.err.lower()


def test_cli_illustrations_force_new_generation_auto_and_explicit_generation(
    tmp_path: Path, capsys: Any
) -> None:
    from linguary.domain.illustrations import (
        ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
        LEGACY_ILLUSTRATION_POLICY_VERSION,
        IllustrationGenerationState,
        IllustrationPolicy,
        IllustrationSettings,
    )

    cfg, data_root = _write_config(tmp_path)
    _seed_cli_book(tmp_path, data_root, "book-cli-force")

    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="sk-test-secret-key"),
        )
    )
    try:
        with app.unit_of_work.transaction() as tx:
            rev = tx.illustrations.save_settings(
                "book-cli-force",
                expected_revision=0,
                settings=IllustrationSettings(
                    enabled=True,
                    max_per_chapter=2,
                    model_reference="gpt-5-mini",
                    model_prompts="gpt-5-mini",
                    policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
                ),
            )
            cond = tx.work.latest_conditions("book-cli-force")
            assert cond is not None
            old, _ = tx.illustrations.create_or_get_generation(
                "book-cli-force",
                settings_id=rev.id,
                request_key="cli-legacy",
                source_sha256=str(cond.payload["source_sha256"]),
                source_authority={},
                requested_sections=("book-cli-force-sec-0",),
            )
            tx.illustrations.update_generation_state(
                "book-cli-force", old.id, state=IllustrationGenerationState.READY
            )
            other, _ = tx.illustrations.create_or_get_generation(
                "book-cli-force",
                settings_id=rev.id,
                request_key="cli-legacy-2",
                source_sha256="0" * 64,
                source_authority={},
                requested_sections=("book-cli-force-sec-0",),
            )
            tx.illustrations.revoke_generation(
                "book-cli-force", other.id, reason_code=IllustrationReasonCode.SOURCE_CHANGED.value
            )
            # Restore old as active generation so other.id triggers generation_conflict.
            from linguary.adapters.db.illustration_models import IllustrationHeadRow

            head_row = tx.illustrations._session.get(IllustrationHeadRow, "book-cli-force")
            assert head_row is not None
            head_row.active_generation_id = old.id
            tx.illustrations._session.flush()
    finally:
        asyncio.run(app.aclose())

    # 1. Explicit mismatched --expected-generation fails with generation_conflict.
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "prepare",
            "book-cli-force",
            "--force-new-generation",
            "--expected-generation",
            other.id,
            "--json",
        ]
    )
    assert rc == 1
    cap = capsys.readouterr()
    assert json.loads(cap.err) == {"detail": {"reason_code": "generation_conflict"}}

    # 2. Omitting --expected-generation auto-resolves active generation and upgrades v1 -> v2.
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "prepare",
            "book-cli-force",
            "--force-new-generation",
            "--json",
        ]
    )
    assert rc == 0
    out_v2 = json.loads(capsys.readouterr().out)
    v2_id = out_v2["active_generation_id"]
    assert v2_id not in (None, old.id)
    assert out_v2["settings_revision"] == 2

    # 3. Mark v2 READY and replace again with explicit --expected-generation.
    app2 = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="sk-test-secret-key"),
        )
    )
    try:
        with app2.unit_of_work.transaction() as tx:
            assert (
                tx.illustrations.get_head("book-cli-force").effective_settings.policy.policy_version
                == ILLUSTRATION_CHARACTER_ANCHORS_POLICY
            )
            tx.illustrations.update_generation_state(
                "book-cli-force", v2_id, state=IllustrationGenerationState.READY
            )
    finally:
        asyncio.run(app2.aclose())

    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "prepare",
            "book-cli-force",
            "--force-new-generation",
            "--expected-generation",
            v2_id,
            "--json",
        ]
    )
    assert rc == 0
    out_v3 = json.loads(capsys.readouterr().out)
    assert out_v3["active_generation_id"] not in (None, old.id, v2_id)
    assert out_v3["settings_revision"] == 2


def test_cli_illustrations_v2_cards_provenance_v1_no_backfill_and_settings_preserves_legacy_policy(
    tmp_path: Path, capsys: Any
) -> None:
    from linguary.domain.illustrations import (
        LEGACY_ILLUSTRATION_POLICY_VERSION,
        IllustrationGenerationState,
        IllustrationPolicy,
        IllustrationScopeSpec,
        IllustrationSettings,
    )

    cfg, data_root = _write_config(tmp_path)
    blk_id = _seed_cli_book(tmp_path, data_root, "book-cli-cards")
    sec_id = "book-cli-cards-sec-0"

    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="sk-test-secret-key"),
        )
    )
    try:
        with app.unit_of_work.transaction() as tx:
            cond = tx.work.latest_conditions("book-cli-cards")
            assert cond is not None
            sha = str(cond.payload["source_sha256"])

            # 1. Seed historical v1 generation (must NOT backfill v2 fields).
            rev_v1 = tx.illustrations.save_settings(
                "book-cli-cards",
                expected_revision=0,
                settings=IllustrationSettings(
                    enabled=True,
                    max_per_chapter=2,
                    model_reference="gpt-5-mini",
                    model_prompts="gpt-5-mini",
                    policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
                ),
            )
            gen_v1, _ = tx.illustrations.create_or_get_generation(
                "book-cli-cards",
                settings_id=rev_v1.id,
                request_key="cli-v1",
                source_sha256=sha,
                source_authority={},
                requested_sections=(sec_id,),
            )
            legacy_design = {
                "entity_id": "ent-alice",
                "entity_kind": "person",
                "trait": "hair",
                "description_ru": "Тёмные волосы",
                "description_en": "dark hair",
                "assumption_ru": "Волосы тёмные по умолчанию",
            }
            tx.illustrations.upsert_registry_items(
                gen_v1.id,
                [
                    RegistryItem(
                        generation_id=gen_v1.id,
                        kind=IllustrationRegistryKind.DESIGN,
                        item_key="ent-alice:hair",
                        entity_id="ent-alice",
                        position_key=TIMELESS_POSITION_KEY,
                        is_back_applicable=False,
                        payload_sha256=canonical_sha(legacy_design),
                        payload=legacy_design,
                    )
                ],
            )
            (v1_ch,) = tx.illustrations.upsert_scopes(
                gen_v1.id,
                [
                    IllustrationScopeSpec(
                        stage=IllustrationScopeStage.CHAPTER,
                        scope_key=sec_id,
                        section_id=sec_id,
                        section_order=0,
                        section_title="Chapter 1",
                        input_sha256="a" * 64,
                    )
                ],
            )
            tx.illustrations.accept_scope(
                v1_ch.id,
                attempt_id=None,
                expected_input_sha256=v1_ch.input_sha256,
                payload={
                    "schema_version": 1,
                    "moments": [
                        {
                            "id": "m-v1",
                            "scene_id": "s0",
                            "title_ru": "Старый момент",
                            "reason_ru": "История",
                            "event_ru": "Алиса вошла",
                            "prompt_en": "Legacy prompt.",
                            "insert_after_block_id": blk_id,
                            "anchors": [{"block_id": blk_id, "start": 0, "end": 5, "quote": "Alice"}],
                            "character_descriptions": [
                                {
                                    "entity_id": "ent-alice",
                                    "name_ru": "Алиса",
                                    "description_ru": "Тёмные волосы",
                                    "description_en": "dark hair",
                                    "fact_ids": [],
                                    "assumptions_ru": ["Допущение v1"],
                                }
                            ],
                            "location_descriptions": [],
                            "assumptions_ru": ["Допущение v1"],
                        }
                    ],
                },
                output_sha256="b" * 64,
                summary={"moment_count": 1},
            )
            tx.illustrations.update_generation_state(
                "book-cli-cards", gen_v1.id, state=IllustrationGenerationState.READY
            )
    finally:
        asyncio.run(app.aclose())

    # Ordinary CLI `illustrations settings` preserves legacy policy_version!
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "settings",
            "book-cli-cards",
            "--expected-revision",
            "1",
            "--max-per-chapter",
            "3",
            "--json",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    app_check = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="sk-test-secret-key"),
        )
    )
    try:
        from tests.integration.illustration_card_fixtures import seed_v2_mcgonagall_fixture

        with app_check.unit_of_work.transaction() as tx:
            assert (
                tx.illustrations.get_head("book-cli-cards").effective_settings.policy.policy_version
                == LEGACY_ILLUSTRATION_POLICY_VERSION
            )
            rev_v2 = tx.illustrations.save_settings(
                "book-cli-cards",
                expected_revision=2,
                settings=IllustrationSettings(
                    enabled=True,
                    max_per_chapter=3,
                    model_reference="gpt-5-mini",
                    model_prompts="gpt-5-mini",
                ),
            )
            cond = tx.work.latest_conditions("book-cli-cards")
            assert cond is not None
            gen_v2, _ = tx.illustrations.create_or_get_generation(
                "book-cli-cards",
                settings_id=rev_v2.id,
                request_key="cli-v2",
                source_sha256=str(cond.payload["source_sha256"]),
                source_authority={},
                requested_sections=(sec_id,),
            )
            bundle = seed_v2_mcgonagall_fixture(
                tx,
                generation_id=gen_v2.id,
                section_id=sec_id,
                section_title="Chapter 1",
                block_id=blk_id,
                quote="Alice stepped",
                include_cat_card=False,
                moment_form="human",
                moment_title_ru="Сцена в зале",
            )
            tx.illustrations.update_generation_state(
                "book-cli-cards", gen_v2.id, state=IllustrationGenerationState.READY
            )
    finally:
        asyncio.run(app_check.aclose())

    # CLI registry text distinguishes source_fact + quote from design_assumption + assumption_ru.
    rc = main(["--config", str(cfg), "illustrations", "registry", "book-cli-cards", "--kind", "design"])
    assert rc == 0
    reg_text = capsys.readouterr().out
    assert f"[form: {bundle.human_form_label} ({bundle.human_form_key})]" in reg_text
    assert f"Anchor: {bundle.human_anchor}" in reg_text
    assert "[source_fact] (hair) dark hair drawn into a tight bun" in reg_text
    assert f'source [{bundle.human_fact_id} @ {blk_id}:0-13]: "Alice stepped"' in reg_text
    assert (
        "[design_assumption] (upper+lower) plain dark wool robe — "
        "допущение: Выбрана строгая тёмная мантия по умолчанию"
    ) in reg_text

    # CLI show text also distinguishes source_fact from design_assumption and shows readable form.
    rc = main(["--config", str(cfg), "illustrations", "show", "book-cli-cards", sec_id])
    assert rc == 0
    show_text = capsys.readouterr().out
    assert (
        f"Character: Профессор Макгонагалл [form: {bundle.human_form_label} ({bundle.human_form_key})]"
        in show_text
    )
    assert "[source_fact] (hair) dark hair drawn into a tight bun" in show_text
    assert "[design_assumption] (upper+lower) plain dark wool robe" in show_text

    # CLI historical v1 registry & show JSON do NOT backfill form_key, form_label, visual_anchor_en, or parts.
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "registry",
            "book-cli-cards",
            "--generation-id",
            gen_v1.id,
            "--json",
        ]
    )
    assert rc == 0
    v1_reg = json.loads(capsys.readouterr().out)
    assert v1_reg["items"][0]["form_key"] is None
    assert v1_reg["items"][0]["form_label"] is None
    assert v1_reg["items"][0]["visual_anchor_en"] is None
    assert v1_reg["items"][0]["parts"] == []

    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "show",
            "book-cli-cards",
            sec_id,
            "--generation-id",
            gen_v1.id,
            "--json",
        ]
    )
    assert rc == 0
    v1_show = json.loads(capsys.readouterr().out)
    v1_char = v1_show["selected_chapter"]["moments"][0]["character_descriptions"][0]
    assert v1_char["form_key"] is None
    assert v1_char["form_label"] is None
    assert v1_char["visual_anchor_en"] is None
    assert v1_char["parts"] == []


def test_cli_illustrations_settings_style_flag_preserves_and_revokes(
    tmp_path: Path, capsys: Any
) -> None:
    import pytest

    cfg, data_root = _write_config(tmp_path)
    _seed_cli_book(tmp_path, data_root, "book-cli-style")

    # 1. Set ink_watercolor via --style
    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-style",
            "--expected-revision", "0", "--enable",
            "--style", "ink_watercolor",
            "--model-reference", "gpt-5-mini", "--model-prompts", "gpt-5-mini",
            "--json",
        ]
    )
    assert rc == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["settings_revision"] == 1
    assert out1["settings"]["style"] == "ink_watercolor"

    # 2. Partial update without --style preserves ink_watercolor and prints Style in text output.
    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-style",
            "--expected-revision", "1", "--max-per-chapter", "2",
        ]
    )
    assert rc == 0
    text_out = capsys.readouterr().out
    assert "Style: ink_watercolor" in text_out

    # 3. Create active generation under ink_watercolor, then switch back to monochrome_ink -> revoked!
    rc = main(["--config", str(cfg), "illustrations", "prepare", "book-cli-style", "--json"])
    assert rc == 0
    gen1 = json.loads(capsys.readouterr().out)["active_generation_id"]
    assert gen1 is not None

    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-style",
            "--expected-revision", "2", "--style", "monochrome_ink", "--json",
        ]
    )
    assert rc == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["settings_revision"] == 3
    assert out3["settings"]["style"] == "monochrome_ink"
    assert out3["active_generation_id"] is None
    assert any(h["generation_id"] == gen1 and h["state"] == "revoked" for h in out3["history"])

    # 4. Unsupported --style is rejected by CLI parser.
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--config", str(cfg), "illustrations", "settings", "book-cli-style",
                "--expected-revision", "3", "--style", "oil_painting",
            ]
        )
    assert exc_info.value.code == 2
    _ = capsys.readouterr()


def test_cli_illustrations_settings_stage_model_flags_preserve_clear_and_validate(
    tmp_path: Path, capsys: Any
) -> None:
    cfg, data_root = _write_config(tmp_path)
    _seed_cli_book(tmp_path, data_root, "book-cli-stages")

    # 1. Set all 6 per-stage model flags together.
    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-stages",
            "--expected-revision", "0", "--enable",
            "--model-reference", "ref-base", "--model-prompts", "prompts-base",
            "--model-extract", "m-extract",
            "--model-alias", "m-alias",
            "--model-design", "m-design",
            "--model-candidates", "m-candidates",
            "--model-selection", "m-selection",
            "--model-prompt", "m-prompt",
            "--json",
        ]
    )
    assert rc == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["settings_revision"] == 1
    assert out1["settings"]["model_extract"] == "m-extract"
    assert out1["settings"]["model_alias"] == "m-alias"
    assert out1["settings"]["model_design"] == "m-design"
    assert out1["settings"]["model_candidates"] == "m-candidates"
    assert out1["settings"]["model_selection"] == "m-selection"
    assert out1["settings"]["model_prompt"] == "m-prompt"

    # 2. Partial update without stage flags preserves all 6 overrides.
    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-stages",
            "--expected-revision", "1", "--max-per-chapter", "2", "--json",
        ]
    )
    assert rc == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["settings_revision"] == 2
    assert out2["settings"]["max_per_chapter"] == 2
    assert out2["settings"]["model_extract"] == "m-extract"
    assert out2["settings"]["model_alias"] == "m-alias"
    assert out2["settings"]["model_design"] == "m-design"
    assert out2["settings"]["model_candidates"] == "m-candidates"
    assert out2["settings"]["model_selection"] == "m-selection"
    assert out2["settings"]["model_prompt"] == "m-prompt"

    # 3. Clearing a subset via "" resets only those fields to None and preserves the rest.
    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-stages",
            "--expected-revision", "2",
            "--model-extract", "",
            "--model-prompt", "",
            "--json",
        ]
    )
    assert rc == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["settings_revision"] == 3
    assert out3["settings"]["model_extract"] is None
    assert out3["settings"]["model_prompt"] is None
    assert out3["settings"]["model_alias"] == "m-alias"
    assert out3["settings"]["model_design"] == "m-design"
    assert out3["settings"]["model_candidates"] == "m-candidates"
    assert out3["settings"]["model_selection"] == "m-selection"

    # 4. Invalid control characters in a stage model flag return exit code 1 with safe JSON error.
    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-stages",
            "--expected-revision", "3",
            "--model-candidates", "bad\nmodel",
            "--json",
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err) == {"detail": {"reason_code": "invalid_request"}}


def test_mr4_cli_max_per_chapter_default_3_accepts_5_rejects_0_and_6(
    tmp_path: Path, capsys: Any
) -> None:
    """MR 4: CLI keeps default 3 when flag omitted, accepts --max-per-chapter 5, rejects 0 and 6."""
    cfg, data_root = _write_config(tmp_path)
    _seed_cli_book(tmp_path, data_root, "book-cli-mr4")

    # Omitting --max-per-chapter preserves default 3.
    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-mr4",
            "--expected-revision", "0", "--enable",
            "--model-reference", "gpt-5-mini", "--model-prompts", "gpt-5-mini", "--json",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["settings"]["max_per_chapter"] == 3

    # Setting --max-per-chapter 5 succeeds.
    rc = main(
        [
            "--config", str(cfg), "illustrations", "settings", "book-cli-mr4",
            "--expected-revision", "1", "--max-per-chapter", "5", "--json",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["settings"]["max_per_chapter"] == 5

    # Rejecting 0 and 6 with rc=1 and safe invalid_request error.
    for bad in ("0", "6"):
        rc = main(
            [
                "--config", str(cfg), "illustrations", "settings", "book-cli-mr4",
                "--expected-revision", "2", "--max-per-chapter", bad, "--json",
            ]
        )
        assert rc == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert json.loads(captured.err) == {"detail": {"reason_code": "invalid_request"}}


def test_cli_illustrations_embed_end_to_end_from_exported_book_json_text_and_in_place(
    tmp_path: Path, capsys: Any
) -> None:
    """MR E1a: End-to-end `ImportBook -> ExportBook -> linguary illustrations embed` via CanonicalDocument."""
    import io
    import os
    import shutil
    import stat
    import subprocess
    import xml.etree.ElementTree as ET
    import zipfile

    from PIL import Image

    from linguary.adapters.epub import verify_exported_epub
    from linguary.adapters.epub.images import ZIP_ENTRY_EXTERNAL_ATTR, is_stored_media_path
    from linguary.application.use_cases.export_book import ExportBookCommand, ExportMode
    from linguary.application.use_cases.import_book import ImportBookCommand
    from linguary.application.use_cases.register_book import RegisterBookCommand

    cfg, data_root = _write_config(tmp_path)
    book_id = "book-embed-e2e"
    fixture_epub = Path(__file__).resolve().parents[2] / "fixtures" / "epub" / "synthetic_story.epub"
    assert fixture_epub.is_file()

    exported_epub = tmp_path / "exported.epub"
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="sk-test-secret-key"),
        )
    )
    try:
        app.register_book(
            RegisterBookCommand(
                book_id=book_id,
                source_epub_path=str(fixture_epub),
                title="Synthetic Story",
                source_language="en",
                target_language="ru",
            )
        )
        app.import_book(
            ImportBookCommand(
                book_id=book_id,
                source_epub_path=str(fixture_epub),
                target_language="ru",
            )
        )
        app.export_book(
            ExportBookCommand(
                book_id=book_id,
                target_path=str(exported_epub),
                mode=ExportMode.STRUCTURE_ONLY,
            )
        )
        with app.unit_of_work.read_transaction() as tx:
            doc = tx.documents.get(book_id)
        assert doc is not None and doc.ordered_sections
        story_section = next(
            sec
            for sec in doc.ordered_sections
            if any(blk.type is BlockType.PARAGRAPH and blk.text.strip() for blk in sec.ordered_blocks)
        )
        para_blocks = [
            blk
            for blk in story_section.ordered_blocks
            if blk.type is BlockType.PARAGRAPH and blk.text.strip()
        ]
        assert para_blocks
        target_block = para_blocks[0]
    finally:
        asyncio.run(app.aclose())

    ill_dir = tmp_path / "illustrations"
    ill_dir.mkdir()
    img_buf = io.BytesIO()
    Image.new("RGB", (1024, 768), (110, 140, 175)).save(img_buf, format="PNG")
    raw_png = img_buf.getvalue()
    img_path = ill_dir / "scene_01.png"
    img_path.write_bytes(raw_png)

    manifest_path = ill_dir / "illustrations_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "book_id": book_id,
                "generation_id": "gen-e2e",
                "moments": [
                    {
                        "moment_id": "m-e2e-1",
                        "section_id": story_section.id,
                        "title_ru": "Сцена в истории",
                        "caption_en": "A quiet opening moment",
                        "insert_after_block_id": target_block.id,
                        "image_path": str(img_path),
                        "filename": "scene_01.png",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1. --output + --style ink_watercolor + --json (under restrictive umask)
    out_epub = tmp_path / "illustrated.epub"
    prev_umask = os.umask(0o077)
    try:
        rc = main(
            [
                "--config",
                str(cfg),
                "illustrations",
                "embed",
                book_id,
                "--epub",
                str(exported_epub),
                "--manifest",
                str(manifest_path),
                "--output",
                str(out_epub),
                "--style",
                "ink_watercolor",
                "--json",
            ]
        )
    finally:
        os.umask(prev_umask)
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    payload = json.loads(cap.out)
    assert payload["book_id"] == book_id
    assert payload["epub_path"] == str(out_epub)
    assert payload["style"] == "ink_watercolor"
    assert payload["images_embedded"] == 1
    assert payload["failed_embeds"] == []
    assert payload["optimization_warnings"] == []
    assert payload["css_updated"] is True
    assert payload["embedded"][0]["media_type"] == "image/jpeg"
    assert (payload["embedded"][0]["width"], payload["embedded"][0]["height"]) == (850, 638)

    assert stat.S_IMODE(out_epub.stat().st_mode) == 0o644
    with zipfile.ZipFile(out_epub, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert infos[0].extra == b""
        assert infos[0].external_attr == ZIP_ENTRY_EXTERNAL_ATTR
        for info in infos[1:]:
            assert info.external_attr == ZIP_ENTRY_EXTERNAL_ATTR
            expected_compress = (
                zipfile.ZIP_STORED if is_stored_media_path(info.filename) else zipfile.ZIP_DEFLATED
            )
            assert info.compress_type == expected_compress

        ch_path = payload["embedded"][0]["chapter_zip_path"]
        ch_root = ET.fromstring(zf.read(ch_path))
        xhtml_ns = "http://www.w3.org/1999/xhtml"
        imgs = [el for el in ch_root.iter() if el.tag == f"{{{xhtml_ns}}}img"]
        assert imgs
        for img_el in imgs:
            assert img_el.attrib.get("width")
            assert img_el.attrib.get("height")
        assert any(
            el.attrib.get("width") == "850" and el.attrib.get("height") == "638" for el in imgs
        )

    assert verify_exported_epub(out_epub) == ()
    epubcheck_bin = shutil.which("epubcheck")
    if epubcheck_bin:
        report = tmp_path / "e2e-epubcheck.json"
        proc = subprocess.run(
            [epubcheck_bin, str(out_epub), "--json", str(report)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        checker = json.loads(report.read_text(encoding="utf-8")).get("checker", {})
        assert int(checker.get("nFatal", 0) or 0) == 0
        assert int(checker.get("nError", 0) or 0) == 0
        assert int(checker.get("nWarning", 0) or 0) == 0

    # 2. --no-optimize in human-readable text mode preserves raw PNG bytes
    raw_out = tmp_path / "illustrated-raw.epub"
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "embed",
            book_id,
            "--epub",
            str(exported_epub),
            "--manifest",
            str(manifest_path),
            "--output",
            str(raw_out),
            "--no-optimize",
        ]
    )
    assert rc == 0
    text_out = capsys.readouterr().out
    assert f"Book: {book_id}" in text_out
    assert "Images embedded: 1" in text_out
    assert "Failed embeds: 0" in text_out
    with zipfile.ZipFile(raw_out, "r") as zf:
        assert zf.read("OEBPS/images/scene_01.png") == raw_png

    # 3. In-place atomic update (omitting --output)
    inplace_copy = tmp_path / "inplace.epub"
    inplace_copy.write_bytes(exported_epub.read_bytes())
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "embed",
            book_id,
            "--epub",
            str(inplace_copy),
            "--manifest",
            str(manifest_path),
            "--json",
        ]
    )
    assert rc == 0
    inplace_payload = json.loads(capsys.readouterr().out)
    assert inplace_payload["epub_path"] == str(inplace_copy)
    assert inplace_payload["images_embedded"] == 1
    assert stat.S_IMODE(inplace_copy.stat().st_mode) == 0o644
    assert verify_exported_epub(inplace_copy) == ()


def test_cli_illustrations_embed_warnings_and_safe_errors(
    tmp_path: Path, capsys: Any
) -> None:
    """MR E1a: CLI emits explicit corrupt-image warnings and safe JSON/text errors without tracebacks."""
    import zipfile

    from linguary.application.use_cases.register_book import RegisterBookCommand

    cfg, data_root = _write_config(tmp_path)
    blk_id = _seed_cli_book(tmp_path, data_root, "book-embed-err")

    # Build a minimal valid EPUB matching the seeded book's section ("Text/ch1.xhtml")
    epub_path = tmp_path / "minimal.epub"
    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            "<manifest>"
            '<item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="css" href="linguary.css" media-type="text/css"/>'
            "</manifest><spine><itemref idref=\"ch1\"/></spine></package>",
        )
        zf.writestr("OEBPS/linguary.css", "body {}\n")
        zf.writestr(
            "OEBPS/Text/ch1.xhtml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><section>'
            '<div class="lg-unit lg-end"><p class="lg-src">Alice stepped into the candlelit hall.</p></div>'
            "</section></body></html>",
        )

    # 1. Corrupt PNG with valid magic bytes emits explicit warning in JSON + stderr while keeping JSON stdout clean
    corrupt_png = tmp_path / "broken.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"corrupt-payload" * 4)
    corrupt_manifest = tmp_path / "corrupt_manifest.json"
    corrupt_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "moments": [
                    {
                        "moment_id": "m-bad-png",
                        "section_id": "book-embed-err-sec-0",
                        "title_ru": "Битая картинка",
                        "insert_after_block_id": blk_id,
                        "image_path": str(corrupt_png),
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    warn_out = tmp_path / "warn-out.epub"
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "embed",
            "book-embed-err",
            "--epub",
            str(epub_path),
            "--manifest",
            str(corrupt_manifest),
            "--output",
            str(warn_out),
            "--json",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    parsed = json.loads(cap.out)
    assert parsed["images_embedded"] == 1
    assert len(parsed["optimization_warnings"]) == 1
    assert "m-bad-png (broken.png)" in parsed["optimization_warnings"][0]
    assert "Warning:" in cap.err and "m-bad-png (broken.png)" in cap.err

    # 2. Missing book -> exit 1, clean JSON error, no traceback, no API key leak
    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "embed",
            "missing-book",
            "--epub",
            str(epub_path),
            "--manifest",
            str(corrupt_manifest),
            "--json",
        ]
    )
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.out == ""
    err_payload = json.loads(cap.err)
    assert err_payload["detail"]["reason_code"] == "error"
    assert "Traceback" not in cap.err
    assert "sk-test-secret-key" not in cap.err

    # 3. Registered but unimported book (no sections) -> exit 1, clean JSON error
    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="sk-test-secret-key"),
        )
    )
    try:
        app.register_book(
            RegisterBookCommand(
                book_id="book-unimported",
                source_epub_path=str(epub_path),
                title="Unimported",
                source_language="en",
                target_language="ru",
            )
        )
    finally:
        asyncio.run(app.aclose())

    rc = main(
        [
            "--config",
            str(cfg),
            "illustrations",
            "embed",
            "book-unimported",
            "--epub",
            str(epub_path),
            "--manifest",
            str(corrupt_manifest),
            "--json",
        ]
    )
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.out == ""
    assert json.loads(cap.err)["detail"]["reason_code"] == "error"

    # 4. Invalid JSON manifest, missing manifest, bad --max-dimension, and empty --epub -> exit 1, no traceback
    bad_json_manifest = tmp_path / "bad.json"
    bad_json_manifest.write_text("{not-json", encoding="utf-8")
    for argv in (
        [
            "--config", str(cfg), "illustrations", "embed", "book-embed-err",
            "--epub", str(epub_path), "--manifest", str(bad_json_manifest), "--json",
        ],
        [
            "--config", str(cfg), "illustrations", "embed", "book-embed-err",
            "--epub", str(epub_path), "--manifest", str(tmp_path / "absent.json"), "--json",
        ],
        [
            "--config", str(cfg), "illustrations", "embed", "book-embed-err",
            "--epub", str(epub_path), "--manifest", str(corrupt_manifest),
            "--max-dimension", "0", "--json",
        ],
        [
            "--config", str(cfg), "illustrations", "embed", "book-embed-err",
            "--epub", "", "--manifest", str(corrupt_manifest), "--json",
        ],
    ):
        rc = main(argv)
        assert rc == 1
        cap = capsys.readouterr()
        assert cap.out == ""
        assert json.loads(cap.err)["detail"]["reason_code"] == "error"
        assert "Traceback" not in cap.err


