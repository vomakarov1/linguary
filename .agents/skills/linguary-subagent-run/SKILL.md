---
name: linguary-subagent-run
description: >-
  Run end-to-end Linguary EPUB book processing (import, analyze, glossary approval,
  translate/process, chapter correction, export, epubcheck) without OpenRouter using
  a local OpenAI-compatible bridge backed by Antigravity subagents or Codex CLI.
  Use when the user asks to process, translate, adapt, or test a book in Linguary
  using Antigravity or Codex as the model backend.
---

# Linguary Subagent Run (Local OpenAI Bridge)

Both launchers run the Linguary CLI pipeline through the same local OpenAI-compatible HTTP bridge (`GET /v1/models`, `POST /v1/chat/completions`). Antigravity dispatches requests to `linguary-llm` via `run_workflow`. Codex starts a fresh `codex exec` session for each request and uses the CLI's OpenAI authentication. Everything is isolated in `<work_dir>` (`linguary_bridge.toml`, `bridge_options.json`, `bridge_metrics.jsonl`/`.json`, `linguary_data/`), with `proxy_mode = "direct"` and all `LINGUARY_*` env vars stripped so `~/.linguary` is never touched.

Full parameter reference, `resume_from`/`BookConditions` rules, `slice_epub.py`, bridge contracts, and troubleshooting live in [references/reference.md](references/reference.md).

## Run in Codex

Run from the repository root with a current Codex CLI on `PATH`. Check authentication with `codex login status`.

For a smoke test, save `{"smoke_test":true,"port":0,"work_dir":"/abs/path/to/scratch"}` to a JSON file in a temporary directory. For a book run or resume, save the same workflow arguments used by [Antigravity](#3-run-full-pipeline) to a JSON file. Keep `work_dir` and `book_id` when resuming.

```sh
uv run python .agents/skills/linguary-subagent-run/scripts/codex_bridge_workflow.py /abs/path/to/args.json
```

The launcher prints the final JSON to stdout and progress to stderr. Smoke-test success is `status: "smoke_ok"`. By default all tiers use the CLI's default OpenAI model. Pass `--flash-model MODEL` for `flash` and `flash_lite` or `--pro-model MODEL` for `pro` to select models available to your Codex account. `inherit` uses the CLI default.

Use Antigravity to generate illustrations. The Codex launcher can export EPUBs with illustrations already generated in the same `work_dir` via `resume_from="export"` and `generate_illustrations=true`.

## Antigravity prerequisites

1. Run from `<repo_root>` so `uv run` and `alembic/` resolve cleanly.
2. Read the `run-workflow` skill if not already loaded in this session.
3. Register the `linguary-llm` subagent once per conversation (Step 1).

## Presets & Honest Trade-Offs

Explicit keys in `Args` always override the chosen preset. Elevated unit sizes (`max_unit_blocks = 26..38`), unit packing (`scene_boundary_min_fill`, `read_as_is_block_weight`), and `compact_pronunciation_candidates = true` apply **only in these local bridge presets**; Linguary's global defaults remain conservative for external APIs.

| Preset | `concurrency` | `seq_analysis` / `seed_ch1` | Tiers (`narr`/`ped`/`proc`/`corr`/`rev`) | `smart_proc` / `ipa_flash` | Units (`blocks`/`chars`) | `correction_mode` | `timeout` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`balanced`** (default) | `6` | `true` / unset | `flash`/`pro`/`pro`/`pro`/`pro` | `false` / `true` | `36` / `8000` | `"flagged_only"` | `720`s |
| **`fast_parallel`** | `10` | `false` / `true` | `flash`/`flash`/`pro`/`pro`/`flash` | `false` / `true` | `38` / `9500` | `"flagged_only"` | `720`s |
| **`turbo`** | `12` | `false` / `true` | `flash`/`flash`/`pro*`/`pro`/`flash` | `true` / `true` | `26` / `6500` | `"flagged_only"` | `720`s |
| **`max_quality`** | `6` | `true` / unset | `flash`/`pro`/`pro`/`pro`/`pro` | `false` / `false` | `28` / `8000` | `"full"` | `720`s |
| **`debug`** | `4` | `false` / `false` | `flash`/`flash`/`flash`/`flash`/`flash` | `false` / `true` | `36` / `8000` | `"off"` | `600`s |

All presets set `max_correction_request_bytes = 95000`, `extract_scene_visual_facts = false`, `debug_llm_payloads = false` (`true` in `debug`), `repair_tier = "flash"`, `native_schema = true`, `max_attempts = 2` (`3` in `max_quality`), `illustration_alias_tier = "flash"`, `illustration_selection_tier = "flash"` (`"pro"` in `max_quality`), and `export_html = false`.

- **`fast_parallel` (recommended fast mode):** 100% `pro` prose, parallel seeded analysis (`ped=flash`, `rev=flash`), `concurrency=10`.
- **`turbo` (economy/draft):** `smart_processing_tier=true` routes clean prose to `flash` (keeps retries, poems, wordplay/parody/speech_style/cultural_reference, dialect, mixed segments on `pro`); plainer Russian style on routine paragraphs.
- **`balanced` vs `max_quality`:** `flagged_only` proofreads ~15–25% highest-risk blocks; `full` proofreads 100% of prose. Both skip correction when `english_help=true`.
- **`route_ipa_only_to_flash`:** 0% routing in bilingual A2; useful in `english_help=true` or B2/C1 books with pure `READ_AS_IS` units.
- **`english_help` (`false`) & `auto_accept_glossary` (`true`):** Keep `english_help=false` for bilingual A2; set `auto_accept_glossary=false` for fiction with speaking names to review flagged terms via `glossary decide` / `glossary note` before `resume_from="process"`.
- **Warning (`extract_scene_visual_facts=true` + `narrative_tier="pro"`):** Expensive and slow per chapter; not required for `generate_illustrations=true`.
- **`generate_illustrations` (`false`):** Opt-in local 4:3 landscape illustrations via Linguary prompts + `image-generator` + `linguary illustrations embed` / `scripts/embed_illustrations.py` shim (`resume_from="illustrations"`, `illustrations_per_chapter=1..5`, `illustration_style` `"monochrome_ink"`/`"ink_watercolor"`, `illustration_alias_tier`/`illustration_selection_tier`, `regenerate_moments`/`moment_prompt_hints`, Pillow JPEG, post-embed EPUBCheck). Stops on failure/mismatch unless `allow_missing_illustrations=true`.
- **`export_html` (`false`) & `scripts/export_html.py`:** Opt-in static HTML shim over `linguary export-html` (`<work_dir>/html/index.html` or `html_output_dir`) with `localStorage` toggle state.

### Expected Antigravity Wall-Time (HP1 Scale: 17 chapters, ~3,300 blocks, A2)

| Mode | Key Settings | Expected Wall-Time |
| --- | --- | --- |
| **`turbo`** | `concurrency=12`, `smart_processing_tier=true`, `26/6500`, `flagged_only` | ~25–40 min |
| **`fast_parallel`** | `concurrency=10`, `ped=flash`, `rev=flash`, `38/9500`, `flagged_only` | ~55–80 min post-WS-5 (~90–115 min pre-WS-5) |
| **`balanced`** | `concurrency=6`, `ped=pro`, `rev=pro`, `36/8000`, `flagged_only` | ~1.5–2.2 h |
| **`max_quality`** | `concurrency=6`, `ped=pro`, `rev=pro`, `28/8000`, `full` | ~3.5–5 h |

## Run in Antigravity

### 1. Define `linguary-llm`

Call `define_subagent` once per conversation (`EnableWriteTools`, `EnableMCPTools`, `EnableSubagentTools` all `false`):

- `Name`: `"linguary-llm"`
- `Description`: `"Stateless LLM completion backend for Linguary OpenAI-compatible bridge. Never calls codebase tools; immediately produces the exact requested structured JSON."`
- `SystemPrompt`:
  > You are acting strictly as a stateless LLM completion backend for the Linguary book-adaptation pipeline.
  > 1. NEVER call any codebase, file, search, or shell tools. All source text, context, instructions, and schema are provided in the prompt.
  > 2. Follow Linguary's system instructions and user input accurately.
  > 3. When a JSON schema is provided, return ONLY the exact raw JSON object via `finish` (no markdown fences or commentary); for plain-text requests, return the requested text directly via `finish`.
  > 4. Double-check required fields, exact block IDs, enum values, natural Russian phrasing, and JSON syntax before calling `finish`.

*(Never replace stateless per-call subagents with one stateful agent per chapter — see [references/reference.md](references/reference.md).)*

### 2. Optional Smoke Test

Call `run_workflow` with `ScriptPath: "<repo_root>/.agents/skills/linguary-subagent-run/scripts/subagent_bridge_workflow.py"`, `Cwd: "<repo_root>"`, `WaitMsBeforeAsync: 10000`, and `Args`:

```json
{ "smoke_test": true, "work_dir": "<scratch_dir>/linguary_run", "port": 18787 }
```

Confirm output contains `SMOKE_OK` and valid JSON.

### 3. Run Full Pipeline

Call `run_workflow` with the same `ScriptPath` and `Cwd` (for English A2 books, enable `pronunciation_help` and `pronunciation_variant: "auto"`; for subset test runs, slice the EPUB first with `scripts/slice_epub.py`):

```json
{
  "preset": "fast_parallel",
  "epub_path": "/abs/path/to/book.epub",
  "output_epub": "/abs/path/to/book-adapted.epub",
  "work_dir": "/abs/path/to/scratch/linguary_run",
  "book_id": "my-book-a2",
  "reader_level": "a2",
  "pronunciation_help": true,
  "pronunciation_variant": "auto",
  "auto_accept_glossary": false,
  "port": 18787
}
```

When `auto_accept_glossary=false`, the run pauses with `status: "awaiting_glossary_review"`, summary counts, and `glossary list`/`decide` commands; inspect/edit terms, then continue with `resume_from: "process"`. See [references/reference.md](references/reference.md) for all `Args` and `resume_from` modes (`analyze`, `process`, `worker`, `retry_failed`, `illustrations`, `export`).

### 4. Verify Output

1. `output_epub` exists and passes EPUBCheck (`0 fatals / 0 errors`; re-run after illustration embedding when `generate_illustrations=true`).
2. Final JSON reports `preset`, `max_in_flight`, `stage_summary`, `quality_summary` (via `diagnostics summary --json`: `llm_validation_rejections`, `ipa_db_total`/`ipa_epub_rendered`), optional `illustrations_summary` (`image_generation_summary` in `illustrations_manifest.json`), optional `html_output_dir`/`html_index_path`, and `awaiting_human_candidates` with `corrections resolve` commands.
3. `<work_dir>/bridge_metrics.jsonl` (live) and `bridge_metrics.json` (final) record per-call telemetry (`started_at`, `completed_at`, `in_flight_at_start`, `native_schema_used`, `schema_bytes`, `prompt_bytes`, `bridge_repairs`, `status`).
4. `<work_dir>/linguary_data/linguary.db` has `books.status == 'COMPLETED'`.
