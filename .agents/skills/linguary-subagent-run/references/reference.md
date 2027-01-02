# Linguary Subagent Run — Detailed Reference

Full parameter reference, resume semantics, EPUB slicing helper, bridge contracts, and troubleshooting for the `linguary-subagent-run` skill. For quickstart steps and preset selection, see [`../SKILL.md`](../SKILL.md).

## Full Workflow Arguments (`Args`)

| Arg | Default | Notes |
| --- | --- | --- |
| `smoke_test` | `false` | Validates one authenticated response against the nested greeting schema and returns `status: "smoke_ok"` on success. Use `port: 0` for a free port. Book files and metrics are preserved. |
| `preset` | `"balanced"` | `"balanced"`, `"fast_parallel"`, `"turbo"`, `"max_quality"`, or `"debug"`; persisted in `bridge_options.json` for `resume_from`; any explicit arg below overrides the preset |
| `epub_path` | required (fresh) | Optional on `resume_from` if `book_id` & DB already exist |
| `output_epub` | `<work_dir>/<book_id>-<level>-adapted.epub` | Export target; persisted as normalized absolute path in `bridge_options.json` and restored on `resume_from` regardless of explicit `preset` |
| `work_dir` | `<repo_root>/.linguary_subagent_work` | Isolated config (`linguary_bridge.toml`), sidecar (`bridge_options.json`), DB, and metrics directory |
| `book_id` | derived from filename | Falls back to `book-<sha256[:8]>` for non-ASCII names |
| `reader_level` | `"a2"` | `a2`, `b1`, `b2`, `c1` |
| `port` | `18787` | Must stay fixed per `work_dir` (pinned in DB; auto-reused on `resume_from` when omitted) |
| `concurrency` | `6` (from preset) | `[worker].concurrency` (`6` in `balanced`/`max_quality`, `10` in `fast_parallel`, `12` in `turbo`, `4` in `debug`) |
| `default_tier`, `narrative_tier`, `pedagogical_tier`, `processing_tier`, `correction_tier` | from preset | `balanced` uses `narrative_tier = "flash"` and sets `default_tier`, `pedagogical_tier`, `processing_tier`, and `correction_tier` to `"pro"` |
| `correction_review_tier` | from preset | Written to `[llm].correction_review_model` in `linguary_bridge.toml` (and persisted in `bridge_options.json`); `"pro"` in `balanced`/`max_quality`, `"flash"` in `fast_parallel`/`turbo`/`debug`; `SubagentBridgeServer` also retains proxy-level tier routing as a backward-compatible fallback for legacy configs |
| `route_ipa_only_to_flash` | `true` (`false` in `max_quality`) | Bridge-only: routes pure-`READ_AS_IS` (IPA-only, `difficulties == []`, non-retry) translation units with `pronunciation_candidates` to `flash` (0% effect in bilingual A2; helpful in `english_help`/B2/C1) |
| `smart_processing_tier` | `false` (`true` in `turbo`) | Bridge-only: routes clean `translation_result` prose to `flash` while keeping retries, poems/verses, complex difficulties, dialect, `>=2` `<i>`, and mixed segments on `pro` |
| `repair_tier` | `"flash"` | Bridge-only Stage 2 JSON syntax repair tier (`"flash"`, `"same"`, or any valid tier); runs only for non-truncated `JSONDecodeError` on `pro` with programmatic Cyrillic/markup diff-guard |
| `native_schema` | `true` | Bridge-only: passes inlined JSON Schema (`$defs`/`$ref` resolved, `const` → `enum`, `title`/`description` metadata stripped while preserving `properties.*` names) directly to `agent(..., schema=...)`; the fallback cache is scoped to the schema and, for Codex, the selected CLI model |
| `max_unit_blocks` | `36` (from preset) | `[llm].max_unit_blocks` (`36` in `balanced`/`debug`, `38` in `fast_parallel`, `26` in `turbo`, `28` in `max_quality`) |
| `max_unit_source_chars` | `8000` (from preset) | `[llm].max_unit_source_chars` (`9500` in `fast_parallel`, `6500` in `turbo`, `8000` in others) |
| `scene_boundary_min_fill` | `0.6` (`0.4` in `max_quality`) | `[llm].scene_boundary_min_fill` — finite float in `(0.0, 1.0]`: minimum unit fill before closing at a scene boundary; persisted in `linguary_bridge.toml` and frozen in `BookConditions` at `analyze` |
| `read_as_is_block_weight` | `0.5` (`1.0` in `max_quality`) | `[llm].read_as_is_block_weight` — finite float in `(0.0, 1.0]`: slot weight for `READ_AS_IS` blocks without uncovered difficulties; persisted in `linguary_bridge.toml` and frozen in `BookConditions` at `analyze` |
| `max_correction_request_bytes` | `95000` (from preset) | `[llm].max_correction_request_bytes` |
| `correction_mode` | `"flagged_only"` (from preset) | `[checks].correction_mode`: `"full"`, `"flagged_only"` (~15–25% highest-risk blocks in bilingual mode), or `"off"`; skipped (`off (skipped: english_help)`) when `english_help=true` |
| `extract_scene_visual_facts` | `false` (from preset) | `[checks].extract_scene_visual_facts` (stays `false` unless explicitly passed `true`; not auto-enabled by `generate_illustrations`). **Cost/latency warning:** combining `extract_scene_visual_facts=true` with `narrative_tier="pro"` makes narrative analysis substantially slower and more expensive per chapter—keep `false` unless specifically auditing scene visual facts |
| `compact_pronunciation_candidates` | `true` (all presets) | `[checks].compact_pronunciation_candidates` — compact flat IPA candidate schema v2 (`{block_id, quote, gloss}`) with contextual short translation glosses plus proper-name & homograph guards; frozen in `BookConditions` at `analyze` |
| `generate_illustrations` | `false` | Bridge-only (persisted in `bridge_options.json`): enables local illustration prompt preparation, pipelined `image-generator` synthesis, optimized EPUB 3 embedding, and post-embed `epubcheck` |
| `illustration_source` | launcher default | `"antigravity"` uses `image-generator`. `"local_files"` prepares scenes and reuses matching cached files. An explicit source persists on resume. |
| `illustration_files` | unset | One-off input for `resume_from="illustrations"` with `illustration_source="local_files"`. Supplies one generation ID and the files keyed by chapter and moment. |
| `require_complete_illustrations` | `false` | Requires every planned illustration and enables the illustration phase even when the preset disables it. Persists on resume together with `export_html`, `run_epubcheck` and `fail_on_epubcheck_warnings`. Explicit arguments override these settings. |
| `illustrations_per_chapter` | `3` | Bridge-only (`1..5`, default `3`): maximum illustrated moments per chapter passed to `illustrations settings --max-per-chapter` |
| `allow_missing_illustrations` | `false` | One-off export override for [illustration blockers](#local-illustrations-generate_illustrations--scriptsembed_illustrationspy). The sidecar omits it. Targeted `regenerate_moments` still requires a ready generation. |
| `regenerate_moments` | unset | One-off `list[str]` (non-empty unique `moment_id`s, **not** persisted in `bridge_options.json`), allowed **strictly** with `resume_from="illustrations"`. Rejects `settings_changed=true`, non-`ready` generations, incomplete chapters, or unknown `moment_id`s with `ValueError` before modifying files; skips `worker --once`, bypasses local image cache only for listed moments, cleans stale extensions (`.png`/`.jpg`/`.jpeg`/`.webp`) for `<safe_stem>_<hash8>` and `legacy_stem` after atomic write, rebuilds `illustrations_manifest.json`, and runs `export → embed_illustrations → epubcheck → export_html` |
| `moment_prompt_hints` | unset | One-off `dict[str, str]` (`moment_id -> non-empty guidance`, **not** persisted in `bridge_options.json`), allowed strictly with `resume_from="illustrations"` and keys must be a subset of `regenerate_moments`. Appended to the `image-generator` prompt without mutating `prompt_en` in SQLite |
| `illustration_style` | `"monochrome_ink"` | Bridge-only (persisted in `bridge_options.json`): `"monochrome_ink"` (default) or `"ink_watercolor"`; passes `--style` to `illustrations settings` when non-default, adjusts `image-generator` instructions, and controls grayscale vs color JPEG optimization in `embed_illustrations.py` |
| `illustration_reference_tier` | `"pro"` | Bridge-only (`VALID_TIERS`): model tier for `illustrations settings --model-reference` |
| `illustration_prompts_tier` | `"pro"` | Bridge-only (`VALID_TIERS`): model tier for `illustrations settings --model-prompts` |
| `illustration_extract_tier`, `illustration_alias_tier`, `illustration_design_tier`, `illustration_candidates_tier`, `illustration_selection_tier`, `illustration_prompt_tier` | from preset | Per-stage illustration tiers (`VALID_TIERS`, persisted in `bridge_options.json`): forwarded to `illustrations settings --model-extract`..`--model-prompt` when supported by Linguary CLI (with proxy-level fallback keeping `response["model"] == req_model` on legacy builds). Defaults: `extract`/`alias`/`candidates`/`selection` = `"flash"`, `design`/`prompt` = `"pro"` in `balanced`/`fast_parallel`/`turbo`/`debug`; in `max_quality`, only `alias` = `"flash"` and the remaining five stages stay `"pro"` |
| `illustration_concurrency` | `3` | Bridge-only (`>= 1`): `asyncio.Semaphore` limit for parallel `image-generator` subagent calls |
| `export_html` | `false` (all presets) | Bridge-only (persisted in `bridge_options.json`): after EPUB export (and illustration embedding, including `resume_from="export"` / `"illustrations"`), delegates via the thin Python shim `scripts/export_html.py` to `linguary.composition.system_facade.export_epub_to_html` (same engine as `linguary export-html`; automatically falls back to CLI subprocess on host Python `< 3.15`) to write a single self-contained `index.html` without `assets/`, and adds `html_output_dir` / `html_index_path` to the final workflow JSON |
| `html_output_dir` | `<work_dir>/html` | Optional output directory for static HTML viewer when `export_html=true`; persisted as normalized absolute path in `bridge_options.json` (omitted when `export_html=false`) and restored on `resume_from` regardless of explicit `preset` |
| `debug_llm_payloads` | `false` (`true` in `debug`) | Written to `[llm].debug_llm_payloads` in `linguary_bridge.toml` (not duplicated in `bridge_options.json`); keeping `false` outside `debug` prevents multi-megabyte SQLite bloat in `llm_call_logs` |
| `max_attempts` / `timeout_seconds` | `2` (`3` in `max_quality`) / `720` (`600` in `debug`) | Retry count (from preset, stored in `linguary_bridge.toml`, **not** in `bridge_options.json`) and per-call timeout (`720`s for `balanced`/`fast_parallel`/`turbo`/`max_quality`, `600`s for `debug`) |
| `sequential_analysis` | `true` (from preset) | Written to `[checks].sequential_analysis` (`false` in `fast_parallel`/`turbo`/`debug`) |
| `seed_first_chapter` | from preset | Forwarded as `--seed-first-chapter` / `--no-seed-first-chapter` to `analyze` (`true` in `fast_parallel`/`turbo`, `false` in `debug`, unset in `balanced`/`max_quality`); persisted in `bridge_options.json` |
| `auto_accept_glossary` | `true` | `true` runs `glossary accept-all` (including model-flagged items); `false` (recommended for fiction with speaking names) pauses at `awaiting_glossary_review` until `resume_from="process"`. The result includes `inspect_command` (`--pending-only`), `inspect_full_command` (`--full`), and `inspect_flagged_command` (`--flagged`). Add `--json` for structured output. Best-effort `glossary_summary` carries `total`, `pending`, `auto_mandatory`, `suggested`, `awaiting_review`, and `model_flagged_review` when supplied in CLI `policy_summary` |
| `english_help` | `false` (unset → Linguary default `false`) | `false` (recommended for A2) = bilingual mode with selective Russian translation; `true` = 100% `READ_AS_IS` + simple-English explanations (skips `chapter_correction`) |
| `pronunciation_help` / `pronunciation_variant` | unset | Forwarded to `analyze` (`uk`/`us`/`auto`) when explicitly set |
| `resume_from` | `""` | `""` (fresh wipe), `"analyze"`, `"process"`, `"worker"`, `"retry_failed"`, `"illustrations"`, `"export"`; restores `linguary_bridge.toml` plus allowlisted keys from `bridge_options.json` unless explicitly overridden |
| `run_epubcheck` / `fail_on_epubcheck_warnings` | `true` / `false` | Validates fresh export report (`0` fatals/errors); re-validates after illustration embedding when images are embedded |
| `strict_corrections` | `false` | Passes `--strict-corrections` to `export` |
| `pause_on_awaiting_human` | `false` (all presets) | Bridge-only (persisted in `bridge_options.json`): when `true` and `resume_from` is not `"illustrations"`/`"export"`, checks `awaiting_human` correction candidates right after processing/retry and, if non-empty, pauses before illustrations/export with `status: "awaiting_correction_review"`, `corrections list`/`corrections resolve` commands, and `next_step` pointing to `resume_from="illustrations"` (when `generate_illustrations=true`) or `resume_from="export"`. When `false` (default), performs no extra pre-export check and keeps the post-export `[WARNING]` summary |
| `acknowledge_unknown_outcome` | `false` | Passes `--acknowledge-unknown-outcome` on `retry_failed` for `chapter_correction` |
| `hard_prompt_limit_bytes` | `118000` | Pre-dispatch UTF-8 ceiling (`0`/`null` disables); triggers `400 context_length_exceeded` |
| `progress_interval_seconds` | `90` | Read-only SQLite progress log interval during `worker --once`. The log includes monotonic elapsed and `wall=+...s` and warns about sleep gaps and active stalls. See the [automatic post-wake grace](#bridge-contracts--telemetry) behavior. The snapshot excludes `superseded` tasks and reports phase 1 `sections={done}/{total}` excluding 0-block sections; phase 2 `translated={tr}/{total}` + `corrected={corr}/{total}` when corrections active; illustrations `illustrations: chapters={acc}/{tot}, scopes={acc}/{tot} [stage=acc/tot, ...]`; `running=[...]`, tasks, `in_flight`/`max_in_flight` and LLM counters. `0` disables the log. |

## Behavior of `resume_from`, `bridge_options.json`, and Frozen `BookConditions`

Because Linguary's TOML loader rejects unknown keys, bridge-only options (`preset`, `correction_review_tier`, `repair_tier`, `native_schema`, `smart_processing_tier`, `seed_first_chapter`, `route_ipa_only_to_flash`, `generate_illustrations`, `illustrations_per_chapter`, `illustration_style`, `illustration_reference_tier`, `illustration_prompts_tier`, `illustration_extract_tier`, `illustration_alias_tier`, `illustration_design_tier`, `illustration_candidates_tier`, `illustration_selection_tier`, `illustration_prompt_tier`, `illustration_concurrency`, `export_html`, `pause_on_awaiting_human`, `output_epub`, `html_output_dir`) are stored atomically in `<work_dir>/bridge_options.json` (wiped alongside metrics, `<work_dir>/illustrations/`, and `<work_dir>/html/` on a fresh run; `html_output_dir` is omitted rather than `null` when `export_html=false`, and `max_attempts` stays solely in `linguary_bridge.toml`). When resuming with `resume_from`, the bridge reads `<work_dir>/linguary_bridge.toml` (including `[llm].correction_review_model` and `max_attempts`) and merges **only** that allowlist from `bridge_options.json` (never overwriting `port` or TOML stage models), restoring saved `output_epub`/`html_output_dir` regardless of an explicit `preset`, restoring the saved `preset` when `preset` is omitted, and applying **only** parameters explicitly passed in `Args`.

Special rules for `resume_from="illustrations"`:
- Requires the book in `linguary.db` to be in an exportable status (`READY_TO_EXPORT` or `COMPLETED`); forces `generate_illustrations=true` (raises `ValueError` if `generate_illustrations=false` is passed explicitly).
- Preserves `extract_scene_visual_facts` in `linguary_bridge.toml` even when an explicit `preset` is supplied.
- Calls `illustrations settings` only when target settings differ from current settings; skips `prepare`/`worker` when the active generation is already `ready`; calls `illustrations retry --expected-generation ...` when chapters failed; and reuses valid cached images already on disk in `<work_dir>/illustrations/`.
- Supports one-off targeted regeneration via `regenerate_moments` + optional `moment_prompt_hints`: validates all 5 preconditions (`resume_from=="illustrations"`, `hints ⊆ regenerate_moments`, `settings_changed==False`, active generation `ready` with all chapters `ready|skipped` and no `blocking_reason`, all `moment_id`s present in `illustrations show`) before touching files on disk, preserves `.cache_meta.json` and untouched moment caches, cleans stale alternative suffixes (`.png`/`.jpg`/`.jpeg`/`.webp`) for `<safe_stem>_<hash8>` and `legacy_stem` after atomic replacement, and re-runs `export → embed_illustrations → epubcheck → export_html`.

When switching `preset` or overriding parameters on `resume_from="process"`:

- **Applied immediately:** `concurrency`, `max_correction_request_bytes`, `correction_mode`, `correction_review_model`, and all bridge-only routing/repair/export options (`correction_review_tier`, `illustration_*_tier`, `repair_tier`, `native_schema`, `smart_processing_tier`, `route_ipa_only_to_flash`, `export_html`, `pause_on_awaiting_human`).
- **Already frozen in `BookConditions` (set during `analyze`):** `extract_scene_visual_facts`, `compact_pronunciation_candidates`, `max_unit_blocks`, `max_unit_source_chars`, `scene_boundary_min_fill`, `read_as_is_block_weight`, and the analysis/processing models. Changing them on `resume_from="process"` updates `linguary_bridge.toml` (their single source of truth, never duplicated into `bridge_options.json`) for subsequent fresh runs / `analyze`, but does not alter the frozen `BookConditions` of an already-analyzed book (`book_runtime.py` only overlays operational LLM fields from live settings).

## Slicing a Test EPUB to the First N Chapters (`scripts/slice_epub.py`)

For fast smoke or audit runs on a subset of chapters without editing the book by hand, run the stdlib-only helper `scripts/slice_epub.py` before launching the workflow:

```sh
python .agents/skills/linguary-subagent-run/scripts/slice_epub.py \
  /abs/path/to/full-book.epub \
  /abs/path/to/book-first-8ch.epub \
  --max-chapters 8 --max-paragraphs-last-chapter 16 --keep-front-matter
```

- Preserves leading front-matter (cover, title page, copyright, dedication, TOC; disable with `--no-keep-front-matter`), CSS, fonts, and shared images while keeping only the first `N` content chapters (and optionally trimming the last kept chapter to `--max-paragraphs-last-chapter` leaf text blocks).
- Decodes standard EPUB 2 HTML named entities safely (blocking `<!ENTITY>`), prunes removed chapters and `#fragment` anchors pointing to deleted nodes (`RSC-007`/`RSC-012`) from `manifest`, `spine`, EPUB 2 `toc.ncx` (`dtb:uid` synced and `playOrder` renumbered), EPUB 2 `<guide>`, inline HTML TOCs, and EPUB 3 `nav.xhtml`.
- Writes a valid EPUB archive atomically with `0644` file permissions, `0o644 << 16` ZIP entry attributes, `mimetype` first (`ZIP_STORED`, `extra=b""`), and `ZIP_STORED` for already-compressed media (`.jpg`/`.png`/`.webp`/fonts) that passes `epubcheck`.

## Local Illustrations (`generate_illustrations` & `scripts/embed_illustrations.py`)

When `generate_illustrations: true` (or `resume_from="illustrations"`), the bridge runs a local illustration phase between processing and export:

1. **Paginated status & idempotent settings/prepare:** Queries `illustrations status <book_id> --limit 50 --offset <next_offset> --json` until `pagination.next_offset` is `null`; updates `illustrations settings` only when target settings differ (passing `--style <style>` when non-default, and `--model-extract`..`--model-prompt` when per-stage fields are supported); skips `prepare`/`worker` if the active generation is already `ready`; calls `illustrations retry --expected-generation <id>` if any chapter failed; otherwise runs `illustrations prepare` + `worker --once` (`check=False`).
2. **Pipelined image synthesis (`image-generator`), 4:3 framing & retry waves:** While `worker --once` prepares chapters, a read-only SQLite poller watches `illustration_scopes` (`stage='chapter'`, `state='accepted'`, ~5s interval) and immediately dispatches `image-generator` tasks for newly ready chapters under `asyncio.Semaphore(illustration_concurrency)` (deduplicated by `(section_id, moment_id)`). Prompts enforce `4:3 landscape composition`, edge-to-edge or soft vignette with no black border/frame/margins, and no captions/speech bubbles/watermarks/background text (allowing a short quoted in-scene diegetic inscription explicitly requested in the scene brief). After `worker` exits, reconciles all ready chapters via `illustrations status` / `illustrations show <book_id> <section_id> --json`, schedules any remaining moments, validates PNG/JPEG/WebP magic bytes via zero-subprocess `detect_image_format`, atomically saves images (`0644`) to `<work_dir>/illustrations/<safe_stem>_<hash8>.<ext>` (reusing valid cached files on resume), records per-call timings in `image_generation_calls` and aggregate stats in `image_generation_summary`, and classifies failures via `ImageReplyError` / `_classify_illustration_error` (`error_kind` in `failed_moments`). Wave 1 retries `transient_capacity_error` (such as HTTP `503` or `429` and timeouts) and `missing_output_file` after 30s at concurrency `min(2, illustration_concurrency)`. Wave 2 retries `transient_capacity_error` after 90s at concurrency `1`. Recovered moments return to `moments` in planned order. Isolated `failed_moments` remaining after the waves allow export with the available illustrations.
3. **Manifest (`<work_dir>/illustrations/illustrations_manifest.json`):**
   ```json
   {
     "schema_version": 1,
     "book_id": "my-book-a2",
     "generation_id": "gen-1",
     "style": "monochrome_ink",
     "moments": [
       {
         "moment_id": "m1",
         "section_id": "sec-1",
         "title_ru": "Заголовок сцены",
         "event_ru": "Краткое описание события",
         "caption_en": "An owl watches the quiet street",
         "insert_after_block_id": "blk-12",
         "image_path": "/abs/path/to/work_dir/illustrations/m1_6c3d0274.png",
         "media_type": "image/png",
         "filename": "m1_6c3d0274.png"
       }
     ],
     "failed_moments": [],
     "image_generation_calls": [],
     "image_generation_summary": {"calls": 1, "ok": 1, "failed": 0, "retry_calls": 0, "cached_reused": 0, "total_elapsed_seconds": 12.4, "avg_elapsed_seconds": 12.4, "p95_elapsed_seconds": 12.4, "max_elapsed_seconds": 12.4}
   }
   ```
4. **Optimized EPUB 3 embedding & post-embed EPUBCheck:** After `linguary export`, `_embed_illustrations_if_ready` invokes `linguary illustrations embed <book_id> --epub ... --manifest ... --json` (using `CanonicalDocument`, falling back to the thin Python shim `scripts/embed_illustrations.py` over `linguary.adapters.epub.illustrations` for legacy 2-table DBs). Images are optimized via Pillow with style-specific defaults (`monochrome_ink`: max `1000px`, JPEG `quality=78`, 1-channel grayscale, `progressive=True`; `ink_watercolor`: max `850px`, JPEG `quality=72`, RGB, `progressive=True`), embedded with intrinsic `width`/`height` attributes on `<img>`, `0644` file permissions, and `ZIP_STORED` + `0o644 << 16` ZIP entries, updated `.jpg` filenames and `image/jpeg` media-types in `content.opf` and `<figure class="lg-illustration">` `src`, `<figcaption class="lg-illustration-caption">` whenever `caption_en` (or `caption`) is non-empty, figures injected after the target `<div class="lg-unit">` (`data-block-id`/`data-block-ids` Priority 0 → exact normalized text → ordinal → section-end fallback), `.lg-illustration` / `.lg-illustration-caption` CSS appended idempotently to `linguary.css`, stale pre-embed `.epubcheck.json` removed, and `epubcheck <output_epub> --json <report_path>` (`check=False`) re-run enforcing `0 fatals / 0 errors`.
5. **Final report:** Adds `illustrations_summary` (`enabled`, `generation_id`, `generation_state`, `registry_progress`, `style`, `chapters_ready`, `chapters_failed`, `moments_planned`, `images_generated`, `images_embedded`, `failed_moments`, `manifest_path`, `image_generation_calls`, `image_generation_summary`) to the workflow result JSON (omitted when `generate_illustrations=false`), keeping `bridge_metrics.json` strictly as a JSON array (`list[dict]`).

Each `image_generation_calls` record contains `moment_id`, `section_id`, `wave`, `started_at`, `completed_at`, `elapsed_seconds`, `wall_elapsed_seconds`, `status`, `error_kind`, `media_type`, `output_bytes`, and `force_regenerate`. Status is `ok`, `timeout`, or `error`.

Export blocks when the registry reports a state outside `ready` or `skipped`, the generation is stale or no longer current, or `chapters_ready == 0` signals incomplete work. A skipped generation or a ready generation with zero expected chapters and no failures or incomplete chapters can be empty. On `resume_from="export"`, export also blocks for a requested style that differs from the active style, an unreadable manifest or one with a different generation ID or style, or a missing or empty manifest when status reports ready moments. Passing `allow_missing_illustrations=true` on that run permits export without embedding and adds `incomplete: true`, `allow_missing_illustrations: true`, and `warning` to `illustrations_summary`. The override applies only to these blockers and leaves targeted regeneration preconditions in force.

### External files and strict release

1. Use `generate_illustrations=true` and `illustration_source="local_files"` to get prompts and reuse the image cache. Set `require_complete_illustrations=true` when the user asks for the complete set. If a local file is missing, the bridge returns `awaiting_illustration_files`. Read `generation_id` and `style` once from `illustrations_summary`. Each entry in `awaiting_files` gives the chapter title, `section_id`, `moment_id` and the ready-to-use `prompt`.
2. In a Codex host session with ImageGen available, generate the missing images from those prompts. Otherwise give the operator the style, prompts and identifiers. Put the PNG, JPEG or WebP files in `work_dir` and pass their paths, using up to 25 MiB per file. Resume with the same book and work directory. To recover after an Antigravity run, send the same input with `illustration_source="local_files"`.

   ```json
   {
     "resume_from": "illustrations",
     "illustration_source": "local_files",
     "illustration_files": {
       "generation_id": "gen-1",
       "files": [{"section_id": "sec-1", "moment_id": "m1", "path": "drawing.png"}]
     }
   }
   ```

3. Keep the accepted generation's style, chapter limit and stage models for file submission or strict export. Strict release verifies the active generation, all chapter pages and each planned pair against the manifest and embedding report. A ready chapter with zero moments and an explicitly skipped chapter are valid. With `run_epubcheck=true`, the bridge checks the fresh EPUB after embedding or after a zero-moment export. It requires a successful exit and checks a fresh JSON report when present. `fail_on_epubcheck_warnings=true` applies in either case. An `illustrations_incomplete` result includes the reason and may include `intermediate_epub` for diagnosis. To deliberately release a partial set, pass `require_complete_illustrations=false` and `allow_missing_illustrations=true`. To omit illustrations altogether, pass `require_complete_illustrations=false`, `resume_from="export"` and `generate_illustrations=false`.
4. If the user asks to open the result, set `export_html=true` and remember the request in the current host task through glossary, correction and file pauses. On a new request the operator can ask to open it again. Open only the new `html_index_path` returned by a completed run and only when asked. Setting `export_html=true` by itself writes the file. In the host summary, name the selected image source and, when known, who supplied the external file, such as ImageGen in the host session or the operator.

Standalone CLI usage for re-embedding into an exported EPUB without re-running the workflow:

```sh
uv run python .agents/skills/linguary-subagent-run/scripts/embed_illustrations.py \
  --epub /abs/path/to/book-adapted.epub \
  --db /abs/path/to/work_dir/linguary_data/linguary.db \
  --manifest /abs/path/to/work_dir/illustrations/illustrations_manifest.json \
  [--style monochrome_ink|ink_watercolor] \
  [--output /abs/path/to/book-illustrated.epub] \
  [--allowed-root /abs/path/to/image-root] \
  [--max-dimension PIXELS] [--jpeg-quality 1..100] [--no-optimize]
```

By default the shim updates the input EPUB atomically in place and restricts images to the manifest directory. The selected style supplies the default dimension and quality. `--no-optimize` embeds original image bytes.

## Static HTML Viewer (`export_html` & `scripts/export_html.py`)

When `export_html: true`, the workflow dynamically loads the thin Python shim `scripts/export_html.py` (delegating directly to `linguary.composition.system_facade.export_epub_to_html` on Python `>= 3.15`, or immediately falling back to `uv run python -m linguary.cli export-html ...` on host Python `< 3.15` without touching `sys.path` or importing `linguary.*`) after EPUB export (and illustration embedding, when enabled) to assemble a **single self-contained `<work_dir>/html/index.html`** (or `<html_output_dir>/index.html`) with `0644` atomic writes and **no `assets/` directory**: EPUB stylesheets are sanitized and inlined in `<style>` blocks ahead of the wrapper `<style>`, and referenced images/fonts are inlined as `data:<mime>;base64,...` (cached per archive path; `audio/*`/`video/*` are not inlined, relative `srcset` and non-spine `<a href>` are stripped, and `data:image/svg+xml` on `<object data>` is blocked). It uses `nav.xhtml` TOC titles (falling back to joined consecutive `<h1>` headings → `<head><title>` → `Section N`; chapter `<h1>` demoted to `<h2>` for a single book `<h1>`, pre-`<h2>` decorative `<h4>`–`<h6>` kickers converted to `<p class="lg-chapter-kicker">`, and `<aside class="linguary-previously">` `<h2>` demoted to `<h3>`), per-section `<section id="sec-N" lang="...">` language propagation with `content-visibility: auto`, contiguous legacy verse runs in `.lg-poem-group` and contiguous `.lg-poem-stanza` blocks in `.lg-stanza-group`, no `↩`/`.lg-backref` footnote back-links, a sticky topbar (`<body id="top">` + `<header class="lg-html-topbar" lang="ru">` with auto-closing `<details class="lg-html-toc-menu">`, `<button class="lg-html-return-btn" hidden>← Вернуться</button>` for returning from `data-lg-ref-target="1"` reference sections, and `<a href="#top">↑</a>`) alongside `<nav class="lg-html-nav" lang="ru" aria-label="Содержание">`, an always-emitted TOC/return `<script>` (even when the book has no `.lg-tr` translations), progressive-enhancement «Скрыть переводы» ↔ «Показать переводы» controls driven by CSS `html[data-hide-tr="1"]` with lazy `.lg-tr-toggle` creation («Показать перевод куплета» per grouped stanza and «Показать перевод стиха» for a standalone stanza or legacy group, with example translations in `.lg-html-ref-section` always visible), a single delegated click handler on `<main>`, per-book `localStorage` persistence under `lg-html-hide-tr:<sha256[:16]>` (derived from OPF `<dc:identifier>`, title, language, and EPUB filename, safely guarded against unavailable/blocked `localStorage` and disabled JS), and `linear="no"` spine entries skipped. Archive safety checks reject ZipSlip traversal (entries, manifest, HTML/CSS/inline-`style`/`srcset` hrefs), ZIP symlinks, output `index.html` symlink escapes, and XML `<!ENTITY` declarations, and sanitize `on*`, `<iframe>`, `<style>`, CSS `@import`/unsafe `url(...)` (including inline `style="..."`), and `data:text/html`.

Standalone CLI usage on any exported EPUB:

```sh
uv run python .agents/skills/linguary-subagent-run/scripts/export_html.py \
  --epub /abs/path/to/book-adapted.epub \
  --output-dir /abs/path/to/html_out
```

## Bridge Contracts & Telemetry

- **Work directory ownership.** Each launcher locks `<work_dir>/.linguary-bridge.lock` on macOS and Linux, including for a smoke probe. A competing run fails before opening its port or writing book files. Export paths are checked before startup. A normal stop or review pause releases the lock after stopping active commands and the bridge. The lock file stays in place. After a forced parent termination, stop any remaining worker before resuming.
- **Loopback authentication.** The models and completions routes require the current run's bearer token. The launcher passes it through the environment to `worker --once` and the smoke client. The worker applies it after loading SQLite settings and requires the configured loopback endpoint to match. The TOML retains its placeholder so review and export commands can use the same file.
- **No streaming:** `stream: true` returns `400`. Non-`json_schema` calls return plain text.
- **High-concurrency HTTP server:** Uses `asyncio.start_server(..., limit=256 * 1024)` and tracks live `in_flight` / peak `max_in_flight` across concurrent requests (`concurrency=6..12`).
- **Native JSON Schema (`native_schema=true`):** Inlines `$defs`/`$ref` (with cycle detection), converts `const` → `enum`, strips schema-node `title`/`description` while preserving payload keys inside `properties`, and passes the schema directly to `agent(..., schema=...)`. On runtime schema rejection, the bridge caches the rejection, drops the old worker, rebuilds the prompt with the embedded compacted schema, re-checks `hard_prompt_limit_bytes`, updates `native_schema_used=false`, and retries with remaining deadline inside a single metric record. Antigravity retains the schema-name cache and its existing fallback rules. Codex requires the provider code `invalid_json_schema` in the final CLI error event and scopes its cache to the schema and CLI model assignment. A confirmed rejection during a native repair retains the prior response under the existing raw-passthrough rules. Other Codex execution failures in the main call or its retry return HTTP 500 and preserve the cache. A failed lightweight syntax repair can still fall back to the original worker.
- **Prompt budget:** Compacts schema metadata (`title`/`description`) before dispatch; logs a large-prompt warning at `PROMPT_WARN_BYTES = 105000`, marks `truncation_risk` at `112000`, and returns HTTP `400` (`context_length_exceeded`) above `hard_prompt_limit_bytes` (`118000`) or on runtime truncation refusals so Linguary splits fragments cleanly.
- **Three-stage JSON repair, diff-guard, timeout `503` & passthrough:**
  1. **Stage 1 (stdlib auto-fixer, 0 LLM calls):** strips markdown fences / outer commentary, fixes trailing commas (`,}` / `,]`) outside strings, and escapes unescaped control characters inside JSON strings (`bridge_repairs=0`, `auto_fixed_json=true`).
  2. **Stage 2 (`repair_tier="flash"` with diff-guard):** for non-truncated `JSONDecodeError` on `pro` calls (skipping truncated endings and missing `blocks[]`), spawns a separate `repair_worker` and verifies Cyrillic count delta `<= 2%` (for `>= 50` Cyrillic chars) and zero loss of `<i>`, `</i>`, `[^`, `«`, `»`. If rejected, discards the `flash` output and falls back to the original stateful `pro` worker.
  3. **Stage 3 (original stateful worker / `raw_passthrough`):** uses a timeout-relative deadline (`safety_margin = min(15s, timeout * 0.1)`, `min_repair_budget = min(30s, timeout * 0.25)`). Skips local repair when remaining budget is below `min_repair_budget` or after 2 attempts; non-empty raw output (serializing `dict` via `json.dumps(..., ensure_ascii=False)`) is returned as `200 OK` (`raw_passthrough`) so Linguary logs and repairs it. Subagent timeouts return **HTTP `503 Service Unavailable`** (`type="timeout_error"`, `code="subagent_timeout"`, metric `status="timeout"`); empty outputs or unexpected errors return `500` with a guaranteed non-empty error message.
- **Progress and automatic post-wake grace:** Progress lines report `+<monotonic>s wall=+<continuous>s`. A sleep gap of at least 30s or an active stall lasting at least `max(2 * progress_interval_seconds, 180)` seconds emits a warning. A request whose continuous deadline expires after a clock gap can finish in a grace window limited by the remaining monotonic budget and `min(60s, timeout_seconds * 0.25)`. The bridge derives this window automatically.
- **Per-call telemetry (`bridge_metrics.jsonl` / `bridge_metrics.json`):** Records contain `call_id`, `schema_name`, `requested_model`, `agent_tier`, `prompt_chars`, `prompt_bytes`, `truncation_risk`, `response_chars`, `bridge_repairs`, `repair_errors`, `auto_fixed_json`, `elapsed_seconds`, `wall_elapsed_seconds`, `status`, `started_at` / `completed_at` (ISO-8601 UTC), `in_flight_at_start`, `native_schema_used`, and `schema_bytes`. Correlation headers add `attempt_id`, `scope_id`, and `stage` when supplied. Timeouts add `timeout_reason` (`mono_timeout` or `wall_clock_timeout`). `status` can be `ok`, `context_length_exceeded`, `timeout`, or `raw_passthrough`. For other exceptions it contains the `error: ` prefix followed by the stripped exception message. An empty message yields `error: <ExceptionType> (no message)`. The final `bridge_metrics.json` is a JSON array.
- **`stage_summary`:** Groups `calls`, `ok`, `repairs`, `avg_elapsed_seconds`, `p95_elapsed_seconds`, `max_elapsed_seconds`, and `near_timeout_calls` by `schema_name`. A call counts as near timeout when its monotonic `elapsed_seconds` exceeds 75% of `timeout_seconds`.
- **`quality_summary`:** Uses `linguary diagnostics summary <book_id> --json` with read-only SQLite fallback and measures rendered IPA separately from database IPA. Reports `import_warnings`, `result_warnings`, `warnings_total`, `llm_retries`, `llm_validation_rejections`, `bridge_repairs`, `auto_applied`, `auto_rejected`, `awaiting_human`, `ipa_db_total`, `ipa_epub_rendered`, `ipa_epub_standalone`, `ipa_epub_in_notes`, `ipa_notes_count` (alias of `ipa_epub_rendered`), and `epubcheck_status`. EPUB counts are null when unavailable. The diagnostics response also supplies `awaiting_human_candidates` and rooted-task `recovery_roots`.
- **`awaiting_human` alert & optional pre-export pause:** By default (`pause_on_awaiting_human=false`), on completion, if the active/latest run has `correction_candidates` in `awaiting_human`, `result_payload` includes `awaiting_human_candidates` at the top level (each with `resolve_command`, `resolve_keep_command`, and `resolve_accept_command`) and logs a `[WARNING]` with the ready `corrections list <book_id> --awaiting-only` command and a reminder to inspect `review_reason` before keeping or accepting a candidate. When `pause_on_awaiting_human=true` and `resume_from` is not `"illustrations"`/`"export"`, the workflow stops right after processing/retry before illustrations and export, emitting `status: "awaiting_correction_review"` with `corrections list`/`corrections resolve` commands and `next_step` pointing to `resume_from="illustrations"` (if `generate_illustrations=true`) or `resume_from="export"`. Resuming with `"illustrations"` or `"export"` proceeds without re-pausing (use `strict_corrections=true` to hard-block export while candidates remain unresolved).

## Anti-Pattern: Do NOT Run One Stateful Agent per Chapter

Never replace stateless per-call `linguary-llm` subagents with a single long-lived stateful agent that handles an entire chapter across multiple turns:

1. **Quadratic context growth:** Each turn re-sends all prior prompts and large JSON responses, exploding token latency and cost.
2. **Truncation & JSON schema degradation:** As conversation history grows, runtime context limits trigger silent truncation and malformed JSON output.
3. **Loss of `RecoverySplit` isolation:** Failing translation units or correction chunks cannot be cleanly split, retried, or reasoned about independently when coupled to prior agent state.
4. **Violation of `BookConditions` & determinism:** Hidden conversational state leaks between requests instead of honoring Linguary's explicit, reproducible per-call inputs and provenance tracking.

## Troubleshooting

Prefix manual CLI commands with `uv run python -m linguary.cli --config <work_dir>/linguary_bridge.toml` (the CLI also accepts `--config` after any subcommand):

- **Book status overview:** `status <book_id> [--json]` — book status, section progress, task counts by type/status, `awaiting_human`, and warnings.
- **LLM call diagnostics & SQLite compaction:** `diagnostics summary <book_id> [--json]`, `diagnostics list <book_id>`, `diagnostics show <book_id> <call_id> [--pretty] [--decode-body]`, `diagnostics purge <book_id> [--call-id <id>] [--vacuum]`, and `maintenance compact [<book_id>] [--json]` (for `COMPLETED` books without active tasks or `awaiting_human`).
- **Glossary inspection & manual edits:**
  - `glossary list <book_id> --pending-only [--full]`
  - `glossary list <book_id> --flagged --json`
  - `glossary decide <book_id> <concept_id> --action {accept,correct,lock,skip} [--translation <text>] [--type {person,place,organization,fictional_concept,term}] [--note <text>] [--ipa "<multiword IPA>"] [--json]` (quote multiword IPA as a single shell argument, use `--ipa ""` to clear, and use `--source <source_text>` instead of `<concept_id>`)
  - `glossary apply <book_id> --file <decisions.json|-> [--json]` — atomic batch update accepting `"source_text"` (or alias `"source"`), `"action"`, `"translation"`, `"type"`, `"note"`, `"ipa"`
  - `glossary note <book_id> <concept_id> --note <text> [--json]` (use `--note ""` to clear)
  - `glossary accept-all <book_id> --json`
- **Correction candidates (`awaiting_human`):**
  - `corrections list <book_id> --awaiting-only [--full] [--json]`
  - `corrections resolve <book_id> <candidate_id> --action {accept,keep} [--reason <text>]`
- **`400 context_length_exceeded` on a single block:** Check `prompt_bytes` in `bridge_metrics.jsonl` / `bridge_metrics.json` before raising `hard_prompt_limit_bytes`.
- **Port in use / `route_unavailable`:** Pick another port for fresh runs; on resume, omit `port` to reuse the one in `linguary_bridge.toml`.
- **Pedagogical timeouts:** Raise `timeout_seconds` or switch to `preset: "fast_parallel"` / `pedagogical_tier: "flash"`.
- **Rooted task retry refusal (`process_translation_unit` / `regenerate_block`):** `retry_failed` reads bound `work_bindings` / `recovery_roots` from SQLite: for translation roots (`operation_kind="translation"`) it prints the ready `restart-translation <book_id> <root_id> --expected-generation <N>` command (adding `--acknowledge-unknown-outcome` on `unknown_outcome`/`interrupted` or `unknown`/`sent` attempts); for `regenerate_block` (`operation_kind="regeneration"`) it reports `root_id`/`generation`/`reason` and directs to submit a new block regeneration request (mentioning the Web API/UI call-limit extension only when `reason=limit`).
- **`chapter_correction` with unknown outcome:** Re-run with `acknowledge_unknown_outcome: true` or `retry <task_id> --acknowledge-unknown-outcome`.

## Run in Codex

Run from the repository root with a current Codex CLI on `PATH`. Check authentication with `codex login status`.

For a smoke test, save `{"smoke_test":true,"port":0,"work_dir":"/abs/path/to/scratch"}` to a JSON file in a temporary directory. For a book run or resume, save the same workflow arguments used by [Antigravity](../SKILL.md#3-run-full-pipeline) to a JSON file. Keep `work_dir` and `book_id` when resuming.

```sh
uv run python .agents/skills/linguary-subagent-run/scripts/codex_bridge_workflow.py /abs/path/to/args.json
```

The launcher prints the final JSON to stdout and progress to stderr. Smoke-test success is `status: "smoke_ok"`. By default all tiers use the CLI's default OpenAI model. Pass `--flash-model MODEL` for `flash` and `flash_lite` or `--pro-model MODEL` for `pro` to select models available to your Codex account. `inherit` uses the CLI default.

A Codex book run saves both tier assignments in `work_dir/codex_models.json` before starting model work. A model-capable resume keeps the saved models unless a tier is explicitly overridden. Older runs without the file use the provided flags and the CLI default. A malformed file, a different book ID, or an unsupported version stops a model-capable resume. Export-only and smoke runs leave the file in place. A fresh book run replaces prior model assignments.

Codex metrics in both bridge metric files include `backend: "codex"` and `codex_model`. A `null` model means the CLI selected its default. The metric records the CLI assignment for the main request tier, including failures before launching Codex.

Use `illustration_source="local_files"` for [external images](#external-files-and-strict-release). For cached illustrations already prepared in the same `work_dir`, use `resume_from="export"` and `generate_illustrations=true`.

### Expected Antigravity Wall-Time (17 chapters, ~3,300 blocks, A2)

| Mode | Key Settings | Expected Wall-Time |
| --- | --- | --- |
| **`turbo`** | `concurrency=12`, `smart_processing_tier=true`, `26/6500`, `flagged_only` | ~25–40 min |
| **`fast_parallel`** | `concurrency=10`, `ped=flash`, `rev=flash`, `38/9500`, `flagged_only` | ~55–80 min |
| **`balanced`** | `concurrency=6`, `narr=flash`, `ped=pro`, `rev=pro`, `36/8000`, `flagged_only` | ~1.5–2.2 h |
| **`max_quality`** | `concurrency=6`, `ped=pro`, `rev=pro`, `28/8000`, `full` | ~3.5–5 h |
