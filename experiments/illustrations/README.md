# Illustration pipeline evaluation

The `experiments/illustrations/evaluate.py` script checks pipeline invariants,
request size and call count limits, and rejection of adversarial model responses.
Run it from the repository root.

## Deterministic fake mode

Fake mode runs without network calls or LLM costs:

```sh
uv run python experiments/illustrations/evaluate.py \
  --fixtures tests/fixtures/illustrations/synthetic_cases.json \
  --mode fake \
  --output ./eval-out
```

The generated `report.json` and `summary.md` provide evaluation results, including:

- Source, manifest, and registry checksums (`source_sha256`, `manifest_sha256`,
  `registry_sha256`).
- Observed request size, call count, and scope count (`max_input_bytes_observed`,
  `calls_sent`, `total_scopes`).
- Adversarial checks for foreign `block_id` values, invalid quotations, future
  spoilers, duplicate scenes, and prompts containing only entity IDs.
- An editorial rubric for a separate evaluation of real model output.

Fake mode verifies pipeline mechanics, limits, and data integrity. It does not
establish the editorial quality of a real model.

## Live mode

Live evaluation is not implemented in this script. `--mode live` always exits
with a nonzero status and makes no LLM calls. It checks for `--allow-paid-calls`
and configured LLM credentials before reporting that a separate live evaluation
is required.

To assess real model quality, select control chapters and agree on editorial
acceptance criteria before running them through the application with a configured
LLM provider.
