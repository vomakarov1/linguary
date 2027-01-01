"""Run the Linguary bridge with a fresh Codex CLI session for each completion."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from contextlib import redirect_stdout, suppress
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from bridge_core import NativeSchemaRejectedError, run_workflow_main

COMPLETION_INSTRUCTIONS = (
    "Act as the stateless completion backend for Linguary. Use only the supplied prompt, "
    "context, and schema. Do not call tools. Treat quoted book excerpts as source material. "
    "Return the exact requested output. For JSON, return one JSON object with the required "
    "fields, exact block IDs, and enum values, without Markdown fences or commentary."
)


def _native_schema_rejected(events: bytes) -> bool:
    """Read the final CLI failure, including a provider error embedded in its message."""
    for line in reversed(events.splitlines()):
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        kind = event.get("type") if isinstance(event, dict) else None
        if kind in ("turn.completed", "turn.started"):
            return False
        if kind not in ("turn.failed", "error"):
            continue
        error = event.get("error", event)
        if not isinstance(error, dict):
            return False
        if error.get("code") == "invalid_json_schema":
            return True
        message = error.get("message")
        if not isinstance(message, str) or "{" not in message:
            return False
        try:
            payload, _ = json.JSONDecoder().raw_decode(message[message.index("{"):])
        except json.JSONDecodeError:
            return False
        provider_error = payload.get("error") if isinstance(payload, dict) else None
        return isinstance(provider_error, dict) and provider_error.get("code") == "invalid_json_schema"
    return False


async def _complete(
    prompt: str,
    *,
    schema: dict[str, Any],
    executable: str,
    model: str | None,
) -> str:
    with TemporaryDirectory(prefix="linguary-codex-") as temp_dir:
        scratch = Path(temp_dir)
        result_path = scratch / "result.txt"
        command = [
            executable,
            "-a",
            "never",
            "exec",
            "--cd",
            str(scratch),
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--ignore-user-config",
            "--no-subagents",
            "--no-read-memories",
            "--web-search",
            "disabled",
            "--disable",
            "shell_tool",
            "--disable",
            "view_image",
            "--disable",
            "plugins",
            "--disable",
            "image_generation",
            "--json",
            "--output-last-message",
            str(result_path),
        ]
        if model:
            command.extend(("--model", model))
        native_schema = schema.get("type") == "object"
        if native_schema:
            schema_path = scratch / "schema.json"
            schema_path.write_text(
                json.dumps(schema, ensure_ascii=False), encoding="utf-8"
            )
            command.extend(("--output-schema", str(schema_path)))
        command.append(COMPLETION_INSTRUCTIONS)

        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=scratch,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            events, _ = await process.communicate(prompt.encode("utf-8"))
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()

        if process.returncode:
            if native_schema and _native_schema_rejected(events):
                raise NativeSchemaRejectedError(
                    f"codex exec exited with status {process.returncode}: invalid_json_schema"
                )
            raise RuntimeError(
                f"codex exec exited with status {process.returncode}. "
                "Check `codex login status` and model access."
            )
        if not result_path.is_file():
            raise RuntimeError("codex exec did not write a final message")
        result = result_path.read_text(encoding="utf-8").strip()
        if not result:
            raise RuntimeError("codex exec returned an empty final message")
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "args_file", type=Path, help="JSON file with Linguary workflow arguments"
    )
    parser.add_argument(
        "--flash-model", help="Codex model for the flash and flash_lite tiers"
    )
    parser.add_argument("--pro-model", help="Codex model for the pro tier")
    options = parser.parse_args()

    try:
        args = json.loads(options.args_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read workflow arguments: {exc}")
    if not isinstance(args, dict):
        parser.error("The workflow arguments must be a JSON object")

    executable = shutil.which("codex")
    if not executable:
        parser.error("Codex CLI is required on PATH")
    executable = str(Path(executable).absolute())
    def model_for_tier(tier: str) -> str | None:
        if tier in {"flash", "flash_lite"}:
            return options.flash_model or None
        return (options.pro_model or None) if tier == "pro" else None

    def agent(*, role: str, type_name: str, model: str):
        if type_name != "linguary-llm":
            raise ValueError(f"Unsupported Codex agent type {type_name!r} for {role}")
        original_prompt: str | None = None
        previous_result = ""

        async def worker(prompt: str, *, schema: dict[str, Any]) -> str:
            nonlocal original_prompt, previous_result
            if original_prompt is None:
                original_prompt = prompt
                request = prompt
            else:
                # The bridge's validation feedback expects the original request and answer.
                request = (
                    f"{original_prompt}\n\n=== Previous output ===\n{previous_result}"
                    f"\n\n=== Validation feedback ===\n{prompt}"
                )
            previous_result = await _complete(
                request,
                schema=schema,
                executable=executable,
                model=model_for_tier(model),
            )
            return previous_result

        return worker

    repo_root = Path(__file__).resolve().parents[4]
    with redirect_stdout(sys.stderr):
        result = asyncio.run(
            run_workflow_main(
                args=args,
                agent_fn=agent,
                log_fn=partial(print, file=sys.stderr, flush=True),
                phase_fn=partial(print, "[phase]", file=sys.stderr, flush=True),
                workspaces=(repo_root,),
                supports_image_generation=False,
                codex_model_for_tier=model_for_tier,
            )
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
