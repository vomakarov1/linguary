"""Deterministic model replies for the synthetic bridge book."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any


def synthetic_book_reply(prompt: str, properties: dict[str, Any]) -> dict[str, Any]:
    aliases = list(dict.fromkeys(re.findall(r"(?m)^\[(b\d+)\](?:$| режим )", prompt)))
    assert aliases, prompt[:500]
    if "chapter_summary" in properties:
        return {
            "translation_instructions": "Сохранить нейтральное повествование.",
            "chapter_summary": "The scene continues.",
            "glossary_candidates": [], "context_facts": [],
            "scenes": [{
                "start_block_id": aliases[0], "end_block_id": aliases[-1],
                "summary": "Действие продолжается.", "location": None, "participants": [],
                "visual_facts": [], "visual_assumptions": [], "continues_previous_scene": False,
            }],
        }
    if "treatment_plan" in properties:
        result = {
            "treatment_plan": [
                {"source_block_id": alias, "treatment": "TRANSLATE", "segments": []}
                for alias in aliases
            ],
            "before_you_read": [], "difficulties": [],
        }
        if "reader_chapter_summary" in properties:
            result["reader_chapter_summary"] = "The story continued."
        return result
    assert "blocks" in properties
    block_props = properties["blocks"]["items"]["properties"]
    block_results = [
        {"source_block_id": alias, "treatment": "TRANSLATE", "segments": [],
         "translated_text": "Действие продолжается.", "glossary_hints": []}
        for alias in aliases
    ]
    return {
        "blocks": [{k: v for k, v in block.items() if k in block_props} for block in block_results],
        "language_notes": [],
        **({"fragment_assistances": []} if "fragment_assistances" in properties else {}),
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    prompt = sys.stdin.read()
    native = "--output-schema" in args
    if native:
        schema = json.loads(Path(args[args.index("--output-schema") + 1]).read_text())
    else:
        schema = json.JSONDecoder().raw_decode(prompt.split("=== REQUIRED JSON SCHEMA ===\n", 1)[1])[0]
    props = schema["properties"]
    model = args[args.index("--model") + 1] if "--model" in args else None
    with Path(os.environ["BRIDGE_FIXTURE_CALLS"]).open("a", encoding="utf-8") as log:
        log.write(json.dumps({"model": model, "properties": sorted(props), "native": native}) + "\n")
    if "blocks" in props:
        if native:
            provider = json.dumps({"error": {"code": "invalid_json_schema", "param": "text.format.schema"}})
            error = {"message": f"unexpected status 400 Bad Request: {provider}"}
            print(json.dumps({"type": "turn.failed", "error": error}))
            sys.exit(1)
        item = props["blocks"]["items"]
        if "$ref" in item:
            props["blocks"]["items"] = schema["$defs"][item["$ref"].rsplit("/", 1)[-1]]
    reply = {"result": {"greeting": "Привет"}} if "result" in props else synthetic_book_reply(prompt, props)
    Path(args[args.index("--output-last-message") + 1]).write_text(
        json.dumps(reply, ensure_ascii=False), encoding="utf-8",
    )
