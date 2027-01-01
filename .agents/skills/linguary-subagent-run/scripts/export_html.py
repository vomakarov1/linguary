"""Thin Python shim delegating static HTML export to `linguary.composition.system_facade`.

Imports `export_epub_to_html` directly from Linguary (preserving exact Python return dicts
and `ValueError` exceptions without subprocess overhead when running in the Linguary
environment), with a CLI fallback when invoked from a non-venv host interpreter.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SRC_DIR = _REPO_ROOT / "src"


def _cleanup_failed_linguary_imports(pre_modules: set[str]) -> None:
    for mod_name in list(sys.modules):
        if mod_name not in pre_modules and (
            mod_name == "linguary" or mod_name.startswith("linguary.")
        ):
            sys.modules.pop(mod_name, None)


def _import_core_export_epub_to_html() -> Any:
    if sys.version_info < (3, 15):
        return None
    pre_modules = set(sys.modules)
    try:
        from linguary.composition.system_facade import export_epub_to_html as core_fn

        return core_fn
    except (ImportError, SyntaxError, NameError):
        _cleanup_failed_linguary_imports(pre_modules)

    src_str = str(_SRC_DIR)
    added_to_path = False
    try:
        if _SRC_DIR.is_dir() and src_str not in sys.path:
            sys.path.insert(0, src_str)
            added_to_path = True
        from linguary.composition.system_facade import export_epub_to_html as core_fn

        return core_fn
    except (ImportError, SyntaxError, NameError):
        if added_to_path:
            with contextlib.suppress(ValueError):
                sys.path.remove(src_str)
        _cleanup_failed_linguary_imports(pre_modules)
        return None


_core_export_epub_to_html = _import_core_export_epub_to_html()


def _export_via_cli(epub_path: Path | str, output_dir: Path | str) -> dict[str, Any]:
    """Fallback CLI invocation for non-venv host interpreters (e.g. workflow runner)."""
    epub_file = Path(epub_path).expanduser().resolve()
    if not epub_file.is_file():
        raise FileNotFoundError(f"EPUB file not found: {epub_file}")
    resolved_output_dir = Path(output_dir).expanduser().resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LINGUARY_")}
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "linguary.cli",
        "export-html",
        str(epub_file),
        "--output-dir",
        str(resolved_output_dir),
        "--json",
    ]
    proc = subprocess.run(  # noqa: S603
        cmd,
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ValueError(detail or f"linguary export-html failed with exit code {proc.returncode}")
    parsed = json.loads(proc.stdout)
    if not isinstance(parsed, dict):
        raise ValueError(f"Unexpected JSON output from linguary export-html: {type(parsed).__name__}")
    return parsed


def export_epub_to_html(epub_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Export an EPUB 3 archive to a single self-contained static HTML file (`index.html`)."""
    if _core_export_epub_to_html is not None:
        return _core_export_epub_to_html(epub_path, output_dir)
    return _export_via_cli(epub_path, output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a Linguary EPUB 3 archive to static HTML.")
    parser.add_argument("--epub", required=True, type=Path, help="Input EPUB file path.")
    parser.add_argument("--output-dir", "-o", required=True, type=Path, help="Output directory.")
    args = parser.parse_args(argv)
    print(json.dumps(export_epub_to_html(args.epub, args.output_dir), ensure_ascii=False, indent=2))
    return 0


__all__ = ["export_epub_to_html", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
