"""Antigravity run_workflow entrypoint for the local Linguary OpenAI bridge."""

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()
_this_file = globals().get("__file__")
if _this_file and Path(_this_file).is_file():
    _core_path = Path(_this_file).resolve().with_name("bridge_core.py")
else:
    _core_path = REPO_ROOT / ".agents/skills/linguary-subagent-run/scripts/bridge_core.py"

_spec = importlib.util.spec_from_file_location("linguary_subagent_bridge_core", _core_path)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Failed to load bridge_core from {_core_path}")
_bridge_core = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _bridge_core
_spec.loader.exec_module(_bridge_core)

await _bridge_core.run_workflow_main(
    args=args,
    agent_fn=agent,
    log_fn=log,
    phase_fn=phase,
    workspaces=WORKSPACES,
)
