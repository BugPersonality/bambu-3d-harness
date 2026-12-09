"""Modular Antigravity ``PreToolUse`` safety guard package.

Enforces:
1. Immutable ``LOCKED`` iteration protection via ``harness.guards.lock_guard``
2. Direct MQTT / FTPS / hardware-adapter actuation blocks bypassing ``3D Studio``
3. Protection of ``~/.gemini/config/config.json``
"""

from harness.guards.pre_tool.hook import evaluate_hook_payload, main
from harness.guards.pre_tool.path_policy import (
    check_single_path,
    evaluate_file_tool_args,
    is_gemini_config_json,
    is_protected_workshop_path,
    normalize_target_path,
    resolve_agent_cwd,
)
from harness.guards.pre_tool.shell_policy import evaluate_shell_command

__all__ = [
    "check_single_path",
    "evaluate_file_tool_args",
    "evaluate_hook_payload",
    "evaluate_shell_command",
    "is_gemini_config_json",
    "is_protected_workshop_path",
    "main",
    "normalize_target_path",
    "resolve_agent_cwd",
]
