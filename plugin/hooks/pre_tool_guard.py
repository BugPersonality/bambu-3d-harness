#!/usr/bin/env python3
"""Antigravity PreToolUse safety hook for 3d-harness.

Implements the strict camelCase stdin/stdout JSON contract from
``agy-customizations/docs/hooks.md``:
- Reads ``{"toolCall": {"name": ..., "args": {...}}, "cwd": ..., ...}`` on stdin.
- Emits ``{"decision": "allow" | "deny", "reason": "..."}`` on stdout.

Hard mechanical blocks:
1. Any file write/edit/delete/move/patch targeting a ``LOCKED`` iteration (resolved
   via ``harness.guards.lock_guard.check_path_lock`` with symlink, ``..`` traversal,
   relative-path vs ``payload.cwd`` / ``workspacePaths[0]`` / shell ``args.Cwd`` /
   cross-segment ``cd`` tracking, and corrupt-``state.json`` fail-closed defense).
2. Any raw shell command or wrapped/inline/heredoc/piped script attempting direct
   MQTT (``:8883``, ``mosquitto_pub``, ``mqtts://``), FTPS (``:990``, ``ftps://``),
   or direct ``BambuP2SLanAdapter`` hardware actuation bypassing ``3D Studio``.
3. Any file mutation, shell write, or inline script targeting
   ``~/.gemini/config/config.json``.

Fails safely on malformed/unexpected stdin JSON without crashing.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Final
from urllib.parse import unquote, urlparse

from harness.guards.lock_guard import check_path_lock

_PATH_ARG_KEYS: Final[tuple[str, ...]] = (
    "Path",
    "TargetFile",
    "AbsolutePath",
    "FilePath",
    "Directory",
    "TargetDirectory",
    "path",
    "file_path",
    "destination",
    "target_path",
    "old_path",
    "new_path",
    "src",
    "dst",
)

_CWD_ARG_KEYS: Final[tuple[str, ...]] = (
    "Cwd",
    "cwd",
    "WorkingDirectory",
    "working_directory",
    "workdir",
)

_FILE_MUTATION_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "write_file",
        "edit_file",
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
        "delete_file",
        "remove_file",
        "move_file",
        "rename_file",
        "apply_patch",
        "write",
        "edit",
        "multiedit",
    }
)

_DELETE_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "delete_file",
        "remove_file",
        "move_file",
        "rename_file",
    }
)

_SHELL_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "run_command",
        "execute_command",
        "shell_command",
        "bash",
        "shell",
    }
)

_SHELL_WRAPPERS: Final[frozenset[str]] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "fish",
    }
)

_DIRECT_NET_CLIENTS: Final[frozenset[str]] = frozenset(
    {
        "curl",
        "wget",
        "lftp",
        "ftp",
        "ncftp",
        "ncftpput",
        "wput",
        "nc",
        "ncat",
        "netcat",
        "socat",
        "openssl",
        "telnet",
    }
)

_SCRIPT_RUNNER_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?|node(?:js)?|ruby|perl)$",
    re.IGNORECASE,
)

_MUTATING_SHELL_CMDS: Final[frozenset[str]] = frozenset(
    {
        "rm",
        "unlink",
        "rmdir",
        "mv",
        "cp",
        "tee",
        "truncate",
        "touch",
        "ln",
        "chmod",
        "dd",
        "install",
        "rsync",
    }
)

_DELETE_SHELL_CMDS: Final[frozenset[str]] = frozenset({"rm", "unlink", "rmdir", "mv"})

_BENIGN_SEARCH_OR_TEST_CMDS: Final[frozenset[str]] = frozenset(
    {
        "rg",
        "grep",
        "egrep",
        "fgrep",
        "ag",
        "ack",
        "pytest",
        "ruff",
        "mypy",
        "git",
        "man",
        "which",
        "type",
        "cat",
        "head",
        "tail",
        "less",
        "more",
        "wc",
        "ls",
        "stat",
        "file",
        "diff",
    }
)

_WHOLE_CMD_PRINTER_FALLBACK_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bmosquitto_pub\b|:(?:8883|990)\b|\b(?:ftps|mqtts|mqtt)://|"
    r"\bBambuP2SLanAdapter\b|\bpaho\.mqtt\b|\bImplicitFTP_TLS\b)",
    re.IGNORECASE,
)

_PATCH_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"^\*\*\*\s+(?:Update File|Delete File|Add File|Move to):\s*(.+?)\s*$",
    re.MULTILINE,
)

_PRINTER_PROTO_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ftps|mqtts|mqtt)://", re.IGNORECASE
)

_PRINTER_PORT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?::|\s(?:-p|--port|-P)\s*=?\s*|\bport\s*=\s*)(?:8883|990)\b",
    re.IGNORECASE,
)

_HOST_PORT_SPACE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:\d{1,3}(?:\.\d{1,3}){3}|[A-Za-z0-9.-]+\.(?:local|lan)|localhost)\s+(?:8883|990)\b",
    re.IGNORECASE,
)

_SCRIPT_NET_OR_ADAPTER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:paho\.mqtt|ftplib|FTP_TLS|storbinary|mosquitto|8883|990|ftps://|mqtts://|"
    r"device/[^/\s'\"]+/request|ams_filament_drying|project_file|"
    r"BambuP2SLanAdapter|p2s_adapter|start_print|start_ams_drying|upload_file)",
    re.IGNORECASE,
)

_SCRIPT_ADAPTER_ACTUATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bBambuP2SLanAdapter\b|\bp2s_adapter\b|\bImplicitFTP_TLS\b|\bpaho\.mqtt\b|"
    r"\bmosquitto_pub\b|\bapp_start_print\b|\bapp_start_ams_drying\b|"
    r"\.\s*(?:start_print|start_ams_drying|upload_file)\s*\()",
    re.IGNORECASE,
)

_SCRIPT_FILE_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bopen\s*\([^)]*,\s*(?:mode\s*=\s*)?['\"][rbtuU]*[wax+][rbtuUwax+]*['\"]|"
    r"\.\s*open\s*\(\s*(?:mode\s*=\s*)?['\"][rbtuU]*[wax+][rbtuUwax+]*['\"]|"
    r"\bos\.open\s*\([^)]*(?:O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND|,\s*[12]\b)|"
    r"write_text\b|write_bytes\b|"
    r"writeFile(?:Sync)?\b|appendFile(?:Sync)?\b|\bunlink\b|\brmtree\b|\bshutil\.|"
    r"\bos\.(?:remove|unlink|rename|replace|rmdir|removedirs|truncate|chmod|symlink|link)\b|"
    r"\.\s*(?:rename|replace|touch|chmod|rmdir|symlink_to|hardlink_to)\s*\(|"
    r"\bfs\.(?:write|rm|unlink|rename|truncate|chmod|cp)\w*\b|"
    r"\bFile\.(?:write|delete|unlink|rename|open)\b|\btruncate\s*\()",
    re.IGNORECASE,
)

_SCRIPT_SUBPROCESS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bos\.(?:system|popen|exec\w*|spawn\w*)\b|\bsubprocess\.|\bchild_process\b|"
    r"\bexecSync\b|\bspawnSync\b|\bKernel\.system\b)",
    re.IGNORECASE,
)

_QUOTED_LITERAL_RE: Final[re.Pattern[str]] = re.compile(
    r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\""
)

_REDIR_TARGET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|[\s;&|)}])(?:\d?>>?|\d?>\||&>>?|\d?<>)\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s;&|<>]+))"
)

_HEREDOC_START_RE: Final[re.Pattern[str]] = re.compile(
    r"<<(-?)\s*(?:'([^']+)'|\"([^\"]+)\"|\\?([A-Za-z_][A-Za-z0-9_-]*))"
)

_MAX_SHELL_RECURSION: Final[int] = 6

_GEMINI_CONFIG_PATH: Final[Path] = Path(
    os.path.realpath(os.path.expanduser("~/.gemini/config/config.json"))
)


def _uri_or_path_to_str(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("file://"):
        parsed = urlparse(cleaned)
        return unquote(parsed.path)
    return cleaned


def _resolve_agent_cwd(payload: dict[str, Any]) -> str | None:
    """Resolve agent working directory from ``cwd`` with fallback to ``workspacePaths[0]``."""
    raw_cwd = payload.get("cwd")
    if isinstance(raw_cwd, str) and raw_cwd.strip():
        return _uri_or_path_to_str(raw_cwd)

    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for entry in ws_paths:
            if isinstance(entry, str) and entry.strip():
                return _uri_or_path_to_str(entry)
    return None


def _normalize_target_path(raw_path: str, agent_cwd: str | None) -> str:
    """Resolve relative ``raw_path`` against ``agent_cwd`` WITHOUT collapsing symlinks."""
    expanded = os.path.expanduser(_uri_or_path_to_str(raw_path))
    if os.path.isabs(expanded):
        return expanded
    if agent_cwd and agent_cwd.strip():
        return os.path.join(os.path.expanduser(agent_cwd.strip()), expanded)
    return expanded


def _is_gemini_config_json(path_str: str) -> bool:
    try:
        resolved = Path(os.path.realpath(path_str))
    except (OSError, ValueError):
        return False
    return resolved == _GEMINI_CONFIG_PATH


def _check_single_path(
    raw_path: str,
    *,
    agent_cwd: str | None,
    for_delete: bool,
) -> dict[str, str] | None:
    """Return a camelCase deny response if ``raw_path`` is forbidden, else ``None``."""
    if "\x00" in raw_path:
        return {
            "decision": "deny",
            "reason": "Blocked path containing NUL byte (fail-closed).",
        }
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    candidate = _normalize_target_path(cleaned, agent_cwd)
    if _is_gemini_config_json(candidate):
        return {
            "decision": "deny",
            "reason": (
                "Blocked direct modification of ~/.gemini/config/config.json "
                "(forbidden by Antigravity safety policy)."
            ),
        }

    lock_res = check_path_lock(candidate, for_delete=for_delete)
    if not lock_res.allowed:
        return {"decision": "deny", "reason": lock_res.reason}
    return None


def _split_shell_pipelines(command: str) -> list[list[str]]:
    """Split a shell command into sequential commands, each a list of ``|`` pipeline stages.

    Preserves heredoc bodies (``<<EOF ... EOF``), subshells ``(...)``, command
    substitutions ``$(...)`` / backticks, and brace groups ``{ ...; }`` inside their
    owning stage so multiline scripts and compound groups stay intact for unwrapping.
    """
    commands: list[list[str]] = []
    cur_pipeline: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    in_backtick = False
    escape = False
    paren_depth = 0
    brace_depth = 0
    pending_heredocs: list[tuple[str, bool]] = []
    idx = 0
    length = len(command)

    def _flush_stage() -> None:
        stage = "".join(buf).strip()
        if stage:
            cur_pipeline.append(stage)
        buf.clear()

    def _flush_pipeline() -> None:
        _flush_stage()
        if cur_pipeline:
            commands.append(list(cur_pipeline))
            cur_pipeline.clear()

    while idx < length:
        ch = command[idx]
        if escape:
            buf.append(ch)
            escape = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escape = True
            idx += 1
            continue
        if ch == "'" and not in_double and not in_backtick:
            in_single = not in_single
            buf.append(ch)
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            idx += 1
            continue
        if ch == "`" and not in_single:
            in_backtick = not in_backtick
            buf.append(ch)
            idx += 1
            continue

        if not in_single and not in_double and not in_backtick:
            if ch == "(":
                paren_depth += 1
                buf.append(ch)
                idx += 1
                continue
            if ch == ")" and paren_depth > 0:
                paren_depth -= 1
                buf.append(ch)
                idx += 1
                continue
            if ch == "{" and paren_depth == 0:
                # Command-position brace group: `{ cmd; }`
                next_ch = command[idx + 1] if idx + 1 < length else ""
                if (
                    (not "".join(buf).strip() or brace_depth > 0)
                    and (not next_ch or next_ch.isspace())
                ):
                    brace_depth += 1
                    buf.append(ch)
                    idx += 1
                    continue
            if ch == "}" and brace_depth > 0 and paren_depth == 0:
                prev_ch = buf[-1] if buf else ""
                if not prev_ch or prev_ch.isspace() or prev_ch == ";":
                    brace_depth -= 1
                    buf.append(ch)
                    idx += 1
                    continue

            if paren_depth == 0 and brace_depth == 0:
                # Detect heredoc operator `<<` or `<<-` (not herestring `<<<`)
                if ch == "<" and idx + 1 < length and command[idx + 1] == "<":
                    if idx + 2 < length and command[idx + 2] == "<":
                        buf.append("<<<")
                        idx += 3
                        continue
                    hd_match = _HEREDOC_START_RE.match(command, idx)
                    if hd_match:
                        strip_tabs = hd_match.group(1) == "-"
                        delim = (
                            hd_match.group(2)
                            or hd_match.group(3)
                            or hd_match.group(4)
                            or ""
                        )
                        if delim:
                            pending_heredocs.append((delim, strip_tabs))
                        buf.append(hd_match.group(0))
                        idx = hd_match.end()
                        continue

                if ch == "\n":
                    if pending_heredocs:
                        # Consume all pending heredoc bodies verbatim into current buffer
                        buf.append("\n")
                        idx += 1
                        for delim, strip_tabs in pending_heredocs:
                            while idx < length:
                                nl_pos = command.find("\n", idx)
                                if nl_pos == -1:
                                    line = command[idx:]
                                    idx = length
                                else:
                                    line = command[idx:nl_pos]
                                    idx = nl_pos + 1
                                buf.append(line)
                                if nl_pos != -1:
                                    buf.append("\n")
                                check_line = line.lstrip("\t") if strip_tabs else line
                                if check_line.rstrip("\r") == delim:
                                    break
                        pending_heredocs.clear()
                        _flush_pipeline()
                        continue
                    _flush_pipeline()
                    idx += 1
                    continue

                if ch == ";":
                    _flush_pipeline()
                    idx += 1
                    continue

                if ch in "&|" and idx + 1 < length and command[idx + 1] == ch:
                    _flush_pipeline()
                    idx += 2
                    continue

                # Distinguish `>|` (noclobber redirect) from pipe `|`
                if ch == "|" and (not buf or buf[-1] != ">"):
                    _flush_stage()
                    idx += 1
                    continue

        buf.append(ch)
        idx += 1

    _flush_pipeline()
    return commands


def _extract_command_substitutions(text: str) -> list[str]:
    """Extract inner commands from ``$(...)``, ``<(...)``, ``>(...)``, and backticks."""
    subs: list[str] = []
    in_single = False
    in_double = False
    escape = False
    idx = 0
    length = len(text)

    while idx < length:
        ch = text[idx]
        if escape:
            escape = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escape = True
            idx += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            idx += 1
            continue

        if not in_single:
            is_cmd_sub = ch == "$" and idx + 1 < length and text[idx + 1] == "("
            is_proc_sub = (
                not in_double
                and ch in "<>"
                and idx + 1 < length
                and text[idx + 1] == "("
            )
            if is_cmd_sub or is_proc_sub:
                start = idx + 2
                cur = start
                depth = 1
                sub_single = False
                sub_double = False
                sub_escape = False
                while cur < length and depth > 0:
                    c = text[cur]
                    if sub_escape:
                        sub_escape = False
                    elif c == "\\" and not sub_single:
                        sub_escape = True
                    elif c == "'" and not sub_double:
                        sub_single = not sub_single
                    elif c == '"' and not sub_single:
                        sub_double = not sub_double
                    elif not sub_single and not sub_double:
                        if c == "(":
                            depth += 1
                        elif c == ")":
                            depth -= 1
                            if depth == 0:
                                break
                    cur += 1
                inner = text[start:cur].strip()
                if inner:
                    subs.append(inner)
                idx = cur + 1 if cur < length else length
                continue

            if ch == "`":
                start = idx + 1
                cur = start
                bt_escape = False
                while cur < length:
                    c = text[cur]
                    if bt_escape:
                        bt_escape = False
                    elif c == "\\":
                        bt_escape = True
                    elif c == "`":
                        break
                    cur += 1
                inner = text[start:cur].strip()
                if inner:
                    subs.append(inner)
                idx = cur + 1 if cur < length else length
                continue

        idx += 1

    return subs


def _unwrap_grouped_stage(stage: str) -> str | None:
    """Unwrap outer subshell ``( ... )`` or brace group ``{ ...; }`` from a stage."""
    s = stage.strip()
    if not s:
        return None

    if s.startswith("("):
        depth = 0
        in_single = False
        in_double = False
        escape = False
        for i, c in enumerate(s):
            if escape:
                escape = False
                continue
            if c == "\\" and not in_single:
                escape = True
                continue
            if c == "'" and not in_double:
                in_single = not in_single
                continue
            if c == '"' and not in_single:
                in_double = not in_double
                continue
            if not in_single and not in_double:
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        inner = s[1:i].strip()
                        return inner or None
        inner = s[1:].rstrip(")").strip()
        return inner or None

    if s.startswith("{") and (len(s) == 1 or s[1].isspace()):
        depth = 0
        in_single = False
        in_double = False
        escape = False
        for i, c in enumerate(s):
            if escape:
                escape = False
                continue
            if c == "\\" and not in_single:
                escape = True
                continue
            if c == "'" and not in_double:
                in_single = not in_single
                continue
            if c == '"' and not in_single:
                in_double = not in_double
                continue
            if not in_single and not in_double:
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        inner = s[1:i].strip()
                        return inner or None
        inner = s[1:].rstrip("}").strip()
        return inner or None

    return None


def _tokenize_segment(segment: str) -> list[str]:
    """Tokenize the command header (first line for heredocs) via POSIX shlex."""
    header = segment.split("\n", 1)[0]
    try:
        return shlex.split(header, posix=True)
    except ValueError:
        return header.split()


def _extract_primary_cmd(tokens: list[str]) -> tuple[str, list[str]]:
    """Strip leading env assignments / ``env`` / ``sudo`` / ``exec`` wrappers."""
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tok):
            idx += 1
            continue
        base = os.path.basename(tok).lower()
        if base in {"env", "sudo", "exec", "command", "nohup", "time"}:
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                idx += 1
            continue
        return base, tokens[idx + 1 :]
    return "", []


def _unwrap_uv_run(
    cmd: str,
    rest: list[str],
    current_cwd: str | None,
) -> tuple[str, list[str], str | None]:
    """Unwrap ``uv [--directory DIR] run [flags] <cmd> ...`` and update effective CWD."""
    if cmd != "uv" or "run" not in rest:
        return cmd, rest, current_cwd

    run_idx = rest.index("run")
    effective_cwd = current_cwd

    # Inspect flags before `run` for `--directory` / `-C` / `--project`
    pre_idx = 0
    while pre_idx < run_idx:
        tok = rest[pre_idx]
        if tok in {"--directory", "-C", "--project"} and pre_idx + 1 < run_idx:
            effective_cwd = _normalize_target_path(rest[pre_idx + 1], effective_cwd)
            pre_idx += 2
            continue
        if tok.startswith("--directory="):
            effective_cwd = _normalize_target_path(tok.split("=", 1)[1], effective_cwd)
        pre_idx += 1

    after_run = rest[run_idx + 1 :]
    pos = 0
    value_flags = {"--python", "-p", "--directory", "-C", "--with", "--group", "--project"}
    while pos < len(after_run) and after_run[pos].startswith("-"):
        tok = after_run[pos]
        if tok == "--":
            pos += 1
            break
        if tok in value_flags and pos + 1 < len(after_run):
            if tok in {"--directory", "-C", "--project"}:
                effective_cwd = _normalize_target_path(after_run[pos + 1], effective_cwd)
            pos += 2
            continue
        if tok.startswith("--directory="):
            effective_cwd = _normalize_target_path(tok.split("=", 1)[1], effective_cwd)
        pos += 1

    if pos >= len(after_run):
        return cmd, rest, effective_cwd

    inner_cmd, inner_rest = _extract_primary_cmd(after_run[pos:])
    if not inner_cmd:
        return cmd, rest, effective_cwd
    return inner_cmd, inner_rest, effective_cwd


def _extract_shell_c_payload(rest: list[str]) -> str | None:
    """Extract inner command string from ``sh/bash/zsh -c <cmd>`` (incl. ``-lc``, ``-c"..."``)."""
    idx = 0
    while idx < len(rest):
        tok = rest[idx]
        if tok == "--":
            return None
        if not tok.startswith("-") or tok == "-":
            return None
        if tok == "-c":
            if idx + 1 < len(rest):
                next_idx = idx + 1
                if rest[next_idx] == "--" and next_idx + 1 < len(rest):
                    next_idx += 1
                return rest[next_idx]
            return None
        # Attached `-c<cmd>` (e.g., `sh -c"rm -rf ..."` -> shlex produces `-crm -rf ...`)
        if tok.startswith("-c") and len(tok) > 2:
            return tok[2:]
        # Combined short flags ending with `c` (e.g. `-ec`, `-lc`, `-xc`)
        if not tok.startswith("--") and len(tok) >= 2 and tok.endswith("c") and tok[1:].isalpha():
            if idx + 1 < len(rest):
                next_idx = idx + 1
                if rest[next_idx] == "--" and next_idx + 1 < len(rest):
                    next_idx += 1
                return rest[next_idx]
            return None
        if tok in {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"} and idx + 1 < len(rest):
            idx += 2
            continue
        idx += 1
    return None


def _extract_inline_script_text(
    rest: list[str],
    segment: str,
    upstream_pipe_text: str,
) -> str | None:
    """Extract inline/heredoc/piped code for script runners (``python*``, ``node``, ``ruby``)."""
    collected: list[str] = []

    idx = 0
    while idx < len(rest):
        tok = rest[idx]
        if tok == "--":
            break
        if tok in {"-c", "-e"}:
            if idx + 1 < len(rest):
                collected.append(rest[idx + 1])
            break
        if (tok.startswith("-c") or tok.startswith("-e")) and len(tok) > 2:
            collected.append(tok[2:])
            break
        if (
            not tok.startswith("--")
            and tok.startswith("-")
            and len(tok) >= 2
            and tok[-1] in {"c", "e"}
            and tok[1:].isalpha()
        ):
            if idx + 1 < len(rest):
                collected.append(rest[idx + 1])
            break
        idx += 1

    # Multiline heredoc body (`python3 <<EOF\n...\nEOF`) or herestring (`python3 <<< "..."`)
    if "\n" in segment:
        collected.append(segment.split("\n", 1)[1])
    elif "<<<" in segment:
        collected.append(segment.split("<<<", 1)[1])

    if upstream_pipe_text:
        collected.append(upstream_pipe_text)

    if not collected:
        return None
    return "\n".join(collected)


def _extract_script_path_candidates(script_text: str) -> list[str]:
    """Extract quoted string literals and path-like tokens from inline script code."""
    candidates: list[str] = []
    seen: set[str] = set()

    for match in _QUOTED_LITERAL_RE.finditer(script_text):
        lit = match.group(0)[1:-1]
        if lit and lit not in seen:
            seen.add(lit)
            candidates.append(lit)

    # Catch unquoted/template path references containing iterations/ or config.json
    for raw_match in re.finditer(
        r"(?:~|/|[A-Za-z0-9_.-]+/)[^\s'\"`(),;]+(?:iterations/[^\s'\"`(),;]+|config\.json)",
        script_text,
    ):
        val = raw_match.group(0)
        if val not in seen:
            seen.add(val)
            candidates.append(val)

    return candidates


def _check_script_runner_security(
    effective_cmd: str,
    script_text: str,
    *,
    effective_cwd: str | None,
    depth: int = 0,
) -> dict[str, str] | None:
    """Check inline/heredoc/piped script code for printer actuation OR locked-path writes."""
    # 1. Direct hardware adapter actuation OR MQTT (:8883) / FTPS (:990) bypass
    if _SCRIPT_ADAPTER_ACTUATION_RE.search(script_text):
        return {
            "decision": "deny",
            "reason": (
                f"Blocked inline {effective_cmd} script attempting direct printer adapter "
                "actuation bypassing 3D Studio."
            ),
        }

    if _SCRIPT_NET_OR_ADAPTER_RE.search(script_text):
        has_proto = bool(_PRINTER_PROTO_RE.search(script_text))
        has_port = bool(re.search(r"\b(?:8883|990)\b", script_text))
        has_net_ctx = bool(
            re.search(
                r"(?:paho\.mqtt|ftplib|FTP_TLS|socket|ssl|connect|publish|storbinary|"
                r"storlines|project_file|ams_filament_drying|/request|mosquitto|client|port)",
                script_text,
                re.IGNORECASE,
            )
        )
        has_lib_actuation = bool(
            re.search(r"(?:paho\.mqtt|ftplib|FTP_TLS|mosquitto)", script_text, re.IGNORECASE)
            and re.search(
                r"(?:connect|publish|storbinary|storlines|project_file|ams_filament_drying|"
                r"/request)",
                script_text,
                re.IGNORECASE,
            )
        )
        if has_proto or (has_port and has_net_ctx) or has_lib_actuation:
            return {
                "decision": "deny",
                "reason": (
                    f"Blocked inline {effective_cmd} script attempting direct MQTT :8883 / "
                    "FTPS :990 printer communication bypassing 3D Studio."
                ),
            }

    # 2. Inline script file writes/deletes targeting LOCKED iterations or config.json
    if _SCRIPT_FILE_MUTATION_RE.search(script_text):
        for candidate in _extract_script_path_candidates(script_text):
            deny = _check_single_path(candidate, agent_cwd=effective_cwd, for_delete=True)
            if deny is not None:
                return deny

    # 3. Inline script spawning shell commands (`os.system`, `subprocess.run`)
    if _SCRIPT_SUBPROCESS_RE.search(script_text):
        for lit in _extract_script_path_candidates(script_text):
            deny_sub = _evaluate_shell_command(lit, initial_cwd=effective_cwd, depth=depth + 1)
            if deny_sub is not None:
                return deny_sub
        # Also catch list-form subprocess.run(['rm', '-rf', 'iterations/v001'])
        joined_lits = " ".join(_extract_script_path_candidates(script_text))
        if joined_lits:
            deny_joined = _evaluate_shell_command(
                joined_lits, initial_cwd=effective_cwd, depth=depth + 1
            )
            if deny_joined is not None:
                return deny_joined

    return None


def _is_inplace_flag(cmd: str, rest: list[str]) -> bool:
    """Detect in-place edit flags for ``sed`` / ``perl`` / ``ruby`` (``-Ei``, ``--in-place``)."""
    for tok in rest:
        if tok == "--":
            break
        is_short_i = (
            tok.startswith("-")
            and not tok.startswith("--")
            and len(tok) >= 2
            and (tok.startswith("-i") or (tok[1:].isalpha() and "i" in tok[1:]))
        )
        if cmd == "sed":
            if tok == "--in-place" or tok.startswith("--in-place=") or is_short_i:
                return True
        elif cmd in {"perl", "ruby"} and is_short_i:
            return True
    return False


def _check_find_destructive(
    rest: list[str],
    *,
    effective_cwd: str | None,
    depth: int = 0,
) -> dict[str, str] | None:
    """Block ``find <path> -delete`` and destructive ``-exec`` on LOCKED paths."""
    destructive = False
    exec_payloads: list[str] = []
    idx = 0
    while idx < len(rest):
        tok = rest[idx]
        if tok == "-delete":
            destructive = True
        elif tok in {"-exec", "-execdir", "-ok", "-okdir"} and idx + 1 < len(rest):
            exec_tokens: list[str] = []
            cur = idx + 1
            while cur < len(rest) and rest[cur] not in {";", "+"}:
                exec_tokens.append(rest[cur])
                cur += 1
            if exec_tokens:
                exec_cmd = os.path.basename(exec_tokens[0]).lower()
                if (
                    exec_cmd in _MUTATING_SHELL_CMDS
                    or exec_cmd in _SHELL_WRAPPERS
                    or exec_cmd in _DIRECT_NET_CLIENTS
                    or exec_cmd in {"sed", "perl", "ruby", "mosquitto_pub"}
                    or _SCRIPT_RUNNER_RE.match(exec_cmd)
                ):
                    destructive = True
                exec_payloads.append(" ".join(shlex.quote(t) for t in exec_tokens))
            idx = cur + 1
            continue
        idx += 1

    # Always inspect -exec payloads (catches `find /tmp -exec cp {} <locked> \;` or mosquitto_pub)
    for exec_cmd_str in exec_payloads:
        deny_exec = _evaluate_shell_command(
            exec_cmd_str, initial_cwd=effective_cwd, depth=depth + 1
        )
        if deny_exec is not None:
            return deny_exec

    if not destructive:
        return None

    # Starting directories precede the first predicate (`-flag`, `!`, `(`, `,`),
    # skipping leading POSIX/BSD find options (`-H`, `-L`, `-P`, `-O*`, `-D opt`, `-f path`).
    start_paths: list[str] = []
    pos = 0
    while pos < len(rest):
        tok = rest[pos]
        if tok in {"-H", "-L", "-P", "-E", "-X", "-d", "-s", "-x"} or tok.startswith("-O"):
            pos += 1
            continue
        if tok == "-D" and pos + 1 < len(rest):
            pos += 2
            continue
        if tok == "-f" and pos + 1 < len(rest):
            start_paths.append(rest[pos + 1])
            pos += 2
            continue
        if tok.startswith("-") or tok in {"!", "(", ")", ","}:
            break
        start_paths.append(tok)
        pos += 1
    if not start_paths:
        start_paths = ["."]

    for target in start_paths:
        deny = _check_single_path(target, agent_cwd=effective_cwd, for_delete=True)
        if deny is not None:
            return deny
    return None


def _is_benign_python_tool(effective_cmd: str, effective_rest: list[str]) -> bool:
    """Return True for safe ``python -m pytest|ruff|mypy|...`` invocations."""
    if not effective_cmd or not _SCRIPT_RUNNER_RE.match(effective_cmd):
        return False
    if len(effective_rest) >= 2 and effective_rest[0] == "-m":
        mod = effective_rest[1].lower()
        return mod in {"pytest", "ruff", "mypy", "harness.validators.instruction_qa"}
    return False


_XARGS_VALUE_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "-a",
        "-d",
        "-E",
        "-e",
        "-I",
        "-J",
        "-L",
        "-l",
        "-n",
        "-P",
        "-R",
        "-S",
        "-s",
        "--arg-file",
        "--delimiter",
        "--eof",
        "--replace",
        "--max-lines",
        "--max-args",
        "--max-procs",
        "--max-chars",
    }
)


def _extract_xargs_target(rest: list[str]) -> tuple[str, list[str]]:
    """Skip xargs option flags (including those taking a value) and return ``(cmd, args)``."""
    idx = 0
    while idx < len(rest):
        tok = rest[idx]
        if tok == "--":
            idx += 1
            break
        if tok in _XARGS_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        break
    if idx >= len(rest):
        return "", []
    return _extract_primary_cmd(rest[idx:])


def _check_shell_printer_bypass(
    effective_cmd: str,
    effective_rest: list[str],
    segment: str,
) -> dict[str, str] | None:
    """Detect direct MQTT (:8883) or FTPS (:990) printer writes bypassing 3D Studio."""
    if not effective_cmd:
        return None

    # Unconditionally block mosquitto_pub (direct MQTT actuation bypass)
    if effective_cmd == "mosquitto_pub":
        return {
            "decision": "deny",
            "reason": (
                "Blocked direct MQTT publish via mosquitto_pub. Physical printer actuation "
                "must go exclusively through stage_print_job / stage_ams_dry and 3D Studio."
            ),
        }

    # Direct CLI network/FTPS/MQTT clients targeting ports 8883 / 990 or ftps:// / mqtts://
    if effective_cmd in _DIRECT_NET_CLIENTS:
        has_proto = bool(_PRINTER_PROTO_RE.search(segment))
        has_port = bool(
            _PRINTER_PORT_RE.search(segment) or _HOST_PORT_SPACE_RE.search(segment)
        )
        has_bare_port = any(tok in {"8883", "990"} for tok in effective_rest)
        if has_proto or has_port or (
            effective_cmd in {"nc", "ncat", "netcat", "telnet", "ftp", "lftp"} and has_bare_port
        ):
            return {
                "decision": "deny",
                "reason": (
                    f"Blocked raw printer network command ({effective_cmd}) targeting "
                    "MQTT :8883 / FTPS :990. Use stage_print_job / stage_ams_dry and 3D Studio."
                ),
            }

    # Whole-command fallback for printer protocols/ports/adapters on non-search/test commands
    if (
        effective_cmd not in _BENIGN_SEARCH_OR_TEST_CMDS
        and not _is_benign_python_tool(effective_cmd, effective_rest)
        and _WHOLE_CMD_PRINTER_FALLBACK_RE.search(segment)
    ):
        return {
            "decision": "deny",
            "reason": (
                f"Blocked command ({effective_cmd}) referencing direct printer MQTT :8883 / "
                "FTPS :990 / Bambu adapter bypassing 3D Studio."
            ),
        }

    return None


def _check_shell_locked_writes(
    effective_cmd: str,
    effective_rest: list[str],
    segment: str,
    *,
    effective_cwd: str | None,
    depth: int = 0,
) -> dict[str, str] | None:
    """Block destructive/mutating shell operations targeting LOCKED iterations or config.json."""
    # 1. Check shell output redirections (`>`, `>>`, `>|`, `&>`, `<>`) on the command header
    header_line = segment.split("\n", 1)[0]
    for match in _REDIR_TARGET_RE.finditer(header_line):
        target = match.group(1) or match.group(2) or match.group(3)
        if target and target not in {"/dev/null", "&1", "&2"}:
            deny = _check_single_path(target, agent_cwd=effective_cwd, for_delete=False)
            if deny is not None:
                return deny

    if not effective_cmd:
        return None

    # 2. Destructive `find` (`-delete` or `-exec rm|mv|...`)
    if effective_cmd == "find":
        return _check_find_destructive(
            effective_rest, effective_cwd=effective_cwd, depth=depth
        )

    # 3. Mutating shell commands and in-place `sed`/`perl`/`ruby` edits
    is_inplace = _is_inplace_flag(effective_cmd, effective_rest)
    if effective_cmd in _MUTATING_SHELL_CMDS or is_inplace:
        for_delete = effective_cmd in _DELETE_SHELL_CMDS
        if effective_cmd == "rsync" and any(
            t == "--delete" or t.startswith("--delete-") or t == "--remove-source-files"
            for t in effective_rest
        ):
            for_delete = True

        non_flag_args = [tok for tok in effective_rest if tok and not tok.startswith("-")]
        if effective_cmd == "cp" and len(non_flag_args) >= 2:
            targets_to_check = non_flag_args[-1:]
        elif effective_cmd == "rsync" and len(non_flag_args) >= 2:
            targets_to_check = (
                non_flag_args
                if "--remove-source-files" in effective_rest
                else non_flag_args[-1:]
            )
        else:
            targets_to_check = non_flag_args

        for tok in targets_to_check:
            if effective_cmd == "dd":
                if tok.startswith("of="):
                    tok = tok[3:]
                else:
                    continue
            deny = _check_single_path(tok, agent_cwd=effective_cwd, for_delete=for_delete)
            if deny is not None:
                return deny

    return None


def _update_tracked_cwd(
    cmd: str,
    rest: list[str],
    current_cwd: str | None,
    dir_stack: list[str],
) -> str | None:
    """Track ``cd`` / ``pushd`` / ``popd`` directory changes across shell segments."""
    if cmd == "popd":
        return dir_stack.pop() if dir_stack else current_cwd

    if cmd not in {"cd", "pushd"}:
        return current_cwd

    non_flags = [tok for tok in rest if tok != "--" and not (tok.startswith("-") and tok != "-")]
    if not non_flags:
        if cmd == "pushd" and current_cwd:
            dir_stack.append(current_cwd)
        return os.path.expanduser("~")

    dest = non_flags[0]
    if dest == "-":
        return dir_stack.pop() if dir_stack else current_cwd

    if current_cwd:
        dir_stack.append(current_cwd)
    return _normalize_target_path(dest, current_cwd)


def _evaluate_shell_command(
    command: str,
    *,
    initial_cwd: str | None,
    depth: int = 0,
) -> dict[str, str] | None:
    """Evaluate a shell command string with CWD tracking, pipelines, and shell unwrapping."""
    if "\x00" in command:
        return {
            "decision": "deny",
            "reason": "Blocked shell command containing NUL byte (fail-closed).",
        }
    if depth > _MAX_SHELL_RECURSION or not command.strip():
        return None

    current_cwd = initial_cwd
    dir_stack: list[str] = []

    for pipeline in _split_shell_pipelines(command):
        upstream_stages: list[str] = []
        for stage in pipeline:
            # 0a. Unwrap command/process substitutions (`$(...)`, backticks, `<(...)`, `>(...)`)
            for sub_cmd in _extract_command_substitutions(stage):
                deny_sub = _evaluate_shell_command(
                    sub_cmd, initial_cwd=current_cwd, depth=depth + 1
                )
                if deny_sub is not None:
                    return deny_sub

            # 0b. Recursively unwrap outer subshells `( ... )` and brace groups `{ ...; }`
            grouped_inner = _unwrap_grouped_stage(stage)
            if grouped_inner is not None:
                # Check any trailing redirection on the outer group first (e.g. `(echo x) > locked`)
                deny_grp_redir = _check_shell_locked_writes(
                    "", [], stage, effective_cwd=current_cwd, depth=depth
                )
                if deny_grp_redir is not None:
                    return deny_grp_redir
                deny_grp = _evaluate_shell_command(
                    grouped_inner, initial_cwd=current_cwd, depth=depth + 1
                )
                if deny_grp is not None:
                    return deny_grp
                upstream_stages.append(stage)
                continue

            tokens = _tokenize_segment(stage)
            raw_cmd, raw_rest = _extract_primary_cmd(tokens)
            effective_cmd, effective_rest, effective_cwd = _unwrap_uv_run(
                raw_cmd, raw_rest, current_cwd
            )
            upstream_text = "\n".join(upstream_stages)

            # 1. Direct network client / mosquitto_pub / whole-command printer fallback checks
            deny_net = _check_shell_printer_bypass(effective_cmd, effective_rest, stage)
            if deny_net is not None:
                return deny_net

            # 2. Shell redirections, find -delete, rm/mv/cp/rsync/dd/sed -i checks
            deny_lock = _check_shell_locked_writes(
                effective_cmd, effective_rest, stage, effective_cwd=effective_cwd, depth=depth
            )
            if deny_lock is not None:
                return deny_lock

            # 3. Recursive shell wrappers (`sh -c`, `bash -lc`, `zsh -c`, heredoc, piped `| sh`)
            if effective_cmd in _SHELL_WRAPPERS:
                inner_cmd = _extract_shell_c_payload(effective_rest)
                if inner_cmd:
                    deny_inner = _evaluate_shell_command(
                        inner_cmd, initial_cwd=effective_cwd, depth=depth + 1
                    )
                    if deny_inner is not None:
                        return deny_inner
                elif "\n" in stage:
                    deny_hd = _evaluate_shell_command(
                        stage.split("\n", 1)[1], initial_cwd=effective_cwd, depth=depth + 1
                    )
                    if deny_hd is not None:
                        return deny_hd
                elif upstream_stages:
                    # e.g., `echo "rm -rf iterations/v001" | sh`
                    for up_stage in upstream_stages:
                        for lit in _extract_script_path_candidates(up_stage):
                            deny_pipe = _evaluate_shell_command(
                                lit, initial_cwd=effective_cwd, depth=depth + 1
                            )
                            if deny_pipe is not None:
                                return deny_pipe
                        deny_up = _evaluate_shell_command(
                            up_stage, initial_cwd=effective_cwd, depth=depth + 1
                        )
                        if deny_up is not None:
                            return deny_up

            # 4. `eval <cmd>` unwrapping
            if effective_cmd == "eval" and effective_rest:
                deny_eval = _evaluate_shell_command(
                    " ".join(effective_rest), initial_cwd=effective_cwd, depth=depth + 1
                )
                if deny_eval is not None:
                    return deny_eval

            # 5. Inline / heredoc / piped script runners (`python3.12`, `node`, `ruby`, `perl`)
            if effective_cmd and _SCRIPT_RUNNER_RE.match(effective_cmd):
                script_text = _extract_inline_script_text(effective_rest, stage, upstream_text)
                if script_text:
                    deny_script = _check_script_runner_security(
                        effective_cmd, script_text, effective_cwd=effective_cwd, depth=depth
                    )
                    if deny_script is not None:
                        return deny_script

            # 6. Piped `xargs rm|mv|rsync|sh|...` using paths from upstream `find`/`echo`/`printf`
            if effective_cmd == "xargs":
                xargs_cmd, xargs_rest = _extract_xargs_target(effective_rest)
                if xargs_cmd:
                    # Evaluate the xargs target command itself (e.g. `xargs sh -c ...`, `xargs cp`)
                    xargs_cmd_str = " ".join(shlex.quote(t) for t in [xargs_cmd, *xargs_rest])
                    deny_xc = _evaluate_shell_command(
                        xargs_cmd_str, initial_cwd=effective_cwd, depth=depth + 1
                    )
                    if deny_xc is not None:
                        return deny_xc

                    is_xargs_mutator = (
                        xargs_cmd in _MUTATING_SHELL_CMDS
                        or xargs_cmd in _SHELL_WRAPPERS
                        or xargs_cmd in {"sed", "perl", "ruby"}
                        or bool(_SCRIPT_RUNNER_RE.match(xargs_cmd))
                    )
                    if is_xargs_mutator and upstream_stages:
                        for up_stage in upstream_stages:
                            up_tokens = _tokenize_segment(up_stage)
                            for tok in up_tokens[1:]:
                                if tok.startswith("-"):
                                    continue
                                deny_x = _check_single_path(
                                    tok, agent_cwd=effective_cwd, for_delete=True
                                )
                                if deny_x is not None:
                                    return deny_x
                            for cand in _extract_script_path_candidates(up_stage):
                                deny_xcand = _check_single_path(
                                    cand, agent_cwd=effective_cwd, for_delete=True
                                )
                                if deny_xcand is not None:
                                    return deny_xcand

            # 7. Track CWD updates (`cd`/`pushd`/`popd`) for non-piped commands
            if len(pipeline) == 1 and raw_cmd in {"cd", "pushd", "popd"}:
                current_cwd = _update_tracked_cwd(raw_cmd, raw_rest, current_cwd, dir_stack)

            upstream_stages.append(stage)

    return None


def evaluate_hook_payload(payload: Any) -> dict[str, str]:
    """Evaluate a parsed Antigravity ``PreToolUse`` payload -> camelCase decision dict."""
    if not isinstance(payload, dict):
        return {
            "decision": "allow",
            "reason": "Non-object hook payload ignored safely.",
        }

    agent_cwd = _resolve_agent_cwd(payload)

    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        tool_name = str(tool_call.get("name", "")).strip()
        tool_args = tool_call.get("args")
    else:
        # Defensive fallback for snake_case hook payloads
        tool_name = str(payload.get("tool_name", "")).strip()
        tool_args = payload.get("tool_input")

    if not isinstance(tool_args, dict):
        return {"decision": "allow", "reason": "No actionable tool arguments."}

    norm_tool = tool_name.lower()

    # 1. File mutation / delete / patch tools
    has_non_read_path_arg = (
        any(k in tool_args for k in _PATH_ARG_KEYS)
        and norm_tool not in _SHELL_TOOLS
        and norm_tool not in {"read_file", "view_file", "read"}
    )
    if norm_tool in _FILE_MUTATION_TOOLS or has_non_read_path_arg:
        for_delete = norm_tool in _DELETE_TOOLS
        for key in _PATH_ARG_KEYS:
            val = tool_args.get(key)
            if isinstance(val, str) and ("\x00" in val or val.strip()):
                deny = _check_single_path(val, agent_cwd=agent_cwd, for_delete=for_delete)
                if deny is not None:
                    return deny

        # Parse unified/apply_patch payloads if present
        for patch_key in ("patch", "Patch", "input", "diff"):
            patch_val = tool_args.get(patch_key)
            if isinstance(patch_val, str) and "*** " in patch_val:
                for path_match in _PATCH_PATH_RE.findall(patch_val):
                    deny = _check_single_path(
                        path_match,
                        agent_cwd=agent_cwd,
                        for_delete="Delete File" in patch_val,
                    )
                    if deny is not None:
                        return deny

    # 2. Shell execution tools
    if norm_tool in _SHELL_TOOLS:
        shell_cwd = agent_cwd
        for cwd_key in _CWD_ARG_KEYS:
            raw_arg_cwd = tool_args.get(cwd_key)
            if isinstance(raw_arg_cwd, str) and raw_arg_cwd.strip():
                shell_cwd = _normalize_target_path(raw_arg_cwd, agent_cwd)
                break

        cmd_str = ""
        for cmd_key in ("CommandLine", "command", "cmd", "script"):
            raw_cmd = tool_args.get(cmd_key)
            if isinstance(raw_cmd, str) and raw_cmd.strip():
                cmd_str = raw_cmd
                break

        if cmd_str:
            deny_shell = _evaluate_shell_command(cmd_str, initial_cwd=shell_cwd)
            if deny_shell is not None:
                return deny_shell

    return {"decision": "allow", "reason": "Safe operation permitted by 3d-harness guard."}


def main() -> int:
    raw_stdin = sys.stdin.read()
    if not raw_stdin.strip():
        result = {"decision": "allow", "reason": "Empty hook payload ignored safely."}
    else:
        try:
            payload = json.loads(raw_stdin)
        except json.JSONDecodeError:
            result = {
                "decision": "allow",
                "reason": "Malformed JSON hook payload ignored safely.",
            }
        else:
            try:
                result = evaluate_hook_payload(payload)
            except Exception as exc:  # pragma: no cover - defensive fail-closed fallback
                result = {
                    "decision": "deny",
                    "reason": (
                        f"Hook guard failed closed on unexpected error: {type(exc).__name__}"
                    ),
                }

    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
