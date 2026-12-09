"""Unified POSIX shell lexer and unwrapping helpers for ``PreToolUse`` safety checks.

Provides quote/escape/nesting-aware splitting for pipelines, heredocs, command/process
substitutions (``$(...)``, ``<(...)``, ``>(...)``, backticks), grouped stages
(``(...)``, ``{ ...; }``), ``sh -c`` payloads, inline script bodies, and ``xargs``.
"""

from __future__ import annotations

import os
import re
import shlex
from typing import Final

_HEREDOC_START_RE: Final[re.Pattern[str]] = re.compile(
    r"<<(-?)\s*(?:'([^']+)'|\"([^\"]+)\"|\\?([A-Za-z_][A-Za-z0-9_-]*))"
)

_QUOTED_LITERAL_RE: Final[re.Pattern[str]] = re.compile(
    r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\""
)

_ENV_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")

_COMMAND_PREFIX_WRAPPERS: Final[frozenset[str]] = frozenset(
    {"env", "sudo", "exec", "command", "nohup", "time"}
)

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


def _scan_balanced_group(
    text: str,
    start: int,
    open_ch: str,
    close_ch: str,
) -> tuple[str, int, bool]:
    """Scan from ``start`` (just after ``open_ch``) until matching ``close_ch``.

    Respects single quotes, double quotes, and backslash escapes outside single quotes.
    Returns ``(inner_text, end_index, matched)``.
    """
    length = len(text)
    cur = start
    depth = 1
    in_single = False
    in_double = False
    escape = False

    while cur < length and depth > 0:
        ch = text[cur]
        if escape:
            escape = False
        elif ch == "\\" and not in_single:
            escape = True
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start:cur], cur, True
        cur += 1

    return text[start:cur], cur, False


def split_shell_pipelines(command: str) -> list[list[str]]:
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
                if (not "".join(buf).strip() or brace_depth > 0) and (
                    not next_ch or next_ch.isspace()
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


def extract_command_substitutions(text: str) -> list[str]:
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
                raw_inner, end_pos, _matched = _scan_balanced_group(text, idx + 2, "(", ")")
                inner = raw_inner.strip()
                if inner:
                    subs.append(inner)
                idx = end_pos + 1 if end_pos < length else length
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


def unwrap_grouped_stage(stage: str) -> str | None:
    """Unwrap outer subshell ``( ... )`` or brace group ``{ ...; }`` from a stage."""
    s = stage.strip()
    if not s:
        return None

    if s.startswith("("):
        raw_inner, _end_pos, matched = _scan_balanced_group(s, 1, "(", ")")
        inner = raw_inner.strip() if matched else raw_inner.rstrip(")").strip()
        return inner or None

    if s.startswith("{") and (len(s) == 1 or s[1].isspace()):
        raw_inner, _end_pos, matched = _scan_balanced_group(s, 1, "{", "}")
        inner = raw_inner.strip() if matched else raw_inner.rstrip("}").strip()
        return inner or None

    return None


def tokenize_segment(segment: str) -> list[str]:
    """Tokenize the command header (first line for heredocs) via POSIX shlex."""
    header = segment.split("\n", 1)[0]
    try:
        return shlex.split(header, posix=True)
    except ValueError:
        return header.split()


def extract_primary_cmd(tokens: list[str]) -> tuple[str, list[str]]:
    """Strip leading env assignments / ``env`` / ``sudo`` / ``exec`` wrappers."""
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if _ENV_ASSIGN_RE.fullmatch(tok):
            idx += 1
            continue
        base = os.path.basename(tok).lower()
        if base in _COMMAND_PREFIX_WRAPPERS:
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                idx += 1
            continue
        return base, tokens[idx + 1 :]
    return "", []


def extract_shell_c_payload(rest: list[str]) -> str | None:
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


def extract_inline_script_text(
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


def extract_script_path_candidates(script_text: str) -> list[str]:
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


def extract_xargs_target(rest: list[str]) -> tuple[str, list[str]]:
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
    return extract_primary_cmd(rest[idx:])


__all__ = [
    "extract_command_substitutions",
    "extract_inline_script_text",
    "extract_primary_cmd",
    "extract_script_path_candidates",
    "extract_shell_c_payload",
    "extract_xargs_target",
    "split_shell_pipelines",
    "tokenize_segment",
    "unwrap_grouped_stage",
]
