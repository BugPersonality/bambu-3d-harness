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

_QUOTED_LITERAL_RE: Final[re.Pattern[str]] = re.compile(
    r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\""
)

_ENV_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")

_CONTROL_PREFIX_KEYWORDS: Final[frozenset[str]] = frozenset(
    {"!", "if", "then", "elif", "else", "do", "while", "until", "coproc"}
)

_COMMAND_PREFIX_WRAPPERS: Final[frozenset[str]] = frozenset(
    {
        "env",
        "sudo",
        "exec",
        "command",
        "nohup",
        "time",
        "nice",
        "ionice",
        "timeout",
        "stdbuf",
        "builtin",
        "caffeinate",
    }
)

_WRAPPER_VALUE_FLAGS: Final[dict[str, frozenset[str]]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string", "-P", "-a"}),
    "sudo": frozenset(
        {
            "-u",
            "--user",
            "-g",
            "--group",
            "-C",
            "--close-from",
            "-h",
            "--host",
            "-p",
            "--prompt",
            "-r",
            "--role",
            "-t",
            "--type",
            "-D",
            "--chdir",
        }
    ),
    "exec": frozenset({"-a"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "ionice": frozenset(
        {"-c", "--class", "-n", "--classdata", "-p", "--pid", "-P", "--pgid", "-u", "--uid"}
    ),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "stdbuf": frozenset({"-i", "--input", "-o", "--output", "-e", "--error"}),
    "caffeinate": frozenset({"-t", "-w"}),
}

_WRAPPER_CHDIR_FLAGS: Final[dict[str, frozenset[str]]] = {
    "env": frozenset({"-C", "--chdir"}),
    "sudo": frozenset({"-D", "--chdir"}),
}

_HEREDOC_META_CHARS: Final[frozenset[str]] = frozenset(" \t\r\n;&|<>()")
_REDIR_WORD_BREAK_CHARS: Final[frozenset[str]] = frozenset(" \t\r\n;&|<>()")

_ANSI_C_SIMPLE_ESCAPES: Final[dict[str, str]] = {
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "E": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    "'": "'",
    '"': '"',
    "?": "?",
}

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


def _decode_ansi_c_body(body: str) -> str:
    """Decode bash/zsh ANSI-C ``$'...'`` escape sequences into literal characters."""
    out: list[str] = []
    idx = 0
    length = len(body)
    while idx < length:
        ch = body[idx]
        if ch != "\\" or idx + 1 >= length:
            out.append(ch)
            idx += 1
            continue
        nxt = body[idx + 1]
        if nxt in _ANSI_C_SIMPLE_ESCAPES:
            out.append(_ANSI_C_SIMPLE_ESCAPES[nxt])
            idx += 2
            continue
        if nxt == "x":
            hex_digits = body[idx + 2 : idx + 4]
            hex_match = re.match(r"[0-9a-fA-F]{1,2}", hex_digits)
            if hex_match:
                out.append(chr(int(hex_match.group(0), 16)))
                idx += 2 + len(hex_match.group(0))
                continue
        if nxt in {"u", "U"}:
            width = 4 if nxt == "u" else 8
            hex_match = re.match(rf"[0-9a-fA-F]{{1,{width}}}", body[idx + 2 : idx + 2 + width])
            if hex_match:
                codepoint = int(hex_match.group(0), 16)
                if 0 <= codepoint <= 0x10FFFF:
                    out.append(chr(codepoint))
                    idx += 2 + len(hex_match.group(0))
                    continue
        if nxt in "01234567":
            oct_match = re.match(r"[0-7]{1,3}", body[idx + 1 : idx + 4])
            if oct_match:
                out.append(chr(int(oct_match.group(0), 8) & 0xFF))
                idx += 1 + len(oct_match.group(0))
                continue
        out.append("\\" + nxt)
        idx += 2
    return "".join(out)


def decode_ansi_c_quotes(text: str) -> str:
    """Rewrite unquoted bash/zsh ``$'...'`` literals into POSIX-quoted strings for ``shlex``."""
    out: list[str] = []
    in_single = False
    in_double = False
    escape = False
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if escape:
            out.append(ch)
            escape = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            out.append(ch)
            escape = True
            idx += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(ch)
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            out.append(ch)
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and ch == "$"
            and idx + 1 < length
            and text[idx + 1] == "'"
        ):
            cur = idx + 2
            body_chars: list[str] = []
            closed = False
            while cur < length:
                c = text[cur]
                if c == "\\" and cur + 1 < length:
                    body_chars.append(c)
                    body_chars.append(text[cur + 1])
                    cur += 2
                    continue
                if c == "'":
                    closed = True
                    cur += 1
                    break
                body_chars.append(c)
                cur += 1
            decoded = _decode_ansi_c_body("".join(body_chars))
            if closed:
                out.append(shlex.quote(decoded) if decoded else "''")
            else:
                out.append(text[idx:cur])
            idx = cur
            continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _parse_heredoc_spec(command: str, idx: int) -> tuple[str, bool, int] | None:
    """Parse ``<<[-] DELIM`` supporting numeric, quoted, and partially quoted delimiters."""
    length = len(command)
    if idx + 1 >= length or command[idx] != "<" or command[idx + 1] != "<":
        return None
    if idx + 2 < length and command[idx + 2] == "<":
        return None  # herestring `<<<`, not heredoc

    pos = idx + 2
    strip_tabs = False
    if pos < length and command[pos] == "-":
        strip_tabs = True
        pos += 1
    while pos < length and command[pos] in " \t":
        pos += 1
    if pos >= length or command[pos] in _HEREDOC_META_CHARS:
        return None

    delim_chars: list[str] = []
    while pos < length:
        c = command[pos]
        if c in _HEREDOC_META_CHARS:
            break
        if c == "\\" and pos + 1 < length:
            delim_chars.append(command[pos + 1])
            pos += 2
            continue
        if c == "'":
            pos += 1
            while pos < length and command[pos] != "'":
                delim_chars.append(command[pos])
                pos += 1
            if pos < length and command[pos] == "'":
                pos += 1
            continue
        if c == '"':
            pos += 1
            while pos < length and command[pos] != '"':
                if command[pos] == "\\" and pos + 1 < length:
                    delim_chars.append(command[pos + 1])
                    pos += 2
                else:
                    delim_chars.append(command[pos])
                    pos += 1
            if pos < length and command[pos] == '"':
                pos += 1
            continue
        if c == "$" and pos + 1 < length and command[pos + 1] == "'":
            pos += 2
            body: list[str] = []
            while pos < length:
                ac = command[pos]
                if ac == "\\" and pos + 1 < length:
                    body.append(ac)
                    body.append(command[pos + 1])
                    pos += 2
                    continue
                if ac == "'":
                    pos += 1
                    break
                body.append(ac)
                pos += 1
            delim_chars.append(_decode_ansi_c_body("".join(body)))
            continue
        delim_chars.append(c)
        pos += 1

    delim = "".join(delim_chars)
    if not delim:
        return None
    return delim, strip_tabs, pos


def _scan_balanced_group(
    text: str,
    start: int,
    open_ch: str,
    close_ch: str,
) -> tuple[str, int, bool]:
    """Scan from ``start`` (just after ``open_ch``) until matching ``close_ch``.

    Respects single quotes, double quotes, ANSI-C ``$'...'`` quotes, and backslash escapes.
    Returns ``(inner_text, end_index, matched)``.
    """
    length = len(text)
    cur = start
    depth = 1
    in_single = False
    in_double = False
    in_ansi_c = False
    escape = False

    while cur < length and depth > 0:
        ch = text[cur]
        if in_ansi_c:
            if ch == "\\" and cur + 1 < length:
                cur += 2
                continue
            if ch == "'":
                in_ansi_c = False
            cur += 1
            continue
        if escape:
            escape = False
        elif ch == "\\" and not in_single:
            escape = True
        elif (
            not in_single
            and not in_double
            and ch == "$"
            and cur + 1 < length
            and text[cur + 1] == "'"
        ):
            in_ansi_c = True
            cur += 2
            continue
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

    Handles POSIX line continuations (``\\`` + newline), ANSI-C ``$'...'`` quotes,
    single ``&`` background separators (distinguished from ``&>`` / ``2>&1``), heredoc
    bodies attached to their declaring stage even across pipes (``python3 <<EOF | cat``),
    subshells ``(...)``, command substitutions ``$(...)`` / backticks, and brace groups.
    """
    commands: list[list[str]] = []
    cur_pipeline: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    in_ansi_c = False
    in_backtick = False
    escape = False
    paren_depth = 0
    brace_depth = 0
    # Each entry: (delimiter, strip_tabs, owner_cmd_idx, owner_stage_idx)
    pending_heredocs: list[tuple[str, bool, int, int]] = []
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
        if in_ansi_c:
            if ch == "\\" and idx + 1 < length:
                buf.append(command[idx : idx + 2])
                idx += 2
                continue
            if ch == "'":
                in_ansi_c = False
            buf.append(ch)
            idx += 1
            continue
        if escape:
            buf.append(ch)
            escape = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            # POSIX line continuation: `\` followed immediately by newline is removed
            if idx + 1 < length and command[idx + 1] == "\n":
                idx += 2
                continue
            if idx + 2 < length and command[idx + 1] == "\r" and command[idx + 2] == "\n":
                idx += 3
                continue
            buf.append(ch)
            escape = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_backtick
            and ch == "$"
            and idx + 1 < length
            and command[idx + 1] == "'"
        ):
            in_ansi_c = True
            buf.append("$'")
            idx += 2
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
                    hd_spec = _parse_heredoc_spec(command, idx)
                    if hd_spec is not None:
                        delim, strip_tabs, end_idx = hd_spec
                        pending_heredocs.append(
                            (delim, strip_tabs, len(commands), len(cur_pipeline))
                        )
                        buf.append(command[idx:end_idx])
                        idx = end_idx
                        continue

                if ch == "\n":
                    if pending_heredocs:
                        _flush_pipeline()
                        idx += 1
                        for delim, strip_tabs, owner_cmd_idx, owner_stage_idx in pending_heredocs:
                            body_parts: list[str] = []
                            while idx < length:
                                nl_pos = command.find("\n", idx)
                                if nl_pos == -1:
                                    line = command[idx:]
                                    idx = length
                                else:
                                    line = command[idx:nl_pos]
                                    idx = nl_pos + 1
                                body_parts.append(line)
                                check_line = line.lstrip("\t") if strip_tabs else line
                                if check_line.rstrip("\r") == delim:
                                    break
                            body_text = "\n".join(body_parts)
                            if (
                                body_text
                                and 0 <= owner_cmd_idx < len(commands)
                                and 0 <= owner_stage_idx < len(commands[owner_cmd_idx])
                            ):
                                commands[owner_cmd_idx][owner_stage_idx] += "\n" + body_text
                        pending_heredocs.clear()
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

                # Standalone background separator `&` (exclude `&>`, `&>>`, `>&`, `<&`)
                if ch == "&":
                    next_ch = command[idx + 1] if idx + 1 < length else ""
                    prev_ch = buf[-1] if buf else ""
                    if next_ch != ">" and prev_ch not in {">", "<"}:
                        _flush_pipeline()
                        idx += 1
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
    in_ansi_c = False
    escape = False
    idx = 0
    length = len(text)

    while idx < length:
        ch = text[idx]
        if in_ansi_c:
            if ch == "\\" and idx + 1 < length:
                idx += 2
                continue
            if ch == "'":
                in_ansi_c = False
            idx += 1
            continue
        if escape:
            escape = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escape = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and ch == "$"
            and idx + 1 < length
            and text[idx + 1] == "'"
        ):
            in_ansi_c = True
            idx += 2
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


def _read_shell_word(text: str, start: int) -> tuple[str, int]:
    """Read one quote-aware shell word starting at ``start`` (preserving mixed/partial quotes)."""
    length = len(text)
    pos = start
    in_single = False
    in_double = False
    in_ansi_c = False
    escape = False
    while pos < length:
        ch = text[pos]
        if in_ansi_c:
            if ch == "\\" and pos + 1 < length:
                pos += 2
                continue
            if ch == "'":
                in_ansi_c = False
            pos += 1
            continue
        if escape:
            escape = False
            pos += 1
            continue
        if ch == "\\" and not in_single:
            escape = True
            pos += 1
            continue
        if (
            not in_single
            and not in_double
            and ch == "$"
            and pos + 1 < length
            and text[pos + 1] == "'"
        ):
            in_ansi_c = True
            pos += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            pos += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            pos += 1
            continue
        if not in_single and not in_double and ch in _REDIR_WORD_BREAK_CHARS:
            break
        pos += 1
    return text[start:pos], pos


def extract_redirection_targets(header_line: str) -> list[str]:
    """Extract unquoted output/rw redirection target paths (``>``, ``>>``, ``>|``, ``&>``, ``<>``).

    Quote-aware: ignores operators inside quotes and unquotes partially quoted targets
    such as ``>proj/iterations/'v001'/model.py`` or ``>$'v001'/model.py``.
    """
    targets: list[str] = []
    in_single = False
    in_double = False
    in_ansi_c = False
    escape = False
    idx = 0
    length = len(header_line)

    while idx < length:
        ch = header_line[idx]
        if in_ansi_c:
            if ch == "\\" and idx + 1 < length:
                idx += 2
                continue
            if ch == "'":
                in_ansi_c = False
            idx += 1
            continue
        if escape:
            escape = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escape = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and ch == "$"
            and idx + 1 < length
            and header_line[idx + 1] == "'"
        ):
            in_ansi_c = True
            idx += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            idx += 1
            continue

        if not in_single and not in_double:
            op_end: int | None = None
            if ch == "<":
                if idx + 1 < length and header_line[idx + 1] == ">":
                    op_end = idx + 2
                elif idx + 1 < length and header_line[idx + 1] == "<":
                    idx += 3 if (idx + 2 < length and header_line[idx + 2] == "<") else 2
                    continue
                elif idx + 1 < length and header_line[idx + 1] == "(":
                    idx += 2
                    continue
            elif ch == "&" and idx + 1 < length and header_line[idx + 1] == ">":
                op_end = idx + 3 if (idx + 2 < length and header_line[idx + 2] == ">") else idx + 2
            elif ch == ">":
                nxt = header_line[idx + 1] if idx + 1 < length else ""
                if nxt == "(":
                    # Process substitution `>(...)` handled separately
                    idx += 2
                    continue
                if nxt == "&":
                    # File-descriptor duplication `2>&1` / `>&-`
                    idx += 2
                    continue
                op_end = idx + 2 if nxt in {">", "|"} else idx + 1

            if op_end is not None:
                pos = op_end
                while pos < length and header_line[pos] in " \t":
                    pos += 1
                raw_word, word_end = _read_shell_word(header_line, pos)
                if raw_word:
                    parsed = tokenize_segment(raw_word)
                    target = parsed[0] if parsed else raw_word.strip("\"'")
                    if target and target not in {"/dev/null", "&1", "&2", "-"}:
                        targets.append(target)
                idx = word_end
                continue

        idx += 1

    return targets


def extract_herestring_payload(segment: str) -> str | None:
    """Extract and unquote the shell word following an unquoted ``<<<`` operator."""
    header = segment.split("\n", 1)[0]
    in_single = False
    in_double = False
    in_ansi_c = False
    escape = False
    idx = 0
    length = len(header)
    while idx < length:
        ch = header[idx]
        if in_ansi_c:
            if ch == "\\" and idx + 1 < length:
                idx += 2
                continue
            if ch == "'":
                in_ansi_c = False
            idx += 1
            continue
        if escape:
            escape = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escape = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and ch == "$"
            and idx + 1 < length
            and header[idx + 1] == "'"
        ):
            in_ansi_c = True
            idx += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            idx += 1
            continue
        if not in_single and not in_double and header[idx : idx + 3] == "<<<":
            pos = idx + 3
            while pos < length and header[pos] in " \t":
                pos += 1
            raw_word, _end = _read_shell_word(header, pos)
            if not raw_word:
                return None
            parsed = tokenize_segment(raw_word)
            return parsed[0] if parsed else raw_word
        idx += 1
    return None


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
    """Tokenize the command header (first line for heredocs) via POSIX shlex + ANSI-C decode."""
    header = decode_ansi_c_quotes(segment.split("\n", 1)[0])
    try:
        return shlex.split(header, posix=True)
    except ValueError:
        return header.split()


def extract_primary_cmd_with_cwd(
    tokens: list[str],
) -> tuple[str, list[str], str | None]:
    """Strip env assignments, control keywords (``!``, ``then``, ``do``), and prefix wrappers.

    Returns ``(cmd_basename, remaining_args, chdir_override)`` where ``chdir_override``
    captures ``env -C DIR`` / ``env --chdir=DIR`` / ``sudo -D DIR`` when present.
    """
    work = list(tokens)
    idx = 0
    chdir_override: str | None = None
    while idx < len(work):
        tok = work[idx]
        if tok in _CONTROL_PREFIX_KEYWORDS or _ENV_ASSIGN_RE.fullmatch(tok):
            idx += 1
            continue
        base = os.path.basename(tok).lower()
        if base in _COMMAND_PREFIX_WRAPPERS:
            val_flags = _WRAPPER_VALUE_FLAGS.get(base, frozenset())
            chdir_flags = _WRAPPER_CHDIR_FLAGS.get(base, frozenset())
            idx += 1
            while idx < len(work) and work[idx].startswith("-"):
                flag = work[idx]
                if flag == "--":
                    idx += 1
                    break
                if base == "env" and (flag == "-S" or flag.startswith("--split-string=")):
                    if flag == "-S":
                        if idx + 1 < len(work):
                            split_raw = work[idx + 1]
                            idx += 2
                        else:
                            idx += 1
                            break
                    else:
                        split_raw = flag.split("=", 1)[1]
                        idx += 1
                    spliced = tokenize_segment(split_raw)
                    work = [*work[:idx], *spliced, *work[idx:]]
                    continue
                if "=" in flag:
                    flag_name, flag_val = flag.split("=", 1)
                    if flag_name in chdir_flags and flag_val:
                        chdir_override = flag_val
                    idx += 1
                    continue
                if flag in val_flags and idx + 1 < len(work):
                    if flag in chdir_flags:
                        chdir_override = work[idx + 1]
                    idx += 2
                    continue
                idx += 1
            if base == "timeout" and idx < len(work):
                # `timeout [opts] DURATION COMMAND [ARGS...]`
                idx += 1
            continue
        return base, work[idx + 1 :], chdir_override
    return "", [], chdir_override


def extract_primary_cmd(tokens: list[str]) -> tuple[str, list[str]]:
    """Strip leading env assignments / keywords / ``env`` / ``sudo`` / ``exec`` wrappers."""
    cmd, rest, _chdir = extract_primary_cmd_with_cwd(tokens)
    return cmd, rest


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
    else:
        hs = extract_herestring_payload(segment)
        if hs:
            collected.append(hs)

    if upstream_pipe_text:
        collected.append(upstream_pipe_text)

    if not collected:
        return None
    return "\n".join(collected)


_MAX_SCRIPT_PATH_CANDIDATE_BYTES: Final[int] = 1024


def _is_plausible_script_path_candidate(value: str) -> bool:
    """Return True iff ``value`` is a single-line string <= 1024 UTF-8 bytes."""
    if not value or "\n" in value or "\r" in value:
        return False
    return len(value.encode("utf-8", errors="surrogatepass")) <= _MAX_SCRIPT_PATH_CANDIDATE_BYTES


def extract_script_path_candidates(script_text: str) -> list[str]:
    """Extract quoted string literals and path-like tokens from inline script code.

    Skips non-path strings containing newlines or exceeding 1024 UTF-8 bytes to avoid
    spurious ``ENAMETOOLONG`` probes on embedded multiline text or data blobs.
    """
    candidates: list[str] = []
    seen: set[str] = set()

    for match in _QUOTED_LITERAL_RE.finditer(script_text):
        lit = match.group(0)[1:-1]
        if _is_plausible_script_path_candidate(lit) and lit not in seen:
            seen.add(lit)
            candidates.append(lit)

    # Catch unquoted/template path references containing iterations/ or config.json
    for raw_match in re.finditer(
        r"(?:~|/|[A-Za-z0-9_.-]+/)[^\s'\"`(),;]+(?:iterations/[^\s'\"`(),;]+|config\.json)",
        script_text,
    ):
        val = raw_match.group(0)
        if _is_plausible_script_path_candidate(val) and val not in seen:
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
    "decode_ansi_c_quotes",
    "extract_command_substitutions",
    "extract_herestring_payload",
    "extract_inline_script_text",
    "extract_primary_cmd",
    "extract_primary_cmd_with_cwd",
    "extract_redirection_targets",
    "extract_script_path_candidates",
    "extract_shell_c_payload",
    "extract_xargs_target",
    "split_shell_pipelines",
    "tokenize_segment",
    "unwrap_grouped_stage",
]
