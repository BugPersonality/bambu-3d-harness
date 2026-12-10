"""Lean ``shlex``-based shell tokenizer and extractors for ``PreToolUse``."""

from __future__ import annotations

import re
import shlex
from typing import Final

_ENV_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")
_CTRL: Final[frozenset[str]] = frozenset({"!", "then", "do", "else", "elif"})
_WRAPPERS: Final[dict[str, frozenset[str]]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "sudo": frozenset({"-u", "-g", "-C", "-p", "-h", "-r", "-t", "-U", "-T"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "timeout": frozenset({"-k", "-s", "--kill-after", "--signal"}),
    "command": frozenset(), "builtin": frozenset(), "exec": frozenset(),
    "nohup": frozenset(), "time": frozenset(),
}
_XARGS_VAL: Final[frozenset[str]] = frozenset(
    {"-I", "-i", "-L", "-l", "-n", "-P", "-s", "-d", "-E", "-e", "-a", "-R", "-S", "-J"}
)
_ANSI_MAP: Final[dict[str, str]] = {
    "a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f", "n": "\n",
    "r": "\r", "t": "\t", "v": "\v", "\\": "\\", "'": "'", '"': '"',
}
_ANSI_TOK = re.compile(r"""'[^']*'|"(?:\\.|[^"\\])*"|\$'((?:\\.|[^'\\])*)'""")
_ANSI_ESC = re.compile(r"\\(?:x([0-9a-fA-F]{1,2})|u([0-9a-fA-F]{1,4})|([0-7]{1,3})|(.))")
_HEREDOC = re.compile(r"(?<!<)<<(-?)\s*((?:\\.|'[^']*'|\"[^\"]*\"|[^\s;&|<>()])+)")
_SHELL_CHUNK = re.compile(
    r"""'[^']*'|"(?:\\.|[^"\\])*"|\$'(?:\\.|[^'\\])*'|\\.|&&|\|\||[;|&()\n{}]"""
)
_SUB_CHUNK = re.compile(r"""'[^']*'|\$'(?:\\.|[^'\\])*'|\\.|[$<>]\(|`""")
_OUT_OPS: Final[frozenset[str]] = frozenset({">", ">>", ">|", "&>", "&>>", "<>"})
_PATH_PATS = (
    re.compile(r"'[^'\r\n]*'|\"[^\"\r\n]*\""),
    re.compile(r"(?:~|/|[A-Za-z0-9_.-]+/)[^\s'\"`(),;\r\n]+(?:iterations/\S+|config\.json)"),
)


def decode_ansi_c_quotes(text: str) -> str:
    """Decode ANSI-C ``$'...'`` literals outside quotes into POSIX-safe quotes."""
    if "$'" not in text:
        return text

    def _u(m: re.Match[str]) -> str:
        if hx := (m.group(1) or m.group(2)):
            return chr(int(hx, 16))
        if m.group(3):
            return chr(int(m.group(3), 8) & 0xFF)
        return _ANSI_MAP.get(m.group(4), m.group(4))

    return _ANSI_TOK.sub(
        lambda m: (
            shlex.quote(_ANSI_ESC.sub(_u, m.group(1))) if m.group(1) is not None else m.group(0)
        ),
        text,
    )


def _strip_cont(text: str) -> str:
    return re.sub(r"'[^']*'|\\\r?\n", lambda m: m.group(0) if m.group(0)[0] == "'" else "", text)


def _lex(header: str, *, punct: str = "") -> list[str]:
    dec = decode_ansi_c_quotes(_strip_cont(header))
    try:
        lx = shlex.shlex(dec, posix=True, punctuation_chars=punct)
        lx.whitespace_split, lx.commenters = True, ""
        return list(lx)
    except ValueError:
        return dec.split()


def tokenize_segment(segment: str) -> list[str]:
    """Tokenize a shell stage header line via ``shlex`` (ignoring heredoc body lines)."""
    return _lex(segment.split("\n", 1)[0])


def split_shell_pipelines(command: str) -> list[list[str]]:
    """Split shell command into pipeline lists while preserving quotes, groups, and heredocs."""
    src = _strip_cont(command)
    pipes, lpipes, cur = list[list[str]](), list[list[str]](), list[str]()
    pos, start, depth = 0, 0, 0

    def _flush(end_idx: int, end_pipe: bool) -> None:
        if seg := src[start:end_idx].strip():
            cur.append(seg)
        if end_pipe and cur:
            lpipes.append(list(cur))
            cur.clear()

    while m := _SHELL_CHUNK.search(src, pos):
        tok, s, e = m.group(0), m.start(), m.end()
        pos = e
        if tok[0] in "'\"\\" or tok.startswith("$'"):
            continue
        if tok == "(" or (tok == "{" and (s == 0 or src[s - 1].isspace() or src[s - 1] in ";|&(")):
            depth += 1
        elif tok in ")}" and depth > 0:
            depth -= 1
        elif depth == 0:
            prev, nxt = (src[s - 1] if s > 0 else ""), (src[e] if e < len(src) else "")
            if tok in {";", "&&", "||"} or (tok == "&" and nxt != ">" and prev not in "><"):
                _flush(s, True)
                start = e
            elif tok == "|" and prev != ">":
                _flush(s, False)
                start = e
            elif tok == "\n":
                _flush(s, True)
                start = e
                for p in lpipes:
                    for si, st in enumerate(p):
                        for hm in _HEREDOC.finditer(st):
                            hs = hm.start()
                            if (hs > 0 and st[hs - 1] == "<") or st[hs : hs + 3] == "<<<":
                                continue
                            delim = (_lex(hm.group(2)) or [hm.group(2).strip("'\"")])[0]
                            body: list[str] = []
                            while pos < len(src):
                                nl = src.find("\n", pos)
                                ln = src[pos:] if nl == -1 else src[pos:nl]
                                pos = len(src) if nl == -1 else nl + 1
                                body.append(ln)
                                if (ln.lstrip("\t") if hm.group(1) == "-" else ln) == delim:
                                    break
                            p[si] += "\n" + "\n".join(body)
                            start = pos
                pipes.extend(lpipes)
                lpipes.clear()
    _flush(len(src), True)
    pipes.extend(lpipes)
    return pipes


def extract_command_substitutions(text: str) -> list[str]:
    """Extract ``$(...)``, ``<(...)``, ``>(...)``, and backtick substitutions outside quotes."""
    subs, pos = list[str](), 0
    while m := _SUB_CHUNK.search(text, pos):
        tok, pos = m.group(0), m.end()
        if tok in {"$(", "<(", ">("}:
            depth, j = 1, pos
            while j < len(text) and depth > 0:
                c = text[j]
                if c == "\\" and j + 1 < len(text):
                    j += 2
                elif c == "'":
                    j = (k + 1) if (k := text.find("'", j + 1)) != -1 else len(text)
                else:
                    depth += 1 if c == "(" else (-1 if c == ")" else 0)
                    j += 1
            if depth == 0 and (inner := text[pos : j - 1].strip()):
                subs.append(inner)
                pos = j
        elif tok == "`":
            j = pos
            while j < len(text) and text[j] != "`":
                j += 2 if text[j] == "\\" and j + 1 < len(text) else 1
            if j < len(text) and (inner := text[pos:j].strip()):
                subs.append(inner)
            pos = j + 1 if j < len(text) else len(text)
    return subs


def extract_redirection_targets(header_line: str) -> list[str]:
    """Extract output redirection file targets via ``shlex`` punctuation tokenization."""
    toks = _lex(header_line.split("\n", 1)[0], punct=";&|<>")
    return [
        toks[i + 1]
        for i, t in enumerate(toks[:-1])
        if t in _OUT_OPS
        and toks[i + 1] not in _OUT_OPS
        and toks[i + 1] != "/dev/null"
        and not toks[i + 1].startswith(("&", "(", "<", ">", ";", "|"))
    ]


def extract_herestring_payload(segment: str) -> str | None:
    """Return payload of ``<<<`` herestring on the stage header, if any."""
    toks = _lex(segment.split("\n", 1)[0], punct=";&|<>")
    return next((toks[i + 1] for i, t in enumerate(toks[:-1]) if t == "<<<"), None)


def unwrap_grouped_stage(stage: str) -> str | None:
    """Unwrap an outer ``(...)`` subshell or ``{ ...; }`` brace group."""
    s = stage.strip()
    if len(s) >= 2 and s[0] == "(":
        depth = 0
        for j, c in enumerate(s):
            if (depth := depth + (1 if c == "(" else (-1 if c == ")" else 0))) == 0:
                return s[1:j].strip() or None
    return s[1:-1].strip() or None if len(s) >= 2 and s[0] == "{" and s.endswith("}") else None


def extract_primary_cmd_with_cwd(tokens: list[str]) -> tuple[str, list[str], str | None]:
    """Strip shell keywords, env assignments, and prefix wrappers -> ``(cmd, args, chdir)``."""
    idx, chdir, toks = 0, None, list(tokens)
    while idx < len(toks):
        if toks[idx] in _CTRL or _ENV_RE.fullmatch(toks[idx]):
            idx += 1
            continue
        base = toks[idx].rsplit("/", 1)[-1]
        if base not in _WRAPPERS:
            return base, toks[idx + 1 :], chdir
        vflags, idx = _WRAPPERS[base], idx + 1
        while idx < len(toks):
            opt = toks[idx]
            if opt == "--":
                idx += 1
                break
            if base == "env" and opt in {"-S", "--split-string"} and idx + 1 < len(toks):
                toks, idx = toks[: idx + 2] + _lex(toks[idx + 1]) + toks[idx + 2 :], idx + 2
            elif base == "env" and opt.startswith(("-C=", "--chdir=")):
                chdir, idx = opt.split("=", 1)[1], idx + 1
            elif base == "env" and opt in {"-C", "--chdir"} and idx + 1 < len(toks):
                chdir, idx = toks[idx + 1], idx + 2
            elif opt in vflags and idx + 1 < len(toks):
                idx += 2
            elif opt.startswith("-") or (base == "env" and _ENV_RE.fullmatch(opt)) or (
                base == "timeout" and re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", opt)
            ):
                idx += 1
            else:
                break
    return "", [], chdir


def extract_primary_cmd(tokens: list[str]) -> tuple[str, list[str]]:
    """Strip shell keywords/wrappers and return ``(cmd, rest)``."""
    cmd, rest, _ = extract_primary_cmd_with_cwd(tokens)
    return cmd, rest


def extract_shell_c_payload(rest: list[str]) -> str | None:
    """Extract command payload passed to ``sh/bash/zsh -c`` (or ``-lc`` / ``-cPAYLOAD``)."""
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "--" or not tok.startswith("-"):
            return None
        if tok == "-o" and i + 1 < len(rest):
            i += 2
        elif not tok.startswith("--") and "c" in tok[1:]:
            if tail := tok[1:].split("c", 1)[1]:
                return tail
            if i + 1 >= len(rest):
                return None
            return rest[i + 2] if rest[i + 1] == "--" and i + 2 < len(rest) else rest[i + 1]
        else:
            i += 1
    return None


def extract_inline_script_text(rest: list[str], stage: str, prev_stage: str) -> str:
    """Extract inline script text from ``-c``/``-e``, heredoc, herestring, or piped stage."""
    for i, tok in enumerate(rest):
        if tok == "--":
            break
        if tok in {"-c", "-e"} and i + 1 < len(rest):
            return rest[i + 1]
        if len(tok) > 2 and tok[:2] in {"-c", "-e"}:
            return tok[2:]
    if "\n" in stage:
        return stage.split("\n", 1)[1]
    return hs if (hs := extract_herestring_payload(stage)) is not None else prev_stage


def extract_script_path_candidates(script_text: str) -> list[str]:
    """Extract plausible single-line path literals (<=1024 UTF-8 bytes) from inline scripts."""
    seen: dict[str, None] = {}
    for pat in _PATH_PATS:
        for m in pat.finditer(script_text):
            v = m.group(0)
            v = v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"" else v
            if v and "\n" not in v and "\r" not in v and len(v.encode()) <= 1024:
                seen.setdefault(v, None)
    return list(seen)


def extract_xargs_target(rest: list[str]) -> tuple[str, list[str]]:
    """Skip xargs option flags and return ``(target_cmd, target_args)``."""
    i = 0
    while i < len(rest):
        if rest[i] == "--":
            i += 1
            break
        if rest[i] in _XARGS_VAL:
            i += 2
        elif rest[i].startswith("-"):
            i += 1
        else:
            break
    return extract_primary_cmd(rest[i:]) if i < len(rest) else ("", [])


__all__ = [
    "decode_ansi_c_quotes", "extract_command_substitutions", "extract_herestring_payload",
    "extract_inline_script_text", "extract_primary_cmd", "extract_primary_cmd_with_cwd",
    "extract_redirection_targets", "extract_script_path_candidates", "extract_shell_c_payload",
    "extract_xargs_target", "split_shell_pipelines", "tokenize_segment", "unwrap_grouped_stage",
]
