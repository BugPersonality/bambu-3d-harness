"""Compact ``shlex``-based shell tripwire policy for ``PreToolUse``."""

from __future__ import annotations

import ast
import os
import re
from typing import Final

from harness.config import P2S_FTPS_PORT, P2S_MQTT_PORT
from harness.guards.pre_tool.path_policy import check_single_path, normalize_target_path
from harness.guards.pre_tool.shell_lexer import (
    extract_command_substitutions,
    extract_herestring_payload,
    extract_inline_script_text,
    extract_primary_cmd,
    extract_primary_cmd_with_cwd,
    extract_redirection_targets,
    extract_script_path_candidates,
    extract_shell_c_payload,
    extract_xargs_target,
    split_shell_pipelines,
    tokenize_segment,
    unwrap_grouped_stage,
)

_PORTS: Final[frozenset[str]] = frozenset({str(P2S_MQTT_PORT), str(P2S_FTPS_PORT)})
_PALT: Final[str] = f"{P2S_MQTT_PORT}|{P2S_FTPS_PORT}"
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
_NET_CLIENTS = frozenset(
    {"curl", "wget", "lftp", "ftp", "ncftp", "ncftpput", "nc", "ncat", "netcat", "socat", "openssl"}
)
_SCRIPT_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?|node(?:js)?|ruby|perl)$", re.I)
_PY_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?)$", re.I)
_MUTATORS = frozenset(
    {
        "rm", "unlink", "rmdir", "mv", "cp", "tee", "truncate", "touch", "ln", "chmod", "chown",
        "chflags", "dd", "rsync",
    }
)
_DELETERS = frozenset({"rm", "unlink", "rmdir", "mv"})
_BENIGN = frozenset(
    {
        "echo", "printf", "rg", "grep", "egrep", "fgrep", "ag", "ack", "pytest", "ruff", "mypy",
        "git", "man", "which", "type", "cat", "head", "tail", "less", "more", "wc", "ls", "stat",
    }
)
_UV_VAL = frozenset({"--extra", "--with", "--with-editable", "--python", "-p", "--group"})
_NET_PRINTER_RE = re.compile(
    rf"(?:\b(?:ftps|mqtts|mqtt)://|(?::|\s(?:-p|--port|-P)\s*=?\s*|\bport\s*=\s*)(?:{_PALT})\b|"
    rf"\b(?:\d{{1,3}}(?:\.\d{{1,3}}){{3}}|[A-Za-z0-9.-]+\.(?:local|lan)|localhost)\s+(?:{_PALT})\b)",
    re.I,
)
_WHOLE_PRINTER_RE = re.compile(
    rf"(?:\bmosquitto_pub\b|:(?:{_PALT})\b|\b(?:ftps|mqtts|mqtt)://|\bBambuP2SLanAdapter\b|"
    r"\bpaho\.mqtt\b|\bImplicitFTP_TLS\b|\bharness\.printer\.(?:lan_adapter|ftps)\b)",
    re.I,
)
_SCRIPT_PRINTER_RE = re.compile(
    r"(?:\bBambuP2SLanAdapter\b|\bp2s_adapter\b|\blan_adapter\b|\bImplicitFTP_TLS\b|"
    r"\bharness\.printer\.ftps\b|\bpaho\.mqtt\b|\bftplib\b|\bFTP_TLS\b|\bmosquitto_pub\b|"
    r"\.\s*(?:start_print|start_ams_drying|upload_plate|upload_file)\s*\(|"
    rf"(?:connect|socket|ftps://|mqtts://)[^\n]*\b(?:{_PALT})\b)",
    re.I,
)
_LINEAR_ARGS = r"[^()]*(?:\([^()]*\)[^()]*)*"
_SCRIPT_WRITE_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:\bopen\s*\({_LINEAR_ARGS},\s*(?:mode\s*=\s*)?['\"][rbtuU]{{0,2}}[wax+][rbtuUwax+]{{0,2}}['\"]|"
    r"\bopen\s*\(\s*mode\s*=\s*['\"][rbtuU]{0,2}[wax+][rbtuUwax+]{0,2}['\"]|"
    r"(?<!\bos)\.\s*open\s*\(\s*(?:mode\s*=\s*)?['\"][rbtuU]{0,2}[wax+][rbtuUwax+]{0,2}['\"]|"
    rf"\bos\.open\s*\({_LINEAR_ARGS}(?:O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND|,\s*[12]\b)|"
    r"\bwrite_text\b|\bwrite_bytes\b|\bwriteFile(?:Sync)?\b|\bappendFile(?:Sync)?\b|"
    r"\bshutil\.(?:copy\w*|unpack_archive)\b|\bos\.(?:truncate|chmod|symlink|link)\b|"
    r"\.\s*(?:touch|chmod|symlink_to)\s*\(|\bfs\.(?:write|truncate|chmod|cp|copy)\w*\b)",
    re.I,
)
_SCRIPT_DELETE_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\brmtree\b|\bshutil\.move\b|\bos\.(?:remove|unlink|rename|replace|rmdir|removedirs)\b|"
    r"\.\s*(?:rm|rmSync|rmdir|rmdirSync|unlink|unlinkSync|rename|renameSync|replace)\s*\(|"
    r"\bfs\.(?:rm|unlink|rename)\w*\b)",
    re.I,
)
_SCRIPT_SUBPROC_RE = re.compile(
    r"(?:\bos\.(?:system|popen|exec\w*|spawn\w*)\b|\bsubprocess\.|\bchild_process\b)", re.I
)
_MAX_SHELL_RECURSION: Final[int] = 6


def _deny(reason: str) -> dict[str, str]:
    return {"decision": "deny", "reason": reason}


def _unwrap_uv(cmd: str, rest: list[str], cwd: str | None) -> tuple[str, list[str], str | None]:
    if cmd != "uv" or not rest or rest[0] != "run":
        return cmd, rest, cwd
    i, eff = 1, cwd
    while i < len(rest):
        tok = rest[i]
        if tok == "--":
            i += 1
            break
        if tok in {"--directory", "-C", "--project"} and i + 1 < len(rest):
            eff, i = normalize_target_path(rest[i + 1], eff), i + 2
        elif tok.startswith(("--directory=", "--project=")):
            eff, i = normalize_target_path(tok.split("=", 1)[1], eff), i + 1
        elif tok in _UV_VAL and i + 1 < len(rest):
            i += 2
        elif tok.startswith("-"):
            i += 1
        else:
            c2, r2, ch = extract_primary_cmd_with_cwd(rest[i:])
            return c2, r2, normalize_target_path(ch, eff) if ch else eff
    return cmd, rest, eff


def _is_benign_py(cmd: str, rest: list[str]) -> bool:
    return (
        bool(_SCRIPT_RE.match(cmd))
        and len(rest) >= 2
        and rest[0] == "-m"
        and rest[1].lower() in {"pytest", "ruff", "mypy", "harness.validators.instruction_qa"}
    )


def _ast_path(node: ast.AST | None, env: dict[str, str], aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        lhs, rhs = _ast_path(node.left, env, aliases), _ast_path(node.right, env, aliases)
        return os.path.join(lhs, rhs) if lhs is not None and rhs is not None else None
    if isinstance(node, ast.Call):
        raw = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        fn = aliases.get(raw, raw).rsplit(".", 1)[-1]
        if fn in {"Path", "PurePath", "PosixPath", "join"}:
            pts = [_ast_path(a, env, aliases) for a in node.args]
            return os.path.join(*(p for p in pts if p is not None)) if pts and all(pts) else None
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"resolve", "expanduser"}:
            return _ast_path(node.func.value, env, aliases)
    return None


def _inspect_py_ast(script: str, cwd: str | None, depth: int) -> tuple[bool, dict[str, str] | None]:
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return False, None
    docs = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and n.body and isinstance(n.body[0], ast.Expr)
        and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str)
    }
    aliases: dict[str, str] = {}
    mod_aliases: dict[str, str] = {}
    env: dict[str, str] = {}
    tainted_ro, pvars = False, set[str]()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                mod_aliases[a.asname or a.name] = a.name
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                loc = a.asname or a.name
                aliases[loc] = f"{n.module or ''}.{a.name}"
                tainted_ro = tainted_ro or (loc == "O_RDONLY" and a.name != "O_RDONLY")
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    tainted_ro = tainted_ro or t.id == "O_RDONLY"
                    if (v := _ast_path(n.value, env, aliases)) is not None:
                        env[t.id] = v
                        if isinstance(n.value, (ast.Call, ast.BinOp)):
                            pvars.add(t.id)
    cands = [
        n.value for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
        and id(n) not in docs and "\n" not in n.value and len(n.value.encode()) <= 1024
    ] + list(env.values())

    def _chk(expr: ast.AST | None, fdel: bool) -> dict[str, str] | None:
        if (p := _ast_path(expr, env, aliases)) is not None:
            return check_single_path(p, agent_cwd=cwd, for_delete=fdel)
        for c in cands:
            if (d := check_single_path(c, agent_cwd=cwd, for_delete=fdel)):
                return d
        return check_single_path(cwd, agent_cwd=cwd, for_delete=True) if fdel and cwd else None

    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        attr = n.func if isinstance(n.func, ast.Attribute) else None
        raw = attr.attr if attr else (n.func.id if isinstance(n.func, ast.Name) else "")
        base = aliases.get(raw, raw).rsplit(".", 1)[-1]
        owner = attr.value.id if attr and isinstance(attr.value, ast.Name) else ""
        eff_owner = mod_aliases.get(owner, owner)
        qual = f"{eff_owner}.{raw}" if attr else aliases.get(raw, raw)
        if base in {"eval", "exec", "__import__", "import_module"}:
            if (d := _chk(None, True)):
                return True, d
        elif base in {"system", "popen", "run", "Popen", "call", "check_call", "check_output"}:
            a0 = n.args[0] if n.args else None
            sub = (
                a0.value if isinstance(a0, ast.Constant) and isinstance(a0.value, str) else (
                    " ".join(e.value for e in a0.elts if isinstance(e, ast.Constant)
                             and isinstance(e.value, str))
                    if isinstance(a0, (ast.List, ast.Tuple)) else ""
                )
            )
            if sub and (d := evaluate_shell_command(sub, initial_cwd=cwd, depth=depth + 1)):
                return True, d
            if not sub and (d := _chk(None, True)):
                return True, d
        elif base == "open":
            if qual in {"os.open", "posix.open"}:
                fl = (
                    n.args[1]
                    if len(n.args) > 1
                    else next((k.value for k in n.keywords if k.arg == "flags"), None)
                )
                pt = (
                    n.args[0]
                    if n.args
                    else next((k.value for k in n.keywords if k.arg == "path"), None)
                )
                ro = not tainted_ro and fl is not None and (
                    (isinstance(fl, ast.Attribute) and fl.attr == "O_RDONLY")
                    or (isinstance(fl, ast.Name) and fl.id == "O_RDONLY")
                    or (isinstance(fl, ast.Constant) and fl.value == 0)
                )
                if not ro and (d := _chk(pt, False)):
                    return True, d
            else:
                mode = next((k.value for k in n.keywords if k.arg == "mode"), None)
                if mode is None:
                    mode = n.args[0 if attr else 1] if len(n.args) > (0 if attr else 1) else None
                tgt = attr.value if attr else (n.args[0] if n.args else None)
                if (
                    isinstance(mode, ast.Constant)
                    and isinstance(mode.value, str)
                    and any(c in mode.value for c in "wax+")
                    and (d := _chk(tgt, False))
                ):
                    return True, d
        elif base in {"write_text", "write_bytes", "touch", "chmod", "truncate", "symlink_to"}:
            if (d := _chk(attr.value if attr else (n.args[0] if n.args else None), False)):
                return True, d
        elif base in {"rmtree", "remove", "unlink", "rmdir", "removedirs", "move", "rename"}:
            tgts = (
                [attr.value]
                if attr and eff_owner not in {"os", "shutil", "posix"}
                else list(n.args[:2])
            )
            for t in tgts:
                if (d := _chk(t, True)):
                    return True, d
        elif qual in {"os.replace", "posix.replace"}:
            tgts = [*n.args[:2], *(k.value for k in n.keywords if k.arg in {"src", "dst"})]
            for t in tgts:
                if (d := _chk(t, True)):
                    return True, d
        elif base == "replace" and attr and (
            owner in pvars or isinstance(attr.value, (ast.Call, ast.BinOp))
        ):
            tgts = [attr.value, *n.args[:1], *(k.value for k in n.keywords if k.arg == "target")]
            for t in tgts:
                if (d := _chk(t, True)):
                    return True, d
        elif base in {"copy", "copy2", "copyfile", "copytree", "unpack_archive"}:
            kname = "extract_dir" if base == "unpack_archive" else "dst"
            dst = n.args[1] if len(n.args) > 1 else next(
                (k.value for k in n.keywords if k.arg == kname), None
            )
            if base == "unpack_archive" and dst is None and cwd:
                if (d := check_single_path(cwd, agent_cwd=cwd, for_delete=False)):
                    return True, d
            elif (d := _chk(dst, False)):
                return True, d
    return True, None


def _check_paths(
    tokens: list[str], cwd: str | None, *, for_delete: bool, skip_flags: bool = True
) -> dict[str, str] | None:
    for tok in tokens:
        if skip_flags and tok.startswith("-"):
            continue
        if (d := check_single_path(tok, agent_cwd=cwd, for_delete=for_delete)):
            return d
    return None


def _piped_payloads(prev: str) -> list[str]:
    """Extract command/script text piped from an upstream ``echo``/``printf`` stage."""
    if not prev:
        return []
    toks = tokenize_segment(prev)
    cmd0 = toks[0].rsplit("/", 1)[-1] if toks else ""
    if cmd0 in {"echo", "printf"}:
        args = [t for t in toks[1:] if not (cmd0 == "echo" and t in {"-n", "-e", "-E"})]
        if cmd0 == "printf" and len(args) >= 2:
            it = iter(args[1:])
            fmt = re.sub(r"%[a-zA-Z]", lambda m: next(it, m.group(0)), args[0])
            joined = " ".join([fmt, *list(it)]).replace("\\n", "\n")
            return [joined, " ".join(args[1:]), *args[1:], prev]
        if args:
            return [" ".join(args).replace("\\n", "\n"), *args, prev]
    return [prev]


def _check_stage(
    cmd: str, rest: list[str], stage: str, prev: str, cwd: str | None, depth: int
) -> dict[str, str] | None:
    if cmd == "mosquitto_pub":
        return _deny("Blocked direct MQTT publish via mosquitto_pub (use 3D Studio).")
    if cmd in _NET_CLIENTS and (
        _NET_PRINTER_RE.search(stage)
        or (cmd in {"nc", "ncat", "netcat", "ftp", "lftp"} and any(t in _PORTS for t in rest))
    ):
        return _deny(
            f"Blocked raw printer network command ({cmd}) targeting "
            f"MQTT :{P2S_MQTT_PORT}/FTPS :{P2S_FTPS_PORT}."
        )
    if cmd not in _BENIGN and not _is_benign_py(cmd, rest) and _WHOLE_PRINTER_RE.search(stage):
        return _deny(f"Blocked command ({cmd}) referencing direct printer bypass.")
    redirs = extract_redirection_targets(stage)
    if (d := _check_paths(redirs, cwd, for_delete=False, skip_flags=False)):
        return d
    if cmd in _MUTATORS:
        args, i = list[str](), 0
        while i < len(rest):
            tok = rest[i]
            if cmd == "dd" and tok.startswith("of="):
                args.append(tok[3:])
            elif tok in {"-t", "--target-directory"} and i + 1 < len(rest):
                args.append(rest[i + 1])
                i += 1
            elif tok.startswith("--target-directory="):
                args.append(tok.split("=", 1)[1])
            elif not tok.startswith("-"):
                args.append(tok)
            i += 1
        if (d := _check_paths(args, cwd, for_delete=cmd in _DELETERS, skip_flags=False)):
            return d
    if (
        cmd in {"sed", "perl"}
        and any(
            t == "--in-place"
            or t.startswith("--in-place=")
            or (t.startswith("-") and not t.startswith("--") and "i" in t[1:])
            for t in rest
        )
        and (d := _check_paths(rest, cwd, for_delete=False))
    ):
        return d
    if cmd == "find":
        eidx = next((idx for idx, t in enumerate(rest) if t in {"-exec", "-execdir"}), None)
        emut = False
        if eidx is not None and eidx + 1 < len(rest):
            ecmd, erest = extract_primary_cmd(rest[eidx + 1 :])
            emut = ecmd in _MUTATORS or ecmd in _SHELLS or bool(_SCRIPT_RE.match(ecmd))
            clean = [t for t in erest if t not in {"{}", ";", "+"}]
            if (d := _check_paths(clean, cwd, for_delete=ecmd in _DELETERS)):
                return d
        if "-delete" in rest or emut:
            stop = next(
                (k for k, t in enumerate(rest) if t in {"-delete", "-exec", "-execdir"}),
                len(rest),
            )
            if (d := _check_paths(rest[:stop], cwd, for_delete=True)):
                return d
    if cmd in _SHELLS:
        for pl in (
            extract_shell_c_payload(rest),
            extract_herestring_payload(stage),
            stage.split("\n", 1)[1] if "\n" in stage else None,
            *_piped_payloads(prev),
        ):
            if pl and (d := evaluate_shell_command(pl, initial_cwd=cwd, depth=depth + 1)):
                return d
    elif _SCRIPT_RE.match(cmd) and not _is_benign_py(cmd, rest):
        scripts = [extract_inline_script_text(rest, stage, prev)]
        if prev and scripts[0] == prev:
            scripts = _piped_payloads(prev)
        for script in scripts:
            if script and _SCRIPT_PRINTER_RE.search(script):
                return _deny(f"Blocked inline {cmd} script referencing Bambu P2S printer bypass.")
            if script and _PY_RE.match(cmd):
                parsed, ast_deny = _inspect_py_ast(script, cwd, depth)
                if parsed:
                    if ast_deny is not None:
                        return ast_deny
                    continue
            is_del = bool(
                _SCRIPT_DELETE_MUTATION_RE.search(script) or _SCRIPT_SUBPROC_RE.search(script)
            )
            if script and (is_del or _SCRIPT_WRITE_MUTATION_RE.search(script)):
                cands = extract_script_path_candidates(script)
                if (d := _check_paths(cands, cwd, for_delete=is_del, skip_flags=False)):
                    return d
    elif cmd == "xargs":
        xcmd, xrest = extract_xargs_target(rest)
        xcmd, _, xcwd = _unwrap_uv(xcmd, xrest, cwd)
        if xcmd in _MUTATORS or xcmd in _SHELLS or _SCRIPT_RE.match(xcmd):
            hd = stage.split("\n", 1)[1] if "\n" in stage else ""
            for chunk in (prev, hd, extract_herestring_payload(stage) or ""):
                if not chunk:
                    continue
                toks = tokenize_segment(chunk)[1 if chunk == prev else 0 :]
                if (d := _check_paths(toks, xcwd, for_delete=True)):
                    return d
                cands = extract_script_path_candidates(chunk)
                if (d := _check_paths(cands, xcwd, for_delete=True, skip_flags=False)):
                    return d
    return None


def _eval_with_cwd(
    command: str, initial_cwd: str | None, depth: int
) -> tuple[dict[str, str] | None, str | None]:
    if "\x00" in command:
        return _deny("Blocked shell command containing NUL byte (fail-closed)."), initial_cwd
    if depth > _MAX_SHELL_RECURSION:
        return _deny(
            f"Blocked shell command exceeding max recursion depth ({_MAX_SHELL_RECURSION})."
        ), initial_cwd
    cwd = initial_cwd
    for pipeline in split_shell_pipelines(command):
        prev = ""
        for stage in pipeline:
            for sub in extract_command_substitutions(stage):
                if (d := evaluate_shell_command(sub, initial_cwd=cwd, depth=depth + 1)):
                    return d, cwd
            if (grouped := unwrap_grouped_stage(stage)) is not None:
                redirs = extract_redirection_targets(stage)
                if (d := _check_paths(redirs, cwd, for_delete=False, skip_flags=False)):
                    return d, cwd
                d_grp, grp_cwd = _eval_with_cwd(grouped, cwd, depth + 1)
                if d_grp is not None:
                    return d_grp, cwd
                if stage.lstrip().startswith("{"):
                    cwd = grp_cwd
                prev = stage
                continue
            raw_cmd, raw_rest, chdir = extract_primary_cmd_with_cwd(tokenize_segment(stage))
            eff_cwd = normalize_target_path(chdir, cwd) if chdir else cwd
            cmd, rest, eff_cwd = _unwrap_uv(raw_cmd, raw_rest, eff_cwd)
            if (d := _check_stage(cmd, rest, stage, prev, eff_cwd, depth)):
                return d, cwd
            if len(pipeline) == 1 and raw_cmd == "cd" and raw_rest and (
                tdir := next((t for t in raw_rest if not t.startswith("-")), "")
            ):
                cwd = normalize_target_path(tdir, cwd)
            prev = stage
    return None, cwd


def evaluate_shell_command(
    command: str, *, initial_cwd: str | None, depth: int = 0
) -> dict[str, str] | None:
    """Evaluate shell command for LOCKED/workshop/config mutations and printer bypasses."""
    deny, _ = _eval_with_cwd(command, initial_cwd, depth)
    return deny


__all__ = ["_SCRIPT_DELETE_MUTATION_RE", "_SCRIPT_WRITE_MUTATION_RE", "evaluate_shell_command"]
