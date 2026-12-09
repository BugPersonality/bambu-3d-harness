"""Shell command safety policy for PreToolUse (printer bypass & LOCKED-write blocks)."""

from __future__ import annotations

import ast
import os
import re
import shlex
from pathlib import Path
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

_PRINTER_PORTS: Final[frozenset[str]] = frozenset({str(P2S_MQTT_PORT), str(P2S_FTPS_PORT)})
_PORTS_ALT: Final[str] = f"{P2S_MQTT_PORT}|{P2S_FTPS_PORT}"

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

_PYTHON_RUNNER_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?)$",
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
    rf"(?:\bmosquitto_pub\b|:(?:{_PORTS_ALT})\b|\b(?:ftps|mqtts|mqtt)://|"
    r"\bBambuP2SLanAdapter\b|\bpaho\.mqtt\b|\bImplicitFTP_TLS\b|"
    r"\bharness\.printer\.(?:lan_adapter|ftps)\b)",
    re.IGNORECASE,
)

_PRINTER_PROTO_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ftps|mqtts|mqtt)://", re.IGNORECASE
)

_PRINTER_PORT_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?::|\s(?:-p|--port|-P)\s*=?\s*|\bport\s*=\s*)(?:{_PORTS_ALT})\b",
    re.IGNORECASE,
)

_HOST_PORT_SPACE_RE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:\d{{1,3}}(?:\.\d{{1,3}}){{3}}|[A-Za-z0-9.-]+\.(?:local|lan)|localhost)\s+(?:{_PORTS_ALT})\b",
    re.IGNORECASE,
)

_PORT_WORD_RE: Final[re.Pattern[str]] = re.compile(rf"\b(?:{_PORTS_ALT})\b")

_SCRIPT_NET_OR_ADAPTER_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:paho\.mqtt|ftplib|FTP_TLS|storbinary|mosquitto|{_PORTS_ALT}|ftps://|mqtts://|"
    r"device/[^/\s'\"]+/request|ams_filament_drying|project_file|"
    r"BambuP2SLanAdapter|p2s_adapter|lan_adapter|harness\.printer\.ftps|"
    r"start_print|start_ams_drying|upload_plate|upload_file)",
    re.IGNORECASE,
)

_SCRIPT_ADAPTER_ACTUATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bBambuP2SLanAdapter\b|\bp2s_adapter\b|\blan_adapter\b|\bImplicitFTP_TLS\b|"
    r"\bharness\.printer\.ftps\b|\bpaho\.mqtt\b|"
    r"\bmosquitto_pub\b|\bapp_start_print\b|\bapp_start_ams_drying\b|"
    r"\.\s*(?:start_print|start_ams_drying|upload_plate|upload_file)\s*\()",
    re.IGNORECASE,
)

# Friedl's strictly linear unrolled balanced-argument pattern (zero O(2^N) ReDoS backtracking)
_LINEAR_BALANCED_ARGS: Final[str] = r"[^()]*(?:\([^()]*\)[^()]*)*"

_SCRIPT_WRITE_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:\bopen\s*\({_LINEAR_BALANCED_ARGS},\s*(?:mode\s*=\s*)?['\"][rbtuU]{{0,2}}[wax+][rbtuUwax+]{{0,2}}['\"]|"
    r"\bopen\s*\(\s*mode\s*=\s*['\"][rbtuU]{0,2}[wax+][rbtuUwax+]{0,2}['\"]|"
    r"(?<!\bos)\.\s*open\s*\(\s*(?:mode\s*=\s*)?['\"][rbtuU]{0,2}[wax+][rbtuUwax+]{0,2}['\"]|"
    rf"\bos\.open\s*\({_LINEAR_BALANCED_ARGS}(?:O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND|,\s*[12]\b)|"
    r"\bwrite_text\b|\bwrite_bytes\b|"
    r"\bwriteFile(?:Sync)?\b|\bappendFile(?:Sync)?\b|"
    r"\bshutil\.(?:copy\w*|make_archive|unpack_archive)\b|"
    r"\bos\.(?:truncate|chmod|symlink|link)\b|"
    r"\.\s*(?:touch|chmod|symlink_to|hardlink_to)\s*\(|"
    r"\bfs\.(?:write|truncate|chmod|cp|copy)\w*\b|"
    r"\bFile\.(?:write|open)\b|\btruncate\s*\()",
    re.IGNORECASE,
)

_SCRIPT_DELETE_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\brmtree\b|\bshutil\.move\b|"
    r"\bos\.(?:remove|unlink|rename|replace|rmdir|removedirs|renames)\b|"
    r"\b(?:unlink|rmdir|removedirs)\b|"
    r"\.\s*(?:rm|rmSync|rmdir|rmdirSync|unlink|unlinkSync|rename|renameSync|replace)\s*\(|"
    r"\bfs\.(?:rm|unlink|rename)\w*\b|"
    r"\bFile\.(?:delete|unlink|rename)\b)",
    re.IGNORECASE,
)

_SCRIPT_SUBPROCESS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bos\.(?:system|popen|exec\w*|spawn\w*)\b|\bsubprocess\.|\bchild_process\b|"
    r"\bexecSync\b|\bspawnSync\b|\bKernel\.system\b)",
    re.IGNORECASE,
)

_PY_WRITE_MODE_CHARS: Final[frozenset[str]] = frozenset({"w", "a", "x", "+"})
_PY_OPEN_FUNCS: Final[frozenset[str]] = frozenset(
    {"open", "builtins.open", "io.open", "io.FileIO", "_io.open", "_io.FileIO", "codecs.open"}
)
_PY_PATH_WRITE_METHODS: Final[frozenset[str]] = frozenset(
    {"write_text", "write_bytes", "touch", "chmod", "symlink_to", "hardlink_to"}
)
_PY_PATH_DELETE_METHODS: Final[frozenset[str]] = frozenset({"unlink", "rmdir"})
_PY_PATH_MOVE_METHODS: Final[frozenset[str]] = frozenset({"rename", "replace"})
_PY_OS_DELETE_FUNCS: Final[frozenset[str]] = frozenset(
    {"os.remove", "os.unlink", "os.rmdir", "os.removedirs", "shutil.rmtree"}
)
_PY_OS_MOVE_FUNCS: Final[frozenset[str]] = frozenset(
    {"os.rename", "os.replace", "os.renames", "shutil.move"}
)
_PY_OS_WRITE_FIRST_FUNCS: Final[frozenset[str]] = frozenset(
    {"os.truncate", "os.chmod", "shutil.make_archive"}
)
_PY_WRITE_SECOND_FUNCS: Final[frozenset[str]] = frozenset(
    {
        "os.symlink",
        "os.link",
        "shutil.copy",
        "shutil.copy2",
        "shutil.copyfile",
        "shutil.copytree",
        "shutil.copymode",
        "shutil.copystat",
    }
)
_PY_PATH_CONSTRUCTORS: Final[frozenset[str]] = frozenset(
    {
        "Path",
        "PurePath",
        "PosixPath",
        "PurePosixPath",
        "pathlib.Path",
        "pathlib.PurePath",
        "pathlib.PosixPath",
        "pathlib.PurePosixPath",
    }
)
_PY_PATH_PASSTHROUGH_FUNCS: Final[frozenset[str]] = frozenset(
    {
        "str",
        "os.fspath",
        "os.path.abspath",
        "os.path.realpath",
        "os.path.expanduser",
        "os.path.normpath",
    }
)
_PY_PATH_WRAPPER_METHODS: Final[frozenset[str]] = frozenset({"resolve", "expanduser", "absolute"})
_PY_STR_RETURNING_METHODS: Final[frozenset[str]] = frozenset(
    {
        "read_text",
        "strip",
        "lstrip",
        "rstrip",
        "lower",
        "upper",
        "replace",
        "format",
        "join",
        "decode",
        "splitlines",
    }
)
_PY_SENSITIVE_MODULES: Final[frozenset[str]] = frozenset(
    {
        "os",
        "posix",
        "shutil",
        "pathlib",
        "io",
        "_io",
        "codecs",
        "builtins",
        "subprocess",
        "importlib",
    }
)
_PY_DYNAMIC_EXEC_FUNCS: Final[frozenset[str]] = frozenset(
    {"eval", "exec", "builtins.eval", "builtins.exec"}
)
_PY_DYNAMIC_IMPORT_FUNCS: Final[frozenset[str]] = frozenset(
    {"__import__", "builtins.__import__", "importlib.import_module"}
)
_PY_SUBPROCESS_MODULES: Final[frozenset[str]] = frozenset({"os", "posix", "subprocess"})
_PY_SUBPROCESS_FUNCS: Final[frozenset[str]] = frozenset(
    {
        "os.system",
        "os.popen",
        "os.execl",
        "os.execle",
        "os.execlp",
        "os.execlpe",
        "os.execv",
        "os.execve",
        "os.execvp",
        "os.execvpe",
        "os.spawnl",
        "os.spawnle",
        "os.spawnlp",
        "os.spawnlpe",
        "os.spawnv",
        "os.spawnve",
        "os.spawnvp",
        "os.spawnvpe",
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
    }
)
_MAX_AST_PATH_BYTES: Final[int] = 1024

_MAX_SHELL_RECURSION: Final[int] = 6

_UV_VALUE_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "--python",
        "-p",
        "--directory",
        "-C",
        "--project",
        "--with",
        "-w",
        "--with-editable",
        "--with-requirements",
        "--group",
        "--only-group",
        "--no-group",
        "--extra",
        "--package",
        "--env-file",
        "--index-url",
        "-i",
        "--extra-index-url",
        "--default-index",
        "--index",
        "--find-links",
        "-f",
        "--cache-dir",
        "--config-file",
        "--color",
        "--link-mode",
        "--python-preference",
        "--resolution",
        "--prerelease",
        "--exclude-newer",
        "--script",
        "--gui-script",
    }
)
_UV_CWD_FLAGS: Final[frozenset[str]] = frozenset({"--directory", "-C", "--project"})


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

    # Inspect flags before `run` for `--directory` / `-C` / `--project` and global value flags
    pre_idx = 0
    while pre_idx < run_idx:
        tok = rest[pre_idx]
        if tok in _UV_VALUE_FLAGS and pre_idx + 1 < run_idx:
            if tok in _UV_CWD_FLAGS:
                effective_cwd = normalize_target_path(rest[pre_idx + 1], effective_cwd)
            pre_idx += 2
            continue
        if "=" in tok:
            flag_name, flag_val = tok.split("=", 1)
            if flag_name in _UV_CWD_FLAGS and flag_val:
                effective_cwd = normalize_target_path(flag_val, effective_cwd)
        pre_idx += 1

    after_run = rest[run_idx + 1 :]
    pos = 0
    while pos < len(after_run) and after_run[pos].startswith("-"):
        tok = after_run[pos]
        if tok == "--":
            pos += 1
            break
        if tok in {"-m", "--module"} and pos + 1 < len(after_run):
            return "python", ["-m", *after_run[pos + 1 :]], effective_cwd
        if tok in _UV_VALUE_FLAGS and pos + 1 < len(after_run):
            if tok in _UV_CWD_FLAGS:
                effective_cwd = normalize_target_path(after_run[pos + 1], effective_cwd)
            pos += 2
            continue
        if "=" in tok:
            flag_name, flag_val = tok.split("=", 1)
            if flag_name in _UV_CWD_FLAGS and flag_val:
                effective_cwd = normalize_target_path(flag_val, effective_cwd)
        pos += 1

    if pos >= len(after_run):
        return cmd, rest, effective_cwd

    inner_cmd, inner_rest, chdir_override = extract_primary_cmd_with_cwd(after_run[pos:])
    if chdir_override:
        effective_cwd = normalize_target_path(chdir_override, effective_cwd)
    if not inner_cmd:
        return cmd, rest, effective_cwd
    return inner_cmd, inner_rest, effective_cwd


def _collect_docstring_ids(tree: ast.AST) -> set[int]:
    """Return object IDs of docstring ``ast.Constant`` nodes across modules/defs/classes."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                ids.add(id(first.value))
    return ids


def _collect_import_aliases(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    """Collect ``(module_aliases, symbol_aliases)`` from ``import`` and ``from ... import``."""
    module_aliases: dict[str, str] = {}
    symbol_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    module_aliases[alias.asname] = alias.name
                elif "." not in alias.name:
                    module_aliases[alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                symbol_aliases[bound] = f"{node.module}.{alias.name}"
    return module_aliases, symbol_aliases


def _normalize_posix_module(name: str) -> str:
    if name == "posix" or name.startswith("posix."):
        return "os" + name[5:]
    return name


def _resolve_dotted_name(
    node: ast.expr,
    module_aliases: dict[str, str],
    symbol_aliases: dict[str, str],
) -> str | None:
    """Resolve an ``ast.Name``, ``ast.Attribute``, or ``__import__('mod')`` chain."""
    if isinstance(node, ast.Name):
        resolved = symbol_aliases.get(node.id) or module_aliases.get(node.id) or node.id
        return _normalize_posix_module(resolved)
    if isinstance(node, ast.Attribute):
        base = _resolve_dotted_name(node.value, module_aliases, symbol_aliases)
        if base is not None:
            return f"{base}.{node.attr}"
    if isinstance(node, ast.Call):
        callee = _resolve_dotted_name(node.func, module_aliases, symbol_aliases)
        if callee in _PY_DYNAMIC_IMPORT_FUNCS:
            mod_arg = _get_call_arg(node, 0, ("name",))
            if isinstance(mod_arg, ast.Constant) and isinstance(mod_arg.value, str):
                return _normalize_posix_module(mod_arg.value)
    return None


def _is_plausible_ast_path(value: str) -> bool:
    if not value or "\n" in value or "\r" in value:
        return False
    return len(value.encode("utf-8", errors="surrogatepass")) <= _MAX_AST_PATH_BYTES


def _collect_non_docstring_path_candidates(tree: ast.AST, docstring_ids: set[int]) -> list[str]:
    """Extract plausible single-line path strings from AST constants, skipping docstrings."""
    candidates: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_ids
            and _is_plausible_ast_path(node.value)
            and node.value not in seen
        ):
            seen.add(node.value)
            candidates.append(node.value)
    return candidates


def _resolve_path_expr(
    expr: ast.expr,
    env: dict[str, set[str]],
    module_aliases: dict[str, str],
    symbol_aliases: dict[str, str],
    tainted_vars: set[str] | None = None,
) -> tuple[list[str], bool]:
    """Statically resolve simple Python path expressions -> ``(paths, is_exact)``."""
    tainted = tainted_vars or set()
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value], True
    if isinstance(expr, ast.Name):
        vals = sorted(env.get(expr.id, ()))
        return vals, bool(vals) and (expr.id not in tainted)
    if isinstance(expr, ast.BinOp):
        left, l_exact = _resolve_path_expr(expr.left, env, module_aliases, symbol_aliases, tainted)
        right, r_exact = _resolve_path_expr(
            expr.right, env, module_aliases, symbol_aliases, tainted
        )
        if not left or not right:
            return [*left, *right], False
        if isinstance(expr.op, ast.Div):
            return [os.path.join(lv, rv) for lv in left[:4] for rv in right[:4]], (
                l_exact and r_exact
            )
        if isinstance(expr.op, ast.Add):
            return [lv + rv for lv in left[:4] for rv in right[:4]], (l_exact and r_exact)
        return [], False
    if isinstance(expr, ast.JoinedStr):
        acc: list[str] = [""]
        exact = True
        for part in expr.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                acc = [prefix + part.value for prefix in acc]
            elif isinstance(part, ast.FormattedValue):
                resolved, p_exact = _resolve_path_expr(
                    part.value, env, module_aliases, symbol_aliases, tainted
                )
                if not resolved:
                    return [], False
                exact = exact and p_exact
                acc = [prefix + rv for prefix in acc[:4] for rv in resolved[:4]]
            else:
                return [], False
        return acc, exact
    if isinstance(expr, ast.Attribute) and expr.attr == "parent":
        base, b_exact = _resolve_path_expr(expr.value, env, module_aliases, symbol_aliases, tainted)
        if not base:
            return [], False
        return [str(Path(b).parent) for b in base], b_exact
    if isinstance(expr, ast.Call):
        call_name = _resolve_dotted_name(expr.func, module_aliases, symbol_aliases)
        if call_name in _PY_PATH_CONSTRUCTORS or call_name == "os.path.join":
            if not expr.args:
                return (["."], True) if call_name in _PY_PATH_CONSTRUCTORS else ([], False)
            acc_parts: list[list[str]] = []
            exact = True
            for arg in expr.args:
                resolved, a_exact = _resolve_path_expr(
                    arg, env, module_aliases, symbol_aliases, tainted
                )
                if not resolved:
                    return [], False
                exact = exact and a_exact
                acc_parts.append(resolved[:4])
            combos: list[str] = list(acc_parts[0])
            for next_part in acc_parts[1:]:
                combos = [os.path.join(c, n) for c in combos[:4] for n in next_part[:4]]
            return combos, exact
        if call_name in _PY_PATH_PASSTHROUGH_FUNCS and expr.args:
            return _resolve_path_expr(expr.args[0], env, module_aliases, symbol_aliases, tainted)
        if isinstance(expr.func, ast.Attribute):
            attr = expr.func.attr
            if attr in _PY_PATH_WRAPPER_METHODS:
                return _resolve_path_expr(
                    expr.func.value, env, module_aliases, symbol_aliases, tainted
                )
            if attr == "joinpath":
                base, exact = _resolve_path_expr(
                    expr.func.value, env, module_aliases, symbol_aliases, tainted
                )
                if not base:
                    return [], False
                combos = list(base[:4])
                for arg in expr.args:
                    resolved, a_exact = _resolve_path_expr(
                        arg, env, module_aliases, symbol_aliases, tainted
                    )
                    if not resolved:
                        return [], False
                    exact = exact and a_exact
                    combos = [os.path.join(c, n) for c in combos[:4] for n in resolved[:4]]
                return combos, exact
            if attr in {"with_name", "with_suffix"} and len(expr.args) == 1:
                base, b_exact = _resolve_path_expr(
                    expr.func.value, env, module_aliases, symbol_aliases, tainted
                )
                arg_vals, a_exact = _resolve_path_expr(
                    expr.args[0], env, module_aliases, symbol_aliases, tainted
                )
                if not base or not arg_vals:
                    return [], False
                out: list[str] = []
                for b in base[:4]:
                    for a in arg_vals[:4]:
                        try:
                            updated = (
                                Path(b).with_name(a)
                                if attr == "with_name"
                                else Path(b).with_suffix(a)
                            )
                            out.append(str(updated))
                        except ValueError:
                            return [], False
                return out, b_exact and a_exact
    return [], False


def _is_known_string_expr(expr: ast.expr, str_vars: set[str]) -> bool:
    """Return True when ``expr`` is statically a ``str`` (never a ``pathlib.Path``)."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return True
    if isinstance(expr, ast.JoinedStr):
        return True
    if isinstance(expr, ast.Name) and expr.id in str_vars:
        return True
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id == "str":
            return True
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in _PY_STR_RETURNING_METHODS:
            return True
    return False


def _build_python_path_env(
    tree: ast.AST,
    module_aliases: dict[str, str],
    symbol_aliases: dict[str, str],
) -> tuple[dict[str, set[str]], set[str], set[str], set[str]]:
    """Build 2-pass static path bindings, tainted vars, known-``str`` vars, and assigned names."""
    env: dict[str, set[str]] = {}
    str_vars: set[str] = set()
    non_str_vars: set[str] = set()
    assignments: list[tuple[str, ast.expr]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments.append((target.id, node.value))
        elif (
            isinstance(node, (ast.AnnAssign, ast.NamedExpr))
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            assignments.append((node.target.id, node.value))

    for _ in range(2):
        for var_name, val_expr in assignments:
            resolved, _exact = _resolve_path_expr(val_expr, env, module_aliases, symbol_aliases)
            if resolved:
                env.setdefault(var_name, set()).update(resolved)
            if _is_known_string_expr(val_expr, str_vars):
                str_vars.add(var_name)
            else:
                non_str_vars.add(var_name)

    # Mark variables that ever received an unresolved/dynamic value so we retain their known
    # paths AND also check fallback_candidates when they reach a mutating call.
    tainted_vars: set[str] = set()
    assigned_names: set[str] = set()
    for var_name, val_expr in assignments:
        assigned_names.add(var_name)
        _resolved, exact = _resolve_path_expr(val_expr, env, module_aliases, symbol_aliases)
        if not exact:
            tainted_vars.add(var_name)

    return env, tainted_vars, str_vars - non_str_vars, assigned_names


def _get_call_arg(
    call: ast.Call,
    pos_index: int,
    kw_names: tuple[str, ...] = (),
) -> ast.expr | None:
    if pos_index < len(call.args):
        return call.args[pos_index]
    for kw in call.keywords:
        if kw.arg in kw_names:
            return kw.value
    return None


def _is_mutating_open_mode(mode_expr: ast.expr | None) -> bool:
    if mode_expr is None:
        return False
    if isinstance(mode_expr, ast.Constant) and isinstance(mode_expr.value, str):
        return any(ch in _PY_WRITE_MODE_CHARS for ch in mode_expr.value.lower())
    return True  # dynamic mode -> fail closed


def _is_mutating_os_open_flags(
    flags_expr: ast.expr | None,
    module_aliases: dict[str, str],
    symbol_aliases: dict[str, str],
    assigned_names: set[str],
) -> bool:
    if flags_expr is None:
        return True
    if (
        isinstance(flags_expr, ast.Constant)
        and isinstance(flags_expr.value, int)
        and not isinstance(flags_expr.value, bool)
    ):
        return flags_expr.value != 0
    if isinstance(flags_expr, ast.Name) and flags_expr.id in assigned_names:
        return True
    resolved_flag = _resolve_dotted_name(flags_expr, module_aliases, symbol_aliases)
    return resolved_flag != "os.O_RDONLY"


def _is_path_replace_call(
    node: ast.Call,
    recv: ast.expr,
    str_vars: set[str],
) -> bool:
    """Return True iff ``recv.replace(...)`` could be ``Path.replace(target)``."""
    if _is_known_string_expr(recv, str_vars):
        return False
    if any(isinstance(a, ast.Starred) for a in node.args) or any(
        kw.arg is None for kw in node.keywords
    ):
        return True
    if len(node.args) == 1 and not node.keywords:
        return True
    return (
        len(node.args) == 0
        and len(node.keywords) == 1
        and node.keywords[0].arg == "target"
    )


def _dynamic_import_target_root(node: ast.Call) -> tuple[str | None, bool]:
    """Return ``(top_level_module, is_static_str)`` for ``__import__`` / ``import_module``."""
    mod_arg = _get_call_arg(node, 0, ("name",))
    if isinstance(mod_arg, ast.Constant) and isinstance(mod_arg.value, str):
        return mod_arg.value.split(".", 1)[0], True
    return None, False


def _check_ast_target(
    expr: ast.expr | None,
    *,
    for_delete: bool,
    env: dict[str, set[str]],
    tainted_vars: set[str],
    module_aliases: dict[str, str],
    symbol_aliases: dict[str, str],
    fallback_candidates: list[str],
    effective_cwd: str | None,
) -> dict[str, str] | None:
    if expr is not None:
        resolved, is_exact = _resolve_path_expr(
            expr, env, module_aliases, symbol_aliases, tainted_vars
        )
    else:
        resolved, is_exact = [], False

    targets = resolved if is_exact else [*resolved, *fallback_candidates]
    seen: set[str] = set()
    for candidate in targets:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        deny = check_single_path(candidate, agent_cwd=effective_cwd, for_delete=for_delete)
        if deny is not None:
            return deny
    return None


def _inspect_python_ast_mutations(
    tree: ast.AST,
    *,
    effective_cwd: str | None,
    depth: int = 0,
) -> dict[str, str] | None:
    """Inspect parsed Python AST for real file write/delete mutations (ignoring docstrings)."""
    docstring_ids = _collect_docstring_ids(tree)
    module_aliases, symbol_aliases = _collect_import_aliases(tree)
    env, tainted_vars, str_vars, assigned_names = _build_python_path_env(
        tree, module_aliases, symbol_aliases
    )
    fallback_candidates = _collect_non_docstring_path_candidates(tree, docstring_ids)

    def _check(expr: ast.expr | None, *, for_delete: bool) -> dict[str, str] | None:
        return _check_ast_target(
            expr,
            for_delete=for_delete,
            env=env,
            tainted_vars=tainted_vars,
            module_aliases=module_aliases,
            symbol_aliases=symbol_aliases,
            fallback_candidates=fallback_candidates,
            effective_cwd=effective_cwd,
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        call_name = _resolve_dotted_name(node.func, module_aliases, symbol_aliases)

        # 1. `open(...)`, `io.open(...)`, `io.FileIO(...)`, `codecs.open(...)`
        if call_name in _PY_OPEN_FUNCS:
            mode_expr = _get_call_arg(node, 1, ("mode",))
            if _is_mutating_open_mode(mode_expr):
                file_expr = _get_call_arg(node, 0, ("file", "filename"))
                deny = _check(file_expr, for_delete=False)
                if deny is not None:
                    return deny
            continue

        # 2. `os.open(path, flags, ...)`
        if call_name == "os.open":
            flags_expr = _get_call_arg(node, 1, ("flags",))
            if _is_mutating_os_open_flags(
                flags_expr, module_aliases, symbol_aliases, assigned_names
            ):
                path_expr = _get_call_arg(node, 0, ("path",))
                deny = _check(path_expr, for_delete=False)
                if deny is not None:
                    return deny
            continue

        # 3. `os.remove/unlink/rmdir/removedirs`, `shutil.rmtree` -> delete (`for_delete=True`)
        if call_name in _PY_OS_DELETE_FUNCS:
            path_expr = _get_call_arg(node, 0, ("path", "name"))
            deny = _check(path_expr, for_delete=True)
            if deny is not None:
                return deny
            continue

        # 4. `os.rename/replace/renames`, `shutil.move` -> src delete + dst write
        if call_name in _PY_OS_MOVE_FUNCS:
            src_expr = _get_call_arg(node, 0, ("src", "old"))
            dst_expr = _get_call_arg(node, 1, ("dst", "new"))
            deny = _check(src_expr, for_delete=True) or _check(dst_expr, for_delete=False)
            if deny is not None:
                return deny
            continue

        # 5. `os.truncate`, `os.chmod`, `shutil.make_archive` -> write (`for_delete=False`)
        if call_name in _PY_OS_WRITE_FIRST_FUNCS:
            target_expr = _get_call_arg(node, 0, ("path", "base_name"))
            deny = _check(target_expr, for_delete=False)
            if deny is not None:
                return deny
            continue

        # 6. `os.symlink`, `os.link`, `shutil.copy*` -> write on dst (`for_delete=False`)
        if call_name in _PY_WRITE_SECOND_FUNCS:
            dst_expr = _get_call_arg(node, 1, ("dst",))
            deny = _check(dst_expr, for_delete=False)
            if deny is not None:
                return deny
            continue

        # 7. `shutil.unpack_archive` -> write on extract_dir (defaults to CWD ".")
        if call_name == "shutil.unpack_archive":
            extract_expr = _get_call_arg(node, 1, ("extract_dir",))
            if extract_expr is not None:
                deny = _check(extract_expr, for_delete=False)
            else:
                deny = check_single_path(".", agent_cwd=effective_cwd, for_delete=False)
            if deny is not None:
                return deny
            continue

        # 8. Dynamic reflection/import/exec escape hatches
        if call_name in {"getattr", "builtins.getattr"} and node.args:
            obj_name = _resolve_dotted_name(node.args[0], module_aliases, symbol_aliases)
            if obj_name and obj_name.split(".", 1)[0] in _PY_SENSITIVE_MODULES:
                for cand in fallback_candidates:
                    deny = check_single_path(cand, agent_cwd=effective_cwd, for_delete=True)
                    if deny is not None:
                        return deny
            continue

        if call_name in _PY_DYNAMIC_IMPORT_FUNCS:
            mod_root, is_static = _dynamic_import_target_root(node)
            if (not is_static) or (mod_root in _PY_SENSITIVE_MODULES):
                for cand in fallback_candidates:
                    deny = check_single_path(cand, agent_cwd=effective_cwd, for_delete=True)
                    if deny is not None:
                        return deny
            continue

        if call_name in _PY_DYNAMIC_EXEC_FUNCS and node.args:
            arg0 = node.args[0]
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                if depth >= _MAX_SHELL_RECURSION:
                    return {
                        "decision": "deny",
                        "reason": (
                            "Blocked inline script exceeding max recursion depth (fail-closed)."
                        ),
                    }
                deny = _check_script_runner_security(
                    "python", arg0.value, effective_cwd=effective_cwd, depth=depth + 1
                )
                if deny is not None:
                    return deny
            else:
                for cand in fallback_candidates:
                    deny = check_single_path(cand, agent_cwd=effective_cwd, for_delete=True)
                    if deny is not None:
                        return deny
            continue

        # 9. Method calls on receivers (e.g., `Path(...).write_text(...)`, `p.unlink()`)
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            recv = node.func.value
            recv_name = _resolve_dotted_name(recv, module_aliases, symbol_aliases)
            # Support unbound class calls like `Path.write_text(p, "x")`
            is_unbound_path = recv_name in _PY_PATH_CONSTRUCTORS

            if attr == "open":
                mode_idx = 1 if is_unbound_path else 0
                mode_expr = _get_call_arg(node, mode_idx, ("mode",))
                if _is_mutating_open_mode(mode_expr):
                    target_expr = _get_call_arg(node, 0) if is_unbound_path else recv
                    deny = _check(target_expr, for_delete=False)
                    if deny is not None:
                        return deny
            elif attr in _PY_PATH_WRITE_METHODS:
                target_expr = _get_call_arg(node, 0) if is_unbound_path else recv
                deny = _check(target_expr, for_delete=False)
                if deny is not None:
                    return deny
            elif attr in _PY_PATH_DELETE_METHODS:
                target_expr = _get_call_arg(node, 0) if is_unbound_path else recv
                deny = _check(target_expr, for_delete=True)
                if deny is not None:
                    return deny
            elif attr in _PY_PATH_MOVE_METHODS:
                # Distinguish `str.replace(old, new[, count])` from `Path.replace(target)`
                # (positional or keyword `target=` on non-str receiver).
                if attr == "replace" and not is_unbound_path:
                    if not _is_path_replace_call(node, recv, str_vars):
                        continue
                elif attr == "rename" and not is_unbound_path and _is_known_string_expr(
                    recv, str_vars
                ):
                    continue
                src_expr = _get_call_arg(node, 0) if is_unbound_path else recv
                dst_expr = _get_call_arg(node, 1 if is_unbound_path else 0, ("target",))
                deny = _check(src_expr, for_delete=True) or (
                    _check(dst_expr, for_delete=False) if dst_expr is not None else None
                )
                if deny is not None:
                    return deny

    return None


def _inspect_python_ast_subprocesses(
    tree: ast.AST,
    *,
    effective_cwd: str | None,
    depth: int,
) -> dict[str, str] | None:
    """Inspect parsed Python AST for ``os.system`` / ``subprocess.*`` shell invocations."""
    docstring_ids = _collect_docstring_ids(tree)
    module_aliases, symbol_aliases = _collect_import_aliases(tree)
    fallback_candidates = _collect_non_docstring_path_candidates(tree, docstring_ids)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        call_name = _resolve_dotted_name(node.func, module_aliases, symbol_aliases)

        if call_name in _PY_DYNAMIC_IMPORT_FUNCS:
            mod_root, is_static = _dynamic_import_target_root(node)
            if (not is_static) or (mod_root in _PY_SUBPROCESS_MODULES):
                for lit in fallback_candidates:
                    deny_sub = evaluate_shell_command(
                        lit, initial_cwd=effective_cwd, depth=depth + 1
                    )
                    if deny_sub is not None:
                        return deny_sub
                joined = " ".join(fallback_candidates)
                if joined:
                    deny_joined = evaluate_shell_command(
                        joined, initial_cwd=effective_cwd, depth=depth + 1
                    )
                    if deny_joined is not None:
                        return deny_joined
            continue

        if call_name not in _PY_SUBPROCESS_FUNCS:
            continue

        extracted_cmds: list[str] = []
        if node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                extracted_cmds.append(first.value)
            elif isinstance(first, (ast.List, ast.Tuple)) and all(
                isinstance(el, ast.Constant) and isinstance(el.value, str) for el in first.elts
            ):
                tokens = [
                    str(el.value)
                    for el in first.elts
                    if isinstance(el, ast.Constant) and isinstance(el.value, str)
                ]
                if tokens:
                    extracted_cmds.append(" ".join(shlex.quote(t) for t in tokens))

        for cmd_str in extracted_cmds:
            deny_sub = evaluate_shell_command(cmd_str, initial_cwd=effective_cwd, depth=depth + 1)
            if deny_sub is not None:
                return deny_sub

        if not extracted_cmds:
            for lit in fallback_candidates:
                deny_sub = evaluate_shell_command(lit, initial_cwd=effective_cwd, depth=depth + 1)
                if deny_sub is not None:
                    return deny_sub
            joined = " ".join(fallback_candidates)
            if joined:
                deny_joined = evaluate_shell_command(
                    joined, initial_cwd=effective_cwd, depth=depth + 1
                )
                if deny_joined is not None:
                    return deny_joined

    return None


def _check_script_regex_mutations(
    script_text: str,
    *,
    effective_cwd: str | None,
) -> dict[str, str] | None:
    """Regex fallback for non-Python runners or syntactically incomplete Python snippets."""
    has_delete = bool(_SCRIPT_DELETE_MUTATION_RE.search(script_text))
    has_write = bool(_SCRIPT_WRITE_MUTATION_RE.search(script_text))
    if not (has_delete or has_write):
        return None
    candidates = extract_script_path_candidates(script_text)
    for_delete = has_delete
    for candidate in candidates:
        deny = check_single_path(candidate, agent_cwd=effective_cwd, for_delete=for_delete)
        if deny is not None:
            return deny
    return None


def _check_script_runner_security(
    effective_cmd: str,
    script_text: str,
    *,
    effective_cwd: str | None,
    depth: int = 0,
) -> dict[str, str] | None:
    """Check inline/heredoc/piped script code for printer actuation OR locked-path writes."""
    # 1. Direct hardware adapter actuation OR MQTT / FTPS bypass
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
        has_port = bool(_PORT_WORD_RE.search(script_text))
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
                    f"Blocked inline {effective_cmd} script attempting direct MQTT "
                    f":{P2S_MQTT_PORT} / FTPS :{P2S_FTPS_PORT} printer communication "
                    "bypassing 3D Studio."
                ),
            }

    parsed_tree: ast.AST | None = None
    if _PYTHON_RUNNER_RE.match(effective_cmd):
        try:
            parsed_tree = ast.parse(script_text)
        except (SyntaxError, ValueError, TypeError):
            parsed_tree = None

    # 2. Inline script file writes/deletes targeting LOCKED iterations, workshop/, or config.json
    if parsed_tree is not None:
        deny_ast = _inspect_python_ast_mutations(
            parsed_tree, effective_cwd=effective_cwd, depth=depth
        )
        if deny_ast is not None:
            return deny_ast
    else:
        deny_regex = _check_script_regex_mutations(script_text, effective_cwd=effective_cwd)
        if deny_regex is not None:
            return deny_regex

    # 3. Inline script spawning shell commands (`os.system`, `subprocess.run`)
    if parsed_tree is not None:
        deny_sub = _inspect_python_ast_subprocesses(
            parsed_tree, effective_cwd=effective_cwd, depth=depth
        )
        if deny_sub is not None:
            return deny_sub
    elif _SCRIPT_SUBPROCESS_RE.search(script_text):
        candidates = extract_script_path_candidates(script_text)
        for lit in candidates:
            deny_sub = evaluate_shell_command(lit, initial_cwd=effective_cwd, depth=depth + 1)
            if deny_sub is not None:
                return deny_sub
        # Also catch list-form subprocess.run(['rm', '-rf', 'iterations/v001'])
        joined_lits = " ".join(candidates)
        if joined_lits:
            deny_joined = evaluate_shell_command(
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
                raw_exec_cmd, raw_exec_rest = extract_primary_cmd(exec_tokens)
                exec_cmd, _exec_rest, _exec_cwd = _unwrap_uv_run(
                    raw_exec_cmd, raw_exec_rest, effective_cwd
                )
                if not exec_cmd:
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
        deny_exec = evaluate_shell_command(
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
        deny = check_single_path(target, agent_cwd=effective_cwd, for_delete=True)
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


def _check_shell_printer_bypass(
    effective_cmd: str,
    effective_rest: list[str],
    segment: str,
) -> dict[str, str] | None:
    """Detect direct MQTT or FTPS printer writes bypassing 3D Studio."""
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

    # Direct CLI network/FTPS/MQTT clients targeting printer ports or ftps:// / mqtts://
    if effective_cmd in _DIRECT_NET_CLIENTS:
        has_proto = bool(_PRINTER_PROTO_RE.search(segment))
        has_port = bool(
            _PRINTER_PORT_RE.search(segment) or _HOST_PORT_SPACE_RE.search(segment)
        )
        has_bare_port = any(tok in _PRINTER_PORTS for tok in effective_rest)
        if has_proto or has_port or (
            effective_cmd in {"nc", "ncat", "netcat", "telnet", "ftp", "lftp"} and has_bare_port
        ):
            return {
                "decision": "deny",
                "reason": (
                    f"Blocked raw printer network command ({effective_cmd}) targeting "
                    f"MQTT :{P2S_MQTT_PORT} / FTPS :{P2S_FTPS_PORT}. "
                    "Use stage_print_job / stage_ams_dry and 3D Studio."
                ),
            }

    # Whole-command fallback for printer protocols/ports/adapters on non-search/test commands
    if (
        effective_cmd not in _BENIGN_SEARCH_OR_TEST_CMDS
        and not _is_benign_python_tool(effective_cmd, effective_rest)
        and (
            _WHOLE_CMD_PRINTER_FALLBACK_RE.search(segment)
            or _HOST_PORT_SPACE_RE.search(segment)
        )
    ):
        return {
            "decision": "deny",
            "reason": (
                f"Blocked command ({effective_cmd}) referencing direct printer "
                f"MQTT :{P2S_MQTT_PORT} / FTPS :{P2S_FTPS_PORT} / Bambu adapter "
                "bypassing 3D Studio."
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
    for target in extract_redirection_targets(header_line):
        deny = check_single_path(target, agent_cwd=effective_cwd, for_delete=False)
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

        # Extract explicit target dir flags (`-t DIR`, `--target-directory[= ]DIR`)
        explicit_target_dirs: list[str] = []
        non_flag_args: list[str] = []
        arg_idx = 0
        while arg_idx < len(effective_rest):
            tok = effective_rest[arg_idx]
            if tok == "--":
                non_flag_args.extend(t for t in effective_rest[arg_idx + 1 :] if t)
                break
            if effective_cmd in {"cp", "mv", "install"}:
                if tok in {"-t", "--target-directory"} and arg_idx + 1 < len(effective_rest):
                    explicit_target_dirs.append(effective_rest[arg_idx + 1])
                    arg_idx += 2
                    continue
                if tok.startswith("--target-directory="):
                    explicit_target_dirs.append(tok.split("=", 1)[1])
                    arg_idx += 1
                    continue
                if tok.startswith("-t") and len(tok) > 2:
                    explicit_target_dirs.append(tok[2:])
                    arg_idx += 1
                    continue
            if tok and not tok.startswith("-"):
                non_flag_args.append(tok)
            arg_idx += 1

        if effective_cmd == "cp":
            if explicit_target_dirs:
                targets_to_check = explicit_target_dirs
            elif len(non_flag_args) >= 2:
                targets_to_check = non_flag_args[-1:]
            else:
                targets_to_check = non_flag_args
        elif effective_cmd == "rsync" and len(non_flag_args) >= 2:
            targets_to_check = (
                non_flag_args
                if "--remove-source-files" in effective_rest
                else non_flag_args[-1:]
            )
        else:
            targets_to_check = [*explicit_target_dirs, *non_flag_args]

        for tok in targets_to_check:
            if effective_cmd == "dd":
                if tok.startswith("of="):
                    tok = tok[3:]
                else:
                    continue
            deny = check_single_path(tok, agent_cwd=effective_cwd, for_delete=for_delete)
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
    return normalize_target_path(dest, current_cwd)


def _evaluate_shell_command_with_cwd(
    command: str,
    *,
    initial_cwd: str | None,
    depth: int = 0,
) -> tuple[dict[str, str] | None, str | None]:
    """Evaluate a shell command and return ``(deny_or_none, final_cwd)``."""
    if "\x00" in command:
        return (
            {
                "decision": "deny",
                "reason": "Blocked shell command containing NUL byte (fail-closed).",
            },
            initial_cwd,
        )
    if not command.strip():
        return None, initial_cwd
    if depth > _MAX_SHELL_RECURSION:
        return (
            {
                "decision": "deny",
                "reason": (
                    "Blocked shell command exceeding max shell recursion depth (fail-closed)."
                ),
            },
            initial_cwd,
        )

    current_cwd = initial_cwd
    dir_stack: list[str] = []

    for pipeline in split_shell_pipelines(command):
        upstream_stages: list[str] = []
        for stage in pipeline:
            # 0a. Unwrap command/process substitutions (`$(...)`, backticks, `<(...)`, `>(...)`)
            for sub_cmd in extract_command_substitutions(stage):
                deny_sub = evaluate_shell_command(
                    sub_cmd, initial_cwd=current_cwd, depth=depth + 1
                )
                if deny_sub is not None:
                    return deny_sub, current_cwd

            # 0b. Recursively unwrap outer subshells `( ... )` and brace groups `{ ...; }`
            grouped_inner = unwrap_grouped_stage(stage)
            if grouped_inner is not None:
                # Check any trailing redirection on the outer group first (e.g. `(echo x) > locked`)
                deny_grp_redir = _check_shell_locked_writes(
                    "", [], stage, effective_cwd=current_cwd, depth=depth
                )
                if deny_grp_redir is not None:
                    return deny_grp_redir, current_cwd
                deny_grp, grp_cwd = _evaluate_shell_command_with_cwd(
                    grouped_inner, initial_cwd=current_cwd, depth=depth + 1
                )
                if deny_grp is not None:
                    return deny_grp, current_cwd
                # Brace groups `{ cd dir; }` mutate current shell CWD; subshells `( cd dir )` do not
                if stage.lstrip().startswith("{") and len(pipeline) == 1:
                    current_cwd = grp_cwd
                upstream_stages.append(stage)
                continue

            tokens = tokenize_segment(stage)
            raw_cmd, raw_rest, chdir_override = extract_primary_cmd_with_cwd(tokens)
            stage_cwd = (
                normalize_target_path(chdir_override, current_cwd)
                if chdir_override
                else current_cwd
            )
            effective_cmd, effective_rest, effective_cwd = _unwrap_uv_run(
                raw_cmd, raw_rest, stage_cwd
            )
            upstream_text = "\n".join(upstream_stages)

            # 1. Direct network client / mosquitto_pub / whole-command printer fallback checks
            deny_net = _check_shell_printer_bypass(effective_cmd, effective_rest, stage)
            if deny_net is not None:
                return deny_net, current_cwd

            # 2. Shell redirections, find -delete, rm/mv/cp/rsync/dd/sed -i checks
            deny_lock = _check_shell_locked_writes(
                effective_cmd, effective_rest, stage, effective_cwd=effective_cwd, depth=depth
            )
            if deny_lock is not None:
                return deny_lock, current_cwd

            # 3. Recursive shell wrappers (`sh -c`, `bash -lc`, heredoc, herestring `<<<`, `| sh`)
            if effective_cmd in _SHELL_WRAPPERS:
                inner_cmd = extract_shell_c_payload(effective_rest)
                if inner_cmd:
                    deny_inner = evaluate_shell_command(
                        inner_cmd, initial_cwd=effective_cwd, depth=depth + 1
                    )
                    if deny_inner is not None:
                        return deny_inner, current_cwd
                elif "\n" in stage:
                    deny_hd = evaluate_shell_command(
                        stage.split("\n", 1)[1], initial_cwd=effective_cwd, depth=depth + 1
                    )
                    if deny_hd is not None:
                        return deny_hd, current_cwd
                else:
                    hs_cmd = extract_herestring_payload(stage)
                    if hs_cmd:
                        deny_hs = evaluate_shell_command(
                            hs_cmd, initial_cwd=effective_cwd, depth=depth + 1
                        )
                        if deny_hs is not None:
                            return deny_hs, current_cwd
                    elif upstream_stages:
                        # e.g., `echo "rm -rf iterations/v001" | sh`
                        for up_stage in upstream_stages:
                            for lit in extract_script_path_candidates(up_stage):
                                deny_pipe = evaluate_shell_command(
                                    lit, initial_cwd=effective_cwd, depth=depth + 1
                                )
                                if deny_pipe is not None:
                                    return deny_pipe, current_cwd
                            deny_up = evaluate_shell_command(
                                up_stage, initial_cwd=effective_cwd, depth=depth + 1
                            )
                            if deny_up is not None:
                                return deny_up, current_cwd

            # 4. `eval <cmd>` unwrapping
            if effective_cmd == "eval" and effective_rest:
                deny_eval = evaluate_shell_command(
                    " ".join(effective_rest), initial_cwd=effective_cwd, depth=depth + 1
                )
                if deny_eval is not None:
                    return deny_eval, current_cwd

            # 5. Inline / heredoc / piped script runners (`python3.12`, `node`, `ruby`, `perl`)
            if effective_cmd and _SCRIPT_RUNNER_RE.match(effective_cmd):
                script_text = extract_inline_script_text(effective_rest, stage, upstream_text)
                if script_text:
                    deny_script = _check_script_runner_security(
                        effective_cmd, script_text, effective_cwd=effective_cwd, depth=depth
                    )
                    if deny_script is not None:
                        return deny_script, current_cwd

            # 6. `xargs rm|mv|rsync|sh|uv run python|...` using upstream, heredoc, or herestring
            if effective_cmd == "xargs":
                raw_xc, raw_xrest = extract_xargs_target(effective_rest)
                xargs_cmd, xargs_rest, xargs_cwd = _unwrap_uv_run(
                    raw_xc, raw_xrest, effective_cwd
                )
                if xargs_cmd:
                    xargs_cmd_str = " ".join(shlex.quote(t) for t in [xargs_cmd, *xargs_rest])
                    deny_xc = evaluate_shell_command(
                        xargs_cmd_str, initial_cwd=xargs_cwd, depth=depth + 1
                    )
                    if deny_xc is not None:
                        return deny_xc, current_cwd

                    is_xargs_mutator = (
                        xargs_cmd in _MUTATING_SHELL_CMDS
                        or xargs_cmd in _SHELL_WRAPPERS
                        or xargs_cmd in {"sed", "perl", "ruby"}
                        or bool(_SCRIPT_RUNNER_RE.match(xargs_cmd))
                    )
                    if is_xargs_mutator:
                        if upstream_stages:
                            for up_stage in upstream_stages:
                                up_tokens = tokenize_segment(up_stage)
                                for tok in up_tokens[1:]:
                                    if tok.startswith("-"):
                                        continue
                                    deny_x = check_single_path(
                                        tok, agent_cwd=xargs_cwd, for_delete=True
                                    )
                                    if deny_x is not None:
                                        return deny_x, current_cwd
                                for cand in extract_script_path_candidates(up_stage):
                                    deny_xcand = check_single_path(
                                        cand, agent_cwd=xargs_cwd, for_delete=True
                                    )
                                    if deny_xcand is not None:
                                        return deny_xcand, current_cwd
                        # Also inspect heredoc or herestring stdin fed directly to xargs
                        inline_input_chunks: list[str] = []
                        if "\n" in stage:
                            inline_input_chunks.append(stage.split("\n", 1)[1])
                        hs_xargs = extract_herestring_payload(stage)
                        if hs_xargs:
                            inline_input_chunks.append(hs_xargs)
                        for chunk in inline_input_chunks:
                            for line in chunk.splitlines():
                                for tok in tokenize_segment(line):
                                    deny_xi = check_single_path(
                                        tok, agent_cwd=xargs_cwd, for_delete=True
                                    )
                                    if deny_xi is not None:
                                        return deny_xi, current_cwd

            # 7. Track CWD updates (`cd`/`pushd`/`popd`) for non-piped commands
            if len(pipeline) == 1 and raw_cmd in {"cd", "pushd", "popd"}:
                current_cwd = _update_tracked_cwd(raw_cmd, raw_rest, current_cwd, dir_stack)

            upstream_stages.append(stage)

    return None, current_cwd


def evaluate_shell_command(
    command: str,
    *,
    initial_cwd: str | None,
    depth: int = 0,
) -> dict[str, str] | None:
    """Evaluate a shell command string with CWD tracking, pipelines, and shell unwrapping.

    Fails CLOSED when nesting depth exceeds ``_MAX_SHELL_RECURSION`` or NUL bytes appear.
    """
    deny, _final_cwd = _evaluate_shell_command_with_cwd(
        command, initial_cwd=initial_cwd, depth=depth
    )
    return deny


__all__ = [
    "evaluate_shell_command",
]
