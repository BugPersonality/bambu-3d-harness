"""Shell command safety policy for PreToolUse (printer bypass & LOCKED-write blocks)."""

from __future__ import annotations

import os
import re
import shlex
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

_SCRIPT_FILE_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bopen\s*\((?:[^()]*|\([^()]*\))*,\s*(?:mode\s*=\s*)?['\"][rbtuU]*[wax+][rbtuUwax+]*['\"]|"
    r"\.\s*open\s*\(\s*(?:mode\s*=\s*)?['\"][rbtuU]*[wax+][rbtuUwax+]*['\"]|"
    r"\bos\.open\s*\((?:[^()]*|\([^()]*\))*(?:O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND|,\s*[12]\b)|"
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

    # 2. Inline script file writes/deletes targeting LOCKED iterations or config.json
    if _SCRIPT_FILE_MUTATION_RE.search(script_text):
        for candidate in extract_script_path_candidates(script_text):
            deny = check_single_path(candidate, agent_cwd=effective_cwd, for_delete=True)
            if deny is not None:
                return deny

    # 3. Inline script spawning shell commands (`os.system`, `subprocess.run`)
    if _SCRIPT_SUBPROCESS_RE.search(script_text):
        for lit in extract_script_path_candidates(script_text):
            deny_sub = evaluate_shell_command(lit, initial_cwd=effective_cwd, depth=depth + 1)
            if deny_sub is not None:
                return deny_sub
        # Also catch list-form subprocess.run(['rm', '-rf', 'iterations/v001'])
        joined_lits = " ".join(extract_script_path_candidates(script_text))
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
