"""Direct unit tests for ``harness.guards.pre_tool.shell_lexer``."""

from __future__ import annotations

import pytest

from harness.guards.pre_tool.shell_lexer import (
    decode_ansi_c_quotes,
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


class TestAnsiCAndTokenize:
    def test_decode_ansi_c_quotes_handles_escapes_hex_octal_and_regular_quotes(self) -> None:
        assert tokenize_segment("$'rm' -rf v001") == ["rm", "-rf", "v001"]
        assert tokenize_segment(r"$'\x72\x6d' -rf v001") == ["rm", "-rf", "v001"]
        assert tokenize_segment(r"$'\162\155' v001") == ["rm", "v001"]
        assert tokenize_segment(r"echo $'\''") == ["echo", "'"]
        # Regular single-quoted literal `$'rm'` must remain untouched
        assert tokenize_segment("echo \"$'rm'\"") == ["echo", "$'rm'"]
        assert decode_ansi_c_quotes("echo '$\\''") == "echo '$\\''"

    def test_tokenize_segment_ignores_heredoc_body_and_falls_back_on_unclosed_quote(self) -> None:
        assert tokenize_segment("python3 <<EOF\nprint('hi')\nEOF") == ["python3", "<<EOF"]
        assert tokenize_segment("echo 'unclosed") == ["echo", "'unclosed"]


class TestSplitShellPipelines:
    def test_single_ampersand_splits_but_redirections_stay_intact(self) -> None:
        assert split_shell_pipelines("echo ok & rm -rf v001") == [["echo ok"], ["rm -rf v001"]]
        assert split_shell_pipelines("rg foo & mosquitto_pub -p 8883") == [
            ["rg foo"],
            ["mosquitto_pub -p 8883"],
        ]
        # Must NOT split on &>, &>>, 2>&1, <&0, &&
        assert split_shell_pipelines("cmd 2>&1 | grep err") == [["cmd 2>&1", "grep err"]]
        assert split_shell_pipelines("cmd &> /dev/null && echo ok") == [
            ["cmd &> /dev/null"],
            ["echo ok"],
        ]
        assert split_shell_pipelines("cmd &>> out.log") == [["cmd &>> out.log"]]
        assert split_shell_pipelines("echo hi >| out.txt") == [["echo hi >| out.txt"]]

    def test_line_continuations_joined_outside_single_quotes(self) -> None:
        assert split_shell_pipelines("rm \\\n-rf iterations/v001") == [["rm -rf iterations/v001"]]
        assert split_shell_pipelines("echo x \\\r\n> iterations/v001/model.py") == [
            ["echo x > iterations/v001/model.py"]
        ]
        # Inside single quotes, backslash-newline is literal and NOT stripped
        single_res = split_shell_pipelines("echo 'a\\\nb'")
        assert single_res == [["echo 'a\\\nb'"]]

    def test_ansi_c_escaped_single_quote_does_not_swallow_following_command(self) -> None:
        res = split_shell_pipelines(r"echo $'\''; rm -rf iterations/v001")
        assert res == [[r"echo $'\''"], ["rm -rf iterations/v001"]]

    def test_heredoc_body_attaches_to_declaring_stage_across_pipes_and_chains(self) -> None:
        cmd = "python3 <<EOF | cat\nopen('v001/model.py','w').write('x')\nEOF"
        pipelines = split_shell_pipelines(cmd)
        assert len(pipelines) == 1
        assert len(pipelines[0]) == 2
        assert pipelines[0][0].startswith("python3 <<EOF\nopen(")
        assert pipelines[0][1] == "cat"

        cmd_and = "python3 <<EOF && echo done\nprint(1)\nEOF"
        pipelines_and = split_shell_pipelines(cmd_and)
        assert len(pipelines_and) == 2
        assert pipelines_and[0][0].startswith("python3 <<EOF\nprint(1)")
        assert pipelines_and[1] == ["echo done"]

    @pytest.mark.parametrize(
        "cmd",
        [
            "python3 <<1\nprint('num')\n1",
            "python3 <<E'O'F\nprint('part')\nEOF",
            "python3 <<- 'END'\n\tprint('tab')\n\tEND",
            "python3 <<E\\OF\nprint('esc')\nEOF",
        ],
    )
    def test_heredoc_numeric_quoted_and_tab_stripped_delimiters(self, cmd: str) -> None:
        pipelines = split_shell_pipelines(cmd)
        assert len(pipelines) == 1
        assert len(pipelines[0]) == 1
        assert "\n" in pipelines[0][0]
        assert "print(" in pipelines[0][0]

    def test_herestring_is_not_treated_as_heredoc(self) -> None:
        res = split_shell_pipelines("bash <<< 'rm -rf v001'\necho after")
        assert res == [["bash <<< 'rm -rf v001'"], ["echo after"]]


class TestSubstitutionsGroupsAndRedirections:
    def test_extract_command_substitutions_handles_cmd_proc_backtick_and_ansi_c(self) -> None:
        assert extract_command_substitutions("echo $(rm -rf v001)") == ["rm -rf v001"]
        assert extract_command_substitutions("echo `rm -rf v001`") == ["rm -rf v001"]
        assert extract_command_substitutions("tee >(cat > v001/a) <(cat b)") == [
            "cat > v001/a",
            "cat b",
        ]
        # Escaped quote inside ANSI-C literal must not hide subsequent $(...)
        assert extract_command_substitutions(r"echo $'\'' $(rm -rf v001)") == ["rm -rf v001"]
        # Inside regular single quotes, $(...) is literal and not executed
        assert extract_command_substitutions("echo '$(rm -rf v001)'") == []

    def test_unwrap_grouped_stage(self) -> None:
        assert unwrap_grouped_stage("(rm -rf v001)") == "rm -rf v001"
        assert unwrap_grouped_stage("{ cd dir; rm -rf v001; }") == "cd dir; rm -rf v001;"
        assert unwrap_grouped_stage("echo plain") is None
        assert unwrap_grouped_stage("   ") is None

    def test_extract_redirection_targets_unquotes_partial_and_ansi_c_targets(self) -> None:
        assert extract_redirection_targets("echo x >proj/iterations/'v001'/model.py") == [
            "proj/iterations/v001/model.py"
        ]
        assert extract_redirection_targets("echo x >$'v001'/model.py") == ["v001/model.py"]
        assert extract_redirection_targets("echo x 10>> out.txt 2>&1 > /dev/null") == ["out.txt"]
        assert extract_redirection_targets('echo "a > fake.txt" >| real.txt') == ["real.txt"]
        assert extract_redirection_targets("cmd <> rw.bin") == ["rw.bin"]
        assert extract_redirection_targets("echo hi > >(cat)") == []

    def test_extract_herestring_payload(self) -> None:
        assert extract_herestring_payload("bash <<< 'rm -rf v001'") == "rm -rf v001"
        assert extract_herestring_payload("bash <<< $'nc 192.168.1.50 8883'") == (
            "nc 192.168.1.50 8883"
        )
        assert extract_herestring_payload("echo '<<< ignored'") is None


class TestPrimaryCmdWrappersAndExtractors:
    def test_extract_primary_cmd_strips_keywords_env_and_value_flags(self) -> None:
        assert extract_primary_cmd(["!", "rm", "-rf", "v001"]) == ("rm", ["-rf", "v001"])
        assert extract_primary_cmd(["then", "rm", "-rf", "v001"]) == ("rm", ["-rf", "v001"])
        assert extract_primary_cmd(["do", "mv", "a", "b"]) == ("mv", ["a", "b"])
        assert extract_primary_cmd(["FOO=1", "env", "-u", "PATH", "rm", "v001"]) == (
            "rm",
            ["v001"],
        )
        assert extract_primary_cmd(["sudo", "-u", "root", "rm", "-rf", "v001"]) == (
            "rm",
            ["-rf", "v001"],
        )
        assert extract_primary_cmd(["timeout", "-k", "2", "10", "rm", "v001"]) == ("rm", ["v001"])
        assert extract_primary_cmd(["env", "-S", "rm -rf v001"]) == ("rm", ["-rf", "v001"])

        cmd, rest, chdir = extract_primary_cmd_with_cwd(["env", "-C", "iterations/v001", "rm", "a"])
        assert (cmd, rest, chdir) == ("rm", ["a"], "iterations/v001")

        cmd2, rest2, chdir2 = extract_primary_cmd_with_cwd(["env", "--chdir=/tmp/x", "touch", "f"])
        assert (cmd2, rest2, chdir2) == ("touch", ["f"], "/tmp/x")

    def test_extract_shell_c_payload_variants(self) -> None:
        assert extract_shell_c_payload(["-c", "rm -rf v001"]) == "rm -rf v001"
        assert extract_shell_c_payload(["-lc", "--", "rm -rf v001"]) == "rm -rf v001"
        assert extract_shell_c_payload(["-crm -rf v001"]) == "rm -rf v001"
        assert extract_shell_c_payload(["-o", "errexit", "-c", "echo 1"]) == "echo 1"
        assert extract_shell_c_payload(["--", "-c", "not_a_flag"]) is None

    def test_extract_inline_script_text_and_path_candidates(self) -> None:
        assert extract_inline_script_text(["-c", "print(1)"], "python3 -c 'print(1)'", "") == (
            "print(1)"
        )
        assert extract_inline_script_text([], "python3 <<EOF\nopen('a','w')\nEOF", "") == (
            "open('a','w')\nEOF"
        )
        assert extract_inline_script_text([], "python3 <<< 'open(\"a\",\"w\")'", "") == (
            'open("a","w")'
        )
        assert extract_inline_script_text([], "python3", "echo 'x'") == "echo 'x'"
        cands = extract_script_path_candidates(
            "Path('iterations/v001/model.py').write_text('x') # ~/.gemini/config/config.json"
        )
        assert "iterations/v001/model.py" in cands
        assert "~/.gemini/config/config.json" in cands

    def test_extract_xargs_target_skips_value_flags_and_unwraps_env(self) -> None:
        assert extract_xargs_target(["-0", "-I", "{}", "env", "-u", "X", "rm", "-rf", "{}"]) == (
            "rm",
            ["-rf", "{}"],
        )
        assert extract_xargs_target(["--", "rm", "-f"]) == ("rm", ["-f"])
        assert extract_xargs_target(["-n", "1"]) == ("", [])
