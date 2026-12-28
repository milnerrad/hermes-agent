"""Regression for #85795 — search_files fails on any pattern starting with
"-": missing "--" end-of-options separator before the pattern argument,
in both the rg and grep search paths.

`_escape_shell_arg` correctly single-quotes the pattern (a shell
word-splitting concern), but that does nothing to stop `rg`/`grep`
themselves from parsing a leading "-" as an option flag -- only a `--`
separator immediately before the pattern does that.
"""

from __future__ import annotations

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


@pytest.fixture(autouse=True)
def shell_transport(monkeypatch):
    # Command-shape assertions target the shell lane explicitly. The native
    # lane's operand handling is exercised by test_search_native_pcre2.py.
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")


@pytest.fixture
def markdown_checklist_tree(tmp_path):
    """A note vault containing the exact reported repro content."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "Project.md").write_text("- [ ] pending task\n")
    (notes / "Diff.md").write_text("-foo removed line\n")
    return tmp_path


def _grep_ops(root, monkeypatch):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(root)), cwd=str(root))
    monkeypatch.setattr(ops.shell, "has_command", lambda command: command == "grep")
    return ops


def _rg_ops(root, monkeypatch):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(root)), cwd=str(root))
    monkeypatch.setattr(ops.shell, "has_command", lambda command: command == "rg")
    monkeypatch.setattr(ops.shell, "resolve_command", lambda command: "rg" if command == "rg" else None)
    return ops


class TestGrepSearchLeadingDashPattern:
    """The real grep fallback must not treat a leading-"-" pattern as a
    flag -- exercised end-to-end (real grep subprocess, no mocking)."""

    def test_leading_dash_pattern_does_not_error(
        self, markdown_checklist_tree, monkeypatch
    ):
        result = _grep_ops(markdown_checklist_tree, monkeypatch).search(
            "-foo", path=".", target="content"
        )
        assert result.error is None, (
            f"a pattern starting with '-' must not be parsed as a grep "
            f"flag: {result.error!r}"
        )
        assert result.total_count == 1
        assert any("Diff.md" in match.path for match in result.matches)

    def test_leading_dash_pattern_no_longer_reports_invalid_option(
        self, markdown_checklist_tree, monkeypatch
    ):
        """The exact reported symptom: grep's own 'invalid option' error
        text must not appear -- confirms the parsing failure itself is
        gone, independent of whether every character in a given pattern
        happens to match under grep's regex semantics."""
        result = _grep_ops(markdown_checklist_tree, monkeypatch).search(
            "- [ ]", path=".", target="content"
        )
        assert result.error is None
        assert "invalid option" not in str(result.error)


@pytest.mark.parametrize("engine", ["rg", "grep"])
def test_pattern_and_path_operands(markdown_checklist_tree, monkeypatch, engine):
    import shlex
    root = markdown_checklist_tree
    ops = (_rg_ops if engine == "rg" else _grep_ops)(root, monkeypatch)
    calls = []
    real = ops.shell.run

    def capture(command, *args, **kwargs):
        if "-foo" in command:
            calls.append(shlex.split(command))
        return real(command, *args, **kwargs)

    monkeypatch.setattr(ops.shell, "run", capture)
    result = ops.search("-foo", path=".", target="content")
    assert result.error is None and result.total_count == 1, result
    assert calls
    for words in calls:
        pos = words.index("-foo")
        assert words[pos-1:pos+2] == ["-e", "-foo", "--"]


def test_all_three_probe_invocations_include_separator(markdown_checklist_tree, monkeypatch):
    from types import SimpleNamespace
    ops = _rg_ops(markdown_checklist_tree, monkeypatch)
    probes = []

    def capture(words, *args, **kwargs):
        probes.append(words)
        return SimpleNamespace(exit_code=1, stdout="")

    monkeypatch.setattr(ops.searcher, "_run_rg_bounded", capture)
    ops.searcher._zero_match_probe("-fo.o", path=".", file_glob=None)
    assert len(probes) == 3
    for words in probes:
        assert words[-4:-1] == ["-e", ops.shell.quote("-fo.o", translate_path=False), "--"]
