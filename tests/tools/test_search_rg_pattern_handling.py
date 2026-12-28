"""Regression tests for targeted ripgrep PCRE2 fallback."""

import shlex
from unittest.mock import Mock

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.models import ExecuteResult
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.search import _FILE_ROW_MARK, _rg_diagnostic_requires_pcre2

PARSER_ERROR = (
    "rg: regex parse error:\n"
    "error: look-around, including look-ahead and look-behind, is not supported\n"
    "consider enabling PCRE2 with the --pcre2 flag, which can handle "
    "backreferences and look-around."
)


@pytest.fixture(autouse=True)
def shell_transport(monkeypatch):
    # Command-shape cases exercise the backend shell. Native cases opt back in.
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")


def _ops(root):
    return ShellFileOperations(LocalEnvironment(cwd=str(root)), cwd=str(root))


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "a.txt").write_text("alpha foo omega\nalpha bar omega\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.py").write_text("alpha foo foo omega\n")
    return tmp_path


def _rg(ops, pattern, root, **kwargs):
    return ops.searcher._search_with_rg(
        pattern,
        str(root),
        kwargs.get("file_glob"),
        kwargs.get("limit", 50),
        kwargs.get("offset", 0),
        kwargs.get("output_mode", "content"),
        kwargs.get("context", 0),
        rg_executable="rg",  # command-shape tests bypass executable discovery
    )


def test_ordinary_rust_regex_keeps_single_fast_path(corpus, monkeypatch):
    ops = _ops(corpus)
    commands = []
    original = ops.shell.run

    def capture(command, *args, **kwargs):
        commands.append(command)
        return original(command, *args, **kwargs)

    monkeypatch.setattr(ops.shell, "run", capture)
    result = _rg(ops, r"alpha (foo|bar)", corpus)

    assert result.error is None
    assert result.total_count == 3
    assert len(commands) == 1
    assert "--pcre2" not in commands[0]


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        (r"alpha (?=foo)", 2),
        (r"alpha (foo) \1 omega", 1),
    ],
)
def test_unsupported_rust_regex_retries_once_with_pcre2(corpus, pattern, expected):
    result = _rg(_ops(corpus), pattern, corpus)

    assert result.error is None
    assert result.total_count == expected


def test_rg_without_pcre2_is_probed_once_and_not_retried(corpus, monkeypatch):
    ops = _ops(corpus)
    commands = []

    def no_pcre2(command, *args, **kwargs):
        commands.append(command)
        if " --pcre2-version" in command:
            return ExecuteResult(stdout="PCRE2 is not available", exit_code=2)
        return ExecuteResult(stdout=PARSER_ERROR, exit_code=2)

    monkeypatch.setattr(ops.shell, "run", no_pcre2)

    first = _rg(ops, r"alpha (?=foo)", corpus)
    second = _rg(ops, r"alpha (?=foo)", corpus)

    assert first.error is not None
    assert second.error is not None
    assert sum(" --pcre2-version" in command for command in commands) == 1
    assert not any(" --pcre2 " in command for command in commands)


def test_invalid_regex_preserves_normal_error_without_pcre2_retry(corpus, monkeypatch):
    ops = _ops(corpus)
    commands = []
    original = ops.shell.run

    def capture(command, *args, **kwargs):
        commands.append(command)
        return original(command, *args, **kwargs)

    monkeypatch.setattr(ops.shell, "run", capture)
    result = _rg(ops, "[", corpus)

    assert result.error is not None
    assert len(commands) == 1
    assert "--pcre2" not in commands[0]


def test_trigger_phrase_inside_pattern_does_not_enable_pcre2(corpus, monkeypatch):
    ops = _ops(corpus)
    commands = []
    original = ops.shell.run

    def capture(command, *args, **kwargs):
        commands.append(command)
        return original(command, *args, **kwargs)

    monkeypatch.setattr(ops.shell, "run", capture)
    pattern = r"(?P<x>a)(?P=x)(?# backreferences are not supported)"
    result = _rg(ops, pattern, corpus)

    assert result.error is not None
    assert len(commands) == 1
    assert "--pcre2" not in commands[0]


def test_recommendation_reflow_still_enables_pcre2():
    diagnostic = (
        "rg: regex parse error:\n"
        "error: backreferences are not supported\n"
        "consider enabling PCRE2 with the --pcre2 flag, which can handle\n"
        "backreferences and look-around."
    )
    assert _rg_diagnostic_requires_pcre2(diagnostic)


def test_indented_echoed_error_line_does_not_enable_pcre2():
    diagnostic = (
        "rg: regex parse error:\n"
        "    error: backreferences are not supported\n"
        "    consider enabling PCRE2 with the --pcre2 flag\n"
        "error: unclosed character class"
    )
    assert not _rg_diagnostic_requires_pcre2(diagnostic)


@pytest.mark.parametrize(
    "trigger",
    [
        "error: backreferences are not supported",
        "error: look-around, including look-ahead and look-behind, is not supported",
    ],
)
def test_trigger_phrase_in_multiline_missing_path_does_not_enable_pcre2(
    corpus, monkeypatch, trigger
):
    ops = _ops(corpus)
    commands = []
    original = ops.shell.run

    def capture(command, *args, **kwargs):
        commands.append(command)
        return original(command, *args, **kwargs)

    monkeypatch.setattr(ops.shell, "run", capture)
    missing = corpus / f"prefix\n{trigger}\nsuffix"
    result = _rg(ops, "alpha", missing)

    assert result.error is not None
    assert len(commands) == 1
    assert "--pcre2" not in commands[0]


def test_pcre2_retry_preserves_offset_and_limit(corpus, monkeypatch):
    ops = _ops(corpus)
    commands = []
    payload = (
        f"{corpus / 'a.txt'}:1:alpha foo omega\n"
        f"{corpus / 'sub' / 'b.py'}:1:alpha foo foo omega\n"
    )

    def deterministic_retry(command, *args, **kwargs):
        commands.append(command)
        if " --pcre2 " in command:
            return ExecuteResult(stdout=payload, exit_code=0)
        return ExecuteResult(stdout=PARSER_ERROR, exit_code=2)

    monkeypatch.setattr(ops.shell, "run", deterministic_retry)
    monkeypatch.setattr(ops.searcher, "_rg_supports_pcre2", lambda _executable="rg": True)

    result = _rg(
        ops,
        r"alpha (?=foo)",
        corpus,
        limit=1,
        offset=1,
    )

    assert result.error is None
    assert result.total_count == 2
    assert len(result.matches) == 1
    assert result.matches[0].path.endswith("sub/b.py")
    assert len(commands) == 2
    # offset + limit + one sentinel row to detect truncation, on both passes.
    assert all("head -n 3" in command for command in commands)
    assert not result.truncated


def test_pcre2_retry_reuses_original_shell_template_and_timeout(corpus, monkeypatch):
    ops = _ops(corpus)
    calls = []
    original = ops.shell.run

    def capture(command, *args, **kwargs):
        calls.append((command, kwargs.get("timeout")))
        return original(command, *args, **kwargs)

    monkeypatch.setattr(ops.shell, "run", capture)
    result = _rg(ops, r"alpha (?=foo)", corpus)

    assert result.error is None
    search_calls = [call for call in calls if " --pcre2-version" not in call[0]]
    assert len(calls) == 3 and calls[1] == ("set -o pipefail; rg --pcre2-version | head -n 10", 5)
    assert len(search_calls) == 2
    assert search_calls[1][0] == search_calls[0][0].replace("rg ", "rg --pcre2 ", 1)
    assert search_calls[0][1] == search_calls[1][1] == 60


def test_pcre2_retry_preserves_glob_context_and_path(corpus):
    result = _rg(
        _ops(corpus),
        r"alpha (?=foo)",
        corpus,
        file_glob="*.py",
        context=1,
    )

    assert result.error is None
    assert result.total_count == 1
    assert all(match.path.endswith("b.py") for match in result.matches)


@pytest.mark.parametrize("mode,row", [
    ("content", "file name:1:alpha"),
    ("files_only", _FILE_ROW_MARK + "file name"),
    ("count", "file name:1"),
])
def test_partial_parser_output_never_discards_payload_or_retries(corpus, mode, row):
    ops = _ops(corpus)
    ops.shell.run = Mock(return_value=ExecuteResult(stdout=f"{PARSER_ERROR}\n{row}\n", exit_code=2))
    result = _rg(ops, "alpha (?=foo)", corpus, output_mode=mode)
    ops.shell.run.assert_called_once()
    assert result.error is None and result.total_count == 1
    assert "incomplete" in result.warning
    if mode == "files_only":
        assert result.files == ["file name"]
    elif mode == "count":
        assert result.counts == {"file name": 1}
    else:
        assert result.matches[0].content == "alpha"


@pytest.mark.parametrize("status,diagnostic", [
    (2, PARSER_ERROR.replace("rg: regex parse error:", "rg: missing path:")),
    (2, PARSER_ERROR.split("consider")[0]),
    (1, PARSER_ERROR),
])
def test_only_exit_two_parser_diagnostic_with_recommendation_can_retry(corpus, status, diagnostic):
    ops = _ops(corpus)
    ops.shell.run = Mock(return_value=ExecuteResult(stdout=diagnostic, exit_code=status))
    result = _rg(ops, "alpha", corpus)
    ops.shell.run.assert_called_once()
    assert (result.error is not None) == (status == 2)
    assert result.total_count == 0


@pytest.mark.parametrize("native", [False, True])
def test_retry_marks_file_rows_and_preserves_dashy_operands(corpus, monkeypatch, native):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", str(int(native)))
    ops = _ops(corpus)
    path = "-file with spaces.txt"
    (corpus / path).write_text("--alpha foo\n")
    pattern = "--alpha (?=foo)"
    seen = []
    if native:
        run = ops.searcher._run_rg_native

        def capture(words, limit, timeout, **kw):
            seen.append((shlex.split(" ".join(words)), limit, timeout, kw))
            return run(words, limit, timeout, **kw)

        monkeypatch.setattr(ops.searcher, "_run_rg_native", capture)
    else:
        run = ops.shell.run

        def capture(command, **kw):
            if " --pcre2-version" not in command:
                seen.append((shlex.split(command.split(" | ")[0]), command, kw))
            return run(command, **kw)

        monkeypatch.setattr(ops.shell, "run", capture)
    result = _rg(ops, pattern, path, output_mode="files_only", limit=1)
    assert result.error is None and result.files == [path], result
    if native:
        # Capability discovery uses the same bounded transport, without row marks.
        assert len(seen) == 3
        assert seen.pop(1) == (["rg", "--pcre2-version"], 10, 5, {"merge_stderr": True, "row_mark": ""})
    assert len(seen) == 2
    assert "--pcre2" not in seen[0][0] and "--pcre2" in seen[1][0]
    for call in seen:
        assert call[0][-4:] == ["-e", pattern, "--", path]
        if native:
            assert call[1:] == (2, 60, {"merge_stderr": True, "row_mark": _FILE_ROW_MARK})
        else:
            assert _FILE_ROW_MARK in call[1] and "head -n 2" in call[1]
            assert call[2]["timeout"] == 60


@pytest.mark.parametrize("native", [False, True])
def test_retry_context_and_long_line_use_the_matching_engine(corpus, monkeypatch, native):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", str(int(native)))
    ops = _ops(corpus)
    result = _rg(ops, "alpha (?=foo)", corpus, file_glob="*.txt", context=1)
    assert result.error is None and result.total_count == 2, result
    assert [(m.line_number, m.content) for m in result.matches] == [
        (1, "alpha foo omega"), (2, "alpha bar omega")]
    target = corpus / "long path.txt"
    target.write_text("x" * 3500 + "--needle HERE\n")
    result = _rg(ops, "--needle (?=HERE)", target)
    assert result.error is None and result.total_count == 1, result
    assert "--needle HERE" in result.matches[0].content
    assert len(result.matches[0].content) <= 500


def test_zero_match_and_hidden_probes_keep_operands_without_pcre_retry(corpus, monkeypatch):
    ops = _ops(corpus)
    monkeypatch.setattr(ops.shell, "resolve_command", lambda name: "rg")
    monkeypatch.setattr(ops.shell, "has_command", lambda name: name == "rg")
    ops.shell.run = Mock(wraps=ops.shell.run)
    pattern = "--missing (?=foo)"
    result = ops.search(pattern, path=str(corpus))
    assert result.error is None and result.total_count == 0 and not result.matches, result
    assert not ops.searcher.hidden_match_counts(pattern, str(corpus), None)
    commands = [shlex.split(call.args[0]) for call in ops.shell.run.call_args_list if pattern in call.args[0]]
    assert sum("--pcre2" in words for words in commands) == 1
    probes = [words for words in commands if "--count-matches" in words or "--count" in words]
    assert len(probes) == 4
    for words in probes:
        assert "--pcre2" not in words
        i = words.index("-e")
        assert words[i:i+4] == ["-e", pattern, "--", str(corpus)]


def test_native_missing_cwd_never_treats_dash_pattern_as_root(corpus, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1")
    missing = corpus / "removed"
    missing.mkdir()
    ops = _ops(missing)
    missing.rmdir()
    target = corpus / "file name.txt"
    target.write_text("--\n")
    result = _rg(ops, "--", target)
    assert result.error is None and result.total_count == 1, result
    refused = _rg(ops, "--", target.name)
    assert "was not searched" in refused.error and str(missing) in refused.error


def test_native_missing_cwd_absolute_search_still_probes_pcre2(corpus, monkeypatch):
    """A version probe has no relative root and must not cache a lost cwd as no PCRE2."""
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1")
    missing = corpus / "removed"
    missing.mkdir()
    ops = _ops(missing)
    missing.rmdir()
    result = _rg(ops, "alpha (?=foo)", corpus / "a.txt")
    assert result.error is None and result.total_count == 1, result
