"""Tests for scripts/check_skips.py (run: python -m pytest scripts -q). Tentzhen's fork.

The pytest and node logs are made by running the installed pytest and node on planted tests, so
the formats read are the ones the tools print, not a copy of them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_skips as cs  # noqa: E402

PLANTED = '''
import pytest

def test_passes():
    pass

def test_planted_skip():
    pytest.skip("planted reason")
'''

PASSING = '''
def test_one():
    pass

def test_two():
    pass
'''

XFAILING = '''
import pytest

def test_passes():
    pass

@pytest.mark.xfail(reason="planted")
def test_fails_as_marked():
    assert False
'''


def pytest_log(tmp_path: Path, source: str, *flags: str) -> Path:
    """Run the installed pytest on `source` alone and keep what it printed."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_planted.py").write_text(source)
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-c", str(tmp_path / "pytest.ini"),
         *flags, str(tmp_path / "test_planted.py")],
        cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "PY_COLORS": "0"},
    )
    log = tmp_path / "pytest.log"
    log.write_text(run.stdout + run.stderr)
    return log


def node_log(tmp_path: Path, source: str) -> Path:
    """Run the installed node's test runner on `source` alone and keep what it printed."""
    node = shutil.which(os.environ.get("NODE", "node"))
    assert node, "node is needed (gate 4 runs node --test too)"
    (tmp_path / "planted.test.mjs").write_text(source)
    run = subprocess.run([node, "--test", str(tmp_path / "planted.test.mjs")], cwd=tmp_path,
                         capture_output=True, text=True)
    log = tmp_path / "node.log"
    log.write_text(run.stdout + run.stderr)
    return log


# --- pytest ------------------------------------------------------------------------------------


def test_a_listed_skip_is_a_problem_naming_its_reason(tmp_path):
    log = pytest_log(tmp_path, PLANTED, "-q", "-rs")
    assert cs.check_pytest(log, set()) == [f"{log}: skipped at test_planted.py:8: planted reason"]


def test_an_allowed_reason_passes_word_for_word_only(tmp_path):
    log = pytest_log(tmp_path, PLANTED, "-q", "-rs")
    assert cs.check_pytest(log, {"planted reason"}) == []
    assert cs.check_pytest(log, {"planted"}) == [f"{log}: skipped at test_planted.py:8: planted reason"]


def test_a_skip_without_rs_is_unlisted(tmp_path):
    log = pytest_log(tmp_path, PLANTED, "-q")
    assert cs.check_pytest(log, {"planted reason"}) == [f"{log}: 1 skipped, 0 listed (run pytest with -rs)"]


def test_verbose_output_reads_the_same(tmp_path):
    log = pytest_log(tmp_path, PLANTED, "-v", "-rs")
    assert log.read_text().rstrip().splitlines()[-1].startswith("=")
    assert cs.check_pytest(log, set()) == [f"{log}: skipped at test_planted.py:8: planted reason"]


def test_colour_codes_do_not_hide_a_skip(tmp_path):
    log = pytest_log(tmp_path, PLANTED, "-q", "-rs", "--color=yes")
    assert "\x1b[" in log.read_text()
    assert cs.check_pytest(log, set()) == [f"{log}: skipped at test_planted.py:8: planted reason"]


def test_a_run_that_only_passes_has_no_problem(tmp_path):
    log = pytest_log(tmp_path, PASSING, "-q", "-rs")
    assert log.read_text().rstrip().splitlines()[-1].startswith("2 passed in ")
    assert cs.check_pytest(log, set()) == []


def test_an_xfailed_test_is_a_problem(tmp_path):
    log = pytest_log(tmp_path, XFAILING, "-q", "-rs")
    assert cs.check_pytest(log, set()) == [f"{log}: 1 xfailed"]


def test_a_run_where_nothing_passed_is_a_problem(tmp_path):
    log = tmp_path / "pytest.log"
    log.write_text("SKIPPED [2] t.py:3: planted reason\n2 skipped in 0.01s\n")
    assert cs.check_pytest(log, {"planted reason"}) == [f"{log}: no test passed"]


@pytest.mark.parametrize("text, problem", [
    (None, "no such log"),
    ("", "empty"),
    ("\n\n", "empty"),
    ("........\n", "the last line is not pytest's summary: '........'"),
    ("no tests ran in 0.01s\n", "the last line is not pytest's summary: 'no tests ran in 0.01s'"),
])
def test_a_log_without_its_summary_is_a_problem(tmp_path, text, problem):
    log = tmp_path / "pytest.log"
    if text is not None:
        log.write_text(text)
    assert cs.check_pytest(log, set()) == [f"{log}: {problem}"]


# --- node --------------------------------------------------------------------------------------


def test_node_skip_and_todo_are_problems(tmp_path):
    log = node_log(tmp_path, 'import { test } from "node:test";\n'
                             'test("passes", () => {});\n'
                             'test.skip("planted skip", () => {});\n'
                             'test.todo("planted todo");\n')
    assert cs.check_node(log) == [f"{log}: 1 skipped", f"{log}: 1 todo"]


def test_node_run_that_only_passes_has_no_problem(tmp_path):
    log = node_log(tmp_path, 'import { test } from "node:test";\ntest("passes", () => {});\n')
    assert cs.check_node(log) == []


def test_node_log_without_its_summary_is_a_problem(tmp_path):
    log = tmp_path / "node.log"
    log.write_text("✔ passes (0.5ms)\nℹ tests 1\nℹ pass 1\n")
    assert cs.check_node(log) == [f"{log}: 0 'ℹ skipped' lines, not one", f"{log}: 0 'ℹ todo' lines, not one"]


def test_node_log_with_two_summaries_is_a_problem(tmp_path):
    log = tmp_path / "node.log"
    log.write_text("ℹ tests 1\nℹ pass 1\nℹ skipped 0\nℹ todo 0\n"
                   "ℹ tests 2\nℹ pass 1\nℹ skipped 1\nℹ todo 0\n")
    assert cs.check_node(log) == [f"{log}: 2 'ℹ {key}' lines, not one" for key in ("tests", "pass", "skipped", "todo")]


def test_node_run_where_nothing_passed_is_a_problem(tmp_path):
    log = tmp_path / "node.log"
    log.write_text("ℹ tests 0\nℹ pass 0\nℹ skipped 0\nℹ todo 0\n")
    assert cs.check_node(log) == [f"{log}: no test passed"]


# --- docs_gates.sh -----------------------------------------------------------------------------

GATES_OK = "== 1 mkdocs build --strict (CI=true)\n   ok\n== 2b badge lint\n   ok (0 errors)\n== RESULT: 0 failed gate(s)\n"


def test_gates_that_all_ran_have_no_problem(tmp_path):
    log = tmp_path / "gates.log"
    log.write_text(GATES_OK)
    assert cs.check_gates(log) == []


def test_a_gate_that_skipped_is_a_problem_naming_the_gate(tmp_path):
    log = tmp_path / "gates.log"
    log.write_text(GATES_OK.replace("   ok (0 errors)", "   skip (script absent)"))
    assert cs.check_gates(log) == [f"{log}: skip (script absent) (== 2b badge lint)"]


def test_gates_must_end_with_no_failed_gate(tmp_path):
    log = tmp_path / "gates.log"
    log.write_text(GATES_OK.replace("0 failed", "1 failed"))
    assert cs.check_gates(log) == [f"{log}: the last line is '== RESULT: 1 failed gate(s)', not '{cs.GATE_RESULT}'"]
    log.write_text(GATES_OK.replace("== RESULT: 0 failed gate(s)\n", ""))
    assert cs.check_gates(log) == [f"{log}: the last line is 'ok (0 errors)', not '{cs.GATE_RESULT}'"]


# --- the command -------------------------------------------------------------------------------


def test_the_exit_status_says_whether_there_was_a_problem(tmp_path, capsys):
    good = tmp_path / "gates.log"
    good.write_text(GATES_OK)
    assert cs.main(["--gates", str(good)]) == 0
    assert cs.main(["--gates", str(good), "--pytest", str(tmp_path / "missing.log")]) == 1
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"{tmp_path / 'missing.log'}: no such log", "check_skips: 2 log(s) read, 1 problem(s)"]


def test_no_log_is_refused():
    with pytest.raises(SystemExit) as refused:
        cs.main([])
    assert refused.value.code == 2
