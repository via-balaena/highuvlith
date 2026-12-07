#!/usr/bin/env python3
"""Fail a Quality Gate step when a test it ran did not simply pass.

Tentzhen's fork. pytest and `node --test` exit 0 when a test skips, so a test that skips for a
missing package, binary or file would pass the gate unseen. This reads the logs a step wrote:

  --pytest LOG   a pytest run's output, made with -rs. Its last line must be pytest's summary,
                 with a test passed and no count but passed, skipped and warnings; its "N
                 skipped" must equal the skips -rs listed, each with a reason --allow gives.
  --node LOG     a `node --test` run's output: one summary, with a test passed, "ℹ skipped 0"
                 and "ℹ todo 0".
  --gates LOG    scripts/docs_gates.sh's output: no gate printed "skip", and the last line is
                 "== RESULT: 0 failed gate(s)".
  --allow TEXT   a skip reason, word for word, that any --pytest log may list.

A log that is missing or empty fails, and so does one without the lines read here. Colour codes
are removed first. One line per problem is printed; the exit status is 1 if there is any.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
PYTEST_SUMMARY = re.compile(r"^=*\s*((?:\d+ [a-z]+, )*\d+ [a-z]+) in [0-9.]+s(?: \([0-9:]+\))?\s*=*$")
PYTEST_COUNT = re.compile(r"(\d+) ([a-z]+)")
PYTEST_PLAIN = {"passed", "skipped", "warning", "warnings"}
PYTEST_SKIP = re.compile(r"^SKIPPED \[(\d+)\] (\S+?:\d+): (.*)$")
NODE_SUMMARY = re.compile(r"^ℹ (tests|pass|skipped|todo) (\d+)$")
GATE_SKIP = re.compile(r"^\s+skip\b")
GATE_RESULT = "== RESULT: 0 failed gate(s)"


def read_lines(path: Path) -> list[str] | str:
    """The log's lines without colour codes, or the problem that stops reading it."""
    if not path.is_file():
        return f"{path}: no such log"
    text = ANSI.sub("", path.read_text(encoding="utf-8", errors="replace"))
    lines = [line.rstrip() for line in text.splitlines()]
    if not any(lines):
        return f"{path}: empty"
    return lines


def check_pytest(path: Path, allowed: set[str]) -> list[str]:
    lines = read_lines(path)
    if isinstance(lines, str):
        return [lines]
    last = [line for line in lines if line.strip()][-1].strip()
    summary = PYTEST_SUMMARY.match(last)
    if not summary:
        return [f"{path}: the last line is not pytest's summary: {last!r}"]
    counts = {word: int(n) for n, word in PYTEST_COUNT.findall(summary.group(1))}
    problems = [f"{path}: {n} {word}" for word, n in counts.items() if word not in PYTEST_PLAIN and n]
    if not counts.get("passed"):
        problems.append(f"{path}: no test passed")
    listed = 0
    for line in lines:
        skip = PYTEST_SKIP.match(line)
        if skip:
            listed += int(skip.group(1))
            if skip.group(3) not in allowed:
                problems.append(f"{path}: skipped at {skip.group(2)}: {skip.group(3)}")
    if listed != counts.get("skipped", 0):
        problems.append(f"{path}: {counts.get('skipped', 0)} skipped, {listed} listed (run pytest with -rs)")
    return problems


def check_node(path: Path) -> list[str]:
    lines = read_lines(path)
    if isinstance(lines, str):
        return [lines]
    found: dict[str, list[int]] = {}
    for line in lines:
        summary = NODE_SUMMARY.match(line)
        if summary:
            found.setdefault(summary.group(1), []).append(int(summary.group(2)))
    problems = [f"{path}: {len(found.get(key, []))} 'ℹ {key}' lines, not one"
                for key in ("tests", "pass", "skipped", "todo") if len(found.get(key, [])) != 1]
    if problems:
        return problems
    if not found["pass"][0]:
        problems.append(f"{path}: no test passed")
    problems += [f"{path}: {found[key][0]} {key}" for key in ("skipped", "todo") if found[key][0]]
    return problems


def check_gates(path: Path) -> list[str]:
    lines = read_lines(path)
    if isinstance(lines, str):
        return [lines]
    problems, gate = [], "before the first gate"
    for line in lines:
        if line.startswith("== "):
            gate = line
        elif GATE_SKIP.match(line):
            problems.append(f"{path}: {line.strip()} ({gate})")
    last = [line for line in lines if line.strip()][-1].strip()
    if last != GATE_RESULT:
        problems.append(f"{path}: the last line is {last!r}, not {GATE_RESULT!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pytest", action="append", default=[], type=Path, metavar="LOG")
    parser.add_argument("--node", action="append", default=[], type=Path, metavar="LOG")
    parser.add_argument("--gates", action="append", default=[], type=Path, metavar="LOG")
    parser.add_argument("--allow", action="append", default=[], metavar="TEXT")
    args = parser.parse_args(argv)
    if not (args.pytest or args.node or args.gates):
        parser.error("give at least one log")
    problems: list[str] = []
    for path in args.pytest:
        problems += check_pytest(path, set(args.allow))
    for path in args.node:
        problems += check_node(path)
    for path in args.gates:
        problems += check_gates(path)
    for problem in problems:
        print(problem)
    read = len(args.pytest) + len(args.node) + len(args.gates)
    print(f"check_skips: {read} log(s) read, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
