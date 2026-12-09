"""While a docs page holds a Python example beside its Rust port, the two print the same.

A Rust block marked ``<!-- verify-example -->`` has a Python twin when a classified Python
block at its indentation follows it directly. Each pair is run: the Rust example
by the program ``crates/highuvlith-doc-examples`` builds (``highuvlith-doc-examples
<path:line>``), the Python one as ``test_site_examples.py`` runs it. Both must exit cleanly and
print the same lines, the same text, and every number equal to its twin's to the digits printed:
within one unit in the last printed place of the coarser of the two.

The program is the one at ``HUV_DOC_EXAMPLES``, else ``<CARGO_TARGET_DIR or target>/debug/
highuvlith-doc-examples``, where ``cargo test -p highuvlith-doc-examples`` builds it. Without
it the test fails rather than skips.

Block ids (``path:line``) count lines as the Rust program does: split at ``\\n``.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

from test_site_examples import NUM_RE, ROOT, TIMEOUT_S, Block, doc_files, run_block

MARKER_RE = re.compile(r"^[ \t]*<!--\s*(verify-example|example-skip:\s*\S.*)\s*-->\s*$")
#: The fewest Rust examples with a Python twin the pages may hold.
MIN_TWINS = 23


@dataclass
class Twin:
    rust_id: str
    python: Block


def fence(line: str, lang: str) -> str | None:
    """The indentation of ``line`` if it opens a ```lang fence, else None."""
    m = re.match(r"^([ \t]*)```" + lang + r"\s*$", line)
    return m.group(1) if m else None


def closing(lines: list[str], start: int, indent: str) -> int:
    j = start + 1
    while j < len(lines) and lines[j].rstrip() != indent + "```":
        j += 1
    return j


def python_block(path: Path, lines: list[str], i: int, indent: str) -> Block:
    j = closing(lines, i, indent)
    body = [ln[len(indent):] if ln.startswith(indent) else ln.lstrip() for ln in lines[i + 1 : j]]
    return Block(path, i + 1, j, indent, "verify", textwrap.dedent("\n".join(body)) + "\n")


def twins(path: Path) -> list[Twin]:
    lines = path.read_text(encoding="utf-8").split("\n")
    rel = path.relative_to(ROOT).as_posix()
    found = []
    for i, line in enumerate(lines):
        indent = fence(line, "rust")
        if indent is None or i == 0 or not re.match(r"^[ \t]*<!--\s*verify-example\s*-->\s*$", lines[i - 1]):
            continue
        k = closing(lines, i, indent) + 1
        while k < len(lines) and not lines[k].strip():
            k += 1
        if (
            k + 1 < len(lines)
            and MARKER_RE.match(lines[k])
            and fence(lines[k + 1], "python") == indent
        ):
            found.append(Twin(f"{rel}:{i + 1}", python_block(path, lines, k + 1, indent)))
    return found


def all_twins() -> list[Twin]:
    return [t for f in doc_files() for t in twins(f)]


def program() -> Path:
    given = os.environ.get("HUV_DOC_EXAMPLES")
    if given:
        return Path(given)
    target = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target")
    return target / "debug" / "highuvlith-doc-examples"


def run_rust(rust_id: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            return subprocess.run(
                [str(program()), rust_id], cwd=tmp, capture_output=True, text=True, timeout=TIMEOUT_S
            )
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(exc.cmd, -1, exc.stdout or "", f"timed out after {TIMEOUT_S:.0f} s")


def last_place(token: str) -> float:
    """One unit in the last printed place of a number as NUM_RE finds it."""
    mantissa, _, exponent = token.lower().partition("e")
    decimals = len(mantissa.partition(".")[2])
    return 10.0 ** ((int(exponent) if exponent else 0) - decimals)


def same_print(python_out: str, rust_out: str) -> str | None:
    """None if the outputs agree, else the first difference."""
    p_lines, r_lines = python_out.strip().splitlines(), rust_out.strip().splitlines()
    if len(p_lines) != len(r_lines):
        return f"{len(p_lines)} lines from Python, {len(r_lines)} from Rust"
    for n, (p, r) in enumerate(zip(p_lines, r_lines), 1):
        p_norm, r_norm = " ".join(p.split()), " ".join(r.split())
        if NUM_RE.sub("#", p_norm) != NUM_RE.sub("#", r_norm):
            return f"line {n} differs in text:\n  python: {p}\n  rust:   {r}"
        for a, b in zip(NUM_RE.findall(p_norm), NUM_RE.findall(r_norm)):
            # One unit, and a hair more for the subtraction's own rounding.
            if abs(float(a) - float(b)) > max(last_place(a), last_place(b)) * (1 + 1e-9):
                return f"line {n}: {a} (Python) and {b} (Rust) differ by more than the last digit printed"
    return None


_TWINS = all_twins()


def test_twins_found():
    assert len(_TWINS) >= MIN_TWINS


def test_the_program_is_built():
    assert program().is_file(), (
        f"no {program()}: build it with `cargo test -p highuvlith-doc-examples` "
        "or point HUV_DOC_EXAMPLES at it"
    )


@pytest.mark.parametrize("twin", _TWINS, ids=[t.rust_id for t in _TWINS])
def test_rust_prints_what_python_prints(twin: Twin):
    rust = run_rust(twin.rust_id)
    assert rust.returncode == 0, f"{twin.rust_id} failed:\n{rust.stderr[-4000:]}"
    python = run_block(twin.python)
    assert python.returncode == 0, f"{twin.python.id} failed:\n{python.stderr[-4000:]}"
    difference = same_print(python.stdout, rust.stdout)
    assert difference is None, (
        f"{twin.rust_id} and its Python twin {twin.python.id} print differently: {difference}\n"
        f"--- python ---\n{python.stdout}--- rust ---\n{rust.stdout}"
    )


def test_numbers_compare_to_the_last_digit_printed():
    assert last_place("0.4545") == pytest.approx(1e-4)
    assert last_place("1.23e-05") == pytest.approx(1e-7)
    assert last_place("349") == 1.0
    assert same_print("Contrast: 0.0897", "Contrast: 0.0898") is None
    assert same_print("Contrast: 0.0897", "Contrast: 0.0899") is not None
    assert same_print("a 1.5e-05", "a 1.5e-5") is None
    assert same_print("a 1", "b 1") is not None
    assert same_print("a 1\nb 2", "a 1") is not None
