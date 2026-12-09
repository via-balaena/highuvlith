"""While a docs page holds a Python example beside its Rust port, the two print the same.

A Rust block marked ``<!-- verify-example -->`` has a Python twin when a classified Python
block follows it directly, marker and fence at its indentation: the pairing
``crates/highuvlith-doc-examples/src/blocks.rs`` uses to find the output the two share. A twin
must be marked ``verify-example``. Each pair is run: the Rust example
by the program ``crates/highuvlith-doc-examples`` builds (``highuvlith-doc-examples
<path:line>``), the Python one as ``test_site_examples.py`` runs it. Both must exit cleanly and
print the same lines, character for character but for trailing spaces and how an exponent is
written: Python's 1.00e+16 and 1.5e-05 are Rust's 1.00e16 and 1.5e-5. A number written
otherwise (360 and 3.60e2, 1 and 1.00) is another print, so the output recorded after the
Python block is what both print.

The program is the one at ``HUV_DOC_EXAMPLES``, else ``<CARGO_TARGET_DIR or target>/debug/
highuvlith-doc-examples``, where ``cargo test -p highuvlith-doc-examples`` builds it. Without
it the test fails rather than skips, and so it does when the program was built from another
version of the block (``--source`` prints the code it was compiled from).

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

from test_site_examples import ROOT, TIMEOUT_S, Block, doc_files, run_block

MARKER_RE = re.compile(r"^[ \t]*<!--\s*(verify-example|example-skip:\s*\S.*)\s*-->\s*$")
#: The fewest Rust examples with a Python twin the pages may hold.
MIN_TWINS = 83


@dataclass
class Twin:
    rust_id: str
    rust_code: str
    python: Block
    python_marker: str


def fence(line: str, lang: str) -> str | None:
    """The indentation of ``line`` if it opens a ```lang fence, else None."""
    m = re.match(r"^([ \t]*)```" + lang + r"\s*$", line)
    return m.group(1) if m else None


def closing(lines: list[str], start: int, indent: str) -> int:
    j = start + 1
    while j < len(lines) and lines[j].rstrip() != indent + "```":
        j += 1
    return j


def leading(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def body(lines: list[str], i: int, indent: str) -> tuple[int, str]:
    """The closing line of the fence opened on line ``i``, and its code, dedented."""
    j = closing(lines, i, indent)
    text = [ln[len(indent):] if ln.startswith(indent) else ln.lstrip() for ln in lines[i + 1 : j]]
    return j, textwrap.dedent("\n".join(text)) + "\n"


def twin_problem(twin: Twin, built: subprocess.CompletedProcess) -> str | None:
    """Why ``twin`` is not compared, given the program's ``--source`` run for it; else None."""
    if twin.python_marker != "verify-example":
        return (
            f"the Python twin of {twin.rust_id} is marked {twin.python_marker!r}: "
            "a Rust port is compared with a verified Python example"
        )
    if built.returncode != 0 or not same_code(built.stdout, twin.rust_code):
        return (
            f"{program()} was built from another version of {twin.rust_id}: "
            f"rebuild it with `cargo test -p highuvlith-doc-examples`\n{built.stderr}"
        )
    return None


def same_code(a: str, b: str) -> bool:
    """The same lines, ignoring trailing spaces and blank lines at either end."""
    return [ln.rstrip() for ln in a.strip("\n").splitlines()] == [ln.rstrip() for ln in b.strip("\n").splitlines()]


def twins(path: Path) -> list[Twin]:
    return twins_in(path, path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8").split("\n"))


def twins_in(path: Path, rel: str, lines: list[str]) -> list[Twin]:
    found = []
    for i, line in enumerate(lines):
        indent = fence(line, "rust")
        if indent is None or i == 0 or not re.match(r"^[ \t]*<!--\s*verify-example\s*-->\s*$", lines[i - 1]):
            continue
        k = closing(lines, i, indent) + 1
        while k < len(lines) and not lines[k].strip():
            k += 1
        marker = MARKER_RE.match(lines[k]) if k + 1 < len(lines) else None
        if marker and leading(lines[k]) == indent and fence(lines[k + 1], "python") == indent:
            _, rust_code = body(lines, i, indent)
            end, python_code = body(lines, k + 1, indent)
            python = Block(path, k + 2, end, indent, "verify", python_code)
            found.append(Twin(f"{rel}:{i + 1}", rust_code, python, marker.group(1).strip()))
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


EXPONENT_RE = re.compile(r"(?<=\d)[eE]\+?(-?)0*(\d)")


def as_rust_writes(line: str) -> str:
    """``line`` without trailing spaces, a number's exponent written as Rust writes it."""
    return EXPONENT_RE.sub(r"e\1\2", line.rstrip())


def same_print(python_out: str, rust_out: str) -> str | None:
    """None if the outputs agree, else the first difference."""
    p_lines = [as_rust_writes(ln) for ln in python_out.strip("\n").splitlines()]
    r_lines = [as_rust_writes(ln) for ln in rust_out.strip("\n").splitlines()]
    if len(p_lines) != len(r_lines):
        return f"{len(p_lines)} lines from Python, {len(r_lines)} from Rust"
    for n, (p, r) in enumerate(zip(p_lines, r_lines), 1):
        if p != r:
            return f"line {n} differs:\n  python: {p}\n  rust:   {r}"
    return None


_TWINS = all_twins()


def test_twins_found():
    assert len(_TWINS) >= MIN_TWINS


def test_the_readme_counts_the_twins():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    counts = re.findall(r"(\d+) of the docs' Python examples have a Rust port", readme)
    assert counts == [str(len(_TWINS))], f"README.md says {counts}; the pages hold {len(_TWINS)} twins"


def test_the_program_is_built():
    assert program().is_file(), (
        f"no {program()}: build it with `cargo test -p highuvlith-doc-examples` "
        "or point HUV_DOC_EXAMPLES at it"
    )


@pytest.mark.parametrize("twin", _TWINS, ids=[t.rust_id for t in _TWINS])
def test_rust_prints_what_python_prints(twin: Twin):
    built = subprocess.run([str(program()), "--source", twin.rust_id], capture_output=True, text=True)
    problem = twin_problem(twin, built)
    assert problem is None, problem
    rust = run_rust(twin.rust_id)
    assert rust.returncode == 0, f"{twin.rust_id} failed:\n{rust.stderr[-4000:]}"
    python = run_block(twin.python)
    assert python.returncode == 0, f"{twin.python.id} failed:\n{python.stderr[-4000:]}"
    difference = same_print(python.stdout, rust.stdout)
    assert difference is None, (
        f"{twin.rust_id} and its Python twin {twin.python.id} print differently: {difference}\n"
        f"--- python ---\n{python.stdout}--- rust ---\n{rust.stdout}"
    )


def test_twins_pair_as_the_rust_parser_does():
    page = [
        "<!-- verify-example -->", "```rust", "a();", "```", "",
        "  <!-- verify-example -->", "```python", "a()", "```",
        "<!-- verify-example -->", "```rust", "b();", "```",
        "<!-- example-skip: a sketch -->", "```python", "b()", "```",
    ]
    found = twins_in(Path("page.md"), "page.md", page)
    # The first pair's marker is indented past the Rust block's: no twin, as in blocks.rs.
    assert [(t.rust_id, t.rust_code, t.python.code, t.python_marker) for t in found] == [
        ("page.md:11", "b();\n", "b()\n", "example-skip: a sketch")
    ]
    assert same_code("a();\n  b();\n", "\na();  \n  b();\n\n")
    assert not same_code("a();\n", "a(); // changed\n")


def test_a_twin_is_compared_only_when_verified_and_built_from_the_page():
    page = [
        "<!-- verify-example -->", "```rust", "a();", "```", "",
        "<!-- verify-example -->", "```python", "a()", "```",
        "<!-- verify-example -->", "```rust", "b();", "```",
        "<!-- example-skip: a sketch -->", "```python", "b()", "```",
    ]
    verified, skipped = twins_in(Path("page.md"), "page.md", page)
    printed = lambda code, rc=0: subprocess.CompletedProcess([], rc, code, "")  # noqa: E731
    assert twin_problem(verified, printed("a();\n")) is None
    stale = twin_problem(verified, printed("a(); // as the page was\n"))
    assert stale is not None and "was built from another version of page.md:2" in stale
    missing = twin_problem(verified, printed("", rc=2))
    assert missing is not None and "was built from another version of page.md:2" in missing
    skip = twin_problem(skipped, printed("b();\n"))
    assert skip is not None and "page.md:11 is marked 'example-skip: a sketch'" in skip


def test_prints_compare_as_written():
    assert same_print("Contrast: 0.0897\n", "Contrast: 0.0897") is None
    assert same_print("Contrast: 0.0897", "Contrast: 0.0898") is not None
    # Only a number's exponent may be written otherwise, as Rust writes it.
    assert same_print("a 1.5e-05", "a 1.5e-5") is None
    assert same_print("a 1.00e+16 s", "a 1.00e16 s") is None
    assert same_print("2e+00 and e+5", "2e0 and e+5") is None
    assert same_print("a 1.00e+16 s", "a 1.90e16 s") is not None
    # The same value written otherwise is another print: Python's %g drops trailing zeros.
    assert same_print("360 W", "3.60e2 W") is not None
    assert same_print("a 1e+16 s", "a 1.00e16 s") is not None
    assert same_print("fraction 1", "fraction 1.00") is not None
    assert same_print("a 0.45", "a 0.450") is not None
    assert same_print("a -0.000", "a 0.000") is not None
    # Spacing counts, but for trailing spaces.
    assert same_print("a  1", "a 1") is not None
    assert same_print("a 1  ", "a 1") is None
    assert same_print("a 1", "b 1") is not None
    assert same_print("a 1\nb 2", "a 1") is not None
