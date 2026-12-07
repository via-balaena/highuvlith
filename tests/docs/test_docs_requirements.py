"""The docs toolchain is pinned twice: by ``docs/requirements-docs.txt``, which the guide's
``pip install -r`` reads, and by ``pyproject.toml``'s ``docs`` dependency group, which uv.lock
locks with everything it pulls in and Tentzhen's fork's Quality Gate installs. Both name the same
packages at the same versions.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _pins(lines: list[str]) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!-]+)", line)
        assert m, f"not an exact pin: {line!r}"
        name = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        assert name not in pins, f"{name} pinned twice"
        pins[name] = m.group(2)
    return pins


def test_the_docs_group_pins_what_requirements_docs_pins() -> None:
    txt = _pins((ROOT / "docs" / "requirements-docs.txt").read_text().splitlines())
    group = _pins(tomllib.loads((ROOT / "pyproject.toml").read_text())["dependency-groups"]["docs"])
    assert txt, "docs/requirements-docs.txt pins nothing"
    assert group == txt


def test_an_unpinned_or_different_line_is_refused() -> None:
    import pytest

    with pytest.raises(AssertionError, match="not an exact pin"):
        _pins(["mkdocs>=1.6"])
    with pytest.raises(AssertionError, match="pinned twice"):
        _pins(["Markdown==3.11", "markdown==3.11"])
    assert _pins(["mkdocs==1.6.1  # a comment", "", "# only a comment"]) == {"mkdocs": "1.6.1"}
    assert _pins(["Pygments==2.21.0"]) != _pins(["Pygments==2.21.1"])
