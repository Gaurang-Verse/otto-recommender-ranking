"""EVAL.md / PROGRESS.md numbers match results/ (scripts/check_docs_numbers.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path("scripts")
sys.path.insert(0, str(SCRIPTS.resolve()))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check = _load("check_docs_numbers")
render = _load("render_eval_tables")


def _all(r):
    return render.render(
        *render.load(r), repro=render.load_repro(r), evidence=render.load_evidence(r)
    )


def test_docs_numbers_match_results(capsys):
    assert check.main([]) == 0, capsys.readouterr().out


def test_checker_detects_a_wrong_ladder_number(tmp_path):
    for name in ("EVAL.md", "PROGRESS.md", "README.md", "FAILURES.md", "DECISIONS.md"):
        text = Path(name).read_text()
        if name == "EVAL.md":
            text = text.replace("| popularity | 0.163 |", "| popularity | 0.999 |", 1)
        (tmp_path / name).write_text(text)
    assert check.main(["--root", str(tmp_path)]) == 1


def test_checker_detects_hand_typed_number(tmp_path):
    for name in ("EVAL.md", "PROGRESS.md", "README.md", "FAILURES.md", "DECISIONS.md"):
        text = Path(name).read_text()
        if name == "FAILURES.md":
            text += "\nWe measured 0.123456 somewhere.\n"
        (tmp_path / name).write_text(text)
    assert check.main(["--root", str(tmp_path)]) == 1


def test_renderer_is_deterministic():
    r = Path("results")
    a = _all(r)
    b = _all(r)
    assert a == b


@pytest.mark.parametrize("section", render.SECTIONS)
def test_every_section_renders(section):
    r = Path("results")
    assert _all(r)[section].strip()
