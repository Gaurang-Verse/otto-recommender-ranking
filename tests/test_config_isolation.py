"""A real-OTTO run must never be able to overwrite the synthetic-fixture outputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from recommender.cli import _dataset_label
from recommender.config import load_config

REAL_CONFIGS = ["config/full.yaml", "config/dryrun.yaml"]
# The synthetic outputs, as configured by the fixture run.
SYNTHETIC = load_config("config/fixture.yaml")


def _output_dirs(cfg: dict) -> dict[str, Path]:
    return {
        "results_dir": Path(cfg["evaluation"]["results_dir"]),
        "splits_dir": Path(cfg["data"]["splits_dir"]),
        "artifacts_dir": Path(cfg["serving"]["artifacts_dir"]),
        "item_store_dir": Path(cfg["serving"]["item_store"]).parent,
    }


def _is_inside(child: Path, parent: Path) -> bool:
    return parent.resolve() in child.resolve().parents


def _assert_cannot_overwrite(real: Path, synth: Path, label: str) -> None:
    """The real dir must not be, or contain, the synthetic dir. If it is nested inside it
    (``results/real``), it must be a ``real*`` subdirectory: the synthetic files live directly in
    the synthetic dir, so a real run writing only below ``real*`` cannot touch them."""
    assert real.resolve() != synth.resolve(), f"{label}: {real} IS the synthetic dir {synth}"
    assert not _is_inside(synth, real), f"{label}: synthetic dir {synth} sits inside {real}"
    if _is_inside(real, synth):
        first = real.resolve().relative_to(synth.resolve()).parts[0]
        assert first.startswith("real"), f"{label}: {real} nested in {synth} without 'real' prefix"


@pytest.mark.parametrize("path", REAL_CONFIGS)
def test_real_outputs_are_separate_from_synthetic(path):
    cfg = load_config(path)
    synth = _output_dirs(SYNTHETIC)
    for name, real_dir in _output_dirs(cfg).items():
        target = synth["artifacts_dir" if name == "item_store_dir" else name]
        _assert_cannot_overwrite(real_dir, target, f"{path}:{name}")
        assert "real" in real_dir.as_posix(), f"{path}: {name}={real_dir} lacks a 'real' marker"


def test_dryrun_dirs_differ_from_full_dirs():
    full, dry = (_output_dirs(load_config(p)) for p in REAL_CONFIGS)
    for name in full:
        assert full[name] != dry[name]
        assert not _is_inside(dry[name], full[name])
        assert not _is_inside(full[name], dry[name])


@pytest.mark.parametrize("path", REAL_CONFIGS)
def test_real_configs_are_labelled_real_otto(path):
    assert _dataset_label(load_config(path)) == "real-otto"
    assert _dataset_label(SYNTHETIC) == "synthetic-fixture"


def test_real_configs_use_stride_sampling():
    for path in REAL_CONFIGS:
        data = load_config(path)["data"]
        assert data["sample_mode"] == "stride" and data["session_stride"] >= 2, path
    # The dry run keeps about 1/129 of the sessions, the full run about 1/13.
    assert (
        load_config("config/dryrun.yaml")["data"]["session_stride"]
        > load_config("config/full.yaml")["data"]["session_stride"]
    )


def test_fixture_and_default_keep_prefix_sampling():
    for path in ("config/default.yaml", "config/fixture.yaml"):
        assert load_config(path)["data"]["sample_mode"] == "prefix", path
