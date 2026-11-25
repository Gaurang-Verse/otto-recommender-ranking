"""Configuration loading.

Runs are configuration-driven. A YAML file under ``config/`` defines every run parameter,
model name and limit. A config may ``extends:`` a base file; keys are deep-merged with the
child taking precedence. The resolved config is exposed as a plain, typed object.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from recommender import runtime


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving a single-level ``extends`` chain.

    Paths in ``extends`` are resolved relative to the repository root (the current working
    directory for CLI/scripts), matching how the project is run.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    parent = cfg.get("extends")
    if parent:
        base = load_config(parent)
        cfg = _deep_merge(base, cfg)
    cfg.pop("extends", None)
    runtime.configure(cfg)
    return cfg


def get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Read ``cfg['a']['b']['c']`` via the dotted key ``'a.b.c'``."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
