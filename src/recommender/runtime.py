"""Optional OpenMP thread cap (opt-in).

By default nothing is capped: library defaults apply and LightGBM uses ``n_jobs=4``, on every
platform. The macOS libomp crash is fixed at its root by loading a single OpenMP runtime
(``make fix-openmp``, see ADR-011). A thread cap remains available as an explicit opt-in for
machines where that fix is not applied:

* config key ``runtime.omp_threads`` (an integer; ``null`` = no cap), or
* environment variable ``OTTO_OMP_THREADS`` (an integer; wins over the config key).

When a cap is set it limits faiss (``omp_set_num_threads``) and the default LightGBM ``n_jobs``.
The env var also sets ``OMP_NUM_THREADS`` (if unset) in ``recommender/__init__.py``, before numpy,
LightGBM and faiss are imported; the config key cannot do that, because it is read later.
"""

from __future__ import annotations

import os
from typing import Any

ENV_VAR = "OTTO_OMP_THREADS"
DEFAULT_N_JOBS = 4  # the long-standing LightGBM default; unchanged on every platform

_cap: int | None = None


def _parse(value: Any) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    n = int(value)
    if n < 1:
        raise ValueError(f"thread cap must be >= 1, got {n}")
    return n


def configure(cfg: dict[str, Any]) -> None:
    """Resolve the cap from ``OTTO_OMP_THREADS`` (wins) or ``runtime.omp_threads``; else none."""
    global _cap
    env = os.environ.get(ENV_VAR)
    _cap = _parse(env) if env else _parse((cfg.get("runtime") or {}).get("omp_threads"))


def omp_threads() -> int | None:
    """The thread cap in force, or ``None`` when no cap is set (the default)."""
    return _cap


def lightgbm_n_jobs(configured: int | None) -> int:
    """Explicit ``ranking.lightgbm.n_jobs`` wins; then the cap if set; else 4."""
    if configured:
        return int(configured)
    return _cap or DEFAULT_N_JOBS


def apply_to_faiss(faiss_module: Any) -> None:
    """Cap faiss's OpenMP threads when a cap is set; otherwise leave faiss untouched."""
    if _cap:
        faiss_module.omp_set_num_threads(_cap)


# A cap given only through the environment is honoured even before any config is loaded.
_cap = _parse(os.environ.get(ENV_VAR)) if os.environ.get(ENV_VAR) else None
