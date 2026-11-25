"""List the distinct libomp runtimes loaded in one Python process (macOS only).

faiss, LightGBM and scikit-learn each ship or link a libomp. More than one OpenMP runtime in a
process can segfault LightGBM on Apple Silicon (FAILURES.md, ADR-011). Exit code 0 = exactly one
runtime (or not applicable), 1 = more than one, 2 = could not determine.

    python scripts/check_openmp.py
"""

from __future__ import annotations

import os
import subprocess
import sys


def loaded_libomp_paths() -> list[str]:
    """Distinct real paths of libomp images mapped into this process (via vmmap)."""
    import faiss  # noqa: F401
    import lightgbm  # noqa: F401
    import sklearn.ensemble  # noqa: F401

    out = subprocess.run(
        ["vmmap", str(os.getpid())], capture_output=True, text=True, check=False
    ).stdout
    paths = {line.split()[-1] for line in out.splitlines() if "libomp" in line}
    return sorted({os.path.realpath(p) for p in paths})


def main() -> int:
    if sys.platform != "darwin":
        print("not applicable (macOS only)")
        return 0
    try:
        paths = loaded_libomp_paths()
    except Exception as exc:  # noqa: BLE001 - report any failure to inspect, do not guess
        print(f"could not determine libomp runtimes: {type(exc).__name__}: {exc}")
        return 2
    for p in paths:
        print(p)
    if len(paths) == 1:
        print("OK: exactly one libomp loaded")
        return 0
    print(
        f"PROBLEM: {len(paths)} distinct libomp runtimes loaded (expected 1). Run: make fix-openmp"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
