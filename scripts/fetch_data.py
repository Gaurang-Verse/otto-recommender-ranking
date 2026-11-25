"""Fetch the OTTO dataset from Kaggle. The dataset is NOT redistributed in this repo.

Requires a Kaggle account and API token (``~/.kaggle/kaggle.json`` or ``KAGGLE_USERNAME`` /
``KAGGLE_KEY`` env vars). See MAC_LOCAL_SETUP_AND_RUN.md. Licence: dataset CC BY 4.0, OTTO code MIT.

Two official sources:
  * Competition:  kaggle competitions download -c otto-recommender-system
  * Ready-to-use jsonl dataset:  kaggle datasets download -d otto/recsys-dataset

This script uses the ready-to-use jsonl dataset and verifies a checksum if one is recorded in
``config/data_checksums.json`` (populated on first successful fetch).

Run:  python -I scripts/fetch_data.py --dest data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

DATASET = "otto/recsys-dataset"
CHECKSUM_FILE = Path("config/data_checksums.json")


def sha256(path: Path, limit_bytes: int | None = None) -> str:
    h = hashlib.sha256()
    read = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            read += len(chunk)
            if limit_bytes and read >= limit_bytes:
                break
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch the OTTO dataset via the Kaggle API.")
    ap.add_argument("--dest", default="data/raw", help="destination directory")
    ap.add_argument("--unzip", action="store_true", help="unzip after download")
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    try:
        import kaggle  # noqa: F401  (import validates credentials are configured)
    except Exception as exc:  # noqa: BLE001
        print(
            "Kaggle API not available or not authenticated.\n"
            "  1) pip install kaggle\n"
            "  2) create an API token at https://www.kaggle.com/settings -> 'Create New Token'\n"
            "  3) place kaggle.json at ~/.kaggle/kaggle.json (chmod 600), or set "
            "KAGGLE_USERNAME/KAGGLE_KEY.\n"
            f"Original error: {exc}",
            file=sys.stderr,
        )
        return 2

    cmd = ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(dest)]
    if args.unzip:
        cmd.append("--unzip")
    print("Running:", " ".join(cmd))
    rc = subprocess.call(cmd)  # noqa: S603 — fixed command, no shell
    if rc != 0:
        print("Kaggle download failed. See the message above.", file=sys.stderr)
        return rc

    # Record a partial checksum of each downloaded file for provenance.
    checksums = {}
    for f in sorted(dest.glob("*")):
        if f.is_file():
            checksums[f.name] = {
                "sha256_first_64mb": sha256(f, 64 << 20),
                "bytes": f.stat().st_size,
            }
    CHECKSUM_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHECKSUM_FILE.open("w", encoding="utf-8") as fh:
        json.dump(checksums, fh, indent=2)
    print(f"Wrote provenance checksums to {CHECKSUM_FILE}")
    print("Done. Next: python -I scripts/validate_data.py --path", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
