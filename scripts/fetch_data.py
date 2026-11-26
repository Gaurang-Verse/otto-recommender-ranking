"""Fetch the OTTO dataset from Kaggle. The dataset is NOT redistributed in this repo.

Requires a Kaggle account and API credentials: ``kaggle auth login``, the ``KAGGLE_API_TOKEN``
env var, a ``~/.kaggle/access_token`` file, or legacy ``~/.kaggle/kaggle.json`` (kaggle CLI >= 1.8.0
for the new tokens). See MAC_LOCAL_SETUP_AND_RUN.md. Licence: dataset CC BY 4.0, OTTO code MIT.

Two official sources:
  * Competition:  kaggle competitions download -c otto-recommender-system
  * Ready-to-use jsonl dataset:  kaggle datasets download -d otto/recsys-dataset

This script uses the ready-to-use jsonl dataset and, by default, downloads ONLY the train file
(``otto-recsys-train.jsonl``, about 11 GB) instead of the whole dataset (``--file all`` fetches
everything). After an unzipped download it creates the symlink ``data/raw/train.jsonl`` pointing at
it, because the configs read ``data/raw/train.jsonl``. A partial checksum of the downloaded file is
recorded in ``config/data_checksums.json`` for provenance.

Run:  python -I scripts/fetch_data.py --dest data/raw --unzip
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

DATASET = "otto/recsys-dataset"
DEFAULT_FILE = "otto-recsys-train.jsonl"
TRAIN_LINK = "train.jsonl"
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


TOKEN_ENV_VARS = ("KAGGLE_API_TOKEN", "KAGGLE_KEY")
TOKEN_FILE = Path("~/.kaggle/access_token").expanduser()

AUTH_OPTIONS = (
    "Kaggle credentials, by ONE of (current methods first):\n"
    "  - kaggle auth login\n"
    "  - export KAGGLE_API_TOKEN=<token>\n"
    "  - put the token alone in ~/.kaggle/access_token (chmod 600)\n"
    "  - legacy: ~/.kaggle/kaggle.json (chmod 600), or KAGGLE_USERNAME + KAGGLE_KEY\n"
    "The new-style tokens need kaggle CLI >= 1.8.0."
)


def _secrets() -> list[str]:
    """Credential values that must never appear in output (env vars and the token file)."""
    values = [os.environ.get(name, "") for name in TOKEN_ENV_VARS]
    with contextlib.suppress(OSError):
        values.append(TOKEN_FILE.read_text(encoding="utf-8").strip())
    return [v for v in values if len(v) >= 4]


def redact(text: str) -> str:
    """Replace any known credential value in ``text`` with ``***``."""
    for secret in _secrets():
        text = text.replace(secret, "***")
    return text


def describe_import_failure(exc: BaseException) -> str:
    """The real exception type and message (credentials redacted), plus a specific hint."""
    lines = [
        f"Could not import/initialise the kaggle package: {type(exc).__name__}: {redact(str(exc))}"
    ]
    missing = getattr(exc, "name", None) if isinstance(exc, ModuleNotFoundError) else None
    if missing == "six":
        lines.append("Hint: a dependency is missing. Run: uv pip install six")
    elif missing == "kaggle":
        lines.append("Hint: the kaggle package is not installed. Run: uv pip install kaggle")
    else:
        with contextlib.suppress(metadata.PackageNotFoundError):
            lines.append(f"Installed kaggle version: {metadata.version('kaggle')}")
        lines.append("If this is an authentication problem, configure " + AUTH_OPTIONS)
    return "\n".join(lines)


def build_command(dest: Path, file: str, unzip: bool) -> list[str]:
    """The kaggle CLI command: one file by default, the whole dataset for ``file == "all"``."""
    cmd = ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(dest)]
    if file != "all":
        cmd += ["-f", file]
    if unzip:
        cmd.append("--unzip")
    return cmd


def ensure_train_symlink(dest: Path, file: str) -> str:
    """Create ``dest/train.jsonl`` -> ``file`` if it is missing; never replace anything."""
    target, link = dest / file, dest / TRAIN_LINK
    if link.is_symlink() or link.exists():
        return f"{link} already exists; left unchanged"
    if file == "all" or not target.exists():
        return f"{target} not found (not unzipped yet?); no symlink created"
    link.symlink_to(file)  # relative target, so the directory can be moved
    return f"created symlink {link} -> {file}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch the OTTO train file via the Kaggle API.")
    ap.add_argument("--dest", default="data/raw", help="destination directory")
    ap.add_argument(
        "--file", default=DEFAULT_FILE, help="file to download, or 'all' (default: %(default)s)"
    )
    ap.add_argument("--unzip", action="store_true", help="unzip after download")
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    try:
        import kaggle  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(describe_import_failure(exc), file=sys.stderr)
        return 2

    cmd = build_command(dest, args.file, args.unzip)
    print("Running:", " ".join(cmd))
    rc = subprocess.call(cmd)  # noqa: S603 — fixed command, no shell
    if rc != 0:
        print("Kaggle download failed. See the message above.", file=sys.stderr)
        return rc

    print(ensure_train_symlink(dest, args.file))

    # Record a partial checksum of each downloaded file for provenance (not of the symlink).
    checksums = {}
    for f in sorted(dest.glob("*")):
        if f.is_file() and not f.is_symlink():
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
