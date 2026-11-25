#!/usr/bin/env bash
# Make faiss, LightGBM and scikit-learn share ONE OpenMP runtime on Apple Silicon.
#
# Each wheel bundles its own libomp.dylib inside THIS repo's .venv; with LightGBM using Homebrew's
# copy, three runtimes end up in one process and LightGBM can segfault (FAILURES.md, ADR-011).
# This replaces each .venv libomp*.dylib with a symlink to Homebrew's libomp, keeping the original
# as <name>.orig. Re-run it after any venv reinstall (a reinstall restores the bundled copies).
#
# Usage: scripts/fix_macos_openmp.sh [--dry-run] [--undo]
set -euo pipefail

DRY=0
UNDO=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --undo) UNDO=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg (use --dry-run, --undo)" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/.venv"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "refusing: this fix is for macOS on Apple Silicon (arm64) only; found $(uname -s)/$(uname -m)" >&2
  exit 1
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "refusing: no virtualenv at $VENV (run: make install)" >&2
  exit 1
fi
if ! command -v brew >/dev/null 2>&1; then
  echo "refusing: Homebrew not found. Install Homebrew, then: brew install libomp" >&2
  exit 1
fi
BREW_OMP="$(brew --prefix libomp 2>/dev/null)/lib/libomp.dylib"
if [ ! -f "$BREW_OMP" ]; then
  echo "refusing: Homebrew libomp not found at $BREW_OMP. Run: brew install libomp" >&2
  exit 1
fi

say() { if [ "$DRY" -eq 1 ]; then echo "[dry-run] $*"; else echo "$*"; fi; }
run() { if [ "$DRY" -eq 0 ]; then "$@"; fi; }
CHANGED=0

if [ "$UNDO" -eq 1 ]; then
  while IFS= read -r orig; do
    f="${orig%.orig}"
    if [ -L "$f" ]; then
      say "restore: $f  (from $orig)"
      run mv -f "$orig" "$f"   # mv replaces the symlink itself, not its target
      CHANGED=1
    else
      say "skip: $f is not a symlink; leaving $orig in place"
    fi
  done < <(find "$VENV" -name 'libomp*.dylib.orig' -type f)
else
  while IFS= read -r f; do
    if [ -L "$f" ] && [ "$(readlink "$f")" = "$BREW_OMP" ]; then
      echo "ok: $f already -> $BREW_OMP"
      continue
    fi
    backup="$f.orig"
    if [ -e "$backup" ]; then
      backup="$f.orig.$(date +%Y%m%d%H%M%S)"   # never overwrite an existing backup
    fi
    say "link: $f  (backup: $backup)"
    run mv "$f" "$backup"
    run ln -s "$BREW_OMP" "$f"
    CHANGED=1
  done < <(find "$VENV" -name 'libomp*.dylib' -not -name '*.orig*')
fi

if [ "$CHANGED" -eq 0 ]; then
  say "nothing to do"
fi

if [ "$DRY" -eq 1 ]; then
  exit 0
fi
echo "--- check_openmp.py"
if [ "$UNDO" -eq 1 ]; then
  "$VENV/bin/python" "$ROOT/scripts/check_openmp.py" || true   # more than one runtime is expected here
else
  "$VENV/bin/python" "$ROOT/scripts/check_openmp.py"
fi
