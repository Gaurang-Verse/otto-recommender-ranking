"""Check that the numbers in the docs match results/ (exit 1 if any do not).

1. Every number in the EVAL.md ladder table equals the value in results/experiment_summary.csv
   (and the delta column equals results/ablation_results.csv), to the printed precision.
2. Every ``<!-- BEGIN:generated ... -->`` block in the checked docs equals what
   ``scripts/render_eval_tables.py`` renders from results/ right now.
3. No hand-typed result-like decimals (``0.xxx`` with 3+ decimals) appear OUTSIDE generated blocks.

    python scripts/check_docs_numbers.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_eval_tables as R  # noqa: E402

DOCS = ["EVAL.md", "PROGRESS.md", "FAILURES.md", "DECISIONS.md"]
UNGENERATED_DOCS = ["EVAL.md", "PROGRESS.md", "README.md", "FAILURES.md"]
DECIMAL = re.compile(r"(?<![\w.])-?0\.\d{3,}\b")


def check_ladder(eval_text: str, summary: list[dict], ablation: list[dict]) -> list[str]:
    problems: list[str] = []
    m = re.search(
        r"<!-- BEGIN:generated ladder -->\n(.*?)<!-- END:generated ladder -->", eval_text, re.S
    )
    if not m:
        return ["EVAL.md has no generated ladder block"]
    label_to_rung = {R.RUNG_LABELS.get(s["rung"], s["rung"]): s["rung"] for s in summary}
    by_rung = {s["rung"]: s for s in summary}
    delta = {a["rung"]: a["delta_vs_previous"] for a in ablation}
    seen = set()
    for line in m.group(1).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not cells or cells[0] not in label_to_rung:
            continue
        rung = label_to_rung[cells[0]]
        seen.add(rung)
        s = by_rung[rung]
        expected = [R.f(float(s["recall@20_weighted"]))] + [
            R.f(float(s[f"recall@20_{t}"])) for t in R.TYPES
        ]
        for got, want, col in zip(cells[1:5], expected, ["weighted", *R.TYPES], strict=True):
            if got != want:
                problems.append(f"ladder {cells[0]} {col}: EVAL.md has {got}, results/ has {want}")
        d = delta[rung]
        want_d = "—" if d == "" else f"{float(d):+.{R.PRECISION}f}"
        if cells[5] != want_d:
            problems.append(
                f"ladder {cells[0]} delta: EVAL.md has {cells[5]}, results/ has {want_d}"
            )
    missing = set(by_rung) - seen
    if missing:
        problems.append(f"ladder rungs missing from EVAL.md: {sorted(missing)}")
    return problems


def strip_generated(text: str) -> str:
    return R.BLOCK.sub("", text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--root", default=".", help="directory holding the docs")
    args = ap.parse_args(argv)
    root, results_dir = Path(args.root), Path(args.results_dir)

    metrics, ablation, summary = R.load(results_dir)
    rendered = R.render(
        metrics,
        ablation,
        summary,
        repro=R.load_repro(results_dir),
        evidence=R.load_evidence(results_dir),
    )
    problems = check_ladder((root / "EVAL.md").read_text(), summary, ablation)

    for name in DOCS:
        _, stale = R.refresh((root / name).read_text(), rendered)
        problems += [
            f"{name}: generated block '{b}' is stale (run render_eval_tables.py --write)"
            for b in stale
        ]

    for name in UNGENERATED_DOCS:
        path = root / name
        if path.exists():
            for hit in sorted(set(DECIMAL.findall(strip_generated(path.read_text())))):
                problems.append(f"{name}: hand-typed number {hit} outside a generated block")

    for p in problems:
        print("FAIL:", p)
    print("docs numbers OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
