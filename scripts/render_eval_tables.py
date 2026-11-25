"""Render the markdown tables for EVAL.md / PROGRESS.md from the files in results/.

Every number comes from ``metrics.json``, ``ablation_results.csv`` and ``experiment_summary.csv``;
nothing is typed by hand. Docs hold each table between marker comments::

    <!-- BEGIN:generated ladder -->
    ...
    <!-- END:generated ladder -->

Usage:
    python scripts/render_eval_tables.py                    print all sections
    python scripts/render_eval_tables.py --section ladder   print one section
    python scripts/render_eval_tables.py --write EVAL.md PROGRESS.md   refresh marker blocks
    python scripts/render_eval_tables.py --check EVAL.md PROGRESS.md   exit 1 if any block is stale
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

RUNG_LABELS = {
    "popularity": "popularity",
    "covisitation": "+ co-visitation",
    "covis+emb": "+ embeddings",
    "+ranker": "+ ranker",
    "+extra_features": "+ extra features",
}
TYPES = ("clicks", "carts", "orders")
PRECISION = 3  # printed precision of every metric
SECTIONS = (
    "split",
    "ladder",
    "observations",
    "mrr",
    "ci",
    "slices",
    "replay",
    "provenance",
    "repro",
)
BLOCK = re.compile(
    r"(<!-- BEGIN:generated (?P<name>\w+) -->\n)(?P<body>.*?)(<!-- END:generated (?P=name) -->)",
    re.S,
)


def f(x: float) -> str:
    return f"{x:.{PRECISION}f}"


def load_repro(results_dir: Path) -> list[dict]:
    path = results_dir / "repro_experiment.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load(results_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    metrics = json.loads((results_dir / "metrics.json").read_text())
    with (results_dir / "ablation_results.csv").open() as fh:
        ablation = list(csv.DictReader(fh))
    with (results_dir / "experiment_summary.csv").open() as fh:
        summary = list(csv.DictReader(fh))
    return metrics, ablation, summary


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def render(
    metrics: dict, ablation: list[dict], summary: list[dict], repro: list[dict] | None = None
) -> dict[str, str]:
    for a, s in zip(ablation, summary, strict=True):
        assert a["rung"] == s["rung"] and a["recall@20_weighted"] == s["recall@20_weighted"], (
            "ablation_results.csv and experiment_summary.csv disagree"
        )
    k = metrics["k"]
    name = {r: RUNG_LABELS.get(r, r) for r in metrics["ladder"]}
    out: dict[str, str] = {}

    c = metrics["split"]["counts"]
    out["split"] = (
        f"Dataset label: `{metrics['dataset']}`. Split: train {c['train']} / val {c['val']} / "
        f"test {c['test']} sessions ({metrics['n_test_eval_sessions']} evaluable test sessions); "
        f"`sample_sessions` = {metrics['sample_sessions']}; seed {metrics['seed']}."
    )

    rows = []
    for a, s in zip(ablation, summary, strict=True):
        delta = a["delta_vs_previous"]
        rows.append(
            [name[s["rung"]], f(float(s["recall@20_weighted"]))]
            + [f(float(s[f"recall@{k}_{t}"])) for t in TYPES]
            + ["—" if delta == "" else f"{float(delta):+.{PRECISION}f}"]
        )
    out["ladder"] = _table(
        [
            "Rung",
            f"Recall@{k} (weighted)",
            "clicks",
            "carts",
            "orders",
            "Δ weighted vs previous rung",
        ],
        rows,
    )

    out["mrr"] = _table(
        ["Rung"] + [f"MRR@{k} {t}" for t in TYPES],
        [[name[s["rung"]]] + [f(float(s[f"mrr@{k}_{t}"])) for t in TYPES] for s in summary],
    )

    ci = metrics["bootstrap_recall_ci"]
    rows = []
    for rung in metrics["ladder"]:
        rows.append(
            [name[rung]]
            + [
                f"{f(ci[rung][t]['point'])} [{f(ci[rung][t]['lo'])}, {f(ci[rung][t]['hi'])}]"
                for t in TYPES
            ]
        )
    first = metrics["ladder"][0]
    rows.append(["n sessions with a label"] + [str(ci[first][t]["n"]) for t in TYPES])
    out["ci"] = _table(["Rung"] + [f"Recall@{k} {t}: point [95% CI]" for t in TYPES], rows)

    rows = []
    for key, label in (("cold_start", "cold-start"), ("long_session", "long-session")):
        sl = metrics["slices"][key]
        if not sl.get("n_sessions"):
            rows.append([label, "0"] + ["—"] * 4)
            continue
        rows.append(
            [label, str(sl["n_sessions"]), f(sl["recall@20_weighted"])]
            + [f(sl[f"recall@{k}_{t}"]) for t in TYPES]
        )
    out["slices"] = _table(
        ["Slice (full model)", "n sessions", f"Recall@{k} (weighted)", "clicks", "carts", "orders"],
        rows,
    )

    weighted = {r["rung"]: float(r["recall@20_weighted"]) for r in summary}
    steps = list(zip(metrics["ladder"], metrics["ladder"][1:], strict=False))
    deltas = {(a, b): weighted[b] - weighted[a] for a, b in steps}
    top = max(deltas, key=lambda ab_: deltas[ab_])

    def overlap(a: str, b: str) -> bool:
        """True if the 95% bootstrap CIs of rungs a and b overlap for ALL event types."""
        return all(
            ci[a][t]["lo"] <= ci[b][t]["hi"] and ci[b][t]["lo"] <= ci[a][t]["hi"] for t in TYPES
        )

    obs = [
        f"- Largest weighted step: {name[top[0]]} → {name[top[1]]} ({deltas[top]:+.{PRECISION}f}).",
    ]
    for a, b in steps:
        verdict = (
            "overlap for all three event types"
            if overlap(a, b)
            else "are disjoint for at least one event type"
        )
        obs.append(
            f"- {name[a]} → {name[b]}: weighted {deltas[(a, b)]:+.{PRECISION}f}; "
            f"per-type 95% CIs {verdict}."
        )
    full = weighted[metrics["ladder"][-1]]
    for key, label in (("cold_start", "cold-start"), ("long_session", "long-session")):
        sl = metrics["slices"][key]
        if sl.get("n_sessions"):
            rel = "above" if sl["recall@20_weighted"] > full else "below"
            obs.append(
                f"- {label} slice (n={sl['n_sessions']}) weighted Recall@20 {f(sl['recall@20_weighted'])} "
                f"is {rel} the full test set ({f(full)}) for the same model."
            )
    obs.append(
        "- CI overlap is a rough screen, not a significance test; this is one synthetic dataset "
        "and one seed."
    )
    out["observations"] = "\n".join(obs)

    ab = metrics["experiment_replay"]["simulated_ab"]
    ips = metrics["experiment_replay"]["ips_replay"]
    lo, hi = ab["lift_ci95"]
    out["replay"] = _table(
        ["Replay (SIMULATION, not an online experiment)", "Value"],
        [
            [
                f"Simulated A/B: {ab['control_arm']} (n={ab['n_control']}) mean reward",
                f(ab["control_mean_reward"]),
            ],
            [
                f"Simulated A/B: {ab['treatment_arm']} (n={ab['n_treatment']}) mean reward",
                f(ab["treatment_mean_reward"]),
            ],
            ["Simulated A/B lift, 95% CI", f"{ab['lift']:+.{PRECISION}f} [{f(lo)}, {f(hi)}]"],
            [
                "IPS replay value estimate (assumed popularity logging policy)",
                f(ips["ips_value_estimate"]),
            ],
            ["IPS matched sessions", f"{ips['matched_sessions']} of {ips['total_sessions']}"],
        ],
    )

    r = metrics["reproducibility"]
    out["provenance"] = (
        f"Generated by `make all` ({metrics['config_name']}), package {metrics['package_version']}, "
        f"Python {r['python']}, platform {r['platform']}, LightGBM "
        f"`n_estimators`={r['lightgbm_params']['n_estimators']}, seed {metrics['seed']}."
    )
    if repro:
        out["repro"] = _render_repro(repro)
    return out


def _render_repro(records: list[dict]) -> str:
    runs = [r for r in records if r["kind"] == "pipeline_run"]
    variants = list(dict.fromkeys(r["variant"] for r in runs))
    rows = []
    for v in variants:
        rs = [r for r in runs if r["variant"] == v]
        same = (
            len({r["train_rows"] for r in rs}) == 1
            and len({json.dumps(r["recall_at_20_weighted"], sort_keys=True) for r in rs}) == 1
        )
        rows.append(
            [
                v,
                str(len(rs)),
                " / ".join(f"{r['train_rows']:,}" for r in rs),
                " / ".join(f(r["recall_at_20_weighted"]["+ranker"]) for r in rs),
                " / ".join(f(r["recall_at_20_weighted"]["+extra_features"]) for r in rs),
                "**yes**" if same else "no",
            ]
        )
    text = _table(
        [
            "Variant",
            "Runs",
            "train_rows per run",
            "+ ranker (weighted) per run",
            "+ extra features (weighted) per run",
            "Identical across runs (train_rows and all 5 rungs, 6 decimals)",
        ],
        rows,
    )
    bench = {
        r["workers"]: sum(r["fit_seconds"]) / len(r["fit_seconds"])
        for r in records
        if r["kind"] == "word2vec_benchmark"
    }
    if 1 in bench and 4 in bench:
        ev = next(r["events"] for r in records if r["kind"] == "word2vec_benchmark")
        text += (
            f"\n\nWord2Vec fit time on a synthetic benchmark of {ev:,} events: "
            f"{bench[1]:.1f} s at workers=1 versus {bench[4]:.1f} s at workers=4 "
            f"({bench[1] / bench[4]:.1f}x slower)."
        )
    return text


def block(name: str, body: str) -> str:
    return f"<!-- BEGIN:generated {name} -->\n{body}\n<!-- END:generated {name} -->"


def refresh(text: str, rendered: dict[str, str]) -> tuple[str, list[str]]:
    """Replace every marker block with the rendered body; return new text and stale names."""
    stale: list[str] = []

    def sub(m: re.Match) -> str:
        n = m.group("name")
        if n not in rendered:
            raise SystemExit(f"unknown generated section: {n!r} (known: {', '.join(SECTIONS)})")
        body = rendered[n] + "\n"
        if m.group("body") != body:
            stale.append(n)
        return m.group(1) + body + m.group(4)

    return BLOCK.sub(sub, text), stale


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--section", choices=SECTIONS)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", nargs="+", metavar="FILE")
    mode.add_argument("--check", nargs="+", metavar="FILE")
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir)
    rendered = render(*load(results_dir), repro=load_repro(results_dir))

    if args.write or args.check:
        bad = 0
        for fname in args.write or args.check:
            path = Path(fname)
            new, stale = refresh(path.read_text(), rendered)
            if args.write:
                path.write_text(new)
                print(f"{fname}: refreshed {len(stale)} stale block(s) {stale or ''}".rstrip())
            elif stale:
                bad += 1
                print(f"{fname}: STALE generated block(s): {', '.join(stale)}")
            else:
                print(f"{fname}: generated blocks match results/")
        return 1 if bad else 0

    for n in [args.section] if args.section else SECTIONS:
        print(f"### {n}\n{rendered[n]}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
