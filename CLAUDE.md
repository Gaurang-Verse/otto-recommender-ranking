# Claude Code Instructions

You are working in the **OTTO Two-Stage E-commerce Recommender & Ranking System** (P1) repository.

Before planning or changing anything, read:
- `ENGINEERING_STANDARDS.md`
- `PROJECT_PLAN.md`
- `PROGRESS.md`
- `DECISIONS.md`
- The P1 specification in the project knowledge base (`P1_BRIEF.md`)

Follow the common engineering standards and the project's own specification. The project
specification determines project-specific tools and acceptance criteria.

Work on one milestone at a time. First inspect the repository, Git status, recent commits and
existing tests. Do not overwrite or discard existing work.

For every milestone: implement, test, lint (`ruff`), document, inspect the diff, check for
secrets/data, then commit and push only after verification and user authorisation. Report the
actual test results and push status.

Do not invent metrics, results, costs, deployment claims or completed work. **Every number in
`README.md`/`EVAL.md` must come from a file in `results/`.** Keep the frozen test split
(`data/splits/splits.lock`) authoritative — never tune against it. Label all simulations
(the experiment replay / A/B) as simulations.

Ask before paid resources, destructive actions or force-pushes.

## Project-specific notes
- Python 3.11, `uv`, `ruff`, `pytest`. Core logic in `src/recommender/`.
- Commands: `otto fixture|validate|split|train|eval|all|serve` (see `README.md` / `Makefile`).
- The synthetic fixture (`data/fixtures/`) is **not** OTTO data; fixture metrics are labelled
  `"dataset": "synthetic-fixture"` and must never be reported as OTTO results.
- Real OTTO data is fetched with `scripts/fetch_data.py` (Kaggle account) and never committed.
