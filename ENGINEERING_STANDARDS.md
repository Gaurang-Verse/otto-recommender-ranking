# Common Engineering Standards

**Owner:** Gaurang Kumbhar  
**Applies to:** P1–P5 in the AI Engineering Portfolio  
**Primary environment:** MacBook Air M4, macOS, VS Code, Python, `uv`, Git/GitHub  
**GPU fallback:** Google Colab when a specific workload requires it  
**Status:** Reusable baseline; adapt only where a project specification requires a different approach.

---

## 1. What this file is and how to use it

This is the shared rulebook for all portfolio repositories. It keeps coding style, testing, data handling, Git, documentation and release practices consistent across projects. It is **not** another application, Claude Project or software package.

1. Keep one master copy in the Claude **Master Control Room** knowledge base.
2. Copy this file into the root of each repository as `ENGINEERING_STANDARDS.md`.
3. Create a repository-root `CLAUDE.md` that tells Claude Code to read this file before planning or changing code.
4. Keep project-specific decisions in that repository's `PROJECT_PLAN.md` and `DECISIONS.md`. The project specification takes priority when it defines a project-specific requirement.

Do not make all five projects use the same model or infrastructure. These standards define the common engineering process; each project's specification defines its technical solution.

## 2. Core principles

- Build one project at a time. Finish and verify the agreed minimum release before moving to the next project.
- Prefer a working, understandable implementation over unnecessary tools or complexity.
- Develop locally on the Mac whenever practical. Use Colab only for a workload that genuinely needs its GPU or memory resources.
- Keep application logic in reusable Python modules under `src/`; notebooks are for exploration and experiments, not the only implementation.
- Never invent metrics, results, deployment claims, data sizes, costs or capabilities.
- Label simulations as simulations. Do not call a prototype production-grade unless it serves real users.
- Check licences and usage terms before fetching, publishing or using data.
- Keep secrets, credentials, raw datasets and large checkpoints out of Git.
- Make changes in small, testable milestones and push verified milestones to GitHub.

## 3. Development environment

### Standard baseline

- macOS on Apple Silicon (M4).
- VS Code as the main development environment.
- Python 3.11 or later, unless a dependency requires a different supported version.
- `uv` for virtual environments, dependency management and lockfiles where suitable.
- Git and GitHub for version control.
- `pytest` for automated tests.
- Ruff for linting and formatting.
- FastAPI and Pydantic for API projects, as specified by the project.
- Docker and Docker Compose for containerised services where the project requires them.

### Compatibility rules

- Check that Python packages and Docker images support `arm64` / Apple Silicon before installing them.
- Prefer native Apple Silicon packages. Do not use x86 emulation unless there is a documented reason.
- Before adding a dependency, check its maintenance status, licence, supported Python versions and platform compatibility.
- Pin direct dependencies and commit the lockfile. Record important tool versions in the README or setup documentation.
- Do not install the entire stack for every project at the beginning. Add tools when a project phase requires them.

## 4. Repository structure

Use this as a starting point and adapt it to the project. Do not create empty folders or files merely to match a template.

```text
project-name/
├── .github/
│   └── workflows/
│       └── ci.yml
├── config/
├── data/
│   ├── raw/           # ignored by Git
│   ├── processed/     # ignored by Git unless safe, small fixtures
│   ├── fixtures/      # small, redistributable test data only
│   └── splits/
│       └── splits.lock
├── notebooks/         # exploratory work; keep core logic in src/
├── scripts/
│   ├── fetch_data.py
│   ├── validate_data.py
│   ├── train.py
│   └── evaluate.py
├── src/
│   └── package_name/
│       ├── data/
│       ├── models/
│       ├── evaluation/
│       ├── api/
│       └── monitoring/
├── tests/
├── results/           # measured summaries and experiment evidence
├── .env.example
├── .gitignore
├── CLAUDE.md
├── ENGINEERING_STANDARDS.md
├── PROJECT_PLAN.md
├── PROGRESS.md
├── README.md
├── EVAL.md
├── FAILURES.md
├── DECISIONS.md
├── COST.md
├── Makefile
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

The project specification requires the common documentation, build, CI, configuration, data split, scripts, source, tests and results elements. Some components, such as Docker or monitoring, should be implemented when their phase is reached; do not claim they exist before they do.

## 5. Python code quality

- Use small modules with clear responsibilities. Keep data loading, preprocessing, modelling, evaluation, serving and monitoring separate.
- Add type hints to public functions and non-trivial interfaces.
- Use clear names and short functions. Avoid duplicated logic.
- Validate external inputs and data assumptions explicitly.
- Handle exceptions with useful error messages; do not silently swallow errors.
- Use structured configuration rather than scattering constants through source code.
- Keep credentials and environment-specific settings in environment variables, not source files.
- Use docstrings for public modules and functions where they clarify behaviour.
- Format and lint with Ruff; add tests with pytest.
- Avoid hard-coded local paths. Use configuration and paths relative to the repository where possible.

## 6. Data governance and reproducibility

- Provide a scripted, documented data-fetch process. Do not ask users to manually download data when an official scripted route is available. Document licence forms or manual steps where unavoidable.
- Record the official source, dataset version, access date, licence, schema and any sampling procedure.
- Do not redistribute third-party datasets unless their terms explicitly permit it.
- Keep raw and large processed datasets outside Git. Provide fetch scripts and instructions instead.
- Validate required columns, data types, nulls, duplicates, ranges and other project-specific invariants.
- Record preprocessing choices and transformations.
- Use the split strategy appropriate to the problem. For temporal or project-grouped data, prevent leakage by respecting time or group boundaries.
- Freeze the test split before model tuning. Store split metadata and hashes in `data/splits/splits.lock` as required by the project specification.
- Do not tune against the frozen test set. Use validation data for model selection and threshold calibration.
- Set and record random seeds where meaningful. Explain when GPU or library nondeterminism prevents exact reproducibility.

## 7. Model development and experiment tracking

- Define the problem, target users and success metric before modelling.
- Establish a simple, honest baseline before adding complexity.
- Keep model and training parameters in version-controlled configuration files.
- Record the code version, dataset/split identity, configuration, environment and metrics for each meaningful run.
- Use MLflow for experiment tracking where required by the project specification.
- Save evaluation outputs and experiment evidence under `results/` without committing large or restricted files.
- Compare models using the metric appropriate to the task. Report per-group or per-class results when important.
- Include confidence intervals, ablations and error analysis where required by the project specification.
- Report negative results and limitations. Do not select only favourable experiments for the README.

## 8. Testing strategy

Use multiple levels of tests where they add value:

1. **Unit tests:** individual functions and transformations.
2. **Data tests:** schema, required fields, ranges, null handling and split integrity.
3. **Model tests:** expected input/output shapes, finite scores and basic inference behaviour.
4. **API tests:** request validation, response schema, error cases and endpoint behaviour.
5. **Integration tests:** components working together, including containers where appropriate.
6. **Regression tests:** a small, deterministic fixture with a documented expected behaviour or threshold.

Tests must not require downloading a full dataset or calling a paid external service. Mock external services where appropriate. Keep fixture data small, legally redistributable and free of personal or sensitive data.

## 9. API and serving standards

For projects that expose an API:

- Use FastAPI and Pydantic models where suitable and consistent with the project specification.
- Define typed request and response schemas.
- Validate inputs and return meaningful HTTP status codes and error messages.
- Include health/readiness endpoints where appropriate.
- Keep model loading separate from request handling where practical.
- Document endpoint examples and expected response formats in the README.
- Add API tests, including invalid-input cases.
- Measure and report latency under a documented test setup. Do not present a single local measurement as a universal performance guarantee.

## 10. Docker, CI and deployment

- Provide a Dockerfile and `docker-compose.yml` when required by the project specification.
- Pin or constrain base images and dependencies sensibly; prefer maintained images with Apple Silicon support for local development.
- Make configuration explicit through environment variables and documented defaults.
- Do not bake secrets or datasets into images.
- Test the documented clean-start procedure from a fresh environment.
- Use GitHub Actions for linting, tests and a small regression gate.
- Keep CI suitable for a free GitHub-hosted runner. Avoid downloading full benchmark datasets in CI.
- Document the deployment target, region, resource choices, current cost assumptions and limitations.
- Check current free-tier limits and pricing before creating cloud resources. Require owner approval before any potentially chargeable deployment.
- Clean up temporary cloud resources after experiments.
- Call a deployment a demo or prototype unless its actual operational use justifies a stronger claim.

## 11. Logging and monitoring

When applicable to the project:

- Use structured logs with timestamps, severity and useful request/run identifiers.
- Never log credentials, access tokens or sensitive personal data.
- Track relevant latency, error, throughput, queue/consumer lag or model/data-quality metrics.
- Define what each metric means and how it is measured.
- Implement a project-relevant data or model drift check when required.
- Test monitoring using controlled or injected conditions and document whether the alert/check fired.
- Make clear when monitoring is simulated or only evaluated locally.

## 12. Git and GitHub workflow

### Before each commit

Run the relevant tests and quality checks. Then inspect:

```bash
git status --short
git diff
git diff --cached
```

Check for secrets, `.env` files, raw datasets, large files and generated clutter. Stage only intended files. Do not blindly use `git add .` if the repository may contain unreviewed data or credentials.

### Milestone workflow

1. Implement one small milestone.
2. Run tests, lint and relevant integration checks.
3. Update README or supporting documentation and `PROGRESS.md`.
4. Review the diff and verify no restricted data or secrets are staged.
5. Commit with a meaningful message.
6. Push to the correct GitHub repository and branch.
7. Confirm the push succeeded and report the commit hash.

Example commit messages:

```text
chore: initialise project structure
feat: add scripted dataset ingestion
feat: implement temporal data splitting
feat: add baseline recommender
test: add API validation tests
docs: document evaluation methodology
ci: add GitHub Actions checks
```

Do not force-push, rewrite shared history, delete branches or discard user changes without explicit approval. If a push fails, report the failure and provide the exact recovery steps; do not claim it was pushed.

## 13. Mac and Google Colab handoff

The Mac repository remains the source of truth.

Use this workflow only when a specific training or experiment needs a GPU or memory unavailable locally:

1. Implement reusable training logic in the repository under `src/` or `scripts/`.
2. Commit and push the working source and configuration.
3. Create a Colab notebook that clones the correct repository and branch, installs pinned dependencies and calls the existing code.
4. Record runtime type, GPU model if provided, package versions, configuration and random seed.
5. Save checkpoints and required outputs to a controlled location. Do not put secrets in the notebook.
6. Export only the artefacts needed for local inference or deployment.
7. Transfer them back to the Mac using a documented method.
8. Verify hashes and run local inference/API tests.
9. Document the Colab run and any differences from local execution.

Do not duplicate the model implementation in a notebook. Colab sessions can be temporary and GPU availability is not guaranteed.

## 14. Required documentation

Maintain these files in each repository and keep them consistent with the actual implementation:

- `README.md`: problem, users, architecture, setup, data access, commands, API, results table, demo and limitations. Keep the key results easy to find near the top.
- `EVAL.md`: splits, baselines, metrics, confidence intervals, ablations, test protocol and error analysis.
- `FAILURES.md`: failed experiments, bugs, failure modes and known limitations.
- `DECISIONS.md`: important design choices, alternatives considered and reasons.
- `COST.md`: compute, API, storage and hosting assumptions; actual charges if any; free-tier caveats.
- `PROJECT_PLAN.md`: phases, scope and acceptance criteria.
- `PROGRESS.md`: dated status of planned, in-progress, blocked and verified tasks.

Every number in a results table must be traceable to a saved result or experiment record. If a result has not been measured, mark it as pending rather than inventing a value.

## 15. Claude / AI assistant working rules

Before making changes, the assistant must:

1. Read `CLAUDE.md`, this file, the project specification and the current project plan.
2. Inspect the repository tree, Git status and recent commits.
3. Identify the next incomplete milestone and its acceptance criteria.
4. Explain the intended change and files involved before substantial implementation.
5. Work only on the current milestone unless asked otherwise.
6. Run the relevant tests and quality checks; fix failures rather than hiding them.
7. Update documentation and progress based on observed results.
8. Inspect the Git diff and check for secrets or restricted data.
9. Commit and push only after successful verification and when the user has authorised that workflow.
10. Report what was actually done, tests and commands run, commit/push status, blockers and the next step.

The assistant must ask before using paid cloud resources, incurring charges, deleting data, force-pushing or taking other destructive actions. It must never fabricate test output, metrics, deployment status or repository changes.

## 16. Definition of done for a project milestone

A milestone is complete only when:

- The planned functionality exists in the repository.
- Relevant tests pass, or remaining failures are clearly documented and the milestone is not represented as fully verified.
- Lint/format checks pass where configured.
- The documentation reflects the actual behaviour.
- No credentials or restricted datasets are included.
- The Git diff has been reviewed.
- The commit exists locally and the push is confirmed, when pushing is part of the agreed workflow.
- `PROGRESS.md` records evidence and the next milestone.

A full project release must additionally pass the 12-item end-to-end checklist in the project specification.

---

## Repository `CLAUDE.md` starter

Create a `CLAUDE.md` file in each repository with this project-specific starter. Replace the bracketed fields for that project.

```markdown
# Claude Code Instructions

You are working in the [PROJECT NAME] repository.

Before planning or changing anything, read:
- ENGINEERING_STANDARDS.md
- PROJECT_PLAN.md
- PROGRESS.md
- The relevant project specification in the project knowledge base or repository

Follow the common engineering standards and the project's own specification.
The project specification determines project-specific tools and acceptance criteria.

Work on one milestone at a time. First inspect the repository, Git status,
recent commits and existing tests. Do not overwrite or discard existing work.

For every milestone: implement, test, lint, document, inspect the diff,
check for secrets/data, then commit and push only after verification and
user authorisation. Report the actual test results and push status.

Do not invent metrics, results, costs, deployment claims or completed work.
Ask before paid resources, destructive actions or force-pushes.
```

## 17. How to apply this standard now

1. Upload `ENGINEERING_STANDARDS.md` to the Master Control Room knowledge base.
2. Ask Claude in Master Control Room to read it and create the portfolio planning files.
3. When starting P1, create the local P1 repository folder.
4. Put a copy of this file in the P1 repository root.
5. Ask Claude Code to create `CLAUDE.md`, `PROJECT_PLAN.md` and `PROGRESS.md` for P1, using this standard and the P1 specification.
6. Repeat for P2, P3, P4 and optional P5 when each project begins.

**Remember:** one shared engineering process; separate repositories; project-specific implementations.
