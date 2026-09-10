# Repository Guidelines

## Project Structure & Module Organization

This is the AI Challenge 3D mesh quality project. Python implementation lives in `src/`, entry points in `scripts/`, and checks in `tests/`. Experiment artifacts are organized by family under `experiments/`; read `experiments/README.md` before changing paths. Report symlinks preserve historical navigation. Root model/submission aliases are retired by user request; use canonical paths recorded in `experiments/root_alias_retirement.json` and do not recreate root aliases. Preserve historical configuration bytes; translate their legacy paths when reproducing old runs.

## Required Experiment Workflow

Before preparing, running, or documenting experiments, read and apply the `challenge-experiment` skill at `/mnt/c/Users/doly2/.codex/skills/challenge-experiment/SKILL.md`. Read the current `reports/EXPERIMENTS.md` and `reports/experiment_registry.json` before updating their relevant entries; preserve concurrent changes and historical schemas.

New independent runs use `experiments/<family>/reports/<unique_run_id>/experiment.json`, actual configuration/command and primary results, plus `experiments/<family>/models/<unique_run_id>/` only when needed. Register preparation and results centrally. Record protocol, metric source/key, provenance and actual execution status; never invent scores or equate a live local watcher with remote GPU activity. Do not save credentials in artifacts.

For a blend that uses stat only for defects, keep separate probability tensors through calibration and inference: all 11 columns of the SigLIP/DINO mixture for quality reconciliation, and 10 columns of the stat-augmented mixture for defect thresholds. Use `src/block_calibration.py`. Replacing only the raw quality column does not isolate quality: `enforce_quality_consistency` also reads the defect columns. Historical coupled recipes remain valid experimental alternatives, but must be named explicitly and must not be described as the production separate-block recipe.

The current `reports/single19_*` and `models_research/` campaign is an explicit path exception: preserve its pinned paths, document the exception in cards, and do not move its artifacts or rerun `scripts/unify_experiment_paths.py`. Do not stop live jobs for cleanup. Subagents follow the same skill; coordinate ownership of shared registry edits.

## Data Analysis Findings

Keep verified dataset findings, limitations, and prioritized data-driven hypotheses in root `ANALYSIS.md`, as requested by the user. Link primary experiment results and distinguish descriptive/oracle evidence from validated gains. Update it when new findings change conclusions.

## Adversarial Experiment Review

The user requested a dedicated adversarial subagent. Keep this role independent of implementation: ask it to challenge experiment priorities, causal interpretations, control comparisons, leakage, repeated use of validation data, and claims of improvement. Require concrete evidence and actionable objections, not disagreement for its own sake. Review major proposed branches and promotion/submission decisions; continue independent authorized work while review runs. Record how material objections were resolved. This is an internal review role, not an additional user-approval requirement.

Reuse the `adversarial_experiment_critic` agent on GPT-6 Astra when available. Give it a bounded decision to challenge and the primary evidence, including failed or negative results. Record which objections were accepted or rejected and why. An objection is evidence to assess, not an automatic veto or a reason to discard a useful partial result.

## Build, Test, and Development Commands

Use the existing `.venv` and the relevant `requirements*.txt`. Run commands from the repository root. Read each runner's source or `--help` before choosing output arguments. Follow the experiment's recorded command and targeted validation; do not launch training merely to check documentation or reorganize artifacts.

## Coding Style & Naming Conventions

Follow the idioms of the language and formatter selected by the project. Use spaces rather than tabs unless an ecosystem standard requires otherwise. Prefer descriptive names: `snake_case` for Python files and functions, `camelCase` for JavaScript variables, and `PascalCase` for classes and components. Keep modules focused and avoid introducing abstractions without a current use case. Commit formatter and linter configuration alongside the first source files.

## Testing Guidelines

Add tests with every behavior change and bug fix. Keep tests deterministic, isolated from external services, and named for the behavior they verify. Place fixtures close to the tests that consume them. Once a framework is chosen, document its invocation and any coverage threshold here; until then, no coverage requirement is defined.

## Commit & Pull Request Guidelines

No usable Git history is present, so there is no established commit convention. Use short, imperative subjects such as `Add input validation` and keep each commit focused. Pull requests should explain the change and motivation, list verification performed, and link relevant issues. Include screenshots or sample output for user-visible changes, and call out new configuration, migrations, or follow-up work.
