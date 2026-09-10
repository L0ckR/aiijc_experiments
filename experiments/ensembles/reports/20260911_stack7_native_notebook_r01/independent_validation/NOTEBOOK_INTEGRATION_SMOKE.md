# Native notebook integration smoke

Status: **PASS**. Notebook SHA-256: `0587c29289a77466d88370e7d3c236a1bed7ef8a240ed1d50942fb4b9da7d76b`.

The actual validation definition cells 39–43 were compiled and executed in an isolated namespace with 90 synthetic training rows, 13 synthetic test rows, and a deterministic fake `train_source`. No source model was fitted and no synthetic metric is treated as evidence.

The staged run produced 84 nested jobs and seven full-refit jobs. All fit/predict ID sets were disjoint, full-refit IDs were sorted, nested evaluation, same-label meta fitting, held-only block calibration, deployment meta fitting, and export completed. Repeating all stages caused zero extra callback calls. Re-export accepted an identical CSV and prediction archive; a changed CSV failed closed. The output had canonical test order and the 11 plain submission columns.

All 24 validation functions embedded in the notebook have AST parity with `validation.py`. The convenience `run_native_stack7` wrapper is intentionally omitted because the notebook presents the stages in separate visible cells. Every code cell has valid Python syntax; the notebook imports no project `src` or `scripts` module and contains no `exec` or dynamic-module call. The dependency cell uses `subprocess` only for public `pip` installation in the current kernel, as allowed by the notebook contract.
