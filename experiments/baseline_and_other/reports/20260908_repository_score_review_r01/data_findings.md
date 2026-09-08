# Data, split, tabular, and raw-geometry review

Read-only review on 2026-09-08. It excludes `20260907_single_model_oof_audit_r01` and does not inspect or alter model metrics. Line numbers refer to the current working-tree source reviewed for the active nested-seven campaign; executed artifacts retain their pinned source hashes.

## New reachable findings

### RSR-01 — duplicate raw-file stems are silently overwritten

- **Severity:** P2 conditional input-integrity risk; no duplicate is present in the currently checked train/test inputs, so this is not evidence of current score distortion.
- **Path:** `src/paths.py:34-35` (`build_file_index`).
- **Effect:** the dictionary comprehension keeps only the last path for a repeated `Path.stem`. A duplicate `item_id` in two nested raw input directories therefore changes an object's image/mesh without raising. Recursive walk order is not an input identity contract. This can corrupt an extraction or a training/inference score while its ID-level coverage check still passes.
- **Reproduction:** create `a/same.png` and `b/same.png`, then call `build_file_index(root, '.png')`: the returned mapping has length one and points to one arbitrary traversal winner. The bounded reproduction returned `duplicate_index_len=1` and chose `b/same.png`.
- **Affected:** general raw feature/image paths that call this helper, including active nested GPU producer (`scripts/nested_seven_gpu_producer.py:192`) and legacy extraction/training/export scripts. The newer `src/prediction_inputs.py:57-67` already implements the needed duplicate-stem rejection, so it is not affected.
- **Fix direction:** make `build_file_index` fail when a stem has already been seen, preserving the existing checkpoint exclusion. Add the two-file synthetic regression test. This change needs a new source pin for future runs; do not mutate an executed runner.

### RSR-02 — `MultiViewDataset` converts absent geometry rows to plausible all-zero inputs

- **Severity:** medium input-integrity and reproducibility risk.
- **Path:** `src/data.py:75-78`.
- **Effect:** reindexing geometry to requested IDs followed by `fillna(0)` makes a wholly missing `item_id` indistinguishable from a legitimate all-zero geometry row. It also maps infinities to zero at line 76. The model then trains/infers instead of stopping on an incomplete geometry source.
- **Reproduction:** construct a two-ID frame, provide geometry only for the first ID, and instantiate `MultiViewDataset`. The missing row is emitted as `[0.0]`; the present row remains `[7.0]`.
- **Affected:** generic/legacy `MultiViewDataset` callers which do not independently assert exact geometry coverage. The active nested GPU producer's `prepare_geometry` selects `frame.loc[ids]` before creating the dataset (`scripts/nested_seven_gpu_producer.py:61-89`), so a missing row there raises before this fallback; this specific active path is protected.
- **Fix direction:** reject missing geometry IDs and non-finite values by default. If zero-imputation is intentionally required by a historical recipe, make it explicit at that caller and record the affected IDs/count.

## Non-finding / optional hardening

### RSR-NF-01 — nested CPU label-file parsing is not demonstrated leakage

- **Classification:** P3 documentation/process-isolation opportunity, not a score or leakage finding.
- **Path:** `scripts/nested_seven_cpu_producer.py:66-75`, especially `pd.read_csv(master["labels"])` at line 67.
- **Assessment:** `pd.read_csv` receives the complete canonical labels file and only afterward `labels.loc[fit_ids, TARGET_COLUMNS]` constructs `y`. This does not demonstrate held-label use in fitting: CatBoost receives only that fit-ID matrix, and the independent replay reproduced saved probabilities exactly. The GPU chunk reader also physically parses complete CSV chunks, so chunk filtering is not process-isolation.
- **Optional hardening:** a distinct label service/process or an explicitly restricted intermediate file would make access isolation enforceable. This is outside the executed producer and requires a separately pinned future protocol.

## Checks that passed (not findings)

- Current `data/test.csv` and each `data/AIC_data/test_{features,topology,stat_v1}.csv` have 669 unique non-null IDs and identical ID sets.
- Current train features/topology/stat tables have 8964 unique IDs; tabular numeric feature sources contain no `OUTPUT:*` columns. `train_stat_v1.csv` has only `mesh_sha256` and `image_sha256` as nonnumeric provenance columns; `assemble()` excludes them from its numeric stat block.
- `splits.json` partitions every outer split into disjoint dev/cal/held IDs covering all 8964 rows. Its nine inner fit partitions retain at least 31 positives for every output, so no observed zero-positive CatBoost target was found.
- `FeatureCleaner` uses only the supplied fit frame for constant/duplicate-column selection (`src/tabular_pipeline.py:7-22`). CatBoost receives missing values directly; the nested CPU source has no separate median imputer to leak. This is a code-path statement, not a claim that all historical scripts share it.
- Existing raw-byte and near-duplicate limitations remain documented in `NEAR_DUPLICATE_NEXT_PLAN.md`; they are not restated as new implementation bugs here.

## Reviewed source/artifact scope

- `src/paths.py`, `src/data.py`, `src/tabular_pipeline.py`, `src/prediction_inputs.py`, `src/label_schema.py`
- `scripts/{prepare_nested_seven_splits,nested_seven_cpu_producer,nested_seven_gpu_producer,replay_nested_seven_cpu_producer}.py`
- `experiments/ensembles/reports/20260908_nested_seven_producers_r02/{config.json,splits.json,jobs.json}` and completed CPU fit/replay artifacts.

No source, cache, split, model, registry, or shared analysis file was changed.

## Reproduction

Run the bounded CPU-only audit from the repository root:

```bash
PYTHONPATH=. .venv/bin/python experiments/baseline_and_other/reports/20260908_repository_score_review_r01/audit_data_findings.py \
  --output experiments/baseline_and_other/reports/20260908_repository_score_review_r01/data_evidence.json
```

It creates temporary two-file fixtures, scans only path names for current raw duplicate stems, and checks CSV ID-set contracts. It does not load labels for scoring, fit a model, access GPU, or leave persistent files outside its declared output.
