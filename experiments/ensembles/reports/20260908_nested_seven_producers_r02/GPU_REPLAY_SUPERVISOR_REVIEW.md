# Independent replay and supervisor pre-run review

Reviewed `scripts/replay_nested_seven_gpu_producer.py` SHA256 `9d15a78774b52a3d0136a703aa68328984795d72675f8077a91630c494d849cc`. No GPU execution by this reviewer; frozen producer/config/recipes unchanged.

## Reconstruction assessment

The first SigLIP producer saves every trainable last4-block, final norm and head parameter as a delta. Replay constructs the same architecture from the pinned external pretrained checkpoint, requires the delta key set to equal the exact trainable-parameter set, and requires all missing keys to be exactly the frozen remainder. It cannot silently accept a missing head or adapted norm. ViT frozen backbone is in eval during producer training and has no changing BatchNorm statistics; no omitted mutable running-state blocker was found. The two targeted CPU tests cover frozen-state preservation, delta-key rejection and saved-scaler application.

Replay uses saved columns/median/mean/std; no FeatureCleaner fit, scaler fit, head training, calibration or label-array loading occurs. For all-clean geometry, saved float32 conversion and clip[-10,10] match the producer; raw ConvNeXt preserves inf/NaN→0 and saved mean/std. Original PNG transforms, DINO official positional interpolation, cache precision boundary, inference batch size, eval mode and TTA rule are reused. ConvNeXt full checkpoints load strictly, with matching channels-last format.

The default16prediction rows are a multiple of r02 B4/B8, so their batch grouping equals the first batches of original inference. Do not change the replay limit to a nonmultiple if strict parity is the objective. This is a checkpoint-to-probability gate, not proof of every full prediction row or statistical independence.

## Exact supervisor acceptance

Run only after the producer subprocess has exited successfully, its fit_report is completed and the canonical predictions/checkpoint exist. Keep one GPU dispatcher; replay must finish before the remaining GPU queue starts.

```bash
.venv/bin/python -u scripts/replay_nested_seven_gpu_producer.py \
  --config experiments/ensembles/reports/20260908_nested_seven_producers_r02/config.json \
  --job experiments/ensembles/reports/20260908_nested_seven_producers_r02/jobs/o0_i0_siglip_current.json \
  --output experiments/ensembles/reports/20260908_nested_seven_producers_r02/replay/o0_i0_siglip_current \
  --limit 16 --atol 0.000001
```

The output directory must not already exist. Accept only all of:

- Child exit code0; replay.json exists and is parseable.
- `status == "completed"` AND `passed is True` (completed alone is insufficient).
- `raw_atol == 1e-6`, `raw_rtol == 0`, finite `raw_max_abs <= 1e-6`.
- Exactly the first16 job.predict_ids, expected job/source, and source SHA matching the registered replay command.
- Checkpoint/prediction/fit-report hashes match the current completed producer artifacts.
- `labels_read is False` and `fit_performed is False`.

`exact` is separately diagnostic; numerical PASS does not require bit identity. Any nonzero exit, missing report, failed hash, mismatched IDs, false PASS or excessive raw error blocks automatic continuation. Do not widen tolerance after inspecting differences.

## Operational and metadata limits

Early exceptions (hash failure, input error, OOM) occur before replay.json is written. Therefore missing output is failure, not permission to continue; preserve stderr. Numerical mismatch writes status completed with passed false and exits nonzero. Existing output directories are rejected: on supervisor restart, validate an existing completed replay against hashes rather than blindly rerunning into it. A failed/partial directory must not be silently deleted and retried.

The current replay directly checks saved training/prediction IDs, recipe, target columns, epoch budgets and scaler-fit hash. It does not separately compare redundant saved seed/outer/inner/role fields against the job, nor report.state_kind against saved.state_kind. Pinned producer source writes these fields directly from the validated job, and exact IDs plus recipe/parity constrain the actual reconstruction; this is not a blocker for the first replay. A supervisor may cheaply verify those redundant metadata fields when loading the checkpoint for its broader provenance audit. No source change is needed for the numerical gate.

The first replay covers only SigLIP. A later first DINO and first ConvNeXt checkpoint replay would independently exercise positional interpolation and full-state/TTA paths respectively; do not describe the first SigLIP PASS as testing all five architectures. Stable short resource probes do not guarantee every long full fit avoids OOM: ConvNeXt-base has the smallest margin (7.553GiB allocated in the16row probe). Preserve failure and progress evidence if desktop memory changes.
