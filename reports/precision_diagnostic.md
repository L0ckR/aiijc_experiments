# Paired TF32 diagnostic

The known threshold-sensitive object was rerun with its original sorted
batch-of-four context through all three Tiny and all three Small checkpoints,
first with original flags (matmul TF32 off, cuDNN TF32 on), then with both off.
No checkpoint, threshold, reference CSV or saved source probability was changed.
The diagnostic completed successfully on the existing local GPU.

| Family | Original vs WSL max abs | Original vs T4 max abs | TF32 off vs T4 max abs |
| --- | --- | --- | --- |
| Tiny | 1.18e-8 | 2.10e-4 | 1.47e-7 |
| Small | 1.40e-8 | 5.40e-5 | 8.94e-8 |

The original mode essentially reproduces saved WSL values; disabling cuDNN
TF32 almost eliminates the T4 discrepancy for this object. This is strong
evidence that cuDNN TF32 explains the observed intersection threshold
crossing, but it is not a full 669-object reproduction test and does not
establish bitwise equality on every backend.

`scripts/predict.py` now accepts the opt-in `--disable-tf32` switch for the
full follow-up inference. Default behavior remains unchanged to preserve
the historical reference until the complete replay has been compared.
Do not modify thresholds to fit this test object's prediction. Remaining
work: run all checkpoint families with TF32 disabled into separate saved
probability outputs, compare against the actual T4 results, and select a
consistent final reference only after the comparison passes.

Raw diagnostic probabilities and errors: `reports/precision_diagnostic.json`.

## Full isolated replay launched

`scripts/reproduce_fp32.py` is now running: tool session 1568, parent PID
206741, initial predictor PID 206742. Log: `reports/fp32_replay.log`.
It runs all three families with batch size four and TF32 disabled, including
the unchanged geometry ensemble, then compares all 669 objects against the
actual downloaded Colab output. Results go under `outputs/fp32_replay/`.
The original model caches and submission are SHA-256 checked for preservation.

`scripts/predict.py --raw-probabilities-dir` isolates new raw outputs without
copying or modifying checkpoints. The replay refuses to start if its output
directory already exists; inspect the active job before any retry. Success
is not yet established. The comparison will exit nonzero on any remaining
binary mismatch and will save `reports/fp32_colab_comparison.json`.
All 20 unit tests passed before launch. EfficientNet training remains active
in its existing process; neither job is to be restarted on a polling timeout.

### Completed base-family comparison

The base family completed for all 669 objects, and the same replay proceeded
to runA (observed predictor PID 207338). Raw base probabilities were aligned
by unique item IDs against `outputs/colab_base_probabilities.csv`.
Maximum absolute difference: 7.099999999593543e-7;
mean absolute difference: 1.742283043197123e-8.
Previously, TF32-enabled base inference differed by up to .00093005.
Thus disabling TF32 reduces the discrepancy over the complete base-model
test set, not just the originally selected object. Full ensemble equality
still awaits runA and runB completion.

### Intentional parent pause to control GPU memory

With EfficientNet and runA active, nvidia-smi reported 14,993 / 16,376 MiB
GPU memory and 98% utilization. To prevent the larger runB starting under
this pressure, only replay parent PID 206741 was deliberately SIGSTOP'ed.
Current runA child PID 207338 and EfficientNet PID 202462 continue normally.
No inference or training checkpoint is restarted or discarded.

The replay parent's `T` state is intentional, not a crash. After runA exits,
inspect its saved outputs and let the existing EfficientNet queue finish.
Then, once memory is available, resume this SAME parent with SIGCONT
(`kill -CONT 206741`, only after confirming its identity and current state).
It will collect the child's exit status, continue runB and perform the final
comparison. Tool session 1568 remains the original handle. Do not launch
a replacement replay merely because this parent is stopped.

### Completed runA comparison

RunA finished and wrote all 669 predictions. Its child PID 207338 became
a zombie awaiting the deliberately stopped parent's wait() call; this is
not an active GPU job. Aligned raw runA probabilities versus the saved T4
artifact: maximum absolute difference 3.000000000086267e-7, mean
1.3152004484310093e-8, down from the earlier TF32-enabled maximum .00070473.
GPU memory fell to 12,448 / 16,376 MiB with EfficientNet still running.
Parent 206741 remains intentionally stopped, and runB has not started.
Resume only after the training queue releases sufficient GPU resources.

### Automatic resumption watcher

A one-off watcher is now active in tool session 55501; log
`reports/fp32_resume_watcher.log`. It holds psutil process objects for
training queue 202456 (creation time 1788609495.32) and replay parent 206741
(creation time 1788610908.13), verifies their identities, then waits for the
training queue to exit. It resumes only the same stopped replay process;
psutil signal operations guard against PID reuse. If the replay disappears
or its state changes, the watcher fails rather than launching another job.

Do not start a second watcher or manually resume the replay while this one
is waiting. Inspect its log and live tool handle first. Queue completion
triggers continuation of the existing runB replay, not a new inference run.

## Full FP32 replay completed successfully

After EfficientNet training completed, the watcher resumed the original
replay parent. All three image families and geometry completed; the assembled
submission passed schema/ID validation and original-artifact SHA preservation
checks. `reports/fp32_colab_comparison.json` reports:

- 669 objects and 7359 binary decisions; zero changed labels or objects.
- CSV is byte-identical to the actual downloaded T4 result.
- Both SHA256: `c2927f42c3c22cd5ccbb8505be84cd2396cc31ea3461b08afde8a285ffd9b122`.
- Maximum probability difference: 2.1157894461443227e-7; mean: 7.542887443898213e-9.

Verified local artifact: `outputs/fp32_replay/submission.csv`; cloud artifact:
`outputs/colab_submission.csv`. Ensemble weights and thresholds were unchanged.
The previous single-label disagreement is resolved by disabling TF32 for local
inference. Historical root submissions and model caches remain unchanged.

Pending integration: promote a separately named FP32 reference and raw caches,
configure the final reproduction script/notebooks to use TF32-disabled inference,
update presentation and package, and check the resulting bundle. The existing
distribution archive predates this verification. This proves cross-device
inference agreement, not leaderboard performance or a clean full training run.
