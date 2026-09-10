# Reproducibility scope and reuse of the completed duration checkpoint

2026-09-10. Independent methodological review. No model was executed, no new predictions or held metrics were inspected, and no producer, gate, configuration or previous result was changed.

**Decision: the old initial-gradient scalar gate overconstrained the scientific comparison. Four new deterministic GPU fits are not necessary to test the original duration hypothesis. A newly declared completion experiment can legitimately reuse the completed seed42 endpoint and train only missing seed43 under the original non-deterministic execution recipe. The original r02 remains failed under its own declared contract.**

## What should and should not be required

Three different properties were being conflated:

1. **Protocol integrity:** the intended inputs, IDs, initialization, preprocessing, parameter groups, data order, losses, precision settings and optimization schedule must be documented and checked. Unexpected nonfinite values, skipped updates or changed inputs require investigation.
2. **Artifact reproducibility:** reloading a saved checkpoint and reproducing its predictions establishes that the endpoint used for evaluation is recoverable. This remains necessary for the proposed reuse.
3. **Bitwise retraining reproducibility:** identical gradient tensors and updated weights on repeated training executions are a stronger engineering property. They are useful for debugging, but ordinary stochastic ML comparisons do not universally require them.

Four identical scalar gradient norms would not establish identical training trajectories. Conversely, a small norm difference alone does not establish materially different optimization or worse model quality. The earlier train-only probe observed identical initial model, four input batches, CUDA RNG, logits and losses, yet 45 of 76 gradient tensor hashes and the updated model hash differed. That is direct evidence that exact forward replay and exact backward replay are separate properties (`experiments/dino/reports/20260910_dino_duration_first_update_probe_r01/output/results.json`, SHA `34ea37f3120dd03ad676b1e4c0206c7c48d021b4960b3d2be6e37c0f02e443fe`). It does not identify every historical gradient or isolate a universal backend cause. A tolerance inferred from two seed42 replicas was not a demonstrated bound for seed43.

In r02, `partial_results.json` records seed42 completing all 4098 successful updates, zero skipped updates, and exact saved-model prediction reload in 899.683447 seconds. Its checkpoint SHA is `02fd51cf3d8eaa50a07d2367e1032826c7d0cc26ac537eb2745f81c09c7878d9`. Seed43's block8 norm difference was `1.6927719116210938e-5`, above the declared `1.3010701894760133e-5` allowance; the other norms and sampled parameter/update checks passed (`depth4_seed43_first_update_comparison.json`). These facts establish a failed gate and an incomplete paired experiment, not an unusable seed42 model.

## Correction to my previous recommendation

The final recommendation in `AFTER_FAILURE.md` was too broad: mandatory new deterministic three- and six-epoch controls on both seeds are appropriate **if the experiment switches to a deterministic runtime** and seeks a comparison without that additional execution-mode difference. They are not scientifically mandatory for completing the original duration-plus-cosine comparison. Strict deterministic first-update probes passing on both seeds do not make a new four-fit experiment automatically worth its cost.

The original treatment changes six-epoch duration and the cosine horizon together. Neither the proposed reuse nor four fresh deterministic fits would turn this into a pure causal estimate of update count. The reused outer validation and prior model-selection history also remain unchanged.

## Acceptable new completion protocol

Before inspecting a seed42 held score, freeze its checkpoint, saved raw predictions and actual-order provenance, together with both existing same-seed three-epoch controls. Verify full saved prediction replay. Then, if duration still merits its marginal cost, train only seed43 from its original saved warm head and pretrained backbone using the original non-deterministic mathematical and execution recipe. This is a fresh missing fit, not an optimizer resume.

Use a new experiment ID and retain the original r02 failure, executed sources and logs. Explicitly declare that historical scalar norm differences are now recorded diagnostics, rather than retrospectively widening the old tolerance. Preserve applicable input, initialization, actual-order, finite-gradient, successful-update and checkpoint-replay checks. Record actual runtime and precision settings; do not treat a sampled exact update as proof that all parameters follow identical trajectories.

The parent's proposed `duration_completion_r03` meets this methodological requirement: reused r02 seed42 and newly trained r03 seed43 will have separate source provenance; both endpoints and raw predictions precede calibration and held evaluation; there is no seed42 score peek to decide whether to complete seed43. I have no remaining substantial methodological objection to that design. This is not a review of an as-yet-unexecuted r03 implementation.

Do not quietly combine old non-deterministic seed42 with new deterministic seed43 for the primary contrast. That adds a runtime difference by seed. Such heterogeneous observations could be described exploratorily, but do not improve the intended paired duration comparison.

An explicitly fixed **single-seed exploratory endpoint** is also legitimate if no additional training is selected: evaluate final six versus three epochs for seed42 with a predeclared calibration procedure, report the availability-conditioned single realization, and make no two-seed consistency or promotion claim. Looking at that score and then choosing whether to train seed43 would make the later continuation adaptive; it must not be presented as the precommitted paired plan above.

## Cost and stopping decision

The completed seed42 training is a sunk cost. It justifies neither automatically spending another hour nor discarding a reusable endpoint. Historical timings suggest roughly 15–16 minutes for the missing six-epoch fit, versus about 46.7 minutes for four new three/six-epoch fits before evaluation overhead and possible deterministic slowdown. These are estimates, not execution guarantees.

The fixed 12-fit CPU distillation experiment remains the current priority. A separately scheduled, bounded r03 completion can run in parallel if resources permit; it should not become another duration sweep. Report both seeds, both quality and defect contributions, and the original repeated-validation limitation. Failure of the fixed two-seed full11 improvement criterion stops further duration escalation; it does not prove that all longer training is harmful. No model is promoted merely because its replay is exact or a gradient gate passes.
