# Evaluation throughput audit: opt-in batching prepared, GPU gain unproven

No GPU/Colab calls, process changes, model updates or modifications to existing trainer/src. New helper `scripts/single19_eval_throughput.py`; real CPU audit `scripts/single19_eval_throughput_audit.py`. Exact guarded-file SHA values are recorded in results.json and verified unchanged before/after.

## What the existing source establishes

- `finetune_dinov2.py` constructs validation with the **same batch size as training**. The default is one object, containing six384px views. A3003-object fold executes3003 encoder calls over18018 views.
- `scripts/train.py::infer` already uses inference_mode and eval, pinned-memory loader and non_blocking transfers; it performs one forward, sigmoid and CPU transfer per batch. TTA is explicitly false in this trainer, so duplicate TTA forward is not the cause.
- Existing DataLoader already has persistent_workers when workers>0 and implicit PyTorch prefetch_factor2. Merely adding these flags would repeat existing behavior.
- infer emits no progress. Trainer writes history only after full inference and threshold optimization, then serializes the selected checkpoint and OOF. Silence after the final training step does not localize the delay to decode, GPU, threshold optimization, serialization or a stalled worker. Current logs have no separate timers, so the reported >30minute interval cannot be causally diagnosed from source alone.

## Measured CPU checks

Actual saved SigLIP fold1 head,33 real fold1 cached descriptors plus exact restored geometry; fixed threshold. Tail batch contains one object.

| Evaluation batch / workers | Wall seconds | Maximum logit difference from batch1 |
|---|---:|---:|
| 1 /0 | .034590 |0 |
| 8 /0 | .011397 |1.430512e-6 |
| 8 /1 | .100607 |1.430512e-6 |

All33 item IDs remain exactly ordered; all binary decisions and F1 components match. The diagnostic small-sample score13.909406 is only an equivalence check, not a model performance estimate. Batch8 reduces actual cached-head CPU overhead about3.0× in this small warm run. Worker startup dominates the tiny cached-feature dataset.

Actual normal-map PNG preprocessing,8 images,6views384 each:

| Batch / workers | Seconds |
|---|---:|
| 1 /0 | .572349 |
| 4 /0 | .944854 |
| 4 /1 |1.296394 |

Every transformed image tensor SHA and every item ID matched exactly across settings. On this tiny startup-dominated sample, decode/stack/prefetch did **not** improve. Do not extrapolate these cold, short measurements to3003 objects or GPU training.

Three additional unit tests passed: short final batch/order/logit equality; mismatched IDs and missing rows rejected; invalid resource budget rejected. Test log `../single19_eval_throughput_tests.log`.

## Safe optional integration for a new isolated trainer

```python
from scripts.single19_eval_throughput import evaluation_loader, evaluate_ordered
valid = evaluation_loader(validation_dataset, batch_size=eval_batch_size,
                          workers=eval_workers, prefetch_factor=2,
                          persistent_workers=eval_workers > 0,
                          pin_memory=device.type == 'cuda')
result = evaluate_ordered(model, valid, device,
                          expected_ids=validation_dataset.frame.item_id.tolist(),
                          progress=progress_callback)
p = result['probabilities']
```

Keep eval_batch_size separate from training batch and accumulation. Default one until an independently authorized full-encoder smoke validates a larger value against identical32–64 images: exact ID order, float32 probability/logit tolerance, unchanged threshold decisions/F1 or documented near-threshold differences, measured peak memory and wall time. Increase only to2 or4 first; no auto-OOM fallback or hidden precision change. The current CPU head result is **not** full SigLIP/CUDA equivalence evidence.

The helper records end-to-end elapsed time, cumulative iterator wait and model/transfer time, validates IDs per batch, coverage, finite outputs, and can emit bounded progress through a callback. It keeps every last partial batch. Use callbacks at coarse intervals (e.g. each100 objects or30seconds) rather than on every batch. For persistent workers, the caller owns loader lifetime; the helper does not manipulate other processes.

Estimated loader queued tensor memory at384, float32: one object6×3×384²×4≈10.125MiB. With2workers×prefetch2×evalbatch4, queued image tensors alone can reach162MiB, plus active batches, decoded PNGs and pinning copies. At512 this rises to288MiB. GPU activation/workspace memory is additional and must be measured.

Recommended next action: instrument the **next isolated trainer** first, then run the authorized GPU batching smoke when a slot is free. No change to the current trainer/default is justified by these CPU observations alone.
