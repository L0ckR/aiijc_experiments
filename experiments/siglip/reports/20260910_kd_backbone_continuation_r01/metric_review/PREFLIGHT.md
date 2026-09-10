# Independent producer preflight

Status: **ready after one blocking draft defect was corrected; no GPU execution reviewed**.

I read the actual `scripts/train_siglip_kd_continuation_r01.py`, its descriptor probe, `DinoStatNetV2`, the accumulation/update helpers, the original nested KD producer, and the adversarial design review. The producer implements the intended outer0, seeds 42/43, head-versus-last-four comparison with three epochs, B1/accumulation8 and 1,491 successful updates per endpoint.

## Corrected blocker

The first draft compared the two saved preprocessing dictionaries with `json.dumps`. Actual parent checkpoints contain NumPy arrays for median/mean/std, so the runner would have raised `TypeError` before fitting. Root replaced this with `same_preprocessing`, using numeric array equality for array/list fields and exact equality for the remaining metadata. A regression fixture checks both list-versus-array equality and changed numeric values.

## Verified contracts

- `validate_partition` requires the exact 3976/1985/3003 outer0 sizes and a disjoint 8,964-row union. `verify_parent` requires outer0, the requested seed, `stack7_kd`, 40 epochs, exact ordered dev/cal/held IDs and hashes, the pinned teacher hash, and dev-only geometry fit hash.
- Both treatments load the same seed-specific KD40 head. The head arm consumes the fresh live descriptors after their float16-to-float32 interface; the last-four arm uses the same image transform and descriptor function live. Both heads execute on GPU in float32, with the same teacher, hard labels, positive weights, orders, loss, dropout mode, optimizer reset, scheduler horizon and accumulation weighting.
- The last-four treatment opens only blocks 23–26 and final norm, validates the exact trainable backbone name set, retains attention pooling frozen, and records positive finite first gradients for every opened block. Global clipping means the contrast is joint suffix-and-head adaptation, as stated in the limitations.
- A discarded eight-row own-dev update compares cached and frozen-live paths at loss, head-gradient and post-update state levels. The fixed tolerance tests current transport equivalence; it is not used as an unjustified historical scalar-trajectory gate.
- The fixed encoder cache and image hashes are saved before training. Each endpoint saves a 16-row dev probe before its checkpoint, rebuilds the model from the checkpoint, verifies that probe, and computes the sole published 4,988-row calibration-plus-held raw output from the loaded checkpoint. The runner correctly describes this as a 16-row reload probe rather than a full duplicate replay.
- All four raw endpoints are frozen before calibration labels. All recipes and binaries are frozen before held labels. Final results recheck source/input pins, stage hashes, live-cache hash, image hashes and checkpoint hashes.

## Required final configuration gates

The generated config must include SHA-256 pins for both parent checkpoints, the original teacher archive, old KD results, split plan, exact SigLIP revision/ref/safetensors, cache/config/IDs, image and geometry inputs, and every imported contract source. It must set the fixed `RECIPE` byte-for-byte and preserve fresh output/model paths. The producer should not launch if any parent path is missing from `input_sha256`.

Descriptor drift must remain a reported diagnostic. The 32-row probe observed exact descriptors, but the full 8,964-row live cache can still expose runtime or decoding differences. The matched causal comparison is last4 minus the GPU head continuation; the old CPU KD40 score remains a historical reference.

## CPU tests

`tests/test_siglip_kd_continuation_r01.py` covers split overlap, wrong parent seed, reordered partition, corrupted partition hash, wrong teacher, wrong geometry fit, and the NumPy-array preprocessing regression. Command:

```text
.venv/bin/python tests/test_siglip_kd_continuation_r01.py -v
```

Five tests pass. No model was instantiated and no GPU or training path was executed.
