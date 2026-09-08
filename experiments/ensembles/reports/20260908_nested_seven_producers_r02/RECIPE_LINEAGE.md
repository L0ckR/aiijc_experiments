# Resource-only throughput revision before full GPU fitting

Prepared; no r02 GPU measurement or model score exists yet. Architecture, weight revisions, initialization, feature inputs, label exclusions and historical deviations follow [r01 lineage](../20260908_nested_seven_producers_r01/RECIPE_LINEAGE.md). The executed r01 runner, recipes and results are immutable. This campaign uses the identical generic `scripts/nested_seven_gpu_producer.py` SHA256 `fc9de78ece6450211b6f6549bddf0b06d0f997ff92170ae631aecee07ba1a57a`.

Only GPU microbatch/accumulation change; their product remains8. Epochs, warm stages, learning rates, cosine horizons, losses, model families, normal reflections and checkpoint rule remain unchanged. No held score or GPU full fit was used to choose this resource revision. The parent's master records explicit reuse of unchanged r01 CPU producer results; this file does not modify or run CPU fits.

| Source | r01 batch × accumulation | r02 batch × accumulation | Actual r01 peak allocated | Resource16 microsteps / expected updates |
|---|---:|---:|---:|---:|
| SigLIP SO400m384 |1×8|4×2|2.612 GiB|4 /2|
| DINOv2-base336 |1×8|8×1|0.974 GiB|2 /2|
| ConvNeXt-tiny224 |4×2|8×1|1.961 GiB|2 /2|
| ConvNeXt-small320 |1×8|4×2|1.656 GiB|4 /2|
| ConvNeXt-base320 |1×8|4×2|2.377 GiB|4 /2|

The r01 peaks contain fixed parameters, gradients and optimizer state; multiplying the entire peak by the new batch ratio would overestimate activation scaling. The chosen batches are plausible with approximately11GiB available, but actual peaks must be measured. Proposed operational ceiling8GiB allocated leaves about3GiB for allocator reservation, image-head dimension changes and desktop variation; reserved CUDA and actual free memory still matter. Two successful optimizer updates, zero skipped updates, finite outputs and an acceptable peak are required before claiming the resource gate passed. The parent owns the gate decision.

The immutable probe selects the first16 FIT IDs after validating the complete job. B4 arms produce four microsteps; B8 arms necessarily produce only two. Both complete two full effective batches. Thus B8 provides one post-cold sample, insufficient for a precise steady-state ETA. Report that limitation rather than claiming four measured steps or dropping inconvenient timings. A longer separate resource run would need its own registered recipe/source if requested; this revision does not alter the probe.

## ETA interpretation

[r01 measured resource review](../20260908_nested_seven_producers_r01/GPU_RESOURCE_REVIEW.json) projected22.36–30.85 GPU-hours from tiny microbatches over the exact60 GPU fits. Those estimates excluded warm-head fitting, data loading, weight saving and CPU contention, while first optimizer allocation inflated some upper bounds. They are not valid r02 ETAs.

After r02 measurements, estimate each model's **observed post-cold time per object** and apply exact fit-row counts×epochs and measured inference time. For B4, the third/fourth microsteps form a useful pair after the first optimizer allocation. For B8, the second microstep is the only post-cold update and must be marked provisional. Preserve all raw timing samples. Do not infer linear speedup solely from batch ratio.

Changing microbatch grouping can change floating-point reductions, dropout RNG grouping and the legacy ConvNeXt final incomplete-window weighting. It is a resource protocol revision, not a promise of bit-identical trained weights. All recipes are fixed before nested held evaluation, with final fixed-horizon checkpoints and fit-only normalization preserved.
