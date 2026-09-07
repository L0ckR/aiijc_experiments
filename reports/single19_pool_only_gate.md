# Pool-only fold1 gate: queued, no GPU run yet at preparation

The existing model supports `--unfreeze-blocks 0 --unfreeze-pool` without architecture or trainer changes. All transformer blocks, patch embedding and final norm remain frozen; the pretrained AttentionPoolLatent and existing classifier train. This pool aggregates patch tokens **within each view**; six-view aggregation remains in FrozenViewHead.

Five pool unit tests pass, including a new two-update check that all blocks/final norm remain unchanged while pool and classifier update. A separate CPU mathsmoke loaded the exact cached real pool weights (revision `5269a45a3c4b03a8efae511eac9bcacdf4bf55e9`) and real fold1 source head; two updates on synthetic six-view token tensors passed. This is a gradient-path check, not a model-quality benchmark or GPU memory measurement.

Trainable parameters fall from 77,318,881 (pool + last4 + head) to 16,358,561 (pool + head). Freezing last4 plus final norm removes 60,960,320 trainable parameters and approximately 0.681 GiB of FP32 gradients/Adam state, plus unmeasured activation storage. Persistent FP32 parameter/gradient/Adam accounting gives a 1.78 GiB lower bound; a planning estimate is roughly 2–3 GiB GPU, which must be verified by the real smoke. Existing pool+last4 no-checkpointing smoke measured 2.797 GiB.

Authorized dependency pipeline: PID **449822**, session **74928**, `scripts/single19_pool_only_pipeline.py --wait-pid 439482`. It checks the captured last1 PID starttime and command hash every 30 seconds, then requires at least 4 GiB free GPU. Fresh outputs and source/revision hashes are checked before dispatch. No other process is stopped or restarted. It runs a real two-step smoke with a 3.5 GiB allocator cap, requires finite pool gradients/updates and unchanged frozen parameters, and waits for free memory >= max(4 GiB, observed allocated/reserved peak +0.75 GiB) before fresh full training.

Exact common training command (pipeline adds the fresh output, and smoke additionally adds `--smoke-steps 2`):

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
.venv/bin/python -u scripts/finetune_dinov2.py \
  --head models_siglip2_bce_fold1_v1/fold_1.pt \
  --backbone vit_so400m_patch16_siglip_384.v2_webli \
  --epochs 3 --stop-after-epochs 1 --unfreeze-blocks 0 --unfreeze-pool \
  --gpu-memory-gib 3.5 --loss metric --grad-scale 1024 \
  --batch-size 1 --accumulation 8 --workers 2
```

Full output: `models_research/single19_siglip_pool_only_fold1`. Smoke output: `reports/single19_pool_only_cuda_smoke`. Successful full training automatically snapshots predictions/config/history and compares against immutable pool+last4 fold1 and metric-last4 epoch1 probabilities using the existing same-fold cross-calibration, quality AP and 200 paired-bootstrap confidence intervals. Neither comparison blends models. The one-epoch budget, scheduler horizon 3, source head, seed, resolution and training recipe match; normal flip and gradient checkpointing remain disabled. No automatic further GPU experiment follows the result.

Live status: `single19_pool_only_status.json`; queue/launch provenance: `single19_pool_only_provenance.json`; logs: `single19_pool_only_pipeline.log`, later `single19_pool_only_cuda_smoke.log` and `single19_siglip_pool_only_fold1.log`. Fixed protocol: `single19_pool_only_protocol.json`; CPU measurements: `single19_pool_only_preparation.json`. Final comparisons will be in `single19_pool_only_fold1/`. These development-fold results will not constitute independent validation.
