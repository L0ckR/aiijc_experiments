# Joint spatial/global SigLIP adaptation

Completed fixed protocol: same8epoch train-only warm head, one image epoch, frozen versus last4 rank4/alpha8 LoRA; no reflection/TTA. Same1553 training, cal500, reusedscreen1021. Each seed has the same warm-head hash across its two arms.

| Seed | Frozen score | Last4 score | Δ score | Δ quality contribution | Δ defect contribution | Δ raw quality AP |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 13.364303 | 13.641513 | +0.277211 | +0.233288 | +0.043923 | -0.000043 |
| 43 | 13.417219 | 13.349408 | -0.067811 | -0.057471 | -0.010339 | -0.000811 |

All four saved binaries replay exactly from their saved cal-only recipes. All source hashes and checkpoint1553 training IDs verified. Historical warm cache FP16/original-mask and onlineBF16/resized-mask differ; both arms share the same transition. Raw87 geometry is normalized from training rows only. Seeds are not independent datasets and no public LB inference follows from this screen.
