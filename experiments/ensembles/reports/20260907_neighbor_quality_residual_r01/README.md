# Neighbor quality residual, fold0 r01

This bounded development screen tests whether semantic-neighbor evidence adds quality signal beyond the same fixed logistic head. Both variants use the current stacking feature base: 33 SigLIP/DINO/stat logits and per-label source mean, standard deviation, minimum, and maximum (77 features). `neighbor81` adds only four predeclared values: the `k=5` quality-positive fraction and nearest-neighbor cosine from each of SigLIP and DINO.

The neighbor tables are reused from `20260907_semantic_neighbors_audit_r01`. Their query IDs match all 3003 fold0 rows exactly, their reference IDs are disjoint from fold0, and every reference belongs to fold 1 or 2. No neighbor search or `k` selection was repeated here.

For each of three saved outer partitions and seeds 42/43, `StandardScaler` and logistic regression (`C=0.1`) are fit only on `fit`. Only the quality threshold is chosen on `cal`; all held labels remain unavailable until scoring. The ten defect outputs are copied byte-for-byte from the exact corresponding `baseline_s{seed}` in the current full-stacking artifact. The separately reported original baseline is therefore comparable, but the primary test is `neighbor81` versus its newly fit matched `control77`.

## Results

| Variant | Seed | Score | Quality F1 | Delta vs matched control | Paired 95% CI | Quality FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| control77 | 42 | 14.232790 | 0.719682 | 0 | [0, 0] | 187 / 95 |
| neighbor81 | 42 | 14.255971 | 0.722000 | +0.023181 | [-0.060931, +0.113423] | 182 / 96 |
| control77 | 43 | 14.242876 | 0.718200 | 0 | [0, 0] | 198 / 90 |
| neighbor81 | 43 | 14.214876 | 0.715400 | -0.028000 | [-0.108307, +0.053730] | 202 / 90 |

The original fixed-block baseline comparison also swings with the saved fit/cal split: control77 is `+0.330817` for seed 42 and `-0.154589` for seed 43. It is secondary context, not evidence for choosing the control head.

**Decision: NO-GO.** The neighbor increment changes sign across the two prespecified seeds and both intervals cross zero. No variant was selected using held results.

This is a fold0 development screen whose base checkpoints and labeled fold1/2 neighbor reference pool were already available. It is neither independent validation nor an LB estimate.

`train.log` retains two implementation-only failures before the completed run: the first occurred before data access because the entry point lacked the repository import path; the second occurred during result formatting because binary support was `None`. No results were emitted by either attempt; the partial model directory from the second attempt was cleared before the complete run.
