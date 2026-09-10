# DINO duration: adversarial design and preflight review

2026-09-10. **Status: source review complete; the subsequent CPU probe caught a concrete metadata defect missed by this review, now corrected as documented below.** The initial design review preceded source creation; this document was updated after reading the implementation and then after the CPU-probe correction. This reviewer performed no training, GPU operations or central/source edits. Source-level checks below are not claims of completed training or successful runtime assertions.

## Priority and scientific definition

One fixed last4 comparison, two seeds42/43, six image epochs on the same train5461/cal500/held3003, is a reasonable next optimization-budget hypothesis. The existing larger DINO regime improved both metric blocks in all four same-held comparisons with the old smaller regime. That does not prove another three epochs will help on5461: those earlier contrasts changed data amount, update count and preprocessing together. This proposal should be described as a **duration plus cosine-schedule experiment**, not an established improvement or an isolated causal effect of optimizer updates.

Existing last4 training took449.293/485.445 seconds for three epochs. Doubling both gives approximately1869.476 seconds of training before inference/audit overhead; this is extrapolation, not measured new runtime. Keep the two-fit scope. There is no justification here for a depth grid, SupCon addition, new source, epoch selection or automatic full8964 refit.

The fixed three-epoch controls and six-epoch candidates start from each seed's same saved warm head, pretrained backbone, train5461 geometry scaler and IDs. Both predict all eleven labels. Their LR schedules differ after the first epoch; identical first-three-epoch weights or trajectories must not be claimed. Only initialization, input order, batching and stochastic execution recipe are meant to match. Held fold0 already has development history; seeds do not constitute independent populations.

## Reference implementation facts the new source must preserve

`scripts/train_dino_dense_depth_large.py:52–56` explicitly reseeds before model creation and **again after** `make_model`, then creates `loader(..., shuffle=True, seed=seed)`. Consequently, loading the already saved warm state can replace the warm fitting without changing FT RNG, provided that second reseed is retained and no intervening global RNG draw is added. `make_model` at `scripts/train_dino_dense_depth_screen.py:31` strictly loads the warm head into the new pretrained DINO model and enables gradient checkpointing.

`scripts/train_v2.py:34` gives the DataLoader its own seeded generator and persistent workers. A sequence of plain `torch.randperm(seed)` calls is not an equivalent reconstruction: the generator also serves worker base-seed/RandomSampler operations. The first three actual complete5461-object order lists must match the saved baseline order JSON exactly. Predeclared next-three orders should use the same loader semantics, with an isolated generator so worker startup does not consume the head's global dropout RNG.

The original loop uses microbatch2, accumulation4 with the existing final-short-window weighting, backbone `eval()` while last4 blocks and norm remain trainable, head training dropout, the pinned precision contract, GradScaler1024 and zero skipped updates. Expected new successful updates are4098 per seed. The new runner retains this logic, as checked below; actual update success remains a runtime condition.

The saved original first-update block8–11 gradient norms and sampled parameter change can sensitively check warm/data/RNG compatibility: the initial LR is identical for cosine3 and cosine6. This can be checked during the actual first update, without a separate resource fit. Later trajectories are expected to differ.

The old checkpoint construction at `scripts/train_dino_dense_depth_large.py:78` saves trainable model state and provenance, **not optimizer/scheduler state**. Starting from saved warm heads with a new optimizer is a new six-epoch run. Loading the three-epoch endpoint into a fresh optimizer would instead change the proposed comparison and must not be called exact resume.

## Frozen comparison and stopping rule

Keep the existing three-epoch results/calibration unchanged. Freeze both new final raw/replay artifacts before opening cal500 targets, then freeze both new cal500 recipes/binaries before held3003 targets. Evaluate only the declared final sixth epoch. No intermediate held scores or post-result threshold rescue is part of this design.

A negative or mixed full-model result stops escalation of this duration recipe. Preserve any measured secondary positives with their scope, but do not substitute a favorable defect splice or seed for the primary eleven-output comparison. Even a positive same-held result is reused-development evidence requiring a separate promotion decision, not proof of >19 or LB gain.

## Actual source/config review completed

Reviewed `scripts/train_dino_duration_large_r01.py` SHA **`8f7ee61799cf8b817763ac307341de59a500541a5a470b6e92136c11509760e8`**, config SHA **`dead34bb67e8c0cead15061b62bb0650450b900b82381450ef30d872678405ce`** and the prepared experiment card. No additional mandatory correction was found within this review's scope.

- Lines36–41/60–61 generate plans using the actual legacy DataLoader, not a substitute random permutation, and compare the first three complete orders exactly with each original seed. Line103 requires every actual epoch order to equal its plan. The isolated DataLoader generator is inherited from the same loader function.
- Lines74–77 load the saved warm state; train IDs, seed, preprocessing and precision must match, and its file SHA must equal the original last4 record. Lines55–56 apply the saved train5461 geometry transform without fitting a new scaler; line65 checks all source image hashes. The config includes pins for both warm checkpoints, original config/results, image manifest, scaler, order files, calibration recipes and saved control predictions.
- Line81 preserves `seed → make_model(warm head) → seed again → loader`. The optimizer begins fresh from the same warm/backbone state. Lines84–85 explicitly check the cosine6 LR and retain backbone-eval/head-train behavior. Line100 compares the first-update gradient/update record exactly to the historical control. These controls establish the intended stochastic recipe and sensitive initial compatibility; they do not separately record or prove every dropout mask throughout six epochs.
- Lines87–104 retain sample-weighted tail accumulation, clipping and zero-skipped-update checks, ending at4098 updates. The inspected tests exercise the actual AdamW/CosineAnnealingLR rates and the final5-object accumulation window. This reviewer did not run tests or the GPU step; root's CPU checks and the later runtime records provide execution evidence.
- Lines109–112 save both final raw/replay outputs and their hashes before cal500 targets. Lines117–120 freeze both recipes/binaries and hashes before held targets; lines134–139 recheck frozen artifacts and input pins. Lines125–133 compare the same-seed three- and six-epoch full eleven-output binaries with exact cal+held ID alignment. No all12, intermediate epoch selection or two-model splice was introduced.

The card and final result note accurately say duration plus LR trajectory and reused-development heldout, without an optimizer-resume or pure-update causal claim. The saved controls need no new training merely to provide this comparison. Runtime failure of order/first-update/replay checks must remain a failed experiment, not be relaxed after seeing held results. Continue with the already planned launch checks; no extra approval ceremony or speculative resource fit is needed.

## Correction caught by the actual CPU probe

My earlier statement that no blocking source defect was found did **not** establish runtime compatibility of the saved metadata. I missed the direct `warm['preprocessing'] == sc` comparison: the saved warm dictionary contains NumPy arrays for median/mean/std, while the scaler JSON decodes those fields as lists. Dictionary equality attempts to convert a multi-element NumPy comparison to a boolean and raises `ValueError`. The CPU probe caught this before any GPU fit. This is a concrete missed defect in the source-only review, not a changed scientific hypothesis.

Root corrected the unexecuted runner to call `same_preprocessing`, using exact `np.array_equal` for those numeric arrays and ordinary equality for the remaining metadata. Positive list-versus-array and changed-value negative tests were added; the second CPU probe uses the same helper. The failed probe plus original config, draft source and test snapshots are preserved in `preflight_failure_r01/`, which I confirmed exists. No failed GPU training is implied.

The corrected source snapshot is **`cecba3d9819ea0a915da951c76580c539f177a25d13ede9795dc54f4efedf00e`**, config **`4e32647fcf7de65e425a44eda48212d1bbc8412dfbd7b2edb7cdc50befb8e08a`**. I checked the presence of the exact array comparator and its use at the warm-scaler assertion; I did not rerun the probe or tests. The earlier pins above describe the superseded draft, not the corrected launch candidate. The model, normalization values, training orders and duration/schedule comparison are unchanged. The planned actual CPU-probe PASS remains the launch gate; this note requests no extra audit cycle or permission.
