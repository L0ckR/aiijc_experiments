# Single-model campaign: current queue

Observed UTC: 2026-09-06T19:20:00+00:00

Target: verified individual model >19/20, w1=w2=10. Not achieved.
Best completed fold0 cross-calibrated single checkpoint:14.339099283
(Colab metric+normal-reflection epoch1; the full three-epoch job completed).
Completed metricfold1:3epochs, selectedepoch1 unchanged, crosscal14.232868732.
Completed BCEfold1:3epochs, selectedepoch2, crosscal14.221908962. Against
metric best-of3 the delta is -0.010959770 with paired bootstrap95%
[-0.214541785,+0.196711125]; metric remains the default loss.
Completed attention-pool fold1 epoch1: crosscal14.377655373, improvement
+0.144786642 versus matched last4-block metric epoch1, paired bootstrap95%
[+0.027207350,+0.275689744]. The exact fold0 confirmation failed at
crosscal13.995873962 with matched delta-0.209848321, so this branch is closed.

| Local model | Confirmed master PID | Latest log |
|---|---:|---|
| single19_siglip_last1_fold1 | finished | crosscal14.3411780446; delta+0.108309313 vs last4 |
| single19_siglip_pool_fold0 | finished | crosscal13.9958739617; matched delta-0.209848321 |
| single19_siglip_metric_fold0_epoch1_replay | finished | same-row14.452725308; immutable comparator retained |
| single19_siglip_pool_only_fold1 | finished | crosscal14.069925503; rejected by independent audit |
| single19_siglip_resolution512_fold1 | finished | crosscal14.386717265; no primary gain |
| single19_siglip_patch_pool_fold1 | finished | crosscal14.157084910; rejected by independent audit |
| single19_openshape_compact | 494664 | fresh feature extraction active; four fixed runs queued |

- T4 single19-ui: same server handle and fresh assignment proxy confirm the VM
  was not lost. The three-epoch producer completed with exit0. Epoch1 reached
  5961/5961 and its immutable verified OOF scores
  14.339099283 crosscal, +0.051029599 versus historical best fold0 with
  CI[-0.136472039,+0.286163073]. Epoch2 is running.
  All8964 PNG were verified. The CLI stored proxy token expired after about one
  hour and caused misleading404 responses; monitoring now resolves the current
  proxy in memory without changing local SDK state. Epoch2 completed, but its
  selected checkpoint crosscal14.288226760 is-0.050872523 below epoch1, with
  paired95%CI[-0.266588855,+0.162703741] and qualityAP-0.003008024. Same-row
  selection had risen to14.524580658, exposing additional calibration/selection
  optimism. Epoch3 same-row fell to14.413060959. The final producer snapshot
  selected epoch2 and retained its OOF rather than separate epoch3 probabilities;
  an independent best-after-three audit is running. Epoch1 remains the best
  verified cloud checkpoint by strict cross-calibration.
- Pool-only fold1 completed and was rejected. Its strict crosscal14.069925503
  is-0.162943229 versus matched last4 with CI[-0.348059493,+0.023151426],
  and-0.307729870 versus last4+pool with CI[-0.511100267,-0.087465535].
  QualityAP0.814166541 is also below both controls.
- Last1 fold1 completed at crosscal14.341178045 versus matched last4
  14.232868732: delta+0.108309313, paired95%CI[-0.069999300,+0.265477345].
  QualityAP fell from0.834483538 to0.828728312, and the interval includes zero.
  Against last4+pool it scores-0.036477329 with CI[-0.212692247,+0.128102232].
  Independent immutable audit therefore rejects promotion.
- The matched fold0 pool audit now waits for both poolfold0 and an exact
  one-epoch last4 replay. Both completed: exact matched delta is-0.209848321,
  paired95%CI[-0.436937306,+0.010411098], and qualityAP fell0.002768253.
  The positive fold1 direction did not replicate, so pool+last4 promotion ends.
- Poolfold0 completed and failed the preliminary historical control:
  crosscal13.995873962, delta-0.292195723 with paired95%CI
  [-0.526371552,-0.046789642]; qualityAP also fell0.001454655. Exact matched
  replay is now secondary confirmation of the same negative direction.
- True512px SigLIP pool+last4 completed at crosscal14.386717265, a new numerical
  fold1 maximum. Against the exact384px pool+last4 control, however, delta is only
  +0.009061892 with CI[-0.156214840,+0.160216461]; qualityAP gains0.002124.
  Against last4 it gains0.153848533 with CI crossing zero. Independent hashes,
  true512 configuration and epoch1/horizon3 audit pass; no fold0 promotion.
- Supervised patch projection+pool completed and was rejected. Its strict
  crosscal14.157084910 is-0.220570463 below pool+last4, with paired95%CI
  [-0.428045551,-0.043588701]; qualityAP also fell from0.836191480 to
  0.807753556. The weaker pool-only control delta was+0.087159407 but its CI
  [-0.082443056,+0.268142682] crosses zero. Independent hashes and the intended
  trainability contract passed, so this is a result failure rather than a run
  failure; no fold0 promotion.
- Drive cache_v1 already contains8964PNG in18shards plus the immutable base bundle
  (3.529GB). A5.729MB content-addressed overlay was uploaded to
  `cache_addon_v2_40678d0df9c6`; every payload and READY was read back with matching
  SHA256. Independent audit restored and hashed all9045files/3.599GB, including
  all8964 images, then removed its temporary directory; the Drive cache passes.
- Topology compactcache: resumed exact3074rows; regular4workers2GiB,
  serial32oversized4GiB. Extraction and independent audit completed3074/3074.
  The three-arm gate was rejected: adjacency-minus-zero mean+0.019005,
  95%CI[-0.072596,+0.137353]; explicit edge gain was unstable across seeds.
- Learned cross-view covariance was rejected: mean delta-0.227854,
  paired95%CI[-0.478290,-0.032461], with both quality AP values lower.
- Full-view PCA+geometry kNN was rejected at12.545805. It improved the old
  simple kNN by+0.448781 but remained-0.927007 below the mean neural controls,
  paired95%CI[-1.436369,-0.419471].
- Metric/BCE comparison uses bestcheckpoint afterthe same3epoch budget.
  Poolfold1 and last1block gates use epoch1 vs epoch1 withsame3epoch scheduler.
  Historical fold0 metric epoch1 probabilities were not retained: poolfold0 is
  compared conservatively against the stronger best-of3 fold0 baseline. If that
  result is ambiguous, an exact one-epoch baseline replay is required before a
  replication claim.
- No completed benchmark is inferred fromsmoke,trainloss,orprocessliveness.
- An exact OOF oracle/error audit rejects threshold tuning as the main gap.
  Same-row exact tuning raises best fold0 only14.28807->14.46450 and fold1
  14.37766->14.58387, explaining3.74%/4.46% of the distance to19. Quality alone
  loses2.75/2.56 score points, followed by simple, lowpoly, noisy and open.
  Reaching19 requires both quality and support-weighted defect F1 above0.9, so
  the active priority remains stronger representations rather than rescue sweeps.
- A16-batch saved-head gradient audit found no quality-versus-defect conflict:
  shared-gradient cosine stays positive at+0.16..+0.26 and joint steps harmed
  quality in0/16 batches. PCGrad is therefore not promoted; prior separate heads,
  quality weighting and ASL were already negative.
- An exact/near-duplicate label audit found no actionable noise groups. All8964
  exact six-view hashes are unique; among the fixed1553 training rows no pair met
  the avg-cosine>=.98 and min-view-cosine>=.95 gate. Quality consistency has zero
  violations (all234 quality-positive rows have no defect), so relabelling and
  group smoothing are not promoted.
- A registry-wide CPU audit found no untested classical head with evidence to
  beat14.34. The next distinct causal gate after pool-only/512 is supervised
  SigLIP patch projection+pool; preparation is CPU-only while GPU is occupied.
- The next larger encoder candidate is SigLIP2 Giant-Opt384 at an exact pinned
  revision. Its estimated8--11GiB requirement prevents a launch in the current
  allocation; no weights were downloaded. Any compact gate must retrain matched
  Giant and SO400M heads before identical last4+pool adaptation. Download only
  model.safetensors+config.json: the9.31GB snapshot duplicates weights in .bin,
  while the required Giant payload is4.655GB. Package review is adding an
  executable27.354GB free-disk gate before it can be dispatched. Final package
  SHA46d44b376794... passed two independent reviews and seven tests. Its first
  CPU watcher was stopped while still waiting, before remote mutation: review
  found that the ordinary CLI path could reuse a stale stored proxy and mutate
  auth/session state. Final package0c6a102261... now writes an atomic SHA/size
  manifest for14 required artifacts and passed8 tests; process-local transport
  passed4 stale-token/state-identity tests. The first rearmed watcher stopped
  before mutation on a transient assignment read while the same T4 assignment
  remained live. Waiting-only bounded retries then passed independent review.
  Exact watcher PID477420 reached preflight after the old local exec became
  terminal, but fresh-proxy resolution failed before runtime construction;
  independent audit confirms no remote execution, upload or staging directory.
  A separately reviewed terminal-rearm mode passed nine negative tests. Its new
  watcher PID481437 has a separate claim/provenance and currently retries only
  read-only `complete.json` after transport connection errors. Connectivity
  recovered; authoritative exit0, endpoint/T4, absent staging directories,
  disk and GPU gates all passed. Both matched encoder smoke runs passed, and the
  remote pipeline finished SO400M extraction and both1553-step control fits.
  A single read-only Contents snapshot at19:32:50UTC confirms the same T4 and
  `stage=extracting, model=giant`; the stale local stdout is only a stream issue.
  Collector PID482790 is pinned to watcher481437 and waits without network.
  An independent source/log audit found no optimizer bug in the large raw loss
  spikes. Both seed step600 rows map to the same rare quality-positive object;
  its positive/metric multiplier1.18709 makes a logit near-4 produce loss4.77.
  Workers0/2 order matches, the1553-step tail is194x8+1, synthetic accumulated
  gradients agree to2.22e-16, and AMP/freeze/seed/split/selection contracts pass.
- OpenShape PointBERT no-LVIS is the next distinct 3D encoder candidate. Its
  deterministic3074-object raw package, exact pretrained/support hashes,
  chunked largest-mesh path (877MiB RSS) and five CPU tests passed an independent
  audit. Its content-addressed prepared point cache completed3074/3074 in238s,
  using737,760,128bytes with1.55GiB peak RSS. The resealed cache-integrated
  package passed an independent review: archive89292915d68c..., manifest
  5b0b063c83e1..., all3074 cache rows and ten tests verified. One-shot watcher
  PID488474 observed the exact patch pipeline complete/exit0 and launched exactly
  once after the lease and free-memory gate. Smoke passed; PID494664 is now
  completed fresh feature extraction and warmup, then entered frozen seed42 fit;
  epoch1 has reached300/777 steps. Four fixed fits (frozen/full encoder,
  seeds42/43) and an independent saved-result audit follow.
  Drive backup was skipped cleanly: only~230MiB was free versus~873MiB needed,
  and no target directory or READY marker was created.
- SAM rho0.05 is a new optimizer-only candidate motivated by observed training
  overfit. Its reviewed CPU gate completed four8-epoch fits in48s. Producer
  results show both seed deltas negative (mean-0.248150, fixed-calibration paired
  CI[-0.615472,+0.079031]); the independent audit exactly reproduced all four
  scores/AP, thresholds and bootstrap. QualityAP fell for both seeds, so the
  branch is closed without a rescue sweep. It used no GPU.
- A fixed quality-directed input-feature adversary at radius0.05 was also
  rejected in a matched CPU gate. Seed score deltas are-0.117040454 and
  -0.144410884 (mean-0.130725669), paired95%CI
  [-0.558965898,+0.278035838]; quality F1 and qualityAP fell for both seeds.
  This is distinct from weight-space SAM and does not justify a radius sweep.
- A one-shot hard-error quality curriculum after two warmup epochs was rejected.
  It mined actual train-only FP/FN rather than predefined strata, but seed deltas
  were-0.016079093 and-0.284512235 (mean-0.150295664), paired95%CI
  [-0.382397706,+0.038385317]. Quality F1 fell for both seeds and QAP was mixed;
  the fixed recipe is closed without a sweep.
- Uni3D-L no-LVIS was screened as a larger307M-parameter 3D successor to
  OpenShape. Architecture,493 expected checkpoint keys/shapes and a CPU grouping
  fallback pass seven tests, including three real10k-point objects. The615MB
  checkpoint is not downloaded or launchable because its official HF artifact
  has no explicit weights license and publishes no tensor index for strict-load
  verification. The permissive fallback is PointNeXt-S C64: an MIT-labelled
  18.2MB converted checkpoint at pinned revision with a4.53M-parameter CPU
  gradient smoke. Its96 tensors strict-load exactly and a pretrained2x1024
  reference forward plus stem/input gradients pass on two real cached objects.
  It is still not launch-ready: official PyG indices for torch2.14/cu130 contain
  neither torch_cluster nor torch_scatter, while local nvcc12.0/12.9 fails the
  required CUDA13 major-version check. Native grouping equivalence and GPU peak
  therefore remain unverified; active packages/GPU were untouched.
- EVA02-L/14 at448px is the next prepared image-encoder candidate after Giant.
  Its official timm checkpoint is MIT, pinned to revisionfae13da4..., size1.220GB
  and SHA1b54182f...; weights were not downloaded. A53-file executable package
  and seven CPU tests cover a fresh matched SigLIP448 control, own8-epoch heads,
  seeds42/43, identical1553/500/1021 rows and one last4+native-pool adaptation
  epoch. Estimated T4 usage is4--7GiB but remains unmeasured; dispatch is gated
  behind Giant collection and independent package/watcher review.

Reports: single19_metric_fold1_final/, single19_colab_ui_snapshot.json,
single19_topology_gate_protocol.json, single19_topology_gate_waiter.json.
