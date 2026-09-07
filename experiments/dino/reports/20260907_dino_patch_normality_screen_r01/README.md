# DINO local normal-reference screen

Completed. The spatial branch produced a small positive development effect, not a large or statistically established gain.

| Seed | Global DINO quality control | Global reference features | Local patch features |
|---|---:|---:|---:|
| 42 | 13.389585 | 13.389585 | 13.407407 |
| 43 | 13.476068 | 13.434678 | 13.498170 |

These are full competition scores on the same 1021-object development screen. The ten defect probabilities, thresholds and binary predictions are identical across the three arms within each seed. The primary patch-versus-global-reference difference is +.040657 on average, with paired bootstrap 95% interval [-.044215, +.138735]. Relative to the zero-feature control it is +.019962, interval [-.059404, +.099741]. Both intervals include zero. The recipe stays a small positive candidate; it is not promoted to a submission and is not evidence of approaching19.

The method extracts frozen DINOv2-B336 foreground patch tokens, chooses five good reference objects by global cosine similarity, then builds distance maps for six 24x24 patch rasters. The quality head receives121 spatial and reference summaries. The reference bank contains223 labelled good training-support objects outside every head-training, calibration and screen ID. Selecting good references is supervised; no query labels select references. Both compared reference arms have the same support data.

Head fitting uses1553 objects from original fold2; calibration uses500 fold1 objects; screening uses1021 other fold1 objects. Each quality arm starts from identical parameters and uses the same batch order/dropout RNG, fixed8 epochs, and training-only feature scaling. The common ten-defect head is trained separately. The historical screen and geometry feature selection have been reused, so this is a development experiment.

GPU extraction processed3074 queries and257141 reference patches in217.2 seconds, peak allocated GPU memory702639616 bytes. Cached global embeddings replayed with minimum cosine.999993. The CPU head comparison took26.2 seconds. Independent review found no reference/query overlap, masking or alignment error. Four direct assertions verify background/empty-view handling, spatial adjacency, and external sample-weight ID exclusion/alignment in the related training extension; pytest is not installed.

Primary files: [extraction](extraction_results.json), [screen results](screen_results.json), [actual head protocol](screen_config.json), [per-object quality changes](quality_error_changes.csv), [configuration](config.json), [extraction command](command.txt), [training command](screen_command.txt). Binary prediction arrays in `*_screen.npz` cover the final1021 IDs of the1521 stored calibration+screen IDs; probabilities and labels cover all1521. Checkpoints are under `experiments/dino/models/20260907_dino_patch_normality_screen_r01/`.

Method inspiration: [AnomalyDINO](https://github.com/dammsi/AnomalyDINO), [UniVAD](https://github.com/FantasticGNU/UniVAD). This is our adaptation to heterogeneous normal-map renders, not a reproduction of their benchmark. Pooling all reference-view patches before nearest matching can hide which reference/view explains an anomaly; the stored maps cannot reconstruct that information.
