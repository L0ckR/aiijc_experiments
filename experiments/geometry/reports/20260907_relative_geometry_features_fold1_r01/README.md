# Train-reference relative geometry: held original fold1

Completed feature extraction: **8964 × 108 float32**, 36 fixed source columns × three transformations. **GO for the planned frozen-head comparison; predictive gain unmeasured.** No labels read, model fitted, GPU used or active job changed.

Frozen SigLIP `data/siglip2_so400m384/train.npy`: mean raw six views, then L2. Exact cosine top15 over original folds0/2 (5999 references), batch256, stable cache-order tie breaking. All8964 are queries; exact self ID masked before search for every reference query. Fold1's2965 objects never enter reference or fitting statistics. Eight mixed queries independently reproduced exact top15 using a smaller batch.

Fixed source columns are enumerated in `config.json`: base log_faces, global planarity/linearity, adjacent-normal cosine mean/std/q10, render-detail mean/std/max; statistical render gradients at1/2/4 mean/max/std, triangle log aspect/area mean/IQR/q90, local variation/roughness mean/IQR at k8/24/64. These capture relative tessellation/detail, roughness and flatness within semantic object neighborhoods. Selection was semantic and label-free; no y ranking or tuning. This materializes the relative geometry hypothesis from `20260907_semantic_neighbors_audit_r01`; it does not repeat label-neighborhood smoothing.

For each source column, reference-only finite median imputes missing values (all-missing fallback0). Scale is IQR of median-imputed reference values (IQR≤1e-12 fallback1). Three contiguous36-column blocks:

1. `relative_delta__<source>` = (query − median of15 neighbors) / reference scale.
2. `relative_iqr__<source>` = IQR of15 neighbors / reference scale.
3. `relative_percentile__<source>` = (count neighbors < query + 0.5 count neighbors = query) /15.

No clipping or additional transformations. Actual inputs have zero missing entries and no zero-IQR columns. All features finite; maximum absolute delta28.1193. Neighbor cosine minimum .75622, median .92339. Zero self neighbors and zero fold1 references. Build7.599s, peakRSS874.48MiB, CPU2 threads. Three tests pass, including synthetic missing/all-missing/zero-IQR handling, fit-only invariance, midrank arithmetic and full saved-cache contract. Synthetic all-missing test emits the expected NumPy all-NaN warning; fallback remains finite.

`features.npz` loads without pickle. Keys: `item_id` and `ids` (identical Unicode8964), `features` [8964,108], `feature_names` [108], `source_feature_names` [36], `fold` [8964], `reference_ids` [5999], `neighbor_indices` [8964,15] indexing reference_ids, `neighbor_cosines` [8964,15], `fit_median`, `fit_iqr` (actual safe divisor), `fit_raw_iqr` [36]. Source/cache/script hashes in results, per-column ranges and imputations in `column_audit.csv`.

Reproduce with `command.txt` from repo root. Only this run directory was written. Central registry is delegated to parent. This cache is valid specifically for original fold1 holdout: **rebuild reference selection and fit statistics for another outer holdout**. Reference-query neighbor sets exclude self but include other originalfold0/2 objects; if an inner validation requires strict reference isolation, rebuild there too. Current extraction does not establish a score gain or >19 feasibility.

Exact replication of `20260907_relative_geometry_features_r01`: same IDs, columns, preprocessing and transforms; only held/reference folds changed. `replication_checks.json` independently confirms exact reference medians/IQRs from folds0/2, ID hashes, and unchanged original fold0 cache SHA256. No calibration split was created; parent runner owns that protocol.
