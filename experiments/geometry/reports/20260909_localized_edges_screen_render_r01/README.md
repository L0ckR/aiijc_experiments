# Streaming localized maps for fixed3074

Four CPU processes, eight pending tasks maximum, external per-item compressed artifacts. No GPU or label loading. Same executed resource numerical renderer and cameras; all16 resource rows are reused only after original input hashes match. Every mesh and old native baseline NPZ is SHA256 checked immediately before reading and recorded per item. Normal pixel parity against the previous first6views is recorded for ALL rows; nonexact cases do not silently inherit cached embeddings.

Each item NPZ stores scalar Unicode item_id, normal and overlay uint8[6,336,336,3], edge_maps float16[6,336,336,3], camera_matricesfloat64[6,3,3]. Sibling item.json records source contract, mesh/baseline/artifact SHA, exact/changed-pixel/maxabs parity, geometry counts and timing/RSS. Resource reused rows reference original resource metadata rather than inventing counts.

Resume uses the SAME command/config. It rejects a differing immutable contract, modified mesh/baseline/artifact, invalid shapes or partial published NPZ/metadata pairs; temporary files are not trusted. Completed caches reject rerun. A process crash during the narrow NPZ/metadata publication interval requires inspection/recovery of that item rather than silently accepting an unproven file. Worker exceptions mark failure.json and stop successful completion. Final complete.json/results.json are written only after all3074 validated records exist. No model-score claim.

Runtime progress and current PID: progress.json; start command/pins: launch.json. Large outputs remain outside Git at the configured Windows artifacts path. Input per-item provenance is retained beside those outputs and in final results records.

## Actual completion

Completed3074/3074 in1563.521s (26.059minutes). All3074 regenerated normal arrays match previous native first6views exactly:0changed pixels/maxabs0.16resource objects reused. Atomic output size838,059,457bytes; largest individual worker peakRSS5484.898MiB (NOT total concurrent memory). All peritem arrays passed finite/range/shape/ID validation before and after serialization. Primary local results.json equals external renders/complete.json. COMPLETION_AUDIT.json records unchanged source/config pins, exact manifest coverage, artifact presence/size/sidecars; it does not falsely claim a second complete pixel or838MBhash recomputation.

The separate diagnostics_r01 is label-free posthoc inspection of frozen3074×72 edge_scalar.npy, with config/source/input hashes fixed before compute. It reads no labels or scores. Visible dihedral occurs in3054objects, boundary1542, nonmanifold835; no object is zero across all6views/all3channels. All72columns are finite and nonconstant. Median per-view occupied fraction is6.214% for dihedral,0 for boundary/nonmanifold. Boundary p95 occupancy0.7573%, nonmanifold p95 occupancy0.1355%; this is a sparse local representation, so zero p95 intensity often means less than5% pixel support rather than a broken channel. Full per-camera and72-column statistics are in diagnostics_r01/results.json.

These counts concern VISIBLE edge projections after exact welding and rasterization, not the prevalence of true defects or all hidden mesh boundaries. No classifier conclusion follows from this diagnostic.
