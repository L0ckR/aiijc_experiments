# New signal audit: pretrained raw3D TRELLIS occupancy latent

Selected executable branch: TRELLIS SparseStructureEncoder with raw64³ triangle surface occupancy. This is a different representation from the tried normal render probes and pooled visual embedding losses. All encoder weights and source already existed locally. It needs only installed PyTorch/safetensors, avoiding currently missing torch_cluster/torch_scatter native dependencies.

The local GPU smoke is complete: first forward0.466724s, repeat0.015192s, peak allocated244111360bytes. The checkpoint SHA and all74 tensors matched strictly; posterior mean has shape1×8×16×16×16, is finite and repeats exactly. These are feasibility results, not quality evidence. See `experiments/geometry/reports/20260907_trellis_local_smoke_r01/results.json`.

A C++ triangle/AABB separating axis kernel compiled with `g++ -O3 -shared -fPIC` produced bit-identical occupancies and matching coverage on all32 historical raw meshes, plus open-triangle and tetrahedron-with-degenerate-face fixtures. The32mesh total including I/O is0.120575s versus historical Python99.06s; different threading/startup conditions mean this is a throughput feasibility comparison rather than controlled benchmark. It uses the same raw positions/faces and no repair, fill or welding. See `voxel_validation.json`, `voxel.cpp`, `fast_voxel.py`, `validate.py`. Equality on these inputs is not a proof of bit equality for every floating point near-boundary triangle.

Full fixed3074row extraction is now a separate experiment, `20260907_trellis_latent_screen_r01`. It retains spatial posterior mean8×16³ FP16 and536 pooled features (512spatial4³ +24channel mean/max/std). Labels are not read by feature extraction; original train/calibration/screen manifest order is preserved. Training and calibrated evaluation remain necessary.

Other audited branches:

- Flat/smooth normal discrepancy was already tested through four rounds. Expanded matched96+96 probe bestAUC.661296/AP.576163 was rejected; repeating it would not be new.
- TripoSG prepared smoke downloads VAE on execution and requires torch_cluster FPS; no local data/pretrained/triposg directory was found. Current environment torch2.14.0+cu130 lacks torch_cluster and torch_scatter. This is more setup risk than TRELLIS, not evidence against its representation.
- PointNeXt checkpoint/package exists, but native grouping remains unconfirmed. Historical v2 T4 package has predecessor ordering; this audit does not alter it.
- Generic geometry FiLM and geometric cluster source routing have historical implementations/results. A genuinely semantic-conditioned geometry classifier would need an explicit distinction from those controls.

Main limitation:64³ occupancy discards subvoxel faceting, winding, and multiplicity of coincident/intersecting surfaces. It could improve shape/structure judgments, but cannot be assumed to solve lowpoly or open defects. The old OpenShape weak result also prevents treating pretrained3D as automatically useful. Advance only on matched classifier/calibration score and perlabel AP, with held-out fold0 untouched by the screen.
