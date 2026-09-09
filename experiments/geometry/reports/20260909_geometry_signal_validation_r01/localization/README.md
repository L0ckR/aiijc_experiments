# Localized mesh-edge resource16

Completed CPU-only resource probe under the registered geometry-signal parent. No labels, classifiers or GPU were used. Three dependency-free synthetic tests passed: open triangle/shared normal raster parity; closed cube90° dihedral plus scale/translation invariance; nonmanifold incidence plus an occluded-triangle signal rejection. Initial test harness dependencies were absent; preserved recovery history is in RECOVERY.md. Actual command/config are command_r02.txt/config_r02.json.

## Result

16 deterministic train IDs completed in26.314s, peakRSS1282.24MiB. All normal controls match the existing twelve-view native cache's first6views **pixel-exactly**. All maps are finite in[0,1], and the repeated first view is exact for every object. One real mesh has1,615,634 faces (8.921s); all of its faces participate. Compressed resource_maps.npz is4,753,605bytes. See resource_r01/results.json for each object's edge counts, timings and hashes. This proves alignment with that regenerated cache, NOT the organizer RGB normal PNGs.

## Numerical meaning

Exact-coordinate welding preserves all unique input vertex positions. Nonfinite/invalid indices reject; exact zero-area triangles are explicitly counted and removed. No face cap or sampled topology. For each welded edge: incidence1 is boundary, incidence>2 is nonmanifold; incidence2 gets acos(dot(oriented face normals))/pi. Thus winding disagreements may also produce a large angle; this is not a pure curvature estimator and duplicated faces contribute to nonmanifold incidence.

Each triangle carries its three opposite-edge descriptors into the same C++ z-buffer that generates normals. Only pixels inside the winning visible triangle and within1.25pixels of its projected edge carry the signal; hidden triangles cannot overwrite visible maps. The line band is inward, so entirely edge-on geometry or a very subpixel face may be absent. This is a visible-topology projection, not a complete topology certificate. Exact welding does not collapse almost-coincident positions. Small-angle dihedrals remain weak by construction; the fixed overlay is not retuned after visual inspection.

Baseline appearance is explicitly the prior **flat-normal NormalShading grayscale** transform, with a shared bounding-sphere radius and1.05margin, six canonical axis cameras336px. The proposed12token matched classifier can use duplicated6normal embeddings as control versus6normal+6overlay embeddings; both retain identical scalar geometry. Prior12camera and scalar-boundary experiments are not new here: the difference is the spatial location of mesh-edge attributes in the visible image.

## Artifacts and extension

resource_maps.npz: normal/overlay uint8[16,6,336,336,3], edge_maps float16 same shape with channels(dihedral/pi,boundary,nonmanifold), Unicodeitem_id, cameras[6,3,3]. Full schema is tensor_contract.json. Four saved montages show normal/map/overlay rows; the second object montage was inspected directly.

Naive full3074 extrapolation from this16object resource is~84minutes serial/~42minutes with2workers or~21minutes with4, before DINO extraction. This is uncertain because mesh complexity varies, not a measured full runtime. A full renderer must stream each item to disk; the resource script intentionally accumulates only16 objects and must not be used unchanged for all3074. Cache reuse of baseline DINO first6requires keeping the proven rig/shading unchanged. No full render or head training was launched by this lane.
