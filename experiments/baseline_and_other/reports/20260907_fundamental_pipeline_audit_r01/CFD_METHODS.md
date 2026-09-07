# Surface-mesh quality feature coverage versus CFD checks

This is a source-level coverage audit of the current geometry feature families. OpenFOAM's `meshQualityControls` primarily evaluates **volume cells**: non-orthogonality, cell/face pyramid volume, cell determinant/Jacobian, concavity and volume ratio depend on owner/neighbour cells. They cannot be computed faithfully from the challenge's triangle surface (`vertices`, `faces`) alone. A CFD solver would therefore add an arbitrary tetrahedralization and boundary-condition confound, rather than expose a pretrained quality signal.

## Already covered; do not rename as new

| Quality concept | Current evidence | Coverage and limitation |
|---|---|---|
| Triangle aspect, regularity, area, long edge | `src/stat_features.py::mesh_statistics` | Rich quantiles/tails, including aspect thresholds and normalized area. This already covers triangle sliver proxies and much of surface skewness/min-angle behavior. |
| Local size variation / gradation | current g766 interactions and adjacent size ratios | Present. Global edge/area distributions are also present. |
| Boundary and non-manifold incidence | `src/features.py`, `src/topology.py` | Raw and welded boundary/non-manifold edge ratios exist. These count incidence but do not describe boundary-loop geometry. |
| Degenerate, repeated and duplicate elements | `src/features.py`, `src/topology.py` | Invalid faces, repeated-index faces, duplicate faces/vertices, collapsed welded faces and unused vertices exist. |
| Connected fragments | raw and welded component count/largest/small-component ratios | Present, largely vertex/count weighted. Render component summaries add view-space evidence. |
| Adjacent normal/dihedral behavior | `adjacent_normal_cos_*`, local normal/roughness families | Present, but `abs(dot)` removes signed fold/orientation information. |
| Global winding/volume consistency | `signed_volume_abs`, `absolute_tetra_volume`, `winding_consistency` | Present as a global aggregate; opposite errors can cancel and open surfaces make volume interpretation weak. |
| Self-intersection | `src/self_intersections.py`; `src/cgal_self_intersections.cpp` | A bounded approximate proxy exists; an exact CGAL screen also exists separately. It is not a novel g766 family and the bounded proxy is not exhaustive. |
| Render holes, border contact, silhouettes | `src/stat_features.py::render_statistics` | Already useful for `open`/`partial`; image-space holes are not topological boundary loops. |

## Gaps worth a CPU feature extraction

1. **Boundary-loop geometry and area-weighted shell summaries** — Build exact boundary half-edge chains after welded and raw indexing. Record number of closed loops/open chains, loop length divided by total edge length, maximum-loop fraction, loop diameter, endpoints/branch vertices, and boundary length by connected component. Add component surface-area fractions and count of tiny-area shells. These are new relative to boundary-edge ratio and vertex-count components. Expected relevance: `open` first, then `artifacts` and `noisy`. A measurable test should compare a fixed zero-new-feature control against these columns under the existing train/cal/screen protocol.

2. **Directed orientation contradictions and signed folds** — For every manifold edge, test whether its two incident directed half-edges oppose; report conflict fraction and conflict connected-component sizes. Compute signed dihedral angle using edge direction, rather than `abs(normal dot normal)`, with tail mass near 0 and pi and spatial clustering of sign reversals. Also compute signed volume separately per closed connected component before aggregating. This exposes local flipped patches hidden by current absolute cosine/global winding cancellation. Expected relevance: `artifacts`, `open`, `noisy`.

3. **Vertex one-ring differential defects** — Compute angle-sum defect, mixed-area normalized mean/gaussian curvature, cotangent-Laplacian magnitude, and robust one-ring edge-length/face-area coefficient of variation. Save quantiles plus fractions and connected clusters above train-fixed geometric thresholds. This is a surface analogue of CFD smoothness/non-orthogonality and is distinct from existing sampled PCA roughness and adjacent size ratios because it uses mesh connectivity at each vertex. Expected relevance: `noisy` and `artifacts`; low-poly may respond to curvature concentration, but raw face count and existing gradation remain the stronger controls.

Exact full-mesh CGAL self-intersection or polygon-soup orientation predicates could improve the existing bounded proxy, but should be presented as a fidelity upgrade, not a new concept. CGAL explicitly supplies self-intersection predicates, degenerate edge/face checks, cap/needle triangle predicates, connected components, face orientation and repair primitives. Its manual also notes that a combinatorially valid surface mesh may still contain self-intersections and degeneracies.

## Recommended order

Start with boundary-loop geometry plus directed-edge orientation in one label-free CPU cache. Both reuse the same half-edge table, are cheaper than exact all-pairs intersection, and target labels whose current features collapse spatial structure into ratios. Add one-ring curvature only if the first cache is computationally stable on the largest meshes. Do not compute OpenFOAM cell Jacobian, cell volume ratio or non-orthogonality unless a canonical volume mesh becomes part of the supplied data.

Sources: OpenFOAM v2606 mesh quality controls: https://doc.openfoam.com/2606/tools/pre-processing/mesh/generation/snappyhexmesh/meshquality/ ; CGAL Polygon Mesh Processing manual: https://doc.cgal.org/latest/Polygon_mesh_processing/index.html .
