# Topology, volume and visibility methods review

This review separates exact defect tests from diagnostic shape descriptors and checks them against the repository's existing features.

## Existing coverage

`src/features.py` already records stored-index boundary, manifold and non-manifold edge ratios, connected components, Euler ratio, signed and absolute tetrahedral volume, and a global winding-consistency ratio. `src/topology.py` repeats boundary/component/Euler measurements after coordinate welding at a fixed tolerance. `src/stat_features.py` adds triangle quality, normal distributions, local surface PCA and render occupancy/gradient statistics. A new experiment should therefore add a geometric predicate or spatial field rather than another global edge/volume summary.

## Methods by target

### `intersection` and geometric artifacts

CGAL's Polygon Mesh Processing package exposes `does_self_intersect`, `self_intersections`, and triangle-soup variants. The manual defines reportable self-intersections so ordinary shared vertices and edges are excluded, which is materially closer to the challenge label than bbox overlap or triangle-shape statistics. Exact predicates are the preferred implementation contract; detection should preserve the source mesh and emit counts/area participation rather than repair it. Cost can be high on large soups, so the next experiment should benchmark a capped fixed sample and fail closed on timeout.

### `open`

Boundary-edge and welded-boundary ratios are direct topology signals and already exist, but UV/normal seams and tolerance-based welding limit their interpretation. Generalized winding number supplies a complementary spatial field: it is exact for watertight consistently oriented input and remains well behaved on meshes with holes, self-intersections and non-manifold pieces. A small direct-solid-angle probe showed weak descriptive separation only (best rank AUC about 0.60 on 32 balanced selected objects) and substantial correlation of integer-residual features with boundary ratio. It is feasible, but this sample does not justify training or an F1 claim.

### `partial`

Hidden Point Removal (HPR) computes point-set visibility from a viewpoint using spherical flipping and a convex hull. It is a view-dependent surface-exposure descriptor, not a proof that a mesh is incomplete. The 48-object feasibility run processed every row in 2.76 seconds, but contained only one `partial` positive. HPR should remain a candidate for a larger label-blind cache followed by split-isolated evaluation; exact triangle visibility or reconstruction against the actual six render cameras would be a stronger subsequent test.

### Thickness-related artifacts

The Shape Diameter Function estimates local object diameter using inward rays and is useful for part-aware thickness and segmentation. It assumes a meaningful interior and is sensitive to open or inconsistent meshes. It is better suited to thin-shell or scale diagnostics after topology quality is characterized, and does not replace exact self-intersection detection.

## Priority

1. Benchmark CGAL exact-predicate triangle-soup self-intersection detection on a fixed bounded sample, recording timeout and face participation without repair.
2. Expand HPR only as a cached visibility descriptor with more `partial` positives and actual-camera reconstruction if available.
3. Treat generalized winding and Shape Diameter as complementary continuous fields; require split-isolated incremental evidence over existing topology features before any full training.

No method reviewed here has a validated F1 improvement in this repository.
