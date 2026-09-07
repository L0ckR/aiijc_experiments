# Stored-index topology review

No blocking adjacency-construction bug was found. Edges are paired with their correct owner faces, repeated owners are deduplicated, and nonmanifold edge groups connect all distinct incident faces. BFS returns connected patches on this graph. However, calling the result verified original OBJ connectivity is unsupported: this repository extracts organizer-provided NPZ arrays directly from the TAR; no upstream OBJ conversion code is present to establish whether original vertex indices survive normal/UV seam splitting.

A read-only check used the first 16 hash-ranked training-fold-2 IDs in the feasibility manifest, skipping two with over 300,000 vertices. In the remaining 14 meshes, coincident vertex positions sometimes account for most raw vertices. Examples:

| Training mesh | Exact duplicate position fraction | Raw boundary edge fraction | Boundary fraction after exact-coordinate merge |
|---|---:|---:|---:|
| 61cb663b-ec9c-4098-9ba4-6d5824995f84 | 72.07% | 73.83% | 0.91% |
| e4b0d42e-0672-446a-881d-e1f9ac7e872e | 52.80% | 44.68% | 0.61% |
| d391de6d-7b0e-402d-bd3d-e712db8ea420 | 15.56% | 12.19% | 0.00% |

These are edge-group statistics, not face isolation estimates. Exact merging here was a diagnostic only; no cached mesh or extraction was changed. Identical positions can also belong to independently overlapping parts, so this evidence does not justify silently welding or establish the origin of the duplication. It establishes that raw-index boundaries cannot automatically be interpreted as geometric holes or original OBJ boundaries. Describe the candidate as learning **stored NPZ face connectivity**, with potential sensitivity to upstream representation choices. Full per-object measurements are in `single19_topology_index_review.json`.

Existing `src/topology.py` already contributes coordinate-welded global boundary, component, nonmanifold and merge-ratio features. Existing geometry statistics also represent face shape distributions. The potentially new information is the local relation between face geometry/normals and shared-index adjacency, which global scalar summaries cannot encode in general. A feasible CPU joint-head experiment can test that added predictive information, but its controls determine what the result means:

- Preserve the exact strong SigLIP descriptors, selected geometry, training IDs, calibration IDs, screen IDs and seeded optimization. Keep the topology encoder as part of one jointly trained model; no post-hoc model ensemble is required.
- Compare against an identical-width model whose entire topology input branch is zeroed, including token values, occupancy/mask-derived features and any availability statistics. This tests whether the added mesh data helps beyond extra parameter capacity.
- A same-feature/same-patch model with adjacency disabled additionally tests explicit message passing. This is not a topology-free control: BFS patch membership already encodes graph connectivity even after edge tensors are zeroed. It isolates use of explicit adjacency conditional on the sampled patches.
- Fit any topology feature normalization only on training rows. Treat extraction failure flags identically in all arms and report their prevalence. The existing repeatedly used development screen remains a development screen.

Thirty-two uniform face-rooted patches of width 64 are a bounded representation, not complete mesh coverage. Tiny components or defects can be missed, especially on large meshes; a negative gate would reject this recipe rather than prove topology uninformative. Feasibility statistics should report both stored-index isolation and actual patch occupancy before committing to a full extraction.

A minor nonblocking metadata issue: `nonmanifold_edge_groups` uses raw edge multiplicity, whereas graph construction uses distinct owner faces. A degenerate face that repeats an edge can therefore inflate that reported count even when no edge has more than two distinct incident faces. Per-face nonmanifold features themselves use distinct owners correctly. No extraction code was edited, and no GPU was used in this review.
