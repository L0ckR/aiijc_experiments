# Geometry v2 implementation

Legacy src/features.py, g766 and old trained weights are unchanged. New geom2_* names prevent relabeling the old winding proxy as a repaired feature. Existing welded topology and surface40 boundary/orientation features overlap this module; this is an explicit correction/availability interface, not a claim of novel architecture.

All finite integer in-range faces referencing finite vertices contribute to chunked normalized area/oriented-volume sums. Invalid/nonfinite/fractional faces are counted, never silently rounded or repaired. Referenced-vertex bounding-box centering and maximum extent normalization provide translation/scale invariance. Near-zero normalized-area faces are counted as degenerate and excluded from the topology graph; their presence disables the volume-availability flag.

Topology uses every usable face. Above the configurable full-topology limit (2M default), availability is0; no sample-based edge statistics are substituted. Directed shared-edge signs identify orientation conflicts. Closed surfaces additionally check connectivity of incident face-corner links to reject bow-tie vertices that pass edge multiplicity tests. Duplicate faces also disable volume availability.

Signed/absolute enclosed-volume integrals are exposed only for closed consistently oriented edge/vertex manifold surfaces without invalid/degenerate/duplicate faces. No self-intersection or shell nesting test is claimed: signed integral is not physical union-volume of intersecting/nested shells. Reversing every face flips signed volume and preserves its magnitude; one flipped face disables validity. Open surfaces return NaN volume with availability0.

Resource CLI explicitly selects cache_version mesh_geometry_v2 and refuses existing results/features. First16training IDs only, no labels; pending root registration/GO. NaN represents unavailable features and is accompanied by availability flags. No old cache overwritten.

Validation: `.venv/bin/python -m unittest discover -s tests -p test_mesh_geometry_v2.py -q` passed5 tests, including a131072-face torus above the old120000 cap. Tests cover normalized cube area/volume, chunk-size change, translation/scaling, global/local face reversal, open/disconnected/nonmanifold geometry, invalid face masks and pinched vertex links. No score or realdataset resource measurement yet.
