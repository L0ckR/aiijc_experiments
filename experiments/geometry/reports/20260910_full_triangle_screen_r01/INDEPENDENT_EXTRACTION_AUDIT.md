# Independent extraction audit

**PASS.** The completed artifact SHA-256 is `e7f85b14a8a3f8aefbf24a1b382f01a37b43a2d1ed6da526b94d1c97638ba682`. It contains 3,074 unique IDs in exact train1553/cal500/screen1021 manifest order, 127 unique full-triangle measurement columns in the exact canonical-stat order, and a finite float64 matrix of shape `[3074,127]`.

The canonical 487-column schema decomposes exactly into these 127 triangle measurements, three excluded legacy indicators (`tri_sampled`, `tri_invalid_faces`, `tri_nonfinite_vertices`), and 357 local columns; the measurement and local sets are disjoint. Each worker reads the original mesh bytes, verifies their SHA-256 against the pinned `train_stat_v1.csv` table, then computes the full-face features. The completed result has one record for every unique ID.

There are exactly 1,428 meshes with at most 50,000 faces, including 8 in the resource16. All 1,428 are bit-exact to the canonical capped cache, as required because no cap applies to them. Differences for the 1,646 larger meshes are expected and are the intended intervention. The resource16 artifact and result were pinned and reused; no labels were read and no classifier was fitted by extraction.
