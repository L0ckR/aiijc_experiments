# Exact CGAL self-intersection probe r01

Completed exact-predicate feasibility screen with CGAL Polygon Mesh Processing. The local dependency prefix is unpacked under `/tmp/ai_challenge_cgal_prefix`; it leaves system packages unchanged. Synthetic OFF smoke cases returned zero pairs for disjoint triangles and one pair for crossing triangles.

On six labeled `intersection` and six nonintersection raw meshes outside fold 0, 11 meshes completed and one failed because its input contains an invalid or duplicate face for `Surface_mesh`. Positive raw pair counts were 24–7460, while nonintersection counts were 0–23083. Raw exact-pair count is therefore not a classifier feature by itself.

The result establishes a usable exact primitive. A follow-up needs a raw-mesh validity flag, normalized counts, pair-type diagnostics, and a split-isolated evaluation. It must not repair meshes before extraction, because repair would erase part of the signal. Inputs, command, row-level results, and aggregate result are saved beside this file.
