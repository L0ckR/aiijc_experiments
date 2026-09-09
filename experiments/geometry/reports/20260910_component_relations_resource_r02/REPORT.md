# Actual component visual resource16

CPU2 completed16/16 in11.565s, peak individual workerRSS713.44MiB; no labels, GPU encoding or fitting. Exact saved r01 decomposition-array replay passed for each mesh before rendering. Original face orientation is retained; only previously counted zero-area triangles are excluded. Every remaining face occurs in exactly one top8/overflow group; groupfacecounts sum to full validfacecount and area fractions sum1.

There are89 actual componentgroups and534groupviews, plus16wholeobjects.84/534groupviews are empty;2/89groups are empty across all6views.33/89groups have maximum occupancy below0.1% even in their best view. This is an important limitation for a frozen image encoder: valid surface area or connectivity does not guarantee useful pixels at the original global scale. No posthoc zooming or omission was applied. A future protocol needs explicit per-view visibility masks and must retain the overflow/wholeobject context.

Three prespecified contact sheets were inspected: first2IDs and the r01maximum-overflow exemplar. The first is a flat decorative flag-like object whose tiny disconnected motifs become almost invisible individually. The second yields visible mechanical components but does not establish their intended semantic identity. The maximum-overflow exemplar consists of20repeated glyph-like hanging shapes. Top8each have5% area; the real overflowgroup contains the remaining12shapes/26760faces/60%area and is visibly present. It is not an area-only placeholder.

Images use224px canonical6orthographic cameras, shared original wholemesh sphere normalization/margin1.05, flatnormal-derived grayscaleNormalShading. Position, global scale, centroid, size and area ratios remain intact. These are regenerated images, not organizerPNG alignment. Groups are rendered in isolation and therefore may reveal surfaces occluded by other groups in the wholeobject; both prospective classifier arms must receive these identical inputs. Point-touching exactweld connectivity still does not equal semantic segmentation.

Perobject NPZ: images[1+actualgroups,6,224,224,3]uint8 (whole first), masks matching images withoutRGBaxis, nine-slot centroid/area/size/valid metadata and cameras. With fewer than8parts no paddedimages are stored; slotmetadata includes explicitvalidmask. For>8parts the lastimagegroup is actualoverflow. All originally saved componentarrays remain in r01.

Decision: resource rendering PASS, but naiveglobal-scale per-part embeddings may be starved of foreground (33/89tiny,2completelyempty). No model or score claim; proceed only with an explicit visibility-aware contract, not an assertion that these are useful semanticparts.

## Primary hashes

- experiments/geometry/reports/20260910_component_relations_resource_r02/config.json: `9828d069bce264104df191ac35ee793e8d81882cd9b201230f3b80b7e772dbd0`
- experiments/geometry/reports/20260910_component_relations_resource_r02/output/results.json: `c7c309a4ee8c04830b1e4aacb8ab6345cacdcb45cc69a6e41a656fb60a9ea838`
- experiments/geometry/reports/20260910_component_relations_resource_r02/summary.json: `fa527038e1b7b69e923ddd2a9766f4d561409b572154e9446916a1dac9a760c1`
- scripts/probe_component_visuals.py: `76c5988063287335dc60ca34ee635c718362e71c2ad544f99f1e408fc8cf39e3`
