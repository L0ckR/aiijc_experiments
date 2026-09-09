# Near-neighbor image and mesh review

Six unique unordered pairs were selected with a pinned rule: quality conflicts at cosine≥.98 first, defect conflicts≥.995 next, then highest remaining cosine. The two directed quality-conflict rows collapse to ONE unordered pair. All six montages were opened and visually inspected. No labels changed, no fitting, no model inference. These are cross-original-outer-fold neighbors; similarity is the parent’s normalized meanview SigLIP+DINO descriptor.

| Pair | IDs (A / B) | Cosine | Raw pixel MAE /255 units | Foreground MAE | Interpretation |
|---|---|---:|---:|---:|---|
| 1 | 688d3a6e-0303-4a05-b31c-117be42493cf / c9ccc90f-8e8c-48af-bd62-9c1ca1252694 | 0.9871327 | 10.55639267 | 34.71367645 | Related template, different names and geometry; quality0 lowpoly vs quality1. Not an identical image or identical mesh. |
| 2 | b22d9f20-a0c2-4b43-9706-d2065c21b186 / fa243935-7115-4bb5-8059-e792e5297d22 | 0.9999985 | 0.00015365 | 0.00032840 | Near-identical render; tiny object inside a dominant curved surface. Defects open vs lowpoly/partial/scale; both quality0. Needs topology/visibility audit, not automatic relabeling. |
| 3 | 166bb251-2782-4733-8fd3-c3c28f5f31ff / cc2f7229-72d5-4b74-b5cf-b2d2824cb5b0 | 0.9961080 | 2.55507898 | 7.19869089 | Related polygonal container template with different inscriptions; different face counts and defect labels. |
| 4 | 282c707e-2011-487d-ad66-780b4cee801b / affdb263-55ea-4e54-9ef1-5ee42795d3a1 | 0.9954076 | 0.49174118 | 0.96517134 | Related trophy/plaque template, different inscription; same simple label. |
| 5 | 40662045-7913-454a-b192-be83520379b6 / fb15d226-71ee-4483-8351-0d6d31dfb92f | 0.9947086 | 0.14881219 | 0.71618688 | Related thin text plaque template, different inscription; same simple label. |
| 6 | 851a266b-f2dc-49c8-8d89-7735ecc95dac / 8bb51084-75d4-4b3a-a3ec-8f6573a42e53 | 0.9942554 | 4.77941990 | 10.63307667 | Different text on related perforated thin sheets; open vs simple, both quality0. |

## High-information pair2

Both PNG hashes differ, and their decoded pixels are not exactly equal. Whole-sheet MAE is0.0001536475 on0–255 RGB and foreground-union MAE0.0003283965. This is far stronger evidence of an input collision than cosine alone. However, both meshes have217710 vertices and230329 faces with exactly equal bounding boxes, while stored arrays differ. The separate exact geometric certificate also fails after coordinate welding/canonical triangle sorting: neither unique coordinates nor triangle multisets are exactly identical. It therefore does NOT certify a mesh duplicate. No rotation, coordinate tolerance or surface-distance search was performed.

Actual deterministic production transforms were imported, including original interpolation and normalization. Inputs remain nonidentical after resizing:

| Input | Mean absolute normalized difference | Unequal elements / total |
|---|---:|---:|
| conv224 | 2.2503641e-06 | 116 / 903168 |
| conv320 | 2.41054067e-06 | 245 / 1843200 |
| siglip384 | 1.4213465e-06 | 450 / 2654208 |
| dino336 | 3.04973491e-06 | 330 / 2032128 |

Thus nearly all resized elements coincide but a few local differences survive, and global-mean encoders can reasonably collapse them. This does not establish which label is correct: mesh topology, hidden faces, face winding or rendering visibility can differ without a substantial visible pixel difference.

Raw87feature rows differ in52columns. Largest relative differences include legacy face_area_max, face_area_std and surface_area. **Both meshes exceed the120k historical face cap**; those sampled legacy topology/additive statistics can change with face order. Do not use these feature differences as proof of a physical area/topology difference. Full geometryv2 or exact mesh edge/face analysis is the appropriate follow-up.

## Implication and limits

The broad nearest-neighbor list includes real template families with different lettering, not just arbitrary meanpool aliases. One pair is an extremely strong rendered-input near-collision with conflicting defects, but exact mesh identity is unproven and quality does not conflict there. The quality-conflict pair is visibly different. Therefore neither automatic label correction nor a claim of proven train/held duplicate leakage is warranted. These six pairs are an intentionally extreme sample and cannot estimate dataset-wide duplicate prevalence. A bounded next diagnostic should compare exact full topology and visibility for pair2 before expanding candidate clusters.

Primary evidence: results.json (PNG/pixel/ID/fold data), mesh_results.json (raw shapes/hash/bounds), exact_mesh_certificate.json, input_results.json; corresponding configs and commands were saved before each computation. Pair montages preserve organizer order; no orientation alignment was applied.

## Bidirectional full vertex-set addendum

Pinned `vertex_distance_config.json`/script/input hashes before computation; primary `vertex_distance_results.json`. Exact cKDTree k=1 on all217710 vertices per mesh, without alignment/welding/sampling, completed in0.351s. Common bounding-box diagonal1.3723463. In BOTH directions normalized nearest-distance median0, mean≈1.02085e−7, p99≈7.38355e−7, p99.9≈1.03750e−6, maximum≈1.26949e−6.187725 vertices per direction have exactly zero nearest distance. Raw maximum distance1.74218e−6.

This materially narrows the earlier uncertainty: the vertex point sets are extremely close, with differences consistent in magnitude with coordinate rounding/perturbation and ordering, rather than substantially different point locations. It does NOT prove a common cause, vertex bijection, equal triangle connectivity/winding, or mesh/surface equivalence. The prior exact certificate still correctly fails, and defect labels remain untouched. The pair is now a strong near-duplicate POINT-SET candidate requiring connectivity/topology comparison before any claim of annotation error or mesh duplicate leakage.
