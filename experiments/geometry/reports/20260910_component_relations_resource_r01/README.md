# Component decomposition resource16

Completed label-blind CPU resource, no GPU, classifier, embeddings or rendering. First16 fixedmanifest train IDs, two processes, all faces with positive normalized area; exact-coordinate welding. Two synthetic objects pass deterministic vertex/face permutation checks bit-exactly on all returned arrays. Tests include seam welding, orphan vertices, degenerate faces and11component overflow.

## Measured resource and fragmentation

16/16 completed in4.423s with peak individualworkerRSS547.1MiB. This small resource is not a full3074 runtime measurement.

| ID | Raw components | Exact-weld components | Components≥1% area | Overflow area beyond8 |
|---|---:|---:|---:|---:|
| 000ad3b9-75cf-4b8f-9786-de63f9a8ffa8 | 26 | 26 | 4 | 2.9706% |
| 00799efb-779a-4180-ae4f-bc40adcb5603 | 4 | 4 | 4 | 0.0000% |
| 009e4a71-e189-4c9b-be9f-b9b166bb83c6 | 14 | 14 | 10 | 8.8784% |
| 00d4f18c-90f1-4cec-aef5-5e79e9443e06 | 20 | 20 | 20 | 60.0000% |
| 012fd615-aab8-4e37-81bd-4c6af0f41d18 | 1 | 1 | 1 | 0.0000% |
| 01353ea3-fa65-4f7b-bb36-f5e595a8ae58 | 2 | 2 | 1 | 0.0000% |
| 01795852-cbdb-48ab-a8b9-1c39fe05c790 | 320 | 1 | 1 | 0.0000% |
| 017f5f8b-f3b4-4fe1-82e3-f071f1c3789f | 6 | 6 | 6 | 0.0000% |
| 018fa4b0-1945-4e0c-8539-bd29eca15b55 | 81 | 81 | 1 | 2.7779% |
| 023dc7e8-59f9-4340-81a2-3cc95bea6e19 | 1 | 1 | 1 | 0.0000% |
| 023e45a2-0fd2-4f75-aaa5-185e34b437c0 | 424634 | 1 | 1 | 0.0000% |
| 0242c848-4d2d-4a4f-8f7f-51707b050bd5 | 57 | 31 | 2 | 0.2312% |
| 026328ab-2e2a-4688-86da-1c4827fbfcc6 | 3578 | 9 | 1 | 0.0031% |
| 0279fe9e-94ee-4964-b6fd-d54dd3ae90a0 | 9 | 9 | 9 | 11.1111% |
| 02843e58-f55a-4b76-b9e3-794cbc0a1280 | 163465 | 1 | 1 | 0.0000% |
| 02dc776b-201d-4244-9be8-bd2db8840caa | 2069 | 112 | 3 | 0.7499% |

## Gate and interpretation

Exact welding is essential: one mesh changes424634 raw vertex-connected surface components to1, another163465→1. Raw connectivity often describes storage seams, not object parts. Full component arrays remain saved; no topology/face sampling was used. Zero-area faces and unused/orphan vertices are separate counters. Connectivity is through shared vertices, so surfaces meeting at one point are merged; this is not semantic segmentation.

Top8 alone is NOT safe: object00d4f18c… has20equal-area parts, and the explicit overflow contains60% of total surface area. Another9part object has11.11% overflow. Thus a future visual encoder must actually represent overflow (e.g. combined leftover geometry in a separate view group), not only record its area as if it retained appearance. Area≥1% is an explicit descriptive size proxy; no projected foreground or semantic meaning was measured.

Each item NPZ retains every component area fraction, normalized area, area-weighted centroid, bbox size, face count, rankedindices. Additional9slots provide top8+overflow centroid/area/bbox/count/validmask, and9×9centroiddistance plus pair_valid. Aggregate slotcounts equal fullcomponentcount, areas sum1. All positions/sizes share fullobject bbox normalization; no individualpart renormalization. Array order and additive summation follow canonical coordinate/face ordering for permutation stability.

Resource gate PASS for bounded decomposition and determinism. No evidence yet that this improves classification or that these components correspond to meaningful parts. Next visual protocol must preserve whole-object context and overflow; absence of textures/materials remains unchanged.
