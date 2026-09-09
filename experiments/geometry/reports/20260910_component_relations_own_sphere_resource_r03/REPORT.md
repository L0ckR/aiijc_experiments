# Component own-sphere resource r03

CPU-only, label-blind resource on the exact r02 16 IDs. No encoder, classifier, cache expansion, calibration, or score was run. The whole render and every global-normalized component render replayed r02 exactly before own-sphere renders were accepted.

The geometry and group assignment are unchanged from r02: exact coordinate welding, the same positive-area face filtering, original oriented faces, top-8 plus actual overflow ownership, and original relation centroid/size/area metadata. Only each isolated group camera fit changes: its referenced vertices are compacted and sphere-normalized at margin 1.05.

## Visibility

| diagnostic | r02 global fit | r03 own sphere |
|---|---:|---:|
| group views empty | 84 | 34 |
| groups empty in all 6 views | 2 | 1 |
| groups best-view occupancy <0.1% | 33 | 1 |

All 89 groups retained exact r02 whole/global replay and all valid faces were assigned exactly once. Median best-view occupancy increased from 0.003966 to 0.227798. Runtime was 20.989s; peak worker RSS was 825.69 MiB.

## Deterministic montage

The tiny repaired group is selected label-free among strictly improved groups by minimum baseline best-view occupancy, then ID and group index. It is `01353ea3-…`, group 1: 8 faces / 6 referenced vertices, best occupancy 0.000000 → 0.042650. The maximum actual-overflow exemplar is `00d4f18c-…`, group 8: 26,760 faces / 13,380 referenced vertices, 0.156150 → 0.146345. The latter confirms that own framing is not necessarily an occupancy increase for already visible overflow geometry.

See `output/comparison_montage.png` and its adjacent JSON selection record. These visibility observations do not establish semantic-component validity or model benefit.

## Remaining limitation

One group remains empty across all six own-sphere views: `009e4a71-…`, rank 1 (group index 0), 53.967% original area, 32 faces and 16 referenced vertices. Its original slot extents are [0.707105, 0.707105, 0.002245], giving positive-extent aspect about315.0. This is a near-planar geometry/camera-visibility failure, not evidence that the group should be dropped or replaced by a whole-object fallback. Any future encoder needs an explicit visibility mask and must not blindly mean-pool empty groups.
