# Full-face nonlocal triangle history

No completed configuration found that replaces the legacy nonlocal triangle-distribution family with calculations over every valid face. `src/stat_features.py:38,45-46` filters validity then uniformly caps faces at 50,000; `tri_*` distributions (including skew/kurtosis) are computed after that cap at lines 52-65. Thus canonical row sorting could remove order dependence but would not remove 50k estimator variance for those features.

The completed global-area work is different: [stat_global_area_screen_features config](../20260908_stat_global_area_screen_features_r01/config.json) declares legacy nonlocal values unchanged and replaces only `local_k{8,24,64}`. `src/stat_features_v2.py:52-76` samples 4,096 barycentric points area-weighted over all valid nondegenerate faces, while lines 106-116 intentionally retain legacy nonlocal descriptors. The resource audit records `nonlocal_direct_legacy_v2_bitexact_all16: true` in `resource_replay_audit.json`.

No maximum-face scan was performed here. Existing resource cost evidence is only the v2 global-area path; a full-face nonlocal experiment would need an independent resource gate because kurtosis requires retaining/streaming distribution summaries over all valid faces, not merely the 4,096 local points.
