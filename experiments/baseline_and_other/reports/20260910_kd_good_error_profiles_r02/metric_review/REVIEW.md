# Independent metric review

Status: **PASS with one narrative correction**.

I verified every configured SHA-256 pin, then recomputed the cohort and false-positive partitions directly from the original `pooled_oof_{hard|stack7_kd}_seed{42|43}_binary` arrays. The 24 outer/seed/cohort counts and all 24 singleton/multi-defect false-positive rows match the saved CSV and JSON. The pooled false-positive counts also match the report: seed 42 changes from 463/107 to 479/112 (singleton/multi), and seed 43 from 402/93 to 421/104.

I independently regrouped all 2,744 rows in `good_cohort_neighbors.csv`. Every saved row count, median, q25, and q75 matches. Each pooled good-object partition totals 1,372 objects per seed. Matching outer-fold assignments are exact, so each query's neighbor reference is its own outer development set rather than its calibration or held set. A separate brute-force replay for three fixed IDs reproduced the stable cosine top-10 ordering, good-neighbor fractions, and nearest cosine within the float32 CSV precision. The sampled neighbor IDs are recorded in `check.json`.

The report table correctly gives seed 43 rescued objects a median top-10 good-neighbor fraction of **0.35**. The prose immediately below says “0.30 / 0.30”; it should say **0.30 / 0.35** for seeds 42/43. This is a reporting typo and does not change the descriptive result.

The source and result limitations correctly avoid a causal scarcity claim. Lower frozen-descriptor neighbor support is an association: the KNN representation, true-quality prevalence, cohort definition, and KD errors are not experimentally separated. This analysis supports diagnosis only; it does not justify a threshold change, training intervention, or promotion.

Machine-readable verification: `metric_review/check.json`, SHA-256 `4e14d660ceef77e16acf32839f28a1d9291ae8c86dc51d0148306f289c22656c`.
