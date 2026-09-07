# Report P0 label-specific six-view attention: already implemented

The source proposal is `/mnt/c/Users/doly2/Downloads/deep-research-report.md`,
lines 42, 858 and 1386. It describes a missing label-specific pooling path in
`MultiViewNet`. That statement does not describe the current frozen-feature
SigLIP/DINO baseline `FrozenViewHead`.

Direct implementation evidence in `src/frozen_view_head.py`:

- Line 59: `self.attention = nn.Linear(width, targets)` produces a separate
  attention score for each of the 11 targets, for every view.
- Lines 85–87: softmax over views and `einsum('bvc,bvd->bcd', ...)` create
  an independent pooled view representation per target; `class_weight`
  maps each target representation to its own logit.
- Lines 88–89: the target-specific logits are added to the global pooling
  branch at inference. They are not merely an auxiliary training signal.

The more explicit 11-query decoder is also implemented in `FrozenQueryHead`,
lines 106–127: 11 learned queries, four-head cross-attention over six view
tokens plus one geometry token, label-wise output weights. It was tested:

| Encoder | Seed 42 | Seed 43 | Primary artifact |
| --- | ---: | ---: | --- |
| SigLIP query head | 13.0485419222 | 13.2652421897 | `experiments/siglip/reports/siglip_query_head/results.json`, `runs[*].metrics.score` |
| DINO-L518 query head | 13.1951379862 | 12.9125964159 | `experiments/dino/reports/dinolreg518_query_head/results.json`, `runs[*].metrics.score` |

The corresponding historical controls and rejection are documented in
`reports/fast_idea_validation.md:924`: SigLIP 13.625639/13.546130 and DINO
13.256482/13.491898 on the respective matched encoder screens.

These are distinct from two other rejected branches:

- `src/single19_view_mil_aux.py` adds a ten-defect log-mean-exp auxiliary
  loss over view logits. Its main inference path is unchanged. Mean gain
  `0.0012691817595404942`, advance false, from
  `reports/single19_view_mil_aux/decision.json:mean_delta`.
- Dense gate uses 64 patch tokens per view and a spatial query branch.
  Its batch64 confirmation mean gain is `0.006957666956362019`, from
  `reports/single19_dense_gate_batch64/paired_audit.json:mean_delta`.

Decision: do not rerun the report's generic label-specific six-view attention
proposal. Existing baseline implementation and explicit query-head results
already cover it. This does not establish that all future attention variants
are ineffective; a new run needs a substantive predeclared difference.

The next inexpensive untested signal in the report is line/diagram/text
morphology (lines 536–544). The present run tests those weak morphology
features. It does not implement actual OCR or zero-shot semantic prompts.
