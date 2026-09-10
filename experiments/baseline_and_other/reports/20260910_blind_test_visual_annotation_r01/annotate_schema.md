# Blinded visual annotation schema

Annotator B records one JSON object per assigned `review_id` after inspecting every supplied evidence page. Prediction sources, selection mappings, leaderboard feedback, and hidden labels are outside the annotation input.

```json
{
  "review_id": "B0001",
  "labels": {
    "abstract": null,
    "artifacts": 0,
    "intersection": 0,
    "lowpoly": 0,
    "noisy": 0,
    "open": 0,
    "partial": 0,
    "scale": null,
    "set": 0,
    "simple": 0
  },
  "quality": null,
  "confidence": "low",
  "notes": "The supplied views do not establish abstractness or scale.",
  "evidence_pages": ["blinded/B/B0001/page_01.png"]
}
```

Each defect label and `quality` is `0`, `1`, or `null`. Use `null` when the visible evidence is insufficient. Set `quality` to `0` if any defect is `1`; set it to `1` only if every defect is `0`; otherwise set it to `null`. Confidence is `high`, `medium`, or `low`. Notes state only visible evidence and ambiguity. `evidence_pages` lists every page actually inspected.
