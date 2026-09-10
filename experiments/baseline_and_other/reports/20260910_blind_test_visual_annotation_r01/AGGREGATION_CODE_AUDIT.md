# Independent aggregation code audit

Reviewed `aggregate.py` statically without opening `config.json`, `selection_mapping.json`, control truth, aggregate outputs, other reviewers' annotations, model outputs, or leaderboard material. Reviewer B annotations remained frozen.

## Verdict

The aggregation logic is internally consistent for the declared schema. No blocking error was found in ID coverage, duplicate consensus, control-label naming, nullable labels, derived quality, or the 669-row queue.

- Annotation values accept only JSON integer `0`, `1`, or `null`; booleans, floats, and strings are rejected. Every row must have exactly the ten defect names without an `OUTPUT:` prefix. Declared quality must equal the strict derived rule.
- Mapping requires exactly 364 unique review IDs: 340 unique test items and 24 train controls. Test mapping rows cannot carry labels. Control labels must contain `item_id`, the ten plain defect names, and `quality`; `_truth_labels` also checks derived control quality.
- The three assignments must cover the mapping exactly. Counts may be only one or two, exactly 12 review IDs must occur twice, and duplicates must be test rows. The consensus keeps a label only on exact agreement and otherwise emits `null`; derived quality is recomputed from consensus defects.
- The test export is explicitly limited to 340 unique mapped test items. `queue_all669.csv` requires 669 canonical unique IDs and finite prediction arrays shaped `[sources, 669, 11]`; unseen rows receive only `status=unreviewed`, image path, and aggregate probability bounds, with no visual annotation fields.
- Reviewed evidence paths are normalized relative to the repository, checked against the assigned page/full-image allowlist, and required to exist.

## Non-blocking hardening

`test_root` and `test_ids` are joined directly to the repository root rather than passed through the same relative-path containment validator used for evidence. With the registered configuration pinned this does not change the intended run, but the code itself does not reject an absolute or escaping `test_root`; add an explicit relative-path/containment check in a future revision if configs may be supplied by other callers. The prediction archive is checked for finiteness and shape but not explicitly constrained to `[0,1]`, so the queue's fields rely on the pinned source honoring its probability contract.

The multi-file write refuses pre-existing outputs and stages temporary files before replacement. A rare failure during the sequence of `os.replace` calls could leave a partial output set; reruns would then stop rather than overwrite it, making the failure visible.
