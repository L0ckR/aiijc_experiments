# Hard label-consistency ablation

The organizer labels define good as absence of every defect. Independent
F1-optimal thresholds need not obey that identity in predictions. This
experiment evaluates two fixed postprocessing rules using OOF data only.
Thresholds are fitted on the other two original folds; existing model and
ensemble selection still used OOF labels, so this is not nested validation.

| Policy | Quality F1 | Weighted defect F1 | Score |
| --- | --- | --- | --- |
| Existing soft quality blend, independent thresholds | .739456 | .706911 | 14.463664 |
| Predicted good clears predicted defects | .739456 | .704057 | 14.435132 |
| Quality equals absence of predicted defects | .691936 | .706911 | 13.988467 |

Both alternatives are worse on each of the three folds. Neither is
promoted; no submission changed. The first alternative changed 397 binary
labels, the second changed 497. The baseline had 373 good-with-defect
objects and 124 low-without-defect objects among the 8,964 OOF predictions.
This is an acknowledged limitation of the independent decision thresholds,
not a claim that the organizer labels violate the quality definition.

Detailed fold metrics: `reports/label_consistency.json`.
The CPU experiment completed successfully and all 22 unit tests passed.
