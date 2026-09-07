# Independent surface OOF/full-refit audit

PASS. This read-only audit did not fit models or load the large SigLIP visual cache.

- Final merged predictions load with `allow_pickle=False` and have canonical Unicode IDs. The hash-pinned legacy surface cache has object string IDs and is read only with trusted local pickle for alignment.
- Inherited numeric base arrays are bit-exact; the historical base `test_item_id` object field was not deserialized.
- All eight surface checkpoints have exact fold-complement/full training IDs and exact train-only surface scaler arrays.
- Historical replay maxima remain at most 0.

| Fold | Seed | Train rows | Held/test rows | IDs | Scaler |
|---|---:|---:|---:|---|---|
| 0 | 42 | 5961 | 3003 | exact | train-only exact |
| 0 | 43 | 5961 | 3003 | exact | train-only exact |
| 1 | 42 | 5999 | 2965 | exact | train-only exact |
| 1 | 43 | 5999 | 2965 | exact | train-only exact |
| 2 | 42 | 5968 | 2996 | exact | train-only exact |
| 2 | 43 | 5968 | 2996 | exact | train-only exact |
| full | 42 | 8964 | 669 | exact | train-only exact |
| full | 43 | 8964 | 669 | exact | train-only exact |
