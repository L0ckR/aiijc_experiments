# Resolution before execution

1. Native extractor now rejects existing runtime evidence before its exception writer. The shell command uses noclobber, so a repeated invocation cannot truncate the existing train log. Research source SHA `60e0ca391c8a5255691a113e8946519d1472bbb5a2fb5042bed18f779f49d8a1`; five guard cases across two unittest methods PASS.

2. Frozen evaluator now writes `prediction_complete_before_labels.json` before reading target columns. It contains raw/binary/record file hashes, ordered ID hash, checkpoint/recipe records, config and saved preprocessing/recipe hashes. Prediction hashes are checked again after metrics. Evaluator SHA `b69efd3ee3ee5a21fe4fd886cefcac8deaa415a33948b20cd8dfcc2ec4bf283e`. Three targeted tests PASS, including actual B64 batching (129 rows → 64,64,1) and persisted artifact hashes. The earlier tautological 64==64 test was removed.

3. Reporting scope is explicit: mean retains actual XYZ and native global. Local-minus-mean measures additional node descriptor variation. Remaining5890 is held for these fitted models but has prior development history; it is not pristine validation.

4. Neither the native extension nor the frozen5890 evaluator has run yet. The existing six checkpoints and recipes remain immutable; no post-score seed/threshold selection is authorized by this protocol.
