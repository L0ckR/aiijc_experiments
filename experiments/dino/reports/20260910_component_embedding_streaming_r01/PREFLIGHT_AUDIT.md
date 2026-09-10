# Independent streaming preflight audit

**PASS** for runner `f9727aa77f14723e1d67932dc49f1c464874a2a7c4cd09b630cd7357077767ba` and config `4b88e25c837c1bc993c1652ccb31ad30130a775e982b0a1e6d2e13ae4cc38400`.

The earlier provenance blocker is fixed: every parsed renderer record consumed during streaming must be canonically equal in full to the corresponding terminal `complete.json` record. A mutation to non-artifact metadata is rejected by regression test. The terminal gate additionally requires completed/label-free/zero-unexpected status, exact ordered 3074 IDs, renderer source and input-pin equality, expected mesh hashes, and a fresh hash of every rendered NPZ.

Per-item processing waits for an ordered renderer record, aborts on global or unexpected item failure, verifies record mesh SHA plus NPZ artifact SHA/schema, and requires exact first16 descriptor parity with the registered resource, including normalized availability representation. Encoder publication occurs only after terminal renderer validation and a second static-pin check.

The pipeline controller is also consistent with the fixed protocol: one encoder subprocess followed by one head subprocess; nonzero exit or missing completed result fails closed. The head cannot start until both encoder completion and terminal renderer completion have been validated. Its head config changes only the encoder runner/config pointers and corresponding hashes; the model/training recipe remains the reviewed matched-arm configuration.
