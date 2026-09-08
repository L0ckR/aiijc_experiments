# `train_v2.py` fixed-final-epoch runner contract

This applies only to unpinned `scripts/train_v2.py`. Historical/pinned training entrypoints are unchanged.

- Checkpoints are saved exactly once after the declared `--epochs` horizon. Per-epoch validation inference, threshold optimization, competition scoring, and save-best selection were removed.
- Each fold's only OOF inference uses that final checkpoint state with the declared TTA mode. A full-run calibration is written as canonical `calibration.json`; its status explicitly says it is not independent validation.
- Checkpoint metadata records `base_seed`, actual `seed = base_seed + fold`, `epochs_completed`, and `checkpoint_selection=fixed_final_epoch`.
- `--output` is required. A new directory receives immutable `training_config.json` and `folds.csv`, including hashes of labels, geometry features, raw PNG bytes, runner and strict-module sources. Reuse requires exact equality of both. Full runs may reuse only folds with a checkpoint, exact OOF CSV, and verified artifact hashes; checkpoint fold/seed/epoch/final-selection metadata and OOF [0,1] bounds are rechecked. A partial artifact, mismatched OOF IDs/schema, incompatible config/folds/input pins, or an already consolidated OOF/calibration file stops execution. An explicit completed `--fold` stops rather than overwriting.

CPU-only contract validation:

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -p 'test_train_v2_contract.py' -v
PYTHONPATH=. .venv/bin/python -m py_compile scripts/train_v2.py
PYTHONPATH=. .venv/bin/python scripts/train_v2.py --help
```

The five tests exercise immutable output creation/continuation rejection, complete-versus-partial fold artifacts and exact OOF IDs, checkpoint metadata/hash and OOF bounds, plus invalid zero-epoch rejection before output creation and the declared fixed-final seed/epoch contract. They do not instantiate a model, fit data, use GPU, or access credentials.
