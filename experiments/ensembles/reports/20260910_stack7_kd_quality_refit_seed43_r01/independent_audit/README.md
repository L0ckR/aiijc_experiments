# Independent completion audit

After the producer finishes, bind the immutable producer config, results, checkpoint, and audit source hashes in `config.json`. Run once from the repository root:

`.venv/bin/python experiments/ensembles/reports/20260910_stack7_kd_quality_refit_seed43_r01/independent_audit/audit.py --config experiments/ensembles/reports/20260910_stack7_kd_quality_refit_seed43_r01/independent_audit/config.json`

The audit reconstructs the fresh initialization and all 40 orders, independently applies the saved geometry preprocessing, replays the checkpoint over all 669 test rows in the original CPU B64 precision path, reconstructs the fixed mixture and deployment calibration, and checks the final CSV. It performs no fitting.
