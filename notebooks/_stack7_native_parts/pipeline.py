"""Native notebook stage glue; all called functions are visible in other cells."""


def native_data_contract(data):
    """Bind resumable fits to exact raw data, labels, and notebook code."""
    raw_files = {}
    for split in ("train", "test"):
        for item_id, paths in data["paths"][split].items():
            raw_files[item_id] = {kind: native_file_sha(path) for kind, path in paths.items()}
    payload = {
        "code_sha256": NOTEBOOK_CODE_SHA256,
        "train_csv_sha256": data["train_csv_sha256"],
        "train_ids": data["train_ids"],
        "test_ids": data["test_ids"],
        "raw_files": raw_files,
        "neural_recipes": NEURAL_RECIPES,
    }
    digest = _json_hash(payload)
    path = Path(OUTPUT_DIR) / "input_contract.json"
    if path.exists() and json.loads(path.read_text()).get("sha256") != digest:
        raise ValueError("Data or notebook recipe changed in an existing output directory")
    native_json_write(path, {"sha256": digest, "contract": payload})
    return digest


def train_source(source, fit_ids, predict_ids, seed, phase, run_key):
    """Fit a source directly in this kernel, save it, and verify full-refit replay."""
    model_dir = Path(OUTPUT_DIR) / "models" / run_key
    if model_dir.exists():
        archived = Path(OUTPUT_DIR) / "interrupted_models"
        archived.mkdir(parents=True, exist_ok=True)
        model_dir.rename(archived / (run_key + "_" + uuid.uuid4().hex[:12]))
    if source in ("stat_current", "convnext_geometry"):
        trained = fit_cpu_source(source, GEOMETRY, TRAIN_LABELS, fit_ids, predict_ids,
                                 seed, model_dir=model_dir, threads=4)
        probability = trained["probability"]
        del trained
        if phase == "full":
            replay = replay_cpu_source(model_dir, GEOMETRY, predict_ids)["probability"]
    else:
        probability = fit_neural_source(
            source, GEOMETRY, TRAIN_LABELS, DATA["image_index"], DESCRIPTORS,
            WEIGHTS, fit_ids, predict_ids, seed, model_dir=model_dir)
        if phase == "full":
            replay = replay_neural_source(model_dir / "model.pt", DATA["image_index"],
                                          WEIGHTS, GEOMETRY, predict_ids)
    audit = {"source": source, "phase": phase, "fit_rows": len(fit_ids),
             "prediction_rows": len(predict_ids), "checkpoint_replay": "not_run_for_nested"}
    if phase == "full":
        replay = np.asarray(replay, dtype=np.float64)
        if replay.shape != probability.shape or not np.isfinite(replay).all():
            raise ValueError("Saved full-refit model returned invalid predictions")
        delta = float(np.max(np.abs(replay - probability)))
        if not np.allclose(replay, probability, atol=1e-6, rtol=1e-5):
            raise ValueError(f"Saved full-refit model failed replay: max delta {delta}")
        audit.update(checkpoint_replay="passed", replay_max_abs_difference=delta)
    audit["checkpoint_files"] = {
        str(path.relative_to(model_dir)): native_file_sha(path)
        for path in sorted(model_dir.rglob("*")) if path.is_file() and path.name != "checkpoint_audit.json"
    }
    native_json_write(model_dir / "checkpoint_audit.json", audit)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probability


def verify_native_submission(submission_path, data, nested_metrics):
    """Validate the re-read CSV and the seven checkpoint replay records."""
    frame = pd.read_csv(submission_path, dtype={"item_id": str})
    expected_columns = ["item_id"] + [x.removeprefix("OUTPUT:") for x in TARGET_COLUMNS]
    if list(frame.columns) != expected_columns or frame.shape != (669, 12):
        raise ValueError("Submission must have 669 rows and the exact 12 plain columns")
    if frame.item_id.tolist() != data["test_ids"] or not frame.item_id.is_unique:
        raise ValueError("Submission ID order/coverage mismatch")
    if not np.isin(frame.iloc[:, 1:].to_numpy(), [0, 1]).all():
        raise ValueError("Nonbinary or missing submission values")
    replay_audits = {}
    for source in SOURCES:
        root = Path(OUTPUT_DIR) / "models" / ("full_" + source)
        audit = json.loads((root / "checkpoint_audit.json").read_text())
        if audit["checkpoint_replay"] != "passed" or audit["fit_rows"] != 8964:
            raise ValueError("Full-refit checkpoint has not passed replay: " + source)
        for relative, digest in audit["checkpoint_files"].items():
            if native_file_sha(root / relative) != digest:
                raise ValueError("Saved checkpoint changed: " + source)
        replay_audits[source] = audit["replay_max_abs_difference"]
    result = {"status": "completed", "submission_sha256": native_file_sha(submission_path),
              "rows": len(frame), "columns": expected_columns,
              "independent_nested_metrics": nested_metrics,
              "full_refit_training_rows": 8964, "source_replay_max_abs_difference": replay_audits,
              "historical_leader_lb": 14.59367,
              "new_submission_lb": None}
    native_json_write(Path(OUTPUT_DIR) / "run_summary.json", result)
    return result
