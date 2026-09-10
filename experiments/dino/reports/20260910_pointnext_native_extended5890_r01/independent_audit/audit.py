"""CPU-only terminal artifact audit for native PointNeXt extended5890; no labels/GPU."""
import argparse, hashlib, json, os
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parents[5]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def at(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def terminal_gate(report, output):
    result_path, complete_path = report / "results.json", output / "complete.json"
    if (report / "failure.json").exists():
        raise RuntimeError("producer failure artifact exists")
    if not result_path.is_file() or not complete_path.is_file():
        raise RuntimeError("producer is not terminal")
    result, complete = json.loads(result_path.read_text()), json.loads(complete_path.read_text())
    if result.get("status") != "completed" or result.get("complete") is not True or complete != result:
        raise RuntimeError("terminal report/complete mismatch")
    if Path("/proc", str(int(result["pid"]))).exists():
        raise RuntimeError("recorded producer process is still present")
    return result


def main(spec_path, root):
    spec = json.loads(spec_path.read_text())
    config_path = at(root, spec["run_config"])
    config = json.loads(config_path.read_text())
    report, output = at(root, config["report"]), at(root, config["output"])

    # Nothing beyond config locations is inspected until terminal evidence is complete.
    result = terminal_gate(report, output)

    runner = at(root, spec["runner"])
    assert sha(config_path) == spec["run_config_sha256"]
    assert sha(runner) == spec["runner_sha256"]
    assert result["config_sha256"] == sha(config_path)
    assert result["source_sha256"] == config["input_sha256"]
    assert result["labels_read"] is False and result["known16_exact"] is True
    assert result["rows"] == spec["expected_rows"]

    for group in ("input_sha256", "converter_sha256"):
        for path, digest in config[group].items():
            assert sha(at(root, path)) == digest, (group, path)
    for path, digest in json.loads(at(root, config["native_manifest"]).read_text()).items():
        assert sha(at(root, path)) == digest, ("native_manifest", path)

    manifest = json.loads(at(root, config["manifest"]).read_text())
    parts = [list(map(str, manifest["parts"][key]["ids"])) for key in ("train", "calibration", "screen")]
    known = sum(parts, [])
    assert [len(part) for part in parts] == spec["known_partition_sizes"]
    assert len(known) == len(set(known)) == spec["known_rows"]
    canonical = pd.read_csv(at(root, config["canonical_train"]), usecols=["item_id"], dtype=str).item_id.tolist()
    assert len(canonical) == len(set(canonical)) == spec["canonical_rows"]
    known_set = set(known)
    ids = [item for item in canonical if item not in known_set]
    assert ids == config["target_ids"] and len(ids) == len(set(ids)) == spec["expected_rows"]
    assert not known_set.intersection(ids)

    new_complete_path = at(root, config["new_complete"])
    new_meta = json.loads(new_complete_path.read_text())
    assert sha(new_complete_path) == config["new_complete_sha256"]
    assert new_meta["status"] == "completed" and new_meta["complete"] is True
    assert new_meta["known16_exact"] is True and new_meta["label_columns_read"] is False
    assert new_meta["ids"] == ids and new_meta["rows"] == spec["expected_rows"]
    assert new_meta["config_sha256"] == config["new_points_config_sha256"]
    assert new_meta["source_sha256"] == config["new_points_source_sha256"]
    assert new_meta["sampler_sha256"] == config["sampler_sha256"]
    for path, digest in new_meta["input_sha256"].items():
        assert sha(at(root, path)) == digest, ("new_points_input", path)
    assert new_meta["shape"] == spec["point_shape"] and new_meta["dtype"] == "float32"
    points_path = new_complete_path.parent / "points.npy"
    assert sha(points_path) == new_meta["points_sha256"] == result["new_points_sha256"]
    assert result["new_points_complete_sha256"] == config["new_complete_sha256"]

    expected_files = {"local.npy", "global.npy", "positions.npy", "mask.npy", "ids.csv"}
    assert set(result["output_sha256"]) == expected_files
    assert {path.name for path in output.iterdir() if path.is_file()} == expected_files | {"complete.json"}
    for name, digest in result["output_sha256"].items():
        assert sha(output / name) == digest, name
    saved_ids = pd.read_csv(output / "ids.csv", dtype={"item_id": str})
    assert saved_ids.columns.tolist() == ["item_id"] and saved_ids.item_id.tolist() == ids
    assert saved_ids.item_id.is_unique

    arrays = {key: np.load(output / f"{key}.npy", mmap_mode="r") for key in ("local", "global", "positions", "mask")}
    expected = {
        key: (tuple(spec["output_shapes"][key]), np.dtype(spec["output_dtypes"][key])) for key in arrays
    }
    for key, array in arrays.items():
        shape, dtype = expected[key]
        assert array.shape == shape and array.dtype == dtype
        assert np.isfinite(array).all()
        assert sha(output / f"{key}.npy") == result["output_sha256"][f"{key}.npy"]
    # This encoder always emits 64 valid nodes, with no padded slots.
    assert arrays["mask"].all()
    assert np.all(np.linalg.norm(arrays["local"], axis=(1, 2)) > 0)
    assert np.all(np.linalg.norm(arrays["global"], axis=1) > 0)
    assert result["shape"] == {key: list(array.shape) for key, array in arrays.items()}
    assert result["dtype"] == {key: str(array.dtype) for key, array in arrays.items()}

    diagnostics = result["row_diagnostics"]
    assert [row["item_id"] for row in diagnostics] == ids
    norm_errors = {"local": 0.0, "global": 0.0}
    for index, row in enumerate(diagnostics):
        for key in norm_errors:
            norm = float(np.linalg.norm(np.asarray(arrays[key][index], dtype=np.float64)))
            saved = row[f"{key}_norm"]
            assert np.isclose(saved, norm, rtol=spec["diagnostic_norm_rtol"], atol=spec["diagnostic_norm_atol"])
            norm_errors[key] = max(norm_errors[key], abs(saved - norm))

    point_array = np.load(points_path, mmap_mode="r")
    assert point_array.shape == tuple(spec["point_shape"]) and point_array.dtype == np.float32
    assert set(new_meta["point_row_sha256"]) == set(ids)
    recomputed_rows = {}
    for index, item in enumerate(ids):
        digest = hashlib.sha256(np.array(point_array[index], copy=True).tobytes()).hexdigest()
        assert digest == new_meta["point_row_sha256"][item]
        recomputed_rows[item] = digest
    assert result["point_row_sha256"] == recomputed_rows

    known_replay = json.loads((report / "known16_replay.json").read_text())
    assert known_replay["status"] == "passed" and known_replay["exact"] is True
    assert [row["item_id"] for row in known_replay["rows"]] == known[: spec["known_replay_rows"]]
    assert all(value == 0.0 for row in known_replay["rows"] for value in row["maxabs"].values())
    resource_output = at(root, config["resource_output"])
    resource = json.loads((resource_output / "results.json").read_text())
    resource_config_path = at(root, spec["resource_config"])
    resource_config = json.loads(resource_config_path.read_text())
    assert resource["status"] == "passed" and resource["labels_read"] is False
    assert resource["config_sha256"] == sha(resource_config_path)
    assert resource["input_sha256"] == resource_config["input_sha256"]
    resource_ids = known[: spec["known_replay_rows"]]
    assert [row["item_id"] for row in resource["rows"]] == resource_ids
    assert set(resource["artifacts"]) == {f"{item}.npz" for item in resource_ids}
    for item in resource_ids:
        path = resource_output / f"{item}.npz"
        assert sha(path) == resource["artifacts"][path.name]
        with np.load(path, allow_pickle=False) as payload:
            assert str(payload["item_id"]) == item
            replay_row = next(row for row in known_replay["rows"] if row["item_id"] == item)
            assert set(replay_row["maxabs"]) == set(payload.files) - {"item_id"}

    audit = {
        "status": "passed",
        "rows": spec["expected_rows"],
        "canonical_complement_order_exact": True,
        "output_files_hashes_shapes_dtypes_finite_exact": True,
        "all64_nodes_valid_for_every_row": True,
        "new_point_input_row_hashes_exact": True,
        "row_diagnostics_within_tolerance": True,
        "diagnostic_norm_maxabs": norm_errors,
        "diagnostic_norm_rtol": spec["diagnostic_norm_rtol"],
        "diagnostic_norm_atol": spec["diagnostic_norm_atol"],
        "known16_replay_metadata_and_resource_pins_exact": True,
        "independent_gpu_replay_target5890_claimed": False,
        "scope": "CPU artifact audit. Known16 GPU replay metadata concerns disjoint known3074 rows; it is not a replay of target5890 arrays. Producer metadata was checked against independently hashed artifacts and point rows, not treated as recomputation.",
    }
    (spec_path.parent / "results.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    main(args.config.resolve(), args.root.resolve())
