"""Check fresh-process resource arrays and characterize reconstruction fidelity."""
from pathlib import Path
import hashlib
import json
import numpy as np

RUN = Path(__file__).resolve().parent

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    a = json.loads((RUN / "output/results.json").read_text())
    b = json.loads((RUN / "repeat_output/results.json").read_text())
    assert a["status"] == b["status"] == "completed"
    assert a["numerical_gates_passed"] and b["numerical_gates_passed"]
    assert a["input_sha256"] == b["input_sha256"]
    assert len(a["rows"]) == len(b["rows"]) == 16
    rows = []
    for first, second in zip(a["rows"], b["rows"]):
        assert first["id"] == second["id"]
        assert sha(first["artifact"]) == first["artifact_sha256"]
        assert sha(second["artifact"]) == second["artifact_sha256"]
        with np.load(first["artifact"], allow_pickle=False) as x, np.load(second["artifact"], allow_pickle=False) as y:
            assert set(x.files) == set(y.files)
            assert all(np.array_equal(x[key], y[key]) for key in x.files)
            occupied = x["occupancy"].astype(bool)
            logit = x["logits_cached"].astype(np.float64)
            binary = logit > 0
            signed_margin = np.where(occupied, logit, -logit)
            bce = np.logaddexp(0., -signed_margin)
            rows.append({"id": first["id"], "faces": first["faces"], "fresh_process_arrays_exact": True,
                         "occupied": int(occupied.sum()), "decoded_occupied": int(binary.sum()),
                         "false_removals": int((occupied & ~binary).sum()),
                         "false_additions": int((~occupied & binary).sum()),
                         "fp32_xor_cells": int(np.count_nonzero((x["logits_fp32"] > 0) != occupied)),
                         "min_signed_margin": float(signed_margin.min()),
                         "occupied_bce_mean": float(bce[occupied].mean()),
                         "empty_bce_mean": float(bce[~occupied].mean()),
                         "min_abs_logit": float(np.abs(logit).min()),
                         "uncertain_cells_abs_logit_lt_5": int((np.abs(logit) < 5).sum())})
    result = {"status": "passed", "scope": "Fresh-process reproducibility and resource-sample reconstruction diagnostic only; no model training or task labels",
              "source_sha256": sha(__file__), "primary_results_sha256": sha(RUN / "output/results.json"),
              "repeat_results_sha256": sha(RUN / "repeat_output/results.json"),
              "all16_arrays_exact": True, "all16_binary_reconstructions_exact": all(r["false_removals"] == r["false_additions"] == 0 for r in rows),
              "rows": rows, "interpretation_limit": "Exact occupancy reconstruction does not establish defect detection; it can faithfully preserve defective meshes. Nonzero margin variation is not a measured classification gain."}
    (RUN / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "all16_arrays_exact", "all16_binary_reconstructions_exact")}))
    print(json.dumps(rows, indent=2))

if __name__ == "__main__":
    main()
