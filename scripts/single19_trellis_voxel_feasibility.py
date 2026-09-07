"""Bounded CPU-only, no-checkpoint TRELLIS 64^3 voxel feasibility run."""
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import build_file_index, resolve_split_dir
from src.single19_trellis_voxel import array_sha256, save_deterministic_npz, voxelize_surface

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/single19_trellis_voxel_feasibility"
PINNED = "442aa1e1afb9014e80681d3bf604e8d728a86ee7"


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite prior gate: {OUT}")
    (OUT / "voxels").mkdir(parents=True)
    index = build_file_index(resolve_split_dir(ROOT / "data/AIC_data", "train"), ".npz")
    # Face count is read only to enforce the CPU-bound experiment budget; the
    # selected meshes themselves are still the untouched organizer NPZ files.
    eligible = []
    # Stop once the fixed-size CPU sample is complete: scanning every compressed
    # organizer mesh is itself outside this bounded preprocessing gate.
    ranked = sorted(index, key=lambda item: hashlib.sha256(("single19-trellis-cpu32-v1:" + item).encode()).digest())
    for item in ranked:
        path = index[item]
        with np.load(path, allow_pickle=False) as source:
            if len(source["faces"]) <= 10_000:
                eligible.append(item)
        if len(eligible) == 32:
            break
    ids = eligible
    if len(ids) != 32:
        raise RuntimeError("fewer than 32 raw train meshes satisfy the 10k-face CPU budget")
    started, start_rss = time.perf_counter(), rss_mib()
    records = []
    for position, item in enumerate(ids, 1):
        before, rss_before = time.perf_counter(), rss_mib()
        try:
            with np.load(index[item], allow_pickle=False) as source:
                vertices, faces = source["vertices"], source["faces"]
            occupancy, meta = voxelize_surface(vertices, faces)
            path = OUT / "voxels" / f"{item}.npz"
            npz_sha = save_deterministic_npz(path, occupancy=occupancy)
            records.append({"item_id": item, "ok": True, "seconds": time.perf_counter() - before,
                            "rss_before_mib": rss_before, "rss_peak_mib": rss_mib(),
                            "input_vertices": int(len(vertices)), "input_faces": int(len(faces)),
                            "input_faces_sha256": array_sha256(faces), "occupancy_sha256": array_sha256(occupancy),
                            "npz_sha256": npz_sha, "npz_bytes": path.stat().st_size, **meta})
        except Exception as error:
            records.append({"item_id": item, "ok": False, "seconds": time.perf_counter() - before,
                            "rss_before_mib": rss_before, "rss_peak_mib": rss_mib(),
                            "error": f"{type(error).__name__}: {error}"})
        print(json.dumps({"done": position, "item_id": item, "ok": records[-1]["ok"],
                          "seconds": records[-1]["seconds"]}), flush=True)
    valid = [record for record in records if record["ok"]]
    # GO requires complete coverage of valid triangle surfaces and a practical bounded CPU run.
    go = len(valid) == 32 and all(r["triangle_coverage"] == 1.0 and r["occupied_voxels"] > 0 for r in valid)
    manifest = {
        "purpose": "CPU32 triangle-surface voxel feasibility only; no GPU, checkpoint download, encoder forward, or training",
        "upstream": {"repository": "microsoft/TRELLIS", "commit": PINNED,
                     "voxelizer": "dataset_toolkits/voxelize.py", "source_sha256": "15eee74a5c812803c1fabbfe92b3f5e18c3378b41a7c7842980d2628804a89dc"},
        "implementation": "isolated NumPy triangle-AABB SAT equivalent; Open3D unavailable, therefore not asserted bit-identical to Open3D",
        "input_policy": "raw NPZ vertices/faces; AABB center+longest-extent normalization; faces unchanged; no repair/fill/closure",
        "voxel_policy": "64^3 binary triangle-surface occupancy in [-.5,.5]^3; clamp to [-.5+1e-6,.5-1e-6]",
        "selection": {"count": 32, "split": "train", "face_cap": 10000,
                      "rule": "SHA256-ranked stream, first 32 meshes at or below cap; stream stops then; labels unread"},
        "determinism": {"npz": "fixed ZIP metadata, sorted keys, DEFLATE level 9", "threads": 1},
        "started_rss_mib": start_rss, "peak_rss_mib": rss_mib(), "elapsed_seconds": time.perf_counter() - started,
        "requested": 32, "passed": len(valid), "go": go,
        "decision": "GO_CPU_VOXEL_PREPROCESSING_ONLY" if go else "NO_GO_CPU_VOXEL_PREPROCESSING",
        "next_gate": "Strict checkpoint tensor matching and one CPU encoder-forward may be assessed separately; this result does not authorize weights, GPU, cache expansion, or training.",
        "records": records,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# TRELLIS CPU32 voxel feasibility", "", f"**{manifest['decision']}**. " + manifest["purpose"], "",
             f"Processed {len(valid)}/32 meshes in {manifest['elapsed_seconds']:.2f}s; peak RSS {manifest['peak_rss_mib']:.1f} MiB.",
             "", "This is an isolated NumPy triangle–AABB SAT implementation of the pinned upstream surface-voxel contract. It preserves faces, does not close open meshes, and does not fill interiors. Open3D is absent, so this is not claimed bit-identical to its voxel grid.",
             "", "Each output NPZ contains `occupancy` (`uint8`, 64×64×64) and is byte-stable; per-mesh timings, RSS, occupancies, triangle coverage, array hashes, and NPZ hashes are in `manifest.json`.",
             "", "Fixture and determinism checks: `tests/test_single19_trellis_voxel.py`."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
