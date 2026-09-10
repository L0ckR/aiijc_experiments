"""Fixed four-case observation test; no task labels, model fit, or score."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np

from src.flat_smooth_raster import canonical_bases
from src import native_layered_depth as layered
from src import native_normal_raster as normal


CASES = [
    "fa83b228-46e9-4822-aa1a-6c372add36bf",
    "95c5afb7-b1fc-4511-bce3-534ea4e0fd37",
    "b22d9f20-a0c2-4b43-9706-d2065c21b186",
    "fa243935-7115-4bb5-8059-e792e5297d22",
]
SOURCE_FILES = [
    "scripts/layered_depth_observability_r01.py",
    "src/native_layered_depth.py", "src/native_layered_depth.cpp",
    "src/native_normal_raster.py", "src/native_normal_raster.cpp",
    "src/flat_smooth_raster.py", "tests/test_native_layered_depth.py",
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_inputs(cfg):
    assert cfg["cases"] == CASES
    assert cfg["size"] == 256 and cfg["epsilon"] == 1e-5
    assert cfg["normalization"] == "sphere" and cfg["margin"] == 1.05
    expected = set(SOURCE_FILES) | {f"data/AIC_data/train/{item}.npz" for item in CASES}
    assert set(cfg["input_sha256"]) == expected
    for path, digest in cfg["input_sha256"].items():
        assert sha(path) == digest, f"Input drift: {path}"


def plot_case(path, item, arrays, epsilon):
    fig, axes = plt.subplots(4, 6, figsize=(16, 10), constrained_layout=True)
    depth_cmap = plt.get_cmap("viridis").copy()
    gap_cmap = plt.get_cmap("magma").copy()
    depth_cmap.set_bad("#ededed")
    gap_cmap.set_bad("#ededed")
    depth_norm = Normalize(-1, 1)
    gap_norm = LogNorm(epsilon, 2)
    for v, name in enumerate(["+X", "-X", "+Y", "-Y", "+Z", "-Z"]):
        m1, m2 = arrays["mask1"][v], arrays["mask2"][v]
        color = (arrays["flat_normals"][v] + 1) / 2
        color[~m1] = 0.93
        axes[0, v].imshow(np.clip(color, 0, 1))
        axes[0, v].set_title(name)
        first = np.ma.array(arrays["depth1"][v], mask=~m1)
        second = np.ma.array(arrays["depth2"][v], mask=~m2)
        gap = np.ma.array(arrays["depth1"][v] - arrays["depth2"][v], mask=~m2)
        im_depth = axes[1, v].imshow(first, cmap=depth_cmap, norm=depth_norm)
        axes[2, v].imshow(second, cmap=depth_cmap, norm=depth_norm)
        im_gap = axes[3, v].imshow(gap, cmap=gap_cmap, norm=gap_norm)
        fraction = int(m2.sum()) / max(1, int(m1.sum()))
        axes[3, v].set_xlabel(f"Second / first pixels: {fraction:.1%}", fontsize=9)
        for row in range(4):
            axes[row, v].set_xticks([])
            axes[row, v].set_yticks([])
    for row, label in enumerate(["Flat normal\n(first surface)", "First depth", "Second distinct\ndepth", "Depth gap\n(log scale)"]):
        axes[row, 0].set_ylabel(label)
    fig.colorbar(im_depth, ax=axes[1:3, :], shrink=0.85, label="Depth in sphere-normalized coordinates")
    fig.colorbar(im_gap, ax=axes[3, :], shrink=0.85, label="First depth - second depth")
    fig.suptitle(f"{item}\n6 fixed orthographic cameras; gray = no intersection; gap is not material thickness")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    cfg = json.loads(config_bytes)
    check_inputs(cfg)
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    bases = np.stack(canonical_bases())
    records = []
    artifact_paths = []
    for item in CASES:
        case_start = time.perf_counter()
        path = Path(f"data/AIC_data/train/{item}.npz")
        with np.load(path, allow_pickle=False) as mesh_file:
            vertices, faces = mesh_file["vertices"], mesh_file["faces"]
        prepared = normal.prepare_mesh(vertices, faces, cfg["normalization"], cfg["margin"])
        center = (vertices.astype(np.float64).min(axis=0) + vertices.astype(np.float64).max(axis=0)) / 2
        radius = float(np.linalg.norm(vertices.astype(np.float64) - center, axis=1).max())
        rows = []
        data = {name: [] for name in ["depth1", "depth2", "mask1", "mask2", "flat_normals"]}
        for view, basis in enumerate(bases):
            first, second, mask1, mask2 = layered.render_prepared(prepared, basis, cfg["size"], cfg["epsilon"])
            flat, _, baseline_mask = normal.render_prepared(prepared, basis, cfg["size"])
            repeat = layered.render_prepared(prepared, basis, cfg["size"], cfg["epsilon"])
            assert all(np.array_equal(a, b) for a, b in zip((first, second, mask1, mask2), repeat))
            assert np.array_equal(mask1, baseline_mask), f"Mask drift: {item} view {view}"
            assert np.isfinite(first).all() and np.isfinite(second).all() and np.isfinite(flat).all()
            assert not np.any(mask2 & ~mask1)
            assert (first[~mask1] == 0).all() and (second[~mask2] == 0).all()
            gap = first[mask2] - second[mask2]
            assert (gap > cfg["epsilon"]).all()
            assert np.abs(first[mask1]).max(initial=0) <= 1 and np.abs(second[mask2]).max(initial=0) <= 1
            rows.append({
                "view": view, "first_pixels": int(mask1.sum()), "second_pixels": int(mask2.sum()),
                "second_fraction_of_first": float(mask2.sum() / max(1, mask1.sum())),
                "gap_quantiles_0_01_25_50_75_99_100": np.quantile(gap, [0, .01, .25, .5, .75, .99, 1]).tolist() if len(gap) else None,
                "nearest_mask_equal_baseline": True, "sameprocess_repeat_all_arrays_exact": True,
            })
            for key, value in zip(data, (first, second, mask1, mask2, flat)):
                data[key].append(value)
        arrays = {key: np.stack(value) for key, value in data.items()}
        arrays["bases"] = bases
        npz = output / f"{item}.npz"
        png = output / f"{item}.png"
        np.savez_compressed(npz, **arrays)
        plot_case(png, item, arrays, cfg["epsilon"])
        artifact_paths.extend([npz, png])
        rec = {
            "item_id": item, "source": str(path), "source_sha256": sha(path),
            "vertices": len(vertices), "faces": len(faces), "center": center.tolist(), "sphere_radius": radius,
            "raw_area_norm_below_1e_minus12_count": int((np.linalg.norm(prepared.area_normals, axis=1) < 1e-12).sum()),
            "npz": str(npz), "figure": str(png), "views": rows,
            "runtime_seconds": time.perf_counter() - case_start,
        }
        records.append(rec)
        print(json.dumps({"item_id": item, "faces": len(faces), "seconds": rec["runtime_seconds"],
                          "second_fractions": [v["second_fraction_of_first"] for v in rows]}), flush=True)
    check_inputs(cfg)
    assert sha(args.config) == config_sha256, "Config changed during execution"
    libraries = {str(lib._name): sha(lib._name) for lib in [layered._library(), normal._library()]}
    result = {
        "status": "completed", "all_numerical_and_mask_gates_passed": True,
        "started_at": started, "completed_at": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config), "config_sha256": config_sha256,
        "input_sha256": cfg["input_sha256"], "binary_sha256": libraries,
        "runtime_seconds": time.perf_counter() - start, "cpu_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]},
        "records": records, "artifact_sha256": {str(path): sha(path) for path in artifact_paths},
        "interpretation_scope": "Four previously selected descriptive cases; no labels read, no classifier, no challenge score. Gap is not material thickness.",
    }
    dump(output / "results.json", result)
    print(json.dumps({"status": result["status"], "runtime_seconds": result["runtime_seconds"], "all_gates": True}), flush=True)


if __name__ == "__main__":
    main()
