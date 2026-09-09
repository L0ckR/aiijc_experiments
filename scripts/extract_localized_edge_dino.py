"""Label-blind paired normal/edge-overlay descriptors, with resumable atomic input polling."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
import timm
from torchvision.transforms import InterpolationMode, v2

from scripts.extract_dinov2_views import encode_view_chunks
from scripts.render_twelve_view_probe import directions
from src.data import IMAGENET_MEAN, IMAGENET_STD
from src.pretrained_policy import require_open_weights


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids_sha(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def edge_summary(maps):
    """Same 72 view/channel marginal summaries in both learning arms; no positions."""
    maps = np.asarray(maps, dtype=np.float32)
    if maps.shape != (6, 336, 336, 3) or not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:
        raise ValueError("Invalid edge-map tensor")
    pixels = maps.reshape(6, -1, 3)
    values = np.stack([pixels.mean(1, dtype=np.float64), pixels.std(1, dtype=np.float64), np.quantile(pixels, .95, axis=1),
                       (pixels > 0).mean(1)], axis=-1)
    return values.astype("f4").reshape(72)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def validate_images(normal, overlay):
    if normal.shape != (6, 336, 336, 3) or overlay.shape != normal.shape:
        raise ValueError("Unexpected paired image shape")
    if normal.dtype != np.uint8 or overlay.dtype != np.uint8:
        raise ValueError("Images must be uint8")


def validate_cameras(matrices):
    expected = np.asarray(directions()[:6], dtype="<f8")
    if not np.array_equal(matrices, expected):
        raise ValueError("Canonical six cameras/order mismatch")
    return hashlib.sha256(expected.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    ids = config["ids"]
    if (len(ids) != config["expected_rows"] or not ids or len(ids) != len(set(ids))
            or any(not isinstance(item, str) or not item or item.strip() != item for item in ids)):
        raise ValueError("Nonunique or missing IDs")
    if bool(config.get("resource_bundle")) == bool(config.get("render_dir")):
        raise ValueError("Require exactly one source mode")
    required = {str(Path(__file__).relative_to(Path.cwd())), "scripts/extract_dinov2_views.py", "src/data.py",
                "src/pretrained_policy.py", "scripts/render_twelve_view_probe.py", "src/flat_smooth_raster.py",
                "src/normal_shading.py", config["weight_file"], config["source_manifest"]}
    if config.get("resource_bundle"):
        required.add(config["resource_bundle"])
    else:
        required.update([config["render_producer_config"], "scripts/render_localized_edges_screen.py",
                         "src/localized_mesh_edge_raster.py", "src/localized_mesh_edge_raster.cpp"])
        if not Path(config["render_dir"]).is_dir():
            raise FileNotFoundError("Missing render directory")
    if not required.issubset(config["input_sha256"]):
        raise ValueError("Incomplete source/producer/weight pins")
    for name, expected in config["input_sha256"].items():
        if sha(name) != expected:
            raise ValueError("Pinned source mismatch: " + name)
    if not 0 < config["gpu_memory_fraction"] <= .25:
        raise ValueError("Bound this extractor to at most 25% GPU memory")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("Resource-gated extractor requires CUDA")
    torch.cuda.set_per_process_memory_fraction(config["gpu_memory_fraction"])
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    shapes = {"normal_features": [len(ids), 6, 2048], "overlay_features": [len(ids), 6, 2048], "edge_scalar": [len(ids), 72]}
    backbone = "vit_large_patch14_reg4_dinov2.lvd142m"
    cameras = np.asarray(directions()[:6], dtype="<f8")
    model_provenance = {"backbone": backbone, "revision": config["revision"], "weight_file": config["weight_file"],
                        "weight_sha256": config["input_sha256"][config["weight_file"]]}
    contract = {"config_sha256": sha(args.config), "source_sha256": sha(__file__), "ids_sha256": ids_sha(ids),
                "rows": len(ids), "shapes": shapes, "labels_read": False,
                "camera_sha256": validate_cameras(cameras), "model": model_provenance}
    contract_path = out / "contract.json"
    if (out / "complete.json").exists():
        raise FileExistsError("Feature extraction already complete")
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError("Resume contract changed")
    else:
        if any(out.iterdir()):
            raise ValueError("Unversioned existing output")
        atomic_json(contract_path, contract)
        pd.DataFrame({"item_id": ids}).to_csv(out / "ids.csv", index=False)
        for name, shape in shapes.items():
            np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", shape=tuple(shape),
                                     dtype="f4" if name == "edge_scalar" else "f2").flush()
        np.save(out / "done.npy", np.zeros(len(ids), dtype="u1"))
    arrays = {name: np.load(out / (name + ".npy"), mmap_mode="r+") for name in shapes}
    for name, array in arrays.items():
        if list(array.shape) != shapes[name] or array.dtype != np.dtype("f4" if name == "edge_scalar" else "f2"):
            raise ValueError("Invalid resumed array shape/dtype: " + name)
    index = pd.read_csv(out / "ids.csv", dtype=str, keep_default_na=False)
    if list(index.columns) != ["item_id"] or index.item_id.tolist() != ids:
        raise ValueError("Resumed IDs/header changed")
    done = np.load(out / "done.npy", mmap_mode="r+")
    if done.shape != (len(ids),) or done.dtype != np.uint8 or not np.isin(done, [0, 1]).all():
        raise ValueError("Invalid resume mask")
    if any(not np.isfinite(array[done == 1]).all() for array in arrays.values()):
        raise ValueError("Nonfinite completed rows in resumed cache")
    bundle = np.load(config["resource_bundle"], allow_pickle=False) if config.get("resource_bundle") else None
    source_manifest = json.loads(Path(config["source_manifest"]).read_text())
    if bundle is not None:
        if not {"item_id", "normal", "overlay", "edge_maps", "camera_matrices"}.issubset(bundle.files):
            raise ValueError("Incomplete resource bundle")
        if bundle["item_id"].astype(str).tolist() != ids or source_manifest.get("status") != "completed":
            raise ValueError("Resource IDs/status changed")
        validate_cameras(bundle["camera_matrices"])
        for key in ["normal", "overlay", "edge_maps"]:
            if bundle[key].shape != (len(ids), 6, 336, 336, 3):
                raise ValueError("Resource leading dimension/shape changed")
    elif source_manifest.get("item_ids") != ids:
        raise ValueError("Render producer contract ID order mismatch")
    require_open_weights(backbone)
    model = timm.create_model(backbone, pretrained=True, num_classes=0, img_size=336,
                              pretrained_cfg_overlay={"source": "", "file": config["weight_file"],
                                                      "hf_hub_id": "timm/" + backbone + "@" + config["revision"]}).cuda().eval()
    model.requires_grad_(False)
    normalization = {"mean": list(model.pretrained_cfg.get("mean", IMAGENET_MEAN)),
                     "std": list(model.pretrained_cfg.get("std", IMAGENET_STD))}
    transform = v2.Compose([v2.ToImage(), v2.Resize((336, 336), interpolation=InterpolationMode.BICUBIC, antialias=True),
                            v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize(model.pretrained_cfg.get("mean", IMAGENET_MEAN), model.pretrained_cfg.get("std", IMAGENET_STD))])
    torch.cuda.reset_peak_memory_stats()
    start, last_progress = time.monotonic(), time.monotonic()
    source_path = out / "source_rows.json"
    sources = json.loads(source_path.read_text()) if source_path.exists() else {}
    if not set(sources).issubset(ids) or any(ids[i] not in sources for i in np.flatnonzero(done)):
        raise ValueError("Completed row lacks source provenance")
    while not done.all():
        advanced = False
        for i in np.flatnonzero(done == 0):
            item = ids[i]
            if bundle is not None:
                normal, overlay, maps = (bundle[key][i] for key in ["normal", "overlay", "edge_maps"])
                row_source = {"resource_bundle_sha256": config["input_sha256"][config["resource_bundle"]]}
            else:
                path = Path(config["render_dir"]) / (item + ".npz")
                if not path.exists():
                    continue
                before = sha(path)
                with np.load(path, allow_pickle=False) as z:
                    if not {"item_id", "normal", "overlay", "edge_maps", "camera_matrices"}.issubset(z.files):
                        raise ValueError("Incomplete atomic render bundle")
                    if str(z["item_id"].item()) != item:
                        raise ValueError("Render ID mismatch")
                    validate_cameras(z["camera_matrices"])
                    normal, overlay, maps = (z[key] for key in ["normal", "overlay", "edge_maps"])
                if sha(path) != before:
                    raise ValueError("Render modified during read")
                row_source = {"render_sha256": before}
            validate_images(normal, overlay)
            scalar = edge_summary(maps)
            inputs = torch.stack([transform(image) for image in np.concatenate([normal, overlay])]).cuda()
            with torch.inference_mode(), torch.amp.autocast("cuda"):
                features = encode_view_chunks(model, inputs, chunk_size=6).float().cpu().numpy()
            if features.shape != (12, 2048) or not np.isfinite(features).all():
                raise ValueError("Nonfinite or invalid DINO features")
            if not np.isfinite(features.astype("f2")).all():
                raise ValueError("Descriptor overflows storage dtype")
            arrays["normal_features"][i] = features[:6]
            arrays["overlay_features"][i] = features[6:]
            arrays["edge_scalar"][i] = scalar
            for value in arrays.values():
                value.flush()
            sources[item] = row_source
            atomic_json(source_path, sources)
            done[i] = 1
            done.flush()
            advanced, last_progress = True, time.monotonic()
            if int(done.sum()) % 10 == 0 or done.all():
                progress = {**contract, "status": "running", "done": int(done.sum()), "seconds": time.monotonic() - start,
                            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated())}
                atomic_json(out / "progress.json", progress)
                print(json.dumps({k: progress[k] for k in ["done", "rows", "seconds", "peak_cuda_bytes"]}), flush=True)
        if not advanced and not done.all():
            atomic_json(out / "progress.json", {**contract, "status": "waiting_for_renders", "done": int(done.sum())})
            if bundle is not None or time.monotonic() - last_progress > config.get("render_wait_seconds", 600):
                raise TimeoutError("No new atomic render inputs within configured timeout; resume this same cache")
            time.sleep(2)
    if bundle is not None:
        bundle.close()
    if set(sources) != set(ids):
        raise ValueError("Final source provenance coverage mismatch")
    marker = {**contract, "status": "completed", "done": int(done.sum()), "seconds": time.monotonic() - start,
              "normalization": normalization,
              "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()), "source_rows_sha256": sha(source_path),
              "files_sha256": {n: sha(out / n) for n in ["ids.csv", "normal_features.npy", "overlay_features.npy", "edge_scalar.npy"]}}
    atomic_json(out / "complete.json", marker)
    atomic_json(out / "progress.json", marker)


if __name__ == "__main__":
    main()
