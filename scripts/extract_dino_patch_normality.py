"""Frozen DINO patch matching with a reference bank disjoint from all query IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode, v2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import split_six_views
from src.dino_patch_normality import FEATURE_NAMES, summarize_distances
from src.pretrained_policy import require_open_weights


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["output"])
    destination = out / "patch_features.npz"
    if destination.exists():
        raise FileExistsError(destination)
    started = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    ids = np.array(sum([manifest["parts"][p]["ids"] for p in ("train", "calibration", "screen")], []))
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated query IDs")
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id").fold
    reference_pool = sorted(set(folds.index[folds == cfg["reference_fold"]]) - set(ids))
    reference_ids = np.array([x for x in reference_pool if labels.loc[x, "OUTPUT:quality"] == 1])
    if set(reference_ids) & set(ids) or len(reference_ids) < cfg["neighbors"]:
        raise ValueError("Invalid independent normal reference bank")
    cache = Path(cfg["global_cache"])
    cache_ids = pd.Index(pd.read_csv(cache / "train_ids.csv", dtype={"item_id": str}).item_id)
    if not cache_ids.is_unique:
        raise ValueError("Repeated global IDs")
    all_ids = np.r_[reference_ids, ids]
    positions = cache_ids.get_indexer(all_ids)
    if (positions < 0).any():
        raise ValueError("Missing frozen global features")
    global_views = np.array(np.load(cache / "train.npy", mmap_mode="r")[positions], np.float32)
    global_mean = global_views.mean(1)
    global_mean /= np.maximum(np.linalg.norm(global_mean, axis=1, keepdims=True), 1e-8)
    similarities = global_mean[len(reference_ids):] @ global_mean[:len(reference_ids)].T
    nearest = np.argsort(-similarities, axis=1, kind="stable")[:, :cfg["neighbors"]]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this bounded extraction")
    torch.cuda.set_per_process_memory_fraction(.45)
    require_open_weights(cfg["backbone"])
    model = timm.create_model(cfg["backbone"], pretrained=True, num_classes=0,
                             img_size=cfg["image_size"], pretrained_cfg_overlay={
                                 "hf_hub_id": f'timm/{cfg["backbone"]}@{cfg["revision"]}'}).half().cuda().eval()
    model.requires_grad_(False)
    weight_digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        weight_digest.update(key.encode())
        weight_digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    transform = v2.Compose([v2.ToImage(), v2.Resize((cfg["image_size"], cfg["image_size"]),
                            interpolation=InterpolationMode.BICUBIC, antialias=True),
                            v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize(model.pretrained_cfg["mean"], model.pretrained_cfg["std"])])
    side = cfg["image_size"] // 14

    def encode(item):
        with Image.open(Path(cfg["renders"]) / f"{item}.png") as sheet:
            views = split_six_views(sheet.convert("RGB"))
        masks = torch.from_numpy(np.stack([(np.asarray(v) < 245).any(-1) for v in views])).float().unsqueeze(1).cuda()
        occupancy = F.adaptive_avg_pool2d(masks, (side, side))[:, 0]
        images = torch.stack([transform(v) for v in views]).half().cuda()
        tokens = model.forward_features(images)
        patches = tokens[:, model.num_prefix_tokens:]
        if patches.shape != (6, side * side, model.num_features):
            raise ValueError("Unexpected DINO patch layout")
        descriptor = torch.cat([tokens[:, 0], patches.mean(1)], 1).float().cpu().numpy()
        patches = F.normalize(patches.float(), dim=-1).half()
        return patches, occupancy, descriptor

    bank = []
    replay = []
    for i, item in enumerate(reference_ids):
        patches, occupancy, descriptor = encode(item)
        valid = occupancy.flatten() >= cfg["foreground_threshold"]
        bank.append(patches.reshape(-1, model.num_features)[valid].contiguous())
        if not len(bank[-1]):
            raise ValueError(f"No foreground in reference {item}")
        if i < 2:
            cosine = np.sum(descriptor * global_views[i], 1) / (np.linalg.norm(descriptor, axis=1) * np.linalg.norm(global_views[i], axis=1))
            if cosine.min() < .999:
                raise ValueError("Frozen global replay mismatch")
            replay.append({"id": str(item), "min_view_cosine": float(cosine.min()),
                           "max_abs": float(np.abs(descriptor - global_views[i]).max())})
        if (i + 1) % 50 == 0:
            print(json.dumps({"phase": "reference", "done": i + 1, "total": len(reference_ids),
                              "seconds": time.monotonic() - started}), flush=True)
    features = np.zeros((len(ids), len(FEATURE_NAMES)), np.float32)
    distances = np.zeros((len(ids), 6, side, side), np.float16)
    masses = np.zeros_like(distances)
    for i, item in enumerate(ids):
        patches, occupancy, _ = encode(item)
        reference = torch.cat([bank[j] for j in nearest[i]], 0)
        query = patches.flatten(0, 1)
        distance = torch.cat([(1 - (chunk @ reference.T).float().amax(1)).clamp(0, 2)
                              for chunk in query.split(256)], 0).reshape(6, side, side)
        d, mass = distance.float().cpu().numpy(), occupancy.cpu().numpy()
        features[i] = summarize_distances(d, mass, similarities[i, nearest[i]], len(reference),
                                         cfg["foreground_threshold"])
        distances[i], masses[i] = d, mass
        if (i + 1) % 100 == 0 or i + 1 == len(ids):
            print(json.dumps({"phase": "query", "done": i + 1, "total": len(ids),
                              "seconds": time.monotonic() - started,
                              "peak_gpu_bytes": torch.cuda.max_memory_allocated()}), flush=True)
    np.savez_compressed(destination, ids=ids, features=features, feature_names=np.array(FEATURE_NAMES),
                        reference_ids=reference_ids, nearest_reference_indices=nearest,
                        reference_cosines=np.take_along_axis(similarities, nearest, axis=1))
    # Maps retain spatial evidence for a later review; no query labels used in extraction.
    np.savez_compressed(out / "patch_distance_maps.npz", ids=ids, distances=distances, occupancy=masses)
    result = {"rows": len(ids), "reference_pool_rows": len(reference_pool), "reference_good_rows": len(reference_ids),
              "reference_patch_count": sum(len(x) for x in bank), "features": len(FEATURE_NAMES),
              "query_reference_disjoint": True, "query_labels_used": False,
              "reference_rule": "quality-good from independent original-fold2 reference pool",
              "seconds": time.monotonic() - started, "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
              "finished_at": datetime.now(timezone.utc).isoformat(), "frozen_fp16_weights_sha256": weight_digest.hexdigest(),
              "global_replay": replay, "source_sha256": {p: sha(p) for p in
                  [args.config, cfg["manifest"], cfg["folds"], cfg["labels"], __file__, "src/dino_patch_normality.py"]}}
    (out / "extraction_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
