"""CPU-only descriptive normal-map structure diagnostic on a fixed 100-object sample."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS


SCALES = (1, 2, 4)
DIRECTIONS = (("horizontal", 0, 1), ("vertical", 1, 0),
              ("diag_down", 1, 1), ("diag_up", 1, -1))
EXISTING = ("render_gradient1_mean", "render_gradient2_mean", "render_gradient4_mean",
            "local_k8_roughness_mean", "local_k24_roughness_mean", "local_k64_roughness_mean")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def six_views(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        assert width >= height and width * 2 == height * 3, (path, image.size)
        views = []
        for row in range(2):
            for col in range(3):
                box = (round(col * width / 3), round(row * height / 2),
                       round((col + 1) * width / 3), round((row + 1) * height / 2))
                crop = image.crop(box).resize((128, 128), Image.Resampling.BILINEAR)
                views.append(np.asarray(crop, dtype=np.float32) / 255.0)
    assert len(views) == 6
    return views


def shifted_slices(length, delta):
    if delta >= 0:
        return slice(0, length - delta), slice(delta, length)
    return slice(-delta, length), slice(0, length + delta)


def view_features(rgb, scale):
    foreground = (1 - rgb.min(2)) > 0.04
    safe = binary_erosion(foreground, iterations=scale + 1)
    normal = 2 * rgb - 1
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
    direction_values = {}
    maps = []
    for name, dy, dx in DIRECTIONS:
        ys, yt = shifted_slices(128, dy * scale)
        xs, xt = shifted_slices(128, dx * scale)
        valid = safe[ys, xs] & safe[yt, xt]
        residual = np.clip(1 - (normal[ys, xs] * normal[yt, xt]).sum(2), 0, 2)
        values = residual[valid]
        direction_values[name] = values
        canvas = np.full((128, 128), np.nan, dtype=np.float32)
        block = canvas[ys, xs]
        block[valid] = residual[valid]
        maps.append(canvas)
    stack = np.stack(maps)
    count = np.isfinite(stack).sum(0)
    combined = np.divide(np.nansum(stack, 0), count, out=np.full((128, 128), np.nan), where=count > 0)
    valid = np.isfinite(combined)
    all_values = combined[valid]
    means = {name: float(values.mean()) if len(values) else 0.0
             for name, values in direction_values.items()}
    axial = 0.5 * (means["horizontal"] + means["vertical"])
    diagonal = 0.5 * (means["diag_down"] + means["diag_up"])
    values_of_means = np.array(list(means.values()))
    threshold = max(0.02, float(np.quantile(all_values, 0.75))) if len(all_values) else 0.02
    high = valid & (combined > threshold)
    components, number = label(high)
    sizes = np.bincount(components.ravel())[1:]
    largest = float(sizes.max() / max(high.sum(), 1)) if number else 0.0
    pairs = []
    for dy, dx in ((0, 1), (1, 0)):
        ys, yt = shifted_slices(128, dy)
        xs, xt = shifted_slices(128, dx)
        ok = valid[ys, xs] & valid[yt, xt]
        if ok.any(): pairs.append((combined[ys, xs][ok], combined[yt, xt][ok]))
    if pairs:
        left = np.concatenate([p[0] for p in pairs]); right = np.concatenate([p[1] for p in pairs])
        coherence = float(np.corrcoef(left, right)[0, 1]) if left.std() > 1e-12 and right.std() > 1e-12 else 0.0
    else:
        coherence = 0.0
    return {
        **{f"residual_{name}": value for name, value in means.items()},
        "residual_q90": float(np.quantile(all_values, 0.9)) if len(all_values) else 0.0,
        "directional_anisotropy": float((values_of_means.max() - values_of_means.min()) /
                                         max(values_of_means.mean(), 1e-8)),
        "diagonal_axial_ratio": float(diagonal / max(axial, 1e-8)),
        "residual_lag1_coherence": coherence,
        "high_residual_density": float(high.mean()),
        "high_residual_largest_component": largest,
        "foreground_fraction": float(foreground.mean()),
    }


def object_features(path):
    rows = []
    for view in six_views(path):
        for scale in SCALES:
            rows.append((scale, view_features(view, scale)))
    out = {}
    for scale in SCALES:
        group = [values for current, values in rows if current == scale]
        for name in group[0]:
            values = np.array([row[name] for row in group])
            out[f"normal_s{scale}_{name}_mean6"] = float(values.mean())
            out[f"normal_s{scale}_{name}_std6"] = float(values.std())
    return out


def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float((a.mean() - b.mean()) / pooled) if pooled > 1e-12 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    out = Path(cfg["output"])
    assert not (out / "results.json").exists()
    labels = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    stat = pd.read_csv(cfg["existing_features"], dtype={"item_id": str}).set_index("item_id")
    assert labels.index.is_unique and stat.index.is_unique and set(labels.index) == set(stat.index)
    names = {c.removeprefix("OUTPUT:"): c for c in TARGET_COLUMNS}
    strata = pd.Series(index=labels.index, dtype=object)
    strata.loc[labels[names["quality"]] == 1] = "quality"
    strata.loc[(labels[names["quality"]] == 0) & (labels[names["lowpoly"]] == 1)] = "lowpoly"
    strata.loc[(labels[names["quality"]] == 0) & (labels[names["lowpoly"]] == 0) &
               (labels[names["noisy"]] == 1)] = "noisy"
    strata.loc[strata.isna()] = "other"
    forced = cfg["case_ids"]
    rng = np.random.default_rng(cfg["sample_seed"])
    selected = []
    for group in ("quality", "lowpoly", "noisy", "other"):
        candidates = strata.index[strata == group].to_numpy(str)
        required = [item for item in forced if item in set(candidates)]
        assert len(required) == 1, (group, required)
        remaining = np.setdiff1d(candidates, np.array(required), assume_unique=False)
        chosen = rng.choice(remaining, cfg["rows_per_stratum"] - 1, replace=False).tolist()
        selected.extend(required + chosen)
    assert len(selected) == 100 and len(set(selected)) == 100
    sample = labels.loc[selected, TARGET_COLUMNS].copy()
    sample.insert(0, "stratum", strata.loc[selected])
    sample.insert(0, "item_id", selected)

    started = time.monotonic()
    feature_rows = []
    image_hashes = {}
    for index, item in enumerate(selected):
        path = Path(cfg["image_directory"]) / f"{item}.png"
        assert path.is_file()
        image_hashes[item] = sha(path)
        feature_rows.append({"item_id": item, **object_features(path)})
        if (index + 1) % 10 == 0:
            print(f"processed={index + 1}", flush=True)
    features = pd.DataFrame(feature_rows).set_index("item_id")
    assert np.isfinite(features.to_numpy()).all()
    all_rows = sample.set_index("item_id").join(stat[list(EXISTING)]).join(features)
    all_rows.reset_index().to_csv(out / "features.csv", index=False)

    new_columns = list(features.columns)
    comparisons = {}
    for name, ga, gb in (("quality_vs_lowpoly", "quality", "lowpoly"),
                         ("noisy_vs_other", "noisy", "other")):
        a = all_rows.stratum == ga; b = all_rows.stratum == gb
        comparisons[name] = {
            column: {
                "mean_a": float(all_rows.loc[a, column].mean()),
                "mean_b": float(all_rows.loc[b, column].mean()),
                "standardized_mean_difference_a_minus_b": smd(all_rows.loc[a, column], all_rows.loc[b, column]),
            } for column in list(EXISTING) + new_columns
        }

    # Label-free linear removal of existing mean roughness/gradient descriptors.
    x = all_rows[list(EXISTING)].to_numpy(float)
    x = np.column_stack([np.ones(len(x)), np.nan_to_num(x, nan=np.nanmedian(x, axis=0))])
    residual_comparisons = {}
    for column in new_columns:
        value = all_rows[column].to_numpy(float)
        residual = value - x @ np.linalg.lstsq(x, value, rcond=None)[0]
        residual_comparisons[column] = {
            "quality_vs_lowpoly_residual_smd": smd(residual[all_rows.stratum == "quality"], residual[all_rows.stratum == "lowpoly"]),
            "noisy_vs_other_residual_smd": smd(residual[all_rows.stratum == "noisy"], residual[all_rows.stratum == "other"]),
        }

    case_rows = all_rows.loc[forced]
    result = {
        "run_id": cfg["run_id"], "rows": len(all_rows),
        "stratum_counts": all_rows.stratum.value_counts().sort_index().to_dict(),
        "case_ids": forced,
        "schema": {
            "existing_features": list(EXISTING), "new_feature_count": len(new_columns),
            "new_features": new_columns,
            "crop": "original 1536x1024 composite split exactly into 3x2 views, each resized to 128x128",
            "foreground": "(1-minRGB)>0.04, eroded by scale+1; both residual endpoints must be foreground",
            "normal_residual": "1-cosine between normalized (2*RGB-1) normals",
            "directions": [d[0] for d in DIRECTIONS], "scales": list(SCALES),
            "spatial_coherence": "lag1 horizontal/vertical correlation of four-direction residual map; largest connected component above max(0.02,q75)",
        },
        "comparisons_all_fixed_features": comparisons,
        "new_features_after_linear_existing_roughness_removal": residual_comparisons,
        "case_values": case_rows.reset_index().to_dict(orient="records"),
        "sample_ids": selected,
        "source_sha256": {
            cfg["labels"]: sha(cfg["labels"]), cfg["existing_features"]: sha(cfg["existing_features"]),
            str(cfg_path): sha(cfg_path), str(Path(__file__)): sha(__file__),
            "ordered_image_hash_manifest": hashlib.sha256("\n".join(f"{i}:{image_hashes[i]}" for i in selected).encode()).hexdigest(),
        },
        "image_sha256": image_hashes,
        "seconds": time.monotonic() - started,
        "training": False, "feature_selection": False,
        "interpretation_limit": "Descriptive balanced 100-object diagnostic. Labels define reporting strata only. No held score, classifier, threshold, feature selection, or claimed F1 gain.",
    }
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"rows": len(all_rows), "new_features": len(new_columns), "seconds": result["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
