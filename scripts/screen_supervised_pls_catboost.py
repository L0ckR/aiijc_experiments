"""Compare train-only PCA with metric-weighted supervised PLS for CatBoost.

The screen uses frozen multi-view embeddings.  Every reducer, scaler, geometry
cleaner and classifier is fit on the manifest train block only; calibration and
screen rows are transformed without refitting.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry


class SupervisedBottleneck(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.projection = torch.nn.Linear(input_dim, hidden_dim)
        self.activation = torch.nn.GELU()
        self.dropout = torch.nn.Dropout(dropout)
        self.output = torch.nn.Linear(hidden_dim, len(TARGET_COLUMNS))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.projection(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.dropout(self.encode(x)))


def metric_weighted_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardize multilabel targets and apply square-root metric weights."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != len(TARGET_COLUMNS):
        raise ValueError("Expected the complete challenge target matrix")
    support = y[:, :-1].sum(axis=0)
    if np.any(support <= 0):
        raise ValueError("PLS train block must contain positives for every target")
    weights = np.r_[0.5 * support / support.sum(), 0.5]
    scale = y.std(axis=0)
    if np.any(scale == 0):
        raise ValueError("PLS train block must contain both classes for every target")
    transformed = (y - y.mean(axis=0)) / scale
    return transformed * np.sqrt(weights), weights


def reduce_features(
    x: np.ndarray,
    y_train: np.ndarray,
    train_rows: int,
    method: str,
    components: int,
    mlp_config: dict[str, object] | None = None,
) -> tuple[np.ndarray, object, dict[str, object]]:
    """Fit a reducer on train rows and transform all rows without leakage."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite feature matrix")
    if not 1 <= train_rows < len(x):
        raise ValueError("Invalid train row count")
    if not 1 <= components <= min(train_rows, x.shape[1]):
        raise ValueError("Invalid reducer component count")

    input_scaler = StandardScaler().fit(x[:train_rows])
    standardized = input_scaler.transform(x)
    if method == "pca":
        reducer = PCA(
            n_components=components,
            svd_solver="randomized",
            random_state=42,
        ).fit(standardized[:train_rows])
        reduced = reducer.transform(standardized)
        details: dict[str, object] = {
            "explained_variance_ratio_sum": float(reducer.explained_variance_ratio_.sum())
        }
    elif method == "pls":
        target_matrix, target_weights = metric_weighted_targets(y_train)
        reducer = PLSRegression(
            n_components=components,
            scale=False,
            max_iter=500,
            tol=1e-6,
        ).fit(standardized[:train_rows], target_matrix)
        reduced = reducer.transform(standardized)
        details = {
            "target_weights": dict(zip(TARGET_COLUMNS, target_weights.tolist())),
            "n_iter": [int(value) for value in reducer.n_iter_],
        }
    elif method == "mlp":
        settings = mlp_config or {}
        seed = int(settings.get("seed", 42))
        torch.manual_seed(seed)
        if torch.cuda.is_available() and settings.get("device", "auto") != "cpu":
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        reducer = SupervisedBottleneck(
            standardized.shape[1], components, float(settings.get("dropout", 0.2))
        ).to(device)
        train_x = torch.from_numpy(standardized[:train_rows].astype(np.float32)).to(device)
        train_y = torch.from_numpy(np.asarray(y_train, dtype=np.float32)).to(device)
        positives = train_y.sum(dim=0)
        positive_weight = torch.sqrt((train_rows - positives) / positives.clamp_min(1)).clamp(1, 8)
        support = positives[:-1]
        metric_weights = torch.cat([0.5 * support / support.sum(), positives.new_tensor([0.5])])
        metric_weights = metric_weights / metric_weights.mean()
        optimizer = torch.optim.AdamW(
            reducer.parameters(),
            lr=float(settings.get("learning_rate", 3e-4)),
            weight_decay=float(settings.get("weight_decay", 1e-3)),
        )
        epochs = int(settings.get("epochs", 20))
        losses = []
        reducer.train()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = reducer(train_x)
            per_cell = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, train_y, pos_weight=positive_weight, reduction="none"
            )
            loss = (per_cell.mean(dim=0) * metric_weights).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        reducer.eval()
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(standardized), 256):
                batch = torch.from_numpy(standardized[start : start + 256].astype(np.float32)).to(device)
                chunks.append(reducer.encode(batch).cpu().numpy())
        reduced = np.concatenate(chunks)
        details = {
            "device": str(device),
            "epochs": epochs,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "positive_weight": positive_weight.detach().cpu().tolist(),
            "metric_weight": metric_weights.detach().cpu().tolist(),
        }
        reducer = reducer.cpu()
    else:
        raise ValueError(f"Unknown reducer: {method}")

    output_scaler = StandardScaler().fit(reduced[:train_rows])
    reduced = output_scaler.transform(reduced).astype(np.float32)
    if not np.isfinite(reduced).all():
        raise ValueError("Reducer produced non-finite features")
    fitted = {"input_scaler": input_scaler, "reducer": reducer, "output_scaler": output_scaler}
    return reduced, fitted, details


def load_cache(cache: Path, ordered_ids: list[str]) -> np.ndarray:
    ids = pd.read_csv(cache / "train_ids.csv", dtype={"item_id": str})["item_id"]
    complete = json.loads((cache / "train_complete.json").read_text())
    raw = np.load(cache / "train.npy", mmap_mode="r")
    positions = pd.Index(ids).get_indexer(ordered_ids)
    if not ids.is_unique or np.any(positions < 0):
        raise ValueError(f"Incomplete ID coverage in {cache}")
    if complete["rows"] != len(ids) or list(raw.shape) != complete["shape"]:
        raise ValueError(f"Incomplete cache contract in {cache}")
    views = np.asarray(raw[positions], dtype=np.float32)
    if views.ndim != 3 or not np.isfinite(views).all():
        raise ValueError(f"Invalid view descriptors in {cache}")
    return np.concatenate(
        [views.mean(axis=1), views.max(axis=1), views.std(axis=1, ddof=1)], axis=1
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = Path(config["output"])
    model_dir = Path(config["models"])
    if (output / "results.json").exists() or model_dir.exists():
        raise FileExistsError("Fresh result and model paths are required")

    started = time.monotonic()
    manifest = json.loads(Path(config["split_manifest"]).read_text())
    parts = [manifest["parts"][name]["ids"] for name in ("train", "calibration", "screen")]
    ordered_ids = sum(parts, [])
    train_rows, calibration_rows = len(parts[0]), len(parts[1])
    if len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("Split manifest contains overlapping IDs")

    labels = pd.read_csv(config["labels"], dtype={"item_id": str}).set_index("item_id")
    y = labels.loc[ordered_ids, TARGET_COLUMNS].to_numpy(np.int8)
    image = np.concatenate(
        [load_cache(Path(cache), ordered_ids) for cache in config["caches"]], axis=1
    )

    geometry_frame, _, _ = assemble(Path(config["data"]), "train")
    geometry_frame = cleaned_geometry(geometry_frame).loc[ordered_ids]
    selected = json.loads(Path(config["geometry_selection"]).read_text())["columns"]
    cleaner = FeatureCleaner().fit(geometry_frame.iloc[:train_rows][selected])
    geometry_frame = cleaner.transform(geometry_frame)
    medians = geometry_frame.iloc[:train_rows].median().fillna(0)
    geometry = geometry_frame.fillna(medians).to_numpy(np.float32)
    geometry_scaler = StandardScaler().fit(geometry[:train_rows])
    geometry = np.clip(geometry_scaler.transform(geometry), -10, 10).astype(np.float32)

    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True)
    records = []
    predictions = {}
    for method in config["reducers"]:
        reduced, fitted, details = reduce_features(
            image,
            y[:train_rows],
            train_rows,
            method,
            int(config["components"]),
            config.get("mlp"),
        )
        features = np.concatenate([reduced, geometry], axis=1)
        model = CatBoostClassifier(
            loss_function="MultiLogloss",
            iterations=int(config["catboost"]["iterations"]),
            depth=int(config["catboost"]["depth"]),
            learning_rate=float(config["catboost"]["learning_rate"]),
            l2_leaf_reg=float(config["catboost"]["l2_leaf_reg"]),
            random_seed=int(config["seed"]),
            thread_count=int(config["catboost"]["threads"]),
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(features[:train_rows], y[:train_rows])
        probabilities = np.asarray(model.predict_proba(features[train_rows:]))
        alpha, rule, thresholds, _ = optimize_quality_blend(
            y[train_rows : train_rows + calibration_rows],
            probabilities[:calibration_rows],
        )
        screen_probabilities = probabilities[calibration_rows:]
        metrics = competition_score(
            y[train_rows + calibration_rows :],
            enforce_quality_consistency(screen_probabilities, alpha, rule) >= thresholds,
        )
        record = {
            "reducer": method,
            "components": int(config["components"]),
            "metrics": metrics,
            "alpha": alpha,
            "rule": rule,
            "thresholds": thresholds.tolist(),
            "reducer_details": details,
        }
        records.append(record)
        predictions[method] = screen_probabilities.astype(np.float32)
        joblib.dump(fitted, model_dir / f"{method}_reducer.joblib")
        model.save_model(model_dir / f"{method}_catboost.cbm")
        print(json.dumps(record), flush=True)

    non_pca = [record for record in records if record["reducer"] != "pca"]
    if len(non_pca) != 1:
        raise ValueError("Exactly one candidate reducer and one PCA control are required")
    pca_score = next(record["metrics"]["score"] for record in records if record["reducer"] == "pca")
    candidate = non_pca[0]
    result = {
        "rows": {name: len(rows) for name, rows in zip(("train", "calibration", "screen"), parts)},
        "sources": config["caches"],
        "records": records,
        "candidate_reducer": candidate["reducer"],
        "delta_candidate_minus_pca": candidate["metrics"]["score"] - pca_score,
        "seconds": time.monotonic() - started,
        "note": "Development screen. All reduction and fitting use train rows only; thresholds use calibration rows only.",
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "split_ids.json").write_text(json.dumps(dict(zip(("train", "calibration", "screen"), parts)), indent=2) + "\n")
    np.savez_compressed(output / "screen_probabilities.npz", **predictions)


if __name__ == "__main__":
    main()
