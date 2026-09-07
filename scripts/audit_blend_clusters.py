"""Cross-fitted complementarity audit for the four sources of the LB blend.

Clusters use only mesh statistics, fit on train then assigned to the unlabeled
test.  Per-source thresholds are fit without the held-out fold.  Thus test
cluster counts are descriptive, while source-vs-ensemble deltas are measured
only on held-out labels.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, optimize_quality_blend, enforce_quality_consistency


ROOT = Path("data/AIC_data")
SOURCES = ["models/oof_image.csv", "models_runA/oof_image.csv",
           "models/oof_geometry.csv", "models_runB/oof_image.csv"]


def probability(path, ids):
    frame = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
    return frame.loc[ids, [f"p_{name}" for name in TARGET_COLUMNS]].to_numpy()


def main():
    labels = pd.read_csv(ROOT / "train.csv", dtype={"item_id": str}).set_index("item_id")
    train_ids = labels.index
    test_ids = pd.read_csv(ROOT / "test_stat_v1.csv", dtype={"item_id": str})["item_id"]
    folds = pd.read_csv("models/folds.csv", dtype={"item_id": str}).set_index("item_id").loc[train_ids, "fold"].to_numpy()
    y = labels[TARGET_COLUMNS].to_numpy()
    arrays = [probability(path, train_ids) for path in SOURCES]
    config = json.loads(Path("models/ensemble_runB_per_class.json").read_text())
    weights = np.asarray(config["weights"])
    blended = sum(array * weights[:, index] for index, array in enumerate(arrays))

    # Strictly label-free clustering: original stat features only, no target or prediction.
    train_stat = pd.read_csv(ROOT / "train_stat_v1.csv", dtype={"item_id": str}).set_index("item_id")
    test_stat = pd.read_csv(ROOT / "test_stat_v1.csv", dtype={"item_id": str}).set_index("item_id")
    # stat_v1 also carries provenance hashes; clusters must use numeric geometry only.
    columns = [name for name in train_stat.columns if name in test_stat.columns
               and pd.api.types.is_numeric_dtype(train_stat[name])
               and pd.api.types.is_numeric_dtype(test_stat[name])]
    x_train = train_stat.loc[train_ids, columns].replace([np.inf, -np.inf], np.nan)
    x_test = test_stat.loc[test_ids, columns].replace([np.inf, -np.inf], np.nan)
    transform = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    pca = PCA(n_components=32, random_state=42)
    z_train = pca.fit_transform(scaler.fit_transform(transform.fit_transform(x_train)))
    z_test = pca.transform(scaler.transform(transform.transform(x_test)))
    clusterer = KMeans(n_clusters=8, n_init=30, random_state=42)
    train_cluster = clusterer.fit_predict(z_train)
    test_cluster = clusterer.predict(z_test)

    names = ["base_image", "runA_image", "geometry", "runB_image", "blend"]
    per_cluster = {str(k): {"train": int((train_cluster == k).sum()),
                            "test": int((test_cluster == k).sum()), "scores": {}} for k in range(8)}
    pred = {name: np.zeros_like(y, dtype=bool) for name in names}
    # Two independently evaluated gating policies.  "free" is deliberately
    # high variance; "shrunk" only departs from the global blend in a cluster
    # with at least 600 labelled fitting objects.
    gated = {"free": np.zeros_like(y, dtype=bool), "shrunk_600": np.zeros_like(y, dtype=bool)}
    gate_choices = []
    for held in range(3):
        fit, valid = folds != held, folds == held
        for name, p in zip(names[:-1], arrays):
            alpha, rule, threshold, _ = optimize_quality_blend(y[fit], p[fit])
            q = enforce_quality_consistency(p[valid], alpha, rule)
            pred[name][valid] = q >= threshold
        alpha, rule, threshold, _ = optimize_quality_blend(y[fit], blended[fit])
        q = enforce_quality_consistency(blended[valid], alpha, rule)
        pred["blend"][valid] = q >= threshold
    # All cross-fitted predictions now exist.  Select one complete source per
    # cluster using fitting-fold labels only, then apply it to the held fold.
    for held in range(3):
        fit, valid = folds != held, folds == held
        # Gate fitting predictions use calibration learned exclusively within
        # the outer fitting rows. Original base OOF training is not nested.
        fit_predictions = {}
        for name, p in zip(names, arrays + [blended]):
            a, r, t, _ = optimize_quality_blend(y[fit], p[fit])
            fit_predictions[name] = enforce_quality_consistency(p, a, r) >= t
        for cluster in range(8):
            fit_cluster, valid_cluster = fit & (train_cluster == cluster), valid & (train_cluster == cluster)
            if not valid_cluster.any():
                continue
            source_scores = {name: competition_score(y[fit_cluster], fit_predictions[name][fit_cluster])["score"]
                             for name in names}
            choice = max(source_scores, key=source_scores.get)
            gated["free"][valid_cluster] = pred[choice][valid_cluster]
            safe_choice = choice if fit_cluster.sum() >= 600 else "blend"
            gated["shrunk_600"][valid_cluster] = pred[safe_choice][valid_cluster]
            gate_choices.append({"held_fold": int(held), "cluster": cluster,
                                 "fit_rows": int(fit_cluster.sum()), "valid_rows": int(valid_cluster.sum()),
                                 "choice": choice, "shrunk_choice": safe_choice,
                                 "fit_scores": source_scores,
                                 "held_score": competition_score(y[valid_cluster], pred[choice][valid_cluster])["score"],
                                 "held_blend_score": competition_score(y[valid_cluster], pred["blend"][valid_cluster])["score"]})
    for k in range(8):
        mask = train_cluster == k
        for name in names:
            per_cluster[str(k)]["scores"][name] = competition_score(y[mask], pred[name][mask])["score"]
        per_cluster[str(k)]["scores"]["best_source_minus_blend"] = max(
            per_cluster[str(k)]["scores"][name] for name in names[:-1]) - per_cluster[str(k)]["scores"]["blend"]

    source_stack = np.stack(arrays, axis=0)
    test_probabilities = []
    # Test source inference values are already saved by the reproducible blend.
    replay = json.loads(Path("outputs/fp32_replay/ensemble.json").read_text())
    for path in replay["test_sources"]:
        test_probabilities.append(probability(path, test_ids))
    disagreement = np.std(np.stack(test_probabilities, axis=0), axis=0).mean(axis=1)
    result = {
        "method": "8 KMeans clusters over PCA-32 of label-free stat_v1 features; all source thresholds cross-fit by fold",
        "cluster_summary": per_cluster,
        "overall_crossfit": {name: competition_score(y, value) for name, value in pred.items()},
        "exploratory_cluster_gate": {name: competition_score(y, value) for name, value in gated.items()},
        "gate_choices": gate_choices,
        "test_disagreement": {"mean": float(disagreement.mean()), "p90": float(np.quantile(disagreement, .9)),
                              "high_disagreement_items": int((disagreement >= np.quantile(disagreement, .9)).sum())},
        "warning": "Development diagnostic, NOT nested validation: original blend weights and checkpoint selection used all OOF labels; base learners are not outer-refitted. Clustering uses all train covariates. Gate selection and calibration now exclude outer validation labels, but gate training scores are in-sample calibrated. No LB projection is justified.",
    }
    Path("reports/blend_cluster_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
