"""CPU audit of defect/quality dependencies and feature-family utility."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '2'
import hashlib, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from src.config import TARGET_COLUMNS

OUT = Path('experiments/tabular/reports/20260907_defect_expert_audit_r01')
LABELS = Path('data/AIC_data/train.csv')
FEATURES = Path('data/AIC_data/train_stat_v1.csv')

def family(c):
    for p in ('tri_', 'edge_', 'vertex_', 'face_', 'local_', 'render_', 'mesh_', 'bbox', 'occupancy', 'surface_', 'pca', 'normal_', 'component', 'view_'):
        if c.startswith(p):
            return p.rstrip('_')
    return 'other'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(LABELS).set_index('item_id')
    frame = pd.read_csv(FEATURES).set_index('item_id')
    assert labels.index.is_unique and frame.index.is_unique and set(labels.index) == set(frame.index)
    target = labels[TARGET_COLUMNS].astype(int)
    defects = target.iloc[:, :10].to_numpy()
    cardinality = defects.sum(1)
    assert np.array_equal(target.iloc[:, -1].to_numpy(), cardinality == 0)
    numeric = frame.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    numeric = numeric.loc[:, numeric.nunique(dropna=False) > 1]
    families = {}
    for c in numeric.columns:
        families.setdefault(family(c), []).append(c)
    dependencies = {}
    for j, name in enumerate(TARGET_COLUMNS[:10]):
        pos = defects[:, j].astype(bool)
        conditional = {}
        for k in range(7):
            mask = cardinality == k
            if mask.any():
                conditional[str(k)] = {'rows': int(mask.sum()), 'p_defect': float(target.iloc[mask, j].mean()), 'p_quality': float(target.iloc[mask, -1].mean())}
        other = defects.sum(1) - defects[:, j]
        dependencies[name] = {'support': int(pos.sum()), 'quality_when_present': float(target.iloc[pos, -1].mean()), 'quality_when_absent': float(target.iloc[~pos, -1].mean()), 'mean_other_defects_when_present': float(other[pos].mean()), 'cardinality_conditional': conditional}
    cv = StratifiedKFold(3, shuffle=True, random_state=20260907)
    utility = {}
    for group, cols in sorted(families.items()):
        x = numeric[cols].to_numpy(float)
        group_out = {}
        for j, name in enumerate(TARGET_COLUMNS[:10]):
            y = defects[:, j]
            prediction = np.zeros(len(y), float)
            for fit, held in cv.split(x, y):
                model = make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, learning_rate=.05, l2_regularization=1., random_state=42))
                model.fit(x[fit], y[fit])
                prediction[held] = model.predict_proba(x[held])[:, 1]
            group_out[name] = {'auroc': float(roc_auc_score(y, prediction)), 'average_precision': float(average_precision_score(y, prediction))}
        utility[group] = group_out
    quality = {str(k): {'rows': int((cardinality == k).sum()), 'good_rate': float(target.iloc[cardinality == k, -1].mean())} for k in range(7) if (cardinality == k).any()}
    result = {'status': 'completed', 'rows': len(labels), 'feature_count': len(numeric.columns), 'feature_families': {k: len(v) for k, v in families.items()}, 'quality_by_defect_cardinality': quality, 'defect_dependencies': dependencies, 'oof_family_expert_utility': utility, 'protocol': {'cv': '3-fold stratified by each defect, seed20260907', 'model': 'HGB80 leaves15 lr.05 l2=1, fit-only median imputation', 'targets': 'each defect independently; quality excluded', 'metric': 'AUROC/AP on OOF predictions', 'limitations': 'Screening utility is not causal attribution; quality is derived exactly from defects; no threshold or submission tuning.'}, 'source_sha256': {str(LABELS): hashlib.sha256(LABELS.read_bytes()).hexdigest(), str(FEATURES): hashlib.sha256(FEATURES.read_bytes()).hexdigest()}}
    (OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    (OUT / 'README.md').write_text('# Defect experts and quality dependency audit\n\nQuality is excluded from defect experts because it is exactly the zero-defect indicator. Each feature family is evaluated with 3-fold OOF HGB; scores are screening evidence, not causal attribution or a submission result.\n')
    print(json.dumps({'rows': len(labels), 'families': {k: len(v) for k, v in families.items()}, 'quality': quality}, indent=2))

if __name__ == '__main__':
    main()
