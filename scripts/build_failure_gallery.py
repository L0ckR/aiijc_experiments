"""Render labeled OOF mistakes; never infer hidden test labels."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scripts.evaluate_image_candidate import calibration_splits, load_predictions
from src.config import TARGET_COLUMNS
from src.data import split_six_views
from src.metrics import enforce_quality_consistency, optimize_thresholds
from src.paths import build_file_index, resolve_split_dir


def select_errors(truth, probabilities, thresholds):
    predicted = probabilities >= thresholds
    categories = [('quality false positive', True, 1), ('quality false negative', True, 0),
                  ('defect false positive', False, 1), ('defect false negative', False, 0)]
    selected = []
    for title, quality, prediction in categories:
        mask = (predicted != truth) & (predicted == prediction)
        if quality:
            mask[:, :-1] = False
        else:
            mask[:, -1] = False
        if not mask.any():
            continue
        margins = np.where(mask, np.abs(probabilities - thresholds), -np.inf)
        i, j = np.unravel_index(np.argmax(margins), margins.shape)
        selected.append((title, int(i), int(j)))
    return selected


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / 'data/AIC_data'
    labels = pd.read_csv(data / 'train.csv', dtype={'item_id': str}).set_index('item_id')
    config = json.loads((root / 'models/ensemble_runB_per_class.json').read_text())
    folds = pd.read_csv(root / 'models/folds.csv', dtype={'item_id': str}).set_index('item_id').loc[labels.index, 'fold'].to_numpy()
    weights = np.asarray(config['weights'])
    raw = sum(load_predictions(root / path, labels.index) * weights[:, i] for i, path in enumerate(config['sources']))
    probabilities = enforce_quality_consistency(raw, config['quality_alpha'], config['quality_rule'])
    y = labels[TARGET_COLUMNS].to_numpy()
    thresholds = np.empty_like(probabilities)
    for fit, valid in calibration_splits(y, folds):
        thresholds[valid] = optimize_thresholds(y[fit], probabilities[fit])
    selected = select_errors(y, probabilities, thresholds)
    if not selected:
        raise RuntimeError('No observed mistakes to render')
    image_index = build_file_index(resolve_split_dir(data, 'train'), '.png')
    records = []
    fig, axes = plt.subplots(len(selected), 6, figsize=(16, 3.5 * len(selected)), squeeze=False)
    for (title, i, j), row_axes in zip(selected, axes):
        item = labels.index[i]
        with Image.open(image_index[item]) as image:
            views = split_six_views(image.convert('RGB'))
        for view, ax in zip(views, row_axes):
            ax.imshow(view)
            ax.axis('off')
        label = TARGET_COLUMNS[j].removeprefix('OUTPUT:')
        row_axes[0].set_title(f'{title}\n{label}: truth={y[i,j]}, pred={int(probabilities[i,j] >= thresholds[i,j])}', fontsize=9)
        row_axes[2].set_title(f'p={probabilities[i,j]:.4f}, threshold={thresholds[i,j]:.4f}\n{item}', fontsize=9)
        records.append({'case': title, 'item_id': item, 'fold': int(folds[i]), 'label': label,
                        'truth': int(y[i,j]), 'prediction': int(probabilities[i,j] >= thresholds[i,j]),
                        'probability': float(probabilities[i,j]), 'threshold': float(thresholds[i,j]),
                        'selection': 'largest probability-threshold margin within error category'})
    fig.suptitle('Observed validation errors — organizer labels, not test labels', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .97))
    out = root / 'reports'
    out.mkdir(exist_ok=True)
    fig.savefig(out / 'validation_failures.png', dpi=130)
    plt.close(fig)
    pd.DataFrame(records).to_csv(out / 'validation_failures.csv', index=False)
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
