import numpy as np

from scripts.screen_supervised_pls_catboost import metric_weighted_targets, reduce_features


def test_metric_weighted_targets_reserves_half_weight_for_quality():
    y = np.zeros((24, 11), dtype=np.float64)
    for column in range(11):
        y[:, column] = (np.arange(24) + column) % 3 == 0
    transformed, weights = metric_weighted_targets(y)
    assert transformed.shape == y.shape
    assert np.isclose(weights[:-1].sum(), 0.5)
    assert np.isclose(weights[-1], 0.5)


def test_pls_reducer_does_not_fit_on_held_rows():
    # The production helper expects eleven challenge targets.
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 14))
    y = np.zeros((24, 11), dtype=np.float64)
    for column in range(11):
        y[:, column] = (np.arange(24) + column) % 3 == 0
    first, _, _ = reduce_features(x, y, 24, "pls", 4)
    changed = x.copy()
    changed[24:] += 1000 * rng.normal(size=changed[24:].shape)
    second, _, _ = reduce_features(changed, y, 24, "pls", 4)
    np.testing.assert_allclose(first[:24], second[:24], atol=1e-6)


def test_mlp_reducer_does_not_fit_on_held_rows():
    rng = np.random.default_rng(43)
    x = rng.normal(size=(40, 14))
    y = np.zeros((24, 11), dtype=np.float64)
    for column in range(11):
        y[:, column] = (np.arange(24) + column) % 3 == 0
    settings = {"device": "cpu", "epochs": 2, "dropout": 0.0, "seed": 42}
    first, _, _ = reduce_features(x, y, 24, "mlp", 4, settings)
    changed = x.copy()
    changed[24:] += 1000 * rng.normal(size=changed[24:].shape)
    second, _, _ = reduce_features(changed, y, 24, "mlp", 4, settings)
    np.testing.assert_allclose(first[:24], second[:24], atol=1e-6)
