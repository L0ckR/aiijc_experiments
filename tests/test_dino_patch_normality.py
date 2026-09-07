import numpy as np

from src.dino_patch_normality import FEATURE_NAMES, summarize_distances


def test_empty_views_and_background_do_not_create_anomaly():
    occupancy = np.zeros((6, 4, 4), np.float32)
    occupancy[0, 1:3, 1:3] = 1
    distance = np.full_like(occupancy, .9)
    distance[0, 1:3, 1:3] = .1
    values = summarize_distances(distance, occupancy, np.array([.8, .7]), 50)
    assert np.isfinite(values).all()
    assert np.isclose(values[FEATURE_NAMES.index("view0_distance_mean")], .1)
    assert values[FEATURE_NAMES.index("view0_fraction_above_020")] == 0
    assert values[FEATURE_NAMES.index("view1_valid_fraction")] == 0
    assert values[FEATURE_NAMES.index("view1_distance_mean")] == 0


def test_spatially_connected_evidence_survives_pooling():
    occupancy = np.ones((6, 4, 4), np.float32)
    first = np.zeros_like(occupancy)
    first[0, 0, :] = .5
    second = np.zeros_like(occupancy)
    second[0, ::2, ::2] = .5
    a = summarize_distances(first, occupancy, np.array([.8, .7]), 50)
    b = summarize_distances(second, occupancy, np.array([.8, .7]), 50)
    mean = FEATURE_NAMES.index("view0_distance_mean")
    component = FEATURE_NAMES.index("view0_largest_component_above_020")
    assert a[mean] == b[mean]
    assert a[component] > b[component]
