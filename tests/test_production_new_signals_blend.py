import inspect
import numpy as np

from scripts.production_new_signals_blend import block_raw, choose_inner, make_crossfit_baseline, predict_changed


def test_block_raw_fixed_formula():
    base_q = np.full((3, 11), 0.2)
    base_d = np.full((3, 10), 0.3)
    expert = np.full((3, 11), 0.8)
    q, d = block_raw(base_q, base_d, expert, expert, 0.1, 0.05)
    np.testing.assert_allclose(q, 0.9 * base_q + 0.1 * expert)
    np.testing.assert_allclose(d, 0.95 * base_d + 0.05 * expert[:, :10])


def test_changed_blocks_freeze_unselected_outputs():
    q = np.array([[0.8] * 10 + [0.9], [0.2] * 11])
    d = q[:, :10]
    recipe = {"quality_alpha": 1.0, "quality_rule": "max", "quality_threshold": 0.5,
              "defect_thresholds": [0.5] * 10}
    reference = np.array([[0] * 11, [1] * 11], dtype=np.int8)
    quality_only = predict_changed(q, d, recipe, reference, True, False)
    defect_only = predict_changed(q, d, recipe, reference, False, True)
    assert np.array_equal(quality_only[:, :10], reference[:, :10])
    assert np.array_equal(defect_only[:, 10], reference[:, 10])


def test_inner_baseline_has_no_external_reference_and_excludes_held_rows():
    assert "reference" not in inspect.signature(choose_inner).parameters
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=(18, 11), dtype=np.int8)
    q = rng.uniform(0.1, 0.9, size=(18, 11))
    d = rng.uniform(0.1, 0.9, size=(18, 10))
    splits = [(np.r_[0:6, 12:18], np.arange(6, 12)),
              (np.arange(6, 18), np.arange(0, 6)),
              (np.arange(0, 12), np.arange(12, 18))]
    _, records = make_crossfit_baseline(y, q, d, splits, np.arange(18).astype(str))
    held = []
    for record in records:
        assert set(record["fit_ids"]).isdisjoint(record["held_ids"])
        held.extend(record["held_ids"])
    assert sorted(held, key=int) == [str(i) for i in range(18)]
