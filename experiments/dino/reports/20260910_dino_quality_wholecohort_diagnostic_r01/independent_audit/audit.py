"""Independent replay of the fixed 2^4 whole-cohort quality diagnostic."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
RUN = ROOT / "experiments/dino/reports/20260910_dino_quality_wholecohort_diagnostic_r01"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quality_binary(qp, dp, recipe, threshold):
    if recipe["rule"] == "product":
        no_defect = np.prod(1.0 - dp, axis=1)
    elif recipe["rule"] == "max":
        no_defect = 1.0 - np.max(dp, axis=1)
    else:
        raise AssertionError(recipe["rule"])
    adjusted = recipe["alpha"] * qp + (1.0 - recipe["alpha"]) * no_defect
    return (adjusted >= threshold).astype(np.int8)


def main():
    cfg = json.loads((RUN / "config.json").read_text())
    primary = json.loads((RUN / "output/results.json").read_text())
    assert digest(RUN / "output/results.json") == "9a6403c1acaf44b7b7bddea66c283765426b431e54008860d41089287f22bff8"
    for rel, expected in cfg["input_sha256"].items():
        assert digest(ROOT / rel) == expected, rel

    parent = json.loads((ROOT / cfg["parent_config"]).read_text())
    labels = pd.read_csv(ROOT / parent["labels"], dtype={"item_id": str}).set_index("item_id")
    assert labels.index.is_unique
    target = "OUTPUT:quality"
    replay = []
    endpoint_exact = {}
    for seed in (42, 43):
        depths = {}
        for depth in (4, 12):
            pp = ROOT / parent["predictions"] / f"depth{depth}_seed{seed}_predictions.npz"
            rp = ROOT / parent["calibrations"] / f"depth{depth}_seed{seed}_calibration.json"
            with np.load(pp, allow_pickle=False) as z:
                ids = z["item_id"].astype(str)
                p = z["probability"].astype(np.float64)
                saved = z["prediction"][:, -1].astype(np.int8)
            recipe = json.loads(rp.read_text())["quality"]
            assert ids.shape == (5890,) and len(set(ids)) == 5890
            assert p.shape == (5890, 11) and np.isfinite(p).all()
            direct = quality_binary(p[:, -1], p[:, :10], recipe, recipe["threshold"])
            endpoint_exact[f"seed{seed}_depth{depth}"] = bool(np.array_equal(direct, saved))
            assert endpoint_exact[f"seed{seed}_depth{depth}"]
            depths[depth] = (ids, p, saved, recipe)
        assert np.array_equal(depths[4][0], depths[12][0])
        ids = depths[4][0]
        y = labels.loc[ids, target].to_numpy(dtype=np.int8)
        assert int(y.sum()) == 901 and int((1-y).sum()) == 4989
        for bits in itertools.product((0, 1), repeat=4):
            q, d, r, t = bits
            qdepth, ddepth, rdepth, tdepth = (4 if x == 0 else 12 for x in bits)
            b = quality_binary(depths[qdepth][1][:, -1], depths[ddepth][1][:, :10],
                               depths[rdepth][3], depths[tdepth][3]["threshold"])
            tp = int(((y == 1) & (b == 1)).sum())
            fp = int(((y == 0) & (b == 1)).sum())
            fn = int(((y == 1) & (b == 0)).sum())
            tn = int(((y == 0) & (b == 0)).sum())
            replay.append({"seed": seed, "combination": "".join(map(str, bits)),
                           "tp": tp, "fp": fp, "fn": fn, "tn": tn})

    expected = {(x["seed"], x["combination"]): {k: x[k] for k in ("tp", "fp", "fn", "tn")}
                for x in primary["records"]}
    assert len(expected) == 32 and all(expected[(x["seed"], x["combination"])] ==
                                            {k: x[k] for k in ("tp", "fp", "fn", "tn")}
                                            for x in replay)
    lookup = {(x["seed"], x["combination"]): x for x in replay}
    contrasts = {}
    for seed in (42, 43):
        def delta(a, b):
            return {k: lookup[(seed, a)][k] - lookup[(seed, b)][k] for k in ("tp", "fp", "fn", "tn")}
        contrasts[str(seed)] = {"0001_minus_0000": delta("0001", "0000"),
                                "1110_minus_1111": delta("1110", "1111"),
                                "1100_minus_0000": delta("1100", "0000")}
    output = {"status": "passed", "primary_results_sha256": digest(RUN / "output/results.json"),
              "input_hashes_exact": True, "rows": 5890, "quality_positive": 901,
              "quality_negative": 4989, "records_replayed": 32,
              "all16_exact_per_seed": True, "saved_endpoint_binaries_exact": endpoint_exact,
              "factor_order": ["raw_quality", "raw_defects10", "alpha_rule", "quality_threshold"],
              "bit_semantics": "0 selects depth4; 1 selects depth12",
              "contrasts": contrasts,
              "interpretation": "Fixed algebraic diagnostic on reused labels; no fitting, selection, candidate score, or causal estimate."}
    (RUN / "independent_audit/results.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
