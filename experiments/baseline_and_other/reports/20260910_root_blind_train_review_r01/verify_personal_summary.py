"""Recompute root summary and preserve the pre-unblind evidence."""
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    freeze = json.loads((RUN / "PRE_UNBLIND_FREEZE.json").read_text())
    for name, expected in freeze["hashes"].items():
        assert sha(RUN / name) == expected, name
    p = RUN / "control_comparison/cases.json"
    cases = json.loads(p.read_text())["cases"]
    expected = json.loads((RUN / "personal_summary.json").read_text())
    assert len(cases) == len({c["item_id"] for c in cases}) == 24
    assert expected["source_sha256"] == sha(p)
    for method in ["manual_labels", "stack7_oof_binary"]:
        for target in cases[0]["original_labels"]:
            counts = {name: sum(c["original_labels"][target] == true and
                               c[method][target] == pred for c in cases)
                      for name, true, pred in [("tp", 1, 1), ("fp", 0, 1),
                                               ("fn", 1, 0), ("tn", 0, 0),
                                               ("unknown_positive", 1, None),
                                               ("unknown_negative", 0, None)]}
            assert sum(counts.values()) == 24
            assert counts == expected["confusions"][method][target]
    assert expected["full11_exact_objects"] == sum(c["original_labels"] == c["manual_labels"] for c in cases)
    changes = []
    for c in cases:
        q = int(not any(v for k, v in c["stack7_oof_binary"].items() if k != "quality"))
        if q != c["stack7_oof_binary"]["quality"]:
            changes.append({"review_id": c["review_id"], "original_quality": c["original_labels"]["quality"],
                            "stack7_quality": c["stack7_oof_binary"]["quality"],
                            "quality_from_binary_defects": q,
                            "effect": "fix" if q == c["original_labels"]["quality"] else "break"})
    assert expected["stack_binary_quality_consistency"] == {
        "inconsistent_count": len(changes), "forcing_rule_fixes": sum(c["effect"] == "fix" for c in changes),
        "forcing_rule_breaks": sum(c["effect"] == "break" for c in changes), "cases": changes}
    record = {"status": "passed", "frozen_primary_files_unchanged": len(freeze["hashes"]),
              "all_confusions_exact": True, "quality_logic_counterfactual_exact": True,
              "code_sha256": sha(Path(__file__)), "summary_sha256": sha(RUN / "personal_summary.json")}
    with (RUN / "PERSONAL_SUMMARY_VERIFICATION.json").open("x") as out:
        json.dump(record, out, indent=2)
        out.write("\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
