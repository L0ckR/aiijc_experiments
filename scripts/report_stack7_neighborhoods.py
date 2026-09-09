"""Render the completed neighborhood audit without optional Markdown packages."""
import argparse
import hashlib
import json
from pathlib import Path


def table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    path = args.output / "results.json"
    result = json.loads(path.read_text())
    report = args.output / "REPORT.md"
    if report.exists():
        raise FileExistsError(report)
    summary = [x for x in result["quality_strata"] if x["outer_fold"] == -1]
    text = "# Cross-fold visual neighborhoods of stack7 errors\n\n"
    text += "Frozen per-view SigLIP and DINO vectors were normalized, averaged, normalized per encoder and equally concatenated. Each object's ten neighbors exclude its original outer fold. No model was fitted.\n\n"
    text += table(summary, ["group", "rows", "good_rows", "quality_fp", "quality_fn", "false_good_rate_among_bad", "missed_good_rate_among_good"]) + "\n\n"
    text += "The strata use true labels for description and have sharply different good/bad prevalence. Their raw error rates must not be interpreted as causal effects, deployable rules or annotation-noise estimates.\n\n"
    text += table(result["target_statistics"], ["target", "positive_rows", "nearest_label_disagreement", "neighbor_label_frequency_auroc", "neighbor_label_frequency_ap"]) + "\n\n"
    text += table(result["high_similarity_pairs"], ["minimum_similarity", "directed_rows", "different_quality_rows", "different_any_label_rows"]) + "\n\n"
    text += "Mean-descriptor similarity is not identity of images or meshes. Even an almost identical descriptor with conflicting labels can arise from pooling away local information. Selected raw render pairs need direct inspection.\n\n"
    text += "Computation completed in %.2f seconds. The initial script saved all primary JSON/CSV/NPZ results before Markdown rendering failed because optional tabulate was absent. This script only renders those saved results; no metrics or neighborhoods were recomputed.\n" % result["seconds"]
    report.write_text(text)
    history = {"status": "completed", "initial_process_exit_code": 1,
               "initial_failure": "Optional tabulate missing during Markdown rendering, after primary results were saved.",
               "recovery": "Report-only renderer; no model fits or numerical recomputation.",
               "primary_result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
               "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / "REPORT_RECOVERY.json").write_text(json.dumps(history, indent=2) + "\n")
    print(json.dumps(history))


if __name__ == "__main__":
    main()
