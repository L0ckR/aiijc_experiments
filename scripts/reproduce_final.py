"""Rebuild the candidate from checkpoints or verify packaged raw probabilities."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true", help="Only verify the saved-probability export; not full inference")
    parser.add_argument("--data", default="data/AIC_data")
    args = parser.parse_args()
    config_path = ROOT / "outputs/fp32_replay/ensemble.json"
    def run(*arguments):
        subprocess.run([sys.executable, *arguments], cwd=ROOT, check=True)
    if not args.cached:
        # Keep packaged caches intact even if inference or reference comparison fails.
        replay = ROOT / "outputs/final_replay"
        replay.mkdir(parents=True, exist_ok=False)
        for directory in ["models", "models_runA", "models_runB"]:
            command = ["scripts/predict.py", "--data", args.data, "--models", directory,
                       "--out", f"outputs/reproduced_{directory}.csv",
                       "--probabilities-out", f"outputs/reproduced_{directory}_probabilities.csv",
                       "--raw-probabilities-dir", str(replay / directory),
                       "--batch-size", "4", "--workers", "2", "--disable-tf32"]
            if directory != "models":
                command.append("--image-only")
            run(*command)
        config = json.loads(config_path.read_text())
        config["test_sources"] = [str(replay / directory / filename) for directory, filename in [
            ("models", "test_image_probabilities.csv"),
            ("models_runA", "test_image_probabilities.csv"),
            ("models", "test_geometry_probabilities.csv"),
            ("models_runB", "test_image_probabilities.csv"),
        ]]
        config_path = replay / "ensemble.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    run("scripts/predict_runB_blend.py", "--config", str(config_path),
        "--out", "outputs/submission_reproduced.csv")
    if not args.cached:
        run("scripts/validate_submission.py", "outputs/submission_reproduced.csv", "--data", args.data)
    reference = ROOT / "outputs/fp32_replay/submission.csv"
    produced = ROOT / "outputs/submission_reproduced.csv"
    if produced.read_bytes() != reference.read_bytes():
        raise RuntimeError("Predictions differ from the packaged reference; investigate before submitting.")
    print("Identical reference CSV:", hashlib.sha256(produced.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
