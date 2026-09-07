"""Build an explicit-file competition bundle; raw organizer data are downloaded separately."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    patterns = ["src/*.py", "scripts/*.py", "tests/*.py", "notebooks/*.ipynb",
                "requirements*.txt", "README.md", "presentation.pdf", "reports/*.json", "reports/*.md", "reports/*.csv",
                "reports/validation_failures.png",
                "models/*.json", "models/fold_*.pt", "models/catboost/fold_*/*.cbm",
                "models/test_image_probabilities.csv", "models/test_geometry_probabilities.csv",
                "models_runA/fold_*.pt", "models_runA/calibration.json", "models_runA/test_image_probabilities.csv",
                "models_runB/fold_*.pt", "models_runB/calibration.json", "models_runB/test_image_probabilities.csv",
                "data/AIC_data/*features.csv", "data/AIC_data/train.csv",
                "archive/submissions_2026-09-05/submission_runB_per_class_platform.csv",
                "outputs/fp32_replay/ensemble.json", "outputs/fp32_replay/submission.csv",
                "outputs/fp32_replay/models/test_image_probabilities.csv",
                "outputs/fp32_replay/models/test_geometry_probabilities.csv",
                "outputs/fp32_replay/models_runA/test_image_probabilities.csv",
                "outputs/fp32_replay/models_runB/test_image_probabilities.csv"]
    paths = sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()})
    hashes = {}
    for path in paths:
        with path.open("rb") as source:
            hashes[str(path.relative_to(ROOT))] = hashlib.file_digest(source, "sha256").hexdigest()
    output = ROOT / "dist/ai_challenge_solution.tar"
    output.parent.mkdir(exist_ok=True)
    with tarfile.open(output, "w") as archive:
        for path in paths:
            archive.add(path, arcname=f"ai_challenge_solution/{path.relative_to(ROOT)}", recursive=False)
        manifest = json.dumps({"sha256": hashes}, indent=2).encode()
        info = tarfile.TarInfo("ai_challenge_solution/bundle_manifest.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    print(f"Packaged {len(paths)} files, {output.stat().st_size:,} bytes: {output}")


if __name__ == "__main__":
    main()
