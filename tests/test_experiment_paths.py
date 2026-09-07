from pathlib import Path

from scripts.experiment_paths import LEGACY_MODEL_ROOTS, model_default, model_path


def test_legacy_model_aliases_resolve_to_real_relative_paths():
    root = Path(__file__).resolve().parents[1]
    retirement = __import__("json").loads((root / "experiments/root_alias_retirement.json").read_text())
    aliases = {entry["old"]: entry["new"] for entry in retirement["aliases"]
               if entry["old"].startswith("models")}
    assert aliases == LEGACY_MODEL_ROOTS
    assert all((root / target).exists() for target in LEGACY_MODEL_ROOTS.values())
    assert model_path("models/folds.csv") == Path("experiments/baseline_and_other/models/models/folds.csv")
    assert model_path("models_dinov2_finetune/fold_0.pt") == Path("experiments/dino/models/models_dinov2_finetune/fold_0.pt")
    assert model_default("models_stat_v1") == "experiments/tabular/models/models_stat_v1"


def test_real_new_and_unknown_paths_are_not_rewritten():
    path = "experiments/siglip/models/20260907_example"
    assert model_path(path) == Path(path)
    assert model_path("models_new_experiment") == Path("models_new_experiment")
