"""Independent native-cell acceptance and small numerical replay checks.

These tests never download weights or train the seven producers.  The test
harness may execute visible cells; the delivered notebook may not execute
hidden source code or import the repository.
"""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/stack7_native_colab.ipynb"
PART = ROOT / "notebooks/_stack7_native_parts/neural.py"
TRAINING_PART = ROOT / "notebooks/_stack7_native_parts/neural_training.py"


def source(cell):
    value = cell["source"]
    return "".join(value) if isinstance(value, list) else value


def definition(path, name, namespace=None):
    """Read one actual definition, without importing project entry points."""
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    scope = {"torch": torch, "nn": nn, "np": np, "Image": Image}
    scope.update(namespace or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def native_contract_errors(text, allow_data_input_literal=False):
    errors = []
    tree = ast.parse(text)
    user_path_nodes = set()
    if allow_data_input_literal:
        for statement in tree.body:
            if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and statement.targets[0].id == "DATA_INPUT"
                    and isinstance(statement.value, ast.Constant)
                    and isinstance(statement.value.value, str)):
                user_path_nodes.add(id(statement.value))
    banned_imports = {"src", "scripts", "runpy", "importlib", "base64", "marshal", "types"}
    banned_calls = {"exec", "eval", "__import__", "compile", "import_module",
                    "spec_from_file_location", "module_from_spec", "run_path", "run_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_imports:
                    errors.append("forbidden import: " + alias.name)
        if isinstance(node, ast.ImportFrom):
            metadata_only = node.module == "importlib.metadata" and all(
                alias.name in {"version", "PackageNotFoundError"} for alias in node.names)
            if node.level or ((node.module or "").split(".")[0] in banned_imports and not metadata_only):
                errors.append("forbidden import: " + str(node.module))
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            # nn.Module.eval() changes inference mode; it does not evaluate code.
            model_eval = (name == "eval" and isinstance(node.func, ast.Attribute)
                          and not (isinstance(node.func.value, ast.Name) and node.func.value.id == "builtins"))
            if name in banned_calls and not model_eval:
                errors.append("forbidden call: " + name)
        if isinstance(node, ast.Attribute) and node.attr == "path" and isinstance(node.value, ast.Name) and node.value.id == "sys":
            errors.append("sys.path access")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            local_path = any(prefix in value for prefix in ("/home/lockr/", "/mnt/c/Users/"))
            source_payload = any(prefix in value for prefix in ("PAYLOAD_B64", "stack7_lb1459367_source.zip"))
            if source_payload or (local_path and id(node) not in user_path_nodes):
                errors.append("local project or source payload literal")
            if value.endswith(".py"):
                errors.append("emitted or delegated Python source path")
    return errors


class NativeStaticTests(unittest.TestCase):
    def test_guard_rejects_wrapper_mechanisms_but_allows_raw_archives(self):
        for bad in ("import base64", "from src.model import Model", "import runpy",
                    "exec(source)", "sys.path.insert(0, path)", "p = 'train.py'",
                    "importlib.util.spec_from_file_location('x', p)"):
            self.assertTrue(native_contract_errors(bad), bad)
        self.assertFalse(native_contract_errors("import tarfile\nimport zipfile\narchive='originaldata.tar.gz'"))
        self.assertFalse(native_contract_errors("from importlib.metadata import version, PackageNotFoundError"))
        self.assertFalse(native_contract_errors("model.eval()"))
        custom_input = "DATA_INPUT = '/home/lockr/user-data/original.tar'"
        self.assertTrue(native_contract_errors(custom_input))
        self.assertFalse(native_contract_errors(custom_input, allow_data_input_literal=True))
        for bad in (custom_input + "\nfrom src.model import Model",
                    custom_input + "\nexec(source)",
                    custom_input + "\nother = '/home/lockr/project'",
                    "def f():\n    DATA_INPUT = '/home/lockr/project'",
                    "DATA_INPUT = '/home/lockr/train.py'",
                    "DATA_INPUT = '/home/lockr/stack7_lb1459367_source.zip'"):
            self.assertTrue(native_contract_errors(bad, allow_data_input_literal=True), bad)

    def test_notebook_is_visible_code_with_unique_ids_and_user_execution_preserved(self):
        notebook = json.loads(NOTEBOOK.read_text())
        ids = [c["id"] for c in notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        self.assertGreater(len(code), 15)
        for cell in code:
            text = source(cell)
            compile(text, cell["id"], "exec")
            tags = set(cell.get("metadata", {}).get("tags", []))
            self.assertEqual(native_contract_errors(text, allow_data_input_literal="configuration" in tags), [], cell["id"])
            # The working notebook may contain the user's real execution state.
            # This test never clears outputs or edits their configuration.
            self.assertIsInstance(cell["outputs"], list)
            self.assertTrue(cell["execution_count"] is None or
                            (type(cell["execution_count"]) is int and cell["execution_count"] >= 0))
            self.assertTrue(tags &
                            {"imports", "definitions", "configuration", "execution", "setup"}, cell["id"])

    def test_notebook_neural_definitions_are_the_numerically_tested_source(self):
        notebook = json.loads(NOTEBOOK.read_text())
        actual = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            for node in ast.parse(source(cell)).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    self.assertNotIn(node.name, actual, "definition silently overwritten: " + node.name)
                    actual[node.name] = ast.dump(node)
        for path in (PART, TRAINING_PART):
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    self.assertEqual(actual.get(node.name), ast.dump(node), node.name)

    def test_imports_definitions_and_configuration_in_empty_offline_directory(self):
        # -I removes the checkout from sys.path; CUDA and network downloads are
        # disabled. No setup, raw-data preparation or training cell is selected.
        program = r'''
import json, pathlib, socket
def deny(*args, **kwargs):
    raise AssertionError("definitions/configuration attempted network access")
socket.socket.connect = deny
socket.create_connection = deny
notebook = json.loads(pathlib.Path("notebook.ipynb").read_text())
scope = {"__name__": "__main__"}
selected = []
for cell in notebook["cells"]:
    tags = set(cell.get("metadata", {}).get("tags", []))
    if cell["cell_type"] == "code" and tags & {"imports", "definitions", "configuration"} and not tags & {"execution", "setup"}:
        text = cell["source"]
        if isinstance(text, list): text = "".join(text)
        exec(compile(text, cell["id"], "exec"), scope)
        selected.append(cell["id"])
assert selected, "no cells executed"
for name in ("FrozenViewHead", "MultiViewNet", "train_source", "get_nested_plan"):
    assert callable(scope.get(name)), name
assert len(scope["NEURAL_RECIPES"]) == 5
print(json.dumps({"executed_cells": selected, "status": "PASS"}))
'''
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "notebook.ipynb").write_bytes(NOTEBOOK.read_bytes())
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            env.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-I", "-c", program], cwd=directory,
                                    env=env, text=True, capture_output=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1])["status"], "PASS")


class NativeNumericalReplayTests(unittest.TestCase):
    def test_vit_descriptor_precision_trainable_blocks_and_pool_match_original(self):
        head = definition(ROOT / "src/frozen_view_head.py", "FrozenViewHead")
        for prefix in (0, 1):
            class SmallViT(nn.Module):
                num_features = 8
                num_prefix_tokens = prefix
                def __init__(self):
                    super().__init__()
                    self.project = nn.Linear(3, 8)
                    self.blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(6)])
                    self.norm = nn.LayerNorm(8)
                    self.attn_pool = nn.Linear(8, 8)
                def forward_features(self, images):
                    x = self.project(images.flatten(2).transpose(1, 2))
                    for block in self.blocks:
                        x = block(x)
                    return self.norm(x)
                def forward_head(self, tokens, pre_logits=False):
                    return self.attn_pool(tokens.mean(1))
            fake_timm = types.SimpleNamespace(create_model=lambda *a, **kw: SmallViT())
            original = definition(ROOT / "src/dino_stat_net.py", "DinoStatNet", {
                "timm": fake_timm, "FrozenViewHead": head, "PINNED_REVISIONS": {}})
            native = definition(TRAINING_PART, "NativeDinoStatNet", {
                "timm": fake_timm, "FrozenViewHead": head,
                "NEURAL_RECIPES": {"example": {"backbone": "stub", "image_size": 4}}})
            torch.manual_seed(42)
            first = original(geometry_dim=7, pretrained=False, backbone="stub").eval()
            torch.manual_seed(42)
            second = native(geometry_dim=7, source="example").eval()
            self.assert_state_exact(first, second)
            self.assertEqual({n for n, p in first.named_parameters() if p.requires_grad},
                             {n for n, p in second.named_parameters() if p.requires_grad})
            self.assertFalse(any(p.requires_grad for p in second.backbone.attn_pool.parameters()))
            images, geometry = torch.randn(2, 6, 3, 2, 2), torch.randn(2, 7)
            with torch.inference_mode():
                torch.testing.assert_close(first(images, geometry), second(images, geometry), rtol=0, atol=0)

    def test_accumulation_tail_divisors_match_original_refit(self):
        original = definition(ROOT / "scripts/refit_seven_gpu_producer.py", "validated_accumulation_divisor")
        native = definition(TRAINING_PART, "native_accumulation_divisor")
        for kind in ("convnext", "partial_vit"):
            for steps in (1, 2, 3, 5, 8):
                for accumulation in (1, 2, 3):
                    for step in range(steps):
                        self.assertEqual(native(kind, step, steps, accumulation),
                                         original(kind, step, steps, accumulation))
        # This difference is intentional, and would be lost by normalizing all
        # short accumulation windows or switching to sample-weighted BCE.
        self.assertEqual(native("convnext", 4, 5, 2), 2)
        self.assertEqual(native("partial_vit", 4, 5, 2), 1)
        node = next(n for n in ast.parse(TRAINING_PART.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "native_train_image_epochs")
        self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and
                            n.func.id == "native_accumulation_divisor" for n in ast.walk(node)))

    def test_geometry_fit_statistics_match_original_and_ignore_prediction_values(self):
        original_cleaner = definition(ROOT / "src/tabular_pipeline.py", "FeatureCleaner", {"pd": pd})
        native_cleaner = definition(ROOT / "notebooks/_stack7_native_parts/preprocessing.py",
                                    "stack7_native_FeatureCleaner", {"pd": pd})
        original = definition(ROOT / "scripts/refit_seven_gpu_producer.py", "fit_geometry_frame",
                              {"pd": pd, "FeatureCleaner": original_cleaner, "ids_hash": lambda ids: "unused"})
        frame = pd.DataFrame({"vary": [0., 3., 9., 999.], "missing": [1., np.nan, 8., np.inf],
                              "duplicate": [0., 3., 9., 999.], "constant": [7., 7., 7., -100.]},
                             index=["a", "b", "c", "x"])
        for kind in ("raw87_zero_fill", "all_cleaned_fit_only"):
            native = definition(TRAINING_PART, "native_geometry_for_fit", {
                "pd": pd, "NEURAL_RECIPES": {"example": {"geometry": kind}},
                "NativeFeatureCleaner": native_cleaner, "stack7_native_FeatureCleaner": native_cleaner})
            tables = {"train": frame.iloc[:3], "test": frame.iloc[3:],
                      "raw_train": frame.iloc[:3], "raw_test": frame.iloc[3:]}
            expected, expected_state = original(frame, ["c", "a", "b"], ["x"], kind)
            actual, state = native(tables, "example", ["c", "a", "b"], ["x"])
            np.testing.assert_array_equal(actual, expected)
            for key in ("mean", "std", "median", "columns", "dropped"):
                if isinstance(state[key], np.ndarray):
                    np.testing.assert_array_equal(state[key], expected_state[key])
                else:
                    self.assertEqual(state[key], expected_state[key])
            tables["test"] = tables["raw_test"] = frame.iloc[3:] * -137
            changed, changed_state = native(tables, "example", ["c", "a", "b"], ["x"])
            np.testing.assert_array_equal(actual[:3], changed[:3])
            np.testing.assert_array_equal(state["mean"], changed_state["mean"])
            with self.assertRaisesRegex(ValueError, "overlap"):
                native(tables, "example", ["a", "b"], ["a"])

    def test_inference_matches_original_fp32_logit_tta(self):
        constants = {"IMAGENET_MEAN": (.485, .456, .406), "IMAGENET_STD": (.229, .224, .225)}
        flip = definition(ROOT / "src/data.py", "flip_normalized_normal_maps",
                          {**constants, "validate_mode": lambda mode: None})
        original = definition(ROOT / "scripts/train.py", "infer", {"flip_normalized_normal_maps": flip})
        native = definition(TRAINING_PART, "native_image_inference",
                            {**constants, "NEURAL_RECIPES": {"example": {"tta": "legacy"}}})
        class Model(nn.Module):
            def forward(self, images, geometry):
                assert images.dtype == torch.float32
                assert torch.is_inference_mode_enabled()
                return images[:, 0, 0, 0, 0, None] * torch.linspace(-2, 3, 11)[None, :] + geometry
        batches = [{"images": torch.linspace(-2, 4, 2*6*3*2*2).reshape(2, 6, 3, 2, 2),
                    "geometry": torch.ones(2, 11) * .3}]
        expected = original(Model(), batches, torch.device("cpu"), tta=True)
        with mock.patch.object(torch.Tensor, "cuda", lambda self, *a, **kw: self):
            actual = native(Model(), batches, "example")
        np.testing.assert_array_equal(actual, expected)
        inference_node = next(n for n in ast.parse(TRAINING_PART.read_text()).body
                              if isinstance(n, ast.FunctionDef) and n.name == "native_image_inference")
        self.assertFalse(any(isinstance(n, ast.Attribute) and n.attr == "autocast"
                             for n in ast.walk(inference_node)))

    def test_five_neural_recipes_match_measured_full_refit(self):
        tree = ast.parse(PART.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.Assign) and
                    any(isinstance(t, ast.Name) and t.id == "NEURAL_RECIPES" for t in n.targets))
        native = ast.literal_eval(node.value)
        original = json.loads((ROOT / "experiments/ensembles/reports/20260909_stack7_full_refit_r01/gpu_recipes.json").read_text())["recipes"]
        self.assertEqual(set(native), set(original))
        for name, recipe in original.items():
            expected = {key: value for key, value in recipe.items() if key not in {"pretrained_path", "cache"}}
            self.assertEqual(native[name], expected, name)

    def assert_state_exact(self, first, second):
        self.assertEqual(list(first.state_dict()), list(second.state_dict()))
        for key in first.state_dict():
            torch.testing.assert_close(first.state_dict()[key], second.state_dict()[key], rtol=0, atol=0)

    def test_frozen_head_seed42_initialization_and_forward_match_original(self):
        original = definition(ROOT / "src/frozen_view_head.py", "FrozenViewHead")
        native = definition(PART, "FrozenViewHead")
        torch.manual_seed(42)
        first = original(image_dim=12, geometry_dim=7, width=16).eval()
        torch.manual_seed(42)
        second = native(image_dim=12, geometry_dim=7, width=16).eval()
        self.assert_state_exact(first, second)
        views, geometry = torch.randn(3, 6, 12), torch.randn(3, 7)
        with torch.inference_mode():
            torch.testing.assert_close(first(views, geometry), second(views, geometry), rtol=0, atol=0)

    def test_conv_head_seed42_initialization_and_forward_match_original(self):
        class SmallBackbone(nn.Module):
            num_features = 16
            def __init__(self):
                super().__init__()
                self.projection = nn.Conv2d(3, self.num_features, 1)
            def forward(self, images):
                return self.projection(images).mean((2, 3))
        # The backbone is deliberately tiny: this verifies the actual pooling,
        # initialization order and head, not pretrained ConvNeXt equivalence.
        fake_timm = types.SimpleNamespace(create_model=lambda *a, **kw: SmallBackbone())
        original = definition(ROOT / "src/model.py", "MultiViewNet", {"timm": fake_timm})
        native = definition(PART, "MultiViewNet", {"timm": fake_timm})
        torch.manual_seed(42)
        first = original(geometry_dim=7, n_targets=11, pretrained=False).eval()
        torch.manual_seed(42)
        second = native(geometry_dim=7, n_targets=11, pretrained=False).eval()
        self.assert_state_exact(first, second)
        images, geometry = torch.randn(3, 6, 3, 5, 5), torch.randn(3, 7)
        with torch.inference_mode():
            torch.testing.assert_close(first(images, geometry), second(images, geometry), rtol=0, atol=0)

    def test_legacy_flip_and_six_view_order_match_original(self):
        original = definition(ROOT / "src/data.py", "RandomNormalMapHorizontalFlip")
        native = definition(PART, "RandomNormalMapHorizontalFlip")
        image = torch.full((3, 5, 7), 255, dtype=torch.uint8)
        image[:, 2:4, 1:3] = torch.tensor([30, 100, 220], dtype=torch.uint8)[:, None, None]
        for seed in (0, 1, 42):
            torch.manual_seed(seed)
            expected = original()(image)
            torch.manual_seed(seed)
            torch.testing.assert_close(native()(image), expected, rtol=0, atol=0)
        split_original = definition(ROOT / "src/data.py", "split_six_views")
        split_native = definition(PART, "split_six_views")
        for width, height in ((23, 15), (15, 23), (42, 7), (7, 42)):
            sheet = Image.fromarray(np.arange(width * height * 3, dtype=np.uint8).reshape(height, width, 3))
            for a, b in zip(split_original(sheet), split_native(sheet)):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


if __name__ == "__main__":
    unittest.main()
