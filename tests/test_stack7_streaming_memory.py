"""Parity and bounded-allocation checks for the notebook descriptor Dataset."""
from __future__ import annotations

import ast
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/_stack7_native_parts/neural_training.py"


def load_dataset_class():
    tree = ast.parse(SOURCE.read_text())
    node = next(x for x in tree.body if isinstance(x, ast.ClassDef)
                and x.name == "NativeFrozenDescriptorDataset")
    namespace = {"np": np, "torch": torch, "Dataset": Dataset}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["NativeFrozenDescriptorDataset"]


def current_rss_bytes():
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * 4096


def rss_worker(path, rows, feature_dim, connection):
    cls = load_dataset_class()
    ids = [f"id{i:06d}" for i in range(rows)]
    geometry = np.zeros((rows, 9), np.float32)
    labels = np.zeros((rows, 11), np.float32)
    before = current_rss_bytes()
    dataset = cls({"path": path, "ids": ids}, geometry, labels, ids)
    sample = dataset[rows - 1]
    after = current_rss_bytes()
    connection.send({"delta": after - before, "sample_bytes": sum(x.numpy().nbytes for x in sample),
                     "feature_dim": dataset.feature_dim})
    connection.close()


class TinyHead(torch.nn.Module):
    def __init__(self, descriptor_dim, geometry_dim):
        super().__init__()
        self.linear = torch.nn.Linear(descriptor_dim + geometry_dim, 11)

    def forward(self, views, geometry):
        return self.linear(torch.cat([views.mean(1), geometry], 1))


class StreamingDescriptorTests(unittest.TestCase):
    def test_batches_and_optimizer_update_match_materialized_dataset(self):
        cls = load_dataset_class()
        rng = np.random.default_rng(17)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "descriptor.npy"
            cache = rng.normal(size=(97, 6, 13)).astype(np.float16)
            np.save(path, cache)
            ids = [f"id{i:03d}" for i in range(97)]
            fit_ids = [ids[i] for i in rng.permutation(97)[:83]]
            positions = {item: i for i, item in enumerate(ids)}
            geometry = rng.normal(size=(83, 5)).astype(np.float32)
            labels = (rng.random((83, 11)) < .3).astype(np.float32)
            materialized = np.array(np.load(path, mmap_mode="r")[
                [positions[item] for item in fit_ids]], dtype=np.float32)
            old = TensorDataset(torch.from_numpy(materialized), torch.from_numpy(geometry),
                                torch.from_numpy(labels))
            new = cls({"path": str(path), "ids": ids}, geometry, labels, fit_ids)
            old_loader = DataLoader(old, batch_size=64, shuffle=True,
                                    generator=torch.Generator().manual_seed(42), num_workers=0)
            new_loader = DataLoader(new, batch_size=64, shuffle=True,
                                    generator=torch.Generator().manual_seed(42), num_workers=0)
            old_batches, new_batches = list(old_loader), list(new_loader)
            self.assertEqual(len(old_batches), 2)
            for left, right in zip(old_batches, new_batches):
                for a, b in zip(left, right):
                    self.assertTrue(torch.equal(a, b))
                    self.assertEqual(a.dtype, torch.float32)

            torch.manual_seed(8)
            model_old = TinyHead(13, 5)
            model_new = TinyHead(13, 5)
            model_new.load_state_dict(model_old.state_dict())
            opt_old = torch.optim.AdamW(model_old.parameters(), lr=5e-4, weight_decay=.01)
            opt_new = torch.optim.AdamW(model_new.parameters(), lr=5e-4, weight_decay=.01)
            loss_fn = torch.nn.BCEWithLogitsLoss()
            for model, optimizer, batches in ((model_old, opt_old, old_batches),
                                               (model_new, opt_new, new_batches)):
                for views, geo, target in batches:
                    optimizer.zero_grad(set_to_none=True)
                    loss_fn(model(views, geo), target).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                    optimizer.step()
            for key in model_old.state_dict():
                self.assertTrue(torch.equal(model_old.state_dict()[key], model_new.state_dict()[key]))
            self.assertEqual(opt_old.state_dict()["param_groups"], opt_new.state_dict()["param_groups"])
            for p_old, p_new in zip(model_old.parameters(), model_new.parameters()):
                for key in opt_old.state[p_old]:
                    left, right = opt_old.state[p_old][key], opt_new.state[p_new][key]
                    self.assertTrue(torch.equal(left, right) if torch.is_tensor(left) else left == right)

    def test_descriptor_resident_allocation_is_bounded_as_row_count_grows(self):
        ctx = mp.get_context("spawn")
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for rows in (128, 50_000):
                path = Path(tmp) / f"cache_{rows}.npy"
                cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16,
                                                  shape=(rows, 6, 64))
                cache[0] = 1; cache[-1] = 2
                del cache
                parent, child = ctx.Pipe(False)
                process = ctx.Process(target=rss_worker, args=(str(path), rows, 64, child))
                process.start(); result = parent.recv(); process.join(30)
                self.assertEqual(process.exitcode, 0)
                self.assertEqual(result["feature_dim"], 64)
                self.assertEqual(result["sample_bytes"], (6 * 64 + 9 + 11) * 4)
                results.append(result["delta"])
        # The descriptor itself is mmap-backed. Retained growth is only the int64
        # row-position vector and allocator noise, not N*6*D float32 descriptors.
        self.assertLess(results[1] - results[0], 8 * 1024 * 1024, results)


if __name__ == "__main__":
    unittest.main()
