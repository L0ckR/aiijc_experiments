import csv
import importlib.util
import io
import tarfile
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("colab_stack7_preprocess", ROOT / "scripts" / "colab_stack7_preprocess.py")
pre = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(pre)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def raw_fixture(root: Path, *, test_has_target: bool = False, test_has_plain_target: bool = False,
                bad_label: str | None = None, reverse_train: bool = False) -> Path:
    data = root / "wrapped" / "AIC_data"; (data / "train").mkdir(parents=True); (data / "test").mkdir()
    train_ids, test_ids = ["tr-a", "tr-b"], ["te-a"]
    train_rows = []
    for item in train_ids:
        row = {"item_id": item, **{target: "0" for target in pre.TARGET_COLUMNS}}
        train_rows.append(row)
    if bad_label is not None:
        train_rows[0][pre.TARGET_COLUMNS[0]] = bad_label
    if reverse_train:
        train_rows.reverse()
    write_csv(data / "train.csv", ["item_id", *pre.TARGET_COLUMNS], train_rows)
    test_fields = ["item_id", *(pre.TARGET_COLUMNS if test_has_target else []), *( ["quality"] if test_has_plain_target else [])]
    write_csv(data / "test.csv", test_fields, [{field: ("0" if field != "item_id" else test_ids[0]) for field in test_fields}])
    for split, ids in (("train", train_ids), ("test", test_ids)):
        for item in ids:
            (data / split / f"{item}.png").write_bytes(b"png")
            (data / split / f"{item}.npz").write_bytes(b"npz")
    return data


class ColabStack7PreprocessTests(unittest.TestCase):
    def test_validate_raw_dataset_accepts_exact_small_fixture(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = raw_fixture(Path(temporary))
            result = pre.validate_raw_dataset(data.parent.parent, expected_train_rows=2, expected_test_rows=1)
            self.assertEqual(result["train_rows"], 2)
            self.assertEqual(result["test_rows"], 1)
            self.assertEqual(Path(result["data_root"]), data)

    def test_validate_raw_rejects_target_leakage_and_near_binary_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = raw_fixture(Path(temporary), test_has_target=True)
            with self.assertRaisesRegex(ValueError, "must not contain target"):
                pre.validate_raw_dataset(data, expected_train_rows=2, expected_test_rows=1)
        with tempfile.TemporaryDirectory() as temporary:
            data = raw_fixture(Path(temporary), test_has_plain_target=True)
            with self.assertRaisesRegex(ValueError, "must not contain target"):
                pre.validate_raw_dataset(data, expected_train_rows=2, expected_test_rows=1)

    def test_validate_raw_requires_external_test_ids_when_archive_has_none(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = raw_fixture(Path(temporary)); (data / "test.csv").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "authoritative test-ID CSV"):
                pre.validate_raw_dataset(data, expected_train_rows=2, expected_test_rows=1)
        with tempfile.TemporaryDirectory() as temporary:
            data = raw_fixture(Path(temporary), bad_label="1.000000001")
            with self.assertRaisesRegex(ValueError, "exactly binary"):
                pre.validate_raw_dataset(data, expected_train_rows=2, expected_test_rows=1)

    def test_validate_raw_rejects_duplicate_image_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = raw_fixture(Path(temporary))
            duplicate = data / "train" / "nested"; duplicate.mkdir()
            (duplicate / "tr-a.png").write_bytes(b"duplicate")
            with self.assertRaisesRegex(ValueError, "duplicate .png ID"):
                pre.validate_raw_dataset(data, expected_train_rows=2, expected_test_rows=1)

    def test_safe_archive_extraction_rejects_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); archive = base / "bad.tar"
            with tarfile.open(archive, "w") as output:
                payload = b"bad"; member = tarfile.TarInfo("AIC_data/../../escape.txt"); member.size = len(payload)
                output.addfile(member, io.BytesIO(payload))
            with self.assertRaisesRegex(ValueError, "unsafe archive"):
                pre.safe_extract_archive(archive, base / "out")
            self.assertFalse((base / "out").exists())
            link_archive = base / "link.tar"
            with tarfile.open(link_archive, "w") as output:
                member = tarfile.TarInfo("link"); member.type = tarfile.SYMTYPE; member.linkname = "/etc/passwd"
                output.addfile(member)
            with self.assertRaisesRegex(ValueError, "non-regular"):
                pre.safe_extract_archive(link_archive, base / "out2")

    def test_prepare_data_recovers_two_owned_interrupted_archive_extractions(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); data = raw_fixture(base / "source"); archive = base / "official.tar"
            with tarfile.open(archive, "w") as output:
                output.add(data, arcname="AIC_data")
            work = base / "work"; extracted = work / "raw"; archive_hash = pre.sha256_file(archive)
            for _ in range(2):
                extracted.mkdir(parents=True, exist_ok=True); (extracted / "partial").write_text("interrupted")
                pre._save_stage(work, "archive_extract", {"status": "running", "archive_sha256": archive_hash,
                                                            "destination": str(extracted.resolve())})
                recovered = pre.prepare_data(None, work, archive=archive, expected_train_rows=2, expected_test_rows=1)
                self.assertTrue((recovered / "train" / "tr-a.png").is_file())
            quarantines = list((work / "quarantine").iterdir())
            self.assertEqual(len(quarantines), 2)
            self.assertEqual(len({path.name for path in quarantines}), 2)

    def test_descriptor_cache_validator_requires_recipe_and_exact_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); data = raw_fixture(root, reverse_train=True); raw = pre.validate_raw_dataset(data, expected_train_rows=2, expected_test_rows=1)
            recipe = {"backbone": "backbone", "pretrained_revision": "a" * 40}
            cache = root / "cache"; cache.mkdir()
            config = {"backbone": "backbone", "size": 384, "last_blocks": 1, "patch_pooling": "mean", "weight_dtype": "float32", "foreground_crop": False, "normal_shading": False, "weight_revision": "a" * 40, "weights_frozen": True, "no_labels_used": True, "seed": 42}
            (cache / "config.json").write_text(__import__("json").dumps(config))
            for split, ids in (("train", ["tr-a", "tr-b"]), ("test", ["te-a"])):
                write_csv(cache / f"{split}_ids.csv", ["item_id"], [{"item_id": item} for item in ids])
                rows = len(ids); shape = [rows, 6, 2304]
                (cache / f"{split}_complete.json").write_text(__import__("json").dumps({"rows": rows, "shape": shape}))
                # Header need not be a valid NPY for this size-level validator;
                # the actual warm head opens it with numpy.
                (cache / f"{split}.npy").write_bytes(b"header" + b"0" * (rows * 6 * 2304 * 2))
            # The train CSV order is deliberately reverse-sorted.  The cache
            # extractor sorts paths, while final test order remains elsewhere.
            checked = pre.validate_descriptor_cache(cache, recipe, "siglip_current", raw)
            self.assertIn("train.npy", checked)
            write_csv(cache / "test_ids.csv", ["item_id"], [{"item_id": "wrong"}])
            with self.assertRaisesRegex(ValueError, "IDs differ"):
                pre.validate_descriptor_cache(cache, recipe, "siglip_current", raw)

    def test_recipe_validator_rejects_missing_gpu_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "recipes.json"
            path.write_text('{"recipes": {}}')
            with self.assertRaisesRegex(ValueError, "exactly the five"):
                pre.load_gpu_recipes(path)


if __name__ == "__main__":
    unittest.main()
