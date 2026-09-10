#!/usr/bin/env python3
"""Prepare independent raw inputs for the portable Stack7 Colab workflow.

This module deliberately creates no trained model or prediction artifact.  It
turns an official archive (or an already extracted official data directory)
into the three label-free geometry tables and the two frozen six-view caches
used by the Stack7 recipes.  The cache files are rebuilt from raw PNGs; they
are never copied from a previous experiment.

The public API is intentionally usable from a notebook::

    data_root = prepare_data(None, Path('/content/stack7'), archive=archive, test_ids_path=test_ids)
    prepare_features(data_root, Path('/content/stack7'), test_ids_path=test_ids, workers=4)
    download_pretrained_weights(recipes, Path('/content/stack7'))
    prepare_descriptors(data_root, Path('/content/stack7'), recipes, workers=2)

``all`` in the CLI performs those four stages.  Every completed stage is
validated before it is resumed.  Existing invalid or partial outputs are
reported rather than overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import TARGET_COLUMNS


EXPECTED_TRAIN_ROWS = 8964
EXPECTED_TEST_ROWS = 669
VIT_SOURCES = ("siglip_current", "dino_current")
ALL_GPU_SOURCES = (
    "siglip_current", "dino_current", "convnext_base", "convnext_run_a", "convnext_run_b",
)
DESCRIPTOR_SPECS = {
    "siglip_current": {"cache_name": "siglip2_so400m384", "size": 384, "dimension": 2304},
    "dino_current": {"cache_name": "dinov2_b336", "size": 336, "dimension": 1536},
}


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _normal_member_name(name: str) -> PurePosixPath:
    member = PurePosixPath(name)
    if member.is_absolute() or ".." in member.parts or not member.parts:
        raise ValueError(f"unsafe archive member: {name!r}")
    return member


def safe_extract_archive(archive_path: str | Path, destination: str | Path) -> Path:
    """Extract regular archive files below a fresh destination, safely.

    Symlinks, hard links, devices and duplicate normalized names are rejected.
    ``tarfile.extractall`` is intentionally not used: this also works safely
    on Python versions whose extraction filters differ from Colab's runtime.
    """
    archive_path, destination = Path(archive_path), Path(destination)
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to extract over existing files: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            members = archive.getmembers()
            names: set[PurePosixPath] = set()
            for member in members:
                name = _normal_member_name(member.name)
                if name in names:
                    raise ValueError(f"duplicate archive member: {member.name!r}")
                names.add(name)
                if not (member.isdir() or member.isreg()):
                    raise ValueError(f"non-regular archive member is forbidden: {member.name!r}")
            for member in members:
                relative = _normal_member_name(member.name)
                target = destination.joinpath(*relative.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"cannot read archive member: {member.name!r}")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
    except Exception:
        # Do not leave a partially usable data root after a failed extraction.
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        fields = list(reader.fieldnames)
        if len(fields) != len(set(fields)):
            raise ValueError(f"duplicate CSV columns: {path}")
        rows = list(reader)
    return fields, rows


def _strict_ids(rows: Iterable[dict[str, str]], *, name: str) -> list[str]:
    values = [str(row.get("item_id", "")).strip() for row in rows]
    if not values or any(not value for value in values) or len(values) != len(set(values)):
        raise ValueError(f"{name} item_id values must be nonempty and unique")
    return values


def _exact_binary(value: str, *, location: str) -> None:
    # Check the source text before casting: values such as 1.000000001 must
    # not silently become valid positives.
    if value not in {"0", "1", "0.0", "1.0"}:
        raise ValueError(f"{location} must be exactly binary, got {value!r}")


def _index_split_files(split_dir: Path, suffix: str, *, split: str) -> dict[str, Path]:
    if not split_dir.is_dir():
        raise FileNotFoundError(split_dir)
    index: dict[str, Path] = {}
    for path in split_dir.rglob(f"*{suffix}"):
        if not path.is_file():
            continue
        item_id = path.stem
        if item_id.endswith("-checkpoint"):
            continue
        if not item_id:
            raise ValueError(f"empty item ID path: {path}")
        previous = index.get(item_id)
        if previous is not None:
            raise ValueError(f"duplicate {suffix} ID {item_id!r} in {split}: {previous}, {path}")
        index[item_id] = path
    return index


def canonical_data_root(root: str | Path) -> Path:
    """Find exactly one directory containing the official labelled train CSV.

    The organizer archive deliberately contains no ordered hidden-test ID CSV.
    Callers provide that small authoritative file separately; submission order
    must never be derived by sorting raw test paths.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    candidates = [root] if (root / "train.csv").is_file() else []
    candidates.extend(path.parent for path in root.rglob("train.csv"))
    unique = sorted(set(candidates))
    if len(unique) != 1:
        raise ValueError(f"expected exactly one data root below {root}, found {len(unique)}")
    return unique[0]


def validate_raw_dataset(
    data_root: str | Path,
    *,
    test_ids_path: str | Path | None = None,
    expected_train_rows: int = EXPECTED_TRAIN_ROWS,
    expected_test_rows: int = EXPECTED_TEST_ROWS,
) -> dict[str, Any]:
    """Validate labels, hidden test IDs, and complete collision-free raw files."""
    root = canonical_data_root(data_root)
    train_fields, train_rows = _read_csv_rows(root / "train.csv")
    test_path = Path(test_ids_path) if test_ids_path is not None else root / "test.csv"
    if not test_path.is_file():
        raise FileNotFoundError(
            "authoritative test-ID CSV is required; the organizer archive contains no test.csv. "
            "Pass test_ids_path/--test-ids from the verified submission template."
        )
    test_fields, test_rows = _read_csv_rows(test_path)
    missing = {"item_id", *TARGET_COLUMNS} - set(train_fields)
    if missing:
        raise ValueError(f"train.csv missing required columns: {sorted(missing)}")
    plain_targets = {target.removeprefix("OUTPUT:") for target in TARGET_COLUMNS}
    leaked = (set(TARGET_COLUMNS) | plain_targets) & set(test_fields)
    if leaked:
        raise ValueError(f"test.csv must not contain target labels: {sorted(leaked)}")
    train_ids = _strict_ids(train_rows, name="train.csv")
    test_ids = _strict_ids(test_rows, name=str(test_path))
    if len(train_ids) != expected_train_rows or len(test_ids) != expected_test_rows:
        raise ValueError(
            f"unexpected canonical row counts: train={len(train_ids)} test={len(test_ids)}; "
            f"expected {expected_train_rows}/{expected_test_rows}"
        )
    if set(train_ids) & set(test_ids):
        raise ValueError("train/test item ID collision")
    for row_number, row in enumerate(train_rows, start=2):
        for target in TARGET_COLUMNS:
            _exact_binary(row[target], location=f"train.csv row {row_number} {target}")
    indexed: dict[str, dict[str, Path]] = {}
    for split, ids in (("train", train_ids), ("test", test_ids)):
        directory = root / split
        png, mesh = _index_split_files(directory, ".png", split=split), _index_split_files(directory, ".npz", split=split)
        expected = set(ids)
        if set(png) != expected or set(mesh) != expected or set(png) != set(mesh):
            missing_png, missing_mesh = sorted(expected - set(png)), sorted(expected - set(mesh))
            extra_png, extra_mesh = sorted(set(png) - expected), sorted(set(mesh) - expected)
            raise ValueError(
                f"{split} raw coverage mismatch: missing_png={len(missing_png)} missing_npz={len(missing_mesh)} "
                f"extra_png={len(extra_png)} extra_npz={len(extra_mesh)}"
            )
        indexed[split] = {"png": png, "npz": mesh}
    return {
        "data_root": str(root.resolve()),
        "train_rows": len(train_ids), "test_rows": len(test_ids),
        "train_id_sha256": _ids_hash(train_ids), "test_id_sha256": _ids_hash(test_ids),
        # Builders and frozen descriptor extraction intentionally sort file IDs;
        # template order is retained above for final submission alignment.
        "train_sorted_id_sha256": _ids_hash(sorted(train_ids)),
        "test_sorted_id_sha256": _ids_hash(sorted(test_ids)),
        "train_csv_sha256": sha256_file(root / "train.csv"), "test_ids_path": str(test_path.resolve()),
        "test_csv_sha256": sha256_file(test_path),
    }


def _ids_hash(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def raw_payload_sha256(data_root: str | Path) -> str:
    """Hash every official raw PNG/NPZ payload in a stable split/path order.

    This deliberately costs one sequential read of the raw archive contents at
    the data stage.  It prevents a later cache reuse after a mesh or render was
    silently replaced, while avoiding a huge per-file manifest artifact.
    """
    root = canonical_data_root(data_root)
    digest = hashlib.sha256()
    for split in ("train", "test"):
        directory = root / split
        paths = sorted(
            path for suffix in ("*.png", "*.npz") for path in directory.rglob(suffix)
            if path.is_file() and not path.stem.endswith("-checkpoint")
        )
        for path in paths:
            relative = path.relative_to(root).as_posix().encode()
            digest.update(len(relative).to_bytes(4, "big")); digest.update(relative)
            digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _state_path(work_root: Path) -> Path:
    return work_root / "preprocess_state.json"


def _load_state(work_root: Path) -> dict[str, Any]:
    path = _state_path(work_root)
    if not path.exists():
        return {"schema": "stack7_colab_preprocess_v1", "stages": {}}
    state = json.loads(path.read_text())
    if state.get("schema") != "stack7_colab_preprocess_v1" or not isinstance(state.get("stages"), dict):
        raise ValueError(f"unrecognized preprocessing state: {path}")
    return state


def _save_stage(work_root: Path, name: str, value: dict[str, Any]) -> None:
    work_root.mkdir(parents=True, exist_ok=True)
    state = _load_state(work_root)
    state["stages"][name] = value
    temporary = _state_path(work_root).with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    temporary.replace(_state_path(work_root))


def _require_data_stage(work: Path, raw: dict[str, Any]) -> dict[str, Any]:
    stage = _load_state(work).get("stages", {}).get("data")
    keys = ("data_root", "train_csv_sha256", "test_csv_sha256", "train_id_sha256", "test_id_sha256")
    if not isinstance(stage, dict) or any(stage.get(key) != raw.get(key) for key in keys) or not stage.get("raw_payload_sha256"):
        raise RuntimeError("run prepare_data for these exact raw inputs before a resumable derived stage")
    return stage


def prepare_data(
    raw_root: str | Path | None,
    work_root: str | Path,
    *,
    archive: str | Path | None = None,
    test_ids_path: str | Path | None = None,
    expected_train_rows: int = EXPECTED_TRAIN_ROWS,
    expected_test_rows: int = EXPECTED_TEST_ROWS,
) -> Path:
    """Return a validated canonical root, safely extracting an archive if asked."""
    work = Path(work_root)
    if archive is not None:
        if raw_root is not None:
            raise ValueError("provide either raw_root or archive, not both")
        archive = Path(archive)
        extracted = work / "raw"
        archive_sha = sha256_file(archive)
        extraction_name = "archive_extract"
        extraction_state = _load_state(work).get("stages", {}).get(extraction_name)
        if extracted.exists() and any(extracted.iterdir()):
            if (isinstance(extraction_state, dict) and extraction_state.get("status") == "running"
                    and extraction_state.get("archive_sha256") == archive_sha
                    and extraction_state.get("destination") == str(extracted.resolve())):
                _quarantine_owned(work, extraction_name, [extracted])
            elif not (isinstance(extraction_state, dict) and extraction_state.get("status") == "completed"
                      and extraction_state.get("archive_sha256") == archive_sha):
                raise FileExistsError("raw extraction exists for a different or unowned archive")
        if not extracted.exists() or not any(extracted.iterdir()):
            _save_stage(work, extraction_name, {"status": "running", "archive": str(archive.resolve()),
                                                 "archive_sha256": archive_sha, "destination": str(extracted.resolve())})
            safe_extract_archive(archive, extracted)
            _save_stage(work, extraction_name, {"status": "completed", "archive": str(archive.resolve()),
                                                 "archive_sha256": archive_sha, "destination": str(extracted.resolve())})
        root = canonical_data_root(extracted)
    else:
        if raw_root is None:
            raise ValueError("raw_root or archive is required")
        root = canonical_data_root(raw_root)
    manifest = validate_raw_dataset(root, test_ids_path=test_ids_path,
                                    expected_train_rows=expected_train_rows, expected_test_rows=expected_test_rows)
    manifest["raw_payload_sha256"] = raw_payload_sha256(root)
    if archive is not None:
        manifest["archive"] = str(Path(archive).resolve())
        manifest["archive_sha256"] = archive_sha
    previous = _load_state(work).get("stages", {}).get("data")
    if isinstance(previous, dict) and previous.get("raw_payload_sha256") not in {None, manifest["raw_payload_sha256"]}:
        raise ValueError("previous completed raw payload bytes changed; use a fresh work_root")
    _save_stage(work, "data", manifest)
    return root


def _validate_csv_ids(path: Path, ids_hash: str, rows: int, *, error_columns: tuple[str, ...]) -> None:
    fields, values = _read_csv_rows(path)
    ids = _strict_ids(values, name=str(path))
    if len(ids) != rows or _ids_hash(ids) != ids_hash:
        raise ValueError(f"derived table ID coverage differs from raw data: {path}")
    for column in error_columns:
        # build_features calls fillna(0), so successful feature_error cells are
        # literal zero while a caught exception remains its class name.
        allowed_success = {"", "0", "0.0", "nan", "NaN"}
        if column in fields and any(str(row.get(column, "")).strip() not in allowed_success for row in values):
            raise RuntimeError(f"feature extraction recorded errors in {path}:{column}")


def _validate_feature_outputs(data_root: Path, raw: dict[str, Any]) -> dict[str, str]:
    checks = {
        "train_features.csv": ("train", ("feature_error",)), "test_features.csv": ("test", ("feature_error",)),
        "train_topology.csv": ("train", ("topology_error",)), "test_topology.csv": ("test", ("topology_error",)),
        "train_stat_v1.csv": ("train", ("mesh_error", "render_error")), "test_stat_v1.csv": ("test", ("mesh_error", "render_error")),
    }
    result: dict[str, str] = {}
    for name, (split, errors) in checks.items():
        path = data_root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        _validate_csv_ids(path, raw[f"{split}_sorted_id_sha256"], int(raw[f"{split}_rows"]), error_columns=errors)
        result[name] = sha256_file(path)
    return result


def _run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def _source_hashes(paths: Iterable[Path]) -> dict[str, str]:
    return {str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in paths}


def _stage_identity(raw: dict[str, Any], sources: Iterable[Path]) -> dict[str, Any]:
    return {
        "data_root": raw["data_root"], "train_csv_sha256": raw["train_csv_sha256"],
        "test_csv_sha256": raw["test_csv_sha256"], "train_id_sha256": raw["train_id_sha256"],
        "test_id_sha256": raw["test_id_sha256"], "raw_payload_sha256": raw.get("raw_payload_sha256"),
        "source_sha256": _source_hashes(sources),
    }


def _same_identity(stage: dict[str, Any], identity: dict[str, Any]) -> bool:
    return all(stage.get(key) == value for key, value in identity.items())


def _quarantine_owned(work: Path, name: str, paths: Iterable[Path]) -> None:
    owned = [path for path in paths if path.exists()]
    if not owned:
        return
    destination = work / "quarantine" / f"{name}-{uuid.uuid4().hex}"
    destination.mkdir(parents=True)
    for path in owned:
        shutil.move(str(path), str(destination / path.name))


def _run_feature_stage(
    root: Path, work: Path, raw: dict[str, Any], *, name: str, targets: list[Path], sources: list[Path], command: list[str],
    error_columns: tuple[str, ...],
) -> dict[str, str]:
    identity = _stage_identity(raw, sources)
    state = _load_state(work).get("stages", {}).get(name)
    outputs: dict[str, str] = {}
    try:
        for path, split in zip(targets, ("train", "test"), strict=True):
            _validate_csv_ids(path, raw[f"{split}_sorted_id_sha256"], int(raw[f"{split}_rows"]), error_columns=error_columns)
            outputs[path.name] = sha256_file(path)
    except (FileNotFoundError, ValueError, RuntimeError):
        outputs = {}
        if any(path.exists() for path in targets):
            if not isinstance(state, dict) or state.get("status") != "running" or not _same_identity(state, identity):
                raise FileExistsError(f"partial or stale unowned {name} outputs; refusing to overwrite")
            _quarantine_owned(work, name, targets)
        _save_stage(work, name, {"status": "running", **identity})
        _run(command)
        outputs = {}
        for path, split in zip(targets, ("train", "test"), strict=True):
            _validate_csv_ids(path, raw[f"{split}_sorted_id_sha256"], int(raw[f"{split}_rows"]), error_columns=error_columns)
            outputs[path.name] = sha256_file(path)
    else:
        if not isinstance(state, dict):
            raise FileExistsError(f"complete but unowned {name} outputs; refusing to claim them")
        if not _same_identity(state, identity):
            raise ValueError(f"stale {name} outputs have a different source or raw-input hash")
        if state.get("status") == "completed" and state.get("outputs_sha256") != outputs:
            raise ValueError(f"completed {name} output bytes changed")
        if state.get("status") not in {"running", "completed"}:
            raise ValueError(f"unrecognized {name} stage status")
    _save_stage(work, name, {"status": "completed", "outputs_sha256": outputs, **identity})
    return outputs


def prepare_features(
    data_root: str | Path, work_root: str | Path, *, test_ids_path: str | Path | None = None,
    workers: int = 4, python: str = sys.executable,
    expected_train_rows: int = EXPECTED_TRAIN_ROWS, expected_test_rows: int = EXPECTED_TEST_ROWS,
) -> dict[str, Any]:
    """Build or validate features/topology/stat_v1; extraction errors are fatal."""
    if workers < 1:
        raise ValueError("workers must be positive")
    root, work = canonical_data_root(data_root), Path(work_root)
    raw = validate_raw_dataset(root, test_ids_path=test_ids_path,
                               expected_train_rows=expected_train_rows, expected_test_rows=expected_test_rows)
    raw["raw_payload_sha256"] = _require_data_stage(work, raw)["raw_payload_sha256"]
    groups = [
        ("raw_features", [root / "train_features.csv", root / "test_features.csv"],
         [REPO_ROOT / "scripts" / "build_features.py", REPO_ROOT / "src" / "features.py"],
         [python, str(REPO_ROOT / "scripts" / "build_features.py"), "--data", str(root), "--workers", str(workers)], ("feature_error",)),
        ("topology", [root / "train_topology.csv", root / "test_topology.csv"],
         [REPO_ROOT / "scripts" / "build_topology.py", REPO_ROOT / "src" / "topology.py"],
         [python, str(REPO_ROOT / "scripts" / "build_topology.py"), "--data", str(root), "--workers", str(workers)], ("topology_error",)),
        ("stat_v1", [root / "train_stat_v1.csv", root / "test_stat_v1.csv"],
         [REPO_ROOT / "scripts" / "build_stat_features.py", REPO_ROOT / "src" / "stat_features.py"],
         [python, str(REPO_ROOT / "scripts" / "build_stat_features.py"), "--data", str(root), "--workers", str(workers), "--cache-tag", "stat_v1"], ("mesh_error", "render_error")),
    ]
    digests: dict[str, str] = {}
    for name, targets, sources, command, errors in groups:
        digests.update(_run_feature_stage(root, work, raw, name=name, targets=targets, sources=sources, command=command, error_columns=errors))
    stage = {"data_root": str(root.resolve()), "outputs_sha256": digests, **raw}
    _save_stage(work, "features", stage)
    return stage


def load_gpu_recipes(recipes_path: str | Path) -> dict[str, dict[str, Any]]:
    """Validate the five public pretrained model pins used by portable Stack7."""
    document = json.loads(Path(recipes_path).read_text())
    recipes = document.get("recipes")
    if not isinstance(recipes, dict) or set(recipes) != set(ALL_GPU_SOURCES):
        raise ValueError("gpu recipes must contain exactly the five Stack7 GPU sources")
    result: dict[str, dict[str, Any]] = {}
    for source in ALL_GPU_SOURCES:
        recipe = recipes[source]
        required = {"backbone", "pretrained_revision", "pretrained_sha256", "kind", "image_size"}
        if not isinstance(recipe, dict) or required - set(recipe):
            raise ValueError(f"incomplete recipe for {source}")
        revision, digest = recipe["pretrained_revision"], recipe["pretrained_sha256"]
        if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError(f"invalid pinned revision for {source}")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"invalid pinned SHA-256 for {source}")
        result[source] = recipe
    for source in VIT_SOURCES:
        spec, recipe = DESCRIPTOR_SPECS[source], result[source]
        if recipe["kind"] != "partial_vit" or int(recipe["image_size"]) != spec["size"]:
            raise ValueError(f"partial-ViT descriptor recipe drift for {source}")
    return result


def download_pretrained_weights(recipes_path: str | Path, work_root: str | Path) -> dict[str, str]:
    """Fetch the five revision-pinned public safetensors into a portable HF cache."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:  # pragma: no cover - depends on notebook runtime
        raise RuntimeError("install huggingface_hub before downloading public pretrained weights") from error
    recipes, work = load_gpu_recipes(recipes_path), Path(work_root)
    cache_dir = work / "hf_cache"
    paths: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()
    for source in ALL_GPU_SOURCES:
        recipe = recipes[source]
        key = (recipe["backbone"], recipe["pretrained_revision"])
        if key in seen:
            continue
        seen.add(key)
        downloaded = Path(hf_hub_download(
            repo_id=f"timm/{recipe['backbone']}", filename="model.safetensors", revision=recipe["pretrained_revision"],
            cache_dir=str(cache_dir), local_files_only=False,
        ))
        actual = sha256_file(downloaded)
        if actual != recipe["pretrained_sha256"]:
            raise ValueError(f"pretrained SHA mismatch for {recipe['backbone']}: {actual}")
        paths[recipe["backbone"]] = str(downloaded.resolve())
    _save_stage(work, "weights", {"recipes_sha256": sha256_file(recipes_path), "hf_cache": str(cache_dir.resolve()), "paths": paths})
    return paths


def _read_id_file(path: Path) -> list[str]:
    fields, rows = _read_csv_rows(path)
    if fields != ["item_id"]:
        raise ValueError(f"descriptor ID CSV schema drift: {path}")
    return _strict_ids(rows, name=str(path))


def validate_descriptor_cache(cache_root: str | Path, recipe: dict[str, Any], source: str, raw: dict[str, Any]) -> dict[str, str]:
    """Check the immutable extractor's output layout without loading its arrays."""
    cache = Path(cache_root)
    spec = DESCRIPTOR_SPECS[source]
    config = json.loads((cache / "config.json").read_text())
    expected_config = {
        "backbone": recipe["backbone"], "size": spec["size"], "last_blocks": 1,
        "patch_pooling": "mean", "weight_dtype": "float32", "foreground_crop": False, "normal_shading": False,
        "weight_revision": recipe["pretrained_revision"], "weights_frozen": True, "no_labels_used": True, "seed": 42,
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise ValueError(f"descriptor cache {source} config {key!r} differs from recipe")
    result = {"config.json": sha256_file(cache / "config.json")}
    for split in ("train", "test"):
        rows = int(raw[f"{split}_rows"])
        ids = _read_id_file(cache / f"{split}_ids.csv")
        if len(ids) != rows or _ids_hash(ids) != raw[f"{split}_sorted_id_sha256"]:
            raise ValueError(f"descriptor cache {source}/{split} IDs differ from canonical raw data")
        complete = json.loads((cache / f"{split}_complete.json").read_text())
        shape = [rows, 6, spec["dimension"]]
        if complete.get("rows") != rows or complete.get("shape") != shape:
            raise ValueError(f"descriptor cache {source}/{split} completion schema differs")
        array = cache / f"{split}.npy"
        # The .npy header length is implementation-dependent.  The payload must
        # at least contain its declared FP16 tensor, and numpy will verify the
        # exact header/shape when the warm-head stage opens it.
        if not array.is_file() or array.stat().st_size <= rows * 6 * spec["dimension"] * 2:
            raise ValueError(f"descriptor cache {source}/{split} is too short")
        result[f"{split}.npy"] = sha256_file(array)
        result[f"{split}_ids.csv"] = sha256_file(cache / f"{split}_ids.csv")
        result[f"{split}_complete.json"] = sha256_file(cache / f"{split}_complete.json")
    return result


def prepare_descriptors(
    data_root: str | Path,
    work_root: str | Path,
    recipes_path: str | Path,
    *,
    test_ids_path: str | Path | None = None,
    workers: int = 2,
    batch_size: int = 1,
    python: str = sys.executable,
) -> dict[str, Any]:
    """Build exact-transform frozen SigLIP and DINO caches from raw PNGs.

    The existing extractor has no ``--pretrained-path`` option.  It pins the
    revision through timm's HF hub identifier, so this function first requires
    the verified standard HF cache made by :func:`download_pretrained_weights`
    and runs it with ``HF_HUB_CACHE`` and ``HF_HUB_OFFLINE=1``.
    """
    if workers < 0 or batch_size < 1:
        raise ValueError("workers must be nonnegative and batch_size positive")
    root, work = canonical_data_root(data_root), Path(work_root)
    raw, recipes = validate_raw_dataset(root, test_ids_path=test_ids_path), load_gpu_recipes(recipes_path)
    raw["raw_payload_sha256"] = _require_data_stage(work, raw)["raw_payload_sha256"]
    weights = _load_state(work).get("stages", {}).get("weights", {})
    if weights.get("recipes_sha256") != sha256_file(recipes_path) or not weights.get("hf_cache"):
        raise RuntimeError("download_pretrained_weights with this exact recipes file must complete first")
    cache_dir = Path(weights["hf_cache"])
    if not cache_dir.is_dir():
        raise FileNotFoundError(cache_dir)
    for source in ALL_GPU_SOURCES:
        recipe = recipes[source]
        downloaded = Path(weights.get("paths", {}).get(recipe["backbone"], ""))
        if not downloaded.is_file() or sha256_file(downloaded) != recipe["pretrained_sha256"]:
            raise ValueError(f"verified pretrained file is unavailable or changed: {recipe['backbone']}")
    output_root = work / "descriptor_cache"
    output_root.mkdir(parents=True, exist_ok=True)
    all_digests: dict[str, dict[str, str]] = {}
    for source in VIT_SOURCES:
        recipe, spec = recipes[source], DESCRIPTOR_SPECS[source]
        cache = output_root / spec["cache_name"]
        identity = _stage_identity(raw, [REPO_ROOT / "scripts" / "extract_dinov2_views.py", REPO_ROOT / "src" / "data.py"])
        identity["recipes_sha256"] = sha256_file(recipes_path)
        state_name = f"descriptor_{source}"
        state = _load_state(work).get("stages", {}).get(state_name)
        try:
            digests = validate_descriptor_cache(cache, recipe, source, raw)
        except (FileNotFoundError, ValueError):
            if cache.exists():
                if not isinstance(state, dict) or state.get("status") != "running" or not _same_identity(state, identity):
                    raise FileExistsError(f"invalid, stale, or unowned descriptor cache is not overwritten: {cache}")
                _quarantine_owned(work, state_name, [cache])
            _save_stage(work, state_name, {"status": "running", **identity})
            # ``extract_dinov2_views.py`` only knows revisions in its legacy
            # PINNED_REVISIONS mapping.  Stack7 supplies these two pins in the
            # reviewed recipe, so insert them before runpy imports the extractor.
            # Its model, transform and descriptor math are otherwise unmodified.
            wrapper = (
                "import json,runpy,sys; extractor=sys.argv[2]; "
                "from src.pretrained_policy import PINNED_REVISIONS; "
                "PINNED_REVISIONS.update(json.loads(sys.argv[1])); "
                "sys.argv=[extractor,*sys.argv[3:]]; runpy.run_path(extractor,run_name='__main__')"
            )
            extractor_args = [
                str(REPO_ROOT / "scripts" / "extract_dinov2_views.py"), "--data", str(root), "--output", str(cache),
                "--size", str(spec["size"]), "--batch-size", str(batch_size), "--workers", str(workers),
                "--backbone", recipe["backbone"], "--weight-dtype", "float32", "--view-batch-size", "0",
                "--gpu-memory-fraction", "1", "--last-blocks", "1", "--patch-pooling", "mean",
            ]
            command = [python, "-c", wrapper, json.dumps({recipe["backbone"]: recipe["pretrained_revision"]}), *extractor_args]
            environment = os.environ.copy()
            environment["HF_HUB_CACHE"] = str(cache_dir)
            environment["HF_HUB_OFFLINE"] = "1"
            _run(command, env=environment)
            digests = validate_descriptor_cache(cache, recipe, source, raw)
        else:
            if not isinstance(state, dict):
                raise FileExistsError(f"complete but unowned descriptor cache is not claimed: {cache}")
            if not _same_identity(state, identity):
                raise ValueError(f"descriptor cache source/raw input identity changed: {cache}")
            if state.get("status") == "completed" and state.get("outputs_sha256") != digests:
                raise ValueError(f"completed descriptor cache bytes changed: {cache}")
            if state.get("status") not in {"running", "completed"}:
                raise ValueError(f"unrecognized descriptor stage status: {cache}")
        _save_stage(work, state_name, {"status": "completed", "outputs_sha256": digests, **identity})
        all_digests[source] = digests
    stage = {"data_root": str(root.resolve()), "recipes_sha256": sha256_file(recipes_path), "caches": all_digests, **raw}
    _save_stage(work, "descriptors", stage)
    return stage


def _json_print(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    for name in ("data", "all"):
        command = subparsers.add_parser(name)
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--raw-root", type=Path)
        source.add_argument("--archive", type=Path)
        command.add_argument("--test-ids", type=Path, required=True,
                             help="authoritative ordered hidden-test IDs; absent from organizer archive")
        command.add_argument("--work-root", type=Path, required=True)
        command.add_argument("--expected-train-rows", type=int, default=EXPECTED_TRAIN_ROWS)
        command.add_argument("--expected-test-rows", type=int, default=EXPECTED_TEST_ROWS)
        if name == "all":
            command.add_argument("--gpu-recipes", type=Path, required=True)
            command.add_argument("--workers", type=int, default=4)
            command.add_argument("--descriptor-workers", type=int, default=2)
            command.add_argument("--descriptor-batch-size", type=int, default=1)
    for name in ("features", "weights", "descriptors"):
        command = subparsers.add_parser(name)
        command.add_argument("--work-root", type=Path, required=True)
        if name != "weights":
            command.add_argument("--raw-root", type=Path, required=True)
            command.add_argument("--test-ids", type=Path, required=True)
        if name in {"weights", "descriptors"}:
            command.add_argument("--gpu-recipes", type=Path, required=True)
        if name == "features":
            command.add_argument("--workers", type=int, default=4)
        if name == "descriptors":
            command.add_argument("--workers", type=int, default=2)
            command.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    if args.stage in {"data", "all"}:
        root = prepare_data(args.raw_root, args.work_root, archive=args.archive, test_ids_path=args.test_ids,
                            expected_train_rows=args.expected_train_rows, expected_test_rows=args.expected_test_rows)
        if args.stage == "data":
            _json_print(validate_raw_dataset(root, test_ids_path=args.test_ids, expected_train_rows=args.expected_train_rows, expected_test_rows=args.expected_test_rows)); return
        prepare_features(root, args.work_root, test_ids_path=args.test_ids, workers=args.workers)
        download_pretrained_weights(args.gpu_recipes, args.work_root)
        _json_print(prepare_descriptors(root, args.work_root, args.gpu_recipes, test_ids_path=args.test_ids, workers=args.descriptor_workers, batch_size=args.descriptor_batch_size)); return
    if args.stage == "features":
        _json_print(prepare_features(args.raw_root, args.work_root, test_ids_path=args.test_ids, workers=args.workers)); return
    if args.stage == "weights":
        _json_print(download_pretrained_weights(args.gpu_recipes, args.work_root)); return
    if args.stage == "descriptors":
        _json_print(prepare_descriptors(args.raw_root, args.work_root, args.gpu_recipes, test_ids_path=args.test_ids, workers=args.workers, batch_size=args.batch_size)); return
    raise AssertionError(args.stage)


if __name__ == "__main__":
    main()
