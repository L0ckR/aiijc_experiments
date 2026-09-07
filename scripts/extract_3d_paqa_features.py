#!/usr/bin/env python3
"""Prepare resumable deterministic 3D-PAQA/PTv3 inputs from mesh NPZs.

This is CPU-only preparation.  The separate pinned CUDA runtime reads each
per-item NPZ and returns frozen 512-D embeddings and six PAQA scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from src.paqa_features import BASE_SEED, FEATURE_ORDER, GRID_SIZE, PAQAInputError, load_paqa_input, prepare_paqa_input


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[str]:
    payload = json.loads(path.read_text())
    parts = payload.get("parts", {})
    expected = {"train": 1553, "calibration": 500, "screen": 1021}
    if set(parts) != set(expected):
        raise ValueError(f"manifest parts must be {sorted(expected)}, got {sorted(parts)}")
    ids: list[str] = []
    for name, expected_count in expected.items():
        part_ids = parts[name].get("ids", [])
        if len(part_ids) != expected_count:
            raise ValueError(f"manifest {name} expected {expected_count} IDs, got {len(part_ids)}")
        ids.extend(map(str, part_ids))
    if len(ids) != len(set(ids)):
        raise ValueError("manifest IDs are not unique")
    return ids


def atomic_save(path: Path, arrays: dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON resource-run config; CLI values override it")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--mesh-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--n-points", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=None)
    parser.add_argument("--sample-ids", type=Path, help="JSON array of manifest IDs; useful for a registered smoke")
    parser.add_argument("--limit", type=int, default=None, help="CPU smoke only; preserves manifest prefix order")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--repeat-check", action="store_true", help="prepare the first item twice and require byte equality")
    args = parser.parse_args()
    args.config_payload = {}
    if args.config:
        config = json.loads(args.config.read_text())
        args.config_payload = config
        aliases = {"mesh_root": "mesh_dir", "sample_points": "n_points", "seed": "base_seed"}
        for config_key, field in aliases.items():
            if getattr(args, field) is None and config_key in config:
                setattr(args, field, config[config_key])
        if args.manifest is None and "manifest" in config:
            args.manifest = Path(config["manifest"])
        if args.output is None and "output" in config:
            args.output = Path(config["output"])
        if args.sample_ids is None and "sample_ids_path" in config:
            args.sample_ids = Path(config["sample_ids_path"])
        if "sample_ids" in config:
            args.config_sample_ids = list(map(str, config["sample_ids"]))
        else:
            args.config_sample_ids = None
    else:
        args.config_sample_ids = None
    if args.manifest is None or args.mesh_dir is None or args.output is None:
        parser.error("--manifest, --mesh-dir, and --output are required directly or through --config")
    args.manifest, args.mesh_dir, args.output = Path(args.manifest), Path(args.mesh_dir), Path(args.output)
    args.n_points = 150_000 if args.n_points is None else int(args.n_points)
    args.base_seed = BASE_SEED if args.base_seed is None else int(args.base_seed)
    return args


def main() -> int:
    args = parse_args()
    ids = read_manifest(args.manifest)
    if args.sample_ids is not None:
        requested = list(map(str, json.loads(args.sample_ids.read_text())))
    else:
        requested = args.config_sample_ids
    if requested is not None:
        if not requested or len(requested) != len(set(requested)) or not set(requested).issubset(ids):
            raise ValueError("sample IDs must be a nonempty unique subset of the manifest")
        ids = requested
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        ids = ids[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    items_dir = args.output / "items"
    items_dir.mkdir(exist_ok=True)
    index_path = args.output / "index.json"
    metadata = {
        "format": "paqa_ptv3_input_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "config_sha256": sha256_file(args.config) if args.config else None,
        "mesh_dir": str(args.mesh_dir),
        "n_points": args.n_points,
        "base_seed": args.base_seed,
        "grid_size": GRID_SIZE,
        "feature_order": list(FEATURE_ORDER),
        "input_channels": 11,
        "selection": "QT GridSample(mode=train), FNV, then shuffle_point; RNG=RandomState(base_seed+SHA256(item_id))",
        "ids": ids,
        "items": {},
        "failures": {},
        "execution_status": "running",
    }
    if index_path.exists() and not args.overwrite:
        prior = json.loads(index_path.read_text())
        invariant = ("format", "manifest_sha256", "config_sha256", "n_points", "base_seed", "grid_size", "feature_order", "input_channels")
        if any(prior.get(key) != metadata.get(key) for key in invariant):
            raise ValueError("existing cache contract differs; choose a new output or --overwrite")
        metadata.update(prior)
        if metadata.get("ids") != ids:
            raise ValueError("existing cache ID order differs")
        metadata["execution_status"] = "running"
    if args.repeat_check:
        first = ids[0]
        one = prepare_paqa_input(args.mesh_dir / f"{first}.npz", first, args.n_points, args.base_seed)
        two = prepare_paqa_input(args.mesh_dir / f"{first}.npz", first, args.n_points, args.base_seed)
        for key, value in one.as_npz().items():
            if not np.array_equal(value, two.as_npz()[key]):
                raise AssertionError(f"repeat check failed for {first}:{key}")
        metadata["repeat_check"] = {"item_id": first, "result": "exact"}
    start = time.monotonic()
    for position, item_id in enumerate(ids, start=1):
        output_path = items_dir / f"{item_id}.npz"
        try:
            if output_path.exists() and not args.overwrite:
                cached = load_paqa_input(output_path)
                if cached.item_id != item_id or cached.source_points != args.n_points:
                    raise PAQAInputError(f"{item_id}: existing cache item contract mismatch")
                metadata["items"][item_id] = {"path": str(output_path), "status": "reused", "voxel_points": len(cached.coord)}
                continue
            prepared = prepare_paqa_input(args.mesh_dir / f"{item_id}.npz", item_id, args.n_points, args.base_seed)
            atomic_save(output_path, prepared.as_npz())
            metadata["items"][item_id] = {"path": str(output_path), "status": "prepared", "voxel_points": len(prepared.coord), "seed": prepared.seed}
        except Exception as exc:
            metadata["failures"][item_id] = {"type": type(exc).__name__, "message": str(exc)}
            # Never silently drop IDs: persist the failure and continue so the
            # final nonzero return exposes every bad source object.
        if position % 10 == 0 or position == len(ids):
            metadata["elapsed_seconds"] = time.monotonic() - start
            index_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    metadata["elapsed_seconds"] = time.monotonic() - start
    metadata["execution_status"] = "completed" if not metadata["failures"] else "failed"
    index_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"prepared_or_reused": len(metadata["items"]), "failures": len(metadata["failures"]), "elapsed_seconds": metadata["elapsed_seconds"]}, sort_keys=True))
    return 0 if not metadata["failures"] else 2


if __name__ == "__main__":
    sys.exit(main())
