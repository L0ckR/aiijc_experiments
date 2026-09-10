"""Streaming, label-blind component descriptor encoder gated by renderer records."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd


class UpstreamFailure(RuntimeError):
    pass


REQUIRED_CONFIG_KEYS = {"id", "output", "ids", "expected_rows", "mode", "mesh_hash_table", "render_output", "render_config", "render_runner", "cache", "cache_config", "recipe", "resource_output", "resource_item_sha256", "max_vram_bytes", "record_wait_attempts", "final_wait_attempts", "json_read_attempts", "poll_seconds", "input_sha256"}


def validate_config_access(config: dict) -> None:
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise ValueError("missing streaming config keys: " + ",".join(sorted(missing)))


def sha(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json_retry(path: Path, attempts: int, delay_seconds: float) -> dict:
    """Bounded retry only for an atomically replaced/partially observed JSON file."""
    last = None
    for _ in range(attempts):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError) as error:
            last = error
            time.sleep(delay_seconds)
    raise TimeoutError(f"JSON did not become readable: {path}") from last


def await_renderer_record(root: Path, item: str, attempts: int, delay_seconds: float) -> dict:
    failure = root / "failure.json"
    for _ in range(attempts):
        if failure.exists():
            raise UpstreamFailure("renderer failure evidence exists: " + str(failure))
        record = root / "records" / f"{item}.json"
        if record.exists():
            parsed = read_json_retry(record, attempts, delay_seconds)
            if parsed.get("item_id") != item:
                raise UpstreamFailure("renderer record ID mismatch: " + item)
            kind = (parsed.get("failure") or {}).get("kind")
            if kind == "unexpected":
                raise UpstreamFailure("renderer unexpected item failure: " + item)
            return parsed
        time.sleep(delay_seconds)
    raise TimeoutError("renderer record did not arrive: " + item)


def same_renderer_record(seen_record: dict, terminal_record: dict) -> bool:
    """Terminal producer record must exactly reproduce what streaming consumed."""
    return json.dumps(seen_record, sort_keys=True, separators=(",", ":")) == json.dumps(terminal_record, sort_keys=True, separators=(",", ":"))


def validate_final_producer(root: Path, config: dict, seen: list[dict], expected_mesh: dict[str, str]) -> dict:
    complete_path = root / "complete.json"
    complete = None
    for _ in range(config["final_wait_attempts"]):
        if (root / "failure.json").exists():
            raise UpstreamFailure("renderer failure evidence exists before final gate")
        if complete_path.exists():
            complete = read_json_retry(complete_path, config["json_read_attempts"], config["poll_seconds"])
            break
        time.sleep(config["poll_seconds"])
    if complete is None:
        raise TimeoutError("renderer terminal completion manifest did not arrive")
    producer = json.loads(Path(config["render_config"]).read_text())
    ids = config["ids"]
    if (complete.get("status") != "completed" or complete.get("rows") != len(ids)
            or complete.get("labels_read") is not False or complete.get("unexpected_failures") != 0
            or complete.get("source_sha256") != sha(config["render_runner"])
            or complete.get("input_sha256") != producer.get("input_sha256")):
        raise UpstreamFailure("renderer completion lineage/status mismatch")
    records = complete.get("records")
    if not isinstance(records, list) or [row.get("item_id") for row in records] != ids:
        raise UpstreamFailure("renderer completion ID order mismatch")
    if len(seen) != len(ids):
        raise UpstreamFailure("streaming encoder has incomplete seen-record set")
    for prior, final, item in zip(seen, records, ids):
        if not same_renderer_record(prior, final):
            raise UpstreamFailure("renderer record mutated after streaming read: " + item)
        if final.get("mesh_sha256") != expected_mesh[item]:
            raise UpstreamFailure("renderer mesh lineage mismatch: " + item)
        artifact = root / "items" / f"{item}.npz"
        if sha(artifact) != final.get("artifact_sha256"):
            raise UpstreamFailure("renderer artifact hash mismatch at final gate: " + item)
    return complete


def verify_resource_descriptor(descriptor: dict, resource: Path, item: str, expected_sha: str) -> None:
    """Resource predates object_available; only that documented field may be absent."""
    if sha(resource) != expected_sha:
        raise ValueError("resource descriptor SHA mismatch: " + item)
    with np.load(resource, allow_pickle=False) as reference:
        expected = set(descriptor) - {"object_available"}
        actual = set(reference.files) - {"item_id"}
        if actual != expected:
            raise ValueError("resource descriptor field schema mismatch: " + item)
        if "object_available" in reference.files:
            raise ValueError("resource schema unexpectedly includes object_available: " + item)
        for key in sorted(expected):
            if not np.array_equal(descriptor[key], reference[key]):
                raise ValueError("resource descriptor parity mismatch: " + item + ":" + key)


def run(config: dict) -> None:
    validate_config_access(config)
    for path, expected in config["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError("input pin mismatch: " + path)
    output = Path(config["output"])
    if output.exists():
        raise FileExistsError("fresh output required")
    ids = config["ids"]
    if len(ids) != config["expected_rows"] or len(ids) != len(set(ids)):
        raise ValueError("declared unique ID contract")
    if config["mode"] == "full" and len(ids) != 3074:
        raise ValueError("full mode requires exact 3074 IDs")
    if config["mode"] not in {"full", "resource_smoke"}:
        raise ValueError("unknown execution mode")
    table = pd.read_csv(config["mesh_hash_table"], dtype={"item_id": str}).set_index("item_id")
    if not table.index.is_unique or table.loc[ids, "mesh_sha256"].isna().any():
        raise ValueError("mesh hash table coverage")
    expected_mesh = table.loc[ids, "mesh_sha256"].to_dict()
    render_root = Path(config["render_output"])
    cache_ids = pd.read_csv(Path(config["cache"]) / "train_ids.csv", dtype=str).item_id.tolist()
    positions = {item: index for index, item in enumerate(cache_ids)}
    if len(positions) != len(cache_ids) or not set(ids).issubset(positions):
        raise ValueError("organizer cache ID coverage")
    cached = np.load(Path(config["cache"]) / "train.npy", mmap_mode="r")
    if cached.shape != (len(cache_ids), 6, 1536) or cached.dtype != np.float16:
        raise ValueError("organizer cache schema")
    # Frozen math, batching, transform, and precision are imported rather than copied.
    from scripts.extract_component_embeddings_screen import read_render, component_descriptors
    import timm
    import torch
    from PIL import Image
    from scripts.finetune_dinov2_v2 import cache_transform
    from scripts.nested_seven_gpu_producer_v2 import load_external
    from src.precision_contract import apply_precision_contract, training_precision_contract
    torch.set_num_threads(2); torch.manual_seed(42); apply_precision_contract(training_precision_contract())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    model = timm.create_model(config["recipe"]["backbone"], pretrained=False, num_classes=0, img_size=336)
    load_external(model, config["recipe"]); model = model.cuda().eval().requires_grad_(False)
    if model.num_prefix_tokens != 1 or model.num_features != 768:
        raise ValueError("frozen backbone contract")
    transform = cache_transform(json.loads(Path(config["cache_config"]).read_text()))
    @torch.inference_mode()
    def encode(images):
        chunks = []
        for start in range(0, len(images), 6):
            batch = torch.stack([transform(Image.fromarray(image)) for image in images[start:start + 6]]).cuda()
            with torch.amp.autocast("cuda"):
                features = model.forward_features(batch)
                pooled = torch.cat([features[:, 0], features[:, 1:].mean(1)], 1)
            chunks.append(pooled.to(torch.float16).cpu().numpy())
        return np.concatenate(chunks).astype(np.float32)
    (output / "items").mkdir(parents=True); (output / "records").mkdir()
    torch.cuda.reset_peak_memory_stats(); started = time.monotonic(); seen = []
    for index, item in enumerate(ids):
        render_record = await_renderer_record(render_root, item, config["record_wait_attempts"], config["poll_seconds"])
        if render_record.get("mesh_sha256") != expected_mesh[item]:
            raise UpstreamFailure("renderer mesh SHA mismatch: " + item)
        source = render_root / "items" / f"{item}.npz"
        data = read_render(source, item, render_record.get("artifact_sha256"))
        descriptor = component_descriptors(data, cached[positions[item]], encode)
        if item in config["resource_item_sha256"]:
            resource = Path(config["resource_output"]) / f"{item}.npz"
            verify_resource_descriptor(descriptor, resource, item, config["resource_item_sha256"][item])
        destination = output / "items" / f"{item}.npz"
        np.savez_compressed(destination, item_id=np.asarray(item), **descriptor)
        record = {"item_id": item, "render_sha256": sha(source), "mesh_sha256": expected_mesh[item], "artifact_sha256": sha(destination),
                  "object_available": bool(data["object_available"].item()), "seconds": time.monotonic() - started}
        (output / "records" / f"{item}.json").write_text(json.dumps(record, indent=2) + "\n")
        seen.append(render_record)
        peak = torch.cuda.max_memory_allocated()
        if peak > config["max_vram_bytes"]:
            raise RuntimeError("GPU allocation cap exceeded")
        if (index + 1) % 16 == 0 or index + 1 == len(ids):
            (output / "progress.json").write_text(json.dumps({"rows": index + 1, "total": len(ids), "peak_allocated_bytes": peak}, indent=2) + "\n")
    final = None
    if config["mode"] == "full":
        final = validate_final_producer(render_root, config, seen, expected_mesh)
    for path, expected in config["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError("input changed during encoding: " + path)
    (output / "complete.json").write_text(json.dumps({"status": "completed", "rows": len(ids), "labels_read": False, "fit_performed": False,
        "records": [json.loads((output / "records" / f"{item}.json").read_text()) for item in ids], "seconds": time.monotonic()-started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "render_complete_sha256": sha(render_root / "complete.json") if final else None,
        "render_final_records_sha256": hashlib.sha256(json.dumps(final["records"], sort_keys=True).encode()).hexdigest() if final else None,
        "mode": config["mode"],
        "source_sha256": sha(__file__), "input_sha256": config["input_sha256"], "mask_dtype_note": "renderer mask fields are uint8; frozen descriptor helper internally converts slot_valid to bool before matched pooling and persists its original output dtypes."}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True)
    configuration = json.loads(Path(parser.parse_args().config).read_text())
    try:
        run(configuration)
    except BaseException as error:
        destination = Path(configuration["output"]); destination.mkdir(parents=True, exist_ok=True)
        (destination / "failure.json").write_text(json.dumps({"error": repr(error), "traceback": traceback.format_exc()}, indent=2) + "\n")
        raise
