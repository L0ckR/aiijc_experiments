"""Frozen, task-conditioned Qwen3-VL features; labels are never read."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import build_file_index, resolve_split_dir


PROMPT = """These are six normal-map views of the SAME 3D model. The colors encode surface normals, not paint or texture. The six views are not six separate objects. Examine the object's meaning, shape, surface detail, visibility, and relationship between parts.
Quality criteria: simple means a geometric primitive, flat extrusion or extruded logo; lowpoly means insufficient polygon detail with facets on surfaces that should be smooth; noisy means irregular scanning noise; artifacts means broken or distorted surfaces; abstract means text, charts, print supports or Minecraft-like meaningless forms; scale means poorly framed or indistinguishable details; partial means parts hidden by a wall or visible from only one direction; set means unrelated disconnected objects; open means hollow or sheet-like surfaces without volume; intersection means objects strongly penetrating each other. Naturally thin anatomical parts, logically related objects and decorative lettering on a coherent object require semantic context. A good model has none of these defects.
Assess the object type and all of these criteria from the views. Describe the evidence before deciding its quality."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cache")
    parser.add_argument("--repeat-check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["output"])
    cache = Path(args.cache or cfg["cache"])
    if cache.exists():
        raise FileExistsError("Use a fresh feature cache")
    cache.mkdir(parents=True)
    started = time.monotonic()
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    ids = sum([manifest["parts"][p]["ids"] for p in ("train", "calibration", "screen")], [])
    if len(ids) != 3074 or len(set(ids)) != len(ids):
        raise ValueError("Unexpected fixed manifest")
    known_ids_manifest = ids[:16]
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str})
    fold0 = folds.loc[folds.fold == 0, "item_id"].tolist()
    if len(fold0) != 3003 or set(fold0) & set(ids):
        raise ValueError("Fold0 must be3003 disjoint known3074")
    ids = known_ids_manifest + fold0
    if args.limit:
        raise ValueError("No partial fold0 runs")
    index = build_file_index(resolve_split_dir(Path("data/AIC_data"), "train"), ".png")
    if not set(ids) <= set(index):
        raise ValueError("Missing original normal-map images")
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    torch.cuda.set_per_process_memory_fraction(.72)
    processor = AutoProcessor.from_pretrained(cfg["weights"], local_files_only=True,
        min_pixels=cfg["min_pixels"], max_pixels=cfg["max_pixels"])
    processor.tokenizer.padding_side = "right"
    model = Qwen3VLForConditionalGeneration.from_pretrained(cfg["weights"],
        torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").cuda().eval()
    model.requires_grad_(False)
    # The vocabulary projection is irrelevant for features and expensive at all positions.
    model.lm_head = torch.nn.Identity()
    if model.config.text_config.hidden_size != 2560:
        raise ValueError("Unexpected Qwen3-VL-2B hidden dimension")
    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    (cache / "prompt.txt").write_text(PROMPT + "\n")
    (cache / "config.json").write_text(json.dumps({**cfg, "limit": args.limit,
        "descriptor": ["last_nonpadding_prompt_token", "last_eight_nonpadding_text_tokens_mean", "image_tokens_mean_at_last_language_layer"],
        "labels_read": False, "lm_head_identity": True}, indent=2) + "\n")
    features = np.lib.format.open_memmap(cache / "features.npy", mode="w+", dtype=np.float16,
                                        shape=(len(ids), 3, 2560))
    repeat_delta, input_shapes = None, []
    known = np.load(Path(cfg["known_cache"]) / "features.npy")
    known_ids = pd.read_csv(Path(cfg["known_cache"]) / "ids.csv").item_id.tolist()
    if ids[:16] != known_ids or known.shape != (16, 3, 2560):
        raise ValueError("Known smoke IDs/shape mismatch")
    known_max_delta = 0.0
    with torch.inference_mode():
        for start in range(0, len(ids), cfg["batch_size"]):
            batch_ids = ids[start:start + cfg["batch_size"]]
            images = []
            for item in batch_ids:
                with Image.open(index[item]) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(text=[prompt] * len(images), images=images,
                               padding=True, return_tensors="pt").to("cuda")
            output = model.model(**inputs, output_hidden_states=False, use_cache=False, return_dict=True)
            hidden = output.last_hidden_state
            if start == 0 and args.repeat_check:
                again = model.model(**inputs, output_hidden_states=False, use_cache=False, return_dict=True)
                repeat_delta = float((hidden - again.last_hidden_state).abs().max())
                if repeat_delta != 0:
                    raise RuntimeError(f"Non-deterministic feature replay: {repeat_delta}")
                del again
            if time.monotonic() - started > cfg["max_seconds"]:
                raise TimeoutError("Predeclared smoke deadline exceeded")
            desc = []
            for b in range(len(images)):
                valid = inputs.attention_mask[b].bool()
                image_mask = (inputs.input_ids[b] == model.config.image_token_id) & valid
                text_mask = valid & ~image_mask
                text_positions = torch.nonzero(text_mask, as_tuple=True)[0][-8:]
                if image_mask.sum() == 0 or len(text_positions) != 8:
                    raise ValueError("Missing image or prompt tokens")
                end = torch.nonzero(valid, as_tuple=True)[0][-1]
                desc.append(torch.stack([hidden[b, end].float(), hidden[b, text_positions].float().mean(0),
                                          hidden[b, image_mask].float().mean(0)]))
            values = torch.stack(desc).cpu().numpy()
            if not np.isfinite(values).all() or (np.linalg.norm(values.reshape(len(values), -1), axis=1) == 0).any():
                raise FloatingPointError("Invalid semantic features")
            if start < 16:
                n = min(len(values), 16 - start)
                delta = float(np.abs(values[:n].astype(np.float16).astype(np.float32) - known[start:start+n].astype(np.float32)).max())
                known_max_delta = max(known_max_delta, delta)
                if delta > cfg["known_replay_tolerance"]:
                    raise ValueError(f"Known16 replay mismatch: {delta}")
            features[start:start + len(values)] = values
            if start == 0:
                input_shapes.append({"tensor_shapes": {k: list(v.shape) for k, v in inputs.items()}, "image_tokens_per_row": (inputs.input_ids == model.config.image_token_id).sum(1).tolist(), "image_grid_thw": inputs.image_grid_thw.tolist()})
            del output, hidden, inputs
            if start % 64 == 0 or start + len(values) == len(ids):
                features.flush()
                print(json.dumps({"rows": start + len(values), "total": len(ids), "seconds": time.monotonic() - started,
                                  "peak_allocated_bytes": torch.cuda.max_memory_allocated()}), flush=True)
    features.flush()
    np.save(cache / "fold0_only.npy", np.asarray(features[16:]))
    del features
    (cache / "fold0_only.npy").replace(cache / "features.npy")
    features = np.load(cache / "features.npy", mmap_mode="r")
    ids = ids[16:]
    pd.DataFrame({"item_id": ids}).to_csv(cache / "ids.csv", index=False)
    result = {"known16_max_abs_delta": known_max_delta, "rows": len(ids), "shape": list(features.shape), "finite": True, "labels_read": False,
              "seconds": time.monotonic() - started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "repeat_max_abs_delta": repeat_delta, "initial_input_shapes": input_shapes,
              "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
              "manifest_sha256": hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest(),
              "model": cfg["model"], "revision": cfg["revision"],
              "cache": str(cache), "extraction_only": True}
    (cache / "complete.json").write_text(json.dumps(result, indent=2) + "\n")
    target = out / ("smoke_results.json" if args.limit else "results.json")
    if target.exists():
        raise FileExistsError("Report already exists")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
