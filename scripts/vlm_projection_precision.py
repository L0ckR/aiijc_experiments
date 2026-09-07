"""Paired BF16/FP32 answer projection on the same frozen SFT hidden states."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.vlm_sft_feasibility import LoRALinear, dump, sha
from scripts.vlm_sft_packed import packed_hidden
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, optimize_thresholds
from src.paths import build_file_index, resolve_split_dir
from src.pretrained_policy import require_open_weights


def paired_projection(hidden, binary_weight):
    """Change only accumulation/output precision of the final two-token matmul."""
    if binary_weight.shape != (2, hidden.shape[-1]):
        raise ValueError("Expected two vocabulary rows matching hidden width")
    old = F.linear(hidden, binary_weight).float().softmax(-1)[..., 1]
    new = F.linear(hidden.float(), binary_weight.float()).softmax(-1)[..., 1]
    return old, new


def main():
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["output"])
    if (out / "results.json").exists():
        raise FileExistsError("Use a fresh report directory")
    original = json.loads(Path(cfg["source_config"]).read_text())
    parts = json.loads(Path(original["manifest"]).read_text())["parts"]
    ids = parts["calibration"]["ids"] + parts["screen"]["ids"]
    if len(parts["calibration"]["ids"]) != 500 or len(ids) != 1521 or len(set(ids)) != 1521:
        raise ValueError("Fixed held-part manifest changed")
    frame = pd.read_csv(original["labels"], dtype={"item_id": str}).set_index("item_id")
    y = frame.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    index = build_file_index(resolve_split_dir(Path(original["images"]), "train"), ".png")
    require_open_weights(original["model"])
    started = time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(original["cuda_memory_fraction"])
    processor = AutoProcessor.from_pretrained(
        original["weights"], local_files_only=True,
        min_pixels=original["min_pixels"], max_pixels=original["max_pixels"],
    )
    processor.tokenizer.padding_side = "right"
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": Path(original["prompt"]).read_text().strip()}
    ]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    texts = [processor.apply_chat_template(
        messages + [{"role": "user", "content": [{"type": "text", "text": question}]}],
        tokenize=False, add_generation_prompt=True,
    ) for question in original["questions"]]
    if any(not text.startswith(prefix) for text in texts):
        raise ValueError("Shared prefix differs")
    branches = [processor.tokenizer.encode(text[len(prefix):], add_special_tokens=False) for text in texts]
    digits = [processor.tokenizer.encode(bit, add_special_tokens=False) for bit in ("0", "1")]
    if any(len(digit) != 1 for digit in digits):
        raise ValueError("Binary responses must be single tokens")
    digits = [digit[0] for digit in digits]
    old_contract = json.loads((Path(original["output"]) / "input_contract.json").read_text())
    if [len(b) for b in branches] != old_contract["branch_lengths"] or digits != old_contract["digit_ids"]:
        raise ValueError("Original input contract mismatch")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        original["weights"], local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda()
    model.requires_grad_(False)
    for layer in model.model.layers:
        for name in original["target_modules"]:
            setattr(layer.self_attn, name, LoRALinear(
                getattr(layer.self_attn, name), original["rank"], original["alpha"]
            ))
    model.eval()
    adapter_parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    binary_weight = model.lm_head.weight[digits]
    rows = []
    source_hashes = {"runner": sha(__file__), "config": sha(args.config),
                     "source_config": sha(cfg["source_config"]),
                     "packed_helper": sha("scripts/vlm_sft_packed.py"),
                     "lora_helper": sha("scripts/vlm_sft_feasibility.py"),
                     "manifest": sha(original["manifest"]), "labels": sha(original["labels"])}
    for seed in cfg["seeds"]:
        adapter = Path(original["models"]) / f"adapter_{seed}.pt"
        state = torch.load(adapter, map_location="cpu", weights_only=True)
        if state["seed"] != seed or state["columns"] != TARGET_COLUMNS or set(state["adapters"]) != set(adapter_parameters):
            raise ValueError("Saved adapter contract mismatch")
        with torch.no_grad():
            for name, parameter in adapter_parameters.items():
                parameter.copy_(state["adapters"][name])
        old_path = Path(original["output"]) / f"seed{seed}.npz"
        old = np.load(old_path, allow_pickle=False)
        if old["ids"].astype(str).tolist() != ids or not np.array_equal(old["labels"], y):
            raise ValueError("Original predictions differ in ID or label order")
        source_hashes[f"adapter_{seed}"] = sha(adapter)
        source_hashes[f"original_predictions_{seed}"] = sha(old_path)
        p_old, p_new = [], []
        with torch.no_grad():
            for start in range(0, len(ids), original["inference_batch_size"]):
                if time.monotonic() - started > cfg["deadline_seconds"]:
                    raise TimeoutError("Projection diagnostic exceeded its inference budget")
                batch = ids[start:start + original["inference_batch_size"]]
                images = []
                for item in batch:
                    with Image.open(index[item]) as image:
                        images.append(image.convert("RGB"))
                inputs = processor(text=[prefix] * len(batch), images=images, padding=True,
                                   return_tensors="pt").to("cuda")
                hidden = packed_hidden(model, inputs, branches)
                before, after = paired_projection(hidden, binary_weight)
                p_old.append(before.cpu().numpy())
                p_new.append(after.cpu().numpy())
                if start % 128 == 0:
                    progress = {"seed": seed, "rows": start + len(batch), "total": len(ids),
                                "seconds": time.monotonic() - started}
                    dump(out / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
                del hidden, inputs, before, after
        before, after = np.concatenate(p_old), np.concatenate(p_new)
        replay_delta = float(np.max(np.abs(before - old["probabilities"])))
        if replay_delta > cfg["replay_tolerance"]:
            dump(out / "replay_failure.json", {"seed": seed, "max_abs": replay_delta})
            raise ValueError("BF16 control did not reproduce saved predictions")
        summaries = {}
        for arm, probabilities in [("bf16", before), ("fp32_projection", after)]:
            if not np.isfinite(probabilities).all():
                raise FloatingPointError("Nonfinite projected probabilities")
            thresholds = optimize_thresholds(y[:500], probabilities[:500])
            binary = probabilities[500:] >= thresholds
            summaries[arm] = {"metrics": competition_score(y[500:], binary),
                "quality_ap": float(average_precision_score(y[500:, -1], probabilities[500:, -1])),
                "unique_screen_probabilities": {name: len(np.unique(probabilities[500:, j]))
                                                for j, name in enumerate(TARGET_COLUMNS)},
                "thresholds": thresholds.tolist()}
        np.savez_compressed(out / f"seed{seed}.npz", ids=np.array(ids), columns=np.array(TARGET_COLUMNS),
                            labels=y, bf16_probabilities=before, probabilities=after,
                            thresholds=np.array(summaries["fp32_projection"]["thresholds"]))
        row = {"seed": seed, "arms": summaries, "bf16_replay_max_abs": replay_delta,
               "delta_score": summaries["fp32_projection"]["metrics"]["score"] - summaries["bf16"]["metrics"]["score"]}
        rows.append(row)
        dump(out / "results.json", {"complete": False, "records": rows})
        print(json.dumps(row), flush=True)
    dump(out / "results.json", {"complete": True, "records": rows,
        "seconds": time.monotonic() - started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "source_sha256": source_hashes,
        "protocol": "No training. Same hidden states, binary weight rows and original batch8; only final matmul precision changes. Each arm fits thresholds only on calibration500; screen1021 reused, no HPO."})
    dump(out / "progress.json", {"stage": "completed", "seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
