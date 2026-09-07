"""Bounded local LoRA-SFT feasibility; this is not a VLM3 reproduction or score run."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.paths import build_file_index, resolve_split_dir
from src.pretrained_policy import require_open_weights


class LoRALinear(nn.Module):
    """Frozen linear plus alpha/r * B(A(x)); adapters accumulate in float32."""
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x):
        result = self.base(x)
        if self.enabled:
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b)
            result = result + (delta * self.scale).to(result.dtype)
        return result


def sparse_response_ce(hidden, labels, weight):
    """Exact full-vocabulary causal CE with ignored prompt/padding positions."""
    positions = labels[:, 1:] != -100
    if not positions.any():
        raise ValueError("No response tokens")
    chosen_hidden = hidden[:, :-1][positions]
    chosen_labels = labels[:, 1:][positions]
    logits = F.linear(chosen_hidden, weight).float()
    return F.cross_entropy(logits, chosen_labels)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def prepare_inputs(model, inputs):
    """Keep pretrained visual features detached; retain the original 3-axis RoPE."""
    with torch.no_grad():
        embeddings = model.model.embed_tokens(inputs.input_ids)
        pixels = inputs.pixel_values.to(model.visual.get_dtype())
        image_features = model.visual(pixels, grid_thw=inputs.image_grid_thw)
        image_mask = inputs.input_ids == model.config.image_token_id
        if int(image_mask.sum()) != len(image_features):
            raise ValueError("Image-token mismatch")
        embeddings = embeddings.masked_scatter(image_mask.unsqueeze(-1).expand_as(embeddings),
                                               image_features.to(embeddings.dtype))
        positions, _ = model.get_rope_index(inputs.input_ids, inputs.image_grid_thw,
                                             attention_mask=inputs.attention_mask)
    return embeddings, positions


def hidden_forward(model, inputs, use_cache=False):
    embeddings, positions = prepare_inputs(model, inputs)
    return model.model(inputs_embeds=embeddings, attention_mask=inputs.attention_mask,
                       position_ids=positions, use_cache=use_cache, return_dict=True)


def decode_bits(model, inputs, digit_ids, separator_id, cached=True):
    """Only images and a label-free prompt enter this function. No gold prefix."""
    if inputs.input_ids.shape[0] != 1 or not bool(inputs.attention_mask.all()):
        raise ValueError("Bounded decoder requires one unpadded example")
    embeddings, positions = prepare_inputs(model, inputs)
    output = model.model(inputs_embeds=embeddings, attention_mask=inputs.attention_mask,
                         position_ids=positions, use_cache=cached, return_dict=True)
    length = embeddings.shape[1]
    next_position = int(positions.max()) + 1
    mask = inputs.attention_mask
    history, probabilities, suffix = [], [], []
    for j in range(len(TARGET_COLUMNS)):
        logits = F.linear(output.last_hidden_state[:, -1], model.lm_head.weight[digit_ids]).float()
        probabilities.append(float(logits.softmax(-1)[0, 1]))
        bit = int(logits.argmax(-1)[0])
        history.append(bit)
        if j == len(TARGET_COLUMNS) - 1:
            break
        addition = torch.tensor([[digit_ids[bit], separator_id]], device=embeddings.device)
        if cached:
            mask = torch.cat([mask, torch.ones_like(addition)], dim=1)
            pos = torch.arange(next_position, next_position + 2, device=embeddings.device)
            output = model.model(input_ids=addition, attention_mask=mask,
                                 position_ids=pos[None, None, :].expand(3, 1, -1),
                                 past_key_values=output.past_key_values,
                                 cache_position=torch.arange(length, length + 2, device=embeddings.device),
                                 use_cache=True, return_dict=True)
            length += 2
            next_position += 2
        else:
            suffix.extend(addition[0].tolist())
            suffix_ids = torch.tensor([suffix], device=embeddings.device)
            suffix_embeddings = model.model.embed_tokens(suffix_ids)
            full_embeddings = torch.cat([embeddings, suffix_embeddings], dim=1)
            extra_positions = torch.arange(next_position, next_position + len(suffix), device=embeddings.device)
            full_positions = torch.cat([positions, extra_positions[None, None, :].expand(3, 1, -1)], dim=-1)
            output = model.model(inputs_embeds=full_embeddings,
                                 attention_mask=torch.ones(full_embeddings.shape[:2], device=embeddings.device, dtype=torch.long),
                                 position_ids=full_positions, use_cache=False, return_dict=True)
    return {"bits": history, "conditional_p_one": probabilities,
            "quality_matches_predicted_defects": history[-1] == int(not any(history[:-1]))}


def main():
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["output"])
    if (out / "results.json").exists():
        raise FileExistsError("Use a new run ID")
    require_open_weights(cfg["model"])
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    parts = [manifest["parts"][p]["ids"] for p in ("train", "calibration", "screen")]
    if list(map(len, parts)) != [1553, 500, 1021] or len(set(sum(parts, []))) != 3074:
        raise ValueError("Unexpected or overlapping split")
    train_ids = parts[0][:cfg["train_rows"]]
    if cfg["optimizer_steps"] * cfg["batch_size"] != len(train_ids):
        raise ValueError("Smoke must take one fixed pass over its train-only rows")
    labels = pd.read_csv(cfg["labels"]).set_index("item_id")
    if not labels.index.is_unique:
        raise ValueError("Duplicate label IDs")
    y = labels.loc[train_ids, TARGET_COLUMNS].to_numpy(np.int64)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary training targets")
    index = build_file_index(resolve_split_dir(Path(cfg["images"]), "train"), ".png")
    images = []
    for item_id in train_ids:
        with Image.open(index[item_id]) as source:
            images.append(source.convert("RGB"))
    prompt_text = Path(cfg["prompt"]).read_text().strip()
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    torch.cuda.set_per_process_memory_fraction(cfg["cuda_memory_fraction"])
    processor = AutoProcessor.from_pretrained(cfg["weights"], local_files_only=True,
        min_pixels=cfg["min_pixels"], max_pixels=cfg["max_pixels"])
    processor.tokenizer.padding_side = "right"
    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    responses = [" ".join(map(str, row)) + processor.tokenizer.eos_token for row in y]
    response_ids = [processor.tokenizer.encode(s, add_special_tokens=False) for s in responses]
    digit_ids = [processor.tokenizer.encode(s, add_special_tokens=False) for s in ("0", "1")]
    separator = processor.tokenizer.encode(" ", add_special_tokens=False)
    if any(len(x) != 1 for x in digit_ids) or len(separator) != 1:
        raise ValueError("Unexpected binary response tokenization")
    digit_ids = [x[0] for x in digit_ids]
    for row, tokens in zip(y, response_ids):
        if len(tokens) != 22 or tokens[::2] != [digit_ids[int(x)] for x in row]:
            raise ValueError("Response bit positions drifted")
        if tokens[1:-1:2] != separator * 10 or tokens[-1] != processor.tokenizer.eos_token_id:
            raise ValueError("Response separator/EOS drifted")
    dump(out / "input_contract.json", {"columns": TARGET_COLUMNS, "train_ids": train_ids,
        "manifest_sha256": sha(cfg["manifest"]), "prompt_sha256": sha(cfg["prompt"]),
        "digit_token_ids": digit_ids, "separator_token_id": separator[0],
        "response_tokens": 22, "supervised_tokens": "11 bits, 10 spaces, EOS; full-vocabulary next-token CE",
        "held_labels_in_model_inputs": False, "decode_conditioning": "previous model-predicted bits only"})
    started = time.monotonic()
    model = Qwen2VLForConditionalGeneration.from_pretrained(cfg["weights"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.requires_grad_(False)
    adapters = []
    for layer in model.model.layers:
        for name in cfg["target_modules"]:
            base = getattr(layer.self_attn, name)
            adapter = LoRALinear(base, cfg["rank"], cfg["alpha"])
            setattr(layer.self_attn, name, adapter)
            adapters.append(adapter)
    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    if any(not name.startswith("model.layers.") or not name.endswith(("lora_a", "lora_b")) for name in trainable_names):
        raise ValueError("Unexpected trainable backbone parameters")
    params = [p for p in model.parameters() if p.requires_grad]
    initial_adapters = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    def inputs_for(rows, training=False):
        texts = [prompt + responses[i] if training else prompt for i in rows]
        inputs = processor(text=texts, images=[images[i] for i in rows], padding=True, return_tensors="pt").to("cuda")
        if not training:
            return inputs, None
        targets = torch.full_like(inputs.input_ids, -100)
        for b, i in enumerate(rows):
            end = int(inputs.attention_mask[b].sum())
            start = end - len(response_ids[i])
            if inputs.input_ids[b, start:end].tolist() != response_ids[i]:
                raise ValueError("Prompt/response boundary not reproduced")
            targets[b, start:end] = inputs.input_ids[b, start:end]
        return inputs, targets

    model.eval()
    with torch.no_grad():
        probe_inputs, probe_targets = inputs_for([0, 1], training=True)
        initial_loss = float(sparse_response_ce(hidden_forward(model, probe_inputs).last_hidden_state,
                                                probe_targets, model.lm_head.weight))
        generation_inputs, _ = inputs_for([0])
        cached_decode = decode_bits(model, generation_inputs, digit_ids, separator[0])
        noncached = decode_bits(model, generation_inputs, digit_ids, separator[0], cached=False)
        cache_delta = float(np.max(np.abs(np.array(cached_decode["conditional_p_one"]) - noncached["conditional_p_one"])))
        cache_bits_match = cached_decode["bits"] == noncached["bits"]
        dump(out / "decode_preflight.json", {"cached": cached_decode, "full_prefix": noncached,
             "max_probability_delta": cache_delta, "bits_match": cache_bits_match,
             "decoder_used": "cached" if cfg["decode_cache"] else "full_prefix_recompute"})
        if cfg["decode_cache"] and (not cache_bits_match or cache_delta > .02):
            raise ValueError(f"Cached decoder differs materially from full-prefix replay: {cache_delta}")
        base_decode = cached_decode if cfg["decode_cache"] else noncached
        del probe_inputs, probe_targets, generation_inputs
    model.train()
    model.visual.eval()
    steps, first_gradient_norm = [], None
    for step in range(cfg["optimizer_steps"]):
        if time.monotonic() - started > cfg["deadline_seconds"]:
            raise TimeoutError("Bounded feasibility budget exhausted")
        rows = list(range(step * cfg["batch_size"], (step + 1) * cfg["batch_size"]))
        optimizer.zero_grad(set_to_none=True)
        step_started = time.monotonic()
        inputs, targets = inputs_for(rows, training=True)
        outputs = hidden_forward(model, inputs)
        loss = sparse_response_ce(outputs.last_hidden_state, targets, model.lm_head.weight)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite SFT loss")
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["gradient_clip"]))
        if not math.isfinite(grad_norm) or grad_norm == 0:
            raise FloatingPointError("Invalid or zero adapter gradient")
        if first_gradient_norm is None:
            first_gradient_norm = grad_norm
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise ValueError("Frozen weights acquired gradients")
        optimizer.step()
        torch.cuda.synchronize()
        record = {"step": step + 1, "loss": float(loss.detach()), "seconds": time.monotonic() - step_started,
                  "gradient_norm": grad_norm, "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        steps.append(record)
        print(json.dumps(record), flush=True)
        del inputs, targets, outputs, loss
    model.eval()
    with torch.no_grad():
        probe_inputs, probe_targets = inputs_for([0, 1], training=True)
        after_loss = float(sparse_response_ce(hidden_forward(model, probe_inputs).last_hidden_state,
                                              probe_targets, model.lm_head.weight))
        generation_inputs, _ = inputs_for([0])
        trained_decode = decode_bits(model, generation_inputs, digit_ids, separator[0], cached=cfg["decode_cache"])
        for adapter in adapters:
            adapter.enabled = False
        disabled_decode = decode_bits(model, generation_inputs, digit_ids, separator[0], cached=cfg["decode_cache"])
        reset_delta = float(np.max(np.abs(np.array(base_decode["conditional_p_one"]) - disabled_decode["conditional_p_one"])))
        if reset_delta != 0 or base_decode["bits"] != disabled_decode["bits"]:
            raise ValueError("Disabling adapter did not restore baseline exactly")
        for adapter in adapters:
            adapter.enabled = True
    weights = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    changed = sum(not torch.equal(value, initial_adapters[name]) for name, value in weights.items())
    if changed == 0:
        raise ValueError("No actual trainable weight change")
    models = Path(cfg["models"])
    models.mkdir(parents=True, exist_ok=False)
    torch.save({"adapters": weights, "config": cfg, "columns": TARGET_COLUMNS}, models / "adapter.pt")
    result = {"feasibility_only": True, "score": None, "train_rows": len(train_ids),
        "optimizer_steps": len(steps), "seconds": time.monotonic() - started,
        "step_seconds_median": float(np.median([r["seconds"] for r in steps])),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "trainable_parameters": sum(p.numel() for p in params),
        "adapter_modules": len(adapters), "changed_adapter_tensors": changed,
        "all_nonadapter_weights_frozen": True, "first_gradient_norm": first_gradient_norm,
        "first_two_train_rows_ce_before": initial_loss, "first_two_train_rows_ce_after": after_loss,
        "baseline_smoke_decode": base_decode, "trained_smoke_decode": trained_decode,
        "cached_vs_full_prefix_max_probability_delta": cache_delta,
        "decoder_used": "cached" if cfg["decode_cache"] else "full_prefix_recompute",
        "cache_validated": cfg["decode_cache"] and cache_bits_match and cache_delta <= .02,
        "disabled_adapter_vs_baseline_max_probability_delta": reset_delta,
        "steps": steps, "script_sha256": sha(__file__), "config_sha256": sha(args.config),
        "model_artifact": str(models / "adapter.pt"), "model_sha256": sha(models / "adapter.pt"),
        "torch_version": torch.__version__, "cuda_device": torch.cuda.get_device_name()}
    dump(out / "results.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("steps", "baseline_smoke_decode", "trained_smoke_decode")}), flush=True)


if __name__ == "__main__":
    main()
