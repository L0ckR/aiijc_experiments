"""Train-only transport/resource probe for a paired SigLIP KD continuation.

No calibration or held score is computed. Four optimizer updates per arm are
discarded; this probe measures the live descriptor interface and runtime.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from timm.layers import set_reentrant_ckpt

from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.nested_seven_gpu_producer_v2 import load_external
from scripts.train_nested_stack7_distill_r01 import cache_rows, loss_for_arm, read_labels, sha, write_json
from scripts.train_v2 import loader, seed_everything
from src.config import TARGET_COLUMNS
from src.data_v2 import MultiViewDatasetStrict
from src.dino_stat_net_v2 import DinoStatNetV2
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.precision_contract import apply_precision_contract, training_precision_contract
from src.tabular_pipeline import assemble, cleaned_geometry
from src.training_contracts import OptimizerUpdateAudit, accumulation_weight, microbatch_sizes


def descriptor(backbone, images):
    with torch.amp.autocast("cuda", dtype=torch.float16):
        tokens = backbone.forward_features(images.flatten(0, 1))
        assert backbone.num_prefix_tokens == 0
        pooled = backbone.forward_head(tokens, pre_logits=True)
        result = torch.cat([pooled, tokens.mean(1)], 1)
    return result.half().float().reshape(len(images), 6, 2304)


def main(config_path):
    cfg = json.loads(config_path.read_text())
    config_sha = sha(config_path)
    for path, digest in cfg["input_sha256"].items():
        assert sha(path) == digest, path
    assert cfg["rows"] == 32 and cfg["depths"] == [0, 4]
    out = Path(cfg["output"])
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    set_reentrant_ckpt(False)
    seed_everything(42)
    apply_precision_contract(training_precision_contract())
    plan = json.loads(Path(cfg["splits"]).read_text())["outer_splits"][0]
    dev = plan["dev_ids"]
    wanted = dev[:32]
    assert len(set(wanted)) == 32 and not set(wanted) & set(plan["cal_ids"] + plan["held_ids"])
    checkpoint = torch.load(cfg["old_student"], map_location="cpu", weights_only=False)
    assert checkpoint["outer"] == 0 and checkpoint["seed"] == 42 and checkpoint["arm"] == "stack7_kd"
    assert checkpoint["training_ids"] == dev
    frame = cleaned_geometry(assemble(Path(cfg["data_root"]), "train")[0])
    geometry = transform_geometry(frame, wanted, checkpoint["geometry_preprocessing"])
    cached = cache_rows(cfg["cache"], cfg["cache_ids"], wanted)
    image_index = {item: Path(cfg["image_root"]) / (item + ".png") for item in wanted}
    image_hashes = {item: sha(path) for item, path in image_index.items()}
    gf = pd.DataFrame(geometry, columns=checkpoint["geometry_preprocessing"]["columns"])
    gf.insert(0, "item_id", wanted)
    ds = MultiViewDatasetStrict(pd.DataFrame({"item_id": wanted}), image_index, gf, 384, False, "none")
    ds.transform = cache_transform(json.loads(Path(cfg["cache_config"]).read_text()))
    ld = loader(ds, 1, 2)
    cpu_head = FrozenViewHeadV2(2304, geometry.shape[1], width=256)
    cpu_head.load_state_dict(checkpoint["model"], strict=True)
    cpu_head.eval()
    with torch.inference_mode():
        cached_probability = cpu_head(torch.from_numpy(cached), torch.from_numpy(geometry)).sigmoid().numpy()
    started = time.monotonic()
    records = []
    first_raw = None
    for depth in cfg["depths"]:
        seed_everything(42)
        apply_precision_contract(training_precision_contract())
        model = DinoStatNetV2(geometry.shape[1], 384, False, depth, backbone=cfg["recipe"]["backbone"])
        load_external(model.backbone, cfg["recipe"])
        assert len(model.backbone.blocks) == 27 and model.backbone.num_features == 1152
        model.head.load_state_dict(checkpoint["model"], strict=True)
        model.backbone.set_grad_checkpointing(True)
        model.cuda().eval()
        actual = {name for name, param in model.backbone.named_parameters() if param.requires_grad}
        expected = {name for name, _ in model.backbone.named_parameters()
                    if depth and (name.startswith("norm.") or any(name.startswith(f"blocks.{i}.") for i in range(23, 27)))}
        assert actual == expected
        init_time = time.monotonic()
        live, probabilities = [], []
        with torch.inference_mode():
            for batch in ld:
                desc = descriptor(model.backbone, batch["images"].cuda())
                live.append(desc.cpu().numpy())
                probabilities.append(model.head(desc, batch["geometry"].cuda()).sigmoid().cpu().numpy())
        torch.cuda.synchronize()
        live = np.concatenate(live)
        raw = np.concatenate(probabilities)
        if first_raw is None:
            first_raw = raw.copy()
        init_difference = float(np.max(np.abs(raw - first_raw)))
        assert init_difference <= 1e-6
        cosine = (live * cached).sum(-1) / (np.linalg.norm(live, axis=-1) * np.linalg.norm(cached, axis=-1))
        np.savez_compressed(out / f"depth{depth}_initial.npz", item_id=np.asarray(wanted),
                            cached_descriptor=cached, live_descriptor=live,
                            cached_probability=cached_probability, live_probability=raw)
        write_json(out / f"depth{depth}_before_updates.json", {
            "rows": 32, "seconds": time.monotonic() - init_time,
            "descriptor_max_abs": float(np.abs(live - cached).max()),
            "descriptor_mean_abs": float(np.abs(live - cached).mean()),
            "descriptor_cosine_min": float(cosine.min()),
            "probability_max_abs": float(np.abs(raw - cached_probability).max()),
            "depth0_vs_current_initial_raw_max_abs": init_difference})
        # Training labels belong only to this outer dev. No evaluation labels enter.
        ydev = read_labels(cfg["labels"], dev)
        hard = torch.from_numpy(ydev[:32]).float().cuda()
        with np.load(cfg["teacher"], allow_pickle=False) as archive:
            assert archive["o0_item_id"].astype(str).tolist() == dev
            teacher = torch.from_numpy(archive["o0_teacher_target_t2"][:32].copy()).cuda()
        pw = torch.from_numpy(np.sqrt((len(dev) - ydev.sum(0)) / np.maximum(ydev.sum(0), 1)).clip(.75, 6).astype(np.float32)).cuda()
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        groups = [{"params": model.head.parameters(), "lr": 5e-5}]
        if depth:
            groups.insert(0, {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 1e-5})
        opt = torch.optim.AdamW(groups, weight_decay=.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        sizes = microbatch_sizes(32, 1)
        audit = OptimizerUpdateAudit()
        seed_everything(42)
        model.train()
        model.backbone.eval()
        torch.cuda.reset_peak_memory_stats()
        train_time = time.monotonic()
        first_gradients = None
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(ld):
            logits = model(batch["images"].cuda(), batch["geometry"].cuda())
            loss = loss_for_arm(logits, hard[step:step+1], teacher[step:step+1], criterion, "stack7_kd", 2.)
            assert torch.isfinite(loss)
            scaler.scale(loss * accumulation_weight(step, sizes, 8)).backward()
            if (step + 1) % 8 == 0:
                scaler.unscale_(opt)
                if first_gradients is None:
                    first_gradients = {}
                    for index in range(23, 27) if depth else []:
                        gradients = [p.grad.float() for p in model.backbone.blocks[index].parameters() if p.grad is not None]
                        norm = float(torch.sqrt(sum(g.square().sum() for g in gradients)))
                        assert np.isfinite(norm) and norm > 0
                        first_gradients[str(index)] = norm
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                assert torch.isfinite(norm) and norm > 0
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                audit.record_scaler(before, scaler.get_scale())
                assert audit.skipped == 0
                opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        assert audit.successful == 4
        record = {"depth": depth, "rows": 32, "training_seconds": time.monotonic() - train_time,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "updates": audit.as_dict(),
                  "trainable_backbone_parameters": sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
                  "trainable_backbone_names": sorted(actual), "first_gradient_norms": first_gradients,
                  "initial": json.loads((out / f"depth{depth}_before_updates.json").read_text())}
        records.append(record)
        write_json(out / "partial_results.json", records)
        print(json.dumps({k: v for k, v in record.items() if k != "trainable_backbone_names"}), flush=True)
        del model, opt, scaler, logits, loss
        gc.collect()
        torch.cuda.empty_cache()
    assert sha(config_path) == config_sha
    for path, digest in cfg["input_sha256"].items():
        assert sha(path) == digest, path
    write_json(out / "results.json", {"status": "completed", "scope": "train-only resource/transport probe; no model score or reusable fitted checkpoint",
               "records": records, "image_hashes": image_hashes, "seconds": time.monotonic()-started,
               "config_sha256": config_sha, "source_sha256": sha(__file__),
               "precision_contract": training_precision_contract(), "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
