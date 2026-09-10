"""Registered label-free resource and numerical check of a dense TRELLIS VAE."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from scipy.ndimage import binary_dilation

from src.single19_trellis_isolated.encoder import SparseStructureEncoder
from src.single19_trellis_isolated.decoder import SparseStructureDecoder


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def errors(a, b):
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"mae": float(delta.mean()), "max_abs": float(delta.max()),
            "threshold_disagreement_fraction": float(np.mean((a > .5) != (b > .5)))}


def response_summary(occupancy, probability):
    occupied = occupancy.astype(bool)
    near = binary_dilation(occupied, structure=np.ones((3, 3, 3), bool)) & ~occupied
    far = ~(occupied | near)
    summary = {}
    for name, mask in (("occupied_removal", occupied), ("near_empty_addition", near), ("far_empty_addition", far)):
        values = (1 - probability)[mask] if name == "occupied_removal" else probability[mask]
        summary[name] = {"count": int(len(values)), "mean": float(values.mean()) if len(values) else 0.,
                         "p90": float(np.quantile(values, .9)) if len(values) else 0.,
                         "p99": float(np.quantile(values, .99)) if len(values) else 0.}
    return summary


def main(config_path):
    started = time.monotonic()
    config_sha = sha(config_path)
    cfg = json.loads(Path(config_path).read_text())
    for path, digest in cfg["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError("changed input: " + path)
    out = Path(cfg["output"])
    if out.exists():
        raise FileExistsError("resource output must be fresh")
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True  # Historical encoder used the PyTorch default.
    assert torch.cuda.is_available()
    free, total = torch.cuda.mem_get_info()
    assert free >= cfg["gates"]["minimum_free_gpu_bytes"]
    torch.cuda.set_per_process_memory_fraction(cfg["gates"]["max_gpu_allocated_bytes"] / total)
    torch.cuda.reset_peak_memory_stats()
    encoder = SparseStructureEncoder(1, 8, 2, [32, 128, 512], num_res_blocks_middle=2, use_fp16=True)
    encoder_state = load_file(cfg["encoder_checkpoint"])
    decoder_state = load_file(cfg["decoder_checkpoint"])
    assert len(encoder_state) == len(decoder_state) == 74
    encoder.load_state_dict(encoder_state, strict=True)
    decoder = SparseStructureDecoder(1, 8, 2, [512, 128, 32], num_res_blocks_middle=2, use_fp16=True)
    reference = SparseStructureDecoder(1, 8, 2, [512, 128, 32], num_res_blocks_middle=2, use_fp16=False)
    decoder.load_state_dict(decoder_state, strict=True)
    reference.load_state_dict(decoder_state, strict=True)
    models = (encoder, decoder, reference)
    for model in models:
        model.eval().requires_grad_(False).cuda()
    ids = pd.read_csv(cfg["cache_ids"], dtype={"item_id": str}).item_id.astype(str).tolist()
    assert len(ids) == len(set(ids)) == 3074
    cache = np.load(cfg["cache_latent"], mmap_mode="r", allow_pickle=False)
    assert cache.shape == (3074, 8, 16, 16, 16) and cache.dtype == np.float16
    records = json.loads(Path(cfg["cache_results"]).read_text())["records"]
    assert len(records) == 3074 and [r["id"] for r in records] == ids
    ranked = sorted(records, key=lambda r: (r["faces"], r["id"]))
    positions = np.linspace(0, len(ranked) - 1, 16).astype(int)
    expected_ids = [ranked[i]["id"] for i in positions]
    assert [r["id"] for r in cfg["selected"]] == expected_ids and len(set(expected_ids)) == 16
    location = {item: i for i, item in enumerate(ids)}
    module_spec = importlib.util.spec_from_file_location("resource16_voxelizer", cfg["voxelizer"])
    voxelizer = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(voxelizer)
    rows = []
    with torch.inference_mode():
        for selected in cfg["selected"]:
            before = time.monotonic()
            item, path = selected["id"], Path(selected["mesh"])
            assert sha(path) == selected["mesh_sha256"]
            with np.load(path, allow_pickle=False) as mesh:
                vertices, faces = mesh["vertices"], mesh["faces"]
                assert vertices.ndim == 2 and vertices.shape[1] == 3 and np.isfinite(vertices).all()
                assert faces.ndim == 2 and faces.shape[1] == 3 and len(faces) == selected["faces"]
                occupancy, covered = voxelizer.voxelize(vertices, faces)
            assert occupancy.shape == (64, 64, 64) and np.isin(occupancy, [0, 1]).all() and occupancy.any()
            z = encoder(torch.from_numpy(occupancy[None, None].astype(np.float32)).cuda(), sample_posterior=False)
            assert z.shape == (1, 8, 16, 16, 16) and z.dtype == torch.float32 and torch.isfinite(z).all()
            zfresh = z[0].cpu().numpy()
            zcache = np.array(cache[location[item]], copy=True)
            latent_exact = np.array_equal(zfresh.astype(np.float16), zcache)
            if cfg["gates"]["fresh_quantized_latent_equals_cache"] and not latent_exact:
                raise AssertionError("fresh quantized encoder cache mismatch: " + item)
            cached_tensor = torch.from_numpy(zcache[None].astype(np.float32)).cuda()
            cached_logits = decoder(cached_tensor)
            fresh_logits = decoder(z)
            reference_logits = reference(cached_tensor)
            repeated_logits = decoder(cached_tensor)
            for value in (cached_logits, fresh_logits, reference_logits, repeated_logits):
                assert value.shape == (1, 1, 64, 64, 64) and value.dtype == torch.float32 and torch.isfinite(value).all()
            assert torch.equal(cached_logits, repeated_logits)
            pc, pf, pr = [torch.sigmoid(v)[0, 0].cpu().numpy() for v in (cached_logits, fresh_logits, reference_logits)]
            quantization = errors(pc, pf)
            precision = errors(pc, pr)
            gate_pass = (quantization["mae"] <= cfg["gates"]["cached_vs_fresh_probability_mae_max"]
                         and quantization["max_abs"] <= cfg["gates"]["cached_vs_fresh_probability_max_error"]
                         and precision["mae"] <= cfg["gates"]["mixed_vs_fp32_probability_mae_max"]
                         and precision["max_abs"] <= cfg["gates"]["mixed_vs_fp32_probability_max_error"])
            artifact = out / (item + ".npz")
            np.savez_compressed(artifact, occupancy=occupancy, latent_fresh=zfresh, latent_cached=zcache,
                                logits_cached=cached_logits[0, 0].cpu().numpy(),
                                logits_fresh=fresh_logits[0, 0].cpu().numpy(),
                                logits_fp32=reference_logits[0, 0].cpu().numpy())
            row = {"id": item, "faces": selected["faces"], "covered_triangles": int(covered),
                   "occupied_voxels": int(occupancy.sum()), "latent_cache_exact": latent_exact,
                   "repeated_logits_exact": True, "quantization": quantization, "precision": precision,
                   "response": response_summary(occupancy, pc), "numerical_gate_passed": bool(gate_pass),
                   "artifact": str(artifact), "artifact_sha256": sha(artifact),
                   "seconds": time.monotonic() - before}
            rows.append(row)
            write_json(out / "progress.json", {"completed": len(rows), "last": row, "seconds": time.monotonic() - started})
            print(json.dumps({"completed": len(rows), "id": item, "numerical_gate_passed": gate_pass,
                              "seconds": row["seconds"], "precision_max_error": precision["max_abs"]}), flush=True)
    peak = torch.cuda.max_memory_allocated()
    assert len(rows) == 16 and peak <= cfg["gates"]["max_gpu_allocated_bytes"]
    for path, digest in cfg["input_sha256"].items():
        assert sha(path) == digest, path
    for selected in cfg["selected"]:
        assert sha(selected["mesh"]) == selected["mesh_sha256"]
    for row in rows:
        assert sha(row["artifact"]) == row["artifact_sha256"]
    assert sha(config_path) == config_sha
    write_json(out / "results.json", {"status": "completed", "rows": rows, "count": len(rows),
               "numerical_gates_passed": all(r["numerical_gate_passed"] for r in rows),
               "peak_gpu_allocated_bytes": peak, "peak_cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               "seconds": time.monotonic() - started, "config_sha256": config_sha,
               "source_sha256": sha(__file__), "input_sha256": cfg["input_sha256"],
               "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version},
               "limitations": ["Resource and numerical result only; no classifier or challenge score.",
                               "Raw triangle surface voxels at64cubed, not solid occupancy or continuous SDF.",
                               "Cached latent is fp16-quantized mean; FP32 reference upcasts the same stored checkpoint weights.",
                               "Repeatability is measured within this process; fresh-process replay is separate."]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
