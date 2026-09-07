# DORA standalone encoder: BLOCKED as an execution-ready gate

This is **Seed3D Dora-VAE**, the CVPR2025 3D shape VAE, not NVIDIA's DoRA low-rank adapter. The official repository explicitly provides the checkpoint downloader. Code license is Apache-2.0 and the official HF checkpoint card independently declares Apache-2.0, so checkpoint-license ambiguity is resolved. [Official repository](https://github.com/Seed3D/Dora), [official weights](https://huggingface.co/Seed3D/Dora-VAE-1.1).

Exact pins: code `a166e21e900cf1e1230a67db2efc8b5a2c022e7d`; HF revision `7187b01c78e1bd4a2ddf8301f145f5dc98ac2c22`; `dora_vae_1_1.ckpt`, 2,242,846,617 bytes, LFS SHA256 `13e1d66f690c9c3f8e2a584af0966060a06175aa63525a6e3f33d1f00ad9ce84`. Only source/config/card/API metadata was fetched; no checkpoint bytes or GPU work.

Two input tensors contain uniform and sharp-edge samples, each `[B,32768,6]` XYZ+normal. The encoder has two cross-attention blocks and eight self-attention blocks, width768/12heads. The16-layer latent decoder and occupancy/TSDF query decoder are unnecessary for classification. Use deterministic posterior mean, not posterior sampling. Important source detail: `split='val'` selects1024 FPS points from each branch, yielding2048 tokens. Changing config `num_latents=256` does **not** reduce this when `use_downsample=true`. Call `model.encoder(..., split='val')` directly or initialize `model.split='val'` before `encode`; its normal full-forward path sets that attribute. [Pinned encoder](https://github.com/Seed3D/Dora/blob/a166e21e900cf1e1230a67db2efc8b5a2c022e7d/pytorch_lightning/craftsman/models/autoencoders/michelangelo_autoencoder.py).

No measured minimum VRAM exists from this metadata-only audit. Approximate encoder size is71M parameters, about0.133GiB inFP16 before activations/workspace; this is a weight-storage lower bound, not runnable peak. A materialized FP32 cross-attention score tensor at native size alone is3GiB; silently falling back to dense math is risky. Source `use_flash=true` calls PyTorch SDPA, not an unconditional third-party FlashAttention2 kernel. Plan batch1/fp16/inference-only with explicitly required efficient SDPA, cap8GiB/free9GiB, then record actual peak. T4 lacks nativeBF16; do not copy the trainingREADME bf16 advice. Encoder-only inference plausibly fits16GiB, but unsupported efficient backend or peak above cap means smoke failure, not an automatic token-count change. No decoder/marching-cubes allocation is needed.

The official preprocessing converts meshes to watertight and normalizes them. Authors warn that non-watertight normals and sharp-edge sampling can fail. For our task, repairing geometry can remove `open` and alter intersection/noisy evidence. Therefore do not apply that conversion. A train-only raw-mesh sampler preserving boundaries, nonmanifold cases, original normals and separate raw-scale statistics must be specified/tested first. Passing repaired samples is not a faithful gate for our labels. Locally native torch_cluster is also unavailable; no environment installation occurred. [Official preprocessing warning](https://github.com/Seed3D/Dora/blob/a166e21e900cf1e1230a67db2efc8b5a2c022e7d/sharp_edge_sampling/README.md).

## Future smoke commands — NOT executed

Only after a defect-preserving sample contract, native dependency environment and explicit GPU slot are approved. Use an isolated official Python3.10/PyTorch2.4.0 CUDA12.1 environment with matching torch-cluster; do not install the full rendering stack into a running job. The official unpinned download.py should be replaced with this exact bounded download on the future Colab host:

```python
from huggingface_hub import hf_hub_download
checkpoint = hf_hub_download(
    'Seed3D/Dora-VAE-1.1', 'dora_vae_1_1.ckpt',
    revision='7187b01c78e1bd4a2ddf8301f145f5dc98ac2c22')
# Verify2,242,846,617bytes and full SHA13e1d66f... before deserialization.
```

From the exact repository checkout's `pytorch_lightning` directory, in that existing isolated environment, the following is the encoder-only core. `DORA_CHECKPOINT` and `DORA_SAMPLE` must point to explicitly staged verified files. This core is not a ready launcher: a shared-lease/free-memory/deadline wrapper and sample manifest checks are prerequisites.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python - <<'PY'
import os, hashlib, numpy as np, torch
from pathlib import Path
from omegaconf import OmegaConf
from craftsman.models.autoencoders.michelangelo_autoencoder import MichelangeloAutoencoder
path = Path(os.environ['DORA_CHECKPOINT'])
assert path.stat().st_size == 2242846617
with path.open('rb') as f:
    assert hashlib.file_digest(f, 'sha256').hexdigest() == '13e1d66f690c9c3f8e2a584af0966060a06175aa63525a6e3f33d1f00ad9ce84'
config = OmegaConf.load('configs/shape-autoencoder/Dora-VAE-test.yaml').system.shape_model
config.pretrained_model_name_or_path = ''
model = MichelangeloAutoencoder(config).eval().requires_grad_(False)
# Fail closed if official checkpoint needs unsupported pickle globals.
ckpt = torch.load(path, map_location='cpu', weights_only=True)
raw = ckpt.get('state_dict', ckpt)
state = {k[len('shape_model.'):]: v for k,v in raw.items() if k.startswith('shape_model.')}
model.load_state_dict(state, strict=True)
encoder, pre_kl = model.encoder, model.pre_kl
# Decoder stays on CPU, then is freed. Only these two submodules go to GPU.
del model, state, raw, ckpt
assert torch.cuda.mem_get_info()[0] >= 9 * 1024**3
torch.cuda.set_per_process_memory_fraction(8 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
encoder.cuda(); pre_kl.cuda()
with np.load(os.environ['DORA_SAMPLE'], allow_pickle=False) as z:
    coarse = torch.from_numpy(z['coarse'].copy()).float().cuda()
    sharp = torch.from_numpy(z['sharp'].copy()).float().cuda()
assert coarse.shape == sharp.shape == (1,32768,6)
assert torch.isfinite(coarse).all() and torch.isfinite(sharp).all()
np.random.seed(42); torch.manual_seed(42); torch.cuda.reset_peak_memory_stats()
from torch.nn.attention import sdpa_kernel, SDPBackend
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
    h = encoder(coarse[...,:3], sharp[...,:3], coarse[...,3:], sharp[...,3:], split='val')
    mean = pre_kl(h).chunk(2, dim=-1)[0]
    assert h.shape == (1,2048,768) and mean.shape == (1,2048,64)
    assert torch.isfinite(mean).all()
torch.cuda.synchronize()
print({'peak_bytes':torch.cuda.max_memory_allocated(), 'posterior_mean_shape':list(mean.shape)})
PY
```

This is only a future shape/memory smoke, not a classification experiment. It still requires actual strict-checkpoint compatibility and native backend verification. A frozen-vs-finetuned joint11-label gate would require prepared deterministic raw uniform/sharp samples, unchanged raw scale features,1553/500/1021 split, seeds42/43 and calibration-only thresholds. No such GPU job was prepared or armed by this audit.
