"""Bounded synthetic training check; not model-quality or full-training evidence."""
import argparse
import gc
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.model import MultiViewNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--out', default='reports/training_step_smoke.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = []
    for family, size in [('convnext_tiny.fb_in22k_ft_in1k', 224),
                         ('convnext_small.fb_in22k_ft_in1k', 320),
                         ('convnext_base.fb_in22k', 320)]:
        torch.manual_seed(42)
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        model = MultiViewNet(64, 11, family, pretrained=False).to(args.device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        scaler = torch.amp.GradScaler('cuda', enabled=args.device == 'cuda')
        images = torch.randn(args.batch_size, 6, 3, size, size, device=args.device)
        geometry = torch.randn(args.batch_size, 64, device=args.device)
        target = torch.randint(0, 2, (args.batch_size, 11), device=args.device).float()
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=args.device == 'cuda'):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(images, geometry), target)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            assert torch.isfinite(norm)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        result = {'backbone': family, 'size': size, 'losses': losses,
                  'peak_cuda_bytes': torch.cuda.max_memory_allocated() if args.device == 'cuda' else None}
        results.append(result)
        print(json.dumps(result), flush=True)
        del model, optimizer, scaler, images, geometry, target, loss
        gc.collect()
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'device': args.device, 'batch_size': args.batch_size,
        'pretrained': False, 'synthetic_data': True, 'results': results,
        'scope': 'Two optimizer steps per architecture; no data pipeline, full training or T4 memory proof.'}, indent=2) + '\n')


if __name__ == '__main__':
    main()
