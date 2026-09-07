"""Synthetic optimizer smoke only: no claim of classification quality."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.dino_stat_net import DinoStatNet

def main():
    torch.manual_seed(42);torch.set_num_threads(2)
    started=time.monotonic()
    model=DinoStatNet(5,image_size=384,unfreeze_blocks=4,
        backbone='vit_large_patch16_dinov3.lvd1689m').cuda().train()
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-5)
    images=torch.randn(1,6,3,384,384,device='cuda');geometry=torch.randn(1,5,device='cuda')
    tracked=model.backbone.blocks[-1].norm1.weight
    before=tracked.detach().clone();torch.cuda.reset_peak_memory_stats()
    logits=model(images,geometry)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.zeros_like(logits))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.backbone.blocks[0].norm1.weight.grad is None
    optimizer.step();difference=(tracked-before).abs().max().item()
    assert difference>0
    report={'synthetic_smoke_only':True,'seed':42,'shape':list(logits.shape),
        'prefix_tokens':model.backbone.num_prefix_tokens,'max_parameter_change':difference,
        'peak_memory_bytes':torch.cuda.max_memory_allocated(),'seconds':time.monotonic()-started}
    Path('reports/dinov3_training_smoke.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=='__main__':main()
