"""CPU-only two-pass SAM with exact restoration and one-pass RNG continuation."""
import math
import torch


def sam_step(model, optimizer, closure, rho=.05):
    if not math.isfinite(rho) or rho < 0:
        raise ValueError('Invalid SAM radius')
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or any(p.device.type != 'cpu' for p in parameters):
        raise ValueError('This implementation supports CPU heads only')
    if any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training for m in model.modules()):
        raise ValueError('Training BatchNorm is outside this matched protocol')
    before_rng = torch.random.get_rng_state()
    optimizer.zero_grad(set_to_none=True)
    first = closure()
    if first.numel() != 1 or not torch.isfinite(first):
        raise FloatingPointError('Invalid first loss')
    first.backward()
    after_rng = torch.random.get_rng_state()
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError('Invalid first gradient')
    norm = torch.linalg.vector_norm(torch.stack([g.norm(2) for g in gradients]))
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite gradient norm')
    originals = [p.detach().clone() for p in parameters]
    try:
        with torch.no_grad():
            for p in parameters:
                if p.grad is not None:
                    p.add_(p.grad, alpha=rho / (float(norm) + 1e-12))
        optimizer.zero_grad(set_to_none=True)
        torch.random.set_rng_state(before_rng)
        second = closure()
        if second.numel() != 1 or not torch.isfinite(second):
            raise FloatingPointError('Invalid perturbed loss')
        second.backward()
        if not any(p.grad is not None for p in parameters) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters):
            raise FloatingPointError('Invalid perturbed gradient')
    finally:
        with torch.no_grad():
            for p, original in zip(parameters, originals):
                p.copy_(original)
        torch.random.set_rng_state(after_rng)
    torch.nn.utils.clip_grad_norm_(parameters, 5, error_if_nonfinite=True)
    optimizer.step()
    return float(first.detach()), float(second.detach())
