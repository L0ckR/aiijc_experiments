from __future__ import annotations

import numpy as np
import torch


def multiview_gradcam(model, images: torch.Tensor, geometry: torch.Tensor, target_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return six normalized CAMs and class probabilities for one object."""
    activations, gradients = [], []
    target_layer = model.backbone.stages[-1].blocks[-1]

    def capture(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(capture)
    model.zero_grad(set_to_none=True)
    logits = model(images, geometry); logits[0, target_index].backward(); handle.remove()
    activation, gradient = activations[0], gradients[0]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cams = torch.relu((weights * activation).sum(1, keepdim=True))
    cams = torch.nn.functional.interpolate(cams, size=images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cams = cams.detach().float().cpu().numpy()
    cams = (cams - cams.min(axis=(1, 2), keepdims=True)) / (np.ptp(cams, axis=(1, 2), keepdims=True) + 1e-8)
    return cams, torch.sigmoid(logits).detach().float().cpu().numpy()[0]
