"""Opt-in normal-map reflection that preserves the renderer's white background."""
import math

import torch


def flip_normalized_foreground(images, mean, std):
    """Reflect normalized (..., 3, H, W) uint8-origin maps, retaining white pixels."""
    if images.ndim < 3 or images.shape[-3] != 3 or not images.is_floating_point():
        raise ValueError('Expected floating normalized (..., 3, H, W) normal maps')
    shape = (1,) * (images.ndim - 3) + (3, 1, 1)
    means = images.new_tensor(mean).reshape(shape)
    scales = images.new_tensor(std).reshape(shape)
    reflected = images.flip(-1).clone()
    # Training resizes uint8 images before normalization. Rounding restores
    # their mask exactly instead of making the 245 boundary depend on FP error.
    pixels = ((reflected * scales + means) * 255).round()
    foreground = (pixels < 245).any(dim=-3)
    red = reflected.select(-3, 0)
    inverted = (1 - 2 * mean[0]) / std[0] - red
    red.copy_(torch.where(foreground, inverted, red))
    return reflected


class RandomForegroundNormalFlip(torch.nn.Module):
    def __init__(self, probability=0.5):
        super().__init__()
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Reflection probability must be in [0, 1]')
        self.probability = probability

    def forward(self, image):
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError('Expected a three-channel CHW normal map')
        if image.dtype != torch.uint8:
            raise ValueError('Apply reflection to uint8 pixels before normalization')
        if self.probability == 0 or torch.rand(()) >= self.probability:
            return image
        reflected = image.flip(-1).clone()
        foreground = (reflected < 245).any(dim=0)
        reflected[0] = torch.where(foreground, 255 - reflected[0], reflected[0])
        return reflected
