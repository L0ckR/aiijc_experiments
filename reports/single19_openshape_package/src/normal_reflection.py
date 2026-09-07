"""Opt-in normal-map reflection that preserves the renderer's white background."""
import math

import torch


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
