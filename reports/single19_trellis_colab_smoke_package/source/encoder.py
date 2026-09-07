"""Pinned TRELLIS SparseStructureEncoder, isolated from renderers and decoders.

Source commit: 442aa1e1afb9014e80681d3bf604e8d728a86ee7.  Only imports needed
by the encoder are inlined verbatim in behaviour; no sparse module, decoder,
renderer, or GPU code is imported.
"""
from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type(x.dtype)


class ChannelLayerNorm32(LayerNorm32):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dimensions = x.dim()
        x = x.permute(0, *range(2, dimensions), 1).contiguous()
        x = super().forward(x)
        return x.permute(0, dimensions - 1, *range(1, dimensions - 1)).contiguous()


def zero_module(module: nn.Module) -> nn.Module:
    for parameter in module.parameters():
        parameter.detach().zero_()
    return module


def _convert_conv(module: nn.Module, dtype: torch.dtype) -> None:
    if isinstance(module, nn.Conv3d):
        for parameter in module.parameters():
            parameter.data = parameter.data.to(dtype)


def norm_layer(norm_type: str, channels: int) -> nn.Module:
    if norm_type == "layer":
        return ChannelLayerNorm32(channels)
    if norm_type == "group":
        return nn.GroupNorm(32, channels)
    raise ValueError(f"Invalid norm type {norm_type}")


class ResBlock3d(nn.Module):
    def __init__(self, channels: int, out_channels: Optional[int] = None, norm_type: str = "layer"):
        super().__init__()
        out_channels = out_channels or channels
        self.norm1 = norm_layer(norm_type, channels)
        self.norm2 = norm_layer(norm_type, out_channels)
        self.conv1 = nn.Conv3d(channels, out_channels, 3, padding=1)
        self.conv2 = zero_module(nn.Conv3d(out_channels, out_channels, 3, padding=1))
        self.skip_connection = nn.Conv3d(channels, out_channels, 1) if channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        h = F.silu(self.norm2(h))
        return self.conv2(h) + self.skip_connection(x)


class DownsampleBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SparseStructureEncoder(nn.Module):
    def __init__(self, in_channels: int, latent_channels: int, num_res_blocks: int,
                 channels: list[int], num_res_blocks_middle: int = 2,
                 norm_type: Literal["group", "layer"] = "layer", use_fp16: bool = False):
        super().__init__()
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.input_layer = nn.Conv3d(in_channels, channels[0], 3, padding=1)
        self.blocks = nn.ModuleList()
        for index, channel in enumerate(channels):
            self.blocks.extend(ResBlock3d(channel, channel, norm_type) for _ in range(num_res_blocks))
            if index < len(channels) - 1:
                self.blocks.append(DownsampleBlock3d(channel, channels[index + 1]))
        self.middle_block = nn.Sequential(*(ResBlock3d(channels[-1], channels[-1], norm_type)
                                            for _ in range(num_res_blocks_middle)))
        self.out_layer = nn.Sequential(norm_layer(norm_type, channels[-1]), nn.SiLU(),
                                       nn.Conv3d(channels[-1], latent_channels * 2, 3, padding=1))
        if use_fp16:
            self.blocks.apply(lambda module: _convert_conv(module, torch.float16))
            self.middle_block.apply(lambda module: _convert_conv(module, torch.float16))

    def forward(self, x: torch.Tensor, sample_posterior: bool = False,
                return_raw: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.input_layer(x).type(self.dtype)
        for block in self.blocks:
            h = block(h)
        h = self.middle_block(h).type(x.dtype)
        mean, logvar = self.out_layer(h).chunk(2, dim=1)
        z = mean if not sample_posterior else mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return (z, mean, logvar) if return_raw else z
