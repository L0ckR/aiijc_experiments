"""Pinned dense TRELLIS SparseStructureDecoder without TRELLIS dependencies.

Source: microsoft/TRELLIS, commit
442aa1e1afb9014e80681d3bf604e8d728a86ee7,
``trellis/models/sparse_structure_vae.py`` lines 75 and 210--306, and
``trellis/modules/spatial.py`` lines 3--12.

MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from .encoder import ResBlock3d, _convert_conv, norm_layer


def pixel_shuffle_3d(x: torch.Tensor, scale_factor: int) -> torch.Tensor:
    """Apply TRELLIS's exact H/W/D pixel-shuffle permutation."""
    batch, channels, height, width, depth = x.shape
    if channels % scale_factor**3:
        raise ValueError("channels must be divisible by scale_factor ** 3")
    out_channels = channels // scale_factor**3
    x = x.reshape(
        batch,
        out_channels,
        scale_factor,
        scale_factor,
        scale_factor,
        height,
        width,
        depth,
    )
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(
        batch,
        out_channels,
        height * scale_factor,
        width * scale_factor,
        depth * scale_factor,
    )


class UpsampleBlock3d(nn.Module):
    """TRELLIS's convolutional 3D upsample block for scale factor two."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pixel_shuffle_3d(self.conv(x), 2)


class SparseStructureDecoder(nn.Module):
    """Exact layer-normalized dense decoder configuration used by this resource gate.

    The isolated implementation deliberately accepts only the requested
    ``out=1, latent=8, channels=[512, 128, 32], res=2, middle=2``
    configuration. It does not import sparse TRELLIS components or a renderer.
    """

    def __init__(
        self,
        out_channels: int,
        latent_channels: int,
        num_res_blocks: int,
        channels: list[int],
        num_res_blocks_middle: int = 2,
        norm_type: Literal["layer"] = "layer",
        use_fp16: bool = False,
    ):
        super().__init__()
        expected = (1, 8, 2, [512, 128, 32], 2, "layer")
        actual = (
            out_channels,
            latent_channels,
            num_res_blocks,
            channels,
            num_res_blocks_middle,
            norm_type,
        )
        if actual != expected:
            raise ValueError(
                "only TRELLIS decoder config out=1, latent=8, res=2, "
                "channels=[512, 128, 32], middle=2, norm_type='layer' is supported"
            )

        self.out_channels = out_channels
        self.latent_channels = latent_channels
        self.num_res_blocks = num_res_blocks
        self.channels = list(channels)
        self.num_res_blocks_middle = num_res_blocks_middle
        self.norm_type = norm_type
        self.use_fp16 = use_fp16
        self.dtype = torch.float16 if use_fp16 else torch.float32

        # These layers and every norm remain FP32 by design. Only the torso's
        # Conv3d modules convert to FP16, matching the encoder's mixed path.
        self.input_layer = nn.Conv3d(latent_channels, channels[0], 3, padding=1)
        self.middle_block = nn.Sequential(
            *(ResBlock3d(channels[0], channels[0], norm_type) for _ in range(num_res_blocks_middle))
        )
        self.blocks = nn.ModuleList()
        for index, channel in enumerate(channels):
            self.blocks.extend(ResBlock3d(channel, channel, norm_type) for _ in range(num_res_blocks))
            if index < len(channels) - 1:
                self.blocks.append(UpsampleBlock3d(channel, channels[index + 1]))
        self.out_layer = nn.Sequential(
            norm_layer(norm_type, channels[-1]),
            nn.SiLU(),
            nn.Conv3d(channels[-1], out_channels, 3, padding=1),
        )

        if use_fp16:
            self.blocks.apply(lambda module: _convert_conv(module, torch.float16))
            self.middle_block.apply(lambda module: _convert_conv(module, torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float32:
            raise TypeError("SparseStructureDecoder accepts float32 latent inputs only")
        h = self.input_layer(x).to(self.dtype)
        h = self.middle_block(h)
        for block in self.blocks:
            h = block(h)
        return self.out_layer(h.to(x.dtype))
