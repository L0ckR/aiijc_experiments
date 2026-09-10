import unittest

import torch
import torch.nn as nn

from src.single19_trellis_isolated.decoder import SparseStructureDecoder, pixel_shuffle_3d


def decoder(use_fp16: bool = False) -> SparseStructureDecoder:
    return SparseStructureDecoder(
        out_channels=1,
        latent_channels=8,
        num_res_blocks=2,
        channels=[512, 128, 32],
        num_res_blocks_middle=2,
        norm_type="layer",
        use_fp16=use_fp16,
    )


class TrellisSparseDecoderTest(unittest.TestCase):
    def test_pixel_shuffle_matches_independent_index_loop(self) -> None:
        scale = 2
        source = torch.arange(8 * 2 * 3 * 4, dtype=torch.int64).reshape(1, 8, 2, 3, 4)
        actual = pixel_shuffle_3d(source, scale)
        expected = torch.empty(1, 1, 4, 6, 8, dtype=torch.int64)
        for height in range(2):
            for width in range(3):
                for depth in range(4):
                    for scale_height in range(scale):
                        for scale_width in range(scale):
                            for scale_depth in range(scale):
                                source_channel = (
                                    scale_height * scale**2 + scale_width * scale + scale_depth
                                )
                                expected[
                                    0,
                                    0,
                                    height * scale + scale_height,
                                    width * scale + scale_width,
                                    depth * scale + scale_depth,
                                ] = source[0, source_channel, height, width, depth]
        self.assertTrue(torch.equal(actual, expected))

    def test_state_dict_has_pinned_key_count_and_shapes(self) -> None:
        state = decoder().state_dict()
        expected_shapes = {
            "input_layer.weight": (512, 8, 3, 3, 3),
            "input_layer.bias": (512,),
            "blocks.2.conv.weight": (1024, 512, 3, 3, 3),
            "blocks.2.conv.bias": (1024,),
            "blocks.5.conv.weight": (256, 128, 3, 3, 3),
            "blocks.5.conv.bias": (256,),
            "out_layer.0.weight": (32,),
            "out_layer.0.bias": (32,),
            "out_layer.2.weight": (1, 32, 3, 3, 3),
            "out_layer.2.bias": (1,),
        }

        def add_resblock(prefix: str, in_channels: int, out_channels: int) -> None:
            expected_shapes.update(
                {
                    f"{prefix}.norm1.weight": (in_channels,),
                    f"{prefix}.norm1.bias": (in_channels,),
                    f"{prefix}.norm2.weight": (out_channels,),
                    f"{prefix}.norm2.bias": (out_channels,),
                    f"{prefix}.conv1.weight": (out_channels, in_channels, 3, 3, 3),
                    f"{prefix}.conv1.bias": (out_channels,),
                    f"{prefix}.conv2.weight": (out_channels, out_channels, 3, 3, 3),
                    f"{prefix}.conv2.bias": (out_channels,),
                }
            )

        for prefix, width in (
            ("middle_block.0", 512),
            ("middle_block.1", 512),
            ("blocks.0", 512),
            ("blocks.1", 512),
            ("blocks.3", 128),
            ("blocks.4", 128),
            ("blocks.6", 32),
            ("blocks.7", 32),
        ):
            add_resblock(prefix, width, width)

        self.assertEqual(len(expected_shapes), 74)
        self.assertEqual(set(state), set(expected_shapes))
        for key, shape in expected_shapes.items():
            self.assertEqual(tuple(state[key].shape), shape, key)

    def test_mixed_precision_converts_only_torso_convs(self) -> None:
        model = decoder(use_fp16=True)
        self.assertEqual(model.input_layer.weight.dtype, torch.float32)
        self.assertEqual(model.out_layer[0].weight.dtype, torch.float32)
        self.assertEqual(model.out_layer[2].weight.dtype, torch.float32)
        for module in list(model.blocks.modules()) + list(model.middle_block.modules()):
            if isinstance(module, nn.Conv3d):
                self.assertEqual(module.weight.dtype, torch.float16)
            if isinstance(module, nn.LayerNorm):
                self.assertEqual(module.weight.dtype, torch.float32)

    def test_small_cpu_forward_is_float32(self) -> None:
        model = decoder(use_fp16=False).eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 8, 1, 1, 1, dtype=torch.float32))
        self.assertEqual(tuple(output.shape), (1, 1, 4, 4, 4))
        self.assertEqual(output.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
