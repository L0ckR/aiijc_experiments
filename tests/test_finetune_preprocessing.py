import unittest
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2,InterpolationMode
from scripts.finetune_dinov2 import cache_transform
from src.normal_shading import NormalShading


class FineTunePreprocessingTest(unittest.TestCase):
    def test_matches_frozen_extractor_with_and_without_shading(self):
        image=Image.fromarray(np.random.default_rng(42).integers(0,256,(64,64,3),dtype=np.uint8))
        for shaded in [False,True]:
            config={'size':32,'normal_shading':shaded,'mean':[.1,.2,.3],'std':[.4,.5,.6]}
            expected=v2.Compose(([NormalShading()] if shaded else [])+[v2.ToImage(),
                v2.Resize((32,32),interpolation=InterpolationMode.BICUBIC,antialias=True),
                v2.ToDtype(torch.float32,scale=True),v2.Normalize(config['mean'],config['std'])])
            torch.testing.assert_close(cache_transform(config)(image),expected(image),rtol=0,atol=0)
