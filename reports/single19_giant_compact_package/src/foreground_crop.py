"""Deterministic per-view crop for white-background normal-map renders."""
import math
import numpy as np
from PIL import Image


class ForegroundCrop:
    def __call__(self, image):
        rgb = image.convert('RGB')
        mask = np.asarray(rgb).min(axis=2) < 245
        yy, xx = np.nonzero(mask)
        if len(xx) < 16:
            return rgb
        left, right = int(xx.min()), int(xx.max()) + 1
        top, bottom = int(yy.min()), int(yy.max()) + 1
        width, height = right-left, bottom-top
        side = math.ceil(max(width, height)*1.2)
        canvas = Image.new('RGB', (side, side), 'white')
        canvas.paste(rgb.crop((left, top, right, bottom)), ((side-width)//2, (side-height)//2))
        return canvas


def detail_quadrants(image, ratio=.75):
    """Four deterministic overlapping square detail crops, preserving full view elsewhere."""
    if not 0<ratio<=1: raise ValueError('ratio must be in (0, 1]')
    width,height=image.size
    side=max(1,math.ceil(min(width,height)*ratio))
    xs=(0,max(0,width-side));ys=(0,max(0,height-side))
    return [image.crop((left,top,left+side,top+side)) for top in ys for left in xs]
