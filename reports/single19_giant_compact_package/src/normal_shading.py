"""Deterministic normal-map appearance ablation, not a physical re-render."""
import numpy as np
from PIL import Image


class NormalShading:
    def __call__(self,image):
        rgb=np.asarray(image.convert('RGB'),dtype=np.float32)
        foreground=rgb.min(axis=-1)<245
        normal=rgb/127.5-1
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True).clip(1e-6)
        light=np.array([.4,.6,.7],dtype=np.float32);light/=np.linalg.norm(light)
        intensity=.2+.7*np.maximum(normal@light,0)
        gray=np.where(foreground,intensity*255,255).round().astype(np.uint8)
        return Image.fromarray(np.repeat(gray[...,None],3,axis=-1))
