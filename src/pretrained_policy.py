"""Explicitly reviewed weight licenses; do not infer them from timm's license."""
APPROVED_BACKBONES={
    'vit_large_patch14_clip_224.openai':'Apache-2.0',
    'convnext_large.fb_in22k_ft_in1k_384':'Apache-2.0',
    'samvit_base_patch16.sa1b':'Apache-2.0',
    'vit_base_patch14_dinov2.lvd142m':'Apache-2.0',
    'vit_large_patch14_dinov2.lvd142m':'Apache-2.0',
    'vit_giant_patch14_dinov2.lvd142m':'Apache-2.0',
    'vit_large_patch14_reg4_dinov2.lvd142m':'Apache-2.0',
    'vit_so400m_patch16_siglip_384.v2_webli':'Apache-2.0',
    'OpenShape/openshape-pointbert-no-lvis':'MIT',
    'Qwen/Qwen2-VL-2B-Instruct':'Apache-2.0',
}

PINNED_REVISIONS={
    'vit_large_patch14_clip_224.openai':'18d0535469bb561bf468d76c1d73aa35156c922b',
    'vit_giant_patch14_dinov2.lvd142m':'dd22bb6485eeb29d67273f76d983061298bdc7f0',
    'OpenShape/openshape-pointbert-no-lvis':'5725ec8eae321c84d8f6470faf37b3a3c40b7564',
    'Qwen/Qwen2-VL-2B-Instruct':'895c3a49bc3fa70a340399125c650a463535e71c',
}

def require_open_weights(backbone):
    if backbone not in APPROVED_BACKBONES:
        raise ValueError(f'Weight license not approved for this project: {backbone}. Review reports/pretrained_licenses.md before adding a candidate.')
    return APPROVED_BACKBONES[backbone]
