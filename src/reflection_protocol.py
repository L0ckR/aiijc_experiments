"""Bind exported binary predictions to the reflection used for calibration."""
MODES = ('legacy', 'foreground', 'none')


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError(f'Unknown normal-map reflection mode: {mode}')
    return mode


def resolve_tta_mode(calibration, checkpoint_metadata, requested=None):
    expected = validate_mode(calibration.get('image_tta_mode', 'legacy'))
    if requested is not None and validate_mode(requested) != expected:
        raise ValueError('Requested TTA differs from calibration; fit matching calibration first')
    for checkpoint in checkpoint_metadata:
        saved = validate_mode(checkpoint.get('oof_tta_mode', 'legacy'))
        if saved != expected:
            raise ValueError('Checkpoint OOF reflection differs from calibration')
    return expected
