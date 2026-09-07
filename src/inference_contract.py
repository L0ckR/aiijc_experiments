"""Strict validation for the legacy image/ensemble inference contract."""
import math

from .config import TARGET_COLUMNS
from .reflection_protocol import resolve_tta_mode, validate_mode


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite JSON number')
    return float(value)


def _label_numbers(value, name, *, unit_interval=False):
    if not isinstance(value, dict) or set(value) != set(TARGET_COLUMNS):
        raise ValueError(f'{name} must contain exactly TARGET_COLUMNS')
    result = {}
    for label in TARGET_COLUMNS:
        number = _number(value[label], f'{name}[{label}]')
        if unit_interval and not 0 <= number <= 1:
            raise ValueError(f'{name}[{label}] must be in [0, 1]')
        result[label] = number
    return result


def validate_legacy_inference_contract(calibration, checkpoint_metadata, *,
                                       ensemble=False, requested_tta=None):
    """Validate all metadata needed before model construction or inference."""
    if not isinstance(calibration, dict):
        raise ValueError('Calibration must be an object')
    if not isinstance(checkpoint_metadata, (list, tuple)) or not checkpoint_metadata:
        raise ValueError('Checkpoint metadata must be a non-empty sequence')
    for index, saved in enumerate(checkpoint_metadata):
        if not isinstance(saved, dict):
            raise ValueError(f'Checkpoint metadata {index} must be an object')
        if 'normal_flip_mode' in saved and 'oof_tta_mode' not in saved:
            raise ValueError(f'Checkpoint metadata {index} lacks explicit oof_tta_mode')
        if 'normal_flip_mode' in saved:
            validate_mode(saved['normal_flip_mode'])

    if calibration.get('threshold_optimizer', 'legacy') not in ('legacy', 'float64_v2'):
        raise ValueError('Unsupported threshold optimizer protocol')
    _label_numbers(calibration.get('thresholds'), 'thresholds')
    alpha = _number(calibration.get('quality_alpha'), 'quality_alpha')
    if not 0 <= alpha <= 1:
        raise ValueError('quality_alpha must be in [0, 1]')
    if calibration.get('quality_rule', 'product') not in ('product', 'max'):
        raise ValueError('quality_rule must be product or max')
    if ensemble:
        _label_numbers(calibration.get('image_weights'), 'image_weights', unit_interval=True)
    return resolve_tta_mode(calibration, checkpoint_metadata, requested_tta)
