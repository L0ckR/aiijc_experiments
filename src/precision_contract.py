"""Explicit CUDA backend settings shared by training and inference.

This contract controls TF32 and cuDNN algorithms, not autocast inside a model.
Legacy training entrypoints set the defaults below in seed_everything().
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


_DEFAULT = {
    "schema_version": 1,
    "matmul_allow_tf32": True,
    "cudnn_allow_tf32": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
}


def training_precision_contract() -> dict:
    return dict(_DEFAULT)


def validate_precision_contract(contract: Mapping) -> dict:
    if not isinstance(contract, Mapping) or set(contract) != set(_DEFAULT):
        raise ValueError("precision_contract must contain exactly the schema_version and four backend flags")
    if type(contract["schema_version"]) is not int or contract["schema_version"] != 1:
        raise ValueError("Unsupported precision_contract schema_version")
    if any(type(contract[key]) is not bool for key in _DEFAULT if key != "schema_version"):
        raise ValueError("precision_contract backend flags must be JSON booleans")
    return dict(contract)


def apply_precision_contract(contract: Mapping) -> dict:
    resolved = validate_precision_contract(contract)
    torch.backends.cuda.matmul.allow_tf32 = resolved["matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = resolved["cudnn_allow_tf32"]
    torch.backends.cudnn.deterministic = resolved["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = resolved["cudnn_benchmark"]
    return resolved


def resolve_precision_contract(
    calibration: Mapping, checkpoint_metadata: Sequence[Mapping], *, disable_tf32: bool = False
) -> tuple[dict, str]:
    """Resolve saved settings, failing closed on partial or conflicting metadata.

    An entirely unversioned bundle retains the historical training defaults;
    --disable-tf32 remains an explicit override for historical FP32 replays.
    """
    if not checkpoint_metadata:
        raise ValueError("Precision resolution requires at least one checkpoint")
    records = [calibration, *checkpoint_metadata]
    present = ["precision_contract" in record for record in records]
    if any(present):
        if not all(present):
            raise ValueError("Incomplete precision_contract metadata across calibration and checkpoints")
        contracts = [validate_precision_contract(record["precision_contract"]) for record in records]
        if any(contract != contracts[0] for contract in contracts[1:]):
            raise ValueError("Conflicting precision_contract metadata across calibration and checkpoints")
        resolved, source = contracts[0], "declared"
        if disable_tf32 and (resolved["matmul_allow_tf32"] or resolved["cudnn_allow_tf32"]):
            raise ValueError("--disable-tf32 conflicts with the saved precision_contract")
    else:
        resolved, source = training_precision_contract(), "legacy_training_assumed"
        if disable_tf32:
            resolved.update(matmul_allow_tf32=False, cudnn_allow_tf32=False)
            source = "legacy_cli_override"
    return resolved, source
