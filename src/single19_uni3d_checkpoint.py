"""Strict structure/shape preflight for a future locally authorized Uni3D checkpoint.

No network or checkpoint loading. Caller must pin file SHA and use weights_only=True.
"""
import torch

def validated_state(checkpoint,expected_shapes):
    if not isinstance(checkpoint,dict) or not isinstance(checkpoint.get('module'),dict):
        raise ValueError('Official checkpoint module mapping required')
    state=checkpoint['module']
    if not state or not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in state.items()):
        raise ValueError('Non-tensor checkpoint state')
    prefixed=[k.startswith('module.') for k in state]
    if any(prefixed) and not all(prefixed):raise ValueError('Mixed module prefixes')
    if all(prefixed):state={k[7:]:v for k,v in state.items()}
    if set(state)!=set(expected_shapes):raise ValueError('Missing or unexpected checkpoint keys')
    for name,tensor in state.items():
        if list(tensor.shape)!=list(expected_shapes[name]):raise ValueError('Checkpoint tensor shape mismatch: '+name)
    return state
