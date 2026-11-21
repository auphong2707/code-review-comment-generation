"""Compatibility shims for the A100 server's PyTorch 2.0.1 (CUDA 11.7) environment."""
import torch

_ORIGINAL_TRIU = torch.triu


def _triu_by_mask(input, diagonal=0):
    """``torch.triu`` via an index comparison: keeps entries with col - row >= diagonal."""
    rows, cols = input.shape[-2:]
    row = torch.arange(rows, device=input.device).unsqueeze(-1)
    col = torch.arange(cols, device=input.device)
    return input.masked_fill((col - row) < diagonal, 0)


def _triu(input, diagonal=0, *, out=None):
    if out is None and input.dtype == torch.bfloat16 and input.is_cuda and input.dim() >= 2:
        return _triu_by_mask(input, diagonal)
    if out is None:
        return _ORIGINAL_TRIU(input, diagonal)
    return _ORIGINAL_TRIU(input, diagonal, out=out)


def patch_bf16_cuda_triu() -> bool:
    """PyTorch < 2.1 lacks a BFloat16 CUDA ``triu`` kernel, which Transformers 4.47 Llama
    uses to build its causal mask. Route only that case through an equivalent mask; every
    other dtype/device and newer PyTorch keep the native op. Returns True when patched."""
    major, minor = (int(part) for part in torch.__version__.split(".")[:2])
    if (major, minor) >= (2, 1):
        return False
    torch.triu = _triu
    return True
