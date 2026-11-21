import pytest
import torch

from src.utils.torch_compat import _triu, _triu_by_mask


@pytest.mark.parametrize("shape", [(5, 5), (3, 7), (2, 1, 6, 4)])
@pytest.mark.parametrize("diagonal", [-2, 0, 1, 3])
def test_mask_triu_matches_native(shape, diagonal):
    x = torch.randn(shape)
    assert torch.equal(_triu_by_mask(x, diagonal), torch.triu(x, diagonal))


def test_patched_triu_delegates_for_non_bf16_cuda():
    x = torch.randn(4, 4)
    assert torch.equal(_triu(x, 1), torch.triu(x, 1))
    out = torch.empty(4, 4)
    _triu(x, diagonal=1, out=out)
    assert torch.equal(out, torch.triu(x, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_bf16_cuda_triu_matches_float_reference():
    x = torch.full((2, 1, 6, 6), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device="cuda")
    expected = torch.triu(x.float(), 1).to(torch.bfloat16)
    assert torch.equal(_triu(x, diagonal=1), expected)
