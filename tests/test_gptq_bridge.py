"""Engine-side GPTQ conversion validates contiguous g_idx before dropping it."""
import pytest
import torch

from mini_engine import ops


def _gptq_tensors(k=256, n=64, group_size=128, *, zero_nibble=7):
    groups = k // group_size
    qweight = torch.randint(0, 2**31 - 1, (k // 8, n), dtype=torch.int32)
    scales = torch.rand(groups, n, dtype=torch.float32) + 0.1
    z = torch.full((groups, n), zero_nibble, dtype=torch.int32)
    qzeros = torch.zeros(groups, (n + 7) // 8, dtype=torch.int32)
    for nibble in range(8):
        qzeros |= z[:, nibble::8] << (4 * nibble)
    g_idx = torch.arange(k, dtype=torch.int32) // group_size
    return qweight, scales, qzeros, g_idx


def test_contiguous_g_idx_is_accepted_and_dropped():
    qw, sc, qz, g_idx = _gptq_tensors()
    packed, scales, zeros = ops.dandan_from_gptq(
        qw, sc, qz, group_size=128, g_idx=g_idx, zeros_offset=1)
    ref = ops.require_dandan_ops().from_gptq(
        qw, sc, qz, group_size=128, g_idx=None, zeros_offset=1)
    assert torch.equal(packed, ref[0])
    assert torch.equal(scales, ref[1])
    assert torch.equal(zeros, ref[2])
    assert zeros.shape == (64, 2)
    assert int(zeros.unique().item()) == 8


def test_desc_act_g_idx_is_rejected():
    qw, sc, qz, g_idx = _gptq_tensors()
    with pytest.raises(ValueError, match="desc_act"):
        ops.dandan_from_gptq(qw, sc, qz, group_size=128, g_idx=g_idx.flip(0))