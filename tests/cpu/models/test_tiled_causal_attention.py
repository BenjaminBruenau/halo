"""Causal matmul attention past the score budget runs in tiles with a hand-written backward: output and gradients match
the dense computation in fp64, whatever the row length, the tile size and the scaling."""

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding

HEADS, KV_HEADS, DIM = 8, 2, 16


def _dense(query, key, value, scaling):
    key, value = (t.repeat_interleave(HEADS // KV_HEADS, 1) for t in (key, value))
    scores = query @ key.transpose(-1, -2) * scaling
    future = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1)
    return (scores.masked_fill(future, float("-inf")).softmax(-1) @ value).transpose(1, 2)


@pytest.mark.parametrize("seq", [7, 256, 257, 1001])  # one tile, whole tiles and rows off the GEMM's alignment
@pytest.mark.parametrize("scaling", [1.0, DIM**-0.5])
def test_tiles_match_dense_attention(monkeypatch, seq, scaling):
    monkeypatch.setattr(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 1)  # the smallest tiles
    torch.manual_seed(0)
    inputs = [
        torch.randn(2, heads, seq, DIM, dtype=torch.float64, requires_grad=True)
        for heads in (HEADS, KV_HEADS, KV_HEADS)
    ]
    grad = torch.randn(2, seq, HEADS, DIM, dtype=torch.float64)
    got, want = (
        (out, *torch.autograd.grad(out, inputs, grad))
        for out in (sdpa_flex_sliding._tiled_causal_attention(*inputs, scaling), _dense(*inputs, scaling))
    )
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)  # the tiles' gradient sums are fp32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
