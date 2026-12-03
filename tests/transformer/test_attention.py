import pytest
import torch

from transformer.attention import SelfAttention


def _attn(context_length=16, d=32, heads=4):
    return SelfAttention(d_in=d, d_out=d, context_length=context_length,
                         dropout=0.0, num_heads=heads)


def test_rejects_d_out_not_divisible_by_heads():
    with pytest.raises(AssertionError):
        SelfAttention(d_in=32, d_out=30, context_length=8, dropout=0.0, num_heads=4)


def test_output_shape_with_short_sequence():
    attn = _attn(context_length=16)
    x = torch.randn(2, 5, 32)  # fewer tokens than context_length
    assert attn(x).shape == (2, 5, 32)


def test_d_in_can_differ_from_d_out():
    attn = SelfAttention(d_in=12, d_out=32, context_length=8, dropout=0.0, num_heads=4)
    assert attn(torch.randn(1, 8, 12)).shape == (1, 8, 32)


def test_is_causal():
    attn = _attn().eval()
    x = torch.randn(2, 6, 32)
    x2 = x.clone()
    x2[:, -1] += 10.0
    out1, out2 = attn(x), attn(x2)
    torch.testing.assert_close(out1[:, :-1], out2[:, :-1])
    assert not torch.allclose(out1[:, -1], out2[:, -1])


def test_mask_buffer_is_upper_triangular():
    attn = _attn(context_length=5)
    torch.testing.assert_close(attn.mask, torch.triu(torch.ones(5, 5), diagonal=1))
    assert "mask" not in dict(attn.named_parameters())
