import pytest
import torch

from full_transformer.multi_head_self_attention_block import MultiHeadAttentionBlock
from tests.conftest import causal_mask

B, T, D, H = 2, 6, 32, 4


def test_rejects_d_model_not_divisible_by_heads():
    with pytest.raises(AssertionError):
        MultiHeadAttentionBlock(d_model=30, num_head=4, dropout=0.0)


def test_self_attention_shapes_and_normalized_scores():
    mha = MultiHeadAttentionBlock(D, H, 0.0)
    x = torch.randn(B, T, D)
    out = mha(x, x, x, None)
    assert out.shape == (B, T, D)
    assert mha.attention_score.shape == (B, H, T, T)
    torch.testing.assert_close(mha.attention_score.sum(-1), torch.ones(B, H, T))


def test_causal_mask_zeroes_future_weights():
    mha = MultiHeadAttentionBlock(D, H, 0.0)
    x = torch.randn(B, T, D)
    mha(x, x, x, causal_mask(T))
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    assert torch.all(mha.attention_score[..., upper] < 1e-6)


def test_causal_mask_future_tokens_do_not_affect_past():
    mha = MultiHeadAttentionBlock(D, H, 0.0).eval()
    x = torch.randn(B, T, D)
    x2 = x.clone()
    x2[:, -1] += 10.0
    mask = causal_mask(T)
    out1 = mha(x, x, x, mask)
    out2 = mha(x2, x2, x2, mask)
    torch.testing.assert_close(out1[:, :-1], out2[:, :-1])
    assert not torch.allclose(out1[:, -1], out2[:, -1])


def test_cross_attention_different_lengths():
    mha = MultiHeadAttentionBlock(D, H, 0.0)
    q = torch.randn(B, 3, D)
    kv = torch.randn(B, 7, D)
    out = mha(q, kv, kv, None)
    assert out.shape == (B, 3, D)
    assert mha.attention_score.shape == (B, H, 3, 7)


def test_static_attention_matches_manual_softmax():
    q = torch.randn(B, H, T, 8)
    k = torch.randn(B, H, T, 8)
    v = torch.randn(B, H, T, 8)
    out, scores = MultiHeadAttentionBlock.attention(q, k, v, None, None)
    expected_scores = torch.softmax(q @ k.transpose(-2, -1) / 8 ** 0.5, dim=-1)
    torch.testing.assert_close(scores, expected_scores)
    torch.testing.assert_close(out, expected_scores @ v)
