import math

import torch

from full_transformer.feed_forward_block import FeedForwardBlock
from full_transformer.input_embedding import InputEmbedding
from full_transformer.layer_normalization import LayerNormalization
from full_transformer.positional_encoding import PositionalEncoding
from full_transformer.projection_layer import ProjectionLayer
from full_transformer.residual_connection import ResidualConnection

B, T, D = 2, 5, 16


def test_input_embedding_shape_and_scaling():
    emb = InputEmbedding(D, vocab_size=30)
    x = torch.randint(0, 30, (B, T))
    out = emb(x)
    assert out.shape == (B, T, D)
    torch.testing.assert_close(out, emb.embedding(x) * math.sqrt(D))


def test_positional_encoding_buffer_and_values():
    pe = PositionalEncoding(D, seq_length=10, dropout=0.0)
    assert "pe" in dict(pe.named_buffers())
    assert "pe" not in dict(pe.named_parameters())
    assert pe.pe.shape == (1, 10, D)
    # position 0: sin(0)=0 on even dims, cos(0)=1 on odd dims
    expected = torch.tensor([0.0, 1.0] * (D // 2))
    torch.testing.assert_close(pe.pe[0, 0], expected)


def test_positional_encoding_adds_pe():
    pe = PositionalEncoding(D, seq_length=10, dropout=0.0)
    x = torch.randn(B, T, D)
    out = pe(x)
    assert out.shape == (B, T, D)
    torch.testing.assert_close(out, x + pe.pe[:, :T])


def test_layer_normalization_normalizes_last_dim():
    ln = LayerNormalization()
    x = torch.randn(B, T, D) * 5 + 3
    out = ln(x)
    assert out.shape == x.shape
    torch.testing.assert_close(out.mean(-1), torch.zeros(B, T), atol=1e-5, rtol=0)
    torch.testing.assert_close(out.std(-1), torch.ones(B, T), atol=1e-4, rtol=0)


def test_feed_forward_shape_and_determinism():
    ff = FeedForwardBlock(D, d_ff=64, dropout=0.0)
    x = torch.randn(B, T, D)
    out = ff(x)
    assert out.shape == (B, T, D)
    torch.testing.assert_close(out, ff(x))


def test_residual_connection_identity_with_zero_sublayer():
    res = ResidualConnection(dropout=0.0)
    x = torch.randn(B, T, D)
    torch.testing.assert_close(res(x, lambda h: h * 0), x)


def test_residual_connection_adds_sublayer_of_normed_input():
    res = ResidualConnection(dropout=0.0)
    x = torch.randn(B, T, D)
    torch.testing.assert_close(res(x, lambda h: h), x + res.norm(x))


def test_projection_layer_outputs_log_probs():
    proj = ProjectionLayer(D, vocab_size=40)
    out = proj(torch.randn(B, T, D))
    assert out.shape == (B, T, 40)
    torch.testing.assert_close(out.exp().sum(-1), torch.ones(B, T))
