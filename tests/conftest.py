import pytest
import torch
import torch.nn as nn

from full_transformer.decoder import Decoder
from full_transformer.decoder_block import DecoderBlock
from full_transformer.encoder import Encoder
from full_transformer.encoder_block import EncoderBlock
from full_transformer.feed_forward_block import FeedForwardBlock
from full_transformer.input_embedding import InputEmbedding
from full_transformer.multi_head_self_attention_block import MultiHeadAttentionBlock
from full_transformer.positional_encoding import PositionalEncoding
from full_transformer.projection_layer import ProjectionLayer
from full_transformer.transformer import Transformer


class FakeTokenizer:
    """Offline char-level stand-in for tiktoken (ids = ord(c) % vocab)."""

    def __init__(self, vocab_size=128):
        self.n_vocab = vocab_size

    def encode(self, text, allowed_special=None):
        return [ord(c) % self.n_vocab for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture
def fake_tokenizer():
    return FakeTokenizer()


@pytest.fixture
def tiny_cfg():
    return {
        "vocab_size": 128,
        "context_length": 16,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }


def build_full_transformer(src_vocab=20, tgt_vocab=24, src_len=10, tgt_len=12,
                           d_model=32, n_layers=2, n_heads=4, dropout=0.0, d_ff=64):
    """Assemble full_transformer.Transformer from its parts (no factory exists)."""
    enc_blocks = [
        EncoderBlock(MultiHeadAttentionBlock(d_model, n_heads, dropout),
                     FeedForwardBlock(d_model, d_ff, dropout), dropout)
        for _ in range(n_layers)
    ]
    dec_blocks = [
        DecoderBlock(MultiHeadAttentionBlock(d_model, n_heads, dropout),
                     MultiHeadAttentionBlock(d_model, n_heads, dropout),
                     FeedForwardBlock(d_model, d_ff, dropout), dropout)
        for _ in range(n_layers)
    ]
    return Transformer(
        Encoder(nn.ModuleList(enc_blocks)),
        Decoder(nn.ModuleList(dec_blocks)),
        InputEmbedding(d_model, src_vocab),
        InputEmbedding(d_model, tgt_vocab),
        PositionalEncoding(d_model, src_len, dropout),
        PositionalEncoding(d_model, tgt_len, dropout),
        ProjectionLayer(d_model, tgt_vocab),
    )


def causal_mask(size):
    """(1, 1, T, T) mask with 1 = attend, 0 = blocked."""
    return torch.tril(torch.ones(size, size)).unsqueeze(0).unsqueeze(0)
