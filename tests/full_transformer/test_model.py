import torch
import torch.nn as nn

from full_transformer.decoder import Decoder
from full_transformer.decoder_block import DecoderBlock
from full_transformer.encoder import Encoder
from full_transformer.encoder_block import EncoderBlock
from full_transformer.feed_forward_block import FeedForwardBlock
from full_transformer.multi_head_self_attention_block import MultiHeadAttentionBlock
from tests.conftest import build_full_transformer, causal_mask

B, D, H = 2, 32, 4
SRC_LEN, TGT_LEN, SRC_VOCAB, TGT_VOCAB = 10, 12, 20, 24


def _mha():
    return MultiHeadAttentionBlock(D, H, 0.0)


def _ff():
    return FeedForwardBlock(D, 64, 0.0)


def test_encoder_block_and_encoder_shapes():
    block = EncoderBlock(_mha(), _ff(), 0.0)
    x = torch.randn(B, SRC_LEN, D)
    assert block(x, None).shape == x.shape
    enc = Encoder(nn.ModuleList([EncoderBlock(_mha(), _ff(), 0.0) for _ in range(2)]))
    assert enc(x, None).shape == x.shape


def test_decoder_block_and_decoder_shapes():
    enc_out = torch.randn(B, SRC_LEN, D)
    x = torch.randn(B, TGT_LEN, D)
    block = DecoderBlock(_mha(), _mha(), _ff(), 0.0)
    assert block(x, enc_out, None, causal_mask(TGT_LEN)).shape == x.shape
    dec = Decoder(nn.ModuleList([DecoderBlock(_mha(), _mha(), _ff(), 0.0) for _ in range(2)]))
    assert dec(x, enc_out, None, causal_mask(TGT_LEN)).shape == x.shape


def _forward(model, src, tgt, src_mask=None):
    enc = model.encode(src, src_mask)
    dec = model.decode(enc, src_mask, tgt, causal_mask(tgt.shape[1]))
    return enc, dec, model.project(dec)


def test_full_transformer_forward_shapes_and_log_probs():
    model = build_full_transformer(SRC_VOCAB, TGT_VOCAB, SRC_LEN, TGT_LEN, D)
    src = torch.randint(0, SRC_VOCAB, (B, SRC_LEN))
    tgt = torch.randint(0, TGT_VOCAB, (B, TGT_LEN))
    enc, dec, out = _forward(model, src, tgt)
    assert enc.shape == (B, SRC_LEN, D)
    assert dec.shape == (B, TGT_LEN, D)
    assert out.shape == (B, TGT_LEN, TGT_VOCAB)
    torch.testing.assert_close(out.exp().sum(-1), torch.ones(B, TGT_LEN))


def test_full_transformer_backward_reaches_all_params():
    model = build_full_transformer(SRC_VOCAB, TGT_VOCAB, SRC_LEN, TGT_LEN, D)
    src = torch.randint(0, SRC_VOCAB, (B, SRC_LEN))
    tgt = torch.randint(0, TGT_VOCAB, (B, TGT_LEN))
    labels = torch.randint(0, TGT_VOCAB, (B, TGT_LEN))
    _, _, out = _forward(model, src, tgt)
    loss = nn.functional.nll_loss(out.flatten(0, 1), labels.flatten())
    loss.backward()
    assert torch.isfinite(loss)
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert missing == []


def test_src_padding_mask_blocks_padded_positions():
    model = build_full_transformer(SRC_VOCAB, TGT_VOCAB, SRC_LEN, TGT_LEN, D).eval()
    n_real = 6
    src = torch.randint(0, SRC_VOCAB, (1, SRC_LEN))
    src2 = src.clone()
    src2[:, n_real:] = (src2[:, n_real:] + 1) % SRC_VOCAB  # change only padded tokens
    src_mask = torch.zeros(1, 1, 1, SRC_LEN)
    src_mask[..., :n_real] = 1
    tgt = torch.randint(0, TGT_VOCAB, (1, TGT_LEN))
    _, _, out1 = _forward(model, src, tgt, src_mask)
    _, _, out2 = _forward(model, src2, tgt, src_mask)
    torch.testing.assert_close(out1, out2)
