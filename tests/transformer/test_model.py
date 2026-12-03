import torch

from transformer.model import GPTModel
from transformer.transformer_block import TransformerBlock


def test_transformer_block_preserves_shape(tiny_cfg):
    block = TransformerBlock(tiny_cfg)
    x = torch.randn(2, 8, tiny_cfg["emb_dim"])
    assert block(x).shape == x.shape


def test_gpt_model_logits_shape(tiny_cfg):
    model = GPTModel(tiny_cfg)
    idx = torch.randint(0, tiny_cfg["vocab_size"], (3, 10))
    assert model(idx).shape == (3, 10, tiny_cfg["vocab_size"])


def test_gpt_model_is_causal(tiny_cfg):
    model = GPTModel(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 8))
    idx2 = idx.clone()
    idx2[0, -1] = (idx2[0, -1] + 1) % tiny_cfg["vocab_size"]
    out1, out2 = model(idx), model(idx2)
    torch.testing.assert_close(out1[:, :-1], out2[:, :-1])


def test_gpt_model_eval_is_deterministic_with_dropout(tiny_cfg):
    model = GPTModel({**tiny_cfg, "drop_rate": 0.5}).eval()
    idx = torch.randint(0, tiny_cfg["vocab_size"], (2, 8))
    torch.testing.assert_close(model(idx), model(idx))


def test_gpt_model_num_layers(tiny_cfg):
    one = GPTModel({**tiny_cfg, "n_layers": 1})
    three = GPTModel({**tiny_cfg, "n_layers": 3})
    assert len(three.trf_blocks) == 3
    per_block = sum(p.numel() for p in TransformerBlock(tiny_cfg).parameters())
    n_one = sum(p.numel() for p in one.parameters())
    n_three = sum(p.numel() for p in three.parameters())
    assert n_three - n_one == 2 * per_block


def test_gpt_model_backward(tiny_cfg):
    model = GPTModel(tiny_cfg)
    idx = torch.randint(0, tiny_cfg["vocab_size"], (2, 8))
    model(idx).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
