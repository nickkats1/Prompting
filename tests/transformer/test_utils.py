import math

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from transformer.model import GPTModel
from transformer.utils import (
    calc_loss_batch,
    calc_loss_loader,
    evaluate_model,
    generate,
    generate_and_print_sample,
    generate_text_simple,
    text_to_token_ids,
    token_ids_to_text,
)


class FixedNextToken(nn.Module):
    """Always predicts the same token; records the context lengths it saw."""

    def __init__(self, vocab_size, token):
        super().__init__()
        self.vocab_size, self.token, self.seen_lengths = vocab_size, token, []

    def forward(self, idx):
        self.seen_lengths.append(idx.shape[1])
        logits = torch.zeros(idx.shape[0], idx.shape[1], self.vocab_size)
        logits[..., self.token] = 10.0
        return logits


def _loader(cfg, n=6, batch_size=2, seq=8):
    x = torch.randint(0, cfg["vocab_size"], (n, seq))
    y = torch.randint(0, cfg["vocab_size"], (n, seq))
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def test_token_round_trip(fake_tokenizer):
    ids = text_to_token_ids("hello", fake_tokenizer)
    assert ids.shape == (1, 5)
    assert token_ids_to_text(ids, fake_tokenizer) == "hello"


def test_generate_text_simple_length_and_determinism(tiny_cfg):
    model = GPTModel(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg["vocab_size"], (2, 4))
    out = generate_text_simple(model, idx, max_new_tokens=5, context_size=tiny_cfg["context_length"])
    assert out.shape == (2, 9)
    torch.testing.assert_close(out[:, :4], idx)
    torch.testing.assert_close(out, generate_text_simple(model, idx, 5, tiny_cfg["context_length"]))


def test_generate_greedy_matches_generate_text_simple(tiny_cfg):
    model = GPTModel(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 4))
    ctx = tiny_cfg["context_length"]
    torch.testing.assert_close(generate(model, idx, 6, ctx),
                               generate_text_simple(model, idx, 6, ctx))


def test_generate_top_k_1_with_temperature_is_greedy(tiny_cfg):
    model = GPTModel(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg["vocab_size"], (1, 4))
    ctx = tiny_cfg["context_length"]
    sampled = generate(model, idx, 6, ctx, temperature=1.5, top_k=1)
    torch.testing.assert_close(sampled, generate(model, idx, 6, ctx))


def test_generate_sampling_stays_in_vocab(tiny_cfg):
    model = GPTModel(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg["vocab_size"], (2, 3))
    out = generate(model, idx, 8, tiny_cfg["context_length"], temperature=1.0, top_k=5)
    assert out.shape == (2, 11)
    assert out.min() >= 0 and out.max() < tiny_cfg["vocab_size"]


def test_generate_crops_to_context_size():
    model = FixedNextToken(vocab_size=10, token=3)
    generate(model, torch.zeros(1, 2, dtype=torch.long), max_new_tokens=6, context_size=4)
    assert max(model.seen_lengths) == 4


def test_generate_stops_at_eos():
    model = FixedNextToken(vocab_size=10, token=7)
    idx = torch.zeros(1, 3, dtype=torch.long)
    out = generate(model, idx, max_new_tokens=5, context_size=8, eos_id=7)
    torch.testing.assert_close(out, idx)


def test_generate_eos_requires_batch_size_one():
    model = FixedNextToken(vocab_size=10, token=7)
    with pytest.raises(ValueError):
        generate(model, torch.zeros(2, 3, dtype=torch.long), 5, 8, eos_id=7)


def test_calc_loss_batch_matches_cross_entropy(tiny_cfg):
    model = GPTModel(tiny_cfg)
    x = torch.randint(0, tiny_cfg["vocab_size"], (2, 8))
    y = torch.randint(0, tiny_cfg["vocab_size"], (2, 8))
    loss = calc_loss_batch(x, y, model, "cpu")
    assert loss.dim() == 0 and torch.isfinite(loss)
    expected = nn.functional.cross_entropy(model(x).reshape(-1, tiny_cfg["vocab_size"]), y.reshape(-1))
    torch.testing.assert_close(loss, expected)


def test_calc_loss_batch_uniform_model_is_log_vocab():
    model = FixedNextToken(vocab_size=10, token=0)
    model.forward = lambda idx: torch.zeros(idx.shape[0], idx.shape[1], 10)
    x = torch.zeros(2, 4, dtype=torch.long)
    loss = calc_loss_batch(x, x, model, "cpu")
    assert loss.item() == pytest.approx(math.log(10))


def test_calc_loss_loader_empty_is_nan(tiny_cfg):
    empty = DataLoader(TensorDataset(torch.empty(0, 8, dtype=torch.long),
                                     torch.empty(0, 8, dtype=torch.long)), batch_size=2)
    assert math.isnan(calc_loss_loader(empty, GPTModel(tiny_cfg), "cpu"))


def test_calc_loss_loader_num_batches(tiny_cfg):
    model = GPTModel(tiny_cfg).eval()
    loader = _loader(tiny_cfg, n=6, batch_size=2)
    first = next(iter(loader))
    expected_first = calc_loss_batch(*first, model, "cpu").item()
    assert calc_loss_loader(loader, model, "cpu", num_batches=1) == pytest.approx(expected_first)
    # num_batches larger than the loader is clamped
    assert calc_loss_loader(loader, model, "cpu", num_batches=100) == pytest.approx(
        calc_loss_loader(loader, model, "cpu"))


def test_evaluate_model_restores_train_mode(tiny_cfg):
    model = GPTModel(tiny_cfg)
    model.train()
    loader = _loader(tiny_cfg)
    train_loss, val_loss = evaluate_model(model, loader, loader, "cpu", eval_iter=2)
    assert model.training
    assert train_loss == pytest.approx(val_loss)


def test_generate_and_print_sample(tiny_cfg, fake_tokenizer, capsys):
    model = GPTModel(tiny_cfg)
    model.train()
    generate_and_print_sample(model, fake_tokenizer, "cpu", "hi")
    out = capsys.readouterr().out
    assert out.startswith("hi")
    assert model.training
