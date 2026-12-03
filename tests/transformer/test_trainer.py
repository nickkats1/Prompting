import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from transformer import trainer, utils
from transformer.model import GPTModel


def _loader(cfg, n_batches=3, batch_size=2, seq=8):
    n = n_batches * batch_size
    x = torch.randint(0, cfg["vocab_size"], (n, seq))
    y = torch.randint(0, cfg["vocab_size"], (n, seq))
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def _run(cfg, tokenizer, num_epochs, eval_freq, n_batches=3):
    model = GPTModel(cfg)
    loader = _loader(cfg, n_batches=n_batches)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()]
    result = trainer.train(model, loader, loader, opt, "cpu", num_epochs=num_epochs,
                           eval_freq=eval_freq, eval_iter=1, start_context="ab",
                           tokenizer=tokenizer)
    return model, before, result


@pytest.mark.parametrize("eval_freq, expected_evals", [(1, 6), (2, 3), (4, 2)])
def test_train_runs_all_epochs_and_evals_on_schedule(tiny_cfg, fake_tokenizer, capsys,
                                                     eval_freq, expected_evals):
    # 3 batches x 2 epochs = 6 steps (global_step 0..5)
    _, _, (train_losses, val_losses, tokens) = _run(tiny_cfg, fake_tokenizer, 2, eval_freq)
    assert len(train_losses) == len(val_losses) == len(tokens) == expected_evals
    assert all(math.isfinite(v) for v in train_losses + val_losses)
    out = capsys.readouterr().out
    assert "Ep 2" in out  # second epoch actually ran


def test_train_tracks_tokens_seen_across_epochs(tiny_cfg, fake_tokenizer):
    _, _, (_, _, tokens) = _run(tiny_cfg, fake_tokenizer, num_epochs=2, eval_freq=1)
    assert tokens == sorted(tokens)
    assert tokens[-1] == 2 * 3 * 2 * 8  # epochs * batches * batch_size * seq


def test_train_updates_parameters(tiny_cfg, fake_tokenizer):
    model, before, _ = _run(tiny_cfg, fake_tokenizer, num_epochs=1, eval_freq=1)
    changed = [not torch.equal(b, p) for b, p in zip(before, model.parameters())]
    assert any(changed)


def test_train_prints_one_sample_per_epoch(tiny_cfg, fake_tokenizer, capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(trainer, "generate_and_print_sample", lambda *a, **k: calls.append(1))
    _run(tiny_cfg, fake_tokenizer, num_epochs=3, eval_freq=1)
    assert len(calls) == 3


def test_trainer_calc_loss_loader_matches_utils(tiny_cfg):
    model = GPTModel(tiny_cfg).eval()
    loader = _loader(tiny_cfg)
    assert trainer.calc_loss_loader(loader, model, "cpu", num_batches=2) == pytest.approx(
        utils.calc_loss_loader(loader, model, "cpu", num_batches=2))
