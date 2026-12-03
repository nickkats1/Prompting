import torch

import transformer.dataset as dataset_mod
from transformer.dataset import GPTDataset, create_dataloader

TEXT = "abcdefghijklmnopqrstuvwxyz" * 4  # 104 chars -> 104 fake tokens


def test_gpt_dataset_length(fake_tokenizer):
    ds = GPTDataset("abcdefghij", fake_tokenizer, max_length=4, stride=2)
    assert len(ds) == 3  # starts 0, 2, 4


def test_gpt_dataset_targets_shifted_by_one(fake_tokenizer):
    ds = GPTDataset(TEXT, fake_tokenizer, max_length=8, stride=4)
    ids = torch.tensor(fake_tokenizer.encode(TEXT))
    for i in range(len(ds)):
        x, y = ds[i]
        assert x.shape == y.shape == (8,)
        torch.testing.assert_close(x[1:], y[:-1])
        torch.testing.assert_close(x, ids[i * 4: i * 4 + 8])


def test_create_dataloader_batches(monkeypatch, fake_tokenizer):
    monkeypatch.setattr(dataset_mod.tiktoken, "get_encoding", lambda name: fake_tokenizer)
    loader = create_dataloader(TEXT, batch_size=2, max_length=8, stride=8,
                               shuffle=False, drop_last=True)
    batches = list(loader)
    assert len(batches) > 0
    for x, y in batches:
        assert x.shape == y.shape == (2, 8)
        assert x.dtype == torch.long
