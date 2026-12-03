import torch
import torch.nn.functional as F

from transformer.config import CONFIG
from transformer.feed_forward import FeedForward
from transformer.gelu import GELU
from transformer.layer_norm import LayerNorm


def test_config_has_expected_keys():
    expected = {"vocab_size", "context_length", "emb_dim", "n_heads",
                "n_layers", "drop_rate", "qkv_bias"}
    assert set(CONFIG) == expected
    assert CONFIG["emb_dim"] % CONFIG["n_heads"] == 0


def test_gelu_matches_torch_tanh_approximation():
    x = torch.linspace(-6, 6, 200)
    torch.testing.assert_close(GELU()(x), F.gelu(x, approximate="tanh"))


def test_layer_norm_zero_mean_unit_var():
    ln = LayerNorm(32)
    x = torch.randn(4, 7, 32) * 3 + 2
    out = ln(x)
    assert out.shape == x.shape
    torch.testing.assert_close(out.mean(-1), torch.zeros(4, 7), atol=1e-5, rtol=0)
    torch.testing.assert_close(out.var(-1, unbiased=False), torch.ones(4, 7), atol=1e-3, rtol=0)


def test_layer_norm_params_are_learnable_per_feature():
    ln = LayerNorm(32)
    assert ln.scale.shape == (32,) and ln.shift.shape == (32,)
    with torch.no_grad():
        ln.scale.fill_(2.0)
        ln.shift.fill_(1.0)
    out = ln(torch.randn(3, 32))
    torch.testing.assert_close(out.mean(-1), torch.ones(3), atol=1e-5, rtol=0)


def test_feed_forward_shape_and_hidden_size(tiny_cfg):
    ff = FeedForward(tiny_cfg)
    d = tiny_cfg["emb_dim"]
    assert ff.layers[0].out_features == 4 * d
    assert ff.layers[2].in_features == 4 * d
    assert ff(torch.randn(2, 5, d)).shape == (2, 5, d)
