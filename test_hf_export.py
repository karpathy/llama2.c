"""Exercise the HF loader without downloading a model or requiring transformers."""
import sys
from types import SimpleNamespace

import pytest
import torch

from export import load_hf_model


@pytest.fixture
def hf_config(monkeypatch):
    config = SimpleNamespace(hidden_size=8, num_hidden_layers=1, num_attention_heads=1,
                             vocab_size=8, intermediate_size=8, rms_norm_eps=1e-5,
                             max_position_embeddings=8)
    weights = {
        "model.embed_tokens.weight": torch.eye(8),
        "model.norm.weight": torch.ones(8),
        "lm_head.weight": torch.eye(8),
    }
    for name in ("input_layernorm", "post_attention_layernorm"):
        weights[f"model.layers.0.{name}.weight"] = torch.ones(8)
    for module, projections in (("self_attn", "qkvo"), ("mlp", ("gate", "down", "up"))):
        for proj in projections:
            weights[f"model.layers.0.{module}.{proj}_proj.weight"] = torch.zeros(8, 8)
    model = SimpleNamespace(config=config, state_dict=lambda: weights)
    loader = SimpleNamespace(from_pretrained=lambda path: model)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=loader))
    return config


@pytest.mark.parametrize("field,value", [
    ("hidden_act", "gelu"),
    ("attention_bias", True),
    ("mlp_bias", True),
])
def test_hf_loader_rejects_unsupported_layers(hf_config, field, value):
    setattr(hf_config, field, value)
    with pytest.raises(ValueError, match=field):
        load_hf_model("local")


@pytest.mark.parametrize("activation", [None, "silu", "swish"])
def test_hf_loader_accepts_compatible_layers(hf_config, activation):
    if activation is not None:
        hf_config.hidden_act = activation
        hf_config.attention_bias = hf_config.mlp_bias = False
    model = load_hf_model("local")
    assert model(torch.tensor([[1]])).argmax().item() == 1
