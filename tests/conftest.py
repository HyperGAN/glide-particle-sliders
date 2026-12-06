"""Deterministic native readout data shared across source cohorts."""
import pytest
import torch

from glide_particle_sliders import binding as product


@pytest.fixture
def cache(tmp_path):
    generator = torch.Generator().manual_seed(11)
    weight = torch.randn(255, 1024, generator=generator) * .02
    hidden = torch.randn(6, 1024, generator=generator)
    neutral = torch.nn.functional.linear(hidden, weight)[:, :2]
    teacher = neutral + torch.tensor([[.1, -.1], [-.1, .1], [.1, -.1], [-.1, .1], [.1, -.1], [-.1, .1]])
    packet = dict(schema=product.CACHE_SCHEMA, model_identity=dict(model_id=product.MODEL_ID,
        revision="1" * 40, qualification="synthetic1024x255 fixture; no pretrained execution"),
        readout_weight=weight, readout_bias=None, neutral_hidden=hidden,
        neutral_logits=neutral, teacher_logits=teacher,
        row_ids=[str(i) for i in range(6)], splits=["train"] * 4 + ["test"] * 2)
    path = tmp_path / "cache.pt"
    torch.save(packet, path)
    model = dict(schema=product.MODEL_SCHEMA, model_identity=packet["model_identity"],
                 readout_weight=weight, readout_bias=None)
    model_path = tmp_path / "readout.pt"
    torch.save(model, model_path)
    return path, packet, model_path

