"""Paired native READOUT qualification on synthetic frozen logits."""
import torch

from glide_particle_sliders import binding as product
from particle_sliders.inference import open_inference


def test_paired_stock_updates_and_exact_replay(cache):
    path, packet, readout = cache
    cfg = product.paired_config(cache_file=str(path), steps=2)
    with product.PAIRED_BACKEND.open(cfg) as run:
        assert run.game.signature["pg_version"] == "0.17.0"
        assert run.game.signature["formulation"]["rank"] == 16
        assert run.game.backend.network.particles.shape == (256, 4)
        run.train()
        trained = run.evaluate(0, split="test", strength=1.)
        off = run.evaluate(0, split="test", strength=0.)
        assert torch.isfinite(trained).all() and not torch.equal(trained, off)
        artifact = run.export_inference(selection="raw")
    with open_inference(artifact, backend=product.PAIRED_INFERENCE, options=dict(readout_file=str(readout)),
                        operation="response") as restored:
        assert torch.equal(trained, restored.response(hidden=packet["neutral_hidden"][4:5], strength=1.))
