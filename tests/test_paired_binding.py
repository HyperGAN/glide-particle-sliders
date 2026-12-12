"""Paired native READOUT qualification on synthetic frozen logits."""
import torch

from glide_particle_sliders import binding as product
from glide_particle_sliders import merge as merged
from particle_sliders.inference import open_inference
from particle_sliders.response import open_response


def test_installed_paired_backend_and_raw_load_at_zero_updates(cache):
    path, packet, readout = cache
    config = product.paired_config(cache_file=str(path), steps=2)
    assert config.backend == product.JOINT2_NAME
    with open_response(config) as run:
        assert run.game.signature["pg_version"] == "0.18.0"
        assert run.game.signature["formulation"]["formulation"] == "particle-joint2-r16-v1"
        assert run.game.backend.network.net is run.game.backend.slider.net
        assert run.game.recipe.critic_formulation == "unified_v20"
        assert run.game.recipe.optimizer_family == "unified_v20_equil"
        expected = run.evaluate(0, split="test", strength=1.)
        artifact = run.export_inference()
        assert artifact["origin"]["completed_steps"] == 0
        assert artifact["origin"]["pg_version"] == "0.18.0"

    path.unlink()
    with open_inference(artifact, options={"readout_file": str(readout)}, operation="response") as reopened:
        actual = reopened.response(hidden=packet["neutral_hidden"][4:5], strength=1.)
        assert torch.equal(actual, expected)


def test_current_paired_raw_loads_from_the_product_rack(cache):
    path, packet, readout = cache
    hidden = packet["neutral_hidden"][4:5]
    sources = []
    values = []
    for seed, weight in ((7, .8), (33, -.4)):
        config = product.paired_config(cache_file=str(path), steps=2, seed=seed)
        source = path.with_name(f"raw-{seed}.pt")
        with open_response(config) as run:
            with torch.no_grad():
                run.game.backend.slider.adapter.up.weight.fill_(.002)
            run.export_inference(source)
            base = run.evaluate(0, split="test", strength=0.)
            expected = run.evaluate(0, split="test", strength=1.)
        with merged.open_inference(source, options={"readout_file": str(readout)}) as native:
            assert torch.equal(native.response(hidden=hidden), expected)
        sources.append({"path": str(source), "weight": weight})
        values.append((expected, weight))

    path.unlink()
    output = path.with_name("merged.safetensors")
    merged.merge({"model": "glide-llm", "sources": sources, "output": str(output)})
    with merged.open_inference(output, options={"readout_file": str(readout)}) as native:
        assert torch.equal(native.response(hidden=hidden, strength=0.), base)
        expected = base + sum((value - base) * weight for value, weight in values)
        torch.testing.assert_close(native.response(hidden=hidden), expected, atol=1e-6, rtol=1e-6)


def test_paired_stock_updates_and_exact_replay(cache):
    path, packet, readout = cache
    cfg = product.paired_config(cache_file=str(path), steps=2)
    with product.JOINT2_BACKEND.open(cfg) as run:
        assert run.game.signature["pg_version"] == "0.18.0"
        assert run.game.signature["formulation"]["rank"] == 16
        assert run.game.backend.network.particles.shape == (256, 4)
        run.train()
        trained = run.evaluate(0, split="test", strength=1.)
        off = run.evaluate(0, split="test", strength=0.)
        assert torch.isfinite(trained).all() and not torch.equal(trained, off)
        artifact = run.export_inference(selection="raw")
    with open_inference(artifact, backend=product.JOINT2_INFERENCE, options=dict(readout_file=str(readout)),
                        operation="response") as restored:
        assert torch.equal(trained, restored.response(hidden=packet["neutral_hidden"][4:5], strength=1.))


def test_archived_anima_v2_readout_still_trains_and_raw_loads(cache):
    path, packet, readout = cache
    cfg = product.archived_paired_config(cache_file=str(path), steps=2)
    assert cfg.backend == product.PAIRED_NAME
    with product.PAIRED_BACKEND.open(cfg) as run:
        assert run.game.signature["formulation"]["formulation"] == "anima-2b-v2"
        assert not hasattr(run.game.backend.network, "net")
        run.train()
        trained = run.evaluate(0, split="test", strength=1.)
        source = path.with_name("archived-raw.pt")
        run.export_inference(source, selection="raw")
    path.unlink()
    with merged.open_inference(source, options={"readout_file": str(readout)}) as native:
        assert torch.equal(trained, native.response(hidden=packet["neutral_hidden"][4:5], strength=1.))
