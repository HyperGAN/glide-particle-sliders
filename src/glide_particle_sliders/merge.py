"""Merge independently normalized GLiDE decision readouts and replay on native logits."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import torch

from .binding import PAIRED_NAMES

MODEL = "glide-llm"
BACKENDS = ("glide-readout-particles", "glide-residual-critic-particles-v2",
            "glide-normalized-readout-particles-v3", *PAIRED_NAMES)
ARCHIVED = "glide-native-normalized-readout-GPU-PG0100-v1"


def _legacy(raw):
    meta = raw["metadata"]
    if (set(raw) != {"metadata", "network", "weights", "ema_decay"} or raw["weights"] != "raw"
            or raw["ema_decay"] is not None or meta.get("protocol") != ARCHIVED
            or meta["cached_encoder_identity"]["model_id"] != "fastino/GLiDE-0.4B"):
        raise ValueError("Expected a trained GLiDE-0.4B RAW normalized readout")
    state = raw["network"]
    dims = [(128, 4), (8, 1024), (16, 8), (16,), (16, 16), (16,), (16, 16), (16,),
            (4, 16), (4,), (48, 12), (48,), (48, 48), (48,), (48, 48), (48,),
            (8, 48), (8,), (255, 8)]
    layout = {f"weights.{i}": shape for i, shape in enumerate(dims)}
    layout.update(input_center=(1024,), input_rms=())
    if (set(state) != set(layout)
            or any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32
                   or tuple(v.shape) != layout[k] or not v.isfinite().all() for k, v in state.items())
            or state["input_rms"].item() <= 0):
        raise ValueError("Invalid GLiDE native bank, normalization or projection parameters")
    return dict(protocol=ARCHIVED, model=meta["cached_encoder_identity"],
                readout=meta["frozen_readout_sha256"], hndl=meta["hndl"],
                schema={k: list(v.shape) for k, v in state.items()})


def _identity(path, model):
    from particle_slider_merging.native import raw_identity
    if model != MODEL:
        raise ValueError("Expected a GLiDE decision readout")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if "specification" not in raw:
        return _legacy(raw)
    def cohort(packet):
        spec = packet["specification"]
        # Every initial tensor is replaced with exported RAW weights/buffers.
        return dict(spec, configuration={k: v for k, v in spec["configuration"].items() if k != "seed"})
    return raw_identity(path, BACKENDS, identity=cohort)


def merge(request):
    from particle_slider_merging.union import write_union
    if request["model"] not in ('glide-llm', 'glide', 'glide-particle-sliders'):
        raise ValueError("Unknown glide-llm product")
    return write_union(dict(request, model=MODEL), validate=_identity)


def _archived_owner(raw, readout_file):
    from .binding import load_readout_file, readout_from_packet
    from .binding_normalized_v3 import NormalizedReadoutSlider

    cohort = _legacy(raw)
    pkt = load_readout_file(readout_file)
    weight = pkt["readout_weight"]
    identity = dict(shape=list(weight.shape), dtype=str(weight.dtype),
                    sha256=sha256(weight.contiguous().numpy().tobytes()).hexdigest())
    digest = sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if digest != cohort["readout"] or pkt["model_identity"] != cohort["model"]:
        raise ValueError("GLiDE base readout or encoder identity differs from the training receipt")
    owner = NormalizedReadoutSlider(readout_from_packet(pkt), model_identity=cohort["model"],
                                    center=raw["network"]["input_center"], rms=raw["network"]["input_rms"])
    try:
        # The training runtime used a different ParticleGAN release. The
        # deployed projection is fully specified by this pinned builder and graph.
        deployed = owner.adapter._identity
        keys = ("profile", "hndl_version", "hypergan_commit", "hypergan_build_provenance_sha256",
                "projection_sha256")
        if any(deployed[k] != cohort["hndl"][k] for k in keys):
            raise ValueError("GLiDE native HNDL projection differs from the trained graph")
        owner.network.load_state_dict(raw["network"], strict=True)
        return owner
    except BaseException:
        owner.close()
        raise


class ReadoutSession:
    def __init__(self, owner, cleanup):
        self.owner = owner
        self.cleanup = cleanup

    def response(self, *, hidden, strength=1., seed=0):
        with torch.no_grad():
            return self.owner.response(hidden, strength=strength)

    def close(self):
        self.cleanup.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def open_inference(artifact, *, options=None, operation="response", **request):
    from particle_sliders.inference import open_inference as open_native
    from particle_slider_merging.projections import install_residuals
    from particle_slider_merging.union import open_rack

    options = dict(options or {})
    if operation != "response" or options.keys() - {"device", "readout_file"} or options.get("device", "cpu") != "cpu":
        raise ValueError("GLiDE merges use the CPU native readout response")
    readout = options["readout_file"]
    with ExitStack() as stack:
        sources = stack.enter_context(open_rack([(Path(artifact), 1.)], model=MODEL))
        owners = []
        cohort = None
        for path, weight in sources:
            signature = _identity(path, MODEL)
            if owners and cohort != signature:
                raise ValueError("GLiDE source readout contracts differ")
            cohort = signature
            raw = torch.load(path, map_location="cpu", weights_only=True)
            if "specification" in raw:
                session = stack.enter_context(open_native(raw, options=options, operation=operation, **request))
                network = session.binding.network
                scale = network.scaled if raw["specification"]["backend"] in PAIRED_NAMES else network._scale_context
                owner = scale.__self__
            else:
                owner = _archived_owner(raw, readout)
                stack.callback(owner.close)
            owners.append((owner, weight))
        first, nominal = owners[0]
        extra = []
        for owner, weight in owners[1:]:
            # The copied native readout is private to this leaf. Its full branch
            # (including its TRAIN center/RMS hook) supplies only its own delta.
            branch = owner.adapter
            stack.callback(setattr, branch, "org_forward", branch.org_forward)
            branch.org_forward = lambda x: 0
            stack.enter_context(owner.scaled(1.))
            extra.append((weight, branch))
        if extra:
            stack.callback(install_residuals([(first.adapter, nominal, extra)]))
        return ReadoutSession(first, stack.pop_all())


merge.open_inference = open_inference
