# GLiDE particle sliders

**Calculated memory:** Native CPU encoder/cache preparation: **8 GiB host / 0 GiB GPU** at batch 2/512 tokens. Cached-head training: **4 GiB host**, with encoder unloaded. [Full memory ledger and limits](MEMORY.md). These are planning estimates, not measured peaks.

Native text-decision readout particles for [`fastino/GLiDE-0.4B`](https://huggingface.co/fastino/GLiDE-0.4B), using ParticleGAN 0.18.1. Fresh `glide-particle-sliders experiment` runs use the joint2 shared-net generator (`particle-joint2-r16-v1`, backend `glide-readout-joint2`) on the frozen decision readout. A shared width-128 joint comparator critic (fixed-stateless spectral norm) scores the two output logits against each row’s own teacher and neutral with common noise σ = 0.15. The generator has rank 16, alpha 8, one shared mixing net of width 384 and one 256 × 4 cloud. Archived Anima V2 (`glide-readout-anima-v2`, cycle28 branch width 96, paired-form critic) RAWs still load under their own backend name; their FULLs resume with the product revision that wrote them. The cached encoder stays frozen. Each row supplies one position to the critic. RAW output is evaluated with `ema_decay=None`. Built with Fastino GLiDE.

The [pretrained Joint2 run](docs/complete-decision-panels.json) tied all three learning rates at zero development gain. We replayed every tied RAW with the full 0.4B encoder. The original model selected 3 of 32 concise answers. At strength one the three exports selected 3, 2 and 2. All four controls remained correct. This experiment does not establish an improvement.

The earlier Anima V2 run predates the Joint2 port. A pretrained 0.4B run measured **zero concise-choice transitions** on the held-out set. After 128 paired updates at G LR 0.00075, the same 3 of 32 main choices were concise at strengths 0, 0.25, 0.5, 0.75 and 1. All four controls stayed correct. The frozen positive-prompt teacher itself chose concise on 1 of 32 main rows. This run adapted GLiDE’s single decision readout and shows no intended-effect gain for that configuration. The frozen encoder, FULL next update, standalone RAW and public API replay checks passed. [Configuration, transition probabilities and held-out counts](docs/paired-native-effect-20261206.json).

For the 0.16.0 HNDL readout, normalized and scoped RAW/FULL cohorts, use their [original product and dependency pins](https://github.com/HyperGAN/glide-particle-sliders/tree/1682f45). Saved ParticleGAN 0.11.1 runs use their original dependency pins. The previous
main preserves that readout runtime and the scoped API.
[GLiDE 0.1.0 source](https://github.com/HyperGAN/glide-particle-sliders/tree/4fcbfde79c7a0f0a0063175faa30b557272eff91).

**Historical HNDL intended-effect result:** four existing full recipes **arm04/05/06/07 tie**, all **G0.001/batch8/RAW512/horizon512/seed7**, with D/bank combinations retained separately. Each has mean binary concise-choice ON−OFF **1** over the original16 main ordered DEV rows. No unique D/bank recipe or default is selected. See [current rates and method](LEARNING-RATES.md), [all13 first-count results and exact options](docs/finished-output-learning-rates.md), and [portable metadata](https://github.com/HyperGAN/glide-particle-sliders/blob/3719eace8e84acced3c37eed8a438ba79bf3bfce/docs/finished-output-rate.json).

The historical SSE-selected batch32 run and fresh104 results remain [separate diagnostic evidence](docs/HYPERPARAMETERS.md): relative SSE1.113→0.327 versus OFF1.000, second seed0.475, with original control/choice measurements unchanged. They do not select the current four-way tie or confirm all four recipes. Reuse completed searches, RAWs, outputs and first counts; no new confirmation is required. [Throughput](docs/THROUGHPUT.md) and the [initial negative experiment](docs/EXPERIMENT.md) retain their original scopes.

The reviewed implementation from [PR1](https://github.com/HyperGAN/glide-particle-sliders/pull/1) merged on 2026-11-09 at [`e058591d`](https://github.com/HyperGAN/glide-particle-sliders/commit/e058591d1ac12042609dfe58504cebc8d9235ae0); its reviewed Source head `29075f79269d1976071575e9d0ce8d569458fc3b` is retained as an ancestor. The [public repository](https://github.com/HyperGAN/glide-particle-sliders) publishes source and weight-free measurements. This source merge publishes no model weights, server or deployment and does not change captured native identities.

**Campaign status, 2026-11-09:** the existing frozen core0.13.0 / archived ParticleGAN native
bundle is Root-adopted, and twelve saved fresh-anchor OFF/ON decision previews
are published in the campaign sampler. These are separate from the original
main16 LR comparison. [Portable status evidence](https://github.com/HyperGAN/glide-particle-sliders/blob/3719eace8e84acced3c37eed8a438ba79bf3bfce/docs/finished-output-rate.json)
records the actual adoption/publication artifact identities. Ordinary Generate
remains unavailable and published weights remain zero; no new native proof,
training, inference or rating was required for this status update.

## Architecture

GLiDE is a bidirectional Ettin/ModernBERT encoder with 28 layers, width 1024 and a native bias-free `Linear(1024,255)` decision readout. It has no image encoder and does not generate text. Its 255 outputs are option positions, not semantic classes.

The earlier readout cohort freezes the complete pretrained model and attaches the vendored rank 8 / alpha 8 HNDL particle projection to its existing readout. A single real `128×4` trainable particle bank participates in the conditional PG game. The shared router conditions its readout changes on the native pooled representation. Only the first two active choice logits receive supervision; other adapter output rows remain exactly zero. This product is scoped to **two-choice text decisions**.

The normalized v3 backend applies TRAIN-only centering/global RMS to the adapter branch alone and uses a response-only HNDL residual critic. The fixed statistics serialize as network buffers; the pretrained readout still receives unchanged native inputs. The historical SSE-selected recipe was G=.001,D=.018,bank=.03,batch32,horizon512, no weight EMA; it is not the current intended-effect recommendation. The four tied batch8 recipes and exact multiplier literals are recorded above. Original source-bound cohorts remain separate.

The encoder is cached for head training. Caches come from the bundled native `Glide` runtime, using its dual tokenizers, chat template, truncation, left padding, positional IDs and final `(` pooling before `[SEP]`. The public inference API runs under `inference_mode`, so training calls the differentiable native readout with ordinary frozen tensors instead. A fresh-process live check attaches the same exported head to the real encoder and exercises `Glide.decide_batch`.

Dependency direction is the product uses shared Particle Sliders and its ParticleGAN dependency, plus pinned HyperGAN and HNDL. The product contains no replacement GAN loss, optimizer, checkpoint engine or inference serialization. `binding.py` supplies only native geometry, construction, data rows, attachment and cleanup. Shared code performs updates, full-state continuation, evaluation, raw export and native-only reload. EMA is explicitly disabled. Execution is CPU-only in this tested cohort and rejects CUDA device options.

The [opt-in GLiDE-9B package](native9b/README.md) supports recurrent prompt-steering replay with its pinned publisher runtime.

## Strength on a native decision

The native encoder processes the whole question in one bidirectional pass.
It pools the last real token before `[SEP]` and calls the adapted readout
once per question. Each row of the readout input is one question, and the
first two logits identify its answer options. [Pinned encoder](https://huggingface.co/fastino/GLiDE-0.4B/blob/6bda7ab91aeb36dcad6d27828a8871e548c7fc71/glide/encoder.py#L51) · [Product binding](src/glide_particle_sliders/binding.py).

Use a single scalar `strength` with the saved RAW readout. The shared early
and late profiles reduce to this same scalar for one intervention. CFP could
choose a single edit from a calibrated pooled representation. CLABS needs
successive interventions within a request for its feedback to affect later
steps. PSR on the pooled representation would require a separate fitted
coefficient and held-out decision evaluation. Scheduled strength gains are
unmeasured for this scorer. [Shared steering methods](https://github.com/HyperGAN/particle-sliders/blob/b1f780decc516808cfd3019d5e5b674457161f86/docs/strength-schedules.md#activation-dependent-steering).

## Install and run a fresh cohort

The installed software fixtures use Python 3.12, Torch 2.13.0+cpu,
Transformers 5.3.0, Tokenizers 0.22.2 and HNDL 0.10.0. Pretrained
encoder and finished-output qualification for Unified v20 is pending.

The CLI reads the package metadata and native lock from the checkout or the
installed wheel. The shared core is an immutable Git dependency
and the HNDL builder and graph assets are pinned directly by this product.

The `experiment` command applies Export v2 using training groups alone. It
checks the delivered weights against the live calibrated model and reopens each
`raw-inference.pt` for development scoring. Keep its `.export-v2.json` receipt
with the file for replay. FULL checkpoints retain the training state.

Selection ranks the mean matched main-case concise-choice
gain at strength 1 versus OFF. SSE stays diagnostic. All tied best candidates
retain their RAW exports. The default live check requires a unique
winner. Add `--all-maxima` to test every maximum at strengths zero and one,
including ties. This loads the encoder once, runs the full public decision API
and writes `complete-replay.json` alongside the original results.
No test case participates in selection. Existing experiments and their inputs are archived with their old pins.

```bash
python3.12 -m venv .venv
.venv/bin/pip install 'torch==2.13.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[test]'
python3 scripts/download_model.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/glide-particle-sliders prepare \
  --model-dir artifacts/native-model \
  --cache artifacts/cache.pt --readout artifacts/readout.pt
CUDA_VISIBLE_DEVICES='' .venv/bin/glide-particle-sliders experiment \
  --cache artifacts/cache.pt --readout artifacts/readout.pt \
  --output artifacts/engine-run-1 --steps 128 --rates 0.0001 0.001 0.01
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/glide-particle-sliders live-check \
  --model-dir artifacts/native-model --cache artifacts/cache.pt \
  --experiment artifacts/engine-run-1 --all-maxima --threads 1
.venv/bin/python -m pytest -q
```

The model revision is `6bda7ab91aeb36dcad6d27828a8871e548c7fc71`. Every required asset is SHA256-locked. The paired default installs shared core `0fcc428add5f94378cf57e7170c682d20b814b50` (core 0.18.1, joint2) with the `unified_v20` recipe. The HNDL readout, normalized and residual backends now also run on core 0.18.1; artifacts saved under the original core `9e3a89867cf98109c0cc8e8ef7800449697bfdd9` resume with the original pins. Downloading is a separate preparation step. Training and live checks load local files.

In that historical workflow, output directories were immutable. Each candidate wrote per-update logs, checkpoints at32/64/128 and a RAW inference artifact. The original128-update search selected minimum RAW FP64 equal-example relative SSE, then evaluated test results; its32→33 proof deliberately compared one next update. Those completed results and code remain unchanged, including the historical finish-every-finite-arm policy. They are not future search/proof/confirmation requirements. Current selection uses only equal-case main concise-choice ON−OFF, retains the four full ties, and reuses completed work without replaying updates.

The original workspace's `.venv` used previously installed pinned dependencies
through local `.pth` entries; that is historical execution provenance, not a
portable environment promise. The receipt-producing CLI requires the source
layout described above. Registered response/inference bindings are separate
package APIs and do not call that CLI receipt helper; this distinction is not
new wheel/native qualification. All saved Source, model and RAW identities
remain unchanged.

## Scope and license

The dataset is original synthetic preference examples, not Mikkel's actual preference labels. Candidate pairs, reversal groups and domains are split explicitly. This is neutral→concise instruction distillation; negative strength is extrapolation, and broader255-option transfer or encoder fine-tuning has not been established.

The independent integration source is [MIT licensed](LICENSE); [the top-level NOTICE](NOTICE) explains its scope and shared-code attribution. Fastino's [Community License](licenses/GLiDE-LICENSE) applies to its contributions and derivative model weights. It includes commercial attribution and revenue-dependent production terms. The [GLiDE NOTICE](licenses/GLiDE-NOTICE) and [Ettin MIT license](licenses/Ettin-encoder-400m-LICENSE) are preserved. This repository does not relicense the pretrained model or publish any weights.


## Scoped initialization for cached rows

The separate cached initialization API is pinned to GLiDE 0.1.0 in its
original runtime. See its owning-distribution prerequisites and software
qualification. [Archived scoped API](https://github.com/HyperGAN/glide-particle-sliders/blob/4fcbfde79c7a0f0a0063175faa30b557272eff91/SCOPED-INITIALIZATION.md)

Earlier campaign receipts, including the full machine-readable run reports remain available in the [archived source](https://github.com/HyperGAN/glide-particle-sliders/tree/3719eace8e84acced3c37eed8a438ba79bf3bfce).

## Merge GLiDE-0.4B decision readout adapters

Install this package with `pip install ".[merge]"`. Create one safetensors file containing the independently routed sources and their signed strengths.

```sh
particle-slider-merge --model glide-llm --slider first.pt 0.75 --slider second.pt -0.4 --out merged.safetensors
```

Run `glide-particle-sliders response --adapter merged.safetensors --readout readout.pt --hidden hidden.json --strength 0.75` on the original encoder’s [B,1024] activation rows. Each source retains its own trained normalization. Outer strength zero bypasses the merged effect. This exact representation retains the native parameter banks and uses approximately their combined storage.
