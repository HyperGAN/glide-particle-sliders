# GLiDE two-choice readout experiment

Run this study from the product checkout on branch `research/goal-A6-decisions`. The research files use the product's pinned editable installation, CPU encoder and stock normalized-v3 trainer. The baseline uses the arm-04 tuple, a residual64 critic, and a batch of eight. Its comparator doubles the batch to sixteen. Each fit runs 512 updates at five matched seeds with weight EMA disabled. The release and research cohorts have different ParticleGAN pins.

## Reproduce

Install the product as described in its README and obtain the locked 0.4B model. Put checkpoints and logs in a private local directory. Run each encoder and fit sequentially. The campaign launches one CPU process at a time, checks available memory before fitting or scoring, and writes a FULL every 128 updates. Existing completed fits are hash-checked and reused.

```sh
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
r=research/goal-A6
a=artifacts/a6
runs="$HOME/runs/A6"
mkdir -p "$runs"
.venv/bin/python "$r/data/build.py" "$a"
for concept in concision uncertainty; do
  nice -n 10 timeout 7200 .venv/bin/glide-particle-sliders prepare \
    --model-dir artifacts/native-model --threads 1 --dataset "$a/$concept.json" \
    --cache "$a/$concept-native.pt" --readout "$a/$concept-readout.pt"
done
nice -n 10 .venv/bin/python scripts/build_label_cache.py \
  --native-cache "$a/concision-native.pt" --output "$a/concision-label.pt"
PYTHONPATH="$r" .venv/bin/python -m pytest -q "$r/score/test_decisions.py"
.venv/bin/python "$r/campaign.py" dev "$runs"
.venv/bin/python "$r/campaign.py" freeze "$runs"
.venv/bin/python "$r/campaign.py" test "$runs"
```

The concision training target uses the product's authored preferred-slot offset of +1.5 and −1.5 on the other slot. Uncertainty training uses the native logits for the explicit positive instruction. Dataset assembly keeps question text and option order fixed between each neutral/positive pair. Both orders of every group share a split. The legacy v1 test, v2 fresh80 and v3 fresh80 preference rows are excluded. The 24 historical v3 unrelated rows serve as concision development controls. All research held-out scenarios were written and frozen before scoring.

Each run directory retains the export, training config, exact commands and panel scores. The primary score is the mean change in intended native logit margin. Score the cached RAW at 0, .5, .75, 1, and 1.25 on development. An optional order-averaging audit measures decisions from both orders at strength one. The study uses the single native readout at inference for the registered margin. The manifest `frozen.json` pins the development-selected cells and per-seed scalar before held-out comparisons.

For a selected run, invoke `live.py` in a fresh process with its exact cache, generated dataset, readout, RAW run directory, model directory, and frozen strength. It runs the shipped `live-check` command and records its exit. A separate replay attaches the normalized-v3 export to the real encoder and checks public probabilities at OFF, .5, 1 and the frozen strength. Both results appear separately.

The historical arm-04 scorer in `historical.py` needs the original 0.13.0/0.9.5 product environment plus the archived cache, readout, RAW and fresh104 unrelated cache. It checks the expected hashes before rereading outputs. The central recipe card records the current five-seed comparisons and links the small JSON receipts. Weights and encoded tensors stay local.

## Audit the evidence

From the final research checkout, point `A6_CORE_REPO` to a clone of HyperGAN/particle-sliders that contains the product's pinned core commit. Pass a new local scratch directory to the RAW replay. The parent repository stores the two protocol revisions and the resulting ledger.

```sh
.venv/bin/python research/goal-A6/replay.py "$runs" artifacts/a6 /tmp/a6-replay
.venv/bin/python research/goal-A6/evidence.py "$runs" "$A6_CORE_REPO" \
  --protocol-sha 580f54ba41476e74de2d34217f88b1f6f5531531 \
  --confirmation-protocol-sha 3c17a3ee5fa9adcba4f87346fbffb43ee6b98e55
python research/goal-A6/audit_receipts.py "$A6_CORE_REPO"
```

The evidence generator writes into the central A6 receipt and ledger paths. It requires the archived seed-7 replay receipt already present in that checkout. The RAW replay compares all captured row decisions and development selection, and the independent audit reconstructs margins, order agreement, collateral and ECE from the JSON logits.
