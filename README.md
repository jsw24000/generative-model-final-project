# PixArt-Sigma inference baseline

This project prepares an unmodified PixArt-Sigma text-to-image baseline for later
inference acceleration experiments. Code lives here; weights, datasets, the
Python environment, caches, logs, and generated images live on `/data`.

## Verified execution on 2026-12-09

The complete official model passed all 15 file checks, including upstream SHA256
checks for all four weight files. Offline loading and inference succeeded on an
NVIDIA RTX PRO 6000 Blackwell Workstation Edition. All four generated images were
viewed and agree with their prompts. The configuration was FP16, 1024 x 1024,
batch size 1, 20 DPM-Solver++ steps, CFG 4.5, and one warmup per process.

| Run | Generated images | Mean pipeline time | Peak allocated GPU memory |
| --- | --- | --- | --- |
| Official cactus prompt | 1 | 1.430 s | 14.46 GiB |
| COCO validation prompts, IDs 42 / 73 / 74 | 3 | 1.434 s | 14.46 GiB |

These are smoke-test timings on a shared GPU, not a controlled speed benchmark.
No FID or CLIP evaluation was run. Full validation evidence is recorded in
[`results/baseline_validation.json`](results/baseline_validation.json).
Generated PNGs and per-run manifests are in
`/data/generative-model-final-project/outputs/{cactus_smoke,coco_smoke}/`.

## Storage and environment

The default data root is `/data/generative-model-final-project`. The scripts
require `/data` to be a separate, writable mount and never fall back to the
system disk. Set `PIXART_DATA_ROOT` to use another dedicated directory **below
the same `/data` mount**. A missing directory must be created by its owner first.

The prepared environment is:

```bash
PYTHON=/data/generative-model-final-project/envs/pixart/bin/python
```

It uses Python 3.10, PyTorch 2.8.0 with CUDA 12.8, Diffusers 0.33.1, and
Transformers 4.51.3. The initial environment was copied into this project's
directory from a locally validated Blackwell-compatible environment. All
subsequent package changes apply to this independent copy. Exact installed
versions and the full package snapshot are in `manifests/environment.json` and
`manifests/environment.freeze.txt` under the data root.

For a fresh installation, use Python 3.10 or 3.11 with venv support:

```bash
PYTHON_BIN=python3.10 bash scripts/setup_environment.sh
```

GPU execution and `/data` writes require host access when running from a
restricted sandbox. Run these commands in a host terminal or through an
authorized host execution tool.

## Download and verify

```bash
"$PYTHON" scripts/download_model.py
"$PYTHON" scripts/prepare_coco.py
```

The model is the complete official
[`PixArt-alpha/PixArt-Sigma-XL-2-1024-MS`](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS),
pinned to revision `e102b3591cc82e97071b8b4cb90d834d0c487207`.
This includes the transformer, T5 text encoder, tokenizer, SDXL VAE, scheduler,
and configuration files. It downloads approximately 20.33 GiB of original
weights and metadata. Upstream LFS SHA256 values and file sizes are checked.
`manifests/model.json` is written only after verification succeeds.

The dataset is the official **COCO 2014 validation** image archive (40,504 images)
and 202,654 caption annotations. The original ZIPs remain available for CRC checks and
re-extraction. Archives plus extracted files need approximately 14 GiB. Download
and extraction use only `/data`; HTTPS certificate verification remains enabled.
Both archive SHA256 values are pinned in the preparation script.

An independent audit checked every image header and dimension, all 30K
image/caption pairings, and identical subset selection under the inference
environment's Python version. Results are in `manifests/dataset_audit.json`.
The original references are preserved, including 66 grayscale images; later
quality evaluation should consistently convert references to RGB.

Downloads use resumable HTTP ranges. To resume an interruption, run the same
command again. Do not remove `.part` or `.parts.json` files during a download.
The standard Hugging Face transport is also available with
`scripts/download_model.py --transport hub`.

On this host, a direct connection to the Hugging Face mirror was faster than
the configured proxy for individual large-file requests. The model download can
use it while retaining the official revision and official SHA256 verification:

```bash
"$PYTHON" scripts/download_model.py \
  --download-endpoint https://hf-mirror.com --direct --workers 32
```

This option changes the transport for large weights only. Official Hugging Face
metadata remains the authority for the model version, file sizes, and hashes.

## Generate images

Official example prompt, native 1024 x 1024 resolution:

```bash
"$PYTHON" scripts/infer.py \
  --prompt "A small cactus with a happy face in the Sahara desert." \
  --output-name cactus_smoke
```

Generate three images from the prepared COCO prompt list:

```bash
"$PYTHON" scripts/infer.py \
  --prompts-file /data/generative-model-final-project/datasets/coco2014/prompts/coco2014_val_30000_seed42.jsonl \
  --limit 3 --output-name coco_smoke
```

The defaults are FP16, batch size 1, 20 sampling steps, CFG 4.5, an empty
negative prompt, T5 maximum sequence length 300, and one complete warmup run.
The scheduler is loaded from the official model configuration. All components
remain on the GPU. No model compression, token pruning, caching, compilation,
quantization, or CPU offload is enabled. Diffusers uses its standard PyTorch
attention processor; the actual processor and scheduler are recorded per run.

Each output directory contains PNG images and `run.json`, including prompts,
COCO image/caption IDs where applicable, random seeds, model revision, scheduler
configuration, dependency versions, GPU details, output SHA256 values, and memory
statistics. Existing output directories are never overwritten.

The reported time covers a CUDA-synchronized pipeline call (text encoding,
denoising, and VAE decoding). It excludes model loading and PNG encoding. These
small smoke tests verify execution; timings on a GPU shared with another process
are not a controlled speed benchmark. No FID or CLIP score is computed in this step.

## Evaluation protocol and sources

The chosen main benchmark is **a project-defined COCO 2014 validation 30K subset**:
sort the 40,504 image IDs; select 30,000 without replacement using
`random.Random(42).sample`; sort the selected IDs; choose the lowest caption
annotation ID for each image. Per-image generation seed is `42 + index`.
The exact list and its SHA256 are stored under `datasets/coco2014/prompts` and
`manifests/dataset.json`. Each row points to its original reference image.
This is a reproducible local protocol, not a claim to recover an unpublished
paper-specific 30K sample list. Keep the list, seeds, sampler, resolution,
precision, and quality metric preprocessing fixed for future comparisons.

| Work | Training data | Evaluation data relevant to this project |
| --- | --- | --- |
| [DiffCR, CVPR 2025](https://arxiv.org/html/2412.16822v2) | Filtered LAION-5B for text-to-image finetuning | Main text-to-image evaluation uses 10K held-out LAION-5B samples; appendices H/J additionally use MS-COCO-30K. Main T2I setting is PixArt-Sigma 512, 20 DPM-Solver steps, CFG 4.5. |
| [EDiT, ICCV 2025](https://arxiv.org/html/2503.16726v2) | YE-POP, about 480K images | [PixArt-Eval-30K](https://huggingface.co/datasets/PixArt-alpha/PixArt-Eval-30K), including evaluations at 512 and 1024. This is a different dataset from COCO. |
| [DiTFastAttn, NeurIPS 2024](https://arxiv.org/html/2406.08552v2) | Acceleration does not require model finetuning | Uses MS-COCO 2014 captions and generates 30K images for PixArt-Sigma 1024/2048 evaluation, with 50 DPM-Solver steps. |

COCO is selected for its use across the relevant PixArt-Sigma acceleration work,
accessible fixed image/caption archives, and paired reference images for later
FID/CLIP evaluation. This first step downloads COCO, not LAION, YE-POP, or
PixArt-Eval-30K. Reproducing EDiT's reported quality scores requires its distinct
evaluation data and protocol. Similarly, the default 20-step smoke test does not
reproduce DiTFastAttn's 50-step quality settings.

Official resources: [PixArt-Sigma code](https://github.com/PixArt-alpha/PixArt-sigma),
[Diffusers pipeline](https://huggingface.co/docs/diffusers/v0.33.1/en/api/pipelines/pixart_sigma),
[COCO downloads](https://cocodataset.org/#download), and
[COCO terms](https://cocodataset.org/#termsofuse).
Upstream model and dataset terms remain applicable; no new license for those
assets is assigned by this project.

## Spatial CFG exploratory experiments

E1–E3 investigate guidance spatial compressibility, causal reconstruction-error
signals, and real matched-support sparse Transformer computation. See
[experiment commands](experiments/spatial_cfg/README.md),
[implementation and protocol](docs/spatial_cfg/experiment_design.md),
[Chinese experiment report](docs/spatial_cfg/experiment_report.md), and
[open research questions](docs/spatial_cfg/research_questions.md).
Experiment artifacts remain under `/data/generative-model-final-project/outputs/spatial_cfg/`.
The original baseline script and its requirements are unchanged.

## Spatial CFG Stage 2

E4–E8 study patch/position controls, all 28 layers of branch differences,
cross-branch context recovery, conditional-guided reconstruction and temporal CFG.
See the [commands](experiments/spatial_cfg/stage2/README.md),
[design](docs/spatial_cfg/stage2_experiment_design.md),
[Chinese report](docs/spatial_cfg/stage2_experiment_report.md),
[method decision](docs/spatial_cfg/stage2_method_decision.md), and
[measured summaries and audit](results/spatial_cfg/stage2_20261212_v1/).
The new run is `stage2_20261212_v1`; large artifacts remain on `/data`.
Experiments run serially with bounded CPU threads. Oracle results are separated
from real acceleration, and Stage 1 artifacts and baseline code are preserved.
