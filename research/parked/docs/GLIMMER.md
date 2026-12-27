# Muse Glimmer 1.5 30B (parked)

See the [archive setup](../README.md) before running these historical experiments.

Use the [original checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
as the BF16 reference. Keep the entire directory, including the tokenizer, chat
template, config, index and safetensors shards. These commands read it in place.
Use Apple Silicon Python with MLX-LM including `mlx_lm.models.muse_glimmer`.
Tested with MLX 0.32.4 and MLX-LM 0.32.3.dev8+g0d4d3d04f. The server uses
MLX-LM's Python provider API, which may differ across releases.

```sh
# Defaults to the Hugging Face cache, offline. Optionally pass a local directory.
python3 research/parked/tools/glimmer_server.py --check-bf16
python3 research/parked/tools/glimmer_server.py --port 8080
# In a second terminal
.build/release/ink --server http://127.0.0.1:8080 --model-name muse-glimmer -p 'Hello'
```

The check loads the text model lazily, validates names, shapes and BF16 dtypes,
and checks for a chat template. It does not verify shard checksums. Serving
materializes the text weights, so budget roughly 56 GiB plus KV and workspace
for BF16. Use the default unpacked path for baseline comparisons. Optional
`--pack` combines gate and up rows per layer, preserving compatible MLX
quantization scales and biases. This saves a projection dispatch and needs
temporary memory during loading. It does not quantize the source.
Run `python3 research/parked/tools/test_glimmer.py` for synthetic prefill and cached decode parity.

The local server is single-request, text-only and uses Metal. Ink's embedded
GGUF loader, Inkling LoRAs, expert streaming and draft models do not apply.
On an M5 Max, the original 12 shards yielded 627 BF16 text tensors
(51.88 GiB). One greedy arithmetic prompt (166 input tokens, 32 generated)
returned the same correct answer with and without packing at about 10 tok/s.
MLX reported 56.24 GB peak across both runs. This is a smoke test. Raw output
contains Muse channel markers. Tool calls and channel handling need validation.

The separate Meta assistant contains 81 BF16 tensors. It uses DFlash2 with
16-token blocks and target layers 1, 13, 25, 37 and 49. The GGUF bundle
includes its own DFlash draft, Q4_K target and vision projector. Ink's GGUF
reader can inspect their directories. Neither drafter nor the GGUF model
is wired into this MLX server.

## Dense ANE experiment

The [text config](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json)
has 52 independent layers, 6,656 hidden channels, and 19,968 SwiGLU channels.
Three sliding RoPE layers precede each global NoPE layer. MLX handles that
schedule and the separate local and global KV caches.

```sh
clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
  -framework IOSurface research/parked/tools/ane_prefill_probe.mm -o /tmp/ink-glimmer-probe
/tmp/ink-glimmer-probe --only glimmer-full --n 512 --iters 5
/tmp/ink-glimmer-probe --only glimmer --n 512 --iters 5
```

Synthetic M5 Max medians for 512 tokens, using the existing static ANE
convolution and uncapped SwiGLU graph with private Apple APIs:

| Format | Full FFN | One 3,328-channel slice | Six times slice median |
| --- | ---: | ---: | ---: |
| W4 per channel | 32.50 ms | 3.69 ms | 22.14 ms |
| LUT2 per tensor | 23.91 ms | 3.73 ms | 22.38 ms |

The sliced probe repeats one resident slice. Real execution needs six distinct
gate/up row ranges with matching down-projection columns. Sum all six outputs
before post-FFN normalization and the residual add. The estimates exclude
that reduction, residency changes, GPU synchronization, attention and logits.
The server does not yet dispatch to ANE. Compare real BF16 activations and
logits before selecting a weight format.

## Extreme Neo pilot

The target is a text-only coding and automation student for the 8 GB A18 Pro,
with roughly 2 GiB process footprint and 30+ tokens/s. This experiment runs
on the large teacher host. It leaves both Hugging Face snapshots intact.
Image and video share the vision encoder. Neither is loaded into the student.
Keeping all token IDs preserves arbitrary file contents, identifiers, byte
fallback, and control tokens.

```sh
python3 research/parked/tools/glimmer_neo.py --lut2 --out eval_runs/glimmer_neo_refit
python3 research/parked/tools/test_glimmer.py
/tmp/ink-glimmer-probe --only glimmer-neo --n 512 --iters 15
```

The pilot consumes the local Ink harness training traces specified by
`--data`. It saves selected channel indices and a JSON report. It simulates
quantized weights in BF16 and does not produce a deployable checkpoint.
It keeps 52 layers, residual width 6,656, both KV heads and the original
local/global schedule. Rank FFN channels and query heads by activation energy
times squared output-column norm. Keep 3,840 channels and six query heads per
KV group. Refit down and attention output matrices by ridge regression on
the discarded contribution. The second fit compensates for quantizing the
input projections before quantizing the output projections.

### Memory and throughput

| Planned allocation at 4,096 tokens | MiB |
| --- | ---: |
| Scaled LUT2 attention and FFN indices | 1,373.12 |
| Row scales and BF16 norms | 5.09 |
| Full vocabulary Q2_LM screen | 340.67 |
| FP16 KV, local window capped at 2,048 | 130.00 |
| Remaining within 2 GiB | 199.11 |

This requires paging input embedding rows and exact shortlisted output rows.
Runtime buffers, compiled ANE residency, allocator overhead and those pages
must fit in the remainder. No drafter is budgeted. The experiment scores with
the full BF16 head, so it excludes shortlist errors. At 35–42 GB/s, reading
the backbone and screen once per token implies roughly 19–23 tokens/s before
KV and other overhead. Reaching 30 requires reducing traffic or amortizing
it across several tokens. The M5 Max ANE synthetic 512-token FFN medians were
4.77 ms W4 and 5.04 ms scaled LUT2 over 15 iterations. These timings cover
one resident layer and do not predict Neo throughput.

### Quality screen

Six calibration traces, four held-out task families, first 128 tokens per
trace, 62 scored predictions per domain. The score is greedy agreement with
the full BF16 teacher under teacher forcing. Shared tool syntax can inflate
it. Use executable held-out tasks before selecting a deployment candidate.

| Variant | Automation | Code |
| --- | ---: | ---: |
| Pruning alone | 0% | 0% |
| Ridge, BF16 | 85.5% | 62.9% |
| Ridge then scaled LUT2 | 3.2% | 1.6% |
| Second fit after input quantization, scaled LUT2 | 59.7% | 35.5% |

The two-bit candidate still loses too much coding quality. Prioritize
quantization-aware distillation on assistant tool arguments, edits and
results, with a larger family-disjoint validation set. Keep the BF16 teacher
and compare against a less compressed student before tuning decode kernels.

### TQ1.5 comparison

Run these **sequentially** on the teacher host. Each loads the BF16 model.
The codec uses Ink's existing L9 table, FWHT-128 and circular Metal encoder.
Each 128-weight block has 24 bytes of indices and a 2-byte scale, or 1.625
bits per weight. The shared lookup table adds 1 KiB. The mixed experiment
keeps scaled LUT2 attention. The screen and KV assumptions are unchanged.

```sh
python3 research/parked/tools/glimmer_neo.py --codec tq15 --out eval_runs/glimmer_tq15
python3 research/parked/tools/glimmer_neo.py --codec mixed --out eval_runs/glimmer_tq15_mixed
python3 research/parked/tools/glimmer_neo.py --codec tq15 --heads 16 --ff 4608 --out eval_runs/glimmer_tq15_wide
```

These are dequantized simulations after both ridge fits. The ANE LUT2 probe
does not execute TQ1.5. A native implementation needs a Metal trellis path
or a separately budgeted conversion for ANE. Run one pilot at a time to
avoid swapping out the BF16 teacher.

| Format | Heads / FFN | Estimated MiB | Auto agreement | Code agreement | Code KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| LUT2 | 12 / 3840 | 1848.9 | 59.7% | 35.5% | 2.28 |
| TQ1.5 | 12 / 3840 | 1589.0 | 61.3% | 35.5% | 1.62 |
| Mixed | 12 / 3840 | 1669.2 | 45.2% | 35.5% | 2.80 |
| TQ1.5 | 16 / 4608 | 1846.5 | 71.0% | 53.2% | 1.51 |

### TQ1.25 comparison

The pilot now evaluates all variants one layer at a time, using a single
BF16 shard dictionary and a 128 MiB MLX cache limit. At 16 heads and FF4608,
the streamed run reproduced the previous teacher and ridge metrics and the
selected channel indices exactly. The measured MLX peaks below are for the
offline experiment, separate from the estimated Neo allocations.

```sh
python3 research/parked/tools/glimmer_neo.py --codec tq125 --heads 16 --ff 4608 --out eval_runs/glimmer_tq125
python3 research/parked/tools/glimmer_neo.py --codec tq125 --heads 16 --ff 5760 --out eval_runs/glimmer_tq125_wide
```

The L10 trellis assigns five bits per four weights plus one FP16 scale per
128 weights (22 bytes per block, 1.375 effective bits/weight). The shared
table is 4 KiB. The Metal simulator returns reconstructed values and scales.
Packed deployment and decoder throughput remain untested.

| Format | FFN | Estimated Neo MiB | MLX peak MiB | Auto agreement | Code agreement | Code KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TQ1.5 | 4608 | 1846.5 | unrecorded | 71.0% | 53.2% | 1.51 |
| TQ1.25 | 4608 | 1635.2 | 3919 | 64.5% | 40.3% | 2.03 |
| TQ1.25 | 5760 | 1831.3 | 4026 | 62.9% | 40.3% | 2.02 |

Keep TQ1.5 FF4608 as the quality baseline. Widening the TQ1.25 FFN by 25%
did not recover any additional correct code predictions on this sample.

## TQ1.5 self-distillation pilot

Build the offline corpus from the curated Ink successes and trusted
`teacher_curriculum.exercises` training fixtures. The generator skips all
eight audit families. It assigns the four previously inspected Glimmer dev
families to dev, including every variant. The original IQ2 collection has
88 unique task IDs across 40 families. Multiple curation directories overlap.

```sh
python3 research/parked/tools/glimmer_traces.py
python3 research/parked/tools/glimmer_neo.py --codec tq15 --heads 16 --ff 4608 \
  --distill training_data/glimmer --out eval_runs/glimmer_distill
# Repeat with --chat-calibration or --mixed-calibration and a different --out.
```

The generated training split has 360 examples across 36 families. 76 come
from curated teacher successes. For the other 284 the generator constructs
read/edit/write calls from reference solutions, replays them in memory and
checks the complete file state. These synthetic traces lack exploration and
failed attempts. The dev split contains 40 examples across four families.
The JSONL preserves source labels. NPZ stores flat Glimmer IDs, offsets,
task IDs and assistant masks from the checkpoint's chat template. The train
split has 516,987 total tokens and 85,626 assistant tokens. The tool schemas
and common system prompt account for much of the difference.

Each run freezes the recovered TQ1.5 projections. At each layer it uses the
BF16 teacher's residual stream as input and fits regularized channel gains
to its attention and FFN branch outputs on positions that predict assistant
tokens. The gains fold into the two centered post-norm scales. This is local
hidden-state matching. There is no end-to-end backpropagation or logit training.
The saved distilled_norms.safetensors is a partial checkpoint specific to
that run's pruning indices and projection refit. It cannot be applied to the
original 30B model or used for standalone inference.

The pilot samples 36 training windows, one per family, and eight dev windows,
two per family, with 128 tokens each. It fits 2,675 assistant prediction
positions and scores 253 code and 239 automation positions using the exact
BF16 output head. Windows can start mid-message. Common tool markup and
reference templates make these optimistic proxies for task completion.
The original plain-text screen scores only 62 positions per domain.
All calibration modes use 768 tokens, with different task mixes. In particular,
the six chat-only calibration windows have five code tasks and one automation
task. Treat these as exploratory comparisons, not a controlled format ablation.

| Calibration | Chat code before → after | Chat automation before → after | Plain code after | Plain automation after |
| --- | ---: | ---: | ---: | ---: |
| plain | 12.3% → 19.4% | 8.4% → 18.8% | 51.6% | 74.2% |
| chat | 75.5% → 79.1% | 74.1% → 77.0% | 19.4% | 35.5% |
| mixed | 64.0% → 73.1% | 59.0% → 69.9% | 50.0% | 69.4% |

For the larger shared corpus, see [verified coding and automation traces](../../../docs/VERIFIED_TASKS.md).
Use `--distill training_data/verified_v2/glimmer` for its Glimmer windows.

## Colab L4 and A100 self-distillation

Open [the notebook](../tools/colab_distill_glimmer.ipynb) in Colab. Put
`glimmer_a100.zip` in My Drive / Ink and select an L4 or A100. The ZIP name stays the same.
On L4 the input embedding table stays memory-mapped on the CPU, saving about
2.5 GiB of VRAM. The teacher processes one conversation at a time within
each cached shard. Output logits are computed 32 positions at a time.
Switching GPUs preserves the cache and resume keys for the same mode and run name. Use a Colab
`HF_TOKEN` secret if the original Meta checkpoint needs authentication.
Alternatively set TEACHER_DIR to the pinned original BF16 snapshot.
The first run defaults to smoke. Choose pilot or full after verifying
the parity scores, memory peaks and dev metrics. The test set stays local.

The local archive contains the Layer 0 MLX reference tensors, all 52 TQ1.5
layers (packed indices, FP16 scales and fitted BF16 norms), the trained
lookup table and Glimmer train/dev arrays from verified_v3. It excludes
the original shared embeddings and LM head. Both come from the specified
teacher revision. The earlier mixed pilot provides the initial student.
Only the subsequent Colab stage trains on the expanded v3 corpus.

### Regeneration

Run in the project Python environment with MLX. Use a fresh output directory
and new archive filename. The notebook builder embeds the archive digest
and PyTorch code, so rerun it for a new archive or changes to the core.

```sh
python3 research/parked/tools/glimmer_neo.py --codec tq15 --heads 16 --ff 4608 \
  --distill training_data/glimmer --mixed-calibration --export-tq15 \
  --out eval_runs/glimmer_distill_mixed_export
python3 research/parked/tools/pack_glimmer_colab.py eval_runs/glimmer_distill_mixed_export/student
python3 research/parked/tools/make_glimmer_notebook.py training_data/glimmer_a100.zip
```

The core tests use PyTorch, NumPy and safetensors, with no model download.

```sh
python3 research/parked/tools/test_glimmer_colab.py
```

The Colab output is a rank-8 adapter and post-norm deltas. Keep the exact
input archive and revision alongside it. The notebook does not merge or
re-quantize the trained update. A native Ink deployment needs separate
adapter integration and validation.

### Evaluate the Colab student with Ink

The MLX evaluation server expands TQ1.5 projections to BF16 and retains the
teacher's embedding and output head. This measures behavior on a development
Mac. Its memory and speed do not represent the packed Neo runtime.

```sh
python3 research/parked/tools/glimmer_server.py --port 18991 --reasoning-effort low \
  --student eval_runs/glimmer_distill_mixed_export/student \
  --student-adapter ~/Downloads/best.safetensors
```

For the paired control, omit only `--student-adapter` and its path. Use a
different output directory for each run. The control retains the initial
ridge and normalization corrections in the export. Both variants need the
cached BF16 snapshot. Pin reasoning on the server because MLX's template
otherwise defaults to xhigh. Keep the UltraTerminal download's images.json
beside the selected task directories.

```sh
python3.11 tools/eval/run_eval.py --suite harbor --tasks-dir eval_runs/glimmer_ut/tasks \
  --model-name muse-glimmer --server http://127.0.0.1:18991 --workers 1 \
  --ctx 32768 --max-turns 40 --eval-timeout 120 --episode-timeout 900 \
  --temperature 0.6 --top-p 0.95 --min-p 0.02 --seed 100 --detect-repeats \
  --out eval_runs/glimmer_ut/adapted
```

### BF16 controls for structural pruning

From the repository root, use the saved channel indices from the TQ1.5 export
with the original BF16 snapshot. The default slices the teacher matrices.
Adding `--ridge-refit` replays the export's calibration examples through the
full teacher and fits the attention output and FFN down projections before
any quantization. Both controls retain the original embeddings, head, norms
and KV projections. Neither loads the Colab adapter.

```sh
python3 research/parked/tools/glimmer_server.py --port 18991 --reasoning-effort low \
  --pruned-bf16 eval_runs/glimmer_distill_mixed_export --ridge-refit
```

Use the same Harbor command above with a fresh output directory for each
variant. The export keeps 16 of 32 query heads and 4,608 of 19,968 FFN
channels per layer. It selects and refits using six 128-token windows.
The comparison measures this particular selection and calibration recipe.

### Full-width TQ1.5 control

Keep the original 32 query heads, 2 KV heads and 19,968 FFN channels across
all 52 layers. The following export uses the same mixed calibration, output
projection refit and post-norm fit as the narrower pre-Colab checkpoint.
The export needs a fresh output directory. Skip it to reuse the saved layers.

```sh
python3 research/parked/tools/glimmer_neo.py --codec tq15 --heads 32 --ff 19968 \
  --distill training_data/glimmer --mixed-calibration --export-tq15 \
  --out eval_runs/glimmer_tq15_full
python3 research/parked/tools/glimmer_server.py --student eval_runs/glimmer_tq15_full/student \
  --port 18991 --reasoning-effort low
```

Use the Harbor command above with a fresh output directory. Do not attach the
narrow Colab adapter. The export stores 25,163,726,848 projection weights in
416 packed matrices. The MLX server expands them to BF16 and uses the original
BF16 token embedding and output head from the local snapshot. The on-disk
layer files alone are therefore not a standalone model or a runtime RAM figure.

### Full-width affine precision sweep

Run one server at a time, substituting 4, 3 or 2 for the bit count. Each
server quantizes all eight linear projections per layer from the original
BF16 weights with MLX affine groups of 64. Embeddings, output head and norms
stay BF16. The nominal bit count excludes scales and biases. No weights are
requantized from a previous run.

```sh
python3 research/parked/tools/glimmer_server.py --projection-bits 3 --port 18991 --reasoning-effort low
```

Use the Harbor command above for each server with a fresh output directory.
For the separate Meta GGUF comparison, use a llama.cpp build that supports
Muse Glimmer and its ATEM parser. This file also quantizes the embedding and
head, so treat it as a separate checkpoint and runtime comparison.

```sh
llama-server -m "$GGUF" --alias muse-glimmer --host 127.0.0.1 --port 18991 \
  --parallel 1 --ctx-size 32768 --jinja --no-mmproj --no-webui \
  --chat-template-kwargs '{"reasoning_effort":"low"}'
```

#### UltraTerminal results, 2026-12-26

One rollout each on `finqa-intc-2013-f80e5946-v2` and `format-code-task-000510`.
The harness manifests match apart from timestamps. The earlier BF16 and
TQ1.5 runs used the corrected Glimmer parser. Durations sum the two episodes.
Results and traces live under `eval_runs/glimmer_ut/<run>/`.

| Run | Finance | SDK | Bash calls | Tool errors | Seconds |
|---|---|---|---:|---:|---:|
| bf16_clean | pass | pass | 13 | 0 | 417 |
| meta_q4_k | pass | pass | 10 | 0 | 130 |
| affine_g64_q4 | pass | pass | 10 | 0 | 157 |
| affine_g64_q3 | pass | pass | 10 | 1 | 147 |
| affine_g64_q2 | fail | fail | 0 | 0 | 287 |
| full_tq15 | fail | fail | 0 | 0 | 938 |

The 3-bit model recovered from a nonzero Bash exit on the SDK task.
Both failing variants exhausted 4,096 generated tokens on turn one of each
task. TQ1.5 uses calibrated trellis weights expanded for MLX evaluation.
Its timings do not measure packed inference. The GGUF run used Meta snapshot
`916bf4e6737f6e99751310a7d4c569f21da516aa` with the local atomic-engine
llama-server. This small sample motivates testing 3-bit on more tasks.

#### Smaller groups and mixed precision

Use the same server and Harbor commands above, replacing the projection
flags as shown. The first bit count sets attention and defaults the FFN
to the same value. The group size defaults to 64. The byte counts include
packed decoder weights, scales and biases, excluding the BF16 embedding,
head, norms, KV cache and runtime allocations.

| Run | Projection flags | GiB | Finance tokens | SDK tokens |
|---|---|---:|---:|---:|
| affine_g32_q2 | `--projection-bits 2 --projection-group-size 32` | 8.79 | 4096 | 4096 |
| affine_g64_a3f2 | `--projection-bits 3 --ffn-bits 2` | 7.84 | 52 | 4096 |
| affine_g64_a2f3 | `--projection-bits 2 --ffn-bits 3` | 9.74 | 117 | 78 |

All six episodes failed on the first turn with zero recognized tool calls.
The 4096-token responses reached the generation limit. The others stopped
early. No infrastructure errors were recorded. Each manifest matched the
earlier BF16 control apart from its timestamp. This tests one rollout per
task and configuration, with the same precision in every decoder layer.

#### Hadamard-rotated 2-bit control

Add `--hadamard` to `--projection-bits 2 --projection-group-size 64` on
the full-width server. All 416 projections use normalized 128-channel
Walsh-Hadamard blocks on the input dimension before MLX affine quantization.
Apply the same rotation to activations at inference. The native MLX transform
uses FP32 and casts back to the input dtype. The head and embedding stay BF16.

The `h128_g64_q2` run matched the harness settings of `affine_g64_q2`.
Both reached 4,096 tokens on the first turn of each task without a valid
tool call. The rotated run took 400.4 seconds versus 287.0 unrotated.
Packed decoder projections occupy 7,863,664,640 bytes in either case.
This test used one rollout per task and separate activation transforms
per projection, with no quantization-aware training.

### Blockwise QAT on a Colab L4

Upload `research/parked/tools/colab_qat_glimmer.ipynb`. It reads only train and dev tokens
from `My Drive/Ink/glimmer_qat_mixed_v1.zip` (leave zipped) and resolves the
original BF16 snapshot on demand. Start with smoke, then pilot, then full.
Each mode has a distinct directory under `My Drive/Ink/glimmer-qat`. Reconnect
by rerunning with unchanged settings. An unfinished layer restarts. Completed
layers are replayed without optimizer updates to rebuild activations. Retain
about 8 GiB of Drive space for a full export and about 65 GiB of local disk.

The target is the unrotated, full-width 2-bit affine g64 control. Each block
has FP32 shadow weights and trainable per-group scales and offsets. Forward
passes round the weights to four codes on the initial grid and use the
learned BF16 affine reconstruction. Only the current block has optimizer
state. The train objective matches its BF16 teacher output on teacher inputs.
A separate pass tracks cumulative dev drift for the untrained and selected
stacks. Selection includes the original block at step zero. Local validation
improvements need not reduce cumulative drift. Final CE, KL and agreement
use the same dev windows as selection. Keep the independent harness as the
task-level check.

After copying a full run to the Mac, load the saved grids without another
round of quantization. The cached BF16 snapshot supplies the unchanged
head, embedding and norms. Smoke and pilot exports cannot serve alone.

```sh
python3 research/parked/tools/glimmer_server.py --qat ~/Downloads/glimmer-q2-mixed-v1-full --port 18991 --reasoning-effort low
```

Use the same Harbor command above with `--tasks-dir training_data/glimmer_ut_holdout_v1` and a fresh output directory. The packed
projection files total about 7.32 GiB. This is a quality experiment and
still exceeds the Neo budget. Regenerate the standalone notebook with
`python3 research/parked/tools/make_glimmer_qat_notebook.py` after editing the PyTorch
training core or shared Glimmer block.

#### Selective precision recovery

Append `--recover-layers 40-51 --recover-bits 3` to the QAT server command
to rebuild the last twelve blocks' eight projections from the pinned BF16
snapshot using MLX 3-bit affine groups of 64. Use `--recover-bits 16` to
keep the selected projections in BF16. Layer numbers are zero-based and
inclusive, and noncontiguous sets such as `0-5,46-51` are supported.
All other blocks use the original QAT grids. The server prints the extra
projection bytes relative to QAT, excluding the unchanged head, embeddings,
norms, KV cache and runtime allocations. A twelve-block 3-bit swap adds
725,876,736 bytes. No weights are written to disk.

#### Mixed QAT calibration v1

Run `python3 research/parked/tools/pack_glimmer_mixed.py` from the repo root with the cached
Glimmer tokenizer and original trial traces available. Then run
`python3 research/parked/tools/make_glimmer_qat_notebook.py` to pin the generated checksum.
The QAT archive is independent of the older TQ1.5 adapter bundle. Keep the
ZIP private since the windows are reversible tokens from local tasks.

The 512 training windows come from 83 completed successful Inkling rollouts
on 24 UltraTerminal tasks and 205 scripted v3 traces. There are 256 terminal
coding/automation windows, 51 contract, FX and numerical analysis windows,
128 verified automation/Python/JS/SQL windows and 77 Swift, SwiftUI, SwiftPM,
pip, npm and uv windows. Windows are 256 tokens and never cross a trajectory
boundary. The local trajectory renderer strips reasoning fields and timing
meters, validates Bash calls, and uses Glimmer's native low-effort template.
The 64 dev windows include 20 trajectories from seven other UltraTerminal tasks
and 26 v3 dev traces. Smoke and pilot take stratified prefixes. Full uses
512 updates per block (26,624 total). The test split of verified v3 is unused.

The split in `research/parked/tools/eval/glimmer_qat_split.json` applies before opening any
UltraTerminal trace. All rollouts of the same task stay together. Four tasks
flagged by the original trial audit are excluded altogether. The 12 evaluation
tasks include the two familiar benchmarks plus ten further tasks. These are
held out from this Glimmer QAT run, but have prior Inkling trial results.
Keep the evaluation folder separate from the calibration ZIP. To recreate
it from the pinned dataset if needed, run

```sh
ids=$(python3.11 -c 'import json; print(",".join(json.load(open("research/parked/tools/eval/glimmer_qat_split.json"))["evaluation"]))')
python3.11 tools/eval/ultraterminal.py training_data/glimmer_ut_holdout_v1 --ids "$ids"
```
