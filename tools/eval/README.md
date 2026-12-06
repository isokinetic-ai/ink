# `tools/eval` — InkHarness Benchmark, Trace Analysis & RL/SFT Pipeline

A unified evaluation and trajectory-collection suite for **`InkHarness`** covering both:
1. **Coding (`--suite swebench`):** **SWE-bench Verified** running in isolated Linux microVMs via **Apple's native Containerization framework (`apple/container`)** — no Docker or Podman required.
2. **OpenClaw-Style Automation (`--suite automation`):** Native macOS evaluation over messy multi-file workspaces, including a built-in 6-task deterministic starter pack (`tasks/automation_starter/`) plus direct support for **PinchBench** and **ShellBench** Markdown+YAML task suites (`--tasks-dir`).

Every episode keeps `InkHarness` 100% intact (locked-down macOS `JavaScriptCore` Code Mode + `fs` / `search` / `transcript` / `suffix` / `state` / `[meter]`) and emits structured JSON/JSONL traces ready for failure analysis, A/B comparisons, and LoRA SFT/DPO/GRPO training on Google Colab or Apple Silicon.

---

## 1. Prerequisites & Recommended Server Config

### Build `ink` and `ink-server`
```bash
make
```

### Start `ink-server` (Recommended M5 Max Configs)

**Option A — `IQ2_M` daily driver (recommended for harness iteration & RL rollouts targeting lighter hardware):**
```bash
# One-time: build the near-lossless q6 dense attention sidecar (~0.8s, +11.5% decode)
.build/release/ink-tool pack models/Inkling-2-Mini-AD-IQ2_M.gguf --dense q6

# Use INK_PF=fast for ~2x prefill during high-volume RL rollouts; omit for exact evals
INK_PF=fast .build/release/ink-server models/Inkling-2-Mini-AD-IQ2_M.gguf \
    --port 8080 \
    --ctx 32768 \
    --slots 4 \
    --suffix \
    --dspark models/dspark-Inkling-2-Mini-Q8_0.gguf \
    --checkpoints 8 \
    --cache-dir ~/.cache/ink-eval/kv
```

**Option B — `Q4_K` reference baseline (highest quality ceiling on 64–128 GB Macs):**
```bash
.build/release/ink-tool pack models/Inkling-2-Mini-AD-Q4_K.gguf --dense q8

.build/release/ink-server models/Inkling-2-Mini-AD-Q4_K.gguf \
    --port 8080 \
    --ctx 65536 \
    --slots 4 \
    --suffix \
    --dspark models/dspark-Inkling-2-Mini-Q8_0.gguf \
    --checkpoints 8 \
    --cache-dir ~/.cache/ink-eval/kv-q4
```

> **Why `--slots 4` + `--suffix` + `--dspark`?**
> On M5 Max, 4 concurrent warm slots with `--suffix` reach **234 agg tok/s** (~60 tok/s/stream) while leaving comfortable CPU/RAM headroom for concurrent Apple microVMs. Whenever only 1 straggler task is decoding, `ink-server` automatically switches to hybrid Suffix + DSpark (**up to 167 tok/s**). `--checkpoints 8 --cache-dir ...` enables ~4 ms cross-slot GPU prefix clones across parallel `--rollouts` and persists the 256K suffix corpus across restarts.

---

### Apple Containerization Setup (Required Only for `--suite swebench`)

`brew install --cask container` is no longer supported; install Apple's `container` CLI directly from the signed macOS installer:

1. Download and install the latest signed `.pkg` from [github.com/apple/container/releases](https://github.com/apple/container/releases) (requires macOS 26+ on Apple Silicon; installs `/usr/local/bin/container`).
2. Start the container service and accept the prompt to install the recommended **Kata Linux kernel**:
   ```bash
   container system start
   ```
3. Verify the runtime is ready:
   ```bash
   container --version
   container ls
   ```

#### How `InkHarness` Works Inside Apple MicroVMs (No Docker/Podman)
- Each SWE-bench instance boots an OCI Linux microVM (`ghcr.io/epoch-research/swe-bench.eval.arm64.<id>`, falling back automatically to `x86_64` via Rosetta if an ARM64 build is unavailable).
- Inside a quick one-shot export VM, `/testbed` is normalized (`chmod -R u+rwX`) and copied via `cp -rP --no-preserve=ownership,timestamps` into a host temp directory, then the task microVM starts with that directory Virtiofs-mounted **directly at `/testbed`** (zero symlinks, so `realpath('/testbed') == '/testbed'` and `pytest` `conftest.py` discovery works cleanly) with `safe.directory '*'` and `core.fileMode false`.
- `InkHarness` executes `fs.*`, `search.*`, and `suffix.seed(...)` **natively in macOS `JavaScriptCore`** (transparently mapping `/testbed/...` paths onto the Virtiofs host workspace), while `sh.run(...)` proxies into the microVM via `container exec -w /testbed <name>` with the `testbed` conda environment activated.
- At episode end, the runner captures `git diff`, applies the official `test_patch`, executes the repo's test suite (`pytest`, Django `runtests.py`, SymPy `bin/test`), and grades `FAIL_TO_PASS` + `PASS_TO_PASS`.

---

## 2. Running Evaluations

### Step 1: Quick Sanity Check — Built-in OpenClaw Automation Starter Pack
Runs 6 deterministic messy-workspace tasks (expense reconciliation, inbox triage + prompt-injection safety, log correlation, config migration, multi-timezone calendar scheduling, and 10-week project synthesis) natively on macOS with zero container overhead:
```bash
python3 tools/eval/run_eval.py --suite automation \
    --server http://127.0.0.1:8080 --workers 4
```

### External PinchBench / ShellBench Suites
```bash
python3 tools/eval/run_eval.py --suite automation \
    --tasks-dir /path/to/pinchbench/tasks \
    --server http://127.0.0.1:8080 --workers 4
```
*(For rubric-only external tasks without a `verify.py`, pass `--judge-url` and `--judge-model`.)*

### SWE-bench Verified (Dev / Test Split via Apple `container`)
Use the deterministic `dev` split (~50 tasks) while iterating on harness prompts & LoRA adapters; keep `test` (~450 tasks) held out. Pass `--max-turns 40` and match `--ctx` to your `ink-server`:
```bash
# Preview tasks without running:
python3 tools/eval/run_eval.py --suite swebench --split dev --limit 10 --list

# Run 5 dev tasks across 4 Apple microVMs (uses autoresearch-optimized minimal prompt & 8K output cap):
python3 tools/eval/run_eval.py --suite swebench --split dev --limit 5 \
    --max-turns 40 --ctx 65536 --workers 4 --server http://127.0.0.1:8080
```

### Autoresearch Prompt & Settings Optimizer (`autoresearch.py`)
Sweep minimal system prompts, SWE-bench instance prompt styles (`minimal` | `concise` | `workflow`), `reasoning_effort`, `--max-output-chars`, sampling settings, or LoRA adapters against a fixed slice and automatically generate `leaderboard.md` + `experiments.jsonl` with `KEEP` / `DISCARD` decisions:
```bash
# Built-in minimal-prompt + settings sweep on 5 SWE-bench dev tasks:
python3 tools/eval/autoresearch.py --suite swebench --split dev --limit 5 \
    --ctx 65536 --workers 4 --server http://127.0.0.1:8080 --validate-automation

# Custom experiment plan (JSON list of arm dicts) or post-LoRA re-optimization:
python3 tools/eval/autoresearch.py --plan my_arms.json --lora v1 \
    --ctx 65536 --workers 4 --server http://127.0.0.1:8080
```

> **Verified M5 Max Baseline (`IQ2_M` + `INK_KV=q4` + `--kv-sparse 32` + `INK_PF=fast`, greedy `temp=0.0`, `effort=low`, `--max-turns 40`):**
> - **Autoresearch winner (`minimal` prompt + ~175-word FreeHand system prompt + 6K–8K output cap):** **5/10 (50.0%)** across the first 10 SWE-bench Verified dev tasks (`3/5` on tasks 1–5, `2/5` on held-out tasks 6–10), **3.5% tool error rate** (down from 9.2%), **94.5% KV cache hit**, `0` HTTP errors, `0` length truncations.
> - **OpenClaw Automation Starter Pack:** **6/6 (100.0%)**, `2.5%` tool error rate, `7.7` mean turns.

### Combined Suite (Coding + Automation)
```bash
python3 tools/eval/run_eval.py --suite all --split dev --limit 5 \
    --max-turns 40 --workers 2 --server http://127.0.0.1:8080
```

### Multi-Rollout Collection (`pass@k`, DPO, GRPO)
```bash
python3 tools/eval/run_eval.py --suite automation \
    --temperature 0.7 --seed 42 --rollouts 4 --workers 4 \
    --server http://127.0.0.1:8080
```

---

## 3. Analyzing Traces & Comparing Runs

```bash
# Single run summary + failure taxonomy + tok/s / KV cache / transcript stats:
python3 tools/eval/analyze_traces.py eval_runs/<run_dir>

# Turn-by-turn inspection of a specific episode:
python3 tools/eval/analyze_traces.py eval_runs/<run_dir> --inspect django__django-11740

# A/B diff between two runs (e.g. base vs LoRA, or harness v1 vs v2):
python3 tools/eval/analyze_traces.py eval_runs/<base_run> --compare eval_runs/<lora_run>
```

---

## 4. Local Overnight LoRA Training Loop (`overnight_loop.py` + `train_mlx_lora.py`)

You can run the full **collect → curate → train MLX QLoRA → export `.gguf` → validate (held-out SWE-bench + Automation gate) → KEEP/DISCARD** loop locally overnight on a 64–128 GB Apple Silicon Mac—zero cloud GPUs required.

### How Local MLX QLoRA Training Works
- [`train_mlx_lora.py`](train_mlx_lora.py) loads the cached `mlx-community/Inkling-2-Mini-oQ4e-mtp` model (under `~/.omlx/models/`) via `oMLX`'s `inkling2` MLX runtime (`mlx` on Metal GPU), attaches separate `r=16` LoRAs across all 24 layers × 6 dense attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_rel`, `attn_gate`, `attn_output` — 144 dense pairs, ~19.6 MB), trains with exact `ink-server` chat-template tokenization + assistant-only loss masking + gradient checkpointing, and writes BOTH a native `ink` `.gguf` LoRA (loads in `0.00s` as `Q8-t32`) and an HF PEFT directory.
- [`overnight_loop.py`](overnight_loop.py) manages `ink-server` automatically: starts it with your deployment settings (`INK_PF=fast`, `INK_KV=q4`, `--kv-sparse 32`, `--suffix`, `--dspark`) for exploration & validation, stops it cleanly before MLX training so MLX gets full unified RAM, enforces strict disjoint train (`test` split) vs. held-out validation (`dev` split + 6-task automation non-regression gate), and writes a live `OVERNIGHT_REPORT.md` + `best_lora.gguf`.

### Kick Off an Overnight Run (M5 Max 128 GB)
Stop any manual `ink-server` first so the orchestrator has full GPU/RAM, preview the plan with `--dry-run`, then launch:
```bash
# Preview splits & rounds (verifies zero train/val overlap):
python3 tools/eval/overnight_loop.py --dry-run --rounds 3 --train-tasks 12 --rollouts 4 --val-tasks 10

# Run overnight (seed with any existing winning eval_runs if desired; resumable with --resume):
python3 tools/eval/overnight_loop.py \
    --model models/Inkling-2-Mini-AD-IQ2_M.gguf \
    --dspark models/dspark-Inkling-2-Mini-Q8_0.gguf \
    --rounds 3 \
    --train-tasks 12 --rollouts 4 --train-temp 0.6 \
    --val-tasks 10 --workers 4 --ctx 65536 \
    --train-steps 40 --grad-accum 4 --lr 5e-5 --max-seq-len 2048 \
    --reopt-prompt
```

### Standalone Local MLX LoRA Training (or Colab Export)
```bash
# 1. Export traces to SFT / GRPO / DPO JSONL:
python3 tools/eval/export_training.py eval_runs/<run_dir> \
    --format sft --min-reward 1.0 --dedup-best \
    --out training_data/sft.jsonl

python3 tools/eval/export_training.py eval_runs/<rl_rollouts> \
    --format grpo --out training_data/grpo.jsonl

python3 tools/eval/export_training.py eval_runs/<rl_rollouts> \
    --format dpo --margin 0.3 --out training_data/dpo.jsonl

# 2a. Train locally on M5 Max (exports native ink .gguf directly):
/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11 tools/eval/train_mlx_lora.py \
    --data training_data/sft.jsonl --out models/harness-v1.gguf \
    --peft-out training_data/peft_v1 --steps 40 --grad-accum 4 --rank 16

# 2b. Or train HF PEFT LoRA on Google Colab (Unsloth / TRL) and convert:
python3 tools/convert_lora.py /path/to/hf_peft_lora -o models/harness-v1.gguf

# 3. Serve & A/B compare base vs LoRA:
.build/release/ink-server models/Inkling-2-Mini-AD-IQ2_M.gguf \
    --port 8080 --ctx 65536 --slots 4 --suffix --lora v1=models/harness-v1.gguf

python3 tools/eval/run_eval.py --suite automation --lora v1 --workers 4
python3 tools/eval/analyze_traces.py eval_runs/<base_run> --compare eval_runs/<v1_run>
```

---

## 5. Self-Test
Verify `InkHarness` tracing, sandbox semantics, Apple container command wiring, all 6 automation verifiers, SWE-bench parsers, trace analysis, and training export:
```bash
python3 tools/eval/test_eval_suite.py
```
