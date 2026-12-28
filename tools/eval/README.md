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

### Harbor tasks and UltraTerminal in Apple containers

`--suite harbor` runs [Harbor](https://github.com/harbor-framework/harbor) task bundles, such as the 4,923 in
[UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal), in Apple `container` microVMs. No Docker is
needed. Images that only ship for x86 run through Rosetta. Python 3.11 or later is required for this suite.

```bash
python3.11 tools/eval/ultraterminal.py training_data/ultraterminal    # fetch the 50 trial tasks (25 automation, 25 coding)
(cd tools/eval && python3.11 -m suites.harbor ../../training_data/ultraterminal --workers 5)   # do they grade correctly here?
python3.11 tools/eval/run_eval.py --suite harbor --tasks-dir training_data/ultraterminal --rollouts 4 --workers 6 \
    --ctx 32768 --max-turns 40 --eval-timeout 120 --episode-timeout 900 --temperature 0.6 --server http://127.0.0.1:8080
```

- The agent works through the harness's Bash tool inside the container, which has no network unless you pass `--network`.
- The task's tests and solution are copied in only after the agent stops, and results left by the agent are deleted
  first. Tasks that ask for a separate verifier are graded in a second, fresh container.
- Run the check before using new tasks. It requires the reference solution to pass, and an untouched container to fail and give an empty diff.
  Of the first 55 tasks tried here, 50 did both: three have no `pytest` in their image, and in two the reference
  solution fails. Those 50 are the trial set.
- An error starting with `infrastructure:` is a container or grader fault. Leave those attempts out of pass rates.
- Results of the first trial, and what to fix before training on these tasks: `docs/ULTRATERMINAL_TRIAL.md`.

**With the Python tool.** Add `--python --native-files` to run the tasks with the setup `ink` uses every day instead of Bash
(`suites/local_files.py`):

- The task's folder is copied out of its container, and so are the others its instructions name, such as `/home/user`. The agent works
  on the copies with Python and the file tools, and what it changed is copied back before grading. Python sees the folders under their
  real paths (`ink --python-root` and `--add-dir`). A named folder that doesn't exist yet is copied empty. `.git` and
  `node_modules` stay in the container. A new file that starts with `#!` becomes executable, because Python here has no `chmod`.
- Add `--commands` to let Python run Bash commands in the container (`bash()`, `subprocess`). Changed files are copied both ways around
  each command. Files over 20 MB that a command writes stay in the container. Only tasks with pictures, sound or video are then left
  out. Without it, the agent can only test what Python in the harness can run.
- Without `--commands`, tasks are left out, with the reason printed, if their instructions need system folders such as `/usr/bin`, PDF, Office, image, audio or video files, or
  NumPy, SciPy or pandas. 39 of the 50 trial tasks remain: 21 automation or finance, 18 coding.
- In tasks with simulated business apps, the agent uses `from inputs import apps` instead of the command line. The runner applies the
  actions and keeps their log. The agent sees a copy, so editing it changes nothing, and the result records it as `edited_log`.
  With the Bash profile the agent can still edit the real log.
- `ultraterminal_run.sh NAME WORKERS screen` looks for tasks that the model sometimes passes; see `screen.py`.
- `python3.11 -m suites.harbor TASKS --python` (or `--commands`) also checks that the reference solution passes after being copied out and back. All 39 do. `ultraterminal_run.sh` does a whole run on a Mac kept for it, and always builds the server first.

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

### Compare Node-style file APIs without training

After starting the local Neo server below, run:

```bash
python3 tools/eval/compare_node_runtime.py --out eval_runs/neo_runtime_new
```

The runner uses eight separate `runtime` exercises. It holds native tools,
repeat detection, model and budgets constant. It first runs the mixed Neo
prompt unchanged, then enables `--node-compat`, then supplies Node examples
from `neo_node.txt`. Counts of Node-style snippets come from generated source
text, so a syntax error or unreachable statement may count as an attempt.

The compatibility layer is opt-in. It implements common UTF-8 reads, writes,
directory listing, stat and existence checks, POSIX-style path helpers and
a virtual working directory of `/workspace`. Calls go through the same
workspace checks as Ink's file tools. The callback-free `fs.readFile` returns
text immediately, including when no encoding is supplied. Callbacks run
synchronously. `fs.promises` and top-level `await` support immediately settling
operations. There is no Node event loop, binary Buffer, package loader or
ES module loader. Use the existing Ink APIs for nonstandard capabilities.
The compatibility flag is independent of the prompt and does not change
the tool declarations.

#### Local runtime check, December 19, 2026

| Configuration | Coding | Automation | Errors / tool calls | Node-style snippets with errors |
|---|---:|---:|---:|---:|
| Mixed Neo | 3/4 | 1/4 | 9/73 | 0/0 |
| Mixed Neo + compatibility | 3/4 | 1/4 | 15/60 | 0/0 |
| Node examples + compatibility | 2/4 | 2/4 | 19/73 | 19/47 |

Neither mixed run attempted the Node APIs. Differences in tool counts between
those runs are not evidence that compatibility helped. Explicit examples gained
a catalog lookup but lost a Python edit. In a separate rerun of the earlier
eight direct-prompt exercises, errors fell from 71/93 calls to 20/73 with
compatibility, including 50/51 to 18/51 among Node-style snippets. Both runs
solved the same three tasks. These are single attempts, with the original
direct-prompt results used as a historical control. Keep compatibility opt-in.

### Compare file tools and repeat feedback without training

Start Neo on the loopback interface. Run the second command in a separate terminal.
Choose an empty output directory.

```bash
.build/release/ink-server models/Inkling-2-Mini-Neo-2GB.gguf --port 18972 --ctx 16384 --slots 4 --suffix
python3 tools/eval/compare_neo_tools.py --out eval_runs/neo_tools_new
```

The 50-task curriculum contains 18 training exercises, six development tasks,
six original audit tasks, eight tool-comparison tasks, four holdouts and eight runtime exercises.
Each split has equal numbers of coding and automation tasks. The three
training stages have six exercises each, progressing from single edits and
extraction through filtering and sorting to multi-file updates and joins.

The comparison runs the current Neo prompt, native file instructions, and
a mixed prompt that keeps JavaScript examples. Each runs with and without
repeat detection. The challenger is selected by solves, then the weaker
domain's score, fewer errors and fewer generated tokens. It is compared with
the current prompt on four separate tasks even if no challenger beat the
baseline. The runner saves per-task outcomes and tool counts in `comparison.json`.
The file profiles differ in instructions as well as schemas.

The mixed prompt is available as `ink --neo --native-files`. Add
`--detect-repeats` to reproduce the mixed configuration with recovery.
The direct-only instructions in `neo_direct.txt` are retained for comparison.

The two switches also work with `run_eval.py`. For native-tool runs, traces
save the actual declarations in `tool_schema_json` for replay and training
export. Each recovery message appears as `repeat_hint` on its tool result.

#### Local tool comparison, December 19, 2026

Neo 2GB served all trials with no adapter, four slots, suffix speculation,
a 16,384-token context, greedy decoding, 12 turns and 768 tokens per turn.
One attempt per task was graded on the final workspace, including correct
changes made just before the turn limit. The original Neo prompt is the control.

| Instructions | Repeat hints | Coding | Automation | Errors / calls | Completion tokens |
|---|---|---:|---:|---:|---:|
| Original | Off | 2/4 | 2/4 | 9/73 | 6,908 |
| Original | On | 2/4 | 2/4 | 9/64 | 8,923 |
| Native examples | Off | 2/4 | 1/4 | 71/93 | 11,708 |
| Native examples | On | 3/4 | 1/4 | 49/80 | 8,562 |
| Mixed | Off | 4/4 | 2/4 | 11/58 | 7,830 |
| Mixed | On | 4/4 | 3/4 | 14/58 | 8,401 |

The mixed prompt was developed after seeing the native-only regressions.
An earlier exploratory native prompt solved 2/8. The best mixed variant
used 47 JavaScript calls and 11 native calls. It passed the guest-list
exercise at the turn limit. On four fresh holdouts, both profiles solved
the same three tasks and missed the ID intersection. The original used
2,809 completion tokens with one error in 26 calls. Mixed with feedback
used 4,251 tokens with 12 errors in 38 calls. Keep the original default
until a larger independent evaluation shows a consistent benefit.

### Three-round Neo file-tool curriculum

Build with `make` and use the cached oQ4e model and oMLX Python described below.
The course runs on the local Metal device and manages its own loopback server.
It uses no shell tools or containers. Choose an unused output directory and port.

```bash
python3 tools/eval/run_neo_course.py --out eval_runs/neo_course_new --port 18972
```

Optionally add `--node-compat`, `--native-files` or `--detect-repeats` to the compact candidate.
The runner compares the standard harness with the compact `ink --neo` instructions
on three coding and three automation tasks. It then samples two attempts per
training problem at temperature 0.5, with 12 turns and 768 generated tokens
per turn. All selection and final checks run greedy with the same limits.

| Round | Coding | Automation |
|---|---|---|
| 1 | Inclusive boundary | Nested configuration update |
| 2 | Correct a list filter | Select and sort CSV records |
| 3 | Rename a symbol across files | Join IDs to names and deduplicate |

Each round trains on one completed, verified win per solved training problem
accumulated so far. The rank-8 adapter trains for up to four updates on oQ4e.
The next round inherits only accepted weights. Selection requires a strict
score improvement with no domain losing solves. A tie keeps the incumbent.
The runner writes `winner.json` before evaluating the original and selected
configurations on six separate audit tasks. `report.json` lists coding then
automation metrics for each run. Add `--resume` for an interrupted run with
unchanged inputs. Use a fresh audit set once results inform further tuning.

The coding exercises check targeted edits by comparing Python syntax trees.
Equivalent programs with a different structure can fail. Generated code never
executes. Automation graders compare output text or JSON and check untouched
inputs. These small tasks isolate tool use. Use the SWE-bench and automation
suites below to assess broader transfer.

#### First local run, December 19, 2026

On the M5 Max with 128 GB, Neo served the rollouts and oQ4e supplied the
frozen MLX training weights. Peak MLX memory reached 73.6 GB. Each score
below is a single greedy attempt per task. The final six tasks were excluded
from selection. The same server settings were used for both final runs, with
suffix speculation and a warm cache, so timing is not a controlled speed test.

| Configuration | Coding | Automation | Tool errors / calls | Completion tokens |
|---|---:|---:|---:|---:|
| Development, default | 2/3 | 1/3 | 25/49 | 9,830 |
| Development, compact | 3/3 | 2/3 | 8/35 | 6,135 |
| Compact + round 1 | 3/3 | 2/3 | 4/43 | 5,164 |
| Compact + round 2 | 3/3 | 1/3 | 3/52 | 5,979 |
| Compact + round 3 | 3/3 | 1/3 | 3/48 | 5,429 |
| Final, default | 2/3 | 0/3 | 23/52 | 18,507 |
| Final, compact | 2/3 | 1/3 | 0/51 | 4,609 |

The compact prompt alone won. The extra final solve was CSV filtering.
All three remaining failures ended in repeated reads. In one case the model
issued two consecutive JavaScript returns and never reached the second file.
The four distinct training wins included just one automation example. The
sample is too small to infer general coding gains or rule out adapter gains
with more diverse supervision.

### Shared Ink and Blot experiments on Neo

Use the deployed Neo 2GB GGUF for both collection and selection. The local trainer
updates attention LoRA weights on the cached oQ4e model. Neo has pruned experts
and different quantization, so validate transfer on Neo before adopting a change.
The adapter loads separately. No merge or requantization is needed.

Build with `make`, start Apple Containerization with `container system start`,
and use the oMLX Python environment described below. SWE-bench needs its cached
dataset and per-instance images, or network access on first use. The two small
training exercises in `tasks/shared_train` use only jailed file tools. Only use
trusted task packs because Python verifiers run on the host.

```bash
python3 tools/eval/overnight_loop.py --neo \
  --train-automation-dir tools/eval/tasks/shared_train \
  --train-tasks 2 --rollouts 4 --rounds 2 --val-tasks 3 \
  --workers 2 --ctx 32768 --max-turns 16 --train-steps 4 \
  --min-automation-pass 0 --out eval_runs/neo_shared --dry-run
```

Remove `--dry-run` to run. Add `--resume` with the same settings to continue.
Use a fresh directory for a different configuration or a pre-change run.
Both training suites use the same per-round offset and limit. After the two
automation exercises are exhausted, this example collects only coding tasks.
The six starter automation tasks stay in validation. The example sets the
absolute automation floor to zero for bootstrapping. Both suites must still
match or improve their previous solve counts and mean rewards, with a strict
gain in at least one metric. The default floor is five of six.

Each round tries one predefined hint selected from training failures, even
when no task passed. It evaluates that change separately before training.
Accepted guidance goes into `best_extra_system.txt` and subsequent rollouts.
The adapter starts from the last accepted weights. Use the report and
`state.json` to identify the winning combination. Pass the text to Ink with
`--extra-system-file` and register any winning GGUF with `ink-server --lora`.
The loop never rewrites Swift source. Repeated selection uses development
data, so reserve fresh tasks for final testing.

The default SFT path imitates completed, verified wins. The optional
`--train-format grpo` uses reward variance to filter groups and trains on
advantage-weighted assistant tokens. This is offline weighted imitation.
[Hugging Face's recipe](https://huggingface.co/blog/harness-adapters-for-all)
uses asynchronous online GRPO with a rollout proxy. The local trainer does
not compute that policy objective.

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

### Read-loop redirection on Neo

Run `python3 tools/eval/compare_node_runtime.py --redirect --out eval_runs/read_test`
against a local Neo server on port 18972. All four arms use the mixed prompt,
native tools and repeat detection. On an unchanged direct read or listing,
`--redirect-reads` replaces the duplicate output with a goal reminder and
suggested next steps. The call still executes. The raw trace keeps the result,
`repeat_hint` records detection, and `read_redirect` marks replacement.
Complex JavaScript, failed calls and truncated results retain normal feedback.

December 19, 2026. Neo 2GB, no adapter, runtime split, four workers, suffix
speculation, 16K context, greedy decoding, seed 42, 12 turns, 768 tokens per turn.

| Node | Redirect | Coding | Automation | Repeats | Redirects | Errors / calls | Completion tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | Off | 3/4 | 1/4 | 18 | 0 | 9/74 | 8,585 |
| Off | On | 3/4 | 1/4 | 10 | 5 | 17/73 | 8,807 |
| On | Off | 3/4 | 2/4 | 18 | 0 | 14/73 | 8,273 |
| On | On | 3/4 | 2/4 | 16 | 7 | 12/67 | 11,516 |

Each pair solved the same tasks. Both redirected arms reached the turn limit
four times versus five for each control. Only the Node arms passed auto_picks,
but neither control attempted a Node-style snippet. One rollout per task
cannot separate that difference from run variation. Keep redirection opt-in.

### Successful demonstrations and weight probes

`neo_demos.py` runs scripted solutions through the release CLI on train1–3
only. The scripted transport supplies the known correct file changes, so
these examples teach action sequencing and stopping. They do not establish
that Neo can derive those changes. The tool results and workspace checks
are real. Timing and token counters in the scripted transport are synthetic.
Half the demonstrations include an extra read. The MLX trainer ignores
assistant messages marked `"train": false` in the loss while retaining them
as context, including reasoning, tool calls and end tokens.

From the repo root, set MLX_PY to the Python executable in the oMLX environment.
For this experiment it was /opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11.

```sh
python3 tools/eval/neo_demos.py eval_runs/neo_demos/train.jsonl
"$MLX_PY" tools/eval/train_mlx_lora.py --data eval_runs/neo_demos/train.jsonl \
  --out eval_runs/neo_demos/progress.gguf --steps 18 --grad-accum 2 \
  --rank 8 --alpha 16 --max-seq-len 2048 --lr 0.00005
```

The layer scan uses the local oQ4e MLX model. It replays native coding reads,
compares the first token of read_file against edit_file and scales each
attention output projection by 0.9 at the final decision position only.
All passes through a shared layer use the same multiplier. To test an actual
weight change across the whole sequence, add `--edit-layer 13`. MLX restores
the original affine scale and offset tensors after each case.

```sh
traces=eval_runs/neo_redirect/control/traces.jsonl
"$MLX_PY" tools/eval/probe_read_loops.py "$traces" eval_runs/neo_demos/probe.json
"$MLX_PY" tools/eval/probe_neo_choices.py "$traces" eval_runs/neo_demos/choices.json \
  --lora eval_runs/neo_demos/progress.gguf
"$MLX_PY" tools/eval/probe_neo_choices.py "$traces" eval_runs/neo_demos/q3.json --edit-layer 13
```

The GGUF probe uses `ink-tool eval --last-only`. On macOS the optional edit
scales both affine terms of the selected Q3 output matrix on a temporary
APFS clone of the INKX0003 sidecar. It leaves the installed weights intact.
The before/after scores are read minus edit logits with the assistant header
forced, before and after including the recorded assistant reasoning and text.
A positive score favors the read token in that pair. Other possible actions
and the probability of generating that reasoning are outside this measurement.

On December 19, 2026 the final-position scan suggested layer 13 on two
repeated reads. A full-sequence 10% reduction on Neo changed the margins
from 11.82 to 11.92 (code_defaults), 8.90 to 8.46 (code_move) and 9.34 to
9.10 (code_flag, an additional check). No choice flipped. This small sample
does not identify a causal parameter for looping.

The 36-demo adapter was tested at scale 1 on the same runtime split and
12-turn settings as the redirection comparison, with Node and redirection
disabled. The warning-enabled base is the prior control. Use
`python3 tools/eval/compare_progress.py eval_runs/neo_redirect/control eval_runs/neo_demos/{base,adapter,feedback}`
to count repeated actions offline, including runs without warnings.

| Warnings | Model | Solved | Repeated direct reads/listings | All repeats | Calls |
|---|---|---:|---:|---:|---:|
| Off | Base | 3/8 | 15 | 24 | 73 |
| Off | Adapter | 4/8 | 36 | 231 | 276 |
| On | Base | 4/8 | 10 | 18 | 74 |
| On | Adapter | 2/8 | 28 | 197 | 241 |

Both adapter trials overflowed context on auto_picks. Counts include the
partial traces and grade those episodes as failures. Seven other episodes
in each adapter run reached the turn limit. Reject this checkpoint.

### Reasoning-time activation steering on the packed Neo model

This offline experiment adds a compile-time-only Metal hook immediately
before the attention output projection in single-token decode. Normal SwiftPM
builds omit the hook. It never writes model weights or runs generated tools.
The Python driver loads the local tokenizer and calls the GGUF engine via
ctypes. Build on macOS with Metal and use the oMLX Python described above.
Use a fresh output directory for a different model or case set. The scan
resumes from existing NPZ files. The commands below reuse earlier run artifacts.

```sh
sh tools/eval/build_head_probe.sh
cases=eval_runs/neo_demos/edit_cases.jsonl
out=eval_runs/neo_heads
"$MLX_PY" tools/eval/head_probe.py "$cases" "$out"
"$MLX_PY" tools/eval/steer_reasoning.py "$cases" "$out"
"$MLX_PY" tools/eval/replay_steering.py "$cases" "$out"
python3 tools/eval/steering_histories.py
"$MLX_PY" tools/eval/live_steering.py "$out/histories.jsonl" "$out"
python3 tools/eval/score_steering.py
```

The scan zeros each of 24 heads on each of 48 visits separately. Layers
6–17 are visited three times. All indices are zero-based. The score is the
next-token logit of “ read” minus “ edit” after “Let me” inside reasoning.
The three calibration contexts are a repeated and a first read on code_defaults
and a verification on code_version. The largest drop on the repeat was 0.99
at layer 19 head 2 (visit 43), versus 0.84 on the first read. No individual
ablation reversed the repeat margin of 8.76.

The contrast averages nine training cases. Each uses the same initial file
read with two constructed reasoning prefixes expressing readiness to edit
or a need to inspect. The difference is added to the post-gate head outputs.
The sparse condition uses 32 head visits selected with the calibration cases.
The fixed-prefix experiment resumes from the recorded reasoning stem.
The live experiment starts from conversation history before the turn, with
no supplied reasoning. The phrase trigger acts after a generated “Let me”,
and early steering starts on the thinking marker. Both stop after five
decode steps or the end of reasoning, whichever comes first.

These are greedy first-call tests, without the server's generation grammar.
A native edit counts only if applying its unique replacement to the fixture
would produce the exact target file. Multi-file edits can be useful partial
progress. JavaScript proposals are kept separate for inspection. The repeated
histories reuse tasks and include calibration examples. Treat results as
diagnostics rather than estimates of independent task success.

In the fixed-prefix run, a five-token full-vector intervention produced one
correct edit in three loop histories. Baseline, sparse and single-token
steering produced zero. Replaying from real turn boundaries gave the
following results across 12 previously looping histories from three tasks.

| Intervention | Correct next native edits | Gained | Lost | Useful native reads retained |
|---|---:|---:|---:|---:|
| Baseline | 2 | 0 | 0 | 5/5 |
| Phrase, strength 1 | 4 | 3 | 1 | 5/5 |
| Phrase, strength 2 | 3 | 1 | 0 | 5/5 |
| Thinking marker, strength 1 | 0 | 0 | 2 | 5/5 |

The phrase trigger fired in 11 of 12 loop histories and two of five
controls. Gains at strength 1 were all on code_move. An earlier intervention
at the thinking marker lost both baseline edits. No intervention was enabled
in the release build.

### Decoding and cache checks

`check_neo_hygiene.py` uses the local checkpoint tokenizer and temporary
servers on ports 18973–18975. It compares the Hugging Face chat template
and training encoder with /apply-template at every recorded turn. It also
checks a repeated prompt, an edited suffix, and four simultaneous requests
in two orders. The requests use greedy decoding without suffix speculation.
Random tool call IDs are excluded from equality checks.

```sh
"$MLX_PY" tools/eval/check_neo_hygiene.py eval_runs/neo_redirect/control/traces.jsonl eval_runs/neo_sampling/actions.json
python3 tools/eval/compare_sampling.py eval_runs/neo_redirect/control eval_runs/neo_sampling/{temp,presence,nucleus}
```

For sampling, use the same runtime tasks and settings as the read-loop
experiment, with Node compatibility and redirection off, native tools and
repeat warnings on. The control reuses the earlier greedy run. Set
`--temperature 0.6` for the sampled baseline. Test `--presence-penalty 0.2`
and `--top-p 0.95 --min-p 0.02` separately. The server uses its CPU sampling
path for penalties. All runs keep the same token and turn budget. Revisit
counts track literal file paths across turns, including different tools
and JavaScript expressions. They exclude turns with errors or possible writes,
resetting the history. They can include references in unreachable code and
miss computed paths. They are a proxy for repeated intent.

The audit matched all 72 token sequences across the server, checkpoint
template and trainer. All assistant end markers matched the configured
EOS ID 200006. With one slot, a 1,290-token prompt matched its fully cached
replay. A modified prompt reused 1,223 tokens and matched a cold start
on a new server. The modified completions both reached the 256-token cap.
In a four-slot replay we observed a local variable name change between
`runner` and `content2` in generated JavaScript. Both versions requested
the same paths. These checks do not establish bitwise batch equivalence.

December 19, 2026. Native files and repeat warnings enabled, no adapter.
Same eight runtime tasks per seed. Greedy uses the earlier seed 42 control.
Token, error and repeat counts below are means per eight-task run.

| Sampling | Seed 42 | Seed 43 | Exact repeats | Tool errors | Completion tokens |
|---|---:|---:|---:|---:|---:|
| Greedy | 4/8 | — | 18 | 9 | 8,585 |
| Temperature 0.6 | 4/8 | 3/8 | 5.5 | 14 | 12,519 |
| Temperature 0.6, presence 0.2 | 6/8 | 4/8 | 6 | 17 | 9,481 |
| Temperature 0.6, top-p 0.95, min-p 0.02 | 5/8 | 5/8 | 10.5 | 6 | 7,909.5 |

Top-p/min-p solved the same five tasks twice, though one second-seed
reasoning turn repeated an eight-word sequence 59 times. The presence
penalty had fewer repeated actions but more tool errors. The settings
remain opt-in pending broader validation.

### Adaptive reasoning and greedy tool arguments

Use the release server and CLI from the same build. The server accepts
`tool_temperature` and `reasoning_loop_temperature` on each request. Neither
changes the default behavior when absent. The model still samples its initial
choice of reasoning, text or tool at the normal temperature. Once a tool name
begins, the rest of its name and its JSON arguments use the tool temperature.
A value of zero makes those draws greedy.

In reasoning only, the detector looks for a second nonoverlapping occurrence
of the latest eight token IDs among the last 192 generated tokens. A hit
raises temperature for at most 32 draws. Leaving reasoning cancels the burst.
The next burst requires fresh evidence. The top-p and min-p filters stay
fixed. A new request resets the detector, so an identical tool call on a later
turn cannot by itself trigger a burst. The server updates the policy after
each accepted speculative token. Dynamic sampling uses CPU sampling of Metal
logits and disables fused GPU sampling and tree verification. This can change
the sampled sequence even with the same seed. The tools-only arm uses the
same dynamic path as the adaptive arm.

Usage and trace fields are `reasoning_boosts`, `boosted_tokens`, and
`tool_temperature_tokens`. Token counts include the draw that emits a closing
marker. A hit immediately before the response budget expires can have no
boosted draws.

Run the paired trials against a local Neo 2GB server on port 18972 with
four slots, 16,384 context and suffix speculation. The saved controls are
the earlier nucleus and nucleus43 runs. For fresh controls omit both
channel-specific flags. Use empty output directories.

```sh
for seed in 42 43; do
    for arm in tools adaptive reasoning; do
        set --
        if [ "$arm" != reasoning ]; then set -- "$@" --tool-temperature 0; fi
        if [ "$arm" != tools ]; then set -- "$@" --reasoning-loop-temperature 1.0; fi
        python3 tools/eval/run_eval.py --suite automation --server http://127.0.0.1:18972 \
            --ctx 16384 --workers 4 --max-turns 12 --max-tokens 768 --seed "$seed" \
            --system-prompt-file Sources/InkHarness/neo_prompt.txt --native-files --detect-repeats \
            --tasks-dir eval_runs/neo_redirect/tasks/runtime --temperature 0.6 --top-p 0.95 --min-p 0.02 \
            "$@" --out "eval_runs/neo_adaptive/$arm$seed"
    done
done
python3 tools/eval/compare_adaptive.py
```

To isolate an existing loop, replay the saved auto_hosts failure. With
`--resume`, the raw continuation starts after the third occurrence of its
most frequent eight-token span. The detector only counts new tokens.
Omit that switch to replay the entire turn from chat history.

```sh
python3 tools/eval/replay_adaptive.py eval_runs/neo_sampling/nucleus43/tasks/auto_hosts/trace.json \
    eval_runs/neo_adaptive/resume.json --resume
```

The full-turn replay did not reproduce the loop in either condition.
Resuming 89 tokens into the thought, the peak eight-word phrase count fell
from 35 to 3 on seed 43 and from 15 to 2 on seed 42. Both controls exhausted
the 256-token continuation budget. Adaptive seed 42 reached a tool call.
Adaptive seed 43 still reached the cap. This replay measures immediate
recovery, without executing the proposed calls.

For the fixed-filter checks, use the same commands with neither channel
override. Add only `--top-k 20` or `--presence-penalty 0.2` and use the arm
names `topk` and `presence`, respectively. Include them in the comparison with
`python3 tools/eval/compare_adaptive.py --filters`. A top-k of zero leaves
the cap disabled. A top-k of one makes sampling greedy, including during
a reasoning burst.

For the conditional probability check, build the offline head-probe library
and run the following with the local oMLX Python. This uses unperturbed
Metal logits and the actual recorded tokens as history, without sampling
a new continuation.

```sh
sh tools/eval/build_head_probe.sh
"$MLX_PY" tools/eval/probe_loop_candidates.py eval_runs/neo_sampling/nucleus43/tasks/auto_hosts/trace.json eval_runs/neo_adaptive/candidates.json
```

Across the next 256 positions after the third occurrence of the loop's
most common eight-token span, the recorded token was always the highest
scoring one. With top-p 0.95 and min-p 0.02 the allowed set contained one
token at 250 positions at temperature 0.6 and 218 at temperature 1.0.
A cap of 20 changed neither set at any position. A presence penalty of
0.2 changed the allowed set at two and eight positions respectively, with
no argmax changes. These counts are conditional on a single known failure.
A penalty can still shift probabilities within an unchanged set.

December 19, 2026. Totals for two seeds across eight tasks, with the same
Neo 2GB quant and no adapter. Each row modifies the 0.6/0.95/0.02 baseline.
The last column is the maximum number of occurrences of any eight-word
phrase within one reasoning turn across both seeds.

| Variant | Solved | Exact tool repeats | Tool errors | Completion tokens | Peak phrase count |
|---|---:|---:|---:|---:|---:|
| Saved baseline | 10/16 | 21 | 12 | 15,819 | 59 |
| Greedy tools | 8/16 | 35 | 25 | 18,878 | 4 |
| Adaptive reasoning | 8/16 | 44 | 37 | 19,654 | 3 |
| Both | 10/16 | 40 | 20 | 16,449 | 3 |
| Top-k 20 | 11/16 | 20 | 29 | 20,146 | 3 |
| Presence 0.2 | 9/16 | 18 | 28 | 19,387 | 6 |

The combined condition fired 25 bursts over 728 draws. It reduced extreme
within-turn repetition while increasing repeated tool actions. The strongest
task score gained one solve at the cost of more errors and tokens. Keep the
baseline pending broader validation.

### Neo reasoning repeat margin

Use the Neo 2GB server with `--port 18972 --ctx 16384 --slots 4 --suffix`.
Keep the baseline tool sampling and run each seed with and without the
temperature burst. The comparison reuses the saved nucleus and reasoning-only
controls from the previous experiments.

```sh
for seed in 42 43; do
  for arm in penalty both; do
    set --
    if [ "$arm" = both ]; then set -- --reasoning-loop-temperature 1.0; fi
    python3 tools/eval/run_eval.py --suite automation --server http://127.0.0.1:18972 \
      --ctx 16384 --workers 4 --max-turns 12 --max-tokens 768 --seed "$seed" \
      --system-prompt-file Sources/InkHarness/neo_prompt.txt --native-files --detect-repeats \
      --tasks-dir eval_runs/neo_redirect/tasks/runtime --temperature 0.6 --top-p 0.95 \
      --min-p 0.02 --reasoning-repeat-margin 0.6 "$@" --out "eval_runs/neo_repeat/$arm$seed"
  done
done
python3 tools/eval/compare_repeat.py
python3 tools/eval/replay_adaptive.py eval_runs/neo_sampling/nucleus43/tasks/auto_hosts/trace.json \
  eval_runs/neo_repeat/resume.json --resume --compare-penalty
```

The single-slot replay fixes the first 89 reasoning tokens from the looping
turn and samples up to 256 more tokens without suffix drafts. Detection starts
with the continuation. All four arms use the same sampler with tool temperature
equal to base temperature. The baseline hit the cap on both seeds. The margin
alone fired once per seed and reached the tool channel after generating 120
and 218 total continuation tokens respectively (seeds 42 and 43). With adaptive
temperature, both arms reached the tool channel on seed 42 only. Neither
combined replay triggered the margin. The replay does not execute tools.

Across four coding and four automation tasks on each of two seeds, peak
counts measure repetitions of the most frequent eight-word phrase in a single
reasoning turn. The sampler itself matches eight tokenizer IDs.

| Setting | Solved | Peak | Repeated actions | Tool errors | Completion tokens | Episodes with penalty |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 10/16 | 59 | 21 | 12 | 15,819 | 0 |
| Adaptive temperature | 8/16 | 3 | 44 | 37 | 19,654 | 0 |
| Margin alone | 8/16 | 2 | 33 | 40 | 21,799 | 3 |
| Both | 9/16 | 4 | 18 | 53 | 22,939 | 5 |

None of the eight episodes with a margin adjustment solved the task. These
episodes were already looping, so this does not establish harm. Batching,
suffix drafts and sampler paths can change trajectories even on the same
seed. Keep the default unchanged.

### Neo reasoning rewind

Use the same 2GB Neo server, four slots and suffix decoding as the repeat
margin experiment. Keep the native file tools, passive repeat feedback,
12 turns and 768 tokens per turn. Reproduce the fresh arms with these commands.

```sh
for arm in rewind baseline; do
  for seed in 43 42; do
    set --
    if [ "$arm" = rewind ]; then set -- --reasoning-rewind; fi
    python3 tools/eval/run_eval.py --suite automation --server http://127.0.0.1:18972 \
      --ctx 16384 --workers 4 --max-turns 12 --max-tokens 768 --seed "$seed" \
      --system-prompt-file Sources/InkHarness/neo_prompt.txt --native-files --detect-repeats \
      --tasks-dir eval_runs/neo_redirect/tasks/runtime --temperature 0.6 --top-p 0.95 \
      --min-p 0.02 "$@" --out "eval_runs/neo_rewind/$arm$seed"
  done
done
python3 tools/eval/compare_rewind.py
python3 tools/eval/replay_adaptive.py eval_runs/neo_sampling/nucleus43/tasks/auto_hosts/trace.json \
  eval_runs/neo_rewind/resume.json --compare-rewind
```

The comparator also loads the saved nucleus controls. The actual run order
was rewind 43, rewind 42, baseline 42, baseline 43. Four-slot scheduling and
suffix speculation can yield different trajectories for the same seed.

The server waits for three non-overlapping copies of an eight-token span in
a 192-token reasoning window, then branches at the start of the second copy.
It resubmits the retained prompt and generation IDs and masks the original
opening token for one draw. This is a token boundary, not necessarily a
semantic decision. Only one restart is allowed per turn. The trace includes
discarded tokens in the completion budget. No tool is executed speculatively.

In the isolated streaming replay both controls exhausted 256 tokens without
a tool call. Both rewind runs discarded 22 tokens and reached the tool
channel. Seed 43 stopped after 185 total tokens. Seed 42 reached 256 while
still generating the call. Neither replay executed the proposed action.

| Run | Coding | Automation | Repeated actions | Tool errors | Completion tokens |
|---|---:|---:|---:|---:|---:|
| Saved baseline | 6/8 | 4/8 | 21 | 12 | 15,819 |
| Fresh baseline | 6/8 | 5/8 | 25 | 29 | 19,771 |
| Rewind | 7/8 | 4/8 | 19 | 34 | 23,185 |

All seven rewinds occurred on auto_picks across two failed episodes, with
414 discarded tokens. Three turns hit the cap, three produced JS errors and
one reread the CSV. No successful episode triggered rewind. Keep it opt-in.

### Neo k4 Python code mode (historical fresh-process runs)

Build the Apple Silicon package with `make ink-python ink-server`. Run this
server for all three configurations.

```sh
.build/release/ink-server models/Inkling-2-Mini-Neo-2GB-k4.gguf \
  --port 18972 --ctx 16384 --slots 4 --suffix \
  --dflash models/Inkling-2-Mini-Neo-2GB-k4-DFlash2-v3-5L-Q8_0.gguf
```

The recorded runs below predate persistence. The same runner now uses persistent sessions and `--python-ink` for the bridge. In a second terminal use a fresh output directory.

```sh
python3 tools/eval/neo_curriculum.py eval_runs/neo_redirect/tasks
bash tools/eval/run_python_comparison.sh eval_runs/neo_python_rerun
```

The two seeds run the same four coding and four automation tasks in reverse
configuration order. Use 12 turns, 768 tokens per turn, temperature 0.6,
top-p 0.95, min-p 0.02 and repeat hints. No LoRA or reasoning intervention
is active. The bridge advertises only eval_python with the ink module
preloaded. Separate mode advertises eval_python plus four native tools
and omits the module. Both can use Python's own file API. The JS control
uses the existing Neo system prompt plus the same four native tools.

The tool-call counts reflect model requests. A single Python call can invoke
multiple functions. Source references are a proxy for use of the module,
including scripts that fail before executing. Tool errors count failed calls,
not necessarily failed tasks. Tool seconds are summed across concurrent
workers. This test compares complete profiles, including their prompts, and
does not isolate the effect of the programming language or the drafter.

| Profile | Coding | Automation | Script errors / calls | All tool errors / calls | Tokens | Repeats |
|---|---:|---:|---:|---:|---:|---:|
| Python with internal functions | 4/8 | 2/8 | 71/153 | 71/153 | 36,350 | 7 |
| Python with separate files | 7/8 | 4/8 | 47/65 | 55/148 | 32,440 | 10 |
| JS with separate files | 7/8 | 4/8 | 42/52 | 50/147 | 29,602 | 14 |

Only 27 of 153 bridge scripts directly referenced ink file functions, with
17 referencing them more than once. Nine import errors came from trying
`from ink import ink` on seed 42. Three Python and six JS solves used only
the separate file tools. The separate profiles tied on tasks, with lower
token use and fewer total errors for JS. Prefer separate files for now.

### Persistent Python and container Bash

Use the k4 server and runtime tasks above. Start the Apple container service
and pull the Linux image once. The Bash runner creates a fresh network-disabled
VM for each task, mounts just its staged directory at /work, then stops it
before grading. The supplied image needs Bash, GNU timeout and sleep.

```sh
container system start
container image pull docker.io/library/python:3.12-slim
bash tools/eval/run_persistent.sh eval_runs/neo_persistent_rerun
```

The first two profiles use persistent WASI CPython with or without four direct
file tools. Neither uses the Ink module. The last profile exposes only Bash,
with Python installed in the VM. The harness does not tell the model to use it.
The Python interpreter starts on demand and retains state between calls within
an episode. The Bash shell starts fresh per call and only files persist.

`compare_persistent.py` pairs successes by task and seed. Peak window use is
the maximum of prompt plus completion tokens on a single turn, including tool
schemas and history. Summing prompt lengths across turns would count the same
history repeatedly. Report completion volume separately. For Python, the
first timing includes process launch and script execution. Warm timings cover
subsequent calls and include exceptions. Bash Python mentions are a source
text proxy, not proof that a command succeeded.

| Profile | Coding | Automation | Generated tokens | Failed tool calls | Median peak tokens, all episodes |
|---|---:|---:|---:|---:|---:|
| Persistent Python | 2/8 | 0/8 | 39,597 | 74/170 | 2,707.5 |
| Persistent Python with file tools | 5/8 | 2/8 | 24,469 | 52/147 | 2,499 |
| Bash with argument validation | 0/8 | 2/8 | 33,860 | 85/162 | 2,150.5 |

The extra file schemas and prompt cost 429 tokens on every initial request.
Only code_offset on seed 42 passed with both Python configurations. The
file tools lowered peak context from 2,416 to 1,768 tokens in that case.
The sample is too small to generalize. The two Bash successes were both
auto_title. Of 31 accepted commands starting with Python, five exited zero.
The Bash figures use a rerun after correcting malformed argument handling.

Median Python latency was 487 ms on first use and 1.31 ms for 154 warm
calls without file tools. With file tools it was 423 ms on first use and
1.31 ms for 61 warm calls. No Python calls timed out. The historical fresh
Python profile with file tools scored 11/16. Prompt and sampling trajectory
changes prevent attributing the difference to interpreter lifetime alone.

### M5 and Neo target comparison with persistent Python and native files

Use the release binaries and runtime curriculum described above. Start with
port 18972 free. The script starts one Metal server at a time and shuts it
down between targets. Both Neo models require their packed sidecars.

```sh
python3 tools/eval/run_model_matrix.py eval_runs/neo_m5_rerun q4 iq2 neo8 neo4
python3 tools/eval/compare_models.py eval_runs/neo_m5_rerun
```

The full-expert targets are Inkling-2-Mini AD Q4_K and IQ2_M. Disable optional
sidecars to use the source GGUF weights. In the original Q4_K run the server
used automatic selection with no sidecar present. The two Neo targets use
the standard 2GB and k4 packages respectively. Each server uses suffix
speculation, four slots, a 16,384 token context and no external drafter.
Each task gets 12 turns and 768 tokens per turn. Seeds 42 and 43, temperature
0.6, top-p 0.95, min-p 0.02 and repeat hints are fixed. The comparator checks
the prompt, tool schemas, initial token count and transport settings for
every matched episode. First Python success counts the first eval_python
call in each episode that used it, regardless of subsequent task success.

This measures eight distinct exercises twice. Routing, pruning, distillation
and weight formats differ across the full and Neo packages. The two full
models control expert counts but are both quantized. The Neo k4 and k8
weights were separately optimized, so their difference is not a pure routing
ablation either. Batched generation can vary between runs at the same seed.
Keep this runtime split out of training and distillation data.

| Target | Coding | Automation | Generated tokens | Median peak context | Tool errors | First Python success |
|---|---:|---:|---:|---:|---:|---:|
| AD Q4_K | 8/8 | 8/8 | 6,099 | 1,317 | 6/76 | 14/15 |
| AD IQ2_M | 8/8 | 8/8 | 6,591 | 1,302 | 5/74 | 16/16 |
| Neo 2GB k8 | 2/8 | 2/8 | 25,153 | 2,815.5 | 47/160 | 6/11 |
| Neo 2GB k4 | 6/8 | 4/8 | 32,792 | 2,718 | 46/146 | 6/13 |

Across the ten shared successes, Q4_K needed 3,632 generated tokens versus
17,209 for k4. Mean peak context was 1,357 versus 2,176. Both full models
hit the ceiling on the small split. Their only tool errors were failed local
module imports and unsupported subprocess calls. Neo k4 failed both seeds on
auto_lookup and auto_picks. Test recovery on distinct CSV and JSON transforms
with execution-checked teacher trajectories and measure first Python success.
