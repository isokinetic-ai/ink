# ink

ink is an inference engine for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) targeting Apple Silicon for the moment and very much inspired by antirez's work on [DwarfStar (ds4)](https://github.com/antirez/ds4). With a lot of help from Opus 5.5 and Gemini Neon the idea is to implement an engine that is highly optimized from the kernels on up for Inkling.

This started as part of a different personal project where I had been looking at using Atomic Chat's [atomic-engine](https://github.com/AtomicBot-ai/atomic-engine) inference engine to minimize the footprint required by Inkling since my existing oMLX served version takes around 20GB of RAM all told. I have a beefy personal laptop, but for the project I was working on having that much RAM as a baseline footprint is not ideal.

One thing led to another and I ended up adopting a ds4-style approach with the goal of getting 50t/s on realistic context windows with a footprint of around 8GB. This would actually make it feasible to have around on, say, a Mac Mini and still do other things with the machine. Out of the gate atomic-engine wasn't too far off (around 35t/s at a 7GB footprint) so I figured I had a decent chance. And if it didn't work I'd at least have a very fast 20GB server I could use in place of oMLX. Many thanks to the Atomic Chat folks for releasing their version and for creating the models I'm still using in this version!

On an M5 Max (macOS 27, Metal 4.1) it decodes at **~107 tok/s** wall (**110 GPU**) straight from the 8.7 GB IQ2_M GGUF, **119–124 tok/s** wall (**123–128 GPU**) with a near-lossless `INKX2 --dense q6` sidecar + 2-bit shortlist `lm_head` (up to **144 tok/s** draft-model-free with `--suffix` and **167 tok/s** hybrid with `--dspark` on follow-up code refactors), and down to a ~6 GB RAM footprint using atomic-engine-style SSD streaming. See the full results from various tests in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

There's still a ton to do. I've only been testing things on my M5 Max MBP, but I've got an M4 Mac Mini which is currently on CNC duty that I can use for testing there. There's a CLI and a little server to use.

## Requirements

- macOS 26+ (Metal 4) on Apple Silicon; macOS 27 (Metal 4.1) recommended for native `MTL4` command encoding and MSL 4.1 kernels
- Xcode 26+ / 27 or the matching Swift toolchain
- One of the Inkling 2 Mini GGUFs from [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (Apache-2.0, like the base model; Thinking Machines also publishes a [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/)):
  - `Inkling-2-Mini-AD-IQ2_M.gguf` (8.7 GB)
  - `Inkling-2-Mini-AD-Q4_K.gguf` (16.5 GB)
  - optionally `dspark-Inkling-2-Mini-Q8_0.gguf`, the DSpark speculative drafter (0.5 GB)

```bash
./tools/download-models.sh                        # downloads IQ2_M + DSpark into ./models
./tools/download-models.sh --pack                 # also build lossless kernel-order .inkx sidecar (+5% decode)
./tools/download-models.sh --pack --dense q6      # 6.5 bpw dense attention (+11.5% decode, near-lossless)
./tools/download-models.sh all --verify --pack    # also Q4_K, with SHA-256 verification + repacking
```

## Build

```bash
make            # builds .build/release/ink, ink-server, and ink-tool
```

The binaries are:
- `.build/release/ink` — minimalist agent harness with a sandboxed Python tool (interactive REPL or `-p "..."`)
- `.build/release/ink-server` — OpenAI-compatible HTTP server (continuous batching, multi-slot `--suffix`, dynamic LoRA)
- `.build/release/ink-tool` — low-level model & engine utility (`info`, `pack`, `index`, `eval`, `bench`, `kernels`, `generate`, `draft`)

All three components are also exposed as zero-dependency SwiftPM library products (`Ink`, `InkServer`, `InkHarness`) so macOS applications can embed the inference engine (via [`Sources/Ink/include/ink.h`](Sources/Ink/include/ink.h)), the OpenAI HTTP server (`InkServer`), or the agent harness (`InkHarness`).

## Harness (`ink` & `InkHarness`)

A minimalist agent harness inspired by [Microsoft FreeHand](https://github.com/microsoft/FreeHand) and Code Mode (Pi / Claude / Cloudflare), built in Swift with a sandboxed Python session:

```bash
# Connect 1..16 `ink` harnesses in parallel to a shared ink-server:
ink --server http://127.0.0.1:8080 --dir /path/to/repo --lora harness -p "Find all LoRA entry points"

# Or run single-process with an embedded InkServer on an ephemeral port:
ink --model MODEL.gguf --dir /path/to/repo -p "Summarize Package.swift"

# Interactive session with an existing server:
ink --server http://127.0.0.1:8080

# Neo with local 1.25-bit experts and optional 1-bit Flash:
ink --model models/Inkling-2-Mini-Full-X125-k4.gguf --dir /path/to/repo
```

In a terminal, use ↑/↓ for history, paste a block of code or press Esc then Enter
for a newline, and press Enter to send. Ctrl+C clears the draft. Use `/help`,
`/status`, `/reset` or `/quit`. Set `NO_COLOR=1` to disable color.

- `/new` starts an empty conversation in a fresh JSONL file. `/reset` clears
  the conversation within the same file. `/resume` lists the ten most recent
  readable transcripts for this workspace. Choose `/resume 2`, `/resume latest`
  or `/resume /path/to/session.jsonl` (spaces are fine). The list and new files
  use the directory of `--trace-jsonl` when supplied, otherwise `~/.ink/transcripts`.
- Resume restores the last saved conversation and appends to the selected file.
  The current model, effort, system instructions and permissions stay in effect.
  JS and Python state start fresh. Ink never replays old tools or rolls back files.
  Only open trusted transcripts. Both `/new` and selecting a transcript explicitly
  enable recording even when automatic recording is off.
- `/effort none|minimal|low|medium|high|xhigh` changes the next request and keeps the conversation.
- `/flash on` loads X100 (1 bit) and `/flash off` loads X125 (1.25 bits). Each switch
  **resets conversation and tool state** and leaves workspace files intact. Put both
  matching GGUF files and their `.gguf.inkx` sidecars together. Embedded X100/X125
  defaults to one slot, 16K context, S2 dense weights and a 2,560 MB expert cache.
  A remote server or fixed `INK_SIDECAR` cannot switch.
- Interactive terminals automatically record **full prompts, model output and tool
  data, potentially including secrets**, in `~/.ink/transcripts/<session-id>.jsonl`.
  Use `--no-transcript` to disable automatic logging or `--trace-jsonl PATH` to
  choose a destination. One HarnessTrace per completed or failed submission includes
  `session_id`, `conversation` (increments on reset or switch), embedded `model_path`
  when available, and `transport.reasoning_effort`. History is cumulative within
  a conversation. Piped and one-shot runs only log when explicitly requested.

### Workspace checkpoints and eval export

Ink snapshots eligible files before and after each interactive coding request, including
failed requests. It uses the files on disk, including uncommitted and untracked work.
The Git index and commits stay untouched. Read-only `/explore` and `/research` commands
do not create checkpoints.

| Command | Effect |
| --- | --- |
| `/checkpoint` | Set the current files as the start of a fresh eval and undo range. This clears the previous undo stack for this conversation. |
| `/diff` | List added, modified and deleted files since the baseline, including edits made outside Ink. |
| `/undo` | Restore the last file-changing request, including deletions and ordinary permission bits. Repeat to step back. |
| `/export-eval [NEW DIRECTORY] [--hidden PATH[::DEST]]... [--test COMMAND]` | Export the current range to a new automation pack outside the workspace. Defaults to `~/.ink/evals/<id>`. |

The first coding request sets a baseline automatically. A reset, model switch or new
transcript starts a separate range. Resuming the same transcript and conversation on
this machine reopens its checkpoints. Undo checks every affected path before writing
and stops if a later edit conflicts. It leaves other files, the conversation, runtime
variables and original JSONL intact. Undone requests and later prompts are dropped
from the eval range. Avoid editing files concurrently with a request, since changes
made while Ink runs are included in that request.

For a self-contained task, start with `/new`, describe the goal and follow up as needed.
Review `/diff` and test the result before exporting. For example, from the Ink checkout
with a model server already running:

```text
/export-eval ~/ink-evals/parser-fix
```

```bash
python3 tools/eval/run_eval.py --suite automation --tasks-dir ~/ink-evals/parser-fix \
  --server http://127.0.0.1:8080 --workers 1
```

The pack contains the starting `workspace/`, ordered prompts in `task.json`,
model and sampling metadata in `session.json`, and a `verify.py` grader. Ink
replays prompts in one harness with shared history and tool state, recording each
request in `trace.requests.jsonl`. Model, tools and permissions come from the eval
invocation. Export uses the last recorded outcome and refuses gaps between requests
caused by outside file edits.

**Behavioral grading.** Put the test command last. For example, with a regression
test already present in the starting workspace:

```text
/export-eval ~/ink-evals/parser-fix --test python3 -m unittest tests.test_parser
/export-eval --test swift test --disable-sandbox --build-system native
```

Ink runs the command in disposable copies of the original and finished snapshots.
The original must fail and the finished copy must pass. Ink reports the original
failure so you can check that it failed for the intended reason. A timeout, abnormal
exit, missing command, or unexpected pass/failure stops export. The pack saves the
command in `behavioral.json` outside the model workspace. Replay grades a fresh
copy of the candidate by exit status alone, allowing different correct solutions.
Avoid commands that include secrets.

**Hidden regression tests.** Write the test after the last coding request. You can
also return later with `/resume`. For example, create `tests/test_regression.py` in
the project, then run this without sending another prompt:

```text
/export-eval ~/ink-evals/parser-fix --hidden tests/test_regression.py --test python3 -m unittest discover -s tests -p test_regression.py
```

Ink reads the test from disk at export time. It freezes a copy under the task's
`hidden/` directory and records its SHA-256 digest outside `workspace/`. The same
test is added to disposable copies for the original failure, finished pass, and
each replay grade. Only the starting workspace and recorded user prompts go to
the solving harness. The evaluator injects tests after the harness exits. A
candidate file at the test path is replaced in the grading copy only. Symlink
conflicts fail grading. The test sandbox denies writes to injected files. Replay
reports the exit status without test output.

- Repeat `--hidden` for multiple files or folders, before `--test`. Paths relative
  to `--dir` retain their layout. An external file defaults to its basename and
  an external directory supplies a tree rooted at the grading workspace.
  Use `--hidden ~/private/fixtures::tests/data` to choose a destination.
- Hidden inputs must be regular files or directories without symlinks, up to
  512 files and 16 MiB total. Keep the pack private. Anyone with its files can
  read the tests. Avoid including test details in recorded prompts.
- The eval CLI rejects `--allow-exec` for hidden tasks. Use
  the default workspace tools or `--bash-image` for containerized shell access.
  Candidate code running under the grader can read the injected tests during
  execution. This is intended for held-out regression checks, not secret storage.

Tests run with Bash and pipefail, a 120-second limit per run, a clean environment,
private caches, and a macOS sandbox restricting writes to temporary locations and
blocking network access. The Swift example avoids nested sandboxing and uses the
native build system on this toolchain. Install dependencies beforehand. Only run
trusted tests and eval packs. The sandbox does not isolate all host reads.

Without `--test`, the grader uses `expected.json` to check recorded file contents,
mode bits, deletions and preservation of unchanged inputs. Extra files are allowed.
Verify the result before exporting, since a failed solution can become the reference.

**Privacy and scope.** Checkpoints contain source and prompts. Review the entire
pack before sharing. They cover regular files up to 8 MiB under `--dir` only
(128 MiB and 20,000 files total). Symlinks, Git metadata, common build/dependency
directories, model weights, training and eval output, and common credential files
such as `.env` and private keys are skipped. This is not a general secret scanner,
and Git ignore rules are not applied. External services, shared folders, and shell
side effects outside the workspace cannot be undone. If capture fails, Ink warns
and continues without a checkpoint. Use `--no-checkpoints` to disable capture.
The local content store is `~/.ink/checkpoints` or `INK_CHECKPOINT_DIR`. Blobs
are shared and retained across sessions. Without a JSONL destination, checkpoints
use temporary storage for the current process.

### Compare exported evals on the Neo

Build both release binaries and quit the embedded TUI first to free its model memory.
Run this from the repository root with trusted packs (the verifier is executable Python):

```bash
swift build -c release --product ink
swift build -c release --product ink-server
python3 tools/eval/compare_neo.py --tasks-dir ~/.ink/evals \
  --efforts none low medium high --out eval_runs/neo-comparison
```

Use a new output directory each time, or omit `--out` for a timestamped one.
`--tasks-dir` accepts a single export, a parent directory, or multiple pack paths.
`--efforts` also accepts `minimal` and `xhigh`. To sample repeatedly, add
`--temperature 0.6 --rollouts 3 --seed 42`. Each rollout uses the same seed across
models and efforts. Defaults are one deterministic attempt, 4,096 tokens per
completion, 24 turns per request, and 900 seconds per conversation.

The runner starts a fresh local server per model and effort, one at a time, with
S2 dense weights, one slot, 16K context and a 2,560 MB expert cache.
It needs the X100 and X125 k4 GGUF files and both `.inkx` files in `models/`
or `--models-dir`. All configurations replay the same tasks in the same order,
including hidden tests. Both the Neo comparison and DPO loop default to the
persistent WASI Python harness with its built-in prompt. Run `make ink-python`
to install the runtime. Standalone `ink`
uses it by default too. The comparison accepts `--native-files` for additional file tools. Host shell access stays off.

Open `report.md` for pass rates, mean solve time, median time on successful
attempts, mean token counts and paired per-task results. Solve time includes
Ink startup and tool use, excluding model loading, staging and grading. Input
includes cached tokens. Total is input plus generation across all requests and
child investigations. Incomplete traces are excluded from token means and flagged
as errors. The output also contains `episodes.jsonl`, `summary.json`, a run
manifest, server logs and raw traces. Use the reported host to distinguish
Neo settings on a development Mac from measurements on the Neo itself.

### Inspect split outcomes

Open `traces.html` beside `report.md` in a browser. The viewer pairs attempts by
task ID and rollout. **Any pass / fail split** finds cases where some configuration
passed and another failed. It prefers comparing models at the same effort. Choose
any two model/effort combinations and select **Split for selected pair** to narrow
the list. Errors and missing attempts have separate filters.

**First difference** jumps to a changed tool call, result, answer or stop reason.
Requests and turns line up by position. Expand individual results, reasoning,
grading checks and child investigations for detail. A difference marks a place
to investigate, not a causal explanation. Timing and token counts stay visible
without making otherwise identical actions count as differences.

**Failure breakdown** groups the entire run by model and effort. Each unsuccessful
attempt has one primary label. Switch between percentages of all attempts and
percentages of failures. Select a nonzero count to filter the case list, then
use the request and turn link on the failed side to inspect the evidence.
The same counts are in `failures.json` next to the viewer.

- **Truncated call** requires an explicit tool-call cutoff error. Clipped tool
  output and a successful call at the token limit do not qualify.
- **Read loop** looks for an ending sequence of three unchanged reads, a repeated
  pair of unchanged reads, or a repeated read flagged by Ink. Later successful
  actions supersede earlier loops and rejected calls.
- **Context full** requires a reported context error or a length stop at the
  recorded context limit. Output and turn limits are counted separately.
- **Likely wrong code** means the grader failed after a recognized write or edit
  returned without error. Inspect the test and code to confirm. Timeouts, tool
  errors, run errors, no edits and unclear cases have separate labels.

These are offline heuristics over the parent trace. They do not regrade the
solution, inspect hidden tests or treat a child agent's failure as the parent's.

Generate the viewer for an older or interrupted comparison without rerunning models:

```bash
python3 tools/eval/trace_compare.py eval_runs/neo-comparison
```

Choose **Review** on either attempt to correct a failure category or leave notes.
Save with **Automatic** selected to keep the classifier's choice. Passing attempts
accept notes only. **Clear review** removes both the override and the note.
Counts and filters update immediately. The evidence link always refers to the
automatic diagnosis. Reviews never change grades or model inputs.

Edits live in browser storage for the local report. **Download reviews · JSONL**
saves a snapshot of all reviewed attempts, including confirmed labels and notes.
Keep this file with the run and supply it on each rebuild to embed the reviews
and update the on-disk counts:

```bash
python3 tools/eval/trace_compare.py eval_runs/neo-comparison --reviews ~/Downloads/reviews.jsonl
```

Each build writes `labels.jsonl` for all attempts. Filter on `reviewed` for human
annotations. Compare `automatic`, `manual` (null for no override) and `effective`,
and join `note` to the run-relative `trace` or the task, rollout, model and effort.
The attempt ID fingerprints the recorded execution, so moving a run preserves
the match and changing its trace can invalidate it. Duplicate or mismatched
reviews stop the rebuild. In `failures.json`, `groups` uses effective labels and
`automatic_groups` preserves the baseline. Treat exported notes as private.

The standalone HTML includes recorded prompts, tool inputs and outputs, model
reasoning and grading details. Treat it as private. It needs no server, model or
original task pack. A missing or partial trace is marked in the viewer.

### Export reviewed preference pairs

Download reviews from the viewer, then run:

```bash
python3 tools/eval/export_preferences.py eval_runs/neo-comparison \
  --reviews ~/Downloads/reviews.jsonl --out training_data/neo-pairs.jsonl
```

You can also pass the rebuilt `labels.jsonl` to `--reviews`. Use a new output
filename each time. The exporter pairs every reviewed failure with each pass
on the same task and rollout. A review confirms or corrects a diagnosis.
The grader determines the preference. Use `--both-reviewed` to require a review
on the winner too, or `--category read_loop` to target one effective label.
Use `--axis model` to hold effort fixed or `--axis effort` to hold model fixed.

Each conversational DPO row contains the shared system and user `prompt`,
`tools`, the passing `chosen` and failing `rejected` histories, and binary rewards.
Cumulative requests appear once. Mask tool results and follow-up user messages
when computing the training loss. Reasoning is omitted unless you specify
`--include-reasoning`. Reviewer notes stay in the source file. Use the attempt
IDs under `metadata.chosen` and `metadata.rejected` to join them for analysis.

Run errors, incomplete histories, mismatched prompts or tool environments, and
identical assistant actions are skipped. Keep all pairs for a task in the same
training or validation split to avoid leakage. Treat the output as private
because model messages and tool results may contain workspace data.

### Run the full Neo DPO experiment

Point the loop at trusted interactive coding exports and choose a new output
directory. The loop uses the local release binaries and discovers the oMLX
Python environment, which you can override with `--mlx-python`.

```bash
python3 tools/eval/dpo_loop.py --tasks-dir ~/.ink/evals \
  --out eval_runs/neo-dpo-01 --seed 42 --holdout 0.2 \
  --efforts none low medium high --train-effort low --steps 40
```

1. The seed orders groups of identical trimmed opening prompts. The loop
   reserves 20% of groups by default, with at least one group on each side.
   All rollouts of a task stay together. Preview with `--split-only`. Reuse a
   partition with `--split eval_runs/neo-dpo-01/split.json` and a new output
   directory. Keep the same task IDs and inspect related tasks for paraphrases
   or shared solutions before training.
2. Both Neo models attempt the training tasks at every selected effort.
   Automatic collection uses graded pass/fail pairs and records them as
   unreviewed. To use human reviews instead, add `--run PATH_TO_COMPARISON`
   and `--reviews PATH_TO_REVIEWS_JSONL`. That skips collection and requires
   reviewed failures. The loop only writes training tasks to `pairs.jsonl`.
   If no eligible splits exist, training stops.
3. MLX trains one adapter at the target effort. The loop evaluates it against
   each unadapted base on the held-out tasks with matched budgets and seeds.
   `--rollouts`, `--ctx`, `--max-tokens` and `--max-turns` apply to both phases.
4. Open `report.md` for the paired results by model and effort. A gain is a
   base failure that becomes a pass. A regression is the reverse. Follow the
   links to compare traces. `summary.json` contains aggregate changes and
   `outcomes.jsonl` contains every matched task and rollout. Errors are counted
   separately and excluded from paired rates. The model-specific reports also
   show raw totals including errors. Preserve `split.json` and `commands.jsonl`
   with the adapter. Use a fresh final test set if you tune against these results.

### Coding benchmark and low-bit training

Build the 16-task Python maintenance pack and run against the installed 1-bit
Neo weights. Each task contains a buggy function and a private behavioral test.
The builder verifies both the failure and a reference repair in disposable
workspaces. The reference solutions stay outside the exported workspaces.

```bash
python3 tools/eval/coding_pack.py eval_runs/coding_v1
python3 tools/eval/dpo_loop.py --tasks-dir eval_runs/coding_v1 \
  --out eval_runs/coding_dpo_python_x100 --train-base X100 \
  --holdout 0.375 --efforts none low medium high --ctx 16384 \
  --max-tokens 1536 --max-turns 8 --max-seq-len 3072 \
  --steps 8 --grad-accum 1 --rank 4 --alpha 8
```

Use `--train-base X125` for the 1.25-bit weights, or `mlx` (the default) for
the original MLX checkpoint. Each experiment trains one adapter and tests it
on both deployment bases. Reuse `--split` to compare experiments. The Python
tasks cover small functions, not whole-repository work. Repeated effort modes
on the same held-out task are correlated.

For direct training, pass `--neo-gguf models/Inkling-2-Mini-Full-X100-k4.gguf`
to `train_mlx_lora.py`. This mode reads the GGUF and adjacent INKX0006 sidecar.
The architecture config and tokenizer come from `--mlx-model`. No MLX
checkpoint weights are loaded. MLX provides differentiation on Apple Silicon.
The loader expands the circular XOR codes into two packed sign planes, applies
column scales and a Hadamard transform to the activations, and decodes S2
attention into BF16. Only LoRA weights are optimized. Training uses more
memory than serving and does not exactly reproduce Metal inference rounding.
Use a high-memory Mac for training. The exported GGUF adapter can be used on
the Neo. Its DPO metadata records the training model and sidecar tag.

### Train a DPO adapter and compare on held-out exports

Reserve separate task packs before collecting the training pairs. Run the
trainer with the Python environment that contains oMLX and MLX:

```bash
python3 tools/eval/train_mlx_lora.py --objective dpo \
  --data training_data/neo-pairs.jsonl --out models/neo-dpo.gguf \
  --beta 0.1 --steps 40 --grad-accum 4 --max-seq-len 2048 --reasoning-effort low

python3 tools/eval/compare_neo.py --tasks-dir held-out-packs \
  --adapter models/neo-dpo.gguf --base-model X100 \
  --efforts none low --out eval_runs/neo-dpo-x100
```

DPO caches the frozen MLX base's chosen-minus-rejected log probabilities before
adding LoRA. Each update uses summed assistant log probabilities relative to
that reference. Both sides receive the same target effort. Prompt history,
follow-up users and tool observations are masked. One accumulation unit is one
pair. Identical pairs and pairs where either scored history exceeds the limit
are skipped together. Increase the limit if too many pairs are dropped.

Keep the generated `.gguf.dpo.json` beside the adapter. The comparison checks
the adapter digest and rejects training task IDs or matching first prompts
(after trimming whitespace). This cannot detect paraphrases or shared workspace
content. Warm-started adapters are excluded because prior training data is
unknown. The comparison runs the same quantization, tasks, budgets and seeds
with and without the adapter. Use `--base-model X125` in a separate output
directory to repeat on 1.25 bit. Inspect `report.md`, `summary.json` and
`traces.html` for outcomes, time, tokens and paired traces.

### Investigations and feedback

In an interactive session, try `/explore Where is the KV cache evicted? Cite paths and lines.`
The model can also call `explore` during a normal request. The child gets the question
and its own history. It can list directories, read numbered lines and search for literal
text in the workspace. Search skips hidden entries and packages, scans up to 5,000
entries or about three seconds, and reads UTF-8 files up to 2 MB. Results can be partial.

Use `--web` to enable `/research QUESTION` and model-initiated `research`. For example,
`/research Read https://example.com/ and summarize its purpose.` The research agent
can fetch public HTTPS pages and find passages in its per-investigation cache.
Set `BRAVE_SEARCH_API_KEY` before launch to also enable [Brave web search](https://api-dashboard.search.brave.com/documentation/services/web-search).
**Queries and requested URLs leave the machine.** Only enable web access for
workspaces where that is appropriate. The web agent has no workspace tools. Fetch
requires a public IPv4 hostname, default HTTPS port, final URL without redirects,
and UTF-8 content up to 1 MiB. JavaScript on the page is never executed.

Investigations run sequentially on the current server. Each targets at most 8K context
using token estimates and reported usage, with up to six tool calls and 512 generated
tokens per completion. Two children per parent request, no recursive delegation.
Only the answer or error goes back to the parent. Use `/agents` for the most recent
request, `/context` for estimated usage, and `/compact` to shorten active history when
possible. The complete message history stays in the trace.

When logging to `run.jsonl`, each parent row's `exploration_ids` points to full child
traces in `run.jsonl.agents/<id>.json`. Parent token counts exclude the child runs.
Use `/good`, `/bad`, or `/note TEXT` to annotate a recorded request. Feedback is
appended to `run.jsonl.feedback.jsonl` keyed by `request_id`, outside model context.

### Harness capabilities

- **Python is the code tool:** `ink` gives the model a sandboxed Python session and four file tools ([below](#python-code-mode-on-apple-silicon)). It needs `make ink-python` once. `--container NAME` gives it Bash inside that Apple container instead.
- **Per-turn resource meter & trajectory tracing:** reports context usage (`ctx`), KV cache reuse, turn count, and live decode `tok/s` after every tool result, and writes full JSON/JSONL traces (`--trace`, `--trace-jsonl`) with both active and unpruned transcripts for analysis and LoRA SFT/RL training.
- **Embeddable in Swift:** import `InkServer` and `InkHarness` directly from SwiftPM to embed both the server and agents in macOS apps. For the Python tool, pass the `InkPython` folder as `pythonRuntime`.

Two experimental switches:
- `--redirect-reads` enables repeat detection and replaces unchanged, successful direct reads with a goal reminder and next steps on repetition. The trace retains the actual output and marks `read_redirect`.
- `--detect-repeats` adds recovery feedback when a call or two-call sequence returns the same result again. It detects repeats after execution and does not prevent duplicate writes or shell commands.

Embedded clients can set `nodeCompatibility`, `nativeFileTools`, `redirectReads` and `detectRepeatedActions` in `InkHarnessConfiguration`.

The CLI and evaluation runner accept `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty` and `--frequency-penalty`. The default temperature is zero. Both penalties apply to generated tokens within the current completion and reset on each new turn. Embedded clients can pass `SamplingOptions` to the harness initializer.

For experimental channel-specific sampling, add `--tool-temperature 0 --reasoning-loop-temperature 1.0` to `--temperature 0.6 --top-p 0.95 --min-p 0.02`. The first setting makes tool arguments greedy. The second raises temperature for up to 32 generated tokens after an eight-token span repeats inside reasoning. Both are opt-in and require an updated ink-server. They can be used separately.

Use `--reasoning-repeat-margin 0.6` to target exact loops during reasoning. If the leading token would complete a third non-overlapping copy of an eight-token sequence within 192 tokens, ink-server lowers its logit to 0.6 below the best allowed alternative before sampling filters. The token can still be sampled. The option accepts margins in (0, 5] and is disabled by default. It works alone or with `--reasoning-loop-temperature`. The trace counter `reasoning_penalties` counts adjustments, including multiple adjustments within one loop.

For an experimental alternative, use `--reasoning-rewind` (API `reasoning_rewind: true`). On a third non-overlapping occurrence of an eight-token span within 192 reasoning tokens, Ink replays the prefix up to the second occurrence and excludes that occurrence's first token for one draw. At most one rewind runs per completion. Streaming delays up to 192 reasoning tokens so abandoned text stays private. Usage includes discarded tokens in `completion_tokens` and reports `reasoning_rewinds` and `rewound_tokens`. Rewind requires unconstrained output with no logit bias, penalties or adaptive temperature.

### Python code mode on Apple Silicon

Build with `make ink-python`. This downloads checksum-pinned [CPython 3.12.12 for WASI](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.12.12) and [Wasmtime 52.0.1](https://github.com/bytecodealliance/wasmtime/releases/tag/v52.0.1) and installs the `InkPython` directory `ink` needs beside the release executable. Distribute that directory with `ink`, outside the writable task workspace. Swift clients can pass its URL as `pythonRuntime` in `InkHarnessConfiguration`. The runtime does not require a system Python installation.

- `ink` with no choice of tools is `ink --python --native-files`. A `--system-prompt-file` works with it too.
- `ink --python --dir /path/to/task -p "…"` exposes one persistent `eval_python` tool. Use ordinary `open()`, `pathlib`, and standard library modules.
- `ink --python --native-files` adds four independent file tools.
- `--add-dir FOLDER` lets Python and the file tools read and change another folder too, by its full path. Repeat it for more folders. `--add-dir FOLDER::PATH` shows the folder under a different path. Everything else stays out of reach. In Swift, set `folders` in `InkHarnessConfiguration`.
- `--commands` (with `--python`) lets Python run Bash commands, so it replaces a Bash tool. A plain Bash command works as code (`grep -rn TODO src | head`). In Python, `bash("make test")` prints the output and returns the exit code, and `subprocess`, `os.system`, `os.popen`, `os.chmod` and `shutil.which` work. `os.chdir()` and `os.environ` carry over. A command gets 120 s unless it asks for more (at most 600). Python itself stays in its sandbox; the commands run on your Mac in Apple's sandbox. They can change only the workspace, `--add-dir` folders and temporary files, can't read keys such as `~/.ssh`, and can reach only this Mac over the network (`--commands-network` lifts that). They can read your other files. `--command-runner PROGRAM` sends each command to a program instead, as the evaluation does to reach a container.
- `ink --python-ink` selects the optional `ink` module previously preloaded by `--python`. Swift callers can set `pythonBridge: true`. The module supplies `read_file`, `list_directory`, `edit_file` and `write_file`.
- `ink --bash --container NAME --container-workdir /work` exposes one Bash tool in a running Apple container. Commands use fresh shells and require GNU timeout and Bash in the guest. The caller controls networking and mounts. There is no host Bash fallback.

Python starts lazily on the first tool call. Imports, variables, functions and open handles persist across calls and user messages in one harness. A script can read a file once and reuse the parsed data in later turns.

```python
# First call
from pathlib import Path
import csv
rows = list(csv.DictReader(Path("records.csv").read_text().splitlines()))
print(rows[:2])
```

```python
# Later call
names = sorted(row["product"] for row in rows if row["aisle"] == "2")
Path("selected.txt").write_text("\n".join(names))
print(names)
```

An ordinary Python exception preserves prior changes to the namespace. A timeout, process failure, `/reset` or harness reset discards the interpreter. Files on disk survive. Each session has a disposable standard library directory and a 256 MiB linear memory limit. Each call has a wall-clock timeout and bounded combined output. The guest can modify the workspace. Use a dedicated task folder. No host shell, network or package installation is provided by the Python profile.

### Evaluation & Harness Optimization (`tools/eval`)

A unified benchmark, trace-analysis, and LoRA training-export suite for `InkHarness` lives in [`tools/eval`](tools/eval/README.md):

- **Coding (`--suite swebench`):** SWE-bench Verified running inside **Apple's native `container` microVMs** (no Docker/Podman), with `/testbed` Virtiofs-synced while the agent's Bash commands run inside the Linux VM.
- **OpenClaw-style Automation (`--suite automation`):** built-in 6-task deterministic messy-workspace pack plus direct support for external PinchBench/ShellBench Markdown+YAML suites (`--tasks-dir`).
- **Analysis & LoRA export:** [`analyze_traces.py`](tools/eval/analyze_traces.py) (failure taxonomy, turn inspection, A/B run diffs) and [`export_training.py`](tools/eval/export_training.py) (SFT, GRPO, and DPO JSONL for Google Colab or local Apple Silicon LoRA training).

See [`tools/eval/README.md`](tools/eval/README.md) for Apple `container` installation, recommended M5 Max server configs, and full usage.

## Engine Utility (`ink-tool`)

```bash
ink-tool info MODEL.gguf
ink-tool eval MODEL.gguf --tokens 371,150396,152354              # top-5 log-probs per position
ink-tool generate MODEL.gguf --tokens 1,2,3 --n 200              # greedy generation
ink-tool generate MODEL.gguf --tokens 1,2,3 --n 200 --suffix                       # draft-model-free Suffix Tree speculation
ink-tool generate MODEL.gguf --tokens 1,2,3 --n 200 --spec 7 --dspark DSPARK.gguf  # hybrid Suffix + DSpark, same output
ink-tool generate MODEL.gguf --tokens 1,2,3 --n 200 --lora ADAPTER.gguf            # dynamic Q8-t32 LoRA adapter
ink-tool index MODEL.gguf /path/to/workspace --out suffix.inks                     # pre-seed Suffix Tree from a codebase
ink-tool generate MODEL.gguf --tokens 1,2,3 --n 0 --save-cache prefix.inkkv        # save persistent KV/prefix cache
ink-tool generate MODEL.gguf --tokens 1,2,3,4,5 --n 200 --load-cache prefix.inkkv  # resume from cached prefix
ink-tool bench MODEL.gguf --n 64 --fill 4000                     # decode speed at a given context
ink-tool bench MODEL.gguf --batch 8 --n 64                       # batched verify pass
ink-tool kernels MODEL.gguf                                      # per-kernel bandwidth
INK_PROFILE=1 ink-tool bench MODEL.gguf --n 16                   # per-kernel GPU time
```

Environment variables:

| Variable | Effect |
|---|---|
| `INK_KV=q8\|q4\|f16\|f32` | KV-cache format (default `q8`, ~18 KB/tok; `q4` is ~10 KB/tok and faster at long context) |
| `INK_PF=exact\|fast\|f32` | Prefill precision (default auto-selects exact `f32` on M1–M4 and hi/lo tensor `exact` on M5+; `fast` is faster on M5+ with slightly lower accuracy) |
| `INK_RAM_MB=N` | Keep ink within about N MiB: pin the hottest layers and stream the other experts from the SSD. In the server a drafter counts toward this once the total passes half of physical memory |
| `INK_CACHE_MB=N` | Set the expert cache size directly |
| `INK_CACHE_POLICY=blend32` | [Experimental streaming eviction](docs/CACHE_ADAPTER.md) using two decayed access counts. Keeps all selected experts. Default remains ARC. |
| `INK_TAIL_SKIP=adaptive` | [Experimental adaptive gate](docs/DEPTH_GATE.md) for streamed top-eight decode. May skip cold ranks seven and eight. Can change outputs. Combine with `INK_CACHE_POLICY=blend32` for both policies. |
| `INK_DENSE=q8\|q6\|q4\|off` | Force dense attention precision (repacks on the fly in RAM in ~0.2–0.3 s if no matching `.inkx` exists) |
| `INK_AUTO_PACK=1` | Automatically build & cache `MODEL.gguf.inkx` (~0.8 s) on first open if missing or mismatched |
| `INK_NO_SIDECAR=1` | Ignore any adjacent `.inkx` repacked sidecar and read directly from the `.gguf` |
| `INK_NO_MTL4=1` | Disable Metal 4 native command encoding (`MTL4CommandQueue`) and fall back to legacy `MTLCommandBuffer` |
| `INK_NO_LM_SHORTLIST=1` | Disable the lazy 2-bit shortlist `lm_head` screen on greedy decode & `ink-server` (force full 380–492 MB `lm_head`) |
| `INK_KV_SPARSE=K` | Optional Quest-style block-sparse global KV skipping: attend sink + top-`K` 64-key interior blocks + recent 1,024 tokens (`0` = exact dense; e.g. `32` or `64` gives `+5–7 tok/s` at 32K) |
| `INK_NO_PF_RP=1` | Disable repacked `iq2_unit4` `IQ2_XXS` prefill kernel and read raw GGUF blocks |
| `INK_NO_SUFFIX=1` | Disable hash-indexed Suffix Tree drafting and fall back to legacy 4-gram prompt lookup |
| `INK_NO_TREE=1` | Disable Adaptive Tree DSpark and use linear chain drafting |
| `INK_PROFILE=1` | Per-kernel timing |

`ink-tool pack MODEL.gguf [--dense q8|q6|q4]` (or `ink_pack_sidecar_ex` / `--auto-pack` / `ink_model_open_ex` in the C library) writes a kernel-order repacked `.inkx` sidecar (`MODEL.gguf.inkx`, ~0.8 s parallelized, auto-loaded via zero-copy `mmap`) without modifying the `.gguf`. You can also pass `--dense q6` or `--dense q4` directly to `ink-tool` or `ink-server` without creating a sidecar file — dense attention weights are repacked on the fly in RAM in ~0.2–0.3 s.

## Server

```bash
ink-server                      # picks the model and settings for this Mac's chip and memory (--setup 8gb|16gb|32gb to try another)
ink-server MODEL.gguf --port 8080 --ctx 32768 --slots 8 --suffix --seed-dir . \
           --lora harness=ADAPTER.gguf
ink-server SMALL.gguf --helper LARGER.gguf    # two compressions of one model; ink asks for the larger one when it is stuck
```

`ink-server` serves an OpenAI-compatible API on `127.0.0.1` (`--host` to change it). It has no authentication or TLS and is meant for local use; clients that insist on an API key can send any value:

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | Chat, streaming or not. Thinking comes back as `reasoning_content`; tool calls as `tool_calls`. Supports per-request `"lora"` and `"lora_scale"` |
| `POST /v1/completions` | Raw completion of a string (control tokens like `<\|end_message\|>` are parsed) or a token-ID array |
| `GET /v1/models`, `GET /health` | Lists base model, loaded LoRA adapters, speculative status, and KV cache stats |
| `POST /v1/suffix/seed`, `GET /v1/suffix/stats` | Seed the live Suffix Tree from workspace files/directories or raw text and inspect corpus occupancy |
| `POST /tokenize`, `/detokenize`, `/apply-template` | Debugging, in llama-server's request format |

- **Dynamic `Q8 t32` LoRA adapters (`--lora [NAME=]LORA.gguf`):** supports dense attention (`q, k, v, rel, gate, sink, k_conv_proj, v_conv_proj, output`) and MoE experts (`gate, up, gate_up, down`), repacked on load to `q8_step4` (`A`) + 32-row SIMD-transposed `q8_b32` (`B`) — **3.0× faster than FP16 on dense** (`104.0 tok/s` GPU for `r=32`, 19.8 MB, 0.00s load) and **6.8× faster on MoE** (`87.8 tok/s` GPU for full dense+MoE `r=32` across all 128 experts), with zero overhead when detached. Convert Hugging Face PEFT adapters (`adapter_model.safetensors` + `adapter_config.json`) via `python3 tools/convert_lora.py ADAPTER_DIR -o adapter.gguf`. Multiple adapters can be loaded simultaneously and selected per request (`"lora": "name"` or `"model": "name"`); KV cache slots and cross-slot checkpoints are tagged per `(lora, scale)` so mixed base + multi-LoRA requests batch safely in the same GPU pass.
- **Multi-slot speculative decoding (`N >= 2`):** when 2–15 slots decode concurrently with `--suffix`, `ink_forward_batch` verifies variable-length suffix drafts across all active slots in a single shared GPU pass (using the 2-bit shortlist `lm_head` up to `L = 16`), reaching **234 tok/s aggregate at 4 slots (+45%)** and **213 tok/s aggregate at 8 slots** with 100% character-for-character exactness.

- The tokenizer (byte-level BPE with the o200k pre-tokenizer, read from the GGUF) matches llama.cpp's on every sample tested. The chat template is Inkling 2's, rendered in C, and matches llama-server's `/apply-template`. Text in messages is never parsed for control tokens.
- Sampling: `temperature` (0 = greedy, identical to `ink-tool generate`), `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `stop`, `max_tokens`.
- `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or 0–0.99; also accepted in `chat_template_kwargs`) sets the template's thinking effort. The default is 0.9, or `--reasoning-effort`.
- **Concurrent continuous batching (`--slots N`, default 4, max 16):** multiple simultaneous requests (e.g., coding agents spawning parallel subagents) are batched in a single GPU pass via `ink_decode_batch`, amortizing model weight reads across all active streams (up to **199 tok/s aggregate** on M5 Max `IQ2_M` / **157 tok/s** on `Q4_K` at 8 concurrent streams, and **104 tok/s aggregate** at 4 streams inside `INK_RAM_MB=6144`). Extra slots are allocated lazily on demand, so single-user workloads pay zero extra RAM. Prefills interleave in 512-token chunks while other slots decode, and extra requests queue cleanly when all slots are busy.
- **Prefix & cross-slot GPU caching:** prompt prefixes are reused through engine checkpoints — one at the end of each prompt and one at the start of its last message (on a first turn, the end of the system prompt). A follow-up turn, regenerate, or new question on the same system prompt restores in ~1–2 ms on the same slot, or clones GPU-to-GPU in ~4 ms across slots so parallel subagents sharing a system prompt skip redundant prefill even while another slot is actively decoding. `--checkpoints N` keeps N per slot in memory (default 4).
- With `--cache-dir DIR`, before a request leaves the current conversation, its checkpoints (512+ tokens beyond the shared part, `--cache-min-tokens`) are saved there as `.inkkv` files, and later requests load the longest one that prefixes their prompt (10–50 ms). When `--suffix` / `--spec` is active, the 256K cross-request suffix corpus is also atomically persisted to `DIR/suffix.inks` and restored automatically at startup. The directory is indexed at startup, so both caches survive restarts; `--cache-max-gb` (default 20) bounds `.inkkv` disk usage. Conversations are dropped before saved system prompts, least recently used first, unless system prompts fill half the limit. Replacing the GGUF or its `.inkx` sidecar retires the files saved with the old one. Cached and uncached runs give identical greedy output.
- **Speculative decoding & long-context sparse KV:** pass `--suffix` (or `--spec K`, up to 15) for zero-RAM hash-indexed Suffix Tree speculation with a rolling 256K-token cross-request server corpus (up to **144 tok/s** decode on follow-up code refactors with 0 MB drafter weights), or pass `--dspark DSPARK.gguf` (defaults to `--spec 7`) for hybrid Suffix Tree + Adaptive Tree DSpark (up to **167 tok/s**). Greedy unconstrained requests automatically use the 2-bit shortlist `lm_head` in both single-slot and concurrent `--slots` modes with 100% exact argmax. Pass `--kv-sparse K` (e.g. `32` or `64`, default `0` = exact dense) for Quest-style block-sparse global KV skipping at long context (`16K–64K`, up to **104.2 tok/s** at 32K). Uses exact lossless rejection sampling, so greedy output is identical to plain decoding and stochastic sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `logit_bias`) preserves the exact target distribution. Automatically runs speculative drafting whenever 1 request is active, switches seamlessly to `ink_decode_batch` while 2+ requests decode together, and switches back as soon as only 1 stream remains. Works alongside both in-memory checkpoints and `--cache-dir` disk caches (`-ds.inkkv`).
- **Structured JSON outputs (`response_format`):** supports `{"type": "json_object"}` and `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}, "strict": true}}` on both `/v1/chat/completions` and `/v1/completions` (streaming or non-streaming). Compiled to a byte-level CFG supporting nested `object`s (`properties`, `required`, `additionalProperties`), `array`s (`items`, `prefixItems`, `minItems`, `maxItems`), `string`s (`minLength`, `maxLength`, `pattern` regexes, `format` `date`/`time`/`date-time`/`uuid`/`email`/`ipv4`/`uri`), `integer`, `number`, `boolean`, `null`, union `type` arrays, `enum`, `const`, `anyOf`/`oneOf`, `allOf`, and recursive `$defs`/`$ref`. Reasoning-aware for Inkling 2: allows unconstrained `reasoning_content` when `reasoning_effort > 0` before constraining `<|content_text|>` to valid JSON, and skips thinking straight to JSON when `reasoning_effort: "none"`. Works seamlessly alongside DSpark speculative decoding (up to **187 tok/s** schema-constrained JSON on M5 Max) and concurrent `--slots` batching (multiple different schemas in flight at once).
- No images and no `n > 1` yet.

## Correctness

[`tools/reference`](tools/reference) has an FP32 NumPy forward pass of the whole model and of the DSpark drafter, plus scripts that compare ink against it and against a running `llama-server`. These checks back up every optimization:

- Decode and SSD-streamed decode are bitwise identical. So are batched passes of up to 5 tokens, or 3 on an M5. Longer ones use faster kernels that round differently, except with `s2` dense weights. `INK_NO_TARGET_TF=1` turns off those of the M5.
- For models with 1 to 2-bit experts, `tools/reference/u26_ref.py` is the reference, see [docs/NEO_FULL_MODEL.md](docs/NEO_FULL_MODEL.md#checked-against-a-numpy-reference).
- Prefill matches decode to about 5e-5.
- Speculative decoding produces exactly the same tokens as plain greedy decoding wherever batched passes are bitwise identical.

```bash
python tools/reference/compare_ink.py MODEL.gguf --tokens 1,2,3 --gguf-py PATH/TO/llama.cpp/gguf-py
```

[docs/INKLING.md](docs/INKLING.md) is the engine's working spec: the forward pass, the GGUF tensor map, the kernel set, and the optimization log with measurements and dead ends.

## Roadmap

- Testing on M1 through M3 (M4 and M5 verified)
- Harness adapter training recipes for `InkHarness`

## Contributing

Numbers from other machines are the most useful thing right now. Run `ink bench` and `ink generate` as in [docs/PERFORMANCE.md](docs/PERFORMANCE.md) and open an issue or PR with the results. For kernel changes, include before-and-after numbers and a reference check showing identical output, or the measured difference.

## Credits

- [antirez/ds4](https://github.com/antirez/ds4), for the shape of the project
- [atomic-engine](https://github.com/AtomicBot-ai/atomic-engine) and llama.cpp: the Inkling graph and the baseline benchmarks
- oMLX's Inkling 2 implementation (Apache-2.0), a reference for the architecture
- Thinking Machines, for Inkling 2 Mini and its DSpark drafter (Apache-2.0)
- [AtomicChat](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF), for the GGUF quantizations (Apache-2.0)

## License

MIT. See [LICENSE](LICENSE).

## Parked research

[Archive and restoration notes](research/parked/README.md) cover the Glimmer experiments and the unrolled dense Inkling prototype.
