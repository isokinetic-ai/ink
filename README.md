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
- `.build/release/ink` — minimalist FreeHand + JavaScriptCore Code Mode agent harness (interactive REPL or `-p "..."`)
- `.build/release/ink-server` — OpenAI-compatible HTTP server (continuous batching, multi-slot `--suffix`, dynamic LoRA)
- `.build/release/ink-tool` — low-level model & engine utility (`info`, `pack`, `index`, `eval`, `bench`, `kernels`, `generate`, `draft`)

All three components are also exposed as zero-dependency SwiftPM library products (`Ink`, `InkServer`, `InkHarness`) so macOS applications can embed the inference engine (via [`Sources/Ink/include/ink.h`](Sources/Ink/include/ink.h)), the OpenAI HTTP server (`InkServer`), or the JavaScriptCore Code Mode agent harness (`InkHarness`).

## Harness (`ink` & `InkHarness`)

A minimalist agent harness inspired by [Microsoft FreeHand](https://github.com/microsoft/FreeHand) and Code Mode (Pi / Claude / Cloudflare), built in Swift on macOS `JavaScriptCore`:

```bash
# Connect 1..16 `ink` harnesses in parallel to a shared ink-server:
ink --server http://127.0.0.1:8080 --dir /path/to/repo --lora harness -p "Find all LoRA entry points"

# Compact file-tool instructions for Neo (same server and sandbox):
ink --neo --server http://127.0.0.1:8080 --dir /path/to/repo -p "Summarize Package.swift"

# Or run single-process with an embedded InkServer on an ephemeral port:
ink --model MODEL.gguf --dir /path/to/repo -p "Summarize Package.swift"

# Interactive REPL in the current directory:
ink --server http://127.0.0.1:8080
```

- **Minimalist ~200-word prompt + single `eval_js` tool:** executes JavaScript in a persistent, locked-down `JavaScriptCore` VM with zero ambient host access (with persistent `state` across turns and automatic expression return evaluation).
- **Capability-injected globals:** workspace-jailed `fs` (`read`, `write`, `edit`, `list`, `stat`, `remove`), `search` (`glob`, `grep`), self-managed `transcript` (`list`, `get`, `replace`, `prune`), live `suffix` (`seed`, `stats`), optional opt-in `sh` (`--allow-exec`, locally or inside an Apple Containerization Linux microVM via `--container NAME`), and host-app custom capabilities via `InkCapability`.
- **Per-turn resource meter & trajectory tracing:** reports context usage (`ctx`), KV cache reuse, turn count, and live decode `tok/s` after every tool result, and writes full JSON/JSONL traces (`--trace`, `--trace-jsonl`) with both active and unpruned transcripts for analysis and LoRA SFT/RL training.
- **Embeddable in Swift:** import `InkServer` and `InkHarness` directly from SwiftPM to embed both the server and custom-capability Code Mode agents in macOS apps.

The opt-in `--neo` profile gives the model short examples of reading, editing,
and writing workspace files. It only changes the instructions. It does not
select a model, load an adapter, enable shell access, or change the sandbox.
Use the default prompt for tasks requiring shell or custom capability instructions.
Embedded apps can set `systemPromptOverride: InkHarnessConfiguration.neoFilePrompt`.

Four experimental switches work independently with `--neo` or the default prompt.

- `--node-compat` adds a small UTF-8 file and path API inside JavaScriptCore. It accepts `require("fs")`, `require("path")`, `require("fs/promises")`, their `node:` forms, `global` and a virtual `process.cwd()`. It does not start Node or load packages. Host processes, environment variables and network APIs remain unavailable through this layer.
- `--native-files` exposes `read_file`, `list_directory`, `edit_file` and `write_file` alongside `eval_js`. They use the existing workspace sandbox. Edits require one exact match.
- `--redirect-reads` enables repeat detection and replaces unchanged, successful direct reads with a goal reminder and next steps on repetition. The trace retains the actual output and marks `read_redirect`. Works with or without `--node-compat`.
- `--detect-repeats` adds recovery feedback when a call or two-call sequence returns the same result again. It detects repeats after execution and does not prevent duplicate writes or shell commands.

Embedded clients can set `nodeCompatibility`, `nativeFileTools`, `redirectReads` and `detectRepeatedActions` in `InkHarnessConfiguration`.

The CLI and evaluation runner accept `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty` and `--frequency-penalty`. The default temperature is zero. Both penalties apply to generated tokens within the current completion and reset on each new turn. Embedded clients can pass `SamplingOptions` to the harness initializer.

For experimental channel-specific sampling, add `--tool-temperature 0 --reasoning-loop-temperature 1.0` to `--temperature 0.6 --top-p 0.95 --min-p 0.02`. The first setting makes tool arguments greedy. The second raises temperature for up to 32 generated tokens after an eight-token span repeats inside reasoning. Both are opt-in and require an updated ink-server. They can be used separately.

Use `--reasoning-repeat-margin 0.6` to target exact loops during reasoning. If the leading token would complete a third non-overlapping copy of an eight-token sequence within 192 tokens, ink-server lowers its logit to 0.6 below the best allowed alternative before sampling filters. The token can still be sampled. The option accepts margins in (0, 5] and is disabled by default. It works alone or with `--reasoning-loop-temperature`. The trace counter `reasoning_penalties` counts adjustments, including multiple adjustments within one loop.

For an experimental alternative, use `--reasoning-rewind` (API `reasoning_rewind: true`). On a third non-overlapping occurrence of an eight-token span within 192 reasoning tokens, Ink replays the prefix up to the second occurrence and excludes that occurrence's first token for one draw. At most one rewind runs per completion. Streaming delays up to 192 reasoning tokens so abandoned text stays private. Usage includes discarded tokens in `completion_tokens` and reports `reasoning_rewinds` and `rewound_tokens`. Rewind requires unconstrained output with no logit bias, penalties or adaptive temperature.

### Python code mode on Apple Silicon

Build with `make ink-python`. This downloads checksum-pinned [CPython 3.12.12 for WASI](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.12.12) and [Wasmtime 52.0.1](https://github.com/bytecodealliance/wasmtime/releases/tag/v52.0.1) and installs an optional `InkPython` directory beside the release executable. Distribute that directory with `ink`, outside the writable task workspace. Swift clients can pass its URL as `pythonRuntime` in `InkHarnessConfiguration`. The runtime does not require a system Python installation.

- `ink --python --dir /path/to/task -p "…"` exposes one persistent `eval_python` tool. Use ordinary `open()`, `pathlib`, and standard library modules.
- `ink --python --native-files` adds four independent file tools.
- `--add-dir FOLDER` lets Python and the file tools read and change another folder too, by its full path. Repeat it for more folders. `--add-dir FOLDER::PATH` shows the folder under a different path. Everything else stays out of reach. In Swift, set `folders` in `InkHarnessConfiguration`.
- `--commands` (with `--python`) lets Python run Bash commands, so it replaces a Bash tool. A plain Bash command works as code (`grep -rn TODO src | head`). In Python, `bash("make test")` prints the output and returns the exit code, and `subprocess`, `os.system`, `os.popen`, `os.chmod` and `shutil.which` work. `os.chdir()` and `os.environ` carry over. A command gets 120 s unless it asks for more (at most 600). Python itself stays in its sandbox; the commands run on your Mac in Apple's sandbox. They can change only the workspace, `--add-dir` folders and temporary files, can't read keys such as `~/.ssh`, and can reach only this Mac over the network (`--commands-network` lifts that). They can read your other files. `--command-runner PROGRAM` sends each command to a program instead, as the evaluation does to reach a container.
- `ink --python-ink` selects the optional `ink` module previously preloaded by `--python`. Swift callers can set `pythonBridge: true`. The module supplies `read_file`, `list_directory`, `edit_file` and `write_file`.
- `ink --bash --container NAME --container-workdir /work` exposes one Bash tool in a running Apple container. Commands use fresh shells and require GNU timeout and Bash in the guest. The caller controls networking and mounts. There is no host Bash fallback.
- Without a profile flag, Ink retains its JavaScriptCore behavior.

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

- **Coding (`--suite swebench`):** SWE-bench Verified running inside **Apple's native `container` microVMs** (no Docker/Podman), with `/testbed` Virtiofs-synced so `InkHarness` stays native in macOS `JavaScriptCore` while `sh.run` executes inside the Linux VM.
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
- With `--cache-dir DIR`, before a request leaves the current conversation, its checkpoints (512+ tokens beyond the shared part, `--cache-min-tokens`) are saved there as `.inkkv` files, and later requests load the longest one that prefixes their prompt (10–50 ms). When `--suffix` / `--spec` is active, the 256K cross-request suffix corpus is also atomically persisted to `DIR/suffix.inks` and restored automatically at startup. The directory is indexed at startup, so both caches survive restarts; `--cache-max-gb` (default 20) bounds `.inkkv` disk usage, least recently used first. Cached and uncached runs give identical greedy output.
- **Speculative decoding & long-context sparse KV:** pass `--suffix` (or `--spec K`, up to 15) for zero-RAM hash-indexed Suffix Tree speculation with a rolling 256K-token cross-request server corpus (up to **144 tok/s** decode on follow-up code refactors with 0 MB drafter weights), or pass `--dspark DSPARK.gguf` (defaults to `--spec 7`) for hybrid Suffix Tree + Adaptive Tree DSpark (up to **167 tok/s**). Greedy unconstrained requests automatically use the 2-bit shortlist `lm_head` in both single-slot and concurrent `--slots` modes with 100% exact argmax. Pass `--kv-sparse K` (e.g. `32` or `64`, default `0` = exact dense) for Quest-style block-sparse global KV skipping at long context (`16K–64K`, up to **104.2 tok/s** at 32K). Uses exact lossless rejection sampling, so greedy output is identical to plain decoding and stochastic sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `logit_bias`) preserves the exact target distribution. Automatically runs speculative drafting whenever 1 request is active, switches seamlessly to `ink_decode_batch` while 2+ requests decode together, and switches back as soon as only 1 stream remains. Works alongside both in-memory checkpoints and `--cache-dir` disk caches (`-ds.inkkv`).
- **Structured JSON outputs (`response_format`):** supports `{"type": "json_object"}` and `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}, "strict": true}}` on both `/v1/chat/completions` and `/v1/completions` (streaming or non-streaming). Compiled to a byte-level CFG supporting nested `object`s (`properties`, `required`, `additionalProperties`), `array`s (`items`, `prefixItems`, `minItems`, `maxItems`), `string`s (`minLength`, `maxLength`, `pattern` regexes, `format` `date`/`time`/`date-time`/`uuid`/`email`/`ipv4`/`uri`), `integer`, `number`, `boolean`, `null`, union `type` arrays, `enum`, `const`, `anyOf`/`oneOf`, `allOf`, and recursive `$defs`/`$ref`. Reasoning-aware for Inkling 2: allows unconstrained `reasoning_content` when `reasoning_effort > 0` before constraining `<|content_text|>` to valid JSON, and skips thinking straight to JSON when `reasoning_effort: "none"`. Works seamlessly alongside DSpark speculative decoding (up to **187 tok/s** schema-constrained JSON on M5 Max) and concurrent `--slots` batching (multiple different schemas in flight at once).
- No images and no `n > 1` yet.

## Correctness

[`tools/reference`](tools/reference) has an FP32 NumPy forward pass of the whole model and of the DSpark drafter, plus scripts that compare ink against it and against a running `llama-server`. These checks back up every optimization:

- Decode, the batched forward pass and SSD-streamed decode are bitwise identical to each other.
- Prefill matches decode to about 5e-5.
- Speculative decoding produces exactly the same tokens as plain greedy decoding.

```bash
python tools/reference/compare_ink.py MODEL.gguf --tokens 1,2,3 --gguf-py PATH/TO/llama.cpp/gguf-py
```

[docs/INKLING.md](docs/INKLING.md) is the engine's working spec: the forward pass, the GGUF tensor map, the kernel set, and the optimization log with measurements and dead ends.

## Roadmap

- Testing on M1 through M3 (M4 and M5 verified)
- Harness adapter training recipes for `InkHarness` Code Mode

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
