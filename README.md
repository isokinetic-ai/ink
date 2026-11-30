# ink

ink is an inference engine for one model, [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), on Apple Silicon. Inkling 2 Mini is a 26B-parameter looped mixture-of-experts model with about 3.4B active parameters per token. ink is C and Objective-C++ with hand-written Metal kernels, reads GGUF files directly, and has no dependency on llama.cpp or GGML. Any other model is rejected when it's opened.

It takes its approach from antirez's [DwarfStar (ds4)](https://github.com/antirez/ds4): build an engine for one model and tune every kernel for it.

On an M5 Max it decodes at about 100 tokens/s from the 8.7 GB IQ2_M GGUF. That's about 2.4× atomic-engine (llama.cpp) on the same file. It can also run in about 6 GB of RAM by streaming experts from the SSD. See [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

**Status: early and experimental.** ink has only been tested on an M5 Max. The `ink` CLI takes token IDs and decodes greedily; `ink-server` takes text through an OpenAI-compatible API, with sampling and streaming.

## Requirements

- macOS 26 (Metal 4) on Apple Silicon
- Xcode 26 or the matching Swift toolchain
- One of the Inkling 2 Mini GGUFs from [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF):
  - `Inkling-2-Mini-AD-IQ2_M.gguf` (8.7 GB)
  - `Inkling-2-Mini-AD-Q4_K.gguf` (16.5 GB)
  - optionally `dspark-Inkling-2-Mini-Q8_0.gguf`, the DSpark speculative drafter (0.5 GB)

## Build

```bash
make            # or: swift build -c release --product ink (and --product ink-server)
```

The binaries are `.build/release/ink` and `.build/release/ink-server`. The `Ink` library product can also be used from other SwiftPM packages, through the C API in [`Sources/Ink/include/ink.h`](Sources/Ink/include/ink.h).

## Use

```bash
ink info MODEL.gguf
ink eval MODEL.gguf --tokens 371,150396,152354              # top-5 log-probs per position
ink generate MODEL.gguf --tokens 1,2,3 --n 200              # greedy generation
ink generate MODEL.gguf --tokens 1,2,3 --n 200 --spec 7 --dspark DSPARK.gguf   # speculative, same output
ink bench MODEL.gguf --n 64 --fill 4000                     # decode speed at a given context
ink bench MODEL.gguf --batch 8 --n 64                       # batched verify pass
ink kernels MODEL.gguf                                      # per-kernel bandwidth
INK_PROFILE=1 ink bench MODEL.gguf --n 16                   # per-kernel GPU time
```

Environment variables:

| Variable | Effect |
|---|---|
| `INK_KV=q8\|f16\|f32` | KV-cache format (default `q8`, about 18 KB per token of context) |
| `INK_PF=exact\|fast\|f32` | Prefill precision. `fast` is about 2× faster with slightly lower accuracy |
| `INK_RAM_MB=N` | Keep ink within about N MiB: pin the hottest layers and stream the other experts from the SSD |
| `INK_CACHE_MB=N` | Set the expert cache size directly |
| `INK_PROFILE=1` | Per-kernel timing |

`ink pack MODEL.gguf` writes an optional 16 KB-aligned `.inkx` sidecar for streaming. Streaming straight from the GGUF is nearly as fast.

## Server

```bash
ink-server MODEL.gguf --port 8080 --ctx 32768
```

`ink-server` serves an OpenAI-compatible API on `127.0.0.1` (`--host` to change it, `--api-key KEY` or `INK_API_KEY` to require a bearer token):

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | Chat, streaming or not. Thinking comes back as `reasoning_content`; tool calls as `tool_calls` |
| `POST /v1/completions` | Raw completion of a string (control tokens like `<\|end_message\|>` are parsed) or a token-ID array |
| `GET /v1/models`, `GET /health` | |
| `POST /tokenize`, `/detokenize`, `/apply-template` | Debugging, in llama-server's request format |

- The tokenizer (byte-level BPE with the o200k pre-tokenizer, read from the GGUF) matches llama.cpp's on every sample tested. The chat template is Inkling 2's, rendered in C, and matches llama-server's `/apply-template`. Text in messages is never parsed for control tokens.
- Sampling: `temperature` (0 = greedy, identical to `ink generate`), `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `stop`, `max_tokens`.
- `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or 0–0.99; also accepted in `chat_template_kwargs`) sets the template's thinking effort. The default is 0.9, or `--reasoning-effort`.
- Requests are served one at a time. When a prompt extends exactly the tokens already in the session (the usual case for a multi-turn chat whose client sends back `reasoning_content`), only the new tokens are prefilled.
- No images, no `n > 1`, no `response_format` or other constrained decoding, and no speculative decoding yet.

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

- Speculative decoding (DSpark / prompt lookup) in `ink-server`
- Reusing the KV cache for any shared prompt prefix, not only exact extensions
- A persistent prefix/KV cache, which makes long contexts practical (prefilling 256K takes about 13 minutes)
- A Q8 KV cache for the DSpark drafter (it uses FP32 today, an extra 8 KB per token)
- Testing on M1 through M4
- Constrained decoding and LoRA adapters

## Contributing

Numbers from other machines are the most useful thing right now. Run `ink bench` and `ink generate` as in [docs/PERFORMANCE.md](docs/PERFORMANCE.md) and open an issue or PR with the results. For kernel changes, include before-and-after numbers and a reference check showing identical output, or the measured difference.

## Credits

- [antirez/ds4](https://github.com/antirez/ds4), for the shape of the project
- [atomic-engine](https://github.com/AtomicBot-ai/atomic-engine) and llama.cpp: the Inkling graph, the GGUF quantizations and the baseline benchmarks
- oMLX's Inkling 2 implementation (Apache-2.0), a reference for the architecture
- Thinking Machines, for Inkling 2 Mini (Apache-2.0)

## License

MIT. See [LICENSE](LICENSE).
