# Compact native baseline, December 28

The target is task quality close to the 16 GB Q4 model with about 2 GB of working memory. Compare both prompt and reply throughput. [Research protocol](NEO_CARVE_PLAN.md).

## Model and defaults

The local full k4 GGUF and early predictor matched the Neo. Repacking with recheck S2 reproduced its INKX0006 byte for byte. The former local INKX0003 is backed up. The builder now uses trained S2. The compact server requests S2 explicitly and rejects old streaming packs. Format checks alone cannot distinguish two S2 checkpoints. Check SHA-256 before comparisons.

| File | SHA-256 |
|---|---|
| GGUF | `36b3c8fd4fcf1864323922df4ea3a7272de1c468dce85cb5971f46e154bf76df` |
| INKX | `4601798e61cfc8b6333f6d74914ecb3c1ae521267695682f1f472f6912202d49` |
| INKR | `ac4fbf8b1606743ff451d337f8df2dc4b02d5d0e8d9bf80d172d1e7540e0b1ec` |

The CLI uses a 1,408 MiB engine budget, one slot, context 8192, ARC, early reads with the existing 0.5 floor and no resident substitution. A local 16-combination screen crossed eviction, early reads, suffix drafting and stall substitution on two development prompts. A second screen at 1,536 MiB showed suffix drafting improved both exact decode runs. A 0.1 stall budget with early reads changed one of two replies. Keep exact routing until task scores justify substitution. This screen cannot establish a global optimum.

## Paired M5 Max results

Each row aggregates wall time for the same real agent prefixes with up to 64 new tokens, greedy suffix decoding, no persistent expert profile and a fresh process per run. Alternate the order by prompt. Prefill includes generation setup through the first prediction. Decode counts subsequent emitted tokens. Model open is excluded from phase times. Peak is the maximum macOS time -l peak memory footprint in decimal GB. This accounting can omit file-backed resident pages. Do not compare it directly to the weight size of the mmap Q4 model. Read amounts are average engine-reported MB per request including early reads, without a claim about device traffic.

| Prompts | Schedule | Prefill tok/s | Decode tok/s | Peak GB | Read MB | Total seconds |
|---|---|---:|---:|---:|---:|---:|
| 4 × 1,162–1,196 | Fixed 512 | 1,046 | 54.4 | 1.874 | 29,295 | 7.85 |
| Same | Automatic | 1,462 | 51.8 | 1.885 | 15,258 | 6.73 |
| 3,145 and 6,442 | Fixed 512 | 1,012 | 55.6 | 1.913 | 102,875 | 11.75 |
| Same | Automatic | 1,147 | 54.9 | 1.901 | 48,235 | 10.65 |

The engine borrows cache space for wider streamed prefill, then restores the original allocation for decode. Fewer scans more than offset slower decode for these short replies. All six output sequences matched their fixed-width partners. Longer replies and repeated turns could reverse the latency result. The long prompts reuse two short-prompt sessions. Treat these as development measurements.

On a separate three-prompt screen the 1,408 and 1,152 MiB configurations reproduced the larger-cache S2 outputs. All three Q4 replies differed from S2. Exact token agreement is only a regression check. No task-quality equivalence or successful healing has been established.

## A18 Pro smoke test

The Neo retains its ANE prefill width and borrows up to 224 MiB of cache through 2,048 tokens or 320 MiB above that. The longer reserve is an unverified estimate. With the same 1,162-token prefix, plain decode and 64 generated tokens, the old and new runs produced identical tokens.

| Schedule | Peak GB | Prefill tok/s | Decode tok/s | Total seconds |
|---|---:|---:|---:|---:|
| Fixed cache | 2.146 | 173.5 | 10.24 | 12.85 |
| Temporary reduction | 1.910 | 134.6 | 5.89 | 19.33 |

The peak dropped by 236 MB. Both rates fell. Separate kernel experiments were running intermittently on this machine, so there is no isolated estimate of the speed cost. GPU decode was about 32 tok/s on both trials. Wait time matters. A fixed-cache suffix trial reached only 5.52 wall tok/s. The revised suffix trial was aborted due to overlap. The compact CLI provisionally uses plain decode on A18 Pro and suffix drafting on M5. Repeat both on a quiet Neo before drawing a sustained speed conclusion. The new tool ran from a temporary path. The installed Neo server was left untouched.

## Reproduction

Use Python 3.11 with NumPy and the local development archive. The harness records token IDs and logs in ignored run directories. Keep raw data private.

```sh
swift build -c release --product ink-tool
swift build -c release --product ink-server
mkdir -p eval_runs/neo_frontier
python3 tools/neo_frontier.py --paired --sessions 4 > eval_runs/neo_frontier/short.jsonl
python3 tools/neo_frontier.py --paired --sessions 2 --min-prefix 3000 > eval_runs/neo_frontier/history.jsonl
python3 tools/neo_frontier.py --reference --mb 1152 1408 > eval_runs/neo_frontier/q4.jsonl
python3 tools/neo_frontier.py --compact --host byrons-macbook-neo.local --sessions 2 > eval_runs/neo_frontier/target.jsonl
```

Use a matching release tool on the target. The remote mode sends prompt tokens over SSH. Avoid concurrent GPU benchmarks. Recheck memory at full server context, under compiler load and after thermal stabilization before claiming sustained performance.
