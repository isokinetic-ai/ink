# Glimmer Q2 QAT selective recovery

Local MLX, original two UltraTerminal tasks, seed 100, temperature 0.6, top-p 0.95, min-p 0.02, low reasoning effort, default routing, repeat hints only. No forced Bash recipient, injected listing or extra instructions. Each swap starts from the original BF16 snapshot for the specified zero-based layers and leaves QAT grids elsewhere. Costs are added projection storage above 7.32 GiB. The head, embeddings, norms and runtime memory are separate.

| Run | Recovered projections | Added GiB | Finance | Coding |
|---|---|---:|---|---|
| rec_early | 0–11 Q3 | 0.68 | Two truncated calls | Searched /tmp |
| rec_middle | 21–32 Q3 | 0.68 | No calls | No calls |
| rec_late | 40–51 Q3 | 0.68 | Found PDF, repeated failing command | Opened correct source, repeated failing command |
| rec_edges | 0–5 and 46–51 Q3 | 0.68 | Repeated raw XLSX reads | Guessed /tmp/testbed |
| rec_bf4 | 44–47 BF16 | 3.04 | No calls | Searched /tmp |
| rec_half | 26–51 Q3 | 1.46 | Repeated spreadsheet inspection | Timed out, verifier failed |

The initial screen used four turns and 384 tokens per turn to assess tool routing. The longer rec_half and rec_late10 probes used ten turns, 768 tokens per turn and 360 seconds per episode. The historical full 3-bit reference succeeded in five and seven turns with higher limits. These two tasks have been used for model selection. Broader holdouts remain untouched by this sweep.

rec_late10 (40–51 Q3) also scored 0/2. Finance repeated a failing Python operation seven times. Coding timed out and failed the class-name checks. Both extended coding timeouts lost partial traces, so the extent of any edits is unknown. No selective configuration passed a task under these limits.
