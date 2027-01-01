# How small can the Neo working set get?

Research plan, December 28. See the [native baseline and new defaults](NEO_FRONTIER.md) for subsequent results. Find the smallest **measured process footprint** that preserves task success and sustained responsiveness. Start with the everyday 3,584 MB configuration as the service target. Also compare each candidate with the best untrained policy at its own memory limit. A win on the second comparison alone is useful under memory pressure, but does not establish an everyday replacement. Target a 2 GB working set and compare quality against the 16 GB Q4 model. Q4 is evaluation-only.

## What we can use from the two investigations

- [Neo measurements](NEO_FULL_MODEL.md#what-fewer-ssd-reads-are-worth) distinguish demand misses from early reads. At 4,096 MB fewer misses coincided with worse latency. The historical per-miss estimate is unsuitable as a training cost without recalibration.
- [Stall budget](STALL_BUDGET.md) substitutes a resident four when the router score loss is small. It can avoid a whole wait even when two policies save similar bytes. It only changes eligible single-token visits. At 3,584 MB the short Neo task trial found no clear speedup. The 2,048 MB single-prompt timing leaves **real task performance at 2,048 MB** open.
- That comparison rebuilt a prompt-based carve with different controls. Reproduce the original checkpoint separately or label it unavailable. Neither study independently validates the other. The lab imports the joint loader, whose expert preparation in `tools/cache_study/core_weights.py` adds an affine 8-bit quantization. Historical KL and read estimates are hypotheses. Keep all previously inspected sessions in development.
- Exclude pre-fix streamed generations from quality baselines. The multi-token miss race could silently corrupt output. Keep older logs for diagnosing discrepancies.

## 1. Freeze the actual target before spending training compute

On December 28 local and Neo Git HEAD were `41455adebfb5baa8f39035de49bcaf5b1cdbb44e`. Local source has additional edits. The two files named `models/Inkling-2-Mini-Full-TQ15-k4.gguf.inkx` differ. Local was **INKX0003** before the verified S2 repack. The Neo file is **INKX0006**, SHA-256 `4601798e61cfc8b6333f6d74914ecb3c1ae521267695682f1f472f6912202d49`. This identifies the file on disk. Verify the actual loaded path at startup.

1. Use a clean pinned build on each machine. Copy the Neo bundle into an isolated local experiment directory. Preserve both existing packs. Hash the GGUF, INKX, predictor and other loaded sidecars, tokenizer/template, build inputs and executable per host. Record OS, flags, effective defaults, context, slots, cache allocation and kernel selection. Verify full top-four routing, 128 experts per layer, plain S2 dense projections and TQ1_5 experts. Check the documented recheck export against the packed tensors. Stop on any unexplained mismatch.
2. Build a training loader from that bundle with an inventory of every tensor, including embeddings, head, norms, routers and shared paths. Fail on missing tensors or fallback to a parent checkpoint. For frozen blocks decode actual codes and scales losslessly into compute precision. No extra affine conversion. For updated blocks use the production quantizer, rounding and scale storage in **every student forward**. Floating master weights and straight-through gradients are fine. No 4-bit student, even for warm-up. Use the same packed exact top-four teacher first. Label top-eight or larger Inkling supervision separately.
3. Test block decoding against native reference vectors, then compare per-layer scores, selected IDs, loop states and final logits on fixed prefixes covering ties, structural tokens and long contexts. Require identical codes and deterministic same-path round trips. Measure native repeat and cross-kernel rounding before setting tolerances. Investigate divergent routes outside ties. Export, reopen and score a zero-update model and a one-update model in the engine before scaling. Reject unexportable gains or masks.

## 2. Establish an independent native measurement baseline

Run locally first, then a short Neo calibration before selecting a loss. Use identical forced tokens for causal comparisons and separate free-running tasks for usefulness. Save per-visit records keyed by session, pass, token, loop and layer. Replay routing with the actual initial cache, pinned slots, eviction order and completed prefetches. Compare the first mismatch, including residency and victim, before trusting aggregate simulation. Validate timing predictions on unseen runs. If rankings reverse, use native runs for selection.

- Stress missing experts in multi-token prefill and draft verification at small capacities. Compare serial and asynchronous runs, alternating hits and misses, repeated seeds, slot resets and cache resize. Fail on invalid IDs, nonfinite scores, stale writes or read failures. Run `tools/check_tree_exact.cc` with substitutions off on Neo. Track M5 multi-token numerical drift separately as documented in the race report.
- Reconcile independent read-call logs with engine counters after draining outstanding work. Partition by phase and source, including demand, speculative, head and other reads. Record requested and completed bytes including padding, retries, short reads, useful and wasted guesses, stalled visits and exposed wait time. Test all-hit, forced miss, wrong guess and coalesced miss cases. Count each issued read once. OS device traffic requires separate disk counters and an idle control. Never convert misses directly into SSD bytes.
- Sweep `INK_RAM_MB` 2048, 2560, 3072, 3584 first. Add 1536 if feasible and bisect promising intervals in 128 MB steps. Record actual slots, resident bytes, peak and steady physical footprint, KV growth, scratch, adapters, pressure and swap. Measure shrink and regrowth while a compiler runs. Report on-disk size separately.
- Start with exact, then `INK_STALL_BUDGET` 0.05, 0.1 and 0.2 with identical cache policy. Cross early reads off and on at floor 0.5. Hold drafting off for diagnosis, then restore suffix drafting for task runs. Log eligible fraction, accepted drafts and fallback paths. Compare Blend32 separately with the stock eviction policy. Change one mechanism per contrast.

## 3. Separate the data streams

The collection agent can start immediately. Deliver immutable JSONL shards with source/model revision, repository or problem family, session and turn IDs, ordered role/content and tool calls/results, outcome, provenance and split group. Preserve failures, retries and long histories. Keep larger-model trajectories distinct from real user traces. Retokenize with the frozen Neo template, preserve boundaries and attach token hashes. Do not import RL checkpoints or change the RL pipeline.

Group forks, near duplicates and related tasks before splitting. Reserve a later, untouched collection for final confirmation. Stratify by coding, reasoning, tool use, chat, long histories and workload switches. Include executable tests, answer keys, schema/argument checks, recovery and loop limits. Pilot on 100 independent development sessions to estimate paired variance and disagreement. Size the locked test for the decision margins below, accounting for repository clustering. Repeated seeds are paired replicates. If power is insufficient report inconclusive. Never tune on the locked set.

## 4. Test whether a smaller working set can be learned

Use the same training tokens and compute limits across paired arms. Each candidate owns its cache and attention history. Replay full prompts and multi-turn replies, including transitions between budgets. Never use future reply tokens to choose a keep-set.

| Question | Controlled experiment |
|---|---|
| Which experts matter? | On training prefixes, remove or replace one routed expert, rerun through later loops and measure final distribution change, structural errors and incremental stalled visits. Check pairwise removals for correlated substitutes. Compare against frequency and shuffled matched-size sets. |
| Where should bytes go? | Compare uniform layer quotas with marginal quality loss per byte, then shared core plus prompt-specific and turn-specific pools. Charge metadata and replacement traffic. Allocate shared experts once across loops. Reserve escape capacity within the same cap. |
| Does carving itself help? | Compare soft preference, a bounded resident core with streamed exceptions, and a hard mask as a diagnostic. Reduce actual allocated slots in each arm. A preference alone frees zero bytes. Sweep carve depth progressively, measuring rare-domain regressions after each step. |
| Does healing help? | Cross unchanged versus carved selection with no training, full router updates, expert-only updates and joint router plus expert updates. Include uncarved joint training and the stall rule alone and combined. Compare scale-only recovery with full expert block updates. |
| Can quality recover on demand? | Economy uses a constrained pool. Escape on uncertain routing, protected transitions or task shifts. Quality bypasses restrictions and restores original weights via a reversible overlay. Test switching mid-session and replay from the original prefix, since earlier KV state can retain errors. Charge overlay and reload costs. |

Protect role boundaries, tool delimiters, JSON punctuation, reasoning transitions and termination. Test protection of the preceding prediction as well as the marker input. Use causal signals at inference. Track invalid calls and premature stops separately.

Train on answer-token distillation plus supervised successful outcomes, structural loss and separately weighted expected stalled visits and completed bytes. Compare byte-only, stall-only and combined costs calibrated in stage 2. Refresh on-policy cache states, measure surrogate error against discrete replay and include unrestricted passes to retain depth. Sample budgets evenly, including mid-session contractions. Compare one conditioned model with budget-specific specialists.

Use a proposed ladder of 100k, 1M and 10M **distinct reply tokens** as data permits. Report unique sessions, repeated exposures, trained parameters, updates and compute. At each rung export and run native development tasks. Continue improving arms and retain a matched uncarved control. Repeat finalists with three seeds. If gains vanish after export, fix quantization fidelity before increasing data. If only the larger teacher helps, repeat with identical traces and the packed teacher to isolate supervision.

## 5. Transfer only credible candidates

First run the missing 2,048 MB Neo task comparison with exact and 0.1, plus the 3,584 MB reference. Then transfer at most two local finalists per promising budget as versioned bundles alongside the unchanged reference. Verify hashes and golden prefixes on arrival. Keep the previous binary and pack selectable. No production default changes during trials.

Use balanced randomized ABBA/BAAB blocks with matched prompts and seeds, one server at a time. Repeat at least three blocks across separate cooldowns. Match power mode, ambient conditions, app load and starting thermal state. Separate cold launches from warm-cache work. Run each sustained arm for at least 20 minutes and extend until throughput and thermal state stabilize or mark it unstable. Sample thermal pressure, GPU time, wall time, memory and disk counters every minute. Compare the first two and last ten minutes plus the full run. Include prefill, long decode, drafted agent sessions and a repeatable compiler workload. Record energy when available. Keep S2 fixed throughout. Any alternative dense format must repeat the hot comparison.

## 6. Decide before opening the holdout

Proposed margins to freeze after the pilot. Use paired 95% confidence intervals clustered by task family and session, and independent blocks for thermal comparisons. Select one primary finalist on development data. Adjust for multiple confirmatory comparisons if retaining more.

- Lower confidence bound for task success difference at least −1 percentage point overall and −2 points in each critical domain. No new reproducible structural corruption. Report raw failures, tool validity and loops. KL is diagnostic.
- Lower bound for hot decode throughput ratio at least 0.95 and upper bound for p95 end-to-end latency ratio at most 1.05. Include failed tasks and timeouts. Report time to first token and successful tasks per hour.
- Require lower measured footprint under matched context and load without increased swap. Publish all points on the memory, quality and latency frontier, including rejected arms. If nothing clears the everyday target, report the smallest supported pressure-mode configuration separately.

Every run should leave a manifest, split hashes, configuration, raw counters, task outcomes, exported model hashes, paired analysis and rollback instructions. Commit code and small reports separately from private traces and weights. The first milestone is a verified pack, native parity report and corrected baseline table. Only then rank carving methods.
