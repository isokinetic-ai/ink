# Collecting full-expert Inkling demonstrations

Run from the repo root. Use a fresh output directory for each collection. Keep the original manifests and raw traces for provenance. The example generates one variant per training family. For the next two variants use offset 40 and limit 80 with a new run directory.

```sh
data=training_data/iq2_teacher
runs=eval_runs/iq2_teacher
python3 tools/eval/teacher_curriculum.py "$data/curriculum"
.build/release/ink-server models/Inkling-2-Mini-AD-IQ2_M.gguf --port 18974 --ctx 16384 --slots 4 --suffix --dense off
```

In a second terminal with the same variables set, run

```sh
collect_teacher() {
    python3 tools/eval/run_eval.py --suite automation --ctx 16384 --workers 4 \
        --max-turns 12 --max-tokens 768 --seed 1042 --detect-repeats \
        --temperature 0.6 --top-p 0.95 --min-p 0.02 --python --native-files "$@"
}
collect_teacher --server http://127.0.0.1:18974 --tasks-dir "$data/curriculum/train" \
    --offset 0 --limit 40 --out "$runs/pilot"
python3 tools/eval/curate_teacher.py "$data/curriculum" "$data/pilot" IQ2_M="$runs/pilot"
```

If a retry directory was created, start the same server command with Q4_K on port 18975. The following hint addresses the WASM workspace import failure. It remains part of the recorded system prompt. Teacher and prompt both change, so this comparison cannot isolate the effect of quantization.

```sh
collect_teacher --server http://127.0.0.1:18975 --tasks-dir "$data/pilot/retry" \
    --extra-system 'Workspace modules are not on the Python import path. For verification use compile(open(path).read(), path, "exec") or inspect the saved files directly. Do not import workspace modules.' \
    --out "$runs/qpilot"
python3 tools/eval/curate_teacher.py "$data/curriculum" "$data/selected" \
    IQ2_M="$runs/pilot" Q4_K="$runs/qpilot"
# Use the oMLX Python environment for this step.
python3 tools/eval/teacher_routes.py "$data/selected"
```

- Supply all runs as QUANT=directory in preference order. The curator trusts these teacher labels and the runner's verifier verdict. It selects one passing, completed trajectory per task, excluding tool errors, detected repeats, truncated results and broken call links. Review final prose separately if factual claims matter. Python grading compares syntax trees and can reject equivalent solutions.
- Use clean.jsonl for assistant-only training and traces.jsonl for harness_reap_audit.py. The latter is a minimal replay view. Domain labels describe the task. They were never injected as personas.
- harness_seqs.npz contains flat token IDs, assistant loss mask, phases and turn numbers. Offsets delimit each trajectory. The observation belongs to the turn that requested it. The optional routes.npz also contains experts[token, visit, rank] in descending routing weight and schedule[visit] giving physical layer and recurrent pass. Cache entries should be keyed by physical layer and expert. These are teacher-forced oQ4e routes, independent of the GGUF used for generation. They do not measure RAM usage, paging or live decode latency.
- Keep all variants of a family together. The audit directory has eight disjoint families. Use identical task order, warmup and capacity for recency and role-aware policies. Report prompt and generation separately. Measuring actual Neo performance requires an on-device run.


## Language checks

Each variant contains 12 automation, 12 Python, six Swift, six TypeScript, two Go and two Rust tasks. The ten variants share templates. The language tag is recorded in the JSONL and NPZ exports. Python + Tools is the interaction environment for every language.

Run `python3 tools/eval/check_teacher_sources.py "$data/curriculum" --tsc "$runs/tooling/node_modules/.bin/tsc"` with Swift, Go, Rust and TypeScript installed. This checks the trusted reference sources. The verifier compares non-Python source files line by line, allowing a final newline. It never executes generated code. Python uses AST comparison. Passing a reference check establishes syntax or type correctness, without testing runtime behavior.

## Replaying expert caches

Use the oMLX environment with NumPy and clang++. Run the following from the repo root with the selected routes already generated.

```sh
python3 tools/eval/cluster_replay.py training_data/iq2_teacher/selected/routes.npz eval_runs/base.json
python3 tools/eval/swift_apps.py eval_runs/apps --build
```

The SwiftUI set is evaluation-only. Run the Python + Tools collector above against the challenge subdirectory and curate it separately with `curate_teacher.py --challenge eval_runs/apps eval_runs/app_selected Q4_K=RUN_DIRECTORY`. Run teacher_routes.py on app_selected, then repeat the first command with a new output file and `--challenge eval_runs/app_selected/routes.npz`. The build option links trusted targets only. Each edit is graded by file comparison.

The base replay fits profiles on every other family. Challenge replay fits only on base data. The cache starts empty per trajectory and processes all tokens in order, sharing physical expert keys across recurrent visits. The generated slice includes reasoning, tool calls, answers and end markers. This measures ranked top-eight requests in a single equal-slot pool. Live ARC, pooled SSD layouts, speculative batches and prefill scheduling are outside this simulation.

A cluster is the most frequently accessed half-cache worth of physical layer/expert pairs for the given group. Domain means coding or automation. Language splits coding into five languages and treats automation as one group. Phase uses the observed token type at touch time. A hot touch increases the eviction timestamp by 0.5 or 2 times capacity in request units. No expert is fetched before its first use. A phase label is retrospective and a live decoder would need to derive it from its current message state.

Each JSON capacity/bonus entry reports hit percentages and family wins over LRU. Arrays keyed by a comparator contain the hit-rate difference in percentage points and paired 95% family bootstrap bounds, conditional on the fitted profiles. The overlap diagnostic separately uses fixed top-k sets per layer. Coverage rows are reasoning then actions, columns are reasoning then action profiles.

## SwiftUI builds and compiler feedback

Build the release ink CLI and start the full Q4_K server on localhost port 18978 with a 16,384-token context and four slots. The opt-in combination `--python --native-files --swift-build` uses local Xcode to compile and link private copies of up to twelve top-level Swift files, each at most 64 KiB. The build tool accepts an empty object. It never starts the app or evaluates a package manifest. Compiler diagnostics are task observations, while invocation errors and timeouts are tool errors. Use trusted local projects, since the compiler runs on the host.

For a fresh run with new output directories:

```sh
data=training_data/swift_studio
runs=eval_runs/swift_studio
python3 tools/eval/swift_studio.py "$data/tasks"
python3 tools/eval/test_swift_studio.py
python3 tools/eval/run_eval.py --suite automation --server http://127.0.0.1:18978 \
  --ctx 16384 --workers 4 --max-turns 14 --max-tokens 1536 --seed 1042 \
  --detect-repeats --tasks-dir "$data/tasks/train" --temperature 0.6 --top-p 0.95 --min-p 0.02 \
  --python --native-files --swift-build --keep-workspaces \
  --extra-system 'Use write_file or edit_file for Swift sources and build_swift with {} to compile and link. No package manifest or shell. Follow compiler diagnostics until Build succeeded. Do not claim to run the app.' \
  --out "$runs/q4"
python3 tools/eval/export_swift_studio.py "$data/tasks" "$data/selected" "$runs/q4"
```

Use the audit directory in a separate run. Never pass it to the training exporter. The exporter assumes the supplied runs used Q4_K and rechecks their saved workspaces. The final build fingerprint must match the submitted source. Scratch tasks require a successful first build and feature checks against source patterns. Repair tasks require a real compiler error on the starting snapshot followed by exactly one successful rebuild matching the expected edit. Both sets exclude clipped diagnostics, warnings on the final build, tool errors and detected repeats. The exporter links local app bundles with source copies for the scratch set. Static checks do not exercise the UI. The two subset files are also combined in clean.jsonl, so train on either the combined set or its parts.

## Iterative feature requests

Run one interactive Ink process per project. Each session starts with an empty directory. Three or four follow-ups arrive individually, after the previous request finishes and its source is snapshotted. The CLI retains the conversation, Python interpreter and files across the entire project. Keep a run's entire folder for regrading.

```sh
.build/release/ink-server models/Inkling-2-Mini-AD-Q4_K.gguf --port 18979 --ctx 24576 --slots 4 --suffix --dense off
```

From a second terminal, using fresh output paths:

```sh
runs=eval_runs/swift_iterations
python3 tools/eval/swift_iterations.py "$runs/train"
python3 tools/eval/swift_iterations.py "$runs/audit" --audit
python3 tools/eval/grade_swift_iterations.py "$runs/train" "$runs/audit" --out training_data/swift_iterations
```

Use `--only Focus Ledger` to select specific projects. For additional attempts use a fresh directory and a different `--seed`. The command record retains any extra `--guidance`. Supply all run directories to the grader, which selects the run with the most clean follow-ups per project. Ties favor entirely clean histories, then longer prefixes, then the earlier run. Audit projects never enter training. The runner expects the indicated Q4_K server, and the exporter records that teacher label.

The grader checks the full conversation prefix, tool linkage within each request, prompt order, source changes, the fingerprint of the linked build and cumulative source patterns. A successful compiler recovery is still flagged for review. A prefix stops on a missed requirement, unverified result, tool error or other rejected request. A compiler recovery may remain as masked history. Check `checks.json` and review the saved Swift sources before training. Source patterns can miss behavioral regressions or reject a valid alternate implementation. No generated apps are executed. Completed training projects are repackaged into app bundles.

Use either the single cumulative transcript per project in `clean.jsonl` or the alternative `followups/clean.jsonl`. In the latter, only assistant turns after the second user message begins receive loss. The initial build remains visible. Do not concatenate both sets or train on each cumulative snapshot. Use `teacher_routes.py --tokens-only` on each nonempty directory to get the corresponding training masks.

The separate `after_repair.jsonl` covers histories with compiler repairs. Each recovery must end with a verified warning-free build. The initial build and any repaired requests are masked. Projects are never duplicated between this set and the fully clean set. Use a trainer that honors the message-level `train` flag.

For feature-only training, `by_request.jsonl` contains one example per selected follow-up. Each example includes the full session up to that request. Prior assistant messages have `train=false` and later requests are absent. Filter on `history_clean` for strictly clean histories. This file is an alternative to the cumulative datasets. It repeats history in the input so that a trainer can sample specific revisions, without repeating loss on their prefixes. Choose context length to accommodate the longest example. Keep all examples from a project in one split.

The train projects cover a writing app, shopping list, focus timer, expense tracker, bookmark manager and mock support queue. The held-out reading list and color board are independent projects. Run only one driver per four-slot server to avoid cache contention.
