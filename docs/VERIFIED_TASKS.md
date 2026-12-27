# Shared coding and automation traces

These are scripted, checked demonstrations for Inkling. They
teach tool syntax, edits and short workflows. They contain no sampled model
rollouts, failed attempts or autonomous exploration. Mix them with genuine
harness runs. Scores on held-out compositions do not establish general
coding ability.

## Version 3

The expanded corpus retains the v2 records and their splits, and interleaves
2,571 new records. There are 17,010 training examples, 1,580 dev examples
and 1,571 test examples. The seven additions use these checks.

| Track | Train | Dev | Test | Verification |
| --- | ---: | ---: | ---: | --- |
| Swift | 864 | 80 | 80 | Six executable preconditions per implementation against an independent Python oracle |
| SwiftUI | 864 | 80 | 80 | Swift 6 type checking with the macOS SDK in isolated namespaces |
| SwiftUI repairs | 12 | 2 | 2 | Initial compiler failure, narrow edit, successful app compile and link |
| SwiftPM | 108 | 10 | 10 | SwiftPM describes the package graph. Check target, product, platform and dependency declarations |
| npm | 104 | 10 | 9 | Offline lockfile generation with scripts disabled, local links and dependency placement checked |
| pip | 108 | 10 | 10 | Local generated wheels, dry-run resolution, and selected versions checked against the JSON report |
| uv | 108 | 10 | 10 | Offline lock and lock check with a local editable dependency, including group and extra assignments |

The new records use file tools and, where applicable, build_swift or bash.
The commands run on trusted generated projects in temporary directories.
The captured tool outputs omit local paths, pip cache warnings and variable
timings. Fixture changes include requested deliverables, excluding scratch
files such as generated wheelhouses, pip reports and compiler caches.
SwiftUI checks do not launch the UI or inspect rendered views. SwiftPM
verification checks the graph, without running package tests. These local
package fixtures do not cover remote registries or authentication.

Build v2 first using the next section. On macOS with Xcode, Python 3.11,
npm, pip supporting --dry-run and --report, and uv on PATH, run these
commands from the repository root. Use a fresh output directory for the merge.

```sh
for track in swift swiftui swiftfix swiftpm npm pip uv; do
  python3 tools/eval/verified_apple.py "$track" || exit 1
done
out=training_data/verified_v3
python3 tools/eval/verified_merge.py training_data/verified_v2 training_data/verified_additions "$out"
python3 tools/eval/verified_tokens.py "$out"
python3 tools/eval/verified_audit.py "$out" --base training_data/verified_v2
```

The local additions directory is intermediate. Use the merged data for
training. Identical npm action sequences were deduplicated before export.

## Version 2 base build

Run from the repository root with Python 3.11 and Node installed. The generator
uses only Python's standard library and Node. The token exporter additionally
needs NumPy, Transformers, huggingface_hub and the Inkling tokenizer used by
train_mlx_lora.py. It loads no model weights. Export and audit default to
Inkling. To reproduce the historical dual-model dataset, pass `--model both`
to both commands and cache the Glimmer BF16 tokenizer first.

```sh
out=training_data/verified_v2
python3 tools/eval/verified_tasks.py "$out" --seed 71 --variants 6
python3 tools/eval/verified_tokens.py "$out"
python3 tools/eval/verified_audit.py "$out"
python3 -m unittest discover -s tools/eval -p test_verified_tasks.py
```

Generation requires a fresh directory. A successful run writes manifest.json
last. Rebuild in a new directory for a different seed. Do not concatenate
runs without deduplicating again. A fixed split of operation pairs keeps all
variants of a family together, independent of the fixture seed. Individual
operations and tool templates recur across splits. Exact prompts and ordered
non-read tool actions are deduplicated across the complete run.

| Split | Traces | Operation pairs | Glimmer assistant tokens | Inkling assistant tokens |
| --- | ---: | ---: | ---: | ---: |
| Train | 14,842 | 324 | 5,189,683 | 5,297,757 |
| Dev | 1,378 | 30 | 479,839 | 489,040 |
| Test | 1,370 | 30 | 476,002 | 486,437 |

## Verification

| Training workflow | Count | Check |
| --- | ---: | --- |
| Python sequence repairs | 2,592 | Starter fails. Repaired functions match a separate oracle across 20 cases with input preservation. |
| JavaScript text utilities | 2,085 | Node executes CommonJS functions on ten test arrays including frozen inputs and compares with Python. |
| SQLite reports | 2,592 | SQLite results and column names checked against Python calculations on five fixture databases. |
| Account reconciliation | 2,561 | CSV/JSON join and aggregate compared against SQLite, with JSON, CSV or TSV output. |
| Event logs | 2,457 | Two ordered JSONL inputs, filtering, deduplication, sorting, formatting and status totals checked independently. |
| Configuration migrations | 2,555 | Two JSON files updated with an audit artifact. Check every record, preserved fields and both changed and unchanged IDs. |

Python scripts run against an in-memory filesystem. JS and SQL tests run
outside the conversation. The reference generator executes **only trusted
source templates**. Its replay helper is not a sandbox. Never call it on
arbitrary external traces or model output. The read-only auditor never
executes recorded actions. Verification here covers reference behavior
on generated fixtures, not every possible input or user-facing claim.

## Training data contract

Use train.jsonl for Inkling's existing `--data` option. Each row contains
messages, tools, source, task ID, family, split, language and domain. Tool
arguments are objects. The parallel *.tasks.jsonl files contain initial
workspace text and expected changes for reproducible task setup. **Never
send the changes field to a model as part of its prompt.** Keep dev for
tuning and test for final evaluation.

Glimmer's train/dev/test NPZ files use ids, mask, offsets and tasks. Pass
the glimmer subdirectory as `--distill` to the [parked Glimmer tool](../research/parked/tools/glimmer_neo.py). The older
plain-text calibration pilot still requires its original IQ2 data. For
Inkling, NPZ files use tokens, loss_mask, offsets and tasks. Both include
families, languages, domains and teachers. Slice each row with consecutive
offsets. For next-token loss pair input IDs through the penultimate token
with labels and assistant masks starting at the second token. Never train
across a sequence boundary. The longest record is 2,024 tokens on Glimmer
and 1,893 on Inkling. Token totals and per-split maxima are in stats.json.
