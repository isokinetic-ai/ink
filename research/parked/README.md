# Parked research

These experiments are outside the active Inkling 2 Mini build. The production
engine still uses dense attention projections, MoE experts, SSD streaming,
and shared ANE and Metal kernels.

## Muse Glimmer 1.5 30B

The [experiment notes](docs/GLIMMER.md) cover the MLX server, quantization,
distillation, calibration and Colab notebooks. The [QAT evaluation](docs/qat_summary.md)
and [precision sweep](docs/precision_recovery.md) explain why we paused.
Full-width 3-bit passed the original two tasks. Q2 QAT improved token scores
but passed none of the twelve held-out tasks.

Run from the repository root with the shared codecs and evaluation helpers on
the Python path. The [replay probes](probes/) also need the original local
traces, calibration archive and checkpoints. Those assets, the Hugging Face
cache, and ignored model files remain in their original locations.

```sh
export PYTHONPATH="$PWD/research/parked/tools:$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
python3 -m unittest discover -s research/parked/tools -p 'test_glimmer*.py'
python3 research/parked/tools/glimmer_server.py --help
```

## Unrolled dense Inkling (Path A)

The [MLX trainer](tools/distill_dense_inkling.py), [Colab notebook](tools/colab_distill_dense_inkling.ipynb),
[GGUF exporter](tools/export_dense_inkling_gguf.py) and [extended ANE probe](tools/ane_prefill_probe.mm)
live here. The [native patch](native/unrolled.patch) restores the unrolled
GGUF loader, dense SwiGLU, ANE decode and fused prefill paths. It was verified
against the active sources at the time of archiving. For later revisions,
check for conflicts in a separate worktree before applying.

```sh
git apply --check research/parked/native/unrolled.patch
git apply research/parked/native/unrolled.patch
swift build -c release
```

The shared verified corpus stays in the main project. Use `--model both`
on its export and audit commands to include the archived tokenizer.
