"""Build the uploadable, standalone L4 notebook from the tested training code."""
import json
import hashlib
from make_glimmer_notebook import HERE, cells, code, md

def generate():
    cells.clear()
    archive = HERE.parents[2]/"training_data/glimmer_qat_mixed_v1.zip"
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    shared = (HERE/"glimmer_colab.py").read_text()
    core = (HERE/"glimmer_qat.py").read_text()
    core = core.replace("from glimmer_colab import Block, norm",
                        shared[shared.index("def norm("):shared.index("class Weights:")])
    source, quant, train, score = core.split("# %% ")
    md("""
    # Glimmer 1.5 · Full-width 2-bit blockwise QAT
    **Ink · Colab L4 · 52 blocks · 32 query heads · FFN 19,968**

    Can training recover the tool use lost in the 2-bit affine sweep? This experiment starts
    from the original BF16 text model. All eight projections per block use 2-bit affine codes
    in groups of 64. Embeddings, norms and head stay BF16. No pruning, rotation or LoRA.

    **Before running** select an L4 and make the Colab secret `HF_TOKEN` available for
    the gated [BF16 snapshot](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
    Upload **glimmer_qat_mixed_v1.zip** to **My Drive / Ink** and keep it zipped.
    This small archive replaces the earlier student bundle for QAT. No previous adapter is needed.
    Alternatively point `TEACHER_DIR` to the original pinned snapshot directory.
    Allow about 65 GiB of runtime disk for a full download and 8 GiB of Drive space for a
    complete run. Smoke downloads only the shards it needs.

    Run all cells in **smoke** first. Inspect the peak allocated memory and losses.
    Change the mode and run from the configuration cell onward for a larger experiment.
    """)
    code('%pip -q install "safetensors>=0.5" "huggingface_hub>=0.30"')
    code(source+'''
import shutil
from google.colab import drive, userdata
from huggingface_hub import hf_hub_download
''')
    md("""
    ## 1 · Choose the experiment

    | Mode | Blocks | Train / dev windows | Tokens per window | Updates per block |
    |---|---:|---:|---:|---:|
    | smoke | 1 | 4 / 2 | 128 | 4 |
    | pilot | 4 | 32 / 8 | 256 | 32 |
    | full | 52 | 512 / 64 | 256 | 512 |

    Pilot includes the first global attention block. Each mode gets a separate directory.
    Full uses 512 training windows from 288 traces. Only full produces a
    complete model for the harness. Each update uses one window. Keep the initial learning
    rates for the first comparison.
    """)
    code('''
    MODE = "smoke"  # @param ["smoke", "pilot", "full"]
    RUN_NAME = "glimmer-q2-mixed-v1"  # @param {type:"string"}
    TEACHER_DIR = ""  # @param {type:"string"}
    SEED = 719
    LR = 1e-4
    GRID_LR = 2e-5
    layers, ntrain, ndev, length, interval = {
        "smoke": (1,4,2,128,2), "pilot": (4,32,8,256,8), "full": (52,512,64,256,64)
    }[MODE]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select an L4 or another BF16 GPU.")
    device = "cuda:0"
    props = torch.cuda.get_device_properties(0)
    if props.total_memory < 20*2**30:
        raise RuntimeError("Use a GPU with at least 20 GiB.")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    drive.mount("/content/drive")
    HOME = Path("/content/drive/MyDrive/Ink")
    RUN = HOME/"glimmer-qat"/(RUN_NAME+"-"+MODE)
    print(props.name, "GPU free GiB", round(torch.cuda.mem_get_info()[0]/2**30,1),
          "runtime disk free GiB", round(shutil.disk_usage("/content").free/2**30,1))
    print("Run directory",RUN)
    ''')
    md("""
    ## 2 · Load the mixed archive and pin the original teacher

    Full training uses 256 UltraTerminal coding and automation windows, 128 verified
    coding and automation windows, 77 Swift, SwiftUI and package management windows,
    and 51 analysis windows from UltraTerminal. The 307 UltraTerminal windows come
    from 83 successful local Inkling rollouts across 24 tasks, re-rendered for Glimmer.
    Multiple windows from a single rollout do not overlap.

    Smoke and pilot use balanced prefixes. The 64 dev windows include seven separate
    UltraTerminal tasks for checkpoint selection. Twelve more tasks, including the INTC
    filing and SDK benchmarks, are reserved for execution tests and absent from this ZIP.
    Training uses every token in each window. Final language metrics score assistant
    predictions only. Changing modes starts a separate run.
    """)
    code('''
    ARCHIVE_SHA = "MIXED_DIGEST"
    train_ids, train_mask, dev_ids, dev_mask = mixed_windows(
        HOME/"glimmer_qat_mixed_v1.zip", ARCHIVE_SHA, ntrain, ndev, length)
    ids = torch.cat([train_ids,dev_ids])
    digest = hashlib.sha256(ids.numpy().tobytes()+dev_mask.numpy().tobytes()).hexdigest()
    settings = dict(version=1, revision=REVISION, bits=2, group=GROUP, mode=MODE,
                    layers=layers,train=ntrain,dev=ndev,length=length,steps=ntrain,
                    seed=SEED,lr=LR,grid_lr=GRID_LR,eval_every=interval,data=digest,archive=ARCHIVE_SHA)
    if (RUN/"config.json").exists() and json.loads((RUN/"config.json").read_text()) != settings:
        raise ValueError("Settings changed. Restore them or choose a different RUN_NAME.")
    if not TEACHER_DIR:
        try:
            hf_token = userdata.get("HF_TOKEN")
        except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
            hf_token = None

    from functools import lru_cache
    @lru_cache(None)
    def resolve(filename):
        if TEACHER_DIR:
            return Path(TEACHER_DIR)/filename
        return Path(hf_hub_download("meta-models/Muse-Glimmer-1.5-30B",filename,
                                     revision=REVISION,token=hf_token))

    source = Source(resolve, device)
    cfg = source.cfg
    assert (cfg["num_hidden_layers"],cfg["hidden_size"],cfg["num_attention_heads"],
            cfg["intermediate_size"]) == (52,6656,32,19968)
    print("Train/dev windows",ntrain,ndev,"· assistant predictions",dev_mask[:,1:].sum().item())
    print("Saved blocks",len(list(RUN.glob("layer_*.safetensors"))),"of",layers)
    '''.replace("MIXED_DIGEST",sha))
    md("""
    ## 3 · Quantize the forward pass and train the underlying weights

    The initial grid follows MLX affine group quantization. An FP32 shadow weight moves
    between four discrete codes using a straight-through gradient. Code thresholds stay
    anchored to the teacher grid. Trainable per-group scales and biases are rounded to BF16
    in the forward pass. Export stores four codes per byte plus BF16 scales and biases.
    The packed decoder projections total about 7.32 GiB for all 52 layers.
    """)
    code(quant.split("\n",1)[1])
    md("""
    ## 4 · Match one teacher block at a time

    Both blocks receive identical BF16 teacher inputs during fitting. The loss is squared
    output error divided by teacher residual energy. Every validation uses decoded packed
    weights. Step zero remains eligible, so a worse local candidate cannot replace it.
    The raw and trained stacks also propagate their **own** dev activations through every
    completed block. Their cumulative cosines measure drift. Higher is better.
    """)
    code(train.split("\n",1)[1])
    md("""
    ## 5 · Train or resume

    After a disconnect, reconnect and run all cells with the same settings. Completed
    layers are replayed to reconstruct activations. This can require downloading teacher
    shards again. Only an unfinished layer restarts. A completed layer file is the
    checkpoint. Temporary files are ignored. The earlier LoRA directories are untouched.
    """)
    code('''
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    history, states = run_blocks(source, ids, settings, RUN)
    print("Completed",len(history),"blocks in",RUN)
    print("Peak reserved GiB",round(torch.cuda.max_memory_reserved()/2**30,2))
    ''')
    md("""
    ## 6 · Inspect recovery and export

    Lower residual NMSE is better. A best step of zero means the baseline won. Final
    next-token agreement, KL and cross-entropy are teacher-forced checks on the same
    dev windows used for selection. They do not establish independent task success.
    """)
    code(score.split("\n",1)[1])
    code('''
    import pandas as pd
    from IPython.display import display
    table = pd.DataFrame(history)
    display(table)
    print("Improved blocks",int((table.best_step>0).sum()),"/",len(table))
    if len(table)>1:
        table.set_index("layer")[["raw_cos","qat_cos"]].plot(title="Cumulative cosine vs BF16",grid=True)
    if len(history)==cfg["num_hidden_layers"]:
        scores = final_scores(source,states,dev_ids,dev_mask)
        atomic_json(RUN/"scores.json",scores)
        print("Assistant positions",scores["positions"])
        display(pd.DataFrame(scores["metrics"]).T)
        print("Complete MLX export",RUN)
    else:
        print("Partial experiment. Full-model metrics and serving require all 52 layers.")
    ''')
    md("""
    **Back on the Mac** copy the completed full directory from Drive, including
    `config.json` and all 52 layer files. Keep the original BF16 snapshot cached for the
    embedding, head and norms. From the Ink checkout with MLX installed, run

    ```sh
    python3 research/parked/tools/glimmer_server.py --qat ~/Downloads/glimmer-q2-mixed-v1-full --port 18991 --reasoning-effort low
    ```

    Run the 12 reserved UltraTerminal tasks with the original sweep settings. Report the
    two familiar benchmark tasks separately from the ten additional tasks.
    The result is a full-width MLX experiment. It exceeds the 2 GiB Neo target.
    """)
    doc = dict(cells=cells,metadata=dict(accelerator="GPU",colab=dict(gpuType="L4",provenance=[]),
               kernelspec=dict(name="python3",display_name="Python 3",language="python")),nbformat=4,nbformat_minor=5)
    (HERE/"colab_qat_glimmer.ipynb").write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    generate()
