"""Regenerate the standalone notebook after editing glimmer_colab.py."""
from pathlib import Path
import argparse
import hashlib
import json
import textwrap

HERE = Path(__file__).resolve().parent
cells = []


def cell(kind, text):
    item = dict(cell_type=kind, metadata={}, id=f"glimmer-{len(cells):02d}",
                source=(textwrap.dedent(text).strip()+"\n").splitlines(True))
    if kind=="code":
        item.update(outputs=[],execution_count=None)
    cells.append(item)


def md(x):
    cell("markdown",x)


def code(x):
    cell("code",x)


def generate(archive):
    cells.clear()
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    core = (HERE/"glimmer_colab.py").read_text()
    imports, arch, cache, optim = core.split("# %% ")
    md("""
    # Glimmer 1.5 • TQ1.5 self-distillation on L4 or A100
    **Ink · Neo text student / 52 layers / 16 query heads / FFN 4,608**

    Train small residual adapters on the verified v3 coding and automation corpus.
    The teacher is Meta's original BF16 text model. The student starts from Ink's mixed-calibration
    TQ1.5 export with the first round of distilled normalization scales.

    ### Before running
    1. Put `glimmer_a100.zip` in **My Drive / Ink**. Leave it zipped. It contains the packed
       student and Glimmer train/dev tokens only. Keep it private.
    2. Select an L4 runtime. The same notebook also supports an A100.
       Reserve about 70 GiB of free local disk for the pinned checkpoint and working files.
    3. For a gated download, give this notebook access to a Colab secret named `HF_TOKEN`
       with read access to [Meta's checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
       Alternatively set `TEACHER_DIR` to a local copy of the same original checkpoint.
    4. Run all cells in order. Start with **smoke**. It still reads the full teacher.
       After checking the metrics and peak VRAM, choose **pilot** or **full** and rerun from the top.

    Reuse the original glimmer_a100.zip, run name and mode when switching GPUs.
    Label shard boundaries and checkpoint keys are unchanged. L4 runs may take longer.
    The teacher and student run in separate stages. The student uses the exact trellis reconstruction
    rounded to BF16 for training. Trellis indices and scales stay frozen. The result is an adapter
    checkpoint for this particular student, not a GGUF or a deployable Neo engine.
    """)
    code('''
    %pip -q install "safetensors>=0.5" "huggingface_hub>=0.30"
    ''')
    code(imports + '''
import shutil
import zipfile
from google.colab import drive, userdata
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm
''')
    md("""
    ## 1 · Select the run
    Smoke uses 16 train / 4 dev traces. Pilot uses 512 / 32. Full uses all 17,010 train
    traces and a fixed 128-trace dev sample. The test split is excluded. Each trace is intact,
    with no packing across workspace boundaries. A full run may span Colab sessions.
    """)
    code('''
    MODE = "smoke"  # @param ["smoke", "pilot", "full"]
    RUN_NAME = "neo-r8-v1"  # @param {type:"string"}
    TEACHER_DIR = ""  # @param {type:"string"}
    SEED = 719
    RANK = 8
    LR = 1e-4
    EPOCHS = 1
    CE_WEIGHT = 0.15
    ACCUM = 4 if MODE == "smoke" else 8
    TOP_K = 32
    SHARD = 128
    TRAIN_LIMIT, DEV_LIMIT = {"smoke":(16,4), "pilot":(512,32), "full":(None,128)}[MODE]
    ARCHIVE_SHA = "DIGEST"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a BF16-capable GPU runtime.")
    device = "cuda:0"
    props = torch.cuda.get_device_properties(0)
    print(torch.__version__,props.name,round(props.total_memory/2**30,1),"GiB")
    LOW_VRAM = props.total_memory < 38*2**30
    TEACHER_BATCH = 1 if LOW_VRAM else 2
    if props.total_memory < 20*2**30:
        raise RuntimeError("Choose an L4 or larger BF16 GPU.")
    print("Memory profile:", "L4 • host embeddings" if LOW_VRAM else "A100 • GPU embeddings")
    # The decoder compares FP32 Hadamard transforms with the Metal implementation.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    drive.mount("/content/drive")
    HOME = Path("/content/drive/MyDrive/Ink")
    WORK = Path("/content/glimmer") / ARCHIVE_SHA[:12]
    WORK.mkdir(parents=True,exist_ok=True)
    ARCHIVE = HOME/"glimmer_a100.zip"
    print("Local disk free", round(shutil.disk_usage(WORK).free/2**30,1),"GiB")
    '''.replace("DIGEST",digest))
    md("""
    ## 2 · Verify inputs and pin the teacher
    The archive checksum binds this notebook to the supplied weights and data.
    Rebuild the notebook if you regenerate the student. Only the text tensors are used.
    Shards are downloaded once per runtime to local storage. Teacher labels and optimizer
    checkpoints are persisted to Drive.
    """)
    code('''
    if not (WORK/"inputs.ready").exists():
        sha = hashlib.sha256()
        with ARCHIVE.open("rb") as f:
            for chunk in iter(lambda: f.read(8*1024*1024), b""):
                sha.update(chunk)
        if sha.hexdigest() != ARCHIVE_SHA:
            raise ValueError("Wrong or incomplete student archive")
        with zipfile.ZipFile(ARCHIVE) as z:
            z.extractall(WORK)
        (WORK/"inputs.ready").write_text(ARCHIVE_SHA)
    student_dir = WORK/"student"
    meta = json.loads((student_dir/"config.json").read_text())
    assert (meta["heads"],meta["ff"],meta["layers"],meta["codec"]) == (16,4608,52,"tq15_L9")
    if TEACHER_DIR:
        teacher_dir = Path(TEACHER_DIR)
    else:
        try:
            token = userdata.get("HF_TOKEN")
        except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
            token = None
        teacher_dir = Path(snapshot_download("meta-models/Muse-Glimmer-1.5-30B",
            revision=meta["revision"],token=token,max_workers=2,
            allow_patterns=["config.json","model.safetensors.index.json","model-*.safetensors"]))
        del token
    print(meta)
    ''')
    md("""
    ## 3 · Decode Ink's packed projections
    The following cells contain the complete PyTorch implementation. It uses normalized
    embeddings, centered block norms, gated attention, local RoPE and global NoPE.
    Every example fits the 2,048-token local window. Longer sequences are rejected.
    """)
    code(arch.split("\n",1)[1])
    md("""
    ### Numerical preflight
    The two reference activations and a sample of the decoded Q matrix were recorded by MLX.
    Stop on a mismatch. GPU peak statistics below measure allocated tensors, not total driver usage.
    """)
    code('''
    # Re-running this cell must release any previous student before teacher labeling.
    globals().pop("layers",None)
    globals().pop("w",None)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    w = Weights(teacher_dir,student_dir,device)
    assert (w.cfg["num_hidden_layers"],w.cfg["hidden_size"],w.cfg["sliding_window"]) == (52,6656,2048)
    w.shared(low_vram=LOW_VRAM)
    w.check()
    print("Shared weights and probes OK", "· embedding device", w.embedding.device)
    ''')
    md("""
    ## 4 · Cache assistant-only teacher distributions
    The teacher runs one layer at a time across a shard of right-padded conversations.
    Padding is strictly after real tokens and attention is causal. Only positions predicting
    assistant tokens are kept. Each label stores 32 token IDs and their original log probabilities.
    The remaining probability mass becomes a single tail bucket in the loss. Full mode needs
    about 1.5 GB of Drive space for labels plus room for checkpoints.
    """)
    code(cache.split("\n",1)[1])
    code('''
    train_rows, train_families = read_split(WORK/"data/train.npz",TRAIN_LIMIT,SEED)
    dev_rows, dev_families = read_split(WORK/"data/dev.npz",DEV_LIMIT,SEED)
    assert not train_families & dev_families
    signature = dict(archive=ARCHIVE_SHA,revision=meta["revision"],mode=MODE,seed=SEED,
                     k=TOP_K,shard=SHARD,version=1)
    key = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:16]
    CACHE = HOME/"glimmer-cache"/key
    RUN = HOME/"glimmer-runs"/(RUN_NAME+"-"+MODE+"-"+key)
    print("Traces",len(train_rows),len(dev_rows),"· run",RUN)
    print("Assistant labels",sum(int(m[1:].sum()) for _,m in train_rows))
    dev_paths = make_cache(w,dev_rows,CACHE/"dev",TOP_K,SHARD,TEACHER_BATCH)
    train_paths = make_cache(w,train_rows,CACHE/"train",TOP_K,SHARD,TEACHER_BATCH)
    print("Teacher peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2))
    del train_rows,dev_rows
    gc.collect()
    torch.cuda.empty_cache()
    ''')
    md("""
    ## 5 · Train the student
    The frozen BF16 student takes about 10.7 GiB. The output head uses another 2.5 GiB.
    On an L4, input embeddings stay in host memory and only requested rows cross to the GPU.
    On an A100, the embedding table uses another 2.5 GiB of VRAM.
    Train rank-8 LoRA on attention output and MLP down projections,
    plus centered post-norm deltas. Rows are processed one at a time. Activation checkpointing
    and logit chunks of 32 positions on L4 or 64 on A100 bound memory. Gradients are normalized by supervised token count.

    The objective combines grouped teacher KL (85%) and next-token cross-entropy (15%).
    The dev metric for selection is KL. Agreement measures teacher top-1 agreement, not
    verified task pass rate. A baseline that beats all training steps remains the best checkpoint.
    """)
    code(optim.split("\n",1)[1])
    code('''
    globals().pop("layers",None)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)
    layers = nn.ModuleList(w.compressed(i,RANK) for i in tqdm(range(52),desc="Decoding student"))
    print("Trainable values",sum(p.numel() for p in layers.parameters()))
    settings = dict(**signature,rank=RANK,lr=LR,epochs=EPOCHS,accum=ACCUM,ce_weight=CE_WEIGHT,
                    train_size=TRAIN_LIMIT or 17010,save_every=25,eval_every={"smoke":4,"pilot":32,"full":200}[MODE])
    print("Allocated GiB",round(torch.cuda.memory_allocated()/2**30,2))
    print("Free GiB",round(torch.cuda.mem_get_info()[0]/2**30,2))
    ''')
    md("""
    ### Run or resume
    Reopen this notebook and rerun in order after a disconnect. Complete label shards are reused.
    The latest checkpoint restores adapters, AdamW and the trace cursor at an optimizer boundary.
    A new run name starts fresh with the same labels. Load checkpoints only from your own Drive.
    """)
    code('''
    best = train(w,layers,train_paths,dev_paths,RUN,settings)
    print("Best dev KL",best,"· training peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2))
    ''')
    md("""
    ## 6 · Inspect and export
    Keep the packed student archive alongside the result. The adapter tensors use
    `layers.N.adapters.*` keys. Each linear update is B × A with unit multiplier.
    Norm deltas add to the frozen centered weights. The original student and teacher are unchanged.
    Before deployment, evaluate executable tasks and check quantization or fusion effects.
    """)
    code('''
    from IPython.display import display
    import pandas as pd
    history = pd.read_json(RUN/"metrics.jsonl",lines=True)
    display(history.tail(10))
    with safe_open(RUN/"best.safetensors",framework="pt",device="cpu") as f:
        print("Selected dev metrics",json.loads(f.metadata()["metrics"]))
    print("Adapter:",RUN/"best.safetensors")
    print("Resume:",RUN/"latest.pt")
    ''')
    doc = dict(cells=cells,metadata=dict(accelerator="GPU",colab=dict(gpuType="L4",provenance=[]),
               kernelspec=dict(name="python3",display_name="Python 3",language="python")),nbformat=4,nbformat_minor=5)
    (HERE/"colab_distill_glimmer.ipynb").write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path,nargs="?",default=Path("training_data/glimmer_a100.zip"))
    generate(parser.parse_args().archive)
