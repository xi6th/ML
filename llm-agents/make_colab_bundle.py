"""Builds what you take to Google Colab: colab/colab_bundle.zip (the code and data to upload) and
colab/train_tools_on_colab.ipynb (the notebook to open in Colab).

The bundle holds only what training and evaluation need: four scripts and the Daymark data files. It never holds .env (your Hugging Face
token), the virtual environments, checkpoints, or the 50 GB Wikipedia folder.

    python make_colab_bundle.py
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "colab"

FILES = [
    "tool_calling.py", "finetune_tools.py", "train_colab.py", "eval_tools.py",
    "data/daymark/train.jsonl", "data/daymark/val.jsonl", "data/daymark/tools.json", "data/daymark/agents.json", "data/daymark/eval_cases.json",
]


def build_bundle(root: Path = ROOT, out: Path = OUT) -> Path:
    out.mkdir(exist_ok=True)
    path = out / "colab_bundle.zip"
    missing = [f for f in FILES if not (root / f).is_file()]
    if missing:
        raise SystemExit(f"missing: {missing}. Run build_tool_data.py first if the data files are absent.")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(root / f, f)
    return path


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def notebook() -> dict:
    cells = [
        md("""
# Train Daymark's tool-calling adapter on a free Colab GPU

This fine-tunes a Qwen model (LoRA on a 4-bit copy, "QLoRA") so Daymark's agents can call tools with it, using the data the project built
(`data/daymark/train.jsonl`). **Measured: about 4.5 hours for the 3B model on a free T4** (208 s per optimizer step, 80 steps for 2 epochs). It is free but slow;
an L4 or A100 (your Google AI plan may include them) should be several times faster, and `EPOCHS = 1` halves any run.

**Before you start**
1. On your computer, in the Machine Learning folder, run `python make_colab_bundle.py`. It writes `colab/colab_bundle.zip`.
2. In Colab choose **Runtime > Change runtime type > T4 GPU**.
3. Run the cells below in order. When the upload cell asks, pick `colab_bundle.zip`.

The bundle holds only code and the Daymark training data: no `.env`, no keys, no personal data.
"""),
        code("""
import torch
assert torch.cuda.is_available(), "No GPU. Runtime > Change runtime type > T4 GPU, then run this cell again."
print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
"""),
        md("## 1. Install"),
        code("!pip install -q -U transformers peft accelerate bitsandbytes"),
        md("## 2. Upload the bundle"),
        code("""
import os, zipfile
if not os.path.exists("tool_calling.py"):
    if os.path.exists("colab_bundle.zip"):
        # In VS Code: right-click colab_bundle.zip in the Explorer > "Upload to Colab"; it lands in the server's folder and is unzipped here.
        zipfile.ZipFile("colab_bundle.zip").extractall(".")
    else:
        try:
            from google.colab import files  # Colab's own web page: pick colab_bundle.zip
            uploaded = files.upload()
            zipfile.ZipFile(next(iter(uploaded))).extractall(".")
        except Exception:
            raise RuntimeError("Put colab_bundle.zip in this server's folder (VS Code: right-click it > Upload to Colab; a local runtime: unzip it "
                               "here yourself), then run this cell again.")
print(sorted(os.listdir(".")))
"""),
        md("""
## 3. Choose the model
Set `MODEL` in the next cell. What fits a free T4 (15 GB), and what to expect (only the 3B time is measured; the others are scaled from it):

| Model | Fits a free T4? | Time for 2 epochs | Notes |
|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | easily | ~2 h on a T4 | Faster. This is the model the local baseline was measured on. |
| `Qwen/Qwen2.5-3B-Instruct` | yes | **~4.5 h on a T4 (measured)** | The default. Several times faster on an L4 or A100. |
| `Qwen/Qwen2.5-7B-Instruct` | should (4-bit, loss only on the answers) | ~10 h on a T4: not practical | Use an L4 or A100. Memory is tight and I have not run it: if it runs out of memory, lower `--max-length` or use the 3B. |
| Qwen3 / Qwen3.5 models | not yet supported | | Their chat template adds `<think>` tags that this training data does not include, so the trained model would not match how it is asked. Needs extra work first. |

Bigger models (14B and up) need a larger paid GPU, and a model you cannot run on your own laptop is of little use: your CPU runs a 7-8B model very slowly.
Train what you can run. Whatever you pick, trust the evaluation in step 5, not the training loss. (With the current trainer the training loss should start around 1 to 2 and fall. If it starts above about 5, something is wrong: stop and check.)
"""),
        code("""
MODEL = "Qwen/Qwen2.5-3B-Instruct"
EPOCHS = 2
"""),
        md("## 4. Train\nThe first line it prints shows the example and token counts. Validation loss is reported as it trains, and the best adapter is kept."),
        code("!python train_colab.py --model {MODEL} --epochs {EPOCHS}"),
        md("""
## 5. Evaluate
Runs the 43 hand-written Daymark requests on the untouched model and on your adapter, and prints both scores. **Read this before using the adapter:**
it is only an improvement if the `tools` row beats the `base` row, especially in the `all` and `OVERALL` columns.
"""),
        code("!python eval_tools.py --model {MODEL} --variants base,tools --adapter-tools checkpoints/tools_lora_colab --out checkpoints --fresh"),
        md("## 6. Download the adapter"),
        code("""
!zip -qr tools_lora_colab.zip checkpoints/tools_lora_colab
try:
    from google.colab import files
    files.download("tools_lora_colab.zip")  # Colab's own servers: your browser downloads it
except Exception:
    import os
    print("Saved at", os.path.abspath("tools_lora_colab.zip"), "- VS Code: right-click it in the Colab file view > Download. A local runtime: it is already on your machine.")
"""),
        md("""
## Back on your computer
1. Unzip it so you have `Machine Learning/checkpoints/tools_lora_colab/`.
2. Serve it with your API: `DISTILL_ADAPTER=checkpoints/tools_lora_colab python -m uvicorn api:app --host 127.0.0.1 --port 8000`. The API reads the
   base model name from `distill_meta.json`, so it loads the same model you trained on.
3. A 3B model in 32-bit floats needs about 12 GB of RAM and is slow on a CPU. The faster route is to convert the adapter to GGUF and run it through
   Ollama, which is the next step to build.

Kaggle works the same way (Notebook > Accelerator: GPU T4 x2): upload `colab_bundle.zip` as a dataset or with the upload button, and run the same cells.
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> int:
    bundle = build_bundle()
    nb = OUT / "train_tools_on_colab.ipynb"
    nb.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False), "utf-8")
    with zipfile.ZipFile(bundle) as z:
        for info in z.infolist():
            print(f"  {info.filename:<34}{info.file_size / 1024:>9.1f} KB")
    print(f"\n{bundle}  ({bundle.stat().st_size / 1e6:.2f} MB)\n{nb}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
