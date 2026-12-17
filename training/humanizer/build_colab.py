"""Embed reviewed source in an uploadable Colab notebook. No repo access required."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = []


def cell(text, kind="code"):
    entry = {"cell_type": kind, "source": text.strip().splitlines(keepends=True),
             "metadata": {"id": f"verity-edit-{len(cells)}"}}
    if kind == "code":
        entry.update(execution_count=None, outputs=[])
    cells.append(entry)


cell("""# Verity | English prose editor

Run once on an A100 or L4. This trains a new LoRA adapter for Qwen3-4B-Instruct-2507.
The training examples come from versioned public datasets and generated variants. The notebook uses temporary runtime storage.
Keep the ZIP download before ending the session. It includes the weights, evaluation, provenance and base-model revision.
The last cell compares LoRA strength on separate editing prompts and downloads the results as JSON.

- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [CoEdIT by Raheja et al.](https://aclanthology.org/2023.findings-emnlp.350/)
- [GoHumanize team, Open Humanizer Dataset](https://doi.org/10.5281/zenodo.22843083), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Only the modern portion is used, with sentence alignment and filters.

The same source passage goes to the base and the adapter. Inspect comparison.json for changes to meaning or voice.
""", "markdown")
cell("""
import os, subprocess, sys, re, time
from pathlib import Path
device = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True)
print(device, flush=True)
assert re.search(r"\\b(A100|L4)\\b", device), "Change runtime type to A100 or L4."
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.57.3,<6", "peft>=0.18.0,<1", "accelerate>=1.11,<2", "safetensors>=0.5"])
""")
for filename in ("data.py", "train.py", "strength.py"):
    cell(f"%%writefile {filename}\n" + (HERE / filename).read_text(encoding="utf-8"))
cell("""
run_dir = Path("/content") / time.strftime("verity-run-%Y%m%d-%H%M%S")
# A separate Python process uses the installed library versions and releases GPU memory on exit.
command = [sys.executable, "-u", "-c", "import train, sys; train.train(sys.argv[1])", str(run_dir)]
with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as worker:
    for line in worker.stdout:
        print(line, end="", flush=True)
    if worker.wait():
        raise RuntimeError("Training stopped. See the log above.")
""")
cell("""
from google.colab import files
import json, hashlib
archive = run_dir / "verity-humanizer.zip"
summary = json.loads((run_dir / "verity-humanizer/report.json").read_text())
print(summary["gpu"], summary["selected_step"], summary["validation_loss"], flush=True)
print("Test NLL", summary["test_loss_base"], summary["test_loss_adapter"], flush=True)
print(summary["metrics"], flush=True)
print("ZIP SHA-256", hashlib.sha256(archive.read_bytes()).hexdigest(), flush=True)
files.download(str(archive))
""")
cell("""
import subprocess, sys
from google.colab import files
cmd = [sys.executable, "-u", "-c", "import strength, sys; strength.run_sweep(sys.argv[1])", str(run_dir / "verity-humanizer")]
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as job:
    for line in job.stdout:
        print(line, end="", flush=True)
    if job.wait():
        raise RuntimeError("See evaluation log")
files.download(str(run_dir / "verity-strength.json"))
""")


def write_notebook(name, gpu):
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"accelerator": "GPU", "colab": {"gpuType": gpu, "provenance": []},
                              "kernelspec": {"name": "python3", "display_name": "Python 3"}})
    for c in cells:
        c["id"] = c["metadata"]["id"]
    path = HERE / name
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)


write_notebook("train_humanizer_colab.ipynb", "A100")
gpu_setup = "".join(cells[1]["source"])
cells = []
cell("""# Verity English editor | Continue V1 on an L4 or A100

Run all cells and select the original **verity-humanizer.zip** when prompted. The upload goes to this
temporary runtime. This notebook verifies its checksum and trains from the saved adapter with a fresh
optimizer. It compares both adapters on the same held-out examples, then downloads **verity-humanizer-v2.zip**.
Keep the new ZIP before releasing compute. The penultimate cell can repeat the ZIP download.
The last cell evaluates the same weights at 65% strength and downloads that exploratory comparison separately.

The frozen base is [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
Training uses original editing practice, [CoEdIT](https://huggingface.co/datasets/grammarly/coedit)
and [GoHumanize](https://doi.org/10.5281/zenodo.22843083) with the [NLI reviewer](https://huggingface.co/cross-encoder/nli-deberta-v3-small).
""","markdown")
cell(gpu_setup.replace('"safetensors>=0.5"', '"safetensors>=0.5", "sentencepiece"'))
cell("""
from google.colab import files
import hashlib
parent = Path("/content/verity-humanizer.zip")
expected = "fffc8d67ba7c2b38fb8770e16adb3e14be3874508b588d634b2140655313fc37"
if not parent.exists() or hashlib.sha256(parent.read_bytes()).hexdigest() != expected:
    print("Select the original verity-humanizer.zip",flush=True)
    uploaded = files.upload()
    if len(uploaded)!=1:
        raise ValueError("Please select one V1 ZIP.")
    parent = Path(next(iter(uploaded))).resolve()
    del uploaded
assert hashlib.sha256(parent.read_bytes()).hexdigest() == expected, "Incorrect V1 ZIP."
print("Verified parent", parent.name, flush=True)
""")
for filename in ("data.py","train.py","strength.py","practice.py","guard.py","challenge.py","continue_training.py"):
    cell(f"%%writefile {filename}\n" + (HERE / filename).read_text(encoding="utf-8"))
    cells[-1]["metadata"]["cellView"] = "form"
cell("""
run_dir = Path("/content") / time.strftime("verity-v2-%Y%m%d-%H%M%S")
cmd = [sys.executable, "-u", "continue_training.py", str(run_dir), str(parent)]
with subprocess.Popen(cmd, stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
    for line in proc.stdout:
        print(line,end="",flush=True)
    if proc.wait():
        raise RuntimeError("See V2 training output above.")
""")
cell("""
archive = run_dir / "verity-humanizer-v2.zip"
print("V2 ZIP SHA-256", hashlib.sha256(archive.read_bytes()).hexdigest(), flush=True)
files.download(str(archive))
""")
cell('''
# Exploratory V2 comparison at the previous default strength. No training or weight changes.
program = """
import json, sys, torch
from pathlib import Path
import continue_training as c
root=Path(sys.argv[1])
folder=root/'verity-humanizer'
rows=json.loads((folder/'comparison.json').read_text())
judge=c.NLIReviewer()
tok=c.AutoTokenizer.from_pretrained(c.MODEL,revision=c.REVISION,padding_side='left',local_files_only=True)
base=c.AutoModelForCausalLM.from_pretrained(c.MODEL,revision=c.REVISION,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,use_safetensors=True)
model=c.PeftModel.from_pretrained(base,str(folder)).eval()
metrics=c.compare(model,tok,rows,'v2_reduced',0.65,judge)
print('V2 reduced',metrics,flush=True)
(root/'v2-reduced.json').write_text(json.dumps(dict(metrics=metrics,rows=rows),ensure_ascii=False))
"""
with subprocess.Popen([sys.executable, "-u", "-c", program, str(run_dir)], stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as job:
    for line in job.stdout:
        print(line,end="",flush=True)
    if job.wait():
        raise RuntimeError("See comparison log")
files.download(str(run_dir / "v2-reduced.json"))
''')
write_notebook("continue_humanizer_v2.ipynb","A100")
cells = []
cell("""# Try the Verity English prose editor

Use an L4 or A100 and run the cells in order. When prompted, upload the **verity-humanizer-v2.zip** or **verity-humanizer.zip**
export from training. The notebook fetches the pinned [Qwen base](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
and loads the adapter once. It does no training. Only upload an archive you trust.

Use the form at the end to edit one passage at a time. Text is processed by your Colab runtime.
Use non-sensitive examples and check the output for changes in meaning. Disconnect when finished
to avoid further GPU usage.
""", "markdown")
cell("""
#@title 1. Set up the editor on a fresh GPU runtime
from pathlib import Path
import os, subprocess, sys, re
device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
assert re.search(r"\\b(A100|L4)\\b", device), "Select an L4 or A100 in Runtime > Change runtime type."
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.57.3,<6", "peft>=0.18.0,<1", "accelerate>=1.11,<2", "safetensors>=0.5", "ipywidgets>=7.7,<9"])
Path("verity_local_editor").mkdir(exist_ok=True)
""")
for filename in ("data.py", "train.py", "strength.py", "guard.py", "rewrite.py"):
    cell(f"%%writefile verity_local_editor/{filename}\n" + (HERE / filename).read_text(encoding="utf-8"))
    cells[-1]["metadata"]["cellView"] = "form"
cell("""
#@title 2. Upload the saved adapter ZIP and load the editor
import hashlib, io, tempfile, zipfile
from google.colab import files
from verity_local_editor.rewrite import load_model, rewrite, DEFAULT_STRENGTH
from verity_local_editor.strength import apply_strength

def upload_adapter():
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("Select one verity-humanizer.zip export")
    payload = next(iter(uploaded.values()))
    print("ZIP SHA-256", hashlib.sha256(payload).hexdigest())
    destination = Path(tempfile.mkdtemp(prefix="verity-adapter-"))
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for filename, limit in [("adapter_model.safetensors", 256 << 20),
                                ("adapter_config.json", 1 << 20), ("report.json", 1 << 20)]:
            info = archive.getinfo("verity-humanizer/" + filename)
            if info.file_size > limit:
                raise ValueError("Unexpected file size for " + filename)
            (destination / filename).write_bytes(archive.read(info))
    return destination

model, tokenizer = load_model(upload_adapter())
print("Editor V",model.verity_version," ready. Use the form below.",sep="")
""")
cell("""
#@title 3. Edit a passage
import ipywidgets as widgets
from IPython.display import display
passage = widgets.Textarea(value="Due to the fact that the weather was bad, we made the decision to postpone our hike until Friday.",
    layout=widgets.Layout(width="100%", height="140px"))
scale = widgets.Dropdown(options=[("Reduced (0.65)", DEFAULT_STRENGTH), ("Full adapter (1.0)", 1.0),
                                  ("Base model (0.0)", 0.0)], description="Setting")
scale.value = model.verity_strength
button = widgets.Button(description="Edit passage", button_style="primary")
result = widgets.Output()

def edit_clicked(_):
    button.disabled = True
    try:
        with result:
            result.clear_output(wait=True)
            apply_strength(model, scale.value)
            response = rewrite(model, tokenizer, passage.value)
            if response["warnings"]:
                print("Kept original text where checks failed for " + ", ".join(response["warnings"]) + ".")
            elif not response["changed"]:
                print("No change suggested.")
            print(response["text"])
    finally:
        button.disabled = False

button.on_click(edit_clicked)
display(passage, scale, button, result)
""")
write_notebook("try_humanizer_colab.ipynb", "L4")
