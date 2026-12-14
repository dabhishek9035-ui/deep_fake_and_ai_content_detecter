"""Build the self-contained Google Colab notebook for AI text detector training (saving to Google Drive)."""
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[2]
cells = []


def cell(content, *, code=False):
    data = dict(
        cell_type="code" if code else "markdown",
        source=dedent(content).strip().splitlines(keepends=True),
        metadata={"id": f"verity-text-{len(cells)}"},
    )
    if code:
        data.update(execution_count=None, outputs=[])
    cells.append(data)


cell("""
# Verity · Train AI Document & Text Detector (DeBERTa-v3 + Stylometrics)

This notebook mounts **Google Drive** from the start and saves checkpoints, `report.json`, and the
final single-file `text_detector.pt` directly to `MyDrive/deepfake/runs/text/<RUN_NAME>/`.
Datasets (`yaful/MAGE` + multi-offset `liamdugan/raid` slices) are downloaded onto fast local Colab
disk (`/content/text_data`) so data loading stays fast without filling Drive.
""")

cell("""
%pip install -q --upgrade "protobuf>=7.36.1" "transformers>=4.44,<6" "sentencepiece>=0.2,<1" "filelock>=3.13" "pandas>=2,<4" "scikit-learn>=1.4,<2" "scipy>=1.11,<2" "pyarrow>=16" requests pypdf python-docx python-pptx
""", code=True)

cell("""
from pathlib import Path
import shutil, subprocess, sys, json, torch
from google.colab import drive

drive.mount("/content/drive")

WORK = Path("/content/verity-text-training")
WORK.mkdir(exist_ok=True)
for package in ["detector", "training", "training/text"]:
    (WORK / package).mkdir(parents=True, exist_ok=True)
    (WORK / package / "__init__.py").touch()
%cd /content/verity-text-training

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 2**30
    print(f"GPU: {props.name} ({vram_gb:.1f} GiB VRAM)")
else:
    vram_gb = 0.0
    print("No GPU detected — switch Runtime -> Change runtime type -> GPU before training.")
print("Runtime disk free (GiB):", round(shutil.disk_usage("/content").free / 2**30, 1))
""", code=True)

cell("""
## 1. Configure Drive output & dataset sizes
""")

cell("""
RUN_NAME = "verity-text-deberta-01"  # @param {type:"string"}
EPOCHS = 4  # @param {type:"integer"}
BATCH = 16  # @param {type:"integer"}
GRAD_ACCUM = 2  # @param {type:"integer"}
TRAIN_SAMPLES = 36000  # @param {type:"integer"}
VAL_SAMPLES = 4000  # @param {type:"integer"}
CAL_SAMPLES = 4000  # @param {type:"integer"}
TEST_SAMPLES = 6000  # @param {type:"integer"}
INCLUDE_RAID = True  # @param {type:"boolean"}
FINAL_EVALUATION = True  # @param {type:"boolean"}

DATA = Path("/content/text_data")
OUT = Path("/content/drive/MyDrive/deepfake/runs/text") / RUN_NAME
assert RUN_NAME and Path(RUN_NAME).name == RUN_NAME and RUN_NAME not in (".", "..")
OUT.mkdir(parents=True, exist_ok=True)
print("Drive Output:", OUT)
""", code=True)

cell("""
## 2. Install detector and text training modules
""")

for name in (
    "detector/text_extract.py",
    "detector/text_model.py",
    "training/common.py",
    "training/text/datasets.py",
    "training/text/data.py",
    "training/text/train_text.py",
):
    cell(f"%%writefile {name}\n" + (ROOT / name).read_text(encoding="utf-8"), code=True)

cell("""
## 3. Download datasets, train DeBERTa-v3 + Stylometrics, calibrate & save to Drive
""")

cell("""
assert torch.cuda.is_available(), "Select a GPU runtime before training."
args = [
    sys.executable, "-u", "-m", "training.text.train_text",
    "--data", str(DATA),
    "--output", str(OUT),
    "--epochs", str(EPOCHS),
    "--batch", str(BATCH),
    "--grad-accum", str(GRAD_ACCUM),
    "--train-samples", str(TRAIN_SAMPLES),
    "--val-samples", str(VAL_SAMPLES),
    "--cal-samples", str(CAL_SAMPLES),
    "--test-samples", str(TEST_SAMPLES),
]
if not INCLUDE_RAID:
    args += ["--no-raid"]
if FINAL_EVALUATION:
    args += ["--evaluate"]

proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=WORK)
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise subprocess.CalledProcessError(ret, args)
""", code=True)

cell("""
## 4. Inspect validation, test, and OOD GPT-4 / RAID Cohere results
""")

cell("""
import pandas as pd

report = json.loads((OUT / "report.json").read_text())
print("Winner:", report["winner"])
print("Calibration:", report["calibration"])

records = []
for split in ("validation", "test", "ood_gpt4", "ood_gpt4_para", "unseen_raid"):
    for view, pair in report.get(split, {}).items():
        for stage, m in pair.items():
            keys = [
                "auroc", "worst_auc", "balanced_accuracy_at_50", "recall_at_1pct_fpr",
                "balanced_coverage", "real_flagged", "n_real", "fake_cleared", "n_fake", "review", "brier",
            ]
            records.append(dict(split=split, view=view, stage=stage, **{k: m[k] for k in keys}))
display(pd.DataFrame(records).round(4))

print("Saved on Google Drive:")
print("  Model :", OUT / "text_detector.pt")
print("  Report:", OUT / "report.json")
""", code=True)

notebook = dict(
    nbformat=4,
    nbformat_minor=4,
    metadata=dict(
        accelerator="GPU",
        kernelspec=dict(name="python3", display_name="Python 3"),
        colab=dict(name="Verity AI Text Training"),
    ),
    cells=cells,
)
target = ROOT / "training/text/train_text_colab.ipynb"
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(target)
