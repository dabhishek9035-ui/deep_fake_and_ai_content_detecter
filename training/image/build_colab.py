"""Build the self-contained Colab notebook from the same modules exercised by tests."""
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[2]
cells = []


def cell(content, *, code=False, hidden=False):
    data = dict(cell_type="code" if code else "markdown",
                source=dedent(content).strip().splitlines(keepends=True),
                metadata={"id": f"verity-{len(cells)}"})
    if code:
        data.update(execution_count=None, outputs=[])
    if hidden:
        data["metadata"]["cellView"] = "form"
    cells.append(data)


cell("""
# Verity · Train Dual-View Forensic Detector (Schema 3)

Choose a GPU runtime (L4 or T4), review the settings below, then **Runtime → Run all**.
This notebook contains all training code. By default it uses `DATA_MODE = "hybrid"`, which
combines **Paired-v2** scenes (`sd15`, `sdxl`, `kandinsky22`, `pixart_sigma`, `flux_schnell`,
held-out `wuerstchen`) with **WildFake-Sample** diversity (GANs, Midjourney, DALL-E 2/3, Imagen,
personalized SD, and multi-domain real cameras), keeping 6 generator families and CelebA-HQ strictly
unseen until locked test evaluation.

Runs default to `/content/runs/<RUN_NAME>` on fast local SSD without requiring Google Drive OAuth.
Download `detector.pt` and `report.json` from the Colab Files panel, or enable the optional Drive
backup cell at the bottom.
""")

cell("""
%pip install -q "timm==1.0.32" "filelock>=3.13" "pandas>=2,<4" "scikit-learn>=1.4,<2" "scipy>=1.11,<2" "pyarrow>=16" requests
""", code=True)

cell("""
from pathlib import Path
import json, shutil, subprocess, sys, torch

WORK = Path("/content/verity-training")
WORK.mkdir(exist_ok=True)
for package in ["training", "training/image", "detector"]:
    (WORK / package).mkdir(parents=True, exist_ok=True)
    (WORK / package / "__init__.py").touch()
%cd /content/verity-training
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
## 1. Configure experiment

`DATA_MODE = "hybrid"` stages Paired-v2 + WildFake-Sample in parallel with SHA-256 deduplication.
`BATCH = 32` is used on L4/A100 (`>= 18 GiB` VRAM) and automatically capped at `16` on T4 GPUs.
Set `USE_DRIVE = True` only if you want checkpoints saved directly to Google Drive.
""")

cell("""
DATA_MODE = "hybrid"  # @param ["hybrid", "paired", "staged"]
RUN_NAME = "verity-v3-hybrid-02"  # @param {type:"string"}
ENCODERS = ["siglip2-b"]
EPOCHS = 6  # @param {type:"integer"}
BATCH = 32  # @param {type:"integer"}
PAIRED_SCENES = 2400  # @param {type:"integer"}
WILD_REAL = 700  # @param {type:"integer"}
WILD_FAKE = 350  # @param {type:"integer"}
USE_DRIVE = False  # @param {type:"boolean"}
FINAL_EVALUATION = True  # @param {type:"boolean"}
COMPARE_OLD = False  # @param {type:"boolean"}

if USE_DRIVE and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

DRIVE_RUNS = Path("/content/drive/MyDrive/deepfake/runs")
RUNS = DRIVE_RUNS if (USE_DRIVE or DRIVE_RUNS.exists()) else Path("/content/runs")
PILOT = DRIVE_RUNS / "convnext-pilot-01"
MANIFEST = PILOT / "cross-source/manifest.csv"
DATA = Path("/content/images")
OLD = [PILOT / "cross-source/detector.pt", PILOT / "auto-train/detector.pt"]
EFFECTIVE_BATCH = min(BATCH, 16) if (0 < vram_gb < 18.0) else BATCH
assert RUN_NAME and Path(RUN_NAME).name == RUN_NAME and RUN_NAME not in (".", "..")
OUT = RUNS / RUN_NAME
print(f"Output: {OUT} | Effective batch: {EFFECTIVE_BATCH}")
""", code=True)

cell("""
## 2. Install the training source in this runtime
""")
for name in ("detector/vision.py", "detector/model.py", "training/common.py",
             "training/image/paired.py", "training/image/hybrid.py",
             "training/image/v2_data.py", "training/image/train_v2.py"):
    cell(f"%%writefile {name}\n" + (ROOT / name).read_text(encoding="utf-8"), code=True)

cell("""
## 3. Train, calibrate, evaluate and export Schema-3 detector
""")

cell("""
assert torch.cuda.is_available(), "Select a GPU runtime before running training."
args = [
    sys.executable, "-u", "-m", "training.image.train_v2",
    "--data", str(DATA),
    "--output", str(OUT),
    "--epochs", str(EPOCHS),
    "--batch", str(EFFECTIVE_BATCH),
    "--encoders", *ENCODERS,
]
if DATA_MODE == "hybrid":
    args += [
        "--hybrid",
        "--paired-scenes", str(PAIRED_SCENES),
        "--wild-real", str(WILD_REAL),
        "--wild-fake", str(WILD_FAKE),
    ]
elif DATA_MODE == "paired":
    args += ["--paired"]
else:
    assert MANIFEST.is_file(), f"Missing {MANIFEST}"
    args += ["--manifest", str(MANIFEST)]
if FINAL_EVALUATION:
    args += ["--evaluate"]
if COMPARE_OLD:
    assert FINAL_EVALUATION and all(p.is_file() for p in OLD), "Check OLD paths and enable FINAL_EVALUATION"
    args += ["--baselines", *map(str, OLD)]
proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=WORK)
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise subprocess.CalledProcessError(ret, args)
""", code=True)

cell("""
## 4. Inspect overall, unseen-generator, and per-source results
""")

cell("""
import pandas as pd

report = json.loads((OUT / "report.json").read_text())
print("Winner:", report["winner"])
print("Calibration:", report["calibration"])
display(pd.DataFrame([{k: v for k, v in c.items() if k != "history"} for c in report["candidates"]]))

records = []
for split in ("validation", "test", "unseen"):
    for view, pair in report.get(split, {}).items():
        for stage, m in pair.items():
            keys = ["auroc", "worst_auc", "balanced_accuracy_at_50", "recall_at_1pct_fpr",
                    "balanced_coverage", "real_flagged", "n_real", "fake_cleared", "n_fake", "review", "brier"]
            records.append(dict(split=split, view=view, stage=stage, **{k: m[k] for k in keys}))
display(pd.DataFrame(records).round(4))

for view in ("original", "jpeg50", "resized"):
    cal = report.get("test", {}).get(view, {}).get("calibrated", {})
    if cal:
        src_df = pd.DataFrame.from_dict(cal["sources"], orient="index")
        src_df["error_rate"] = src_df["error"]
        print(f"\\nTest per-source breakdown ({view}, calibrated):")
        display(src_df[["label", "n", "coverage", "error_rate"]].sort_values(["label", "error_rate"], ascending=[True, False]).round(4))

if "baselines" in report:
    display(pd.DataFrame({k: v["consensus"] for k, v in report["baselines"]["views"].items()}).T)

print("Ready files:")
print("  Model :", OUT / "detector.pt")
print("  Report:", OUT / "report.json")
""", code=True)

cell("""
## 5. Optional: Copy export to Google Drive
""")

cell("""
SAVE_TO_DRIVE = False  # @param {type:"boolean"}
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    dest = Path("/content/drive/MyDrive/deepfake/runs") / RUN_NAME
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("detector.pt", "report.json", "test_predictions.csv", "manifest.csv"):
        src = OUT / fname
        if src.is_file():
            shutil.copy2(src, dest / fname)
    print("Copied artifacts to", dest)
""", code=True)

notebook = dict(
    nbformat=4, nbformat_minor=4,
    metadata=dict(
        accelerator="GPU",
        kernelspec=dict(name="python3", display_name="Python 3"),
        colab=dict(name="Verity Schema-3 training", collapsed_sections=["verity-5"]),
    ),
    cells=cells,
)
target = ROOT / "training/image/train_v2_colab.ipynb"
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(target)
