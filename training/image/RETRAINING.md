# Retraining Verity

## Run in Colab

Upload [train_v2_colab.ipynb](train_v2_colab.ipynb) to [Colab](https://colab.research.google.com/), select a GPU runtime (L4 or T4) and run all cells. The notebook embeds the full Schema-3 project source (`detector/vision.py`, `training/common.py`, `training/image/hybrid.py`, `training/image/train_v2.py`) and writes outputs to `/content/runs/<RUN_NAME>` by default (no Google Drive OAuth required unless `USE_DRIVE = True` or `SAVE_TO_DRIVE = True`).

- **Hybrid data (default)**: `DATA_MODE = "hybrid"` stages **Paired-v2** (`Shanmuk4622/ai-detection-dataset-v2`) plus **WildFake-Sample** (`buxtcodes/WildFake-Sample`) in parallel with SHA-256 deduplication across splits. Six generators (`wuerstchen`, `wild_dalle3`, `wild_imagen`, `wild_gigagan`, `wild_stargan`, `wild_mae`) and `wild_celebahq` are kept strictly out of training.
- **Schema-3 architecture**: `ForensicNet` combines a dual-view ViT (`siglip2-b` global resized image + native-resolution gradient-selected patch, 4-depth `std_mean` + attention pooling) with fixed SRM high-pass residual convolutions and a 2D FFT radial/directional spectrum branch. Epoch 1 warms up the forensic stem and head with the ViT frozen; epochs 2–8 fine-tune the top third of ViT blocks jointly with EMA (`decay=0.992`) and online scale/resampling/codec augmentation.
- **Calibration & export**: Fits regularized source-balanced Platt scaling (`temperature`, `offset`) across `original`, `jpeg50`, and `resized` calibration views, verifies CPU reload via `ForensicVisionDetector`, and writes `detector.pt` (Schema 3) and `report.json`.

## Local usage and tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r training/requirements.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe -m training.image.train_v2 --manifest .\manifest.csv --data .\images --output .\runs\verity-03 --encoders siglip2-b --batch 6
$env:VERITY_TRAIN_SMOKE = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Regenerate the Colab notebook after editing training or model files:

```powershell
.\.venv\Scripts\python.exe training/image/build_colab.py
```

## What the old results tell us

The two supplied files are distinct ConvNeXt-Tiny exports. Model A selected epoch zero, consistent with the earlier search retaining its starting weights. Model B selected epoch three. Both use one center crop. On the five bundled examples, every calibrated score landed in the 30–70% review band.

The positive-logit threshold for 70% is `temperature × log(0.7 / 0.3)` in the old exports. This is about **3.59** for A and **6.11** for B. Their temperatures compress the displayed range, and the app requires both models to cross the same boundary. A positive temperature rescales scores while preserving each model's ranking. Removing it can increase coverage while also increasing false accusations. Five samples cannot isolate the cause or measure accuracy.

## What to compare

| Choice | Potential gain | Cost or failure mode | How the trainer handles it |
| --- | --- | --- | --- |
| SigLIP 2 Base, 12 blocks at 256 px | Pretrained visual features and manageable inference | Web content can correlate with labels | Paired scenes and source-balanced loss |
| SigLIP 2 Large, 24 blocks at 256 px | Test a deeper representation at the same resolution | Roughly 316M parameters versus 93M, larger export and slower CPU use | Compare on the identical splits and prefer the earlier candidate within 0.005 of the best validation score |
| SigLIP 2 Base at 384 px | More spatial tokens for fine texture | 576 tokens versus 256 and more attention work | Separate resolution experiment |
| DINOv2 Base at 280 px | Self-supervised features with different pretraining | May underperform on this task | Same classifier and evaluation pipeline |
| Frozen encoder with a linear head or a 128-unit MLP | Train quickly with a limited number of independent scenes | Frozen features may omit useful forensic traces. An MLP may overfit. | Cache the encoder once, compare heads and stop after validation stalls |
| Full image resized to a square | Include edges and background missed by the old crop | Distorts wide images and attenuates fine details | Include compressed and downsampled evaluations. Test native-resolution tiles separately if localized edits become the target. |
| Paired and equally processed scenes | Reduce shortcuts from subjects, dimensions and codec | All examples in this corpus share one processing pipeline | Test fresh cameras, generators and messaging-app exports before deployment |

The encoder is frozen. Each head learns from patch-token means and standard deviations at the middle and last blocks. Statistics for standardization come from training images only. The two heads use AdamW, gradient clipping, early stopping and the same training examples. Every class gets half the loss weight, distributed evenly among its sources. A clean example and one deterministic augmented version share its contribution. The JPEG quality, resampling, maximum side length and flip are shared within a scene group. This preserves comparability but gives less augmentation diversity than online fine-tuning.

The approach draws on [B-Free, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Guillaro_A_Bias-Free_Training_Paradigm_for_More_General_AI-generated_Image_Detection_CVPR_2025_paper.html) for alignment and [TAP, CVPR Workshops 2026](https://arxiv.org/abs/2604.26772) for comparing pretrained encoders and patch representations. Our implementation uses statistical pooling. It does not reproduce either paper's training setup or imply their reported performance. The [SigLIP 2 Base](https://huggingface.co/timm/vit_base_patch16_siglip_256.v2_webli) and [Large](https://huggingface.co/timm/vit_large_patch16_siglip_256.v2_webli) image encoders use the same resolution for the depth comparison.

## Paired split design

The staged index has 10,000 source scenes, one photograph and six generated images per scene. The loader uses the upstream train and test assignments and divides validation scenes by a deterministic hash. It keeps all selected variants of a scene together and checks image hashes. Exact hash checks cannot find unrelated re-encodings or undeclared duplicates. Pretraining may also overlap the source photographs.

| Purpose | Scenes | Selected images | Generators included alongside the photos |
| --- | ---: | ---: | --- |
| Fit classifier | 7,056 | 28,224 | SD 1.5, Kandinsky 2.2, PixArt Sigma |
| Choose classifier | 723 | 3,615 | Training generators and SDXL |
| Fit calibration | 723 | 3,615 | Same families as validation, separate scenes |
| Locked test | 1,498 | 10,486 | All six, including FLUX Schnell and Würstchen |

The full test has six generated examples for every photograph. A model always predicting synthetic would get 85.7% raw accuracy and only 50% balanced accuracy. Compare balanced accuracy, both class error rates and generator-specific performance. The `unseen` report contains the two held-out generators versus the test photos. These generators are held out for this training procedure only. The old training script included FLUX Schnell, so this is not an unseen-generator comparison for both generations of detector.

## Selection and deployment

Each validation view gets a score halfway between the mean and the minimum AUROC across every real-source and fake-source pairing. The lowest score across original, JPEG quality 50, and 320-pixel thumbnail plus JPEG quality 75 determines selection. This is a ranking objective. A small, noisy source can dominate it. Examine the individual source counts and scores in the report.

The winner receives a positive scale and intercept fitted by source-balanced log loss on calibration scenes. Schema 2 computes `sigmoid(logit / temperature + offset)`. Its reference class prior is 50%. The observed prevalence in a particular upload stream can differ. Review calibration, raw versus calibrated balanced accuracy, and Brier score on the deployment mix.

- **Weak ranking on fresh sources** calls for more varied, correctly labeled scenes. If both heads plateau across multiple independent validation sets, compare adapting only the last encoder blocks against this frozen baseline in a separate experiment.
- **Strong ranking with many reviews** calls for inspecting calibration and the costs of false flags and false clearances. The `review_policies` table compares three candidate bands. The deployed 30/70 policy stays unchanged. Choose any new policy on validation and check it on fresh data.
- **Weak performance after compression** calls for collecting actual shared images from the target platforms. Preserve both versions of each original in the same split.
- **Face swaps, inpainting or video** need separate labels, matched originals and edits, and identity- or video-disjoint tests. The paired training corpus targets fully generated still images.

For a local trial on Windows, run from the project root with the existing virtual environment. Set only one bundle so the original checkpoints cannot veto the new one.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:DETECTOR_BUNDLE = (Resolve-Path .\models\verity-v2.pt).Path
Remove-Item Env:DETECTOR_BUNDLE_2 -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m uvicorn detector.api:app --host 127.0.0.1 --port 8001
```

Save the new export as `models/verity-v2.pt` for that command. Open [the trial server](http://127.0.0.1:8001/) and check the model name and input size in the status dialog.

## Local training and tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r training/requirements.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe -m training.train_v2 --manifest .\manifest.csv --data .\images --output .\runs\verity-01 --encoders siglip2-b --batch 6
$env:VERITY_TRAIN_SMOKE = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Use `--paired` in place of `--manifest .\manifest.csv` to stage the public dataset. Add `--evaluate --baselines .\models\detector.pt ".\models\detector (1).pt"` for the locked comparison. The optional training smoke test downloads the Base encoder if absent, fits on 32 artificial fixtures and discards its weights. Those scores have no accuracy interpretation. Regenerate the notebook after source changes with `python training/build_colab.py`.
