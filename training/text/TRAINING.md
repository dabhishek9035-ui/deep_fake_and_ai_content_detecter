# Training the Verity AI Document & Text Detector

## Overview
- **Backbone + Fusion**: `microsoft/deberta-v3-base` with masked token attention + mean pooling fused with 16 surface stylometric measurements (`TextForensicNet` in [detector/text_model.py](../../detector/text_model.py)).
- **Document Support**: Extracts text cleanly from `.docx`, `.pdf`, `.pptx`, `.ppt`, and `.txt` files ([detector/text_extract.py](../../detector/text_extract.py)) and scores up to 16 sliding 512-token chunks per document.
- **Datasets**:
  - `yaful/MAGE` (`train`, `valid` split 50/50 into `val`/`cal`, `test`, plus strictly out-of-distribution `test_ood_set_gpt` and paraphrased `test_ood_set_gpt_para`). Labels are inverted from upstream (`1=human, 0=AI` → Verity `0=human, 1=AI`) with source-polarity assertions.
  - `liamdugan/raid` sampled across byte offsets (`gpt4`, `chatgpt`, `llama-chat`, `mistral`, `mpt`, `human` + `paraphrase`/`whitespace`/`synonym`/`homoglyph` attacks; `cohere` & `cohere-chat` strictly held out in `unseen_raid`).
- **Augmentations**: Symmetric PDF line-wrap, typographic quote/dash normalization, bullet formatting, and excerpt cropping applied identically to human and AI examples.
- **Persistence**: The Colab notebook mounts Google Drive from the start (`MyDrive/deepfake/runs/text/<RUN_NAME>/`) and saves checkpoints, `report.json`, and the single-file offline bundle `text_detector.pt`.

## Run in Colab
1. Upload [train_text_colab.ipynb](train_text_colab.ipynb) to Google Colab and select a GPU runtime (T4 or L4).
2. Run all cells (`Runtime → Run all`) and grant Drive access when prompted.
3. Download `text_detector.pt` from `MyDrive/deepfake/runs/text/<RUN_NAME>/` into `models/text_detector.pt` locally.

## Regenerate Notebook & Run Tests
```powershell
.\.venv\Scripts\python.exe training/text/build_colab.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
