# Verity

Verity analyzes **still images** (JPEG, PNG, WebP) and **documents or pasted text** (`.docx`, `.pdf`, `.pptx`, `.ppt`, `.txt`) locally for signs of AI generation or manipulation. With no models installed, a fresh clone still extracts image metadata, compression/noise views, and document stylometrics; placing trained exports in `models/` enables calibrated offline classification in the browser UI and API.

**Model weights are separate.** Git ignores `*.pt` checkpoints. Put a trained image bundle at `models/detector.pt` and a trained text bundle at `models/text_detector.pt` before startup, or train them on Google Colab using [the image notebook](training/image/train_v2_colab.ipynb) and [the text notebook](training/text/train_text_colab.ipynb).

![Verity analyzer with local models loaded and bundled samples](docs/analyzer.png)

## Run locally

Run these commands in PowerShell from the project root using Python 3.11 or 3.12 (skip the first two after initial setup):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn detector.api:app --host 127.0.0.1 --port 8000
```

Open the [analyzer](http://127.0.0.1:8000/) and switch between **Image** and **Document & Text** modes, or inspect loaded model metadata at [health](http://127.0.0.1:8000/health). After dependencies and weights are installed, inference runs locally with no outbound network calls.

## Model setup

Create `models/` and copy your trusted exports there:

- **Image (`models/detector.pt`, optional `models/detector (1).pt`)**: Automatic discovery prefers newer transformer exports (Schema 2+) and skips legacy ConvNeXt bundles if both are present. Set `DETECTOR_BUNDLE` (and optionally `DETECTOR_BUNDLE_2`) to override discovery.
- **Text (`models/text_detector.pt`)**: Offline `verity_text` Schema 1 bundle (`microsoft/deberta-v3-base` with masked token attention pooling, 16-dim stylometric fusion, and packed SentencePiece tokenizer assets). Set `TEXT_DETECTOR_BUNDLE` to override discovery (or set it to an empty string to disable text model loading).

| Modality | Export schema | Model architecture & input |
| --- | --- | --- |
| Image | 3 | SigLIP 2 ViT-B/16 dual-view (resized global + native patch) with SRM/FFT forensic branch |
| Image | 2 | Resized full image with transformer patch statistics |
| Image | 1 | 224 × 224 center crop for ConvNeXt-Tiny (legacy) |
| Text | 1 | DeBERTa-v3-base (512-token sliding chunks, FP32 master weights) + 16 stylometric features |

Restart Uvicorn after changing model paths or environment variables. Configured missing or incompatible bundles fail startup; when unconfigured, Verity returns forensic/stylometric measurements with a null score and `INCONCLUSIVE_MANUAL_REVIEW`.

## Reading a scan

Verity applies each bundle's saved preprocessing and temperature/offset calibration, then maps calibrated probabilities (`P(AI or manipulated)`) to three conservative decision bands:

| Model scores | Verdict |
| --- | --- |
| All below 30% | Likely authentic |
| All above 70% | Likely AI or manipulated |
| 30%–70%, multi-model disagreement, `< 30` words (text), or no model loaded | Needs review |

- **Image forensics**: After EXIF orientation and RGB conversion, noise residual, high-frequency energy, and JPEG recompression views use a central native-resolution region up to 768 × 768 pixels. These amplified views are visual aids only and do not alter the score; Content Credentials (C2PA) are unchecked. Models can miss localized edits outside the crop and can err even when they agree.
- **Document & text analysis**: Extracts clean text from `.docx`, `.pdf`, `.pptx`, legacy `.ppt` (OLE2 stream extraction), and `.txt` (or pasted UTF-8 text), computes 16 stylometric metrics (lexical diversity RTTR, sentence length burstiness, function-word and punctuation ratios), and aggregates calibrated logits across 512-token sliding chunks. Documents under `30` words automatically stay in review.

## Latest Colab benchmarks

Evaluated from held-out calibration and test runs exported to Google Drive:

### Image detector (`verity-v3-hybrid-02` — Schema 3 SigLIP 2 ViT-B/16, Epoch 4)

| Split | View | AUROC | Worst pair AUC | Bal acc | Coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| `validation` | `original` (calibrated) | `0.9970` | `0.9877` | `96.7%` | `99.3%` |
| `test` | `original` (calibrated) | `0.9941` | `0.9465` | `96.5%` | `99.6%` |
| `test` | `jpeg50` (calibrated) | `0.9927` | `0.9301` | `96.4%` | `99.6%` |
| `test` | `resized` (calibrated) | `0.9906` | `0.8988` | `96.3%` | `99.7%` |
| `unseen` | `original` (calibrated) | `0.9870` | `0.9465` | `94.1%` | `99.4%` |

Known image caveat: high generator recall overall, with elevated misses on `wild_gigagan` (`33.7%` error on `original` test).

### Text detector (`verity-text-deberta-01` — DeBERTa-v3-base + Stylometrics, Epoch 4)

| Split | View | AUROC | Worst pair AUC | Bal acc | Coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| `validation` | `clean` (calibrated) | `0.9724` | `0.5986` | `91.0%` | `95.6%` |
| `test` | `clean` (calibrated) | `0.9719` | `0.5230` | `90.9%` | `96.0%` |
| `test` | `pdf_wrap` (calibrated) | `0.9655` | `0.5146` | `90.8%` | `95.9%` |
| `test` | `short_excerpt` (calibrated) | `0.9712` | `0.5683` | `90.6%` | `95.7%` |
| `unseen_raid` | `clean` (calibrated, Cohere synonym) | `0.9790` | `0.9009` | `91.7%` | `96.6%` |
| `ood_gpt4` | `clean` / `short_excerpt` (calibrated) | `0.9008` / `0.9283` | `0.4943` / `0.6388` | `75.6%` / `78.2%` | `96.9%` / `97.1%` |

Known text caveats: strong unseen adversarial performance on `raid/cohere-chat_synonym` (`2.2%` miss rate), while OOD unseen spoken-dialogue and short news human slices (`mage/dialogsum_human` `93.8%` FP, `mage/cnn_human` `76.0%` FP) had high false-positive rates compared to `mage/imdb_human` (`8.0%`) and `mage/pubmed_human` (`10.0%`).

## API and privacy

Browse [interactive API docs](http://127.0.0.1:8000/docs) or call the endpoints from PowerShell:

```powershell
# Analyze an image
curl.exe -F "file=@web/assets/samples/tiger.jpg" -F "return_heatmaps=false" http://127.0.0.1:8000/analyze

# Analyze a document (.docx, .pdf, .pptx, .ppt, .txt)
curl.exe -F "file=@sample.pdf" http://127.0.0.1:8000/analyze-text

# Analyze pasted text
curl.exe -F "text=Paste at least thirty words of sample prose here..." http://127.0.0.1:8000/analyze-text
```

- **`POST /analyze`**: Multipart `file` up to 20,000,000 bytes and 24,000,000 pixels (animated images rejected); `return_heatmaps` defaults to `true`. For two image models, `final_score` is the uncalibrated arithmetic mean while `verdict` enforces dual-model consensus.
- **`POST /analyze-text`**: Accepts either a multipart document `file` (`.txt`, `.docx`, `.pdf`, `.pptx`, `.ppt`, up to 20,000,000 bytes) or form `text` (up to 500,000 extracted characters; provide one or the other, not both). Returns `final_score`, `verdict`, `model_results`, per-chunk `chunks`, `stylometrics`, and `file_context`.
- **Privacy**: Uploads may spool in temporary request buffers; Verity keeps no database or scan archive. Recent scan history stays in browser tab memory until cleared or closed. Bind to `127.0.0.1` for personal local use.

## Training

Training scripts save checkpoints, `report.json`, and verified CPU-loadable exports directly to your chosen output directory (configured to Google Drive in the Colab notebooks so runs survive session disconnects).

- **Image pipeline**: [Image Colab notebook](training/image/train_v2_colab.ipynb) and [Image retraining guide](training/image/RETRAINING.md) (`training/image/train_v2.py` — pinned hybrid paired + wild datasets, dual-view SigLIP 2 + SRM/FFT forensic fusion, source-balanced worst-pair selection, post-hoc calibration).
- **Text pipeline**: [Text Colab notebook](training/text/train_text_colab.ipynb) and [Text training guide](training/text/TRAINING.md) (`training/text/train_text.py` — pinned `yaful/MAGE` with verified label inversion + `liamdugan/raid` multi-offset sampling, SHA-256 deduplication, symmetric PDF/PPTX extraction-noise augmentation, FP32 master weights with BF16 autocast when supported, and Drive persistence).
- **Legacy image code**: Archived in [training/legacy/](training/legacy/) (`train_auto.py`, `train_detector_colab.ipynb`, `COLAB_CONTEXT.md`).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Model integration checks use whichever local exports exist in `models/` and skip absent ones. Install `training/requirements.txt` to run training tests (including `VERITY_TRAIN_SMOKE=1` for training smoke coverage).

## Project structure

- [detector/](detector/) — FastAPI service (`api.py`), image forensics & model loader (`forensics.py`, `model.py`, `vision.py`), and document extractors + text model loader (`text_extract.py`, `text_model.py`).
- [web/](web/) — Browser UI (`index.html`, `assets/app.js`, `assets/style.css`), sample images, and bundled fonts.
- [training/](training/) — Shared utilities (`common.py`), [image training](training/image/), [text training](training/text/), and [legacy](training/legacy/).
- [tests/](tests/) — API (`test_api.py`), image/training (`test_training.py`), and document/text (`test_text.py`) test suites.
- `models/` — Local directory for ignored `.pt` bundles (`detector.pt`, `text_detector.pt`).

## Assets and licenses

- Review upstream training datasets' licenses and use restrictions before redistributing trained weights.
- The scan artwork, portrait, and cityscape samples were generated for this project. Photographic samples use the [Pexels license](https://www.pexels.com/license/) and are bundled at 1200 px wide: [Landscape](https://www.pexels.com/photo/1666021/) by Philip Ackermann, [Wildlife](https://www.pexels.com/photo/145939/) by Mathias Appel, and [Sunset](https://www.pexels.com/photo/3209168/) by Aleksandar Pasaric.
- [Geist](https://github.com/vercel/geist-font) is bundled under the [SIL Open Font License](web/assets/fonts/OFL.txt).
