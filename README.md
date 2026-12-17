# Verity

Verity checks images and documents for signs of AI generation and suggests clearer wording for English prose. A single FastAPI server runs the browser interface and all three models. After setup, scans and rewrites run offline.

| Tool | Input | Result |
| --- | --- | --- |
| [Image analyzer](http://127.0.0.1:8000/#analyze) | JPEG, PNG or WebP | Model scores, image metadata, noise and compression views |
| [Text & documents](http://127.0.0.1:8000/#text) | Pasted text, DOCX, PDF, PPTX, PPT or TXT | Passage scores, writing statistics and a document verdict |
| [Humanizer V2](http://127.0.0.1:8000/#humanizer) | English prose | An editable source and a suggested rewrite with highlighted changes |

**Model weights are separate.** A fresh clone can inspect image metadata and extract document text and writing statistics. Install the [detector exports](#model-setup) for classification or the [V2 adapter and Qwen base](#text-humanizer-v2) for rewriting. Each tool works independently.

![Verity image analyzer with the Text & documents tab, Humanizer navigation and three models online](docs/analyzer.png)

## Run locally

Use Python 3.11 or 3.12 and PowerShell from the project root. Create the environment once. For the full app, install `requirements-humanizer.txt` as shown below. For detection alone, substitute `requirements.txt`. Use a CUDA-enabled build of PyTorch for NVIDIA acceleration.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-humanizer.txt
```

Place the model files as described below, then start the server. On later runs, this is the only command you need.

```powershell
.\.venv\Scripts\python.exe -m uvicorn detector.api:app --host 127.0.0.1 --port 8000
```

Open [Verity](http://127.0.0.1:8000/). Select the model count in the header to inspect the loaded models, or open [`/health`](http://127.0.0.1:8000/health). The detectors load at startup. The humanizer loads on its first request, so seeing **2 models online** before the first rewrite is normal when both detectors are installed. Press **Ctrl+C** in the server terminal to stop Verity.

## Model setup

Copy trusted detector exports into `models/`. The full installation has this layout. Git ignores the weights under `models/` and `runs/`.

```text
models/
  detector.pt
  text_detector.pt
runs/humanizer/
  qwen-base/                    # 11 files managed by download_base
  v2/verity-humanizer/
    adapter_config.json
    adapter_model.safetensors
    report.json
```

- **Image detection** uses `models/detector.pt` and optionally `models/detector (1).pt`. Automatic discovery prefers transformer exports (Schema 2+) and skips legacy ConvNeXt bundles if both are present. Set `DETECTOR_BUNDLE` and optionally `DETECTOR_BUNDLE_2` to override discovery.
- **Text detection** uses `models/text_detector.pt`. The `verity_text` bundle includes the SentencePiece tokenizer, masked token attention pooling and 16 stylometric features. Set `TEXT_DETECTOR_BUNDLE` to override discovery or set it to an empty string to disable the text detector.

| Modality | Export schema | Model architecture & input |
| --- | --- | --- |
| Image | 3 | SigLIP 2 ViT-B/16 dual-view (resized global + native patch) with SRM/FFT forensic branch |
| Image | 2 | Resized full image with transformer patch statistics |
| Image | 1 | 224 × 224 center crop for ConvNeXt-Tiny (legacy) |
| Text | 1 | DeBERTa-v3-base (512-token sliding chunks, FP32 master weights) + 16 stylometric features |

Restart Uvicorn after changing model paths or environment variables. An explicitly configured missing or incompatible detector bundle can prevent startup. Without a configured detector, Verity returns measurements with a null score and `INCONCLUSIVE_MANUAL_REVIEW`.

## Text humanizer V2

Open [Humanizer](http://127.0.0.1:8000/#humanizer), choose **Try a sample** or paste a passage, then select **Humanize** or press **Ctrl+Enter** (**⌘+Enter** on Mac). Compare the suggestion with your original, toggle **Highlight edits**, then copy the result or download a TXT file. You can switch tabs while it runs. Rewrites stay out of scan history.

![Live V2 rewrite showing the original hike invitation and a shorter draft that retains Friday and 12 replies](docs/humanizer.png)

**Review the suggestion before sharing.** V2 can change meaning or edit already clear prose. If it detects a changed number, quotation or other protected detail, it keeps the affected original paragraph and reports a warning. A change in paragraph count restores the whole original. Check names, claims and tone even when there are no warnings.

### Install the editor

V2 combines the Qwen3-4B-Instruct-2507 decoder-only Transformer with a fine-tuned LoRA adapter. The adapter contains the learned changes. You need the base weights and the V2 export for inference. V1 is only needed to [train V2](training/humanizer/README.md#train-in-colab).

With the full dependencies installed, run these commands once. The example assumes a trusted `verity-humanizer-v2.zip` in your Downloads folder. Skip extraction if the adapter already matches the layout above.

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\verity-humanizer-v2.zip" -DestinationPath .\runs\humanizer\v2
.\.venv\Scripts\python.exe -m training.humanizer.download_base
```

The downloader fetches about 8.1 GB over HTTPS and checks all 11 files against the pinned revision. It installs each file only after its checksum matches. The app reads from `runs/humanizer/qwen-base/` and `runs/humanizer/v2/verity-humanizer/` by default. To use existing files elsewhere, set `HUMANIZER_BASE` and `HUMANIZER_ADAPTER` before starting Uvicorn.

### Resume a download or check readiness

If Hugging Face reports `CAS Client Error` or `File reconstruction error`, let the failed transfer stop. Run the project downloader below. It bypasses Xet, reuses completed blocks and retries interrupted transfers. Keep the partial files in place and run one downloader at a time.

```powershell
# Resume with fewer simultaneous connections
.\.venv\Scripts\python.exe -m training.humanizer.download_base --workers 4

# Check all base files offline
.\.venv\Scripts\python.exe -m training.humanizer.download_base --verify-only

# Inspect the editor while Verity is running
(Invoke-RestMethod http://127.0.0.1:8000/health).humanizer
```

| `humanizer.state` | What to do |
| --- | --- |
| `unavailable` | Read `message`. Check the adapter path, dependencies and base download. The open editor checks again every 30 seconds while visible. |
| `installed` | Submit a passage to load V2. |
| `loading` | Wait for the first rewrite to finish. |
| `ready` | The model is loaded. Check `runtime` for CPU, CUDA or 4-bit CUDA. |
| `failed` | Check the server log, verify the base files and available memory, then retry. |

### Local performance

On an RTX 4050 Laptop GPU with 6 GiB of memory, the [sample API request](#api-and-privacy) took **39.5 seconds** including model loading and **6.7 seconds** when repeated with V2 already loaded. The 38-word, two-paragraph sample in the screenshot took **9.6 seconds**. These are individual measurements with both detectors loaded. Timing varies with hardware and output length.

Verity uses 4-bit NF4 weights on CUDA GPUs with less than 12 GiB of memory. This saves GPU memory and can change wording compared with the Colab evaluation. CPU inference uses float32 and needs substantially more system memory.

## Reading a scan

Verity applies each bundle's saved preprocessing and calibration before assigning a verdict. The following bands apply to detector scores only.

| Model scores | Verdict |
| --- | --- |
| All below 30% | Likely authentic |
| All above 70% | Likely AI or manipulated |
| 30%–70%, multi-model disagreement, `< 30` words (text), or no model loaded | Needs review |

- **Image forensics** show noise, high-frequency energy and JPEG recompression in a central region up to 768 × 768 pixels. These views do not affect the score. Verity does not check Content Credentials (C2PA). Models may miss localized edits.
- **Text analysis** combines 16 writing statistics with scores from overlapping 512-token passages. It requires selectable text in documents. Scans with fewer than 30 words always receive a review verdict.

## Latest Colab benchmarks

### Humanizer V2

The L4 run used 1,565 training examples. Validation selected update 68 of 137. The comparison below uses the same 152 evaluation passages and the same paragraph checks for both adapters.

| Check | V1 at 0.65 strength | V2 at 1.0 strength |
| --- | ---: | ---: |
| Wordy passages meeting the target edit criteria | 18/40 | **30/40** |
| Already clear passages left unchanged | **29/32** | 26/32 |
| Edit F1 on 40 new CoEdIT examples | 0.233 | 0.272 |
| Edit F1 on 40 prior test examples | 0.333 | 0.336 |

V2 removed more of the targeted wordy phrases, but it also changed 6 clear passages where V1 changed 3. The target check requires removing the phrase, passing the preservation checks and matching some of the reference edits. Edit F1 measures overlap with one reference rewrite. These tests do not establish that readers prefer the result or that every fact survives. See the [evaluation method and results](training/humanizer/README.md#v2-results-from-the-l4-run).

### Image detector (`verity-v3-hybrid-02` — Schema 3 SigLIP 2 ViT-B/16, Epoch 4)

| Split | View | AUROC | Worst pair AUC | Bal acc | Coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| `validation` | `original` (calibrated) | `0.9970` | `0.9877` | `96.7%` | `99.3%` |
| `test` | `original` (calibrated) | `0.9941` | `0.9465` | `96.5%` | `99.6%` |
| `test` | `jpeg50` (calibrated) | `0.9927` | `0.9301` | `96.4%` | `99.6%` |
| `test` | `resized` (calibrated) | `0.9906` | `0.8988` | `96.3%` | `99.7%` |
| `unseen` | `original` (calibrated) | `0.9870` | `0.9465` | `94.1%` | `99.4%` |

The image detector missed more examples from `wild_gigagan` (33.7% error on the original test split). In a local check, it also classified the bundled AI-generated **Portrait** sample as likely authentic with a 2.0% AI score. Treat a low score as one piece of evidence.

### Text detector (`verity-text-deberta-01` — DeBERTa-v3-base + Stylometrics, Epoch 4)

| Split | View | AUROC | Worst pair AUC | Bal acc | Coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| `validation` | `clean` (calibrated) | `0.9724` | `0.5986` | `91.0%` | `95.6%` |
| `test` | `clean` (calibrated) | `0.9719` | `0.5230` | `90.9%` | `96.0%` |
| `test` | `pdf_wrap` (calibrated) | `0.9655` | `0.5146` | `90.8%` | `95.9%` |
| `test` | `short_excerpt` (calibrated) | `0.9712` | `0.5683` | `90.6%` | `95.7%` |
| `unseen_raid` | `clean` (calibrated, Cohere synonym) | `0.9790` | `0.9009` | `91.7%` | `96.6%` |
| `ood_gpt4` | `clean` / `short_excerpt` (calibrated) | `0.9008` / `0.9283` | `0.4943` / `0.6388` | `75.6%` / `78.2%` | `96.9%` / `97.1%` |

The text detector missed 2.2% of `raid/cohere-chat_synonym` examples. False positives varied widely across human-written samples. They reached 93.8% on `mage/dialogsum_human` and 76.0% on `mage/cnn_human`, compared with 8.0% on `mage/imdb_human` and 10.0% on `mage/pubmed_human`. Use particular care with dialogue and short news excerpts.

## API and privacy

Browse the [interactive API docs](http://127.0.0.1:8000/docs) or try these PowerShell examples while the server is running.

```powershell
# Analyze an image
curl.exe -F "file=@web/assets/samples/tiger.jpg" -F "return_heatmaps=false" http://127.0.0.1:8000/analyze

# Analyze a document (.docx, .pdf, .pptx, .ppt, .txt)
curl.exe -F "file=@sample.pdf" http://127.0.0.1:8000/analyze-text

# Analyze pasted text
curl.exe --form-string "text=When the library moved its seed exchange to the front desk, the packets disappeared in a week. By April, staff had given away three hundred envelopes of beans, marigolds and basil." http://127.0.0.1:8000/analyze-text

# Suggest a rewrite
curl.exe --form-string "text=At midnight I made an attempt to get the radio working again, but all I heard was static." http://127.0.0.1:8000/humanize
```

The live V2 model returned this response to the last example on its first request.

```json
{
  "text": "At midnight I tried to get the radio working again, but all I heard was static.",
  "warnings": [],
  "changed": true,
  "version": "V2",
  "total_latency_ms": 39544
}
```

| Endpoint | Request and behavior |
| --- | --- |
| `GET /health` | Reports loaded detectors, editor state, model metadata, limits and decision thresholds. |
| `POST /humanize` | Submit form field `text` up to 650 model tokens and 6,000 characters. Invalid input returns 422. A busy editor returns 429 with `Retry-After: 5`. An unavailable editor returns 503. |
| `POST /analyze` | Submit a still image as multipart `file` up to 20,000,000 bytes and 24,000,000 pixels. `return_heatmaps` defaults to `true`. With two detectors, `final_score` averages their scores and the verdict requires agreement. |
| `POST /analyze-text` | Submit one document as multipart `file` up to 20,000,000 bytes, or use form field `text`. The limit is 500,000 characters. Results include scores, a verdict, chunk details, writing statistics and file context. |

**Privacy.** Uploads can use temporary request buffers. Verity keeps no scan database. Scan history stays in browser tab memory until you clear it, reload or close the page. The rewrite endpoint returns `Cache-Control: no-store`. Keep the server bound to `127.0.0.1` for personal local use.

## Training

The detector notebooks can save exports to Google Drive. The humanizer notebooks use temporary Colab storage, so download the adapter ZIP and evaluation files before releasing the runtime.

- **Humanizer** — [Train V1](training/humanizer/train_humanizer_colab.ipynb), [continue to V2](training/humanizer/continue_humanizer_v2.ipynb) or [try a saved adapter](training/humanizer/try_humanizer_colab.ipynb) on an L4 or A100. The [training guide](training/humanizer/README.md) covers the required parent ZIP, data sources, checks and evaluation.
- **Image detector** — [Image Colab notebook](training/image/train_v2_colab.ipynb) and [retraining guide](training/image/RETRAINING.md) cover paired and wild datasets, SigLIP 2, forensic features, checkpoint selection and calibration.
- **Text detector** — [Text Colab notebook](training/text/train_text_colab.ipynb) and [training guide](training/text/TRAINING.md) cover MAGE, RAID, deduplication, document extraction noise and mixed precision training.
- **Legacy image code** lives in [training/legacy/](training/legacy/).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Detector integration checks use local exports in `models/` and skip absent ones. The editor tests cover API behavior, paragraph checks, notebook consistency and resumable downloads without requiring a GPU. Use the [rewrite example](#api-and-privacy) to verify actual generation. Install `training/requirements.txt` to run training tests and set `VERITY_TRAIN_SMOKE=1` to opt into the pretrained training test.

## Project structure

- [detector/](detector/) — FastAPI service, image and text detectors, document extraction and the [V2 model loader](detector/humanizer.py).
- [web/](web/) — Browser UI, [humanizer controls](web/assets/humanizer.js), sample images and fonts.
- [training/](training/) — [Image detector](training/image/), [text detector](training/text/), [humanizer](training/humanizer/) and [legacy](training/legacy/) training code.
- [tests/](tests/) — Detector, editor, API, training and download tests.

## Assets and licenses

- Review upstream training datasets' licenses and use restrictions before redistributing trained weights.
- The scan artwork, portrait, and cityscape samples were generated for this project. Photographic samples use the [Pexels license](https://www.pexels.com/license/) and are bundled at 1200 px wide: [Landscape](https://www.pexels.com/photo/1666021/) by Philip Ackermann, [Wildlife](https://www.pexels.com/photo/145939/) by Mathias Appel, and [Sunset](https://www.pexels.com/photo/3209168/) by Aleksandar Pasaric.
- [Geist](https://github.com/vercel/geist-font) is bundled under the [SIL Open Font License](web/assets/fonts/OFL.txt).
