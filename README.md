# Verity

Verity checks a still image for signs of AI generation or editing. Upload, drop or paste a JPEG, PNG or WebP to inspect its metadata, compression and noise. With a trained model installed, you can also inspect the model input and score, revisit recent scans and download a JSON report.

**Model weights are separate.** A fresh clone runs the forensic tools. For classification, put a compatible export at `models/detector.pt` before startup. The [Colab notebook](training/train_v2_colab.ipynb) and [retraining guide](training/RETRAINING.md) explain how to train one.

![Verity analyzer with two local models loaded and five sample images](docs/analyzer.png)

## Run locally

Run these commands in PowerShell from the project directory with Python 3.11 or 3.12. The first two set up a fresh environment. Skip them on subsequent starts.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn detector.api:app --host 127.0.0.1 --port 8000
```

Open the [analyzer](http://127.0.0.1:8000/) and select the model indicator to check the loaded exports. The [health endpoint](http://127.0.0.1:8000/health) exposes their metadata. FastAPI serves the UI and runs inference locally. Installation and training may download packages, pretrained encoders and datasets. The analyzer uses local assets and weights once installed.

## Model setup

Create the `models/` directory and copy your trusted export there. Git ignores `*.pt` files. The server looks for `detector.pt` and optionally `detector (1).pt`. If both are present and one is a newer transformer export, automatic discovery skips the legacy ConvNeXt model.

| Export schema | Model input |
| --- | --- |
| 3 | A resized full image and a detail patch, with texture and frequency features |
| 2 | A resized full image with transformer patch statistics |
| 1 | A 224 × 224 center crop for ConvNeXt-Tiny |

Setting `DETECTOR_BUNDLE` or `DETECTOR_BUNDLE_2` replaces discovery with the specified paths. Set only the first for single-model inference. Restart Uvicorn after any change. An explicitly configured missing or incompatible file fails startup. With no bundles, the API returns forensic measurements, a null score and manual review.

## Reading a scan

After applying EXIF orientation, Verity converts the image to RGB and applies the preprocessing and calibration saved for each model. Results include a preview for each input method.

| Model scores | Verdict |
| --- | --- |
| All below 30% | Likely authentic |
| All above 70% | Likely AI or manipulated |
| Anything else, including either boundary, disagreement or no models | Needs review |

Each score estimates the trained AI-or-manipulated class. The consensus rule is a conservative application choice. The training runs do not establish accuracy for arbitrary uploads. These models can miss edits outside the crop, give similar scores to different sources and make mistakes even when they agree. Check provenance independently. The five samples demonstrate the interface and can all produce review results.

The noise residual, high-frequency energy and JPEG recompression measurements use a central native-resolution region up to 768 × 768 pixels. The amplified views are inspection aids. They do not identify a tampered region or affect the verdict. Content credentials are unchecked.

## API and privacy

See the [interactive API](http://127.0.0.1:8000/docs) or run a scan from the project directory.

```powershell
curl.exe -F "file=@web/assets/samples/tiger.jpg" -F "return_heatmaps=false" http://127.0.0.1:8000/analyze
```

- `POST /analyze` accepts a multipart `file` up to 20,000,000 bytes and 24,000,000 pixels. Animated files are rejected. `return_heatmaps` defaults to true and includes the model crop when available, noise residual and JPEG-only error image as PNG data URLs.
- `model_results` includes individual scores, logits, temperatures, IDs and verdicts. `final_score` is the arithmetic mean for two models or the sole model's score. The mean has no separate calibration. Read `verdict` for the decision. A mean outside the review range can still require review.
- The server may buffer uploads in temporary files during a request. It keeps no image archive or scan database. The last ten scans remain in tab memory until cleared, refreshed or closed. Exported JSON includes the filename, hash and readable metadata but excludes image data. Keep the service bound to loopback for personal use.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The model integration test uses the available local exports and skips when none are installed. Install `training/requirements.txt` for the training tests.

## Project structure

- [detector/](detector/) contains the FastAPI service, image measurements and PyTorch model loaders.
- [web/](web/) contains the browser interface, bundled samples and fonts.
- [training/](training/) contains dataset preparation, training code and Colab notebooks.
- [tests/](tests/) covers the API, inference and training pipeline.

## Training and assets

- [Colab training notebook](training/train_detector_colab.ipynb), [original notebook](training/train_detector.ipynb), [training data and interpretation](training/COLAB_CONTEXT.md) and [export code](training/train_auto.py). Review the training datasets' use restrictions before distribution.
- The scan artwork, portrait and cityscape were generated for this project. The photographic samples use the [Pexels license](https://www.pexels.com/license/) and are bundled locally at 1200 pixels wide. [Landscape](https://www.pexels.com/photo/1666021/) by Philip Ackermann, [Wildlife](https://www.pexels.com/photo/145939/) by Mathias Appel and [Sunset](https://www.pexels.com/photo/3209168/) by Aleksandar Pasaric.
- [Geist](https://github.com/vercel/geist-font) is bundled under the [SIL Open Font License](web/assets/fonts/OFL.txt).
