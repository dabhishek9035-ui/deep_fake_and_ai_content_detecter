"""Local image analysis API and the Verity browser workspace."""
import asyncio
import hashlib
import os
import struct
import time
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse

from .forensics import artifact, measure, module
from .humanizer import EditorBusy, EditorUnavailable, Humanizer
from .text_extract import MIN_WORDS, TEXT_FORMATS, extract_document, extract_stylometrics

MAX_BYTES = 20_000_000
MAX_BODY = MAX_BYTES + 65_536
MAX_PIXELS = 24_000_000
FORMATS = ("JPEG", "PNG", "WEBP")
ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
DEFAULT_BUNDLES = [ROOT / "models" / name for name in ("detector.pt", "detector (1).pt")]
DEFAULT_TEXT_BUNDLE = ROOT / "models" / "text_detector.pt"
REVIEW = "INCONCLUSIVE_MANUAL_REVIEW"
LOW, HIGH = 0.30, 0.70


class UploadLimit:
    """Bound multipart bodies, including requests without Content-Length."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        error = JSONResponse({"detail": "Upload exceeds the request limit"}, status_code=413)
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > MAX_BODY:
            return await error(scope, receive, send)
        from tempfile import SpooledTemporaryFile
        with SpooledTemporaryFile(max_size=1_048_576) as body:
            while True:
                event = await receive()
                if event["type"] == "http.disconnect":
                    return
                chunk = event.get("body", b"")
                if body.tell() + len(chunk) > MAX_BODY:
                    return await error(scope, receive, send)
                body.write(chunk)
                if not event.get("more_body", False):
                    break
            total = body.tell()
            body.seek(0)

            async def replay():
                part = body.read(65536)
                return {"type": "http.request", "body": part, "more_body": body.tell() < total}

            await self.app(scope, replay, send)


def bundle_paths():
    custom = [os.getenv(key) for key in ("DETECTOR_BUNDLE", "DETECTOR_BUNDLE_2")]
    if any(custom):
        return [Path(path) for path in custom if path]
    found = [path for path in DEFAULT_BUNDLES if path.is_file()]
    if len(found) > 1:
        import torch
        schemas = []
        for path in found:
            try:
                bundle = torch.load(path, map_location="cpu", weights_only=True)
                schemas.append((path, int(bundle.get("schema", 1))))
            except Exception:
                schemas.append((path, 1))
        upgraded = [path for path, schema in schemas if schema >= 2]
        if upgraded:
            return upgraded
    return found


def load_models():
    paths = bundle_paths()
    if not paths:
        return []
    import torch
    from .model import load_detector

    # Keep CPU inference responsive alongside image decoding and the browser.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models = []
    for idx, path in enumerate(paths):
        detector = load_detector(path)
        info = dict(id=f"model_{idx + 1}", name=f"Model {chr(65 + idx)}",
                    architecture=detector.architecture, file=path.name, epoch=detector.epoch,
                    input_size=detector.input_size, input_mode=detector.input_mode, offset=detector.offset,
                    training_data_id=detector.data_id, temperature=detector.temperature)
        models.append((info, detector))
    return models


def text_bundle_path():
    custom = os.getenv("TEXT_DETECTOR_BUNDLE")
    if custom is not None:
        return Path(custom) if custom else None
    return DEFAULT_TEXT_BUNDLE if DEFAULT_TEXT_BUNDLE.is_file() else None


def load_text_model():
    path = text_bundle_path()
    if path is None:
        return None
    import torch
    from .text_model import TextDetector

    torch.set_num_threads(min(4, torch.get_num_threads()))
    detector = TextDetector(path)
    info = dict(
        id="text_model_1",
        name="Text Model",
        architecture=detector.architecture,
        file=path.name,
        epoch=detector.epoch,
        backbone=detector.backbone,
        training_data_id=detector.data_id,
        temperature=detector.temperature,
        offset=detector.offset,
    )
    return info, detector


@asynccontextmanager
async def lifespan(app):
    app.state.models = load_models()
    app.state.text_model = load_text_model()
    app.state.humanizer = Humanizer()
    app.state.slots = asyncio.Semaphore(2)
    yield


app = FastAPI(title="Verity · Detection and text editing", lifespan=lifespan)
app.add_middleware(UploadLimit)
app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def workspace():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health(request: Request):
    models = [info for info, _ in request.app.state.models]
    text_entry = getattr(request.app.state, "text_model", None)
    return dict(
        status="ok",
        model_loaded=bool(models),
        models=models,
        text_model_loaded=bool(text_entry),
        text_model=text_entry[0] if text_entry else None,
        humanizer=request.app.state.humanizer.status(),
        limits=dict(bytes=MAX_BYTES, pixels=MAX_PIXELS, formats=FORMATS, text_formats=TEXT_FORMATS),
        thresholds=dict(low=LOW, high=HIGH),
    )


@app.post("/humanize")
async def humanize(request: Request, text: str = Form("")):
    try:
        result = await run_in_threadpool(request.app.state.humanizer.run, text)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except EditorBusy as error:
        raise HTTPException(429, str(error), headers={"Retry-After": "5"}) from error
    except EditorUnavailable as error:
        raise HTTPException(503, str(error)) from error
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


def decode(data):
    try:
        with Image.open(BytesIO(data), formats=FORMATS) as src:
            fmt = src.format
            if src.width * src.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 24 megapixels")
            if getattr(src, "n_frames", 1) != 1:
                raise HTTPException(415, "Supply a still image")
            src.verify()
        with Image.open(BytesIO(data), formats=FORMATS) as src:
            tags = src.getexif()
            ctx = dict(mime_type=Image.MIME[fmt], resolution=list(src.size),
                       color_mode=src.mode, has_exif=bool(tags),
                       has_xmp=bool(src.info.get("xmp") or src.info.get("XML:com.adobe.xmp")),
                       c2pa_verified="UNCHECKED")
            findings = ["EXIF present." if tags else "No readable EXIF tags."]
            for key, tag in (("Camera make", 271), ("Camera model", 272), ("Software", 305)):
                if tag in tags:
                    findings.append(f"{key}: {str(tags[tag])[:120]}")
            if fmt == "JPEG":
                findings.append(f"{len(src.quantization or {})} JPEG quantization table(s).")
            rgb = ImageOps.exif_transpose(src).convert("RGB")
            ctx["oriented_resolution"] = list(rgb.size)
            return rgb, fmt, ctx, findings
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds the pixel limit") from exc
    except UnidentifiedImageError as exc:
        raise HTTPException(415, "Supply a valid JPEG, PNG or WebP image") from exc
    except (OSError, ValueError, SyntaxError, EOFError, struct.error) as exc:
        raise HTTPException(422, "Damaged image or invalid metadata") from exc


def verdict_for(scores):
    """Require agreement outside the review band, even if the mean is decisive."""
    if scores and max(scores) < LOW:
        return "LIKELY_AUTHENTIC"
    if scores and min(scores) > HIGH:
        return "LIKELY_AI_OR_MANIPULATED"
    return REVIEW


def evaluate(rgb, models, maps, return_heatmaps):
    predictions = []
    inputs = {}
    for info, model in models:
        key = (model.input_mode, model.input_size)
        if key not in inputs:
            artifact_id = "model_crop" if not inputs else "model_input_2"
            if hasattr(model, "prepare") and hasattr(model, "predict_prepared"):
                preview, prepared = model.prepare(rgb)
                inputs[key] = (prepared, artifact_id, True)
            else:
                preview = model.crop(rgb)
                inputs[key] = (preview, artifact_id, False)
            if return_heatmaps:
                maps[artifact_id] = artifact(preview)
        prepared, artifact_id, is_dual = inputs[key]
        logit, prob = model.predict_prepared(prepared) if is_dual else model.predict_crop(prepared)
        info = dict(info, input_artifact=artifact_id)
        predictions.append(dict(**info, logit=logit, score=prob, verdict=verdict_for([prob])))
    scores = [item["score"] for item in predictions]
    mean = sum(scores) / len(scores) if scores else None
    if not predictions:
        neural = module("neural_backbone", "MODEL_UNAVAILABLE", ["No trained bundle configured."])
    elif len(predictions) == 1:
        result = predictions[0]
        neural = module("neural_backbone", "ACTIVE", [f"Calibrated {result['architecture']} output."],
                        raw=result["logit"], unit="logit", training_data_id=result["training_data_id"])
        neural.update(calibrated_prob=mean, reliability=1.0, effective_weight=1.0)
    else:
        neural = module("neural_backbone", "ACTIVE", [
            "The score is the mean of the individual model scores. It has no separate calibration.",
            "Both scores must be below 0.30 or both above 0.70 for an automatic verdict."
        ], raw=mean, unit="mean_score")
        neural.update(effective_weight=1.0, reliability=None)
    return predictions, mean, verdict_for(scores), neural


def analyze_file(file, return_heatmaps, models):
    started = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File exceeds 20 MB")
    if not data:
        raise HTTPException(422, "Empty file")
    rgb, fmt, context, findings = decode(data)
    region, modules, maps = measure(rgb, fmt, findings, return_heatmaps)
    context["measurement_box_xyxy"] = region
    predictions, score, verdict, neural = evaluate(rgb, models, maps, return_heatmaps)
    modules.append(neural)
    mode = ("NO_CALIBRATED_MODULE", "NEURAL_ONLY", "NEURAL_CONSENSUS")[len(predictions)]
    return dict(request_id=uuid.uuid4().hex, image_hash=hashlib.sha256(data).hexdigest(),
                final_score=score, verdict=verdict, fusion_mode=mode, model_results=predictions,
                file_context=context, module_breakdown=modules, visual_artifacts=maps,
                total_latency_ms=round((time.perf_counter()-started)*1000, 2))


@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(...), return_heatmaps: bool = Form(True)):
    async with request.app.state.slots:
        result = await run_in_threadpool(analyze_file, file, return_heatmaps, request.app.state.models)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


def analyze_text_input(file, text, text_entry):
    started = time.perf_counter()
    if file is not None and text is not None and text.strip():
        raise HTTPException(422, "Provide either a document file or pasted text, not both")
    if file is not None:
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "File exceeds 20 MB")
        if not data:
            raise HTTPException(422, "Empty file")
        filename = file.filename or "document.txt"
        try:
            clean_text, context = extract_document(data, filename)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        digest = hashlib.sha256(data).hexdigest()
    elif text is not None and text.strip():
        raw_bytes = text.encode("utf-8")
        if len(raw_bytes) > MAX_BYTES:
            raise HTTPException(413, "Text exceeds 20 MB")
        filename = "pasted.txt"
        try:
            clean_text, context = extract_document(raw_bytes, filename)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        digest = hashlib.sha256(raw_bytes).hexdigest()
    else:
        raise HTTPException(422, "Upload a .docx, .pdf, .pptx, .ppt, or .txt file, or paste text")

    _, stylo = extract_stylometrics(clean_text)
    modules = [module(
        "stylometrics", "UNCALIBRATED",
        ["Surface lexical diversity, burstiness, and punctuation density measurements."],
        stylo["lexical_diversity_rttr"], "rttr",
    )]

    if text_entry is None:
        modules.append(module("text_backbone", "MODEL_UNAVAILABLE", ["No trained text bundle configured."]))
        return dict(
            request_id=uuid.uuid4().hex,
            document_hash=digest,
            filename=filename,
            final_score=None,
            verdict=REVIEW,
            fusion_mode="NO_CALIBRATED_MODULE",
            model_results=[],
            chunks=[],
            file_context=context,
            stylometrics=stylo,
            text_preview=clean_text[:4000],
            module_breakdown=modules,
            total_latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    info, detector = text_entry
    res = detector.predict_document(clean_text)
    notes = [f"Calibrated {info['architecture']} output across {len(res['chunks'])} chunk(s)."]
    if context["word_count"] < MIN_WORDS:
        notes.append(f"Document contains fewer than {MIN_WORDS} words; verdict requires review.")
    neural = module(
        "text_backbone", "ACTIVE", notes,
        raw=res["logit"], unit="logit", training_data_id=info["training_data_id"],
    )
    neural.update(calibrated_prob=res["score"], reliability=1.0, effective_weight=1.0)
    modules.append(neural)
    return dict(
        request_id=uuid.uuid4().hex,
        document_hash=digest,
        filename=filename,
        final_score=res["score"],
        verdict=res["verdict"],
        fusion_mode="NEURAL_TEXT",
        model_results=[dict(**info, logit=res["logit"], score=res["score"], verdict=res["verdict"])],
        chunks=res["chunks"],
        file_context=context,
        stylometrics=res["stylometrics"],
        text_preview=clean_text[:4000],
        module_breakdown=modules,
        total_latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )


@app.post("/analyze-text")
async def analyze_text(request: Request, file: UploadFile | None = File(None), text: str | None = Form(None)):
    async with request.app.state.slots:
        result = await run_in_threadpool(
            analyze_text_input, file, text, getattr(request.app.state, "text_model", None)
        )
    return JSONResponse(result, headers={"Cache-Control": "no-store"})
