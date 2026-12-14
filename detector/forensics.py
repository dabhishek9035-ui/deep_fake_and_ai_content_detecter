"""Measurements in native pixels, using a bounded central region."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image, ImageChops, ImageFilter


def artifact(image):
    image = image.copy()
    image.thumbnail((512, 512))
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def module(name, status, findings, raw=None, unit=None, **fields):
    return dict(module_id=name, status=status, findings=findings, raw_score=raw, unit=unit,
                calibrated_prob=None, reliability=0.0, effective_weight=0.0, **fields)


def measure(rgb, fmt, metadata, heatmaps):
    w, h = rgb.size
    cw, ch = min(768, w), min(768, h)
    x, y = (w - cw) // 2, (h - ch) // 2
    region = (x, y, x + cw, y + ch)
    patch = rgb.crop(region)
    gray = patch.convert("L")
    modules = [module("metadata_parser", "OBSERVED", metadata)]
    maps = {}
    if fmt == "JPEG":
        buf = BytesIO()
        patch.save(buf, format="JPEG", quality=95)
        buf.seek(0)
        with Image.open(buf) as encoded:
            diff = ImageChops.difference(patch, encoded).convert("L")
        modules.append(module("ela_engine", "UNCALIBRATED",
                              ["Mean luminance difference after a quality-95 JPEG pass."],
                              float(np.asarray(diff).mean()), "8-bit levels"))
        if heatmaps:
            maps["ela"] = artifact(diff.point(lambda p: min(255, 12*p)))
    else:
        modules.append(module("ela_engine", "BLIND_NON_JPEG", ["ELA requires a JPEG input."]))

    smooth = gray.filter(ImageFilter.MedianFilter(3))
    residual = ImageChops.difference(gray, smooth)
    modules.append(module("noise_residual", "UNCALIBRATED",
                          ["Absolute difference from a 3 by 3 median filter. Edges also contribute."],
                          float(np.asarray(residual).mean()), "8-bit levels"))
    if heatmaps:
        maps["noise_residual"] = artifact(residual.point(lambda p: min(255, 8*p)))

    values = np.asarray(gray, dtype=np.float32)
    window = np.outer(np.hanning(ch), np.hanning(cw))
    power = np.abs(np.fft.rfft2((values-values.mean()) * window))**2
    radius = np.hypot(np.fft.fftfreq(ch)[:, None], np.fft.rfftfreq(cw))
    # Restore two-sided energy for interior columns of the real FFT.
    power[:, 1:(cw+1)//2] *= 2
    total = float(power.sum())
    share = float(power[radius >= 0.25].sum() / total) if total else None
    modules.append(module("spectral", "UNCALIBRATED" if total else "NO_SIGNAL",
                          ["Windowed spectral energy at or above 0.25 cycles per pixel."],
                          share, "fraction"))
    return region, modules, maps
