import asyncio
import base64
import hashlib
import math
import os
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image, ImageChops, ImageOps

from detector import api


def encode(fmt, **options):
    buffer = BytesIO()
    image = Image.new("RGB", (64, 48), "teal")
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


class DecisionTests(unittest.TestCase):
    def test_agreement_required(self):
        for scores in ([], [0.30], [0.70], [0.20, 0.30], [0.70, 0.90],
                       [0.01, 0.40], [0.95, 0.60], [0.02, 0.99]):
            with self.subTest(scores=scores):
                self.assertEqual(api.verdict_for(scores), api.REVIEW)
        self.assertEqual(api.verdict_for([0.04, 0.29]), "LIKELY_AUTHENTIC")
        self.assertEqual(api.verdict_for([0.71, 0.96]), "LIKELY_AI_OR_MANIPULATED")

    @patch.dict(os.environ, {"DETECTOR_BUNDLE": "mine.pt", "DETECTOR_BUNDLE_2": ""})
    def test_explicit_bundle_replaces_defaults(self):
        self.assertEqual(api.bundle_paths(), [Path("mine.pt")])
        os.environ["DETECTOR_BUNDLE_2"] = "second.pt"
        self.assertEqual(api.bundle_paths(), [Path("mine.pt"), Path("second.pt")])


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Test validation and the no-model path without loading any weights.
        with patch.object(api, "bundle_paths", return_value=[]):
            await self.enterAsyncContext(api.lifespan(api.app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://test"))

    async def upload(self, data, **fields):
        return await self.client.post("/analyze", files={"file": ("upload.jpg", data, "image/jpeg")},
                                      data=fields)

    async def test_no_model_and_orientation(self):
        self.assertFalse((await self.client.get("/health")).json()["model_loaded"])
        exif = Image.Exif()
        exif[274] = 6
        exif[272] = "Example camera"
        data = encode("JPEG", exif=exif)
        result = (await self.upload(data)).raise_for_status().json()
        self.assertEqual(result["model_results"], [])
        self.assertIsNone(result["final_score"])
        self.assertEqual(result["verdict"], api.REVIEW)
        self.assertEqual(result["file_context"]["resolution"], [64, 48])
        self.assertEqual(result["file_context"]["oriented_resolution"], [48, 64])
        self.assertEqual(set(result["visual_artifacts"]), {"noise_residual", "ela"})
        self.assertEqual(result["image_hash"], hashlib.sha256(data).hexdigest())

    async def test_formats_detected_by_content(self):
        for fmt in ("PNG", "WEBP"):
            with self.subTest(fmt=fmt):
                response = await self.upload(encode(fmt))
                result = response.raise_for_status().json()
                self.assertEqual(result["file_context"]["mime_type"], "image/" + fmt.lower())
                self.assertEqual(set(result["visual_artifacts"]), {"noise_residual"})
                self.assertEqual(response.headers["cache-control"], "no-store")

    async def test_invalid_and_animated_files(self):
        frames = [Image.new("RGB", (64, 48), "red")]
        animated = encode("PNG", save_all=True, append_images=frames, duration=100)
        for body, code in [(b"", 422), (b"junk", 415), (encode("GIF"), 415),
                           (animated, 415), (encode("PNG")[:-15], 422)]:
            with self.subTest(length=len(body)):
                self.assertEqual((await self.upload(body)).status_code, code)

    async def test_size_limits(self):
        data = encode("JPEG")
        with patch.object(api, "MAX_PIXELS", 100):
            self.assertEqual((await self.upload(data)).status_code, 413)
        with patch.object(api, "MAX_BYTES", 100):
            self.assertEqual((await self.upload(data)).status_code, 413)

        async def chunks():
            yield data[:60]
            yield data[60:]

        with patch.object(api, "MAX_BODY", 100):
            self.assertEqual((await self.upload(data)).status_code, 413)
            response = await self.client.post("/analyze", content=chunks())
            self.assertEqual(response.status_code, 413)

    async def test_static_files_and_model_isolation(self):
        for path in ("/", "/assets/style.css", "/assets/app.js", "/assets/samples/portrait.png"):
            self.assertEqual((await self.client.get(path)).status_code, 200)
        for path in ("/models/detector.pt", "/assets/../models/detector.pt", "/detector/api.py"):
            self.assertEqual((await self.client.get(path)).status_code, 404)


@unittest.skipUnless(bool(api.bundle_paths()), "Install at least one local export")
class BundleIntegrationTests(unittest.IsolatedAsyncioTestCase):
    @patch.dict(os.environ, {"DETECTOR_BUNDLE": "", "DETECTOR_BUNDLE_2": ""})
    async def test_exports_on_real_input(self):
        expected_count = len(api.bundle_paths())
        async with api.lifespan(api.app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://test"
        ) as client:
            health = (await client.get("/health")).json()
            self.assertEqual(len(health["models"]), expected_count)
            data = (api.WEB / "assets/samples/portrait.png").read_bytes()

            async def scan(maps):
                response = await client.post("/analyze", files={"file": ("portrait.png", data)},
                                             data={"return_heatmaps": str(maps)})
                return response.raise_for_status().json()

            result, plain = await asyncio.gather(scan(True), scan(False))
            expected_mode = "NEURAL_CONSENSUS" if expected_count > 1 else "NEURAL_ONLY"
            self.assertEqual(result["fusion_mode"], expected_mode)
            self.assertEqual(plain["visual_artifacts"], {})
            self.assertEqual(len(result["model_results"]), expected_count)
            self.assertNotEqual(result["request_id"], plain["request_id"])
            self.assertAlmostEqual(result["final_score"], plain["final_score"], places=5)
            first_model = result["model_results"][0]
            uri = result["visual_artifacts"][first_model["input_artifact"]]
            actual = Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1])))
            self.assertEqual(actual.size, (first_model["input_size"], first_model["input_size"]))
            if first_model["input_mode"] == "center":
                expected = ImageOps.fit(Image.open(BytesIO(data)).convert("RGB"), (224, 224),
                                        method=Image.Resampling.BILINEAR)
                self.assertIsNone(ImageChops.difference(expected, actual).getbbox())
            scores = []
            for prediction in result["model_results"]:
                offset = prediction.get("offset", 0.0)
                prob = 1 / (1 + math.exp(-(prediction["logit"] / prediction["temperature"] + offset)))
                self.assertAlmostEqual(prediction["score"], prob, places=6)
                scores.append(prediction["score"])
            self.assertAlmostEqual(result["final_score"], sum(scores) / len(scores))
            self.assertEqual(result["verdict"], api.verdict_for(scores))
            if expected_count > 1:
                api.app.state.models = api.app.state.models[:1]
                single = await scan(False)
                self.assertEqual(single["fusion_mode"], "NEURAL_ONLY")
                self.assertAlmostEqual(single["final_score"], scores[0], places=5)
