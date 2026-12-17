"""The optional editor must leave the two detector endpoints available."""
import unittest
from unittest.mock import patch

import httpx

from detector import api
from detector.humanizer import Humanizer


class EditorApi(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        with patch.object(api, "load_models", return_value=[]), patch.object(api, "load_text_model", return_value=None):
            await self.enterAsyncContext(api.lifespan(api.app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://local"))
        self.editor = api.app.state.humanizer

    async def test_missing_optional_editor(self):
        with patch("detector.humanizer.installed",return_value="Install V2"):
            api.app.state.humanizer = Humanizer()
            health = (await self.client.get("/health")).json()
            self.assertEqual(health["humanizer"]["state"], "unavailable")
            self.assertEqual((await self.client.post("/humanize",data={"text":"Hello"})).status_code,503)
            self.assertEqual((await self.client.post("/analyze-text",data={"text":"Hello"})).status_code,200)

    async def test_reject_bad_inputs_before_loading(self):
        with patch.object(self.editor,"_load") as load:
            for text in ("   ", "bad <|im_start|>", "x"*6001, "\0"):
                r = await self.client.post("/humanize",data={"text":text})
                self.assertEqual(r.status_code,422)
            load.assert_not_called()

    async def test_detects_finished_download_without_restart(self):
        with patch("detector.humanizer.installed", side_effect=["Missing base", "Missing base", None]):
            api.app.state.humanizer = Humanizer()
            first = (await self.client.get("/health")).json()["humanizer"]
            second = (await self.client.get("/health")).json()["humanizer"]
            self.assertEqual(first["state"], "unavailable")
            self.assertEqual(second["state"], "installed")
            self.assertIsNone(second["message"])

    async def test_reuses_weights_and_keeps_results_private(self):
        self.editor.state = "installed"
        result = dict(text="We walked.",changed=True,warnings=[])
        with patch.object(self.editor,"_load",return_value=("model","tok")) as load, \
                patch("detector.humanizer.rewrite",return_value=result) as rewrite:
            for _ in range(2):
                r = await self.client.post("/humanize",data={"text":"  We took a walk.  "})
                self.assertEqual(r.status_code,200)
                self.assertEqual(r.headers["cache-control"],"no-store")
                self.assertEqual(r.json()["text"],result["text"])
            rewrite.assert_called_with("model","tok","We took a walk.")
            self.assertEqual(self.editor.status()["state"],"ready")
            load.assert_called_once()

    async def test_busy_and_failed_load_recover(self):
        self.editor.state = "installed"
        with self.editor.lock:
            r = await self.client.post("/humanize",data={"text":"Test"})
            self.assertEqual(r.status_code,429)
        with patch.object(self.editor, "_load",side_effect=RuntimeError("sensitive path")), \
                self.assertLogs("uvicorn.error",level="ERROR"):
            r = await self.client.post("/humanize", data={"text":"Test"})
            self.assertEqual(r.status_code,503)
            self.assertNotIn("sensitive path", r.text)
        self.assertFalse(self.editor.lock.locked())
        self.assertEqual(self.editor.state,"failed")
