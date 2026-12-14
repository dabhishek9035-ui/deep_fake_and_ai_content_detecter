"""Data, evaluation and optional full GPU-to-CPU export checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    import pandas as pd
    import torch
    from detector.vision import ForensicNet, ForensicResidualStem, dual_tensors, prepare_dual_views
    from training.image import hybrid
    from training.image.paired import ALLOWED, UNSEEN, plan_index, stage
    from training.image.v2_data import audit, weights
except ImportError:
    pd = None


def fixtures(root):
    # Tiny numerical fixtures are for control flow only. They have no evidential value.
    rng = np.random.default_rng(1)
    records = []
    for split in ("train", "val", "cal", "test"):
        for label in (0, 1):
            for i in range(4):
                name = f"{split}-{label}-{i}.png"
                path = root / name
                pixels = rng.integers(0, 255, size=(94, 126, 3), dtype=np.uint8)
                if label:
                    pixels[::4] = 100
                Image.fromarray(pixels).save(path)
                records.append(dict(path=name, source=f"{split}-{label}", split=split, label=label,
                                    group=f"{split}/{i}", sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return pd.DataFrame(records)


@unittest.skipIf(pd is None, "Install training/requirements.txt to test training")
class TrainingTests(unittest.TestCase):
    def test_paired_shards_and_restart(self):
        from io import BytesIO
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index, shards = [], {}
            for i, split in enumerate(("train", "val", "val", "test")):
                for j, generator in enumerate(sorted(ALLOWED["test"])):
                    image = BytesIO()
                    Image.new("RGB", (48, 48), (i * 20, j * 20, 90)).save(image, "PNG")
                    info = dict(image_id=f"{generator}_{i}", source_real_id=f"real_{i}",
                                label=int(generator != "real"), generator=generator)
                    index.append(dict(**info, sha256=hashlib.sha256(image.getvalue()).hexdigest(), split=split))
                    folder = "real" if generator == "real" else f"data/{generator}"
                    shards.setdefault(f"{folder}/{generator}-00.parquet", []).append(
                        dict(**info, source_dataset="coco" if generator == "real" else generator,
                             image=image.getvalue()))
            pd.DataFrame(index).to_parquet(root / "manifest.parquet")
            for name, records in shards.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(records).to_parquet(root / name)
            def local(session, repo, name, cache):
                return root / name
            listing = {"siblings": [{"rfilename": name} for name in shards]}
            with patch("training.image.paired.download_pool_file", side_effect=local) as download, \
                    patch("requests.Session.get") as get:
                get.return_value.json.return_value = listing
                first = stage(root)
                audit(first, root, paired_mode=True)
                download.reset_mock()
                second = stage(root)
                self.assertEqual(download.call_count, 1)
                pd.testing.assert_frame_equal(first, second)

    def test_held_out_generators_and_groups(self):
        index = []
        for i, split in enumerate(("train", "val", "val", "test")):
            for source in ALLOWED["test"]:
                index.append(dict(source_real_id=f"real_{i}", generator=source, split=split,
                                  label=int(source != "real"), image_id=f"{source}_{i}", sha256=f"{i}-{source}"))
        planned = plan_index(pd.DataFrame(index))
        self.assertEqual(set(planned.split), set(ALLOWED))
        self.assertEqual(planned.groupby("group").split.nunique().max(), 1)
        self.assertEqual(set(planned[planned.generator.isin(UNSEEN)].split), {"test"})

    def test_manifest_safeguards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            table = fixtures(root)
            rows, _ = audit(table, root)
            self.assertAlmostEqual(weights(rows).mean().item(), 1.)
            for col in ("group", "source", "path", "sha256"):
                changed = table.copy()
                changed.loc[8, col] = table.loc[0, col]
                with self.subTest(col=col), self.assertRaises(ValueError):
                    audit(changed, root)

    def test_hybrid_splits_and_unseen_invariants(self):
        index = []
        all_paired = sorted(hybrid.PAIRED_DEV | hybrid.PAIRED_UNSEEN)
        for i, split in enumerate(("train", "val", "val", "test")):
            for source in all_paired:
                index.append(dict(
                    source_real_id=f"real_{i:06d}",
                    generator=source,
                    split=split,
                    label=int(source != "real"),
                    image_id=f"{source}_{i}",
                    sha256=f"{i}-{source}",
                ))
        planned = hybrid.plan_paired(pd.DataFrame(index), paired_scenes=10)
        self.assertEqual(set(planned.split), {"train", "val", "cal", "test"})
        self.assertEqual(planned.groupby("group").split.nunique().max(), 1)
        self.assertEqual(set(planned[planned.generator.isin(hybrid.PAIRED_UNSEEN)].split), {"test"})
        # Verify WildFake (>=256px) and real camera split policy invariants
        self.assertEqual(hybrid.WILD_UNSEEN_REAL, set())
        self.assertEqual(hybrid.UNSEEN_TEST, {"wuerstchen", "wild_dalle3", "wild_imagen", "wild_gigagan"})
        for g in hybrid.WILD_TRAIN_REAL:
            splits = {hybrid.split_for_wild(g, f"{k:08x}" + "0" * 56) for k in range(100)}
            self.assertEqual(splits, {"train", "val", "cal", "test"})
        for g in hybrid.WILD_TRAIN_FAKE:
            splits = {hybrid.split_for_wild(g, f"{k:08x}" + "0" * 56) for k in range(100)}
            self.assertEqual(splits, {"train", "test"})
        for g in hybrid.WILD_UNSEEN_FAKE:
            splits = {hybrid.split_for_wild(g, f"{k:08x}" + "0" * 56) for k in range(100)}
            self.assertEqual(splits, {"test"})
        for g in hybrid.WILD_VAL_CAL_FAKE:
            splits = {hybrid.split_for_wild(g, f"{k:08x}" + "0" * 56) for k in range(100)}
            self.assertEqual(splits, {"val", "cal"})
        cam_splits = {hybrid._split_70_10_10_10(f"{k:08x}" + "0" * 56) for k in range(100)}
        self.assertEqual(cam_splits, {"train", "val", "cal", "test"})

    def test_schema3_forensic_branch_and_gradients(self):
        im = Image.fromarray(np.random.default_rng(7).integers(0, 255, (320, 420, 3), dtype=np.uint8))
        g_pil, n_pil = prepare_dual_views(im, "siglip2-b", training=False)
        self.assertEqual(g_pil.size, (256, 256))
        self.assertEqual(n_pil.size, (256, 256))
        xg_n, xn_n, xg_r, xn_r = dual_tensors(g_pil, n_pil, "siglip2-b")
        stem = ForensicResidualStem(256)
        f_emb = stem(xg_r.unsqueeze(0), xn_r.unsqueeze(0))
        self.assertEqual(f_emb.shape, (1, 128))
        self.assertTrue(f_emb.isfinite().all())
        net = ForensicNet("siglip2-b", pretrained=False)
        net.encoder.requires_grad_(False)
        for block in net.encoder.blocks[-4:]:
            block.requires_grad_(True)
        logit, aux_g, aux_n, aux_f = net(
            xg_n.unsqueeze(0), xn_n.unsqueeze(0), xg_r.unsqueeze(0), xn_r.unsqueeze(0), return_aux=True
        )
        loss = logit.sum() + aux_g.sum() + aux_n.sum() + aux_f.sum()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in net.encoder.blocks[0].parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.encoder.blocks[-1].parameters()))
        self.assertTrue(all(p.grad is None for p in net.forensic.srm.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.forensic.conv.parameters()))

    @unittest.skipUnless(os.getenv("VERITY_TRAIN_SMOKE"), "Opt in to pretrained smoke test")
    def test_fit_and_offline_export(self):
        from detector import api
        from detector.model import load_detector
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            table = fixtures(root)
            index = root / "index.csv"
            table.to_csv(index, index=False)
            out = root / "experiment"
            command = [sys.executable, "-m", "training.image.train_v2", "--manifest", str(index),
                       "--data", str(root), "--output", str(out), "--epochs", "2",
                       "--batch", "4", "--workers", "0", "--evaluate"]
            if all(p.is_file() for p in api.DEFAULT_BUNDLES):
                command.extend(["--baselines", *map(str, api.DEFAULT_BUNDLES)])
            subprocess.run(command, check=True)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(len(report["candidates"]), 1)
            self.assertIn("jpeg50", report["test"])
            if "--baselines" in command:
                self.assertEqual(len(report["baselines"]["views"]["original"]["individual"]), 2)
            model = load_detector(out / "detector.pt")
            self.assertEqual(model.input_mode, "dual")
            with Image.open(root / table.iloc[-1].path) as image:
                score = model.predict(image)[1]
                maps = {}
                info = {"training_data_id": model.data_id, "architecture": model.architecture}
                results, api_score, _, _ = api.evaluate(image, [(info, model)], maps, True)
                self.assertAlmostEqual(api_score, score, places=6)
                self.assertIn(results[0]["input_artifact"], maps)
            expected = pd.read_csv(out / "test_predictions.csv").iloc[-1].original
            self.assertAlmostEqual(expected, score, delta=.005)
