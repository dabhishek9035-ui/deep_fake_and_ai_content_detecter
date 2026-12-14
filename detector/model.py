"""Inference contract for the Colab export."""
import math

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms


def load_detector(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    schema = bundle.get("schema")
    if schema == 3:
        from .vision import ForensicVisionDetector
        return ForensicVisionDetector(bundle)
    if schema == 2:
        from .vision import VisionDetector
        return VisionDetector(bundle)
    return Detector(bundle=bundle)


class Detector:
    architecture = "ConvNeXt-Tiny"
    input_size = 224
    input_mode = "center"
    offset = 0.0

    def __init__(self, path=None, *, bundle=None):
        if bundle is None:
            bundle = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"schema": 1, "architecture": "convnext_tiny",
                    "preprocess": "rgb-fit224-imagenet-v1", "positive_class": "ai_or_manipulated"}
        if any(bundle.get(k) != v for k, v in expected.items()):
            raise ValueError("Unsupported detector bundle or preprocessing contract")
        self.temperature = float(bundle["temperature"])
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid calibration temperature")
        # Cross-source exports already fold calibration_offset into the last bias.
        self.data_id = bundle["data_id"]
        self.epoch = bundle.get("selected_epoch")
        self.model = models.convnext_tiny(weights=None)
        self.model.classifier[2] = nn.Linear(self.model.classifier[2].in_features, 1)
        self.model.load_state_dict(bundle["state_dict"])
        self.model.eval()
        self.prep = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @staticmethod
    def crop(rgb):
        return ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BILINEAR)

    def predict(self, rgb):
        return self.predict_crop(self.crop(rgb))

    @torch.inference_mode()
    def predict_crop(self, crop):
        logit = self.model(self.prep(crop).unsqueeze(0)).flatten()[0]
        probability = torch.sigmoid(logit / self.temperature)
        if not torch.isfinite(logit):
            raise ValueError("Detector produced a non-finite logit")
        return float(logit), float(probability)
