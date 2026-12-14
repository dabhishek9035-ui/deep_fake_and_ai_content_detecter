"""Shared, offline-loadable schema 2 & 3 models. Used by both Colab and the API."""
import math
import random

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as TF


# Only these built-in timm models are allowed in an export. Never execute hub code.
ENCODERS = {
    "siglip2-b": ("vit_base_patch16_siglip_256.v2_webli", 256, "SigLIP 2 ViT-B/16"),
    "siglip2-b384": ("vit_base_patch16_siglip_384.v2_webli", 384, "SigLIP 2 ViT-B/16"),
    "siglip2-l": ("vit_large_patch16_siglip_256.v2_webli", 256, "SigLIP 2 ViT-L/16"),
    "dinov2-b": ("vit_base_patch14_dinov2.lvd142m", 280, "DINOv2 ViT-B/14"),
}
PREPROCESS = "rgb-full-bicubic-token-stats-v1"
PREPROCESS_V3 = "rgb-dual-global-native-srm-fft-v3"


def resize(rgb, key):
    side = ENCODERS[key][1]
    return rgb.resize((side, side), Image.Resampling.BICUBIC)


def _norm_stats(key):
    if key == "dinov2-b":
        return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def tensor(image, key):
    mean, std = _norm_stats(key)
    return TF.normalize(TF.to_tensor(image), mean, std)


def build_encoder(key, pretrained):
    import timm
    name, side, _ = ENCODERS[key]
    net = timm.create_model(name, pretrained=pretrained, img_size=side, num_classes=0)
    return net.requires_grad_(False).eval()


def features(net, x):
    # Prefix tokens (e.g. DINO's CLS) are excluded by forward_intermediates.
    maps = net.forward_intermediates(x, indices=[len(net.blocks) // 2 - 1, len(net.blocks) - 1],
                                     output_fmt="NLC", intermediates_only=True)
    parts = []
    for tokens in maps:
        normalized = nn.functional.layer_norm(tokens.float(), (tokens.shape[-1],))
        variation, mean = torch.std_mean(normalized, dim=1, correction=0)
        parts.extend([mean, variation])
    return torch.cat(parts, 1)


def build_head(kind, width):
    if kind == "linear":
        return nn.Linear(width, 1)
    if kind == "mlp":
        return nn.Sequential(nn.Dropout(0.20), nn.Linear(width, 128), nn.LayerNorm(128),
                             nn.GELU(), nn.Dropout(0.30), nn.Linear(128, 1))
    raise ValueError("Unknown classifier head")


def standardize(x, center, scale):
    return ((x - center) / scale).clamp(-8, 8)


class VisionDetector:
    def __init__(self, bundle):
        self.key = bundle["encoder"]
        if (bundle.get("schema") != 2 or self.key not in ENCODERS
                or bundle.get("preprocess") != PREPROCESS
                or bundle.get("positive_class") != "ai_or_manipulated"):
            raise ValueError("Unsupported vision detector contract")
        self.architecture = ENCODERS[self.key][2]
        self.input_size = ENCODERS[self.key][1]
        self.input_mode = "full"
        self.data_id = bundle["data_id"]
        self.epoch = bundle["selected_epoch"]
        self.temperature = float(bundle["temperature"])
        self.offset = float(bundle["offset"])
        if not math.isfinite(self.offset) or not 0 < self.temperature < math.inf:
            raise ValueError("Invalid calibration")
        self.encoder = build_encoder(self.key, pretrained=False)
        self.encoder.load_state_dict(bundle["encoder_state"])
        width = self.encoder.num_features * 4
        self.center, self.scale = bundle["center"], bundle["scale"]
        if (any(t.shape != (width,) or not t.isfinite().all() for t in (self.center, self.scale))
                or (self.scale <= 0).any()):
            raise ValueError("Invalid training feature statistics")
        self.head = build_head(bundle["head"], width).eval()
        self.head.load_state_dict(bundle["head_state"])

    def crop(self, rgb):
        return resize(rgb, self.key)

    @torch.inference_mode()
    def predict_crop(self, image):
        x = tensor(image, self.key).unsqueeze(0)
        pooled = features(self.encoder, x)
        logit = self.head(standardize(pooled, self.center, self.scale)).item()
        if not math.isfinite(logit):
            raise ValueError("Detector produced a non-finite logit")
        score = torch.sigmoid(torch.tensor(logit / self.temperature + self.offset))
        return logit, score.item()

    def predict(self, rgb):
        return self.predict_crop(self.crop(rgb))


def _patch_gradient_energy(patch):
    arr = np.asarray(patch, dtype=np.float32)
    return float(np.abs(arr[:, 1:] - arr[:, :-1]).mean() + np.abs(arr[1:, :] - arr[:-1, :]).mean())


def extract_native_patch(rgb, side, training=False, rng=None):
    w, h = rgb.size
    if min(w, h) < side:
        scale = side / min(w, h)
        nw = max(side, int(round(w * scale)))
        nh = max(side, int(round(h * scale)))
        rgb = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
        w, h = rgb.size
    max_x, max_y = w - side, h - side
    if max_x == 0 and max_y == 0:
        return rgb.crop((0, 0, side, side))
    if not training:
        xs = sorted({0, max_x // 2, max_x})
        ys = sorted({0, max_y // 2, max_y})
        best_patch = None
        best_score = -1.0
        for y in ys:
            for x in xs:
                crop = rgb.crop((x, y, x + side, y + side))
                score = _patch_gradient_energy(crop)
                if score > best_score:
                    best_score = score
                    best_patch = crop
        return best_patch
    gen = rng if rng is not None else random
    if gen.random() < 0.70:
        candidates = []
        for _ in range(4):
            x = gen.randint(0, max_x)
            y = gen.randint(0, max_y)
            crop = rgb.crop((x, y, x + side, y + side))
            candidates.append((_patch_gradient_energy(crop), crop))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[gen.randint(0, min(1, len(candidates) - 1))][1]
    x = gen.randint(0, max_x)
    y = gen.randint(0, max_y)
    return rgb.crop((x, y, x + side, y + side))


def prepare_dual_views(rgb, key, training=False, rng=None):
    side = ENCODERS[key][1]
    return resize(rgb, key), extract_native_patch(rgb, side, training=training, rng=rng)


def dual_tensors(global_pil, native_pil, key):
    mean, std = _norm_stats(key)
    xg_raw = TF.to_tensor(global_pil)
    xn_raw = TF.to_tensor(native_pil)
    return TF.normalize(xg_raw, mean, std), TF.normalize(xn_raw, mean, std), xg_raw, xn_raw


def _make_srm_kernels():
    kernels = torch.tensor([
        [[0.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, 0.0, 0.0]],
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        [[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]],
    ], dtype=torch.float32)
    weight = torch.zeros(9, 3, 3, 3, dtype=torch.float32)
    for c in range(3):
        for k in range(3):
            weight[c * 3 + k, c] = kernels[k]
    return weight


class ForensicResidualStem(nn.Module):
    """Multi-scale SRM pixel-residual CNN and 2D FFT radial/directional spectrum branch."""

    def __init__(self, side=256):
        super().__init__()
        self.side = int(side)
        self.srm = nn.Conv2d(3, 9, 3, padding=1, bias=False)
        self.srm.weight.data.copy_(_make_srm_kernels())
        self.srm.requires_grad_(False)
        self.conv = nn.Sequential(
            nn.Conv2d(9, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
        )
        self._init_fft_buffers(self.side)
        self.fft_norm = nn.LayerNorm(24)
        self.proj = nn.Sequential(nn.Linear(536, 128), nn.LayerNorm(128), nn.GELU())

    def _init_fft_buffers(self, side):
        w1 = torch.hann_window(side, periodic=False, dtype=torch.float32)
        hann = torch.outer(w1, w1)
        fy = torch.fft.fftfreq(side)[:, None]
        fx = torch.fft.rfftfreq(side)[None, :]
        radius = torch.hypot(fy, fx)
        bin_idx = (radius.clamp(max=0.499999) / 0.5 * 16).long().reshape(-1)
        bin_counts = torch.bincount(bin_idx, minlength=16).float().clamp_min(1.0)
        half_mult = torch.ones((side, side // 2 + 1), dtype=torch.float32)
        half_mult[:, 1:(side + 1) // 2] = 2.0
        cardinal = (radius >= 0.15) & ((fx.abs() < 0.05) | (fy.abs() < 0.05))
        diagonal = (radius >= 0.15) & (~cardinal)
        self.register_buffer("hann", hann, persistent=False)
        self.register_buffer("bin_idx", bin_idx, persistent=False)
        self.register_buffer("bin_counts", bin_counts, persistent=False)
        self.register_buffer("half_mult", half_mult, persistent=False)
        self.register_buffer("mask_low", (radius < 0.10).float(), persistent=False)
        self.register_buffer("mask_mid", ((radius >= 0.10) & (radius < 0.25)).float(), persistent=False)
        self.register_buffer("mask_high", (radius >= 0.25).float(), persistent=False)
        self.register_buffer("mask_nyq", (radius >= 0.40).float(), persistent=False)
        self.register_buffer("mask_card", cardinal.float(), persistent=False)
        self.register_buffer("mask_diag", diagonal.float(), persistent=False)

    def _srm_pool(self, x):
        res = self.srm(x).clamp(-2.0, 2.0)
        feat = self.conv(res)
        std, mean = torch.std_mean(feat, dim=(2, 3), correction=0)
        return torch.cat([mean, std], dim=1)

    def _fft_features(self, xn):
        if xn.shape[-1] != self.side or xn.shape[-2] != self.side:
            self._init_fft_buffers(xn.shape[-1])
            for name in ("hann", "bin_idx", "bin_counts", "half_mult", "mask_low",
                         "mask_mid", "mask_high", "mask_nyq", "mask_card", "mask_diag"):
                setattr(self, name, getattr(self, name).to(xn.device))
            self.side = xn.shape[-1]
        lum = 0.299 * xn[:, 0] + 0.587 * xn[:, 1] + 0.114 * xn[:, 2]
        centered = (lum - lum.mean(dim=(-2, -1), keepdim=True)) * self.hann
        raw_power = (torch.abs(torch.fft.rfft2(centered)) ** 2) * self.half_mult
        log_power = torch.log1p(raw_power)
        flat_log = log_power.flatten(1)
        radial = torch.zeros((xn.shape[0], 16), device=xn.device, dtype=torch.float32)
        radial.scatter_add_(1, self.bin_idx.unsqueeze(0).expand(xn.shape[0], -1), flat_log)
        radial = radial / self.bin_counts.unsqueeze(0)

        eps = 1e-6
        total = raw_power.sum(dim=(-2, -1)) + eps
        low_e = (raw_power * self.mask_low).sum(dim=(-2, -1))
        mid_e = (raw_power * self.mask_mid).sum(dim=(-2, -1))
        high_e = (raw_power * self.mask_high).sum(dim=(-2, -1))
        nyq_e = (raw_power * self.mask_nyq).sum(dim=(-2, -1))
        card_e = (raw_power * self.mask_card).sum(dim=(-2, -1))
        diag_e = (raw_power * self.mask_diag).sum(dim=(-2, -1))

        high_mean = (log_power * self.mask_high).sum(dim=(-2, -1)) / self.mask_high.sum().clamp_min(1.0)
        high_var = (((log_power - high_mean[:, None, None]) ** 2) * self.mask_high).sum(dim=(-2, -1))
        high_std = (high_var / self.mask_high.sum().clamp_min(1.0)).sqrt()

        extra = torch.stack([
            low_e / total,
            mid_e / total,
            high_e / total,
            nyq_e / total,
            card_e / (card_e + diag_e + eps),
            torch.log((high_e + eps) / (low_e + eps)).clamp(-12.0, 12.0) / 12.0,
            (radial[:, 12:].mean(dim=1) - radial[:, :4].mean(dim=1)).clamp(-12.0, 12.0) / 12.0,
            high_std.clamp(0.0, 10.0) / 10.0,
        ], dim=1)
        return self.fft_norm(torch.cat([radial, extra], dim=1))

    def forward(self, xg_raw, xn_raw):
        with torch.amp.autocast(device_type=xg_raw.device.type, enabled=False):
            xg = xg_raw.float()
            xn = xn_raw.float()
            srm_feat = torch.cat([self._srm_pool(xg), self._srm_pool(xn)], dim=1)
            fft_feat = self._fft_features(xn)
            return self.proj(torch.cat([srm_feat, fft_feat], dim=1))


class TokenAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.proj = nn.Sequential(nn.Linear(dim, 128), nn.LayerNorm(128), nn.GELU())

    def forward(self, tokens):
        weights = torch.softmax(self.attn(tokens), dim=1)
        pooled = (tokens * weights).sum(dim=1)
        return self.proj(pooled)


class ForensicNet(nn.Module):
    """Dual-view ViT + SRM/FFT forensic detector."""

    def __init__(self, key, pretrained=False):
        super().__init__()
        self.key = key
        side = ENCODERS[key][1]
        self.encoder = build_encoder(key, pretrained=pretrained)
        dim = self.encoder.num_features
        depth = len(self.encoder.blocks)
        self.layer_indices = [depth // 4 - 1, depth // 2 - 1, (3 * depth) // 4 - 1, depth - 1]
        self.forensic = ForensicResidualStem(side)
        self.depth_proj = nn.Sequential(nn.Linear(8 * dim, 256), nn.LayerNorm(256), nn.GELU())
        self.attn_pool = TokenAttentionPool(dim)
        self.view_fuse = nn.Sequential(nn.Linear(384 * 3, 256), nn.LayerNorm(256), nn.GELU())
        self.forensic_drop = nn.Dropout(0.35)
        self.classifier = nn.Sequential(
            nn.LayerNorm(384),
            nn.Dropout(0.25),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(192, 1),
        )
        self.aux_global = nn.Linear(384, 1)
        self.aux_native = nn.Linear(384, 1)
        self.aux_forensic = nn.Linear(128, 1)

    def head_modules(self):
        return (self.forensic, self.depth_proj, self.attn_pool, self.view_fuse,
                self.classifier, self.aux_global, self.aux_native, self.aux_forensic)

    def forward(self, xg_norm, xn_norm, xg_raw, xn_raw, *, return_aux=False):
        batch = xg_norm.shape[0]
        both = torch.cat([xg_norm, xn_norm], dim=0)
        maps = self.encoder.forward_intermediates(
            both, indices=self.layer_indices, output_fmt="NLC", intermediates_only=True)
        stats = []
        last_normed = None
        for tokens in maps:
            normed = nn.functional.layer_norm(tokens.float(), (tokens.shape[-1],))
            std, mean = torch.std_mean(normed, dim=1, correction=0)
            stats.extend([mean, std])
            last_normed = normed
        depth_feat = self.depth_proj(torch.cat(stats, dim=1))
        attn_feat = self.attn_pool(last_normed)
        view_emb = torch.cat([depth_feat, attn_feat], dim=1)
        g_emb, n_emb = view_emb[:batch], view_emb[batch:]
        f_emb = self.forensic(xg_raw, xn_raw)
        fused = self.view_fuse(torch.cat([g_emb, n_emb, (g_emb - n_emb).abs()], dim=1))
        logit = self.classifier(torch.cat([fused, self.forensic_drop(f_emb)], dim=1)).flatten()
        if return_aux:
            return (logit, self.aux_global(g_emb).flatten(),
                    self.aux_native(n_emb).flatten(), self.aux_forensic(f_emb).flatten())
        return logit


def _cast_state_float32(state):
    return {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in state.items()}


class ForensicVisionDetector:
    def __init__(self, bundle):
        self.key = bundle["encoder"]
        if (bundle.get("schema") != 3 or self.key not in ENCODERS
                or bundle.get("preprocess") != PREPROCESS_V3
                or bundle.get("positive_class") != "ai_or_manipulated"):
            raise ValueError("Unsupported schema-3 forensic detector contract")
        self.architecture = f"{ENCODERS[self.key][2]} Dual-View Forensic"
        self.input_size = ENCODERS[self.key][1]
        self.input_mode = "dual"
        self.data_id = bundle["data_id"]
        self.epoch = bundle["selected_epoch"]
        self.temperature = float(bundle["temperature"])
        self.offset = float(bundle["offset"])
        if not math.isfinite(self.offset) or not 0 < self.temperature < math.inf:
            raise ValueError("Invalid calibration")
        self.net = ForensicNet(self.key, pretrained=False)
        self.net.encoder.load_state_dict(_cast_state_float32(bundle["encoder_state"]))
        missing, unexpected = self.net.load_state_dict(_cast_state_float32(bundle["head_state"]), strict=False)
        if unexpected or any(not k.startswith("encoder.") for k in missing):
            raise ValueError("Incompatible schema-3 head state")
        self.net.eval()

    def crop(self, rgb):
        return resize(rgb, self.key)

    def prepare(self, rgb):
        global_pil, native_pil = prepare_dual_views(rgb, self.key, training=False)
        return global_pil, (global_pil, native_pil)

    @torch.inference_mode()
    def predict_prepared(self, pair):
        global_pil, native_pil = pair
        xg_n, xn_n, xg_r, xn_r = dual_tensors(global_pil, native_pil, self.key)
        logit = float(self.net(xg_n.unsqueeze(0), xn_n.unsqueeze(0),
                               xg_r.unsqueeze(0), xn_r.unsqueeze(0)).item())
        if not math.isfinite(logit):
            raise ValueError("Detector produced a non-finite logit")
        score = float(torch.sigmoid(torch.tensor(logit / self.temperature + self.offset)).item())
        return logit, score

    @torch.inference_mode()
    def predict_crop(self, image):
        return self.predict_prepared((image, image))

    def predict(self, rgb):
        return self.predict_prepared(self.prepare(rgb)[1])
