"""Generate offline prostate localization maps from individual MRI volumes (Supplement §2.2.1)."""

import argparse
import json
import os
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm


class BiomedCLIPWrapper(torch.nn.Module):
    def __init__(self, model_path, device):
        super().__init__()
        self.device = device
        with open(os.path.join(model_path, "open_clip_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)

        sd = torch.load(os.path.join(model_path, "open_clip_pytorch_model.bin"), map_location="cpu")
        state = {}
        for key, value in sd.get("state_dict", sd).items():
            if key.startswith("module."):
                key = key[7:]
            # The OpenCLIP wrapper stores the visual projection under its head.
            key = key.replace("visual.head.proj.", "visual.proj.", 1)
            key = key.replace("text.transformer.", "text.trunk.", 1)
            state[key] = value
        self.model = _BiomedCLIPCore(
            cfg["model_cfg"]["vision_cfg"]["timm_model_name"],
            os.path.join(model_path, "biomedbert"),
            cfg["model_cfg"]["embed_dim"],
            state.keys(),
        )
        # The text backbone can also be supplied by the local biomedbert directory.
        result = self.model.load_state_dict(state, strict=False)
        required = {k for k, _ in self.model.named_parameters() if k.startswith(("visual.", "text.proj."))}
        missing = sorted(required.intersection(result.missing_keys))
        if missing:
            raise ValueError(f"Incompatible BiomedCLIP snapshot. Missing model parameters: {missing}")
        self.model.to(device).eval()

        mean = torch.tensor(cfg.get("preprocess_cfg", {})["mean"]).view(1, 3, 1, 1).to(device)
        std = torch.tensor(cfg.get("preprocess_cfg", {})["std"]).view(1, 3, 1, 1).to(device)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_path, "biomedbert"))

    def encode_image(self, img):
        return self.model.encode_image((img.to(self.device) - self.mean) / self.std)

    def encode_text(self, text):
        tok = self.tokenizer(text, padding="max_length", truncation=True, max_length=256, return_tensors="pt").to(self.device)
        return self.model.encode_text(tok["input_ids"], tok["attention_mask"])


class _BiomedCLIPCore(torch.nn.Module):
    def __init__(self, timm_name, bert_path, embed_dim, keys):
        super().__init__()
        self.visual = torch.nn.Module()
        self.text = torch.nn.Module()
        self.visual.trunk = timm.create_model(timm_name, pretrained=False, num_classes=0, global_pool="")
        self.visual.proj = torch.nn.Linear(
            self.visual.trunk.num_features, embed_dim, bias="visual.proj.bias" in keys
        )
        self.text.trunk = AutoModel.from_pretrained(bert_path)
        self.text.proj = torch.nn.Sequential(
            torch.nn.Linear(768, 640, bias="text.proj.0.bias" in keys),
            torch.nn.GELU(),
            torch.nn.Linear(640, embed_dim, bias="text.proj.2.bias" in keys),
        )

    def encode_image(self, x):
        feat = self.visual.trunk.forward_features(x)
        return F.normalize(self.visual.proj(feat[:, 0, :] if feat.dim() == 3 else feat), dim=-1)

    def encode_text(self, ids, mask):
        return F.normalize(self.text.proj(self.text.trunk(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]), dim=-1)


def normalize01(x):
    min_v, max_v = x.min(), x.max()
    if max_v - min_v < 1e-8:
        return np.zeros_like(x)
    return (x - min_v) / (max_v - min_v)


@torch.no_grad()
def get_saliency(model, img_tensor, prompt, device):
    H, W = img_tensor.shape[-2:]
    text_emb = model.encode_text([prompt])
    text_emb = text_emb.mean(dim=0, keepdim=True)
    text_emb = F.normalize(text_emb, dim=-1)

    img_in = F.interpolate(
        img_tensor.to(device)[None, None].repeat(1, 3, 1, 1),
        size=(224, 224), mode="bilinear", align_corners=False,
    )
    img_in = (img_in - model.mean) / model.std

    feat = model.model.visual.trunk.forward_features(img_in)
    tokens = feat[:, 1:, :]
    patch_emb = F.normalize(model.model.visual.proj(tokens), dim=-1)

    sim = (patch_emb * text_emb.unsqueeze(1)).sum(dim=-1).squeeze()
    sim = sim.detach().cpu().numpy().reshape(14, 14)
    sim = cv2.resize(normalize01(sim), (W, H), interpolation=cv2.INTER_CUBIC)
    return normalize01(sim)


def compute_v8_prior(img, score_map=None):
    """Spatial Gaussian on the rotated slice, independent of the CLIP score."""
    H, W = img.shape
    img_blur = cv2.GaussianBlur(img, (15, 15), 0)

    # Upper 60% of the slice and central 60% of its width.
    x_start = int(W * 0.20)
    x_end = int(W * 0.80)
    roi = img_blur[:int(H * 0.6), x_start:x_end]

    thr = np.percentile(roi, 99.5)
    bw = (roi >= thr).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)

    num, _, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    cx, cy = 0.5, 0.5

    if num > 1:
        max_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        largest_area = stats[max_idx, cv2.CC_STAT_AREA]

        if largest_area > (H * W * 0.005):
            bcx = (centroids[max_idx, 0] + x_start) / W
            bcy = centroids[max_idx, 1] / H
            if bcy < 0.6:
                cx = 0.5 * bcx + 0.25
                cy = min(0.92, bcy + 0.12)

    sx, sy = W * 0.18, H * 0.10
    yg, xg = np.mgrid[:H, :W].astype(np.float32)
    prior = np.exp(-((xg - cx*W)**2)/(2*sx**2) - ((yg - cy*H)**2)/(2*sy**2))
    return normalize01(prior) ** 2


def image_files(site):
    """Prefer the image directory and skip common labels in mixed directories."""
    folder = site / "image" if (site / "image").is_dir() else site
    return sorted(
        f for f in folder.glob("*.nii.gz")
        if not f.name.lower().endswith(("_segmentation.nii.gz", "_mask.nii.gz", "_label.nii.gz", "_seg.nii.gz"))
    )


def save_prior(path, soft_map, mid_idx):
    # Invert the encoder rotation (native XY), then match the YX slice grid
    # consumed by PASS. Keep this transformation explicit even on square scans.
    native_yx = np.rot90(soft_map, k=-1).T
    np.savez_compressed(
        path, soft_map=native_yx.astype(np.float16), slice_idx=np.int32(mid_idx)
    )


def main(args):
    model = BiomedCLIPWrapper(args.model_path, args.device)
    count = 0
    for domain in ("BMC", "I2CVB", "UCL", "BIDMC", "HK", "RUNMC"):
        files = image_files(Path(args.data_path) / domain)
        if not files:
            continue
        save_root = Path(args.save_path) / domain
        save_root.mkdir(parents=True, exist_ok=True)
        for path in tqdm(files, desc=domain):
            vol = nib.load(str(path)).get_fdata()
            if vol.ndim != 3 or not np.isfinite(vol).all():
                raise ValueError(f"Expected a finite 3D MRI volume: {path}")
            low, high = np.percentile(vol, (1, 99))
            mid_idx = vol.shape[2] // 2
            img_mid = np.rot90(vol[:, :, mid_idx])
            img_mid = np.clip((img_mid - low) / (high - low + 1e-8), 0, 1)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img_mid = clahe.apply((img_mid * 255).astype(np.uint8)).astype(np.float32) / 255.0

            saliency = get_saliency(model, torch.from_numpy(img_mid), "Prostate gland.", args.device)
            soft_map = normalize01(saliency * compute_v8_prior(img_mid))
            case_name = path.name[:-len(".nii.gz")]
            save_prior(save_root / f"{case_name}_clip.npz", soft_map, mid_idx)
            count += 1

    if not count:
        raise FileNotFoundError(f"No input MRI volumes under {args.data_path}/<domain>[/image]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model_path", required=True, help="Local BiomedCLIP snapshot directory.")
    parser.add_argument("--data_path", required=True, help="Parent of <domain>[/image] directories of MRI scans only.")
    parser.add_argument("--save_path", required=True, help="Output root for <domain>/<case>_clip.npz files.")
    main(parser.parse_args())
