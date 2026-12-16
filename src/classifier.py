"""Step 7 helper: load the final CottonCare model and classify one photo.

Used by app.py. Kept separate from train_cnn.py so the app does not need the
training code (and does not download ImageNet weights on every start).

  model, info = load_model()
  top, band = classify(image, model, info)
    top  : list of (class name, probability), best first (3 entries)
    band : "high", "medium" or "low" (confidence rule from Step 5)

  check_leaf(image, model, info)          "cotton", "unfamiliar" or "other" (Step 10)
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models/cottoncare_model.pt"
INFO_FILE = ROOT / "models/model_info.json"
UNKNOWN_FILE = ROOT / "models/unknown_check.npz"   # made by src/unknown_check.py


def load_model():
    """The saved network (eval mode) + model_info.json (classes, thresholds, metrics)."""
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)  # our own file
    if ckpt["arch"] == "small":
        model = models.mobilenet_v3_small(weights=None)
    else:
        model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    info["transform"] = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    info["classes"] = ckpt["classes"]
    if UNKNOWN_FILE.exists():    # missing only before src/unknown_check.py ran once
        with np.load(UNKNOWN_FILE) as rule:
            info["unknown_check"] = {"weights": rule["weights"], "offset": float(rule["offset"]),
                                     "train": rule["train"].astype(np.float32),
                                     "threshold": float(rule["threshold"]),
                                     "neighbours": int(rule["neighbours"])}
    return model, info


def confidence_band(confidence, thresholds):
    """Same rule as Step 5: high / medium / low."""
    if confidence >= thresholds["high"]:
        return "high"
    if confidence < thresholds["low"]:
        return "low"
    return "medium"


def prepare(image):
    """Phone photos: apply the EXIF rotation and convert to RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


@torch.no_grad()
def classify(image: Image.Image, model, info, k=3):
    """Top-k classes with probabilities, and the confidence band of the best one."""
    x = info["transform"](prepare(image)).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0]
    values, idx = probs.topk(k)
    top = [(info["classes"][i], float(p)) for p, i in zip(values, idx)]
    return top, confidence_band(top[0][1], info["thresholds"])


@torch.no_grad()
def check_leaf(image: Image.Image, model, info):
    """Runs before the diagnosis (made by src/unknown_check.py). It is a check, not a proof.
    "other"      : does not look like a cotton leaf
    "unfamiliar" : cotton, but unlike the training photos -> the diagnosis is less reliable
    "cotton"     : similar to the training photos"""
    x = info["transform"](prepare(image)).unsqueeze(0)
    features = model.avgpool(model.features(x)).flatten().numpy()
    rule = info["unknown_check"]
    if features @ rule["weights"] + rule["offset"] < 0:
        return "other"
    similarity = rule["train"] @ (features / np.linalg.norm(features))
    closest = np.sort(similarity)[-rule["neighbours"]:]
    return "cotton" if closest.mean() >= rule["threshold"] else "unfamiliar"


if __name__ == "__main__":
    # Quick check: python src/classifier.py path/to/leaf.jpg
    import sys
    model, info = load_model()
    with Image.open(sys.argv[1]) as img:
        top, band = classify(img, model, info)
    print(band, [(c, round(p, 3)) for c, p in top])
