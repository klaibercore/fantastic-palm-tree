"""Paths, data loading and metrics shared by the full-disc teacher experiment."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from datasets import CoordinateNormalizer  # noqa: E402
from models import LocationRegressor  # noqa: E402

DATA = Path(os.environ.get("FULL_DISK_DATA", HERE / "data"))
RUNS = DATA / "runs"
SPLIT = HERE / "split.json"  # the study's own train / validation / test dates

# One frame of the six test dates was missing when the study was measured, so its
# 75 photos are the 76 published ones without this. With it left out, the shipped
# weights reproduce the published 401.051 km.
LEFT_OUT = "epic_1b_20260421221300"
_KM = CoordinateNormalizer()


def split_dates():
    """The study's date split, from its metrics file."""
    return json.loads(SPLIT.read_text())


def encode(coords):
    """[lon, lat] in degrees -> [sin(lon), cos(lon), lat/90]."""
    lon = torch.deg2rad(coords[:, 0])
    return torch.stack([lon.sin(), lon.cos(), coords[:, 1] / 90], 1)


def decode(out):
    """[sin(lon), cos(lon), lat/90] -> [lon, lat] in degrees."""
    return torch.stack([torch.rad2deg(torch.atan2(out[:, 0], out[:, 1])), out[:, 2] * 90], 1)


def distance_km(out, coords):
    """Great-circle error of raw outputs, per photo."""
    return _KM.compute_haversine_distance(decode(out), coords)


def load(name):
    """Images as uint8 [N,3,64,64], coordinates, and the dates where there are any."""
    data = np.load(DATA / f"{name}.npz")
    keep = np.arange(len(data["X"]))
    if name == "epic_test":
        keep = np.flatnonzero(data["name"] != LEFT_OUT)
    dates = data["date"][keep] if "date" in data else None
    return torch.from_numpy(data["X"][keep]).permute(0, 3, 1, 2), torch.from_numpy(data["Y"][keep]), dates


def to_input(images):
    """uint8 -> [0, 1], channels last, which is what makes the CPU convolutions fast."""
    return (images.float() / 255).contiguous(memory_format=torch.channels_last)


def make_model(dropout=0.0):
    """The browser architecture: 404,099 weights and the circular longitude head."""
    return LocationRegressor(output_dim=3, dropout_rate=dropout)


def pack(model):
    """All weights as one vector, in the order of the site's regressor_weights.bin."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def unpack(model, vector):
    """Write a weight vector back into a model."""
    at = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(vector[at:at + p.numel()].view(p.shape))
            at += p.numel()
    return model


def predict(model, images, batch=256):
    """Raw outputs in evaluation mode, in full precision."""
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(to_input(part)) for part in images.split(batch)])
