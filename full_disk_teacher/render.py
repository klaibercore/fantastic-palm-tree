"""
Turn flat daily VIIRS mosaics into photos that look like NASA EPIC's.

EPIC is a million miles away, so its view of the Earth is an orthographic
projection. Any point of the globe can be put in the middle, which gives
labelled full-disc training views from places and days EPIC never covered.

  python render.py colour      fit how VIIRS colours map to EPIC colours
  python render.py pool        render 48,000 views, a quarter per process
"""

import argparse
import json
import math
import multiprocessing as mp

import numpy as np
import torch
import torch.nn.functional as F

from common import DATA, load

RINGS = 16
PARTS, EACH = 4, 12000


def views(mosaics, days, lon, lat, radius, oversample=4):
    """Orthographic views, north up. Returns images in 0..1, the ring of each pixel, and disc coverage."""
    n = 64 * oversample
    c = (torch.arange(n) + 0.5) / oversample - 32
    y, x = torch.meshgrid(-c / radius, c / radius, indexing="ij")
    r2 = x ** 2 + y ** 2
    on = r2 < 1
    z = torch.sqrt((1 - r2).clamp(min=0))
    la, lo = torch.deg2rad(lat)[:, None, None], torch.deg2rad(lon)[:, None, None]
    plat = torch.asin((y * torch.cos(la) + z * torch.sin(la)).clamp(-1, 1))
    plon = torch.remainder(lo + torch.atan2(x.expand_as(plat), z * torch.cos(la) - y * torch.sin(la)) + math.pi, 2 * math.pi)
    height, width = mosaics.shape[1:3]
    u = (plon / (2 * math.pi) * width).long().clamp(0, width - 1)
    v = ((0.5 - plat / math.pi) * height).long().clamp(0, height - 1)
    images = mosaics[days[:, None, None], v, u].permute(0, 3, 1, 2).float() / 255 * on
    pool = lambda t: F.avg_pool2d(t, oversample)  # noqa: E731
    return pool(images), pool(torch.sqrt(r2)[None, None])[0, 0], pool(on[None, None].float())[0, 0]


def to_epic(images, rho, on, coef):
    """EPIC's haze, contrast and limb: a quadratic per channel and ring."""
    w = coef[:, (rho * RINGS).long().clamp(max=RINGS - 1)]
    return (w[..., 0] + w[..., 1] * images + w[..., 2] * images ** 2) * on


def fit_colour():
    """Fit the colour map on validation photos and the mosaics of the same days. Positions are not used for training."""
    X, Y, dates = load("epic_val")
    mosaics = torch.from_numpy(np.load(DATA / "viirs_match.npy"))
    day = {d: i for i, d in enumerate(json.loads((DATA / "viirs_match_dates.json").read_text()))}
    keep = [i for i, d in enumerate(dates) if d in day]
    X, Y = X[keep].float() / 255, Y[keep]
    days = torch.tensor([day[dates[i]] for i in keep])
    radius = ((X.mean(1) > 0.06).sum((1, 2)) / math.pi).sqrt()
    pairs = [[[] for _ in range(RINGS)] for _ in range(3)]
    same = []
    for i in range(len(keep)):
        view, rho, _ = views(mosaics, days[i:i + 1], Y[i:i + 1, 0], Y[i:i + 1, 1], radius[i].item())
        inner = rho < 0.85
        same.append(torch.corrcoef(torch.stack([view[0].mean(0)[inner], X[i].mean(0)[inner]]))[0, 1])
        lit, ring = view[0].amax(0) > 0.03, (rho * RINGS).long().clamp(max=RINGS - 1)
        for q in range(RINGS):
            m = (ring == q) & lit & (rho < 1.02)
            for c in range(3):
                pairs[c][q].append(torch.stack([view[0, c][m], X[i, c][m]], 1))
    coef = torch.zeros(3, RINGS, 3)
    for c in range(3):
        for q in range(RINGS):
            p = torch.cat(pairs[c][q])
            coef[c, q] = torch.linalg.lstsq(torch.stack([torch.ones(len(p)), p[:, 0], p[:, 0] ** 2], 1), p[:, 1:]).solution[:, 0]
    torch.save({"coef": coef, "radius": (radius.min().item(), radius.max().item())}, DATA / "colour.pt")
    print(f"{len(keep)} photos matched, correlation of brightness with the rendered view {torch.stack(same).mean():.2f}")


def build(part):
    """Render one part of the pool."""
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(100 + part)
    mosaics = torch.from_numpy(np.array(np.load(DATA / "viirs.npy", mmap_mode="r"), copy=False))
    colour = torch.load(DATA / "colour.pt", weights_only=True)
    low, high = colour["radius"][0] - 0.4, colour["radius"][1] + 0.4
    X = np.lib.format.open_memmap(DATA / f"pool_{part}_X.npy", "w+", np.uint8, (EACH, 3, 64, 64))
    Y = np.zeros((EACH, 2), np.float32)
    for at in range(0, EACH, 16):
        n = min(16, EACH - at)
        days = torch.randint(len(mosaics), (n,), generator=g)
        lon, lat = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 60 - 30
        radius = (torch.rand(1, generator=g) * (high - low) + low).item()
        images = to_epic(*views(mosaics, days, lon, lat, radius), colour["coef"])
        X[at:at + n] = (images.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        Y[at:at + n] = torch.stack([lon, lat], 1).numpy()
    X.flush()
    np.save(DATA / f"pool_{part}_Y.npy", Y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["colour", "pool"])
    if parser.parse_args().what == "colour":
        fit_colour()
    else:
        with mp.Pool(PARTS) as workers:
            workers.map(build, range(PARTS))
