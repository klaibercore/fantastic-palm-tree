"""
Map the loss surface of LocationRegressor over 2D slices of its weight space.

The model has ~404k weights, so the full surface cannot be drawn. Two planes are
evaluated, both passing exactly through the trained weights at (0, 0):

  path    axes = top two principal components of the weights visited in training
  random  two random directions, filter-normalised (Li et al., 2018)

Usage:
  python loss_surface.py download --frames 8000
  python loss_surface.py train --epochs 60
  python loss_surface.py surface --grid 41
"""

import argparse
import ast
import glob
import io
import json
import logging
import multiprocessing as mp
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from config import Config
from datasets import CoordinateNormalizer
from models import LocationRegressor

logger = logging.getLogger(__name__)

IMAGE_URL = "https://epic.gsfc.nasa.gov/archive/natural/{date}/jpg/{name}.jpg"


# ── Data ──

def download(args):
    """Fetch whole dates of EPIC JPGs, shrinking each to 64x64 on arrival."""
    import requests
    from PIL import Image

    files = sorted(glob.glob("combined/*.json"))
    random.Random(args.seed).shuffle(files)
    rows = []
    for path in files:
        if len(rows) >= args.frames:
            break
        date = os.path.basename(path)[:10]
        with open(path) as f:
            for item in json.load(f):
                c = item["centroid_coordinates"]
                c = ast.literal_eval(c) if isinstance(c, str) else c
                rows.append((date, item["image"].removesuffix(".png"), c["lon"], c["lat"]))

    local = threading.local()

    def fetch(row):
        if not hasattr(local, "session"):
            local.session = requests.Session()
        url = IMAGE_URL.format(date=row[0].replace("-", "/"), name=row[1])
        for attempt in range(4):
            try:
                r = local.session.get(url, timeout=30)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                image = Image.open(io.BytesIO(r.content)).convert("RGB")
                return np.asarray(image.resize((64, 64), Image.BILINEAR), np.uint8)
            except (requests.RequestException, OSError) as e:
                error = e
                time.sleep(1.5 * (attempt + 1))
        logger.warning("Skipping %s: %s", row[1], error)
        return None

    with ThreadPoolExecutor(10) as pool:
        images = list(pool.map(fetch, rows))
    kept = [(r, im) for r, im in zip(rows, images) if im is not None]
    os.makedirs(args.dir, exist_ok=True)
    np.savez(
        os.path.join(args.dir, "frames.npz"),
        X=np.stack([im for _, im in kept]),
        Y=np.array([[r[2], r[3]] for r, _ in kept], np.float32),
        date=np.array([r[0] for r, _ in kept]),
        name=np.array([r[1] for r, _ in kept]),
    )
    logger.info("Saved %d of %d frames", len(kept), len(rows))


def load_split(run_dir, seed):
    """Load frames and split them by date (80/10/10), as SatelliteImageDataset does."""
    data = np.load(os.path.join(run_dir, "frames.npz"))
    X = torch.from_numpy(data["X"]).permute(0, 3, 1, 2)
    Y = torch.from_numpy(data["Y"])
    dates = sorted(set(data["date"].tolist()))
    random.Random(seed).shuffle(dates)
    n_train, n_val = int(len(dates) * 0.8), int(len(dates) * 0.1)
    parts = {
        "train": dates[:n_train],
        "val": dates[n_train:n_train + n_val],
        "test": dates[n_train + n_val:],
    }
    split = {}
    for name, part in parts.items():
        idx = torch.from_numpy(np.flatnonzero(np.isin(data["date"], part)))
        split[name] = (X[idx], Y[idx])
    return split


# ── Loss ──

def to_input(X):
    """Scale uint8 images to [0, 1]; channels-last makes CPU convolutions much faster."""
    return (X.float() / 255).contiguous(memory_format=torch.channels_last)


def batched_predict(model, X, batch=256):
    """Predict coordinates in degrees for uint8 images."""
    with torch.inference_mode():
        return torch.cat([model(to_input(X[i:i + batch])) for i in range(0, len(X), batch)])


def measure(pred, Y, norm):
    """Training loss, its lon/lat parts, the loss without the clamp, and mean error in km."""
    clamped = (norm.normalize(pred) - norm.normalize(Y)) ** 2
    span = torch.tensor([norm.lon_max - norm.lon_min, norm.lat_max - norm.lat_min])
    free = ((pred - Y) / span) ** 2
    return [
        clamped.mean().item(), clamped[:, 0].mean().item(), clamped[:, 1].mean().item(),
        free.mean().item(), norm.compute_haversine_distance(pred, Y).mean().item(),
    ]


METRICS = ["loss", "lon", "lat", "unclamped", "km"]


# ── Training ──

def train(args):
    """Train with the project's default recipe, saving the weights along the way."""
    cfg = Config().training
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    split = load_split(args.dir, args.seed)
    X, Y = split["train"]
    Xv, Yv = split["val"]
    norm = CoordinateNormalizer(Y)
    model = LocationRegressor(config=Config().model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, cfg.step_size, cfg.gamma)
    probe = torch.randperm(len(X))[:1024]
    per_epoch = -(-len(X) // cfg.batch_size)
    early = max(1, per_epoch // 5)
    weights, log = [], []

    def snapshot(step):
        model.eval()
        tr = measure(batched_predict(model, X[probe]), Y[probe], norm)
        va = measure(batched_predict(model, Xv), Yv, norm)
        weights.append(parameters_to_vector(model.parameters()).detach().clone())
        log.append({"epoch": round(step / per_epoch, 3), "train": tr, "val": va})
        model.train()

    snapshot(0)
    step, start = 0, time.time()
    for epoch in range(args.epochs):
        for idx in torch.randperm(len(X)).split(cfg.batch_size):
            opt.zero_grad()
            pred = model(to_input(X[idx]))
            loss = torch.nn.functional.mse_loss(norm.normalize(pred), norm.normalize(Y[idx]))
            loss.backward()
            opt.step()
            step += 1
            # Most of the movement is early on, so sample the first epochs densely.
            if step % per_epoch == 0 or (epoch < 3 and step % early == 0):
                snapshot(step)
        sched.step()
        logger.info("epoch %d  train %.5f  val %.5f  val %.0f km  %.0fs", epoch + 1,
                    log[-1]["train"][0], log[-1]["val"][0], log[-1]["val"][4], time.time() - start)
    torch.save({"weights": torch.stack(weights), "log": log, "probe": probe,
                "seed": args.seed}, os.path.join(args.dir, "trajectory.pth"))


# ── Surface ──

def path_plane(W, centre):
    """Top two principal directions of the training path around the trained weights."""
    D = W - centre
    _, S, V = torch.linalg.svd(D, full_matrices=False)
    share = (S[:2] ** 2 / (S ** 2).sum()).tolist()
    return V[0], V[1], D @ V[:2].T, share


def random_plane(model, centre, seed):
    """Two random directions rescaled filter by filter to the trained weights' norms."""
    g = torch.Generator().manual_seed(seed)
    dirs = []
    for _ in range(2):
        parts = []
        for p in model.parameters():
            d = torch.randn(p.shape, generator=g)
            if p.dim() == 1:
                d.zero_()  # biases are held fixed
            else:
                flat = d.flatten(1)
                flat *= p.detach().flatten(1).norm(dim=1, keepdim=True) / flat.norm(dim=1, keepdim=True)
            parts.append(d.flatten())
        dirs.append(torch.cat(parts))
    return dirs


_ctx = {}


def _init_worker(ctx):
    torch.set_num_threads(1)
    _ctx.update(ctx, model=LocationRegressor(config=Config().model).eval())


def _evaluate(job):
    plane, a, b = job
    d1, d2 = _ctx["planes"][plane]
    vector_to_parameters(_ctx["centre"] + a * d1 + b * d2, _ctx["model"].parameters())
    return [measure(batched_predict(_ctx["model"], X), Y, _ctx["norm"]) for X, Y in _ctx["sets"]]


def surface(args):
    """Evaluate both planes on a grid and write surface.json."""
    from scipy.optimize import minimize

    run = torch.load(os.path.join(args.dir, "trajectory.pth"), weights_only=True)
    split = load_split(args.dir, run["seed"])
    W, log = run["weights"], run["log"]
    best = min(range(len(log)), key=lambda i: log[i]["val"][0])
    W, log, centre = W[:best + 1], log[:best + 1], W[best]
    model = LocationRegressor(config=Config().model)
    vector_to_parameters(centre.clone(), model.parameters())
    norm = CoordinateNormalizer(split["train"][1])
    probe = run["probe"][:args.images]
    val = torch.randperm(len(split["val"][0]), generator=torch.Generator().manual_seed(0))[:args.images]
    sets = [(split["train"][0][probe], split["train"][1][probe]),
            (split["val"][0][val], split["val"][1][val])]

    p1, p2, coords, share = path_plane(W, centre)
    planes = {"path": (p1, p2), "random": tuple(random_plane(model, centre, run["seed"]))}
    lo, hi = coords.min(0).values.numpy(), coords.max(0).values.numpy()
    pad = 0.3 * (hi - lo) + 1e-6
    axes = {
        "path": [np.linspace(float(lo[k] - pad[k]), float(hi[k] + pad[k]), args.grid) for k in (0, 1)],
        "random": [np.linspace(-1, 1, args.grid)] * 2,
    }
    ctx = {"planes": planes, "centre": centre, "norm": norm, "sets": sets}
    out = {"metrics": METRICS, "images": len(probe), "val_images": len(val), "best_epoch": log[-1]["epoch"],
           "train_frames": len(split["train"][0]), "grid": args.grid, "planes": {}}
    start = time.time()
    with mp.get_context("spawn").Pool(args.workers, _init_worker, (ctx,)) as pool:
        for name in planes:
            xs, ys = axes[name]
            jobs = [(name, float(a), float(b)) for b in ys for a in xs]
            res = np.array(pool.map(_evaluate, jobs, chunksize=4))  # [point, set, metric]
            k = int(res[:, 0, 0].argmin())
            # Polish the lowest grid point with the real loss, without leaving the grid.
            dx, dy = xs[1] - xs[0], ys[1] - ys[0]
            i, j = k % args.grid, k // args.grid
            bounds = [(-i, args.grid - 1 - i), (-j, args.grid - 1 - j)]
            si, sj = (-0.5 if top == 0 else 0.5 for _, top in bounds)
            fit = minimize(
                lambda v: pool.apply(_evaluate, ((name, jobs[k][1] + v[0] * dx, jobs[k][2] + v[1] * dy),))[0][0],
                [0.0, 0.0], method="Nelder-Mead", bounds=bounds,
                options={"maxfev": 40, "initial_simplex": [[0, 0], [si, 0], [0, sj]]})
            opt = (jobs[k][1] + fit.x[0] * dx, jobs[k][2] + fit.x[1] * dy)
            at_opt = pool.apply(_evaluate, ((name, *opt),))
            here = pool.apply(_evaluate, ((name, 0.0, 0.0),))
            out["planes"][name] = {
                "x": np.round(xs, 5).tolist(), "y": np.round(ys, 5).tolist(),
                "train": {m: [float(f"{v:.4g}") for v in res[:, 0, i]] for i, m in enumerate(METRICS)},
                "val": {m: [float(f"{v:.4g}") for v in res[:, 1, i]] for i, m in enumerate(METRICS)},
                "optimum": {"x": opt[0], "y": opt[1], "train": at_opt[0], "val": at_opt[1]},
                "trained": {"x": 0.0, "y": 0.0, "train": here[0], "val": here[1]},
            }
            logger.info("%s plane: %d points in %.0fs, lowest %.5f at (%.3f, %.3f), trained %.5f",
                        name, len(jobs), time.time() - start, at_opt[0][0], *opt, here[0][0])
    out["planes"]["path"].update(
        variance=share,
        path=[{"x": round(c[0].item(), 5), "y": round(c[1].item(), 5), "epoch": e["epoch"],
               "train": e["train"][0], "val": e["val"][0], "km": e["val"][4]} for c, e in zip(coords, log)])
    with open(os.path.join(args.dir, "surface.json"), "w") as f:
        json.dump(out, f)


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Loss surface over 2D slices of weight space")
    parser.add_argument("command", choices=["download", "train", "surface"])
    parser.add_argument("--dir", default="outputs/loss_surface")
    parser.add_argument("--frames", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--grid", type=int, default=41)
    parser.add_argument("--images", type=int, default=512, help="images per split at each grid point")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    {"download": download, "train": train, "surface": surface}[args.command](args)


if __name__ == "__main__":
    main()
