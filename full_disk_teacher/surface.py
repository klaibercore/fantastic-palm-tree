"""
Record the loss surface around the networks of the study, for the portfolio page.

A slice is a flat cut through the space of all 404,099 weights. Every grid point
is a complete network, scored on the 75 test photos:

  near    the demo's network and two random directions, each filter as long as
          the network's own (Li et al., 2018)
  models  the flat sheet through three separately trained networks
  path    the two directions one training run moved in most

Per point the scores are averaged over 8, 32 or all 75 photos. The smaller draws
are different for every point, which gives the roughness a training step sees.

  python surface.py --site ../../portfolio --grid 129
  python surface.py --facts
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import DATA, RUNS, load, make_model, to_input, unpack

PARAMS = 404_099
FILTERS = [(27, 64), (576, 128), (1152, 256), (256, 128), (128, 3)]  # weights per filter, filters
SIZES = [8, 32, 75]
DRAW_SEED = 5
state = {}


def hash01(seed, i):
    """A number from 0 to 1 that depends only on its place. The site computes the same ones."""
    t = i.astype(np.uint32) * np.uint32(0x9E3779B1) + np.uint32(seed)
    t = (t ^ (t >> 16)) * np.uint32(0x21F0AAAD)
    t = (t ^ (t >> 15)) * np.uint32(0x735A2D97)
    return ((t ^ (t >> 15)).astype(np.float64) + 0.5) / 4294967296


def direction(base, seed):
    """A random direction, filter by filter as long as the network's own. Biases stay."""
    out, at = np.zeros(PARAMS, np.float32), 0
    for size, filters in FILTERS:
        k = np.arange(at, at + size * filters, dtype=np.uint32) * np.uint32(2)
        noise = np.sqrt(-2 * np.log(hash01(seed, k))) * np.cos(2 * math.pi * hash01(seed, k + np.uint32(1)))
        noise = noise.reshape(filters, size)
        own = base[at:at + size * filters].astype(np.float64).reshape(filters, size)
        out[at:at + size * filters] = (noise * np.sqrt((own ** 2).sum(1) / (noise ** 2).sum(1))[:, None]).ravel()
        at += size * filters + filters
    return out


def start_worker(sets, images, coords):
    torch.set_num_threads(1)
    state.update(model=make_model().eval(), sets=[torch.from_numpy(s) for s in sets], x=to_input(torch.from_numpy(images)), y=coords)


def score(mix):
    """Loss and distance of one network, per photo."""
    unpack(state["model"], sum(float(np.float32(c)) * s for c, s in zip(mix, state["sets"])))
    with torch.no_grad():
        out = state["model"](state["x"]).numpy().astype(np.float64)
    lon, lat = np.radians(state["y"][:, 0]), np.radians(state["y"][:, 1])
    target = np.stack([np.sin(lon), np.cos(lon), state["y"][:, 1] / 90], 1)
    lon_out, lat_out = np.arctan2(out[:, 0], out[:, 1]), np.radians(out[:, 2] * 90)
    h = np.sin((lat - lat_out) / 2) ** 2 + np.cos(lat_out) * np.cos(lat) * np.sin((lon - lon_out) / 2) ** 2
    return np.stack([((out - target) ** 2).mean(1), 2 * 6371 * np.arcsin(np.sqrt(np.minimum(1, h)))])


def slices(shipped, sentinel, epic, route, epochs, store):
    """The three cuts: which sets they mix, how, and what to name on them."""
    yield {"id": "near", "names": ["shipped", "noise-1", "noise-2"], "sets": [shipped, direction(shipped, 11), direction(shipped, 29)],
           "dx": [0, 1, 0], "dy": [0, 0, 1], "x": [-1, 1], "y": [-1, 1], "marks": [("Network in the demo", 0, 0)], "route": []}

    # Flat coordinates of the triangle in the distance between weight vectors, with the demo's network at 0, 0.
    a, b = (sentinel - shipped).astype(np.float64), (epic - shipped).astype(np.float64)
    width = np.linalg.norm(a)
    bx = a @ b / width
    by = math.sqrt(b @ b - bx ** 2)
    xs, ys = [0, width, bx], [0, 0, by]
    pad = 0.28 * max(max(xs) - min(xs), by)
    yield {"id": "models", "names": ["shipped", "sentinel", "epic"], "sets": [shipped, sentinel, epic],
           "dx": [-1 / width, 1 / width, 0], "dy": [bx / width / by - 1 / by, -bx / width / by, 1 / by],
           "x": [min(xs) - pad, max(xs) + pad], "y": [-pad, by + pad],
           "marks": [("With VIIRS views", 0, 0), ("With Sentinel-2", width, 0), ("EPIC photos alone", bx, by)], "route": []}

    moved = route.astype(np.float64) - shipped
    _, spread, axes = np.linalg.svd(moved, full_matrices=False)
    at = moved @ axes[:2].T
    scale = np.abs(axes[:2]).max(1)  # half precision keeps more digits of numbers near 1
    first, second = (store(f"path-{i + 1}", (axes[i] / scale[i]).astype(np.float32)) for i in range(2))
    at = np.vstack([at * scale, [0, 0]])
    low, high = at.min(0), at.max(0)
    margin = 0.22 * (high - low)
    yield {"id": "path", "names": ["shipped", "path-1", "path-2"], "sets": [shipped, first, second], "dx": [0, 1, 0], "dy": [0, 0, 1],
           "x": [low[0] - margin[0], high[0] + margin[0]], "y": [low[1] - margin[1], high[1] + margin[1]],
           "marks": [("Finished network", 0, 0), ("Start, random weights", *at[0])],
           "route": [[float(p[0]), float(p[1]), float(t)] for p, t in zip(at, epochs + epochs[-1:])],
           "share": float((spread[:2] ** 2).sum() / (spread ** 2).sum())}


def facts():
    """
    What the write-up says about the ground between the networks: the highest point
    on the straight line from the demo's network to each of the others, how far
    apart they are, and how much a draw of 8 or 32 photos changes the loss of one network.
    """
    X, Y, _ = load("epic_test")
    stored = lambda name: torch.load(RUNS / f"{name}.pth", weights_only=True)["weights"].numpy().astype(np.float32)  # noqa: E731
    demo = stored("full-disk-42")
    others = {"sentinel": "published", "epic": "none-study-42", "sibling": "full-disk-43"}
    found = {"length": float(np.linalg.norm(demo)), "lines": {}}
    for name, run in others.items():
        start_worker([demo, stored(run)], X.numpy(), Y.numpy().astype(np.float64))
        line = np.array([score([1 - t, t]).mean(1) for t in np.linspace(0, 1, 41)])
        top = int(line[:, 1].argmax())
        found["lines"][name] = {"distance": float(np.linalg.norm(demo - stored(run))), "worst_km": float(line[top, 1]), "at": top / 40, "end_km": float(line[-1, 1])}
    photos = score([1, 0])[0]
    rng = np.random.default_rng(0)
    found["draws"] = {str(n): [float(v) for v in np.quantile([photos[rng.choice(len(photos), n, replace=False)].mean() for _ in range(4000)], [0.05, 0.95])] for n in SIZES[:2]}
    (DATA / "surface_facts.json").write_text(json.dumps(found, indent=2))
    print(json.dumps(found, indent=2))


def main(args):
    """Score every grid point and write the files the page reads."""
    public = Path(args.site) / "public"
    folder = public / "models" / "surface"
    folder.mkdir(parents=True, exist_ok=True)

    def store(name, vector):
        half = vector.astype(np.float16)
        half.tofile(folder / f"{name}.f16")
        return half.astype(np.float32)

    X, Y, _ = load("epic_test")
    X, Y = X.numpy(), np.round(Y.numpy().astype(np.float64), 4)
    sheet = np.zeros((-(-len(X) // 15) * 64, 15 * 64, 3), np.uint8)
    for i, image in enumerate(X):
        r, c = i // 15 * 64, i % 15 * 64
        sheet[r:r + 64, c:c + 64] = image.transpose(1, 2, 0)
    Image.fromarray(sheet).save(public / "data" / "test-photos.png", optimize=True)

    stored = lambda name: torch.load(RUNS / f"{name}.pth", weights_only=True)  # noqa: E731
    demo = stored("full-disk-42")
    plan = slices(demo["weights"].numpy().astype(np.float32), store("sentinel", stored("published")["weights"].numpy()),
                  store("epic", stored("none-study-42")["weights"].numpy()), demo["route"].numpy(), demo["epoch"], store)

    n = args.grid
    k = np.arange(n * n * len(X), dtype=np.uint32)
    draw = np.argsort(hash01(DRAW_SEED, k).reshape(n * n, len(X)), axis=1, kind="stable")
    out = {"n": n, "sizes": SIZES, "photos": [{"lat": float(y[1]), "lon": float(y[0])} for y in Y], "slices": []}
    blobs = []
    for s in plan:
        begin = time.time()
        xs, ys = np.linspace(*s["x"], n), np.linspace(*s["y"], n)
        mix = lambda x, y, s=s: [(i == 0) + x * s["dx"][i] + y * s["dy"][i] for i in range(3)]  # noqa: E731
        with mp.get_context("fork").Pool(args.workers, start_worker, (s["sets"], X, Y)) as pool:
            grid = np.array(pool.map(score, [mix(x, y) for y in ys for x in xs], chunksize=16))  # point, metric, photo
            marks = [m.mean(1) for m in pool.map(score, [mix(x, y) for _, x, y in s["marks"]])]
        means = np.log10(np.stack([np.take_along_axis(grid, draw[:, None, :size], 2).mean(2) for size in SIZES], 1))
        low, high = means.min((0, 1)), means.max((0, 1))
        for size in range(len(SIZES)):
            for metric in range(2):
                blobs.append(np.round((means[:, size, metric] - low[metric]) / (high[metric] - low[metric]) * 65535).astype(np.uint16))
        whole = grid.mean(2)
        best = int(whole[:, 0].argmin())
        known = lambda name, x, y, v: {"name": name, "x": float(x), "y": float(y), "loss": float(v[0]), "km": float(v[1])}  # noqa: E731
        out["slices"].append({
            "id": s["id"], "sets": s["names"], "mix": {"o": [1, 0, 0], "dx": s["dx"], "dy": s["dy"]}, "x": [float(v) for v in s["x"]], "y": [float(v) for v in s["y"]],
            "marks": [known(m[0], m[1], m[2], v) for m, v in zip(s["marks"], marks)], "low": known("Lowest", xs[best % n], ys[best // n], whole[best]),
            "route": s["route"], "share": s.get("share"), "loss": [float(low[0]), float(high[0])], "km": [float(low[1]), float(high[1])]})
        print(s["id"], f"{n * n} networks in {time.time() - begin:.0f}s,", ", ".join(f"{m[0]} {v[0]:.5f} {v[1]:.1f} km" for m, v in zip(s["marks"], marks)),
              f"| lowest {whole[best, 0]:.5f} {whole[best, 1]:.1f} km", f"| share {s.get('share')}", flush=True)
    np.concatenate(blobs).tofile(public / "data" / "loss-surface.bin")
    (public / "data" / "loss-surface.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site")
    parser.add_argument("--facts", action="store_true", help="only measure the ground between the networks")
    parser.add_argument("--grid", type=int, default=129)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    options = parser.parse_args()
    if options.facts:
        facts()
    else:
        main(options)
