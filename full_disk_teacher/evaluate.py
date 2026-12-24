"""
Score trained networks on the study's 75 test photos, one by one and averaged.

  python evaluate.py runs            every network in data/runs
  python evaluate.py ensemble NAME   averages of 1, 2, 3 ... networks whose name starts with NAME
  python evaluate.py cameras NAME    full-disc pictures of other satellites
  python evaluate.py wide NAME       thousands of EPIC photos from days far from all training days

Averages are taken over the raw outputs (sin, cos, lat), as in the study. All
networks of a group are averaged, in the order of their seeds, without picking.
"""

import argparse
import json
from datetime import date

import numpy as np
import torch
from PIL import Image

from common import DATA, HERE, RUNS, distance_km, load, make_model, predict, split_dates, unpack


def summary(out, coords):
    """The numbers the study reports."""
    km = distance_km(out, coords)
    return {
        "n": len(km), "mean_haversine_km": km.mean().item(), "median_haversine_km": km.median().item(),
        "p95_haversine_km": km.quantile(0.95).item(),
        "pct_within_1000km": (km <= 1000).float().mean().item() * 100, "pct_within_2000km": (km <= 2000).float().mean().item() * 100,
    }


def line(name, s):
    print(f"{name:32s} mean {s['mean_haversine_km']:6.1f}  median {s['median_haversine_km']:6.1f}  p95 {s['p95_haversine_km']:7.1f}  within 1,000 km {s['pct_within_1000km']:5.1f}%")


def outputs(path, images):
    """Raw outputs of one stored network."""
    return predict(unpack(make_model(), torch.load(path, weights_only=True)["weights"]), images)


def seed_of(path):
    """Networks are averaged in the order of their seeds."""
    return int(path.stem.split("-")[-1]) if path.stem.split("-")[-1].isdigit() else 0


def runs(_):
    """Every network on validation and test photos."""
    X, Y, _ = load("epic_test")
    for path in sorted(RUNS.glob("*.pth")):
        line(path.stem, summary(outputs(path, X), Y))


def ensemble(args):
    """How the error falls as more networks are averaged, and how much depends on their order."""
    X, Y, _ = load("epic_test")
    paths = sorted(RUNS.glob(f"{args.name}*.pth"), key=seed_of)
    outs = torch.stack([outputs(p, X) for p in paths])
    singles = [summary(o, Y)["mean_haversine_km"] for o in outs]
    print(f"{len(paths)} networks, single mean error {np.mean(singles):.1f} km (from {min(singles):.1f} to {max(singles):.1f})")
    steps = []
    rng = np.random.default_rng(0)
    for k in range(1, len(paths) + 1):
        s = summary(outs[:k].mean(0), Y)
        tries = [summary(outs[rng.choice(len(paths), k, replace=False)].mean(0), Y)["mean_haversine_km"] for _ in range(200 if k < len(paths) else 1)]
        steps.append({"k": k, "km": s["mean_haversine_km"], "average_over_orders_km": float(np.mean(tries))})
        line(f"first {k}", s)
    result = {"members": len(paths), "singles_km": singles, "steps": steps, "all": summary(outs.mean(0), Y)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"ensemble-{args.name}.json").write_text(json.dumps(result, indent=2))


def cameras(args):
    """Pictures in data/cameras/<name>_<lon>.jpg that fill their frame, framed like EPIC photos."""
    images, names, coords = [], [], []
    for path in sorted((DATA / "cameras").glob("*.jpg")):
        name, lon = path.stem.rsplit("_", 1)
        side = 64 * 8
        disc = Image.open(path).convert("RGB").resize((round(2 * 25.2 * 8),) * 2, Image.LANCZOS)
        frame = Image.new("RGB", (side, side))
        frame.paste(disc, ((side - disc.width) // 2,) * 2)
        images.append(np.asarray(frame.resize((64, 64), Image.BOX), np.uint8).transpose(2, 0, 1))
        names.append(name)
        coords.append((float(lon), 0.0))
    X, Y = torch.from_numpy(np.stack(images)), torch.tensor(coords)
    result = {}
    for path in sorted(RUNS.glob(f"{args.name}*.pth")):
        km = distance_km(outputs(path, X), Y)
        result[path.stem] = {n: d.item() for n, d in zip(names, km)}
        print(path.stem, ", ".join(f"{n} {d:.0f} km" for n, d in zip(names, km)))
    (DATA / "cameras.json").write_text(json.dumps(result))


def far_from_training(gap=3):
    """
    EPIC photos of random days since 2015 (fetch.py wide) that are at least `gap`
    days away from every EPIC and VIIRS day used for training or validation. The
    study's test days have training days right next to them, so the same weather can
    be in both. Here it cannot.
    """
    data = np.load(DATA / "epic_wide.npz")
    day = lambda d: date.fromisoformat(d).toordinal()  # noqa: E731
    split = split_dates()
    used = {day(d) for d in split["train_dates"] + split["val_dates"] + json.loads((DATA / "viirs_dates.json").read_text()) + json.loads((DATA / "viirs_match_dates.json").read_text())}
    keep = [i for i, d in enumerate(data["date"]) if all(day(d) + k not in used for k in range(-gap + 1, gap))]
    return torch.from_numpy(data["X"][keep]).permute(0, 3, 1, 2), torch.from_numpy(data["Y"][keep]), data["date"][keep]


BANDS = range(-30, 30, 10)  # degrees of latitude the camera was above


def wide(args):
    """Every matching network on the wide test."""
    X, Y, days = far_from_training()
    print(f"{len(X)} photos from {len(set(days.tolist()))} days, {min(days)} to {max(days)}")
    result = {"photos": len(X), "days": len(set(days.tolist())), "first": min(days), "last": max(days), "models": {}, "by_latitude": {},
              "bands": [{"from": a, "photos": int(((Y[:, 1] >= a) & (Y[:, 1] < a + 10)).sum())} for a in BANDS],
              "test_latitudes": [load("epic_test")[1][:, 1].min().item(), load("epic_test")[1][:, 1].max().item()]}
    for path in sorted(RUNS.glob(f"{args.name}*.pth")):
        s = summary(outputs(path, X), Y)
        result["models"][path.stem] = s
        km = distance_km(outputs(path, X), Y)
        result["by_latitude"][path.stem] = [km[(Y[:, 1] >= a) & (Y[:, 1] < a + 10)].mean().item() for a in BANDS]
        line(path.stem, s)
    group = [outputs(p, X) for p in sorted(RUNS.glob("full-disk-*.pth"), key=seed_of)]
    result["models"]["full-disk-all"] = summary(torch.stack(group).mean(0), Y)
    line(f"average of {len(group)}", result["models"]["full-disk-all"])
    (DATA / "wide.json").write_text(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["runs", "ensemble", "cameras", "wide"])
    parser.add_argument("name", nargs="?", default="")
    options = parser.parse_args()
    {"runs": runs, "ensemble": ensemble, "cameras": cameras, "wide": wide}[options.what](options)
