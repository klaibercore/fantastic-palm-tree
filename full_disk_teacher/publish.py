"""
Hand the results to the portfolio: weights for the browser, the numbers of the
write-up, and the strip that compares EPIC photos with rendered views.

  python evaluate.py cameras && python evaluate.py wide && python surface.py --facts && python publish.py --site ../../portfolio

The browser runs seed 42. It is the first seed, not the best one.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import DATA, RUNS, load, split_dates
from evaluate import outputs, seed_of, summary
from render import EACH, PARTS, to_epic, views


def weights(name):
    """Averaged weights of a stored network as float32."""
    return torch.load(RUNS / f"{name}.pth", weights_only=True)["weights"].numpy().astype(np.float32)


def strip(path, columns=8):
    """Validation photos above views rendered from the mosaics of the same days."""
    X, Y, dates = load("epic_val")
    mosaics = torch.from_numpy(np.load(DATA / "viirs_match.npy"))
    day = {d: i for i, d in enumerate(json.loads((DATA / "viirs_match_dates.json").read_text()))}
    coef = torch.load(DATA / "colour.pt", weights_only=True)["coef"]
    keep = [i for i, d in enumerate(dates) if d in day]
    pick = [keep[i] for i in np.linspace(3, len(keep) - 5, columns).round().astype(int)]
    cells = []
    for i in pick:
        photo = X[i].float() / 255
        radius = ((photo.mean(0) > 0.06).sum() / np.pi).sqrt().item()
        view = to_epic(*views(mosaics, torch.tensor([day[dates[i]]]), Y[i:i + 1, 0], Y[i:i + 1, 1], radius), coef)[0]
        cells.append(torch.cat([photo, view.clamp(0, 1)], 1))
    image = (torch.cat(cells, 2).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(image).save(path, optimize=True)


def main(args):
    """Write everything the site reads."""
    site = Path(args.site)
    X, Y, _ = load("epic_test")
    score = lambda name: summary(outputs(RUNS / f"{name}.pth", X), Y)  # noqa: E731
    seeds = sorted(RUNS.glob("full-disk-*.pth"), key=seed_of)
    raw = torch.stack([outputs(p, X) for p in seeds])
    file = site / "public" / "satellite-metrics.json"
    metrics = json.loads(file.read_text())
    single = score("full-disk-42")
    metrics["models"]["fulldisc"] = single
    metrics["models"]["fulldisc_ensemble"] = {**summary(raw.mean(0), Y), "members": len(seeds)}
    metrics["models"]["any_camera"] = score("robust")
    colour = json.loads((DATA / "viirs_dates.json").read_text()) if (DATA / "viirs_dates.json").exists() else None
    metrics["fulldisc"] = {
        "epic_frames": args.epic_frames, "views": PARTS * EACH, "days": len(colour) if colour else len(np.load(DATA / "viirs.npy", mmap_mode="r")),
        "correlation": args.correlation, "generated": date.today().isoformat(),
        "seeds": [{"seed": seed_of(p), "km": summary(o, Y)["mean_haversine_km"]} for p, o in zip(seeds, raw)],
        "steps": [{"k": k, "km": summary(raw[:k].mean(0), Y)["mean_haversine_km"]} for k in range(1, len(seeds) + 1)],
        "same_recipe": {t: [score(f"{t}-study-{s}")["mean_haversine_km"] for s in (42, 43)] for t in ("none", "sentinel", "viirs")},
        "cameras": {k: v for k, v in json.loads((DATA / "cameras.json").read_text()).items() if k in ("published", "full-disk-42", "robust")},
        "wide": json.loads((DATA / "wide.json").read_text()),
        "surface": json.loads((DATA / "surface_facts.json").read_text()),
        "test_dates": split_dates()["test_dates"],
    }
    file.write_text(json.dumps(metrics, indent=2) + "\n")
    vector = weights("full-disk-42")
    with open(site / "public" / "models" / "regressor_weights.bin", "wb") as f:
        f.write(np.uint32(len(vector)).tobytes())
        f.write(vector.tobytes())
    surface = site / "public" / "models" / "surface"
    surface.mkdir(parents=True, exist_ok=True)
    weights("robust").astype(np.float16).tofile(surface / "robust.f16")
    strip(site / "public" / "data" / "viirs-strip.png")
    print(json.dumps({k: v for k, v in metrics["models"].items() if k in ("fulldisc", "fulldisc_ensemble", "any_camera")}, indent=2))
    print(json.dumps(metrics["fulldisc"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", required=True)
    parser.add_argument("--epic-frames", type=int, default=1832)
    parser.add_argument("--correlation", type=float, default=0.87, help="printed by render.py colour")
    main(parser.parse_args())
