"""
Download the data of the experiment. Everything is public and needs no key.

  python fetch.py epic               the study's own dates from NASA EPIC
  python fetch.py wide               8,000 more EPIC photos of random days, for the wide test
  python fetch.py viirs --days 500   daily global VIIRS mosaics from NASA GIBS
  python fetch.py sentinel           Sentinel-2 thumbnails from the AWS archive (the old teacher)
"""

import argparse
import io
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import requests
from PIL import Image
from torchvision import transforms

from common import DATA, ROOT, split_dates

EPIC = "https://epic.gsfc.nasa.gov"
GIBS = ("https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0"
        "&LAYERS=VIIRS_SNPP_CorrectedReflectance_TrueColor&CRS=EPSG:4326&BBOX=-90,-180,90,180"
        "&WIDTH=2048&HEIGHT=1024&FORMAT=image/jpeg&TIME={day}")
COGS = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
local = threading.local()


def get(url, timeout=90, tries=4):
    """GET with retries. Returns None for a missing file."""
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(tries):
        try:
            res = local.session.get(url, timeout=timeout)
            if res.status_code in (403, 404):
                return None
            res.raise_for_status()
            return res
        except requests.RequestException as error:
            last = error
            time.sleep(1.5 * (attempt + 1))
    print("failed:", url[:120], repr(last)[:100], flush=True)
    return None


def picture(res):
    """Decode a response into an RGB image."""
    return Image.open(io.BytesIO(res.content)).convert("RGB")


def epic(_):
    """Test frames from PNG, as the study used them. Training and validation frames from JPG."""
    resize = transforms.Resize((64, 64))

    def rows(days):
        found = []
        for day in days:
            meta = ROOT / "combined" / f"{day}.json"
            items = json.loads(meta.read_text()) if meta.exists() else get(f"{EPIC}/api/natural/date/{day}").json()
            found += [(day, i["image"], i["centroid_coordinates"]["lon"], i["centroid_coordinates"]["lat"]) for i in items]
        return found

    for part, kind in (("test", "png"), ("val", "jpg"), ("train", "jpg")):
        todo = rows(split_dates()[f"{part}_dates"])

        def one(row, kind=kind):
            res = get(f"{EPIC}/archive/natural/{row[0].replace('-', '/')}/{kind}/{row[1]}.{kind}")
            return res and np.asarray(resize(picture(res)), np.uint8)

        with ThreadPoolExecutor(10) as pool:
            images = list(pool.map(one, todo))
        kept = [(r, im) for r, im in zip(todo, images) if im is not None]
        np.savez(DATA / f"epic_{part}.npz", X=np.stack([im for _, im in kept]), Y=np.array([r[2:] for r, _ in kept], np.float32),
                 date=np.array([r[0] for r, _ in kept]), name=np.array([r[1] for r, _ in kept]))
        print(part, len(kept), "of", len(todo), flush=True)


def wide(_):
    """Whole random days since 2015 until there are 8,000 photos."""
    files = sorted((ROOT / "combined").glob("*.json"))
    random.Random(42).shuffle(files)
    todo = []
    for file in files:
        if len(todo) >= 8000:
            break
        todo += [(file.stem, i["image"], i["centroid_coordinates"]["lon"], i["centroid_coordinates"]["lat"]) for i in json.loads(file.read_text())]

    def one(row):
        res = get(f"{EPIC}/archive/natural/{row[0].replace('-', '/')}/jpg/{row[1]}.jpg")
        return res and np.asarray(picture(res).resize((64, 64), Image.BILINEAR), np.uint8)

    with ThreadPoolExecutor(10) as pool:
        images = list(pool.map(one, todo))
    kept = [(r, im) for r, im in zip(todo, images) if im is not None]
    np.savez(DATA / "epic_wide.npz", X=np.stack([im for _, im in kept]), Y=np.array([r[2:] for r, _ in kept], np.float32),
             date=np.array([r[0] for r, _ in kept]), name=np.array([r[1] for r, _ in kept]))
    print("wide", len(kept), "of", len(todo), flush=True)


def viirs(args):
    """
    Random days up to 20 March 2026, eleven days before the first test photo. The
    same day would show the network the very clouds it is tested on. A second,
    small set matches validation photos and is used only to fit colours.
    """
    first, last = date(2015, 12, 1), date(2026, 3, 20)
    days = {
        "viirs": [(first + timedelta(days=k)).isoformat() for k in random.Random(7).sample(range((last - first).days), args.days)],
        "viirs_match": sorted(set(np.load(DATA / "epic_val.npz")["date"].tolist()))[:20],
    }

    def one(day):
        res = get(GIBS.format(day=day))
        if res is None:
            return None
        mosaic = np.asarray(picture(res).resize((1024, 512), Image.BOX), np.uint8)
        gaps = (mosaic.max(2) < 8)[128:384].mean()  # missing swaths between 45 S and 45 N
        return mosaic if gaps < 0.02 else None

    for name, todo in days.items():
        with ThreadPoolExecutor(6) as pool:
            mosaics = list(pool.map(one, todo))
        kept = [(d, m) for d, m in zip(todo, mosaics) if m is not None]
        np.save(DATA / f"{name}.npy", np.stack([m for _, m in kept]))
        (DATA / f"{name}_dates.json").write_text(json.dumps([d for d, _ in kept]))
        print(name, len(kept), "usable of", len(todo), flush=True)


def sentinel(args):
    """Scenes spread like the study's: 56 S to 72 N, every longitude, under 25% cloud."""
    def children(prefix):
        res = get(f"{COGS}?list-type=2&delimiter=/&prefix={prefix}")
        return re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", res.text) if res else []

    def scene(square):
        rng = random.Random(square)
        for month in rng.sample(range(1, 13), 4):
            found = children(f"{square}2025/{month}/")
            rng.shuffle(found)
            for prefix in found[:3]:
                meta = get(f"{COGS}{prefix}{prefix.split('/')[-2]}.json", 30)
                if meta is None or meta.json()["properties"].get("eo:cloud_cover", 100) >= 25:
                    continue
                thumb = get(f"{COGS}{prefix}thumbnail.jpg", 30) or get(f"{COGS}{prefix}preview.jpg", 30)
                west, south, east, north = meta.json()["bbox"][:4]
                if thumb is None or east - west > 180:
                    continue
                image = np.asarray(picture(thumb).resize((64, 64), Image.BILINEAR), np.uint8)
                if (image.max(2) < 4).mean() < 0.4:
                    return image, ((west + east) / 2, (south + north) / 2)
        return None

    root = "sentinel-s2-l2a-cogs/"
    with ThreadPoolExecutor(32) as pool:
        bands = [b for b in pool.map(lambda zb: children(f"{root}{zb[0]}/{zb[1]}/"), [(z, b) for z in range(1, 61) for b in "FGHJKLMNPQRSTUVW"]) if b]
        rng = random.Random(42)
        each = max(3, int(args.scenes * 2.6 / len(bands)))
        squares = [s for band in bands for s in rng.sample(band, min(each, len(band)))]
        rng.shuffle(squares)
        scenes = []
        for i in range(0, len(squares), 256):
            scenes += [s for s in pool.map(scene, squares[i:i + 256]) if s]
            print(len(scenes), flush=True)
            if len(scenes) >= args.scenes:
                break
    scenes = scenes[:args.scenes]
    np.savez(DATA / "sentinel.npz", X=np.stack([s[0] for s in scenes]), Y=np.array([s[1] for s in scenes], np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["epic", "wide", "viirs", "sentinel"])
    parser.add_argument("--days", type=int, default=500)
    parser.add_argument("--scenes", type=int, default=2812)
    options = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    {"epic": epic, "wide": wide, "viirs": viirs, "sentinel": sentinel}[options.what](options)
