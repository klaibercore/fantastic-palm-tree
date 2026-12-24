"""
Train the browser-sized network on a few EPIC photos plus a second teacher.

Two recipes:
  study   what the study used: 32 + 32 images a step, dropout 0.2, Adam 1e-3 halved
          every 20 epochs, then weight averaging over the last 65% of training
  scaled  for a teacher that never runs out: no dropout, more views per step, small
          changes of size, place and colour, a cosine schedule, and averaging over
          the last tenth

Decisions were made on the study's validation dates. The test photos are only
touched by evaluate.py.

  python train.py --teacher viirs --recipe scaled --seed 42
  python train.py --teacher viirs --recipe scaled --any-camera --name robust
"""

import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import DATA, RUNS, distance_km, encode, load, make_model, pack, predict, to_input, unpack
from render import EACH, PARTS

STEPS = 88  # per epoch, as in the study: 2,812 Sentinel-2 scenes in batches of 32


class Views:
    """Rendered VIIRS views, read from disk in a random order of their own."""

    def __init__(self, seed):
        self.X = [np.load(DATA / f"pool_{i}_X.npy", mmap_mode="r") for i in range(PARTS)]
        self.T = encode(torch.from_numpy(np.concatenate([np.load(DATA / f"pool_{i}_Y.npy") for i in range(PARTS)])))
        self.g = torch.Generator().manual_seed(seed + 9)
        self.order = torch.randperm(PARTS * EACH, generator=self.g)
        self.at = 0

    def uniform(self, low, high, *shape):
        return torch.rand(*shape, generator=self.g) * (high - low) + low

    def draw(self, n):
        if self.at + n > len(self.order):
            self.at = 0
        pick = self.order[self.at:self.at + n].tolist()
        self.at += n
        x = torch.from_numpy(np.stack([self.X[i // EACH][i % EACH] for i in pick])).float() / 255
        x = x * self.uniform(0.85, 1.15, n, 1, 1, 1) * self.uniform(0.95, 1.05, n, 3, 1, 1)
        return x.clamp(0, 1), self.T[pick]


class Scenes:
    """Sentinel-2 close-ups, the study's teacher."""

    def __init__(self):
        self.X, coords, _ = load("sentinel")
        self.T = encode(coords)
        self.order, self.at = torch.randperm(len(self.X)), 0

    def draw(self, n):
        if self.at + n > len(self.X):
            self.order, self.at = torch.randperm(len(self.X)), 0
        pick = self.order[self.at:self.at + n]
        self.at += n
        return self.X[pick].float() / 255, self.T[pick]


class Changes:
    """Random changes to images that leave the answer as it is."""

    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(seed + 77)
        c = (torch.arange(64) + 0.5 - 32) / 25.4
        self.y, self.x = torch.meshgrid(c, c, indexing="ij")
        self.z = torch.sqrt((1 - self.x ** 2 - self.y ** 2).clamp(min=0))

    def uniform(self, low, high, *shape):
        return torch.rand(*shape, generator=self.g) * (high - low) + low

    def small(self, x):
        """Size, place, brightness and tint."""
        n = len(x)
        t = torch.zeros(n, 2, 3)
        t[:, 0, 0] = t[:, 1, 1] = self.uniform(0.94, 1.06, n)
        t[:, 0, 2], t[:, 1, 2] = self.uniform(-0.03, 0.03, n), self.uniform(-0.03, 0.03, n)
        x = F.grid_sample(x, F.affine_grid(t, x.shape, align_corners=False), align_corners=False)
        return (x * self.uniform(0.85, 1.15, n, 1, 1, 1) * self.uniform(0.95, 1.05, n, 3, 1, 1)).clamp(0, 1)

    def camera(self, x):
        """What another camera does: saturation, gamma, contrast, colour, haze, a night side, sharpness."""
        n = len(x)
        on = (x.amax(1, True) > 0.02).float()
        grey = x.mean(1, True)
        x = (grey + (x - grey) * self.uniform(0.2, 2.2, n, 1, 1, 1)).clamp(0, 1) ** self.uniform(0.55, 1.7, n, 1, 1, 1)
        mean = (x * on).sum((2, 3), True) / on.sum((2, 3), True).clamp(min=1)
        x = mean + (x - mean) * self.uniform(0.6, 1.8, n, 1, 1, 1)
        x = x * self.uniform(0.6, 1.45, n, 1, 1, 1) * self.uniform(0.82, 1.18, n, 3, 1, 1) + self.uniform(-0.08, 0.10, n, 1, 1, 1)
        x = x + self.uniform(0, 0.12, n, 1, 1, 1) * torch.tensor([0.3, 0.6, 1.0]).view(1, 3, 1, 1) * (1 - self.z)
        side = self.uniform(0, 6.2832, n, 1, 1)
        angle = self.uniform(0, 1.35, n, 1, 1) * (self.uniform(0, 1, n, 1, 1) < 0.5)
        sun = self.x * side.cos() * angle.sin() + self.y * side.sin() * angle.sin() + self.z * angle.cos()
        x = x * (sun / self.uniform(0.08, 0.5, n, 1, 1)).clamp(0, 1)[:, None]
        soft = F.avg_pool2d(x, 3, 1, 1)
        return ((x + (soft - x) * self.uniform(-0.5, 1, n, 1, 1, 1)) * on).clamp(0, 1)


def few_per_date(dates, count):
    """The same few frames of every date for every arm and seed, about 1,830 in all, like the study."""
    keep = []
    for day in sorted(set(dates.tolist())):
        i = np.flatnonzero(dates == day)
        keep += i[np.unique(np.linspace(0, len(i) - 1, count).round().astype(int))].tolist()
    return keep


def main(args):
    """Train one network and store its averaged weights."""
    scaled = args.recipe == "scaled"
    torch.set_num_threads(args.threads)
    for seed in (random.seed, np.random.seed, torch.manual_seed):
        seed(args.seed)
    X, Y, dates = load("epic_train")
    keep = few_per_date(dates, args.per_date)
    X, T = X[keep], encode(Y[keep])
    Xv, Yv, _ = load("epic_val")
    teacher = {"none": lambda: None, "sentinel": Scenes, "viirs": lambda: Views(args.seed)}[args.teacher]()
    change = Changes(args.seed)
    model = make_model(0.0 if scaled else 0.2).to(memory_format=torch.channels_last)
    epochs = args.epochs or (160 if scaled else 120)
    extra, weight = (64, 1.0) if scaled else (32, 0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3 if scaled else 1e-3, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs) if scaled else torch.optim.lr_scheduler.StepLR(optimizer, 20, 0.5)
    average_from = int((0.9 if scaled else 0.35) * epochs)
    total, count, order, at, start = None, 0, torch.randperm(len(X)), 0, time.time()
    route, epoch_of = [pack(model)], [0.0]

    def report(label):
        out = predict(model, Xv)
        km = distance_km(out, Yv)
        print(f"{args.name} {label}: validation loss {F.mse_loss(out, encode(Yv)):.5f}, mean {km.mean():.0f} km, median {km.median():.0f} km, {time.time() - start:.0f}s", flush=True)

    for epoch in range(epochs):
        model.train()
        for step in range(STEPS):
            if at + 32 > len(X):
                order, at = torch.randperm(len(X)), 0
            pick = order[at:at + 32]
            at += 32
            x, t = X[pick].float() / 255, T[pick]
            if teacher:
                xt, tt = teacher.draw(extra)
                if scaled:
                    x, xt = change.small(x), change.small(xt)
                if args.any_camera:
                    part = len(xt) * 3 // 4
                    xt = torch.cat([change.camera(xt[:part]), xt[part:]])
                    x = torch.cat([change.camera(x[:16]), x[16:]])
                x = torch.cat([x, xt])
            optimizer.zero_grad()
            with torch.autocast("cpu", torch.bfloat16, enabled=not args.full_precision):
                out = model(x.contiguous(memory_format=torch.channels_last))
            out = out.float()
            loss = F.mse_loss(out[:32], t) + (weight * F.mse_loss(out[32:], tt) if teacher else 0)
            loss.backward()
            optimizer.step()
            if args.route and epoch < 3 and (step + 1) % 18 == 0:
                route.append(pack(model))
                epoch_of.append(epoch + (step + 1) / STEPS)
        if epoch >= average_from:
            w = pack(model)
            total, count = (w.clone() if total is None else total + w), count + 1
        if scaled or epoch < average_from:
            schedule.step()
        else:
            for group in optimizer.param_groups:
                group["lr"] = 5e-4
        if args.route:
            route.append(pack(model))
            epoch_of.append(epoch + 1.0)
        if (epoch + 1) % 10 == 0:
            report(f"epoch {epoch + 1}")
    unpack(model, total / count)
    report("averaged")
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": total / count, "route": torch.stack(route) if args.route else None, "epoch": epoch_of}, RUNS / f"{args.name}.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", choices=["none", "sentinel", "viirs"], default="viirs")
    parser.add_argument("--recipe", choices=["study", "scaled"], default="scaled")
    parser.add_argument("--any-camera", action="store_true", help="also vary what other cameras vary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--per-date", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--route", action="store_true", help="keep the weights along the way, for the loss surface")
    parser.add_argument("--full-precision", action="store_true")
    parser.add_argument("--name")
    options = parser.parse_args()
    options.name = options.name or f"{options.teacher}-{options.recipe}-{options.seed}"
    main(options)
