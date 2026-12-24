# A full-disc teacher for the EPIC regressor

The study's best single network learned from about 1,900 EPIC photos plus
Sentinel-2 thumbnails: 401 km mean error. Sentinel-2 shows 100 km of ground at a
time, but the question is about a whole planet. This folder replaces that teacher
with one that shows the whole planet, and keeps the network as it is (404,099
weights, small enough for a web page).

## Idea

The VIIRS camera on Suomi NPP sees all of the Earth every day. NASA GIBS serves
each day as a flat true-colour map, without a key. EPIC is a million miles away, so
its view is an orthographic projection, and a flat map can be projected back into
the photo EPIC would have taken from any point, with the real clouds of that day.

1. `fetch.py viirs` loads random days from December 2015 to 20 March 2026.
2. `render.py colour` fits how VIIRS colours map to EPIC's, per channel and ring of
   the disc. Rendered views and real photos of the same day and place agree with a
   correlation of 0.87.
3. `render.py pool` renders 48,000 labelled views.
4. `train.py` mixes them with 1,832 EPIC photos.

## Results

Mean great-circle error in km. The first column is the study's own test, the second
is 3,746 photos from 250 days between 2015 and 2023, far from every training day.

| Network | 75 test photos | other years |
|---|--:|--:|
| July, one network with Sentinel-2 | 401 | 1,195 |
| July, average of 19 | 197 | not measured |
| **One network with VIIRS views (seed 42)** | **161** | **252** |
| Average of 5 with VIIRS views | 130 | 230 |
| Any-camera network | 319 | 339 |

The 5 seeds score 161, 153, 147, 181, 154 km on the 75 photos.

The same recipe for every teacher, seeds 42 and 43:

| Teacher | 75 test photos | other years |
|---|--:|--:|
| EPIC photos alone | 482 and 418 | 797 and 874 |
| Sentinel-2 close-ups | 757 and 840 | 1,299 and 1,556 |
| VIIRS full-disc views | 330 and 454 | 445 and 497 |

On the 75 photos the VIIRS runs overlap with the runs without a teacher. On other
years they do not.

On the wide test the July network is worst where the camera is far from the equator:
1,663 km between 30 and 20 degrees south and 1,752 km north of 20 degrees, against
885 to 999 km in between. The 75 test photos are all from 8.6 to 14.6 degrees north.
The network with VIIRS views stays between 212 and 353 km.

One real picture per weather satellite, distance in km:

| Network | GOES East | GOES West | GEO-KOMPSAT-2A |
|---|--:|--:|--:|
| July, with Sentinel-2 | 3,787 | 294 | 3,770 |
| With VIIRS views | 1,080 | 397 | 732 |
| Any-camera | 421 | 143 | 322 |

## Reproduce

```bash
export FULL_DISK_DATA=/path/with/8/GB   # default: full_disk_teacher/data
cd full_disk_teacher
python fetch.py epic && python fetch.py wide && python fetch.py viirs && python fetch.py sentinel
python render.py colour && python render.py pool
python train.py --seed 42 --route --name full-disk-42          # and seeds 43 to 46
python train.py --any-camera --name robust
python train.py --teacher none --recipe study --seed 42 --name none-study-42   # and sentinel, viirs, seed 43
python evaluate.py runs; python evaluate.py ensemble full-disk; python evaluate.py wide
```

`evaluate.py`, `publish.py` and `surface.py` also expect `runs/published.pth`, the
July network as `{"weights": vector}`, and `cameras/<name>_<longitude>.jpg`, one
cropped full-disc picture per satellite.

One network takes about 45 minutes on one CPU core with AMX. `--full-precision`
turns bfloat16 off for CPUs without it.

## What to keep in mind

- **The 75 photos flatter every network.** The split has training days right next to
  the test days, so the same weather can be in both. `evaluate.py wide` uses photos
  at least three days away from every training day.
- **Choices were made on validation photos.** The study recipe came first, then four
  variants of the longer one. The browser gets seed 42 because it is the first seed.
- **The Sentinel-2 rerun is not the July experiment.** Its scenes come from the AWS
  archive and the EPIC photos are drawn differently. It answers one question: which
  teacher helps more when everything else is equal.
- **The any-camera pictures are examples.** One picture per satellite is no average.
