# Checkpoint traffic predictor: phase 1 data logger

Logs vehicle counts from LTA's Woodlands and Tuas checkpoint cameras every minute (new images only),
so that after 4 to 8 weeks we can test whether an AI forecast beats just looking at the
live camera.

## What's in here

| Path | What it does |
|---|---|
| `logger/collect.py` | Pulls camera images, counts cars/motorcycles/buses/trucks, appends to `data/counts/YYYY-MM.csv` |
| `.github/workflows/collect.yml` | Runs the logger 24/7 on GitHub Actions for free (public repo) |
| `analysis/check_predictability.py` | The go / no-go test, run after 4+ weeks of data |

## Cameras logged

Woodlands: 2701 Causeway (towards Johor), 2702 Checkpoint (towards BKE), 2704 BKE Woodlands Flyover, 2706 BKE after KJE exit.
Tuas: 4703 Second Link, 4713 Tuas Checkpoint, 4712 AYE after Tuas West Rd, 4707 AYE Jln Ahmad Ibrahim entrance.

## Setup (about 15 minutes)

1. Create a free GitHub account, then a new **public** repository (public = unlimited free Actions minutes; a private repo would run out after about 1.5 days a month).
2. Upload every file in this folder, keeping the folder structure (including the `.github` folder).
3. Optional but recommended: in the repo, go to Settings > Secrets and variables > Actions > New repository secret, and add
   `LTA_ACCOUNT_KEY` (your LTA DataMall key). This also logs BKE/AYE/KJE expressway travel times.
   `DATAGOV_API_KEY` (data.gov.sg key) is optional and only raises the rate limit.
4. Go to the Actions tab, enable workflows, open "Collect checkpoint traffic" and click **Run workflow** once. After that it restarts by itself every 6 hours.
5. After about an hour, check `data/counts/` has a CSV with rows in it.

## Data

* `data/counts/YYYY-MM.csv`: one row per camera per new image. Times are SGT.
* `data/travel_times/YYYY-MM.csv`: only if `LTA_ACCOUNT_KEY` is set.
* Sampled images (one per camera every 10 minutes) are kept as a downloadable artifact on each workflow run for 90 days.

## Run the go / no-go test

```
pip install pandas numpy scikit-learn
python analysis/check_predictability.py --holidays holidays.csv
```

`holidays.csv` is optional: one date per line (DD/MM/YYYY) covering SG and Johor public holidays and school holidays.

## Data licence

Camera images and travel times come from LTA via data.gov.sg / LTA DataMall under the Singapore Open Data Licence v1.0,
which allows commercial use with attribution. Any app built on this must show:

> Contains information from Traffic Images accessed on {date} from data.gov.sg / LTA DataMall, which is made available under the terms of the Singapore Open Data Licence version 1.0 (https://data.gov.sg/open-data-licence)

and must not suggest it is an official LTA or ICA product.

## Live dashboard

`docs/index.html` (served by GitHub Pages from the `docs/` folder) shows live camera images, the current
congestion level and today's pattern against the usual one for that weekday. The logger refreshes
`docs/data/*.json` about every 5 minutes. Chart.js (MIT licence) is bundled in `docs/`.

## Backfilling history

Edit `backfill/request.json` and push; the "Backfill history" workflow runs automatically.
`{"mode": "probe"}` checks how far back archived images exist. A `range` request with weekly `chunks`
counts vehicles at `step_min` intervals and writes `data/backfill/counts/<tag>.csv`.

## Directions

`logger/zones.py` assigns each detected vehicle to SG→JB or JB→SG using lane zones per camera
(drawn from peak-time samples; check `docs/samples/annotated/`). On camera 4703 (Second Link) only the ramp
(to JB) and the plaza queue (to SG) are counted; the bridge lanes are contraflowed at peaks. Detector: YOLOX-m on overlapping full-resolution tiles (Apache-2.0).

## Extra feeds (logger/extras.py, every ~5 min)

* `data/rain/`: rainfall at the 3 nearest stations to each checkpoint (data.gov.sg, no key).
* With a working `LTA_ACCOUNT_KEY`: `data/speedbands/` (approach-road speeds, shows how far back slow traffic
  reaches), `data/buses/` (cross-border bus 160/170/170X/950 arrivals at checkpoint stops, a measured crossing-time
  signal), `data/incidents/` (accidents/breakdowns near the checkpoints).

## Crossing log

"Log a crossing" on the dashboard opens a short GitHub issue form. A workflow saves it to `data/crossings.csv`
and closes the issue. These real queue times are used to turn camera counts into minutes.

## Dashboard extras

Each panel shows the trend over the last 30 minutes, how far back the queue reaches along the camera chain,
and what usually happens next (from the usual curve for that weekday).
