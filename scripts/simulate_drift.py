"""Simulate a real-world data shift against the live app, then run the drift check.

    python scripts/simulate_drift.py --url https://<your-app> [--normal 20 --shifted 25]

1. Sends `--normal` claims built from ordinary CarDD photos (the reference period).
2. Sends `--shifted` claims built from the same kind of photos taken in poor light
   (training/shift.py): darker, softer, noisier. This is the new batch of real-world inputs.
3. Waits for the worker to assess them all, then calls POST /drift/run.

Evidently compares the two periods: photo brightness and sharpness (input drift) and the model's
confidence and severity (prediction drift). With CC_RETRAIN_ON_DRIFT on, the API then starts the
GitHub retrain workflow; the DataDriftDetected alert fires in Prometheus/Grafana either way.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))

from live_client import client, jpeg, submit, wait  # noqa: E402
from shift import DEFAULT, low_light  # noqa: E402


def claims(paths: list[Path], n: int, per_claim: int, shifted: bool, seed: int) -> list[list[tuple]]:
    out = []
    for i in range(n):
        photos = []
        for j, p in enumerate(paths[i * per_claim : (i + 1) * per_claim]):
            with Image.open(p) as im:
                img = low_light(im, **DEFAULT, seed=seed + i * per_claim + j) if shifted else im.copy()
            photos.append((("night_" if shifted else "") + p.name, jpeg(img)))
        out.append(photos)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--images", default="datasets/cardd_yolo/images/val", help="photos to build claims from")
    ap.add_argument("--normal", type=int, default=20, help="claims before the shift")
    ap.add_argument("--shifted", type=int, default=25, help="claims after the shift")
    ap.add_argument("--per-claim", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-normal", action="store_true", help="the reference period is already in the app")
    args = ap.parse_args()

    paths = sorted(Path(args.images).glob("*.jpg"))
    random.Random(args.seed).shuffle(paths)
    need = (args.normal + args.shifted) * args.per_claim
    if len(paths) < need:
        raise SystemExit(f"need {need} photos in {args.images}, found {len(paths)}")
    normal_paths, shifted_paths = paths[: args.normal * args.per_claim], paths[args.normal * args.per_claim :]

    http = client(args.url)
    if not args.skip_normal:
        print(f"phase 1: {args.normal} ordinary claims")
        ids = [submit(http, c) for c in claims(normal_paths, args.normal, args.per_claim, False, args.seed)]
        wait(http, ids)
    print(f"phase 2: {args.shifted} claims photographed in poor light")
    ids = [submit(http, c) for c in claims(shifted_paths, args.shifted, args.per_claim, True, args.seed)]
    done = wait(http, ids)
    rejected = sum(c["status"] == "rejected" for c in done.values())
    print(f"  assessed {len(done) - rejected}, rejected by the photo-quality gate {rejected}")

    print("running the drift check")
    r = http.post("/drift/run", params={"current_days": 1})
    r.raise_for_status()
    d = r.json()
    drifted = ", ".join(d["drifted_columns"])
    print(f"  status {d['status']}, drift share {d['drift_share']}, drifted: {drifted}")
    if d["summary"].get("retrain_triggered"):
        print("  retraining triggered: see the Retrain workflow on GitHub Actions")
    return 0 if d["status"] == "drift" else 1


if __name__ == "__main__":
    sys.exit(main())
