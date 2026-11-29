"""After a promotion: is the live app serving the new model, and is it behaving?

    python scripts/verify_live.py --url https://<your-app> --expect "crashcase-damage-seg v2"

1. Waits until claims are being assessed by the expected model version (workers pick up a moved
   alias within CC_MODEL_REFRESH_SECONDS).
2. Sends `--n` photos from the fixed test split, one claim each, and checks against their labels:
   no claim may fail, and at least `--min-hit-rate` of the photos must have a correctly named
   damage type.

Exit 0 = healthy. Exit 1 = the retrain workflow rolls the champion back. Exit 2 = the app could not
be reached in time, which also rolls back, since a promotion that can't be verified isn't safe.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx
import yaml
from live_client import client, submit, wait


def truth(image: Path, names: dict) -> set[str]:
    lp = Path(str(image).replace("/images/", "/labels/")).with_suffix(".txt")
    return {names[int(line.split()[0])] for line in lp.read_text().splitlines() if line.strip()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect", required=True, help='detector version string, e.g. "crashcase-damage-seg v2"')
    ap.add_argument("--data", default="datasets/cardd_yolo")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--min-hit-rate", type=float, default=0.6)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", default="reports/verify_live.json")
    args = ap.parse_args()

    root = Path(args.data)
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    photos = sorted((root / "images" / "test").glob("*.jpg"))[: args.n + 1]
    http = client(args.url)

    deadline = time.monotonic() + args.timeout
    serving = None
    try:
        while serving != args.expect:
            if time.monotonic() > deadline:
                print(f"still serving {serving!r}, expected {args.expect!r}")
                return 2
            cid = submit(http, [(photos[0].name, photos[0].read_bytes())])
            c = wait(http, [cid], timeout=args.timeout)[cid]
            serving = ((c.get("result") or {}).get("model_versions") or {}).get("detector")
            print(f"live app serves {serving!r}")
            if serving != args.expect:
                time.sleep(15)

        ids = {submit(http, [(p.name, p.read_bytes())]): p for p in photos[1:]}
        done = wait(http, list(ids), timeout=args.timeout)
    except (httpx.HTTPError, TimeoutError) as e:
        print(f"live app unreachable: {e}")
        return 2

    failed = [cid for cid, c in done.items() if c["status"] == "failed"]
    hits = 0
    for cid, c in done.items():
        found = {a["detection"]["damage_type"] for a in (c.get("result") or {}).get("assessments", [])}
        hits += bool(found & truth(ids[cid], names))
    rate = hits / len(done)
    ok = not failed and rate >= args.min_hit_rate
    report = {"serving": serving, "photos": len(done), "failed": len(failed), "hit_rate": rate, "healthy": ok}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
