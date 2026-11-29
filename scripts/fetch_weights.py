"""Download a registered model (damage by default, or parts) so the app can run the real detector.

    python scripts/fetch_weights.py                  # champion from DagsHub -> models/damage-seg.pt
    python scripts/fetch_weights.py --s3 s3://BUCKET/models/damage-seg.pt   # and upload it for ECS
    python scripts/fetch_weights.py --model-uri models:/crashcase-parts-seg@champion --out models/parts-seg.pt

The DagsHub registry is public, so no credentials are needed to read it. Set
MLFLOW_TRACKING_URI to fetch from another MLflow server instead.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

DAGSHUB = "https://dagshub.com/uzairahm290/CrashCase-AI.mlflow"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-uri", default="models:/crashcase-damage-seg@champion")
    p.add_argument("--out", default="models/damage-seg.pt")
    p.add_argument("--s3", help="also upload the weights here, e.g. s3://BUCKET/models/damage-seg.pt")
    args = p.parse_args()

    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DAGSHUB))
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=args.model_uri, dst_path=tmp))
        weights = local if local.is_file() else next(iter(sorted(local.rglob("*.pt"))), None)
        if weights is None:
            raise SystemExit(f"no .pt file under {args.model_uri}")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(weights, out)

    digest = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    print(f"{args.model_uri} -> {out} ({out.stat().st_size / 1e6:.1f} MB, sha256 {digest})")

    if args.s3:
        import boto3

        bucket, _, key = args.s3.removeprefix("s3://").partition("/")
        boto3.client("s3").upload_file(str(out), bucket, key)
        print(f"uploaded to {args.s3}")


if __name__ == "__main__":
    main()
