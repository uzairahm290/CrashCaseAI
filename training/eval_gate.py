"""Release gate: a candidate model must not be worse than production on the fixed test split.

    python training/eval_gate.py                                   # models/damage-seg.pt vs champion
    python training/eval_gate.py --candidate models:/crashcase-damage-seg/3   # a registry version

Both models are scored here, on this machine, on the same CarDD test split (374 photos, never
used for training or model selection):
    test/mAP50-95_M   mask mAP, the segmentation quality
    test/macro_f1     image-level damage-type F1, what an adjuster sees

The champion comes from the MLflow registry (`models:/<name>@champion`). If the registry can't be
reached, its numbers come from configs/benchmark.json, the committed snapshot of production.

The candidate fails if either metric is below the champion's by more than `gate.tolerance`
(params.yaml). Exit 1 on failure, so CI blocks the merge and the deploy. The verdict goes to
reports/eval_gate.json and, in GitHub Actions, to the job summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))

from common import data_yaml  # noqa: E402

METRICS = ("test/mAP50-95_M", "test/macro_f1")
BENCHMARK = Path("configs/benchmark.json")


def resolve(uri: str) -> Path:
    if not uri.startswith(("models:/", "runs:/")):
        return Path(uri)
    import mlflow

    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri))
    return local if local.is_file() else sorted(local.rglob("*.pt"))[0]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_split_yaml(data: str) -> str:
    """A data.yaml for the test split alone, valid on any machine (the committed one has an
    absolute path from wherever `prepare` ran)."""
    cfg = data_yaml(data)
    root = Path(data).parent.resolve()
    spec = {"path": str(root), "train": "images/test", "val": "images/test", "test": "images/test"}
    spec["names"] = cfg["names"]
    out = Path(tempfile.mkdtemp()) / "test.yaml"
    out.write_text(yaml.safe_dump(spec))
    return str(out)


def score(weights: Path, data: str, imgsz: int, conf: float) -> dict[str, float]:
    from train import evaluate, image_level  # imports ultralytics; only needed here

    cfg = data_yaml(data)  # root = the dataset, from the yaml's own `path`
    names = [cfg["names"][i] for i in sorted(cfg["names"])]
    m = evaluate(weights, data, "test", imgsz, batch=8)
    out = {f"test/{k.removeprefix('metrics/')}": v for k, v in m.items() if k.startswith("metrics/")}
    out |= image_level(weights, cfg, "test", names, conf, imgsz)
    return {k: round(v, 4) for k, v in out.items()}


def champion(name: str) -> tuple[str, Path | None, dict | None]:
    """(source, weights, logged metrics) for production, from the registry or the snapshot."""
    if os.getenv("MLFLOW_TRACKING_URI"):
        try:
            from mlflow import MlflowClient

            client = MlflowClient()
            v = client.get_model_version_by_alias(name, "champion")
            logged = client.get_run(v.run_id).data.metrics
            weights = resolve(f"models:/{name}/{v.version}")
            return f"registry {name} v{v.version}", weights, {k: logged.get(k) for k in METRICS}
        except Exception as e:  # noqa: BLE001 - fall back to the committed benchmark
            print(f"registry unavailable ({type(e).__name__}: {e}); using {BENCHMARK}")
    if BENCHMARK.exists():
        b = json.loads(BENCHMARK.read_text())
        return f"{BENCHMARK} (v{b.get('version')})", None, b["metrics"]
    raise SystemExit("no production benchmark: set MLFLOW_TRACKING_URI or commit configs/benchmark.json")


def summary(report: dict) -> str:
    rows = [
        f"| {k} | {report['champion'].get(k, 'n/a')} | {report['candidate'][k]} "
        f"| {'✅' if k not in report['regressions'] else '❌'} |"
        for k in METRICS
    ]
    verdict = "**PASSED**" if report["passed"] else "**BLOCKED**: candidate is worse than production"
    return "\n".join(
        [
            f"### Model evaluation gate: {verdict}",
            f"Candidate `{report['candidate_source']}` vs production `{report['champion_source']}` "
            f"on the fixed CarDD test split (tolerance {report['tolerance']}).",
            "",
            "| Metric | Production | Candidate | |",
            "|---|---|---|---|",
            *rows,
        ]
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", default="models/damage-seg.pt")
    p.add_argument("--out", default="reports/eval_gate.json")
    args = p.parse_args()

    params = yaml.safe_load(Path("params.yaml").read_text())
    train, tol = params["train"], params["gate"]["tolerance"]
    data = test_split_yaml(train["data"])

    cand_w = resolve(args.candidate)
    champ_src, champ_w, champ_logged = champion(train["registered_model"])
    candidate = score(cand_w, data, train["imgsz"], train["conf"])
    if champ_w is None:
        production = champ_logged
    elif md5(champ_w) == md5(cand_w):
        production = candidate  # same weights: no need to score twice
    else:
        production = score(champ_w, data, train["imgsz"], train["conf"])

    regressions = [k for k in METRICS if candidate[k] < (production.get(k) or 0) - tol]
    report = {
        "passed": not regressions,
        "tolerance": tol,
        "candidate_source": args.candidate,
        "candidate_md5": md5(cand_w),
        "champion_source": champ_src,
        "candidate": candidate,
        "champion": {k: production.get(k) for k in METRICS},
        "champion_logged": champ_logged,
        "regressions": regressions,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    text = summary(report)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
