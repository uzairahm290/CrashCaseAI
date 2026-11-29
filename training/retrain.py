"""Retrain after drift: fine-tune the champion into a challenger. The gate decides what happens next.

    python training/retrain.py --reason "drift on brightness, confidence"

1. Starts from the current champion's weights (models:/<name>@champion), not from scratch.
2. Builds the retraining set: a sample of the CarDD train split plus a labelled "new batch",
   the same photos re-shot in poor light (training/shift.py), the condition the drift came from.
   Val is a fixed sample of CarDD val, used for early stopping only. Test is never touched here:
   training/eval_gate.py judges the challenger on it.
3. Logs the run to MLflow (stage=retrain, the reason, the base version) and registers the
   weights as a new version tagged role=challenger. It does not move the champion alias.

Prints the challenger version and writes it to reports/challenger.json for the workflow.
Settings are under `retrain:` in params.yaml; keep them small enough for a CPU runner.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

import mlflow
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from common import data_yaml, label_path, split_images, version_tags  # noqa: E402
from shift import low_light  # noqa: E402

WORK = Path("datasets/retrain")


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_dataset(cfg: dict, p: dict) -> tuple[Path, dict]:
    if WORK.exists():
        shutil.rmtree(WORK)
    rng = random.Random(p["seed"])
    train = split_images(cfg, "train")
    sample = rng.sample(train, min(p["train_sample"], len(train)))
    new_batch = rng.sample([x for x in train if x not in set(sample)], min(p["new_batch"], len(train)))
    val = rng.sample(split_images(cfg, "val"), min(p["val_sample"], len(split_images(cfg, "val"))))

    for split, images in (("train", sample), ("val", val)):
        for img in images:
            link(img, WORK / "images" / split / img.name)
            link(label_path(img), WORK / "labels" / split / f"{img.stem}.txt")
    for i, img in enumerate(new_batch):  # the new data: same damage, poor light
        out = WORK / "images" / "train" / f"lowlight_{img.name}"
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(img) as im:
            low_light(im, **p["shift"], seed=i).save(out, quality=90)
        link(label_path(img), WORK / "labels" / "train" / f"lowlight_{img.stem}.txt")

    spec = {"path": str(WORK.resolve()), "train": "images/train", "val": "images/val", "names": cfg["names"]}
    (WORK / "data.yaml").write_text(yaml.safe_dump(spec))
    sizes = {"n_train_sample": len(sample), "n_new_batch": len(new_batch), "n_val_sample": len(val)}
    return WORK / "data.yaml", sizes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", default="manual")
    args = ap.parse_args()

    params = yaml.safe_load(Path("params.yaml").read_text())
    p, train = params["retrain"], params["train"]
    name = train["registered_model"]
    cfg = data_yaml(train["data"])
    cfg["root"] = Path(train["data"]).parent.resolve()  # portable: ignore the absolute `path`
    os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

    from mlflow import MlflowClient
    from registry import current  # noqa: E402
    from ultralytics import YOLO
    from ultralytics import settings as yolo_settings

    yolo_settings.update({"mlflow": False})
    client = MlflowClient()
    base = current(client, name)
    if base is None:
        raise SystemExit(f"{name} has no champion to fine-tune")
    base_weights = Path(mlflow.artifacts.download_artifacts(f"models:/{name}/{base}"))
    base_weights = base_weights if base_weights.is_file() else sorted(base_weights.rglob("*.pt"))[0]

    data, sizes = build_dataset(cfg, p)
    mlflow.set_experiment(train["experiment"])
    with mlflow.start_run(run_name=f"retrain-from-v{base}") as run:
        mlflow.set_tags(
            {
                **version_tags(cfg),
                "model_type": "yolov8-seg",
                "stage": "retrain",
                "reason": args.reason[:250],
                "base_version": base,
            }
        )
        mlflow.log_params({**{k: v for k, v in p.items() if k != "shift"}, **sizes, "base_version": base})
        mlflow.log_params({f"shift_{k}": v for k, v in p["shift"].items()})

        model = YOLO(str(base_weights))
        model.train(
            data=str(data),
            epochs=p["epochs"],
            imgsz=train["imgsz"],
            batch=p["batch"],
            optimizer="SGD",  # "auto" ignores lr0 and picks a rate meant for training from scratch
            lr0=p["lr0"],
            freeze=p["freeze"],  # keep the backbone: adapt the head, don't forget CarDD
            warmup_epochs=0,
            seed=p["seed"],
            deterministic=True,
            project="runs",
            name="retrain",
            exist_ok=True,
            plots=False,
        )
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        from train import clean, register

        res = YOLO(best).val(data=str(data), split="val", imgsz=train["imgsz"], batch=p["batch"], plots=False)
        val = {f"retrain_val/{clean(k.split('/')[-1])}": float(v) for k, v in res.results_dict.items()}
        mlflow.log_metrics(val)
        mlflow.log_artifact(str(best), artifact_path="weights")
        mv = register(name, run)
        client.set_model_version_tag(name, mv.version, "role", "challenger")
        client.set_model_version_tag(name, mv.version, "base_version", base)
        client.set_model_version_tag(name, mv.version, "reason", args.reason[:250])

    out = {"name": name, "challenger": str(mv.version), "champion": base, "run_id": run.info.run_id}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/challenger.json").write_text(json.dumps(out, indent=2))
    print(f"challenger {name} v{mv.version} (fine-tuned from champion v{base})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
