"""Damage + part segmentation.

`YoloDetector` uses two YOLOv8-seg models (damage, and optionally parts) and fuses
their masks into "dent on front_bumper, 18% coverage". `StubDetector` needs no weights
so the whole system can be deployed and tested before any model is trained.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Protocol

import numpy as np
from PIL import Image

from crashcase.config import Settings
from crashcase.schemas import DAMAGE_TYPES, PARTS, Detection

log = logging.getLogger(__name__)


def normalize_label(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


class Detector(Protocol):
    version: str

    def detect(self, image: Image.Image) -> list[Detection]: ...


class StubDetector:
    """Deterministic fake detector: same image in, same detection out."""

    version = "stub-0"

    def detect(self, image: Image.Image) -> list[Detection]:
        digest = hashlib.sha1(image.tobytes()[:65536]).digest()
        w, h = image.size
        damage = DAMAGE_TYPES[digest[0] % len(DAMAGE_TYPES)]
        part = PARTS[digest[1] % (len(PARTS) - 1)]
        severity = 0.05 + (digest[2] / 255) * 0.6
        return [
            Detection(
                damage_type=damage,
                part=part,
                confidence=0.5,
                bbox=[w * 0.25, h * 0.25, w * 0.75, h * 0.75],
                severity=round(severity, 3),
            )
        ]


def resolve_weights(uri: str, cache_dir: str = "models/.cache") -> str:
    """Return a local path to the weights named by `uri`.

    - a local path is returned as-is
    - "s3://bucket/key.pt" is downloaded once into `cache_dir` (how ECS tasks get the model)
    - "models:/name@champion" or "runs:/..." is downloaded from MLflow
    """
    from pathlib import Path

    if uri.startswith("s3://"):
        import boto3

        bucket, _, key = uri.removeprefix("s3://").partition("/")
        local = Path(cache_dir) / bucket / key
        if not local.is_file():
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = local.with_suffix(local.suffix + ".part")
            boto3.client("s3").download_file(bucket, key, str(tmp))
            tmp.rename(local)
        return str(local)

    if not uri.startswith(("models:/", "runs:/")):
        return uri

    import mlflow

    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri))
    if local.is_file():
        return str(local)
    weights = sorted(local.rglob("*.pt"))
    if not weights:
        raise FileNotFoundError(f"no .pt file under {uri}")
    return str(weights[0])


class YoloDetector:
    def __init__(self, damage_weights: str, parts_weights: str = "", conf: float = 0.25):
        from ultralytics import YOLO

        self.damage_model = YOLO(resolve_weights(damage_weights))
        self.parts_model = YOLO(resolve_weights(parts_weights)) if parts_weights else None
        self.conf = conf
        self.version = f"yolo:{damage_weights}" + (f"+{parts_weights}" if parts_weights else "")

    @staticmethod
    def _masks(result) -> tuple[list[np.ndarray], list[str], list[float], list[list[float]]]:
        if result.masks is None:
            return [], [], [], []
        masks = [m.cpu().numpy() > 0.5 for m in result.masks.data]
        names = [normalize_label(result.names[int(c)]) for c in result.boxes.cls]
        confs = [float(c) for c in result.boxes.conf]
        boxes = [[float(v) for v in b] for b in result.boxes.xyxy]
        return masks, names, confs, boxes

    @staticmethod
    def _outlines(result, max_points: int = 64) -> list[list[list[float]]]:
        """Mask outlines in original-image pixels, thinned to at most `max_points` points."""
        if result.masks is None:
            return []
        out = []
        for poly in result.masks.xy:
            step = max(1, len(poly) // max_points)
            out.append([[round(float(x), 1), round(float(y), 1)] for x, y in poly[::step]])
        return out

    def detect(self, image: Image.Image) -> list[Detection]:
        dmg = self.damage_model.predict(image, conf=self.conf, verbose=False)[0]
        d_masks, d_names, d_confs, d_boxes = self._masks(dmg)
        outlines = self._outlines(dmg) or [[] for _ in d_masks]

        p_masks, p_names = [], []
        if self.parts_model is not None:
            parts = self.parts_model.predict(image, conf=self.conf, verbose=False)[0]
            p_masks, p_names, _, _ = self._masks(parts)
            if d_masks and p_masks and p_masks[0].shape != d_masks[0].shape:
                # Masks come at each model's inference size; trained at different imgsz they differ
                size = d_masks[0].shape[::-1]
                p_masks = [np.asarray(Image.fromarray(m).resize(size, Image.NEAREST)) for m in p_masks]

        out: list[Detection] = []
        for mask, name, conf, box, outline in zip(d_masks, d_names, d_confs, d_boxes, outlines, strict=True):
            part, severity = "unknown", None
            best_overlap = 0
            for p_mask, p_name in zip(p_masks, p_names, strict=True):
                overlap = int(np.logical_and(mask, p_mask).sum())
                if overlap > best_overlap:
                    best_overlap = overlap
                    part = p_name
                    severity = overlap / max(int(p_mask.sum()), 1)
            if severity is None:
                # No parts model: approximate with damage area relative to the whole image.
                severity = min(1.0, float(mask.mean()) * 4)
            out.append(
                Detection(
                    damage_type=name,
                    part=part,
                    confidence=round(conf, 3),
                    bbox=box,
                    severity=round(min(severity, 1.0), 3),
                    polygon=outline,
                )
            )
        return out


class BentoDetector:
    """Client for the BentoML detector service (serving/service.py)."""

    def __init__(self, url: str, timeout: float = 60):
        import httpx

        self.url = url.rstrip("/")
        self.http = httpx.Client(timeout=timeout)
        self.version = "bento:" + self.http.post(f"{self.url}/version", json={}).text.strip().strip('"')

    def detect(self, image: Image.Image) -> list[Detection]:
        import io

        buf = io.BytesIO()
        image.convert("RGB").save(buf, "JPEG", quality=92)
        r = self.http.post(f"{self.url}/detect", files={"image": ("image.jpg", buf.getvalue(), "image/jpeg")})
        r.raise_for_status()
        return [Detection(**d) for d in r.json()]


class RegistryDetector:
    """Serves whatever version a registry alias points at, e.g. models:/crashcase-damage-seg@champion.

    Promotion and rollback are alias moves in MLflow; this checks the alias every
    `refresh_seconds` and swaps in the new weights, so the running worker follows the registry
    without a redeploy. A failed check keeps serving the current model.
    """

    def __init__(self, uri: str, parts_weights: str = "", refresh_seconds: float = 60):
        import threading

        name_alias = uri.removeprefix("models:/")
        self.name, _, self.alias = name_alias.partition("@")
        self.parts_weights = parts_weights
        self.refresh_seconds = refresh_seconds
        self._lock = threading.Lock()
        self._inner: YoloDetector | None = None
        self._serving: str | None = None
        self._checked = 0.0
        self._refresh()

    @property
    def version(self) -> str:
        return f"{self.name} v{self._serving}"

    def _refresh(self) -> None:
        import time

        from mlflow import MlflowClient

        from crashcase import metrics

        self._checked = time.monotonic()
        target = str(MlflowClient().get_model_version_by_alias(self.name, self.alias).version)
        if target == self._serving:
            return
        inner = YoloDetector(f"models:/{self.name}/{target}", self.parts_weights)
        with self._lock:
            first = self._serving is None
            self._inner, self._serving = inner, target
        metrics.MODEL_VERSION.set(float(target))
        if not first:
            metrics.MODEL_RELOADS.inc()
        log.info("serving %s@%s = version %s", self.name, self.alias, target)

    def detect(self, image: Image.Image) -> list[Detection]:
        import time

        if time.monotonic() - self._checked > self.refresh_seconds:
            try:
                self._refresh()
            except Exception:  # noqa: BLE001 - registry unreachable: keep the current model
                log.warning("could not check %s@%s; still serving v%s", self.name, self.alias, self._serving)
        with self._lock:
            inner = self._inner
        return inner.detect(image)


def build_detector(settings: Settings) -> Detector:
    if settings.detector_backend == "bento":
        return BentoDetector(settings.bento_url)
    if settings.detector_backend == "yolo":
        w = settings.damage_weights
        if w.startswith("models:/") and "@" in w:
            return RegistryDetector(w, settings.parts_weights, settings.model_refresh_seconds)
        return YoloDetector(w, settings.parts_weights)
    return StubDetector()
