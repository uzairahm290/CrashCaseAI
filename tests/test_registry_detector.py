"""The worker serves whatever `champion` points at, and survives a registry outage."""

import pytest

mlflow = pytest.importorskip("mlflow")

from crashcase.pipeline import detector as det  # noqa: E402


class FakeYolo:
    def __init__(self, weights, parts=""):
        self.weights = weights

    def detect(self, image):
        return [self.weights]


@pytest.fixture
def registry(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(det, "YoloDetector", FakeYolo)
    client = mlflow.MlflowClient()
    client.create_registered_model("m")
    for _ in range(2):
        with mlflow.start_run() as run:
            mlflow.log_text("w", "weights/best.txt")
        client.create_model_version("m", f"{run.info.artifact_uri}/weights", run.info.run_id)
    return client


def test_follows_the_alias(registry, monkeypatch):
    registry.set_registered_model_alias("m", "champion", "1")
    d = det.RegistryDetector("models:/m@champion", refresh_seconds=0)
    assert d.detect(None) == ["models:/m/1"] and d.version == "m v1"

    registry.set_registered_model_alias("m", "champion", "2")  # promotion
    assert d.detect(None) == ["models:/m/2"] and d.version == "m v2"

    registry.set_registered_model_alias("m", "champion", "1")  # rollback
    assert d.detect(None) == ["models:/m/1"]


def test_registry_outage_keeps_serving(registry, monkeypatch):
    registry.set_registered_model_alias("m", "champion", "1")
    d = det.RegistryDetector("models:/m@champion", refresh_seconds=0)

    def down(*a, **k):
        raise ConnectionError("registry unreachable")

    monkeypatch.setattr(mlflow.MlflowClient, "get_model_version_by_alias", down)
    assert d.detect(None) == ["models:/m/1"]


def test_build_detector_picks_registry_for_alias_uris(registry, monkeypatch):
    from crashcase.config import Settings

    registry.set_registered_model_alias("m", "champion", "2")
    s = Settings(detector_backend="yolo", damage_weights="models:/m@champion")
    assert isinstance(det.build_detector(s), det.RegistryDetector)
    s = Settings(detector_backend="yolo", damage_weights="models/damage-seg.pt")
    assert isinstance(det.build_detector(s), FakeYolo)
