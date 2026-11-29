"""Closed loop: registry moves, the release gate's verdict, drift metrics and the retrain trigger."""

import sys
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")
sys.path.insert(0, str(Path(__file__).parents[1] / "training"))


@pytest.fixture
def registry(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    monkeypatch.chdir(tmp_path)
    client = mlflow.MlflowClient()
    client.create_registered_model("m")
    for _ in range(3):
        with mlflow.start_run() as run:
            mlflow.log_text("w", "weights/best.txt")
        client.create_model_version("m", f"{run.info.artifact_uri}/weights", run.info.run_id)
    return client


def champ(client):
    return str(client.get_model_version_by_alias("m", "champion").version)


def test_promote_then_rollback_restores_the_previous_champion(registry):
    import registry as reg

    reg.promote(registry, "m", "1")
    reg.promote(registry, "m", "2", reason="beat v1")
    assert champ(registry) == "2"
    assert registry.get_model_version("m", "2").tags["previous_champion"] == "1"
    assert registry.get_model_version("m", "1").tags["role"] == "retired"

    assert reg.rollback(registry, "m", reason="live check failed") == "1"
    assert champ(registry) == "1"
    assert registry.get_model_version("m", "2").tags["role"] == "rolled_back"

    reg.reject(registry, "m", "3", reason="worse on test")
    assert champ(registry) == "1" and registry.get_model_version("m", "3").tags["role"] == "rejected"


def test_rollback_without_history_refuses(registry):
    import registry as reg

    reg.promote(registry, "m", "1")
    with pytest.raises(SystemExit):
        reg.rollback(registry, "m")


def test_gate_blocks_a_worse_candidate(tmp_path, monkeypatch):
    import json

    import eval_gate

    monkeypatch.chdir(tmp_path)
    Path("params.yaml").write_text(
        "train: {data: d/data.yaml, imgsz: 64, conf: 0.25, registered_model: m}\ngate: {tolerance: 0.01}\n"
    )
    weights = tmp_path / "cand.pt"
    weights.write_bytes(b"candidate")
    monkeypatch.setattr(eval_gate, "test_split_yaml", lambda data: data)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    Path("configs").mkdir()
    Path("configs/benchmark.json").write_text(
        json.dumps({"version": 1, "metrics": {"test/mAP50-95_M": 0.49, "test/macro_f1": 0.81}})
    )

    def scores(m, f1):
        monkeypatch.setattr(eval_gate, "score", lambda *a: {"test/mAP50-95_M": m, "test/macro_f1": f1})

    monkeypatch.setattr(sys, "argv", ["eval_gate.py", "--candidate", str(weights)])
    scores(0.50, 0.805)  # within tolerance on F1, better on mAP
    assert eval_gate.main() == 0
    scores(0.45, 0.82)  # mAP regressed by 0.04
    assert eval_gate.main() == 1
    report = json.loads(Path("reports/eval_gate.json").read_text())
    assert report["regressions"] == ["test/mAP50-95_M"] and not report["passed"]


@pytest.fixture
def db(settings):
    from crashcase.db import get_sessionmaker

    return get_sessionmaker(settings)


def _report(db, status, share=0.5, **summary):
    from crashcase.db import DriftReport

    with db() as s:
        row = DriftReport(status=status, drift_share=share, drifted_columns=["brightness"], summary=summary)
        s.add(row)
        s.commit()
        return row.id


def test_drift_collector_exposes_the_latest_check(db):
    from crashcase.monitoring.alerts import DriftCollector

    _report(db, "ok", 0.1)
    _report(db, "drift", 0.6)
    got = {m.name: m.samples for m in DriftCollector(db).collect()}
    assert got["crashcase_drift_detected"][0].value == 1.0
    assert got["crashcase_drift_share"][0].value == 0.6
    assert got["crashcase_drift_feature_drifted"][0].labels == {"feature": "brightness"}


def test_retrain_trigger_dispatches_once_per_cooldown(db, settings, monkeypatch):
    import httpx

    from crashcase.db import DriftReport
    from crashcase.monitoring.alerts import maybe_trigger_retrain

    calls = []

    class Resp:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(httpx, "post", lambda url, **kw: calls.append((url, kw["json"])) or Resp())
    s = settings.model_copy(update={"retrain_on_drift": True, "github_token": "t"})

    with db() as session:
        first = session.get(DriftReport, _report(db, "drift"))
        assert maybe_trigger_retrain(session, s, first) == "retraining triggered"
        assert calls[0][0].endswith("/dispatches") and calls[0][1]["event_type"] == "drift-detected"
        second = session.get(DriftReport, _report(db, "drift"))
        assert "already triggered" in maybe_trigger_retrain(session, s, second)
        ok = session.get(DriftReport, _report(db, "ok"))
        assert maybe_trigger_retrain(session, s, ok) == "no drift"
    assert len(calls) == 1

    off = settings.model_copy(update={"retrain_on_drift": False})
    with db() as session:
        assert maybe_trigger_retrain(session, off, session.get(DriftReport, _report(db, "drift"))) != (
            "retraining triggered"
        )
