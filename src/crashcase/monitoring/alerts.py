"""Turn a drift check into a signal: Prometheus metrics for alerting, and a retraining trigger.

Drift checks can run in the API (POST /drift/run) or in a Prefect flow, i.e. in different
processes, so the metrics are read from the latest stored report at scrape time rather than kept
in a process-local gauge.

When a check finds drift and CC_RETRAIN_ON_DRIFT is on, the API sends a `drift-detected`
repository_dispatch to GitHub, which starts .github/workflows/retrain.yml: fine-tune a challenger,
gate it against the champion on the fixed test split, promote or reject, verify live, roll back
if needed. A cooldown stops one drift episode from starting several retrains.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from crashcase.config import Settings
from crashcase.db import DriftReport

log = logging.getLogger(__name__)


class DriftCollector:
    """Prometheus collector exposing the latest drift report."""

    def __init__(self, sessionmaker):
        self.sessionmaker = sessionmaker

    def describe(self):
        return []  # values come from the database at scrape time

    def collect(self):
        from prometheus_client.core import GaugeMetricFamily

        try:
            with self.sessionmaker() as session:
                row = session.scalars(select(DriftReport).order_by(DriftReport.id.desc()).limit(1)).first()
        except Exception:  # noqa: BLE001 - a scrape must never fail because the DB blipped
            log.warning("drift metrics unavailable", exc_info=True)
            return
        if row is None:
            return
        share = GaugeMetricFamily("crashcase_drift_share", "Share of monitored features drifted, last check")
        share.add_metric([], row.drift_share or 0.0)
        detected = GaugeMetricFamily("crashcase_drift_detected", "1 if the last drift check found drift")
        detected.add_metric([], 1.0 if row.status == "drift" else 0.0)
        cols = GaugeMetricFamily(
            "crashcase_drift_feature_drifted", "1 per feature drifted in the last check", labels=["feature"]
        )
        for col in row.drifted_columns or []:
            cols.add_metric([col], 1.0)
        when = GaugeMetricFamily("crashcase_drift_checked_timestamp_seconds", "Time of the last drift check")
        when.add_metric([], _aware(row.created_at).timestamp())
        yield from (share, detected, cols, when)


def maybe_trigger_retrain(session, settings: Settings, row: DriftReport) -> str:
    """Start the retrain workflow for a drifted report. Returns what happened, for the caller."""
    if row.status != "drift":
        return "no drift"
    if not settings.retrain_on_drift:
        return "retrain_on_drift is off"
    if not settings.github_token:
        return "CC_GITHUB_TOKEN not set"

    since = datetime.now(UTC) - timedelta(hours=settings.retrain_cooldown_hours)
    recent = session.scalars(select(DriftReport).where(DriftReport.id != row.id)).all()
    if any((r.summary or {}).get("retrain_triggered") and _aware(r.created_at) >= since for r in recent):
        return f"retraining already triggered in the last {settings.retrain_cooldown_hours:g}h"

    import httpx

    resp = httpx.post(
        f"https://api.github.com/repos/{settings.github_repo}/dispatches",
        headers={
            "Authorization": f"Bearer {settings.github_token}",
            "Accept": "application/vnd.github+json",
        },
        json={
            "event_type": "drift-detected",
            "client_payload": {
                "reason": f"drift on {', '.join(row.drifted_columns or [])}",
                "drift_share": row.drift_share,
                "report_id": row.id,
            },
        },
        timeout=20,
    )
    resp.raise_for_status()
    row.summary = {**(row.summary or {}), "retrain_triggered": True}
    session.commit()
    log.warning("drift report %s: retraining triggered on GitHub", row.id)
    return "retraining triggered"


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
