"""Champion/challenger operations on the MLflow registry. Serving follows the `champion` alias.

    python training/registry.py status
    python training/registry.py promote 3        # champion -> v3, remembers the old one
    python training/registry.py rollback         # champion -> the version it replaced
    python training/registry.py rollback --to 1
    python training/registry.py reject 4         # challenger failed the gate

Every move is recorded on the versions as tags (role, promoted_at, previous_champion,
rolled_back_from), so the registry page shows the history. The running workers pick up the new
alias within CC_MODEL_REFRESH_SECONDS; no redeploy is needed.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime

import yaml
from mlflow import MlflowClient

ALIAS = "champion"


def model_name() -> str:
    from pathlib import Path

    return yaml.safe_load(Path("params.yaml").read_text())["train"]["registered_model"]


def current(client: MlflowClient, name: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, ALIAS).version)
    except Exception:  # noqa: BLE001 - no champion yet
        return None


def promote(client: MlflowClient, name: str, version: str, reason: str = "") -> str | None:
    old = current(client, name)
    if old == str(version):
        print(f"v{version} is already {ALIAS}")
        return old
    now = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_registered_model_alias(name, ALIAS, version)
    client.set_model_version_tag(name, version, "role", ALIAS)
    client.set_model_version_tag(name, version, "champion", "true")
    client.set_model_version_tag(name, version, "promoted_at", now)
    if reason:
        client.set_model_version_tag(name, version, "promoted_because", reason[:250])
    if old:
        client.set_model_version_tag(name, version, "previous_champion", old)
        client.set_model_version_tag(name, old, "role", "retired")
        client.delete_model_version_tag(name, old, "champion")
    print(f"{name}: {ALIAS} v{old} -> v{version}")
    return old


def rollback(client: MlflowClient, name: str, to: str | None = None, reason: str = "") -> str:
    cur = current(client, name)
    if cur is None:
        raise SystemExit(f"{name} has no {ALIAS} to roll back")
    target = to or client.get_model_version(name, cur).tags.get("previous_champion")
    if not target:
        raise SystemExit(f"v{cur} has no previous_champion tag; pass --to <version>")
    promote(client, name, target, reason=f"rollback from v{cur}: {reason}".strip(": "))
    client.set_model_version_tag(name, cur, "role", "rolled_back")
    client.set_model_version_tag(name, cur, "rolled_back_at", datetime.now(UTC).isoformat(timespec="seconds"))
    if reason:
        client.set_model_version_tag(name, cur, "rolled_back_because", reason[:250])
    return target


def reject(client: MlflowClient, name: str, version: str, reason: str = "") -> None:
    client.set_model_version_tag(name, version, "role", "rejected")
    if reason:
        client.set_model_version_tag(name, version, "rejected_because", reason[:250])
    print(f"{name} v{version} rejected; {ALIAS} stays v{current(client, name)}")


def status(client: MlflowClient, name: str) -> None:
    champ = current(client, name)
    for v in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
        m = client.get_run(v.run_id).data.metrics
        mark = f"<- {ALIAS}" if str(v.version) == champ else ""
        print(
            f"v{v.version:<3} {v.tags.get('role', ''):<12} "
            f"test mAP50-95(M) {m.get('test/mAP50-95_M', float('nan')):.4f}  "
            f"test macro F1 {m.get('test/macro_f1', float('nan')):.4f}  {mark}"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    pr = sub.add_parser("promote")
    pr.add_argument("version")
    pr.add_argument("--reason", default="")
    rj = sub.add_parser("reject")
    rj.add_argument("version")
    rj.add_argument("--reason", default="")
    rb = sub.add_parser("rollback")
    rb.add_argument("--to")
    rb.add_argument("--reason", default="")
    args = p.parse_args()

    client, name = MlflowClient(), model_name()
    if args.cmd == "status":
        status(client, name)
    elif args.cmd == "promote":
        promote(client, name, args.version, args.reason)
    elif args.cmd == "reject":
        reject(client, name, args.version, args.reason)
    else:
        rollback(client, name, args.to, args.reason)


if __name__ == "__main__":
    sys.exit(main())
