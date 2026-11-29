# Five-minute demo

The final brief asks the video to show a live prediction, a drift alert, a retraining trigger and
a model promotion. This script covers those four in order, with the eval-gated CI and a rollback
in between. Timings are a guide.

## Before recording

1. The app is up at `$APP_URL` (the live deployment URL), with Grafana and Prometheus reachable.
2. In the GitHub repo: secret `DAGSHUB_TOKEN`, variable `APP_URL`. In the app's environment:
   `CC_DAMAGE_WEIGHTS=models:/crashcase-damage-seg@champion`, `CC_RETRAIN_ON_DRIFT=true`,
   `CC_GITHUB_TOKEN` (fine-grained, Contents: read & write on this repo).
3. `python training/registry.py status` shows v1 as champion.
4. Keep these tabs open: the app, Grafana's CrashCase dashboard, Prometheus `/alerts`,
   GitHub Actions, and the DagsHub model page.
5. Have a PR ready that swaps in a weaker model (see "Blocked PR" below). Its CI run should be
   red before you start.

## Script

**0:00 – 0:40 · Live prediction with explanations**
Open the app, start a new claim and upload two damage photos (any from
`datasets/cardd_yolo/images/test`). Open the result:
- the yellow shapes are the model's segmentation masks, the exact pixels it marked as damage
- each box has its confidence; the job card lists damage type, part, severity and cost range
- the Ops page shows which model version made the call (`crashcase-damage-seg v1`)

**0:40 – 1:20 · Observability**
Grafana, CrashCase dashboard: requests, p95 latency, error rate, mean model confidence, model
version, drift status (green **OK**). Prometheus `/alerts`: rules for drift, error rate,
latency and falling confidence, all inactive.

**1:20 – 2:00 · Eval-gated CI**
GitHub Actions on the prepared PR: unit tests ✅, data validation ✅, **model gate ❌**. Open the
job summary: the candidate scores below production on the fixed test split, so CI fails and the
deploy workflow (which needs CI to pass on main) never runs.

**2:00 – 2:50 · Data drift and the alert**
```bash
python scripts/simulate_drift.py --url $APP_URL
```
Explain while it runs: 20 normal claims, then 25 claims photographed in poor light (darker,
softer, noisier), the shift a real insurer sees in winter evenings. When it finishes:
- the script prints `status drift` and the drifted features (brightness, sharpness, confidence)
- Grafana: drift tile turns red **DRIFT**, mean confidence dips
- Prometheus `/alerts`: **DataDriftDetected** firing
- the app's Ops page links the Evidently report

**2:50 – 4:00 · Retraining trigger, challenger vs champion, promotion**
GitHub Actions: a **Retrain** run has started by itself (event `repository_dispatch:
drift-detected`). Walk through its steps, using a finished run if this one is still going
(about 30 min on a free runner):
1. fine-tune a challenger from the champion on CarDD plus a labelled batch of low-light photos
2. the same eval gate as CI: challenger vs champion on the fixed test split
3. **promote** (alias `champion` moves) or **reject** (champion unchanged)
4. verify the live app serves the new version and gets known test photos right

DagsHub model page: the new version with `role=champion` and `previous_champion=1`.
Back in the app, a new claim now says `crashcase-damage-seg v2`. No redeploy happened: the
worker follows the alias.

**4:00 – 4:40 · Rollback**
GitHub Actions, **Model rollback**, Run workflow (blank version = previous champion), or:
```bash
python training/registry.py rollback --reason "demo"
```
Within a minute new claims are served by v1 again, and the registry tags v2 `rolled_back`.
The retrain workflow does the same automatically if live verification fails after a promotion.

**4:40 – 5:00 · Wrap up**
Repo layout: `training/` (pipeline, gate, retrain, registry), `.github/workflows/` (CI with
gates, Retrain, Model rollback, Deploy), `monitoring/` (Prometheus rules, Grafana), DagsHub
(data and MLflow).

## Blocked PR

Make a branch whose model is worse than production, open a PR, and let CI fail:
```bash
git switch -c demo/weaker-model
# a quick 1-epoch model trained on a small sample is enough to be worse
python training/train.py   # with train.epochs: 1 and train.fraction: 0.1 in params.yaml
dvc commit -f train && dvc push
git commit -am "Try a cheaper model" && git push -u origin demo/weaker-model
```
Don't merge it. The red **model-gate** check is the point.
