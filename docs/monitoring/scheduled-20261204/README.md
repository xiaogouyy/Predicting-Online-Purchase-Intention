# G: scheduled F/G integration — 4 December 2026

F's scheduled monitor from merged PR #41 is connected to the root Compose stack.
This run verifies the complete chain: real API predictions → scheduled Evidently
check → PostgreSQL → Grafana alert → C's retraining deployment → new champion →
API reload → alert recovery. No monitoring verdict was inserted manually.

## Measured results

All three rounds used E's traffic simulator, 200 requests at 5 starts/second,
seed 42, and the same held-out test CSV. Each request scored one session. F
compared the newest 200 logged sessions with 9,764 training reference sessions.

| Phase | API successes | Mean client latency | Drifted features | Drift share | Native drift alert | Served model |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Normal | 200 / 200 | 59.062 ms | 3 / 17 | 17.65% | Normal | v1 |
| Synthetic drift | 200 / 200 | 57.267 ms | 11 / 17 | 64.71% | Firing | v1 → v2 after retraining |
| Normal recovery | 200 / 200 | 59.118 ms | 3 / 17 | 17.65% | Normal | v2 |

The dataset drift threshold was 30%. Every saved window records
`engine=evidently` (Evidently 0.7.23 / pandas 2.3.3) and
`data_source=scheduled-fg-validation`. Client mean latency is distinct from the
Prometheus histogram p95 and its two-minute request-rate window.

For this short verification only, the real Prefect schedule ran every 30 seconds
and capped each ten-minute lookback at the newest 200 sessions. A complete round
therefore replaces the preceding round's sessions in the next measured window.
The committed defaults remain every 5 minutes / ten-minute lookback / newest 500
sessions / minimum 100 / 60-minute retraining cooldown. The demo deployment is
paused after verification and the default monitor settings are restored.

| Scheduled window end (UTC) | Toronto time | Verdict | Metric row |
| --- | --- | --- | ---: |
| 2026-12-04 16:06:48.395753 | 11:06:48 | No drift | 5 |
| 2026-12-04 16:11:16.648493 | 11:11:16 | Drift | 14 |
| 2026-12-04 16:13:47.264478 | 11:13:47 | No drift | 19 |

See the exact [normal observations](normal-observed.json),
[drift observations](drift-observed.json), [recovery observations](recovery-observed.json)
and corresponding [normal](normal-summary.json), [drift](drift-summary.json),
[recovery](recovery-summary.json) traffic summaries. Those observations include
F's audit rows, retraining/cooldown decisions and all seven native alert states.
All six other alert rules were healthy and inactive in the captured observations.

## Normal traffic

The real API is scraped successfully and its champion is ready. The measured
normal window stays below the dataset drift threshold.

![Scheduled normal monitoring](normal-dashboard.jpg)

## Drift and automatic retraining

The scheduled check detects the synthetic shift. API availability remains healthy
while the measured feature-drift share crosses the threshold.

![Scheduled drift monitoring](drift-dashboard.jpg)

Grafana's provisioned rule reaches Firing after its 20-second pending period.

![Native drift alert firing](drift-alert.jpg)

F requested exactly one retraining run, `heavy-parakeet`, at
16:10:47 UTC; later drift checks recorded cooldown decisions. C's standard flow
ran with `quick=false` and `reason=drift`, from 16:11:00 to 16:12:22 UTC, and
finished **Completed**. It registered `purchase-intent-stacking` **version 2**
with alias `champion`; the reload task received HTTP 200 and the real API changed
from v1 to v2. See [Prefect / registry / API confirmation](retraining-completed.json).
This proves the trigger, training, registration and reload wiring; retraining uses
the project's existing labelled training split and does not claim to learn labels
from the synthetic drift traffic or improve measured live accuracy.

## Recovery

After another normal round, F writes a no-drift window and Grafana automatically
returns to Normal. The API keeps serving the newly registered v2.

![Normal recovery after automatic reload](recovery-dashboard.jpg)

The dashboard reads the actual Evidently window and sample count. Observed
purchase labels are unavailable, so accuracy/F1 remain NULL and the performance
panel correctly says “Awaiting ground truth”. Original Revenue labels are not
reused for modified synthetic sessions.

![Persisted window and honest ground-truth state](recovery-window.jpg)

Screenshots preserve the browser's normal 1280 × 720 viewport. Dashboard metrics
use the fixed evidence time range; the alert-state panel always shows live state.

## Reproduce and validate

Follow [the scheduled verification commands](../../../monitoring/README.md#verify-the-scheduled-fg-pipeline).
The observer sends traffic and reads F's results; it never writes verdicts.
Use a fresh demonstration stack or inspect the existing cooldown before requesting
another automatic training round. [Verification metadata](verification.json)
records source/configuration hashes and the observed Prefect deployments.

- Full local standard suite: 247 passed; 6 integration skips with URLs unset.
- Ruff and `git diff --check`: passed.
- Real-service observability suite: **2 passed in 35.16s**, verifying the scrape target, both data sources,
  all 17 saved panel queries, and Normal → Firing → Normal from API traffic and F's
  computed windows, including cooldown. Only this separate CI-style test replaces
  the retraining callback with a spy; the scheduled evidence above used real C training.
- F's implementation and authorship are preserved; G supplies Compose wiring,
  dependency compatibility, dashboards, alerts, verification and evidence.
