"""Build the versioned Grafana dashboard and alert rules. No credentials are written.

Run from any directory: python monitoring/generate_config.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DASHBOARD_UID = "purchase-intent-operations"
PROM = {"type": "prometheus", "uid": "purchase-prometheus"}
POSTGRES = {"type": "postgres", "uid": "purchase-postgres"}
PREDICT = 'job="purchase-api",handler="/predict"'
REQUEST_RATE = f"sum(rate(http_requests_total{{{PREDICT}}}[2m])) or vector(0)"
ERROR_RATE = (
    f'(sum(rate(http_requests_total{{{PREDICT},status=~"5..|5xx"}}[2m])) or vector(0))'
    f" / clamp_min(({REQUEST_RATE}), 0.001)"
)
P95 = (
    "histogram_quantile(0.95, sum by (le) "
    f"(rate(http_request_duration_seconds_bucket{{{PREDICT}}}[2m])))"
)
LATEST_DRIFT = (
    "SELECT COALESCE((SELECT dataset_drift::int::double precision FROM monitoring_metrics "
    "ORDER BY window_end DESC, id DESC LIMIT 1), 0) AS value"
)
MONITOR_AGE = (
    "SELECT COALESCE(EXTRACT(EPOCH FROM (NOW() - MAX(window_end))), 1e9)"
    "::double precision AS value FROM monitoring_metrics"
)


def target(query, datasource=PROM, instant=False):
    if datasource == PROM:
        return {"refId": "A", "expr": query, "instant": instant, "range": not instant}
    return {"refId": "A", "rawSql": query, "format": "table" if instant else "time_series", "rawQuery": True}


def panel(identifier, title, kind, query, grid, unit="short", datasource=PROM, description=""):
    return {
        "id": identifier, "title": title, "type": kind, "description": description,
        "datasource": datasource, "gridPos": dict(zip(("x", "y", "w", "h"), grid)),
        "targets": [target(query, datasource, instant=kind in ("stat", "table"))],
        "fieldConfig": {"defaults": {"unit": unit, "noValue": "No data", "color": {"mode": "palette-classic"},
                                      "thresholds": {"mode": "absolute", "steps": [{"color": "green", "value": None}]}},
                        "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                    "tooltip": {"mode": "multi", "sort": "none"}} if kind == "timeseries" else
                   {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "colorMode": "value", "graphMode": "none", "textMode": "auto"},
    }


def mapped(stat, zero, one):
    stat["fieldConfig"]["defaults"]["mappings"] = [{"type": "value", "options": {
        "0": {"text": zero[0], "color": zero[1]}, "1": {"text": one[0], "color": one[1]}}}]
    return stat


def dashboard():
    panels = [
        mapped(panel(1, "API scrape", "stat", 'min(up{job="purchase-api"})', (0, 0, 4, 4)),
               ("DOWN", "red"), ("UP", "green")),
        mapped(panel(2, "Champion model", "stat", 'min(purchase_model_loaded{job="purchase-api"})', (4, 0, 4, 4)),
               ("NOT LOADED", "red"), ("READY", "green")),
        panel(3, "Prediction requests / sec", "stat", REQUEST_RATE, (8, 0, 4, 4), "reqps"),
        panel(4, "Prediction server error rate", "stat", ERROR_RATE, (12, 0, 4, 4), "percentunit"),
        panel(5, "Prediction latency · p95", "stat", P95, (16, 0, 4, 4), "s"),
        mapped(panel(6, "Latest data drift", "stat",
                     "SELECT dataset_drift::int AS value FROM monitoring_metrics WHERE $__timeFilter(window_end) "
                     "ORDER BY window_end DESC, id DESC LIMIT 1",
                     (20, 0, 4, 4), datasource=POSTGRES,
                     description="Latest F verdict in the selected time range. No rows means unknown, not no drift."),
               ("NO DRIFT", "green"), ("DRIFT", "red")),
        panel(7, "API request rate by status", "timeseries",
              f"sum by (status) (rate(http_requests_total{{{PREDICT}}}[2m]))", (0, 4, 12, 6), "reqps"),
        panel(8, "Prediction latency · p50 / p95", "timeseries", P95, (12, 4, 12, 6), "s"),
        panel(9, "Evidently · share of drifted features", "timeseries",
              'SELECT window_end AS "time", drift_share, drift_threshold FROM monitoring_metrics '
              'WHERE $__timeFilter(window_end) ORDER BY window_end, id',
              (0, 10, 12, 7), "percentunit", POSTGRES),
        panel(10, "Mean predicted purchase probability", "timeseries",
              'sum(rate(purchase_prediction_probability_sum{job="purchase-api"}[2m])) / '
              'sum(rate(purchase_prediction_probability_count{job="purchase-api"}[2m]))',
              (12, 10, 12, 7), "percentunit", description="Prediction distribution; this is not model accuracy."),
        panel(11, "Sessions scored by predicted class", "timeseries",
              'sum by (predicted_label) (rate(purchase_predictions_total{job="purchase-api"}[2m]))',
              (0, 17, 12, 6), "ops"),
        panel(12, "Prediction failures by reason", "timeseries",
              'sum by (reason) (rate(purchase_predict_errors_total{job="purchase-api"}[2m]))',
              (12, 17, 12, 6), "ops"),
        panel(13, "Latest monitoring window · source and engine", "table",
              'SELECT window_start, window_end, sample_count, n_drifted, drift_share, drift_threshold, '
              'dataset_drift, engine, model_version, data_source FROM monitoring_metrics WHERE $__timeFilter(window_end) '
              'ORDER BY window_end DESC, id DESC LIMIT 1', (0, 23, 24, 4), datasource=POSTGRES),
        panel(14, "Model performance · labelled windows only", "timeseries",
              'SELECT window_end AS "time", accuracy, f1 FROM monitoring_metrics '
              'WHERE $__timeFilter(window_end) AND (accuracy IS NOT NULL OR f1 IS NOT NULL) ORDER BY window_end, id',
              (0, 27, 12, 6), "percentunit", POSTGRES,
              description="Only measured ground-truth metrics from F. Synthetic drift labels are invalid and must remain NULL."),
        panel(15, "Age of latest monitoring window", "stat",
              'SELECT EXTRACT(EPOCH FROM (NOW() - MAX(window_end)))::double precision AS value FROM monitoring_metrics '
              'WHERE $__timeFilter(window_end)',
              (12, 27, 6, 6), "s", POSTGRES,
              description="Alerts after 10 minutes without a completed monitoring window."),
        panel(16, "Sessions in latest monitoring window", "stat",
              'SELECT sample_count FROM monitoring_metrics WHERE $__timeFilter(window_end) '
              'ORDER BY window_end DESC, id DESC LIMIT 1',
              (18, 27, 6, 6), datasource=POSTGRES),
    ]
    panels[5]["fieldConfig"]["defaults"]["noValue"] = "AWAITING MONITOR"
    panels[6]["targets"][0]["legendFormat"] = "{{status}}"
    panels[7]["targets"][0]["legendFormat"] = "p95"
    panels[7]["targets"].append({**target(P95.replace("0.95", "0.50")), "refId": "B", "legendFormat": "p50"})
    panels[8]["fieldConfig"]["defaults"]["custom"] = {"showPoints": "always", "lineInterpolation": "stepAfter"}
    panels[9]["targets"][0]["legendFormat"] = "Mean probability"
    panels[10]["targets"][0]["legendFormat"] = "{{predicted_label}}"
    panels[11]["targets"][0]["legendFormat"] = "{{reason}}"
    panels[12]["options"] = {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}}
    panels[13]["fieldConfig"]["defaults"]["noValue"] = "Awaiting ground truth"
    panels[14]["fieldConfig"]["defaults"]["noValue"] = "AWAITING MONITOR"
    for index, limit in [(3, 0.05), (4, 1), (14, 600)]:
        panels[index]["fieldConfig"]["defaults"]["color"] = {"mode": "thresholds"}
        panels[index]["fieldConfig"]["defaults"]["thresholds"]["steps"].append({"color": "red", "value": limit})
    panels.append({"id": 17, "title": "Grafana alert states · live", "type": "alertlist",
                   "gridPos": {"x": 0, "y": 33, "w": 24, "h": 7},
                   "options": {"dashboardAlerts": True, "maxItems": 20, "sortOrder": 1,
                               "stateFilter": {"firing": True, "pending": True, "normal": True,
                                               "noData": True, "error": True}}})
    return {"uid": DASHBOARD_UID, "title": "Purchase intent · Operations", "schemaVersion": 39,
            "version": 1, "editable": False, "tags": ["INSY684", "observability", "component-G"],
            "timezone": "browser", "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
            "annotations": {"list": []}, "templating": {"list": []}, "panels": panels,
            "links": [{"title": "Alert rules", "url": "/alerting/list", "type": "link", "targetBlank": False}]}


def alert(uid, title, query, datasource, comparison, limit, duration, panel_id, description, no_data="OK"):
    return {
        "uid": uid, "title": title, "condition": "C", "for": duration,
        "noDataState": no_data, "execErrState": "Alerting", "isPaused": False,
        "dashboardUid": DASHBOARD_UID, "panelId": panel_id,
        "labels": {"component": "G", "severity": "warning"},
        "annotations": {"summary": title, "description": description,
                        "__dashboardUid__": DASHBOARD_UID, "__panelId__": str(panel_id)},
        "data": [
            {"refId": "A", "relativeTimeRange": {"from": 180, "to": 0},
             "datasourceUid": datasource["uid"],
             "model": {**target(query, datasource, instant=True), "datasource": datasource,
                       "intervalMs": 1000, "maxDataPoints": 43200}},
            {"refId": "B", "relativeTimeRange": {"from": 0, "to": 0}, "datasourceUid": "__expr__",
             "model": {"refId": "B", "type": "reduce", "expression": "A", "reducer": "last",
                       "datasource": {"type": "__expr__", "uid": "__expr__"}, "settings": {"mode": "dropNN"}}},
            {"refId": "C", "relativeTimeRange": {"from": 0, "to": 0}, "datasourceUid": "__expr__",
             "model": {"refId": "C", "type": "threshold", "expression": "B",
                       "datasource": {"type": "__expr__", "uid": "__expr__"},
                       "conditions": [{"type": "query", "query": {"params": ["C"]},
                                       "reducer": {"type": "last", "params": []}, "operator": {"type": "and"},
                                       "evaluator": {"type": comparison, "params": [limit]}}]}},
        ],
    }


def alerts():
    enough_requests = f"(sum(increase(http_requests_total{{{PREDICT}}}[2m])) >= bool 10)"
    rules = [
        alert("purchase-api-down", "Prediction API unavailable",
              'min(up{job="purchase-api"}) or vector(0)', PROM, "lt", 1, "30s", 1,
              "Prometheus cannot scrape the API. Check api health, networking and /metrics.", "Alerting"),
        alert("purchase-model-missing", "Champion model not loaded",
              'min(purchase_model_loaded{job="purchase-api"})', PROM, "lt", 1, "1m", 2,
              "The API cannot score sessions. Check the trainer, MLflow registry and champion alias.", "Alerting"),
        alert("purchase-error-rate", "Prediction server error rate above 5%",
              f"({ERROR_RATE}) * on() {enough_requests}", PROM, "gt", 0.05, "1m", 4,
              "More than 5% of /predict calls fail with 5xx, with at least 10 calls in 2 minutes."),
        alert("purchase-latency", "Prediction p95 latency above 1 second",
              P95, PROM, "gt", 1, "1m", 5, "Check model inference time and database write latency."),
        alert("purchase-db-writes", "Prediction logging failed",
              'sum(increase(purchase_prediction_db_write_errors_total{job="purchase-api"}[2m]))',
              PROM, "gt", 0, "0s", 12,
              "Predictions were served but could not be logged. Monitoring may miss these sessions."),
        alert("purchase-data-drift", "Data drift detected", LATEST_DRIFT, POSTGRES, "gt", 0.5, "20s", 6,
              "F's latest persisted result reports drift. Inspect drift_share and the reference/current windows."),
        alert("purchase-monitor-stale", "Monitoring window missing or stale", MONITOR_AGE, POSTGRES,
              "gt", 600, "1m", 15,
              "No monitoring result within 10 minutes. Check F's scheduled flow and PostgreSQL writes.", "Alerting"),
    ]
    return {"apiVersion": 1, "groups": [{"orgId": 1, "name": "purchase-intent-health",
                                          "folder": "Purchase intent", "interval": "10s", "rules": rules}]}


if __name__ == "__main__":
    outputs = {ROOT / "grafana/dashboards/purchase-intent.json": dashboard(),
               ROOT / "grafana/provisioning/alerting/alerts.json": alerts()}
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, indent=2) + "\n")
        print(path.relative_to(ROOT))
