-- Component G's read contract for component F's Evidently window results.
-- F writes one row per completed monitoring window; G never manufactures live metrics.
CREATE TABLE IF NOT EXISTS monitoring_metrics (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    dataset_drift BOOLEAN NOT NULL,
    drift_share DOUBLE PRECISION NOT NULL CHECK (drift_share BETWEEN 0 AND 1),
    drift_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.3 CHECK (drift_threshold BETWEEN 0 AND 1),
    sample_count INTEGER NOT NULL CHECK (sample_count > 0),
    n_reference INTEGER CHECK (n_reference > 0),
    n_drifted INTEGER CHECK (n_drifted BETWEEN 0 AND 17),
    engine TEXT NOT NULL DEFAULT 'evidently',
    accuracy DOUBLE PRECISION CHECK (accuracy BETWEEN 0 AND 1),
    f1 DOUBLE PRECISION CHECK (f1 BETWEEN 0 AND 1),
    model_version TEXT,
    data_source TEXT NOT NULL DEFAULT 'live',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (window_end >= window_start)
);
CREATE INDEX IF NOT EXISTS monitoring_metrics_window_end_idx
    ON monitoring_metrics (window_end DESC, id DESC);
