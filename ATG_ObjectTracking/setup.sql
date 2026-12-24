-- Optional PostgreSQL schema setup for ATG_ObjectTracking (Sightline / odt edition)
-- Automatically managed at runtime by SQLAlchemy 2.0 (db.init_db()).
-- Run manually only if you prefer pre-provisioning tables in PostgreSQL.

CREATE TABLE IF NOT EXISTS detection_sessions (
    id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(255) NOT NULL DEFAULT 'Untitled Session',
    source_type VARCHAR(64) NOT NULL DEFAULT 'video',
    source_name VARCHAR(512) NOT NULL DEFAULT '',
    model_name VARCHAR(128) NOT NULL DEFAULT 'yolo11n.pt',
    task_type VARCHAR(32) NOT NULL DEFAULT 'detect',
    tracker_type VARCHAR(32) NOT NULL DEFAULT 'bytetrack',
    status VARCHAR(32) NOT NULL DEFAULT 'created',
    conf_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.35,
    iou_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.45,
    imgsz INTEGER NOT NULL DEFAULT 416,
    frame_width INTEGER NOT NULL DEFAULT 0,
    frame_height INTEGER NOT NULL DEFAULT 0,
    fps DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_frames INTEGER NOT NULL DEFAULT 0,
    processed_frames INTEGER NOT NULL DEFAULT 0,
    unique_tracks INTEGER NOT NULL DEFAULT 0,
    total_detections INTEGER NOT NULL DEFAULT 0,
    avg_processing_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pixels_per_meter DOUBLE PRECISION NOT NULL DEFAULT 18.0,
    video_path TEXT,
    heatmap_path TEXT,
    summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS analytics_events (
    id BIGSERIAL PRIMARY KEY,
    session_id VARCHAR(64) REFERENCES detection_sessions(id) ON DELETE CASCADE,
    event_type VARCHAR(64) NOT NULL,
    severity VARCHAR(32) NOT NULL DEFAULT 'info',
    track_id INTEGER,
    class_name VARCHAR(128),
    zone_name VARCHAR(128),
    direction VARCHAR(32),
    message TEXT NOT NULL DEFAULT '',
    frame_index INTEGER NOT NULL DEFAULT 0,
    timestamp_sec DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_analytics_events_session_id ON analytics_events(session_id);
CREATE INDEX IF NOT EXISTS ix_analytics_events_event_type ON analytics_events(event_type);

CREATE TABLE IF NOT EXISTS model_configs (
    id SERIAL PRIMARY KEY,
    name VARCHAR(128) UNIQUE NOT NULL,
    model_file VARCHAR(128) NOT NULL,
    task_type VARCHAR(32) NOT NULL DEFAULT 'detect',
    tracker_type VARCHAR(32) NOT NULL DEFAULT 'bytetrack',
    imgsz INTEGER NOT NULL DEFAULT 416,
    conf_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.35,
    iou_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.45,
    class_filter_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    pixels_per_meter DOUBLE PRECISION NOT NULL DEFAULT 18.0,
    is_default BOOLEAN NOT NULL DEFAULT FALSE,
    last_benchmark_ms DOUBLE PRECISION,
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS zone_presets (
    id SERIAL PRIMARY KEY,
    name VARCHAR(128) UNIQUE NOT NULL,
    preset_type VARCHAR(32) NOT NULL DEFAULT 'polygon',
    geometry_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    color VARCHAR(16) NOT NULL DEFAULT '#38bdf8',
    alert_threshold INTEGER NOT NULL DEFAULT 0,
    dwell_alert_sec DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    direction_labels_json JSONB NOT NULL DEFAULT '{"in": "IN", "out": "OUT"}'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
