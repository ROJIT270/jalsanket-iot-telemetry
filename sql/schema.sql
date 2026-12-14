-- =============================================================================
-- JalSanket Edge Node Local Store-and-Forward Buffer Schema (SQLite WAL Mode)
-- ITS67404 Internet of Things - Assessment Task 3
-- =============================================================================

PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;

CREATE TABLE IF NOT EXISTS telemetry_buffer (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id    TEXT    NOT NULL,                 -- Unique virtual ESP32-S3 node ID
    ts_epoch_ms  INTEGER NOT NULL,                 -- Original acquisition timestamp (Unix ms)
    payload_json TEXT    NOT NULL,                 -- Serialised telemetry values JSON
    is_alarm     INTEGER NOT NULL DEFAULT 0,       -- 1 if reading breached any alarm threshold
    sync_status  INTEGER NOT NULL DEFAULT 0,       -- 0 = pending, 1 = confirmed synced (QoS 1 PUBACK)
    retry_count  INTEGER NOT NULL DEFAULT 0,       -- Failed publish attempts for this record
    created_at   INTEGER NOT NULL,                 -- Local SQLite write timestamp (Unix ms)
    UNIQUE(device_id, ts_epoch_ms)                 -- Prevents duplicate ingestion for same node+timestamp
);

-- Fast chronological lookup of unsynced rows per node during reconnection replay
CREATE INDEX IF NOT EXISTS idx_pending
    ON telemetry_buffer(device_id, sync_status, ts_epoch_ms);

-- Fast lookup for 3-tier capacity eviction
CREATE INDEX IF NOT EXISTS idx_eviction
    ON telemetry_buffer(sync_status, is_alarm, ts_epoch_ms);
