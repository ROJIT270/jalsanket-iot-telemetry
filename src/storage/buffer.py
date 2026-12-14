"""
SQLite Store-and-Forward Telemetry Buffer (Write-Ahead Logging).

Implements the edge resilience layer designed in Assessment Task 2 (Section 7):
- Write-before-publish guarantee: SQLite is the local source of truth.
- Chronological batched replay preserving original Unix epoch-ms timestamps.
- Bounded buffer capacity with a 3-tier eviction policy:
    Tier 1: Oldest already-synced rows (sync_status = 1)
    Tier 2: Oldest pending non-alarm rows (sync_status = 0, is_alarm = 0)
    Tier 3: Oldest pending alarm rows (sync_status = 0, is_alarm = 1)
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("jalsanket.buffer")


class TelemetryBuffer:
    """Thread-safe SQLite WAL buffer supporting multiple simulated ESP32-S3 nodes."""

    def __init__(
        self,
        db_path: str | Path = "data/jalsanket_buffer.db",
        schema_path: str | Path = "sql/schema.sql",
        max_rows: int = 10_000,
    ) -> None:
        self.db_path = Path(db_path)
        self.schema_path = Path(schema_path)
        self.max_rows = max_rows
        self.eviction_count = 0
        self._lock = threading.Lock()

        # Ensure the database folder exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Open SQLite connection with generous busy timeout for concurrent node threads
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Apply DDL from sql/schema.sql and confirm WAL journal mode is active."""
        ddl = self.schema_path.read_text(encoding="utf-8")
        with self._lock:
            self._conn.executescript(ddl)
            mode = self._conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self._conn.commit()
        logger.info(
            "SQLite buffer initialised | path=%s | journal_mode=%s | max_rows=%d",
            self.db_path,
            mode.upper(),
            self.max_rows,
        )

    def insert_reading(
        self,
        device_id: str,
        ts_epoch_ms: int,
        values: dict[str, Any],
        is_alarm: bool = False,
    ) -> int | None:
        """
        Persist a single telemetry record BEFORE any network publish attempt.

        Returns the inserted row ID, or None if (device_id, ts_epoch_ms) already exists.
        """
        now_ms = int(time.time() * 1000)
        payload_json = json.dumps(values, separators=(",", ":"))

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO telemetry_buffer
                    (device_id, ts_epoch_ms, payload_json, is_alarm, sync_status, retry_count, created_at)
                VALUES (?, ?, ?, ?, 0, 0, ?)
                """,
                (device_id, ts_epoch_ms, payload_json, int(is_alarm), now_ms),
            )
            row_id = cur.lastrowid if cur.rowcount > 0 else None
            self._enforce_capacity_locked()
            self._conn.commit()

        return row_id

    def _enforce_capacity_locked(self) -> None:
        """
        Enforce max_rows cap using the 3-tier eviction policy (caller must hold self._lock).
        Logs every eviction event clearly for resilience auditing.
        """
        total = self._conn.execute(
            "SELECT COUNT(*) FROM telemetry_buffer"
        ).fetchone()[0]
        excess = total - self.max_rows
        if excess <= 0:
            return

        tiers = [
            ("TIER1_SYNCED", "sync_status = 1"),
            ("TIER2_PENDING_NON_ALARM", "sync_status = 0 AND is_alarm = 0"),
            ("TIER3_PENDING_ALARM", "sync_status = 0 AND is_alarm = 1"),
        ]

        for tier_name, where_clause in tiers:
            if excess <= 0:
                break
            cur = self._conn.execute(
                f"""
                DELETE FROM telemetry_buffer
                WHERE id IN (
                    SELECT id FROM telemetry_buffer
                    WHERE {where_clause}
                    ORDER BY ts_epoch_ms ASC, id ASC
                    LIMIT ?
                )
                """,
                (excess,),
            )
            deleted = cur.rowcount
            if deleted > 0:
                self.eviction_count += deleted
                excess -= deleted
                logger.warning(
                    "[BUFFER EVICTION] policy=%s | evicted=%d | total_evictions=%d | cap=%d",
                    tier_name,
                    deleted,
                    self.eviction_count,
                    self.max_rows,
                )

    def fetch_pending_batch(
        self, device_id: str, batch_size: int = 25
    ) -> list[dict[str, Any]]:
        """
        Fetch up to `batch_size` unsynced rows for a device in strict chronological order
        (oldest acquisition timestamp first) so historical gaps backfill accurately.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, ts_epoch_ms, payload_json, retry_count
                FROM telemetry_buffer
                WHERE device_id = ? AND sync_status = 0
                ORDER BY ts_epoch_ms ASC, id ASC
                LIMIT ?
                """,
                (device_id, batch_size),
            ).fetchall()

        return [
            {
                "id": row["id"],
                "ts": row["ts_epoch_ms"],
                "values": json.loads(row["payload_json"]),
                "retry_count": row["retry_count"],
            }
            for row in rows
        ]

    def mark_synced(self, row_ids: list[int]) -> int:
        """Mark rows as synced (sync_status = 1) ONLY after MQTT QoS 1 PUBACK confirmation."""
        if not row_ids:
            return 0
        placeholders = ",".join("?" for _ in row_ids)
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE telemetry_buffer SET sync_status = 1 WHERE id IN ({placeholders})",
                row_ids,
            )
            self._conn.commit()
            return cur.rowcount

    def increment_retry(self, row_ids: list[int]) -> None:
        """Increment retry_count for rows whose batch publish failed or timed out."""
        if not row_ids:
            return
        placeholders = ",".join("?" for _ in row_ids)
        with self._lock:
            self._conn.execute(
                f"UPDATE telemetry_buffer SET retry_count = retry_count + 1 WHERE id IN ({placeholders})",
                row_ids,
            )
            self._conn.commit()

    def get_pending_count(self, device_id: str | None = None) -> int:
        """Return current unsynced buffer depth (per device or fleet-wide)."""
        with self._lock:
            if device_id:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM telemetry_buffer WHERE device_id = ? AND sync_status = 0",
                    (device_id,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM telemetry_buffer WHERE sync_status = 0"
                ).fetchone()
        return int(row[0])

    def get_stats(self, device_id: str | None = None) -> dict[str, int]:
        """Return total, pending, synced, and eviction counters for status display and benchmarks."""
        with self._lock:
            if device_id:
                total = self._conn.execute(
                    "SELECT COUNT(*) FROM telemetry_buffer WHERE device_id = ?",
                    (device_id,),
                ).fetchone()[0]
                pending = self._conn.execute(
                    "SELECT COUNT(*) FROM telemetry_buffer WHERE device_id = ? AND sync_status = 0",
                    (device_id,),
                ).fetchone()[0]
            else:
                total = self._conn.execute(
                    "SELECT COUNT(*) FROM telemetry_buffer"
                ).fetchone()[0]
                pending = self._conn.execute(
                    "SELECT COUNT(*) FROM telemetry_buffer WHERE sync_status = 0"
                ).fetchone()[0]

        return {
            "total": int(total),
            "pending": int(pending),
            "synced": int(total - pending),
            "evictions": self.eviction_count,
        }

    def close(self) -> None:
        """Safely close the SQLite connection."""
        with self._lock:
            self._conn.close()
