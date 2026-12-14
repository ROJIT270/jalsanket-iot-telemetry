"""
Resilient ThingsBoard MQTT/TLS Client (Port 8883, QoS 1, Batched Replay).

Implements Assessment Task 2 (Section 6 & 7) and Assessment Task 3 (Part B):
- Server-authenticated TLS 1.2+ on port 8883 using certifi CA bundle.
- Write-before-publish integration with TelemetryBuffer (SQLite WAL).
- Explicit client-stamped batch JSON payloads (Unix epoch milliseconds).
- Confirmed QoS 1 delivery (wait_for_publish -> mark_synced only on PUBACK).
- Exponential reconnect backoff (1s -> 60s cap + random jitter) justified
  against SIM7600E-H LTE modem wake-up energy costs.
- Clear distinction between authentication failure (halt retries, keep buffering)
  and transient network outage (backoff + replay).
"""

from __future__ import annotations

import json
import logging
import random
import ssl
import threading
import time
from typing import Any

import certifi
import paho.mqtt.client as mqtt

from src.storage.buffer import TelemetryBuffer

logger = logging.getLogger("jalsanket.mqtt")

TELEMETRY_TOPIC = "v1/devices/me/telemetry"


class ResilientMQTTNodeClient:
    """Per-node resilient MQTT/TLS transport coupled to the local SQLite buffer."""

    BACKOFF_MIN_S = 1.0
    BACKOFF_MAX_S = 60.0

    def __init__(
        self,
        device_id: str,
        host: str,
        port: int,
        access_token: str,
        buffer: TelemetryBuffer,
        batch_size: int = 10,
        batch_pace_s: float = 0.4,
        publish_timeout_s: float = 8.0,
    ) -> None:
        self.device_id = device_id
        self.host = host
        self.port = port
        self.access_token = access_token
        self.buffer = buffer
        self.batch_size = batch_size
        self.batch_pace_s = batch_pace_s
        self.publish_timeout_s = publish_timeout_s

        # Runtime state flags
        self.state = "INIT"
        self.connected = False
        self.auth_failed = False
        self.simulated_outage = False

        # Exponential backoff state
        self._backoff_k = 0
        self._next_reconnect_at = 0.0
        self._connect_event = threading.Event()
        self._lock = threading.Lock()
        self._loop_running = False

        # Telemetry & benchmark metrics
        self.total_flushed = 0
        self.latencies_ms: list[float] = []

        self._client = self._build_client(self.access_token)

    def _build_client(self, token: str) -> mqtt.Client:
        """Create a fresh Paho MQTT v2 client configured for TLS 1.2+ on port 8883."""
        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"{self.device_id}-{random.randint(1000, 9999)}",
            protocol=mqtt.MQTTv311,
        )
        client.username_pw_set(username=token, password=None)
        client.tls_set(
            ca_certs=certifi.where(),
            tls_version=ssl.PROTOCOL_TLS_CLIENT,
        )
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        return client

    def _stop_loop_safe(self) -> None:
        """Safely disconnect and stop the Paho network loop if running."""
        if self._loop_running:
            try:
                self._client.disconnect()
            except Exception:
                pass
            try:
                self._client.loop_stop()
            except Exception:
                pass
            self._loop_running = False
        self.connected = False

    def _set_state(self, new_state: str, detail: str = "") -> None:
        """Log every state transition clearly for demonstration and console audit logs."""
        if new_state != self.state:
            old = self.state
            self.state = new_state
            suffix = f" | {detail}" if detail else ""
            logger.info(
                "[%s] STATE TRANSITION: %s -> %s%s",
                self.device_id,
                old,
                new_state,
                suffix,
            )

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any,
    ) -> None:
        """Handle CONNACK and separate authentication failures from network errors."""
        rc_str = str(reason_code)
        rc_val = getattr(reason_code, "value", reason_code)

        if rc_val == 0:
            self.connected = True
            self.auth_failed = False
            self._backoff_k = 0
            self._set_state("ONLINE", f"TLS connected to {self.host}:{self.port}")
        elif rc_val in (4, 5, 134, 135) or "Not authorized" in rc_str or "Bad user" in rc_str:
            self.connected = False
            self.auth_failed = True
            self._set_state(
                "AUTH_FAULT",
                f"CONNACK refused ({rc_str}) — halting reconnect retries; continuing local SQLite buffering",
            )
            logger.error(
                "[%s] [AUTH_FAILURE] Invalid ThingsBoard access token (reason=%s). Manual intervention required.",
                self.device_id,
                rc_str,
            )
        else:
            self.connected = False
            self._schedule_backoff(f"CONNACK network/broker error ({rc_str})")

        self._connect_event.set()

    def _on_disconnect(
        self,
        client: mqtt.Client,
        userdata: Any,
        disconnect_flags: Any,
        reason_code: Any,
        properties: Any,
    ) -> None:
        """Handle clean or unexpected socket disconnects."""
        was_connected = self.connected
        self.connected = False
        if self.simulated_outage:
            self._set_state("OFFLINE_OUTAGE", "Simulated cellular backhaul loss active")
        elif self.auth_failed:
            return
        elif was_connected:
            self._schedule_backoff(f"Unexpected disconnect (reason={reason_code})")

    def _schedule_backoff(self, reason: str) -> None:
        """Compute exponential reconnect delay: min(60s, 2^k) + random(0..1s) jitter."""
        base_delay = min(self.BACKOFF_MAX_S, self.BACKOFF_MIN_S * (2 ** self._backoff_k))
        jitter = random.uniform(0.0, 1.0)
        delay = base_delay + jitter
        self._backoff_k += 1
        self._next_reconnect_at = time.time() + delay
        self._set_state(
            "OFFLINE_BACKOFF",
            f"[NETWORK_FAILURE] {reason} | retry in {delay:.1f}s (k={self._backoff_k})",
        )

    def start(self) -> None:
        """Initiate the first TLS connection (connect BEFORE loop_start to avoid race)."""
        self.attempt_connect()

    def stop(self) -> None:
        """Cleanly disconnect and stop the background MQTT loop."""
        with self._lock:
            self._stop_loop_safe()

    def attempt_connect(self) -> bool:
        """Attempt TLS connection if not in simulated outage or auth fault."""
        with self._lock:
            if self.simulated_outage or self.auth_failed or self.connected:
                return self.connected

            now = time.time()
            if now < self._next_reconnect_at:
                return False

            self._stop_loop_safe()
            self._connect_event.clear()
            self._set_state("RECONNECTING", f"Dialing {self.host}:{self.port} (TLS)")

            try:
                self._client.connect(self.host, self.port, keepalive=30)
                self._client.loop_start()
                self._loop_running = True
            except OSError as exc:
                self._stop_loop_safe()
                self._schedule_backoff(f"Socket/TLS error: {exc}")
                return False

        if not self._connect_event.wait(timeout=8.0):
            with self._lock:
                self._stop_loop_safe()
                self._schedule_backoff("TLS/CONNACK handshake timed out")
            return False

        if self.auth_failed:
            with self._lock:
                self._stop_loop_safe()

        return self.connected

    def set_simulated_outage(self, active: bool) -> None:
        """Simulate a cellular backhaul outage (or restore connectivity cleanly)."""
        with self._lock:
            self.simulated_outage = active
            if active:
                self._set_state(
                    "OFFLINE_OUTAGE",
                    "Cellular outage injected — disconnecting MQTT, continuing SQLite buffering",
                )
                self._stop_loop_safe()
            else:
                logger.info(
                    "[%s] Cellular connectivity restored — resetting backoff & initiating replay",
                    self.device_id,
                )
                self._backoff_k = 0
                self._next_reconnect_at = 0.0

        if not active:
            self.attempt_connect()

    def inject_bad_token(self) -> None:
        """Demonstrate authentication-failure handling vs network-failure handling."""
        with self._lock:
            self.auth_failed = False
            self._stop_loop_safe()
            self._client = self._build_client("INVALID_DEMO_TOKEN_0000")
            self._backoff_k = 0
            self._next_reconnect_at = 0.0
        self.attempt_connect()

    def restore_valid_token(self) -> None:
        """Restore valid Access Token after an auth-failure test."""
        with self._lock:
            self.auth_failed = False
            self._stop_loop_safe()
            self._client = self._build_client(self.access_token)
            self._backoff_k = 0
            self._next_reconnect_at = 0.0
        self.attempt_connect()

    def drain_buffer(self) -> int:
        """
        Replay pending SQLite rows in strict chronological order using ThingsBoard's
        timestamped batch array format (QoS 1). Marks rows synced ONLY after PUBACK.
        """
        if self.simulated_outage or self.auth_failed:
            return 0

        if not self.connected:
            if not self.attempt_connect():
                return 0

        flushed_this_call = 0
        pending_before = self.buffer.get_pending_count(self.device_id)
        if pending_before > 1:
            self._set_state(
                "FLUSHING",
                f"Replaying {pending_before} buffered rows in batches of {self.batch_size}",
            )

        while self.connected and not self.simulated_outage:
            batch = self.buffer.fetch_pending_batch(self.device_id, self.batch_size)
            if not batch:
                break

            row_ids = [item["id"] for item in batch]
            # Explicit client-stamped batch payload (Unix epoch milliseconds preserved!)
            tb_payload = [{"ts": item["ts"], "values": item["values"]} for item in batch]

            t_send = time.time()
            try:
                info = self._client.publish(
                    TELEMETRY_TOPIC,
                    json.dumps(tb_payload, separators=(",", ":")),
                    qos=1,
                )
                info.wait_for_publish(timeout=self.publish_timeout_s)
            except Exception as exc:
                self.buffer.increment_retry(row_ids)
                with self._lock:
                    self._stop_loop_safe()
                self._schedule_backoff(f"Publish exception: {exc}")
                break

            if info.is_published():
                puback_ms = time.time() * 1000.0
                if len(batch) == 1:
                    self.latencies_ms.append(puback_ms - batch[0]["ts"])

                self.buffer.mark_synced(row_ids)
                flushed_this_call += len(row_ids)
                self.total_flushed += len(row_ids)

                remaining = self.buffer.get_pending_count(self.device_id)
                if pending_before > 1 or len(row_ids) > 1:
                    elapsed_ms = (time.time() - t_send) * 1000.0
                    logger.info(
                        "[%s] [BATCH FLUSH] flushed=%d | remaining=%d | batch_rtt=%.1f ms | oldest_ts=%d",
                        self.device_id,
                        len(row_ids),
                        remaining,
                        elapsed_ms,
                        batch[0]["ts"],
                    )
                if remaining > 0 and self.batch_pace_s > 0:
                    time.sleep(self.batch_pace_s)
            else:
                self.buffer.increment_retry(row_ids)
                with self._lock:
                    self._stop_loop_safe()
                self._schedule_backoff("QoS 1 PUBACK timeout")
                break

        if self.connected and self.buffer.get_pending_count(self.device_id) == 0:
            self._set_state("ONLINE", "Buffer fully synchronised (depth=0)")

        return flushed_this_call
