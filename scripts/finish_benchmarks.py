"""
Completes JalSanket Section 8.3 & 8.4 benchmarks using the already-captured
220-message logs/bench_latency.csv, runs a clean per-trial batch-size sweep
(B = 1, 2, 5, 10, 15, 25), and generates Figures 10, 11, and 12 (300 DPI).
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import threading
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paho.mqtt.client as mqtt
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
PICTURES_DIR = PROJECT_ROOT / "Pictures"
TEMP_DB = PROJECT_ROOT / "data" / "bench_temp.db"
TELEMETRY_TOPIC = "v1/devices/me/telemetry"

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_RED = "#CC3311"
C_DARK = "#222222"


def configure_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


class TrialMQTTClient:
    """Fresh per-trial MQTT/TLS QoS 1 client that detects disconnects immediately."""

    def __init__(self, host: str, port: int, token: str, tag: str) -> None:
        self.host = host
        self.port = port
        self.token = token
        self._lock = threading.Lock()
        self._connected = threading.Event()
        self._ack_times: dict[int, float] = {}
        self._pending: dict[int, threading.Event] = {}
        self._dropped: set[int] = set()
        self.disconnect_count = 0
        self.last_reason = "none"

        if hasattr(mqtt, "CallbackAPIVersion"):
            self.client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=f"jalsanket-{tag}-{int(time.time())}",
                protocol=mqtt.MQTTv311,
            )
        else:
            self.client = mqtt.Client(
                client_id=f"jalsanket-{tag}-{int(time.time())}",
                protocol=mqtt.MQTTv311,
            )

        self.client.username_pw_set(token)
        self.client.tls_set()
        self.client.tls_insecure_set(False)
        self.client.reconnect_delay_set(min_delay=1, max_delay=4)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_publish = self._on_publish

    def _on_connect(self, client, userdata, flags, rc, *args) -> None:
        code = getattr(rc, "value", rc)
        if code == 0:
            self._connected.set()

    def _on_disconnect(self, client, userdata, *args) -> None:
        self._connected.clear()
        self.disconnect_count += 1
        if len(args) >= 2:
            self.last_reason = str(args[1])
        elif args:
            self.last_reason = str(args[0])
        with self._lock:
            for mid, ev in list(self._pending.items()):
                self._dropped.add(mid)
                ev.set()
            self._pending.clear()

    def _on_publish(self, client, userdata, mid, *args) -> None:
        t_ack = time.perf_counter()
        with self._lock:
            self._ack_times[mid] = t_ack
            ev = self._pending.pop(mid, None)
            if ev is not None:
                ev.set()

    def connect(self, timeout: float = 15.0) -> None:
        self._connected.clear()
        self.client.connect(self.host, self.port, keepalive=60)
        self.client.loop_start()
        if not self._connected.wait(timeout=timeout):
            raise RuntimeError(f"TLS connect timeout for {self.host}:{self.port}")

    def publish_and_wait_ack(self, payload: str, timeout: float = 6.0) -> tuple[bool, float]:
        if not self._connected.wait(timeout=12.0):
            return False, 0.0
        with self._lock:
            t_start = time.perf_counter()
            info = self.client.publish(TELEMETRY_TOPIC, payload, qos=1)
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                return False, 0.0
            mid = info.mid
            if mid in self._ack_times:
                t_end = self._ack_times.pop(mid)
                ev = None
            else:
                ev = threading.Event()
                self._pending[mid] = ev

        if ev is not None:
            if not ev.wait(timeout=timeout):
                with self._lock:
                    self._pending.pop(mid, None)
                return False, 0.0
            with self._lock:
                if mid in self._dropped:
                    self._dropped.discard(mid)
                    return False, 0.0
                t_end = self._ack_times.pop(mid, time.perf_counter())

        return True, (t_end - t_start) * 1000.0

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()


def load_latency_csv() -> dict:
    csv_path = LOGS_DIR / "bench_latency.csv"
    if not csv_path.exists():
        sys.exit(f"ERROR: {csv_path} not found!")

    raw: list[float] = []
    total = 0
    failed = 0
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            if int(row["acked"]) == 1:
                raw.append(float(row["e2e_puback_ms"]))
            else:
                failed += 1

    s = sorted(raw)
    print(f"[1/4] Loaded existing latency CSV: {len(raw)}/{total} acked (fail={failed})", flush=True)
    return {
        "sent": total,
        "acked": len(raw),
        "failed": failed,
        "delivery_pct": (len(raw) / total) * 100.0 if total else 0.0,
        "mean_ms": statistics.mean(s),
        "median_ms": statistics.median(s),
        "p95_ms": percentile(s, 95.0),
        "p99_ms": percentile(s, 99.0),
        "min_ms": s[0],
        "max_ms": s[-1],
        "raw": raw,
    }


def run_batch_size_sweep(
    host: str,
    port: int,
    token: str,
    batch_sizes: list[int] = [1, 2, 5, 10, 15, 25],
    rows_per_trial: int = 50,
) -> list[dict]:
    print(f"\n[2/4] Running Clean Batch-Size Sweep ({rows_per_trial} SQLite WAL rows/trial)...", flush=True)
    TEMP_DB.parent.mkdir(parents=True, exist_ok=True)
    if TEMP_DB.exists():
        TEMP_DB.unlink()

    conn = sqlite3.connect(TEMP_DB)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("""
        CREATE TABLE bench_buffer (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_ms INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            synced INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.commit()

    results: list[dict] = []
    base_past_ms = int(time.time() * 1000) - 9_000_000

    for idx, bsize in enumerate(batch_sizes):
        conn.execute("DELETE FROM bench_buffer")
        values = {
            "ph": 7.30,
            "turbidity_ntu": 3.1,
            "tds_ppm": 155,
            "water_temp_c": 21.3,
            "flow_1pm": 11.1,
            "rssi_dbm": -75,
            "buffer_depth": rows_per_trial,
        }
        val_json = json.dumps(values)
        start_ts = base_past_ms + idx * 120_000
        conn.executemany(
            "INSERT INTO bench_buffer (ts_ms, payload_json, synced) VALUES (?, ?, 0)",
            [(start_ts + i * 1000, val_json) for i in range(rows_per_trial)],
        )
        conn.commit()

        client = TrialMQTTClient(host, port, token, tag=f"b{bsize}")
        client.connect()

        frames_sent = 0
        retries = 0
        status = "OK"
        t0 = time.perf_counter()

        try:
            while True:
                rows = conn.execute(
                    "SELECT id, ts_ms, payload_json FROM bench_buffer WHERE synced = 0 ORDER BY ts_ms ASC LIMIT ?",
                    (bsize,),
                ).fetchall()
                if not rows:
                    break

                items = [{"ts": r[1], "values": json.loads(r[2])} for r in rows]
                payload = json.dumps(items[0] if bsize == 1 else items)

                ok = False
                for _ in range(3):
                    ok, _ = client.publish_and_wait_ack(payload, timeout=6.0)
                    if ok:
                        break
                    retries += 1
                    time.sleep(1.5)

                if not ok:
                    status = f"THROTTLED ({client.last_reason})"
                    break

                conn.executemany("UPDATE bench_buffer SET synced = 1 WHERE id = ?", [(r[0],) for r in rows])
                conn.commit()
                frames_sent += 1
        finally:
            elapsed_s = time.perf_counter() - t0
            disc = client.disconnect_count
            client.close()

        pending = conn.execute("SELECT COUNT(*) FROM bench_buffer WHERE synced = 0").fetchone()[0]
        synced = conn.execute("SELECT COUNT(*) FROM bench_buffer WHERE synced = 1").fetchone()[0]
        throughput = (synced / elapsed_s) if (status == "OK" and elapsed_s > 0) else 0.0

        rec = {
            "batch_size": bsize,
            "rows": rows_per_trial,
            "synced": synced,
            "pending": pending,
            "mqtt_frames": frames_sent,
            "flush_time_s": round(elapsed_s, 3) if status == "OK" else 0.0,
            "throughput_rps": round(throughput, 2),
            "retries": retries,
            "disconnects": disc,
            "status": status,
        }
        results.append(rec)
        print(
            f"      B={bsize:<2} | status={status:<12} | frames={frames_sent:<2} | "
            f"time={rec['flush_time_s']:6.3f} s | throughput={rec['throughput_rps']:6.2f} rows/s | "
            f"retries={retries} | disc={disc} | pending={pending}",
            flush=True,
        )
        time.sleep(6.0)

    conn.close()
    for p in (TEMP_DB, Path(f"{TEMP_DB}-wal"), Path(f"{TEMP_DB}-shm")):
        if p.exists():
            p.unlink()

    csv_path = LOGS_DIR / "bench_batch_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    return results


def parse_and_plot_test2_buffer() -> dict:
    print("\n[3/4] Generating Fig. 10 (Real Test 2 SQLite Buffer Depth Over Time)...", flush=True)
    log_path = LOGS_DIR / "test2_outage_backup.log"
    pattern = re.compile(
        r"^(\d{2}):(\d{2}):(\d{2})\s+\|\s+INFO\s+\|\s+jalsanket\.fleet\s+\|\s+"
        r"\[([ABC])\] SAMPLE .*buf=(\d+) \| state=(\S+)"
    )

    t_origin = 10 * 3600 + 20 * 60 + 0
    t_end = 10 * 3600 + 24 * 60 + 30
    series: dict[str, tuple[list[int], list[int]]] = {"A": ([], []), "B": ([], []), "C": ([], [])}

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line)
            if not m:
                continue
            hh, mm, ss, node, buf, _ = m.groups()
            t_sec = int(hh) * 3600 + int(mm) * 60 + int(ss)
            if t_origin <= t_sec <= t_end:
                series[node][0].append(t_sec - t_origin)
                series[node][1].append(int(buf))

    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.axvspan(41, 213, color="#FDEBD0", alpha=0.65, label="Simulated 4G LTE Outage (172 s)")
    ax.plot(series["A"][0], series["A"][1], color=C_BLUE, lw=1.8, label="Node A — Bidur Intake")
    ax.plot(series["B"][0], series["B"][1], color=C_ORANGE, lw=1.4, ls="--", label="Node B — River Bank")
    ax.plot(series["C"][0], series["C"][1], color=C_GREEN, lw=1.4, ls=":", label="Node C — Tank / Tap")

    ax.axvline(41, color=C_DARK, lw=0.9, ls="--")
    ax.axvline(213, color=C_DARK, lw=0.9, ls="--")
    ax.annotate("outage on\n(10:20:41)", xy=(41, 48), xytext=(4, 48),
                fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("outage off\n(10:23:33)", xy=(213, 58), xytext=(148, 53),
                fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("Full drain\n(10:23:43, 10 s)", xy=(223, 0), xytext=(228, 22),
                fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.8))

    ax.set_title("SQLite Edge Buffer Depth Across Fleet During Simulated Cellular Outage & Backfill")
    ax.set_xlabel("Elapsed Time Since 10:20:00 (seconds)")
    ax.set_ylabel("Pending Unsynced Rows (count)")
    ax.set_xlim(0, 270)
    ax.set_ylim(-2, 66)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.tight_layout()

    out_path = PICTURES_DIR / "fig_10_buffer_depth_timeline.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"      Saved -> {out_path}", flush=True)
    return {k: max(v[1]) if v[1] else 0 for k, v in series.items()}


def plot_latency_and_batch(lat_stats: dict, batch_results: list[dict]) -> None:
    print("[4/4] Generating Fig. 11 (Latency Distribution) & Fig. 12 (Batch-Size Sweep)...", flush=True)

    # --- Fig 11: Latency Histogram + CDF ---
    raw = lat_stats["raw"]
    s = sorted(raw)
    cdf = [(i + 1) / len(s) * 100.0 for i in range(len(s))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax1.hist(raw, bins=22, color=C_BLUE, edgecolor="white", alpha=0.85)
    ax1.axvline(lat_stats["mean_ms"], color=C_ORANGE, lw=1.5, ls="-",
                label=f"Mean: {lat_stats['mean_ms']:.1f} ms")
    ax1.axvline(lat_stats["median_ms"], color=C_GREEN, lw=1.5, ls="--",
                label=f"Median: {lat_stats['median_ms']:.1f} ms")
    ax1.axvline(lat_stats["p95_ms"], color=C_AMBER, lw=1.5, ls=":",
                label=f"P95: {lat_stats['p95_ms']:.1f} ms")
    ax1.set_title(f"Latency Distribution (n = {lat_stats['acked']})")
    ax1.set_xlabel("Generation-to-PUBACK Latency (ms)")
    ax1.set_ylabel("Message Count")
    ax1.legend(loc="upper right", frameon=True)

    ax2.plot(s, cdf, color=C_BLUE, lw=1.8)
    ax2.axhline(95, color=C_AMBER, lw=1.0, ls=":")
    ax2.axvline(lat_stats["p95_ms"], color=C_AMBER, lw=1.0, ls=":")
    ax2.scatter([lat_stats["p95_ms"]], [95], color=C_ORANGE, zorder=5, s=28)
    ax2.annotate(f"P95 = {lat_stats['p95_ms']:.1f} ms",
                 xy=(lat_stats["p95_ms"], 95),
                 xytext=(s[0] + (s[-1] - s[0]) * 0.25, 70),
                 fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax2.set_title("Empirical Cumulative Distribution (CDF)")
    ax2.set_xlabel("Generation-to-PUBACK Latency (ms)")
    ax2.set_ylabel("Cumulative Messages (%)")
    ax2.set_ylim(0, 103)

    fig.tight_layout()
    out11 = PICTURES_DIR / "fig_11_e2e_latency_distribution.png"
    fig.savefig(out11, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"      Saved -> {out11}", flush=True)

    # --- Fig 12: Batch Size vs Throughput & Flush Time ---
    x = list(range(len(batch_results)))
    labels = [f"B = {r['batch_size']}" for r in batch_results]
    throughputs = [r["throughput_rps"] for r in batch_results]
    max_tp = max(throughputs) if max(throughputs) > 0 else 1.0

    fig, ax1 = plt.subplots(figsize=(6.8, 3.2))
    bar_colors = [C_BLUE if r["status"] == "OK" else "#F5B7B1" for r in batch_results]
    bars = ax1.bar(x, throughputs, width=0.52, color=bar_colors, edgecolor=C_DARK, lw=0.6,
                   label="Flush Throughput (rows/s)")

    for idx, (bar, r) in enumerate(zip(bars, batch_results)):
        if r["status"] == "OK":
            ax1.text(bar.get_x() + bar.get_width() / 2, r["throughput_rps"] + max_tp * 0.03,
                     f"{r['throughput_rps']:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        else:
            ax1.text(idx, max_tp * 0.08, "Broker\nThrottled", ha="center", va="bottom",
                     fontsize=7.5, fontweight="bold", color=C_RED)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("MQTT Replay Batch Size (rows per JSON array frame)")
    ax1.set_ylabel("Flush Throughput (rows/s)", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.set_ylim(0, max_tp * 1.22)

    ok_x = [i for i, r in enumerate(batch_results) if r["status"] == "OK"]
    ok_t = [r["flush_time_s"] for r in batch_results if r["status"] == "OK"]
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ok_x, ok_t, color=C_ORANGE, marker="o", lw=1.8, ms=5, label="Total Flush Time (s)")
    ax2.set_ylabel("Flush Recovery Time for 50 Rows (s)", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax2.grid(False)

    ax1.set_title("Empirical Batch Size Impact on SQLite Replay Throughput & Recovery Time (N = 50 Rows)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True)

    fig.tight_layout()
    out12 = PICTURES_DIR / "fig_12_batch_size_throughput.png"
    fig.savefig(out12, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"      Saved -> {out12}", flush=True)


def inspect_main_db() -> str:
    db_path = PROJECT_ROOT / "data" / "jalsanket_buffer.db"
    if not db_path.exists():
        return "Main DB not found"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        summary = []
        for t in tables:
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            if "synced" in cols:
                total = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                synced = conn.execute(f"SELECT COUNT(*) FROM {t} WHERE synced = 1").fetchone()[0]
                pending = conn.execute(f"SELECT COUNT(*) FROM {t} WHERE synced = 0").fetchone()[0]
                summary.append(f"table={t} | total={total} | synced={synced} | pending={pending}")
        return "; ".join(summary) if summary else f"tables={tables}"
    finally:
        conn.close()


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    host = os.getenv("TB_HOST", "mqtt.thingsboard.cloud")
    port = int(os.getenv("TB_PORT", "8883"))
    token = os.getenv("TOKEN_NODE_C", "").strip()
    if not token:
        sys.exit("ERROR: TOKEN_NODE_C missing in .env")

    configure_ieee_style()
    PICTURES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    lat_stats = load_latency_csv()
    batch_results = run_batch_size_sweep(host, port, token)
    peaks = parse_and_plot_test2_buffer()
    plot_latency_and_batch(lat_stats, batch_results)
    db_check = inspect_main_db()

    ok_batches = [r for r in batch_results if r["status"] == "OK"]
    best = max(ok_batches, key=lambda r: r["throughput_rps"]) if ok_batches else None

    print("\n================ SECTION 8.4 BENCHMARK SUMMARY ================")
    print(f"Latency (n={lat_stats['acked']}/{lat_stats['sent']} | delivery={lat_stats['delivery_pct']:.2f}%):")
    print(
        f"  Mean={lat_stats['mean_ms']:.2f} ms | Median={lat_stats['median_ms']:.2f} ms | "
        f"P95={lat_stats['p95_ms']:.2f} ms | P99={lat_stats['p99_ms']:.2f} ms | "
        f"Min={lat_stats['min_ms']:.2f} ms | Max={lat_stats['max_ms']:.2f} ms"
    )
    print("\nBatch-Size Sweep (50 SQLite WAL rows/trial):")
    for r in batch_results:
        print(
            f"  B={r['batch_size']:<2} | status={r['status']:<12} | frames={r['mqtt_frames']:<2} | "
            f"flush={r['flush_time_s']:6.3f} s | throughput={r['throughput_rps']:6.2f} rows/s | "
            f"retries={r['retries']} | disc={r['disconnects']} | pending={r['pending']}"
        )
    if best:
        print(f"  Optimal Throughput Observed: B={best['batch_size']} ({best['throughput_rps']:.2f} rows/s, {best['flush_time_s']:.3f} s)")
    print(f"\nTest 2 Log Peaks Verified (Fig 10): {peaks}")
    print(f"Main SQLite DB Snapshot: {db_check}")
    print("================================================================")


if __name__ == "__main__":
    main()
