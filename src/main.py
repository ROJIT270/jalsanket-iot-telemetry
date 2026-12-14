"""
JalSanket Multi-Node Virtual Edge Fleet & Live Demonstration Runner.

Runs three simulated ESP32-S3 nodes (Bidur Intake, River Bank, Tank/Tap) against
ThingsBoard Cloud over MQTT/TLS (port 8883, QoS 1) with SQLite WAL store-and-forward.

Usage:
    Interactive live demo mode (clean prompt; watch logs in a 2nd pane with `tail -f logs/live.log`):
        python src/main.py

    Repeatable automated scenario run (prints to screen + saves full log):
        python src/main.py --scenario full_demo --interval 2.0 --log-file logs/full_demo_run.log
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.models.simulator import NodeConfig, VirtualESP32Node
from src.storage.buffer import TelemetryBuffer
from src.transport.mqtt_client import ResilientMQTTNodeClient

FLEET_CONFIGS: dict[str, NodeConfig] = {
    "A": NodeConfig(
        device_id="JalSanket-Node-A-Bidur",
        label="Bidur Intake",
        token_env_key="TOKEN_NODE_A",
        latitude=27.9114,
        longitude=85.1419,
        base_ph=7.22,
        base_turbidity=4.2,
        base_tds=172.0,
        base_flow=13.5,
    ),
    "B": NodeConfig(
        device_id="JalSanket-Node-B-RiverBank",
        label="River Bank",
        token_env_key="TOKEN_NODE_B",
        latitude=27.9178,
        longitude=85.1342,
        base_ph=7.15,
        base_turbidity=5.4,
        base_tds=190.0,
        base_flow=15.0,
    ),
    "C": NodeConfig(
        device_id="JalSanket-Node-C-TankTap",
        label="Tank / Tap",
        token_env_key="TOKEN_NODE_C",
        latitude=27.9052,
        longitude=85.1486,
        base_ph=7.30,
        base_turbidity=3.1,
        base_tds=155.0,
        base_flow=11.0,
    ),
}


def setup_logging(log_file: str | None, console_logs: bool) -> None:
    """Route logs to file (and optionally stdout so interactive input stays clean)."""
    handlers: list[logging.Handler] = []
    if console_logs:
        handlers.append(logging.StreamHandler(sys.stdout))
    if log_file:
        path = PROJECT_ROOT / log_file
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, mode="w", encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)-16s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


class FleetRunner:
    """Coordinates sampling, write-before-publish SQLite buffering, and MQTT replay."""

    def __init__(
        self,
        sample_interval_s: float = 3.0,
        batch_size: int = 25,
        db_path: str = "data/jalsanket_buffer.db",
        max_rows: int = 10_000,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.host = os.getenv("TB_HOST", "mqtt.thingsboard.cloud")
        self.port = int(os.getenv("TB_PORT", "8883"))
        self.sample_interval_s = sample_interval_s
        self.stop_event = threading.Event()
        self.logger = logging.getLogger("jalsanket.fleet")

        self.buffer = TelemetryBuffer(
            db_path=PROJECT_ROOT / db_path,
            schema_path=PROJECT_ROOT / "sql/schema.sql",
            max_rows=max_rows,
        )

        self.nodes: dict[str, VirtualESP32Node] = {}
        self.clients: dict[str, ResilientMQTTNodeClient] = {}
        self._threads: list[threading.Thread] = []

        for key, cfg in FLEET_CONFIGS.items():
            token = os.getenv(cfg.token_env_key, "").strip()
            if not token or "PASTE_" in token:
                raise RuntimeError(
                    f"Missing valid token for {cfg.device_id} ({cfg.token_env_key}) in .env"
                )
            self.nodes[key] = VirtualESP32Node(cfg, seed=100 + ord(key))
            self.clients[key] = ResilientMQTTNodeClient(
                device_id=cfg.device_id,
                host=self.host,
                port=self.port,
                access_token=token,
                buffer=self.buffer,
                batch_size=batch_size,
            )

    def _node_loop(self, key: str) -> None:
        """Dedicated worker thread per virtual ESP32-S3 node."""
        node = self.nodes[key]
        client = self.clients[key]
        dev_id = node.config.device_id

        client.start()
        while not self.stop_event.is_set():
            pending_before = self.buffer.get_pending_count(dev_id)
            rssi = -115 if not client.connected else (-76 + int(time.time()) % 7 - 3)

            # 1. Acquire coupled, filtered telemetry
            ts_ms, values, is_alarm = node.sample(rssi_dbm=rssi, buffer_depth=pending_before)

            # 2. WRITE-BEFORE-PUBLISH: SQLite is always the source of truth
            self.buffer.insert_reading(dev_id, ts_ms, values, is_alarm=is_alarm)

            # 3. Attempt QoS 1 publish / chronological batch replay
            client.drain_buffer()
            pending_after = self.buffer.get_pending_count(dev_id)

            self.logger.info(
                "[%s] SAMPLE | pH=%.2f | Turb=%5.1f NTU | TDS=%4.0f ppm | T=%4.1f C | Flow=%4.1f | buf=%d | state=%s",
                key,
                values["ph"],
                values["turbidity_ntu"],
                values["tds_ppm"],
                values["water_temp_c"],
                values["flow_1pm"],
                pending_after,
                client.state,
            )

            self.stop_event.wait(self.sample_interval_s)

        client.stop()

    def start(self) -> None:
        """Launch all three virtual nodes."""
        for key in ("A", "B", "C"):
            t = threading.Thread(target=self._node_loop, args=(key,), name=f"node-{key}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        """Gracefully stop all node threads and close SQLite."""
        self.stop_event.set()
        for t in self._threads:
            t.join(timeout=5.0)
        self.buffer.close()

    def print_status(self) -> None:
        """Display live fleet status and SQLite buffer depth summary."""
        print("\n================ JALSANKET FLEET STATUS ================")
        for key, cfg in FLEET_CONFIGS.items():
            stats = self.buffer.get_stats(cfg.device_id)
            st = self.clients[key].state
            print(
                f"  Node {key} ({cfg.label:<12}) | state={st:<15} | "
                f"pending={stats['pending']:<4} | synced={stats['synced']:<5} | evictions={stats['evictions']}"
            )
        print("========================================================\n")

    def run_automated_demo(self) -> None:
        """Repeatable scripted scenario: Baseline -> Intrusion -> Outage -> Recovery."""
        self.logger.info("=== AUTOMATED SCENARIO: FULL DEMO STARTED ===")
        self.logger.info("[PHASE 1/4] Baseline telemetry (20s)...")
        if self.stop_event.wait(20):
            return

        self.logger.info("[PHASE 2/4] Triggering coupled silt/sewage intrusion on Node A (peak 360 NTU)...")
        self.nodes["A"].trigger_intrusion(peak_ntu=360.0, tau_rise_s=10.0, tau_decay_s=55.0)
        if self.stop_event.wait(30):
            return

        self.logger.info("[PHASE 3/4] Injecting simulated cellular outage across all 3 nodes (30s)...")
        for c in self.clients.values():
            c.set_simulated_outage(True)
        if self.stop_event.wait(30):
            return

        self.print_status()
        self.logger.info("[PHASE 4/4] Restoring connectivity — observing reconnect & historical backfill (25s)...")
        for c in self.clients.values():
            c.set_simulated_outage(False)
        if self.stop_event.wait(25):
            return

        self.print_status()
        self.logger.info("=== AUTOMATED SCENARIO: FULL DEMO COMPLETE ===")


def interactive_cli(runner: FleetRunner, log_file: str) -> None:
    """Clean interactive terminal prompt (background logs stream to log_file)."""
    help_text = f"""
====================================================================
  JALSANKET VIRTUAL EDGE FLEET — INTERACTIVE CONTROLLER (3 NODES)
====================================================================
  Live sensor logs are streaming to: {log_file}
  Tip: Open a second Kitty terminal and run:
       tail -f /home/voidbreathes/Documents/IOT_ASSIGNMENT3_GROUP/{log_file}

  Commands:
    intrusion A|B|C [peak]  Trigger silt/sewage intrusion (default 360 NTU)
    cascade                 Upstream->downstream breach (Node B -> A -> C)
    flowcut A|B|C           Cut water supply (flow_1pm = 0.0 -> Major alarm)
    flowrestore A|B|C       Restore normal water flow
    outage on               Simulate cellular outage (buffer to SQLite)
    outage off              Restore connectivity (auto-reconnect + backfill)
    authfail A              Inject invalid token on Node A (Auth Fault test)
    authfix A               Restore valid token on Node A
    status                  Print live states & SQLite pending/synced counts
    help                    Show this command list
    quit                    Clean shutdown
====================================================================
"""
    print(help_text)
    while not runner.stop_event.is_set():
        try:
            raw = input("jalsanket> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not raw:
            continue
        parts = raw.split()
        cmd = parts[0].lower()

        if cmd in ("quit", "exit", "q"):
            print("Shutting down virtual nodes cleanly...")
            break
        elif cmd == "help":
            print(help_text)
        elif cmd == "status":
            runner.print_status()
        elif cmd == "intrusion" and len(parts) >= 2 and parts[1].upper() in runner.nodes:
            k = parts[1].upper()
            peak = float(parts[2]) if len(parts) >= 3 else 360.0
            runner.nodes[k].trigger_intrusion(peak_ntu=peak)
            runner.logger.info("[SCENARIO] Intrusion triggered on Node %s (peak=%.0f NTU)", k, peak)
            print(f"[OK] Intrusion triggered on Node {k} (peak={peak:.0f} NTU). Watch ThingsBoard & logs!")
        elif cmd == "cascade":
            def _cascade() -> None:
                runner.nodes["B"].trigger_intrusion(peak_ntu=420.0)
                runner.logger.info("[SCENARIO] Cascade step 1: Node B (River Bank) breached")
                if not runner.stop_event.wait(15):
                    runner.nodes["A"].trigger_intrusion(peak_ntu=340.0)
                    runner.logger.info("[SCENARIO] Cascade step 2: Node A (Bidur Intake) breached")
                if not runner.stop_event.wait(15):
                    runner.nodes["C"].trigger_intrusion(peak_ntu=260.0)
                    runner.logger.info("[SCENARIO] Cascade step 3: Node C (Tank/Tap) breached")
            threading.Thread(target=_cascade, daemon=True).start()
            print("[OK] Cascade breach started: Node B -> Node A (15s) -> Node C (30s).")
        elif cmd == "flowcut" and len(parts) == 2 and parts[1].upper() in runner.nodes:
            k = parts[1].upper()
            runner.nodes[k].set_supply_interruption(True)
            runner.logger.info("[SCENARIO] Supply interruption activated on Node %s (flow_1pm=0.0)", k)
            print(f"[OK] Supply cut on Node {k} (flow_1pm=0.0).")
        elif cmd == "flowrestore" and len(parts) == 2 and parts[1].upper() in runner.nodes:
            k = parts[1].upper()
            runner.nodes[k].set_supply_interruption(False)
            runner.logger.info("[SCENARIO] Water flow restored on Node %s", k)
            print(f"[OK] Water flow restored on Node {k}.")
        elif cmd == "outage" and len(parts) == 2 and parts[1].lower() in ("on", "off"):
            active = parts[1].lower() == "on"
            for c in runner.clients.values():
                c.set_simulated_outage(active)
            print("[OK] Cellular OUTAGE ON — MQTT disconnected; readings buffering to SQLite." if active
                  else "[OK] Connectivity RESTORED — reconnecting & replaying buffered rows.")
        elif cmd == "authfail" and len(parts) == 2 and parts[1].upper() in runner.clients:
            k = parts[1].upper()
            runner.clients[k].inject_bad_token()
            print(f"[OK] Invalid token injected on Node {k} — check logs for AUTH_FAULT.")
        elif cmd == "authfix" and len(parts) == 2 and parts[1].upper() in runner.clients:
            k = parts[1].upper()
            runner.clients[k].restore_valid_token()
            print(f"[OK] Valid token restored on Node {k}.")
        else:
            print("Unknown command. Type 'help' to see available commands.")


def main() -> None:
    parser = argparse.ArgumentParser(description="JalSanket Virtual Edge Node Simulator")
    parser.add_argument("--interval", type=float, default=3.0, help="Sampling interval in seconds (default: 3.0)")
    parser.add_argument("--batch-size", type=int, default=25, help="MQTT replay batch size (default: 25)")
    parser.add_argument("--scenario", choices=["interactive", "full_demo"], default="interactive")
    parser.add_argument("--log-file", type=str, default=None, help="Path to save console log")
    args = parser.parse_args()

    if args.scenario == "interactive":
        log_file = args.log_file or "logs/live.log"
        setup_logging(log_file=log_file, console_logs=False)
    else:
        log_file = args.log_file or "logs/full_demo_run.log"
        setup_logging(log_file=log_file, console_logs=True)

    runner = FleetRunner(sample_interval_s=args.interval, batch_size=args.batch_size)
    runner.start()

    try:
        if args.scenario == "full_demo":
            runner.run_automated_demo()
        else:
            interactive_cli(runner, log_file)
    finally:
        runner.stop()


if __name__ == "__main__":
    main()
