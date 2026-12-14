"""
Physics-Coupled Water Quality Telemetry Simulator & Edge DSP Pipeline.

Simulates an ESP32-S3 + ADS1115 field node (JalSanket) for ITS67404 Assessment Task 3:
- Five physically plausible parameters + GPS coordinates (exact Task 3 keys)
- Double-exponential silt/sewage intrusion model (fast rise, peak, slow washout)
- Mathematical coupling:
    * Linear TDS coupling to turbidity ingress (k_tds = 1.2 ppm/NTU)
    * Non-linear pH depression with physical carbonate-buffer floor (pH_floor = 5.80)
    * Diurnal temperature cycle (16-24 C) + Gaussian noise
    * Flow normal variation, intrusion pressure transient, and sustained zero-flow cuts
- Assignment 2 Edge DSP: median-of-9 burst, Hampel (window=7, 3-sigma),
  Nernst pH & EC25 TDS temperature compensation, and light EWMA (alpha=0.5).
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NodeConfig:
    """Static site identity and baseline parameters for a simulated field node."""

    device_id: str
    label: str
    token_env_key: str
    latitude: float
    longitude: float
    base_ph: float = 7.20
    base_turbidity: float = 4.0
    base_tds: float = 175.0
    base_flow: float = 13.0


class VirtualESP32Node:
    """Virtual ESP32-S3 water quality node with coupled physics and edge DSP."""

    # Justified coupling constants (documented in IEEE Manuscript Section 6.1)
    K_TDS_PER_NTU = 1.2       # Dissolved ionic runoff/sewage load per NTU of silt ingress
    PH_FLOOR = 5.80           # Physical lower floor buffered by groundwater bicarbonate
    PH_DECAY_BETA = 1.35      # Non-linear organic-acid depression steepness
    EWMA_ALPHA = 0.5          # Light EWMA smoothing factor (Assignment 2 Section 8.1)

    def __init__(self, config: NodeConfig, seed: int | None = None) -> None:
        self.config = config
        self._rng = random.Random(seed)

        # Intrusion event state (double-exponential hydrograph)
        self._intrusion_start: float | None = None
        self._intrusion_peak_ntu: float = 360.0
        self._tau_rise_s: float = 12.0     # Fast rise (seconds in demo scale)
        self._tau_decay_s: float = 65.0    # Slow exponential washout

        # Supply interruption state (forces flow_1pm = 0.0)
        self._supply_cut: bool = False

        # Edge DSP state (Hampel sliding windows + EWMA state)
        self._hampel_windows: dict[str, deque[float]] = {
            "ph": deque(maxlen=7),
            "turbidity_ntu": deque(maxlen=7),
            "tds_ppm": deque(maxlen=7),
        }
        self._ewma_state: dict[str, float | None] = {
            "ph": None,
            "turbidity_ntu": None,
            "tds_ppm": None,
        }
        self._last_turbidity_raw: float = config.base_turbidity
        self._flow_walk: float = config.base_flow

    # ------------------------------------------------------------------
    # Repeatable Scenario Triggers (no hard-coded edits required mid-demo)
    # ------------------------------------------------------------------
    def trigger_intrusion(
        self,
        peak_ntu: float = 360.0,
        tau_rise_s: float = 12.0,
        tau_decay_s: float = 65.0,
    ) -> None:
        """Start a rainfall-triggered silt/sewage intrusion event on this node."""
        self._intrusion_start = time.time()
        self._intrusion_peak_ntu = max(80.0, min(800.0, peak_ntu))
        self._tau_rise_s = tau_rise_s
        self._tau_decay_s = tau_decay_s

    def clear_intrusion(self) -> None:
        """Manually end an active intrusion event and return to baseline."""
        self._intrusion_start = None

    def set_supply_interruption(self, active: bool) -> None:
        """Toggle total supply interruption (flow_1pm = 0.0)."""
        self._supply_cut = active

    # ------------------------------------------------------------------
    # Physical Sensor Models
    # ------------------------------------------------------------------
    def _intrusion_intensity(self, now: float) -> tuple[float, float]:
        """
        Compute normalised intrusion intensity I(dt) in [0, 1] via a double-exponential
        hydrograph: rapid rise (tau_rise) to peak, followed by slow washout (tau_decay).

        Returns (intensity, elapsed_seconds).
        """
        if self._intrusion_start is None:
            return 0.0, 0.0

        dt = max(0.0, now - self._intrusion_start)
        tr = self._tau_rise_s
        td = self._tau_decay_s

        # Analytical peak time and peak amplitude for normalisation to [0, 1]
        t_peak = (tr * td / (td - tr)) * math.log(td / tr)
        i_max = math.exp(-t_peak / td) - math.exp(-t_peak / tr)
        raw = math.exp(-dt / td) - math.exp(-dt / tr)
        intensity = max(0.0, min(1.0, raw / i_max))

        # Auto-expire once washout drops below 0.5%
        if dt > t_peak and intensity < 0.005:
            self._intrusion_start = None
            return 0.0, 0.0

        return intensity, dt

    def _diurnal_temperature_c(self, now: float) -> float:
        """Model diurnal water temperature cycle (16-24 C, peaking mid-afternoon) + noise."""
        lt = time.localtime(now)
        hour_of_day = lt.tm_hour + lt.tm_min / 60.0 + lt.tm_sec / 3600.0
        # Mean 20.0 C, +/- 3.5 C swing, peak around 15:00 local time
        diurnal = 20.0 + 3.5 * math.sin(2.0 * math.pi * (hour_of_day - 9.0) / 24.0)
        temp = diurnal + self._rng.gauss(0.0, 0.12)
        return max(16.0, min(24.0, temp))

    # ------------------------------------------------------------------
    # Assignment 2 Edge DSP Pipeline (Section 8.1)
    # ------------------------------------------------------------------
    def _median_of_9(self, true_val: float, noise_std: float) -> float:
        """Simulate ADS1115 burst acquisition of 9 readings and return the median."""
        burst = [true_val + self._rng.gauss(0.0, noise_std) for _ in range(9)]
        return statistics.median(burst)

    def _hampel_filter(self, key: str, value: float) -> float:
        """Window-7, 3-sigma Hampel filter removing isolated single-sample ADC glitches."""
        win = self._hampel_windows[key]
        win.append(value)
        if len(win) < 5:
            return value
        med = statistics.median(win)
        mad = statistics.median(abs(x - med) for x in win)
        sigma = 1.4826 * mad
        if sigma > 1e-6 and abs(value - med) > 3.0 * sigma:
            # Allow genuine large ramp moves (e.g. intrusion onset) if last 2 points trend same way
            if len(win) >= 2 and abs(win[-2] - med) > 2.0 * sigma:
                return value
            return med
        return value

    def _apply_ewma(self, key: str, value: float) -> float:
        """Light EWMA smoothing (alpha = 0.5) applied after rate-of-change check."""
        prev = self._ewma_state[key]
        smoothed = value if prev is None else (
            self.EWMA_ALPHA * value + (1.0 - self.EWMA_ALPHA) * prev
        )
        self._ewma_state[key] = smoothed
        return smoothed

    @staticmethod
    def _nernst_ph_compensate(true_ph: float, temp_c: float) -> float:
        """
        Simulate electrode mV output at water temperature T and apply Nernst slope
        compensation (Assignment 2 Section 8.1): S(T) = 59.16 * (T + 273.15) / 298.15.
        """
        slope_t = 59.16 * (temp_c + 273.15) / 298.15
        # Simulated raw electrode voltage (mV) at temperature T
        e_mv = (7.0 - true_ph) * slope_t
        # Reconstruct temperature-compensated pH: pH = 7 + (E7 - E) / S(T) with E7 = 0 mV
        return 7.0 - (e_mv / slope_t)

    @staticmethod
    def _ec25_tds_compensate(true_tds_ppm: float, temp_c: float, k_factor: float = 0.5) -> float:
        """
        Simulate raw conductivity EC_T at temperature T and compensate to 25 C
        (Assignment 2 Section 8.1): EC25 = EC_T / (1 + 0.02 * (T - 25)), TDS = k * EC25.
        """
        ec25_true = true_tds_ppm / k_factor
        ec_t = ec25_true * (1.0 + 0.02 * (temp_c - 25.0))
        ec25_comp = ec_t / (1.0 + 0.02 * (temp_c - 25.0))
        return k_factor * ec25_comp

    # ------------------------------------------------------------------
    # Main Acquisition Method
    # ------------------------------------------------------------------
    def sample(self, rssi_dbm: int = -76, buffer_depth: int = 0) -> tuple[int, dict[str, Any], bool]:
        """
        Generate one physically coupled, edge-filtered telemetry reading.

        Returns:
            ts_epoch_ms : Original acquisition Unix timestamp in milliseconds
            values      : Dictionary matching exact Assessment Task 3 telemetry keys
            is_alarm    : True if any local threshold is breached (used for SQLite eviction priority)
        """
        now = time.time()
        ts_epoch_ms = int(now * 1000)

        intensity, dt = self._intrusion_intensity(now)
        water_temp_c = self._diurnal_temperature_c(now)

        # 1. Turbidity (sharp rise -> peak -> exponential washout)
        delta_turb = self._intrusion_peak_ntu * intensity
        true_turb = max(1.5, self.config.base_turbidity + delta_turb)
        turb_med = self._median_of_9(true_turb, noise_std=0.35 + 0.015 * delta_turb)
        turb_clean = self._hampel_filter("turbidity_ntu", turb_med)

        # Rate-of-change check BEFORE EWMA smoothing (Assignment 2 Section 8.1)
        rate_alarm = (turb_clean - self._last_turbidity_raw) > 30.0
        self._last_turbidity_raw = turb_clean
        turb_final = max(0.5, self._apply_ewma("turbidity_ntu", turb_clean))

        # 2. TDS linearly coupled to turbidity ingress + EC25 temperature compensation
        true_tds = self.config.base_tds + (self.K_TDS_PER_NTU * delta_turb)
        tds_comp = self._ec25_tds_compensate(true_tds, water_temp_c)
        tds_med = self._median_of_9(tds_comp, noise_std=3.0)
        tds_clean = self._hampel_filter("tds_ppm", tds_med)
        tds_final = max(50.0, self._apply_ewma("tds_ppm", tds_clean))

        # 3. pH non-linear depression with physical floor + Nernst compensation
        true_ph = self.PH_FLOOR + (self.config.base_ph - self.PH_FLOOR) * math.exp(
            -self.PH_DECAY_BETA * intensity
        )
        ph_comp = self._nernst_ph_compensate(true_ph, water_temp_c)
        ph_med = self._median_of_9(ph_comp, noise_std=0.025)
        ph_clean = self._hampel_filter("ph", ph_med)
        ph_final = max(0.0, min(14.0, self._apply_ewma("ph", ph_clean)))

        # 4. Flow rate (normal random walk, pressure transient on breach, 0.0 on cut)
        if self._supply_cut:
            flow_final = 0.0
        else:
            # Mean-reverting random walk around nominal flow (8-18 L/min)
            self._flow_walk += (self.config.base_flow - self._flow_walk) * 0.25 + self._rng.gauss(0.0, 0.45)
            self._flow_walk = max(8.0, min(18.0, self._flow_walk))
            transient = 0.0
            if self._intrusion_start is not None and dt < 20.0:
                # Damped sinusoidal pressure transient at pipe breach onset
                transient = 4.2 * math.sin(dt * 0.65) * math.exp(-dt / 8.0)
            flow_final = max(0.5, self._flow_walk + transient)

        # Round to exact decimal places specified in Assessment Task 3 Table A
        ph_out = round(ph_final, 2)
        turb_out = round(turb_final, 1)
        tds_out = round(tds_final, 0)
        temp_out = round(water_temp_c, 1)
        flow_out = round(flow_final, 1)

        # Local alarm flag (protects alarm records during SQLite capacity eviction)
        is_alarm = (
            turb_out > 50.0
            or ph_out < 6.5
            or ph_out > 8.5
            or tds_out > 500.0
            or flow_out == 0.0
            or rate_alarm
        )

        values: dict[str, Any] = {
            "ph": ph_out,
            "turbidity_ntu": turb_out,
            "tds_ppm": tds_out,
            "water_temp_c": temp_out,
            "flow_1pm": flow_out,
            "latitude": self.config.latitude,
            "longitude": self.config.longitude,
            "rssi": rssi_dbm,
            "buffer_depth": buffer_depth,
        }
        return ts_epoch_ms, values, is_alarm
