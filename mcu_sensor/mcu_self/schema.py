"""Prompt rendering and deterministic classifiers for ESP32-S3 self-telemetry.

Every prompt format mirrors the C `snprintf` calls in `chip_telemetry.c`
character-for-character so host training, `run.c` verification, and on-device
inference share identical token boundaries and numeric thresholds. Each view
carries the whole chip state so every generated response describes overall
system health in natural human language.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Tuple

from tinyllm.data.tasks.base import fmt

TASK_STATUS = "mcu_status"
TASK_THERMAL = "mcu_thermal"
TASK_MEMORY = "mcu_memory"
TASK_RADIO = "mcu_radio"

ALL_TASKS = (
    TASK_STATUS,
    TASK_THERMAL,
    TASK_MEMORY,
    TASK_RADIO,
)

RESET_REASONS = ("PWR", "USB", "EXT", "SW", "WDT", "PANIC", "BROWN")
CRASH_RESETS = frozenset({"WDT", "PANIC", "BROWN"})


@dataclasses.dataclass(frozen=True)
class ChipState:
  """Snapshot of standalone ESP32-S3 internal metrics.

  Attributes:
      temp_c: Silicon die temperature in Celsius, or None on sensor fault.
      dt_c: Temperature change across rolling window in Celsius.
      sd_c: Rolling standard deviation of die temperature in Celsius.
      cpu_pct: Background dual-core CPU utilization percentage (0..100).
      ram_kb: Free internal RAM in KiB.
      min_kb: Minimum-ever free internal RAM watermark in KiB.
      frag_pct: Internal heap fragmentation percentage (0..99).
      psram_kb: Free external PSRAM in KiB (0 when unavailable/faulted).
      rssi_dbm: Strongest 2.4 GHz Wi-Fi RSSI in dBm, or None when `aps == 0`.
      aps: Count of visible 2.4 GHz Wi-Fi access points.
      channel: Primary Wi-Fi channel of strongest AP (`0` when `aps == 0`).
      tps: Achieved LLM inference throughput in tokens per second.
      tasks: Active FreeRTOS task count.
      rst: Short hardware reset cause token (`PWR`, `USB`, `PANIC`, ...).
      up_s: Seconds since boot.
  """

  temp_c: Optional[float]
  dt_c: float
  sd_c: float
  cpu_pct: int
  ram_kb: int
  min_kb: int
  frag_pct: int
  psram_kb: int
  rssi_dbm: Optional[int]
  aps: int
  channel: int
  tps: float
  tasks: int
  rst: str
  up_s: int


def _common_slots(state: ChipState) -> Dict[str, str]:
  """Builds core whole-chip slots shared across all telemetry views."""
  aps = max(0, state.aps)
  t_str = "NA" if state.temp_c is None else fmt(state.temp_c, 1)
  dt_str = "NA" if state.temp_c is None else fmt(state.dt_c, 1, signed=True)
  rssi_str = "NA" if aps == 0 or state.rssi_dbm is None else str(state.rssi_dbm)
  return {
      "T": t_str,
      "DT": dt_str,
      "CPU": str(max(0, min(100, state.cpu_pct))),
      "RAM": str(state.ram_kb),
      "FRAG": str(max(0, min(99, state.frag_pct))),
      "PSRAM": str(state.psram_kb),
      "RSSI": rssi_str,
      "APS": str(aps),
      "RST": state.rst,
      "UP": str(max(0, state.up_s)),
  }


def render_status(state: ChipState) -> Tuple[str, Dict[str, str]]:
  """Renders the holistic `MCU` overview prompt and slot table."""
  slots = _common_slots(state)
  slots["TPS"] = fmt(state.tps, 1)
  prompt = (
      f"MCU T={slots['T']} DT={slots['DT']} CPU={slots['CPU']} "
      f"RAM={slots['RAM']} FRAG={slots['FRAG']} PSRAM={slots['PSRAM']} "
      f"RSSI={slots['RSSI']} APS={slots['APS']} TPS={slots['TPS']} "
      f"RST={slots['RST']} UP={slots['UP']} >"
  )
  return prompt, slots


def render_thermal(state: ChipState) -> Tuple[str, Dict[str, str]]:
  """Renders the holistic `THERM` thermal and workload prompt and slot table."""
  slots = _common_slots(state)
  slots["SD"] = (
      "NA" if state.temp_c is None else fmt(max(0.0, state.sd_c), 2)
  )
  slots["TPS"] = fmt(state.tps, 1)
  slots["TASKS"] = str(state.tasks)
  prompt = (
      f"THERM T={slots['T']} DT={slots['DT']} SD={slots['SD']} "
      f"CPU={slots['CPU']} RAM={slots['RAM']} FRAG={slots['FRAG']} "
      f"APS={slots['APS']} TPS={slots['TPS']} TASKS={slots['TASKS']} "
      f"UP={slots['UP']} >"
  )
  return prompt, slots


def render_memory(state: ChipState) -> Tuple[str, Dict[str, str]]:
  """Renders the holistic `MEM` memory and system state prompt."""
  slots = _common_slots(state)
  slots["MIN"] = str(state.min_kb)
  slots["TASKS"] = str(state.tasks)
  prompt = (
      f"MEM T={slots['T']} DT={slots['DT']} CPU={slots['CPU']} "
      f"RAM={slots['RAM']} MIN={slots['MIN']} FRAG={slots['FRAG']} "
      f"PSRAM={slots['PSRAM']} APS={slots['APS']} TASKS={slots['TASKS']} "
      f"UP={slots['UP']} >"
  )
  return prompt, slots


def render_radio(state: ChipState) -> Tuple[str, Dict[str, str]]:
  """Renders the holistic `RF` wireless and uptime prompt."""
  slots = _common_slots(state)
  aps = max(0, state.aps)
  slots["CH"] = "0" if aps == 0 else str(state.channel)
  prompt = (
      f"RF T={slots['T']} DT={slots['DT']} CPU={slots['CPU']} "
      f"RAM={slots['RAM']} FRAG={slots['FRAG']} RSSI={slots['RSSI']} "
      f"APS={slots['APS']} CH={slots['CH']} RST={slots['RST']} "
      f"UP={slots['UP']} >"
  )
  return prompt, slots


def classify_status(slots: Dict[str, str]) -> Tuple[str, str]:
  """Classifies rendered `MCU` slots into `(severity, label)`."""
  psram = int(slots["PSRAM"])
  if slots["T"] == "NA" or psram == 0:
    return "fault", "hw_fault"
  temp_c = float(slots["T"])
  cpu = int(slots["CPU"])
  ram = int(slots["RAM"])
  tps = float(slots["TPS"])
  aps = int(slots["APS"])
  up_s = int(slots["UP"])
  if temp_c >= 70.0:
    return "alert", "overheat"
  if ram < 40 or psram < 96:
    return "alert", "mem_critical"
  if tps < 8.0:
    return "alert", "compute_stall"
  if cpu >= 80:
    return "alert", "cpu_pegged"
  if temp_c >= 55.0:
    return "warn", "warm_die"
  if ram < 85 or psram < 240:
    return "warn", "mem_tight"
  if cpu >= 45:
    return "warn", "high_cpu"
  if tps < 13.5:
    return "warn", "slow_infer"
  if aps == 0 or slots["RSSI"] == "NA":
    return "warn", "rf_quiet"
  if int(slots["RSSI"]) < -78:
    return "warn", "weak_wifi"
  if up_s < 25:
    return "ok", "fresh_boot"
  return "ok", "nominal"


def classify_thermal(slots: Dict[str, str]) -> Tuple[str, str]:
  """Classifies rendered `THERM` slots into `(severity, label)`."""
  if slots["T"] == "NA":
    return "fault", "tsens_fault"
  temp_c = float(slots["T"])
  dt_c = float(slots["DT"])
  cpu = int(slots["CPU"])
  tps = float(slots["TPS"])
  if temp_c >= 70.0:
    return "alert", "overheat"
  if temp_c >= 58.0 and dt_c >= 2.0:
    return "alert", "thermal_surge"
  if cpu >= 80:
    return "alert", "cpu_pegged"
  if temp_c >= 55.0:
    return "warn", "warm_die"
  if dt_c >= 2.5:
    return "warn", "die_warming"
  if cpu >= 45:
    return "warn", "high_cpu"
  if tps < 13.5:
    return "warn", "slow_infer"
  if dt_c <= -2.0:
    return "ok", "die_cooling"
  return "ok", "thermal_steady"


def classify_memory(slots: Dict[str, str]) -> Tuple[str, str]:
  """Classifies rendered `MEM` slots into `(severity, label)`."""
  psram = int(slots["PSRAM"])
  if psram == 0:
    return "fault", "psram_fault"
  ram = int(slots["RAM"])
  min_kb = int(slots["MIN"])
  frag = int(slots["FRAG"])
  if ram < 40 or min_kb < 24:
    return "alert", "low_sram"
  if psram < 96:
    return "alert", "low_psram"
  if frag >= 55:
    return "alert", "heap_frag"
  if ram < 85 or min_kb < 55:
    return "warn", "tight_sram"
  if psram < 240:
    return "warn", "tight_psram"
  if frag >= 30:
    return "warn", "heap_frag"
  return "ok", "heap_healthy"


def classify_radio(slots: Dict[str, str]) -> Tuple[str, str]:
  """Classifies rendered `RF` slots into `(severity, label)`."""
  rst = slots["RST"]
  up_s = int(slots["UP"])
  if rst in CRASH_RESETS and up_s < 90:
    return "alert", "crash_recovery"
  aps = int(slots["APS"])
  if aps == 0 or slots["RSSI"] == "NA":
    return "warn", "rf_quiet"
  rssi = int(slots["RSSI"])
  if rssi < -78:
    return "warn", "weak_wifi"
  if aps >= 18:
    return "warn", "rf_crowded"
  if rssi >= -55:
    return "ok", "rf_strong"
  return "ok", "rf_clear"
