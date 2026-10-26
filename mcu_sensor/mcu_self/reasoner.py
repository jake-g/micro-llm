"""Human-readable holistic self-awareness reasoning engine for ESP32-S3.

Translates whole-chip sensor snapshots into clear, everyday English sentences
that describe overall system state (temperature, processor workload, free
memory, and wireless environment) without parentheses, pipe-delimited machine
labels, or obscure hardware acronyms.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Tuple

from mcu_self import schema
from tinyllm.data.tasks.base import join_clauses
from tinyllm.data.tasks.base import pick

WORST_CASE_SLOTS: Dict[str, str] = {
    "T": "89.9",
    "DT": "+14.9",
    "SD": "12.34",
    "CPU": "100",
    "RAM": "320",
    "MIN": "320",
    "FRAG": "99",
    "PSRAM": "8192",
    "RSSI": "-99",
    "APS": "48",
    "CH": "13",
    "TPS": "29.9",
    "TASKS": "32",
    "RST": "PANIC",
    "UP": "999999",
}


def _key(task: str, slots: Mapping[str, str], salt: str) -> str:
  base = f"{task}|" + " ".join(f"{k}={v}" for k, v in sorted(slots.items()))
  return f"{base}|{salt}" if salt else base


def _fval(slots: Mapping[str, str], name: str, default: float = 0.0) -> float:
  raw = slots.get(name, "NA")
  if raw == "NA":
    return default
  return float(raw)


def _ival(slots: Mapping[str, str], name: str, default: int = 0) -> int:
  raw = slots.get(name, "NA")
  if raw == "NA":
    return default
  return int(raw)


def _temp_summary_clause(temp_c: float, dt_c: float, key: str) -> str:
  if temp_c < 34.0:
    return pick(
        [
            "running nice and cool at {T}C",
            "holding a cool {T}C",
            "staying cool at {T}C",
        ],
        key + ":tcool",
    )
  if temp_c < 45.0:
    if dt_c <= -1.2:
      return pick(
          [
              "cooling down by {DT}C to a comfortable {T}C",
              "settling back to a calm {T}C",
              "easing down {DT}C to {T}C after recent work",
          ],
          key + ":tcooling",
      )
    if dt_c >= 1.2:
      return pick(
          [
              "warming slightly by {DT}C to {T}C",
              "gently warming to {T}C",
          ],
          key + ":twarming",
      )
    return pick(
        [
            "running comfortably at {T}C",
            "holding a steady {T}C",
            "temperature is a calm {T}C",
        ],
        key + ":tsteady",
    )
  if temp_c < 55.0:
    return pick(
        [
            "running mildly warm at {T}C",
            "temperature is {T}C but well within safe limits",
        ],
        key + ":tmild",
    )
  return pick(
      [
          "running warm at {T}C",
          "temperature has climbed to {T}C",
      ],
      key + ":twarm",
  )


def _cpu_and_memory_clause(cpu: int, ram: int, frag: int, key: str) -> str:
  if cpu >= 35:
    return pick(
        [
            (
                "processor load is moderately busy at {CPU}% with {RAM}KB "
                "of free memory"
            ),
            (
                "the processor is {CPU}% active while {RAM}KB of memory "
                "stays free"
            ),
        ],
        key + ":cm_busy",
    )
  if frag >= 22:
    return pick(
        [
            (
                "memory has {RAM}KB free with mild {FRAG}% fragmentation "
                "and {CPU}% processor load"
            ),
            (
                "processor load is a light {CPU}% and {RAM}KB of memory "
                "is free"
            ),
        ],
        key + ":cm_frag",
    )
  if ram >= 150:
    return pick(
        [
            (
                "processor load is a light {CPU}% with a roomy {RAM}KB of "
                "free memory"
            ),
            (
                "plenty of memory is free at {RAM}KB and processor load is "
                "only {CPU}%"
            ),
            (
                "the processor is mostly idle at {CPU}% with {RAM}KB of "
                "free memory"
            ),
        ],
        key + ":cm_roomy",
    )
  return pick(
      [
          "processor load is {CPU}% with {RAM}KB of free memory",
          "{RAM}KB of memory is available at {CPU}% processor load",
      ],
      key + ":cm_norm",
  )


def _wifi_clause(aps: int, rssi: int, key: str) -> str:
  if aps <= 0:
    return pick(
        [
            "no Wi-Fi networks are currently in range",
            "the wireless band is completely quiet right now",
        ],
        key + ":w0",
    )
  if aps == 1:
    if rssi >= -58:
      return pick(
          [
              "one strong Wi-Fi network is nearby",
              "connected to a single strong wireless signal nearby",
          ],
          key + ":w1s",
      )
    return pick(
        [
            "one Wi-Fi network is visible in range",
            "a single wireless network is in range",
        ],
        key + ":w1m",
    )
  if rssi >= -55:
    return pick(
        [
            "wireless signal is strong with {APS} Wi-Fi networks nearby",
            "and {APS} Wi-Fi networks are in range with strong signal",
        ],
        key + ":ws",
    )
  if aps >= 16:
    return pick(
        [
            "the wireless band is busy with {APS} Wi-Fi networks nearby",
            "and {APS} Wi-Fi networks are sharing the airwaves",
        ],
        key + ":wb",
    )
  return pick(
      [
          "and {APS} Wi-Fi networks are in range",
          "with {APS} Wi-Fi networks visible nearby",
      ],
      key + ":wn",
  )


def reason_status(
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Composes a human-readable holistic `MCU` overview sentence."""
  del severity
  key = _key(schema.TASK_STATUS, slots, salt)
  if label == "hw_fault":
    if slots["T"] == "NA" and slots["PSRAM"] == "0":
      return (
          "Both the internal temperature sensor and external memory "
          "are offline."
      )
    if slots["T"] == "NA":
      return join_clauses(
          [
              "the internal temperature sensor stopped responding",
              "though {RAM}KB of main memory is still available",
          ],
          slots,
      )
    return join_clauses(
        [
            "external expansion memory is offline",
            "leaving {RAM}KB of internal memory at {T}C",
        ],
        slots,
    )

  temp_c = _fval(slots, "T", 36.0)
  dt_c = _fval(slots, "DT", 0.0)
  cpu = _ival(slots, "CPU", 4)
  ram = _ival(slots, "RAM", 160)
  frag = _ival(slots, "FRAG", 15)
  psram = _ival(slots, "PSRAM", 540)
  aps = _ival(slots, "APS", 4)
  rssi = _ival(slots, "RSSI", -60)

  if label == "overheat":
    return join_clauses(
        [
            pick(
                [
                    "the chip is overheating at {T}C after rising {DT}C",
                    (
                        "running dangerously hot at {T}C under {CPU}% "
                        "processor load"
                    ),
                ],
                key,
            ),
            (
                "so it needs airflow or lighter work even though {RAM}KB "
                "of memory is free"
            ),
        ],
        slots,
    )
  if label == "mem_critical":
    if ram < 40 and psram < 96:
      return join_clauses(
          [
              (
                  "both internal and external memory are nearly full with "
                  "only {RAM}KB left"
              ),
              "while temperature holds at {T}C",
          ],
          slots,
      )
    if ram < 40:
      return join_clauses(
          [
              "available memory is critically low at {RAM}KB",
              "although the processor stays calm at {T}C and {CPU}% load",
          ],
          slots,
      )
    return join_clauses(
        [
            "external model memory is nearly full with {PSRAM}KB remaining",
            "while internal memory has {RAM}KB free at {T}C",
        ],
        slots,
    )
  if label == "compute_stall":
    return join_clauses(
        [
            "thinking speed has slowed down noticeably",
            "with the processor at {CPU}% load and temperature at {T}C",
        ],
        slots,
    )
  if label == "cpu_pegged":
    return join_clauses(
        [
            (
                "the processor is working very hard at {CPU}% background "
                "load and {T}C"
            ),
            "while {RAM}KB of free memory keeps the system stable",
        ],
        slots,
    )
  if label == "warm_die":
    return join_clauses(
        [
            pick(
                [
                    (
                        "the chip is running warm at {T}C under {CPU}% "
                        "processor load"
                    ),
                    "sustained activity has warmed the chip to {T}C",
                ],
                key,
            ),
            (
                "though {RAM}KB of free memory and {APS} Wi-Fi networks "
                "look steady"
            ),
        ],
        slots,
    )
  if label == "mem_tight":
    if ram < 85:
      return join_clauses(
          [
              "free memory is getting tight at {RAM}KB",
              "but the processor is comfortable at {T}C and {CPU}% load",
          ],
          slots,
      )
    return join_clauses(
        [
            "external memory headroom is narrowing to {PSRAM}KB",
            "while internal memory has {RAM}KB free and temperature is {T}C",
        ],
        slots,
    )
  if label == "high_cpu":
    return join_clauses(
        [
            "background tasks are keeping the processor busy at {CPU}% load",
            "warming the chip to {T}C with {RAM}KB of free memory",
        ],
        slots,
    )
  if label == "slow_infer":
    return join_clauses(
        [
            "response generation is running slower than usual",
            "even though temperature is {T}C and {RAM}KB of memory is free",
        ],
        slots,
    )
  if label == "rf_quiet":
    return join_clauses(
        [
            "no Wi-Fi networks are currently in range",
            (
                "but the chip itself is healthy at {T}C with {RAM}KB of "
                "free memory"
            ),
        ],
        slots,
    )
  if label == "weak_wifi":
    return join_clauses(
        [
            "wireless signal is faint across {APS} distant networks",
            "while the chip runs smoothly at {T}C with {RAM}KB of free memory",
        ],
        slots,
    )
  if label == "fresh_boot":
    return join_clauses(
        [
            pick(
                [
                    (
                        "just booted up {UP} seconds ago and running "
                        "smoothly at {T}C"
                    ),
                    "freshly started {UP} seconds ago at a comfortable {T}C",
                ],
                key,
            ),
            "with {RAM}KB of free memory and {APS} Wi-Fi networks nearby",
        ],
        slots,
    )

  temp_clause = _temp_summary_clause(temp_c, dt_c, key)
  lead = pick(
      [
          "all systems are healthy and " + temp_clause,
          "everything looks healthy, " + temp_clause,
          temp_clause,
      ],
      key + ":nom",
  )
  return join_clauses(
      [
          lead,
          _cpu_and_memory_clause(cpu, ram, frag, key),
          _wifi_clause(aps, rssi, key),
      ],
      slots,
  )


def reason_thermal(
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Composes a human-readable holistic `THERM` sentence."""
  del severity
  key = _key(schema.TASK_THERMAL, slots, salt)
  if label == "tsens_fault":
    return join_clauses(
        [
            "the internal temperature sensor is not returning a reading",
            "though processor load is {CPU}% and {RAM}KB of memory is free",
        ],
        slots,
    )

  temp_c = _fval(slots, "T", 36.0)
  frag = _ival(slots, "FRAG", 15)

  if label == "overheat":
    return join_clauses(
        [
            pick(
                [
                    "temperature has reached a hot {T}C after climbing {DT}C",
                    "the processor is overheating at {T}C with {CPU}% load",
                ],
                key,
            ),
            (
                "so the chip should cool down even though {RAM}KB of "
                "memory is free"
            ),
        ],
        slots,
    )
  if label == "thermal_surge":
    return join_clauses(
        [
            "temperature jumped quickly by {DT}C to {T}C during heavy work",
            "while processor load sits at {CPU}% and {RAM}KB of memory is free",
        ],
        slots,
    )
  if label == "cpu_pegged":
    return join_clauses(
        [
            (
                "both processor cores are heavily loaded at {CPU}% and "
                "holding {T}C"
            ),
            "while memory remains healthy with {RAM}KB free",
        ],
        slots,
    )
  if label == "warm_die":
    return join_clauses(
        [
            (
                "sustained workload has warmed the processor to {T}C at "
                "{CPU}% load"
            ),
            "while {RAM}KB of memory and {APS} Wi-Fi networks stay steady",
        ],
        slots,
    )
  if label == "die_warming":
    return join_clauses(
        [
            (
                "the chip is warming up by {DT}C to {T}C under {CPU}% "
                "processor load"
            ),
            "with {RAM}KB of free memory and {APS} Wi-Fi networks in range",
        ],
        slots,
    )
  if label == "high_cpu":
    return join_clauses(
        [
            (
                "processor activity is elevated at {CPU}% between cycles "
                "and holding {T}C"
            ),
            "while memory stays comfortable with {RAM}KB free",
        ],
        slots,
    )
  if label == "slow_infer":
    return join_clauses(
        [
            (
                "thinking throughput dipped slightly while running at "
                "{T}C and {CPU}% load"
            ),
            "though {RAM}KB of free memory is still available",
        ],
        slots,
    )
  if label == "die_cooling":
    return join_clauses(
        [
            pick(
                [
                    (
                        "cooling back down by {DT}C to a comfortable {T}C "
                        "after the last burst"
                    ),
                    (
                        "temperature eased {DT}C down to {T}C now that the "
                        "processor is at {CPU}%"
                    ),
                ],
                key,
            ),
            "with {RAM}KB of free memory and {APS} Wi-Fi networks nearby",
        ],
        slots,
    )

  if temp_c < 36.0:
    lead = pick(
        [
            (
                "running cool and steady at {T}C with a light {CPU}% "
                "processor load"
            ),
            (
                "temperature is holding a cool {T}C while the processor "
                "idles at {CPU}%"
            ),
        ],
        key + ":ts_cool",
    )
  elif temp_c < 45.0:
    lead = pick(
        [
            (
                "temperature is steady at a comfortable {T}C with {CPU}% "
                "processor load"
            ),
            "holding a calm {T}C with the processor mostly idle at {CPU}%",
        ],
        key + ":ts_comf",
    )
  else:
    lead = pick(
        [
            "holding a steady {T}C under {CPU}% processor load",
            "temperature is stable at {T}C with {CPU}% processor activity",
        ],
        key + ":ts_warm",
    )
  tail = (
      "plenty of free memory at {RAM}KB and {APS} Wi-Fi networks in range"
      if frag < 22
      else (
          "{RAM}KB of free memory with mild fragmentation and {APS} "
          "Wi-Fi networks"
      )
  )
  return join_clauses([lead, tail], slots)


def reason_memory(
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Composes a human-readable holistic `MEM` sentence."""
  del severity
  key = _key(schema.TASK_MEMORY, slots, salt)
  if label == "psram_fault":
    return join_clauses(
        [
            "external model memory is unavailable",
            "leaving {RAM}KB of internal memory while the chip runs at {T}C",
        ],
        slots,
    )

  frag = _ival(slots, "FRAG", 15)
  ram = _ival(slots, "RAM", 160)

  if label == "low_sram":
    return join_clauses(
        [
            pick(
                [
                    (
                        "internal memory is critically low with only "
                        "{RAM}KB remaining"
                    ),
                    "free memory has dropped to a tight {RAM}KB",
                ],
                key,
            ),
            "even though the processor stays calm at {T}C and {CPU}% load",
        ],
        slots,
    )
  if label == "low_psram":
    return join_clauses(
        [
            "external memory is running very low at {PSRAM}KB free",
            "while internal memory has {RAM}KB left and temperature is {T}C",
        ],
        slots,
    )
  if label == "heap_frag":
    if frag >= 55:
      return join_clauses(
          [
              "memory is heavily fragmented at {FRAG}% with {RAM}KB free",
              "though processor temperature remains stable at {T}C",
          ],
          slots,
      )
    return join_clauses(
        [
            "memory fragmentation has crept up to {FRAG}% with {RAM}KB free",
            "while the chip runs smoothly at {T}C and {CPU}% processor load",
        ],
        slots,
    )
  if label == "tight_sram":
    return join_clauses(
        [
            (
                "free memory is down to a modest {RAM}KB across {TASKS} "
                "active tasks"
            ),
            "while temperature stays a comfortable {T}C at {CPU}% load",
        ],
        slots,
    )
  if label == "tight_psram":
    return join_clauses(
        [
            "external memory has narrowed to {PSRAM}KB available",
            "though {RAM}KB of internal memory is free and temperature is {T}C",
        ],
        slots,
    )

  if frag >= 22:
    lead = pick(
        [
            "memory is roomy at {RAM}KB with minor {FRAG}% fragmentation",
            (
                "plenty of memory is available at {RAM}KB with mild "
                "{FRAG}% fragmentation"
            ),
        ],
        key + ":mh_frag",
    )
  elif ram >= 165:
    lead = pick(
        [
            "memory is very healthy with {RAM}KB of free internal space",
            (
                "plenty of free memory is available at {RAM}KB across "
                "{TASKS} tasks"
            ),
        ],
        key + ":mh_wide",
    )
  else:
    lead = pick(
        [
            "memory is healthy with {RAM}KB free and clean layout",
            "internal memory is holding steady at {RAM}KB free",
        ],
        key + ":mh_ok",
    )
  return join_clauses(
      [
          lead,
          (
              "while the chip stays comfortable at {T}C with {CPU}% load "
              "and {APS} Wi-Fi networks"
          ),
      ],
      slots,
  )


def reason_radio(
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Composes a human-readable holistic `RF` wireless and uptime sentence."""
  del severity
  key = _key(schema.TASK_RADIO, slots, salt)
  aps = _ival(slots, "APS", 4)
  up_s = _ival(slots, "UP", 60)
  rst = slots.get("RST", "PWR")

  if label == "crash_recovery":
    cause = "a watchdog reset"
    if rst == "PANIC":
      cause = "an unexpected crash reset"
    elif rst == "BROWN":
      cause = "a brief power dip"
    return join_clauses(
        [
            f"recovering cleanly from {cause} {{UP}} seconds ago",
            "and the chip is now stable at {T}C with {RAM}KB of free memory",
        ],
        slots,
    )
  if label == "rf_quiet":
    return join_clauses(
        [
            (
                "the wireless band is completely quiet with no Wi-Fi "
                "networks in range"
            ),
            (
                "but the chip itself is healthy at {T}C with {RAM}KB of "
                "free memory"
            ),
        ],
        slots,
    )
  if label == "weak_wifi":
    return join_clauses(
        [
            "wireless reception is faint across {APS} distant Wi-Fi networks",
            (
                "though the processor is running smoothly at {T}C with "
                "{RAM}KB of memory"
            ),
        ],
        slots,
    )
  if label == "rf_crowded":
    return join_clauses(
        [
            (
                "the wireless band is crowded with {APS} Wi-Fi networks "
                "on channel {CH}"
            ),
            "while the chip stays cool at {T}C with {RAM}KB of free memory",
        ],
        slots,
    )
  if label == "rf_strong":
    if aps == 1:
      lead = "one strong Wi-Fi network is right nearby on channel {CH}"
    else:
      lead = pick(
          [
              (
                  "wireless signal is strong with {APS} Wi-Fi networks "
                  "nearby on channel {CH}"
              ),
              (
                  "connected to a clear wireless environment with {APS} "
                  "networks nearby"
              ),
          ],
          key + ":rfs",
      )
    tail = (
        "and the chip is running smoothly at {T}C with {RAM}KB of free memory"
        if up_s >= 90
        else "and the chip is healthy at {T}C just {UP} seconds after startup"
    )
    return join_clauses([lead, tail], slots)

  if aps == 1:
    lead = "one Wi-Fi network is in range on channel {CH}"
  else:
    lead = pick(
        [
            (
                "{APS} Wi-Fi networks are in range with clear reception "
                "on channel {CH}"
            ),
            "wireless reception is clear across {APS} nearby Wi-Fi networks",
        ],
        key + ":rfc",
    )
  return join_clauses(
      [
          lead,
          (
              "while the chip runs comfortably at {T}C with {CPU}% load "
              "and {RAM}KB of memory"
          ),
      ],
      slots,
  )


def render_sentence(
    task: str,
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Dispatches to the task-specific holistic reasoner."""
  if task == schema.TASK_STATUS:
    return reason_status(severity, label, slots, salt=salt)
  if task == schema.TASK_THERMAL:
    return reason_thermal(severity, label, slots, salt=salt)
  if task == schema.TASK_MEMORY:
    return reason_memory(severity, label, slots, salt=salt)
  if task == schema.TASK_RADIO:
    return reason_radio(severity, label, slots, salt=salt)
  raise ValueError(f"Unknown task {task!r}")


def all_expected_buckets() -> List[Tuple[str, str, str]]:
  """Returns all 37 `(task, severity, label)` regimes covered by reasoner."""
  return [
      (schema.TASK_STATUS, "fault", "hw_fault"),
      (schema.TASK_STATUS, "alert", "overheat"),
      (schema.TASK_STATUS, "alert", "mem_critical"),
      (schema.TASK_STATUS, "alert", "compute_stall"),
      (schema.TASK_STATUS, "alert", "cpu_pegged"),
      (schema.TASK_STATUS, "warn", "warm_die"),
      (schema.TASK_STATUS, "warn", "mem_tight"),
      (schema.TASK_STATUS, "warn", "high_cpu"),
      (schema.TASK_STATUS, "warn", "slow_infer"),
      (schema.TASK_STATUS, "warn", "rf_quiet"),
      (schema.TASK_STATUS, "warn", "weak_wifi"),
      (schema.TASK_STATUS, "ok", "fresh_boot"),
      (schema.TASK_STATUS, "ok", "nominal"),
      (schema.TASK_THERMAL, "fault", "tsens_fault"),
      (schema.TASK_THERMAL, "alert", "overheat"),
      (schema.TASK_THERMAL, "alert", "thermal_surge"),
      (schema.TASK_THERMAL, "alert", "cpu_pegged"),
      (schema.TASK_THERMAL, "warn", "warm_die"),
      (schema.TASK_THERMAL, "warn", "die_warming"),
      (schema.TASK_THERMAL, "warn", "high_cpu"),
      (schema.TASK_THERMAL, "warn", "slow_infer"),
      (schema.TASK_THERMAL, "ok", "die_cooling"),
      (schema.TASK_THERMAL, "ok", "thermal_steady"),
      (schema.TASK_MEMORY, "fault", "psram_fault"),
      (schema.TASK_MEMORY, "alert", "low_sram"),
      (schema.TASK_MEMORY, "alert", "low_psram"),
      (schema.TASK_MEMORY, "alert", "heap_frag"),
      (schema.TASK_MEMORY, "warn", "tight_sram"),
      (schema.TASK_MEMORY, "warn", "tight_psram"),
      (schema.TASK_MEMORY, "warn", "heap_frag"),
      (schema.TASK_MEMORY, "ok", "heap_healthy"),
      (schema.TASK_RADIO, "alert", "crash_recovery"),
      (schema.TASK_RADIO, "warn", "rf_quiet"),
      (schema.TASK_RADIO, "warn", "weak_wifi"),
      (schema.TASK_RADIO, "warn", "rf_crowded"),
      (schema.TASK_RADIO, "ok", "rf_strong"),
      (schema.TASK_RADIO, "ok", "rf_clear"),
  ]
