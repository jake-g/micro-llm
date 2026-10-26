"""Compositional self-aware reasoning engine for ESP32-S3 telemetry.

Maps fine-grained numeric sub-ranges, trends, CPU load, and cross-subsystem
correlations into natural first-person / agentic status sentences using
`join_clauses`, so the model reasons qualitatively about what is happening
inside the chip rather than merely echoing raw prompt numbers.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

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


def _temp_feel_clause(temp_c: float, dt_c: float, key: str) -> str:
  if temp_c < 34.0:
    return pick(
        [
            "my silicon feels cool at {T}C",
            "die is nice and cool at {T}C",
            "running cool at {T}C",
        ],
        key + ":tcool",
    )
  if temp_c < 45.0:
    if dt_c <= -1.2:
      return pick(
          [
              "die eased {DT}C cooler to {T}C",
              "settling {DT}C down to {T}C",
              "cooling back to a calm {T}C",
          ],
          key + ":tease",
      )
    if dt_c >= 1.2:
      return pick(
          [
              "warming {DT}C to {T}C from recent work",
              "die crept up {DT}C to {T}C",
          ],
          key + ":twarm",
      )
    return pick(
        [
            "my silicon feels comfortable at {T}C",
            "die holding a calm {T}C",
            "comfortable working warmth at {T}C",
        ],
        key + ":tcomf",
    )
  return pick(
      [
          "die is mildly warm at {T}C but safe",
          "warm-normal at {T}C under load",
          "silicon warm at {T}C with safe margin",
      ],
      key + ":twnorm",
  )


def _pace_clause(tps: float, cpu: int, key: str) -> str:
  if cpu >= 20:
    return pick(
        [
            "background tasks busy ({CPU}% CPU)",
            "{CPU}% background CPU active",
        ],
        key + ":cbusy",
    )
  if tps >= 20.0:
    return pick(
        [
            "flying at {TPS} tok/s",
            "streaming briskly at {TPS} tok/s",
        ],
        key + ":pfast",
    )
  if tps >= 16.5:
    return pick(
        [
            "thinking briskly at {TPS} tok/s",
            "pacing smoothly at {TPS} tok/s",
            "cores resting at {CPU}% between {TPS} tok/s bursts",
        ],
        key + ":pgood",
    )
  return pick(
      [
          "steady at {TPS} tok/s",
          "idling cleanly at {CPU}% CPU",
      ],
      key + ":pok",
  )


def _rf_context_clause(aps: int, rssi: int, key: str) -> str:
  if aps == 1:
    if rssi >= -58:
      return pick(
          [
              "one strong AP nearby ({RSSI}dBm)",
              "a single close router at {RSSI}dBm",
          ],
          key + ":rf1s",
      )
    return pick(
        [
            "one lone AP visible at {RSSI}dBm",
            "a single network in range ({RSSI}dBm)",
        ],
        key + ":rf1m",
    )
  if rssi >= -55:
    return pick(
        [
            "strong {RSSI}dBm WiFi ({APS} APs)",
            "close router at {RSSI}dBm ({APS} APs)",
        ],
        key + ":rfs",
    )
  if aps >= 16:
    return pick(
        [
            "busy airwaves ({APS} APs)",
            "{APS} networks sharing the band",
        ],
        key + ":rfb",
    )
  return pick(
      [
          "{APS} WiFi networks in earshot",
          "clear radio floor ({RSSI}dBm, {APS} APs)",
      ],
      key + ":rfm",
  )


def reason_status(
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Composes a self-aware holistic `MCU` status sentence."""
  del severity
  key = _key(schema.TASK_STATUS, slots, salt)
  if label == "hw_fault":
    if slots["T"] == "NA" and slots["PSRAM"] == "0":
      clauses = ["both my die sensor and PSRAM are offline, hardware fault"]
    elif slots["T"] == "NA":
      clauses = [
          pick(
              [
                  "lost my internal die sensor (T={T})",
                  "my thermal sensor stopped responding",
              ],
              key,
          ),
          "PSRAM still has {PSRAM}KB",
      ]
    else:
      clauses = [
          pick(
              [
                  "my external PSRAM pool is missing ({PSRAM}KB)",
                  "PSRAM failed to map ({PSRAM}KB)",
              ],
              key,
          ),
          "only {RAM}KB SRAM left",
      ]
    return join_clauses(clauses, slots)

  temp_c = float(slots["T"])
  dt_c = float(slots["DT"])
  cpu = int(slots["CPU"])
  ram = int(slots["RAM"])
  psram = int(slots["PSRAM"])
  tps = float(slots["TPS"])
  aps = int(slots["APS"])
  up_s = int(slots["UP"])
  rssi = -100 if slots["RSSI"] == "NA" else int(slots["RSSI"])

  clauses: List[str] = []
  if label == "overheat":
    clauses.append(
        pick(
            [
                "my silicon is overheating at {T}C ({DT}C)",
                "critical die heat at {T}C ({DT}C)",
                "running dangerously hot at {T}C",
            ],
            key,
        )
    )
    clauses.append(
        pick(["need airflow or lighter load", "shed compute right away"], key)
    )
  elif label == "mem_critical":
    if ram < 40 and psram < 96:
      clauses.append("both SRAM ({RAM}KB) and PSRAM ({PSRAM}KB) are starved")
    elif ram < 40:
      clauses.append(
          pick(
              [
                  "internal SRAM is nearly exhausted at {RAM}KB",
                  "dangerously low {RAM}KB SRAM left for DMA",
              ],
              key,
          )
      )
      clauses.append("PSRAM has {PSRAM}KB")
    else:
      clauses.append(
          pick(
              [
                  "external PSRAM is nearly full ({PSRAM}KB left)",
                  "starved for PSRAM at {PSRAM}KB remaining",
              ],
              key,
          )
      )
      clauses.append("SRAM has {RAM}KB")
  elif label == "compute_stall":
    clauses.append(
        pick(
            [
                "my inference crawled to {TPS} tok/s",
                "compute pipeline is stalling at {TPS} tok/s",
                "token generation bogged down to {TPS} tok/s",
            ],
            key,
        )
    )
    clauses.append(
        "cores busy at {CPU}%" if cpu >= 50 else "check PSRAM bus or clock"
    )
  elif label == "cpu_pegged":
    clauses.append(
        pick(
            [
                "my cores are pegged at {CPU}% background load",
                "heavy {CPU}% CPU load is starving idle time",
                "dual-core CPU saturated at {CPU}% between thoughts",
            ],
            key,
        )
    )
    clauses.append("die at {T}C")
  elif label == "warm_die":
    clauses.append(
        pick(
            [
                "my silicon is getting hot at {T}C ({DT}C)",
                "running noticeably hot at {T}C ({DT}C)",
                "sustained work pushed my die to {T}C",
            ],
            key,
        )
    )
    clauses.append(
        "warming fast" if dt_c >= 2.0 else "still holding {TPS} tok/s"
    )
  elif label == "mem_tight":
    if ram < 85:
      clauses.append(
          pick(
              [
                  "internal SRAM is getting tight at {RAM}KB",
                  "narrow {RAM}KB SRAM margin with WiFi active",
              ],
              key,
          )
      )
      clauses.append("{PSRAM}KB PSRAM free")
    else:
      clauses.append(
          pick(
              [
                  "PSRAM headroom narrowed to {PSRAM}KB after weights",
                  "tight {PSRAM}KB PSRAM reserve left",
              ],
              key,
          )
      )
      clauses.append("SRAM comfortable at {RAM}KB")
  elif label == "high_cpu":
    clauses.append(
        pick(
            [
                "background tasks are eating {CPU}% CPU while idle",
                "elevated {CPU}% CPU activity between generations",
                "my cores stay {CPU}% busy even at rest",
            ],
            key,
        )
    )
    clauses.append("pacing {TPS} tok/s at {T}C")
  elif label == "slow_infer":
    clauses.append(
        pick(
            [
                "my thoughts feel sluggish at {TPS} tok/s",
                "decode pace dipped to {TPS} tok/s",
                "running slower than usual at {TPS} tok/s",
            ],
            key,
        )
    )
    clauses.append("die calm at {T}C ({CPU}% CPU)")
  elif label == "rf_quiet":
    clauses.append(
        pick(
            [
                "radio band is silent ({APS} APs)",
                "no WiFi beacons in range",
                "airwaves are completely quiet",
            ],
            key,
        )
    )
    clauses.append(
        pick(
            [
                "running self-contained at {TPS} tok/s",
                "thinking locally at {T}C and {TPS} tok/s",
            ],
            key,
        )
    )
  elif label == "weak_wifi":
    if aps == 1:
      clauses.append("only a faint {RSSI}dBm AP on the fringe")
    else:
      clauses.append(
          pick(
              [
                  "WiFi signals are faint ({RSSI}dBm across {APS} APs)",
                  "distant RF reception peaking at {RSSI}dBm",
              ],
              key,
          )
      )
    clauses.append("local compute fine at {TPS} tok/s")
  elif label == "fresh_boot":
    clauses.append(
        pick(
            [
                "just woke up {UP}s ago",
                "freshly booted {UP}s ago",
                "online {UP}s after reset",
            ],
            key,
        )
    )
    clauses.append(_temp_feel_clause(temp_c, dt_c, key))
    clauses.append(_pace_clause(tps, cpu, key))
  else:
    lead_choice = pick(["temp_first", "pace_first", "mem_first"], key + ":ord")
    if lead_choice == "pace_first":
      clauses.append(_pace_clause(tps, cpu, key))
      clauses.append(_temp_feel_clause(temp_c, dt_c, key))
    elif lead_choice == "mem_first":
      clauses.append(_temp_feel_clause(temp_c, dt_c, key))
      clauses.append(
          "roomy {RAM}KB SRAM"
          if ram >= 145
          else "{RAM}KB SRAM and {PSRAM}KB PSRAM free"
      )
      clauses.append(_pace_clause(tps, cpu, key))
    else:
      clauses.append(_temp_feel_clause(temp_c, dt_c, key))
      clauses.append(_rf_context_clause(aps, rssi, key))
      if up_s >= 3600:
        clauses.append("steady for {UP}s")
  return join_clauses(clauses, slots)


def reason_thermal(
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Composes a self-aware `THERM` thermal & CPU reasoning sentence."""
  del severity
  key = _key(schema.TASK_THERMAL, slots, salt)
  if label == "tsens_fault":
    return join_clauses(
        [
            pick(
                [
                    "my internal SAR die sensor returned {T}",
                    "lost silicon temperature readout (T={T})",
                    "on-chip thermal sensor is offline",
                ],
                key,
            ),
            "pacing {TPS} tok/s across {TASKS} tasks",
        ],
        slots,
    )

  temp_c = float(slots["T"])
  dt_c = float(slots["DT"])
  sd_c = float(slots["SD"])
  cpu = int(slots["CPU"])
  tps = float(slots["TPS"])
  clauses: List[str] = []

  if label == "overheat":
    clauses.append(
        pick(
            [
                "my die crossed safe limits at {T}C ({DT}C)",
                "overheating at {T}C with {SD}C spread",
                "silicon dangerously hot at {T}C",
            ],
            key,
        )
    )
    clauses.append("pause heavy SIMD or add airflow")
  elif label == "thermal_surge":
    clauses.append(
        pick(
            [
                "fast {DT}C heat spike pushed my die to {T}C",
                "rapid thermal surge ({DT}C) to {T}C",
                "my silicon jumped {DT}C to {T}C under load",
            ],
            key,
        )
    )
    clauses.append("spread widened to {SD}C")
  elif label == "cpu_pegged":
    clauses.append(
        pick(
            [
                "cores pegged at {CPU}% across {TASKS} tasks",
                "heavy {CPU}% background CPU load heating die to {T}C",
                "saturated {CPU}% CPU utilization between thoughts",
            ],
            key,
        )
    )
  elif label == "warm_die":
    clauses.append(
        pick(
            [
                "sustained compute keeps my die warm at {T}C",
                "silicon running hot-warm at {T}C ({DT}C)",
                "package holding elevated warmth at {T}C",
            ],
            key,
        )
    )
    clauses.append("pacing {TPS} tok/s ({CPU}% idle CPU)")
  elif label == "die_warming":
    clauses.append(
        pick(
            [
                "my die is climbing ({DT}C to {T}C) from active work",
                "warming {DT}C to {T}C as radio and SIMD run",
                "noticeable {DT}C heat rise to {T}C",
            ],
            key,
        )
    )
    clauses.append("watching if it plateaus")
  elif label == "high_cpu":
    clauses.append(
        pick(
            [
                "background work is holding CPU at {CPU}% ({TASKS} tasks)",
                "busy {CPU}% idle-window CPU load with die at {T}C",
                "{TASKS} RTOS tasks keeping CPU at {CPU}%",
            ],
            key,
        )
    )
  elif label == "slow_infer":
    clauses.append(
        pick(
            [
                "decode slowed to {TPS} tok/s though die is calm at {T}C",
                "sluggish {TPS} tok/s across {TASKS} tasks despite normal {T}C",
                "compute lagging at {TPS} tok/s, not thermal ({T}C)",
            ],
            key,
        )
    )
  elif label == "die_cooling":
    clauses.append(
        pick(
            [
                "my die cooled {DT}C down to {T}C after the burst",
                "shedding heat nicely ({DT}C to {T}C)",
                "post-burst cooldown brought silicon {DT}C to {T}C",
                "package relaxing {DT}C back to {T}C",
            ],
            key,
        )
    )
    clauses.append(_pace_clause(tps, cpu, key))
  else:
    if abs(dt_c) <= 0.3 and sd_c <= 0.25:
      clauses.append(
          pick(
              [
                  "rock-steady thermal balance at {T}C (SD {SD}C)",
                  "holding a flat {T}C equilibrium ({DT}C)",
                  "zero thermal drift at {T}C across {TASKS} tasks",
              ],
              key,
          )
      )
    elif temp_c < 35.0:
      clauses.append("cool steady silicon at {T}C ({DT}C)")
    elif temp_c >= 46.0:
      clauses.append("warm but steady equilibrium at {T}C (SD {SD}C)")
    else:
      clauses.append(
          pick(
              [
                  "comfortable {T}C thermal balance (SD {SD}C)",
                  "die settled nicely at {T}C ({DT}C)",
              ],
              key,
          )
      )
    clauses.append(_pace_clause(tps, cpu, key))
  return join_clauses(clauses, slots)


def reason_memory(
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Composes a self-aware `MEM` SRAM, PSRAM, and fragmentation sentence."""
  key = _key(schema.TASK_MEMORY, slots, salt)
  ram = int(slots["RAM"])
  min_kb = int(slots["MIN"])
  frag = int(slots["FRAG"])
  psram = int(slots["PSRAM"])
  clauses: List[str] = []

  if label == "psram_fault":
    clauses.append(
        pick(
            [
                "my quad PSRAM pool is offline ({PSRAM}KB)",
                "external SPI RAM failed to mount ({PSRAM}KB)",
                "zero PSRAM available ({PSRAM}KB), weights cannot stage",
            ],
            key,
        )
    )
    clauses.append("{RAM}KB internal SRAM left")
  elif label == "low_sram":
    clauses.append(
        pick(
            [
                "starved for internal SRAM at {RAM}KB (floor {MIN}KB)",
                "critical {RAM}KB SRAM left, WiFi and DMA at risk",
                "internal heap dropped to {RAM}KB (min {MIN}KB)",
            ],
            key,
        )
    )
  elif label == "low_psram":
    clauses.append(
        pick(
            [
                "external PSRAM is nearly full ({PSRAM}KB left)",
                "tensor pool down to {PSRAM}KB PSRAM remaining",
                "critical {PSRAM}KB PSRAM headroom",
            ],
            key,
        )
    )
    clauses.append("internal SRAM ok at {RAM}KB")
  elif label == "heap_frag" and severity == "alert":
    clauses.append(
        pick(
            [
                "my internal SRAM is badly splintered ({FRAG}% frag)",
                "severe {FRAG}% heap fragmentation despite {RAM}KB total",
                "contiguous SRAM starved by {FRAG}% fragmentation",
            ],
            key,
        )
    )
    clauses.append("large DMA allocs may fail")
  elif label == "tight_sram":
    clauses.append(
        pick(
            [
                "internal SRAM tightened to {RAM}KB (dipped to {MIN}KB)",
                "modest {RAM}KB SRAM margin across {TASKS} tasks",
                "keeping DMA lean with {RAM}KB SRAM free (min {MIN}KB)",
            ],
            key,
        )
    )
    clauses.append("PSRAM has {PSRAM}KB")
  elif label == "tight_psram":
    clauses.append(
        pick(
            [
                "PSRAM reserve is narrow at {PSRAM}KB after model load",
                "tight {PSRAM}KB SPI RAM left, avoiding big buffers",
                "only {PSRAM}KB PSRAM margin beside weights",
            ],
            key,
        )
    )
    clauses.append("SRAM roomy at {RAM}KB")
  elif label == "heap_frag":
    clauses.append(
        pick(
            [
                "internal heap is splintering ({FRAG}% frag, {RAM}KB free)",
                "fragmentation climbed to {FRAG}% across {TASKS} tasks",
                "scattered SRAM blocks ({FRAG}% frag), largest chunk shrinking",
            ],
            key,
        )
    )
  else:
    if ram >= 150:
      clauses.append(
          pick(
              [
                  "plenty of SRAM at {RAM}KB",
                  "roomy {RAM}KB internal heap",
                  "generous {RAM}KB SRAM free",
              ],
              key,
          )
      )
    else:
      clauses.append(
          pick(
              [
                  "healthy {RAM}KB SRAM free",
                  "solid {RAM}KB internal margin",
              ],
              key,
          )
      )
    if frag >= 22:
      clauses.append(
          pick(
              [
                  "though fragmentation crept to {FRAG}%",
                  "mild {FRAG}% scatter worth watching",
              ],
              key + ":fwatch",
          )
      )
    elif ram - min_kb >= 40:
      clauses.append("survived an earlier dip to {MIN}KB")
    elif psram >= 1000:
      clauses.append("vast {PSRAM}KB PSRAM open")
    else:
      clauses.append("{PSRAM}KB PSRAM free ({FRAG}% frag)")
  return join_clauses(clauses, slots)


def reason_radio(
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Composes a self-aware `RF` Wi-Fi spectrum & boot-cause sentence."""
  del severity
  key = _key(schema.TASK_RADIO, slots, salt)
  aps = int(slots["APS"])
  rssi = -100 if slots["RSSI"] == "NA" else int(slots["RSSI"])
  rst = slots["RST"]
  up_s = int(slots["UP"])
  clauses: List[str] = []

  if label == "crash_recovery":
    clauses.append(
        pick(
            [
                "I recovered from a {RST} reset {UP}s ago",
                "back online {UP}s after an abnormal {RST} reboot",
                "unexpected {RST} fault reset {UP}s ago, watching stability",
            ],
            key,
        )
    )
    clauses.append(
        "airwaves silent" if aps == 0 else "seeing {APS} APs on ch {CH}"
    )
  elif label == "rf_quiet":
    clauses.append(
        pick(
            [
                "airwaves are silent ({APS} APs found)",
                "no WiFi carriers detected on scan",
                "shielded or remote spot with {APS} APs",
            ],
            key,
        )
    )
    clauses.append(
        "booted via {RST} {UP}s ago"
        if up_s < 90
        else "operating purely offline"
    )
  elif label == "weak_wifi":
    if aps == 1:
      clauses.append(
          pick(
              [
                  "just one faint AP barely audible at {RSSI}dBm on ch {CH}",
                  "a lone distant beacon at {RSSI}dBm (ch {CH})",
              ],
              key,
          )
      )
    else:
      clauses.append(
          pick(
              [
                  "all {APS} visible APs are faint (best {RSSI}dBm ch {CH})",
                  "fringe WiFi coverage peaking at {RSSI}dBm ({APS} APs)",
                  "heavy path loss, strongest beacon is {RSSI}dBm on ch {CH}",
              ],
              key,
          )
      )
  elif label == "rf_crowded":
    clauses.append(
        pick(
            [
                "busy spectrum with {APS} competing APs ({RSSI}dBm ch {CH})",
                "congested WiFi band, {APS} beacons crowded near ch {CH}",
                "noisy neighborhood with {APS} networks, peak {RSSI}dBm",
            ],
            key,
        )
    )
  elif label == "rf_strong":
    if aps == 1:
      clauses.append(
          pick(
              [
                  "one strong router right nearby at {RSSI}dBm on ch {CH}",
                  "a lone booming {RSSI}dBm AP on ch {CH}, peaceful band",
              ],
              key,
          )
      )
    else:
      clauses.append(
          pick(
              [
                  "strong nearby router at {RSSI}dBm on ch {CH} ({APS} APs)",
                  "crisp {RSSI}dBm signal on ch {CH} ({APS} networks around)",
                  "close WiFi link ({RSSI}dBm ch {CH}) among {APS} APs",
              ],
              key,
          )
      )
    if up_s < 90 and rst in ("USB", "SW"):
      clauses.append("fresh {RST} boot")
  else:
    if aps == 1:
      clauses.append(
          pick(
              [
                  "one clean AP at {RSSI}dBm on ch {CH}, quiet band",
                  "a single steady network ({RSSI}dBm ch {CH}) in range",
              ],
              key,
          )
      )
    elif rssi >= -64:
      clauses.append(
          pick(
              [
                  "solid {RSSI}dBm signal on ch {CH} across {APS} APs",
                  "clear indoor coverage ({APS} APs, best {RSSI}dBm ch {CH})",
              ],
              key,
          )
      )
    else:
      clauses.append(
          pick(
              [
                  "moderate {RSSI}dBm reception on ch {CH} ({APS} APs)",
                  "usable mid-range signal ({RSSI}dBm ch {CH}, {APS} APs)",
              ],
              key,
          )
      )
    if up_s < 90:
      clauses.append("booted via {RST}")
  return join_clauses(clauses, slots)


REASONERS = {
    schema.TASK_STATUS: reason_status,
    schema.TASK_THERMAL: reason_thermal,
    schema.TASK_MEMORY: reason_memory,
    schema.TASK_RADIO: reason_radio,
}


def render_sentence(
    task: str,
    severity: str,
    label: str,
    slots: Mapping[str, str],
    salt: str = "",
) -> str:
  """Dispatches to the task's compositional self-aware reasoner."""
  return REASONERS[task](severity, label, slots, salt=salt)


def all_expected_buckets() -> Sequence[Tuple[str, str, str]]:
  """Returns all 37 `(task, severity, label)` buckets defined by the schema."""
  return (
      (schema.TASK_STATUS, "ok", "nominal"),
      (schema.TASK_STATUS, "ok", "fresh_boot"),
      (schema.TASK_STATUS, "warn", "warm_die"),
      (schema.TASK_STATUS, "warn", "mem_tight"),
      (schema.TASK_STATUS, "warn", "high_cpu"),
      (schema.TASK_STATUS, "warn", "slow_infer"),
      (schema.TASK_STATUS, "warn", "rf_quiet"),
      (schema.TASK_STATUS, "warn", "weak_wifi"),
      (schema.TASK_STATUS, "alert", "overheat"),
      (schema.TASK_STATUS, "alert", "mem_critical"),
      (schema.TASK_STATUS, "alert", "compute_stall"),
      (schema.TASK_STATUS, "alert", "cpu_pegged"),
      (schema.TASK_STATUS, "fault", "hw_fault"),
      (schema.TASK_THERMAL, "ok", "thermal_steady"),
      (schema.TASK_THERMAL, "ok", "die_cooling"),
      (schema.TASK_THERMAL, "warn", "die_warming"),
      (schema.TASK_THERMAL, "warn", "warm_die"),
      (schema.TASK_THERMAL, "warn", "high_cpu"),
      (schema.TASK_THERMAL, "warn", "slow_infer"),
      (schema.TASK_THERMAL, "alert", "thermal_surge"),
      (schema.TASK_THERMAL, "alert", "overheat"),
      (schema.TASK_THERMAL, "alert", "cpu_pegged"),
      (schema.TASK_THERMAL, "fault", "tsens_fault"),
      (schema.TASK_MEMORY, "ok", "heap_healthy"),
      (schema.TASK_MEMORY, "warn", "tight_sram"),
      (schema.TASK_MEMORY, "warn", "tight_psram"),
      (schema.TASK_MEMORY, "warn", "heap_frag"),
      (schema.TASK_MEMORY, "alert", "heap_frag"),
      (schema.TASK_MEMORY, "alert", "low_sram"),
      (schema.TASK_MEMORY, "alert", "low_psram"),
      (schema.TASK_MEMORY, "fault", "psram_fault"),
      (schema.TASK_RADIO, "ok", "rf_strong"),
      (schema.TASK_RADIO, "ok", "rf_clear"),
      (schema.TASK_RADIO, "warn", "rf_crowded"),
      (schema.TASK_RADIO, "warn", "weak_wifi"),
      (schema.TASK_RADIO, "warn", "rf_quiet"),
      (schema.TASK_RADIO, "alert", "crash_recovery"),
  )
