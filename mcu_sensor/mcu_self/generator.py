"""Physical episode & regime generator for standalone ESP32-S3 self-awareness.

Combines realistic multi-step board lifecycle trajectories (cold boot warm-up,
periodic Wi-Fi scan thermal bumps and cooldowns, enclosure heat soak, gradual
SRAM fragmentation creep, CPU load spikes, RF roaming, and crash recovery) with
targeted boundary regimes so the model learns genuine sub-range reasoning.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import random
from typing import Callable, Dict, List, Optional, Tuple

from mcu_self import reasoner
from mcu_self import schema
from tinyllm.data.tasks.base import Example
from tinyllm.data.tasks.base import make_target

logger = logging.getLogger(__name__)

DATA_SOURCE = "esp32s3_self"
DEFAULT_SEED = 20261025
DEFAULT_PER_TASK = 10000

_EPOCH = dt.datetime(2026, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
_STEP_SECONDS = 10
_WIFI_CHANNELS = (1, 1, 2, 3, 6, 6, 6, 8, 9, 10, 11, 11, 13)
_NORMAL_RESETS = ("PWR", "USB", "EXT", "SW")
_CRASH_RESETS = ("WDT", "PANIC", "BROWN")


def _iso_pair(index: int) -> Tuple[str, str]:
  """Returns strictly non-overlapping `(t_start, t_end)` ISO timestamps."""
  start = _EPOCH + dt.timedelta(seconds=index * _STEP_SECONDS)
  end = start + dt.timedelta(seconds=_STEP_SECONDS - 1)
  return (
      start.strftime("%Y-%m-%dT%H:%M:%SZ"),
      end.strftime("%Y-%m-%dT%H:%M:%SZ"),
  )


def _sample_healthy_psram(rng: random.Random) -> int:
  """Samples free PSRAM across 2 MB (Waveshare) and 8 MB ESP32-S3 boards."""
  if rng.random() < 0.72:
    return rng.randint(260, 880)
  return rng.randint(1200, 7400)


def _simulate_lifecycle_episode(
    rng: random.Random,
    length: int = 24,
) -> List[schema.ChipState]:
  """Simulates a realistic multi-step physical lifecycle on an ESP32-S3."""
  ambient_c = rng.uniform(24.0, 33.0)
  equil_c = ambient_c + rng.uniform(11.0, 16.0)
  crash_boot = rng.random() < 0.14
  rst = rng.choice(_CRASH_RESETS if crash_boot else _NORMAL_RESETS)
  up_s = rng.randint(2, 20) if rng.random() < 0.35 else rng.randint(25, 18000)
  temp_c = (
      ambient_c + rng.uniform(2.0, 6.0)
      if up_s < 25
      else equil_c + rng.uniform(-1.5, 1.5)
  )
  ring: List[float] = [temp_c]
  psram_base = _sample_healthy_psram(rng)
  ram_base = rng.randint(125, 210)
  min_kb = ram_base - rng.randint(12, 36)
  frag = rng.randint(8, 28)
  aps = rng.choice([0, 1, rng.randint(2, 9), rng.randint(10, 26)])
  ch = 0 if aps == 0 else rng.choice(_WIFI_CHANNELS)
  rssi_base = -100 if aps == 0 else rng.randint(-84, -42)
  tasks = rng.randint(9, 15)

  story = rng.choice([
      "desk_normal",
      "scan_pulses",
      "enclosure_soak",
      "heap_creep",
      "cpu_storm",
      "rf_walk",
  ])
  states: List[schema.ChipState] = []
  for step in range(length):
    scan_bump = 2.2 if (step % 4 == 0 and aps >= 0) else -0.6
    if story == "enclosure_soak":
      target_t = equil_c + min(34.0, step * 1.6)
    elif story == "scan_pulses":
      target_t = equil_c + (3.2 if step % 4 == 0 else -1.2)
    else:
      target_t = equil_c + scan_bump * 0.4
    temp_c += 0.38 * (target_t - temp_c) + rng.uniform(-0.35, 0.35)
    temp_c = round(max(22.0, min(86.0, temp_c)), 1)
    ring.append(temp_c)
    if len(ring) > 12:
      ring.pop(0)
    mean_t = sum(ring) / len(ring)
    sd_c = round(math.sqrt(sum((x - mean_t) ** 2 for x in ring) / len(ring)), 2)
    dt_c = round(temp_c - ring[0], 1)

    cpu_pct = rng.randint(2, 11)
    tps = round(rng.uniform(17.4, 20.6), 1)
    if story == "cpu_storm" and step >= 6:
      cpu_pct = min(98, 35 + step * 3 + rng.randint(-4, 6))
      tps = round(max(4.5, 19.0 - (cpu_pct - 25) * 0.16), 1)
    elif step % 4 == 0 and rng.random() < 0.35:
      cpu_pct = rng.randint(16, 32)

    if story == "heap_creep":
      ram_kb = max(18, ram_base - step * 5)
      min_kb = min(min_kb, ram_kb - rng.randint(0, 6))
      frag = min(84, frag + rng.randint(1, 3))
    else:
      ram_kb = max(45, ram_base + rng.randint(-6, 6))
      min_kb = min(min_kb, ram_kb)
      frag = max(4, min(34, frag + rng.randint(-1, 1)))

    if story == "rf_walk":
      if step < 8:
        aps = max(1, aps)
        ch = ch or 6
        rssi: Optional[int] = max(-54, rssi_base)
      elif step < 16:
        aps = max(1, aps)
        ch = ch or 6
        rssi = rng.randint(-88, -76)
      else:
        aps = 0
        ch = 0
        rssi = None
    else:
      jitter = rssi_base + rng.randint(-3, 3)
      rssi = None if aps == 0 else max(-95, min(-32, jitter))

    states.append(
        schema.ChipState(
            temp_c=temp_c,
            dt_c=dt_c,
            sd_c=sd_c,
            cpu_pct=cpu_pct,
            ram_kb=ram_kb,
            min_kb=max(8, min_kb),
            frag_pct=frag,
            psram_kb=psram_base,
            rssi_dbm=rssi,
            aps=aps,
            channel=0 if aps == 0 else ch,
            tps=tps,
            tasks=tasks,
            rst=rst,
            up_s=up_s,
        )
    )
    up_s += rng.randint(6, 9)
  return states


def _sample_regime_state(rng: random.Random, regime: str) -> schema.ChipState:
  """Samples a `ChipState` targeted at a specific regime or boundary."""
  temp_c: Optional[float] = round(rng.uniform(29.0, 51.5), 1)
  dt_c = round(rng.uniform(-1.6, 1.8), 1)
  sd_c = round(rng.uniform(0.0, 0.95), 2)
  cpu_pct = rng.randint(2, 14) if rng.random() < 0.8 else rng.randint(15, 36)
  ram_kb = rng.randint(100, 230)
  min_kb = max(58, ram_kb - rng.randint(4, 48))
  frag_pct = rng.randint(4, 29)
  psram_kb = _sample_healthy_psram(rng)
  aps = rng.choice([1, rng.randint(2, 8), rng.randint(9, 16)])
  rssi_dbm: Optional[int] = rng.randint(-75, -38)
  channel = rng.choice(_WIFI_CHANNELS)
  tps = round(rng.uniform(15.2, 23.4), 1)
  tasks = rng.randint(8, 16)
  rst = rng.choice(_NORMAL_RESETS)
  up_s = rng.randint(26, 86400)

  if regime == "nominal":
    if rng.random() < 0.25:
      dt_c = 0.0
      sd_c = 0.0
  elif regime == "flat_thermal":
    temp_c = round(rng.uniform(28.0, 53.5), 1)
    dt_c = 0.0
    sd_c = 0.0
  elif regime == "fresh_boot":
    up_s = rng.randint(1, 24)
    dt_c = round(rng.uniform(-0.4, 1.4), 1)
    sd_c = round(rng.uniform(0.0, 0.35), 2)
  elif regime == "die_cooling":
    temp_c = round(rng.uniform(31.0, 54.4), 1)
    dt_c = round(rng.uniform(-7.5, -2.0), 1)
    sd_c = round(rng.uniform(0.45, 2.60), 2)
  elif regime == "die_warming":
    temp_c = round(rng.uniform(35.0, 54.8), 1)
    dt_c = round(rng.uniform(2.5, 7.2), 1)
    sd_c = round(rng.uniform(0.55, 2.80), 2)
  elif regime == "warm_die":
    temp_c = round(rng.uniform(55.0, 69.5), 1)
    dt_c = round(rng.uniform(-1.8, 1.9), 1)
    sd_c = round(rng.uniform(0.10, 1.40), 2)
  elif regime == "thermal_surge":
    temp_c = round(rng.uniform(58.0, 69.8), 1)
    dt_c = round(rng.uniform(2.0, 9.5), 1)
    sd_c = round(rng.uniform(0.75, 3.40), 2)
  elif regime == "overheat":
    temp_c = round(rng.uniform(70.0, 86.5), 1)
    dt_c = round(rng.uniform(0.2, 8.5), 1)
    sd_c = round(rng.uniform(0.30, 3.20), 2)
  elif regime == "high_cpu":
    cpu_pct = rng.randint(45, 79)
  elif regime == "cpu_pegged":
    cpu_pct = rng.randint(80, 100)
  elif regime == "tight_sram":
    ram_kb = rng.randint(42, 84)
    min_kb = rng.randint(26, min(ram_kb, 54))
  elif regime == "tight_psram":
    psram_kb = rng.randint(98, 238)
  elif regime == "frag_warn":
    frag_pct = rng.randint(30, 54)
  elif regime == "frag_alert":
    frag_pct = rng.randint(55, 88)
  elif regime == "low_sram":
    ram_kb = rng.randint(12, 39)
    min_kb = rng.randint(6, min(ram_kb, 23))
  elif regime == "low_psram":
    psram_kb = rng.randint(8, 95)
  elif regime == "slow_infer":
    tps = round(rng.uniform(8.1, 13.4), 1)
  elif regime == "compute_stall":
    tps = round(rng.uniform(1.8, 7.9), 1)
  elif regime == "rf_strong":
    aps = rng.choice([1, rng.randint(2, 16)])
    rssi_dbm = rng.randint(-55, -32)
  elif regime == "rf_clear":
    aps = rng.choice([1, rng.randint(2, 17)])
    rssi_dbm = rng.randint(-78, -56)
  elif regime == "rf_crowded":
    aps = rng.randint(18, 42)
    rssi_dbm = rng.randint(-76, -40)
  elif regime == "weak_wifi":
    aps = rng.choice([1, rng.randint(2, 14)])
    rssi_dbm = rng.randint(-94, -79)
  elif regime == "rf_quiet":
    aps = 0
    rssi_dbm = None
    channel = 0
  elif regime == "crash_recovery":
    rst = rng.choice(_CRASH_RESETS)
    up_s = rng.randint(2, 89)
    if rng.random() < 0.25:
      aps = 0
      rssi_dbm = None
      channel = 0
  elif regime == "tsens_fault":
    temp_c = None
    dt_c = 0.0
    sd_c = 0.0
  elif regime == "psram_fault":
    psram_kb = 0
  else:
    raise ValueError(f"unknown regime {regime!r}")

  return schema.ChipState(
      temp_c=temp_c,
      dt_c=dt_c,
      sd_c=sd_c,
      cpu_pct=cpu_pct,
      ram_kb=ram_kb,
      min_kb=min_kb,
      frag_pct=frag_pct,
      psram_kb=psram_kb,
      rssi_dbm=rssi_dbm,
      aps=aps,
      channel=channel,
      tps=tps,
      tasks=tasks,
      rst=rst,
      up_s=up_s,
  )


_TASK_SPECS: Dict[
    str,
    Tuple[
        Callable[[schema.ChipState], Tuple[str, Dict[str, str]]],
        Callable[[Dict[str, str]], Tuple[str, str]],
        Tuple[Tuple[str, float], ...],
    ],
] = {
    schema.TASK_STATUS: (
        schema.render_status,
        schema.classify_status,
        (
            ("nominal", 0.18),
            ("flat_thermal", 0.06),
            ("fresh_boot", 0.07),
            ("warm_die", 0.08),
            ("tight_sram", 0.05),
            ("tight_psram", 0.05),
            ("high_cpu", 0.07),
            ("slow_infer", 0.07),
            ("rf_quiet", 0.06),
            ("weak_wifi", 0.06),
            ("overheat", 0.05),
            ("low_sram", 0.03),
            ("low_psram", 0.03),
            ("compute_stall", 0.05),
            ("cpu_pegged", 0.05),
            ("tsens_fault", 0.02),
            ("psram_fault", 0.02),
        ),
    ),
    schema.TASK_THERMAL: (
        schema.render_thermal,
        schema.classify_thermal,
        (
            ("nominal", 0.15),
            ("flat_thermal", 0.11),
            ("die_cooling", 0.12),
            ("die_warming", 0.11),
            ("warm_die", 0.10),
            ("high_cpu", 0.09),
            ("slow_infer", 0.08),
            ("thermal_surge", 0.08),
            ("overheat", 0.06),
            ("cpu_pegged", 0.06),
            ("tsens_fault", 0.04),
        ),
    ),
    schema.TASK_MEMORY: (
        schema.render_memory,
        schema.classify_memory,
        (
            ("nominal", 0.25),
            ("tight_sram", 0.13),
            ("tight_psram", 0.13),
            ("frag_warn", 0.12),
            ("frag_alert", 0.10),
            ("low_sram", 0.11),
            ("low_psram", 0.11),
            ("psram_fault", 0.05),
        ),
    ),
    schema.TASK_RADIO: (
        schema.render_radio,
        schema.classify_radio,
        (
            ("rf_strong", 0.21),
            ("rf_clear", 0.22),
            ("rf_crowded", 0.15),
            ("weak_wifi", 0.15),
            ("rf_quiet", 0.14),
            ("crash_recovery", 0.13),
        ),
    ),
}


def build_example(
    task: str,
    state: schema.ChipState,
    series: str,
    step_idx: int,
    salt: str = "",
) -> Example:
  """Builds one `Example` for `task` from a `ChipState` snapshot."""
  renderer, classifier, _ = _TASK_SPECS[task]
  prompt, slots = renderer(state)
  severity, label = classifier(slots)
  sentence = reasoner.render_sentence(task, severity, label, slots, salt=salt)
  target = make_target(task, severity, label, sentence)
  t_start, t_end = _iso_pair(step_idx)
  return Example(
      task=task,
      prompt=prompt,
      target=target,
      slots=slots,
      severity=severity,
      label=label,
      source="rules",
      data_source=DATA_SOURCE,
      series=series,
      t_start=t_start,
      t_end=t_end,
  )


def generate_examples(
    per_task: int = DEFAULT_PER_TASK,
    seed: int = DEFAULT_SEED,
    streams_per_task: int = 8,
) -> List[Example]:
  """Generates a leak-free dataset blending physical episodes + regimes."""
  rng = random.Random(seed)
  out: List[Example] = []
  for task in schema.ALL_TASKS:
    _, _, weights_spec = _TASK_SPECS[task]
    regimes = [r for r, _ in weights_spec]
    weights = [w for _, w in weights_spec]
    seen_prompts = set()
    per_stream = max(1, per_task // streams_per_task)
    for stream_idx in range(streams_per_task):
      series = f"board{stream_idx}:{task}"
      target_count = (
          per_task - per_stream * (streams_per_task - 1)
          if stream_idx == streams_per_task - 1
          else per_stream
      )
      step = 0
      episode_queue: List[schema.ChipState] = []
      regime_deck = list(regimes)
      rng.shuffle(regime_deck)
      attempts = 0
      while step < target_count and attempts < target_count * 25:
        attempts += 1
        if regime_deck:
          state = _sample_regime_state(rng, regime_deck.pop())
        elif episode_queue:
          state = episode_queue.pop(0)
        elif rng.random() < 0.08:
          episode_queue = _simulate_lifecycle_episode(rng, length=10)
          state = episode_queue.pop(0)
        else:
          regime = rng.choices(regimes, weights=weights, k=1)[0]
          state = _sample_regime_state(rng, regime)
        ex = build_example(
            task=task,
            state=state,
            series=series,
            step_idx=step,
            salt="",
        )
        if ex.prompt in seen_prompts:
          continue
        seen_prompts.add(ex.prompt)
        out.append(ex)
        step += 1
    logger.info("generated %d unique examples for %s", len(seen_prompts), task)
  return out
