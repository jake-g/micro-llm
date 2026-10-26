"""Unit tests for the standalone ESP32-S3 `mcu_self` reasoning plugin."""

from __future__ import annotations

import pathlib
import sys
import unittest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_TINYLLM = _ROOT.parent / "tinyllm-training"
for _p in (str(_ROOT), str(_TINYLLM)):
  if _p not in sys.path:
    sys.path.insert(0, _p)

# pylint: disable=wrong-import-position
from mcu_self import generator
from mcu_self import plugin
from mcu_self import reasoner
from mcu_self import schema
from tinyllm.data import build_dataset
from tinyllm.data import split as split_mod
from tinyllm.data.tasks.base import digits_outside_slots
from tinyllm.data.tasks.base import sentence_ok
# pylint: enable=wrong-import-position


class McuSelfTest(unittest.TestCase):
  """Verifies compositional reasoning, zero-spread rules, and clean splits."""

  @classmethod
  def setUpClass(cls) -> None:
    plugin.register()

  def test_worst_case_slots_fit_every_bucket(self) -> None:
    expected = set(reasoner.all_expected_buckets())
    self.assertEqual(len(expected), 37)
    for task, sev, label in expected:
      sentence = reasoner.render_sentence(
          task, sev, label, reasoner.WORST_CASE_SLOTS
      )
      self.assertFalse(
          digits_outside_slots(sentence),
          msg=f"digit outside slot in {(task, sev, label)}: {sentence!r}",
      )
      ok, why = sentence_ok(sentence, reasoner.WORST_CASE_SLOTS)
      self.assertTrue(
          ok, msg=f"{(task, sev, label)} failed ({why}): {sentence!r}"
      )

  def test_zero_spread_and_subthreshold_frag_reasoning(self) -> None:
    state = schema.ChipState(
        temp_c=41.5,
        dt_c=0.0,
        sd_c=0.0,
        cpu_pct=4,
        ram_kb=173,
        min_kb=141,
        frag_pct=27,
        psram_kb=541,
        rssi_dbm=-65,
        aps=5,
        channel=10,
        tps=18.5,
        tasks=12,
        rst="USB",
        up_s=51,
    )
    _, status_slots = schema.render_status(state)
    self.assertEqual(schema.classify_status(status_slots), ("ok", "nominal"))
    _, mem_slots = schema.render_memory(state)
    self.assertEqual(schema.classify_memory(mem_slots), ("ok", "heap_healthy"))
    mem_sent = reasoner.render_sentence(
        schema.TASK_MEMORY, "ok", "heap_healthy", mem_slots
    )
    self.assertIn("{FRAG}%", mem_sent)

  def test_generated_sample_passes_validation_and_leakage_checks(self) -> None:
    examples = generator.generate_examples(per_task=480, seed=42)
    self.assertEqual(len(examples), 480 * len(schema.ALL_TASKS))
    for ex in examples:
      reason = build_dataset.validate(ex)
      self.assertIsNone(reason, msg=f"{ex.task} rejected ({reason}): {ex.text}")
    splits, purged = split_mod.split_examples(examples)
    dupes = split_mod.drop_cross_split_duplicates(splits)
    violations = split_mod.leakage_violations(splits)
    self.assertEqual(purged, 0)
    self.assertEqual(dupes, {"val": 0, "test": 0})
    self.assertEqual(violations, [])
    buckets_seen = {(e.task, e.severity, e.label) for e in examples}
    self.assertEqual(buckets_seen, set(reasoner.all_expected_buckets()))


if __name__ == "__main__":
  unittest.main()
