"""tinyllm plugin registering standalone ESP32-S3 self-awareness tasks."""

from __future__ import annotations

from pathlib import Path
from typing import List

from mcu_self import generator
from mcu_self import schema
from tinyllm.data.tasks import anomaly_explain
from tinyllm.data.tasks import base
from tinyllm.data.tasks import registry
from tinyllm.data.tasks.base import Example
from tinyllm.data.tasks.base import register_target_fields
from tinyllm.eval import metrics

SOURCE_NAME = "mcu_self"
HOLISTIC_MAX_CHARS = 160


def load_examples(raw_dir: Path) -> List[Example]:
  """Generates standalone ESP32-S3 self-awareness examples.

  Args:
      raw_dir (Path): Unused raw cache path required by `ExampleLoader`.

  Returns:
      List[Example]: Deterministically generated examples.
  """
  del raw_dir
  return generator.generate_examples()


def register() -> None:
  """Registers 2-field target schemas and holistic sentence cap with tinyllm."""
  base.MAX_SENTENCE_CHARS = HOLISTIC_MAX_CHARS
  metrics.MAX_SENTENCE_CHARS = HOLISTIC_MAX_CHARS
  anomaly_explain.exclude(sources=(generator.DATA_SOURCE,))
  for task in schema.ALL_TASKS:
    register_target_fields(task, 2)
  registry.register_example_source(SOURCE_NAME, load_examples)
