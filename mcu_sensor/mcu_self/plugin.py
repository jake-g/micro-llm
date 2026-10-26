"""tinyllm plugin registering standalone ESP32-S3 self-awareness tasks."""

from __future__ import annotations

from pathlib import Path
from typing import List

from mcu_self import generator
from mcu_self import schema
from tinyllm.data.tasks import anomaly_explain
from tinyllm.data.tasks import registry
from tinyllm.data.tasks.base import Example
from tinyllm.data.tasks.base import register_target_fields

SOURCE_NAME = "mcu_self"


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
  """Registers 3-field target schemas and example loader with tinyllm."""
  anomaly_explain.exclude(sources=(generator.DATA_SOURCE,))
  for task in schema.ALL_TASKS:
    register_target_fields(task, 3)
  registry.register_example_source(SOURCE_NAME, load_examples)
