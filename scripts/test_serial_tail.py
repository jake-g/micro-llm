"""Unit tests for serial_tail streaming and log coloring."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import serial_tail  # pylint: disable=wrong-import-position


class SerialTailFormatterTest(unittest.TestCase):
  """Tests unbuffered token streaming and ESP-IDF log auto-coloring."""

  def test_story_tokens_stream_immediately_without_buffering(self) -> None:
    fmt = serial_tail.StreamFormatter(color=True)
    self.assertEqual(fmt.feed("Once"), "Once")
    self.assertEqual(fmt.feed(" upon"), " upon")
    self.assertEqual(fmt.feed(" a time\n"), " a time\n")

  def test_uncolored_idf_log_lines_gain_ansi_colors(self) -> None:
    fmt = serial_tail.StreamFormatter(color=True)
    out = fmt.feed("I (29) boot: ESP-IDF v6.1\r\n")
    self.assertIn(serial_tail.ANSI_GREEN, out)
    self.assertIn("I (29) boot: ESP-IDF v6.1", out)
    self.assertTrue(out.endswith(f"{serial_tail.ANSI_RESET}\n"))

    warn_out = fmt.feed("W (40) spi_flash: brownout\n")
    self.assertIn(serial_tail.ANSI_YELLOW, warn_out)

    err_out = fmt.feed("E (55) MAIN: Failed to mount\n")
    self.assertIn(serial_tail.ANSI_RED, err_out)

  def test_precolored_firmware_lines_pass_through_unchanged(self) -> None:
    fmt = serial_tail.StreamFormatter(color=True)
    raw = "\033[0;32mI (620) MAIN: Initializing SPIFFS\033[0m\r\n"
    self.assertEqual(
        fmt.feed(raw),
        "\033[0;32mI (620) MAIN: Initializing SPIFFS\033[0m\n",
    )

  def test_selftest_and_throughput_lines_colored(self) -> None:
    fmt = serial_tail.StreamFormatter(color=True)
    ok_line = fmt.feed('LLM_SELFTEST {"ok":true,"golden":true,"tok_s":20.04}\n')
    self.assertIn(serial_tail.ANSI_GREEN, ok_line)

    bad_line = fmt.feed('LLM_SELFTEST {"ok":false,"golden":false}\n')
    self.assertIn(serial_tail.ANSI_RED, bad_line)

    tok_line = fmt.feed("Achieved tok/s: 19.850\n")
    self.assertIn(serial_tail.ANSI_CYAN, tok_line)

  def test_no_color_leaves_output_plain(self) -> None:
    fmt = serial_tail.StreamFormatter(color=False)
    self.assertEqual(
        fmt.feed("I (29) boot: ESP-IDF v6.1\r\n"),
        "I (29) boot: ESP-IDF v6.1\n",
    )
    self.assertEqual(
        fmt.feed('LLM_RESULT {"gen":1,"mode":"sensor"}\n'),
        "",
    )


if __name__ == "__main__":
  unittest.main()
