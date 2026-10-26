"""Offline unit tests for stream_board serial stream inspection."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stream_board  # pylint: disable=wrong-import-position


class ArchAndParserTest(unittest.TestCase):
  """Tests v0 size math, tagged JSON parsing, and output classification."""

  def test_known_v0_sizes(self) -> None:
    stories = stream_board.infer_arch_from_size(1056540, vocab_size=512)
    self.assertIsNotNone(stories)
    if stories is not None:
      self.assertEqual(stories.dim, 64)
      self.assertEqual(stories.hidden_dim, 172)
      self.assertEqual(stories.n_layers, 5)
      self.assertEqual(stories.seq_len, 512)
      self.assertEqual(stories.params, 260032)

    s260k_l6 = stream_board.infer_arch_from_size(1318172, vocab_size=512)
    self.assertIsNotNone(s260k_l6)
    if s260k_l6 is not None:
      self.assertEqual(s260k_l6.n_layers, 6)
      self.assertEqual(s260k_l6.hidden_dim, 192)
      self.assertEqual(s260k_l6.params, 328512)

  def test_parse_tagged_handles_fifo_double_prefix(self) -> None:
    line = 'LLM_LLM_RESULT {"cmd":"ping","ok":true,"mode":"sensor"}'
    parsed = stream_board.parse_tagged_line(line, stream_board.RESULT_PREFIX)
    self.assertIsNotNone(parsed)
    if parsed is not None:
      self.assertEqual(parsed["cmd"], "ping")
      self.assertEqual(parsed["mode"], "sensor")

  def test_classify_output_text(self) -> None:
    self.assertEqual(
        stream_board.classify_output_text(
            "warn|hvac_cycling|Unsteady HVAC cycle at {T}."),
        "structured_3field",
    )
    self.assertEqual(
        stream_board.classify_output_text(
            "fault|Light and motion sensors offline at {T} degrees."),
        "structured_2field",
    )
    self.assertEqual(
        stream_board.classify_output_text(
            "Once upon a time, Lily saw a big red ball in the park."),
        "narrative",
    )


class StreamInspectorTest(unittest.TestCase):
  """Tests end-to-end stream inspection across firmware variants."""

  def test_standalone_esp32_llm_boot_stream(self) -> None:
    lines = [
        "I (540) MAIN: Initializing SPIFFS",
        "I (620) MAIN: Partition size: total: 1920401, used: 1072021",
        "I (620) MAIN: LLM Path is /data/stories260K.bin",
        "I (620) LLM: Vocab size is 512",
        "I (660) LLM: File size: 1056540 bytes",
        "I (1130) LLM: Transformer successfully built",
        'LLM_SELFTEST {"ok":true,"golden":true,"tok_s":20.04}',
        "Once upon a time, Jake went to the park and saw a big red ball.",
        "Achieved tok/s: 19.393",
    ]
    insp = stream_board.StreamInspector()
    for line in lines:
      insp.feed_line(line)
    summary = insp.summary_dict()
    self.assertEqual(summary["protocol"], "esp32-llm-standalone")
    mode = summary["modes"]["default"]
    self.assertEqual(mode["checkpoint_path"], "/data/stories260K.bin")
    self.assertEqual(mode["file_size"], 1056540)
    self.assertEqual(mode["params"], 260032)
    self.assertEqual(mode["output_family"], "narrative")
    self.assertAlmostEqual(mode["tok_s"], 19.393)

  def test_json_dual_mode_stream(self) -> None:
    lines = [
        "I (180) esp_psram: Found 2MB PSRAM device",
        "I (533) WAVESHARE: SPIFFS total 2522801 used 2411608",
        "I (673) LLM: Vocab size is 512",
        "I (713) LLM: File size: 1318172 bytes",
        "I (1193) WAVESHARE: loaded sensor: dim=64 layers=6 seq_len=128 (5ms)",
        ('LLM_SELFTEST {"mode":"sensor","ok":true,"tok_s":18.69,'
         '"got":"fault|Offline at {T} degrees."}'),
        ('LLM_RESULT {"cmd":"ping","ok":true,'
         '"fw":"waveshare_tinyllm 0.1.0","mode":"sensor",'
         '"psram_free":489104}'),
    ]
    insp = stream_board.StreamInspector()
    for line in lines:
      insp.feed_line(line)
    summary = insp.summary_dict()
    self.assertEqual(summary["firmware"], "waveshare_tinyllm 0.1.0")
    self.assertEqual(summary["protocol"], "json-stream")
    self.assertGreater(summary["unaccounted_spiffs_bytes"], 1000000)
    sensor = summary["modes"]["sensor"]
    self.assertEqual(sensor["params"], 328512)
    self.assertEqual(sensor["output_family"], "structured_2field")

  def test_result_parsed_even_during_active_stream(self) -> None:
    lines = [
        'LLM_STREAM_BEGIN {"cmd":"auto","mode":"sensor","steps":128}',
        ('LLM_RESULT {"cmd":"ping","ok":true,'
         '"fw":"waveshare_tinyllm 0.1.0","mode":"sensor"}'),
        "warn|hvac_cycling|Frequent climate shifts noted at {T}.",
        "LLM_STREAM_END",
    ]
    insp = stream_board.StreamInspector()
    for line in lines:
      insp.feed_line(line)
    summary = insp.summary_dict()
    self.assertEqual(summary["firmware"], "waveshare_tinyllm 0.1.0")
    self.assertEqual(summary["modes"]["sensor"]["output_family"],
                     "structured_3field")


if __name__ == "__main__":
  unittest.main()
