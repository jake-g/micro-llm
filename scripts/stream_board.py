#!/usr/bin/env python3
"""Streams ESP32 TinyLLM serial output and identifies flashed models.

Opens a native USB CDC/JTAG or UART serial port using POSIX ``termios`` (no
third-party dependencies required on macOS or Linux, with optional ``pyserial``
fallback elsewhere), echoes live log lines and streamed tokens, and infers the
flashed firmware, model architecture, and exact local checkpoint from boot
logs, stream structure, and deterministic greedy decoding.

Examples:
  python3 micro-llm/scripts/stream_board.py
  python3 micro-llm/scripts/stream_board.py --identify --probe-modes
  python3 micro-llm/scripts/stream_board.py --mode sensor --source temp --once
  python3 micro-llm/scripts/stream_board.py --mode stories --once
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import glob
import hashlib
import json
import logging
import os
import pathlib
import re
import select
import struct
import subprocess
import sys
import tempfile
import termios
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, TextIO, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
MICRO_LLM_DIR = SCRIPT_DIR.parent
LLAMA2C_RUN_C = MICRO_LLM_DIR / "third_party" / "llama2.c" / "run.c"

PORT_GLOBS = ("/dev/cu.usbmodem*", "/dev/ttyACM*")
DEFAULT_BAUD = 115200
RESET_PULSE_S = 0.1
PING_WAIT_S = 2.0
CMD_TIMEOUT_S = 25.0
SELFTEST_PREFIX = "LLM_SELFTEST "
RESULT_PREFIX = "LLM_RESULT "
STREAM_BEGIN_PREFIX = "LLM_STREAM_BEGIN "
STREAM_END = "LLM_STREAM_END"
SEVERITIES = frozenset({"ok", "warn", "alert", "fault"})

DEFAULT_STORY_PROMPT = "Once upon a time"
DEFAULT_SENSOR_PROMPT = "T=38.4 RH=NA P=NA L=NA V=NA S=NA >"
PROBE_STEPS = 48

_RE_VOCAB = re.compile(r"LLM:\s+Vocab size is (\d+)")
_RE_FILE_SIZE = re.compile(r"LLM:\s+File size:\s+(\d+)\s+bytes")
_RE_FREE_RAM = re.compile(r"LLM:\s+Free ram available:\s+(\d+)")
_RE_LLM_PATH = re.compile(r"MAIN:\s+LLM Path is (\S+)")
_RE_TOK_S = re.compile(r"Achieved tok/s:\s+([0-9.]+)")
_RE_LOADED = re.compile(
    r"loaded\s+(\S+):\s+dim=(\d+)\s+layers=(\d+)\s+seq_len=(\d+)")
_RE_SPIFFS = re.compile(r"(?:Partition size:\s+total:\s*(\d+),\s*used:\s*(\d+)|"
                        r"SPIFFS total\s+(\d+)\s+used\s+(\d+))")
_RE_PROJECT = re.compile(r"Project name:\s+(\S+)")
_RE_APP_VER = re.compile(r"App version:\s+(\S+)")
_RE_PSRAM_MB = re.compile(r"esp_psram:\s+Found\s+(\d+)MB PSRAM")
_RE_SLOT = re.compile(r"\{[A-Z0-9_]+\}")

logger = logging.getLogger("stream_board")


@dataclasses.dataclass(frozen=True)
class ArchSpec:
  """Architecture fields of a llama2.c legacy v0 fp32 checkpoint."""

  dim: int
  hidden_dim: int
  n_layers: int
  n_heads: int
  n_kv_heads: int
  vocab_size: int
  seq_len: int
  shared_weights: bool = True

  @property
  def params(self) -> int:
    """Returns parameter count excluding the trailing v0 RoPE tables."""
    head = self.dim // self.n_heads
    kv = self.n_kv_heads * head
    embed = self.vocab_size * self.dim * (1 if self.shared_weights else 2)
    per_layer = (2 * self.dim + 2 * self.dim * self.dim + 2 * self.dim * kv +
                 3 * self.dim * self.hidden_dim)
    return embed + self.n_layers * per_layer + self.dim

  @property
  def v0_bytes(self) -> int:
    """Returns expected legacy v0 checkpoint byte size."""
    head = self.dim // self.n_heads
    floats = self.params + self.seq_len * head
    return 28 + 4 * floats


@dataclasses.dataclass
class LocalCheckpoint:
  """Metadata for a local llama2.c v0 checkpoint discovered on disk."""

  name: str
  model_path: pathlib.Path
  tokenizer_path: Optional[pathlib.Path]
  file_size: int
  sha256: str
  arch: ArchSpec
  selftest_prompt: Optional[str] = None
  selftest_golden: Optional[str] = None


@dataclasses.dataclass
class ModeObservation:
  """Observed serial metadata for a single model slot or mode."""

  mode: str
  checkpoint_path: Optional[str] = None
  file_size: Optional[int] = None
  vocab_size: Optional[int] = None
  arch: Optional[ArchSpec] = None
  tok_s: Optional[float] = None
  output_family: Optional[str] = None
  greedy_prompt: Optional[str] = None
  greedy_completion: Optional[str] = None
  sample_outputs: List[str] = dataclasses.field(default_factory=list)
  matched_checkpoints: List[str] = dataclasses.field(default_factory=list)
  candidate_checkpoints: List[str] = dataclasses.field(default_factory=list)


KNOWN_ARCHS: Tuple[Tuple[str, ArchSpec], ...] = (
    ("stories260K", ArchSpec(64, 172, 5, 8, 4, 512, 512)),
    ("smoke", ArchSpec(32, 96, 2, 4, 2, 512, 128)),
    ("s260k", ArchSpec(64, 192, 5, 8, 4, 512, 128)),
    ("s260k-l6", ArchSpec(64, 192, 6, 8, 4, 512, 128)),
    ("s700k", ArchSpec(96, 256, 6, 6, 6, 512, 128)),
    ("s700k-l8", ArchSpec(96, 256, 8, 6, 6, 512, 128)),
    ("s1m6", ArchSpec(128, 352, 8, 8, 4, 1024, 128)),
    ("s3m4", ArchSpec(192, 512, 8, 8, 4, 1024, 128)),
    ("s6m", ArchSpec(256, 672, 8, 8, 4, 1024, 128)),
)


def parse_tagged_line(line: str, prefix: str) -> Optional[Dict[str, Any]]:
  """Extracts the last ``PREFIX {json}`` dict on ``line``, if valid.

  Uses ``rfind`` so partial FIFO prefixes (e.g. ``LLM_LLM_RESULT {...}``) still
  parse cleanly.

  Args:
    line: Decoded serial line.
    prefix: Tag string such as ``LLM_RESULT ``.

  Returns:
    Parsed JSON object, or None when absent or malformed.
  """
  idx = line.rfind(prefix)
  if idx < 0:
    return None
  payload = line[idx + len(prefix):].strip()
  try:
    value = json.loads(payload)
  except json.JSONDecodeError:
    return None
  return value if isinstance(value, dict) else None


def read_v0_header(path: pathlib.Path) -> Optional[ArchSpec]:
  """Reads and validates a 28-byte llama2.c v0 header against file size.

  Args:
    path: Path to a candidate ``.bin`` file.

  Returns:
    Validated ``ArchSpec`` if ``path`` is a legacy v0 checkpoint, else None.
  """
  try:
    size = path.stat().st_size
    if size <= 28 or (size - 28) % 4 != 0:
      return None
    with path.open("rb") as fh:
      raw = fh.read(28)
  except OSError:
    return None
  if len(raw) != 28:
    return None
  dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_raw, seq_len = (
      struct.unpack("<7i", raw))
  if (dim <= 0 or hidden_dim <= 0 or n_layers <= 0 or n_heads <= 0 or
      n_kv_heads <= 0 or vocab_raw == 0 or seq_len <= 0 or dim % n_heads != 0):
    return None
  spec = ArchSpec(
      dim=dim,
      hidden_dim=hidden_dim,
      n_layers=n_layers,
      n_heads=n_heads,
      n_kv_heads=n_kv_heads,
      vocab_size=abs(vocab_raw),
      seq_len=seq_len,
      shared_weights=vocab_raw > 0,
  )
  return spec if spec.v0_bytes == size else None


def infer_arch_from_size(
    file_size: int,
    vocab_size: Optional[int] = None,
    dim: Optional[int] = None,
    n_layers: Optional[int] = None,
    seq_len: Optional[int] = None,
) -> Optional[ArchSpec]:
  """Infers ``ArchSpec`` from a checkpoint byte count and optional log hints.

  Args:
    file_size: Checkpoint size in bytes logged by ``llm.c``.
    vocab_size: Optional vocabulary size logged by ``llm.c``.
    dim: Optional model dimension hint.
    n_layers: Optional transformer layer count hint.
    seq_len: Optional context length hint.

  Returns:
    Matching ``ArchSpec`` if uniquely determined or matched to known configs.
  """
  for _, spec in KNOWN_ARCHS:
    if spec.v0_bytes != file_size:
      continue
    if vocab_size is not None and spec.vocab_size != vocab_size:
      continue
    if dim is not None and spec.dim != dim:
      continue
    if n_layers is not None and spec.n_layers != n_layers:
      continue
    if seq_len is not None and spec.seq_len != seq_len:
      continue
    return spec

  if (file_size - 28) % 4 != 0:
    return None
  vocabs = (vocab_size,) if vocab_size else (512, 384, 256, 1024, 2048, 32000)
  dims = (dim,) if dim else (32, 64, 96, 128, 192, 256, 288)
  layers = (n_layers,) if n_layers else tuple(range(2, 13))
  seqs = (seq_len,) if seq_len else (128, 256, 512, 1024)
  for v in vocabs:
    for d in dims:
      for l in layers:
        for h in (4, 6, 8, 12):
          if d % h != 0:
            continue
          for kv in (h, max(1, h // 2)):
            for mult in (32, 4):
              raw_h = int(2 * (4 * d) / 3)
              hd = mult * ((raw_h + mult - 1) // mult)
              for s in seqs:
                cand = ArchSpec(d, hd, l, h, kv, v, s)
                if cand.v0_bytes == file_size:
                  return cand
  return None


def classify_output_text(text: str) -> Optional[str]:
  """Classifies a generated sample into a task/output family.

  Args:
    text: Generated continuation string.

  Returns:
    ``structured_3field``, ``structured_2field``, ``narrative``, or None.
  """
  stripped = text.strip()
  if not stripped:
    return None
  parts = stripped.split("|")
  if len(parts) == 3 and parts[0] in SEVERITIES:
    return "structured_3field"
  if len(parts) == 2 and parts[0] in SEVERITIES:
    return "structured_2field"
  if _RE_SLOT.search(stripped) and "|" in stripped:
    return "structured_slot"
  if len(stripped.split()) >= 5 and any(ch in stripped for ch in ".!?"):
    return "narrative"
  return None


def _sha256_file(path: pathlib.Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _find_tokenizer(model_path: pathlib.Path,
                    vocab_size: int) -> Optional[pathlib.Path]:
  """Finds a companion llama2.c tokenizer binary near ``model_path``."""
  dirs = [model_path.parent]
  if model_path.parent.name in ("out", "export"):
    dirs.append(model_path.parent.parent / "export")
  dirs.append(MICRO_LLM_DIR / "esp32-llm" / "data_sensor")
  dirs.append(MICRO_LLM_DIR / "esp32-llm" / "data")
  patterns = (
      "tokenizer.bin",
      f"tok{vocab_size}.bin",
      f"tok{vocab_size}_*.bin",
  )
  for d in dirs:
    if not d.is_dir():
      continue
    for pat in patterns:
      matches = sorted(d.glob(pat))
      if matches:
        return matches[0]
  return None


def _checkpoint_label(path: pathlib.Path) -> str:
  """Derives a concise human-readable checkpoint name from ``path``."""
  model_json = path.parent / "model.json"
  if model_json.is_file():
    try:
      data = json.loads(model_json.read_text(encoding="utf-8"))
      if isinstance(data.get("name"), str) and data["name"]:
        return data["name"]
    except (OSError, json.JSONDecodeError):
      pass
  if path.name == "model.bin" and path.parent.name in ("export", "out"):
    return path.parent.parent.name
  return path.stem


def discover_checkpoints(
    extra_dirs: Sequence[pathlib.Path] = (),) -> List[LocalCheckpoint]:
  """Scans ``micro-llm`` and optional directories for valid v0 checkpoints.

  Deduplicates identical weights by SHA-256 while preferring ``export/`` paths
  that include a companion tokenizer.

  Args:
    extra_dirs: Additional directories to search recursively.

  Returns:
    Sorted list of unique ``LocalCheckpoint`` entries.
  """
  roots: List[pathlib.Path] = [
      MICRO_LLM_DIR / "esp32-llm" / "data_sensor",
      MICRO_LLM_DIR / "esp32-llm" / "data",
      MICRO_LLM_DIR / "tinyllm-training" / "runs",
      MICRO_LLM_DIR / "tinyllm-training" / "remote_mirror" / "runs",
  ]
  env_runs = os.environ.get("TINYLLM_RUNS_DIR")
  if env_runs:
    roots.append(pathlib.Path(env_runs))
  roots.extend(extra_dirs)

  by_sha: Dict[str, LocalCheckpoint] = {}
  for root in roots:
    if not root.is_dir():
      continue
    for bin_path in sorted(root.rglob("*.bin")):
      if "/build/" in str(bin_path):
        continue
      arch = read_v0_header(bin_path)
      if arch is None:
        continue
      digest = _sha256_file(bin_path)
      tok = _find_tokenizer(bin_path, arch.vocab_size)
      st_prompt: Optional[str] = None
      st_golden: Optional[str] = None
      selftest_txt = bin_path.parent / "selftest.txt"
      if selftest_txt.is_file():
        try:
          st_lines = selftest_txt.read_text(encoding="utf-8").splitlines()
          if len(st_lines) >= 3:
            st_prompt = st_lines[1].strip()
            st_golden = st_lines[2].strip()
        except OSError:
          pass
      entry = LocalCheckpoint(
          name=_checkpoint_label(bin_path),
          model_path=bin_path,
          tokenizer_path=tok,
          file_size=bin_path.stat().st_size,
          sha256=digest,
          arch=arch,
          selftest_prompt=st_prompt,
          selftest_golden=st_golden,
      )
      prev = by_sha.get(digest)
      if prev is None or (prev.tokenizer_path is None and tok is not None):
        by_sha[digest] = entry
  return sorted(by_sha.values(), key=lambda c: (c.file_size, c.name))


def compile_runc() -> Optional[pathlib.Path]:
  """Compiles ``third_party/llama2.c/run.c`` into a cached temp binary."""
  if not LLAMA2C_RUN_C.is_file():
    return None
  out = pathlib.Path(tempfile.gettempdir()) / "micro_llm_runc"
  if out.is_file() and out.stat().st_mtime >= LLAMA2C_RUN_C.stat().st_mtime:
    return out
  try:
    subprocess.run(
        ["cc", "-O3", "-o",
         str(out), str(LLAMA2C_RUN_C), "-lm"],
        check=True,
        capture_output=True,
    )
  except (OSError, subprocess.CalledProcessError) as exc:
    logger.debug("Could not compile run.c: %s", exc)
    return None
  return out


def greedy_completion(
    runc_bin: pathlib.Path,
    ckpt: LocalCheckpoint,
    prompt: str,
    steps: int,
) -> Optional[str]:
  """Runs host ``run.c`` greedy decoding and returns continuation after prompt.

  Args:
    runc_bin: Compiled ``llama2.c/run.c`` executable.
    ckpt: Candidate local checkpoint with a tokenizer.
    prompt: Input prompt string.
    steps: Total generation steps passed to ``-n``.

  Returns:
    Continuation string following ``prompt``, or None on failure.
  """
  if ckpt.tokenizer_path is None:
    return None
  try:
    proc = subprocess.run(
        [
            str(runc_bin),
            str(ckpt.model_path),
            "-z",
            str(ckpt.tokenizer_path),
            "-t",
            "0",
            "-n",
            str(steps),
            "-i",
            prompt,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
  except (OSError, subprocess.CalledProcessError):
    return None
  lines = proc.stdout.splitlines()
  if not lines:
    return None
  first = lines[0].rstrip("\r\n")
  if first.startswith(prompt):
    return first[len(prompt):]
  return first


class StreamInspector:
  """Incremental parser that infers firmware and model details from serial."""

  def __init__(self) -> None:
    self.firmware: Optional[str] = None
    self.protocol: str = "unknown"
    self.active_mode: str = "default"
    self.psram_mb: Optional[int] = None
    self.psram_total: Optional[int] = None
    self.psram_free: Optional[int] = None
    self.die_temp_c: Optional[float] = None
    self.spiffs_total: Optional[int] = None
    self.spiffs_used: Optional[int] = None
    self.modes: Dict[str, ModeObservation] = {}
    self._pending_vocab: Optional[int] = None
    self._pending_size: Optional[int] = None
    self._pending_path: Optional[str] = None
    self._in_stream = False
    self._stream_mode = "default"
    self._stream_prompt: Optional[str] = None
    self._stream_greedy = False
    self._stream_chunks: List[str] = []
    self._project_name: Optional[str] = None
    self._app_ver: Optional[str] = None

  def _obs(self, mode: Optional[str] = None) -> ModeObservation:
    key = mode or self.active_mode or "default"
    if key not in self.modes:
      self.modes[key] = ModeObservation(mode=key)
    return self.modes[key]

  def feed_line(self, line: str) -> None:
    """Ingests one decoded serial line and updates inferred state."""
    proj = _RE_PROJECT.search(line)
    if proj:
      self._project_name = proj.group(1)
    ver = _RE_APP_VER.search(line)
    if ver:
      self._app_ver = ver.group(1)
      if self._project_name and not self.firmware:
        self.firmware = f"{self._project_name} {self._app_ver}"

    psram = _RE_PSRAM_MB.search(line)
    if psram:
      self.psram_mb = int(psram.group(1))

    spiffs = _RE_SPIFFS.search(line)
    if spiffs:
      t1, u1, t2, u2 = spiffs.groups()
      self.spiffs_total = int(t1 or t2)
      self.spiffs_used = int(u1 or u2)

    llm_path = _RE_LLM_PATH.search(line)
    if llm_path:
      self._pending_path = llm_path.group(1)
      if self.protocol == "unknown":
        self.protocol = "esp32-llm-standalone"

    vocab = _RE_VOCAB.search(line)
    if vocab:
      self._pending_vocab = int(vocab.group(1))

    fsize = _RE_FILE_SIZE.search(line)
    if fsize:
      self._pending_size = int(fsize.group(1))

    loaded = _RE_LOADED.search(line)
    if loaded:
      mode, dim_s, layers_s, seq_s = loaded.groups()
      self.active_mode = mode
      obs = self._obs(mode)
      if self._pending_size is not None:
        obs.file_size = self._pending_size
      if self._pending_vocab is not None:
        obs.vocab_size = self._pending_vocab
      if obs.file_size is not None:
        obs.arch = infer_arch_from_size(
            obs.file_size,
            vocab_size=obs.vocab_size,
            dim=int(dim_s),
            n_layers=int(layers_s),
            seq_len=int(seq_s),
        )
      self._pending_size = None

    if "Transformer successfully built" in line and self._pending_size:
      obs = self._obs()
      obs.file_size = self._pending_size
      obs.vocab_size = self._pending_vocab
      obs.checkpoint_path = self._pending_path
      obs.arch = infer_arch_from_size(obs.file_size, obs.vocab_size)

    tok_m = _RE_TOK_S.search(line)
    if tok_m:
      self._obs().tok_s = float(tok_m.group(1))

    begin = parse_tagged_line(line, STREAM_BEGIN_PREFIX)
    if begin is not None:
      self.protocol = "json-stream"
      self._in_stream = True
      self._stream_mode = str(begin.get("mode") or self.active_mode)
      self.active_mode = self._stream_mode
      self._stream_prompt = (str(begin["prompt"])
                             if "prompt" in begin else None)
      self._stream_chunks = []
      return

    if line.strip() == STREAM_END:
      if self._in_stream:
        joined = "\n".join(self._stream_chunks).strip()
        obs = self._obs(self._stream_mode)
        if joined:
          obs.sample_outputs.append(joined)
          fam = classify_output_text(joined)
          if fam:
            obs.output_family = fam
      self._in_stream = False
      return

    selftest = parse_tagged_line(line, SELFTEST_PREFIX)
    if selftest is not None:
      mode = str(selftest.get("mode") or self.active_mode)
      self.active_mode = mode
      obs = self._obs(mode)
      if isinstance(selftest.get("tok_s"), (int, float)):
        obs.tok_s = float(selftest["tok_s"])
      got = selftest.get("got")
      if isinstance(got, str) and got:
        obs.sample_outputs.append(got)
        obs.greedy_completion = got
        fam = classify_output_text(got)
        if fam:
          obs.output_family = fam
        if obs.greedy_prompt is None:
          if fam == "narrative" or mode == "stories":
            obs.greedy_prompt = DEFAULT_STORY_PROMPT
      return

    result = parse_tagged_line(line, RESULT_PREFIX)
    if result is not None:
      if "cmd" in result:
        self.protocol = "json-stream"
      if isinstance(result.get("fw"), str):
        self.firmware = result["fw"]
      if isinstance(result.get("mode"), str):
        self.active_mode = result["mode"]
      if isinstance(result.get("psram_free"), int):
        self.psram_free = result["psram_free"]
      if isinstance(result.get("psram_total"), int):
        self.psram_total = result["psram_total"]
      if isinstance(result.get("die_temp_c"), (int, float)):
        self.die_temp_c = float(result["die_temp_c"])
      obs = self._obs()
      if isinstance(result.get("tok_s"), (int, float)):
        obs.tok_s = float(result["tok_s"])
      elif isinstance(result.get("selftest_tok_s"), (int, float)):
        if obs.tok_s is None:
          obs.tok_s = float(result["selftest_tok_s"])
      text = result.get("text")
      if isinstance(text, str) and text:
        obs.sample_outputs.append(text)
        fam = classify_output_text(text)
        if fam:
          obs.output_family = fam
      return

    if self._in_stream:
      self._stream_chunks.append(line)
      return

    if not line.startswith(("I (", "W (", "E (", "ESP-ROM:", "Build:", "rst:")):
      fam = classify_output_text(line)
      if fam:
        obs = self._obs()
        obs.sample_outputs.append(line.strip())
        if obs.output_family is None:
          obs.output_family = fam

  def record_greedy_probe(self, mode: str, prompt: str,
                          completion: str) -> None:
    """Records a deterministic greedy completion obtained via probe command."""
    obs = self._obs(mode)
    obs.greedy_prompt = prompt
    obs.greedy_completion = completion
    fam = classify_output_text(completion)
    if fam:
      obs.output_family = fam

  def match_checkpoints(
      self,
      catalog: Sequence[LocalCheckpoint],
      runc_bin: Optional[pathlib.Path] = None,
  ) -> None:
    """Matches each observed mode against ``catalog`` and greedy ``run.c``."""
    max_bytes = self.psram_total
    if max_bytes is None and self.psram_mb is not None:
      max_bytes = self.psram_mb * 1024 * 1024

    for obs in self.modes.values():
      cands: List[LocalCheckpoint] = []
      for ckpt in catalog:
        if obs.file_size is not None and ckpt.file_size != obs.file_size:
          continue
        if (obs.file_size is None and max_bytes is not None and
            ckpt.file_size > max_bytes):
          continue
        if (obs.vocab_size is not None and
            ckpt.arch.vocab_size != obs.vocab_size):
          continue
        cands.append(ckpt)

      obs.candidate_checkpoints = [c.name for c in cands]
      exact: List[LocalCheckpoint] = []

      if obs.greedy_completion:
        for ckpt in cands:
          if ckpt.selftest_golden and ckpt.selftest_prompt:
            tail = ckpt.selftest_golden[len(ckpt.selftest_prompt):]
            if tail == obs.greedy_completion:
              exact.append(ckpt)

      if not exact and obs.greedy_completion and runc_bin is not None:
        prompts: List[str] = []
        if obs.greedy_prompt:
          prompts.append(obs.greedy_prompt)
        elif obs.output_family == "narrative" or obs.mode == "stories":
          prompts.append(DEFAULT_STORY_PROMPT)
        else:
          prompts.append(DEFAULT_SENSOR_PROMPT)
        for prompt in prompts:
          for ckpt in cands:
            comp = greedy_completion(runc_bin, ckpt, prompt, PROBE_STEPS + 16)
            if comp is None:
              continue
            if comp == obs.greedy_completion or comp.startswith(
                obs.greedy_completion) or obs.greedy_completion.startswith(
                    comp):
              exact.append(ckpt)

      if not exact and len(cands) == 1 and obs.file_size is not None:
        exact = list(cands)

      obs.matched_checkpoints = [c.name for c in exact]
      if obs.arch is None and exact:
        obs.arch = exact[0].arch
        obs.file_size = exact[0].file_size
        obs.vocab_size = exact[0].arch.vocab_size

  def summary_dict(self) -> Dict[str, Any]:
    """Returns a JSON-serializable summary of firmware and model findings."""
    modes_out: Dict[str, Any] = {}
    for name, obs in self.modes.items():
      modes_out[name] = {
          "mode": obs.mode,
          "checkpoint_path": obs.checkpoint_path,
          "file_size": obs.file_size,
          "vocab_size": obs.vocab_size,
          "arch": dataclasses.asdict(obs.arch) if obs.arch else None,
          "params": obs.arch.params if obs.arch else None,
          "tok_s": obs.tok_s,
          "output_family": obs.output_family,
          "matched_checkpoints": obs.matched_checkpoints,
          "candidate_checkpoints": obs.candidate_checkpoints,
          "sample": obs.sample_outputs[-1] if obs.sample_outputs else None,
      }
    extra_spiffs = None
    obs_sizes = {
        o.file_size for o in self.modes.values() if o.file_size is not None
    }
    if self.spiffs_used is not None and len(obs_sizes) == 1:
      only_size = next(iter(obs_sizes))
      rem = self.spiffs_used - only_size
      if rem > 200_000:
        extra_spiffs = rem
    return {
        "firmware": self.firmware,
        "protocol": self.protocol,
        "active_mode": self.active_mode,
        "psram_mb": self.psram_mb,
        "psram_free": self.psram_free,
        "die_temp_c": self.die_temp_c,
        "spiffs_total": self.spiffs_total,
        "spiffs_used": self.spiffs_used,
        "unaccounted_spiffs_bytes": extra_spiffs,
        "modes": modes_out,
    }


class PosixSerialPort:
  """Zero-dependency POSIX serial wrapper that avoids HUPCL reset on close."""

  def __init__(self, port: str, baud: int = DEFAULT_BAUD) -> None:
    self.port = port
    self._fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(self._fd)
    speed = getattr(termios, f"B{baud}", termios.B115200)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = (termios.CS8 | termios.CREAD | termios.CLOCAL) & ~termios.HUPCL
    attrs[3] = 0
    attrs[4] = speed
    attrs[5] = speed
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(self._fd, termios.TCSANOW, attrs)

  def fileno(self) -> int:
    """Returns underlying file descriptor for ``select.select``."""
    return self._fd

  def reset(self) -> None:
    """Pulses RTS while keeping DTR clear to trigger an application reset."""
    tiocmbis = getattr(termios, "TIOCMBIS", 0x8004746C)
    tiocmbic = getattr(termios, "TIOCMBIC", 0x8004746B)
    tiocm_dtr = getattr(termios, "TIOCM_DTR", 0x002)
    tiocm_rts = getattr(termios, "TIOCM_RTS", 0x004)
    try:
      fcntl.ioctl(self._fd, tiocmbic, struct.pack("I", tiocm_dtr))
      fcntl.ioctl(self._fd, tiocmbis, struct.pack("I", tiocm_rts))
      time.sleep(RESET_PULSE_S)
      fcntl.ioctl(self._fd, tiocmbic, struct.pack("I", tiocm_rts))
    except OSError as exc:
      logger.warning("RTS reset ioctl unsupported on %s: %s", self.port, exc)

  def read_chunk(self, timeout_s: float = 0.1) -> bytes:
    """Reads available bytes up to ``timeout_s``."""
    ready, _, _ = select.select([self._fd], [], [], max(0.0, timeout_s))
    if not ready:
      return b""
    try:
      return os.read(self._fd, 4096)
    except BlockingIOError:
      return b""

  def write_line(self, line: str) -> None:
    """Writes a UTF-8 newline-terminated command to the serial port."""
    payload = (line.rstrip("\r\n") + "\n").encode("utf-8")
    os.write(self._fd, payload)

  def close(self) -> None:
    """Closes the file descriptor."""
    if self._fd >= 0:
      os.close(self._fd)
      self._fd = -1


def find_port() -> Optional[str]:
  """Finds a single native USB CDC TinyLLM port (`/dev/cu.usbmodem*`)."""
  ports = sorted({p for pat in PORT_GLOBS for p in glob.glob(pat)})
  if len(ports) == 1:
    return ports[0]
  if len(ports) > 1:
    logger.error("Multiple candidate USB modem ports %s; pass --port", ports)
  return None


class BoardSession:
  """Manages streaming, line buffering, and optional JSON probing."""

  def __init__(
      self,
      ser: PosixSerialPort,
      inspector: StreamInspector,
      echo: bool = True,
      log_file: Optional[TextIO] = None,
  ) -> None:
    self._ser = ser
    self.inspector = inspector
    self._echo = echo
    self._log = log_file
    self._buf = b""

  def pump(self, duration_s: float) -> List[str]:
    """Reads and processes serial output for up to ``duration_s`` seconds."""
    lines: List[str] = []
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
      rem = max(0.0, min(0.1, deadline - time.monotonic()))
      chunk = self._ser.read_chunk(rem)
      if not chunk:
        continue
      if self._echo:
        sys.stdout.write(
            chunk.replace(b"\r\n", b"\n").decode("utf-8", errors="replace")
        )
        sys.stdout.flush()
      self._buf += chunk
      while b"\n" in self._buf:
        raw, self._buf = self._buf.split(b"\n", 1)
        decoded = raw.decode("utf-8", errors="replace").rstrip("\r")
        for sub in decoded.split("\r"):
          if sub or decoded == "":
            self._handle_line(sub)
            lines.append(sub)
            if decoded == "":
              break
    return lines

  def _handle_line(self, line: str) -> None:
    if self._log is not None:
      self._log.write(line + "\n")
      self._log.flush()
    self.inspector.feed_line(line)

  def send_cmd(
      self,
      cmd_obj: Dict[str, Any],
      timeout_s: float = CMD_TIMEOUT_S,
  ) -> Optional[Dict[str, Any]]:
    """Sends a JSON command and waits for its matching ``LLM_RESULT``."""
    target_cmd = str(cmd_obj["cmd"])
    self._ser.write_line(json.dumps(cmd_obj))
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
      for line in self.pump(min(0.2, max(0.01, deadline - time.monotonic()))):
        res = parse_tagged_line(line, RESULT_PREFIX)
        if res is not None and res.get("cmd") == target_cmd:
          return res
    return None

  def stream_interactive(self, duration_s: Optional[float] = None) -> None:
    """Streams output until ``duration_s`` elapses or Ctrl-C, forwarding TTY."""
    tty_in = sys.stdin.isatty()
    deadline = (time.monotonic() +
                duration_s if duration_s is not None else None)
    while deadline is None or time.monotonic() < deadline:
      watch = [self._ser.fileno()]
      if tty_in:
        watch.append(sys.stdin.fileno())
      timeout = 0.2
      if deadline is not None:
        timeout = max(0.0, min(timeout, deadline - time.monotonic()))
      ready, _, _ = select.select(watch, [], [], timeout)
      if tty_in and sys.stdin.fileno() in ready:
        user_line = sys.stdin.readline()
        if user_line:
          self._ser.write_line(user_line)
      if self._ser.fileno() in ready:
        self.pump(0.02)


def log_summary(summary: Dict[str, Any]) -> None:
  """Logs a concise human-readable identification report."""
  logger.info(
      "Firmware: %s (protocol=%s, active_mode=%s)",
      summary.get("firmware") or "unknown",
      summary.get("protocol"),
      summary.get("active_mode"),
  )
  if summary.get("die_temp_c") is not None or summary.get("psram_free"):
    logger.info(
        "Board telemetry: die_temp_c=%s psram_free=%s spiffs=%s/%s",
        summary.get("die_temp_c"),
        summary.get("psram_free"),
        summary.get("spiffs_used"),
        summary.get("spiffs_total"),
    )
  if summary.get("unaccounted_spiffs_bytes"):
    logger.info(
        "SPIFFS holds +%d B beyond active model (additional staged checkpoint)",
        summary["unaccounted_spiffs_bytes"],
    )
  for name, m in summary.get("modes", {}).items():
    arch = m.get("arch")
    arch_str = "unknown-arch"
    if arch:
      arch_str = (f"dim={arch['dim']} layers={arch['n_layers']} "
                  f"heads={arch['n_heads']}/{arch['n_kv_heads']} "
                  f"vocab={arch['vocab_size']} seq={arch['seq_len']} "
                  f"params={m.get('params')}")
    exact = m.get("matched_checkpoints") or []
    cands = m.get("candidate_checkpoints") or []
    verdict = (f"EXACT={','.join(exact)}" if exact else
               (f"CANDIDATES={','.join(cands)}" if cands else "UNMATCHED"))
    logger.info(
        "Mode [%s]: %s | bytes=%s tok_s=%s family=%s | %s",
        name,
        verdict,
        m.get("file_size"),
        m.get("tok_s"),
        m.get("output_family"),
        arch_str,
    )
    if m.get("sample"):
      logger.info("  sample: %s", str(m["sample"])[:120])


def build_arg_parser() -> argparse.ArgumentParser:
  """Builds CLI argument parser."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--port", default=os.environ.get("ESP32_LLM_PORT"))
  parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
  parser.add_argument(
      "--reset",
      action="store_true",
      help="pulse RTS on open to capture boot logs and self-test",
  )
  parser.add_argument(
      "--no-probe",
      action="store_true",
      help="passive listen only; never send JSON commands",
  )
  parser.add_argument(
      "--identify",
      action="store_true",
      help="identify firmware and flashed model(s), then exit",
  )
  parser.add_argument(
      "--probe-modes",
      action="store_true",
      help="check both sensor and stories slots on dual-mode firmware",
  )
  parser.add_argument(
      "--mode",
      choices=("sensor", "stories"),
      help="switch dual-mode firmware to the requested mode",
  )
  parser.add_argument(
      "--source",
      choices=("temp", "wifi", "status"),
      help="trigger sensor generation for a specific onboard telemetry source",
  )
  parser.add_argument("--prompt", help="trigger generation with custom prompt")
  parser.add_argument("--steps", type=int, default=0, help="generation steps")
  parser.add_argument(
      "--once",
      action="store_true",
      help="exit after running requested mode/source/prompt action",
  )
  parser.add_argument(
      "--duration",
      type=float,
      help="seconds to stream before printing summary and exiting",
  )
  parser.add_argument(
      "--search-dir",
      action="append",
      type=pathlib.Path,
      default=[],
      help="additional directory to scan for candidate .bin checkpoints",
  )
  parser.add_argument("--log", type=pathlib.Path, help="save raw serial lines")
  parser.add_argument("--json", type=pathlib.Path, help="write JSON summary")
  parser.add_argument("--quiet", action="store_true", help="hide raw stream")
  return parser


def run_probe_flow(session: BoardSession, args: argparse.Namespace) -> None:
  """Runs non-destructive JSON discovery and user-requested actions."""
  ping = session.send_cmd({"cmd": "ping"}, timeout_s=PING_WAIT_S)
  if ping is None:
    return
  orig_mode = str(ping.get("mode") or "sensor")
  orig_auto = ping.get("auto_period_s")
  if isinstance(orig_auto, int) and orig_auto > 0:
    session.send_cmd({"cmd": "set_auto", "period_s": 0}, timeout_s=5.0)
  try:
    session.send_cmd({"cmd": "telemetry"}, timeout_s=8.0)

    if args.identify or args.probe_modes:
      modes_to_check = [orig_mode]
      if args.probe_modes:
        other = "stories" if orig_mode == "sensor" else "sensor"
        modes_to_check.append(other)
      for target in modes_to_check:
        if target != session.inspector.active_mode:
          session.send_cmd({"cmd": "set_mode", "mode": target}, timeout_s=20.0)
        obs = session.inspector.modes.get(target)
        if obs is None or obs.greedy_completion is None:
          probe_prompt = (DEFAULT_STORY_PROMPT
                          if target == "stories" else DEFAULT_SENSOR_PROMPT)
          gen = session.send_cmd(
              {
                  "cmd": "generate",
                  "prompt": probe_prompt,
                  "steps": PROBE_STEPS,
                  "greedy": True,
              },
              timeout_s=CMD_TIMEOUT_S,
          )
          if gen and isinstance(gen.get("text"), str):
            session.inspector.record_greedy_probe(target, probe_prompt,
                                                  gen["text"])
      if session.inspector.active_mode != orig_mode and not args.mode:
        session.send_cmd({"cmd": "set_mode", "mode": orig_mode}, timeout_s=20.0)

    if args.mode and args.mode != session.inspector.active_mode:
      session.send_cmd({"cmd": "set_mode", "mode": args.mode}, timeout_s=20.0)

    if args.source or args.prompt or (args.mode and args.once):
      cmd: Dict[str, Any] = {"cmd": "generate"}
      if args.prompt:
        cmd["prompt"] = args.prompt
      if args.source:
        cmd["source"] = args.source
      if args.steps > 0:
        cmd["steps"] = args.steps
      session.send_cmd(cmd, timeout_s=60.0)
  finally:
    if isinstance(orig_auto, int) and orig_auto > 0:
      session.send_cmd({
          "cmd": "set_auto",
          "period_s": orig_auto
      },
                       timeout_s=5.0)


def main(argv: Optional[Sequence[str]] = None) -> int:
  """CLI entry point."""
  args = build_arg_parser().parse_args(argv)
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

  port = args.port or find_port()
  if port is None:
    logger.error("No USB modem TinyLLM port found; pass --port")
    return 2

  log_fh: Optional[TextIO] = None
  if args.log is not None:
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log_fh = args.log.open("w", encoding="utf-8")

  inspector = StreamInspector()
  try:
    ser = PosixSerialPort(port, args.baud)
  except OSError as exc:
    if log_fh is not None:
      log_fh.close()
    logger.error("Cannot open %s: %s", port, exc)
    return 2

  session = BoardSession(ser, inspector, echo=not args.quiet, log_file=log_fh)
  try:
    logger.info("Connected to %s at %d baud", port, args.baud)
    if args.reset:
      ser.reset()
      session.pump(6.0)
    else:
      session.pump(0.5)

    if not args.no_probe:
      run_probe_flow(session, args)

    if not args.identify and not args.once:
      session.stream_interactive(args.duration)
    elif args.no_probe and args.identify and args.duration:
      session.pump(args.duration)
  except KeyboardInterrupt:
    sys.stdout.write("\n")
    sys.stdout.flush()
  finally:
    ser.close()
    if log_fh is not None:
      log_fh.close()

  catalog = discover_checkpoints(args.search_dir)
  runc = compile_runc()
  inspector.match_checkpoints(catalog, runc)
  summary = inspector.summary_dict()
  if not args.quiet:
    sys.stdout.write("\n")
    sys.stdout.flush()
  log_summary(summary)
  if args.json is not None:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  return 0


if __name__ == "__main__":
  sys.exit(main())
