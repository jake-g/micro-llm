#!/usr/bin/env python3
"""Streams live ESP32-S3 serial output without resetting USB-Serial-JTAG.

Opens a native USB CDC/JTAG serial port using POSIX ``termios`` with ``HUPCL``
cleared so attaching and detaching does not reset the board, flushes generated
tokens unbuffered as they arrive, and applies ESP-IDF monitor log coloring.
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import logging
import os
import pathlib
import re
import select
import sys
import termios
import time
import tty
from typing import List, Optional, Sequence, TextIO

PORT_GLOBS = ("/dev/cu.usbmodem*", "/dev/ttyACM*")
DEFAULT_BAUD = 115200
RESET_PULSE_S = 0.1
CTRL_CLOSE_BRACKET = b"\x1d"
CTRL_C = b"\x03"

ANSI_GREEN = "\033[0;32m"
ANSI_YELLOW = "\033[0;33m"
ANSI_RED = "\033[1;31m"
ANSI_CYAN = "\033[0;36m"
ANSI_RESET = "\033[0m"

_PREFIX_WATCH = ("I (", "W (", "E (", "LLM_", "Achieved tok/s:")
_RE_IDF_LOG = re.compile(r"^([IWE]) \([\d:. -]+\)")

_BAUD_MAP = {
    9600: termios.B9600,
    19200: termios.B19200,
    38400: termios.B38400,
    57600: termios.B57600,
    115200: termios.B115200,
    230400: termios.B230400,
}

logger = logging.getLogger("serial_tail")


def find_port() -> Optional[str]:
  """Finds a single native USB TinyLLM port (`/dev/cu.usbmodem*`).

  Returns:
    Device path if unambiguous, otherwise None.
  """
  ports = sorted({p for pat in PORT_GLOBS for p in glob.glob(pat)})
  if len(ports) == 1:
    return ports[0]
  if len(ports) > 1:
    logger.error("Multiple USB modem ports %s; pass --port", ports)
  return None


def format_line(line: str, color: bool) -> str:
  """Applies ESP-IDF monitor style ANSI colors to uncolored log lines.

  Args:
    line: Single line without trailing newline.
    color: Whether ANSI color output is enabled.

  Returns:
    Formatted line without trailing newline.
  """
  if not color or not line or "\033[" in line:
    return line
  match = _RE_IDF_LOG.match(line)
  if match:
    level = match.group(1)
    code = (
        ANSI_GREEN
        if level == "I" else (ANSI_YELLOW if level == "W" else ANSI_RED)
    )
    return f"{code}{line}{ANSI_RESET}"
  if line.startswith("LLM_SELFTEST "):
    code = ANSI_GREEN if '"ok":true' in line else ANSI_RED
    return f"{code}{line}{ANSI_RESET}"
  if line.startswith(("LLM_RESULT ", "Achieved tok/s:")):
    return f"{ANSI_CYAN}{line}{ANSI_RESET}"
  return line


class StreamFormatter:
  """Formats serial text chunks without delaying streamed tokens."""

  def __init__(self, color: bool = True) -> None:
    self._color = color
    self._at_bol = True
    self._hold = ""

  def _matches_watch_prefix(self, text: str) -> bool:
    for prefix in _PREFIX_WATCH:
      if prefix.startswith(text) or text.startswith(prefix):
        return True
    return False

  def feed(self, text: str) -> str:
    """Processes a decoded UTF-8 chunk and returns ready-to-print text.

    Args:
      text: Newly read serial characters (with CRLF normalized to LF).

    Returns:
      Output string ready to write immediately to stdout.
    """
    out: List[str] = []
    for ch in text:
      if ch == "\r":
        continue
      if self._at_bol:
        if ch == "\n":
          if self._hold:
            if self._hold.startswith("LLM_RESULT "):
              self._hold = ""
              continue
            out.append(format_line(self._hold, self._color))
            self._hold = ""
          out.append("\n")
          continue
        candidate = self._hold + ch
        if (
            self._color and self._matches_watch_prefix(candidate)
        ) or "LLM_RESULT ".startswith(candidate) or candidate.startswith(
            "LLM_RESULT "
        ):
          self._hold = candidate
        else:
          out.append(candidate)
          self._hold = ""
          self._at_bol = False
      else:
        out.append(ch)
        if ch == "\n":
          self._at_bol = True
    return "".join(out)

  def flush(self) -> str:
    """Flushes any held partial line on exit."""
    if not self._hold:
      return ""
    rem = format_line(self._hold, self._color)
    self._hold = ""
    return rem


def open_serial_nonreset(port: str, baud: int) -> int:
  """Opens a POSIX serial device in raw 8N1 mode without asserting HUPCL.

  Args:
    port: Serial device path.
    baud: Baud rate.

  Returns:
    Open non-blocking file descriptor.

  Raises:
    ValueError: If ``baud`` is unsupported on this platform.
  """
  speed = _BAUD_MAP.get(baud)
  if speed is None and hasattr(termios, f"B{baud}"):
    speed = getattr(termios, f"B{baud}")
  if speed is None:
    raise ValueError(f"Unsupported baud rate: {baud}")

  fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
  try:
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = (attrs[2] & ~termios.CSIZE & ~termios.PARENB & ~termios.CSTOPB &
                ~termios.HUPCL) | termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = speed
    attrs[5] = speed
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
  except Exception:
    os.close(fd)
    raise
  return fd


def pulse_reset(fd: int) -> None:
  """Pulses RTS (EN) without DTR so the ESP32-S3 reboots into the app."""
  tiocmbic = getattr(termios, "TIOCMBIC", 0x8004746A)
  tiocmbis = getattr(termios, "TIOCMBIS", 0x8004746B)
  tiocm_dtr = getattr(termios, "TIOCM_DTR", 0x002)
  tiocm_rts = getattr(termios, "TIOCM_RTS", 0x004)
  fcntl.ioctl(fd, tiocmbic, (tiocm_dtr | tiocm_rts).to_bytes(4, sys.byteorder))
  fcntl.ioctl(fd, tiocmbis, tiocm_rts.to_bytes(4, sys.byteorder))
  time.sleep(RESET_PULSE_S)
  fcntl.ioctl(fd, tiocmbic, tiocm_rts.to_bytes(4, sys.byteorder))


def build_arg_parser() -> argparse.ArgumentParser:
  """Builds command-line argument parser."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--port", default=os.environ.get("ESP32_LLM_PORT"))
  parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
  parser.add_argument(
      "--reset",
      action="store_true",
      help="pulse RTS on open to restart firmware and capture boot output",
  )
  parser.add_argument(
      "--duration",
      type=float,
      help="optional seconds to stream before exiting",
  )
  parser.add_argument("--log", type=pathlib.Path, help="tee output to log file")
  color_grp = parser.add_mutually_exclusive_group()
  color_grp.add_argument("--color", dest="color", action="store_true")
  color_grp.add_argument("--no-color", dest="color", action="store_false")
  parser.set_defaults(color=None)
  return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
  """Command-line entry point."""
  args = build_arg_parser().parse_args(argv)
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

  port = args.port or find_port()
  if port is None:
    logger.error("No USB modem port found; pass --port or set ESP32_LLM_PORT")
    return 2

  use_color = sys.stdout.isatty() if args.color is None else bool(args.color)
  try:
    fd = open_serial_nonreset(port, args.baud)
  except (OSError, ValueError) as exc:
    logger.error("Cannot open %s: %s", port, exc)
    return 2

  log_fh: Optional[TextIO] = None
  old_tty = None
  tty_fd: Optional[int] = None
  formatter = StreamFormatter(color=use_color)

  try:
    if args.log is not None:
      args.log.parent.mkdir(parents=True, exist_ok=True)
      log_fh = args.log.open("w", encoding="utf-8")

    banner = (
        f"--- serial_tail on {port} {args.baud} | "
        "Ctrl+] or Ctrl+C to exit ---\n"
    )
    sys.stderr.write(
        f"{ANSI_YELLOW}{banner}{ANSI_RESET}" if use_color else banner
    )
    sys.stderr.flush()

    if args.reset:
      pulse_reset(fd)

    if sys.stdin.isatty():
      tty_fd = sys.stdin.fileno()
      old_tty = termios.tcgetattr(tty_fd)
      tty.setraw(tty_fd)

    deadline = (
        time.monotonic() + args.duration if args.duration is not None else None
    )
    while deadline is None or time.monotonic() < deadline:
      watch = [fd] if tty_fd is None else [fd, tty_fd]
      timeout = 0.2
      if deadline is not None:
        timeout = max(0.0, min(timeout, deadline - time.monotonic()))
      ready, _, _ = select.select(watch, [], [], timeout)

      if tty_fd is not None and tty_fd in ready:
        key = os.read(tty_fd, 16)
        if CTRL_CLOSE_BRACKET in key or CTRL_C in key:
          break

      if fd in ready:
        try:
          chunk = os.read(fd, 4096)
        except BlockingIOError:
          continue
        if not chunk:
          break
        decoded = chunk.decode("utf-8", errors="replace")
        formatted = formatter.feed(decoded)
        if formatted:
          if old_tty is not None:
            sys.stdout.write(formatted.replace("\n", "\r\n"))
          else:
            sys.stdout.write(formatted)
          sys.stdout.flush()
        if log_fh is not None:
          log_fh.write(decoded.replace("\r\n", "\n").replace("\r", "\n"))
          log_fh.flush()
  except KeyboardInterrupt:
    pass
  finally:
    tail_rem = formatter.flush()
    if tail_rem:
      sys.stdout.write(tail_rem)
    if old_tty is not None and tty_fd is not None:
      termios.tcsetattr(tty_fd, termios.TCSADRAIN, old_tty)
    sys.stdout.write("\n")
    sys.stdout.flush()
    os.close(fd)
    if log_fh is not None:
      log_fh.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
