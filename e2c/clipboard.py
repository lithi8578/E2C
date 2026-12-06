"""OSC 52 terminal clipboard helper (works on Wayland, X11, WSL, macOS, SSH)."""

from __future__ import annotations

import base64
import os
import sys
from typing import TextIO


def format_osc52(text: str, *, tmux_passthrough: bool | None = None) -> str:
    """Build an OSC 52 escape sequence for copying UTF-8 `text` to clipboard."""
    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    seq = f"\033]52;c;{b64}\007"
    if tmux_passthrough is None:
        tmux_passthrough = bool(os.environ.get("TMUX"))
    if tmux_passthrough:
        # Wrap for tmux passthrough (requires `set -g allow-passthrough on` or `set-clipboard on`)
        seq = f"\033Ptmux;\033{seq}\033\\"
    return seq


def copy_osc52(text: str, *, stream: TextIO | None = None) -> None:
    """Write an OSC 52 sequence to the terminal (prefers /dev/tty if stdout is redirected)."""
    seq = format_osc52(text)
    if stream is not None:
        stream.write(seq)
        stream.flush()
        return

    # If stdout is piped, try writing OSC 52 directly to /dev/tty when available
    if not sys.stdout.isatty() and os.path.exists("/dev/tty"):
        try:
            with open("/dev/tty", "w", encoding="utf-8") as tty:
                tty.write(seq)
                tty.flush()
            return
        except OSError:
            pass

    sys.stdout.write(seq)
    sys.stdout.flush()
