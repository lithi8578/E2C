"""Input parser that separates Zhuyin keystroke segments from backtick-escaped literals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Segment:
    """A piece of user input: either Daqian keystrokes or a literal string."""

    kind: Literal["zhuyin", "literal"]
    text: str


def parse_input(raw_line: str) -> list[Segment]:
    """Split an input line into alternating `zhuyin` and `literal` segments.

    Rules:
    - Text wrapped in backticks `` `...` `` is kept verbatim as a `literal`
      segment (used for punctuation like `` `,` `` or English words like `` `git` ``).
    - Two consecutive backticks inside a literal (`` `` ``) are treated as an
      empty literal; unclosed trailing backtick treats the rest of the line as
      literal so the user does not lose text.
    - Everything outside backticks is treated as `zhuyin` keystrokes.
    """
    segments: list[Segment] = []
    buf: list[str] = []
    in_literal = False

    for ch in raw_line:
        if ch == "`":
            if buf:
                segments.append(
                    Segment(kind="literal" if in_literal else "zhuyin", text="".join(buf))
                )
                buf.clear()
            in_literal = not in_literal
        else:
            buf.append(ch)

    if buf:
        segments.append(
            Segment(kind="literal" if in_literal else "zhuyin", text="".join(buf))
        )

    return segments
