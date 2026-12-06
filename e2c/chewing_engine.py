"""ctypes wrapper around libchewing3 for default decoding and candidate extraction."""

from __future__ import annotations

import ctypes
import ctypes.util
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .keymap import SyllableToken, split_keystrokes_to_syllables
from .parser import Segment, parse_input

# libchewing internal preedit buffer typically caps around 39-50 chars.
# Keep chunks safely below that limit so libchewing never auto-commits mid-segment.
DEFAULT_CHUNK_SIZE = 28


# Archaic Big5 variants that collide with common Simplified Chinese characters
_SIMPLIFIED_COLLISION_CHARS: frozenset[str] = frozenset("确复")


def is_traditional_text(text: str) -> bool:
    """Return True if all chars fit in Big5/CP950 and avoid Simplified-collision variants."""
    if any(ch in _SIMPLIFIED_COLLISION_CHARS for ch in text):
        return False
    try:
        text.encode("cp950")
        return True
    except UnicodeEncodeError:
        return False


@dataclass
class PositionCandidates:
    """Candidates anchored at character index `pos` within a decoded Zhuyin chunk.

    Because `phraseChoiceRearward` is set to 0 (forward mode), all phrase
    candidates listed at `pos` START at `pos` (covering `pos .. pos + len(cand) - 1`).
    """

    pos: int
    default_char: str
    syllable: SyllableToken
    # Multi-character phrase candidates starting at `pos`, ordered as returned by libchewing
    phrase_candidates: list[str] = field(default_factory=list)
    # Single-character candidates at `pos`, ordered as returned by libchewing
    char_candidates: list[str] = field(default_factory=list)
    # Full ordered list (phrases first, then single chars) for easy inspection
    all_candidates: list[str] = field(default_factory=list)


@dataclass
class ChunkResult:
    """libchewing result for one contiguous Zhuyin chunk."""

    raw_keys: str
    default_text: str
    positions: list[PositionCandidates]
    expected_len: int = 0
    length_mismatch: bool = False


@dataclass
class DecodeResult:
    """Full decoded result for a line (including literal punctuation/English segments)."""

    raw_input: str
    default_text: str
    segments: list[Segment | ChunkResult]


def _load_libchewing(lib_path: str | None = None) -> ctypes.CDLL:
    """Locate and load libchewing shared library."""
    candidates: list[str] = []
    if lib_path:
        candidates.append(lib_path)
    found = ctypes.util.find_library("chewing")
    if found:
        candidates.append(found)
    candidates.extend(
        [
            "libchewing.so.3",
            "libchewing.so",
            "/usr/lib/x86_64-linux-gnu/libchewing.so.3",
            "/usr/lib/aarch64-linux-gnu/libchewing.so.3",
            "/usr/local/lib/libchewing.so.3",
            "libchewing.3.dylib",
            "libchewing.dylib",
            "chewing.dll",
        ]
    )

    last_err: Exception | None = None
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError as exc:
            last_err = exc

    raise RuntimeError(
        "Could not load libchewing shared library. "
        "On Ubuntu/Debian/Kali (WSL/Linux), install it with:\n"
        "  sudo apt update && sudo apt install -y libchewing3 libchewing3-data"
    ) from last_err


class ChewingEngine:
    """Stateless-feeling wrapper over a libchewing context."""

    def __init__(
        self,
        *,
        lib_path: str | None = None,
        max_chi_symbol_len: int = 39,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        isolated_user_dict: bool = True,
        filter_simplified: bool = True,
    ) -> None:
        self._lib = _load_libchewing(lib_path)
        self._bind_functions()
        self.max_chi_symbol_len = max_chi_symbol_len
        self.chunk_size = chunk_size
        self.isolated_user_dict = isolated_user_dict
        self.filter_simplified = filter_simplified
        self._temp_dir: str | None = None
        self._ctx = self._create_context(isolated_user_dict=isolated_user_dict)
        if not self._ctx:
            raise RuntimeError("chewing_new() / chewing_new2() returned NULL")
        self._configure_context()

    def _create_context(self, *, isolated_user_dict: bool) -> int | None:
        """Create a ChewingContext, isolating the user dictionary when requested."""
        if isolated_user_dict and hasattr(self._lib, "chewing_new2"):
            # 1. Preferred: SQLite in-memory user dictionary (zero disk state, zero contamination)
            ctx = self._lib.chewing_new2(None, b":memory:", None, None)
            if ctx:
                return ctx
            # 2. Fallback: fresh temporary file for libchewing builds without ":memory:" support
            self._temp_dir = tempfile.mkdtemp(prefix="e2c_chewing_")
            user_path = str(Path(self._temp_dir) / "uhash.dat").encode("utf-8")
            ctx = self._lib.chewing_new2(None, user_path, None, None)
            if ctx:
                return ctx
        return self._lib.chewing_new()

    def _bind_functions(self) -> None:
        lib = self._lib
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_char_p = ctypes.c_char_p

        lib.chewing_new.argtypes = []
        lib.chewing_new.restype = c_void_p

        if hasattr(lib, "chewing_new2"):
            lib.chewing_new2.argtypes = [c_char_p, c_char_p, c_void_p, c_void_p]
            lib.chewing_new2.restype = c_void_p

        lib.chewing_delete.argtypes = [c_void_p]
        lib.chewing_delete.restype = None

        lib.chewing_Reset.argtypes = [c_void_p]
        lib.chewing_Reset.restype = c_int

        lib.chewing_free.argtypes = [c_void_p]
        lib.chewing_free.restype = None

        lib.chewing_set_maxChiSymbolLen.argtypes = [c_void_p, c_int]
        lib.chewing_set_maxChiSymbolLen.restype = None

        lib.chewing_set_candPerPage.argtypes = [c_void_p, c_int]
        lib.chewing_set_candPerPage.restype = None

        lib.chewing_set_phraseChoiceRearward.argtypes = [c_void_p, c_int]
        lib.chewing_set_phraseChoiceRearward.restype = None

        lib.chewing_set_autoShiftCur.argtypes = [c_void_p, c_int]
        lib.chewing_set_autoShiftCur.restype = None

        lib.chewing_set_KBType.argtypes = [c_void_p, c_int]
        lib.chewing_set_KBType.restype = c_int

        # Keystroke handlers
        lib.chewing_handle_Default.argtypes = [c_void_p, c_int]
        lib.chewing_handle_Default.restype = c_int

        lib.chewing_handle_Space.argtypes = [c_void_p]
        lib.chewing_handle_Space.restype = c_int

        lib.chewing_handle_Enter.argtypes = [c_void_p]
        lib.chewing_handle_Enter.restype = c_int

        lib.chewing_handle_Home.argtypes = [c_void_p]
        lib.chewing_handle_Home.restype = c_int

        lib.chewing_handle_Right.argtypes = [c_void_p]
        lib.chewing_handle_Right.restype = c_int

        lib.chewing_handle_Left.argtypes = [c_void_p]
        lib.chewing_handle_Left.restype = c_int

        lib.chewing_handle_Down.argtypes = [c_void_p]
        lib.chewing_handle_Down.restype = c_int

        lib.chewing_handle_Esc.argtypes = [c_void_p]
        lib.chewing_handle_Esc.restype = c_int

        # Buffer inspection
        lib.chewing_buffer_Check.argtypes = [c_void_p]
        lib.chewing_buffer_Check.restype = c_int

        lib.chewing_buffer_Len.argtypes = [c_void_p]
        lib.chewing_buffer_Len.restype = c_int

        lib.chewing_buffer_String.argtypes = [c_void_p]
        lib.chewing_buffer_String.restype = c_void_p

        lib.chewing_cursor_Current.argtypes = [c_void_p]
        lib.chewing_cursor_Current.restype = c_int

        # Modern keyboardless candidate API (libchewing >= 0.4.0)
        lib.chewing_cand_open.argtypes = [c_void_p]
        lib.chewing_cand_open.restype = c_int

        lib.chewing_cand_close.argtypes = [c_void_p]
        lib.chewing_cand_close.restype = c_int

        lib.chewing_cand_TotalChoice.argtypes = [c_void_p]
        lib.chewing_cand_TotalChoice.restype = c_int

        lib.chewing_cand_string_by_index_static.argtypes = [c_void_p, c_int]
        lib.chewing_cand_string_by_index_static.restype = c_char_p

        lib.chewing_cand_list_first.argtypes = [c_void_p]
        lib.chewing_cand_list_first.restype = c_int

        lib.chewing_cand_list_next.argtypes = [c_void_p]
        lib.chewing_cand_list_next.restype = c_int

        lib.chewing_cand_list_has_next.argtypes = [c_void_p]
        lib.chewing_cand_list_has_next.restype = c_int

    def _configure_context(self) -> None:
        # KB_DEFAULT (0) = Daqian standard Zhuyin layout
        self._lib.chewing_set_KBType(self._ctx, 0)
        self._lib.chewing_set_maxChiSymbolLen(self._ctx, self.max_chi_symbol_len)
        self._lib.chewing_set_candPerPage(self._ctx, 10)
        # Forward mode (0): cursor at `pos` inspects phrases STARTING at `pos`
        self._lib.chewing_set_phraseChoiceRearward(self._ctx, 0)
        self._lib.chewing_set_autoShiftCur(self._ctx, 0)

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.chewing_delete(self._ctx)
            self._ctx = None
        if getattr(self, "_temp_dir", None):
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    def __enter__(self) -> "ChewingEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _read_buffer_string(self) -> str:
        ptr = self._lib.chewing_buffer_String(self._ctx)
        if not ptr:
            return ""
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return raw.decode("utf-8") if raw else ""
        finally:
            self._lib.chewing_free(ptr)

    def _feed_syllables(self, syllables: Sequence[SyllableToken]) -> None:
        self._lib.chewing_Reset(self._ctx)
        self._configure_context()
        for syl in syllables:
            for ch in syl.keys:
                if ch == " ":
                    self._lib.chewing_handle_Space(self._ctx)
                else:
                    self._lib.chewing_handle_Default(self._ctx, ord(ch))

    def _collect_candidates_at_cursor(self, max_per_bucket: int = 30) -> tuple[list[str], list[str], list[str]]:
        """Collect phrase & single-character candidates at the current cursor position."""
        phrases: list[str] = []
        chars: list[str] = []
        all_cands: list[str] = []
        seen: set[str] = set()

        rc = self._lib.chewing_cand_open(self._ctx)
        if rc != 0:
            return phrases, chars, all_cands

        try:
            self._lib.chewing_cand_list_first(self._ctx)
            # Cycle through all length buckets (longest phrase -> ... -> single char)
            for _ in range(16):
                total = self._lib.chewing_cand_TotalChoice(self._ctx)
                limit = min(total, max_per_bucket)
                for idx in range(limit):
                    raw = self._lib.chewing_cand_string_by_index_static(self._ctx, idx)
                    if not raw:
                        continue
                    cand = raw.decode("utf-8")
                    if cand in seen:
                        continue
                    if self.filter_simplified and not is_traditional_text(cand):
                        continue
                    seen.add(cand)
                    all_cands.append(cand)
                    if len(cand) > 1:
                        phrases.append(cand)
                    else:
                        chars.append(cand)

                if not self._lib.chewing_cand_list_has_next(self._ctx):
                    break
                if self._lib.chewing_cand_list_next(self._ctx) != 0:
                    break
        finally:
            self._lib.chewing_cand_close(self._ctx)

        return phrases, chars, all_cands

    def decode_chunk(
        self,
        syllables: Sequence[SyllableToken],
        *,
        with_candidates: bool = True,
        max_candidates: int = 30,
    ) -> ChunkResult:
        """Decode one chunk of syllables (len <= chunk_size)."""
        if not syllables:
            return ChunkResult(raw_keys="", default_text="", positions=[])

        self._feed_syllables(syllables)
        default_text = self._read_buffer_string()
        buf_len = self._lib.chewing_buffer_Len(self._ctx)

        positions: list[PositionCandidates] = []
        if with_candidates and buf_len > 0:
            self._lib.chewing_handle_Home(self._ctx)
            for pos in range(buf_len):
                phrases, chars, all_cands = self._collect_candidates_at_cursor(
                    max_per_bucket=max_candidates
                )
                default_ch = default_text[pos] if pos < len(default_text) else ""
                syl = (
                    syllables[pos]
                    if pos < len(syllables)
                    else SyllableToken(keys="", zhuyin="")
                )
                positions.append(
                    PositionCandidates(
                        pos=pos,
                        default_char=default_ch,
                        syllable=syl,
                        phrase_candidates=phrases,
                        char_candidates=chars,
                        all_candidates=all_cands,
                    )
                )
                self._lib.chewing_handle_Right(self._ctx)

        return ChunkResult(
            raw_keys="".join(s.keys for s in syllables),
            default_text=default_text,
            positions=positions,
            expected_len=len(syllables),
            length_mismatch=(len(default_text) != len(syllables)),
        )

    def decode_line(
        self,
        raw_line: str,
        *,
        with_candidates: bool = True,
        max_candidates: int = 30,
    ) -> DecodeResult:
        """Parse backtick literals + Zhuyin segments and decode the full line."""
        parsed = parse_input(raw_line)
        out_segments: list[Segment | ChunkResult] = []
        text_parts: list[str] = []

        for seg in parsed:
            if seg.kind == "literal":
                out_segments.append(seg)
                text_parts.append(seg.text)
            else:
                syllables = split_keystrokes_to_syllables(seg.text)
                for start in range(0, len(syllables), self.chunk_size):
                    sub = syllables[start : start + self.chunk_size]
                    chunk = self.decode_chunk(
                        sub,
                        with_candidates=with_candidates,
                        max_candidates=max_candidates,
                    )
                    out_segments.append(chunk)
                    text_parts.append(chunk.default_text)

        return DecodeResult(
            raw_input=raw_line,
            default_text="".join(text_parts),
            segments=out_segments,
        )
