"""Japanese text to katakana."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

from . import _models, _native

__all__ = ["Analysis", "Entry", "Segment", "Yomogi"]


@dataclass(frozen=True, slots=True)
class Entry:
    """A dictionary candidate. Higher priority increases its score at the start of a match."""

    surface: str
    reading: str
    pronunciation: str | None = None
    priority: float = 5.0
    embedding: list[int] | None = None


@dataclass(frozen=True, slots=True)
class Segment:
    """Offsets index the normalized text in Unicode code points, end exclusive."""

    start: int
    end: int
    surface: str
    reading: str
    pronunciation: str | None
    replacement: str | None
    rule: str | None


@dataclass(frozen=True, slots=True)
class Analysis:
    text: str
    normalized_text: str
    rewritten_text: str
    reading: str
    segments: tuple[Segment, ...]


class Yomogi:
    """Load one model and reuse it for successive sentences."""

    def __init__(
        self, version: str = _models.DEFAULT, *, extra_entries: Sequence[Entry] = ()
    ) -> None:
        self._engine = _native.load(_models.load(version), extra_entries)
        self._version = version

    @property
    def version(self) -> str:
        return self._version

    def normalize(self, text: str) -> str:
        """Apply the model's input normalization without running inference."""
        return self._engine.normalize(text)

    @overload
    def read(self, text: str, *, detailed: Literal[False] = False) -> str: ...

    @overload
    def read(self, text: str, *, detailed: Literal[True]) -> Analysis: ...

    @overload
    def read(self, text: str, *, detailed: bool) -> str | Analysis: ...

    def read(self, text: str, *, detailed: bool = False) -> str | Analysis:
        """Return katakana, optionally including each segment and its numeric expansion."""
        if not detailed:
            return self._engine.read(text, False)
        normalized, reading, rows = self._engine.read(text, True)
        segments = tuple(
            Segment(start, end, normalized[start:end], read, pron, replacement, rule)
            for start, end, read, pron, replacement, rule in rows
        )
        rewritten = "".join(
            s.surface if s.replacement is None else s.replacement for s in segments
        )
        return Analysis(text, normalized, rewritten, reading, segments)
