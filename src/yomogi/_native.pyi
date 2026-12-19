from collections.abc import Sequence
from typing import Literal, overload

from . import Entry

type _Row = tuple[int, int, str, str | None, str | None, str | None]

class Engine:
    def normalize(self, text: str, /) -> str: ...
    @overload
    def read(self, text: str, detailed: Literal[False], /) -> str: ...
    @overload
    def read(
        self, text: str, detailed: Literal[True], /
    ) -> tuple[str, str, list[_Row]]: ...

def load(parts: tuple[bytes, ...], extra_entries: Sequence[Entry], /) -> Engine: ...
