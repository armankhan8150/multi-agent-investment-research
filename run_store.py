"""Thread-safe, bounded storage for completed Streamlit analysis runs."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any


class RunStore:
    def __init__(
        self,
        max_entries: int = 128,
        ttl_seconds: float = 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def put(self, run_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._expire()
            self._entries.pop(run_id, None)
            self._entries[run_id] = (self._clock(), result)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def pop(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._expire()
            entry = self._entries.pop(run_id, None)
            return entry[1] if entry else None

    def _expire(self) -> None:
        now = self._clock()
        expired = [
            run_id
            for run_id, (created_at, _) in self._entries.items()
            if now - created_at >= self._ttl_seconds
        ]
        for run_id in expired:
            self._entries.pop(run_id, None)
