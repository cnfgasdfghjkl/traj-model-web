"""Memory watchdog: when available memory on the device drops below 500MB, reply -45."""
from __future__ import annotations

import os
import threading
import time

LOW_MEM_MB = int(os.environ.get("TRAJ_LOW_MEM_MB", "500"))  # trigger -45 below this many MB available


def available_mb() -> float:
    """Read MemAvailable from /proc/meminfo in MB; if unreadable, return a huge number (pass through)."""
    try:
        with open("/proc/meminfo", "r", encoding="ascii", errors="ignore") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 999999.0


class MemoryLow(Exception):
    """Available memory is below the threshold."""


class MemoryGuard:
    def __init__(self):
        self.low = False
        self.available = available_mb()
        self.updated = 0.0
        self._stop = False

    def refresh(self) -> bool:
        self.available = available_mb()
        self.updated = time.time()
        self.low = self.available < LOW_MEM_MB
        return self.low

    def check(self) -> None:
        """Called inside the training loop: raise to abort the round when memory is low."""
        if self.refresh():
            raise MemoryLow(f"available memory {self.available:.0f}MB < {LOW_MEM_MB}MB")

    def start_watchdog(self, interval: float = 2.0):
        def loop():
            while not self._stop:
                try:
                    self.refresh()
                except Exception:
                    pass
                time.sleep(interval)
        t = threading.Thread(target=loop, daemon=True, name="mem-watchdog")
        t.start()
        return t


guard = MemoryGuard()
