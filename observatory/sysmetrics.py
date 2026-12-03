"""Compute layer: measure this process's CPU and memory while a model trains.

Limit to state in the README: on a laptop, per-process numbers are reliable,
but the machine is also running other things, so treat them as indicative.
"""
from __future__ import annotations

import threading
import time

import psutil


class ResourceSampler:
    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._cpu: list[float] = []
        self._rss: list[int] = []
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        self._proc.cpu_percent(None)  # first call primes the counter
        while not self._stop.is_set():
            time.sleep(self.interval_s)
            self._cpu.append(self._proc.cpu_percent(None))
            self._rss.append(self._proc.memory_info().rss)

    def __enter__(self):
        self._rss_start = self._proc.memory_info().rss
        times = self._proc.cpu_times()
        self._cpu_start = times.user + times.system
        self._t0 = time.perf_counter()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.duration_s = time.perf_counter() - self._t0
        times = self._proc.cpu_times()
        self.cpu_time_s = times.user + times.system - self._cpu_start

    def summary(self) -> dict[str, float]:
        cpu = self._cpu or [0.0]
        rss = self._rss or [self._proc.memory_info().rss]
        peak = max(rss)
        return {
            "train_duration_s": round(self.duration_s, 3),
            # CPU seconds used by this process (user + system), all cores together.
            "cpu_time_s": round(self.cpu_time_s, 3),
            # 100% = one core fully busy; above 100% means several cores.
            "cpu_percent_avg": round(sum(cpu) / len(cpu), 1),
            "cpu_percent_max": round(max(cpu), 1),
            "memory_rss_peak_mb": round(peak / 2**20, 1),
            "memory_rss_delta_mb": round((peak - self._rss_start) / 2**20, 1),
            "cpu_count_logical": psutil.cpu_count(logical=True),
        }
