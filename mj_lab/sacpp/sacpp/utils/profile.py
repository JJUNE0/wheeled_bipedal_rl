"""Wall time per phase of the training loop (--sacppmh_profile_steps N, a diagnostic; off by default).

Inside a window of N vector steps that starts `warmup` vector steps after learning_starts (compilation and CUDA-graph
capture are over by then), every timed phase synchronises the GPU at its start and end, so a phase's time includes the
GPU work it launched. The window runs slightly slower than an unprofiled loop. At the end of the window it prints one
"[profile]" table (seconds, ms per vector step, share of the window) and, when $BENCH_OUT is set, writes
$BENCH_OUT/profile.json. Outside the window phase() is a no-op context.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
from collections import defaultdict

import torch

__all__ = ["PhaseTimer"]


class PhaseTimer:
    def __init__(self, steps: int, learning_starts: int, warmup: int = 100, cuda: bool = True):
        self.enabled = steps > 0
        self.start = learning_starts + warmup + 1
        self.stop = self.start + steps
        self.cuda = cuda and torch.cuda.is_available()
        self.active = False
        self.totals = defaultdict(float)
        self.window_t0 = None

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def step(self, global_step: int) -> None:
        """Call at the top of every vector step."""
        if not self.enabled:
            return
        if global_step == self.start:
            self._sync()
            self.window_t0 = time.perf_counter()
        elif global_step == self.stop:
            self._sync()
            self.report(time.perf_counter() - self.window_t0, self.stop - self.start)
            self.enabled = False
        self.active = self.enabled and self.start <= global_step < self.stop

    @contextlib.contextmanager
    def phase(self, name: str):
        if not self.active:
            yield
            return
        self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.totals[name] += time.perf_counter() - t0

    def report(self, window_s: float, steps: int) -> dict:
        rows = dict(self.totals)
        rows["(untimed)"] = window_s - sum(self.totals.values())
        out = {"vector_steps": steps, "window_s": window_s,
               "phases": {k: {"s": v, "ms_per_step": 1000.0 * v / steps, "share": v / window_s} for k, v in rows.items()}}
        print(f"[profile] {steps} vector steps, {window_s:.2f} s ({1000.0 * window_s / steps:.1f} ms per step)")
        for k, v in sorted(rows.items(), key=lambda kv: -kv[1]):
            print(f"[profile]   {k:<14s} {v:8.2f} s  {1000.0 * v / steps:8.2f} ms/step  {100.0 * v / window_s:5.1f} %")
        if os.environ.get("BENCH_OUT"):
            with open(os.path.join(os.environ["BENCH_OUT"], "profile.json"), "w") as f:
                json.dump(out, f, indent=1)
        return out
