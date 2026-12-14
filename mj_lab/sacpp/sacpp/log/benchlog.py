"""Run logger: metrics.csv, summary.json and agent_stats.jsonl under $BENCH_OUT (the same files as the RAL-SACPP benchmark).

Standard library only. The output directory comes from init(out_dir) or $BENCH_OUT; without one every module-level
call is a no-op.

metrics.csv   env_steps,wall_time_s,kind,return,success,episode_len,grad_steps  (one row per event, flushed)
summary.json  status (complete|incomplete), final/best eval return, timing, host (+ caller extras). An eval whose return
              is not a finite number (NaN, +-inf, None: a diverged critic) counts in n_nonfinite_evals, not n_evals;
              when the LAST logged eval is one, final_eval_return is None (no score; never the last finite eval).
agent_stats.jsonl  one JSON line per log_stats() call (training diagnostics; run_one publishes it)
EpisodeTracker     training-episode returns of a vectorised env (numpy or torch, any device) for kind=train rows
wall_time_s counts from start() (training start, after env/model construction); setup_s = start() - import time.
"""
import atexit
import csv
import json
import math
import os
import socket
import time

FIELDS = ["env_steps", "wall_time_s", "kind", "return", "success", "episode_len", "grad_steps"]
_IMPORT_T = time.time()


def _num(x):
    if x is None:
        return ""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return ""
    if math.isnan(x):
        return ""
    s = repr(x)
    return s[:-2] if s.endswith(".0") else s  # 500.0 -> "500"; 1e+20 and 0.5 unchanged


def _float_or_none(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


class EpisodeTracker:
    """Returns of the training episodes of a vectorised env, for kind=train rows.

    step(rew, done) takes one step's rewards and done flags (terminated or truncated) as numpy arrays or torch tensors
    of shape [N] on any device; pop() gives (mean return, mean length, count) of the episodes that ended since the last
    pop, or None. discard_running() forgets the episodes in progress: call it after anything that resets the env, such
    as an evaluation on the training env. Only arithmetic operators are used (out of place, so torch inference tensors
    are fine), which keeps this module dependency-free; one host sync per step (the number of finished episodes)."""

    def __init__(self):
        self._ret = None
        self._len = None
        self._sum = 0.0
        self._sum_len = 0.0
        self._n = 0

    def step(self, rew, done):
        if self._ret is None:
            self._ret = rew * 0.0
            self._len = rew * 0.0
        self._ret = self._ret + rew
        self._len = self._len + 1
        d = done != 0
        n = int(d.sum())
        if n:
            self._sum += float((self._ret * d).sum())
            self._sum_len += float((self._len * d).sum())
            self._n += n
            keep = ~d
            self._ret = self._ret * keep
            self._len = self._len * keep

    def pop(self):
        if not self._n:
            return None
        out = (self._sum / self._n, self._sum_len / self._n, self._n)
        self._sum, self._sum_len, self._n = 0.0, 0.0, 0
        return out

    def discard_running(self):
        self._ret = None
        self._len = None


class BenchLog:
    def __init__(self, out_dir):
        self.out_dir = str(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "metrics.csv")
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self._fp = open(path, "a", newline="", buffering=1)
        self._w = csv.writer(self._fp, lineterminator="\n")
        if new:
            self._w.writerow(FIELDS)
            self._fp.flush()
        self.t0 = None
        self.setup_s = None
        self.evals = []                  # (env_steps, return) of the finite evals
        self.n_nonfinite_evals = 0
        self.last_eval_finite = True     # False once the latest logged eval had no finite return
        self.last_env_steps = 0
        self.finalized = False
        atexit.register(self._atexit)

    def start(self):
        if self.t0 is None:
            self.t0 = time.time()
            self.setup_s = self.t0 - _IMPORT_T

    def _row(self, kind, env_steps, ret, success, episode_len, grad_steps):
        self.start()
        self.last_env_steps = max(self.last_env_steps, int(env_steps))
        self._w.writerow([int(env_steps), "%.3f" % (time.time() - self.t0), kind, _num(ret), _num(success),
                          _num(episode_len), "" if grad_steps is None else int(grad_steps)])
        self._fp.flush()

    def log_eval(self, env_steps, ret, success=None, episode_len=None, grad_steps=None):
        self._row("eval", env_steps, ret, success, episode_len, grad_steps)
        r = _float_or_none(ret)          # None for NaN, +-inf and anything that is not a number
        self.last_eval_finite = r is not None
        if r is None:
            self.n_nonfinite_evals += 1
        else:
            self.evals.append((int(env_steps), r))

    def log_train(self, env_steps, ret, success=None, episode_len=None, grad_steps=None):
        self._row("train", env_steps, ret, success, episode_len, grad_steps)

    def log_stats(self, env_steps, grad_steps=None, **metrics):
        """Append one JSON line {env_steps, grad_steps, <metric>: float or null} to agent_stats.jsonl. The file is opened
        per call, so every line written survives a killed run."""
        rec = {"env_steps": int(env_steps), "grad_steps": None if grad_steps is None else int(grad_steps)}
        rec.update((k, _float_or_none(v)) for k, v in metrics.items())
        with open(os.path.join(self.out_dir, "agent_stats.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def finalize(self, status="complete", **extra):
        if self.finalized:
            return
        try:
            rets = [r for _, r in self.evals]
            summary = {
                "status": status,
                "final_eval_return": rets[-1] if rets and self.last_eval_finite else None,
                "best_eval_return": max(rets) if rets else None,
                "n_evals": len(rets),
                "n_nonfinite_evals": self.n_nonfinite_evals,
                "env_steps": self.last_env_steps,
                "train_wall_s": round(time.time() - self.t0, 3) if self.t0 else None,
                "setup_s": round(self.setup_s, 3) if self.setup_s is not None else None,
                "host": socket.gethostname(),
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            summary.update(extra)
            tmp = os.path.join(self.out_dir, "summary.json.tmp")
            with open(tmp, "w") as f:
                json.dump(summary, f, indent=1, default=str)
            os.replace(tmp, os.path.join(self.out_dir, "summary.json"))
            self.finalized = True  # only after summary.json is written, so a failed write can be retried
        finally:
            try:
                self._fp.close()
            except OSError:  # a close error must not mask an exception from the write above
                pass

    def _atexit(self):
        if not self.finalized:
            self.finalize(status="incomplete")


_LOG = None


def init(out_dir=None):
    global _LOG
    if _LOG is None:
        out_dir = out_dir or os.environ.get("BENCH_OUT")
        if out_dir:
            _LOG = BenchLog(out_dir)
    return _LOG


def start():
    lg = init()
    if lg:
        lg.start()


def log_eval(env_steps, ret, success=None, episode_len=None, grad_steps=None):
    lg = init()
    if lg:
        lg.log_eval(env_steps, ret, success, episode_len, grad_steps)


def log_train(env_steps, ret, success=None, episode_len=None, grad_steps=None):
    lg = init()
    if lg:
        lg.log_train(env_steps, ret, success, episode_len, grad_steps)


def log_stats(env_steps, grad_steps=None, **metrics):
    lg = init()
    if lg:
        lg.log_stats(env_steps, grad_steps, **metrics)


def finalize(status="complete", **extra):
    lg = init()
    if lg:
        lg.finalize(status, **extra)
