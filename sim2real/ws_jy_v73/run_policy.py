#!/usr/bin/env python3
"""Run FlaminGO-Light v7.3 policy (default: v73_flatfix_40k) on f4-light with f4_light_sdk.

    python3 run_policy.py --zero_torque                  # record shoulder angles with zero torque
    python3 run_policy.py check                          # offline: no robot is touched
    python3 run_policy.py check --passive                # passive check of core limits + MCU wheel sniffer
    python3 run_policy.py joy                            # joystick check: no robot is touched
    python3 run_policy.py run                            # joystick: left stick Y = lin_vel_x, left stick X = ang_vel_z
    python3 run_policy.py run --input keyboard           # w/s = lin_vel_x, a/d = ang_vel_z, space = stop, q = quit
    python3 run_policy.py run --input fixed --vx 0.35 --duration 5

Commands are kept inside what the policy was trained on (for v73_flatfix_40k: -0.40..+0.55 m/s and -0.60..+0.60 rad/s,
with lateral speed and height command always 0). See README.md before the first run.
"""

import argparse
import array
import csv
import gc
import hashlib
import json
import math
import os
import re
import select
import struct
import subprocess
import sys
import termios
import time
import tty
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "configs" / "flamingo_light_v73_flatfix_40k.yaml"
CORE_YAML_DIR = Path("/etc/f4_light_core/yaml")
OBS_KEYS = ("dof_pos", "dof_vel", "ang_vel", "proj_grav")
OBS_LEN = {"dof_pos": 2, "dof_vel": 4, "ang_vel": 3, "proj_grav": 3}


# ----------------------------------------------------------------------------------------------- config
def load_config(path):
    path = Path(path).expanduser().resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)

    def rel(p):
        p = Path(os.path.expanduser(str(p)))
        return str(p if p.is_absolute() else (path.parent / p).resolve())

    cfg["policy"]["onnx"] = rel(cfg["policy"]["onnx"])
    if cfg.get("check", {}).get("trace_dir"):
        cfg["check"]["trace_dir"] = rel(cfg["check"]["trace_dir"])
    if cfg.get("check", {}).get("parity_fixture"):
        cfg["check"]["parity_fixture"] = rel(cfg["check"]["parity_fixture"])
    cfg["_path"] = str(path)
    return cfg


def onnx_io(path):
    """Graph inputs/outputs of an ONNX file, read straight from the protobuf (no onnx package needed)."""

    def varint(b, i):
        r = s = 0
        while True:
            c = b[i]
            i += 1
            r |= (c & 0x7F) << s
            s += 7
            if not c & 0x80:
                return r, i

    def fields(b):
        i = 0
        while i < len(b):
            key, i = varint(b, i)
            fn, wt = key >> 3, key & 7
            if wt == 0:
                v, i = varint(b, i)
            elif wt == 1:
                v, i = b[i:i + 8], i + 8
            elif wt == 2:
                n, i = varint(b, i)
                v, i = b[i:i + n], i + n
            elif wt == 5:
                v, i = b[i:i + 4], i + 4
            else:
                raise ValueError(f"bad protobuf wire type {wt}")
            yield fn, v

    def value_info(b):
        name, dims = None, []
        for fn, v in fields(b):
            if fn == 1:
                name = v.decode()
            elif fn == 2:
                for f2, v2 in fields(v):
                    if f2 == 1:
                        for f3, v3 in fields(v2):
                            if f3 == 2:
                                for f4, v4 in fields(v3):
                                    if f4 == 1:
                                        d = None
                                        for f5, v5 in fields(v4):
                                            d = v5 if f5 == 1 else (v5.decode() if f5 == 2 else d)
                                        dims.append(d)
        return name, dims

    with open(path, "rb") as f:
        data = f.read()
    ins, outs = [], []
    for fn, v in fields(data):
        if fn == 7:
            for f, gv in fields(v):
                if f == 11:
                    ins.append(value_info(gv))
                elif f == 12:
                    outs.append(value_info(gv))
    return ins, outs


# ----------------------------------------------------------------------------------------------- command
class CommandAxis:
    """One command axis (lin_vel_x or ang_vel_z), kept inside what the policy was trained on.

    config block (all optional except trained_range):
        trained_range: [lo, hi]   signed range of the NON-ZERO commands seen in training (0 = stand is always allowed)
        max: hi                   largest positive command sent (0 or below: no positive commands)
        min: 0.0                  most negative command sent (< 0 enables backward / clockwise)
        min_moving: <auto>        smallest |command| other than 0 (auto: lo if lo > 0, -hi if hi < 0, else 0)
    Allowed values: 0, [min_moving, max] and, if min < 0, [min, -min_moving]. A missing block = always 0.
    """

    def __init__(self, name, unit, acfg, deadzone, step, cap=None, allow_untrained=False):
        self.name, self.unit = name, unit
        self.deadzone, self.step = float(deadzone), float(step)
        self.enabled = acfg is not None
        if not self.enabled:
            self.lo = self.hi = self.min = self.max = self.min_moving = 0.0
            self.untrained = False
            return
        self.lo, self.hi = (float(x) for x in acfg["trained_range"])
        floor = self.lo if self.lo > 0 else (-self.hi if self.hi < 0 else 0.0)
        self.min_moving = float(acfg.get("min_moving", floor))
        self.max = float(acfg.get("max", max(self.hi, 0.0)))
        self.min = float(acfg.get("min", 0.0))
        if cap is not None:  # --max-vx / --max-wz: caps both directions
            self.max = min(self.max, float(cap))
            self.min = max(self.min, -float(cap))
        fwd = self.max >= self.min_moving and self.max > 0
        back = self.min <= -self.min_moving and self.min < 0
        bad = []
        if fwd and (self.min_moving < self.lo - 1e-9 or self.max > self.hi + 1e-9):
            bad.append(f"[{self.min_moving}, {self.max}]")
        if back and (self.min < self.lo - 1e-9 or -self.min_moving > self.hi + 1e-9):
            bad.append(f"[{self.min}, {-self.min_moving}]")
        self.untrained = bool(bad)
        if bad and not allow_untrained:
            raise SystemExit(f"{name} limits {' and '.join(bad)} {unit} leave the trained range [{self.lo}, {self.hi}] "
                             f"{unit} (add --allow-untrained only if you really mean it)")
        if not fwd and not back:
            raise SystemExit(f"{name}: no moving command left (max {self.max}, min {self.min}, smallest trained "
                             f"|command| {self.min_moving} {unit})")
        self.fwd, self.back = fwd, back

    def describe(self):
        if not self.enabled:
            return "always 0 (trained at 0 only)"
        if self.min_moving == 0.0:  # continuous range through 0
            return f"{self.min if self.back else 0.0:+.2f}..{self.max if self.fwd else 0.0:+.2f} {self.unit}"
        parts = ["0"]
        if self.fwd:
            parts.append(f"{self.min_moving:.2f}..{self.max:.2f}")
        if self.back:
            parts.append(f"{self.min:.2f}..{-self.min_moving:.2f}")
        return " or ".join(parts) + f" {self.unit}"

    def from_stick(self, s):
        """s: normalized stick in [-1, 1] (positive = forward / left). Deadzone and disabled directions -> 0."""
        if not self.enabled or s is None or not math.isfinite(s) or abs(s) <= self.deadzone:
            return 0.0
        frac = min(1.0, (abs(s) - self.deadzone) / (1.0 - self.deadzone))
        if s > 0:
            return self.min_moving + (self.max - self.min_moving) * frac if self.fwd else 0.0
        return -(self.min_moving + (-self.min - self.min_moving) * frac) if self.back else 0.0

    def snap(self, v):
        """Any value -> 0 or the nearest allowed value."""
        if not self.enabled or not math.isfinite(v) or v == 0.0 or abs(v) < 0.5 * self.min_moving:
            return 0.0
        if v > 0:
            return min(self.max, max(self.min_moving, v)) if self.fwd else 0.0
        return max(self.min, min(-self.min_moving, v)) if self.back else 0.0

    def key_up(self, v):
        if not self.enabled:
            return 0.0
        if v < 0:
            n = v + self.step
            return 0.0 if n > -self.min_moving + 1e-9 else n
        if v == 0:
            return max(self.min_moving, self.step) if self.fwd else 0.0
        return min(self.max, v + self.step)

    def key_down(self, v):
        if not self.enabled:
            return 0.0
        if v > 0:
            n = v - self.step
            return 0.0 if n < self.min_moving - 1e-9 else n
        if v == 0:
            return -max(self.min_moving, self.step) if self.back else 0.0
        return max(self.min, v - self.step)


def make_axes(ccfg, max_vx=None, max_wz=None, allow_untrained=False):
    dz, st = ccfg["stick_deadzone"], ccfg["keyboard_step"]
    vx = CommandAxis("lin_vel_x", "m/s", ccfg["lin_vel_x"], dz, st, max_vx, allow_untrained)
    wz = CommandAxis("ang_vel_z", "rad/s", ccfg.get("ang_vel_z"), dz, ccfg.get("keyboard_step_wz", 0.2), max_wz,
                     allow_untrained)
    return vx, wz


class AxesShaper:
    """Independent lin_vel_x / ang_vel_z limits (configs with `command.lin_vel_x` / `command.ang_vel_z`)."""

    def __init__(self, ccfg, max_vx=None, max_wz=None, allow_untrained=False):
        self.vx, self.wz = make_axes(ccfg, max_vx, max_wz, allow_untrained)
        self.yaw_enabled = self.wz.enabled
        self.untrained = self.vx.untrained or self.wz.untrained

    def describe(self):
        return [f"lin_vel_x: {self.vx.describe()}",
                f"ang_vel_z: {self.wz.describe()}" + ("   -> straight only" if not self.wz.enabled else "   (+ = turn left)")]

    def from_sticks(self, sy, sx):
        return self.vx.from_stick(sy), self.wz.from_stick(sx)

    def snap(self, vx, wz):
        return self.vx.snap(vx), self.wz.snap(wz)

    def key(self, vx, wz, k):
        if k == "w":
            return self.vx.key_up(vx), wz
        if k == "s":
            return self.vx.key_down(vx), wz
        if k == "a":
            return vx, self.wz.key_up(wz)
        if k == "d":
            return vx, self.wz.key_down(wz)
        return vx, wz

    def fixed_error(self, vx, wz):
        if abs(self.vx.snap(vx) - vx) > 1e-9:
            return f"--vx {vx}: lin_vel_x = {self.vx.describe()}"
        if abs(self.wz.snap(wz) - wz) > 1e-9:
            return f"--wz {wz}: ang_vel_z = {self.wz.describe()}"
        return None


class ModeShaper:
    """Trained command set given as modes (`command.modes`): every command sent lies inside one of them.

    mode: {name, vx: [lo, hi], wz_abs: [lo, hi]} - wz may take either sign (+ = turn left). A command (vx, wz) is in
    the mode if lo <= vx <= hi and lo <= |wz| <= hi. Combinations outside every mode (e.g. backward + turn when only
    forward + turn was trained) are never sent: sticks fall back to the larger deflection, keys/--vx/--wz snap or fail.
    --max-vx / --max-wz cap the ranges (a mode whose range falls below its lower bound is dropped).
    """

    def __init__(self, ccfg, max_vx=None, max_wz=None, allow_untrained=False):
        self.dz = float(ccfg["stick_deadzone"])
        self.step_vx = float(ccfg.get("keyboard_step", 0.05))
        self.step_wz = float(ccfg.get("keyboard_step_wz", 0.1))
        self.modes = []
        for m in ccfg["modes"]:
            vlo, vhi = sorted(float(x) for x in m["vx"])
            wlo, whi = sorted(float(x) for x in m.get("wz_abs", (0.0, 0.0)))
            if max_vx is not None:
                vhi, vlo = min(vhi, float(max_vx)), max(vlo, -float(max_vx))
            if max_wz is not None:
                whi = min(whi, float(max_wz))
            if vlo > vhi + 1e-12 or wlo > whi + 1e-12:
                continue  # capped away
            self.modes.append({"name": m.get("name", "?"), "vx": (vlo, vhi), "wz": (wlo, whi)})
        if not any(m["vx"] == (0.0, 0.0) and m["wz"] == (0.0, 0.0) for m in self.modes):
            self.modes.insert(0, {"name": "stand", "vx": (0.0, 0.0), "wz": (0.0, 0.0)})
        if len(self.modes) < 2:
            raise SystemExit("no moving command mode left after --max-vx / --max-wz")
        self.yaw_enabled = any(m["wz"][1] > 0 for m in self.modes)
        self.untrained = False  # caps only shrink the trained set
        self.vnorm = max(max(abs(m["vx"][0]), abs(m["vx"][1])) for m in self.modes) or 1.0
        self.wnorm = max(m["wz"][1] for m in self.modes) or 1.0

    def describe(self):
        out = []
        for m in self.modes:
            v = "0" if m["vx"] == (0.0, 0.0) else f"{m['vx'][0]:+.2f}..{m['vx'][1]:+.2f} m/s"
            w = "0" if m["wz"][1] == 0.0 else f"+-{m['wz'][0]:.2f}..{m['wz'][1]:.2f} rad/s"
            out.append(f"mode {m['name']:<10s} vx {v:<18s} wz {w}")
        return out + ["(+wz = turn left; any other vx/wz combination is never sent)"]

    @staticmethod
    def _clip(x, lo, hi):
        return min(hi, max(lo, x))

    def snap(self, vx, wz):
        best, cost = (0.0, 0.0), None
        for m in self.modes:
            cv = self._clip(vx, *m["vx"])
            cw = math.copysign(self._clip(abs(wz), *m["wz"]), wz if wz != 0 else 1.0)
            c = ((vx - cv) / self.vnorm) ** 2 + ((wz - cw) / self.wnorm) ** 2
            if cost is None or c < cost - 1e-12:
                best, cost = (cv, cw if m["wz"][1] > 0 else 0.0), c
        return best

    def allowed(self, vx, wz):
        e = 1e-9
        return any(m["vx"][0] - e <= vx <= m["vx"][1] + e and m["wz"][0] - e <= abs(wz) <= m["wz"][1] + e
                   for m in self.modes)

    def _frac(self, s):
        if s is None or not math.isfinite(s) or abs(s) <= self.dz:
            return 0.0
        return math.copysign(min(1.0, (abs(s) - self.dz) / (1.0 - self.dz)), s)

    def _from_fracs(self, fy, fx):
        for m in self.modes:
            (vlo, vhi), (wlo, whi) = m["vx"], m["wz"]
            if (fy == 0.0) != (vlo == 0.0 and vhi == 0.0) or (fx == 0.0) != (whi == 0.0):
                continue
            if fy > 0 and vhi <= 0 or fy < 0 and vlo >= 0:
                continue
            if fy > 0:
                lo, hi = max(vlo, 0.0), vhi
                vx = lo + (hi - lo) * fy
            elif fy < 0:
                lo, hi = max(-vhi, 0.0), -vlo  # magnitudes
                vx = -(lo + (hi - lo) * -fy)
            else:
                vx = 0.0
            wz = math.copysign(wlo + (whi - wlo) * abs(fx), fx) if fx != 0 else 0.0
            return vx, wz
        return None

    def from_sticks(self, sy, sx):
        fy, fx = self._frac(sy), self._frac(sx)
        if fy == 0.0 and fx == 0.0:
            return 0.0, 0.0
        r = self._from_fracs(fy, fx)
        if r is None:  # untrained combination: keep only the larger deflection
            r = self._from_fracs(fy, 0.0) if abs(fy) >= abs(fx) else self._from_fracs(0.0, fx)
        return r if r is not None else (0.0, 0.0)

    def _intervals(self, m, axis):
        """Allowed signed intervals of one axis inside mode m."""
        if axis == "vx":
            return [m["vx"]]
        wlo, whi = m["wz"]
        return [(0.0, 0.0)] if whi == 0.0 else [(wlo, whi), (-whi, -wlo)]

    def _fit_other(self, m, axis, other):
        """The other axis' value moved into mode m as little as possible."""
        if axis == "vx":  # other = wz
            wlo, whi = m["wz"]
            return 0.0 if whi == 0.0 else math.copysign(self._clip(abs(other), wlo, whi), other if other != 0 else 1.0)
        return self._clip(other, *m["vx"])

    def key(self, vx, wz, k):
        """w/s: vx up/down, a/d: wz left/right. Only the pressed axis changes if the trained set allows it; otherwise
        the other axis moves as little as possible (e.g. w during a turn in place -> forward + turn)."""
        axis, d = {"w": ("vx", 1), "s": ("vx", -1), "a": ("wz", 1), "d": ("wz", -1)}.get(k, (None, 0))
        if axis is None:
            return vx, wz
        cur, other = (vx, wz) if axis == "vx" else (wz, vx)
        target = cur + d * (self.step_vx if axis == "vx" else self.step_wz)
        best = None
        for m in self.modes:
            o = self._fit_other(m, axis, other)
            for lo, hi in self._intervals(m, axis):
                if d > 0 and hi <= cur + 1e-9 or d < 0 and lo >= cur - 1e-9:
                    continue  # nothing in this interval in the asked direction
                c = self._clip(target, lo, hi)
                if (d > 0 and c <= cur + 1e-9) or (d < 0 and c >= cur - 1e-9):
                    c = lo if d > 0 else hi
                score = (round(abs(o - other), 9), abs(c - target))
                if best is None or score < best[0]:
                    best = (score, c, o)
        if best is None:
            return vx, wz
        _, c, o = best
        return (c, o) if axis == "vx" else (o, c)

    def fixed_error(self, vx, wz):
        if self.allowed(vx, wz):
            return None
        return f"--vx {vx} --wz {wz} is not a trained command. Allowed:\n  " + "\n  ".join(self.describe())


def make_shaper(ccfg, max_vx=None, max_wz=None, allow_untrained=False):
    if "modes" in ccfg:
        if allow_untrained:
            raise SystemExit("--allow-untrained is not supported with command modes")
        return ModeShaper(ccfg, max_vx, max_wz)
    return AxesShaper(ccfg, max_vx, max_wz, allow_untrained)


class KeyInput:
    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)

    def get(self):
        keys = []
        while select.select([sys.stdin], [], [], 0)[0]:
            ch = sys.stdin.read(1)
            if not ch:
                break
            keys.append(ch)
        return keys

    def close(self):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


def _joystick_worker(keys, cmd_range, slots, fulls, hold_s, shared, stop_evt, ready_evt, err_q, parent_pid):
    """Child process: Joystick.get_cmd() blocks ~10 ms per call while holding the GIL, so it cannot run in the
    control loop (or in a thread of it). Publishes [forward, timestamp, errors, yaw] (normalized) to shared memory."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides when to stop
    try:
        from f4_light_sdk import Joystick

        js = Joystick(cmd_mapping=list(keys), cmd_range=dict(cmd_range))
    except BaseException as e:  # noqa: BLE001
        err_q.put(f"{type(e).__name__}: {e}")
        return
    # the SDK's ROS 2 layer installs its own SIGINT/SIGTERM handlers; restore: ignore Ctrl+C, die on terminate()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    ready_evt.set()
    last_nz, last_nz_t, errors = (0.0, 0.0), -1e9, 0
    while not stop_evt.is_set() and os.getppid() == parent_pid:
        try:
            v = js.get_cmd().get("cmd_vector", [])
            s = tuple(float(v[sl]) / fu if len(v) > sl and fu > 0 else 0.0 for sl, fu in zip(slots, fulls))
            s = tuple(x if math.isfinite(x) else 0.0 for x in s)
        except Exception:  # noqa: BLE001 - an error reads as "stand"
            errors += 1
            s = (0.0, 0.0)
            time.sleep(0.005)
        now = time.monotonic()
        if any(x != 0.0 for x in s):
            last_nz, last_nz_t = s, now
        elif now - last_nz_t < hold_s:  # a zero between two joystick packets is not a release
            s = last_nz
        # lock-free (RawArray): aligned 8-byte stores are atomic on aarch64; values first, then their timestamp
        shared[0], shared[3] = s
        shared[2] = float(errors)
        shared[1] = now


class JoystickSource:
    """SDK Joystick in a separate process, configured with exactly the core's own joystick.yaml mapping/ranges.

    The SDK pushes cmd_mapping / cmd_range into f4_light_core (DynamicParam). Sending the core's current values
    means the built-in drive modes keep their usual joystick limits after this program exits.
    The control loop only reads the latest value from shared memory (never blocks); a value older than stale_s
    counts as 0 (stand).
    """

    def __init__(self, forward_slot, yaw_slot=2, hold_s=0.1, stale_s=0.25):
        import multiprocessing as mp

        with open(CORE_YAML_DIR / "joystick.yaml") as f:
            jy = yaml.safe_load(f)
        mapping = {k: int(v) for k, v in jy["key_command_mapping"].items()}
        lo, hi = jy["min_motion_command"], jy["max_motion_command"]
        keys = [k for k, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
        if [mapping[k] for k in keys] != list(range(len(keys))):
            raise SystemExit(f"unexpected joystick slot mapping in joystick.yaml: {mapping}")
        cmd_range = {k: (float(lo[s]), float(hi[s])) for k, s in mapping.items()}
        step = float(jy["key_property_mapping"]["dpad_step"])
        cmd_range["dpad_step_x"] = step
        cmd_range["dpad_step_y"] = step
        self.slot, self.yaw_slot = int(forward_slot), int(yaw_slot)
        self.full = float(hi[self.slot])
        self.key = keys[self.slot]
        self.yaw_key = keys[self.yaw_slot]
        self.stale_s = float(stale_s)

        ctx = mp.get_context("spawn")
        self.shared = ctx.RawArray("d", 4)  # no lock: a Ctrl+C inside a locked read could freeze the child
        self.shared[1] = -1e9
        self.stop_evt = ctx.Event()
        ready, err_q = ctx.Event(), ctx.Queue()
        self.proc = ctx.Process(target=_joystick_worker, name="joystick", daemon=True,
                                args=(keys, cmd_range, (self.slot, self.yaw_slot),
                                      (self.full, float(hi[self.yaw_slot])), float(hold_s), self.shared,
                                      self.stop_evt, ready, err_q, os.getpid()))
        self.proc.start()
        import atexit

        atexit.register(self.close)  # runs before multiprocessing's own exit handler (which could wait forever)
        try:
            t0 = time.monotonic()
            while not ready.is_set():
                if not err_q.empty():
                    raise SystemExit(f"joystick setup failed: {err_q.get()}")
                if not self.proc.is_alive() or time.monotonic() - t0 > 20.0:
                    raise SystemExit("joystick process did not start (check the joystick / f4_light_core)")
                time.sleep(0.05)
            self.startup_s = time.monotonic() - t0
            time.sleep(0.5)
            self.age_s = time.monotonic() - self.read()[1]
            if self.age_s > self.stale_s:
                raise SystemExit(f"no joystick data ({self.age_s:.2f} s old); check the joystick, or use --input keyboard")
        except BaseException:
            self.close()
            raise

    def read(self):
        ts = self.shared[1]
        return self.shared[0], ts, int(self.shared[2])

    def stick(self):
        s, ts, _ = self.read()
        return s if time.monotonic() - ts <= self.stale_s else 0.0

    def yaw(self):
        """Yaw stick (core slot, left stick X by default), positive = turn left."""
        return self.shared[3] if time.monotonic() - self.shared[1] <= self.stale_s else 0.0

    def close(self):
        if self.proc.pid is None or self.proc.exitcode is not None:
            return
        self.stop_evt.set()
        self.proc.join(timeout=1.0)
        if self.proc.is_alive():
            self.proc.kill()  # SIGKILL: the SDK may still be catching SIGTERM
            self.proc.join(timeout=1.0)


# ----------------------------------------------------------------------------------------------- helpers
def tilt_rad(pg):
    n = math.sqrt(sum(x * x for x in pg)) or 1.0
    return math.acos(max(-1.0, min(1.0, -pg[2] / n)))


def obs_problem(obs):
    for k in OBS_KEYS:
        v = obs.get(k)
        if v is None or len(v) != OBS_LEN[k]:
            return f"observation '{k}' missing or wrong length: {v}"
        if not all(math.isfinite(x) for x in v):
            return f"observation '{k}' is not finite: {v}"
    return None


def fmt(v, n=3):
    return "[" + ", ".join(f"{x:+.{n}f}" for x in v) + "]"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _cmd_out(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def git_commit(path):
    """HEAD of the git checkout holding `path` (+ '-dirty' with local changes), or None if it is not a git checkout."""
    c = _cmd_out(["git", "-C", str(path), "rev-parse", "HEAD"])
    if c and _cmd_out(["git", "-C", str(path), "status", "--porcelain"]):
        c += "-dirty"
    return c


def versions():
    v = {"f4_light_core": _cmd_out(["dpkg-query", "-W", "-f", "${Version}", "f4-light-core"])}
    try:
        from importlib.metadata import version

        v["f4_light_sdk"] = version("f4-light-sdk")
    except Exception:  # noqa: BLE001
        v["f4_light_sdk"] = None
    return v


def core_motor_limits():
    """Per-motor limits f4_light_core applies (robot.yaml): action order, for the run log."""
    try:
        with open(CORE_YAML_DIR / "robot.yaml") as f:
            motors = sorted(yaml.safe_load(f)["motors"], key=lambda m: int(m["action_idx"]))
        return [{k: m.get(k) for k in ("name", "kp", "kd", "max_torque_nm", "rel_min", "rel_max", "pos_offset")}
                for m in motors]
    except Exception as e:  # noqa: BLE001
        return f"unreadable: {e}"


class RowWriter:
    """CSV rows written by a background thread: the control loop only puts a list on a queue. flush + fsync every
    sync_s, so a power cut loses at most ~1 s (the 2026-11-27 runs 171443 / 171846 ended in NUL bytes: data never
    reached the disk)."""

    def __init__(self, f, header, sync_s=1.0):
        import queue
        import threading

        self.f, self.w, self.sync_s, self.err, self.rows = f, csv.writer(f), float(sync_s), None, 0
        self.w.writerow(header)
        self.q = queue.SimpleQueue()
        self.th = threading.Thread(target=self._run, name="csv_writer", daemon=True)
        self.th.start()

    @property
    def name(self):
        return self.f.name

    def writerow(self, row):
        self.q.put(row)

    def _sync(self):
        self.f.flush()
        os.fsync(self.f.fileno())

    def _run(self):
        import queue

        last = time.monotonic()
        while True:
            try:
                row = self.q.get(timeout=self.sync_s)
            except queue.Empty:
                row = ()
            if row is None:
                break
            try:
                if row:
                    self.w.writerow(row)
                    self.rows += 1
                if time.monotonic() - last >= self.sync_s:
                    last = time.monotonic()
                    self._sync()
            except Exception as e:  # noqa: BLE001 - e.g. disk full: keep the control loop running, report at the end
                self.err = self.err or f"{type(e).__name__}: {e}"
        try:
            self._sync()
        except Exception as e:  # noqa: BLE001
            self.err = self.err or f"{type(e).__name__}: {e}"

    def close(self):
        self.q.put(None)
        self.th.join(timeout=5.0)
        self.f.close()


FAST_GUARD_S = 0.007  # --fast-obs-hz: no extra get_obs() starts closer than this to the next tick (get_obs <= ~5.5 ms seen)


def stats_ms(xs):
    if not xs:
        return None
    s = sorted(xs)
    pick = lambda q: round(s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))], 3)  # noqa: E731
    return {"n": len(s), "median": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": round(s[-1], 3)}


def nan_blank(v, nd=None):
    """CSV cell: '' for nan / None, else the value (rounded to nd decimals if given)."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return round(v, nd) if nd is not None else v


# What the torque / temperature columns mean (run json "feedback"; checked 2026-11-30, see README "Motor feedback").
FEEDBACK_INFO = {
    "rates": "The core asks the MCU for all 4 motors (AT+REQ) once per 20 ms loop AND once per SDK get_obs() "
             "(2026-11-30 logs: run_policy 1 get_obs / step -> ~100 Hz REQ answers; kp_stand_test at 200 Hz -> ~240 Hz). "
             "The 50 Hz csv rows use the observation read at each control step. *_motor.csv has EVERY MCU answer "
             "(rate per run in mcu_feed.summary.kinds / req_interval_ms); --fast-obs-hz 200 adds get_obs() calls between "
             "steps (results unused) for ~200 Hz motor feedback.",
    "tau": "dof_tau [N m] = the 't' field the MCU reports per motor (MCU prints %.3f; steps of 0.001 N m in the logs -> "
           "the driver's 16-bit feedback, RS06 +-36 N m ~ 0.0011 N m / bit, wheel motors +-17 N m: a reported -17.000 is "
           "the end of the feedback range). RobStride drivers report torque computed from the measured q-axis current "
           "(not the command); the q-axis current itself is not forwarded by the MCU (iq_* columns stay empty).",
    "sign": "+ torque = toward increasing joint angle (same sign as dof_pos / dof_vel). Checked on the 2026-11-27 kp55 runs: "
            "tau ~ kp (target - q) - kd v with a median residual of -0.26 N m. Shoulders: negative torque extends the leg "
            "(toward -0.77 rad), standing about -9..-10 N m at kp 55 (sim about -7).",
    "tau_cmd": "tau_cmd_sh_* = kp (target - q) - kd v with the target this runner sent this step (after the "
               "shoulder_target_limits clip), the measured q / v of the same step and the gains last sent; 0 while "
               "tripped (zero torque command). Not clamped: |tau_cmd| > 36 means the motor saturates (the core also "
               "limits the target to q + (kd v +- 36) / kp).",
    "temperature": "temp_* [deg C] = the 'temp' field of the MCU's REQ answer (one temperature per motor; no separate "
                   "driver / MOS temperature in the protocol), read passively by bin/mcu_sniff. Empty if the sniffer "
                   "has no CAP_NET_RAW (tools/setup_mcu_sniff.sh). The core faults at safety.yaml "
                   "motor_temperature_threshold (100 C on this robot); the drivers' own limits are not readable here.",
    "fault": "fault_* = the MCU's STATUS 'err' field per motor as a number ('None' = 0, hex / decimal as is, other text -> -1, "
             "raw text in *_motor.csv); vbus = STATUS BATT V [V]. Updated at the core's STATUS rate (see mcu_feed).",
    "mcu_age_ms": "age of the newest MCU REQ answer when the row was written (stale temperature / fault values if large).",
}


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, default=str)
        f.write("\n")
    os.replace(tmp, path)


# trip_reason categories (CSV column / run json). Source "runner" = this program's own stop, "core" = f4_light_core
# left SDK mode; the core's reason line is the one it writes to its log ("reason: ..." after "FSM transition").
TRIP_CATEGORIES = {
    "tilt": "body tilt (runner: > safety.max_tilt_rad; core: 'robot posture is unstable')",
    "shoulder_range": "shoulder angle out of range (runner: < safety.shoulder_min_rad; core: 'position limit exceeded')",
    "shoulder_vel": "shoulder velocity (core: 'velocity limit exceeded' / 'excessive ... velocity near ... limit')",
    "wheel_vel": "wheel velocity (core: 'velocity limit exceeded on *_wheel')",
    "comm": "communication (runner: observations missed; core: comm estop / fault)",
    "obs_invalid": "observation missing a key or not finite (runner)",
    "estop_physical": "a person pressed the physical E-stop (core: 'physical estop is ON')",
    "estop_command": "command E-stop, e.g. joystick LT+RT (core: 'command estop')",
    "motor_temp": "motor / battery over-temperature (core)",
    "sdk_exit": "the core left SDK mode without an E-stop (e.g. 'sdk mode disabled')",
    "core_other": "any other core reason (see the text)",
}


def core_trip_category(reason):
    r = (reason or "").lower()
    if "physical estop" in r or "physical e-stop" in r:
        return "estop_physical"
    if "command estop" in r or "command e-stop" in r:
        return "estop_command"
    if "position limit" in r:
        return "shoulder_range" if "shoulder" in r else "core_other"
    if "velocity" in r:
        return "shoulder_vel" if "shoulder" in r else ("wheel_vel" if "wheel" in r else "core_other")
    if "posture" in r:
        return "tilt"
    if "temperature" in r:
        return "motor_temp"
    if "comm" in r:
        return "comm"
    if "sdk mode disabled" in r:
        return "sdk_exit"
    return "core_other"


def trip_label(cat, src, detail):
    return f"{cat} ({src}): {detail}"


def verify_core_configuration(robot_cfg):
    motors = core_motor_limits()
    expected = ["left_shoulder", "right_shoulder", "left_wheel", "right_wheel"]
    if not isinstance(motors, list) or [m["name"] for m in motors] != expected:
        raise ValueError(f"unexpected core motor order: {motors}")
    for i, motor in enumerate(motors):
        if float(motor["max_torque_nm"]) < robot_cfg["torque_limits"][i]:
            raise ValueError(f"{expected[i]}: core torque cap is below the deployment config")
        if i < 2:
            lo, hi = robot_cfg["shoulder_target_limits"]
            if not float(motor["rel_min"]) <= lo < hi <= float(motor["rel_max"]):
                raise ValueError(f"{expected[i]}: configured targets exceed the core travel limits")


def wait_wheel_feedback(feed, max_age):
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and feed.status() >= 0:
        try:
            return feed.wheel_positions(max_age)
        except ValueError:
            time.sleep(0.01)
    raise ValueError(f"no fresh MCU wheel positions ({feed.status_text()})")


def cmd_check(args, cfg):
    """Verify the copied ONNX and replay the simulation observation fixture offline."""
    from policy_v6 import V6Policy, motor_targets

    model = V6Policy(cfg)
    inputs, outputs = onnx_io(cfg["policy"]["onnx"])
    if inputs != [("nn_input0", ["batch", 69])] or outputs != [("nn_output", ["batch", 4])]:
        raise ValueError(f"unexpected ONNX signature: {inputs}, {outputs}")
    parity_path = Path(cfg.get("check", {}).get("parity_fixture", HERE / "tests" / "sim_parity.json"))
    fixture = json.loads(parity_path.read_text())
    if not fixture or not any(f["shoulder_targets_within_limits"] for f in fixture):
        raise ValueError("invalid parity fixture")
    max_obs_error = max_action_error = max_target_error = max_torque_error = 0.0
    predictive_braking = model.robot.get("shoulder_predictive_braking", False)
    legacy_robot = dict(model.robot, shoulder_predictive_braking=False)
    lo, hi = model.robot["shoulder_target_limits"]
    kp, kd, caps = model.robot["kp"], model.robot["kd"], model.robot["torque_limits"]
    has_targets = all("targets" in f for f in fixture)
    for frame in fixture:
        obs = frame["obs"]
        st = model.observations.build(obs, frame["wheel_pos"], frame["command"],
                                       frame["last_action"], lin_speed=frame["lin_speed"],
                                       leg_pos=frame["leg_pos"])
        act = model.infer(st)
        max_obs_error = max(max_obs_error, max(abs(x - y) for x, y in zip(st, frame["state"])))
        max_action_error = max(max_action_error, max(abs(x - y) for x, y in zip(act, frame["action"])))
        if has_targets:
            targets = motor_targets(act, obs, model.robot)
            if not all(lo <= target <= hi for target in targets[:2]):
                raise ValueError(f"shoulder target outside travel limits [{lo}, {hi}]: {targets[:2]}")
            max_target_error = max(max_target_error, max(abs(x - y) for x, y in zip(targets, frame["targets"])))
            torque = []
            for i in range(4):
                if i < 2:
                    c = obs["dof_pos"][i] + (kd[i] / kp[i]) * obs["dof_vel"][i]
                    hw = caps[i] / kp[i]
                    held = min(c + hw, max(c - hw, targets[i]))
                    torque.append(kp[i] * (held - obs["dof_pos"][i]) - kd[i] * obs["dof_vel"][i])
                else:
                    hw = caps[i] / kd[i]
                    held = min(obs["dof_vel"][i] + hw, max(obs["dof_vel"][i] - hw, targets[i]))
                    torque.append(kd[i] * (held - obs["dof_vel"][i]))
            max_torque_error = max(max_torque_error, max(abs(x - y) for x, y in zip(torque, frame["torque"])))
            if any(abs(x) > cap + 1e-6 for x, cap in zip(torque, caps)):
                raise ValueError(f"torque cap violated: {torque}")
        else:
            targets = motor_targets(act, obs, legacy_robot)
            torque = [kp[i] * (targets[i] - obs["dof_pos"][i]) - kd[i] * obs["dof_vel"][i]
                      if i < 2 else kd[i] * (targets[i] - obs["dof_vel"][i]) for i in range(4)]
            if frame["shoulder_targets_within_limits"]:
                max_torque_error = max(max_torque_error, max(abs(x - y) for x, y in zip(torque, frame["torque"])))
            if any(abs(x) > cap + 1e-8 for x, cap in zip(torque, caps)):
                raise ValueError(f"torque cap violated: {torque}")
            if predictive_braking:
                guarded = motor_targets(act, obs, model.robot)
                if not all(lo <= target <= hi for target in guarded[:2]):
                    raise ValueError(f"guarded shoulder target outside travel limits: {guarded[:2]}")
    target_msg = f" | target error {max_target_error:.2g}" if has_targets else ""
    print(f"ONNX 69 -> 4, {len(fixture)} frames ({parity_path.name}) | obs error {max_obs_error:.2g} | "
          f"action error {max_action_error:.2g}{target_msg} | torque error {max_torque_error:.2g}")
    if max_obs_error > 1e-5 or max_action_error > 1e-5 or max_target_error > 1e-5 or max_torque_error > 1e-3:
        raise ValueError("simulation parity failed")
    print("[PASS] offline simulation parity")
    if args.passive:
        verify_core_configuration(cfg["robot"])
        from mcu_feed import McuFeed

        feed = McuFeed(cmd=cfg["robot"]["mcu_sniffer"])
        try:
            feed.wait()
            wheels = wait_wheel_feedback(feed, model.max_age)
            print(f"[PASS] passive MCU wheel feedback: {fmt(wheels)} rad")
        finally:
            feed.close()
    return 0


class BuiltinPolicy:
    """One of f4_light_core's own policies (rl.yaml section, e.g. FLAT_DRIVE / SIT) run through the SDK.

    Built exactly like f4_light_sdk/example/example_run.py, whose example_policy.onnx is byte-identical to
    /etc/f4_light_core/onnx/flat_drive.onnx (sha256 b1c59470...): same obs order / scales / action scale / history from
    /etc/f4_light_core/yaml/rl.yaml, last_action managed by the SDK as in the example.
    """

    def __init__(self, section, RlConfig, RL):
        with open(CORE_YAML_DIR / "rl.yaml") as f:
            c = yaml.safe_load(f)[section]
        onnx = Path("/etc/f4_light_core/onnx") / Path(c["file_path"]).name
        self.name = section
        self.rc = RlConfig(config={
            "stacked_obs_order": list(c["stacked_obs_order"]),
            "non_stacked_obs_order": list(c["non_stacked_obs_order"]),
            "obs_scale": {k: v for k, v in c["obs_scale"].items()},
            "action_scale": [float(x) for x in c["action_scale"]],
            "history_length": int(c["history_length"]),
            "policy_path": str(onnx),
            "policy_type": c.get("nn_type", "MLP"),
            "cmd_vector_length": int(c["command_size"]),
            "clip_actions": False if not c.get("raw_action_clip") else 1.0,
        })
        self._RL = RL
        self.reset()

    def reset(self):
        self.rl = self._RL()
        self.rl.set_config(self.rc)

    def step(self, obs, cmd):
        o = {k: list(obs[k]) for k in OBS_KEYS}
        return self.rl.select_action(self.rl.build_state(o, {"cmd_vector": [float(x) for x in cmd]}))


def core_default_gains():
    """kp / kd of the four motors from /etc/f4_light_core/yaml/robot.yaml, in action order (the core's own gains)."""
    with open(CORE_YAML_DIR / "robot.yaml") as f:
        motors = sorted(yaml.safe_load(f)["motors"], key=lambda m: int(m["action_idx"]))
    return [float(m["kp"]) for m in motors], [float(m["kd"]) for m in motors]


class Hold:
    """True once when a button has been held for `sec`; needs a release before it can fire again."""

    def __init__(self, sec):
        self.sec, self.t, self.fired = float(sec), None, False

    def update(self, down, now):
        if not down:
            self.t, self.fired = None, False
            return False
        if self.t is None:
            self.t = now
        if not self.fired and now - self.t >= self.sec:
            self.fired = True
            return True
        return False

    def held(self, now):
        return 0.0 if self.t is None else now - self.t


# ----------------------------------------------------------------------------------------------- run
def cmd_run(args, cfg):
    pcfg, rcfg, ccfg, scfg = cfg["policy"], cfg["robot"], cfg["command"], cfg["safety"]
    shaper = make_shaper(ccfg, args.max_vx, args.max_wz, args.allow_untrained)
    fixed_vx = fixed_wz = 0.0
    if args.input == "fixed":
        if args.vx is None:
            raise SystemExit("--input fixed needs --vx (and --wz if turning):\n  " + "\n  ".join(shaper.describe()))
        err = shaper.fixed_error(args.vx, args.wz or 0.0)
        if err:
            raise SystemExit(err)
        fixed_vx, fixed_wz = args.vx, (args.wz or 0.0)
    elif args.wz is not None:
        raise SystemExit("--wz is only for --input fixed")

    from f4_light_sdk import RL, RlConfig, Robot
    from policy_v6 import V6Policy

    if args.no_mcu or args.launch or args.allow_untrained:
        raise SystemExit("v6 requires MCU feedback and a standing robot within the configured command limits")
    verify_core_configuration(rcfg)
    policy = V6Policy(cfg)
    hz = float(pcfg["control_hz"])
    period = 1.0 / hz
    lo_sh, hi_sh = (float(x) for x in rcfg["shoulder_target_limits"])
    cfg_kp, cfg_kd = [float(x) for x in rcfg["kp"]], [float(x) for x in rcfg["kd"]]
    # identification for the run json (logs/run_<stamp>.json next to the csv); computed before the robot is touched
    run_info = {
        "csv": None,
        "start_time": None,
        "config": {"name": Path(cfg["_path"]).name, "path": cfg["_path"], "sha256": sha256_file(cfg["_path"])},
        "policy": {"onnx": pcfg["onnx"], "sha256": sha256_file(pcfg["onnx"]), "bytes": os.path.getsize(pcfg["onnx"]),
                   "input_dim": int(pcfg["input_dim"]), "control_hz": hz,
                   "shoulder_target_limits": [lo_sh, hi_sh],
                   "shoulder_predictive_braking": rcfg.get("shoulder_predictive_braking", False)},
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve()),
                   "git_commit": git_commit(HERE)},
        "versions": versions(),
        "core_motors": core_motor_limits(),
        "args": {k: v for k, v in vars(args).items() if k != "cmd"},
        "config_gains": {"kp": cfg_kp, "kd": cfg_kd},
    }

    print("=" * 78)
    print(f" policy   : {pcfg['onnx']}")
    print(f" sha256   : {run_info['policy']['sha256']}")
    print(f" gains    : shoulder kp {cfg_kp[0]:g}/{cfg_kp[1]:g} kd {cfg_kd[0]:g}/{cfg_kd[1]:g}, wheel kd "
          f"{cfg_kd[2]:g}/{cfg_kd[3]:g}  ({Path(cfg['_path']).name})")
    if rcfg.get("shoulder_predictive_braking", False):
        print(f" guard    : BrakedShoulderAction active (travel [{lo_sh:+.2f}, {hi_sh:+.2f}] rad, PacketPd torque window)")
    print(f" input    : {args.input}" + (f" (vx = {fixed_vx} m/s, wz = {fixed_wz} rad/s)" if args.input == "fixed" else ""))
    for line in shaper.describe():
        print(f" command  : {line}")
    print(" lin_vel_y / pos_z: always 0")
    print(f" startup  : {ccfg['startup_zero_s']} s of zero command, then your command")
    print(f" safety   : stop if tilt > {math.degrees(scfg['max_tilt_rad']):.0f} deg or shoulder < "
          f"{scfg['shoulder_min_rad']} rad; physical E-stop / joystick LT+RT stay your primary stop")
    if shaper.untrained:
        print(" WARNING  : configured command limits extend beyond the training range")
    print("=" * 78)

    source = None
    if args.input == "joystick":
        if args.joy_source == "device":
            source = DeviceJoystick()
        else:
            source = JoystickSource(ccfg["joystick_forward_slot"], ccfg.get("joystick_yaw_slot", 2))
        print(f"joystick ready ({args.joy_source}): '{source.key}' = lin_vel_x (now {source.stick():+.2f})"
              + (f", '{source.yaw_key}' = ang_vel_z (left +, now {source.yaw():+.2f})" if shaper.yaw_enabled else ""))

    if args.start == "button":
        print("\nThe robot must be on flat, clear ground with someone ready at the E-stop.")
        try:
            ok = wait_for_start_button(ccfg.get("start_buttons", ccfg.get("start_button_code", START_BUTTONS)),
                                       float(ccfg.get("start_hold_s", 3.0)))
        except BaseException:
            if source is not None:
                source.close()
            raise
        if not ok:
            if source is not None:
                source.close()
            return 1

    log_f = log_w = None
    keys = None
    robot = None
    json_path = fsm = t0 = exit_reason = trip_t = None  # read by the run json in `finally`
    trip, overruns = "", 0
    feed = None
    fast_n = fast_err = 0
    loop_hist, busy_hist = array.array("f"), array.array("f")  # per-step timing for the run json
    stamp = time.strftime("run_%Y%m%d_%H%M%S")
    try:
        if not args.no_mcu:
            # passive MCU listener (motor temperatures etc.; nothing is sent). Started before Robot(): no effect on the
            # robot, and a missing CAP_NET_RAW only leaves the temperature columns empty.
            from mcu_feed import McuFeed

            (HERE / "logs").mkdir(exist_ok=True)
            feed = McuFeed(None if args.no_log else HERE / "logs" / stamp, cmd=rcfg["mcu_sniffer"])
            st = feed.wait(1.0)
            print(f"mcu feed : {feed.status_text()}"
                  + ("  -> temp_* / fault_* / vbus stay EMPTY (run once: sh tools/setup_mcu_sniff.sh)" if st < 0 else ""))
        try:
            wait_wheel_feedback(feed, policy.max_age)
        except ValueError as exc:
            print(f"[ABORT] {exc}")
            return 2
        fsm = CoreFsm()  # before Robot(): the run json then also lists the core's handover into SDK mode
        if args.start == "direct":
            try:
                require_direct_start(fsm, float(ccfg["stick_deadzone"]))
            except (OSError, ValueError) as exc:
                print(f"[ABORT] {exc}", file=sys.stderr)
                return 2
            print("FLAT_DRIVE and neutral joystick confirmed. Starting the stair policy.", flush=True)
        # --- the robot is touched only from here on -------------------------------------------------------
        robot = Robot(wait_obs_timeout_ms=int(rcfg["wait_obs_timeout_ms"]))
        # Gains go to f4_light_core unchanged: its setGains (0x5f350) copies them without any clamp and the AT+MIT
        # command prints them with %.6f. There is no read-back, so "applied" = what is sent here.
        core_kp, core_kd = core_default_gains()
        gains_now = {"kp": cfg_kp, "kd": cfg_kd}
        t_mono0 = time.monotonic()
        run_info["gains_sent"] = []  # every set_gains() of this run: config gains, core gains for SIT / FLAT_DRIVE, lie

        def apply_gains(kp, kd, why):
            robot.set_gains(kp=list(kp), kd=list(kd))
            gains_now.update(kp=list(kp), kd=list(kd))
            run_info["gains_sent"].append({"t_since_connect": round(time.monotonic() - t_mono0, 3),
                                           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "why": why,
                                           "kp": list(kp), "kd": list(kd)})
            print(f"gains sent to f4_light_core ({why}): kp {fmt(kp, 3)}  kd {fmt(kd, 3)}")

        apply_gains(cfg_kp, cfg_kd, f"config {Path(cfg['_path']).name}")
        cm = run_info["core_motors"]
        mx = [m.get("max_torque_nm") for m in cm] if isinstance(cm, list) else None
        print(f"applied gains (= sent; f4-light-core {run_info['versions']['f4_light_core']} copies setGains unclamped, no "
              f"read-back): shoulder kp {cfg_kp[0]:g}/{cfg_kp[1]:g} kd {cfg_kd[0]:g}/{cfg_kd[1]:g}, wheel kp "
              f"{cfg_kp[2]:g}/{cfg_kp[3]:g} kd {cfg_kd[2]:g}/{cfg_kd[3]:g}"
              + (f"; core torque clamp {mx} N m (robot.yaml)" if mx else ""))
        run_info["applied_gains"] = {
            "kp": list(cfg_kp), "kd": list(cfg_kd), "order": ["shoulder_l", "shoulder_r", "wheel_l", "wheel_r"],
            "how_known": "values passed to Robot.set_gains(); f4_light_core 0.1.9 setGains copies them without a clamp "
                         "(disassembly 0x5f350) and sends them with %.6f in AT+MIT; neither the SDK nor the core reports gains "
                         "back. The core does clamp each position TARGET to q + (kd*v +- max_torque_nm)/kp (limitAction, "
                         "a torque window, not a gain change)."}
        if (cfg_kp, cfg_kd) != (core_kp, core_kd):
            print(f"NOTE: config gains differ from the core's own robot.yaml gains (kp {fmt(core_kp, 3)} kd {fmt(core_kd, 3)}); "
                  "the built-in FLAT_DRIVE / SIT policies (LT / RT / Ctrl+C) run with the core's gains, this policy with the config's.")
        if args.launch:
            print("launch(): force-starting the motors without the joystick ...")
            robot.launch()

        obs, err = None, None
        for _ in range(20):
            try:
                obs = robot.get_obs()
                err = obs_problem(obs)
                if err is None:
                    break
            except Exception as e:  # noqa: BLE001 - SDK raises RuntimeError on obs timeout
                err = f"get_obs failed: {e}"
            time.sleep(0.01)
        if err is None:
            tilt0 = tilt_rad(obs["proj_grav"])
            if tilt0 > float(scfg["start_max_tilt_rad"]):
                err = (f"robot is not upright: tilt {math.degrees(tilt0):.1f} deg > "
                       f"{math.degrees(scfg['start_max_tilt_rad']):.0f} deg (stand it up with the joystick first)")
            elif min(obs["dof_pos"]) < float(scfg["shoulder_min_rad"]):
                err = f"shoulder angle out of range: {obs['dof_pos']}"
        if err is not None:
            print(f"[ABORT] {err}")
            robot.finish()
            return 2
        print(f"start: tilt {math.degrees(tilt_rad(obs['proj_grav'])):.1f} deg, shoulders {fmt(obs['dof_pos'])} rad")
        if not args.no_log:
            (HERE / "logs").mkdir(exist_ok=True)
            log_f = open(HERE / "logs" / f"{stamp}.csv", "w", newline="")
            json_path = HERE / "logs" / f"{stamp}.json"
            # columns up to kd_wh: unchanged since 2026-11-26. Appended 2026-11-27 (ROBOT_BOARD_GUIDE_KP55.md):
            # tau_* = torque the motors report (SDK dof_tau, N m; empty if the SDK gives none), temp_* = motor
            # temperature (since 2026-11-30 from the passive MCU listener, empty without it), trip_reason =
            # "<category> (<runner|core>): <text>" from the stop on (see TRIP_CATEGORIES), empty before.
            # Appended 2026-11-30 (TORQUE_LOGGING_REQUEST.md): see FEEDBACK_INFO (also in the run json).
            log_w = RowWriter(log_f, [
                "t", "phase", "vx_cmd", "wz_cmd", "dof_pos_l", "dof_pos_r", "vel_sh_l", "vel_sh_r", "vel_wh_l",
                "vel_wh_r", "angvel_x", "angvel_y", "angvel_z", "pg_x", "pg_y", "pg_z", "act_sh_l",
                "act_sh_r", "act_wh_l", "act_wh_r", "loop_ms", "kp_sh", "kd_sh", "kd_wh",
                "tau_sh_l", "tau_sh_r", "tau_wh_l", "tau_wh_r",
                "temp_sh_l", "temp_sh_r", "temp_wh_l", "temp_wh_r", "trip_reason",
                "tau_cmd_sh_l", "tau_cmd_sh_r", "iq_sh_l", "iq_sh_r", "vbus",
                "fault_sh_l", "fault_sh_r", "fault_wh_l", "fault_wh_r", "mcu_age_ms"])
            run_info.update({
                "csv": log_f.name, "start_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": "running",
                "start_pose": {"tilt_deg": round(math.degrees(tilt_rad(obs["proj_grav"])), 2), "dof_pos": list(obs["dof_pos"])},
                "temperature": ("from the passive MCU listener (bin/mcu_sniff): temp_* columns and "
                                f"logs/{stamp}_motor.csv" if feed is not None and feed.status() >= 0 else
                                "not available in this run: " + ("--no-mcu" if feed is None else
                                f"MCU listener {feed.status_text()} (sh tools/setup_mcu_sniff.sh)")
                                + ". f4_light_sdk / /robot_report carry no motor temperature."),
                "feedback": FEEDBACK_INFO,
                "trip_categories": TRIP_CATEGORIES,
            })
            write_json(json_path, run_info)
            print(f"log: {log_f.name}\n     {json_path}"
                  + (f"\n     logs/{stamp}_motor.csv (MCU motor feedback)" if feed is not None else ""))

        import signal

        if args.input == "keyboard":
            keys = KeyInput()
            print("keys: [w]/[s] lin_vel_x up/down" + ("  [a]/[d] turn left/right" if shaper.yaw_enabled else "")
                  + "  [space] all 0  [q] sit down and quit")

        # ---- joystick functions while running (read-only device; the core gets the same events) ----
        with open(CORE_YAML_DIR / "joystick.yaml") as f:
            jy = yaml.safe_load(f)
        khs, kpm = jy.get("key_hold_setting", {}), jy.get("key_property_mapping", {})
        pad = RawStick()
        if pad.fd is None:
            pad = None
            print("no joystick device: LT / RT / L3+R3 functions are off (Ctrl+C / q still sit the robot down)")
        start_codes = ccfg.get("start_buttons", ccfg.get("start_button_code", START_BUTTONS))
        start_codes = [int(c) for c in (start_codes if isinstance(start_codes, (list, tuple)) else [start_codes])]
        hold_lt = Hold(float(khs.get("wake_hold_sec", 3.0)))    # same hold times as the core's wake / sleep
        hold_rt = Hold(float(khs.get("sleep_hold_sec", 3.0)))
        hold_resume = Hold(float(ccfg.get("start_hold_s", 3.0)))
        trig_thr = float(kpm.get("trigger_axis_pressed_threshold", 0))
        base_vmax, base_wmax = float(jy["max_motion_command"][0]), float(jy["max_motion_command"][2])
        base_dz = float(kpm.get("deadzone", 0.08))
        bcfg = cfg.get("builtin", {}) or {}
        sit_min_s, sit_max_s = float(bcfg.get("sit_min_s", 1.0)), float(bcfg.get("sit_max_s", 4.0))
        sit_fold = float(bcfg.get("sit_fold_rad", -0.15))
        lie_s = float(bcfg.get("lie_s", 1.0))
        base = BuiltinPolicy("FLAT_DRIVE", RlConfig, RL)  # the core's own drive policy, run here (SDK mode stays on)
        sit = BuiltinPolicy("SIT", RlConfig, RL)
        print("joystick: hold RT 3 s = sit down and quit | hold LT 3 s = built-in policy (FLAT_DRIVE, sticks drive) "
              f"| in built-in: hold {'+'.join(BTN_NAMES.get(c, str(c)) for c in start_codes)} 3 s = back to this policy"
              "\n          Ctrl+C = sit down and quit (Ctrl+C again = immediate stop) | LT+RT = core E-stop")

        # first Ctrl+C: sit down, then quit; second Ctrl+C / SIGTERM: immediate (the SDK wrapper would finish() at once)
        sigs = {"n": 0}

        def on_signal(signum, _frame):
            sigs["n"] += 1
            if signum != signal.SIGINT or sigs["n"] >= 2:
                raise KeyboardInterrupt

        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)

        kb_vx = kb_wz = 0.0
        vx = wz = bvx = bwz = ramp_vx = ramp_wz = 0.0
        t0 = time.monotonic()
        next_tick = t0 + period
        phase, phase_t, trip_reason = "startup", t0, None
        trip = ""  # csv trip_reason: set at the stop, kept on every later row
        run_info["handover_time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        misses = overruns = 0
        max_loop_ms = 0.0
        last_print = t0
        seen_sdk, exit_reason = False, None
        q_last = list(obs["dof_pos"])
        trip_t = None
        tsh = float(scfg["shoulder_min_rad"])

        def taus(o):
            v = o.get("dof_tau") if o is not None else None
            return list(v) if v is not None and len(v) == 4 else [""] * 4

        if feed is not None:
            feed.set_t0(t0)  # *_motor.csv t = the csv t clock
        run_info["t0_monotonic"] = t0
        temp_warn = float(args.temp_warn)
        fast_dt = 1.0 / float(args.fast_obs_hz) if args.fast_obs_hz else 0.0
        fast_n = fast_err = 0
        if fast_dt:
            print(f"fast obs : extra get_obs() every {fast_dt * 1e3:.1f} ms between steps (motor feedback rate in *_motor.csv)")
        temp_warned = set()
        temp_now = [math.nan] * 4

        def mcu_cols(o, act, tripped):
            """temp_* (4) and the 2026-11-30 tail columns (from tau_cmd_sh_l on, without trip_reason)."""
            nonlocal temp_now
            if feed is not None:
                temp, flt, vbus, age = feed.latest()
                temp_now = list(temp)
            else:
                temp, flt, vbus, age = [math.nan] * 4, [math.nan] * 4, math.nan, math.nan
            if tripped:
                tc = [0.0, 0.0]
            elif act is not None and o is not None:
                kp, kd = gains_now["kp"], gains_now["kd"]
                tc = [round(kp[i] * (act[i] - o["dof_pos"][i]) - kd[i] * o["dof_vel"][i], 4) for i in (0, 1)]
            else:
                tc = ["", ""]
            return ([nan_blank(x) for x in temp],
                    [*tc, "", "", nan_blank(vbus, 3), *("" if not math.isfinite(x) else int(x) for x in flt),
                     nan_blank(age * 1e3, 1)])
        gc.disable()
        while True:
            now = time.monotonic()
            t = now - t0

            # ---- operator input ----
            quit_req = sigs["n"] == 1
            if keys is not None:
                for k in keys.get():
                    if k in ("q", "Q"):
                        quit_req = True
                    elif k in (" ", "x", "X"):
                        kb_vx = kb_wz = 0.0
                    elif k.lower() in ("w", "s", "a", "d"):
                        kb_vx, kb_wz = shaper.key(kb_vx, kb_wz, k.lower())
            lt = rt = resume = False
            if pad is not None:
                pad.poll()
                lt = pad.axes.get(2, 0) > trig_thr
                rt = pad.axes.get(5, 0) > trig_thr
                resume = all(pad.keys.get(c) for c in start_codes)
                if lt and rt:  # LT+RT is the core's E-stop chord: never a sit / switch
                    lt = rt = False
            fire_lt, fire_rt, fire_resume = hold_lt.update(lt, now), hold_rt.update(rt, now), hold_resume.update(resume, now)

            if phase == "tripped":
                if quit_req:
                    exit_reason = "quit after safety stop"
                    break
            elif phase != "sitting":
                if quit_req or fire_rt:
                    print(f"\n[{'RT' if fire_rt else 'quit'}] sitting down with the core's SIT policy, then quitting")
                    if gains_now["kp"] != core_kp or gains_now["kd"] != core_kd:
                        apply_gains(core_kp, core_kd, "SIT runs with the core's gains")
                    sit.reset()
                    phase, phase_t = "sitting", now
                elif fire_lt and phase in ("startup", "running"):
                    print("\n[LT] switching to the built-in policy (FLAT_DRIVE); sticks drive, hold "
                          f"{'+'.join(BTN_NAMES.get(c, str(c)) for c in start_codes)} 3 s to come back")
                    if gains_now["kp"] != core_kp or gains_now["kd"] != core_kd:
                        apply_gains(core_kp, core_kd, "FLAT_DRIVE runs with the core's gains")
                    base.reset()
                    bvx = bwz = 0.0
                    phase, phase_t = "base", now
                elif fire_resume and phase == "base":
                    print("\n[resume] back to this policy (startup: zero command first)")
                    if gains_now["kp"] != cfg_kp or gains_now["kd"] != cfg_kd:
                        apply_gains(cfg_kp, cfg_kd, "back to the config gains")
                    policy.reset()
                    phase, phase_t = "startup", now

            # ---- phase / command ----
            if phase == "startup" and now - phase_t >= float(ccfg["startup_zero_s"]):
                phase, phase_t = "running", now
            if phase == "running" and args.duration is not None and now - phase_t >= args.duration:
                print("\n[duration] sitting down, then quitting")
                if gains_now["kp"] != core_kp or gains_now["kd"] != core_kd:
                    apply_gains(core_kp, core_kd, "SIT runs with the core's gains")
                sit.reset()
                phase, phase_t = "sitting", now
            st = fsm.poll()
            if st == "SDK":
                seen_sdk = True
            elif seen_sdk and phase != "tripped":
                ev = fsm.wait_reason(0.3) or {}
                why = ev.get("reason") or "no reason line in the core log"
                why += f" | {ev['detail']}" if ev.get("detail") else ""
                trip = trip_label(core_trip_category(ev.get("reason")), "core", f"{ev.get('from')} -> {st}: {why}")
                exit_reason = f"f4_light_core left SDK mode -> {st} ({why}); not sending anything more"
                break
            stick = source.stick() if source is not None else 0.0  # read every tick: constant loop timing
            yaw_stick = source.yaw() if source is not None else 0.0
            if phase == "running":
                if args.input == "joystick":
                    vx, wz = shaper.from_sticks(stick, yaw_stick)
                elif args.input == "keyboard":
                    vx, wz = shaper.snap(kb_vx, kb_wz)
                else:
                    vx, wz = fixed_vx, fixed_wz
            else:
                vx = wz = 0.0
            if phase == "running":
                ramp_step = float(ccfg["forward_ramp_mps2"]) * period
                ramp_vx += max(-ramp_step, min(ramp_step, vx - ramp_vx))
                vx = ramp_vx
                yaw_ramp = float(ccfg.get("yaw_ramp_rads2", 0.0))
                if yaw_ramp > 0.0:
                    wz_step = yaw_ramp * period
                    ramp_wz += max(-wz_step, min(wz_step, wz - ramp_wz))
                    wz = ramp_wz
            else:
                ramp_vx = ramp_wz = 0.0
            if phase == "base" and pad is not None:
                def dz(x):
                    return 0.0 if x is None or abs(x) <= base_dz else math.copysign((abs(x) - base_dz) / (1 - base_dz), x)
                a_s = min(1.0, float(kpm.get("smoothness", 50.0)) * period)
                bvx += (base_vmax * dz(pad.left_y) - bvx) * a_s
                bwz += (base_wmax * dz(pad.left_x) - bwz) * a_s

            # ---- observe / act ----
            action = None
            try:
                obs = robot.get_obs()
                err = obs_problem(obs)
                misses = 0
            except Exception as e:  # noqa: BLE001
                err, misses = None, misses + 1
                if misses >= int(rcfg["max_consecutive_obs_misses"]) and phase != "tripped":
                    phase, trip_reason = "tripped", f"{misses} observations in a row missed ({e})"
                    trip = trip_label("comm", "runner", trip_reason)
                obs = None
            if phase != "tripped" and err is not None:
                phase, trip_reason = "tripped", err
                trip = trip_label("obs_invalid", "runner", err)
            if phase not in ("tripped", "sitting") and obs is not None:
                tilt = tilt_rad(obs["proj_grav"])
                if tilt > float(scfg["max_tilt_rad"]):
                    phase, trip_reason = "tripped", f"tilt {math.degrees(tilt):.1f} deg > {math.degrees(scfg['max_tilt_rad']):.0f} deg"
                    trip = trip_label("tilt", "runner", trip_reason)
                elif min(obs["dof_pos"]) < tsh:
                    phase, trip_reason = "tripped", f"shoulder {fmt(obs['dof_pos'])} < {scfg['shoulder_min_rad']} rad"
                    trip = trip_label("shoulder_range", "runner", trip_reason)

            def clip_sh(a):
                return [min(hi_sh, max(lo_sh, a[0])), min(hi_sh, max(lo_sh, a[1])), a[2], a[3]]

            sat = False
            if phase == "tripped":
                if trip_reason is not None:
                    print(f"\n[SAFETY STOP] {trip_reason}\n -> zero torque on all motors. Make the robot safe "
                          f"(E-stop), then press Ctrl+C{' or q' if keys else ''} to exit.")
                    trip_reason = None
                robot.do_action([0.0, 0.0, 0.0, 0.0], torque_ctrl=True)
            elif obs is not None:
                q_last = list(obs["dof_pos"])
                if phase == "sitting":
                    action = clip_sh(sit.step(obs, [0.0, 0.0, 0.0, 0.0]))
                    el = now - phase_t
                    folded = min(obs["dof_pos"]) >= sit_fold and max(abs(v) for v in obs["dof_vel"][:2]) < 0.5
                    sat = el >= sit_max_s or (el >= sit_min_s and folded)
                elif phase == "base":
                    action = clip_sh(base.step(obs, [bvx, 0.0, bwz, 0.0]))
                else:
                    try:
                        wheels = feed.wheel_positions(policy.max_age)
                        action = policy.step(obs, [vx, 0.0, wz, 0.0], wheels)
                    except Exception as exc:
                        phase = "tripped"
                        trip = trip_label("obs_invalid", "v6", str(exc))
                        print(f"\n[SAFETY STOP] {exc}")
                        robot.do_action([0.0] * 4, torque_ctrl=True)
                if action is not None:
                    robot.do_action(action)

            loop_ms = (time.monotonic() - now) * 1000.0
            max_loop_ms = max(max_loop_ms, loop_ms)
            cvx, cwz = (bvx, bwz) if phase == "base" else (vx, wz)
            if log_w is not None and (obs is not None or (trip and trip_t is None)):
                temps, tail = mcu_cols(obs, action, phase == "tripped")
                if obs is not None:
                    log_w.writerow([f"{t:.3f}", phase, f"{cvx:.3f}", f"{cwz:.3f}", *obs["dof_pos"], *obs["dof_vel"], *obs["ang_vel"],
                                    *obs["proj_grav"], *(action or [0.0] * 4), f"{loop_ms:.2f}",
                                    gains_now["kp"][0], gains_now["kd"][0], gains_now["kd"][2],
                                    *taus(obs), *temps, trip, *tail])
                else:  # comm stop: one row without observation values, so the csv has it
                    log_w.writerow([f"{t:.3f}", phase, f"{cvx:.3f}", f"{cwz:.3f}", *[""] * 12, *(action or [0.0] * 4),
                                    f"{loop_ms:.2f}", gains_now["kp"][0], gains_now["kd"][0], gains_now["kd"][2],
                                    *[""] * 4, *temps, trip, *tail])
            elif feed is not None:
                temp_now = list(feed.latest()[0])
            if trip and trip_t is None:
                trip_t = round(t, 3)
            if sat:
                exit_reason = "sat down"
                break
            if now - last_print >= 1.0:
                last_print = now
                if obs is not None:
                    hint = (f"LT {hold_lt.held(now):.1f}s " if lt else "") + (f"RT {hold_rt.held(now):.1f}s " if rt else "")
                    print(f"t={t:6.1f}s {phase:8s} vx_cmd={cvx:+.2f} " + (f"wz_cmd={cwz:+.2f} " if shaper.yaw_enabled or phase == "base" else "")
                          + f"tilt={math.degrees(tilt_rad(obs['proj_grav'])):5.1f}deg "
                          f"sh={fmt(obs['dof_pos'], 2)} wheel={fmt(obs['dof_vel'][2:], 1)}rad/s "
                          + (f"stick={stick:+.2f}/{yaw_stick:+.2f} " if source is not None and shaper.yaw_enabled
                             else (f"stick={stick:+.2f} " if source is not None else "")) + hint
                          + f"loop_max={max_loop_ms:.1f}ms overruns={overruns} obs_miss={misses}"
                          + (" temp=" + "/".join("--" if not math.isfinite(x) else f"{x:.0f}" for x in temp_now) + "C"
                             if feed is not None else ""))
                for i, x in enumerate(temp_now):  # print only: nothing in the control changes
                    if math.isfinite(x) and x >= temp_warn and i not in temp_warned:
                        temp_warned.add(i)
                        print(f"\n[TEMP] {('shoulder_l', 'shoulder_r', 'wheel_l', 'wheel_r')[i]} {x:.1f} C >= "
                              f"--temp-warn {temp_warn:g} C (core faults at its motor_temperature_threshold)\n")
                max_loop_ms = 0.0

            # ---- 50 Hz pacing (sleep, then spin the last 0.4 ms) ----
            loop_hist.append(loop_ms)
            busy_hist.append((time.monotonic() - now) * 1000.0)  # whole step incl. logging / printing
            remaining = next_tick - time.monotonic()
            if remaining < 0:
                overruns += 1
                next_tick = time.monotonic() + period
                continue
            if fast_dt:
                # --fast-obs-hz: extra get_obs() calls between steps, results unused. Each one makes the core send the
                # MCU one more AT+REQ (2026-11-30 logs: 1 get_obs / step -> ~100 Hz REQ answers, kp_stand_test 200 Hz ->
                # ~240 Hz), so the passive listener's *_motor.csv gets fast motor feedback. Control is unchanged: the
                # policy still uses the observation read at the tick. No poll starts later than FAST_GUARD_S before it.
                tp = now + fast_dt
                while True:
                    tn = time.monotonic()
                    if next_tick - max(tn, tp) < FAST_GUARD_S:
                        break
                    if tp > tn:
                        time.sleep(tp - tn)
                    try:
                        robot.get_obs()
                        fast_n += 1
                    except Exception:  # noqa: BLE001 - an extra poll never counts as a missed observation
                        fast_err += 1
                    tp += fast_dt
                remaining = next_tick - time.monotonic()
                if remaining < 0:
                    overruns += 1
                    next_tick = time.monotonic() + period
                    continue
            if remaining > 0.0004:
                time.sleep(remaining - 0.0004)
            while time.monotonic() < next_tick:
                pass
            next_tick += period

        print(f"\nstopped: {exit_reason}")
        if trip and phase != "tripped" and log_w is not None:
            # the core stopped the run: one last row (phase core_exit) with a fresh observation if the core still sends
            # one (else the last one), nothing sent, trip_reason = the core's own reason line
            try:
                o_end = robot.get_obs()
                o_end = o_end if obs_problem(o_end) is None else None
            except Exception:  # noqa: BLE001
                o_end = None
            o_end = o_end or obs
            if o_end is not None:
                t_end = time.monotonic() - t0
                temps, tail = mcu_cols(None, None, False)  # nothing sent: tau_cmd empty
                log_w.writerow([f"{t_end:.3f}", "core_exit", "0.000", "0.000", *o_end["dof_pos"], *o_end["dof_vel"],
                                *o_end["ang_vel"], *o_end["proj_grav"], 0.0, 0.0, 0.0, 0.0, "0.00",
                                gains_now["kp"][0], gains_now["kd"][0], gains_now["kd"][2],
                                *taus(o_end), *temps, trip, *tail])
                trip_t = round(t_end, 3)
        if trip:
            print(f"trip_reason: {trip}")
        if exit_reason == "sat down":
            # LIE: damping only for a moment (no position pull), then hand back; the core goes SDK -> IDLE (motors off)
            print(f"lie: damping only for {lie_s:.1f} s")
            apply_gains([0.0] * 4, list(gains_now["kd"]), "lie: damping only")
            t_l = time.monotonic()
            while time.monotonic() - t_l < lie_s:
                robot.do_action([q_last[0], q_last[1], 0.0, 0.0])
                time.sleep(period)
        print("robot.finish() -> f4_light_core goes to IDLE")
        robot.finish()
        run_info["status"] = "ended"
        return 0
    except KeyboardInterrupt:
        run_info["status"] = "immediate stop (second Ctrl+C / SIGTERM)"
        if robot is not None:
            print("\nimmediate stop (second Ctrl+C / SIGTERM): robot.finish() -> f4_light_core IDLE (motors off)")
            try:
                robot.finish()
            except Exception:  # noqa: BLE001
                pass
        return 130
    except SystemExit:
        run_info["status"] = "SystemExit (signal before the run loop)"
        if robot is not None:
            print("\nsignal before the run loop: the SDK called robot.finish()")
        raise
    except BaseException as e:
        run_info["status"] = f"error: {type(e).__name__}: {e}"
        if robot is not None:
            try:
                robot.finish()
            except Exception as finish_error:
                print(f"finish after error: {finish_error}", file=sys.stderr)
        raise
    finally:
        gc.enable()
        if keys is not None:
            keys.close()
        if source is not None:
            source.close()
        csv_err = None
        if log_w is not None:
            log_w.close()
            csv_err = log_w.err
            print(f"log: {log_f.name}" + (f"  (WRITE ERROR: {csv_err})" if csv_err else ""))
        elif log_f is not None:
            log_f.close()
        mcu = None
        if feed is not None:
            mcu = feed.close()
            sm = mcu.get("summary") or {}
            tc = sm.get("temp_c") or {}
            print(f"mcu feed : {mcu['status']}, {mcu['packets']['req_answers']} REQ answers"
                  + (f" ({sm['kinds']['RX REQ']['hz']} Hz)" if (sm.get("kinds") or {}).get("RX REQ") else "")
                  + ("".join(f"  {k} {v['first']}->{v['last']} C (max {v['max']})" for k, v in tc.items() if v)))
            if json_path is not None:
                print(f"     logs/{stamp}_motor.csv")
        if json_path is not None:
            try:
                if fsm is not None:  # pick up the core's last transition (finish() -> IDLE)
                    fsm.poll()
                    if fsm.state == "SDK":
                        time.sleep(0.2)
                        fsm.poll()
                    fsm.wait_reason(0.2)
                run_info["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                run_info["stop"] = {
                    "exit_reason": exit_reason,
                    "trip_reason": trip or None,
                    "trip_category": trip.split(" ", 1)[0] if trip else None,
                    "trip_t": trip_t,
                    "run_s": round(time.monotonic() - t0, 3) if t0 is not None else None,
                    "overruns": overruns,
                }
                # loop_ms = csv column (observe + policy + do_action); busy_ms = the whole step incl. logging / printing
                run_info["timing"] = {"loop_ms": stats_ms(loop_hist), "busy_ms": stats_ms(busy_hist),
                                      "period_ms": round(period * 1e3, 3), "csv_rows": log_w.rows if log_w else None,
                                      "csv_write_error": csv_err,
                                      "csv_writer": "background thread, flush + fsync every 1 s"}
                run_info["mcu_feed"] = mcu if mcu is not None else "off (--no-mcu)"
                run_info["fast_obs"] = ({"hz": args.fast_obs_hz, "extra_get_obs": fast_n, "errors": fast_err,
                                         "guard_ms": FAST_GUARD_S * 1e3} if args.fast_obs_hz else None)
                run_info["core_log"] = str(fsm.path) if fsm is not None else None
                # t_read = when the runner read the line, s since the handover (csv t clock); log_time = the core's stamp
                run_info["core_transitions"] = [
                    {**{k: v for k, v in ev.items() if k != "mono"}, "t_read": round(ev["mono"] - t0, 3) if t0 is not None else None}
                    for ev in (fsm.events if fsm is not None else [])]
                if run_info.get("status") == "running":
                    run_info["status"] = "ended early (see the terminal)"
                write_json(json_path, run_info)
                print(f"     {json_path}")
            except Exception as e:  # noqa: BLE001
                print(f"run json not updated: {e}")


class RawStick:
    """Read-only view of the joystick device itself (evdev, no grab: f4_light_core keeps receiving everything)."""

    def __init__(self):
        import fcntl
        import glob

        devs = sorted(glob.glob("/dev/input/by-id/*-event-joystick")) or sorted(glob.glob("/dev/input/by-path/*-event-joystick"))
        self.fd, self.left_y, self.left_x = None, None, None
        self.keys = {}  # EV_KEY code -> 1 pressed / 0 released (e.g. 305 = B)
        if not devs:
            return
        self.path = devs[0]
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        kbuf = bytearray(96)
        fcntl.ioctl(self.fd, 0x80604518, kbuf)  # EVIOCGKEY(96): buttons held right now
        self.keys = {i: 1 for i in range(96 * 8) if kbuf[i // 8] >> (i % 8) & 1}
        self.rng = {}
        self.axes = {}  # raw trigger values: 2 = LT (ABS_Z), 5 = RT (ABS_RZ), 0..255 on this controller
        for code in (2, 5):
            try:
                buf = bytearray(24)
                fcntl.ioctl(self.fd, 0x80184540 + code, buf)
                self.axes[code] = struct.unpack("6i", buf)[0]
            except OSError:
                pass
        for code in (0, 1):  # EVIOCGABS(ABS_X / ABS_Y): current value, min, max
            buf = bytearray(24)
            fcntl.ioctl(self.fd, 0x80184540 + code, buf)
            v, lo, hi = struct.unpack("6i", buf)[:3]
            self.rng[code] = (lo, hi)
            self._set(code, v)

    def _set(self, code, v):
        lo, hi = self.rng[code]
        n = -v / (hi if v >= 0 else -lo)  # forward / left = negative raw = positive here (core: *_sign -1)
        if code == 1:
            self.left_y = n
        else:
            self.left_x = n

    def poll(self):
        """Latest left stick Y (forward +), or None if the device is gone. left_x (left +) is updated too."""
        if self.fd is None:
            return None
        try:
            while True:
                ev = os.read(self.fd, 24 * 64)
                for i in range(0, len(ev) - 23, 24):
                    typ, code, val = struct.unpack_from("HHi", ev, i + 16)
                    if typ == 3 and code in (0, 1):  # EV_ABS / ABS_X, ABS_Y
                        self._set(code, val)
                    elif typ == 3 and code in (2, 5):  # EV_ABS / LT, RT
                        self.axes[code] = val
                    elif typ == 1:  # EV_KEY: 1 press, 0 release, 2 autorepeat
                        self.keys[code] = 1 if val else 0
        except BlockingIOError:
            pass
        except OSError:
            self.fd = None
        return self.left_y


class DeviceJoystick:
    """Forward stick read straight from the joystick device (default for `run`).

    f4_light_core does not forward the stick to the SDK in every state (seen on this robot: device +0.93, SDK 0.0),
    so the runner reads the left stick Y itself. Read-only and without a grab: the core still gets every event
    (LT+RT E-stop, LT/RT wake/sleep). Non-blocking, so it runs inside the 50 Hz loop. A disconnect reads as 0.
    """

    key, slot, yaw_key = "left_y (device)", 0, "left_x (device)"

    def __init__(self):
        self.raw = RawStick()
        if self.raw.fd is None:
            raise SystemExit("no joystick device under /dev/input/by-id (X/D switch on X? receiver plugged in?)")
        self.lost = False

    def stick(self):
        """Forward stick; call once per tick (it also refreshes yaw())."""
        v = self.raw.poll()
        if v is None:
            if not self.lost:
                print("\n[joystick] device lost -> commands 0")
            self.lost = True
            return 0.0
        return v

    def yaw(self):
        return 0.0 if self.lost or self.raw.left_x is None else self.raw.left_x

    def close(self):
        if self.raw.fd is not None:
            os.close(self.raw.fd)
            self.raw.fd = None


class CoreFsm:
    """f4_light_core's current FSM state, read from the core's own log (~/.local/<robot>/log/<start time>.log).

    The core writes every transition there as it happens ("FSM transition: STAND -> FLAT_DRIVE"), followed by
    "reason: ..." and sometimes "detail: ..." (e.g. "reason: safety estop: [E-stop] position limit exceeded on
    left_shoulder" / "detail: pos=-0.773 rad, allowed [-0.770, 0.070]"), one file per core start (a new file starts in
    IDLE). The newest file (by mtime) is followed; read-only. `events` = transitions read after the constructor.
    """

    DRIVE = ("FLAT_DRIVE", "ROUGH_DRIVE", "CUSTOM_DRIVE")  # built-in policy driving (reached via the LT wake)
    _TRANS = re.compile(r"FSM transition: (\w+) -> (\w+)")
    _STAMP = re.compile(r"^\[([^\]]+)\]")

    def __init__(self):
        try:
            robot = (Path.home() / ".local" / "cocelo_config").read_text().strip() or "f4-light"
        except OSError:
            robot = "f4-light"
        self.dir = Path.home() / ".local" / robot / "log"
        self.path, self.pos, self.state, self._next_scan = None, 0, "UNKNOWN", 0.0
        self.events, self.last, self._open = [], None, None
        self.poll()
        self.events = []  # history before this object existed is not an event of this run

    def poll(self):
        now = time.monotonic()
        if now >= self._next_scan:  # a core restart creates a new log file
            self._next_scan = now + 1.0
            files = list(self.dir.glob("*.log")) if self.dir.is_dir() else []
            newest = max(files, key=lambda p: p.stat().st_mtime) if files else None
            if newest != self.path:
                self.path, self.pos, self.state, self._open = newest, 0, ("IDLE" if newest else "UNKNOWN"), None
                if newest is not None:
                    self.events.append({"log_time": None, "from": None, "to": "IDLE", "reason": f"new core log {newest.name}",
                                        "detail": None, "mono": now})
        if self.path is None:
            return self.state
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read()
        except OSError:
            return self.state
        cut = data.rfind(b"\n") + 1  # only complete lines
        self.pos += cut
        for line in data[:cut].decode("utf-8", "replace").splitlines():
            m = self._TRANS.search(line)
            if m:
                self.state = m.group(2)
                ts = self._STAMP.match(line)
                self.last = self._open = {"log_time": ts.group(1) if ts else None, "from": m.group(1), "to": m.group(2),
                                          "reason": None, "detail": None, "mono": now}
                self.events.append(self.last)
            elif self._open is not None:
                if line.startswith("reason:"):
                    self._open["reason"] = line[7:].strip()
                elif line.startswith("detail:"):
                    self._open["detail"] = line[7:].strip()
                elif line.startswith("["):  # next log entry: this transition is complete
                    self._open = None
        return self.state

    def wait_reason(self, timeout_s=0.3):
        """After a transition: poll until its reason line is in (it is written right after the transition line)."""
        t_end = time.monotonic() + timeout_s
        while self.last is not None and self.last["reason"] is None and time.monotonic() < t_end:
            time.sleep(0.01)
            self.poll()
        if self.last is not None and self.last["reason"] is not None and self.last["detail"] is None:
            time.sleep(0.02)  # a detail line, if any, follows the reason
            self.poll()
        return self.last


BTN_NAMES = {304: "A", 305: "B", 307: "X", 308: "Y", 310: "LB", 311: "RB", 314: "BACK", 315: "START", 316: "GUIDE",
             317: "L3", 318: "R3"}  # this controller (Xbox 360 layout) reports exactly these key codes
# key codes f4-light-core 0.1.9 looks up in its joystick code (objdump: `mov w2, #code` before the lookup call at
# 0x545a0..0x54c34): A 304, B 305 (custom drive, 5 s), X 307, Y 308 (rough drive, 3 s), LB 310, RB 311.
# 314 / 315 / 317 / 318 are not referenced anywhere in the core binary.
CORE_BUTTONS = {304, 305, 307, 308, 310, 311}
START_BUTTONS = (317, 318)  # L3 + R3: press both sticks down together (unused by the core)


def require_direct_start(fsm, deadzone):
    state = fsm.poll()
    if state != "FLAT_DRIVE":
        raise ValueError(f"core is {state}. On flat ground hold LT until FLAT_DRIVE, release LT, then rerun")
    raw = RawStick()
    fd = raw.fd
    if fd is None:
        raise ValueError("no joystick detected")
    try:
        raw.poll()
        if (raw.fd is None or raw.left_x is None or raw.left_y is None
                or any(abs(value) > deadzone for value in (raw.left_x, raw.left_y))
                or any(raw.axes.get(code) is None or raw.axes[code] > 0 for code in (2, 5))):
            raise ValueError("center the left stick and release LT and RT, then rerun")
        if fsm.poll() != "FLAT_DRIVE":
            raise ValueError("core left FLAT_DRIVE before handover")
    finally:
        os.close(fd)


def wait_for_start_button(codes=START_BUTTONS, hold_s=3.0):
    """Block until all start buttons were held together for hold_s while the core runs its built-in policy
    (LT wake -> FLAT_DRIVE). Default: L3 + R3 (both sticks clicked down).

    Nothing is sent to the robot here. The press only counts if the core is in a drive state for the whole press;
    without the LT wake the core stays IDLE and the button does nothing. The start fires as soon as hold_s is reached
    (the button is not used by the core, so there is nothing to collide with). Returns True to start, False on Ctrl+C.
    """
    codes = [int(c) for c in (codes if isinstance(codes, (list, tuple)) else [codes])]
    name = "+".join(BTN_NAMES.get(c, str(c)) for c in codes)
    bad = [c for c in codes if c in CORE_BUTTONS]
    if bad or not codes:
        raise SystemExit(f"start button(s) {bad} used by f4_light_core; pick from "
                         f"{[f'{BTN_NAMES[c]} {c}' for c in sorted(set(BTN_NAMES) - CORE_BUTTONS - {316})]}")
    raw = RawStick()
    if raw.fd is None:
        raise SystemExit("no joystick device under /dev/input/by-id (X/D switch on X? receiver plugged in?) "
                         "- or use --start direct")
    fsm = CoreFsm()
    print(f"\nStart: 1) hold LT -> the core's built-in policy stands the robot (FLAT_DRIVE)"
          f"\n       2) hold {name} for {hold_s:.0f} s -> the policy takes over"
          + (" (L3/R3 = push the left and right stick DOWN like a button, both together)" if set(codes) == {317, 318} else "")
          + f"\n       core log: {fsm.path}\n       Ctrl+C = abort, robot untouched")
    must_release = any(raw.keys.get(c) for c in codes)  # held when we started: ignore until released
    t_press, valid, msg, last_print = None, False, "", 0.0
    try:
        while True:
            raw.poll()
            if raw.fd is None:
                raise SystemExit("joystick device lost")
            state = fsm.poll()
            driving = state in CoreFsm.DRIVE
            down = all(raw.keys.get(c) for c in codes)
            if must_release:
                down = any(raw.keys.get(c) for c in codes)
            now = time.monotonic()
            if must_release:
                if not down:
                    must_release = False
            elif down:
                if t_press is None:
                    t_press, valid = now, driving
                    msg = "" if driving else f"{name} ignored: built-in policy not running (LT first)"
                if not driving and valid:
                    valid, msg = False, f"{name} cancelled: core left the drive state ({state})"
                if valid and driving and now - t_press >= hold_s:
                    print(f"\n{name} held {now - t_press:.1f} s with the core in {state}: handing control to the policy")
                    return True
            elif t_press is not None:
                held, t_press = now - t_press, None
                if valid:
                    msg = f"{name} released after {held:.1f} s (< {hold_s:.0f} s) - hold longer"
            if now - last_print >= 0.2:
                last_print = now
                held_s = f"held {now - t_press:.1f} s" if t_press is not None else ("release" if must_release else "up")
                lt = "built-in policy running" if driving else "hold LT first"
                sys.stdout.write(f"\rcore: {state:<12s} ({lt}) | {name}: {held_s:<9s} | {msg:<58s}")
                sys.stdout.flush()
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\naborted, robot untouched")
        return False
    finally:
        if raw.fd is not None:
            os.close(raw.fd)
            raw.fd = None


def cmd_joy(args, cfg):
    """Joystick check without the robot: device value, the value f4_light_core hands to the SDK, and the command."""
    ccfg = cfg["command"]
    shaper = make_shaper(ccfg, args.max_vx, args.max_wz, args.allow_untrained)
    raw = RawStick()
    src = JoystickSource(ccfg["joystick_forward_slot"], ccfg.get("joystick_yaw_slot", 2))
    print(f"joystick process up in {src.startup_s:.1f} s. left stick Y = lin_vel_x, left stick X = ang_vel_z (left +). "
          "Ctrl+C to quit. The robot is not touched.\n  " + "\n  ".join(shaper.describe()))
    print("device = joystick itself (used by `run`) | core->sdk = f4_light_core -> SDK (only with --joy-source sdk)"
          " | buttons currently pressed + core FSM state (L3+R3 for 3 s starts `run` only in FLAT_DRIVE / ROUGH_DRIVE / CUSTOM_DRIVE)")
    fsm = CoreFsm()
    try:
        while True:
            r = raw.poll()
            st = fsm.poll()
            pressed = "+".join(BTN_NAMES.get(c, str(c)) for c, v in sorted(raw.keys.items()) if v) or "-"
            sys.stdout.write(f"\rbuttons down: {pressed:<14s} | core {st:<12s}| ")
            _, ts, errors = src.read()
            s, sy = src.stick(), src.yaw()
            rs = f"{r:+.2f}/{raw.left_x:+.2f}" if r is not None else "  n/a  "
            vx, wz = shaper.from_sticks(r if r is not None else 0.0, raw.left_x if r is not None else 0.0)
            print(f"device Y/X {rs} -> vx_cmd {vx:+.2f} m/s, wz_cmd {wz:+.2f} rad/s | core->sdk {s:+.2f}/{sy:+.2f} "
                  f"(age {(time.monotonic() - ts) * 1000:4.0f} ms, err {errors})   ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        import signal

        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C must not interrupt the cleanup
        print()
        return 0
    finally:
        src.close()


def record_zero_torque(robot, fsm, writer, max_seconds=45.0):
    """Run the measurement loop with zero torque as its only motor command."""
    zero = [0.0] * 4
    start = next_tick = time.monotonic()
    next_print = start
    seen_sdk = False
    misses = count = 0
    while (now := time.monotonic()) - start < max_seconds:
        state = fsm.poll()
        if state == "SDK":
            seen_sdk = True
        elif seen_sdk or state != "FLAT_DRIVE" or now - start >= 0.35:
            raise ValueError(f"core state {state}; stopping measurement")
        robot.do_action(zero, torque_ctrl=True)
        if seen_sdk:
            try:
                obs = robot.get_obs()
            except RuntimeError as exc:
                misses += 1
                if misses >= 2:
                    raise ValueError(f"lost live observations: {exc}") from exc
            else:
                err = obs_problem(obs)
                if err or math.hypot(*obs["proj_grav"]) < 0.5:
                    raise ValueError(err or "incomplete sensor data")
                q = list(obs["dof_pos"])
                if any(not -0.77 <= value <= 0.07 for value in q):
                    raise ValueError(f"shoulder position out of range: {fmt(q)} rad")
                qd = list(obs["dof_vel"][:2])
                tau = obs.get("dof_tau", [])
                writer.writerow([f"{now - start:.6f}", *q, *qd, *(list(tau[:2]) if len(tau) >= 2 else ["", ""])])
                count += 1
                misses = 0
                if now >= next_print:
                    print(f"Recording zero torque | shoulders {fmt(q)} rad | {count} samples", flush=True)
                    next_print = now + 1.0
        next_tick = max(next_tick + 0.02, time.monotonic())
        time.sleep(max(0.0, next_tick - time.monotonic()))
    return count


def cmd_zero_torque(cfg):
    """Keep the position/torque policy out of the manual measurement path."""
    from f4_light_sdk import Robot

    print("Secure the body on a stand, with the wheels clear. Keep hands clear until Recording zero torque appears.",
          flush=True)
    if not wait_for_start_button():
        return 1
    fsm = CoreFsm()
    try:
        require_direct_start(fsm, float(cfg["command"]["stick_deadzone"]))
    except (OSError, ValueError) as exc:
        print(f"[ABORT] {exc}", file=sys.stderr)
        return 2
    dest = HERE / "logs"
    dest.mkdir(exist_ok=True)
    path = dest / time.strftime("zero_torque_%Y%m%d_%H%M%S.csv")
    robot = None
    with path.open("x", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", "left_rad", "right_rad", "left_rad_s", "right_rad_s", "left_nm", "right_nm"])
        print(f"Saving to {path} | up to 45 s | Ctrl+C to stop", flush=True)
        try:
            robot = Robot(wait_obs_timeout_ms=int(cfg["robot"]["wait_obs_timeout_ms"]))
            count = record_zero_torque(robot, fsm, writer)
            print(f"Saved {count} samples to {path}", flush=True)
        except KeyboardInterrupt:
            print(f"Measurement stopped. Samples saved to {path}", flush=True)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[ABORT] {exc} | partial log: {path}", file=sys.stderr)
            return 2
        finally:
            if robot is not None:
                robot.finish()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="deploy config yaml")
    ap.add_argument("--zero_torque", "--zero-torque", action="store_true",
                    help="record shoulder positions with only zero torque commands for up to 45 seconds")
    sub = ap.add_subparsers(dest="cmd")

    c = sub.add_parser("check", help="offline check: ONNX and simulation parity (does not touch the robot)")
    c.add_argument("--passive", action="store_true", help="also listen to the MCU without sending commands")

    r = sub.add_parser("run", help="run the policy on the robot")
    r.add_argument("--input", choices=("joystick", "keyboard", "fixed"), default="joystick")
    r.add_argument("--joy-source", choices=("device", "sdk"), default="device",
                   help="device: read the stick directly (default); sdk: f4_light_sdk Joystick via f4_light_core")
    r.add_argument("--vx", type=float, help="fixed lin_vel_x [m/s] for --input fixed (must be in the trained set)")
    r.add_argument("--wz", type=float, help="fixed ang_vel_z [rad/s] for --input fixed (only if the config enables it)")
    r.add_argument("--max-vx", type=float, help="cap |lin_vel_x| below the trained max (e.g. 0.3 for a first test)")
    r.add_argument("--max-wz", type=float, help="cap |ang_vel_z| below the trained max")
    r.add_argument("--duration", type=float, help="seconds of driving after the startup phase, then stop and exit")
    r.add_argument("--launch", action="store_true",
                   help="call robot.launch() (force-start motors without the joystick) - robot on a stand only")
    r.add_argument("--allow-untrained", action="store_true", help="allow forward limits outside 0.2..0.5 m/s")
    r.add_argument("--no-log", action="store_true", help="do not write logs/run_*.csv")
    r.add_argument("--no-mcu", action="store_true",
                   help="do not start the passive MCU listener (motor temperatures, logs/run_*_motor.csv)")
    r.add_argument("--fast-obs-hz", type=float, default=0.0, metavar="HZ",
                   help="extra get_obs() between control steps (e.g. 200) so the core asks the MCU more often and "
                        "logs/run_*_motor.csv gets fast motor feedback; control unchanged; 0 = off (default)")
    r.add_argument("--temp-warn", type=float, default=80.0,
                   help="print a warning once a motor reports this temperature [C] (print only; default 80)")
    r.add_argument("--start", choices=("button", "direct"), default="button",
                   help="button (default): wait for L3+R3; "
                        "direct: start from FLAT_DRIVE with neutral controls")

    j = sub.add_parser("joy", help="joystick check without the robot: stick value -> forward command")
    j.add_argument("--max-vx", type=float)
    j.add_argument("--max-wz", type=float)
    j.add_argument("--allow-untrained", action="store_true")

    args = ap.parse_args(sys.argv[1:] or ["run"])
    if args.zero_torque and args.cmd is not None:
        ap.error("--zero_torque is a standalone mode")
    if not args.zero_torque and args.cmd is None:
        ap.error("choose run, check, joy or --zero_torque")
    cfg = load_config(args.config)
    if args.zero_torque:
        sys.exit(cmd_zero_torque(cfg))
    sys.exit({"check": cmd_check, "run": cmd_run, "joy": cmd_joy}[args.cmd](args, cfg))


if __name__ == "__main__":
    main()
