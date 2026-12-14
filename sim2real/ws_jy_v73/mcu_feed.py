#!/usr/bin/env python3
"""Motor feedback the SDK does not give: per-motor temperature, torque and fault fields, read PASSIVELY from the
core <-> MCU UDP traffic (bin/mcu_sniff, receive-only packet socket, needs CAP_NET_RAW once: tools/setup_mcu_sniff.sh).

    python3 mcu_feed.py --probe 3        # listen 3 s and print what the MCU reports (robot not touched, nothing sent)

What is on the wire (MCU firmware format strings; the running MCU says fw v3.3.5):
  MCU -> board, answer to the core's AT+REQ   : "M<id>:p:%.3f,v:%.3f,t:%.3f,temp:%.1f;" per motor (+ IMU, SEQ_NUM)
  MCU -> board, answer to the core's AT+STATUS: "M<id>:pattern:%d,err:%s;" per motor, "BATT:V:%.3f,I:%.3f,P:%.2f,T:%.1f,SOC:%.1f;"
  board -> MCU: AT+MIT (targets / gains), AT+REQ, AT+STATUS (only counted here)
  motor id (robot.yaml mid): 1 left shoulder, 2 right shoulder, 3 left wheel, 4 right wheel.
p / v / t are the values the core turns into dof_pos / dof_vel / dof_tau (pos_offset 0 on this robot). There is no
q-axis current and no separate driver (MOS) temperature in the protocol: `iq` stays empty, `temp` is the one
temperature the motor reports.

Used by run_policy.py / kp_stand_test.py through McuFeed: a separate (spawn) process parses the stream, writes
<stem>_motor.csv (one row per motor per REQ answer: t, t_mono, motor_id, joint, pos, vel, tau, iq, temp, pattern, err),
<stem>_mcu_raw.txt (samples of every packet kind + anything unparsed / ERROR / WARN) and <stem>_mcu.json (rates,
ranges, counts), and publishes the newest values in shared memory. The control loop only reads that memory.
"""

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNIFF = HERE / "bin" / "mcu_sniff"
JOINTS = {1: "shoulder_l", 2: "shoulder_r", 3: "wheel_l", 4: "wheel_r"}
NAN = float("nan")

# shared memory layout (RawArray 'd', lock-free: aligned 8-byte stores/loads are atomic on aarch64)
S_STATUS, S_T_REQ, S_T_STATUS, S_N_REQ, S_N_STATUS, S_N_TX = 0, 1, 2, 3, 4, 5
S_TEMP, S_TAU, S_POS, S_VEL, S_ERR, S_PAT = 8, 12, 16, 20, 24, 28  # 4 motors each, action order (mid 1..4)
S_VBUS, S_IBATT, S_TBATT, S_SOC = 32, 33, 34, 35
S_T0 = 40
S_WHEEL_TIME, S_WHEEL_POS = 41, 42
S_LEN = 48
# status: 0 starting, 1 sniffer listening, 2 MCU data seen, -2 sniffer cannot open its socket (no CAP_NET_RAW) or
# is missing, -3 sniffer exited unexpectedly, -4 feed process error
STATUS_TEXT = {0: "starting", 1: "listening, no MCU packet yet", 2: "receiving", -2: "no permission / sniffer missing",
               -3: "sniffer exited", -4: "feed process error"}

RE_REQ = re.compile(r"M(\d+):p:([^,;]*),v:([^,;]*),t:([^,;]*),temp:([^,;]*);")
RE_STAT = re.compile(r"M(\d+):pattern:([^,;]*),err:([^;]*);")
RE_EMERG = re.compile(r"EMERGENCY:([^;]*);")
RE_HEAD = re.compile(r"^(OK|ERROR|WARN) <([A-Z_]+)")
RE_BATT = re.compile(r"BATT:V:([^,;]*),I:([^,;]*),P:([^,;]*),T:([^,;]*),SOC:([^,;]*);")


def _f(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else NAN
    except (TypeError, ValueError):
        return NAN


def _err_code(s):
    """MCU err field (%s) -> number: 'None' (fw v3.3.5: no fault) -> 0, hex / decimal text as is, 'N' (no data) -> nan,
    any other text -> -1 (kept raw in *_motor.csv)."""
    s = (s or "").strip()
    if s in ("", "N"):
        return NAN
    if s.lower() in ("none", "ok"):
        return 0.0
    try:
        return float(int(s, 0))
    except ValueError:
        return -1.0


class _Stats:
    def __init__(self):
        self.n, self.first, self.last, self.lo, self.hi, self.maxabs = 0, None, None, math.inf, -math.inf, 0.0

    def add(self, v):
        if not math.isfinite(v):
            return
        self.n += 1
        self.first = v if self.first is None else self.first
        self.last = v
        self.lo, self.hi, self.maxabs = min(self.lo, v), max(self.hi, v), max(self.maxabs, abs(v))

    def out(self, nd=3):
        if not self.n:
            return None
        return {"n": self.n, "first": round(self.first, nd), "last": round(self.last, nd), "min": round(self.lo, nd),
                "max": round(self.hi, nd), "max_abs": round(self.maxabs, nd)}


def _pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def _worker(cmd, stem, shared, stop_evt, wheel_lock):
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C belongs to run_policy (first one = sit down)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    summary = {"sniffer": cmd, "status": None, "stderr": []}
    motor_f = raw_f = batt_f = None
    kinds = {}
    try:
        if stem is not None:
            motor_f = open(f"{stem}_motor.csv", "w", buffering=1 << 16)
            motor_f.write("t,t_mono,motor_id,joint,pos,vel,tau,iq,temp,pattern,err\n")
            # every STATUS answer's BATT field as sent (V, A, W, deg C, %), for power-loss analysis
            batt_f = open(f"{stem}_batt.csv", "w", buffering=1 << 14)
            batt_f.write("t,t_mono,V,I,P,T,SOC,emergency\n")
            raw_f = open(f"{stem}_mcu_raw.txt", "w", buffering=1 << 16)
            raw_f.write("# t_mono dir bytes payload   (samples: first 30 of each kind, then only unparsed / ERROR / WARN)\n")
        try:
            # own session: the terminal's Ctrl+C must not reach the sniffer
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        except OSError as e:
            shared[S_STATUS] = -2
            summary["stderr"].append(f"cannot start {cmd[0]}: {e}")
            raise SystemExit
        errs = summary["stderr"]

        def read_err():
            for ln in p.stderr:
                t = ln.decode(errors="replace").strip()
                if len(errs) < 50:
                    errs.append(t)
                if "listening" in t and shared[S_STATUS] == 0:
                    shared[S_STATUS] = 1

        def watch_stop():
            stop_evt.wait()
            try:
                p.terminate()
            except OSError:
                pass

        threading.Thread(target=read_err, daemon=True).start()
        threading.Thread(target=watch_stop, daemon=True).start()

        samples, n_raw = {}, 0
        req_t, gaps = None, []
        temp = {m: _Stats() for m in JOINTS}
        tau = {m: _Stats() for m in JOINTS}
        vbus, tbatt, ib, pb = _Stats(), _Stats(), _Stats(), _Stats()
        err_text, pat_text = {}, {}
        pat_now, err_now = {m: "" for m in JOINTS}, {m: "" for m in JOINTS}
        last_flush = time.monotonic()
        for ln in p.stdout:
            try:
                ts_ns, d, nb, payload = ln.decode(errors="replace").rstrip("\n").split(" ", 3)
                tm = int(ts_ns) * 1e-9
            except ValueError:
                continue
            if d == "T":
                kind = "TX " + (payload.split(" ", 1)[0] if payload.startswith("AT+") else "other")
                if payload.startswith("AT+MIT"):
                    shared[S_N_TX] += 1
            else:
                h = RE_HEAD.match(payload)
                kind = f"RX {h.group(2)}" + ("" if h.group(1) == "OK" else f" {h.group(1)}") if h else "RX other"
                if RE_REQ.search(payload):
                    kind = "RX REQ"
                    wheel = {}
                    for m, sp, sv, st, stemp in RE_REQ.findall(payload):
                        m = int(m)
                        if m not in JOINTS:
                            continue
                        i = m - 1
                        pv, vv, tv, te = _f(sp), _f(sv), _f(st), _f(stemp)
                        shared[S_POS + i], shared[S_VEL + i], shared[S_TAU + i], shared[S_TEMP + i] = pv, vv, tv, te
                        if m in (3, 4):
                            wheel[m] = pv
                        temp[m].add(te)
                        tau[m].add(tv)
                        if motor_f is not None:
                            t0 = shared[S_T0]
                            motor_f.write(f"{'' if math.isnan(t0) else f'{tm - t0:.4f}'},{tm:.6f},{m},{JOINTS[m]},"
                                          f"{sp},{sv},{st},,{stemp},{pat_now[m]},{err_now[m]}\n")
                    with wheel_lock:
                        shared[S_WHEEL_TIME] = tm
                        shared[S_WHEEL_POS] = wheel.get(3, NAN)
                        shared[S_WHEEL_POS + 1] = wheel.get(4, NAN)
                    if req_t is not None:
                        gaps.append(tm - req_t)
                    req_t = tm
                    shared[S_N_REQ] += 1
                    shared[S_T_REQ] = tm
                if RE_STAT.search(payload) or RE_BATT.search(payload):
                    kind = kind if kind in ("RX STATUS", "RX REQ") else kind + "+STATUS"
                    for m, spat, serr in RE_STAT.findall(payload):
                        m = int(m)
                        if m not in JOINTS:
                            continue
                        i = m - 1
                        pat_now[m], err_now[m] = spat.strip(), serr.strip()
                        shared[S_PAT + i], shared[S_ERR + i] = _f(spat), _err_code(serr)
                        err_text.setdefault(serr.strip(), 0)
                        err_text[serr.strip()] += 1
                        pat_text.setdefault(spat.strip(), 0)
                        pat_text[spat.strip()] += 1
                    b = RE_BATT.search(payload)
                    if b:
                        shared[S_VBUS], shared[S_IBATT] = _f(b.group(1)), _f(b.group(2))
                        shared[S_TBATT], shared[S_SOC] = _f(b.group(4)), _f(b.group(5))
                        vbus.add(_f(b.group(1)))
                        ib.add(_f(b.group(2)))
                        pb.add(_f(b.group(3)))
                        if batt_f is not None:
                            t0 = shared[S_T0]
                            em = RE_EMERG.search(payload)
                            batt_f.write(f"{'' if math.isnan(t0) else f'{tm - t0:.4f}'},{tm:.6f},{b.group(1)},{b.group(2)},"
                                         f"{b.group(3)},{b.group(4)},{b.group(5)},{em.group(1) if em else ''}\n")
                        tbatt.add(_f(b.group(4)))
                    shared[S_N_STATUS] += 1
                    shared[S_T_STATUS] = tm
                if shared[S_STATUS] in (0, 1):
                    shared[S_STATUS] = 2
            k = kinds.setdefault(kind, {"n": 0, "first": tm, "last": tm})
            k["n"] += 1
            k["last"] = tm
            if raw_f is not None and n_raw < 20000:
                ns = samples.get(kind, 0)
                if ns < 30 or kind in ("RX other",) or "ERROR" in payload or "WARN" in payload:
                    samples[kind] = ns + 1
                    raw_f.write(f"{tm:.6f} {d} {nb} {payload}\n")
                    n_raw += 1
            now = time.monotonic()
            if now - last_flush >= 1.0:  # power-cut safety: at most ~1 s of motor data lost
                last_flush = now
                for f in (motor_f, raw_f, batt_f):
                    if f is not None:
                        f.flush()
                        os.fsync(f.fileno())
        rc = p.wait()
        if not stop_evt.is_set():
            shared[S_STATUS] = -2 if rc == 2 else -3
        summary["sniffer_exit_code"] = rc
        summary["kinds"] = {k: {"n": v["n"], "hz": round((v["n"] - 1) / (v["last"] - v["first"]), 2)
                                if v["n"] > 1 and v["last"] > v["first"] else None} for k, v in kinds.items()}
        summary["req_interval_ms"] = ({"median": round(_pct(gaps, 0.5) * 1e3, 2), "p99": round(_pct(gaps, 0.99) * 1e3, 2),
                                       "max": round(max(gaps) * 1e3, 2), "n": len(gaps)} if gaps else None)
        summary["temp_c"] = {JOINTS[m]: s.out(1) for m, s in temp.items()}
        summary["tau_nm"] = {JOINTS[m]: s.out(3) for m, s in tau.items()}
        summary["battery_v"] = vbus.out(3)
        summary["battery_temp_c"] = tbatt.out(1)
        summary["battery_a"] = ib.out(3)
        summary["battery_w"] = pb.out(2)
        summary["err_values_seen"] = err_text
        summary["pattern_values_seen"] = pat_text
    except SystemExit:
        pass
    except BaseException as e:  # noqa: BLE001
        shared[S_STATUS] = -4
        summary["error"] = f"{type(e).__name__}: {e}"
    finally:
        summary["status"] = STATUS_TEXT.get(int(shared[S_STATUS]), str(shared[S_STATUS]))
        for f in (motor_f, raw_f, batt_f):
            if f is not None:
                try:
                    f.flush()
                    os.fsync(f.fileno())
                    f.close()
                except OSError:
                    pass
        if stem is not None and not kinds:  # nothing received (e.g. no CAP_NET_RAW): no empty data files
            for suf in ("_motor.csv", "_mcu_raw.txt", "_batt.csv"):
                try:
                    os.remove(f"{stem}{suf}")
                except OSError:
                    pass
        if stem is not None:
            try:
                with open(f"{stem}_mcu.json", "w") as f:
                    json.dump(summary, f, indent=1)
            except OSError:
                pass


class McuFeed:
    """Start the passive MCU listener. stem = path prefix of the output files (None: shared memory only).

    Never raises because of the sniffer: without CAP_NET_RAW the status turns -2 and every value stays nan."""

    def __init__(self, stem=None, iface="eth1", cmd=None):
        import multiprocessing as mp

        self.stem = str(stem) if stem is not None else None
        self.cmd = list(cmd) if cmd else [str(SNIFF), iface]
        ctx = mp.get_context("spawn")
        self.shared = ctx.RawArray("d", S_LEN)
        for i in range(S_LEN):
            self.shared[i] = NAN
        self.shared[S_STATUS] = 0.0
        for i in (S_N_REQ, S_N_STATUS, S_N_TX):
            self.shared[i] = 0.0
        self.stop_evt = ctx.Event()
        self.wheel_lock = ctx.Lock()
        self.proc = ctx.Process(target=_worker, name="mcu_feed", daemon=True,
                                args=(self.cmd, self.stem, self.shared, self.stop_evt, self.wheel_lock))
        self.proc.start()
        import atexit

        atexit.register(self.close)

    def wait(self, timeout=1.0):
        """Wait until the sniffer listens, MCU data arrived or it failed; returns the status code."""
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end and self.shared[S_STATUS] == 0 and self.proc.is_alive():
            time.sleep(0.02)
        return self.status()

    def status(self):
        s = self.shared[S_STATUS]
        if s in (0, 1, 2) and self.proc.exitcode is not None and not self.stop_evt.is_set():
            return -4  # the feed process died on its own
        return int(s)

    def status_text(self):
        return STATUS_TEXT.get(self.status(), "?")

    def set_t0(self, t0):
        self.shared[S_T0] = float(t0)

    def latest(self):
        """Newest values for the 50 Hz CSV: (temp[4], err[4], vbus, age_s of the newest REQ answer). nan = none."""
        sh = self.shared
        t_req = sh[S_T_REQ]
        return (sh[S_TEMP:S_TEMP + 4], sh[S_ERR:S_ERR + 4], sh[S_VBUS],
                time.monotonic() - t_req if math.isfinite(t_req) else NAN)

    def wheel_positions(self, max_age):
        if self.wheel_lock.acquire(timeout=0.001):
            try:
                stamp = self.shared[S_WHEEL_TIME]
                positions = self.shared[S_WHEEL_POS:S_WHEEL_POS + 2]
            finally:
                self.wheel_lock.release()
            if (0 <= time.monotonic() - stamp <= max_age
                    and all(math.isfinite(x) for x in positions)):
                return positions
        raise ValueError("missing or stale MCU wheel positions")

    def close(self, timeout=2.0):
        """Stop and return the summary dict (also written to <stem>_mcu.json)."""
        if self.proc.pid is not None and self.proc.exitcode is None:
            self.stop_evt.set()
            self.proc.join(timeout=timeout)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(timeout=1.0)
        out = {"status": self.status_text(), "status_code": self.status(),
               "packets": {"req_answers": int(self.shared[S_N_REQ]), "status_answers": int(self.shared[S_N_STATUS]),
                           "mit_sent": int(self.shared[S_N_TX])}}
        if self.stem is not None:
            out["files"] = {k: f"{self.stem}{k}" for k in ("_motor.csv", "_mcu_raw.txt", "_batt.csv", "_mcu.json")
                            if os.path.exists(f"{self.stem}{k}")}
            try:
                with open(f"{self.stem}_mcu.json") as f:
                    out["summary"] = json.load(f)
            except (OSError, ValueError):
                pass
        return out


def _probe(seconds, cmd=None):
    feed = McuFeed(None, cmd=cmd)
    st = feed.wait(2.0)
    print(f"sniffer: {feed.status_text()} ({st})")
    if st < 0:
        time.sleep(0.3)
        print(json.dumps(feed.close(), indent=1))
        print("-> run once: sh tools/setup_mcu_sniff.sh" if st == -2 else "")
        return 1
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        time.sleep(0.5)
        temp, err, vbus, age = feed.latest()
        sh = feed.shared
        print(f"REQ {int(sh[S_N_REQ]):5d}  STATUS {int(sh[S_N_STATUS]):4d}  MIT {int(sh[S_N_TX]):5d}  "
              f"temp {['%.1f' % x for x in temp]} C  tau {['%.3f' % x for x in sh[S_TAU:S_TAU + 4]]} N m  "
              f"err {list(err)}  vbus {vbus:.2f} V  age {age * 1e3:.0f} ms")
    out = feed.close()
    n = out["packets"]["req_answers"]
    print(json.dumps(out, indent=1))
    print(f"REQ answers: {n / seconds:.1f} Hz" + ("  (0: robot asleep / core idle? wake it with the joystick)" if n == 0 else ""))
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=float, metavar="S", default=3.0, help="listen this many seconds and print")
    ap.add_argument("--cmd", nargs="+", help="(test) run this instead of bin/mcu_sniff")
    a = ap.parse_args()
    sys.exit(_probe(a.probe, a.cmd))
