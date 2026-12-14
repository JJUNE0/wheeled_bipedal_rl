"""Convert the passive mcu_sniff stream to a CSV of paired shoulder feedback."""
import argparse
import csv
import math
from pathlib import Path
import re
import sys


MOTOR = re.compile(r"M([12]):p:([^,;]*),v:([^,;]*),t:([^,;]*),temp:[^,;]*;")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = 0
    first_ns = None
    with args.output.open("x", newline="", buffering=1) as file:
        writer = csv.writer(file)
        writer.writerow(("t_s", "monotonic_ns", "left_rad", "right_rad", "left_rad_s",
                         "right_rad_s", "left_nm", "right_nm"))
        try:
            for line in sys.stdin:
                parts = line.split(maxsplit=3)
                if len(parts) != 4 or parts[1] != "R" or not parts[0].isdigit():
                    continue
                stamp = int(parts[0])
                try:
                    motors = {m: tuple(map(float, (q, qd, torque)))
                              for m, q, qd, torque in MOTOR.findall(parts[3])}
                except ValueError:
                    continue
                if motors.keys() != {"1", "2"} or not all(
                    math.isfinite(value) for fields in motors.values() for value in fields
                ):
                    continue
                if first_ns is None:
                    first_ns = stamp
                    print("Recording: both shoulder encoders are reporting.", file=sys.stderr, flush=True)
                writer.writerow([f"{(stamp - first_ns) / 1e9:.9f}", stamp,
                                 *(value for pair in zip(motors["1"], motors["2"]) for value in pair)])
                count += 1
        except KeyboardInterrupt:
            pass
    print(f"{count} samples saved to {args.output}", file=sys.stderr)
    return 0 if count else 1


if __name__ == "__main__":
    sys.exit(main())
