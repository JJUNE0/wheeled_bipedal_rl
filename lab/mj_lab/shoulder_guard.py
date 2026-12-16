"""Predictive shoulder target guard shared by v7.3 training and the runner."""


def brake_shoulder_target(target, q, qd, lo, hi, *, clip):
    """Blend a target that pushes toward a limit back toward the current angle."""
    # Estimate travel during a nominal 20 ms delay plus braking at 220 rad/s².
    projected = q + 0.020 * qd + qd * abs(qd) / (2.0 * 220.0)
    extend = clip((lo + 0.09 - projected) / 0.07, 0.0, 1.0) * (qd < 0)
    tuck = clip((projected - (hi - 0.16)) / 0.12, 0.0, 1.0) * (qd > 0)
    brake_target = clip(q, lo, hi)
    target = target + extend * clip(brake_target - target, 0.0, hi - lo)
    return target - tuck * clip(target - brake_target, 0.0, hi - lo)
