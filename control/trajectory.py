import numpy as np

from kinematics.forward_kinematics import (
    within_joint_limits
)


def generate_trajectory(
    q_start,
    q_end,
    duration=3.0,
    dt=0.02,
    max_velocity_deg=45.0
):
    q_start = np.asarray(q_start, dtype=float)
    q_end = np.asarray(q_end, dtype=float)

    if not within_joint_limits(q_start):
        raise ValueError("Invalid starting configuration")

    if not within_joint_limits(q_end):
        raise ValueError("Invalid ending configuration")

    delta = q_end - q_start
    max_velocity = np.radians(max_velocity_deg)

    minimum_time = (
        1.875 * np.max(np.abs(delta))
        / max_velocity
    )

    duration = max(duration, minimum_time, dt)

    steps = int(np.ceil(duration / dt))
    duration = steps * dt

    t = np.linspace(0, duration, steps + 1)
    s = t / duration

    h = 10*s**3 - 15*s**4 + 6*s**5

    dh = (
        30*s**2 - 60*s**3 + 30*s**4
    ) / duration

    ddh = (
        60*s - 180*s**2 + 120*s**3
    ) / duration**2

    q = q_start + h[:, None] * delta
    dq = dh[:, None] * delta
    ddq = ddh[:, None] * delta

    return {
        "time": t,
        "position": q,
        "velocity": dq,
        "acceleration": ddq,
        "duration": duration
    }