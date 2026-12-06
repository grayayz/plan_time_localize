"""Problem 2: forward/backward speed passes along a fixed straight joint-space segment.

Run: python3 q2_speed_profile.py
Check the TODOs against data/speed_limits.json and the starter README.
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

"""
LOAD data/speed_limits.json
CONFIRM THE SEGMENTS WITH edge_free
BUILD KNOTS EVERY 0.05 RAD. 51 KNOTS, s=0 to s=2.5
"""

with open("data/speed_limits.json") as fh:
    DATA = json.load(fh)

QA = np.array(DATA["q_start_rad"])
QB = np.array(DATA["q_goal_rad"])
L = float(np.linalg.norm(QB - QA))
A_PLUS = DATA["accel_rad_s2"]
BRAKES = (DATA["brake_rad_s2"], DATA["comparison_brake_rad_s2"])


def build_knots():
    return np.array(DATA["s_rad"])


def knot_caps(s):
    interval_caps = np.array(DATA["interval_caps_rad_s"])
    cap = np.zeros(len(s))  # makes an array of zeros (51 values in the array)
    cap[1:50] = np.minimum(interval_caps[:-1], interval_caps[1:])  # lower cap of the two adjacent intervals
    # cap[0] and cap[50] stay 0 (rest at the endpoints)
    return cap


"""
FORWARD PASS:w[i+1] = min(wbar[i+1], w[i] + 2*a_plus*ds), starting with w₀ = 0.
"""


def forward_only(s, wbar):
    w = np.zeros(len(s))  # w[i] == (v[i])^2
    for i in range(len(s) - 1):
        ds = s[i + 1] - s[i]
        w[i + 1] = min(wbar[i + 1], w[i] + 2 * A_PLUS * ds)
    return w


def forward_backward(s, wbar, b):
    w = forward_only(s, wbar)
    for i in range(len(s) - 2, -1, -1):
        ds = s[i + 1] - s[i]
        w[i] = min(w[i], w[i + 1] + 2 * b * ds)
    return w


"""
Then v = √w, a = (wᵢ₊₁ − wᵢ)/(2Δs), Δt = 2Δs/(vᵢ + vᵢ₊₁), and t accumulates. Flag any interval where both endpoint speeds are 0 instead of dividing by zero.

"""
def timing(s, w):
    v = np.sqrt(w)
    a = np.full(len(s) - 1, np.nan)
    dt = np.full(len(s) - 1, np.nan)
    flags = []
    for i in range(len(s) - 1):
        ds = s[i + 1] - s[i]
        a[i] = (w[i + 1] - w[i]) / (2 * ds)
        if v[i] + v[i + 1] <= 1e-12:
            flags.append(i)
        else:
            dt[i] = (2 * ds) / (v[i] + v[i + 1])
    t = np.concatenate([[0.0], np.nancumsum(dt)])
    return v, a, dt, t, flags


""" 
use q(s) = qA + (s/L)(qB − qA).
"""
def poses(s):
    q = np.zeros((len(s), 2))
    for i in range(len(s)):
        q[i] = QA + (s[i] / L) * (QB - QA)
    return q


"""
need validation checks of start point pose, end point pose,
rest speeds, positive interval times, speed caps, signed acceleration bounds [-b, a]
"""
def validation_checks(s, t, v, a, dt, cap, b, flags):
    q = poses(s)
    checks = {
        "start point ok": np.allclose(q[0], QA),
        "end point ok": np.allclose(q[50], QB),
        "rest at ends": v[0] == 0 and v[50] == 0,
        "positive intervals": bool(np.all(dt > 0)),
        "speed under the cap": bool(np.all(v <= cap + 1e-9)),
        "within acceleration bounds": bool(np.all(a >= -b - 1e-9) and np.all(a <= A_PLUS + 1e-9)),
    }
    return checks

"""
Report where the first braking interval starts before the slow zone and the total travel time for each case.
"""
def first_brake(s, a):
    for i in range(len(a)):
        if a[i] < -1e-9:
            return i, s[i]
    return None, None

"""
Write one CSV per braking case with columns 
s, t, v, q1, q2, a (blank on the last row),
"""
def write_csv(path, s, t, v, a):
    q = poses(s)
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        # s, t, v, q1, q2, a
        wr.writerow(["s", "t", "v", "q1", "q2", "a"])
        for i in range(len(s)):
            ai = "" if i == len(s) - 1 else f"{a[i]:.6f}"
            wr.writerow([f"{s[i]:.4f}", f"{t[i]:.6f}", f"{v[i]:.6f}",
                         f"{q[i, 0]:.6f}", f"{q[i, 1]:.6f}", ai])

def main():
    # TODO: confirm the segment with edge_free(ArmScene("A"), QA, QB)
    s = build_knots()
    cap = knot_caps(s)
    wbar = cap ** 2

    # forward-only profile (for the plot and the braking-limit explanation)
    w_fwd = forward_only(s, wbar)
    v_fwd, _, _, _, _ = timing(s, w_fwd)

    # final profiles for both braking limits
    results = {}
    for b in BRAKES:
        w = forward_backward(s, wbar, b)
        v, a, dt, t, flags = timing(s, w)
        write_csv(f"q2_profile_b{b:.2f}.csv", s, t, v, a)
        results[b] = (v, t)
        print(f"b={b}: total time {t[-1]:.3f} s, "
              f"first braking before slow zone at s={first_brake(s, a)[1]}")
        print("  checks:", validation_checks(s, t, v, a, dt, cap, b, flags))

    # plot 1: speed vs distance
    plt.figure(figsize=(7, 4))
    plt.plot(s, cap, "k--", label="cap")
    plt.plot(s, v_fwd, ":", label="forward only")
    for b, (v, t) in results.items():
        plt.plot(s, v, label=f"b={b}")
    plt.xlabel("s (rad)"); plt.ylabel("v (rad/s)"); plt.legend()
    plt.tight_layout(); plt.savefig("q2_speed_vs_s.png", dpi=200)

    # plot 2: joint angles vs time
    q = poses(s)
    plt.figure(figsize=(7, 4))
    for b, (v, t) in results.items():
        plt.plot(t, q[:, 0], label=f"q1, b={b}")
        plt.plot(t, q[:, 1], "--", label=f"q2, b={b}")
    plt.xlabel("t (s)"); plt.ylabel("angle (rad)"); plt.legend()
    plt.tight_layout(); plt.savefig("q2_joints_vs_t.png", dpi=200)


if __name__ == "__main__":
    main()