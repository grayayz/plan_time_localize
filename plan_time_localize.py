"""
Build order

Load data/speed_limits.json, confirm the segment with edge_free, and build knots every 0.05 rad (51 knots, s = 0 to 2.5).
Build the cap array. Nominal is 0.70 rad/s and the slow zone (1.15 ≤ s ≤ 1.45) is 0.25. At interior knots take the min of the two adjacent intervals' caps, so the knots at the zone edges get 0.25. Endpoints are 0. Square them to get w̄ᵢ.
Forward pass: w[i+1] = min(wbar[i+1], w[i] + 2*a_plus*ds), starting with w₀ = 0.
Backward pass: from the last knot (already fixed) toward the start, w[i] = min(w[i], w[i+1] + 2*b*ds).
Then v = √w, a = (wᵢ₊₁ − wᵢ)/(2Δs), Δt = 2Δs/(vᵢ + vᵢ₊₁), and t accumulates. Flag any interval where both endpoint speeds are 0 instead of dividing by zero.
Write one CSV per braking case with columns s, t, v, q1, q2, a (blank on the last row), using q(s) = qA + (s/L)(qB − qA).

Checks to code

Endpoint poses match qA and qB, and endpoint speeds are 0.
All Δt > 0 and v ≤ cap everywhere.
Signed acceleration lies in [−b, a₊]. Braking is negative acceleration, so don't flip the sign.
A test on a short interval with equal speeds v should give Δt = Δs/v.
"""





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




"""Problem 4: particle filter (N=300, seeds 0-2).

Run: python3 q4_particle_filter.py
The only thing you must adapt is load_log(): match it to data/localization_log.json.
"""
import csv
import json
import numpy as np

N = 300


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def load_log(path="data/localization_log.json"):
    """TODO: adapt keys to the real file. Return a dict with:
      mu0   (3,)   initial mean
      P0    (3,3)  initial covariance
      M     (3,3)  odometry covariance (variances, not std devs)
      odom  list of (r1, d, r2)              length 20
      obs   list of lists of (landmark_id, bearing) per step
      landmarks  {id: (lx, ly)}
      bvar  {id: bearing variance}  (or one value for all ids)
    """
    with open(path) as fh:
        raw = json.load(fh)
    raise NotImplementedError(f"map these keys: {list(raw.keys())}")


def f_vec(P, O):
    """Motion model for all particles. P: (N,3), O: (N,3) rows (r1, d, r2)."""
    alpha = P[:, 2] + O[:, 0]
    out = np.empty_like(P)
    out[:, 0] = P[:, 0] + O[:, 1] * np.cos(alpha)
    out[:, 1] = P[:, 1] + O[:, 1] * np.sin(alpha)
    out[:, 2] = wrap(P[:, 2] + O[:, 0] + O[:, 2])
    return out


def circ_mean(theta, w):
    S, C = np.sum(w * np.sin(theta)), np.sum(w * np.cos(theta))
    if np.hypot(S, C) < 1e-12:
        return None
    return float(np.arctan2(S, C))


def systematic_resample(w, rng):
    n = len(w)
    u0 = rng.uniform(0.0, 1.0 / n)
    pos = u0 + np.arange(n) / n
    c = np.cumsum(w)
    c[-1] = 1.0                              # guard against round-off
    idx = np.searchsorted(c, pos, side="left")   # first index with c >= pos
    return np.minimum(idx, n - 1)


def estimate(P, w, prev_theta, flags, step):
    th = circ_mean(P[:, 2], w)
    if th is None:
        flags.append((step, "mean direction undefined; fallback = previous heading estimate"))
        th = prev_theta
    return np.array([np.sum(w * P[:, 0]), np.sum(w * P[:, 1]), th])


def run_pf(L, seed):
    rng = np.random.default_rng(seed)
    P = rng.multivariate_normal(L["mu0"], L["P0"], size=N)
    P[:, 2] = wrap(P[:, 2])
    flags = []
    w = np.full(N, 1.0 / N)
    est = [estimate(P, w, L["mu0"][2], flags, 0)]
    ess = [float(N)]

    for k, (o, obs) in enumerate(zip(L["odom"], L["obs"]), start=1):
        O = rng.multivariate_normal(o, L["M"], size=N)   # per-particle odometry noise
        P = f_vec(P, O)

        logw = np.zeros(N)
        for lid, z in obs:
            lx, ly = L["landmarks"][lid]
            dx, dy = lx - P[:, 0], ly - P[:, 1]
            if np.any((np.abs(dx) < 1e-12) & (np.abs(dy) < 1e-12)):
                flags.append((k, f"bearing undefined: particle at landmark {lid}"))
            var = L["bvar"][lid] if isinstance(L["bvar"], dict) else L["bvar"]
            r = wrap(z - wrap(np.arctan2(dy, dx) - P[:, 2]))
            logw += -0.5 * r ** 2 / var - 0.5 * np.log(2 * np.pi * var)

        if not np.all(np.isfinite(logw)) or np.all(logw == -np.inf):
            flags.append((k, "non-finite log weights"))
        m = np.max(logw)
        w = np.exp(logw - m)
        tot = w.sum()
        if not np.isfinite(tot) or tot <= 0:
            flags.append((k, "normalization failed"))
            w = np.full(N, 1.0 / N)          # flagged; no truth used
        else:
            w /= tot

        ess.append(float(1.0 / np.sum(w ** 2)))          # before resampling
        est.append(estimate(P, w, est[-1][2], flags, k))  # weighted estimate before resample

        idx = systematic_resample(w, rng)
        P = P[idx]
        w = np.full(N, 1.0 / N)

    return np.array(est), np.array(ess), flags


def save(seed, est, ess):
    with open(f"pf_seed{seed}.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["step", "x", "y", "theta", "ess"])
        for k, (e, s) in enumerate(zip(est, ess)):
            wr.writerow([k, *[f"{v:.6f}" for v in e], f"{s:.3f}"])


def self_checks():
    assert abs(wrap(np.deg2rad(-179) - np.deg2rad(179)) - np.deg2rad(2)) < 1e-9
    th = np.deg2rad([179, -179])
    m = circ_mean(th, np.array([0.5, 0.5]))
    assert abs(abs(m) - np.pi) < 1e-6          # near 180 deg, not 0
    assert abs(1.0 / np.sum(np.full(N, 1.0 / N) ** 2) - N) < 1e-6


if __name__ == "__main__":
    self_checks()
    L = load_log()
    for seed in (0, 1, 2):
        est, ess, flags = run_pf(L, seed)
        save(seed, est, ess)
        print(f"seed {seed}: min ESS {ess[1:].min():.1f}, flags: {flags or 'none'}")