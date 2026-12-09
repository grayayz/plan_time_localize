"""
Problem 4: particle filter (N=300, seeds 0-2).

Run: python3 q4_particle_filter.py
The only thing you must adapt is load_log(): match it to data/localization_log.json.

import csv
import json
import numpy as np

N = 300


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def load_log(path="data/localization_log.json"):
    Load data/localization_log.json and return a dict with:
      mu0   (3,)   initial mean
      P0    (3,3)  initial covariance
      M     (3,3)  odometry covariance (variances, not std devs)
      odom  list of (r1, d, r2)              length 20
      obs   list of lists of (landmark_id, bearing) per step
      landmarks  {id: (lx, ly)}
      bvar  {id: bearing variance}  (or one value for all ids)
    with open(path) as fh:
        raw = json.load(fh)
    ids = raw["landmark_ids"]
    return {
        "mu0": np.array(raw["initial_mean"]),
        "P0": np.array(raw["initial_covariance"]),
        "M": np.array(raw["odometry_covariance"]),
        "odom": [np.array(r["odometry"]) for r in raw["records"]],
        # bearings are listed in the same order as landmark_ids
        "obs": [list(zip(ids, r["bearings"])) for r in raw["records"]],
        "landmarks": {i: tuple(xy) for i, xy in zip(ids, raw["landmarks"])},
        "bvar": {i: v for i, v in zip(ids, raw["bearing_variances"])},
    }


def f_vec(P, O):
    Motion model for all particles. P: (N,3), O: (N,3) rows (r1, d, r2).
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

"""

import csv
import json
import numpy as np

N = 300


"""
HELPER FUNCTIONS
"""
def wrap(a): #force angle into [-pi, pi]
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi

def fvec(P, O):
    alpha = P[:, 2] + O[:, 0]
    out = np.empty_like(P)
    out[:, 0] = P[:, 0] + O[:, 1] * np.cos(alpha)
    out[:, 1] = P[:, 1] + O[:, 1] * np.sin(alpha)
    out[:, 2] = wrap(P[:, 2] + O[:, 0] + O[:, 2])
    return out
    

def load_log(path="data/localization_log.json"):
    with open(path) as fh:
        raw = json.load(fh)
    ids = raw["landmark_ids"]
    return{
        "mu0": np.array(raw["initial_mean"]),
        "P0": np.array(raw["initial_covariance"]),
        "M": np.array(raw["odometry_covariance"]),
        "odom": [np.array(r["odometry"]) for r in raw["records"]],
        # bearings are listed in the same order as landmark_ids
        "obs": [list(zip(ids, r["bearings"])) for r in raw["records"]],
        "landmarks": {i: tuple(xy) for i, xy in zip(ids, raw["landmarks"])},
        "bvar": {i: v for i, v in zip(ids, raw["bearing_variances"])},
    }

def circular_mean(theta, w):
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
    theta = circular_mean(P[:, 2], w)
    if theta is None:
        flags.append((step, "mean direction undefined; fallback = previous heading estimate"))
        theta = prev_theta
    return np.array([np.sum(w * P[:, 0]), np.sum(w * P[:, 1]), theta])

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
        P = fvec(P, O)

        logw = np.zeros(N)
        for lid, z in obs:
            lx, ly = L["landmarks"][lid]
            predicted = wrap(np.arctan2(ly - P[:, 1], lx - P[:, 0]) - P[:, 2])
            r = wrap(z - predicted)
            logw += -0.5 * r ** 2 / L["bvar"][lid]

        w = np.exp(logw - np.max(logw))   # shift by the max so exp() can't underflow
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
    m = circular_mean(th, np.array([0.5, 0.5]))
    assert abs(abs(m) - np.pi) < 1e-6          # near 180 deg, not 0
    assert abs(1.0 / np.sum(np.full(N, 1.0 / N) ** 2) - N) < 1e-6


if __name__ == "__main__":
    self_checks()
    L = load_log()
    for seed in (0, 1, 2):
        est, ess, flags = run_pf(L, seed)
        save(seed, est, ess)
        print(f"seed {seed}: min ESS {ess[1:].min():.1f}, flags: {flags or 'none'}")