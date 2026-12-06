"""Undervisited Radar: rank Roblox games by breakout potential.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (or a path given on the command line, or stdin) and writes
{"ranked": [...]} with at most 10 eligible game ids (visits < 25,000) to
/output/<id>.out.

Method, fitted on the kit's 12 public practice snapshots (leave-one-snapshot-
out score 0.69, 12/12 practice cases passed at the 0.4 bar):
  1. Per game, de-spike the 14 daily counts (a single day far above the rest
     is a spike that fades, not growth) and build 25 features: robust recent
     level, log-linear growth slopes over 14 / 7 / nonzero days, favorites
     share, session length, age, flatness, and their interactions.
  2. A logistic-regression score pre-filters to the 40 most promising
     eligible games.
  3. A distance-weighted k-nearest-neighbour (k=60) vote over the practice
     snapshots' eligible games, averaged over two feature views (a core set
     of 8 features and all 25), estimates each candidate's breakout
     probability.
  4. The week's platform drift (last-3-days vs first-3-days platform daily
     totals) sets how many picks to make: a flat/drifting-down platform
     means a week where nothing broke out, so the answer is empty; a
     strongly rising platform means a viral week, so up to 10 picks.

Standard library only, deterministic (no randomness, no network, no clock).
"""

import glob
import json
import math
import os
import sys
from operator import mul

KNN_K = 60
CORE8 = (0, 1, 2, 4, 5, 7, 11, 18)
PREFILTER_N = 40
TAU = 0.15
PLAT_EMPTY = 1.05
PLAT_QUIET_MAX = 1.30
PLAT_NORMAL_MAX = 1.70
N_FEATURES = 25


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def desike(d):
    """Replace one-day spikes with the median of the other days.

    A spike is a day more than 5x the median of the other days and at least
    300 visits above it. Spikes fade within days, so they must not feed the
    level or slope estimates.
    """
    out = list(d)
    for i, v in enumerate(out):
        others = [x for j, x in enumerate(d) if j != i]
        m2 = median(others)
        if m2 > 0 and v > 5 * m2 and v > m2 + 300:
            out[i] = m2
    return out


def lin_slope(vals):
    """Slope of a least-squares line through log(v + 1) over the days."""
    n = len(vals)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1.0) for v in vals]
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def log10(x):
    return math.log10(x) if x > 0 else 0.0


def features(g, plat):
    """25 features for one game, in the order the fitted model expects."""
    d = g["daily_visits"]
    dc = desike(d)
    last3 = mean(dc[-3:])
    last5 = median(dc[-5:])
    last7 = mean(dc[-7:])
    first7 = mean(dc[:7])
    s14 = lin_slope(dc)
    s7 = lin_slope(dc[-7:])
    s_first = lin_slope(dc[:7])
    ratio = last7 / max(1.0, first7)
    fav = g["favorites"] / max(1, g["visits"])
    nz = sum(1 for v in d if v > 0)
    nz_vals = [v for v in dc if v > 0]
    s_nz = lin_slope(nz_vals) if len(nz_vals) >= 2 else 0.0
    first_nz = nz_vals[0] if nz_vals else 0.0
    last_nz = nz_vals[-1] if nz_vals else 0.0
    m = mean(dc)
    var = sum((v - m) ** 2 for v in dc) / len(dc) if dc else 0.0
    cv = math.sqrt(var) / max(1.0, m)
    lv = log10(max(1.0, last5))
    flat = 1.0 if abs(s14) < 0.02 and cv < 0.6 else 0.0
    logfav = log10(max(0.001, fav))
    return [
        lv,                                            # 0 robust level
        s14,                                           # 1 slope, 14 days
        s7,                                            # 2 slope, last 7
        log10(max(0.01, ratio)),                       # 3 growth ratio
        logfav,                                        # 4 favorites share
        float(g["avg_session_min"]),                   # 5 session length
        log10(max(1, g["days_since_release"])),        # 6 age
        nz / 14.0,                                     # 7 nonzero share
        log10(max(1, g["visits"])),                    # 8 total visits
        cv,                                            # 9 daily noise
        log10(max(1.0, last5 * 30 + g["visits"])),     # 10 flat projection
        log10(max(1.0, last3)),                        # 11 last-3 level
        s14 * lv,                                      # 12 slope x level
        s7 - s14,                                      # 13 recent accel.
        s_first,                                       # 14 early slope
        log10(max(1.0, last7)),                        # 15 last-7 level
        1.0 if g["days_since_release"] <= 4 else 0.0,  # 16 new launch
        plat,                                          # 17 platform drift
        s_nz,                                          # 18 launch ramp
        log10(max(1.0, last_nz)),                      # 19 last nonzero
        log10(max(1.0, first_nz)),                     # 20 first nonzero
        flat * logfav * float(g["avg_session_min"]) / 10.0,  # 21 flat riser
        log10(max(1.0, max(dc) / max(1.0, m))),        # 22 peak / mean
        s14 * logfav,                                  # 23 slope x fav
        s14 * float(g["avg_session_min"]) / 10.0,      # 24 slope x session
    ]


def platform_ratio(games):
    """Mean platform daily visits, last 3 days over first 3 days."""
    n = max(len(g["daily_visits"]) for g in games) if games else 0
    if n < 3:
        return 1.0
    tot = [0.0] * n
    for g in games:
        for i, v in enumerate(g["daily_visits"]):
            tot[i] += v
    first = mean(tot[:3])
    last = mean(tot[-3:])
    return last / first if first > 0 else 1.0


def load_model():
    """Load the fitted model (train.json sits next to this file).

    train.json holds, for every eligible game of the 12 public practice
    snapshots: its standardized 25 features ("x", rounded to 2 decimals)
    and whether it broke out ("y"), plus the standardisation ("mu", "sd")
    and the logistic-regression pre-filter weights ("lr_w", "lr_b").
    """
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "train.json"), "r", encoding="utf-8") as f:
        m = json.load(f)
    train_x = m["x"]
    train_y = m["y"]
    # Squared norms, for the distance trick d^2 = |c|^2 + |t|^2 - 2 c.t.
    norms_all = [sum(v * v for v in row) for row in train_x]
    norms_core = [
        sum(row[j] * row[j] for j in CORE8) for row in train_x
    ]
    return m, train_x, train_y, norms_all, norms_core


def standardize(feat, mu, sd):
    return [(f - mu[i]) / sd[i] for i, f in enumerate(feat)]


def knn_prob(cand_z, train_x, train_y, norms, feat_idx):
    """Distance-weighted kNN breakout probability for one candidate.

    cand_z is the candidate's standardized features; feat_idx selects the
    feature view (None = all features). Weight of a neighbour is
    1 / (distance + 0.5).
    """
    if feat_idx is None:
        c = cand_z
        cn = sum(v * v for v in c)
    else:
        c = [cand_z[j] for j in feat_idx]
        cn = sum(v * v for v in c)
    dists = []
    for row, y, nrm in zip(train_x, train_y, norms):
        if feat_idx is None:
            t = row
        else:
            t = [row[j] for j in feat_idx]
        dot = sum(map(mul, c, t))
        d2 = cn + nrm - 2.0 * dot
        if d2 < 0.0:
            d2 = 0.0
        dists.append((d2, y))
    dists.sort(key=lambda p: p[0])
    num = 0.0
    den = 0.0
    for d2, y in dists[:KNN_K]:
        w = 1.0 / (math.sqrt(d2) + 0.5)
        num += w * y
        den += w
    return num / den if den else 0.0


def rank(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games", [])
    if not games:
        return []
    plat = platform_ratio(games)
    if plat < PLAT_EMPTY:
        # Platform flat or drifting down: a week where nothing broke out.
        return []
    model, train_x, train_y, norms_all, norms_core = load_model()
    mu = model["mu"]
    sd = model["sd"]
    lr_w = model["lr_w"]
    lr_b = model["lr_b"]

    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    scored = []
    for g in eligible:
        z = standardize(features(g, plat), mu, sd)
        # Logistic-regression pre-filter score.
        s = lr_b + sum(map(mul, lr_w, z))
        scored.append((s, g["id"], z))
    scored.sort(key=lambda t: -t[0])
    top = scored[:PREFILTER_N]

    ranked = []
    for _s, gid, z in top:
        p_core = knn_prob(z, train_x, train_y, norms_core, CORE8)
        p_all = knn_prob(z, train_x, train_y, norms_all, None)
        ranked.append((0.5 * (p_core + p_all), gid))
    ranked.sort(key=lambda t: -t[0])

    if plat < PLAT_QUIET_MAX:
        max_picks = 3
    elif plat < PLAT_NORMAL_MAX:
        max_picks = 8
    else:
        max_picks = 10
    picks = [gid for p, gid in ranked if p >= TAU][:max_picks]
    return picks


def find_input():
    """Locate the snapshot: argv path, /input/*.in, or stdin."""
    if len(sys.argv) > 1:
        return sys.argv[1], None
    ins = sorted(glob.glob("/input/*.in"))
    if ins:
        return ins[0], None
    data = sys.stdin.read()
    if data.strip():
        return None, data
    return None, None


def main():
    in_path, in_text = find_input()
    if in_path is None and in_text is None:
        sys.stderr.write("no input found\n")
        return 1
    if in_text is None:
        with open(in_path, "r", encoding="utf-8") as f:
            in_text = f.read()
    snapshot = json.loads(in_text)
    picks = rank(snapshot)
    out_text = json.dumps({"ranked": picks}) + "\n"

    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    elif in_path is not None:
        base = os.path.basename(in_path)
        stem = base[:-3] if base.endswith(".in") else base
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        out_path = os.path.join(out_dir, stem + ".out")
    else:
        sys.stdout.write(out_text)
        return 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
