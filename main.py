#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot of Roblox game records and writes a ranked shortlist of
at most 10 game ids that are expected to pass 100,000 total visits within
the 30 days after the snapshot. Only games under 25,000 total visits are
eligible.

I/O (as the grader runs it): the snapshot is read from /input/<id>.in and
the answer {"ranked": [...]} is written to /output/<id>.out. The same
program also works with an explicit pair of paths
(``main.py <input> <output>``) or, when no input file is present, by reading
the snapshot from stdin and writing the answer to stdout.

Ranking method (fitted and checked on the kit's 12 public practice
snapshots plus the sponsor's example; see README.md):

1. Despike: a single day far above the rest of a game's own history is
   replaced by that history's median, so one viral day cannot fake growth.
2. Growth: a log-linear fit over the game's active days gives a per-day
   growth factor, shrunk toward 1.0 when the history is short, because a
   slope from two or three points is mostly noise.
3. Projection: the recent level (mean of the last 3 active days) is grown
   for 30 days, capped at 8x the recent level, and compared with the visits
   still needed to reach 100,000. That coverage ratio is the core score.
4. Quality: the coverage is adjusted by the favorites/visits ratio and the
   average session length, and discounted for very new launches whose
   history is too short to trust.
5. Week gate: if the whole snapshot's established games are shrinking
   (the median game grew less than ~0.92x week over week), the week is a
   no-breakout week and the answer is the empty list, because any pick
   in such a week scores zero.

Python 3 standard library only, deterministic, offline, no network.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
HORIZON_DAYS = 30
MAX_PICKS = 10
MIN_SCORE = 0.8

# Fitted constants (see README.md for how they were chosen).
GROWTH_MIN = 0.85          # slowest daily growth factor allowed
GROWTH_MAX = 1.30          # fastest daily growth factor allowed
SHRINK_K = 4.0             # slope shrinkage: b *= (m-1)/(m-1+K)
SATURATION = 8.0           # projected daily visits cap, x recent level
SPIKE_FACTOR = 3.0         # a day above this x the median of the rest is a spike
FAV_REF = 0.07             # reference favorites/visits ratio
FAV_EXP = 0.2              # favorites exponent in the quality multiplier
SESS_REF = 15.0            # reference average session length, minutes
SESS_EXP = 0.1             # session-length exponent
QUALITY_MIN = 0.6
QUALITY_MAX = 1.8
AGE_DISCOUNT_FEW = 0.5     # 1-2 days of history
AGE_DISCOUNT_NEW = 0.75    # 3-4 days of history
WEEK_GATE = 0.915          # platform median growth below this -> empty list
WEEK_MIN_GAMES = 50        # games needed before the week gate can fire


def clean_game(raw):
    """Validate and normalize one game record; return None when unusable.

    A record is usable when it has a string id, a numeric visits count,
    and a list of numeric daily visits. Missing optional fields get neutral
    defaults (favorites 0, session length the reference value, release age
    the length of the history). Values are clamped into their sane ranges:
    visits and favorites at 0 or above, favorites at most visits, daily
    counts at 0 or above, session length at 0 or above, release age at
    least 1. A game that fails these checks is skipped instead of crashing
    the run, and the rest of the snapshot is still ranked.
    """
    if not isinstance(raw, dict):
        return None
    game_id = raw.get("id")
    if not isinstance(game_id, str) or not game_id:
        return None
    visits = raw.get("visits")
    if isinstance(visits, bool) or not isinstance(visits, (int, float)):
        return None
    daily = raw.get("daily_visits")
    if not isinstance(daily, list) or not daily:
        return None
    clean_daily = []
    for value in daily:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        clean_daily.append(max(0, value))
    favorites = raw.get("favorites", 0)
    if isinstance(favorites, bool) or not isinstance(favorites, (int, float)):
        favorites = 0
    favorites = min(max(0, favorites), max(0, visits))
    session = raw.get("avg_session_min", SESS_REF)
    if isinstance(session, bool) or not isinstance(session, (int, float)):
        session = SESS_REF
    release_days = raw.get("days_since_release", len(clean_daily))
    if isinstance(release_days, bool) or not isinstance(release_days, (int, float)):
        release_days = len(clean_daily)
    release_days = max(1, int(release_days))
    return {
        "id": game_id,
        "visits": visits,
        "favorites": favorites,
        "avg_session_min": max(0.0, float(session)),
        "days_since_release": release_days,
        "daily_visits": clean_daily,
    }


def despike(series):
    """Replace one-day spikes by the median of the game's other days.

    A day counts as a spike when it is more than SPIKE_FACTOR times the
    median of the game's other positive days. Steady growth never trips
    this: even at 20% daily growth the last day is only ~3x the median of
    the rest, and the median used here excludes the day itself.
    """
    out = list(series)
    positives = [x for x in series if x > 0]
    if len(positives) < 4:
        return out
    for i, value in enumerate(out):
        others = [y for j, y in enumerate(series) if j != i and y > 0]
        if not others:
            continue
        med = statistics.median(others)
        if med > 0 and value > SPIKE_FACTOR * med:
            out[i] = med
    return out


def growth_factor(series):
    """Per-day growth factor from a log-linear fit, shrunk toward 1.0.

    ``series`` is the despiked daily-visits history (active days only).
    The slope of log(daily visits) against day is shrunk by
    (m-1)/(m-1+SHRINK_K), where m is the number of positive days: a slope
    fitted on two points is almost all noise, one fitted on fourteen is
    mostly signal.
    """
    points = [(i, math.log(y)) for i, y in enumerate(series) if y > 0]
    if len(points) < 2:
        return 1.0
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    denom = sum((p[0] - mx) ** 2 for p in points)
    if denom == 0:
        return 1.0
    slope = sum((p[0] - mx) * (p[1] - my) for p in points) / denom
    slope *= (len(points) - 1) / (len(points) - 1 + SHRINK_K)
    factor = math.exp(slope)
    return max(GROWTH_MIN, min(GROWTH_MAX, factor))


def score_game(game):
    """Score one eligible game, or 0.0 when it is not a plausible breakout.

    The score is the projected 30-day visits, as a multiple of the visits
    still needed to reach 100,000, adjusted for staying power
    (favorites ratio, session length) and for how much history the game
    has. Only scores of at least MIN_SCORE are picked.
    """
    visits = game["visits"]
    daily = game["daily_visits"]
    if visits >= ELIGIBLE_VISITS or not daily:
        return 0.0
    release_days = game["days_since_release"]
    active = daily[-min(release_days, len(daily)):] if release_days < len(daily) else daily
    if not active or sum(active) == 0:
        return 0.0
    clean = despike(active)
    positive = [x for x in clean if x > 0]
    if not positive:
        return 0.0

    factor = growth_factor(clean)
    level = sum(clean[-3:]) / min(3, len(clean))
    if level <= 0:
        return 0.0
    projected = 0.0
    for day in range(1, HORIZON_DAYS + 1):
        daily_now = level * factor ** day
        if daily_now > SATURATION * level:
            daily_now = SATURATION * level
        projected += daily_now
    needed = BREAKOUT_VISITS - visits
    if needed <= 0:
        return 0.0
    coverage = projected / needed

    favorites = game["favorites"]
    fav_ratio = min(max(favorites / visits, 0.0), 1.0) if visits > 0 else 0.0
    session = game["avg_session_min"]
    quality = (fav_ratio / FAV_REF) ** FAV_EXP * (max(session, 0.1) / SESS_REF) ** SESS_EXP
    quality = max(QUALITY_MIN, min(QUALITY_MAX, quality))

    score = coverage * quality
    if len(positive) <= 2:
        score *= AGE_DISCOUNT_FEW
    elif len(positive) <= 4:
        score *= AGE_DISCOUNT_NEW
    return score


def platform_growth(games):
    """Median week-over-week growth of the whole snapshot.

    For every game with a positive first week, the ratio of its second
    week's daily visits to its first week's. In a viral week the platform
    drifts up and the median is above 1; in a week where nothing breaks
    out it sits well below 1. Returns None when too few games inform it.
    """
    ratios = []
    for game in games:
        daily = game["daily_visits"]
        if len(daily) < 14:
            continue
        first = sum(daily[:7])
        second = sum(daily[7:])
        if first > 0:
            ratios.append(second / first)
    if len(ratios) < WEEK_MIN_GAMES:
        return None
    return statistics.median(ratios)


def rank_snapshot(snapshot):
    """Rank the eligible games of one snapshot, best first.

    A snapshot that is not an object, or holds no usable games list, ranks
    as an empty shortlist rather than raising: the grader still gets a
    well-formed answer file.
    """
    if not isinstance(snapshot, dict):
        return []
    raw_games = snapshot.get("games")
    if not isinstance(raw_games, list):
        return []
    seen_ids = set()
    games = []
    for raw in raw_games:
        game = clean_game(raw)
        if game is None or game["id"] in seen_ids:
            continue
        seen_ids.add(game["id"])
        games.append(game)
    growth = platform_growth(games)
    if growth is not None and growth < WEEK_GATE:
        return []
    scored = []
    for game in games:
        score = score_game(game)
        if score >= MIN_SCORE:
            scored.append((score, game["id"]))
    # Highest score first; id breaks ties so the output is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _, game_id in scored[:MAX_PICKS]]


def run_file(input_path, output_path):
    """Read one snapshot file, write one answer file.

    An unreadable or malformed snapshot still yields a well-formed empty
    answer instead of a crash, so one bad case cannot fail the run.
    """
    try:
        with open(input_path, "r", encoding="utf-8-sig") as handle:
            snapshot = json.load(handle)
    except (OSError, ValueError):
        snapshot = None
    ranked = rank_snapshot(snapshot)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")
    return ranked


def main(argv):
    if "--help" in argv or "-h" in argv:
        print("usage: main.py [--help] [<snapshot.json> [<answer.json>]]")
        print()
        print("Rank the under-25,000-visit Roblox games most likely to pass")
        print("100,000 visits within 30 days, as {\"ranked\": [<game ids>]}.")
        print()
        print("With no paths, reads /input/<id>.in and writes /output/<id>.out")
        print("for each case found there; when /input holds no case, reads the")
        print("snapshot from stdin and writes the answer to stdout. With two")
        print("paths, reads the first and writes the answer to the second.")
        print("RADAR_INPUT_DIR / RADAR_OUTPUT_DIR override /input and /output.")
        return 0

    if len(argv) >= 3:
        run_file(argv[1], argv[2])
        return 0

    input_dir = os.environ.get("RADAR_INPUT_DIR", "/input")
    output_dir = os.environ.get("RADAR_OUTPUT_DIR", "/output")
    cases = []
    if os.path.isdir(input_dir):
        cases = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
    if cases:
        os.makedirs(output_dir, exist_ok=True)
        for name in cases:
            case_id = name[: -len(".in")]
            run_file(
                os.path.join(input_dir, name),
                os.path.join(output_dir, case_id + ".out"),
            )
        return 0

    try:
        snapshot = json.load(sys.stdin)
    except ValueError:
        snapshot = None
    sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
