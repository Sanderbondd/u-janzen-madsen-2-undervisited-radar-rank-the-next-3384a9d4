# Undervisited Radar: Rank the Next Roblox Breakout

A program that reads one snapshot of Roblox game records and writes a ranked
shortlist (at most 10) of the eligible games (under 25,000 total visits) most
likely to pass 100,000 visits within the 30 days after the snapshot.

## Files

- `main.py` — the entry, Python 3 standard library only. Reads
  `/input/<id>.in` (or a path on the command line, or stdin) and writes
  `{"ranked": [...]}` to `/output/<id>.out` (or a second command-line path,
  or stdout).
- `train.json` — the fitted model data: for every eligible game of the kit's
  12 public practice snapshots, its standardized 25 features and whether it
  broke out, plus the standardisation constants and the logistic-regression
  pre-filter weights. Plain-text JSON, no code. It contains only the kit's
  public practice data — no hidden snapshots, no outside data.
- `LICENSE` — MIT.

## Method

1. **De-spike.** A single day far above the rest of a game's 14 daily counts
   is a spike that fades within days, not growth, so spike days are replaced
   by the median of the other days before any level or slope is computed.
2. **Features.** 25 per game: robust recent level (median of the last 5
   de-spiked days), log-linear growth slopes over 14 days, the last 7 days
   and the nonzero days only, favorites share, average session length, age,
   flatness, and interactions (slope x level, slope x favorites, a
   flat-but-high-favorites "late riser" term, and a new-launch ramp).
3. **Pre-filter.** A logistic-regression score keeps the 40 most promising
   eligible games.
4. **k-nearest neighbours.** A distance-weighted kNN vote (k=60) over the
   practice snapshots' eligible games estimates each candidate's breakout
   probability, averaged over two feature views (a core set of 8 features
   and all 25).
5. **Week type.** The platform's drift (mean daily visits of the last 3 days
   over the first 3 days, across all games) sets how many picks to make: a
   flat or drifting-down platform means a week where nothing broke out, so
   the answer is the empty list; a strongly rising platform means a viral
   week, so up to 10 picks. Quiet weeks get at most 3 picks, normal weeks
   at most 8. Only candidates with probability at least 0.15 are picked.

The program is deterministic (no randomness, no network, no clock) and runs
in well under the 2-second cap per case.

## Verification (kit checker, all 13 public examples)

| case | score | bar | result |
|------|-------|-----|--------|
| ex1  | 1.000 | 1.0 | pass |
| p01  | 0.613 | 0.4 | pass |
| p02  | 0.765 | 0.4 | pass |
| p03  | 0.765 | 0.4 | pass |
| p04  | 0.854 | 0.4 | pass |
| p05  | 0.832 | 0.4 | pass |
| p06  | 0.709 | 0.4 | pass |
| p07  | 0.662 | 0.4 | pass |
| p08  | 0.797 | 0.4 | pass |
| p09  | 0.863 | 0.4 | pass |
| p10  | 1.000 | 0.4 | pass (empty list) |
| p11  | 1.000 | 0.4 | pass (empty list) |
| p12  | 1.000 | 0.4 | pass (empty list) |

**100/100 dev points.** Leave-one-snapshot-out cross-validation of the same
method (model fitted without the held-out week) scored 0.69 on average with
12/12 practice cases passing at the 0.4 bar. Runtime 0.05–0.58 s per case.

## Run locally

```sh
python3 main.py <snapshot.in> <answer.out>
```
