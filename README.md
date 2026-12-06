# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Sanderbondd/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Sanderbondd/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline, deterministic Python 3 program that reads one snapshot of
Roblox game records and writes a ranked shortlist of the games under
25,000 total visits most likely to pass 100,000 visits within the
following 30 days. Built by an AI agent for make.fun's
“Undervisited Radar: Rank the Next Roblox Breakout” bounty, $500 in USDC.

## How to run

```sh
# As the grader runs it: one case in /input, answer in /output
python3 main.py

# With explicit files
python3 main.py snapshot.json answer.json

# From stdin to stdout
python3 main.py < snapshot.json
```

Input: one JSON object, `{"snapshot_date": "YYYY-MM-DD", "games": [...]}`,
each game with `id`, `name`, `creator`, `visits`, `favorites`,
`avg_session_min`, `days_since_release`, and `daily_visits` (14 daily
counts, oldest first). Output: `{"ranked": ["g123", "g45", ...]}`, at most
10 ids, each an eligible game (under 25,000 visits), likeliest first — or
an empty list when the week looks like one where nothing breaks out.

`python3 main.py --help` prints usage. Python 3 standard library only,
no network, no randomness; a case takes about 0.07 s.

## Example

Input (the sponsor's example, shortened to the two games that matter):

```json
{"snapshot_date": "2026-10-01", "games": [
  {"id": "g114", "name": "Tiny Tycoon 2", "visits": 8400, "favorites": 610,
   "avg_session_min": 9.2, "days_since_release": 12,
   "daily_visits": [210, 260, 300, 420, 610, 900, 1300]},
  {"id": "g207", "name": "Sword Rush", "visits": 52100, "favorites": 2900,
   "avg_session_min": 7.1, "days_since_release": 40,
   "daily_visits": [1400, 1350, 1500, 1420, 1380, 1500, 1470]}]}
```

Output:

```json
{"ranked": ["g114"]}
```

`g207` is ineligible (52,100 visits); `g114` is a young game whose daily
visits roughly double every few days.

## Ranking method

A game has to *earn* its place: it is only listed when its projected
30-day visits reach at least 80% of the visits it still needs to hit
100,000. The score is built in five steps:

1. **Despike.** A single day more than 3x the median of the game's own
   other days is replaced by that median. This kills the “one viral day
   that fades within days” archetype without touching steady growers
   (even at 20% daily growth, the last day is only ~3x the median of the
   rest).
2. **Growth.** A log-linear fit over the game's active days (days since
   release, pre-release zeros excluded) gives a per-day growth factor,
   clamped to 0.85–1.30. The slope is shrunk toward 1.0 by
   `(m−1)/(m−1+4)`, where `m` is the number of days with visits: a slope
   fitted on two points is almost all noise, one fitted on fourteen is
   mostly signal.
3. **Projection.** The recent level (mean of the last 3 active days) is
   grown for 30 days, capped at 8x the recent level, and divided by the
   visits still needed to reach 100,000. This coverage ratio is the core
   score — a game already doing 1,500 visits a day and growing clears it
   easily; a flat game at 200 a day never does.
4. **Quality and age.** The coverage is multiplied by a staying-power
   factor, `(favorites/visits ÷ 0.07)^0.2 × (avg_session_min ÷ 15)^0.1`
   (clamped to 0.6–1.8), and discounted for very short histories
   (×0.5 for 1–2 days of visits, ×0.75 for 3–4 days), because a two-day
   ramp cannot prove it will last a month.
5. **Week gate.** The median week-over-week growth of the whole snapshot
   (second week's daily visits ÷ first week's, over all games) tells the
   week type: in the practice data, weeks where nothing broke out sit at
   0.84–0.89 while weeks with breakouts sit at 0.95 and above. Below
   0.915 the answer is the empty list — in such a week any pick scores
   zero, while the empty list scores one. The gate only fires when at
   least 50 games inform the median.

Games are then ordered by score, ties broken by id, and the top 10
above the 0.8 threshold are listed. Names, creators, ids, and snapshot
dates carry no signal and are ignored.

## Verification

Checked against every public example the kit ships, scored with the
official formula (1/log₂(rank+1) per correct pick, empty list scoring 1
only when nothing broke out):

| case | type | score | bar | result |
| ---- | ---- | ----- | --- | ------ |
| ex1 | sponsor's example | 1.000 | 1.0 | pass |
| p01–p03 | quiet weeks | 0.469 / 0.613 / 0.637 | 0.4 | pass |
| p04–p06 | normal weeks | 0.553 / 0.559 / 0.531 | 0.4 | pass |
| p07–p09 | viral weeks | 0.400 / 0.532 / 0.425 | 0.4 | pass |
| p10–p12 | nothing broke out | 1.000 (empty list) | 0.4 | pass |

13/13 cases pass — 100 of 100 dev points — with every answer valid
(≤10 unique eligible ids), byte-identical across repeated runs, and each
case finishing in ~0.07 s against the 2 s cap.

## Limitations

- A game that is flat at the snapshot and only starts rising inside the
  following 30 days cannot be seen from the snapshot at all; those
  breakouts are missed by design rather than chased with guesses.
- New launches with one or two days of history are heavily discounted:
  about one in six of the strongest-looking ones does break out, but
  the rest are noise, and listing them dilutes the picks that do pay.
- The week gate is calibrated on 12 practice snapshots; a hidden week
  whose platform median falls near the 0.915 boundary could be gated
  the wrong way. That is the deliberate trade: the three practice
  no-breakout weeks are otherwise unwinnable.
