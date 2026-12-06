# Undervisited Radar

[![make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` (Python 3.13, standard library only) reads one snapshot of game
records and writes a ranked list of at most 10 eligible game ids (under
25,000 total visits) expected to pass 100,000 visits within the following
30 days, likeliest first. With two arguments it reads `argv[1]` and writes
`argv[2]`; otherwise it answers each `/input/<id>.in` at `/output/<id>.out`,
falling back to stdin/stdout. Output is `{"ranked": [...]}` and is
deterministic.

## Approach

A small ensemble of L2-regularized logistic regressions, fitted on the 12
public practice snapshots from the competition kit (2,325 eligible games,
68 breakouts), estimates each eligible game's breakout probability from:

- **Robust recent level** — median of the last 3 days and mean of the last
  7, with daily counts capped at 4× the game's median day so a one-day
  spike cannot masquerade as a level.
- **Sustained growth** — log-linear slope over 14 days and over the last 7,
  fit quality (R²), week-over-week ratio, and slope excluding the last
  day, separating steady growers from spike-and-decay and fading launches.
- **Spike shape** — largest recent day versus the earlier median, decline
  from the peak, and days since the peak.
- **Staying power** — favorites share (shrunk toward a prior for small
  games) and average session length, including interactions of quality
  with growth and with level.
- **Age and launch status** — launches (age ≤ 4 days) get their own level,
  quality, slope and decline terms.
- **Momentum versus the bar** — a 30-day projection of the capped level
  under the fitted growth rate (decaying 8% per day) relative to the
  visits still needed to reach 100,000.
- **Platform drift** — the median week-over-week log ratio of established
  games (25,000+ visits, 30+ days old), entered directly and interacted
  with growth, launch status and level. A viral week lifts every game; a
  dead week sinks them.

The list length maximizes the expected contest score under the estimated
probabilities (independent Bernoulli outcomes, exact expectation over the
total breakout count for each length 0–10), so weak snapshots return a
short or empty list and viral weeks return a full one. A snapshot whose
established games drift down faster than any quiet practice week returns
an empty list outright.

Leave-one-snapshot-out validation on the practice set (each snapshot scored
by a model fitted on the other eleven) gave a mean score of 0.74 across the
12 snapshots, with empty lists on all three no-breakout weeks.

## License

MIT — see `LICENSE`.
