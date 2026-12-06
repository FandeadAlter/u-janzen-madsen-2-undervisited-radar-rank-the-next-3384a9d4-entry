#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON) and writes a ranked list of at most 10 eligible
game ids (visits < 25,000) expected to pass 100,000 visits within 30 days.

Method
------
A small ensemble of L2-regularized logistic regressions, fitted on the 12
public practice snapshots shipped in the competition kit (2,325 eligible
games, 68 breakouts), estimates each eligible game's breakout probability.
Features describe:

* robust recent level (median of last 3 days, mean of last 7) with daily
  counts capped at 4x the game's median day, so a one-day spike cannot
  masquerade as a level;
* sustained growth: log-linear slope over 14 days and over the last 7,
  fit quality (R^2), week-over-week ratio, and slope excluding the last
  day, so steady growers separate from spike-and-decay and fading launches;
* spike shape: largest recent day versus the earlier median, decline from
  the peak, and days since the peak;
* staying power, noisily shown by favorites share (shrunk toward a prior
  for small games) and average session length, including interactions of
  quality with growth and with level;
* age and launch status (age <= 4 days), with launch-specific level,
  quality, slope and decline terms, because a new launch's trajectory
  means something different from an older game's;
* a 30-day projection of the capped level under the fitted growth rate
  (growth decaying 8% per day) relative to the visits still needed to
  reach 100,000;
* platform drift: the median week-over-week log ratio of established
  games (25,000+ visits, 30+ days old). A viral week lifts every game, a
  dead week sinks them; drift enters directly and interacted with growth,
  launch status and level.

List length is chosen to maximize the expected score under the contest's
scoring rule, treating the estimated probabilities as independent
Bernoulli outcomes: for each candidate length k (0..10) the exact expected
score is computed from the distribution of the total breakout count, and
the best k wins. This returns an empty list when nothing looks likely
(the no-breakout weeks) and a full list in viral weeks. As a guard, a
snapshot whose established games are drifting down faster than any quiet
practice week (median log ratio below -0.105; quiet weeks were >= -0.079,
no-breakout weeks <= -0.141) also returns an empty list.

I/O: with two arguments, reads argv[1] and writes argv[2]. Otherwise, if
/input holds .in files, each is answered at /output/<id>.out (the grader's
layout). Otherwise reads stdin and writes stdout. Deterministic: no
randomness, ties broken by game id.
"""

import json
import math
import os
import statistics
import sys

# Ensemble of logistic regressions fitted on the public practice snapshots.
# Each model: weights (intercept first), feature means, feature std devs.
MODELS = [
    (
        [
        -7.414932, -0.173148, 1.690736, 0.359485, -0.414501, -0.574332,
        0.117440, 0.584949, 0.943772, 0.286064, 0.061540, -0.297183,
        0.257084, 0.777972, -0.426237, 1.777230, -0.031698, 0.837326,
        0.385718, 0.881924, -0.113414, 0.742825, 0.327774, 0.419129,
        -0.179742, -0.080098, -0.029062, 0.331273, -0.123747, -0.620578,
        0.024500, -0.598392, 0.005281, -0.322057, -0.708332, 0.374777,
        0.398462, 0.008626, 0.250050, -0.363684,
        ],
        [
        4.539455, 4.546033, 0.111681, 0.109888, 0.391233, 0.471182,
        0.519508, 2.459892, 3.572775, 0.127312, 0.609311, 0.065165,
        0.307243, 0.407870, -0.525684, 0.246005, -0.002571, -3.348233,
        4.920590, 0.267957, 0.122139, 0.780399, 5.228774, 1.369852,
        -0.010305, 0.164387, -0.004978, -0.017311, 0.320000, -1.080039,
        0.003419, -0.018858, 3.388038, 2.248848, 1.153972, 0.852258,
        0.178368, 0.841231, 0.038746,
        ],
        [
        1.628838, 1.431166, 0.807815, 1.101419, 0.336583, 0.793377,
        0.241523, 0.620091, 1.581743, 0.333322, 1.810232, 0.182622,
        0.835262, 0.698884, 0.628855, 0.255202, 0.650581, 1.239427,
        1.592108, 0.442895, 0.880225, 0.673170, 1.650214, 0.850667,
        0.633136, 0.558550, 0.222741, 3.146884, 0.466476, 1.998624,
        0.387790, 0.087101, 1.565445, 1.176069, 1.547778, 0.287697,
        0.339491, 1.441704, 0.264076,
        ],
    ),
    (
        [
        -7.056967, -0.179182, 1.218351, 0.256249, -0.311815, -0.347422,
        0.120567, 0.344832, 0.631886, 0.058097, 0.135650, -0.392765,
        0.254942, 0.652879, -0.359432, 1.416738, 0.018558, 0.645963,
        0.445666, 0.756485, -0.132154, 0.571461, 0.216394, 0.444211,
        -0.054705, -0.003783, -0.025396, 0.309397, 0.001122, -0.435677,
        0.063558, -0.523051, -0.059121, -0.207074, -0.379488, 0.396394,
        0.247453, 0.071446, 0.346698, -0.319504,
        ],
        [
        4.539455, 4.546033, 0.111681, 0.109888, 0.391233, 0.471182,
        0.519508, 2.459892, 3.572775, 0.127312, 0.609311, 0.065165,
        0.307243, 0.407870, -0.525684, 0.246005, -0.002571, -3.348233,
        4.920590, 0.267957, 0.122139, 0.780399, 5.228774, 1.369852,
        -0.010305, 0.164387, -0.004978, -0.017311, 0.320000, -1.080039,
        0.003419, -0.018858, 3.388038, 2.248848, 1.153972, 0.852258,
        0.178368, 0.841231, 0.038746,
        ],
        [
        1.628838, 1.431166, 0.807815, 1.101419, 0.336583, 0.793377,
        0.241523, 0.620091, 1.581743, 0.333322, 1.810232, 0.182622,
        0.835262, 0.698884, 0.628855, 0.255202, 0.650581, 1.239427,
        1.592108, 0.442895, 0.880225, 0.673170, 1.650214, 0.850667,
        0.633136, 0.558550, 0.222741, 3.146884, 0.466476, 1.998624,
        0.387790, 0.087101, 1.565445, 1.176069, 1.547778, 0.287697,
        0.339491, 1.441704, 0.264076,
        ],
    ),
    (
        [
        -6.841696, -0.177005, 1.018426, 0.222839, -0.253265, -0.233724,
        0.128607, 0.248260, 0.503871, -0.031632, 0.157553, -0.409836,
        0.250002, 0.573619, -0.321379, 1.216530, 0.041941, 0.547766,
        0.448807, 0.685608, -0.139674, 0.485947, 0.141614, 0.432754,
        -0.011488, 0.023461, -0.017702, 0.297631, 0.058105, -0.360149,
        0.079293, -0.481765, -0.078926, -0.159608, -0.225843, 0.397965,
        0.169125, 0.102627, 0.361957, -0.295815,
        ],
        [
        4.539455, 4.546033, 0.111681, 0.109888, 0.391233, 0.471182,
        0.519508, 2.459892, 3.572775, 0.127312, 0.609311, 0.065165,
        0.307243, 0.407870, -0.525684, 0.246005, -0.002571, -3.348233,
        4.920590, 0.267957, 0.122139, 0.780399, 5.228774, 1.369852,
        -0.010305, 0.164387, -0.004978, -0.017311, 0.320000, -1.080039,
        0.003419, -0.018858, 3.388038, 2.248848, 1.153972, 0.852258,
        0.178368, 0.841231, 0.038746,
        ],
        [
        1.628838, 1.431166, 0.807815, 1.101419, 0.336583, 0.793377,
        0.241523, 0.620091, 1.581743, 0.333322, 1.810232, 0.182622,
        0.835262, 0.698884, 0.628855, 0.255202, 0.650581, 1.239427,
        1.592108, 0.442895, 0.880225, 0.673170, 1.650214, 0.850667,
        0.633136, 0.558550, 0.222741, 3.146884, 0.466476, 1.998624,
        0.387790, 0.087101, 1.565445, 1.176069, 1.547778, 0.287697,
        0.339491, 1.441704, 0.264076,
        ],
    ),
    (
        [
        -6.548911, -0.166189, 0.819817, 0.196037, -0.187346, -0.116592,
        0.143121, 0.166025, 0.384800, -0.103193, 0.166889, -0.399671,
        0.237862, 0.475610, -0.273314, 0.988274, 0.061757, 0.441605,
        0.430268, 0.599640, -0.140975, 0.393656, 0.048810, 0.402953,
        0.023833, 0.039596, -0.000971, 0.283292, 0.111554, -0.290081,
        0.092717, -0.429685, -0.086925, -0.111693, -0.078227, 0.389182,
        0.089135, 0.133197, 0.350523, -0.266272,
        ],
        [
        4.539455, 4.546033, 0.111681, 0.109888, 0.391233, 0.471182,
        0.519508, 2.459892, 3.572775, 0.127312, 0.609311, 0.065165,
        0.307243, 0.407870, -0.525684, 0.246005, -0.002571, -3.348233,
        4.920590, 0.267957, 0.122139, 0.780399, 5.228774, 1.369852,
        -0.010305, 0.164387, -0.004978, -0.017311, 0.320000, -1.080039,
        0.003419, -0.018858, 3.388038, 2.248848, 1.153972, 0.852258,
        0.178368, 0.841231, 0.038746,
        ],
        [
        1.628838, 1.431166, 0.807815, 1.101419, 0.336583, 0.793377,
        0.241523, 0.620091, 1.581743, 0.333322, 1.810232, 0.182622,
        0.835262, 0.698884, 0.628855, 0.255202, 0.650581, 1.239427,
        1.592108, 0.442895, 0.880225, 0.673170, 1.650214, 0.850667,
        0.633136, 0.558550, 0.222741, 3.146884, 0.466476, 1.998624,
        0.387790, 0.087101, 1.565445, 1.176069, 1.547778, 0.287697,
        0.339491, 1.441704, 0.264076,
        ],
    ),
    (
        [
        -6.252442, -0.147787, 0.672878, 0.178040, -0.136233, -0.037355,
        0.154950, 0.121405, 0.304606, -0.136934, 0.161382, -0.367117,
        0.220429, 0.391960, -0.227712, 0.806494, 0.070075, 0.362155,
        0.398800, 0.522975, -0.133326, 0.321937, -0.023586, 0.365368,
        0.045397, 0.040700, 0.020122, 0.269509, 0.142892, -0.243105,
        0.099544, -0.381136, -0.080211, -0.074514, 0.013672, 0.369942,
        0.035557, 0.151587, 0.321337, -0.238207,
        ],
        [
        4.539455, 4.546033, 0.111681, 0.109888, 0.391233, 0.471182,
        0.519508, 2.459892, 3.572775, 0.127312, 0.609311, 0.065165,
        0.307243, 0.407870, -0.525684, 0.246005, -0.002571, -3.348233,
        4.920590, 0.267957, 0.122139, 0.780399, 5.228774, 1.369852,
        -0.010305, 0.164387, -0.004978, -0.017311, 0.320000, -1.080039,
        0.003419, -0.018858, 3.388038, 2.248848, 1.153972, 0.852258,
        0.178368, 0.841231, 0.038746,
        ],
        [
        1.628838, 1.431166, 0.807815, 1.101419, 0.336583, 0.793377,
        0.241523, 0.620091, 1.581743, 0.333322, 1.810232, 0.182622,
        0.835262, 0.698884, 0.628855, 0.255202, 0.650581, 1.239427,
        1.592108, 0.442895, 0.880225, 0.673170, 1.650214, 0.850667,
        0.633136, 0.558550, 0.222741, 3.146884, 0.466476, 1.998624,
        0.387790, 0.087101, 1.565445, 1.176069, 1.547778, 0.287697,
        0.339491, 1.441704, 0.264076,
        ],
    ),
]


def slope_r2(points):
    """Least-squares slope and R^2 of (x, y) points; (0, 0) if too few."""
    if len(points) < 3:
        return 0.0, 0.0
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    den = sum((p[0] - mx) ** 2 for p in points)
    if den == 0:
        return 0.0, 0.0
    s = sum((p[0] - mx) * (p[1] - my) for p in points) / den
    ss = sum((p[1] - my) ** 2 for p in points)
    if ss <= 1e-9:
        return s, 0.0
    r2 = 1.0 - sum((p[1] - (my + s * (p[0] - mx))) ** 2 for p in points) / ss
    return s, max(-1.0, min(1.0, r2))


def platform_drift(games):
    """Median week-over-week log ratio of established games, and its count."""
    ratios = []
    for g in games:
        d = g.get("daily_visits") or []
        if g.get("visits", 0) >= 25000 and g.get("days_since_release", 0) >= 30 \
                and len(d) >= 14:
            ratios.append(math.log((sum(d[-7:]) + 7) / (sum(d[-14:-7]) + 7)))
    if not ratios:
        return 0.0, 0
    return statistics.median(ratios), len(ratios)


def features(g, dr):
    d = [float(v) for v in (g.get("daily_visits") or [])] or [0.0]
    n = len(d)
    nz = [v for v in d if v > 0]
    med = statistics.median(nz) if nz else 0.0
    cap = max(4.0 * med, 200.0)
    dc = [min(v, cap) for v in d]  # spike-capped series
    last3 = statistics.median(dc[-3:])
    last7 = sum(dc[-7:]) / min(7, n)
    if n >= 14:
        prev7 = sum(dc[-14:-7]) / 7
    elif n > 7:
        prev7 = sum(dc[:-7]) / (n - 7)
    else:
        prev7 = last7
    pts = [(i, math.log(max(1.0, v))) for i, v in enumerate(dc) if d[i] > 0]
    s14, r2 = slope_r2(pts)
    s7, _ = slope_r2([(i, math.log(max(1.0, v)))
                      for i, v in enumerate(dc[-7:]) if d[-7:][i] > 0])
    s_excl = slope_r2(pts[:-1])[0] if len(pts) > 3 else s14
    visits = g.get("visits", 0)
    fav = (g.get("favorites", 0) + 25) / (visits + 500)  # shrunk share
    sess = max(0.1, float(g.get("avg_session_min", 0) or 0))
    age = max(1, g.get("days_since_release", 1))
    launch = 1.0 if age <= 4 else 0.0
    base_med = statistics.median(d[:-3]) if n > 3 else med
    spike = max(d[-3:]) / base_med if base_med > 0 else 1.0
    peak = max(d)
    peak_i = d.index(peak)
    decline = math.log(max(0.02, d[-1] / peak)) if peak else 0.0
    lvl = max(last3, 1.0)
    if s14 > 0:
        proj = sum(lvl * math.exp(min(s14, 0.30) * 0.92 ** t * t)
                   for t in range(1, 31))
    else:
        proj = lvl * 30 * math.exp(s14 * 15)
    need = max(1, 100000 - visits)
    lifetime = visits / age
    quality = fav * 10 + math.log(sess)
    raw = [
        math.log1p(last3), math.log1p(last7), s14 * 10, s7 * 10, r2,
        max(-2.0, min(2.0, math.log((last7 + 10) / (prev7 + 10)))),
        fav * 10, math.log(sess), math.log(age), launch,
        launch * math.log1p(last3), launch * fav * 10, launch * math.log(sess),
        max(0.0, min(3.0, math.log(max(1.0, spike)))), decline,
        visits / 25000, dr * 5, math.log(max(0.01, proj / need)),
        math.log1p(max(d[-3:])), 1.0 if age <= 14 else 0.0,
        s_excl * 10, (n - 1 - peak_i) / 7, math.log1p(peak),
        fav * 10 * math.log(sess),
        math.log((last7 + 10) / (lifetime + 10)),
        dr * 5 * s14 * 10, dr * 5 * launch, dr * 5 * math.log1p(last3),
        1.0 if age > 90 else 0.0, min(s14, 0.0) * 10 * math.log1p(last3),
        launch * s7 * 10, launch * decline,
        quality * math.log1p(last3) / 4,
        math.exp(-abs(s14) * 8) * quality * math.log1p(last7) / 4,
        (1.0 if 15 <= age <= 70 else 0.0) * quality,
        len(nz) / 14, max(s14, 0.0) * 10 * fav * 10,
        max(s14, 0.0) * 10 * math.log(sess),
        launch * max(0.0, math.log1p(last3) - 6.0) ** 2,
    ]
    return [max(-8.0, min(8.0, v)) for v in raw]


def breakout_probability(g, dr):
    f = features(g, dr)
    total = 0.0
    for w, mu, sd in MODELS:
        z = w[0] + sum(w[i + 1] * (f[i] - mu[i]) / sd[i] for i in range(len(f)))
        total += 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    return total / len(MODELS)


def choose_length(probs):
    """k in 0..10 maximizing expected contest score (independent outcomes).

    probs is every eligible game's probability, sorted descending; the
    picks are the first k. The score for picks L and breakout set T is
    sum of 1/log2(rank+1) over correct picks, divided by the same sum over
    max(|L|, min(10, |T|)) ranks; empty scores 1 only when T is empty.
    """
    w = [1.0 / math.log2(i + 2) for i in range(10)]
    prefix = [0.0]
    for v in w:
        prefix.append(prefix[-1] + v)
    best_ev, best_k = -1.0, 0
    for k in range(min(10, len(probs)) + 1):
        # Distribution (capped at 11) of breakouts among non-picks.
        dist = [1.0] + [0.0] * 11
        for p in probs[k:]:
            nd = [0.0] * 12
            for c in range(12):
                nd[c] += dist[c] * (1 - p)
                nd[min(11, c + 1)] += dist[c] * p
            dist = nd
        ev = 0.0
        for mask in range(1 << k):
            pr, hits, num = 1.0, 0, 0.0
            for i in range(k):
                if mask >> i & 1:
                    pr *= probs[i]
                    hits += 1
                    num += w[i]
                else:
                    pr *= 1 - probs[i]
            for c in range(12):
                if dist[c] == 0:
                    continue
                t = hits + c
                if t == 0:
                    sc = 1.0 if k == 0 else 0.0
                elif k == 0:
                    sc = 0.0
                else:
                    sc = num / prefix[max(k, min(10, t))]
                ev += pr * dist[c] * sc
        if ev > best_ev:
            best_ev, best_k = ev, k
    return best_k


def rank(snapshot):
    games = snapshot.get("games") or []
    dr, drift_n = platform_drift(games)
    if drift_n >= 20 and dr < -0.105:
        return []  # a dead week: nothing breaks out
    scored = []
    for g in games:
        if g.get("visits", 0) < 25000 and isinstance(g.get("id"), str):
            scored.append((breakout_probability(g, dr), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = choose_length([p for p, _ in scored])
    return [gid for _, gid in scored[:k]]


def answer(text):
    return json.dumps({"ranked": rank(json.loads(text))}) + "\n"


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], encoding="utf-8") as fh:
            out = answer(fh.read())
        with open(argv[2], "w", encoding="utf-8") as fh:
            fh.write(out)
        return 0
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        if names:
            os.makedirs("/output", exist_ok=True)
            for name in names:
                with open(os.path.join("/input", name), encoding="utf-8") as fh:
                    out = answer(fh.read())
                with open(os.path.join("/output", name[:-3] + ".out"),
                          "w", encoding="utf-8") as fh:
                    fh.write(out)
            return 0
    text = sys.stdin.read()
    if text.strip():
        sys.stdout.write(answer(text))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
