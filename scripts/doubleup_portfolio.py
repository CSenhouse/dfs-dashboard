"""One lineup in every double-up, or a different lineup in each?

Each week we enter several double-ups. The same lineup in all of them makes
the week a single bet: every entry cashes or none does. Different lineups
spread that risk, but the second-best lineup projects lower than the best,
so diversifying can cost expected value. Which way it nets out depends on how
much worse lineup #2..#4 really is, and how correlated they stay.

For every walk-forward week (sim_predictions.parquet, each week projected only
from earlier ones) the dashboard's cash lineup (mean view, no stack) is built,
then N = 2..4 entries are filled four ways:

    same        lineup #1 in every contest
    next best   the optimizer's next-best lineups, at least 1 player different
    diverse     at least 3 players different from every earlier lineup
    spread      at least 5 different

Every entry is dropped into a 100-entry double-up against 99 opponents who
optimize the mean with 30% noise (MODELING 8, 41), 43 paid at 2x, ties share.
Real double-ups on one slate draw near-identical fields, so all entries face
the same opponents. Read the week's portfolio return per $1 (mean of its
entries): its mean is expected value, its spread the risk.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/doubleup_portfolio.py
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from dfs import field, optimizer
from dfs.config import CURATED

ENTRIES = 100
PAID = 43
DISAGREEMENT = 0.30
STRATEGIES = {"next best": 1, "diverse": 3, "spread": 5}
NS = (2, 3, 4)


def payout(score: float, field_scores: np.ndarray) -> float:
    above = int((field_scores > score).sum())
    ties = int((field_scores == score).sum())
    places = np.arange(above + 1, above + ties + 2)
    return float(np.mean(np.where(places <= PAID, 2.0, 0.0)))


def main() -> int:
    pred = pd.read_parquet(CURATED / "sim_predictions.parquet")
    pred = pred[pred["salary"].fillna(0) > 0].copy()
    pred["v_mean"] = pred["p_play"] * pred["points_mean"].clip(lower=0)
    rows, t0 = [], time.time()
    weeks = pred[["season", "week"]].drop_duplicates().sort_values(
        ["season", "week"]).to_records(index=False)
    for k, (s, w) in enumerate(weeks, 1):
        pool = pred[(pred["season"] == s) & (pred["week"] == w)]
        if len(pool) < 100:
            continue
        opp = field.optimizer_entries(
            pool.assign(projection=pool["v_mean"]), n=ENTRIES - 1,
            disagreement=DISAGREEMENT, seed=int(s) * 100 + int(w))
        if opp.size < ENTRIES - 1:
            continue
        built = {}
        for name, md in STRATEGIES.items():
            lus = optimizer.optimize(pool, objective="v_mean",
                                     n_lineups=max(NS), min_difference=md)
            if len(lus) < max(NS):
                break
            built[name] = [(float(l["dk_scored"].fillna(0).sum()),
                            float(l["v_mean"].sum()),
                            set(l["player_dk_id"])) for l in lus]
        if len(built) < len(STRATEGIES):
            continue
        best = built["next best"][0]
        r1 = payout(best[0], opp)
        rows.append(dict(season=s, week=w, n=1, strategy="same", ret=r1,
                         proj_loss=0.0, shared=9.0))
        for n in NS:
            rows.append(dict(season=s, week=w, n=n, strategy="same", ret=r1,
                             proj_loss=0.0, shared=9.0))
            for name, lus in built.items():
                part = lus[:n]
                ret = np.mean([payout(sc, opp) for sc, _, _ in part])
                loss = best[1] - np.mean([pj for _, pj, _ in part])
                shared = np.mean([len(a[2] & b[2]) for i, a in enumerate(part)
                                  for b in part[i + 1:]])
                rows.append(dict(season=s, week=w, n=n, strategy=name,
                                 ret=float(ret), proj_loss=float(loss),
                                 shared=float(shared)))
        if k % 10 == 0:
            print(f"  {k}/{len(weeks)} weeks  {time.time() - t0:.0f}s",
                  flush=True)
    r = pd.DataFrame(rows)
    r.to_parquet(CURATED / "doubleup_portfolio.parquet", index=False)
    nw = r[["season", "week"]].drop_duplicates().shape[0]
    print(f"\n{nw} weeks, {ENTRIES}-entry double-ups, {PAID} paid at 2x, "
          "optimizing opponents\n")
    t = r.groupby(["n", "strategy"]).agg(
        ret=("ret", "mean"), sd=("ret", "std"),
        losing_week=("ret", lambda x: (x < 1).mean()),
        lost_all=("ret", lambda x: (x == 0).mean()),
        proj_cost=("proj_loss", "mean"), shared=("shared", "mean"))
    print(t.round(3).to_string())
    piv = r.pivot_table(index=["season", "week"], columns=["n", "strategy"],
                        values="ret")
    print("\npaired against the same lineup in every contest:")
    for n in NS:
        for name in STRATEGIES:
            a, b = piv[(n, name)], piv[(n, "same")]
            d = (a - b).dropna()
            p = stats.wilcoxon(a, b).pvalue if (d != 0).any() else 1.0
            print(f"  N={n} {name:<10} return {d.mean():+.3f} per $1, "
                  f"better {int((d > 0).sum())} / worse {int((d < 0).sum())} "
                  f"weeks (p={p:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
