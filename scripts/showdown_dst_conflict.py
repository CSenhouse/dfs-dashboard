"""Should a Showdown cash lineup avoid a defense facing its own offense?

The optimizer adds up each player's floor separately, so it will happily
roster the Vikings DST beside the Lions' QB and lead back -- pieces that move
opposite (measured DST / opposing QB correlation -0.26, correlations.py). A
user flagged exactly that on DET @ MIN, 2026 week 15. In a double-up the
anti-correlation is a hedge: it narrows the lineup's range, fewer busts and
fewer big scores, so which way it nets out is an empirical question.

For every finished Showdown slate, the dashboard's cash lineup (walk-forward
floor, min one QB) is built. Where it holds a DST together with at least one
QB/RB/WR/TE of that DST's opponent (a conflict), it is rebuilt with that DST
removed from the pool. Both are scored on what happened (captain 1.5x) and
ranked inside a field sampled the way entrants draft. Paired by slate; read
the DIFFERENCE, not the absolute cash rates (the field is modelled).

    PYTHONPATH=src .venv/Scripts/python.exe scripts/showdown_dst_conflict.py
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from dfs import backtest, field, model, optimizer
from dfs.config import CURATED

N_FIELD = 3000
FIELD_SKILL = 3.0
LINE = 0.565


def build(pool: pd.DataFrame) -> dict | None:
    lus = optimizer.optimize_showdown(
        pool.assign(projection=pool["floor"]), objective="projection",
        n_lineups=1, min_qb=1)
    if not lus:
        return None
    lu = lus[0]
    mult = np.where(lu["slot"] == "CPT", 1.5, 1.0)
    dst = lu[lu["position"] == "DST"]
    opp = set(dst["opponent"]) if len(dst) else set()
    vs = lu[lu["team"].isin(opp) & lu["position"].isin(["QB", "RB", "WR", "TE"])]
    return dict(score=float((lu["dk_scored"].fillna(0) * mult).sum()),
                floor=float(lu["lineup_points"].sum()),
                conflict=len(vs) > 0, n_vs=len(vs),
                dst_id=int(dst["player_dk_id"].iloc[0]) if len(dst) else None)


def main() -> int:
    f = pd.read_parquet(CURATED / "showdown_features.parquet")
    print(f"{len(f):,} rows, {f['draft_group_id'].nunique()} slates; "
          "walk-forward projections ...", flush=True)
    mean = backtest.walk_forward(f, model.two_stage, min_train_weeks=8)
    floor = backtest.walk_forward(f, model.two_stage_floor, min_train_weeks=8)
    key = ["draft_group_id", "player_dk_id"]
    pred = mean.merge(floor[key + ["projection"]].rename(
        columns={"projection": "floor"}), on=key, how="inner")
    pred = pred.dropna(subset=["projection", "floor"])
    pred = pred[pred["salary"] > 0]

    rows, t0 = [], time.time()
    slates = list(pred.groupby("draft_group_id"))
    for k, (dgid, pool) in enumerate(slates, 1):
        pool = pool.reset_index(drop=True)
        if len(pool) < 15 or pool["team"].nunique() != 2:
            continue
        a = build(pool)
        if a is None:
            continue
        if not a["conflict"]:
            rows.append(dict(dgid=dgid, conflict=False))
            continue
        b = build(pool[pool["player_dk_id"] != a["dst_id"]])
        if b is None:
            continue
        idx, w = field.sample_showdown_indices(
            pool, n=N_FIELD, field_skill=FIELD_SKILL, seed=int(dgid) % 100000)
        if idx.size == 0:
            continue
        pts = pool["dk_scored"].fillna(0).to_numpy(float)
        line = np.quantile((pts[idx] * w).sum(axis=1), LINE)
        rows.append(dict(dgid=dgid, conflict=True, n_vs=a["n_vs"],
                         score_a=a["score"], score_b=b["score"],
                         floor_a=a["floor"], floor_b=b["floor"],
                         cash_a=a["score"] > line, cash_b=b["score"] > line))
        if k % 200 == 0:
            print(f"  {k}/{len(slates)} slates  {time.time() - t0:.0f}s",
                  flush=True)

    r = pd.DataFrame(rows)
    r.to_parquet(CURATED / "showdown_dst_conflict.parquet", index=False)
    d = r[r["conflict"].astype(bool)].dropna(subset=["score_a"])
    # Rows without a conflict carry no cash fields: object dtype, cast first.
    d = d.assign(cash_a=d["cash_a"].astype(bool), cash_b=d["cash_b"].astype(bool))
    print(f"\n{len(r)} slates. The as-built cash lineup held a DST against its own offense on "
          f"{r['conflict'].astype(bool).mean():.1%} of them ({len(d)} scored).\n")
    if len(d) < 10:
        return 0
    diff = d["score_a"] - d["score_b"]
    changed = d["cash_a"] != d["cash_b"]
    won = int((d["cash_a"] & ~d["cash_b"]).sum())
    p = stats.binomtest(won, int(changed.sum())).pvalue if changed.any() \
        else float("nan")
    pw = stats.wilcoxon(d["score_a"], d["score_b"]).pvalue \
        if (diff != 0).any() else float("nan")
    print(f"cash {d['cash_a'].mean():.1%} with the conflicting DST vs "
          f"{d['cash_b'].mean():.1%} without (differ on {int(changed.sum())}, "
          f"conflicting DST better on {won}, p={p:.3f})")
    print(f"actual score {diff.mean():+.2f} for keeping the DST, higher on "
          f"{int((diff > 0).sum())}/{int((diff != 0).sum())} (p={pw:.4f}); "
          f"projected floor {(d['floor_a'] - d['floor_b']).mean():+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
