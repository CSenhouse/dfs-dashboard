"""Should a Showdown cash lineup ever captain a kicker?

The floor view likes kickers: they almost always score a few points, so on
a bad-day measure a $5,000 kicker can look as safe as a $9,000 skill player,
and in low-total games the optimizer has started to CAPTAIN one (week 12 of
2026: Jason Sanders in NYJ @ MIA, Andre Szmyt in LV @ CLE). A kicker's upside
is capped, so the 1.5x slot may be wasted on him. scripts/showdown_rules.py
tested a kicker IN the lineup (fine), never as captain.

For every finished Showdown slate the dashboard's cash build (walk-forward
floor projections, min one QB) is made twice -- as built, and with kickers
barred from the captain slot (still allowed at FLEX: their captain salary is
set out of reach) -- scored on what happened and ranked inside the sampled
field of scripts/showdown_rules.py. Paired by slate; read the difference,
not the absolute rates.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/showdown_kicker_captain.py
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
    return dict(score=float((lu["dk_scored"].fillna(0) * mult).sum()),
                floor=float(lu["lineup_points"].sum()),
                kcpt=bool((lu.loc[lu["slot"] == "CPT", "position"] == "K").any()))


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
        if not a["kcpt"]:
            rows.append(dict(dgid=dgid, kcpt=False))
            continue
        barred = pool.assign(captain_salary=np.where(
            pool["position"] == "K", 10 ** 6, pool["salary"] * 1.5))
        b = build(barred)
        if b is None:
            continue
        idx, w = field.sample_showdown_indices(
            pool, n=N_FIELD, field_skill=FIELD_SKILL, seed=int(dgid) % 100000)
        if idx.size == 0:
            continue
        pts = pool["dk_scored"].fillna(0).to_numpy(float)
        line = np.quantile((pts[idx] * w).sum(axis=1), LINE)
        rows.append(dict(dgid=dgid, kcpt=True,
                         score_a=a["score"], score_b=b["score"],
                         floor_a=a["floor"], floor_b=b["floor"],
                         cash_a=a["score"] > line, cash_b=b["score"] > line))
        if k % 200 == 0:
            print(f"  {k}/{len(slates)} slates  {time.time() - t0:.0f}s",
                  flush=True)

    r = pd.DataFrame(rows)
    r.to_parquet(CURATED / "showdown_kicker_captain.parquet", index=False)
    d = r[r["kcpt"]].dropna(subset=["score_a"])
    # Rows without a kicker captain carry no cash fields, so the column is
    # object dtype; averaging it unconverted reported 1.6% for both builds.
    d = d.assign(cash_a=d["cash_a"].astype(bool), cash_b=d["cash_b"].astype(bool))
    print(f"\n{len(r)} slates. The as-built cash lineup captained a kicker on "
          f"{r['kcpt'].mean():.1%} of them ({len(d)} scored).\n")
    if len(d) < 10:
        return 0
    diff = d["score_a"] - d["score_b"]
    changed = d["cash_a"] != d["cash_b"]
    won = int((d["cash_a"] & ~d["cash_b"]).sum())
    p = stats.binomtest(won, int(changed.sum())).pvalue if changed.any() \
        else float("nan")
    pw = stats.wilcoxon(d["score_a"], d["score_b"]).pvalue \
        if (diff != 0).any() else float("nan")
    print(f"cash {d['cash_a'].mean():.1%} with the kicker captain vs "
          f"{d['cash_b'].mean():.1%} without (differ on {int(changed.sum())}, "
          f"kicker captain better on {won}, p={p:.3f})")
    print(f"actual score {diff.mean():+.2f} for the kicker captain, higher on "
          f"{int((diff > 0).sum())}/{int((diff != 0).sum())} (p={pw:.4f}); "
          f"projected floor {(d['floor_a'] - d['floor_b']).mean():+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
