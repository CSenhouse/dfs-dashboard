"""Do double-up lineups do better when they lean toward the crowd?

Our entered double-up lineups have been less owned than ~80% of their fields
(21st percentile on average, weeks 6-15) and finished at the 39th percentile,
while chalkier entries outscored the rest in most weeks. This tests the fix on
REAL fields: every slate with counted double-up ownership is rebuilt with the
optimizer's objective tilted toward projected ownership,

    objective = projection + tilt * predicted ownership (as a fraction) * 10

so tilt 1 is worth one point per 10% owned. Projected ownership is the
leave-one-slate-out prediction from scripts/ownership_model.py (each slate
predicted by a model that never saw it, using only pre-lock inputs), and the
projection is the walk-forward model as the dashboard saw it, or the 50/50
Blend with DFF where DFF was matched. Lineups are scored on what happened and
checked against every real double-up line logged for that week.

Ten slates. Read it as direction, not proof.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/chalk_tilt.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from dfs import optimizer
from dfs.config import CURATED, DATA

TILTS = (0, 0.5, 1, 2, 4, 8)
POS = ["QB", "RB", "WR", "TE", "DST"]


def main() -> int:
    h = pd.read_parquet(CURATED / "ownership_heldout.parquet")
    h = h[h["contest_type"] == "double_up"].copy()
    h["position"] = h[[f"pos_{p}" for p in POS]].idxmax(axis=1).str[4:]
    h["pred_own"] = h["model + DFF"].clip(lower=0)
    h["blend"] = np.where(h["dff_proj"].notna(),
                          (h["proj"] + h["dff_proj"]) / 2, h["proj"])
    lines = pd.read_csv(DATA / "observed_cash_lines.csv")
    lines = lines[(lines["season"] == 2026) & (lines["kind"] == "classic")
                  & lines["contest"].str.contains("double", case=False)]
    rows = []
    for (wk, dg), pool in h.groupby(["week", "draft_group"]):
        lw = lines[lines["week"] == wk]["line"].to_numpy(float)
        if not len(lw):
            continue
        pool = pool[pool["salary"].fillna(0) > 0].reset_index(drop=True)
        for src in ("proj", "blend"):
            for t in TILTS:
                obj = pool[src].fillna(0) + t * 10 * pool["pred_own"]
                lus = optimizer.optimize(pool.assign(obj=obj), objective="obj",
                                         n_lineups=1)
                if not lus:
                    continue
                lu = lus[0]
                score = float(lu["dk_actual"].fillna(0).sum())
                rows.append(dict(week=wk, source=src, tilt=t, score=score,
                                 proj=float(lu[src].sum()),
                                 own=float(lu["own"].sum()),
                                 pred_own=float(lu["pred_own"].sum()),
                                 cashed=float((score >= lw).mean()),
                                 margin=float(score - np.median(lw))))
    r = pd.DataFrame(rows)
    r.to_parquet(CURATED / "chalk_tilt.parquet", index=False)
    print(f"{r['week'].nunique()} weeks with real double-up ownership and lines\n")
    t = r.groupby(["source", "tilt"]).agg(
        cash=("cashed", "mean"), weeks_cashed=("cashed", lambda x: (x > 0.5).sum()),
        score=("score", "mean"), margin=("margin", "mean"),
        projection=("proj", "mean"), real_own=("own", "mean"))
    print(t.round(2).to_string())
    print("\nby week (Blend):")
    print(r[r["source"] == "blend"].pivot_table(index="week", columns="tilt",
          values="margin").round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
