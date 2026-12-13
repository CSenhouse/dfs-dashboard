"""Paired feature-group ablation for the QUANTILE views, not just the mean.

ablate.py judges a group by the mean model's ranking. Some groups exist to
sharpen the range instead -- a player's consistency should move his bad-day
and good-day numbers more than his average -- so this walks the q30 (the
double-up floor until 2026-11-23) and q70 (the Hundo view) models forward
with and without the group and scores each week by pinball loss, the proper
loss for a quantile, plus coverage (the share of actuals below the
prediction, which should equal the quantile). Identical weeks, paired
(rule 2).

    PYTHONPATH=src .venv/Scripts/python.exe scripts/ablate_quantile.py --group consistency
"""
from __future__ import annotations

import argparse
import functools
import sys

import numpy as np
import pandas as pd
from scipy import stats

from dfs import backtest, model
from dfs.config import CURATED

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from ablate import GROUPS  # noqa: E402

ALPHAS = (0.30, 0.70)


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> np.ndarray:
    d = y - q
    return np.maximum(alpha * d, (alpha - 1) * d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(GROUPS))
    ap.add_argument("--min-train-weeks", type=int, default=8)
    args = ap.parse_args()
    f = pd.read_parquet(CURATED / "features.parquet")
    markers = GROUPS[args.group]
    print(f"{len(f):,} rows; group '{args.group}' -> {markers}", flush=True)
    for alpha in ALPHAS:
        loss, cov = {}, {}
        for name, ex in (("with", ()), ("without", markers)):
            fn = functools.partial(model._two_stage_q, alpha=alpha, exclude=ex)
            p = backtest.walk_forward(f, fn,
                                      min_train_weeks=args.min_train_weeks)
            p = p[p["played"]].dropna(subset=["projection"])
            y = p["dk_scored"].to_numpy(float)
            q = p["projection"].to_numpy(float)
            p = p.assign(loss=pinball(y, q, alpha), below=(y <= q))
            loss[name] = p.groupby(["season", "week"])["loss"].mean()
            cov[name] = p["below"].mean()
        L = pd.DataFrame(loss).dropna()
        d = L["without"] - L["with"]          # positive = the group helps
        print(f"\nq{int(alpha * 100)}: pinball {L['with'].mean():.4f} with, "
              f"{L['without'].mean():.4f} without; better with in "
              f"{int((d > 0).sum())}/{len(d)} weeks "
              f"(p={stats.wilcoxon(L['with'], L['without']).pvalue:.4f}); "
              f"coverage {cov['with']:.3f} with, {cov['without']:.3f} "
              f"without (target {alpha:.2f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
