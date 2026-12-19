"""Can we predict the Showdown field's most common lineup before lock?

Section 44 found Showdown double-up fields pile onto ONE lineup (a third of
the field, sometimes over half), that this block returns about $1.18 per $1
against the average entry's $0.87, and that the same regular entrants submit
it contest after contest -- which suggests it comes from a public projection
or optimizer. If optimizing on a public projection reproduces it, we know what
the crowd will play before lock and can choose to join it or differ from it.

For every Showdown double-up with a counted export and a known draft group
(data/observed_cash_lines.csv), we take the most common lineup (the block) and
build candidates from projections that existed before lock:

    dff        DFF's projection, optimized as is (no rules)
    dff+qb     the same with at least one QB
    ours       the lineup we actually entered (Blend floor, min one QB)

and measure each against the block: players shared (0-6, the captain counted
only as captain), captain match and exact match. Each candidate is also scored
on what happened (dk_actual, captain 1.5x) and paid inside the real counted
field with tie-splitting, so "play the predicted block" has a real return.

DFF files are the ones the user uploaded: a single-game file bound to the
slate when there is one (it has kickers), otherwise the week's main-slate file
covering both teams (no kickers, so a kicker in the block cannot be matched).

    PYTHONPATH=src .venv/Scripts/python.exe scripts/showdown_consensus.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from showdown_bunching import ME, key, payout, shared  # noqa: E402

from dfs import contests, optimizer, slates  # noqa: E402
from dfs.config import DATA  # noqa: E402
from dfs.sources import dff, dk_api  # noqa: E402

PROJ = DATA / "projections"


def dff_for(dg: int, teams: set[str], start: pd.Timestamp):
    """(rows, kind): the slate's own file, else a week file covering it."""
    bound = sorted(PROJ.glob(f"dg{dg}__*.csv"), key=lambda p: p.stat().st_mtime)
    if bound:
        return dff.load(bound[-1], force=True), "game file"
    best, cover = None, 0
    for p in PROJ.glob("dg*__*.csv"):
        m = re.search(r"(\d{4}-\d{2}-\d{2})", p.name)
        if not m or abs((pd.Timestamp(m.group(1)) - start.tz_localize(None)
                         .normalize()).days) > 4:
            continue
        d = dff.load(p, force=True)
        c = len(set(d["team"]) & teams)
        if c == len(teams) and (best is None or len(d) > len(best)):
            best, cover = d, c
    return (best, "week file") if best is not None else (pd.DataFrame(), "")


def build(pool: pd.DataFrame, col: str, **rules) -> tuple | None:
    p = pool.assign(projection=pool[col]).dropna(subset=["projection"])
    lus = optimizer.optimize_showdown(p, objective="projection", n_lineups=1,
                                      **rules)
    if not lus:
        return None
    lu = lus[0]
    cpt = tuple(lu.loc[lu["slot"] == "CPT", "player_name"])
    flex = tuple(sorted(lu.loc[lu["slot"] != "CPT", "player_name"]))
    return cpt + flex


def score(k: tuple, pts: dict) -> float:
    return 1.5 * pts.get(k[0], 0.0) + sum(pts.get(n, 0.0) for n in k[1:])


def main() -> int:
    obs = pd.read_csv(DATA / "observed_cash_lines.csv")
    obs = obs[obs["kind"] == "showdown"].drop_duplicates("contest_id")
    rows = []
    for r in obs.itertuples():
        path = next(iter((DATA / "contests").glob(
            f"contest-standings-{r.contest_id}.*")), None)
        if path is None:
            continue
        e, _ = contests.load(path)
        e = e[e["points"].notna() & (e["lineup"].str.len() > 0)].copy()
        if len(e) < 10:
            continue
        e["key"] = e["lineup"].map(key)
        counts = e["key"].value_counts()
        block = counts.index[0]
        paid = int(round(r.paid_pct * len(e)))

        s = slates.assemble(int(r.draft_group))
        s = s[s["salary"].fillna(0) > 0]
        dk = dk_api.draftables(int(r.draft_group), cache_only=True)
        s = s[~s["player_dk_id"].isin(dk_api.unavailable(dk)["player_dk_id"])]
        pts = dict(zip(s["player_name"], s["dk_actual"].fillna(0.0)))
        D, kind = dff_for(int(r.draft_group), set(s["team"]),
                          pd.Timestamp(s["start_time"].min()))
        if D.empty:
            continue
        m = dff.match(D, s[["player_dk_id", "player_name", "position", "team",
                            "salary"]])
        m = m[m["matched"]]
        pool = s.merge(m[["player_dk_id", "dff_proj"]], on="player_dk_id",
                       how="left")
        pool = pool[pool["dff_proj"].fillna(0) > 0]

        field_pts = e["points"].to_numpy(float)
        field_ret = payout(field_pts, paid)
        me = e[e["entry_name"].str.lower() == ME]
        cands = {"dff": build(pool, "dff_proj"),
                 "dff+qb": build(pool, "dff_proj", min_qb=1),
                 "ours": me["key"].iloc[0] if len(me) else None}
        row = dict(contest=r.contest_id, game=r.contest.split("(")[-1].rstrip(")"),
                   week=r.week, file=kind, entries=len(e),
                   block_share=counts.iloc[0] / len(e),
                   block_ret=payout(field_pts, paid)[
                       int(np.flatnonzero((e["key"] == block).to_numpy())[0])],
                   block_has_k=any(n in set(s.loc[s["position"] == "K",
                                                  "player_name"]) for n in block))
        for name, k in cands.items():
            if k is None:
                continue
            sc = score(k, pts)
            allp = np.append(field_pts, sc)
            row[f"{name}_shared"] = shared(k, block)
            row[f"{name}_cpt"] = k[0] == block[0]
            row[f"{name}_exact"] = k == block
            # A lineup already in the field is paid what it was actually
            # paid; appending a copy would split its own tie and DK's
            # points differ from dk_actual by rounding.
            hit = np.flatnonzero((e["key"] == k).to_numpy())
            row[f"{name}_ret"] = (field_ret[hit[0]] if len(hit)
                                  else payout(allp, paid)[-1])
            row[f"{name}_share"] = counts.get(k, 0) / len(e)
        rows.append(row)

    c = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"{len(c)} Showdown double-ups with a DFF file "
          f"({int((c['file'] == 'game file').sum())} single-game files, "
          f"{int((c['file'] == 'week file').sum())} week files)\n")
    for name in ["dff", "dff+qb", "ours"]:
        g = c.dropna(subset=[f"{name}_shared"])
        print(f"{name:7s} n={len(g):2d}  shares {g[f'{name}_shared'].mean():.2f}/6"
              f" with the block, captain {g[f'{name}_cpt'].mean():.0%}, exact "
              f"{int(g[f'{name}_exact'].sum())}; its lineup held "
              f"{g[f'{name}_share'].mean():.0%} of the field; returned "
              f"${g[f'{name}_ret'].mean():.2f} per $1")
    print(f"the block itself: held {c['block_share'].mean():.0%}, returned "
          f"${c['block_ret'].mean():.2f} per $1\n")
    hit = c["dff_exact"].astype(bool)
    print(f"when DFF's lineup WAS the block ({int(hit.sum())}): it held "
          f"{c.loc[hit, 'block_share'].mean():.0%}, returned "
          f"${c.loc[hit, 'dff_ret'].mean():.2f}; ours there "
          f"${c.loc[hit, 'ours_ret'].mean():.2f}")
    print(f"when it was NOT ({int((~hit).sum())}): DFF's lineup returned "
          f"${c.loc[~hit, 'dff_ret'].mean():.2f}, the block "
          f"${c.loc[~hit, 'block_ret'].mean():.2f}, ours "
          f"${c.loc[~hit, 'ours_ret'].mean():.2f}\n")
    for f, g in c.groupby("file"):
        print(f"  {f}: returns DFF ${g['dff_ret'].mean():.2f}, ours "
              f"${g['ours_ret'].mean():.2f}, block ${g['block_ret'].mean():.2f};"
              f" DFF beat ours {int((g['dff_ret'] > g['ours_ret']).sum())},"
              f" ours beat DFF {int((g['dff_ret'] < g['ours_ret']).sum())}")
        print(f"  {f}: dff exact {int(g['dff_exact'].sum())}/{len(g)}, "
              f"dff+qb exact {int(g['dff+qb_exact'].sum())}/{len(g)}, "
              f"block has a kicker in {int(g['block_has_k'].sum())}")
    cols = ["week", "game", "file", "entries", "block_share", "block_ret",
            "dff_shared", "dff+qb_shared", "ours_shared", "dff_ret",
            "dff+qb_ret", "ours_ret"]
    print()
    print(c[cols].round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
