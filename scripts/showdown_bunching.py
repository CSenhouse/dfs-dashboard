"""How much do Showdown double-up fields bunch on one lineup, and should we?

Real exports in weeks 10-12 of 2026 showed one identical lineup holding 58%
and 77% of a field, against the 33-38% section 23 measured in week 4. When a
majority holds the same six players, a double-up is close to one bet: that
lineup cashes or it does not, and everyone else is placed by how they differ
from it.

For every Showdown double-up with a counted export (format "showdown" in
data/contest_fields.csv, raw file in data/contests/):

  the block     the most common lineup (captain included) and its share
  by distance   every entry tagged by how many of its six it shares with the
                block (the captain counts only if it is the block's captain)
  return        what the entry was actually paid per $1. A double-up pays
                2x, and DraftKings SPLITS the prize among entries tied on
                the line: when a block of 25 ties across 9 remaining paid
                places, each gets 2 x 9/25 = 0.72. Counting a tie on the
                line as a cash made the block look like a 92% winner; paid
                properly it is not.
  ours          where our entry sat and what it returned

Counted entries, not a model -- but entrants are not randomly assigned to
lineups, so these are associations, not experiments.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/showdown_bunching.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from dfs import contests
from dfs.config import DATA

ME = "senhouse"


def key(lineup: str) -> tuple:
    """(captain, sorted flex) -- order inside FLEX does not matter."""
    parts = contests.parse_lineup(lineup)
    cpt = tuple(n for s, n in parts if s == "CPT")
    flex = tuple(sorted(n for s, n in parts if s != "CPT"))
    return cpt + flex


def shared(a: tuple, b: tuple) -> int:
    """Players in common, the captain counted only if captain in both."""
    if not a or not b:
        return 0
    return int(a[0] == b[0]) + len(set(a[1:]) & set(b[1:]))


def payout(points: np.ndarray, paid: int) -> np.ndarray:
    """Return per $1 for every entry, ties on the line splitting the prize."""
    out = np.zeros(len(points))
    for i, x in enumerate(points):
        above = int((points > x).sum())
        ties = int((points == x).sum())
        if above >= paid:
            continue
        out[i] = 2.0 if above + ties <= paid else 2.0 * (paid - above) / ties
    return out


def main() -> int:
    fields = pd.read_csv(DATA / "contest_fields.csv")
    fields = fields[fields["format"] == "showdown"]
    rows, entries = [], []
    for r in fields.itertuples():
        cid = str(r.contest_id)
        path = next(iter((DATA / "contests").glob(f"contest-standings-{cid}.*")),
                    None)
        if path is None:
            continue
        e, _ = contests.load(path)
        e = e[e["points"].notna() & (e["lineup"].str.len() > 0)].copy()
        if len(e) < 10:
            continue
        paid = int(r.paid_positions) if pd.notna(r.paid_positions) \
            else int(round(len(e) * 0.435))
        e["ret"] = payout(e["points"].to_numpy(float), paid)
        e["key"] = e["lineup"].map(key)
        counts = e["key"].value_counts()
        block = counts.index[0]
        e["shared"] = e["key"].map(lambda k: shared(k, block))
        me = e[e["entry_name"].str.lower() == ME]
        rows.append({
            "contest": cid, "entries": len(e),
            "block_share": counts.iloc[0] / len(e),
            "block_ret": float(e.loc[e["key"] == block, "ret"].iloc[0]),
            "ours_shared": int(me["shared"].iloc[0]) if len(me) else np.nan,
            "ours_ret": float(me["ret"].iloc[0]) if len(me) else np.nan,
        })
        entries.append(e[["shared", "ret"]].assign(contest=cid))
    c = pd.DataFrame(rows)
    a = pd.concat(entries, ignore_index=True)

    print(f"{len(c)} Showdown double-ups, {len(a):,} counted entries; "
          f"the average entry returned ${a['ret'].mean():.2f} per $1 "
          "(the rake)\n")
    print(f"the most common lineup: share median {c['block_share'].median():.0%}"
          f" (range {c['block_share'].min():.0%}-{c['block_share'].max():.0%},"
          f" over 40% in {int((c['block_share'] > 0.4).sum())}); returned "
          f"${c['block_ret'].mean():.2f} per $1 -- full 2x in "
          f"{int((c['block_ret'] == 2).sum())}, split on the line in "
          f"{int(((c['block_ret'] > 0) & (c['block_ret'] < 2)).sum())}, "
          f"nothing in {int((c['block_ret'] == 0).sum())}\n")
    print("return per $1 by players shared with the most common lineup:")
    for k, g in a.groupby("shared")["ret"]:
        print(f"  {k}/6  {len(g):>5} entries  ${g.mean():.2f}")
    o = c.dropna(subset=["ours_shared"])
    print(f"\nours: {len(o)} entries, ${o['ours_ret'].mean():.2f} per $1; "
          f"shared with the block median {o['ours_shared'].median():.0f}/6 "
          f"(entries that far from it averaged "
          f"${a.loc[a['shared'] <= 3, 'ret'].mean():.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
