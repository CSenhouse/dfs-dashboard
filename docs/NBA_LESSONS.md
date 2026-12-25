# Lessons from the NFL season, for the NBA project

Written 2026-12-25 from the NFL DFS dashboard (github.com/CSenhouse/dfs-dashboard).
Each finding has its section in `docs/MODELING.md`. Section numbers are in
brackets. NFL numbers will not carry over exactly; what carries over is the
mechanism and how to test it.

## Contests and fields

1. **Double-up fields bunch on the crowd's picks.** A random pair of Classic
   double-up entries shares about 38% of their rosters, against 14% in
   tournaments. Single-game (Showdown) fields share 63%, and often a third or
   more of the field submits **one identical lineup** [23, 44]. NBA slates are
   smaller and the news comes later, so expect at least as much bunching.

2. **In double-ups, lineups far from the crowd lose.** NFL entries we built
   were less owned than about 80% of their fields and finished around the
   39th percentile. Chalkier entries outscored the rest in most weeks
   [49, 44]. In Showdowns, the field's most common lineup returned $1.23 per
   $1, and entries sharing three or fewer players with it returned about $0.67.

3. **The crowd's common lineup is often just the projection site's optimal
   lineup.** With a single-game DFF file, running the optimizer on DFF's
   projections alone reproduced the field's most common lineup in 12 of 27
   games, and it outperformed our lineup ($1.19 against $0.96 per $1) [46].
   Use this to predict what the field will play.

4. **Fading chalk isn't supported in cash games.** Ownership correlated +0.71
   with points in double-ups [21]. The crowd's ownership carries
   information our projection lacks, mostly late news.

5. **Payouts:** a DraftKings double-up pays 2x to the top 43.5%, so break-even
   is a 50% cash rate. Guaranteed ("G") contests that don't fill still pay
   their full number of spots, which is an overlay, so prefer underfilled
   guaranteed contests near lock [memory, 46].

6. **Contest exports expire in one to two weeks,** so pull them the same week.
   The export has no entry fee or contest name; identify contests by field
   size plus your own lineup.

## Building lineups

7. **Build cash lineups on the average projection, not a low percentile
   ("floor").** In a converged field the line is set by what the chalk's
   upside scores. Floor builds ranked last of ten in a 93-week backtest and
   went 1 for 12 in real weeks [41]. (In NFL Showdown the floor still did
   fine, so test both formats separately.)

8. **A pure-model lineup runs contrarian.** The optimizer picks exactly where
   your model disagrees with the crowd, which is where the crowd is often
   right. On 10 real NFL double-up weeks, the untilted Model lineup cashed
   4 of 10. Adding a light lean toward projected ownership (objective =
   projection + 1 point per 10% projected owned) brought it to 6 of 10. A
   50/50 blend with the projection site already leans that way. Heavy lean
   hurts [49].

9. **Two different lineups is the sweet spot.** One lineup everywhere has the
   most expected value but loses everything 39% of weeks. A second lineup is
   nearly free and cuts that to 20–30%. Third and fourth lineups cost about
   5–7.5 cents per $1 [48].

10. **Keep questionable players in, and swap only on confirmed news.** Pulling
    a questionable NFL starter early cost a full week of cashes when he played
    [week 13]. In NBA, late scratches are the norm, so build the swap plan
    before lock instead of removing players early.

11. **An absent teammate's work goes somewhere.** "Vacated opportunity"
    inputs (the minutes or usage left by an injured starter, given to the
    players who absorb it) were the single biggest model gain of the season
    [38]. NBA usage redistribution is even more direct, so start there.

12. **Things that tested null, so don't repeat them blindly:** recency bias
    after a big game (the model already discounted spikes) [42]; a player's
    own game-to-game consistency as an input [45]; a defense facing your own
    offense in Showdown [47]; weather [39].

## Method

13. **Never compare two separate evaluation runs.** Weekly lineup results
    swing so much that separate runs have given opposite answers. Compare
    paired, on identical weeks or slates, and choose models on ranking
    accuracy (Spearman), not lineup scores.

14. **Save pre-lock snapshots of every projection from day one.** Scoring
    "what we would have played" afterward needs what was known before lock.
    The NFL project only started this in week 10.

15. **Simulated fields are softer than real ones.** Backtests against a
    modelled field showed cash rates around 60%. Real fields delivered about
    20% before the fixes above. Trust paired differences from simulations,
    and judge absolute results only on real contests.

16. **Track a hand-built lineup next to the model's.** The user's hand-built
    NFL weeks were profitable before the model took over; the model has not
    yet shown it beats them. It's cheap to find out, since a screenshot per
    week is enough.
