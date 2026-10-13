# `src.player_slots`

## Purpose

The registry of the player-level features in `platinum.lineup_features`. Everything that names
or lists those features is generated here: the lineup pivot (`lineup_pipeline`), the opt-in
feature-set groups (`feature_sets.PLAYER_GROUP_COLUMNS`), the experiment variants
(`model_experiments.PLAYER_FAMILY`) and the NULL and pivot checks.

Two blocks, both one row per game and both lag-1 by construction:

- **Batting-order slots.** For each side and each batting slot 1–9 (from `silver.lineup_actual`),
  the hitter's own pre-game value of each `SlotFeature`. Names follow the batter table:
  `home_batter_3_xwoba_eb` is the home side's third hitter's empirical-Bayes xwOBA. The 18 features
  × 2 sides × 9 slots give 324 columns.
- **Starters.** The existing `home_SP_*` block stays. `StarterFeature` adds extension columns
  (`home_SP_k_pct_eb`, `away_SP_k_pct_eb`, `SP_k_pct_eb_diff`, …), 30 columns in all.

A hitter's value is his own row for that game (`gold.batter_game_stats`, or `gold.swing_decision_rolling`
for the decision features). A hitter with no row for that game is NULL, not a league prior, and the model's
medians handle the NULL. About 0.24% of slots have no batter row: 550 of the 1,057 such cells have no pitch
at all, and 507 had pitches but only plate appearances that the batter table does not count (sacrifice bunts
and similar). Decision features are also NULL in a batter's first game of the season, which has nothing to roll.

## Constants

- `Side`, `SIDES` — `"home"`, `"away"`.
- `BATTING_SLOTS` — 1 through 9.
- `LEFT_SPLIT_MARKER`, `RIGHT_SPLIT_MARKER` — `_vs_L_` and `_vs_R_`: a hitter's two platoon-split columns differ only in this marker.
- `SLOT_FEATURES` — the 18 slot features: expected production (xwOBA EB and last 30, xBA EB),
  plate discipline (K%, BB%, chase, Z-swing, whiff), contact (barrel, hard-hit, exit velocity, sweet
  spot, pull-air), decision (Swing Decision+, Chase, Two-Strike and Take Quality+, season to date) and
  the platoon matchup (the hitter's wOBA against the opposing starter's hand).
- `STARTER_FEATURES` — the 10 starter extensions: K% EB, BB% EB, K−BB% EB, innings per start,
  Stuff-prior xwOBA allowed, K% and BB% (both Stuff-prior), FIP and xwOBA allowed over the last 10
  starts, and barrels allowed.

## Classes

- `SlotFeature` — `name` (the output stem), `group`, `source` (`batter`, `decision` or `matchup`),
  `column` (the source column; for a matchup feature the split against left-handers, whose `_vs_L_` gives the
  `_vs_R_` partner), `window` (`eb`, `r30`, `season` or `matchup`) and `description`.
  The name must be lower snake case and end with its window's suffix.
- `StarterFeature` — `name`, `group`, `expression` (SQL over `gold.pitcher_game_stats` as `p`) and `description`.

Type aliases: `Side`, `SlotGroup` (`batter_expected`, `batter_discipline`, `batter_contact`,
`batter_decision`, `batter_matchup`), `SlotSource`, `Window`, `StarterGroup` (`starter_rates`,
`starter_stuff`, `starter_recent`, `starter_contact`).

## Functions

- `slot_column(side, slot, feature) -> str` — e.g. `home_batter_3_xwoba_eb`. Raises for a slot outside 1–9.
- `matchup_split_columns(feature) -> tuple[str, str]` — a matchup feature's two batter columns (against left- and right-handers).
- `starter_column(side, feature) -> str` and `starter_difference_column(feature) -> str`.
- `slot_columns(groups) -> tuple[str, ...]` — every slot column of the groups, side by side, slot by slot.
- `starter_columns(groups) -> tuple[str, ...]` — home, away and difference columns of the groups.
- `all_slot_columns()`, `all_starter_columns()`, `registry_columns()` — the whole registry.
- `slot_pivot_sql(features) -> SqlText` — one `max(CASE …)` item per (side, slot, feature).
  `max` returns the single value each cell has, so duplicate rows would be hidden: the lineup
  pipeline's `slot_join_fan_out` gate catches them, and `slot_pivot_mismatch` compares every cell with the
  hitter's own value for that game, side and slot.

## Checks

`tests/test_player_slots.py` covers the registry (unique names, window suffixes, rejected names and
slots), the column naming, the baseline fence in `feature_sets` (a new numeric column is refused,
a missing pinned column is refused, player groups are opt-in and V2-only), the experiment catalog
and the pivot on a two-game fixture: a hitter who bats third in one game and fifth in the next,
home and away kept apart, a missing row left NULL, the platoon split taken from the opposing
starter's hand, the starter difference, and a duplicated stats row caught by the fan-out gate. The pivot
gate is tested against a changed value, values swapped between two slots, between the two sides and between two
games, a matchup value that is neither of the hitter's splits, and a pivot value with no lineup row.
