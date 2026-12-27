"""Tests for src/sequencing/estimators.py and priors.py: shrinkage, back-off, normalisation."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.sequencing.estimators import BASELINE_LEVELS, ShrinkageChain
from src.sequencing.priors import (
    LeagueRates,
    PriorSettings,
    batter_seen_features,
    pitcher_mix_features,
    previous_season_rates,
)

CLASSES = 9


def _rows() -> pd.DataFrame:
    """Pitcher 1 throws class 0 after class 0 and class 1 after class 1; pitcher 2 is thin."""
    data = [(1, 0, 0)] * 30 + [(1, 1, 1)] * 10 + [(2, 0, 3)] * 2
    frame = pd.DataFrame(data, columns=["pitcher", "prev1_code", "cur_code"])
    frame["prev2_code"] = -1
    frame["count_code"] = 0
    return frame


class TestShrinkageChain(unittest.TestCase):
    def test_root_is_add_one_smoothed_mix(self) -> None:
        chain = ShrinkageChain([]).fit(_rows())
        self.assertAlmostEqual(chain.root.sum(), 1.0)
        counts = np.bincount(_rows()["cur_code"], minlength=CLASSES)
        np.testing.assert_allclose(chain.root, (counts + 1) / (counts.sum() + CLASSES))

    def test_one_level_by_hand(self) -> None:
        chain = ShrinkageChain([["prev1_code"]], strength=10.0).fit(_rows())
        row = pd.DataFrame({"prev1_code": [0]})
        probabilities = chain.predict_proba(row)[0]
        n_group = 32  # prev1 == 0: 30 of class 0 and 2 of class 3
        expected = (np.array([30, 0, 0, 2, 0, 0, 0, 0, 0]) + 10 * chain.root) / (n_group + 10)
        np.testing.assert_allclose(probabilities, expected)

    def test_unseen_context_falls_back_to_the_parent(self) -> None:
        chain = ShrinkageChain([["prev1_code"]]).fit(_rows())
        unseen = chain.predict_proba(pd.DataFrame({"prev1_code": [7]}))[0]
        np.testing.assert_allclose(unseen, chain.root)

    def test_rows_sum_to_one_for_every_baseline(self) -> None:
        rows = _rows()
        for name in ("league", "pitcher", "markov1", "markov2", "pitcher_markov2"):
            chain = ShrinkageChain(BASELINE_LEVELS[name]).fit(rows)
            sums = chain.predict_proba(rows).sum(axis=1)
            np.testing.assert_allclose(sums, 1.0, err_msg=name)

    def test_a_thin_pitcher_leans_on_the_league(self) -> None:
        chain = ShrinkageChain(BASELINE_LEVELS["pitcher"]).fit(_rows())
        thin = chain.predict_proba(pd.DataFrame({"pitcher": [2]}))[0]
        heavy = chain.predict_proba(pd.DataFrame({"pitcher": [1]}))[0]
        self.assertLess(thin[3], 0.2)  # only 2 pitches of class 3
        self.assertGreater(heavy[0], 0.5)

    def test_chunking_gives_the_same_answer(self) -> None:
        import src.sequencing.estimators as module

        setattr_chunk = module.__dict__
        rows = _rows()
        chain = ShrinkageChain(BASELINE_LEVELS["markov1"]).fit(rows)
        whole = chain.predict_proba(rows)
        original = module.CHUNK_ROWS
        setattr_chunk["CHUNK_ROWS"] = 7
        try:
            chunked = chain.predict_proba(rows)
        finally:
            setattr_chunk["CHUNK_ROWS"] = original
        np.testing.assert_allclose(whole, chunked)


def _league() -> dict[int, LeagueRates]:
    table = pd.DataFrame(
        {"season": [2023] * 9 + [2024] * 9,
         "pitch_class": ["FF", "SI", "FC", "SL", "ST", "CU", "CH", "FS", "OTHER"] * 2,
         "pitches": [100.0] * 18, "swings": [50.0] * 18, "whiffs": [10.0] * 18}
    )  # fmt: skip
    return previous_season_rates(table)


class TestPriors(unittest.TestCase):
    def test_a_season_uses_the_previous_seasons_league(self) -> None:
        table = pd.DataFrame(
            {"season": [2023, 2023, 2024, 2024], "pitch_class": ["FF", "SL"] * 2,
             "pitches": [90.0, 10.0, 10.0, 90.0], "swings": [1.0] * 4, "whiffs": [0.0] * 4}
        )  # fmt: skip
        rates = previous_season_rates(table)
        self.assertGreater(rates[2024].share[0], rates[2024].share[3])  # 2023: mostly FF
        self.assertGreater(rates[2023].share[0], rates[2023].share[3])  # the first season: itself

    def _pitcher_inputs(self, prior_counts: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows = pd.DataFrame({"pitcher": [1], "game_pk": [5], "season": [2024], "count_group": ["first"],
                             "stand": ["R"], "prev1_code": [0]})  # fmt: skip
        prior = pd.DataFrame({"pitcher": [1], "game_pk": [5], "prior_games": [3.0]})
        names = [
            f"n_{k}_{c}"
            for k in ("all", "l", "r", "first", "ahead", "even", "behind", "two_strikes")
            for c in ("ff", "si", "fc", "sl", "st", "cu", "ch", "fs", "other")
        ]
        names += [
            f"n_from_{a}_to_{b}"
            for a in ("ff", "si", "fc", "sl", "st", "cu", "ch", "fs", "other")
            for b in ("ff", "si", "fc", "sl", "st", "cu", "ch", "fs", "other")
        ]
        for name in names:
            prior[name] = prior_counts.get(name, 0.0)
        return rows, prior

    def test_no_history_gives_the_league_mix_at_every_level(self) -> None:
        rows, prior = self._pitcher_inputs({})
        features = pitcher_mix_features(rows, prior, _league())
        for label in ("all", "side", "group", "trans"):
            values = features[
                [
                    f"pm_{label}_{c}"
                    for c in ("ff", "si", "fc", "sl", "st", "cu", "ch", "fs", "other")
                ]
            ]
            np.testing.assert_allclose(values.to_numpy()[0], 1 / 9, atol=1e-6)

    def test_history_moves_the_mix_toward_the_pitcher(self) -> None:
        rows, prior = self._pitcher_inputs(
            {"n_all_ff": 900.0, "n_r_ff": 900.0, "n_first_ff": 900.0}
        )
        features = pitcher_mix_features(
            rows, prior, _league(), PriorSettings(pitcher_strength=100.0)
        )
        self.assertAlmostEqual(features["pm_all_ff"].iloc[0], (900 + 100 / 9) / 1000, places=4)
        total = features[[c for c in features.columns if c.startswith("pm_group_")]].sum(axis=1)
        self.assertAlmostEqual(total.iloc[0], 1.0, places=4)
        self.assertEqual(features["pm_prior_pitches"].iloc[0], 900.0)

    def test_batter_whiff_is_shrunk_toward_the_league(self) -> None:
        rows = pd.DataFrame({"batter": [7], "game_pk": [5], "season": [2024]})
        names = [
            f"n_{k}_{c}"
            for k in ("seen", "swing", "whiff", "vs_l", "vs_r")
            for c in ("ff", "si", "fc", "sl", "st", "cu", "ch", "fs", "other")
        ]
        prior = pd.DataFrame({"batter": [7], "game_pk": [5], **{n: [0.0] for n in names}})
        prior["n_swing_ff"], prior["n_whiff_ff"] = 50.0, 50.0  # whiffs every swing
        features = batter_seen_features(
            rows, prior, _league(), PriorSettings(batter_swing_strength=50.0)
        )
        league_whiff = 11.0 / 54.0  # (10 whiffs + 1) / (50 swings + 4)
        self.assertAlmostEqual(
            features["bs_whiff_ff"].iloc[0], (50 + 50 * league_whiff) / 100, places=4
        )


if __name__ == "__main__":
    unittest.main()
