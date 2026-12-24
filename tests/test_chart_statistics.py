"""The statistics inside the Baseball Analysis page's chart options, checked against scipy and numpy.

The page's JavaScript is shared by every dashboard (``sports_core.dashboard_page``). These tests pull the named
functions out of it, run them in Node, and compare the answers with independent Python ones (scipy's
distribution functions, numpy's least squares, exact binomial sums). They are skipped where Node is absent.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import unittest
from typing import Any, ClassVar

import numpy as np
from scipy import stats

from dashboards import build_baseball_analysis_dashboard as analysis

PAGE = analysis.template()
NODE = shutil.which("node")

PRELUDE = """
const finite = v => typeof v === "number" && Number.isFinite(v);
function sortedNumbers(values) { return values.filter(finite).sort((a, b) => a - b); }
const fmt = v => String(v);
"""
COLORS, ALIASES = re.findall(r"^  team_(?:colors|aliases): ({.*?}),", PAGE, re.M | re.S)[:2]
"""This dashboard's own team colors, which its settings give to the shared page."""
PRELUDE += f"const TEAM_COLORS = {COLORS}, TEAM_ALIASES = {ALIASES};\n"


def _balanced(source: str, start: int, open_char: str, close_char: str) -> int:
    """Index just past the bracket pair that opens at ``start``."""
    depth = 0
    for index in range(start, len(source)):
        if source[index] == open_char:
            depth += 1
        elif source[index] == close_char:
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError("unbalanced")


def extract(name: str) -> str:
    """The source of ``function name`` or ``const name = ...;`` from the page template."""
    source = PAGE
    match = re.search(rf"^(?:function {name}\(|const {name} = )", source, re.MULTILINE)
    if match is None:
        raise KeyError(name)
    if match.group(0).startswith("function"):
        body_start = source.index("{", source.index(")", match.start()))
        return source[match.start() : _balanced(source, body_start, "{", "}")]
    end = match.end()
    depth = 0
    while True:
        char = source[end]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == ";" and depth == 0:
            return source[match.start() : end + 1]
        end += 1


def run(names: list[str], body: str) -> Any:
    """Evaluate ``body`` in Node with the named page functions defined; return its JSON result."""
    script = (
        PRELUDE
        + "\n".join(extract(n) for n in names)
        + f"\nconsole.log(JSON.stringify((() => {{ {body} }})()));"
    )
    done = subprocess.run(
        [NODE or "node", "-e", script], capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


COMMON = ["quantileSorted", "mean", "countFinite"]
T_FUNCTIONS = ["Z975", "T975_SMALL_DF", "tQuantile975", "lgamma", "betaInc", "tTwoSidedP"]


@unittest.skipIf(NODE is None, "node is not installed")
class TestDistributions(unittest.TestCase):
    def test_log_gamma_matches_scipy(self) -> None:
        points = [0.3, 1, 2.5, 7, 50, 1000.5, 20000]
        got = run(["lgamma"], f"return {points}.map(lgamma);")
        for point, value in zip(points, got, strict=True):
            self.assertAlmostEqual(value, math.lgamma(point), delta=1e-9 * max(1.0, abs(value)))

    def test_two_sided_t_p_matches_scipy(self) -> None:
        cases = [(0.5, 3), (2.0, 10), (-3.1, 25), (1.96, 2000), (8.0, 40), (0.0, 7)]
        got = run(T_FUNCTIONS, f"return {json.dumps(cases)}.map(([t, df]) => tTwoSidedP(t, df));")
        for (t, df), value in zip(cases, got, strict=True):
            self.assertAlmostEqual(value, 2 * stats.t.sf(abs(t), df), delta=1e-9)

    def test_normal_cdf_is_close_to_scipy(self) -> None:
        points = [-4, -1.5, -0.2, 0, 0.7, 2.3, 5]
        got = run(["erfc", "normalCdf"], f"return {points}.map(normalCdf);")
        for point, value in zip(points, got, strict=True):
            self.assertAlmostEqual(value, stats.norm.cdf(point), delta=2e-7)


@unittest.skipIf(NODE is None, "node is not installed")
class TestOrderStatisticInterval(unittest.TestCase):
    @staticmethod
    def exact_ranks(n: int, p: float) -> tuple[int | None, int | None]:
        """Largest l with P(Bin <= l-1) <= 0.025 and smallest u with P(Bin <= u-1) >= 0.975."""
        lower = upper = None
        for k in range(n + 1):
            cdf = stats.binom.cdf(k, n, p)
            if cdf <= 0.025:
                lower = k + 1
            if cdf >= 0.975:
                upper = k + 1
                break
        return lower, (upper if upper is not None and upper <= n else None)

    def test_ranks_match_the_exact_binomial(self) -> None:
        cases = [(6, 0.5), (30, 0.5), (200, 0.1), (898, 0.5), (2429, 0.9), (5000, 0.25)]
        got = run(
            ["lgamma", "quantileRanks"],
            f"return {json.dumps(cases)}.map(([n, p]) => quantileRanks(n, p));",
        )
        for (n, p), ranks in zip(cases, got, strict=True):
            lower, upper = self.exact_ranks(n, p)
            self.assertEqual((ranks["l"], ranks["u"]), (lower, upper), (n, p))

    def test_the_interval_covers_the_quantile_at_least_95_percent_of_the_time(self) -> None:
        rng = np.random.default_rng(3)
        n, p, trials = 101, 0.5, 4000
        lower, upper = self.exact_ranks(n, p)
        assert lower is not None and upper is not None
        hits = 0
        for _ in range(trials):
            sample = np.sort(rng.normal(size=n))
            hits += sample[lower - 1] <= 0.0 <= sample[upper - 1]
        self.assertGreaterEqual(hits / trials, 0.94)

    def test_a_sample_too_small_for_the_quantile_has_no_bound(self) -> None:
        got = run(["lgamma", "quantileRanks"], "return quantileRanks(5, 0.5);")
        self.assertIsNone(got["l"])


@unittest.skipIf(NODE is None, "node is not installed")
class TestKernelDensity(unittest.TestCase):
    def test_density_matches_scipy_with_silvermans_bandwidth(self) -> None:
        rng = np.random.default_rng(5)
        data = np.sort(rng.gamma(3.0, 2.0, size=400))
        grid = np.linspace(data.min(), data.max(), 40)
        got = run(
            [*COMMON, "sd", "kernelDensity"],
            f"const d = {data.tolist()}; return kernelDensity(d, {grid.tolist()});",
        )
        spread = min(data.std(ddof=1), (np.quantile(data, 0.75) - np.quantile(data, 0.25)) / 1.34)
        bandwidth = 0.9 * spread * len(data) ** -0.2
        self.assertAlmostEqual(got["bandwidth"], bandwidth, places=10)
        expected = stats.gaussian_kde(data, bw_method=bandwidth / data.std(ddof=1))(grid)
        np.testing.assert_allclose(got["density"], expected, rtol=1e-9)


@unittest.skipIf(NODE is None, "node is not installed")
class TestRegression(unittest.TestCase):
    def test_coefficients_errors_and_p_values_match_numpy_and_scipy(self) -> None:
        rng = np.random.default_rng(11)
        n = 300
        x = rng.normal(size=(n, 3)) * [1.0, 20.0, 0.05] + [0.0, 100.0, 3.0]
        y = 2.0 + x @ [1.5, -0.04, 12.0] + rng.normal(scale=3.0, size=n)
        got = run(
            [*COMMON, "sd", "invertMatrix", *T_FUNCTIONS, "olsFit"],
            f"const x = {x.T.tolist()}; return olsFit(['a', 'b', 'c'], x, {y.tolist()});",
        )
        design = np.column_stack([np.ones(n), x])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ beta
        df = n - 4
        sigma2 = residual @ residual / df
        covariance = sigma2 * np.linalg.inv(design.T @ design)
        errors = np.sqrt(np.diag(covariance))
        t_values = beta / errors
        coefficients = got["coef"]
        np.testing.assert_allclose([c["b"] for c in coefficients], beta, rtol=1e-8)
        np.testing.assert_allclose([c["se"] for c in coefficients], errors, rtol=1e-8)
        np.testing.assert_allclose([c["t"] for c in coefficients], t_values, rtol=1e-8)
        np.testing.assert_allclose(
            [c["p"] for c in coefficients], 2 * stats.t.sf(abs(t_values), df), atol=1e-9
        )
        total = ((y - y.mean()) ** 2).sum()
        self.assertAlmostEqual(got["r2"], 1 - (residual @ residual) / total, places=10)
        self.assertEqual(got["df"], df)

    def test_collinear_predictors_are_reported_not_solved(self) -> None:
        a = [float(v) for v in range(1, 41)]
        got = run(
            [*COMMON, "sd", "invertMatrix", *T_FUNCTIONS, "olsFit"],
            f"const a = {a}; return olsFit(['a', 'b'], [a, a.map(v => 2 * v)], a.map(v => v * v));",
        )
        self.assertIn("collinear", got["error"])

    def test_a_constant_outcome_is_reported_not_printed_as_nan(self) -> None:
        a = [float(v) for v in range(1, 41)]
        got = run(
            [*COMMON, "sd", "invertMatrix", *T_FUNCTIONS, "olsFit"],
            f"const a = {a}; return olsFit(['a'], [a], a.map(() => 3));",
        )
        self.assertIn("outcome does not vary", got["error"])


@unittest.skipIf(NODE is None, "node is not installed")
class TestBinsAndSmoothers(unittest.TestCase):
    def test_binned_means_use_the_same_bins_as_sql_ntile(self) -> None:
        rng = np.random.default_rng(2)
        pairs = np.column_stack([rng.integers(0, 50, size=237), rng.normal(size=237)])
        got = run(["binnedMeans"], f"return binnedMeans({pairs.tolist()}, 40);")
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        ranked = pairs[order]
        size, extra = divmod(len(ranked), 40)
        start = 0
        for bin_index in range(40):
            count = size + (1 if bin_index < extra else 0)
            chunk = ranked[start : start + count]
            start += count
            self.assertAlmostEqual(got[bin_index]["x"], chunk[:, 0].mean(), places=10)
            self.assertAlmostEqual(got[bin_index]["y"], chunk[:, 1].mean(), places=10)

    def test_moving_average_shrinks_its_window_at_the_ends_like_sql(self) -> None:
        values = [3.0, 5.0, 4.0, 9.0, 1.0, 7.0]
        got = run(
            ["movingAverage"],
            f"return movingAverage({[{'x': i, 'y': v} for i, v in enumerate(values)]}, 2);",
        )
        expected = [float(np.mean(values[max(0, i - 2) : i + 3])) for i in range(len(values))]
        np.testing.assert_allclose([p["y"] for p in got], expected)

    def test_weighted_mean_ignores_rows_missing_either_value(self) -> None:
        got = run(["weightedMean"], "return weightedMean([1, 2, null, 4, 5], [1, 0, 3, 3, null]);")
        self.assertAlmostEqual(got["value"], (1 * 1 + 2 * 0 + 4 * 3) / (1 + 0 + 3))
        self.assertEqual(got["n"], 3)


@unittest.skipIf(NODE is None, "node is not installed")
class TestTransforms(unittest.TestCase):
    def test_cumulative_share_and_index(self) -> None:
        series = "[[{y: 2, ci: 1}, {y: 3, ci: 1}, {y: null, ci: null}, {y: 5, ci: 1}], [{y: 4, ci: 1}, {y: 6, ci: 1}]]"
        running = run(
            ["transformPoints"], f"const s = {series}; transformPoints(s, 'cumulative'); return s;"
        )
        self.assertEqual([p["y"] for p in running[0]], [2, 5, None, 10])
        share = run(
            ["transformPoints"], f"const s = {series}; transformPoints(s, 'share'); return s;"
        )
        self.assertAlmostEqual(
            sum(p["y"] for pts in share for p in pts if p["y"] is not None), 100.0
        )
        indexed = run(
            ["transformPoints"], f"const s = {series}; return [transformPoints(s, 'index'), s];"
        )
        self.assertEqual([p["y"] for p in indexed[1][1]], [100, 150])

    def test_a_series_starting_at_zero_cannot_be_indexed(self) -> None:
        script = "const s = [[{y: 0, ci: null}, {y: 2, ci: null}]]; return [transformPoints(s, 'index'), s];"
        got = run(["transformPoints"], script)
        self.assertEqual(got[0], 1)
        self.assertEqual(got[1], [[]])


@unittest.skipIf(NODE is None, "node is not installed")
class TestHexagons(unittest.TestCase):
    def test_every_point_lands_in_its_nearest_hexagon_center(self) -> None:
        rng = np.random.default_rng(9)
        radius = 10.0
        dx, dy = radius * math.sqrt(3), radius * 1.5
        points = rng.uniform(0, 400, size=(600, 2))
        got = run(
            ["hexCell"], f"return {points.tolist()}.map(([x, y]) => hexCell(x, y, {dx}, {dy}));"
        )
        for (x, y), (column, row) in zip(points, got, strict=True):
            center = ((column + (row % 2) / 2) * dx, row * dy)
            own = math.hypot(x - center[0], y - center[1])
            # the nearest center among the cell and its neighbours
            nearest = min(
                math.hypot(x - ((c + (r % 2) / 2) * dx), y - r * dy)
                for r in range(int(row) - 2, int(row) + 3)
                for c in range(int(column) - 3, int(column) + 4)
            )
            self.assertAlmostEqual(own, nearest, places=9)


@unittest.skipIf(NODE is None, "node is not installed")
class TestDistributionOverlays(unittest.TestCase):
    NAMES: ClassVar[list[str]] = ["lgamma", "erfc", "normalCdf", "distributionOverlay"]

    def _overlay(
        self, kind: str, mean: float, variance: float, edges: list[int], width: int
    ) -> Any:
        arguments = {
            "n": 1000, "mean": mean, "variance": variance, "edges": edges, "width": width,
            "integral": True, "lowest": 0,
        }  # fmt: skip
        body = f"return distributionOverlay({json.dumps(kind)}, {json.dumps(arguments)});"
        return run(self.NAMES, body)

    def test_normal_with_continuity_correction_matches_scipy(self) -> None:
        edges = list(range(0, 12))
        got = self._overlay("normal", 4.5, 9.0, edges, 1)["expected"]
        dist = stats.norm(4.5, 3.0)
        want = [1000 * (dist.cdf(k + 0.5) - dist.cdf(k - 0.5)) for k in edges]
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-3)  # erfc is good to 1.2e-7

    def test_negative_binomial_by_method_of_moments_matches_scipy(self) -> None:
        mean, variance = 4.5, 9.0
        r, p = mean**2 / (variance - mean), mean / variance
        got = self._overlay("nbinom", mean, variance, list(range(0, 20, 2)), 2)
        dist = stats.nbinom(r, p)
        want = [1000 * (dist.pmf(k) + dist.pmf(k + 1)) for k in range(0, 20, 2)]
        np.testing.assert_allclose(got["expected"], want, rtol=1e-9, atol=1e-12)
        self.assertAlmostEqual(got["params"]["r"], r)
        self.assertAlmostEqual(got["params"]["p"], p)

    def test_negative_binomial_is_refused_without_overdispersion(self) -> None:
        got = self._overlay("nbinom", 4.5, 4.0, [0, 1, 2], 1)
        self.assertNotIn("expected", got)
        self.assertIn("variance above the mean", got["reason"])


@unittest.skipIf(NODE is None, "node is not installed")
class TestTeamColours(unittest.TestCase):
    NAMES: ClassVar[list[str]] = [
        "hexChannels", "linearRgb", "luminance", "contrastRatio",
    ]  # fmt: skip

    def test_the_table_has_thirty_teams_with_two_hex_colors_each(self) -> None:
        teams = run(self.NAMES, "return TEAM_COLORS;")
        self.assertEqual(len(teams), 30)
        for name, pair in teams.items():
            self.assertEqual(len(pair), 2, name)
            for color in pair:
                self.assertRegex(color, r"^#[0-9A-F]{6}$", name)

    def test_contrast_matches_the_wcag_definition(self) -> None:
        got = run(
            self.NAMES,
            'return [contrastRatio("#000000", "#ffffff"), contrastRatio("#777777", "#ffffff")];',
        )
        self.assertAlmostEqual(got[0], 21.0)
        self.assertAlmostEqual(got[1], 4.478, places=2)  # the well-known 4.48:1 for #777 on white

    def test_every_alias_points_at_a_listed_team(self) -> None:
        got = run(
            self.NAMES, "return Object.values(TEAM_ALIASES).every(name => name in TEAM_COLORS);"
        )
        self.assertTrue(got)


@unittest.skipIf(NODE is None, "node is not installed")
class TestTeamColorAssignment(unittest.TestCase):
    NAMES: ClassVar[list[str]] = [
        "hexChannels", "linearRgb", "luminance", "contrastRatio", "PALETTE_BAND", "PALETTE_CHROMA_FLOOR",
        "PALETTE_CVD_TARGET", "PALETTE_NORMAL_FLOOR", "PALETTE_CONTRAST_MIN", "MACHADO", "oklab", "colorDistance",
        "colorsSeparate", "colorFitsTheme", "teamPair", "assignTeamColors",
    ]  # fmt: skip
    DARK = "#1a1a19"
    SLOTS: ClassVar[list[str]] = [
        "#3987E5",
        "#D95926",
        "#199E70",
        "#C98500",
        "#D55181",
        "#00A300",
        "#9085E9",
        "#E66767",
    ]

    def _assign(
        self, background: str, names: list[str], extra: list[dict[str, str]] | None = None
    ) -> dict[str, Any]:
        entities = [{"name": n, "base": None} for n in names] + (extra or [])
        body = (
            f"const r = assignTeamColors({json.dumps(entities)}, {json.dumps(background)}, {json.dumps(self.SLOTS)});"
            " return { colors: Object.fromEntries(r.colors), own: r.own };"
        )
        return dict(run(self.NAMES, body))

    def _separate(self, first: str, second: str) -> bool:
        return bool(run(self.NAMES, f'return colorsSeparate("{first}", "{second}");'))

    def test_every_color_on_the_chart_is_distinct_from_every_other(self) -> None:
        teams = list(run(self.NAMES, "return Object.keys(TEAM_COLORS);"))[:6]
        for background in (self.DARK, "#fcfcfb"):
            got = self._assign(background, teams)
            used = [c for c in got["colors"].values() if c]
            self.assertEqual(len(used), len(set(used)))
            for first in used:
                for second in used:
                    if first != second and not (
                        first in self.SLOTS and second in self.SLOTS
                    ):  # the page's own palette is its own
                        self.assertTrue(self._separate(first, second), (first, second))

    def test_the_answer_does_not_depend_on_the_order_of_the_series(self) -> None:
        names = [
            "Boston Red Sox",
            "New York Yankees",
            "Los Angeles Dodgers",
            "Chicago Cubs",
            "Miami Marlins",
        ]
        forward, backward = self._assign(self.DARK, names), self._assign(self.DARK, names[::-1])
        self.assertEqual(forward["own"], backward["own"])
        own = {n for n, c in forward["colors"].items() if c not in self.SLOTS}
        self.assertEqual(own, {n for n, c in backward["colors"].items() if c not in self.SLOTS})

    def test_a_team_color_that_does_not_fit_the_theme_falls_back_to_a_default_slot(self) -> None:
        got = self._assign(
            self.DARK, ["Chicago White Sox"]
        )  # near-black first color, pale gray second
        self.assertEqual(got["own"], 0)
        self.assertIn(got["colors"]["Chicago White Sox"], self.SLOTS)

    def test_a_non_team_series_keeps_its_color_and_teams_stay_clear_of_it(self) -> None:
        got = self._assign(
            self.DARK,
            ["Atlanta Braves", "Houston Astros"],
            [{"name": "Other", "base": self.SLOTS[3]}],
        )
        self.assertNotIn("Other", got["colors"])
        for color in got["colors"].values():
            self.assertNotEqual(color, self.SLOTS[3])
            self.assertTrue(self._separate(color, self.SLOTS[3]))


if __name__ == "__main__":
    unittest.main()
