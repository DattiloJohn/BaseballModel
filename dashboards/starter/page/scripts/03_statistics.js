/* The arithmetic: averages, medians, spreads, trend lines and how certain an average is.
   Nothing here draws anything; the chart files call it. */
// ---------------------------------------------------------------- statistics
const finite = v => typeof v === "number" && Number.isFinite(v);
function quantileSorted(s, p) {
  if (!s.length) return null;
  const i = (s.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i);
  return s[lo] + (s[hi] - s[lo]) * (i - lo);
}
function sortedNumbers(values) { return values.filter(finite).sort((a, b) => a - b); }
function mean(v) { let s = 0, n = 0; for (const x of v) if (finite(x)) { s += x; n++; } return n ? s / n : null; }
function countFinite(v) { let n = 0; for (const x of v) if (finite(x)) n++; return n; }

// 95% intervals of a mean: Wilson for a 0/1 column (a proportion), Student's t otherwise.
const Z975 = 1.959963984540054;
const T975_SMALL_DF = [NaN, 12.706204736174698, 4.302652729749464, 3.182446305284263, 2.776445105197799,
  2.570581835636314, 2.446911851144969, 2.364624251592785, 2.306004135204166, 2.262157162798205, 2.228138851986274];
/** The 0.975 quantile of Student's t: exact below 11 degrees of freedom, a Cornish-Fisher expansion above. */
function tQuantile975(df) {
  if (!(df >= 1)) return NaN;
  if (df < T975_SMALL_DF.length) return T975_SMALL_DF[Math.floor(df)];
  const z = Z975, z2 = z * z;
  const g1 = (z2 + 1) * z / 4;
  const g2 = ((5 * z2 + 16) * z2 + 3) * z / 96;
  const g3 = (((3 * z2 + 19) * z2 + 17) * z2 - 15) * z / 384;
  const g4 = ((((79 * z2 + 776) * z2 + 1482) * z2 - 1920) * z2 - 945) * z / 92160;
  return z + g1 / df + g2 / df ** 2 + g3 / df ** 3 + g4 / df ** 4;
}
/** ``{n, mean, lo, hi, kind}`` of the finite values; no bounds below two values. */
function meanInterval(values) {
  let n = 0, total = 0, binary = true;
  for (const x of values) if (finite(x)) { n++; total += x; if (x !== 0 && x !== 1) binary = false; }
  if (!n) return null;
  const m = total / n;
  if (n < 2) return { n, mean: m, lo: null, hi: null, kind: null };
  if (binary) {
    const z2 = Z975 * Z975, d = 1 + z2 / n;
    const centre = (m + z2 / (2 * n)) / d;
    const half = Z975 * Math.sqrt(m * (1 - m) / n + z2 / (4 * n * n)) / d;
    return { n, mean: m, lo: centre - half, hi: centre + half, kind: "wilson" };
  }
  let squares = 0;
  for (const x of values) if (finite(x)) squares += (x - m) ** 2;
  const se = Math.sqrt(squares / (n - 1) / n), t = tQuantile975(n - 1);
  return { n, mean: m, lo: m - t * se, hi: m + t * se, kind: "t" };
}
const THIN_N = 30;   // groups with fewer values are drawn lighter
function intervalText(ci) { return ci && ci.lo !== null ? ` (95% CI ${fmt(ci.lo)} to ${fmt(ci.hi)})` : ""; }
/** Widen the value axis so every interval fits. */
function fitIntervals(opts, bands, axis) {
  const lows = bands.flat().filter(b => b && b[0] !== null).map(b => b[0]);
  const highs = bands.flat().filter(b => b && b[1] !== null).map(b => b[1]);
  if (!lows.length) return;
  opts.scales[axis].suggestedMin = Math.min(...lows);
  opts.scales[axis].suggestedMax = Math.max(...highs);
}
function intervalSql(y) {
  const c = q(y);
  return `avg(${c}) AS value, stddev_samp(${c}) AS sd, count(${c}) AS n,\n       avg(${c}) - 1.96 * stddev_samp(${c}) / sqrt(count(${c})) AS lo_95,   -- the page uses t below 1,000 values and Wilson for 0/1 columns\n       avg(${c}) + 1.96 * stddev_samp(${c}) / sqrt(count(${c})) AS hi_95`;
}

function sd(v) {
  const m = mean(v); if (m === null) return null;
  let s = 0, n = 0; for (const x of v) if (finite(x)) { s += (x - m) ** 2; n++; }
  return n > 1 ? Math.sqrt(s / (n - 1)) : null;
}
const AGGREGATIONS = {
  count: { label: "Count of rows", sql: () => "count(*)", fn: v => v.length },
  mean: { label: "Mean", sql: y => `avg(${y})`, fn: mean },
  median: { label: "Median", sql: y => `median(${y})`, fn: v => quantileSorted(sortedNumbers(v), 0.5) },
  p10: { label: "10th percentile", sql: y => `quantile_cont(${y}, 0.1)`, fn: v => quantileSorted(sortedNumbers(v), 0.1) },
  p25: { label: "25th percentile", sql: y => `quantile_cont(${y}, 0.25)`, fn: v => quantileSorted(sortedNumbers(v), 0.25) },
  p75: { label: "75th percentile", sql: y => `quantile_cont(${y}, 0.75)`, fn: v => quantileSorted(sortedNumbers(v), 0.75) },
  p90: { label: "90th percentile", sql: y => `quantile_cont(${y}, 0.9)`, fn: v => quantileSorted(sortedNumbers(v), 0.9) },
  sum: { label: "Sum", sql: y => `sum(${y})`, fn: v => { let s = 0, n = 0; for (const x of v) if (finite(x)) { s += x; n++; } return n ? s : null; } },
  min: { label: "Minimum", sql: y => `min(${y})`, fn: v => { const s = sortedNumbers(v); return s.length ? s[0] : null; } },
  max: { label: "Maximum", sql: y => `max(${y})`, fn: v => { const s = sortedNumbers(v); return s.length ? s[s.length - 1] : null; } },
  sd: { label: "Standard deviation", sql: y => `stddev_samp(${y})`, fn: sd },
};
function pearson(xs, ys) {
  let n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i], y = ys[i];
    if (!finite(x) || !finite(y)) continue;
    n++; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
  }
  if (n < 3) return { n, r: null };
  const cov = sxy - sx * sy / n, vx = sxx - sx * sx / n, vy = syy - sy * sy / n;
  if (vx <= 0 || vy <= 0) return { n, r: null };
  const slope = cov / vx;
  return { n, r: cov / Math.sqrt(vx * vy), slope, intercept: (sy - slope * sx) / n };
}

// ---------------------------------------------------------------- more statistics
/** ln Γ(z) (Lanczos, g = 7): exact to about 1e-14, enough for binomial and negative binomial probabilities. */
function lgamma(z) {
  if (z < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * z))) - lgamma(1 - z);
  z -= 1;
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  let a = c[0];
  const t = z + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
}
/** erfc to about 1e-7 (Numerical Recipes Chebyshev fit) and the normal distribution function built on it. */
function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}
const normalCdf = z => 0.5 * erfc(-z / Math.SQRT2);
/**
 * Rows expected in each histogram bin under a fitted distribution.
 * Normal: mean and sample SD; whole-number bins cover k - 0.5 to k + 0.5 (continuity correction).
 * Negative binomial: method of moments (r = m² / (v - m), p = m / v), only for whole numbers from 0 up
 * whose sample variance exceeds the mean; a bin of `width` whole numbers sums the probabilities of each.
 */
function distributionOverlay(kind, { n, mean: m, variance, edges, width, integral, lowest }) {
  if (!(variance > 0)) return { reason: "the column does not vary" };
  if (kind === "normal") {
    const sdev = Math.sqrt(variance), half = integral ? 0.5 : 0;
    return { expected: edges.map(e => n * (normalCdf((e + width - half - m) / sdev) - normalCdf((e - half - m) / sdev))), params: { mean: m, sd: sdev } };
  }
  if (!integral || lowest < 0) return { reason: "a negative binomial needs whole numbers, none below 0" };
  if (!(variance > m)) return { reason: `a negative binomial needs a variance above the mean (here ${fmt(variance)} against ${fmt(m)})` };
  const r = m * m / (variance - m), p = m / variance;
  const logPmf = k => lgamma(k + r) - lgamma(k + 1) - lgamma(r) + r * Math.log(p) + k * Math.log1p(-p);
  return { expected: edges.map(e => { let s = 0; for (let k = e; k < e + width; k++) s += Math.exp(logPmf(k)); return n * s; }), params: { r, p } };
}
/** The regularized incomplete beta function I_x(a, b) by a continued fraction. */
function betaInc(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  const cf = (xx, aa, bb) => {
    let c = 1, d = 1 - (aa + bb) * xx / (aa + 1);
    if (Math.abs(d) < 1e-300) d = 1e-300;
    d = 1 / d;
    let h = d;
    for (let m = 1; m <= 300; m++) {
      const m2 = 2 * m;
      let an = m * (bb - m) * xx / ((aa + m2 - 1) * (aa + m2));
      d = 1 + an * d; if (Math.abs(d) < 1e-300) d = 1e-300;
      c = 1 + an / c; if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d; h *= d * c;
      an = -(aa + m) * (aa + bb + m) * xx / ((aa + m2) * (aa + m2 + 1));
      d = 1 + an * d; if (Math.abs(d) < 1e-300) d = 1e-300;
      c = 1 + an / c; if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d;
      const delta = d * c;
      h *= delta;
      if (Math.abs(delta - 1) < 1e-14) break;
    }
    return h;
  };
  return x < (a + 1) / (a + b + 2) ? front * cf(x, a, b) / a : 1 - Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x)) * cf(1 - x, b, a) / b;
}
/** Two-sided p-value of a t statistic with ``df`` degrees of freedom. */
const tTwoSidedP = (t, df) => betaInc(df / (df + t * t), df / 2, 0.5);

/** Ranks l and u (1-based; null where the sample is too small) of the sorted sample whose values bracket the
    population p-quantile with at least 95% confidence: the number of values below it is Binomial(n, p). */
function quantileRanks(n, p) {
  const logPmf = k => lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * Math.log(p) + (n - k) * Math.log(1 - p);
  let cdf = 0, lower = null, upper = null;
  for (let k = 0; k <= n; k++) {
    cdf += Math.exp(logPmf(k));
    if (cdf <= 0.025) lower = k + 1;
    if (cdf >= 0.975) { upper = k + 1; break; }
  }
  return { l: lower, u: upper !== null && upper <= n ? upper : null };
}
/** The exact order-statistic interval of the p-quantile of ``sorted``. */
function quantileInterval(sorted, p) {
  const n = sorted.length;
  if (n < 2) return null;
  const { l, u } = quantileRanks(n, p);
  return { n, lo: l === null ? null : sorted[l - 1], hi: u === null ? null : sorted[u - 1], l, u, kind: "order" };
}
const BOOTSTRAP_RESAMPLES = 400, BOOTSTRAP_SEED = 20261205, BOOTSTRAP_MAX_VALUES = 60000;
/** Percentile bootstrap interval of ``stat``: a seeded generator, so the same data always draws the same one. */
function bootstrapInterval(values, stat) {
  const v = values.filter(finite), n = v.length;
  if (n < 2) return null;
  let s = BOOTSTRAP_SEED;
  const rnd = () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296;
  const draws = [], sample = new Array(n);
  for (let b = 0; b < BOOTSTRAP_RESAMPLES; b++) {
    for (let i = 0; i < n; i++) sample[i] = v[Math.floor(rnd() * n)];
    const x = stat(sample);
    if (finite(x)) draws.push(x);
  }
  if (draws.length < BOOTSTRAP_RESAMPLES / 2) return null;
  draws.sort((a, b) => a - b);
  return { n, lo: quantileSorted(draws, 0.025), hi: quantileSorted(draws, 0.975), kind: "bootstrap" };
}
/** Gaussian kernel density of ``sorted`` at each grid point, with Silverman's bandwidth (0.9 · min(sd, IQR/1.34) · n^-1/5). */
function kernelDensity(sorted, grid) {
  const n = sorted.length, m = mean(sorted), s = sd(sorted) ?? 0;
  const iqr = quantileSorted(sorted, 0.75) - quantileSorted(sorted, 0.25);
  const spread = Math.min(s, iqr / 1.34) || s || 1;
  const h = 0.9 * spread * n ** -0.2;
  const out = grid.map(g => {
    let t = 0;
    for (let i = 0; i < n; i++) { const z = (g - sorted[i]) / h; t += Math.exp(-0.5 * z * z); }
    return t / (n * h * Math.sqrt(2 * Math.PI));
  });
  return { density: out, bandwidth: h, mean: m };
}

