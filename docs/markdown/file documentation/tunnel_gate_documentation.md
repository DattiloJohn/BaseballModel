# `src.tunnel_gate`

## Purpose

Tunnel gate — does a pitch's tunnel with the previous pitch predict how it fares?

Tunneling claims a pitch works better when it shares the previous pitch's path up to the
hitter's commit point and splits off afterwards. The start-level tunnel scores
(``pitch_tunnel``) correlate only weakly with strikeouts and add nothing to the win model,
so before any tunneling rebuild this gate asks the question at the pitch level, with
nested models on consecutive pitches of the same plate appearance:

* **current**  — the pitch's own shape, release, location, count and platoon side
  (what Stuff+ and Location+ see);
* **sequence** — plus plain sequencing: the previous pitch type and the change in speed,
  movement and plate location from it;
* **tunnel**   — plus the tunnel geometry of the pair: separation at release, at the
  commit point and at the plate, late break and the late-break ratio ``pitch_tunnel``
  scores.

Each model is a LightGBM classifier fitted on pairs from seasons up to
``GRADER_LAST_TRAINING_SEASON`` and scored by log loss on the later seasons, for three
outcomes of the second pitch: whiff per swing, chase (swing at a pitch outside the
zone) and called-strike-plus-whiff. The gain of *tunnel* over *sequence* carries a
95% interval from a bootstrap over game dates. **The gate passes** when that interval
lies below zero for at least one outcome; otherwise tunneling adds nothing a model
cannot already see and the tunnel features should be dropped rather than rebuilt.

Nothing is written to the warehouse.

CLI
---
    python -m src.tunnel_gate   # fit, score and print the gate report

## Constants

### `logger`

```python
logger = get_logger(__name__)
```

### `CURRENT_FEATURES`

```python
CURRENT_FEATURES: Final[tuple[str, ...]] = ('velo', 'spin', 'ext', 'pfx_x_adj', 'pfx_z', 'rel_x_adj', 'rel_z', 'plate_x_adj', 'plate_z_norm', 'balls', 'strikes', 'same_hand', 'pitch_type')
```

The second pitch's own inputs (handedness-mirrored, as in the graders).

### `SEQUENCE_FEATURES`

```python
SEQUENCE_FEATURES: Final[tuple[str, ...]] = ('prev_pitch_type', 'same_type', 'velo_change', 'pfx_x_change', 'pfx_z_change', 'plate_x_change', 'plate_z_change')
```

How the pitch differs from the one before it, with no trajectory geometry.

### `TUNNEL_FEATURES`

```python
TUNNEL_FEATURES: Final[tuple[str, ...]] = ('release_sep', 'commit_sep', 'plate_sep', 'late_break', 'tunnel_ratio')
```

The pair's tunnel geometry (feet), as ``pitch_tunnel`` measures it for average shapes.

### `CATEGORICAL_FEATURES`

```python
CATEGORICAL_FEATURES: Final[tuple[str, ...]] = ('pitch_type', 'prev_pitch_type')
```

### `FEATURE_SETS`

```python
FEATURE_SETS: Final[dict[str, tuple[str, ...]]] = {'current': CURRENT_FEATURES, 'sequence': CURRENT_FEATURES + SEQUENCE_FEATURES, 'tunnel': CURRENT_FEATURES + SEQUENCE_FEATURES + TUNNEL_FEATURES}
```

Nested models: each adds one block to the one before.

### `OUTCOMES`

```python
OUTCOMES: Final[dict[str, tuple[str, str]]] = {'whiff_per_swing': ('is_swing', 'is_whiff'), 'chase': ('out_of_zone and is_decision', 'is_swing'), 'csw': ('is_decision', 'is_csw')}
```

Outcome -> (``DataFrame.query`` row filter, 0/1 label), on columns of :func:`pitch_pairs_sql`.

### `GATE_MODEL_PARAMS`

```python
GATE_MODEL_PARAMS: Final[LightGBMParams] = LightGBMParams(objective='binary', n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=17)
```

### `TRAINING_SAMPLE_ROWS`

```python
TRAINING_SAMPLE_ROWS: Final[int] = 1500000
```

Cap on training pairs per outcome (RAM/CPU); every holdout pair is scored.

### `SAMPLE_RANDOM_STATE`

```python
SAMPLE_RANDOM_STATE: Final[int] = 17
```

### `BOOTSTRAP_DRAWS`

```python
BOOTSTRAP_DRAWS: Final[int] = 1000
```

## Classes

### `ModelComparison`

Holdout log loss of two nested models and the bootstrap interval of their difference.

*Bases:* `BaseModel`

**Fields:**

- `base: str`
- `candidate: str`
- `mean_difference: float` — Candidate − base holdout log loss per pitch (negative = the candidate is better).
- `ci_low: float`
- `ci_high: float`

### `OutcomeGate`

The three nested models for one outcome.

*Bases:* `BaseModel`

**Fields:**

- `outcome: str`
- `training_pairs: int`
- `holdout_pairs: int`
- `holdout_base_rate: float`
- `log_loss: dict[str, float]` — Holdout log loss per feature set.
- `sequence_vs_current: ModelComparison`
- `tunnel_vs_sequence: ModelComparison`

#### `tunnel_helps`

```python
def tunnel_helps(self) -> bool
```

The tunnel block lowers holdout log loss with the whole interval below zero.

### `TunnelGateReport`

Every outcome's comparison and the overall verdict.

*Bases:* `BaseModel`

**Fields:**

- `outcomes: list[OutcomeGate]`

#### `passes`

```python
def passes(self) -> bool
```

Tunneling earns a rebuild when it helps at least one outcome.

## Functions

### `pitch_pairs_sql`

```python
def pitch_pairs_sql() -> SqlText
```

One row per pitch with a previous pitch in the same plate appearance.

Both pitches need a full trajectory fit. The second pitch carries the outcome flags;
the separations use the raw (unmirrored) coordinates, since both pitches come from
the same pitcher. Rows come back in pitch order, so a sample drawn from them is
reproducible.

### `load_pitch_pairs`

```python
def load_pitch_pairs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame
```

The pair frame, with pitch-type categories fixed by the training seasons.

### `binary_log_loss`

```python
def binary_log_loss(labels: NDArray[np.int_], probabilities: NDArray[np.float64]) -> NDArray[np.float64]
```

Per-row log loss, with probabilities clipped away from 0 and 1.

### `date_block_interval`

```python
def date_block_interval(differences: NDArray[np.float64], dates: NDArray[np.datetime64], draws: int = BOOTSTRAP_DRAWS, seed: int = SAMPLE_RANDOM_STATE) -> tuple[float, float]
```

95% interval of the mean per-row difference, resampling whole game dates.

Pitches on one date share umpires, weather and lineups, so dates are the resampling
unit rather than pitches.

### `evaluate_outcome`

```python
def evaluate_outcome(pairs: pd.DataFrame, outcome: str) -> OutcomeGate
```

Fit the nested models for ``outcome`` on the training seasons, score the rest.

### `evaluate`

```python
def evaluate(connection: duckdb.DuckDBPyConnection) -> TunnelGateReport
```

Run the gate for every outcome (read-only).

### `format_report`

```python
def format_report(report: TunnelGateReport) -> str
```

The gate report as a plain-text table.

### `main`

```python
def main(argv: list[str] | None = None) -> int
```

Command-line entry point.
