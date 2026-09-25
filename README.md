# CLMM Challenge

Build a Python strategy for a Uniswap-V3-style concentrated-liquidity market.
Earn trading fees, manage inventory and rebalancing costs, and compare your
strategy with reference policies using public practice seeds.

## Getting started

From this directory, install with Python 3.11 or newer. NumPy and Gymnasium are
included.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
cp examples/submission_template.py my_agent.py
.venv/bin/python -m clmm_challenge.evaluate --agent my_agent.py
```

The evaluator runs 100 paths per public seed (`42`, `314`, `2718`) and writes
`results/leaderboard.csv`. Useful options:

| Option | Purpose |
|---|---|
| `--submissions-dir submissions` | Evaluate every Python file in a directory; replaces `--agent` |
| `--seeds 42` | Run a single seed for quicker feedback |
| `--no-baselines` | Skip the reference policies |
| `--output results/practice.csv` | Choose the CSV output path |

Reference policies live in [examples/baselines.py](examples/baselines.py):
`CashAgent` stays in cash, `DeployOnceAgent` deploys once and holds, and
`PeriodicAgent` rebalances every 100 steps. The evaluator includes all three
by default. Both LP baselines use the maximum symmetric range, ±400 ticks.

Local evaluation executes strategy files on your machine: run only code you
trust. Hosted submissions run in an isolated sandbox.

## Agent interface

Submit one Python file, at most **64 KiB**, defining a top-level `Agent` class
with `__init__(self, config)` and `get_action(self, state)`. NumPy and the standard
library imports allowed by the hosted sandbox are available. Training libraries
and external data files are not part of the challenge runtime.

The [starter](examples/submission_template.py) deploys a symmetric ±50-tick range
at step 0, rebalances every 100 steps, and holds in between. Tune `self.width`
(the half-width, from 1 to `config.tau = 400`) and `self.rebalance_every`.

`config` is a detached namespace of public scalar scenario parameters. It never
contains the live environment, private market seed, or simulation RNG. It includes
the public `policy_seed` used for reproducible policy randomness.

### Actions

At each simulation step, return a finite numeric array of shape
`(num_trajectories, 3)`, with one row per path:

| Column | Meaning |
|---|---|
| `lower_offset` | Ticks below or above the current pool tick, rounded and clipped to `[-400, 399]` |
| `upper_offset` | Ticks below or above the current pool tick, rounded and clipped to `[-399, 400]` |
| `hold_flag` | Positive: keep the existing absolute range; zero or negative: deploy or rebalance |

The engine corrects invalid bound ordering. Positions can span up to 800 ticks.

Each path can hold at most one LP position. Deployment invests all available
wealth; rebalancing collects accrued fees and reinvests all remaining wealth
after costs. Holding before the first deployment keeps the initial capital in
token1 cash. There is no separate withdrawal-to-cash action: once deployed,
holding keeps the existing position and rebalancing replaces it.

### Observations

The observation contains only the following copied arrays, each of shape `(num_trajectories,)`:

| Field | Meaning |
|---|---|
| `sqrt_price` | Square root of pool price; square it to obtain price |
| `current_tick` | Current absolute pool tick |
| `midprice` | External reference price |
| `time` | Elapsed simulation time |
| `lp_tick_lower`, `lp_tick_upper` | Absolute LP range bounds |
| `lp_ever_deployed` | Whether liquidity has previously been deployed |
| `gas_cost` | Rebalance cost |
| `portfolio_value` | Wealth marked at the external reference price |
| `lp_token0_amount` | Token0 units in the LP position, excluding unclaimed fees |

### Reproducible randomness

Randomized strategies must be reproducible. The public `config.policy_seed` is
**0**, independent of every private market seed. Python's global `random` and
NumPy's global RNG are seeded before source execution. Seed independent RNGs
explicitly:

```python
self.rng = np.random.default_rng(config.policy_seed)
```

Avoid unseeded generators, entropy, and wall-clock time in decisions. Local
practice reloads source and resets policy randomness for each market seed,
including module-level initialization.

## Market configuration

Local practice and the hosted v1 engine use the same fixed parameters. Each step
advances time by `0.0001`; volatility and baseline arrival rate remain constant.

| Parameter | Value |
|---|---|
| Paths / steps / horizon | 100 / 10,000 / 1.0 |
| Initial price / wealth | 100 / 1,000 token1 |
| Midprice | Geometric Brownian model; drift 0, volatility 0.03 |
| Arrival coefficients per side | Floor 10, baseline 300, liquidity 0, arbitrage 4,000 |
| Liquidity kernel | Beta 0.5, window 10, normalization 1,000,000 |
| Price impact | Liquidity-depth; fixed gross trade notional 250 token1 |
| Depth window / minimum depth | 15 / 1e-12 |
| Ticks / spacing / background liquidity | 2,500 / 1.0001 / 30,000 per tick interval |
| LP offset limit | ±400 ticks |
| Pool fee | 0.003 |
| Gas / additional rebalance swap fee | 2 / 0 |
| Reward | Change in portfolio value (PnL); no inventory penalty |

Background liquidity is uniform across the tracked intervals, separate from the
agent's capital, and restored on reset. It is measured in Uniswap-style liquidity
units, not token1 cash. The agent starts each path with 1,000 token1 in cash and
adds its own liquidity inside its chosen range when it deploys. The public
`config.background_liquidity` reports the background amount.

The grid is centered on the initial pool tick. A symmetric ±400-tick range spans
approximately 3.92% below to 4.08% above the current pool price.

The simulator uses an Euler midprice update, exact Poisson probability
`1-exp(-intensity*dt)` with at most one arrival per side per step, directional
liquidity-depth impact with stochastic tick rounding, and fee allocation.
Trades consume interval capacities in execution order; the depth window controls
how many intervals are inspected at once, rather than capping the tick movement.
The first deployment is free; subsequent rebalances pay gas. Never deploying
keeps cash and has zero reward.

## Scoring

Each step's reward is `V_next - V_current`. Cumulative reward is therefore final
wealth minus initial wealth. The **score** is mean PnL in token1 over all paths
and seeds; higher is better. **PnL percentage** is `100 * score / initial_wealth`.
Fees and costs already enter wealth; do not deduct them twice. There is no
running or terminal inventory penalty.

### Hosted evaluation

The best valid submission per participant is ranked on the live leaderboard.

Hosted live scoring uses at least **3 private seeds (300 paths)**. After closing,
each participant's best verified live submission is automatically selected for
at least **10 separate unseen final seeds (1,000 paths)**. Each seed is run twice
with fresh agents to verify identical actions and outcomes; the second run does
not add paths or weight to the score. Final results are published together.
Strategies that fail final evaluation are not ranked; no alternate submission
is tried. Infrastructure failures are retried before publication. Equal scores
use earliest submission time, then submission ID.

Hosted feedback includes aggregate scores and error categories. Agent prints
and exception details are not returned; use the local practice evaluator to
debug your strategy.

## Development

Install the test dependencies and run the suite:

```bash
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
```

The simulator is derived from SAiFE_gym's nominal market configuration.
[UPSTREAM.json](UPSTREAM.json) records upstream revisions, source hashes, and
challenge-specific overrides. To also check state/reward parity and shared
market defaults against an upstream checkout, run:

```bash
SAIFE_UPSTREAM_PATH=/path/to/SAiFE_gym .venv/bin/python -m pytest
```

Hosted suites freeze source and configuration fingerprints. Scores from different
configurations are not comparable. Upstream attribution is recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
