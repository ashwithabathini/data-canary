# Data Canary

**A tiny rebuild of Netflix's [Data Canary](https://medium.com/netflix-techblog/the-data-canary-how-netflix-validates-catalog-metadata-18b699d58e36)
(Celina Amados, Netflix Technology Blog), applied to a real data pipeline.**

> Netflix's incident: no code deployed, no config changed — but a corrupted data
> feed silently emptied metadata for a subset of titles and broke playback.
> Their code canaries caught nothing, because the *data* changed, not the code.
> Their fix treats data deployments like code deployments: a permanent baseline
> cluster and a canary cluster serve the same production traffic (~0.2% routed
> through validation), behavioral metrics are compared in real time, and
> publishing is **blocked automatically** when the canary regresses — detection
> in 2.5–4 minutes, inside a single ~10-minute data cycle, with a 10× error
> differential between canary and baseline in controlled failure injection.

This project rebuilds that idea at small scale on real NYC Citi Bike trip data
(the same data behind my Urban Mobility Analytics Platform): before a proposed
data change ships, run it on a canary slice, compare canary vs control
distributions with statistical tests, and PASS / WARN / **BLOCK** the change.

## How it works

```
control slice (10k rows) ──┐
                           ├─► check battery ─► BH correction ─► effect-size
canary slice + change ─────┘        │                              gate
                                    │                    PASS / WARN / BLOCK
        schema · row count · null rates · categorical (chi-square + TVD)
        numeric (KS) · join match rate · duplicates · validity rules
```

Key design choice: a check only counts against the change when it is
significant after **Benjamini-Hochberg correction** across all checks *and* its
**effect size** clears a materiality threshold. With 10,000-row slices,
p-values alone flag trivia; effect sizes keep the gate honest.

For decision speed (Netflix's core constraint), the repo also implements a
**Sequential Probability Ratio Test (SPRT)** for defect rates — it stops as
soon as evidence crosses a boundary instead of waiting for a fixed sample.

## Results (actual runs, real data)

Dataset: NYC Citi Bike, Jan 2025 (300k-row sample) + Dec 2024 (100k) for drift.
Control/canary are disjoint 10,000-row slices from the same month, so sampling
noise is present exactly as in production. 20 reps per cell.

### Corruption injection — BLOCK rate by severity (% of canary rows corrupted)

| Bug | 0.1% | 0.5% | 1% | 5% | 10% |
|---|---|---|---|---|---|
| Schema rename | — | — | — | — | **100%** (total) |
| Duplicated rows | 0% | 0% (100% WARN) | **100%** | 100% | 100% |
| Dropped partition | 0% | 5% | **100%** | 100% | 100% |
| Join-key corruption | 0% | 55% | **100%** | 100% | 100% |
| Null injection | 0% | 55% | **100%** | 100% | 100% |
| Unit change (sec→min) | 0% | 0% | 0% | **100%** | 100% |
| Category remap | 0% | 0% | 0% | **100%** | 100% |
| Lat/lng swap | 0% | 0% | 0% | **100%** | 100% |
| Timezone shift (+5h) | 0% | 0% | 0% | 10% | **95%** |
| Stale/frozen values | 0% | 0% | 0% | 0% (90% WARN) | **100%** |

**Finding:** structural bugs (schema, duplicates, dropped partitions, broken
joins, nulls) are caught at **1% corruption**; distributional bugs need ~5%;
timezone shifts and frozen values are hardest — they preserve marginal shape.
Below 0.5% corruption, a 10k-row canary mostly cannot see the bug: that is the
sensitivity floor, stated plainly.

![Detection curves](results/detection_curves.png)

### Benign changes — false positives (50 reps each)

| Scenario | PASS | WARN | BLOCK |
|---|---|---|---|
| No change (pure sampling noise) | 96% | 4% | **0%** |
| Added column | 100% | 0% | 0% |
| New station opens (0.2% of trips) | 48% | 52% | 0% |
| Natural drift, Dec 2024 → Jan 2025 | 0% | 28% | **72%** |

**Finding:** zero false BLOCKs on clean same-window changes. But a
*month-apart baseline* false-blocks 72% of the time — real seasonal drift
(member share, trip duration, hour mix) exceeds the materiality thresholds.
This is exactly why Netflix runs a permanent baseline cluster on the *same*
traffic instead of comparing against last cycle's snapshot: the baseline must
be same-window, or drift looks like corruption.

![Benign verdicts](results/benign_verdicts.png)

### SPRT — decision speed (defect rate 1% vs 2%, α = β = 5%)

| True defect rate | Avg samples to decision | P(declare regression) |
|---|---|---|
| 0.5% (healthy) | 446 | 0.000 |
| 1.0% (at H0) | 863 | 0.040 |
| 1.5% (midpoint) | 1,301 | 0.557 |
| 2.0% (at H1) | 750 | 0.951 |
| 5.0% (severe) | 128 | 1.000 |
| Fixed-horizon test (same α/β) | 1,552 | — |

SPRT decides a clear regression on **750 samples vs 1,552** fixed-horizon
(~2× faster), and a severe one on 128 (~12×). Error rates land at their
nominal values (4.0% false alarm at H0, 95.1% power at H1, 2,000 trials each).

![SPRT ASN](results/sprt_asn.png)

## Tiny version vs Netflix

| | Netflix Data Canary | This project |
|---|---|---|
| Signal | Behavioral (Starts Per Second) on prod traffic | Distributional checks on data slices |
| Baseline | Permanent cluster, same traffic, sticky canaries | Disjoint same-month control slice |
| Decision | Abort + block publish, 2.5–4 min detection | PASS/WARN/BLOCK gate; SPRT for speed |
| Validation | Controlled failure injection, ~0.2% traffic, 10× error differential | Corruption injection, 0.1–10% severity, detection curves |
| Scale | Catalog metadata, millions of members | 10k-row slices of Citi Bike trips |

## Honest limitations

- **Sensitivity floor:** corruption under ~0.5% of rows is largely invisible at
  a 10k-row canary. Bigger slices or targeted checks (e.g. per-station rates)
  would push the floor down.
- **No behavioral metric:** Netflix's strongest signal was customer behavior
  (SPS), not data shape. This version only sees the data itself.
- **Thresholds are tuned on one dataset** and one month; the drift result shows
  they do not transfer across time windows without a same-window baseline.
- Timezone/frozen-value bugs need dedicated checks (hour-of-day profiles,
  value-cardinality monitors) beyond generic distribution tests.

## Run it

```bash
pip install -r requirements.txt
python scripts_prepare_data.py   # rebuild data/ samples from Citi Bike CSVs
python run_canary.py             # full suite -> results/ + charts (~2 min)
python -m pytest tests/ -q       # 15 tests
```

Use the gate directly:

```python
from data_canary import evaluate
decision = evaluate(control_df, canary_df, reference_keys=station_ids)
print(decision.verdict, decision.reasons)
```

## Layout

- `data_canary/checks.py` — statistical checks (KS, chi-square/TVD, proportion
  z-tests, join-match, duplicates, validity) + Benjamini-Hochberg from scratch
- `data_canary/gate.py` — PASS/WARN/BLOCK decision with materiality thresholds
- `data_canary/sprt.py` — Wald SPRT + fixed-horizon comparison
- `data_canary/corruptions.py` — 10 bug injections + benign changes
- `data_canary/experiments.py` / `charts.py` — suites and figures
- `results/` — summary.json, detection CSV, charts from the runs above
