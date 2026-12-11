"""Corruption-injection + benign-change + SPRT experiments on real Citi Bike data.

Design: control and canary are disjoint 10,000-row slices drawn from the
same month, so sampling noise is present exactly as in production. The
proposed change is applied to the canary slice only; the gate decides
PASS / WARN / BLOCK. Detection = BLOCK (WARN reported separately).
"""
import json
import numpy as np
import pandas as pd
from . import corruptions as cor
from .gate import evaluate
from .sprt import simulate, fixed_horizon_n

SLICE = 10_000
SEVERITIES = [0.001, 0.005, 0.01, 0.05, 0.10]
REPS = 20


def load(month="jan2025"):
    return pd.read_csv(f"data/{month}_sample.csv.gz", low_memory=False)


def _slices(pool, rng):
    idx = rng.permutation(len(pool))
    return (pool.iloc[idx[:SLICE]].reset_index(drop=True),
            pool.iloc[idx[SLICE:2 * SLICE]].reset_index(drop=True))


def run_corruption_suite(pool, reference_keys, reps=REPS, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for name, fn in cor.CORRUPTIONS.items():
        sevs = [1.0] if name == "schema_rename" else SEVERITIES
        for sev in sevs:
            verdicts = []
            for _ in range(reps):
                control, canary = _slices(pool, rng)
                bad = fn(canary, sev, rng)
                verdicts.append(evaluate(control, bad, reference_keys).verdict)
            rows.append({
                "bug": name, "severity": sev, "reps": reps,
                "block_rate": np.mean([v == "BLOCK" for v in verdicts]),
                "warn_rate": np.mean([v == "WARN" for v in verdicts]),
                "pass_rate": np.mean([v == "PASS" for v in verdicts]),
            })
            print(f"{name:22s} sev={sev:<6} BLOCK={rows[-1]['block_rate']:.0%} "
                  f"WARN={rows[-1]['warn_rate']:.0%}")
    return pd.DataFrame(rows)


def run_benign_suite(pool_jan, pool_dec, reference_keys, reps=50, seed=123):
    rng = np.random.default_rng(seed)
    scenarios = {}

    def tally(name, verdicts):
        scenarios[name] = {
            "reps": len(verdicts),
            "pass_rate": float(np.mean([v == "PASS" for v in verdicts])),
            "warn_rate": float(np.mean([v == "WARN" for v in verdicts])),
            "block_rate": float(np.mean([v == "BLOCK" for v in verdicts])),
        }
        print(f"benign {name:28s} PASS={scenarios[name]['pass_rate']:.0%} "
              f"WARN={scenarios[name]['warn_rate']:.0%} "
              f"BLOCK={scenarios[name]['block_rate']:.0%}")

    # 1. No change at all (pure sampling noise) -> false-positive rate
    tally("no_change", [evaluate(*_slices(pool_jan, rng), reference_keys).verdict
                        for _ in range(reps)])
    # 2. Natural month-to-month drift: Dec control vs Jan canary
    verdicts = []
    for _ in range(reps):
        control, _ = _slices(pool_dec, rng)
        _, canary = _slices(pool_jan, rng)
        verdicts.append(evaluate(control, canary, reference_keys).verdict)
    tally("natural_drift_dec_to_jan", verdicts)
    # 3. New station opens (0.2% of trips)
    verdicts = []
    for _ in range(reps):
        control, canary = _slices(pool_jan, rng)
        verdicts.append(evaluate(control, cor.benign_new_station(canary, 0.002, rng),
                                 reference_keys).verdict)
    tally("new_station_0.2pct", verdicts)
    # 4. Added column
    verdicts = []
    for _ in range(reps):
        control, canary = _slices(pool_jan, rng)
        verdicts.append(evaluate(control, cor.benign_added_column(canary, 1.0, rng),
                                 reference_keys).verdict)
    tally("added_column", verdicts)
    return scenarios


def run_sprt_suite():
    """Defect-rate SPRT: p0=1% healthy vs p1=2% regressed, alpha=beta=5%."""
    out = {}
    for label, p in [("healthy_p=0.005", 0.005), ("at_p0=0.01", 0.01),
                     ("midpoint_p=0.015", 0.015), ("regressed_p=0.02", 0.02),
                     ("severe_p=0.05", 0.05)]:
        out[label] = simulate(p, trials=2000, seed=42)
        r = out[label]
        print(f"SPRT {label:20s} ASN={r['asn_mean']:.0f} median={r['asn_median']:.0f} "
              f"P(H1)={r['frac_H1']:.3f} fixed_n={r['fixed_n']}")
    out["fixed_horizon_n"] = fixed_horizon_n(0.01, 0.02)
    return out


def main():
    pool_jan, pool_dec = load("jan2025"), load("dec2024")
    reference_keys = set(pool_jan["start_station_id"].dropna().unique())
    print(f"Jan pool={len(pool_jan)} Dec pool={len(pool_dec)} "
          f"stations={len(reference_keys)} slice={SLICE}")
    corruption = run_corruption_suite(pool_jan, reference_keys)
    benign = run_benign_suite(pool_jan, pool_dec, reference_keys)
    sprt = run_sprt_suite()
    corruption.to_csv("results/corruption_detection.csv", index=False)
    summary = {
        "dataset": "NYC Citi Bike trip data, Jan 2025 (300k sample) + Dec 2024 (100k)",
        "slice_rows": SLICE, "reps_per_cell": REPS,
        "benign": benign, "sprt": sprt,
        "corruption": corruption.to_dict("records"),
    }
    with open("results/summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("wrote results/summary.json, results/corruption_detection.csv")
    return summary


if __name__ == "__main__":
    main()
