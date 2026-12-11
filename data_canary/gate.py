"""PASS / WARN / BLOCK gate over canary check results.

A check only counts against the change when it is significant after
Benjamini-Hochberg correction across all checks AND its effect size
clears a materiality threshold. Thresholds are configurable; defaults
were chosen so natural month-to-month drift passes but >=1% corruption
of a material column blocks (measured in experiments.py).
"""
from dataclasses import dataclass
import pandas as pd
from . import checks as ck

# Materiality thresholds per check kind: (warn_effect, block_effect)
DEFAULT_THRESHOLDS = {
    "count":       (0.01, 0.02),    # relative row-count change
    "proportion":  (0.002, 0.005),  # absolute rate change (0.2pp / 0.5pp)
    "categorical": (0.01, 0.02),    # total variation distance
    "numeric":     (0.02, 0.04),    # KS statistic D
    "schema":      (0.5, 0.5),      # missing column = effect 1.0 -> BLOCK
}


@dataclass
class GateDecision:
    verdict: str            # PASS | WARN | BLOCK
    results: list           # CheckResult list with q-values filled
    reasons: list           # human-readable blocking/warning reasons


def run_checks(control: pd.DataFrame, canary: pd.DataFrame, reference_keys=None):
    """Standard check battery for the trip-data schema."""
    results, missing = ck.schema_check(control, canary)
    results.append(ck.row_count_check(control, canary))
    present = [c for c in control.columns if c in canary.columns]
    results += ck.null_rate_checks(control, canary, present)
    for col in ["member_casual", "rideable_type", "start_hour"]:
        if col in present:
            results.append(ck.categorical_check(control, canary, col))
    for col in ["duration_sec", "start_lat", "start_lng"]:
        if col in present:
            results.append(ck.numeric_check(control, canary, col))
    if reference_keys is not None and "start_station_id" in present:
        results.append(ck.join_match_check(control, canary, "start_station_id",
                                           reference_keys))
    if "ride_id" in present:
        results.append(ck.duplicate_check(control, canary, "ride_id"))
    if "duration_sec" in present:
        results.append(ck.validity_check(
            control, canary,
            lambda df: (df["duration_sec"] > 0) & (df["duration_sec"] < 86400),
            "duration_in_range"))
    return results


def decide(results, thresholds=None, alpha_block=0.01, alpha_warn=0.05):
    thresholds = thresholds or DEFAULT_THRESHOLDS
    q = ck.benjamini_hochberg([r.p_value for r in results])
    for r, qi in zip(results, q):
        r.q_value = float(qi)
    verdict, reasons = "PASS", []
    for r in results:
        warn_eff, block_eff = thresholds[r.kind]
        if r.q_value < alpha_block and r.effect >= block_eff:
            verdict = "BLOCK"
            reasons.append(f"BLOCK {r.name}: effect={r.effect:.4f} q={r.q_value:.2e} ({r.detail})")
        elif r.q_value < alpha_warn and r.effect >= warn_eff and verdict != "BLOCK":
            verdict = "WARN"
            reasons.append(f"WARN {r.name}: effect={r.effect:.4f} q={r.q_value:.2e} ({r.detail})")
    return GateDecision(verdict, results, reasons)


def evaluate(control, canary, reference_keys=None, **kw):
    return decide(run_checks(control, canary, reference_keys), **kw)
