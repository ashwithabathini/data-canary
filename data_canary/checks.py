"""Statistical checks comparing a canary slice against a control (baseline) slice.

Each check returns a CheckResult with a p-value and an *effect size* in
domain units. The gate (gate.py) requires BOTH statistical significance
(after Benjamini-Hochberg correction) and a material effect before it
blocks -- with tens of thousands of rows, p-values alone flag trivia.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class CheckResult:
    name: str
    kind: str            # schema | proportion | categorical | numeric | count
    effect: float        # domain-unit effect size (see each check)
    p_value: float
    detail: str = ""
    q_value: float = field(default=1.0)  # BH-adjusted, filled by gate


def benjamini_hochberg(p_values):
    """BH adjusted q-values, implemented from scratch."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    # enforce monotonicity from the largest p-value down
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.clip(ranked, 0, 1)
    return q


def _prop_z(x1, n1, x2, n2):
    """Two-proportion z-test. Returns (diff in proportions, p)."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return p2 - p1, 1.0 if p1 == p2 else 0.0
    z = (p2 - p1) / se
    return p2 - p1, float(2 * stats.norm.sf(abs(z)))


def schema_check(control: pd.DataFrame, canary: pd.DataFrame):
    missing = [c for c in control.columns if c not in canary.columns]
    extra = [c for c in canary.columns if c not in control.columns]
    results = []
    if missing:
        results.append(CheckResult("schema:missing_columns", "schema", 1.0, 0.0,
                                   f"missing {missing}"))
    if extra:
        # An added column is usually benign: WARN-level signal only.
        results.append(CheckResult("schema:extra_columns", "schema", 0.0, 1.0,
                                   f"extra {extra}"))
    return results, missing


def row_count_check(control, canary):
    ratio = len(canary) / max(len(control), 1)
    # Poisson-flavoured z on counts; effect = relative change.
    se = np.sqrt(1 / max(len(control), 1) + 1 / max(len(canary), 1))
    z = abs(np.log(ratio)) / se if ratio > 0 else np.inf
    p = float(2 * stats.norm.sf(z)) if np.isfinite(z) else 0.0
    return CheckResult("row_count", "count", abs(ratio - 1.0), p,
                       f"control={len(control)} canary={len(canary)} ratio={ratio:.4f}")


def null_rate_checks(control, canary, columns):
    out = []
    for c in columns:
        if c not in canary.columns:
            continue
        diff, p = _prop_z(int(control[c].isna().sum()), len(control),
                          int(canary[c].isna().sum()), len(canary))
        out.append(CheckResult(f"null_rate:{c}", "proportion", abs(diff), p,
                               f"control={control[c].isna().mean():.4%} "
                               f"canary={canary[c].isna().mean():.4%}"))
    return out


def categorical_check(control, canary, column):
    """Chi-square test; effect = total variation distance between distributions."""
    a = control[column].value_counts(normalize=True)
    b = canary[column].value_counts(normalize=True)
    cats = a.index.union(b.index)
    pa = a.reindex(cats, fill_value=0).values
    pb = b.reindex(cats, fill_value=0).values
    tvd = 0.5 * np.abs(pa - pb).sum()
    table = np.vstack([pa * len(control), pb * len(canary)])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:
        return CheckResult(f"categorical:{column}", "categorical", float(tvd), 1.0)
    _, p, _, _ = stats.chi2_contingency(table)
    return CheckResult(f"categorical:{column}", "categorical", float(tvd), float(p),
                       f"TVD={tvd:.4f} over {len(cats)} categories")


def numeric_check(control, canary, column):
    """Two-sample KS test; effect = KS statistic D. Also reports mean shift %."""
    a = control[column].dropna().values
    b = canary[column].dropna().values
    if len(a) == 0 or len(b) == 0:
        return CheckResult(f"numeric:{column}", "numeric", 1.0, 0.0, "empty side")
    d, p = stats.ks_2samp(a, b)
    mean_shift = (b.mean() - a.mean()) / a.mean() if a.mean() != 0 else np.inf
    return CheckResult(f"numeric:{column}", "numeric", float(d), float(p),
                       f"KS D={d:.4f} mean {a.mean():.3f}->{b.mean():.3f} "
                       f"({mean_shift:+.2%}) median {np.median(a):.3f}->{np.median(b):.3f}")


def join_match_check(control, canary, key_column, reference_keys):
    """Share of canary keys that fail to join to the reference dimension."""
    def unmatched(df):
        s = df[key_column]
        return int((s.notna() & ~s.isin(reference_keys)).sum()), int(s.notna().sum())
    x1, n1 = unmatched(control)
    x2, n2 = unmatched(canary)
    diff, p = _prop_z(x1, n1, x2, n2)
    return CheckResult(f"join_match:{key_column}", "proportion", abs(diff), p,
                       f"unmatched control={x1}/{n1} canary={x2}/{n2}")


def duplicate_check(control, canary, key_column):
    def dup_rate(df):
        return int(df[key_column].duplicated().sum()), len(df)
    x1, n1 = dup_rate(control)
    x2, n2 = dup_rate(canary)
    diff, p = _prop_z(x1, n1, x2, n2)
    return CheckResult(f"duplicates:{key_column}", "proportion", abs(diff), p,
                       f"dup control={x1}/{n1} canary={x2}/{n2}")


def validity_check(control, canary, predicate, name):
    """Share of rows failing a domain validity predicate (e.g. duration <= 0)."""
    x1, n1 = int((~predicate(control)).sum()), len(control)
    x2, n2 = int((~predicate(canary)).sum()), len(canary)
    diff, p = _prop_z(x1, n1, x2, n2)
    return CheckResult(f"validity:{name}", "proportion", abs(diff), p,
                       f"invalid control={x1}/{n1} canary={x2}/{n2}")
