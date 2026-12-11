"""Realistic data-bug injections + benign changes.

Each corruption takes a canary DataFrame and a severity (fraction of
rows affected) and returns a corrupted copy. These mirror failure
modes seen in real pipelines -- including the Netflix incident class:
a feed silently empty/corrupted for a subset, with no code change.
"""
import numpy as np
import pandas as pd


def _mask(df, severity, rng):
    return rng.random(len(df)) < severity


def unit_change(df, severity, rng):
    """duration_sec written in minutes instead of seconds (upstream unit change)."""
    out = df.copy()
    m = _mask(out, severity, rng)
    out.loc[m, "duration_sec"] = out.loc[m, "duration_sec"] / 60.0
    return out


def timezone_shift(df, severity, rng):
    """Timestamps shifted +5h (UTC vs local confusion) -> start_hour wrong."""
    out = df.copy()
    m = _mask(out, severity, rng)
    out.loc[m, "start_hour"] = (out.loc[m, "start_hour"] + 5) % 24
    return out


def duplicated_rows(df, severity, rng):
    """Retry without idempotency: a slice of rows lands twice."""
    n_dup = int(len(df) * severity)
    dup = df.sample(n=n_dup, random_state=int(rng.integers(1e9)))
    return pd.concat([df, dup], ignore_index=True)


def dropped_partition(df, severity, rng):
    """A partition/file silently missing (Netflix incident class: empty feed
    for a subset). Drops `severity` fraction of rows, biased to one hour
    block the way a missing hourly partition would be."""
    out = df.copy()
    hours = sorted(out["start_hour"].unique())
    target_hours, acc = [], 0.0
    for h in hours:
        share = (out["start_hour"] == h).mean()
        if acc + share <= severity or not target_hours:
            target_hours.append(h); acc += share
        if acc >= severity:
            break
    drop = out["start_hour"].isin(target_hours)
    # trim to exactly severity if the hour block overshoots
    excess = drop.mean() - severity
    if excess > 0:
        idx = out.index[drop]
        keep = rng.choice(idx, size=int(excess * len(out)), replace=False)
        drop.loc[keep] = False
    return out[~drop].reset_index(drop=True)


def category_remap(df, severity, rng):
    """Enum remapping upstream: member/casual labels flipped for a slice."""
    out = df.copy()
    m = _mask(out, severity, rng)
    out.loc[m, "member_casual"] = out.loc[m, "member_casual"].map(
        {"member": "casual", "casual": "member"})
    return out


def stale_frozen(df, severity, rng):
    """Stale cache: duration frozen at a constant for a slice."""
    out = df.copy()
    m = _mask(out, severity, rng)
    out.loc[m, "duration_sec"] = float(df["duration_sec"].median())
    return out


def join_key_corruption(df, severity, rng):
    """Station IDs offset (new ID space) -> joins to dim_station break."""
    out = df.copy()
    m = _mask(out, severity, rng) & out["start_station_id"].notna().values
    out.loc[m, "start_station_id"] = (
        pd.to_numeric(out.loc[m, "start_station_id"], errors="coerce") + 100000
    ).astype(str)
    return out


def null_injection(df, severity, rng):
    """End-station feed breaks: end_station_id goes null for a slice."""
    out = df.copy()
    m = _mask(out, severity, rng)
    out.loc[m, "end_station_id"] = np.nan
    return out


def lat_lng_swap(df, severity, rng):
    out = df.copy()
    m = _mask(out, severity, rng)
    lat = out.loc[m, "start_lat"].copy()
    out.loc[m, "start_lat"] = out.loc[m, "start_lng"]
    out.loc[m, "start_lng"] = lat
    return out


def schema_rename(df, severity, rng):
    """Column renamed upstream (severity ignored: schema breaks are total)."""
    return df.rename(columns={"member_casual": "rider_type"})


CORRUPTIONS = {
    "unit_change": unit_change,
    "timezone_shift": timezone_shift,
    "duplicated_rows": duplicated_rows,
    "dropped_partition": dropped_partition,
    "category_remap": category_remap,
    "stale_frozen": stale_frozen,
    "join_key_corruption": join_key_corruption,
    "null_injection": null_injection,
    "lat_lng_swap": lat_lng_swap,
    "schema_rename": schema_rename,
}

# ---- benign changes: legitimate evolution that must PASS ----

def benign_new_station(df, severity, rng):
    """A genuinely new station opens: `severity` of trips start there.
    Join-match dips slightly until the dimension catches up."""
    out = df.copy()
    m = _mask(out, severity, rng)
    out.loc[m, "start_station_id"] = "NEW_STATION_001"
    return out


def benign_added_column(df, severity, rng):
    out = df.copy()
    out["weather_code"] = rng.integers(0, 5, len(out))
    return out
