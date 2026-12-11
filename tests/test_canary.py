import numpy as np
import pandas as pd
import pytest
from data_canary import evaluate, BernoulliSPRT, fixed_horizon_n
from data_canary.checks import benjamini_hochberg
from data_canary import corruptions as cor


@pytest.fixture(scope="module")
def pool():
    rng = np.random.default_rng(0)
    n = 60_000
    return pd.DataFrame({
        "ride_id": [f"R{i}" for i in range(n)],
        "rideable_type": rng.choice(["classic_bike", "electric_bike"], n, p=[.6, .4]),
        "start_station_id": rng.choice([f"S{i}" for i in range(200)], n),
        "end_station_id": rng.choice([f"S{i}" for i in range(200)], n),
        "start_lat": rng.normal(40.74, 0.04, n),
        "start_lng": rng.normal(-73.97, 0.03, n),
        "member_casual": rng.choice(["member", "casual"], n, p=[.9, .1]),
        "duration_sec": rng.lognormal(6.2, 0.7, n),
        "start_hour": rng.choice(24, n, p=np.array([1,1,1,1,2,4,7,10,9,6,5,5,6,6,6,7,9,11,10,7,5,3,2,1])/125),
    })


def slices(pool, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pool))
    return (pool.iloc[idx[:10000]].reset_index(drop=True),
            pool.iloc[idx[10000:20000]].reset_index(drop=True))


def test_bh_known_values():
    q = benjamini_hochberg([0.001, 0.01, 0.04, 0.5])
    assert q[0] == pytest.approx(0.004)
    assert q[1] == pytest.approx(0.02)
    assert q[3] == pytest.approx(0.5)
    assert np.all(np.diff(q) >= 0)


def test_clean_change_passes(pool):
    control, canary = slices(pool)
    keys = set(pool["start_station_id"].unique())
    assert evaluate(control, canary, keys).verdict == "PASS"


def test_schema_rename_blocks(pool):
    control, canary = slices(pool)
    bad = cor.schema_rename(canary, 1.0, np.random.default_rng(2))
    d = evaluate(control, bad, set(pool["start_station_id"].unique()))
    assert d.verdict == "BLOCK"
    assert any("schema" in r for r in d.reasons)


@pytest.mark.parametrize("bug", ["unit_change", "category_remap",
                                 "join_key_corruption", "null_injection",
                                 "dropped_partition", "duplicated_rows",
                                 "timezone_shift", "lat_lng_swap"])
def test_major_corruption_blocks(pool, bug):
    control, canary = slices(pool)
    bad = getattr(cor, bug)(canary, 0.10, np.random.default_rng(3))
    d = evaluate(control, bad, set(pool["start_station_id"].unique()))
    assert d.verdict == "BLOCK", (bug, d.reasons)


def test_added_column_passes(pool):
    control, canary = slices(pool)
    ok = cor.benign_added_column(canary, 1.0, np.random.default_rng(4))
    assert evaluate(control, ok, set(pool["start_station_id"].unique())).verdict == "PASS"


def test_sprt_detects_regression_fast():
    rng = np.random.default_rng(5)
    sprt = BernoulliSPRT(0.01, 0.02)
    decision, n = sprt.run_stream(rng.random(100000) < 0.05)
    assert decision == "H1"
    assert n < fixed_horizon_n(0.01, 0.02)


def test_sprt_accepts_healthy():
    rng = np.random.default_rng(6)
    sprt = BernoulliSPRT(0.01, 0.02)
    decision, n = sprt.run_stream(rng.random(100000) < 0.002)
    assert decision == "H0"


def test_fixed_horizon_n_sane():
    n = fixed_horizon_n(0.01, 0.02)
    assert 500 < n < 3000
