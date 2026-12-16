"""Independent arithmetic, boundary, causality and saved-data checks for Stage 7B."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .expanded_feature_engineering import (SENSORS, SPLITS, CONFIGS, WINDOWS, HORIZONS, TABLES,
    STORE, STRIDE, SHIFT, HALF_LIFE, feature_block, origin_metadata, definitions, predictors,
    batches, correlation)
from .preprocessing import read


def test_windows():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1050, 6)).cumsum(axis=0)
    times = pd.date_range("2024-01-01", periods=len(x), freq="s")
    normal = np.ones(len(x), bool)
    normal[420] = False
    for w in WINDOWS:
        t = 750
        pos = np.array([t])
        observed = feature_block(x, pos, w)
        future = x.copy()
        future[t+1:] = np.nan
        pd.testing.assert_frame_equal(observed, feature_block(future, pos, w))
        part = x[t-w:t+1]
        z = part[:, 0]
        d = np.diff(z)
        other = np.diff(part[:, 1])
        values = dict(latest=z[-1], mean=z.mean(), sd=z.std(ddof=1), net=z[-1]-z[0],
                      max_rate=abs(d).max(), min=z.min(), max=z.max(), range=np.ptp(z),
                      slope=np.polyfit(np.arange(len(z))/60, z, 1)[0],
                      ewma=pd.Series(z).ewm(halflife=HALF_LIFE, adjust=False).mean().iloc[-1],
                      diff_sd=d.std(ddof=1), diff_abs_mean=abs(d).mean())
        for k, value in values.items():
            np.testing.assert_allclose(observed["P-TPT_"+k], value)
        for k in (15, 30):
            assert observed.at[0, f"P-TPT_lag{k}"] == z[-1-k]
        for k in (1, 15):
            np.testing.assert_allclose(observed[f"P-TPT_acf{k}"], pd.Series(z).autocorr(k))
        expected = [np.corrcoef(z, part[:, 1])[0, 1],
                    np.corrcoef(d[:-SHIFT], other[SHIFT:])[0, 1],
                    np.corrcoef(d[SHIFT:], other[:-SHIFT])[0, 1]]
        for key, value in zip(["corr", f"diff_lead{SHIFT}", f"diff_follow{SHIFT}"], expected):
            np.testing.assert_allclose(observed["P-TPT__T-TPT_"+key], value)
        assert observed.at[0, "P-ANULAR__P-TPT_pressure_difference"] == part[-1, 2]-z[-1]
        broken = x.copy()
        broken[t-w, 0] = np.inf
        broken[:, 1] = 7
        broken[:, 4] = np.nan
        row = feature_block(broken, pos, w).iloc[0]
        assert row["P-TPT_missing_fraction"] == 1/(w+1) and row["P-TPT_incomplete"] == 1
        assert np.isnan(row["P-TPT_latest"]) and np.isnan(row["P-TPT__T-TPT_corr"])
        assert row["T-TPT_sd"] == 0 and np.isnan(row["T-TPT_acf1"])
        assert row["P-JUS-CKGL_missing_fraction"] == 1 and np.isnan(row["P-JUS-CKGL_mean"])
        for event in (False, True):
            positions, meta = origin_metadata(times, normal, x, event, w)
            assert all(normal[t-w:t+1].all() for t in positions)
            for h in HORIZONS:
                for t, target in zip(positions, meta[f"y{h}"]):
                    if not normal[t+1:t+h+1].all():
                        expected = -1
                    elif t+h < len(x):
                        expected = 0
                    else:
                        expected = 1 if event else -1
                    assert target == expected
                if event:
                    assert meta.loc[positions == len(x)-h, f"y{h}"].item() == 1
    flat = (1e7 + np.arange(61)*1e-8)[None, :]
    assert np.isnan(correlation(flat, flat)).all()
    print("Arithmetic, gap boundaries, numerical flatness and future perturbations passed.", flush=True)


def verify_split(split, manifest):
    original = pd.read_csv(TABLES / "fault_origin_inventory.csv")
    baseline = original[original.split.eq(split)].set_index(["instance", "horizon"])
    records = manifest[manifest.split.eq(split)].set_index("instance", drop=False)
    for w in WINDOWS:
        path = STORE / f"{split}_{w}.parquet"
        meta = []
        with pq.ParquetFile(path) as file:
            assert set(definitions().feature) <= set(file.schema_arrow.names)
            for block in file.iter_batches(batch_size=16384):
                frame = block.to_pandas()
                assert not np.isinf(frame[predictors("S6")].to_numpy()).any()
                for config, sensors in CONFIGS.items():
                    flags = frame[[s+"_incomplete" for s in sensors]]
                    assert np.array_equal(frame[config], flags.eq(0).sum(axis=1) >= 2)
                    if config != "S2":
                        assert np.array_equal(frame[config+"_all"], flags.eq(0).all(axis=1))
                for sensor in SENSORS:
                    missing = frame[sensor+"_missing_fraction"]
                    assert missing.between(0, 1).all()
                    assert np.array_equal(missing.gt(0), frame[sensor+"_incomplete"].astype(bool))
                    assert np.array_equal(missing.gt(0), frame[sensor+"_latest"].isna())
                meta.append(frame[["instance", "well", "origin", "onset", "S2", "y60", "y300",
                                   "seconds_S2_60", "seconds_S2_300", "P-TPT_latest", "P-TPT_net"]])
        rows = pd.concat(meta, ignore_index=True)
        assert set(rows.instance) <= set(records.index)
        assert not rows.duplicated(["well", "origin"]).any()
        assert rows.origin.dt.second.mod(STRIDE).eq(0).all()
        assert (rows.onset.isna() | rows.origin.lt(rows.onset)).all()
        assert (rows.y300.ge(0) | rows.y60.ge(0)).all()
        for instance, group in rows.groupby("instance"):
            record = records.loc[instance]
            assert group.well.eq(record.well).all()
            assert group.origin.min() - pd.Timedelta(seconds=w) >= record.owner_start
            for h in HORIZONS:
                target = group[f"y{h}"]
                positive = group.onset.sub(group.origin).dt.total_seconds().between(1, h)
                assert np.array_equal(target.eq(1), positive)
                assert (group.origin[target.eq(0)] + pd.Timedelta(seconds=h) <= record.end).all()
        if w == 60:
            for h in HORIZONS:
                ref = baseline.xs(h, level="horizon")
                used = rows[rows.S2]
                for target, field in [(1, "positives"), (0, "negatives")]:
                    totals = used[used[f"y{h}"].eq(target)].groupby("instance").size()
                    np.testing.assert_array_equal(totals.reindex(ref.index, fill_value=0), ref[field])
                seconds = used.groupby("instance")[f"seconds_S2_{h}"].sum()
                np.testing.assert_array_equal(seconds.reindex(ref.index, fill_value=0), ref.negative_seconds)
        # Independent direct indexing for one recording in each available class.
        for _, group in records.loc[rows.instance.unique()].groupby("folder_class"):
            record = group.iloc[0]
            raw = read(record.instance, ["timestamp", "class", "P-TPT"])
            subset = rows[rows.instance.eq(record.instance)].rename(
                columns={"P-TPT_latest": "latest", "P-TPT_net": "net"})
            for row in subset.iloc[[0, len(subset)//2, -1]].itertuples():
                t = int((row.origin - raw.timestamp.iloc[0]).total_seconds())
                hist = raw.iloc[t-w:t+1]
                assert len(hist) == w+1 and hist["class"].eq(0).all()
                if np.isfinite(hist["P-TPT"]).all():
                    np.testing.assert_allclose(row.latest, hist["P-TPT"].iloc[-1])
                    np.testing.assert_allclose(row.net, hist["P-TPT"].iloc[-1]-hist["P-TPT"].iloc[0])
                for h in HORIZONS:
                    labels = raw["class"].iloc[t+1:t+h+1].to_numpy(dtype=float, na_value=np.nan)
                    stop = np.flatnonzero(labels != 0)
                    if len(stop):
                        y = 1 if np.isfinite(labels[stop[0]]) else -1
                    else:
                        y = 0 if len(labels) == h else -1
                    assert y == getattr(row, f"y{h}")
        for config in CONFIGS:
            for policy in ["core", "any_two"]:
                x, y, meta = next(batches(split, w, 300, config, policy))
                assert list(x.columns) == predictors(config) and y.isin([0, 1]).all()
                assert x.index.equals(y.index) and x.index.equals(meta.index)
        print(split, w, "matrix verified", flush=True)


def validate():
    test_windows()
    manifest = pd.read_csv(TABLES/"split_manifest.csv", parse_dates=["owner_start", "end"])
    assert manifest.groupby("well").split.nunique().max() == 1
    for split in SPLITS:
        verify_split(split, manifest)
    counts = pd.read_csv(TABLES/"window_coverage_comparison.csv")
    old = pd.read_csv(TABLES/"sensor_configuration_comparison.csv")
    for name, previous in zip(CONFIGS, ["baseline", "four", "five", "six"]):
        new_rows = counts[(counts.configuration == name) & (counts.window == 60)]
        for row in new_rows.itertuples():
            policy = "core_required" if row.policy == "core" else row.policy
            prev = old[(old.configuration == previous) & (old.policy == policy) &
                       (old.folder == row.folder) & (old.horizon == row.horizon)].iloc[0]
            np.testing.assert_allclose([row.events, row.positives, row.negatives, row.normal_hours],
                                       [prev.events, prev.positives, prev.negatives, prev.normal_hours])
    print("All split inventories and Stage 7A coverage matched.")


if __name__ == "__main__":
    validate()

