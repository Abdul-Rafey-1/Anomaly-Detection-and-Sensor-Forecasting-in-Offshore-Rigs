"""Stage 7B. One native recording at a time, one row per owned forecast origin."""
from contextlib import ExitStack

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from .expanded_sensors import SETS
from .feature_engineering import CFG, HORIZONS, P, ROOT, STRIDE, TABLES, check_clock
from .preprocessing import consecutive, read

OPTIONS = CFG["stage_7b"]
WINDOWS = OPTIONS["windows_seconds"]
STORE = ROOT / OPTIONS["directory"]
CONFIGS = dict(S2=SETS["baseline"], S4=SETS["four"], S5=SETS["five"], S6=SETS["six"])
SENSORS = CONFIGS["S6"]
SPLITS = ("train", "validation", "test")
HALF_LIFE = OPTIONS["ewma_half_life_seconds"]
SHIFT = OPTIONS["cross_lag_seconds"]
BASIC = ["latest", "mean", "sd", "net", "max_rate"]
EXTRA = ["min", "max", "range", "slope", "ewma", "diff_sd", "diff_abs_mean"]
EXTRA += [f"lag{s}" for s in OPTIONS["lag_seconds"]]
EXTRA += [f"acf{s}" for s in OPTIONS["autocorrelation_seconds"]]
FLAGS = ["missing_fraction", "incomplete"]
PAIRS = [("P-TPT", "T-TPT"), ("P-TPT", "P-MON-CKP"),
         ("P-ANULAR", "P-TPT"), ("P-JUS-CKGL", "QGL")]
PRESSURES = [("P-TPT", "P-MON-CKP"), ("P-ANULAR", "P-TPT")]


def definitions():
    """Allow-list for design matrices. No identifiers, labels or exposure fields."""
    rows = []
    for sensor in SENSORS:
        for group, keys in [("basic", BASIC), ("univariate", EXTRA), ("missingness", FLAGS)]:
            for key in keys:
                rows.append((f"{sensor}_{key}", group, sensor, key))
    for a, b in PAIRS:
        keys = ["corr"]
        if (a, b) in PRESSURES:
            keys.append("pressure_difference")
        if a != "P-ANULAR":
            keys.extend([f"diff_lead{SHIFT}", f"diff_follow{SHIFT}"])
        for key in keys:
            rows.append((f"{a}__{b}_{key}", "cross", f"{a},{b}", key))
    return pd.DataFrame(rows, columns=["feature", "group", "requires", "statistic"])


def predictors(config="S5", groups=("basic", "univariate", "cross"), indicators=False):
    allowed = set(groups)
    if not allowed or not allowed <= {"basic", "univariate", "cross"}:
        raise ValueError("Choose basic, univariate and/or cross.")
    if indicators:
        allowed.add("missingness")
    return [r.feature for r in definitions().itertuples()
            if r.group in allowed and set(r.requires.split(",")) <= set(CONFIGS[config])]


def correlation(x, y):
    """Row-wise Pearson correlation. Constant and numerically flat inputs are undefined."""
    def centered(a):
        z = a - a.mean(axis=1, keepdims=True)
        norm = np.sqrt(np.einsum("ij,ij->i", z, z))
        limit = 1e-10 * np.maximum(1, np.abs(a).max(axis=1)) * np.sqrt(a.shape[1])
        return z, np.where(norm > limit, norm, np.nan)

    left, u = centered(x)
    right, v = centered(y)
    return np.clip(np.einsum("ij,ij->i", left, right) / (u * v), -1, 1)


def channel_features(x):
    seconds = x.shape[1] - 1
    elapsed = np.arange(seconds + 1)
    t = elapsed - seconds / 2
    weights = np.exp2((elapsed - seconds) / HALF_LIFE)
    weights[0] = 1 / (1 - np.exp2(-1 / HALF_LIFE)) * weights[0]
    weights /= weights.sum()
    delta = np.diff(x, axis=1)
    shifted = x - x[:, :1]
    low, high = x.min(axis=1), x.max(axis=1)
    result = dict(latest=x[:, -1], mean=x.mean(axis=1), sd=shifted.std(axis=1, ddof=1),
                  net=shifted[:, -1], max_rate=np.abs(delta).max(axis=1),
                  min=low, max=high, range=high-low,
                  slope=np.einsum("ij,j->i", shifted, t) * 60 / (t @ t),
                  ewma=x[:, 0] + np.einsum("ij,j->i", shifted, weights),
                  diff_sd=delta.std(axis=1, ddof=1), diff_abs_mean=np.abs(delta).mean(axis=1))
    for lag in OPTIONS["lag_seconds"]:
        result[f"lag{lag}"] = x[:, -1-lag]
    for lag in OPTIONS["autocorrelation_seconds"]:
        result[f"acf{lag}"] = correlation(x[:, :-lag], x[:, lag:])
    return result


def feature_block(values, positions, seconds):
    """Only sensor arrays enter this function. Caller supplies checked native timestamps."""
    if seconds not in WINDOWS or np.any(positions < seconds) or np.any(positions >= len(values)):
        raise ValueError("Every origin must have a full elapsed history.")
    out, complete, windows = {}, {}, {}
    for j, sensor in enumerate(SENSORS):
        x = sliding_window_view(values[:, j], seconds+1)[positions-seconds]
        windows[sensor] = x
        bad = (~np.isfinite(x)).sum(axis=1)
        valid = bad == 0
        complete[sensor] = valid
        out[sensor+"_missing_fraction"] = bad / (seconds+1)
        out[sensor+"_incomplete"] = (~valid).astype("uint8")
        for key, data in channel_features(x[valid]).items():
            column = np.full(len(x), np.nan)
            column[valid] = data
            out[sensor+"_"+key] = column
    for a, b in PAIRS:
        valid = complete[a] & complete[b]
        x, y = windows[a][valid], windows[b][valid]
        pair = {"corr": correlation(x, y)}
        if (a, b) in PRESSURES:
            pair["pressure_difference"] = x[:, -1] - y[:, -1]
        if a != "P-ANULAR":
            dx, dy = np.diff(x, axis=1), np.diff(y, axis=1)
            pair[f"diff_lead{SHIFT}"] = correlation(dx[:, :-SHIFT], dy[:, SHIFT:])
            pair[f"diff_follow{SHIFT}"] = correlation(dx[:, SHIFT:], dy[:, :-SHIFT])
        for key, data in pair.items():
            column = np.full(len(valid), np.nan)
            column[valid] = data
            out[f"{a}__{b}_{key}"] = column
    return pd.DataFrame(out)


def history(record):
    raw = read(record.instance, ["timestamp", "class", *SENSORS])
    clock = check_clock(raw)
    labels = raw["class"].to_numpy(dtype=float, na_value=np.nan)
    abnormal = np.flatnonzero(np.isfinite(labels) & (labels != 0))
    end = int(abnormal[0]) if abnormal.size else len(raw)
    onset = clock[end] if abnormal.size else pd.NaT
    assert (pd.isna(onset) and pd.isna(record.onset_time)) or onset == record.onset_time
    normal = (clock[:end] >= record.owner_start) & (labels[:end] == 0)
    values = raw.iloc[:end][SENSORS].to_numpy(dtype=float, copy=True)
    values[~normal] = np.nan
    return clock[:end], normal, values


def origin_metadata(clock, normal, values, owned_event, seconds):
    """Clock stops just before first onset or at end of file. Labels are separate from X."""
    remaining = consecutive(normal[::-1])[::-1]
    lead = len(clock) - np.arange(len(clock))
    grid = clock.to_numpy(dtype="datetime64[s]").astype("int64") % STRIDE == 0
    count = np.zeros(len(clock), dtype="uint8")
    masks = {}
    for j, sensor in enumerate(SENSORS, 1):
        count += consecutive(normal & np.isfinite(values[:, j-1])) >= seconds+1
        name = f"S{j}"
        if name in CONFIGS:
            assert CONFIGS[name] == SENSORS[:j]
            masks[name] = count >= 2
            if j > 2:
                masks[name+"_all"] = count == j
    positions = np.flatnonzero(grid & masks["S6"])
    data = {"origin": clock[positions]}
    for h in HORIZONS:
        # At the end of an ordinary recording, an incomplete future is censored.
        positive = owned_event & (lead <= h) & (remaining == lead)
        negative = remaining > h
        y = np.where(positive, 1, np.where(negative, 0, -1))
        data[f"y{h}"] = y[positions].astype("int8")
        for name, valid in masks.items():
            run = consecutive((negative & valid)[::-1])[::-1]
            data[f"seconds_{name}_{h}"] = np.minimum(STRIDE, run[positions]).astype("uint8")
    for name, valid in masks.items():
        data[name] = valid[positions]
    meta = pd.DataFrame(data)
    keep = meta[[f"y{h}" for h in HORIZONS]].ge(0).any(axis=1).to_numpy()
    return positions[keep], meta.loc[keep].reset_index(drop=True)


def policy_key(config, policy):
    if config not in CONFIGS or policy not in ("core", "any_two", "complete"):
        raise ValueError("Unknown configuration or eligibility policy.")
    if policy == "core" or config == "S2":
        return "S2"
    return config + "_all" if policy == "complete" else config


def batches(split, seconds, horizon, config="S5", policy="core",
            groups=("basic", "univariate", "cross"), indicators=False):
    """Yield aligned X, y and reporting metadata separately. No negative subsampling."""
    if split not in SPLITS or seconds not in WINDOWS or horizon not in HORIZONS:
        raise ValueError("Unknown split, window or horizon.")
    key = policy_key(config, policy)
    cols = predictors(config, groups, indicators)
    target, exposure = f"y{horizon}", f"seconds_{key}_{horizon}"
    meta = ["instance", "well", "folder", "origin", "onset", exposure]
    with pq.ParquetFile(STORE / f"{split}_{seconds}.parquet") as file:
        for batch in file.iter_batches(batch_size=8192, columns=cols + meta + [key, target]):
            frame = batch.to_pandas()
            rows = frame[frame[key] & frame[target].ge(0)]
            if len(rows):
                yield rows[cols], rows[target], rows[meta].rename(columns={exposure: "negative_seconds"})


def write_split(split, manifest):
    paths = {w: STORE / f"{split}_{w}.parquet" for w in WINDOWS}
    writers = {}
    buffers = {w: [] for w in WINDOWS}

    def flush(w):
        if not buffers[w]:
            return
        table = pa.Table.from_pandas(pd.concat(buffers[w], ignore_index=True), preserve_index=False)
        if w not in writers:
            writers[w] = stack.enter_context(pq.ParquetWriter(
                paths[w].with_suffix(".tmp"), table.schema, compression="zstd",
                use_dictionary=["instance", "well", "folder"], write_statistics=True))
        writers[w].write_table(table)
        buffers[w].clear()

    with ExitStack() as stack:
        for number, record in enumerate(manifest.itertuples(), 1):
            clock, normal, values = history(record)
            event = pd.notna(record.onset_time) and record.onset_time >= record.owner_start
            for w in WINDOWS:
                positions, meta = origin_metadata(clock, normal, values, event, w)
                if not len(meta):
                    continue
                meta["instance"] = record.instance
                meta["folder"] = record.folder_class
                meta["well"] = record.well
                meta["onset"] = pd.Series(record.onset_time, index=meta.index, dtype="datetime64[ns]")
                blocks = [feature_block(values, positions[i:i+1024], w)
                          for i in range(0, len(positions), 1024)]
                buffers[w].append(pd.concat([meta, pd.concat(blocks, ignore_index=True)], axis=1))
                if sum(map(len, buffers[w])) >= 20000:
                    flush(w)
            if number % 100 == 0:
                print(split, number, "recordings processed", flush=True)
        for w in WINDOWS:
            flush(w)
    for path in paths.values():
        path.with_suffix(".tmp").replace(path)
    print(split, "complete", flush=True)


def run():
    manifest = pd.read_csv(TABLES/"split_manifest.csv", parse_dates=["owner_start", "onset_time"])
    assert manifest.groupby("well").split.nunique().max() == 1
    assert manifest.source.eq(P["source"]).all() and manifest.folder_class.isin(P["classes"]).all()
    STORE.mkdir(parents=True, exist_ok=True)
    definitions().to_csv(TABLES/"stage7b_feature_definitions.csv", index=False)
    for split in SPLITS:
        write_split(split, manifest[manifest.split.eq(split)])


if __name__ == "__main__":
    run()

