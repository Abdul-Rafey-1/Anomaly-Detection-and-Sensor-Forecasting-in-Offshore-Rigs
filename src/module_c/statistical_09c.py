"""Fit training-normal references and score native Petrobras 3W observations."""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

from .eligibility import ROOT, TABLES as PHASE9, digest
from .preprocessing import S5
from .refinement_09f import bank, certified_offsets, records, well_ids

CONFIG = ROOT / "config/phase_09c.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
DATA = ROOT / "data/interim/phase_09/9c"
TABLES = PHASE9 / "9c"
FIGURES = ROOT / "outputs/figures/phase_09/9c"
META = ["timestamp", "instance", "stage", "reset", "normal_age"]
CORE = ["rolling_z", "robust_z", "ewma", "cusum", "rolling_sd", "rolling_variance",
        "fixed_global", "fixed_local"]
CONTROLS = ["local_adaptive", "s5_mean", "s5_agreement", "s2", *S5,
            "context_120", "context_300"]
W = CFG["history_seconds"]


def save(name, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / (name + ".csv"), index=False, float_format="%.17g")


def save_json(name, value):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(name):
    return json.loads((TABLES / (name + ".json")).read_text())


def fit_references():
    """One contribution per fitting well, with no validation or held-out fold values."""
    sample = pq.read_table(ROOT / "data/interim/phase_09/9b/normal_candidates_60s.parquet").to_pandas()
    assert sample["normal_fit"].all() and sample.split.eq("train").all()
    change = pd.read_csv(PHASE9 / "9f/normal_floor_by_well.csv")
    folds = bank()
    output = {}
    for fold, model in folds["models"].items():
        wells = model["fit_wells"]
        stats = {}
        for sensor in S5:
            eligible = sample[sample.well.isin(wells)]
            grouped = eligible.groupby("well")
            levels = grouped[sensor+"_latest"].median().dropna()
            spread = grouped[sensor+"_sd"].quantile(.75).dropna()
            steps = change[change.sensor.eq(sensor) & change.well.isin(wells)].abs_q75
            center = float(levels.median())
            within = grouped[sensor+"_latest"].apply(
                lambda x: 1.4826 * np.nanmedian(abs(x.dropna() - x.median())) if x.notna().any() else np.nan
            ).dropna()
            fixed = float(within.median())
            floor = max(float(spread.median()), float(steps.median()), max(abs(center), 1.) * 1e-9)
            stats[sensor] = dict(center=center, floor=floor, scale=max(fixed, floor), wells=len(levels))
        output[fold] = dict(fit_wells=wells, sensors=stats)
    save_json("references", output)
    save("reference_scales", [dict(fold=f, sensor=s, **v) for f, r in output.items()
                              for s, v in r["sensors"].items()])


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def robust_past(x, width):
    result = np.full(len(x), np.nan)
    for a in range(width, len(x), 8192):
        b = min(a + 8192, len(x))
        windows = sliding_window_view(x[a-width:b-1], width)
        middle = np.median(windows, axis=1)
        result[a:b] = 1.4826 * np.median(abs(windows-middle[:, None]), axis=1)
    return result


def cusum(x, allowance):
    def one_side(z):
        cumulative = np.r_[0., np.cumsum(z-allowance)]
        return cumulative[1:] - np.minimum.accumulate(cumulative)[1:]
    return np.maximum(one_side(x), one_side(-x))


def combine(values, how="max", minimum=2):
    finite = np.isfinite(values)
    support = finite.sum(axis=1)
    if how == "mean":
        reduced = np.nansum(values, axis=1) / np.maximum(support, 1)
    else:
        ordered = np.where(finite, values, -np.inf)
        reduced = ordered.max(axis=1) if how == "max" else np.partition(ordered, -2, axis=1)[:, -2]
    return np.where(support >= minimum, reduced, np.nan)


def charts(actual, refs, commissioning=None):
    """Score one contiguous clock span. No stage labels enter this function."""
    names = CORE + ["local_adaptive", "context_120", "context_300"]
    arrays = {method: np.full(actual.shape, np.nan) for method in names}
    for j, sensor in enumerate(S5):
        x = actual[:, j]
        ref = refs[sensor]
        floor, scale = ref["floor"], ref["scale"]
        for start, stop in runs(np.isfinite(x)):
            if stop-start <= W:
                continue
            segment = x[start:stop]
            readings = pd.Series(segment)
            previous = readings.shift(1).rolling(W)
            mean, sd, median = (previous.mean().to_numpy(), previous.std(ddof=0).to_numpy(),
                                previous.median().to_numpy())
            target = slice(start, stop)
            arrays["rolling_z"][target, j] = abs(segment-mean)/np.maximum(sd, floor)
            arrays["robust_z"][target, j] = abs(segment-median)/np.maximum(robust_past(segment, W), floor)
            level = (segment[W:]-ref["center"])/scale
            ready = slice(start+W, stop)
            arrays["fixed_global"][ready, j] = abs(level)
            alpha = CFG["ewma_alpha"]
            arrays["ewma"][ready, j] = abs(lfilter([alpha], [1., alpha-1.], level))
            arrays["cusum"][ready, j] = cusum(level, CFG["cusum_allowance"])
            volatility = readings.rolling(W+1).std(ddof=0).to_numpy()/floor
            arrays["rolling_sd"][target, j] = volatility
            arrays["rolling_variance"][target, j] = volatility**2
            for width in CFG["sensitivity_seconds"]:
                past = readings.shift(1).rolling(width)
                arrays[f"context_{width}"][target, j] = abs(segment-past.mean())/np.maximum(past.std(ddof=0), floor)
        if commissioning is not None:
            first, end = commissioning
            prefix = x[first:end]
            if np.isfinite(prefix).all():
                center = np.median(prefix)
                local_scale = max(1.4826 * np.median(abs(prefix-center)), floor)
                start = end + W
                available = np.isfinite(arrays["rolling_z"][start:, j])
                values = x[start:]
                previous = pd.Series(x).shift(1).rolling(W).median().to_numpy()[start:]
                arrays["fixed_local"][start:, j] = np.where(available, abs(values-center)/local_scale, np.nan)
                arrays["local_adaptive"][start:, j] = np.where(available, abs(values-previous)/local_scale, np.nan)
    rolling = arrays["rolling_z"]
    result = {name: combine(matrix) for name, matrix in arrays.items()}
    result.update(s5_mean=combine(rolling, "mean"), s5_agreement=combine(rolling, "agree"),
                  s2=combine(rolling[:, :2]))
    result.update({sensor: rolling[:, j] for j, sensor in enumerate(S5)})
    eligible = np.isfinite(result["rolling_z"])
    result["missingness"] = np.where(eligible, (~np.isfinite(rolling)).sum(axis=1), np.nan)
    result["constant"] = np.where(eligible, 0., np.nan)
    return result


def score(split):
    if split not in {"train", "validation"}:
        raise ValueError("Only development wells are available")
    if split == "validation":
        frozen = read_json("frozen_detector")
        assert frozen["references_hash"] == digest(TABLES / "references.json")
        assert frozen["config_hash"] == digest(CONFIG)
        save_json("validation_receipt", {"frozen_hash": digest(TABLES / "frozen_detector.json")})
    fits = read_json("references")
    folds = bank()["folds"]
    registry = pd.read_csv(PHASE9 / "normal_reference_instances.csv",
                           parse_dates=["reference_start", "reference_end"]).drop_duplicates("instance")
    registry = {r.instance:r for r in registry.itertuples() if r.split == split}
    directory = DATA / split
    directory.mkdir(parents=True, exist_ok=True)
    for well in well_ids(split):
        fold = folds[well] if split == "train" else "final"
        fit = fits[fold]
        assert well not in fit["fit_wells"]
        target = directory / f"{well}.parquet"
        temporary = target.with_suffix(".tmp")
        writer = None
        try:
            for frame in records(split, well, []):
                x = frame[[f"actual_{s}" for s in S5]].to_numpy(dtype=float)
                commissioning = certified_offsets(frame.timestamp.to_numpy(), registry.get(frame.instance.iloc[0]))
                # Certification applies only to the native run containing the complete prefix.
                scored = charts(x, fit["sensors"], commissioning)
                scored["stage9d"] = frame.Naive_instant.to_numpy()
                values = {name: np.asarray(val, dtype=np.float32) for name, val in scored.items()}
                table = pa.Table.from_pandas(frame[META].assign(**values), preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        temporary.replace(target)
        print(split, well, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit_references()
    else:
        score(sys.argv[1])
