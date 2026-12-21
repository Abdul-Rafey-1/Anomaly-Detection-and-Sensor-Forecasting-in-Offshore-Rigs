"""Development matrices and fixed training-well folds for Stage 8A."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .expanded_feature_engineering import (CONFIGS, STORE, WINDOWS, BASIC, batches,
                                            channel_features, definitions, check_clock)
from .feature_engineering import ROOT, CFG, P, TABLES, HORIZONS
from .preprocessing import read

OPTIONS = CFG["stage_8a"]
CACHE = ROOT / OPTIONS["directory"]
MODELS = ROOT / "models" / "stage_8a"
SEED = P["seed"]
FOLDS = {f"WELL-{well:05}": i for i, wells in enumerate(OPTIONS["folds"], 1) for well in wells}
SENSORS = {**CONFIGS, "PDG": ["P-TPT", "T-TPT", "P-ANULAR", "P-PDG", "P-JUS-CKGL"]}
COMPACT = ["sd", "max_rate", "slope", "diff_sd", "acf15"]
EXTRA = ["slope", "diff_sd", "acf1", "acf15", "range"]
KEY = ["instance", "origin"]
META = ["instance", "origin", "onset", "well", "folder"]


def columns(config, group):
    sensors = SENSORS[config]
    if group == "missing":
        return [s+"_incomplete" for s in sensors]
    if group == "compact":
        return [f"{s}_{key}" for s in sensors for key in COMPACT]
    if group not in ("basic", "univariate", "cross", "flags"):
        raise ValueError(group)
    keys = BASIC if group == "basic" else BASIC + EXTRA
    names = [f"{s}_{key}" for s in sensors for key in keys]
    if group in ("cross", "flags"):
        names.extend(r.feature for r in definitions().itertuples()
                     if r.group == "cross" and set(r.requires.split(",")) <= set(sensors))
    if group == "flags":
        names.extend(columns(config, "missing"))
    return names


def pdg_features(frame):
    """P-PDG is optional on exactly the same 121-point S2 inputs as the replaced gauge."""
    result = np.full((len(frame), len(COMPACT)), np.nan, dtype="float32")
    core = frame[frame.S2]
    for instance, rows in core.groupby("instance", sort=False):
        raw = read(instance, ["timestamp", "P-PDG"])
        end = check_clock(raw).get_indexer(rows.origin)
        assert (end >= 120).all()
        windows = sliding_window_view(raw["P-PDG"].to_numpy(), 121)
        for start in range(0, len(rows), 2048):
            sl = slice(start, start+2048)
            x = windows[end[sl]-120]
            valid = np.isfinite(x).all(axis=1)
            feat = channel_features(x[valid])
            result[rows.index[sl][valid]] = np.column_stack([feat[key] for key in COMPACT])
    return pd.DataFrame(result, columns=["P-PDG_"+key for key in COMPACT])


def prepare(split):
    if split not in ("train", "validation"):
        raise ValueError("Stage 8A accepts development splits only.")
    CACHE.mkdir(parents=True, exist_ok=True)
    selected = columns("S6", "flags")
    flags = ["S2", "S4", "S5", "S6"]
    exposure = [f"seconds_{name}_{h}" for name in flags for h in HORIZONS]
    for w in WINDOWS:
        # The 60-second view contains every valid longer-horizon origin in these files.
        blocks = []
        for x, y, meta in batches(split, w, 60, "S6", "any_two", indicators=True):
            blocks.append(pd.concat([meta[META], y, x[selected].astype("float32")], axis=1))
        frame = pd.concat(blocks, ignore_index=True)
        del blocks
        additional = pd.read_parquet(STORE / f"{split}_{w}.parquet",
                                     columns=KEY + flags + exposure + ["y300", "y60"])
        assert not ((additional.y60 < 0) & (additional.y300 >= 0)).any()
        additional = additional[additional.y60 >= 0].reset_index(drop=True)
        for key in KEY + ["y60"]:
            assert frame[key].equals(additional[key])
        frame = pd.concat([frame, additional[flags + exposure + ["y300"]]], axis=1)
        assert not frame.duplicated(["well", "origin"]).any()
        if split == "train":
            assert set(frame.well) == set(FOLDS)
            if w == 120:
                frame = pd.concat([frame, pdg_features(frame)], axis=1)
        else:
            assert set(frame.well).isdisjoint(FOLDS)
        path = CACHE / f"{split}_{w}.parquet"
        frame.to_parquet(path.with_suffix(".tmp"), compression="zstd", index=False)
        path.with_suffix(".tmp").replace(path)
        print(split, w, len(frame), flush=True)


def population(split, w, h, scope):
    if split not in ("train", "validation") or w not in WINDOWS or h not in HORIZONS:
        raise ValueError("Unsupported development matrix.")
    policy = {"core":"S2", "matched":"S5", "broad":"S5", "S4":"S4", "S6":"S6"}[scope]
    exposure = f"seconds_{policy}_{h}"
    target = f"y{h}"
    frame = pd.read_parquet(CACHE / f"{split}_{w}.parquet")
    frame = frame[frame[policy] & (frame[target] >= 0)].copy()
    if scope == "matched" and w != 300:
        long = pd.read_parquet(CACHE / f"{split}_300.parquet", columns=KEY+["S5", target, exposure])
        long = long[long.S5 & (long[target] >= 0)]
        frame = frame.drop(columns=exposure).merge(long[KEY+[target, exposure]],
                    on=KEY+[target], validate="one_to_one")
        assert len(frame) == len(long)
    frame = frame.rename(columns={target:"target", exposure:"negative_seconds"})
    frame = frame.sort_values(KEY, ignore_index=True)
    frame["fold"] = frame.well.map(FOLDS) if split == "train" else 0
    return frame


if __name__ == "__main__":
    prepare("train")

