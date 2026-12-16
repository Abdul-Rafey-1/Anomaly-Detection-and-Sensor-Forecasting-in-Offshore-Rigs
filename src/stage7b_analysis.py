"""Descriptive training-only comparisons on the Stage 7B feature matrices."""
from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .expanded_feature_engineering import (CONFIGS, HORIZONS, SENSORS, STORE, STRIDE, TABLES,
                                            WINDOWS, definitions, policy_key, predictors)

FEATURES = definitions().feature.tolist()
PRIMARY = predictors("S5", indicators=True)
CONTROL_LEADS = range(630, 1900, 315)
KEY = ["instance", "origin"]
META = ["instance", "well", "folder", "origin", "onset", "y300", "y60"]


def coverage(data, w):
    for name in CONFIGS:
        policies = ["complete"] if name == "S2" else ["core", "any_two", "complete"]
        for policy in policies:
            mask = policy_key(name, policy)
            eligible = data.loc[data[mask], META + [f"seconds_{mask}_{h}" for h in HORIZONS]]
            for h in HORIZONS:
                target = f"y{h}"
                for folder, g in [("all", eligible), *eligible.groupby("folder")]:
                    hits = g[g[target].eq(1)]
                    yield dict(split="train", window=w, horizon=h, configuration=name, policy=policy,
                               folder=folder, events=hits.instance.nunique(), event_wells=hits.well.nunique(),
                               positives=len(hits), negatives=g[target].eq(0).sum(),
                               normal_hours=g[f"seconds_{mask}_{h}"].sum()/3600)


def training_sample(w):
    """Keep all risk windows, five earlier controls and 1 in 20 normal grid times."""
    meta, samples = [], []
    with pq.ParquetFile(STORE / f"train_{w}.parquet") as parquet:
        for block in parquet.iter_batches(batch_size=16384):
            frame = block.to_pandas()
            meta.append(frame.drop(columns=FEATURES))
            lead = (frame.onset - frame.origin).dt.total_seconds()
            controls = np.zeros(len(frame), dtype=bool)
            for start in CONTROL_LEADS:
                controls |= lead.between(start, start+STRIDE-1).to_numpy()
            grid = frame.origin.dt.minute.mod(5).eq(0) & frame.origin.dt.second.eq(0)
            risk = frame.y300.eq(1)
            sample = frame.loc[controls | grid | risk, META + ["S5"] + FEATURES].copy()
            sample["control"] = controls[controls | grid | risk]
            sample["normal_grid"] = grid.loc[sample.index]
            samples.append(sample)
    return pd.concat(meta, ignore_index=True), pd.concat(samples, ignore_index=True)


def describe(sample, w):
    """Summaries on the broad six-channel population, preserving all positive origins."""
    result = []
    for h in HORIZONS:
        for target in [0, 1]:
            mask = sample[f"y{h}"].eq(target)
            if not target:
                mask &= sample.normal_grid
            x = sample.loc[mask, FEATURES]
            summary = x.describe(percentiles=[.25, .5, .75]).T
            summary["undefined_fraction"] = x.isna().mean()
            result.append(summary.rename_axis("feature").reset_index().assign(
                window=w, horizon=h, target=target, sampled_rows=len(x)))
    return pd.concat(result, ignore_index=True)


def redundancy(sample, w):
    # At most twenty normal rows per recording limit the weight of long files.
    normal = sample[sample.normal_grid & sample.y300.eq(0)]
    normal = normal.groupby("instance").head(20)
    pre = sample[sample.y300.eq(1)].groupby("instance").head(1)
    for period, group in [("normal", normal), ("early_risk", pre)]:
        x = group[FEATURES]
        available = x.notna().astype("int32")
        counts = available.T @ available
        corr = x.corr(method="spearman", min_periods=10)
        for a, b in combinations(FEATURES, 2):
            if np.isfinite(corr.at[a, b]):
                yield dict(window=w, period=period, first=a, second=b,
                           shared=counts.at[a, b], spearman=corr.at[a, b])


def missingness(sample, w):
    """Compare well and folder patterns using one vote per recording."""
    flags = [s + "_incomplete" for s in SENSORS]
    for h in HORIZONS:
        for target in (0, 1):
            group = sample[sample[f"y{h}"].eq(target)]
            if target == 0:
                group = group[group.normal_grid]
            grouped = group.groupby(["well", "folder", "instance"])[flags].mean().reset_index()
            for field in ["well", "folder"]:
                for key, rows in grouped.groupby(field):
                    for sensor, flag in zip(SENSORS, flags):
                        yield dict(window=w, horizon=h, target=target, by=field, value=key,
                                   sensor=sensor, recordings=len(rows), wells=rows.well.nunique(),
                                   incomplete_fraction=rows[flag].mean())


def matched_contrasts(samples):
    """Common risk time and earlier times across histories, paired separately by feature."""
    # Longest input ensures all shorter histories are available at the same origins.
    long = samples[max(WINDOWS)]
    result = []
    for config, cols in [("S5", PRIMARY), ("S6", [f for f in FEATURES if f not in PRIMARY])]:
        population = long[long.S5] if config == "S5" else long
        for h in HORIZONS:
            lead = (population.onset - population.origin).dt.total_seconds()
            risk = population[population[f"y{h}"].eq(1) & lead.gt(h-STRIDE)]
            assert risk.instance.is_unique
            for row in risk.itertuples():
                controls = population[population.control & population.instance.eq(row.instance)]
                if len(controls) < 3:
                    continue
                keys = [(row.instance, time) for time in [row.origin, *controls.origin]]
                cube = np.stack([sample.loc[keys, cols].to_numpy(dtype=float) for sample in samples.values()])
                complete = np.isfinite(cube).all(axis=0)
                valid = complete[0] & (complete[1:].sum(axis=0) >= 3)
                if not valid.any():
                    continue
                for w, matrix in zip(samples, cube):
                    before = np.where(complete[1:, valid], matrix[1:, valid], np.nan)
                    event = matrix[0, valid]
                    earlier = np.nanmedian(before, axis=0)
                    score = np.nanmean(np.sign(event - before), axis=0)
                    result.append(pd.DataFrame(dict(feature=np.array(cols)[valid], window=w,
                        horizon=h, folder=row.folder, well=row.well, instance=row.instance,
                        origin=row.origin, pre=event, normal=earlier, rank_score=score)))
    return pd.concat(result, ignore_index=True)


def relevance(paired):
    keys = ["window", "horizon", "folder", "feature"]
    per_well = paired.groupby(keys + ["well"]).rank_score.mean().reset_index()
    scores = per_well.groupby(keys).rank_score.agg(["mean", "size", "min", "max", "sum"])
    result = paired.assign(delta=paired.pre-paired.normal).groupby(keys).agg(
        events=("instance", "size"), median_pre=("pre", "median"),
        median_earlier=("normal", "median"), median_change=("delta", "median"))
    result["wells"] = scores["size"]
    result["well_score"] = scores["mean"]
    denominator = (scores["size"] - 1).where(scores["size"] >= 3)
    result["omit_min"] = (scores["sum"] - scores["max"]) / denominator
    result["omit_max"] = (scores["sum"] - scores["min"]) / denominator
    return result.reset_index().merge(definitions(), on="feature", validate="many_to_one")


def run():
    samples, distributions, counts, pairs, flags = {}, [], [], [], []
    for w in WINDOWS:
        data, sample = training_sample(w)
        counts.extend(coverage(data, w))
        distributions.append(describe(sample, w))
        pairs.extend(redundancy(sample, w))
        flags.extend(missingness(sample, w))
        samples[w] = sample.set_index(KEY, drop=False).sort_index()
        del data
    paired = matched_contrasts(samples)
    paired.to_parquet(STORE/"training_contrasts.parquet", index=False, compression="zstd")
    results = {"window_coverage_comparison": pd.DataFrame(counts),
               "expanded_feature_summary": pd.concat(distributions).merge(definitions(), on="feature"),
               "feature_relevance": relevance(paired), "feature_redundancy": pd.DataFrame(pairs),
               "stage7b_missingness": pd.DataFrame(flags)}
    for name, table in results.items():
        table.to_csv(TABLES/f"{name}.csv", index=False, float_format="%.10g")
        print(name, len(table))


if __name__ == "__main__":
    run()

