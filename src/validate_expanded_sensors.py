"""Independent checks against Phase 2, the original RF inventory and raw inputs."""
import numpy as np
import pandas as pd

from .expanded_sensors import (CHANNELS, SETS, CONTINUOUS, HORIZONS, W, TABLES,
                               training_manifest, read, availability, features)


def validate():
    train = training_manifest()
    q = pd.read_csv(TABLES / "expanded_sensor_analysis.csv")
    e = pd.read_csv(TABLES / "sensor_event_coverage.csv")
    c = pd.read_csv(TABLES / "sensor_configuration_comparison.csv")
    assert set(e.instance) == set(train.dropna(subset=["onset_time"]).instance)
    assert not e.duplicated(["instance", "horizon", "sensor"]).any()
    assert len(e) == len(CHANNELS) * len(HORIZONS) * e.instance.nunique()
    assert e.loc[~e.complete, "mean"].isna().all()
    assert e.filter(regex="^rank_").abs().max().max() <= 1
    assert (e.varying <= e.complete).all()
    old = pd.read_csv(TABLES / "sensor_window_coverage.csv")
    inventory = pd.read_csv(TABLES / "fault_origin_inventory.csv")
    for h in HORIZONS:
        overall = q[q.folder.eq("all") & q.horizon.eq(h)].set_index("sensor")
        previous = old[old.split.eq("train") & old.horizon_s.eq(h)].set_index("sensor")
        np.testing.assert_array_equal(overall.loc[CONTINUOUS, "complete_events"],
                                      previous.loc[CONTINUOUS, "complete_events"])
        assert (overall.seconds == train.normal_seconds.sum()).all()
        totals = inventory[inventory.split.eq("train") & inventory.horizon.eq(h)]
        base = c[c.folder.eq("all") & c.configuration.eq("baseline") &
                 c.horizon.eq(h) & c.policy.eq("complete")].iloc[0]
        assert base.positives == totals.positives.sum() and base.negatives == totals.negatives.sum()
        assert base.events == totals.positives.gt(0).sum()
        np.testing.assert_allclose(base.normal_hours * 3600, totals.negative_seconds.sum())
        detail = e[e.horizon.eq(h)].pivot(index="instance", columns="sensor", values="complete")
        for name, sensors in SETS.items():
            counts = detail[sensors].sum(axis=1)
            policies = c[c.configuration.eq(name) & c.horizon.eq(h) & c.folder.eq("all")].set_index("policy")
            assert policies.loc["complete", "exact_events"] == (counts == len(sensors)).sum()
            assert policies.loc["any_two", "exact_events"] == (counts >= 2).sum()
            assert policies.loc["core_required", "events"] == base.events
            assert policies.normal_hours.min() >= policies.loc["complete", "normal_hours"] - 1e-8

    for record in train.dropna(subset=["onset_time"]).itertuples():
        raw = read(record.instance, ["timestamp", "class", *CHANNELS])
        for h in HORIZONS:
            end = record.onset_time - pd.Timedelta(seconds=h)
            part = raw.loc[raw.timestamp.between(end - pd.Timedelta(seconds=W-1), end)]
            assert len(part) == W and part.timestamp.min() >= record.owner_start
            assert part["class"].eq(0).all() and part.timestamp.max() < record.onset_time
            result = e[e.instance.eq(record.instance) & e.horizon.eq(h)].set_index("sensor").loc[CHANNELS]
            np.testing.assert_array_equal(np.isfinite(part[CHANNELS]).sum(), result.observed)
            for s in result[result.complete].index:
                x = part[s].to_numpy()
                slope = np.polyfit(np.arange(W), x-x[0], 1)[0] * 60
                np.testing.assert_allclose(slope, result.loc[s, "slope"], atol=1e-7)
    x = np.arange(150, dtype=float)
    x[67:71] = np.nan
    valid = np.ones(len(x), dtype=bool)
    valid[135] = False
    raw, carried = availability(x, valid)
    assert not raw[67] and carried[67:69].all() and not carried[69] and not carried[135]
    assert not availability(np.full_like(x, np.nan), valid)[1].any()
    assert features(np.arange(W))["slope"] == 60
    # Compare the two-second rule to an independent streaming implementation.
    rng = np.random.default_rng(42)
    values = rng.normal(size=2000)
    values[rng.random(len(values)) < .12] = np.nan
    owned = rng.random(len(values)) > .01
    expected = []
    age, run = 3, 0
    for reading, ok in zip(values, owned):
        age = 0 if np.isfinite(reading) else age + 1
        if not ok:
            age = 3
        run = run + 1 if age <= 2 else 0
        expected.append(run >= W)
    np.testing.assert_array_equal(availability(values, owned)[1], expected)
    sensitivity = pd.read_csv(TABLES / "expanded_well_sensitivity.csv")
    selected = e[e.folder.eq(2) & e.sensor.eq("T-TPT") & e.horizon.eq(300) &
                 e.complete & e.controls.ge(3)]
    wells = selected.groupby("well").rank_slope.mean()
    omitted = [wells.drop(well).mean() for well in wells.index]
    row = sensitivity.query("folder == '2' and sensor == 'T-TPT' and horizon == 300 and feature == 'slope'").iloc[0]
    np.testing.assert_allclose([row.omit_min, row.omit_max], [min(omitted), max(omitted)])
    print("Verified training isolation, disjoint ownership, all event windows, slopes, "
          "causal gap handling, Phase 2 coverage and Module B exposure at both horizons.")


if __name__ == "__main__":
    validate()

