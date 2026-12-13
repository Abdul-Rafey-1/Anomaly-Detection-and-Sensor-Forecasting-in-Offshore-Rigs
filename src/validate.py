"""Reconcile Phase 1 output counts and check raw onsets for the longest window."""
import numpy as np
import pandas as pd
from PIL import Image

from .data_loader import ROOT, settings, dataset_info, instances, open_instance, read_columns


def run():
    cfg = settings()
    folder = ROOT / cfg["dataset"]
    tables = ROOT / cfg["tables"]
    inventory = pd.read_csv(tables / "inventory.csv")
    files = {p.relative_to(folder).as_posix() for p in instances(folder)}
    assert set(inventory.instance) == files and inventory.instance.is_unique
    total = inventory.rows.sum()
    labels = pd.read_csv(tables / "labels.csv")
    assert (labels.groupby("field").observations.sum() == total).all()
    dist = pd.read_csv(tables / "distribution.csv")
    assert dist.instances.sum() == len(files) and dist.observations.sum() == total
    coverage = pd.read_csv(tables / "sensors.csv")
    assert (coverage.observed + coverage.missing == total).all()
    assert (coverage.files == len(files)).all()
    assert (coverage.constant_files <= coverage.files - coverage.unavailable_files).all()

    horizon, window = max(cfg["horizons_seconds"]), max(cfg["input_windows_seconds"])
    offset = dataset_info(folder).getint("EVENTS", "TRANSIENT_OFFSET")
    faults = inventory[inventory.folder_class > 0]
    checked = []
    for row in faults.itertuples():
        with open_instance(folder / row.instance) as recording:
            raw = read_columns(recording, ["timestamp", "class"])
        abnormal = raw["class"].notna() & raw["class"].ne(0)
        if not abnormal.any():
            assert row.onset_status == "no abnormal label"
            continue
        idx = np.flatnonzero(abnormal)[0]
        assert row.onset_row == idx and row.onset_label == raw["class"].iloc[idx]
        assert pd.Timestamp(row.onset_time) == raw.timestamp.iloc[idx]
        if row.onset_status != "labelled":
            continue
        assert row.onset_label in (row.folder_class, row.folder_class + offset)
        onset = raw.timestamp.iloc[idx]
        segment = raw.iloc[:idx+1]
        segment = segment[segment.timestamp >= onset-pd.Timedelta(seconds=horizon+window)]
        starts_on_time = (onset-segment.timestamp.iloc[0]).total_seconds() >= horizon+window
        contiguous = segment.timestamp.diff().dropna().eq(pd.Timedelta(seconds=row.cadence_s)).all()
        eligible = starts_on_time and contiguous and segment["class"].iloc[:-1].eq(0).all()
        assert bool(eligible) == (row.history_s >= horizon+window), row.instance
        if eligible:
            checked.append(row.instance)
    f = pd.read_csv(tables / "feasibility.csv")
    result = f[(f.scope=="all") & (f.horizon_s==horizon) & (f.window_s==window)].iloc[0]
    assert len(checked) == result.eligible
    assert faults[faults.instance.isin(checked)].well.nunique() == result.eligible_real_wells
    for (h,w), batch in f.groupby(["horizon_s","window_s"]):
        summary = batch[batch.scope=="all"].iloc[0]
        for scope in ["source","class","class_source"]:
            subset = batch[batch.scope==scope]
            assert subset.eligible.sum() == summary.eligible and subset.instances.sum() == len(faults)
    for name in ["classes","sources","availability","flatlines","durations","history","examples_and_stages"]:
        with Image.open(ROOT/cfg["figures"]/(name+".png")) as img:
            img.verify()
    print(f"Validated inventory, sensor and label totals, nine horizon/window summaries, "
          f"{len(faults):,} raw first-onset checks and seven PNGs.")


if __name__ == "__main__":
    run()

