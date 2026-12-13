"""Run from the repository root with python -m src.audit."""
from collections import Counter
import re

import numpy as np
import pandas as pd

from .data_loader import ROOT, settings, dataset_info, instances, open_instance, read_columns


def source_and_well(path):
    prefix = path.stem.split("_")[0]
    if re.fullmatch(r"WELL-\d+", prefix):
        return "real", prefix
    return {"SIMULATED": "simulated", "DRAWN": "hand-drawn"}[prefix], None


def timing(frame):
    t = pd.to_datetime(frame.timestamp).to_numpy(dtype="datetime64[ns]")
    present = ~np.isnat(t)
    dt = np.diff(t) / np.timedelta64(1, "s")
    positive = dt[dt > 0]
    steps, counts = np.unique(positive, return_counts=True)
    step = steps[counts.argmax()] if len(steps) else np.nan
    valid = t[present]
    stats = dict(start=valid.min() if len(valid) else None, end=valid.max() if len(valid) else None,
                 duration_s=(valid.max()-valid.min()) / np.timedelta64(1,"s") if len(valid) else np.nan,
                 missing_times=int((~present).sum()), duplicate_times=len(valid)-len(np.unique(valid)),
                 backwards=int((dt < 0).sum()), cadence_s=step, irregular_steps=int((dt != step).sum()),
                 gaps=int((dt > step).sum()))
    return t, dt, stats


def prehistory(labels, t, dt, step, fault, offset):
    abnormal = np.flatnonzero(np.isfinite(labels) & (labels != 0))
    result = dict(onset_row=None, onset_time=None, onset_label=None, normal_samples=0, history_s=0)
    if not len(abnormal):
        return dict(result, onset_status="no abnormal label")
    i = abnormal[0]
    result.update(onset_row=int(i), onset_time=t[i], onset_label=labels[i])
    if labels[i] not in (fault, fault + offset):
        return dict(result, onset_status="unexpected first label")
    if np.isnat(t[i]) or not np.isfinite(step):
        return dict(result, onset_status="unusable onset time")
    # A row belongs to the pre-onset run only if it is normal AND its next
    # timestamp is exactly one nominal step later (including the onset edge).
    breaks = np.flatnonzero((labels[:i] != 0) | (dt[:i] != step))
    start = breaks[-1] + 1 if len(breaks) else 0
    result.update(normal_samples=int(i-start), history_s=(i-start)*step)
    return dict(result, onset_status="labelled")


def sensor_quality(values, dt, step, frozen_s, continuous):
    valid = ~pd.isna(values)
    observed = int(valid.sum())
    same = valid[1:] & valid[:-1] & (values[1:] == values[:-1]) & (dt == step)
    longest = 0.
    if continuous and observed and same.any():
        edges = np.flatnonzero(np.diff(np.r_[False, same, False]))
        longest = float((edges[1::2]-edges[::2]).max()*step)
    distinct = observed >= 2 and values[valid].min() != values[valid].max()
    return dict(observed=observed, missing=len(values)-observed, unavailable=int(observed == 0),
                constant=int(continuous and observed >= 2 and not distinct),
                frozen=int(continuous and longest >= frozen_s), longest_flat_s=longest)


def run():
    cfg = settings()
    folder = ROOT / cfg["dataset"]
    out = ROOT / cfg["tables"]
    out.mkdir(parents=True, exist_ok=True)
    ini = dataset_info(folder)
    properties = ini["PARQUET_FILE_PROPERTIES"]
    sensors = [s for s in properties if s not in ("timestamp", "class", "state")]
    names = {ini.getint(k, "LABEL"): ini[k]["DESCRIPTION"] for k in ini if "LABEL" in ini[k]}
    offset = ini.getint("EVENTS", "TRANSIENT_OFFSET")
    inventory, quality, counts, schema = [], [], [], Counter()
    for path in instances(folder):
        rec = open_instance(path)
        fields = rec.schema_arrow
        for field in fields:
            schema[field.name, str(field.type), str(rec.schema.column(fields.get_field_index(field.name)).physical_type)] += 1
        source, well = source_and_well(path)
        fault = int(path.parent.name)
        ident = path.relative_to(folder).as_posix()
        frame = read_columns(rec, ["timestamp", "class", "state"])
        n = len(frame)
        assert n == rec.metadata.num_rows and n > 0, ident
        t, dt, stats = timing(frame)
        step = stats["cadence_s"]
        row = dict(instance=ident, folder_class=fault, class_name=names[fault], source=source,
                   well=well, rows=n, bytes=path.stat().st_size, **stats)
        for col in ("class", "state"):
            for value, number in frame[col].value_counts(dropna=False).items():
                counts.append((fault, source, col, value, number))
        if fault:
            row.update(prehistory(frame["class"].to_numpy(dtype=float), t, dt, step, fault, offset))
        inventory.append(row)
        if len(inventory) % 250 == 0:
            print(f"Read {len(inventory)} recording headers...", flush=True)
        for start_col in range(0, len(sensors), 4):
            group = sensors[start_col:start_col + 4]
            block = read_columns(rec, [s for s in group if s in fields.names])
            for sensor in group:
                continuous = not sensor.startswith("ESTADO-")
                values = block[sensor].to_numpy() if sensor in block else np.full(n, np.nan)
                q = sensor_quality(values, dt, step, cfg["frozen_run_seconds"], continuous)
                quality.append(dict(instance=ident, folder_class=fault, source=source, sensor=sensor, **q))
        rec.close()
    inv = pd.DataFrame(inventory)
    q = pd.DataFrame(quality)
    def save(frame, name):
        frame.to_csv(out / (name + ".csv"), index=False)
    save(inv, "inventory")
    save(inv.groupby(["folder_class","class_name","source"]).agg(instances=("rows","size"),
         observations=("rows","sum"), real_wells=("well","nunique")).reset_index(), "distribution")
    save(pd.DataFrame([(*k,v) for k,v in schema.items()], columns=["field","arrow_type","physical_type","files"]), "schema")
    labels = pd.DataFrame(counts, columns=["folder_class","source","field","value","observations"])
    save(labels.groupby(list(labels.columns[:-1]),dropna=False).observations.sum().reset_index(), "labels")
    for keys, name in [(["sensor"], "sensors"), (["folder_class","source","sensor"], "sensor_by_group")]:
        summary = q.groupby(keys).agg(files=("observed","size"), observed=("observed","sum"),
                    missing=("missing","sum"), unavailable_files=("unavailable","sum"),
                    constant_files=("constant","sum"), flat_run_files=("frozen","sum"),
                    longest_flat_s=("longest_flat_s","max")).reset_index()
        summary["missing_pct"] = 100*summary.missing/(summary.observed+summary.missing)
        summary["description"] = summary.sensor.map(properties)
        summary["unit_or_codes"] = summary.description.str.extract(r"\[([^\]]+)\]$")
        save(summary, name)
    faults = inv[inv.folder_class != 0].copy()
    parts = []
    for horizon in cfg["horizons_seconds"]:
        for window in cfg["input_windows_seconds"]:
            # Require the full elapsed window before the prediction instant,
            # and an observed prediction instant on the nominal time grid.
            eligible = ((faults.onset_status == "labelled") & (faults.history_s >= horizon+window)
                        & (horizon % faults.cadence_s == 0))
            tmp = faults.assign(eligible=eligible, eligible_well=faults.well.where(eligible))
            for level, keys in [("all", []), ("class", ["folder_class"]), ("source", ["source"]),
                                ("class_source", ["folder_class","source"]), ("well", ["well"])]:
                base = tmp.assign(scope=level)
                result = base.groupby(["scope"]+keys).agg(instances=("instance","size"),
                         eligible=("eligible","sum"), real_wells=("well","nunique"),
                         eligible_real_wells=("eligible_well","nunique")).reset_index()
                parts.append(result.assign(window_s=window,horizon_s=horizon))
    save(pd.concat(parts, ignore_index=True), "feasibility")
    print(f"Audited {len(inv):,} instances and {inv.rows.sum():,} rows.", flush=True)


if __name__ == "__main__":
    run()

