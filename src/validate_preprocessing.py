"""Lightweight file, split and causality checks for Phase 2. No model training."""
import numpy as np
import pandas as pd

from .data_loader import open_instance, read_columns
from .preprocessing import DATA, DEST, TABLES, HORIZONS, P, WINDOW, clean_signal, trailing


def run():
    m = pd.read_csv(TABLES/"split_manifest.csv",parse_dates=["start","end","owner_start","onset_time"])
    assert m.instance.is_unique and m.groupby("well").split.nunique().max()==1
    assert (pd.crosstab(m.split,m.folder_class)>0).all().all()
    keys = m[m.onset_time.notna()]
    assert not keys.duplicated(["well","onset_time"]).any()
    # Owned intervals can be used for exposure accounting without duplicate well-seconds.
    for _,g in m[m.owner_start<=m.end].groupby("well"):
        g = g.sort_values("owner_start")
        assert (g.owner_start.iloc[1:].to_numpy()>g.end.iloc[:-1].to_numpy()).all()
        assert ((g.end-g.owner_start).dt.total_seconds()+1).sum()==g.owned_seconds.sum()
    for r in m.itertuples():
        with open_instance(DEST/r.instance) as f:
            assert f.metadata.num_rows==r.rows
            assert {"instance","timestamp","class","state","evaluation_owner"}<=set(f.schema_arrow.names)
            assert len(f.read_row_group(0,columns=["class"]))>0
    sensors = m.shared_sensors.iloc[0].split(" + ")
    coverage = pd.read_csv(TABLES/"candidate_set_coverage.csv")
    for row in coverage[coverage.sensor_set==m.shared_sensors.iloc[0]].itertuples():
        ok = m[(m.split==row.split) & m[f"b_event_{row.horizon_s}s"]]
        assert len(ok)==row.complete_events and ok.well.nunique()==row.complete_event_wells
    for r in m[m.auxiliary_sensors.notna()].head(1).itertuples():
        cols = r.auxiliary_sensors.split(" + ")
        with open_instance(DATA/r.instance) as raw, open_instance(DEST/r.instance) as processed:
            pd.testing.assert_frame_equal(read_columns(raw,cols),read_columns(processed,cols))
    channels = list(dict.fromkeys(sensors+P["primary_candidates"]+[P["additional_candidate"]]))
    for r in m.groupby(["split","folder_class"]).head(1).itertuples():
        with open_instance(DATA/r.instance) as f:
            native = read_columns(f,["timestamp","class","state",*channels])
        with open_instance(DEST/r.instance) as f:
            output = read_columns(f,f.schema_arrow.names)
        for field in ["timestamp","class","state",*channels]:
            expected = native[field]
            if field in channels:
                expected = expected.replace([np.inf,-np.inf],np.nan)
            pd.testing.assert_series_equal(expected,output[field],check_dtype=False)
        assert (output.instance==r.instance).all()
        assert np.array_equal(output.evaluation_owner,output.timestamp>=r.owner_start)
        if pd.notna(r.onset_time):
            assert output.timestamp.iloc[int(r.onset_row)]==r.onset_time
            for h in HORIZONS:
                i = int(r.onset_row)
                w = output.iloc[i-h-WINDOW:i-h+1]
                ok = (len(w)==WINDOW+1 and w["class"].eq(0).all() and w[sensors].notna().all().all()
                      and output.evaluation_owner.iloc[i-h-WINDOW:i+1].all())
                assert ok==getattr(r,f"b_event_{h}s")
    signal = pd.Series([3.]*302+[np.nan,np.inf,5.,15.,25.])
    cleaned,flat = clean_signal(signal)
    assert not flat.iloc[299] and flat.iloc[300] and not flat.iloc[302:].any()
    assert cleaned.iloc[302:304].isna().all() and cleaned.iloc[-1]==25.
    for end in [4,100,299,300,304]:
        short, flags = clean_signal(signal.iloc[:end+1])
        pd.testing.assert_series_equal(short,cleaned.iloc[:end+1])
        pd.testing.assert_series_equal(flags,flat.iloc[:end+1])
        pd.testing.assert_series_equal(trailing(short,5),trailing(cleaned,5).loc[:end])
    assert trailing(pd.Series([1.,2.,3.,4.,10.]),5).to_dict()=={4:4.}
    assert clean_signal(pd.Series([np.nan]*10))[0].isna().all()
    print(f"Checked {len(m)} processed files, well separation, unique exposure and event keys, "
          "native alignment and labels in each split/class, missing gaps, flat flags and causal bins.")


if __name__=="__main__":
    run()

