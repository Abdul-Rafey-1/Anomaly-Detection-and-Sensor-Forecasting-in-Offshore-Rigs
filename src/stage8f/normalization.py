"""Reference blocks end no later than the left edge of each input."""
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import CFG, DATA, FILES, SENSORS, save

OPT = CFG["stage_8fb"]
W = CFG["configurations"]["main"]["history_min"]
B = OPT["reference_minutes"]
OUT = DATA / "8fb"
assert OPT["configuration"] == "main" and OPT["stride_min"] == 1
assert W == B == OPT["reference_min_complete"] == 30
MIN = pd.Timedelta(minutes=1)


def inputs():
    """Read only the owned, development-only Stage 8F-A minute and origin caches."""
    bins = pd.read_parquet(DATA/"minutes.parquet").sort_values(["well", "origin"])
    grid = pd.read_parquet(DATA/"main_eligibility.parquet", filters=[("stride_min", "=", 1)])
    for df in (bins, grid):
        assert not df.duplicated(["well", "origin"]).any()
        owner = FILES.set_index("instance").loc[df.instance]
        assert (df.well.to_numpy() == owner.well.to_numpy()).all()
        assert (df.folder.to_numpy() == owner.folder_class.to_numpy()).all()
    return bins, grid.sort_values(["well", "origin"]).reset_index(drop=True)


def complete_blocks(frame):
    """One recording. Return indices where the preceding B bins including this one are complete."""
    assert frame.instance.nunique() == frame.well.nunique() == 1
    assert frame.origin.is_monotonic_increasing and frame.origin.is_unique
    if len(frame) < B:
        return np.zeros((0, len(SENSORS)), bool)
    x = frame[SENSORS].to_numpy()
    continuous = frame.origin.diff(B-1).eq((B-1)*MIN).to_numpy()[B-1:]
    return continuous[:, None] & np.lib.stride_tricks.sliding_window_view(
        np.isfinite(x), B, axis=0).all(axis=-1)


def commission(verified):
    """First complete block for each channel. Pass only externally verified commissioning bins.
    Precomputing the ledger is equivalent to freezing on arrival because use is time-gated.
    """
    blocks = {}
    for name, frame in verified.groupby("instance", sort=False):
        valid = complete_blocks(frame)
        for j, s in enumerate(SENSORS):
            starts = np.flatnonzero(valid[:, j])
            if not starts.size:
                continue
            segment = frame.iloc[starts[0]:starts[0]+B]
            key = frame.well.iloc[0], s
            end = segment.origin.iloc[-1]
            if key not in blocks or end < blocks[key]["end"]:
                x = segment[s].to_numpy()
                blocks[key] = dict(well=key[0], sensor=s, instance=name,
                                   start=end-B*MIN, end=end, mean=x.mean(), sd=x.std(ddof=1),
                                   mad=np.median(abs(x-np.median(x))))
    return blocks


def usable(mean, sd):
    return np.isfinite(sd) & (sd > OPT["relative_floor"]*np.maximum(1, abs(mean)))


def histories(frame, times, blocks):
    """Return raw inputs and reference arrays. No targets, event times or state labels required."""
    valid = complete_blocks(frame)
    clock = pd.DatetimeIndex(frame.origin)
    idx = clock.get_indexer(times)
    if (idx < W-1).any() or not (clock[idx]-clock[idx-W+1] == (W-1)*MIN).all():
        raise ValueError("Missing input minutes or recording boundary")
    x = frame[SENSORS].to_numpy()[idx[:, None]+np.arange(1-W, 1)]
    complete = np.isfinite(x).all(axis=1)
    raw = np.where(complete[:, None, :], x, np.nan)
    edge = clock[idx] - W*MIN
    shape = complete.shape
    fixed = [np.full(shape, np.nan), np.full(shape, np.nan),
             np.full(shape, np.datetime64("NaT"), dtype="datetime64[ns]")]
    for j, sensor in enumerate(SENSORS):
        block = blocks.get((frame.well.iloc[0], sensor))
        if block is not None:
            ready = edge >= block["end"]
            for a, k in zip(fixed, ("mean", "sd", "end")):
                a[ready, j] = block[k]

    # The local reference is (t-W-B, t-W]. A missing bin breaks that channel's block.
    start = idx-W-B+1
    safe = np.maximum(start, 0)
    ready = (start >= 0) & (clock[safe] == edge-(B-1)*MIN)
    ok = ready[:, None] & valid[safe]
    ref = frame[SENSORS].to_numpy()[safe[:, None]+np.arange(B)]
    ref = np.where(ok[:, None, :], ref, np.nan)
    trailing = [ref.mean(axis=1), ref.std(axis=1, ddof=1),
                np.where(ok, edge.to_numpy(dtype="datetime64[ns]")[:, None], np.datetime64("NaT"))]
    return raw, {"fixed": fixed, "trailing": trailing}, idx


def normalize(x, reference):
    """One affine map per channel and origin, fixed across all 30 input minutes."""
    mean, sd, _ = reference
    scale = np.where(usable(mean, sd), sd, np.nan)
    return (x-mean[:, None, :])/scale[:, None, :]

