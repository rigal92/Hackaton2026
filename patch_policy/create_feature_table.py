"""Extract the feature table for the configured AFM scan channels."""

from pathlib import Path

import numpy as np
import pandas as pd
from igor2 import binarywave

from patch_policy import DEFAULT_FEATURES, add_patch_traces, load_traces
from patch_policy.features import calc_features, extract_features

DATA_DIR = Path("data")
SCAN_FILE = DATA_DIR / "scan_main_0000.ibw"
REFERENCE_CHANNEL = 2
CHANNELS = [0,2,4,5]
TRACE_PATTERN = "*_decision_trace_*.pkl"
TABLE_OUT = "results/feature_table_reducedCH.csv"

wave = binarywave.load(str(SCAN_FILE))["wave"]["wData"]
scan_channels = wave.transpose(2, 1, 0)

paths = sorted(DATA_DIR.glob(TRACE_PATTERN))
traces = load_traces(paths)
aligned = add_patch_traces(scan_channels, traces, ref_channel=REFERENCE_CHANNEL)

def rename_trace(name):
    return name.replace("gpt_decision_trace", "gpt").replace("simulated_decision_trace", "sim")

channel_min = scan_channels.min(axis=(1, 2))
channel_range = np.ptp(scan_channels, axis=(1, 2))
feature_cache = {}


def channel_features(patch, channel):
    key = (channel, patch.shape, patch.tobytes())
    if key not in feature_cache:
        suffix = f"_ch{channel}"
        values = calc_features(patch, DEFAULT_FEATURES, suffix=suffix)

        # The descriptors expect [0, 1] intensities. Use one scale per scan channel.
        span = channel_range[channel]
        normalized = (patch - channel_min[channel]) / span if span > 0 else np.zeros_like(patch)
        values.update({f"{name}{suffix}": value for name, value in extract_features(normalized).items()})
        feature_cache[key] = values
    return feature_cache[key]

results = {}

for trace in aligned:
    for idx, patches in enumerate(trace.patches):
        row = {}
        for channel, patch in enumerate(patches):
            if channel not in CHANNELS:
                continue
            row.update(channel_features(patch, channel))
        results[rename_trace(trace.trace), trace.step, idx, trace.selected] = row

df = pd.DataFrame.from_dict(results, orient="index")
df.index.names = ["trace", "step", "patch", "selected"]
df.to_csv(TABLE_OUT)

print(df)
