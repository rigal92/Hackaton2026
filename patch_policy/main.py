
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from igor2 import binarywave
from IPython.display import display

from patch_policy import DEFAULT_FEATURES, add_patch_traces, audit_overlap, load_traces
from patch_policy.features import calc_features, extract_features
from patch_policy.channel_analysis import analyze_channel

DATA_DIR = Path("data")
SCAN_FILE = DATA_DIR / "scan_main_0000.ibw"
REFERENCE_CHANNEL = 2
CHANNEL_NAMES = ("Height", "Amplitude 1", "Amplitude 2", "Phase 1", "Phase 2", "Frequency")
# TRAIN_FILES = ["gpt_decision_trace_0.pkl", "gpt_decision_trace_1.pkl"]
# TEST_FILES = ["gpt_decision_trace_2.pkl"]
REGULARIZATION = 0.1
PCA_VARIANCE = 0.90
MAX_FEATURES = 5
TRACE_TRAIN_FRACTION = 0.8
TRACE_PATTERN = "*_decision_trace_*.pkl"
TABLE_OUT = "results/feature_table.csv"

feature_functions = DEFAULT_FEATURES.copy()
# Uncomment to add another scalar hypothesis and rerun from here.
# feature_functions["mean_absolute_deviation"] = lambda p: np.abs(p - p.mean()).mean()


wave = binarywave.load(str(SCAN_FILE))["wave"]["wData"]
scan_channels = wave.transpose(2, 1, 0)
if len(scan_channels) != len(CHANNEL_NAMES):
    raise ValueError("Provide one channel name for each image channel")

paths = sorted(DATA_DIR.glob(TRACE_PATTERN))
# paths = sorted(DATA_DIR.glob(TRACE_PATTERN))[:2]
traces = load_traces(paths)
aligned = add_patch_traces(scan_channels, traces, ref_channel=REFERENCE_CHANNEL)
# print(aligned[1].patches.shape)

def rename_trace(name):
    return name.replace("gpt_decision_trace", "gpt").replace("simulated_decision_trace", "sim")

channel_min = scan_channels.min(axis=(1, 2))
channel_range = np.ptp(scan_channels, axis=(1, 2))
feature_cache = {}


def channel_features(patch, channel):
    key = (channel, patch.shape, patch.tobytes())
    if key not in feature_cache:
        suffix = f"_ch{channel}"
        values = calc_features(patch, feature_functions, suffix=suffix)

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
            row.update(channel_features(patch, channel))
        results[rename_trace(trace.trace), trace.step, idx, trace.selected] = row

df = pd.DataFrame.from_dict(results, orient="index")
df.index.names = ["trace", "step", "patch", "selected"]
df.to_csv(TABLE_OUT)

print(df)


for index, name in enumerate(CHANNEL_NAMES):
    print(f"Analyzing {name}", flush=True)
    
    # channel_results[name] = analyze_channel(
    #     scan_channels[index], pooled_train, pooled_test, individual_traces, feature_functions,
    #     regularization=REGULARIZATION, pca_variance=PCA_VARIANCE, max_features=MAX_FEATURES,
    #     trace_train_fraction=TRACE_TRAIN_FRACTION,
    # )
