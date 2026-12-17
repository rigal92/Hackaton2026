# 1.3. Decision-Making Forensics  (Kamyar Barakati, UTK)

## Challenge:

Reverse-engineer the hidden decision-making strategy of a Large Language Model (LLM) from its recorded choices.

At each decision step, the LLM receives 20 candidate microscopy image patches and selects one as the next location for exploration. Although we observe its decisions, we do not know the objective driving them.

The challenge is to discover **what the LLM values, why it prefers certain image patches over others, and whether its inferred preferences can predict future decisions.**

## Input:

- Original AFM microscopy image.
- Recorded GPT decision traces.
- Simulated decision traces with undisclosed objectives.
- Candidate image patches and the corresponding selections at each decision step.

## Expected output:

- An interpretable mathematical reward function that approximates the LLM's decision-making strategy.
- Identification of relevant image characteristics and their contributions to the inferred objective.
- Prediction of LLM selections on unseen candidate sets.
- Quantitative evaluation of prediction accuracy (random baseline: 5%).
- Visualization comparing actual and predicted decisions.
- Scientific interpretation of the discovered preferences and their limitations.

**The ultimate goal is not simply to predict what the LLM selects, but to discover why it makes those selections.**

Participants are free to develop their own methodology.

**GitHub:** [Challenge repository](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.4_Decision-making%20forensic)

## Contacts:

Kamyar Barakati ([kbarakati@vols.utk.edu](mailto:kbarakati@vols.utk.edu))

## Patch policy analysis

From the repository root, install the package with its analysis dependencies,
generate the Amplitude 2 feature table, and fit the choice models.

```bash
python3 -m pip install -e '.[notebook]'
python3 -m patch_policy.main
python3 -m patch_policy.fit_feature_table --table results/feature_table_CH2.csv
```

The feature table contains one row per candidate and uses the `selected` column
to record the chosen candidate at each step. The PDF report compares full,
PCA-reduced, within-decision rank, and Lasso conditional logistic regression
models. It includes a chronological holdout and five-fold cross-validation
using contiguous blocks of steps. All candidates at a step stay together.

Install the optional ranking dependencies and add `--xgboost` to include pairwise
XGBoost results.

```bash
python3 -m pip install -e '.[notebook,ranking]'
python3 -m patch_policy.fit_feature_table --table results/feature_table_CH2.csv --xgboost
```

To export a PDF with one page per decision and all six AFM channels, run the
following command. Pass explicit trace paths to export a subset.

```bash
python3 -m patch_policy.export_patch_analysis
```

The default output is `results/patch_analysis.pdf`. A red outline marks the
selected candidate in each channel.

## Extract all AFM channels for each candidate

Pass `add_patch_traces` a scan in `(channel, y, x)` order and the decisions returned by `load_traces`. For the supplied IBW scan, transposing the wave axes aligns the channels with the recorded patches.

```python
from igor2 import binarywave
from patch_policy import add_patch_traces, load_traces

scan = binarywave.load("data/scan_main_0000.ibw")["wave"]["wData"]
img = scan.transpose(2, 1, 0)
trace = load_traces(["data/gpt_decision_trace_0.pkl"])
expanded = add_patch_traces(img, trace)

decision = expanded[0]
selected_channels = decision.patches[decision.selected]  # (channel, y, x)
selected_origin = decision.position[decision.selected]   # top-left (x, y)
```

Each expanded decision retains its step, selected index, and score. Its `position` list follows candidate order, and its `patches` array has shape `(candidate, channel, y, x)`. The extracted pixels retain the scan's intensity values.
