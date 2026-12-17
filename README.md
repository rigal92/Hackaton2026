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

Open [patch_policy_analysis.ipynb](patch_policy_analysis.ipynb) and run it from the repository root. The notebook reads the supplied trace files directly. To install the package and its notebook dependencies and launch JupyterLab in a new environment, run these commands from the repository root.

```bash
python3 -m pip install -e '.[notebook]'
jupyter lab patch_policy_analysis.ipynb
```

The notebook compares a full conditional logit model, a PCA-reduced model, and a model refitted on selected original features. It computes the 12 default scalar features and the 95 [documented descriptors](feature_definitions.csv) independently on each of the six AFM channels. The comparison tables cover all channels. Change `CHANNEL` to inspect one channel's weights, per-step feature ranks, and predictions. Edit `feature_functions` to test a new scalar feature, or change the trace files to study another recorded policy. The GPT traces contain selections without recorded scores. The fitted utility is the score the package assigns to a candidate.

The individual-trace section uses `fit_by_trace` to fit every matching GPT and simulated trace separately. The default split trains on the first 80% of each trace and evaluates on its remaining steps. The notebook shows each trace's signed feature weights, retained features, and accuracy.

```python
from dataclasses import replace
from pathlib import Path

from patch_policy import ChoiceModel, PatchFeatures, evaluate, load_traces
from patch_policy.features import DEFAULT, fit_thresholds

data = Path("data")
train = load_traces(data / f"gpt_decision_trace_{i}.pkl" for i in [0, 1])
test = load_traces([data / "gpt_decision_trace_2.pkl"])
thresholds = fit_thresholds(patch for decision in train for patch in decision.patches)
extractor = PatchFeatures(descriptor_config=replace(DEFAULT, thresholds=thresholds))
model = ChoiceModel(max_features=5).fit(extractor.score_decisions(train), extractor.names)
predictions, metrics = evaluate(model, extractor.score_decisions(test))

# Each row is a candidate. Utilities are relative to the candidate set.
utilities = model.utilities(extractor.transform(test[0].patches))
```

Traces 0 and 1 reuse all 100 candidate sets and agree on one choice. The notebook reports held-out performance on trace 2, where uniform guessing would average 5% accuracy.

Run `python3 fit_feature_table.py` to fit conditional logistic regression from the saved feature table and write the PDF report. Each decision is a choice set. The model assigns a probability to each candidate by normalizing its linear utility over the candidates at that step. The table's `selected` column supplies the chosen candidate. The report compares raw features, PCA features, and within-decision feature ranks under the same regression objective.

The estimator is available as `from patch_policy import ConditionalLogisticRegression`. `ChoiceModel` is an alias for the same estimator.

Use `ConditionalLogisticRegression(penalty="l1", regularization=0.1)` for Lasso. The report fits Lasso on the same features and splits as the full model and shows how many coefficients are nonzero.

The PDF also reports five-fold cross-validation per trace for each feature representation, with all channels combined and each channel fitted independently. All candidates at a step stay together, and each fold holds out a contiguous block of steps. Every step is tested once.

Install the optional ranking dependencies and add `--xgboost` to include pairwise XGBoost Ranker results in the same report. It uses the chosen patch as the relevant candidate in each decision group. The PDF reports top-1 accuracy and the fraction of alternatives the chosen patch outranks, counting ties as half a win.

```bash
python3 -m pip install -e '.[notebook,ranking]'
python3 fit_feature_table.py --xgboost
```

## Patch gallery

Run `python3 export_patch_gallery.py` from the repository root to create `patch_gallery.pdf`. It includes every candidate from the GPT and simulated traces, with a red rectangle around each recorded selection. Use explicit trace paths to make a smaller PDF.

```bash
python3 export_patch_gallery.py data/gpt_decision_trace_*.pkl -o gpt_patch_gallery.pdf
```

With Matplotlib and `igor2` installed, run `python3 export_patch_analysis.py` to create `patch_analysis.pdf`. Each decision gets one page with all six AFM channels side by side and a red outline around the selected candidate in each channel. Pass explicit trace paths to export a subset.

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
