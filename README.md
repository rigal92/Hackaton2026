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

Open [patch_policy_analysis.ipynb](patch_policy_analysis.ipynb) and run it from the repository root with a Python environment that has NumPy, pandas, and Matplotlib. The notebook reads the supplied trace files directly. To install the package and launch JupyterLab in a new environment, run these commands from the repository root.

```bash
python3 -m pip install -e '.[notebook]'
jupyter lab patch_policy_analysis.ipynb
```

The notebook compares a full conditional logit model, a PCA-reduced model, and a model refitted on selected original features. Edit `feature_functions` to test a new scalar feature, or change the trace files to study another recorded policy. The GPT traces contain selections without recorded scores. The fitted utility is the score the package assigns to a candidate.

The individual-trace section uses `fit_by_trace` to fit every matching GPT and simulated trace separately. The default split trains on the first 80% of each trace and evaluates on its remaining steps. The notebook shows each trace's signed feature weights, retained features, and accuracy.

```python
from pathlib import Path

from patch_policy import ChoiceModel, PatchFeatures, evaluate, load_traces

data = Path("data")
train = load_traces(data / f"gpt_decision_trace_{i}.pkl" for i in [0, 1])
test = load_traces([data / "gpt_decision_trace_2.pkl"])
extractor = PatchFeatures()
model = ChoiceModel(max_features=5).fit(extractor.score_decisions(train), extractor.names)
predictions, metrics = evaluate(model, extractor.score_decisions(test))

# Each row is a candidate. Utilities are relative to the candidate set.
utilities = model.utilities(extractor.transform(test[0].patches))
```

Traces 0 and 1 reuse all 100 candidate sets and agree on one choice. With those traces as training data, accuracy on trace 2 was 2% for the full model, 4% for PCA, and 0% for feature selection, against 5% expected from uniform guessing. The fitted preference for patches with fewer unusually bright pixels appeared in both training traces. The held-out results leave a transferable patch preference unresolved.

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
