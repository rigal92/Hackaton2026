# Predicting AFM patch choices from recorded decisions

Which region of an atomic force microscopy (AFM) image will an agent explore next? Given 20 candidate patches, this project learns a scoring function for each of three GPT traces and seven simulated traces. Each trace contains 100 decisions. The data cover **1,000 decisions and 20,000 candidate observations** from one six-channel scan.

**Amplitude 2 alone gave the highest average five-fold Top-1 accuracy.** Lasso predicted 68.6% of recorded choices using Amplitude 2 and 67.5% using all six channels. A uniform random choice has 5% expected accuracy. Performance varied substantially by trace, especially between GPT and the simulated policies.

## Submitted reports

| Report | What to look for |
|---|---|
| [Amplitude 2 models](results/feature_table_model_report_CH2.pdf) | 107 inputs per candidate. Page 32 compares five-fold accuracy and log loss across all ten traces. |
| [Six-channel models](results/feature_table_model_report.pdf) | 642 inputs per candidate. Pages 12–21 compare individual channels for each trace. |
| [Patch viewer](results/patch_analysis.pdf) | One page per decision, with all 20 alternatives in six channels. The red outline marks the recorded choice. |

Both model reports start with a chronological holdout on page 1. Pages 2–11 show the largest fitted weights, pages 22–31 explore PCA dimension, pages 32–42 show cross-validation, and page 43 compares pairwise accuracy.

## Results

The tables below use **out-of-fold Top-1 accuracy** from page 32 of each report. A prediction is correct when the highest-scoring candidate matches the recorded choice. Each trace contributes 100 held-out predictions. The averages weight all ten traces equally.

| Inputs | Full | PCA | Rank | Lasso |
|---|---:|---:|---:|---:|
| Amplitude 2 | 66.8% | 62.6% | 67.2% | **68.6%** |
| All six channels | 62.0% | 61.7% | 61.7% | **67.5%** |

### Where do the extra channels help?

| Trace | Amplitude 2 Lasso | Six-channel Lasso | Change in percentage points |
|---|---:|---:|---:|
| GPT 0 | 35% | 41% | +6 |
| GPT 1 | 26% | 29% | +3 |
| GPT 2 | 59% | 54% | −5 |
| Simulated 0 | 90% | 86% | −4 |
| Simulated 1 | 92% | 90% | −2 |
| Simulated 2 | 87% | 89% | +2 |
| Simulated 3 | 61% | 58% | −3 |
| Simulated 4 | 80% | 83% | +3 |
| Simulated 5 | 91% | 85% | −6 |
| Simulated 6 | 65% | 60% | −5 |

The largest gain was on GPT 0. Its Amplitude 2 Lasso weights highlight gradient variability, orientation entropy and variation in row means. The six-channel fit also uses Phase 1 texture and Phase 2 intensity contrast. These associations help describe the learned preference. Correlated descriptors can share or exchange weight, and the results on this scan do not establish the agent’s intent or performance on another specimen.

## Reproduce the reports

Run the commands from the repository root with Python 3.10 or newer. The submitted PDFs can be viewed without installing anything. Reproduction requires the supplied scan and all ten trace files in [data/](data/). Only load trusted pickle files.

### 1. Install the package

```bash
python -m pip install -e ".[notebook]"
```

This installs the analysis dependencies declared in [pyproject.toml](pyproject.toml), including Igor Binary Wave support, pandas and Matplotlib. The submitted reports use the four conditional logit models. XGBoost is optional and is omitted here.

### 2. Build the six-channel table once

[create_feature_table.py](patch_policy/create_feature_table.py) currently defaults to channels `[0,2,4,5]` and writes `results/feature_table_reducedCH.csv`. That four-channel configuration produces a different experiment from either submitted report.

To reproduce the reports, temporarily set these two constants at the top of the file. Keep `REFERENCE_CHANNEL = 2` for alignment.

```python
CHANNELS = [0, 1, 2, 3, 4, 5]
TABLE_OUT = "results/feature_table.csv"
```

Then run the extractor. The intermediate CSVs are generated locally and are excluded from the submission.

```bash
python -m patch_policy.create_feature_table
```

After extraction, the two constants can be restored. Each row represents one candidate. The columns `trace`, `step` and `patch` identify it. The `selected` column repeats the zero-based winning candidate index across all 20 rows of that decision. The remaining 642 columns contain the predictors.

### 3. Create the Amplitude 2 table

Keep the four metadata columns and every feature ending in `_ch2`. This reuses the same candidates and labels without repeating patch matching or feature extraction.

```bash
python -c "import pandas as pd; d=pd.read_csv('results/feature_table.csv', usecols=lambda c: c in ('trace','step','patch','selected') or c.endswith('_ch2')); assert d.shape == (20000,111); d.to_csv('results/feature_table_CH2.csv',index=False)"
```

### 4. Fit the models and export both reports

The output names below preserve the submitted PDFs. Each run fits all ten traces independently and includes the per-channel analysis, PCA sweep and cross-validation.

```bash
python -m patch_policy.fit_feature_table --table results/feature_table_CH2.csv --output results/reproduced_CH2.pdf
python -m patch_policy.fit_feature_table --table results/feature_table.csv --output results/reproduced_all_channels.pdf
```

### 5. Recreate the visual patch comparison

This step reads the scan and traces directly, so it can run independently of feature extraction and fitting.

```bash
python -m patch_policy.export_patch_analysis --output results/reproduced_patch_analysis.pdf
```

For a smaller example, append `data/gpt_decision_trace_0.pkl` to that command to export only the 100 decisions in GPT 0.

## How the code works

1. **Load and align.** [data.py](patch_policy/data.py) validates the recorded patches and choices. [patch_edit.py](patch_policy/patch_edit.py) locates each 20 × 20 patch in Amplitude 2 of `scan_main_0000.ibw`, allowing positive affine intensity changes. It extracts the same window from Height, Amplitude 1, Amplitude 2, Phase 1, Phase 2 and Frequency. Tied matches use the first location in row-major order.
2. **Describe each patch.** [features.py](patch_policy/features.py) supplies 12 basic measurements on scan values and 95 descriptors covering intensity, information content, gradients, orientation, morphology and texture. The extractor scales each whole scan channel to [0, 1] for the 95 descriptors and caches repeated patches. See [feature_definitions.csv](feature_definitions.csv) for definitions.
3. **Learn a choice rule.** [fit_feature_table.py](patch_policy/fit_feature_table.py) replaces undefined descriptor values with zero and groups candidates by trace and step. [model.py](patch_policy/model.py) gives candidate *j* a score equal to the weighted sum of its transformed features. A softmax over the 20 scores gives choice probabilities. The recorded score and coordinates are excluded from the predictors.
4. **Compare representations.** Full uses the original feature set, PCA retains at least 90% of training variance, and Rank uses within-decision feature ranks with average ranks for ties. These three models use L2 regularisation. Lasso uses L1 to allow zero weights. The reports use penalty strength 0.1.
5. **Evaluate.** [evaluation.py](patch_policy/evaluation.py) keeps each decision intact. The chronological test trains on the first 80 steps and predicts the final 20. Five-fold validation holds out each contiguous block of 20 steps in turn and trains on the other 80. Those training sets can include later steps, so the chronological test is the appropriate measure for forward prediction. Lower choice log loss indicates better probability predictions.

## Team credits

**Team PatchWise**  
Istituto Italiano di Tecnologia (IIT), Genoa, Italy

- Dr. Riccardo Galafassi
- Dr. Pritish Mishra
- Ms. Faiza Razaq

## Project background

See [Introduction.md](Introduction.md) for the scientific motivation and [llm_decision_making.ipynb](llm_decision_making.ipynb) for the accompanying notebook. The report workflow above runs directly from [patch_policy/](patch_policy/).

[Decision-Making Forensics challenge](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.4_Decision-making%20forensic) · Kamyar Barakati, UTK · [kbarakati@vols.utk.edu](mailto:kbarakati@vols.utk.edu)
