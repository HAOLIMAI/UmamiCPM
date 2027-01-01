# UmamiCPM

UmamiCPM is a stacking ensemble framework for prioritising umami peptides. It combines the output scores of four public umami-peptide predictors — UMPred-FRL, Umami_YYDS, TastePeptidesDM and Umami-MRNN — through a logistic regression (LR), random forest (RF) or gradient-boosted decision tree (GBDT) meta-learner, and returns a probability-like score for each peptide.

The framework is **tool-agnostic**: it operates on predictor outputs rather than on a new sequence encoder, so additional predictors can be added as Level-0 features. The repository contains the model code, the training and validation data, the four base-tool datasets, the per-peptide predictions, and the supplementary materials.

## Repository contents

```text
.
├── UmamiCPM.py                 # model training, evaluation and prediction code
├── requirements.txt
├── data/
│   ├── Training dataset.xlsx              # Pep2149 (2,149 peptides)
│   ├── Independent validation dataset.xlsx  # Pep352 (352 peptides)
│   ├── Pep352_predictions.csv              # per-peptide base-tool scores and model predictions
│   └── README.md
├── tool_datasets/              # the four base-tool datasets in one folder
│   ├── UMPred-FRL/
│   ├── Umami_YYDS/
│   ├── TastePeptidesDM/
│   ├── Umami-MRNN/
│   └── README.md
├── supplementary/
│   ├── Supplementary_Materials.pdf
│   └── Supplementary_Data.xlsx
├── CITATION.cff
└── LICENSE
```

## Data

| Dataset | Peptides | Umami | Non-umami | Role |
|---|---|---|---|---|
| Pep2149 | 2,149 | 978 (45.5%) | 1,171 | Training and nested cross-validation |
| Pep352 | 352 | 108 (30.7%) | 244 | Independent test set |

Both tables contain the peptide name (`PepName`), the four base-tool outputs (`FRL`, `YYDS`, `TPDM`, `MRNN`) and the binary label (`Real Label`; 1 = umami, 0 = non-umami). For UMPred-FRL, Umami_YYDS and TastePeptidesDM the outputs are continuous scores on a 0–1 scale; Umami-MRNN returns a binary 0/1 value. The negative peptides are bitter peptides validated by synthesis in the source studies.

`data/Pep352_predictions.csv` contains the prediction-level data for the independent test set:

- `PepName`, `length`, `True_Label`
- raw tool outputs: `FRL`, `YYDS`, `TPDM`, `MRNN`
- binarised tool outputs at 0.5: `FRL_pred_05`, `YYDS_pred_05`, `TPDM_pred_05`, `MRNN_pred_05`
- `consensus_strict`: number of tools calling the peptide umami (strict rule: >0.5 for the three continuous tools; MRNN = 1)
- meta-learner probabilities and 0.5-threshold labels: `LR_prob`, `LR_pred_05`, `RF_prob`, `RF_pred_05`, `GBDT_prob`, `GBDT_pred_05`

## Model

1. **Base predictors.** UMPred-FRL, Umami_YYDS, TastePeptidesDM and Umami-MRNN are run on each peptide; their outputs form the four Level-0 features.
2. **Meta-learners.** LR, RF and GBDT are trained on the four features using Pep2149. Hyperparameters are selected by grid search.
3. **Model selection.** Nested 5-fold cross-validation on Pep2149 is repeated with three random seeds (42, 123, 2024), with an inner 5-fold grid search. A pre-specified two-step training-only rule is used: rank the meta-learners by mean outer-fold ROC-AUC; if the top-two difference is not significant (two-sided paired t-test across the 15 outer folds, α = 0.05), retain the incumbent GBDT, otherwise select the AUC-best model. On these data, RF has the highest mean AUC (0.799 ± 0.024) but does not differ significantly from GBDT (0.795 ± 0.025; P = 0.097), so GBDT is retained as the primary model and RF is reported as the AUC-best alternative. The test set is not used for tuning or selection.
4. **Evaluation.** The final models are refitted on Pep2149 and evaluated on Pep352 with accuracy, precision, recall, specificity, F1-score, MCC, ROC-AUC and average precision. The code also reports stratified bootstrap 95% confidence intervals, paired DeLong tests with Holm correction, consensus-stratified cross-tabulations, calibration (Brier score, ECE and reliability bins) and a threshold sweep.

The nested cross-validation is used for model selection and performance estimation. The final deployed models are refitted on the full training set with fixed hyperparameters selected by full-training 5-fold grid search on Pep2149 (LR C = 1; RF 200 trees, max depth 5, min samples split 5; GBDT 100 trees, learning rate 0.05, max depth 3). Test labels are not used for tuning, selection or fitting.

## Installation

Python 3.10 or newer is recommended.

```bash
pip install -r requirements.txt
```

## Usage

Run from the repository root:

```bash
python UmamiCPM.py
```

The full run performs the nested cross-validation, fits the final models and writes all outputs to `outputs/`. For a fast smoke test (one seed, three outer folds and reduced grids):

```bash
python UmamiCPM.py --quick --outdir outputs_quick
```

Custom paths, bootstrap settings and parallel jobs are also supported:

```bash
python UmamiCPM.py \
  --train "data/Training dataset.xlsx" \
  --test "data/Independent validation dataset.xlsx" \
  --outdir outputs \
  --n-boot 2000 \
  --n-jobs -1
```

### Outputs

| File | Contents |
|---|---|
| `nested_cv.csv` | Per-fold nested-CV metrics and selected hyperparameters |
| `nested_cv_summary.csv` | Mean ± SD of nested-CV metrics by meta-learner |
| `metrics.json` | Test metrics, bootstrap CIs, DeLong tests, calibration and selection summary |
| `Pep352_predictions.csv` | Per-peptide tool outputs and meta-learner predictions |
| `consensus_strata.csv` | Consensus-count × model cross-tabulation |
| `calibration.csv` | Reliability bins (mean predicted probability and observed umami fraction) |
| `threshold_sweep.csv` | Primary-model candidate counts and metrics across thresholds 0.2–0.8 |
| `delong.csv` | All pairwise AUC comparisons (21 pairs) with Holm-adjusted P values for all pairwise, primary-vs-base and primary-vs-meta families |

The full run performs 4,425 inner fits (15 outer folds × three meta-learners × inner 5-fold grid search) and takes roughly 10 minutes on a standard desktop; `--n-jobs` controls the parallelism. The `--quick` option uses one seed, three outer folds and reduced grids for a fast check.

## Base-tool datasets

The `tool_datasets/` folder contains the public datasets of the four base tools in their released form, together with notes on their contents and provenance. See `tool_datasets/README.md` for source URLs, file descriptions and data caveats.

## Supplementary materials

- `supplementary/Supplementary_Materials.pdf` — supplementary tables and figures.
- `supplementary/Supplementary_Data.xlsx` — numerical tables underlying the analyses and predictions.

## Citation

If you use UmamiCPM or its datasets, please cite the manuscript (FOODCHEM-D-26-12124) and this repository. Citation metadata are provided in `CITATION.cff`.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The four base-tool datasets remain subject to the terms of their original releases; please cite the corresponding tool papers when using them.
