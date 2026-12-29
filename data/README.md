# Data

| File | Contents |
|---|---|
| `Training dataset.xlsx` | Pep2149: 2,149 peptides (978 umami, 1,171 non-umami), used for training and nested cross-validation. |
| `Independent validation dataset.xlsx` | Pep352: 352 peptides (108 umami, 244 non-umami), used as the independent test set. |
| `Pep352_predictions.csv` | Per-peptide base-tool outputs and meta-learner predictions for Pep352. |

## Columns

Both Excel tables contain:

- `PepName` — peptide sequence (leading/trailing whitespace is stripped; `length` in `Pep352_predictions.csv` is computed from this sequence).
- `FRL` — UMPred-FRL output (continuous, 0–1).
- `YYDS` — Umami_YYDS output (continuous, 0–1).
- `TPDM` — TastePeptidesDM output (continuous, 0–1).
- `MRNN` — Umami-MRNN output (0/1).
- `Real Label` — 1 = umami, 0 = non-umami.

`Pep352_predictions.csv` contains `PepName`, `length`, `True_Label`, the raw and binarised tool outputs, the strict consensus count, and the probabilities and 0.5-threshold labels of the LR, RF and GBDT meta-learners.

The script validates that `PepName` contains only the 20 standard amino acids, that `MRNN` is binary 0/1 and that the three continuous tool scores lie in 0–1. `length` is the number of residues in the cleaned sequence.

## Notes

- The negative class consists of bitter peptides validated by synthesis in the source studies.
- The training and test sets differ in class prevalence (45.5% and 30.7%) and peptide-length distribution; the manuscript describes the corresponding evaluation and sensitivity analyses.
- Pep2149 and Pep352 were assembled from public umami-peptide resources and the published data of the four base tools; the training sides of the base tools overlap substantially with Pep2149, which is documented in the supplementary materials.
