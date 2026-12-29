# Base-tool datasets

This folder contains the publicly released datasets of the four umami-peptide predictors used in UmamiCPM. The files are included in their released form for transparency and reproducibility. Please cite the corresponding tool papers when using them.

## UMPred-FRL

- Source: https://github.com/Shoombuatong/Dataset-Code/tree/master/iUmami
- Paper: Charoenkwan et al. (2021), *International Journal of Molecular Sciences*, 22(23), 13124. https://doi.org/10.3390/ijms222313124
- Files: `train-positive.txt`, `train-negative.txt`, `test-positive.txt`, `test-negative.txt`.
- Notes: 353 training records (351 unique sequences: 112 umami / 241 bitter) and 89 held-out test sequences (28 umami / 61 bitter). One reported total for non-umami sequences does not match the sum of the released groups.

## Umami_YYDS

- Source: https://github.com/SynchronyML/Auto_Taste_ML/tree/main/Example/Data
- Paper: Cui et al. (2023), *Food Chemistry*, 405, 134812. https://doi.org/10.1016/j.foodchem.2022.134812
- Files: `All_Taste_Peptides_with_single_taste.csv`, `reconstructed_203_dipeptides_tripeptides.csv`, `SMOTE_data.csv`.
- Notes: the original single-taste table contains 437 peptides. Selecting di- and tripeptides with an umami or bitter label yields 203 peptides (84 umami / 119 bitter), matching the published total and class counts. `reconstructed_203_dipeptides_tripeptides.csv` is a derived selection table, not an author-provided training split. `SMOTE_data.csv` contains 238 synthetic feature rows without sequences and was not used for independent validation.

## TastePeptidesDM

- Source: https://github.com/SynchronyML/TPDM/blob/main/data_all.csv
- Paper: Cui et al. (2023), *Journal of Agricultural and Food Chemistry*, 71(14), 5630–5645. https://doi.org/10.1021/acs.jafc.3c00591
- File: `data_all.csv`.
- Notes: 489 peptides (391 training / 98 test). The two taste-label columns disagree for 51 sequences; no labels were harmonised.

## Umami-MRNN

- Source: https://github.com/daibiaoxuwu/umamiMRNN_datasets
- Paper: Qi et al. (2023), *Food Chemistry*, 405, 134935. https://doi.org/10.1016/j.foodchem.2022.134935
- Files: `UMP_CV.txt`, `UMP_TS.txt`.
- Notes: 400 cross-validation sequences (170 umami / 230 bitter) and 100 test sequences (42 umami / 58 bitter). The released labels are 0 = umami and 1 = bitter; in the UmamiCPM feature tables, MRNN is encoded as 1 = umami and 0 = non-umami.
