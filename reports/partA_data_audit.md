# Part A data audit

| step | rows | missing cells |
|---|---|---|
| raw | 12400 | 1245 |
| step 1: duplicates | 12000 | 1200 |
| step 2: text | 12000 | 1440 |
| step 3: types | 12000 | 1440 |
| step 4: impossible | 11960 | 1437 |
| outlier flag: train | 9568 | 1148 |
| outlier flag: test | 2392 | 289 |
| imputed: train | 9568 | 0 |
| imputed: test | 2392 | 0 |

Outlier limits, medians and the mode are learned from the training set only.
Rows flagged as value outliers: train 124, test 30 (rows are kept).
