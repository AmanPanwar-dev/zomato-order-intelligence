## Drift detection (reference = data/train.csv)

Weather missing: train 193 of 9568, test 46 of 2392.

### (a) Test set versus training set

| input | bins | KS p-value | PSI | flag |
|---|---|---|---|---|
| items | 6 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.8471 | 0.0031 | no drift |
| prep_time_min | 10 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 1 | 0.0009 | no drift |
| promo_used | 1 | 0.9996 | 0.0000 | no drift |
| weather (4 categories) | 4 | nan | 0.0007 | no drift |

### (b) Shifted test set (distance +4 km; heavy rain 184 -> 598 of 2392 rows)

| input | bins | KS p-value | PSI | flag |
|---|---|---|---|---|
| items | 6 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 3.409e-321 | 4.8945 | significant drift |
| prep_time_min | 10 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 1 | 0.0009 | no drift |
| promo_used | 1 | 0.9996 | 0.0000 | no drift |
| weather (4 categories) | 4 | nan | 0.2326 | significant drift |

## Retraining rule

If the PSI of any model input stays above 0.2 for a full week, or the errors on recent orders rise clearly above what we saw at release, we retrain the models on fresh data. Before the new models go live, we run all the release gates again, and only deploy them if every gate passes.
