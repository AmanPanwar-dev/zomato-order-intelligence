# Stage 2: cancellation-risk model

Positive class: cancelled = 1 (the order was cancelled).

## Class counts

| set | completed (0) | cancelled (1) | cancel rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

## Lazy baselines (test set)

| item | value |
|---|---|
| accuracy of a 'never cancelled' dummy | 0.9344 |
| PR-AUC of a no-skill classifier (= positive rate) | 0.0656 |

## Leakage demonstration (plain logistic regression, test ROC-AUC)

| features | test ROC-AUC |
|---|---|
| with refund_issued and delivery_time_min (leaky) | 0.9979 |
| without them (leak-free) | 0.8076 |

Leak-free plain logistic regression, test PR-AUC: 0.3309.

Both columns are removed from here on. refund_issued is recorded after the order outcome, and delivery_time_min exists only once the order is delivered; neither is known at order time.
prep_time_min and rider_load stay, with the same decision as in Stage 1 (known when the estimate is shown).

## Logistic regression at the 0.5 cut-off (test set)

| version | TN | FP | FN | TP | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| default | 2228 | 7 | 145 | 12 | 0.6316 | 0.0764 | 0.1364 |
| class weights | 1651 | 584 | 41 | 116 | 0.1657 | 0.7389 | 0.2707 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells and asserted equal to the library values.

## Class prediction versus probability (five test orders, default model)

| order_id | predicted probability | class predicted at 0.5 | actual |
|---|---|---|---|
| 108498 | 0.8089 | 1 | 1 |
| 104174 | 0.5703 | 1 | 1 |
| 111763 | 0.3945 | 0 | 1 |
| 103972 | 0.1051 | 0 | 0 |
| 107830 | 0.0130 | 0 | 0 |

## Five approaches: stratified 5-fold cross-validation on the training set

Same folds for every approach (shuffle=True, random_state=42). SMOTE runs only inside each training fold.

| approach | precision | recall | F1 | PR-AUC | PR-AUC std (folds) | ROC-AUC |
|---|---|---|---|---|---|---|
| a) Logistic, default | 0.5103 | 0.0527 | 0.0949 | 0.2596 | 0.0342 | 0.7781 |
| b) Logistic, class weights | 0.1490 | 0.6742 | 0.2440 | 0.2491 | 0.0304 | 0.7761 |
| c) Logistic + SMOTE | 0.1507 | 0.6822 | 0.2468 | 0.2507 | 0.0298 | 0.7747 |
| d) Random forest, class weights | 0.2005 | 0.5255 | 0.2897 | 0.2505 | 0.0340 | 0.7722 |
| e) XGBoost, scale_pos_weight | 0.1677 | 0.6390 | 0.2655 | 0.2601 | 0.0284 | 0.7756 |

Best by mean PR-AUC: **e) XGBoost, scale_pos_weight**.
Gap between the two best means: 0.0005; fold standard deviation of the best: 0.0284. This is a near-tie (gap smaller than one fold standard deviation), but the stated rule still picks the top mean.

## Decision tree: unpruned versus pruned (PR-AUC)

| tree | train PR-AUC | test PR-AUC | gap (train minus test) |
|---|---|---|---|
| unpruned (no depth limit, 22 levels deep) | 1.0000 | 0.0787 | 0.9213 |
| pruned (max_depth=4, min_samples_leaf=30) | 0.2136 | 0.2102 | 0.0034 |

Root Gini impurity by hand = 0.122292; library = 0.122292; they match to within 1e-9.

Pruned tree rules (depth at most 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0

```

## Choosing the cut-off by business cost

Cost = (120 x missed cancellations + 15 x false alarms) / orders x 1000, in INR per 1,000 orders. The cut-off is chosen on out-of-fold training predictions only.

Model: e) XGBoost, scale_pos_weight. Chosen threshold: **0.57**.

Cost sweep (every 5th threshold shown; the code checked all 91 from 0.05 to 0.95):

| threshold | training out-of-fold cost (INR per 1,000 orders) |
|---|---|
| 0.05 | 13711.3 |
| 0.10 | 12714.3 |
| 0.15 | 11355.0 |
| 0.20 | 9991.1 |
| 0.25 | 8843.5 |
| 0.30 | 7902.9 |
| 0.35 | 7155.1 |
| 0.40 | 6651.9 |
| 0.45 | 6206.6 |
| 0.50 | 5948.0 |
| 0.55 | 5806.9 |
| 0.60 | 5701.8 |
| 0.65 | 5904.1 |
| 0.70 | 5995.0 |
| 0.75 | 6269.3 |
| 0.80 | 6750.6 |
| 0.85 | 7128.4 |
| 0.90 | 7559.6 |
| 0.95 | 7816.7 |

## Test set at the chosen cut-off versus 0.5

| cut-off | TN | FP | FN | TP | precision | recall | cost (INR per 1,000 orders) |
|---|---|---|---|---|---|---|---|
| 0.57 | 1881 | 354 | 62 | 95 | 0.2116 | 0.6051 | 5330.3 |
| 0.50 | 1742 | 493 | 50 | 107 | 0.1783 | 0.6815 | 5599.9 |

Test PR-AUC of the final model: 0.3205.
models/cancel_pipeline.joblib: 0.05 MB. models/cancel_threshold.json saved.

## SHAP: which clues drive the cancellation score

Top 5 features by mean absolute SHAP value (test set):

| rank | feature | mean abs SHAP |
|---|---|---|
| 1 | num__rider_load | 0.4568 |
| 2 | num__distance_km | 0.4375 |
| 3 | num__order_value_inr | 0.4118 |
| 4 | cat__payment_mode_cod | 0.4059 |
| 5 | num__promo_used | 0.2360 |

## Three test orders explained

**highest risk** (order_id 110796, probability 0.9478, actual cancelled = 1)

- base value 0.0001 + sum of SHAP 2.8992 = 2.8994; model raw output 2.8994 (assertion passed)
- num__rider_load: +1.7201
- num__distance_km: +0.9281
- num__order_value_inr: +0.3767

**near the median** (order_id 111840, probability 0.2982, actual cancelled = 0)

- base value 0.0001 + sum of SHAP -0.8561 = -0.8560; model raw output -0.8560 (assertion passed)
- cat__payment_mode_cod: -0.3405
- num__order_value_inr: -0.3134
- num__rider_load: -0.2408

**lowest risk** (order_id 104266, probability 0.0152, actual cancelled = 0)

- base value 0.0001 + sum of SHAP -4.1740 = -4.1739; model raw output -4.1739 (assertion passed)
- num__rider_load: -1.1902
- num__promo_used: -0.9015
- num__avg_prep_min: -0.6056


## What I noticed (cancellation risk)

**1: Why are accuracy and ROC-AUC poor headline scores here, and why is PR-AUC better?**

Only about 1 order in 15 is cancelled, so a model that always says "not cancelled" gets 0.9344 accuracy while catching nothing. ROC-AUC can also look good on rare events because the huge number of completed orders makes false alarms look small. PR-AUC focuses on the rare cancelled orders: of the orders we flag, how many really cancel, and how many cancellations we catch. Its no-skill value is only the cancel rate (0.0656), so it is a much harder and more honest bar.

**2: What did the leakage test show?**

With refund_issued and delivery_time_min added, the ROC-AUC jumped to 0.9979, against 0.8076 without them. That jump is cheating: refund_issued is recorded after the order outcome (a cancelled order is always refunded), and delivery_time_min exists only after delivery. At order time we don't know either one, so I removed both.

**3: What did the default model miss, what did class weights change, and why is 0.5 a poor cut-off here?**

At the 0.5 cut-off the default logistic regression caught only 12 of the 157 real cancellations (recall 0.0764), although its precision was good (0.6316). Almost every cancelled order got a probability below 0.5, so it was never flagged. With class weights the model caught 116 of 157 (recall 0.7389), but precision fell to 0.1657 because it raised 584 false alarms. So there is a trade-off between missing cancellations and raising false alarms. Since a miss costs INR 120 and a false alarm only INR 15, the best cut-off is probably not 0.5, and I will choose it by cost.

**4: Which approach won, was it a near-tie, and why must SMOTE stay inside the cross-validation folds?**

XGBoost with scale_pos_weight won with the highest mean PR-AUC (0.2601), but the default logistic regression was only 0.0005 behind, and the fold standard deviation was about 0.03. So the five approaches are effectively tied, and I picked XGBoost only because the stated rule says to choose the highest mean PR-AUC. SMOTE did not help (0.2507, about the same as class weights). SMOTE creates synthetic cancelled orders, so it must run only on the training part of each fold. If it ran before splitting, synthetic copies of validation orders would leak into training, and the scores would look better than they really are.

**5: How did pruning change the train-test gap, and what does the tree say about risky orders?**

The unpruned tree reached a training PR-AUC of 1.0000 but only 0.0787 on the test set, a gap of 0.9213, so it memorised the training orders and barely beat the no-skill level of 0.0656. After pruning (max_depth=4, min_samples_leaf=30) the scores were 0.2136 on training and 0.2102 on test, a gap of only 0.0034, so the pruned tree generalises. The root Gini impurity was 0.122292, and my hand calculation matched the library to within 1e-9. In the printed rules, the only branch that predicts cancellation combines cash on delivery, a high rider load and a larger order value, so cash orders handled by a busy rider look most at risk.

**6: How was the cut-off chosen, and what did it do on the test set?**

I swept cut-offs from 0.05 to 0.95 using out-of-fold predictions on the training set only, with a missed cancellation costing INR 120 and a false alarm INR 15. The lowest cost was at 0.57. On the test set, this cut-off cost INR 5,330 per 1,000 orders, against INR 5,600 at 0.5, with recall 0.6051 and precision 0.2116. The 0.5 cut-off catches more cancellations (107 against 95) but raises 139 more false alarms, and that costs more overall. The saving is modest, which matches the fact that all five approaches scored almost the same.

**7: Which clues drive cancellation risk, and why was each of the three orders scored the way it was?**

The five clues with the largest average SHAP effect were rider load (0.4568), distance (0.4375), order value (0.4118), cash on delivery (0.4059) and promo use (0.2360). For every explained order, base value plus the sum of SHAP values matched the model's raw output to within 1e-4.

- Highest risk (order 110796, probability 0.9478): this order was flagged mainly because the rider already had a high load, and because the distance and the order value were also high. It was in fact cancelled.
- Near the median (order 111840, probability 0.2982): this order sits in the middle because it was not paid in cash and had a modest value and a light rider load, which pulled the risk down. It was not cancelled.
- Lowest risk (order 104266, probability 0.0152): this order is very safe because the rider had a light load, a promo was used and the restaurant prepares quickly. It was not cancelled.
