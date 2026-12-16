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

## What I noticed (cancellation risk)

**1: Why are accuracy and ROC-AUC poor headline scores here, and why is PR-AUC better?**

Only about 1 order in 15 is cancelled, so a model that always says "not cancelled" gets 0.9344 accuracy while catching nothing. ROC-AUC can also look good on rare events because the huge number of completed orders makes false alarms look small. PR-AUC focuses on the rare cancelled orders: of the orders we flag, how many really cancel, and how many cancellations we catch. Its no-skill value is only the cancel rate (0.0656), so it is a much harder and more honest bar.

**2: What did the leakage test show?**

With refund_issued and delivery_time_min added, the ROC-AUC jumped to 0.9979, against 0.8076 without them. That jump is cheating: refund_issued is recorded after the order outcome (a cancelled order is always refunded), and delivery_time_min exists only after delivery. At order time we don't know either one, so I removed both.

**3: What did the default model miss, what did class weights change, and why is 0.5 a poor cut-off here?**

At the 0.5 cut-off the default logistic regression caught only 12 of the 157 real cancellations (recall 0.0764), although its precision was good (0.6316). Almost every cancelled order got a probability below 0.5, so it was never flagged. With class weights the model caught 116 of 157 (recall 0.7389), but precision fell to 0.1657 because it raised 584 false alarms. So there is a trade-off between missing cancellations and raising false alarms. Since a miss costs INR 120 and a false alarm only INR 15, the best cut-off is probably not 0.5, and I will choose it by cost.

**4: Which approach won, was it a near-tie, and why must SMOTE stay inside the cross-validation folds?**

XGBoost with scale_pos_weight won with the highest mean PR-AUC (0.2601), but the default logistic regression was only 0.0005 behind, and the fold standard deviation was about 0.03. So the five approaches are effectively tied, and I picked XGBoost only because the stated rule says to choose the highest mean PR-AUC. SMOTE did not help (0.2507, about the same as class weights). SMOTE creates synthetic cancelled orders, so it must run only on the training part of each fold. If it ran before splitting, synthetic copies of validation orders would leak into training, and the scores would look better than they really are.
