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