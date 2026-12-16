## What I noticed (cancellation risk)

**1: Why are accuracy and ROC-AUC poor headline scores here, and why is PR-AUC better?**

Only about 1 order in 15 is cancelled, so a model that always says "not cancelled" gets 0.9344 accuracy while catching nothing. ROC-AUC can also look good on rare events because the huge number of completed orders makes false alarms look small. PR-AUC focuses on the rare cancelled orders: of the orders we flag, how many really cancel, and how many cancellations we catch. Its no-skill value is only the cancel rate (0.0656), so it is a much harder and more honest bar.

**2: What did the leakage test show?**

With refund_issued and delivery_time_min added, the ROC-AUC jumped to 0.9979, against 0.8076 without them. That jump is cheating: refund_issued is recorded after the order outcome (a cancelled order is always refunded), and delivery_time_min exists only after delivery. At order time we don't know either one, so I removed both.

**3: What did the default model miss, what did class weights change, and why is 0.5 a poor cut-off here?**

At the 0.5 cut-off the default logistic regression caught only 12 of the 157 real cancellations (recall 0.0764), although its precision was good (0.6316). Almost every cancelled order got a probability below 0.5, so it was never flagged. With class weights the model caught 116 of 157 (recall 0.7389), but precision fell to 0.1657 because it raised 584 false alarms. So there is a trade-off between missing cancellations and raising false alarms. Since a miss costs INR 120 and a false alarm only INR 15, the best cut-off is probably not 0.5, and I will choose it by cost.

**4: Which approach won, was it a near-tie, and why must SMOTE stay inside the cross-validation folds?**

XGBoost with scale_pos_weight won with the highest mean PR-AUC (0.2601), but the default logistic regression was only 0.0005 behind, and the fold standard deviation was about 0.03. So the five approaches are effectively tied, and I picked XGBoost only because the stated rule says to choose the highest mean PR-AUC. SMOTE did not help (0.2507, about the same as class weights). SMOTE creates synthetic cancelled orders, so it must run only on the training part of each fold. If it ran before splitting, synthetic copies of validation orders would leak into training, and the scores would look better than they really are.