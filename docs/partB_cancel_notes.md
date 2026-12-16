## What I noticed (cancellation risk)

**Question 1: Why are accuracy and ROC-AUC poor headline scores here, and why is PR-AUC better?**

Only about 1 order in 15 is cancelled, so a model that always says "not cancelled" gets 0.9344 accuracy while catching nothing. ROC-AUC can also look good on rare events because the huge number of completed orders makes false alarms look small. PR-AUC focuses on the rare cancelled orders: of the orders we flag, how many really cancel, and how many cancellations we catch. Its no-skill value is only the cancel rate (0.0656), so it is a much harder and more honest bar.

**Question 2: What did the leakage test show?**

With refund_issued and delivery_time_min added, the ROC-AUC jumped to 0.9979, against 0.8076 without them. That jump is cheating: refund_issued is recorded after the order outcome (a cancelled order is always refunded), and delivery_time_min exists only after delivery. At order time we don't know either one, so I removed both.