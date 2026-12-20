# Model card: cancellation-risk model

## Intended use
Flags orders likely to be cancelled at order time, so the operations team can send a confirmation message or make a call. It must not be used to refuse service to a customer.

## Model
XGBoost classifier (scale_pos_weight set to the negative-to-positive ratio) in a pipeline that starts with build_features. Cut-off 0.57, chosen by cost (a miss costs INR 120, a false alarm INR 15) on out-of-fold training predictions. Version: cancel-xgboost-v1.

## Training data
9,568 synthetic orders; 626 cancelled (6.54%). refund_issued and delivery_time_min were removed because they are not known at order time.

## Metrics (test set, 2,392 orders; 157 cancellations)
| metric | at 0.57 | at 0.50 |
|---|---|---|
| precision | 0.2116 | 0.1783 |
| recall | 0.6051 | 0.6815 |
| cost per 1,000 orders | INR 5,330 | INR 5,600 |

Test PR-AUC 0.3205 (no-skill level 0.0656). The five approaches I compared were nearly tied, and the neural network scored lower (PR-AUC 0.2888, cost INR 5,669).

By city, selection rate ranges from 0.1667 (Delhi) to 0.2133 (Mumbai); the selection ratio is 0.7812, below the 0.80 line.

## Limitations
Precision is low: about four in five flags are false alarms. Each city has only 25 to 41 real cancellations, so city-level figures are noisy. The data is synthetic.

## Ethical considerations
The fairness ratio is flagged and should be monitored. Flags should trigger a message or a human call, never an automatic penalty. Logs hold no identifiers.