## Retraining rule

If the PSI of any model input stays above 0.2 for a full week, or the errors on recent orders rise clearly above what we saw at release, we retrain the models on fresh data. Before the new models go live, we run all the release gates again, and only deploy them if every gate passes.

## Fairness

At threshold 0.57 the selection rate ranges from 0.1667 (Delhi) to 0.2133 (Mumbai), so the demographic parity difference is 0.0467, the equal-opportunity difference is 0.1442, and the selection ratio is 0.7812, just below the 0.80 line. Each city has only 25 to 41 real cancellations, so one or two orders can move a rate by several points, and this is a warning to monitor, not proof of unfairness. One mitigation is to set a separate threshold for each city so the selection rates are closer. The trade-off is that a lower threshold in some cities raises false alarms and cost there, and per-city rules are harder to explain.

## Human oversight

Orders below 0.57 (812 per 1,000, 3.2% really cancel) need no action. Orders from 0.57 to 0.75 (119 per 1,000, 14.0% cancel) get a proactive confirmation message. Orders above 0.75 (69 per 1,000, 33.5% cancel) get a human support call, since that is where a person's time pays off most.

## Privacy

| File | Column or key | Class | Note |
|---|---|---|---|
| orders | order_id, customer_id | direct identifier | link to a person |
| orders | order_ts, city | quasi-identifier | can identify with other fields |
| orders | restaurant_id, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used | quasi-identifier / non-identifying | behaviour data, low risk alone |
| orders | delivery_time_min, cancelled, refund_issued | non-identifying | outcomes |
| restaurants | restaurant_id | quasi-identifier | business, not personal |
| restaurants | cuisine, rating, avg_prep_min, price_tier | non-identifying | |
| customers | customer_id | direct identifier | |
| customers | city | quasi-identifier | |
| customers | monthly_orders, avg_order_value_inr, promo_share, late_night_share | quasi-identifier | habits can single someone out |
| interactions | user_id | direct identifier | pseudonymous panel id |
| interactions | restaurant_id, rating | quasi-identifier / non-identifying | |
| tickets | ticket_id | direct identifier | |
| tickets | text | quasi-identifier | free text may hold names or numbers |
| tickets | category | non-identifying | |
| anomaly_truth | order_id | direct identifier | |
| help_center, golden_set | doc_id, text, question, expected_doc_id | non-identifying | public policy text |

Pseudonymisation replaces identifiers with a code that can be reversed with a key. Anonymisation removes identifiers so a person cannot be re-identified at all. Decision: the prediction logs store no identifiers at all (not even pseudonymised), because nothing in monitoring needs them.