# Zomato Order Intelligence Platform

Capstone project: delivery-time prediction, cancellation risk,
customer insights and a support assistant.
All data is synthetic.

## Data dictionary: orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | Identifier of the order |
| customer_id | Joins to customers.csv |
| restaurant_id | Joins to restaurants.csv |
| order_ts | Order time, text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | City, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | Number of items |
| order_value_inr | Basket value in rupees, some stored as text such as INR 1,240 |
| distance_km | Distance from restaurant to customer |
| prep_time_min | Kitchen preparation time |
| rider_load | Orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | How the customer paid |
| promo_used | 1 if a promo was used, else 0 |
| delivery_time_min | Delivery time, the target for the ETA model |
| cancelled | 1 if cancelled, target for the cancellation model |
| refund_issued | 1 if refunded, recorded after the order outcome |

## Other data files

- restaurants.csv: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- customers.csv: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share.
- interactions.csv: user_id, restaurant_id, rating (1 to 5). user_id is not the customer_id.
- tickets.csv: ticket_id, text, category (six support categories).
- help_center.json: 18 policy documents (doc_id, text).
- golden_set.json: 16 questions with the expected_doc_id that answers each.
- anomaly_truth.csv: order_id of 120 injected abnormal orders, used only for scoring.
- train.csv, test.csv: cleaned orders split 80/20, with is_value_outlier added.
- train_imputed.csv, test_imputed.csv: the same, with blanks filled using training values.
