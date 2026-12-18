## Ticket triage (stub classifier, 100 tickets: tickets.sample(100, random_state=42))

The language model is replaced by the deterministic stub allowed by the brief (keyword rules; the few-shot version also compares the ticket with its six worked examples).

### zero-shot

Accuracy 1.0000; invalid-output rate 0.0000.

| label | precision | recall |
|---|---|---|
| delivery_delay | 1.0000 | 1.0000 |
| refund | 1.0000 | 1.0000 |
| wrong_item | 1.0000 | 1.0000 |
| payment_failure | 1.0000 | 1.0000 |
| food_quality | 1.0000 | 1.0000 |
| account | 1.0000 | 1.0000 |

Confusion matrix (rows true, columns predicted):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

### few-shot

Accuracy 1.0000; invalid-output rate 0.0000.

| label | precision | recall |
|---|---|---|
| delivery_delay | 1.0000 | 1.0000 |
| refund | 1.0000 | 1.0000 |
| wrong_item | 1.0000 | 1.0000 |
| payment_failure | 1.0000 | 1.0000 |
| food_quality | 1.0000 | 1.0000 |
| account | 1.0000 | 1.0000 |

Confusion matrix (rows true, columns predicted):

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

