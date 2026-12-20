# Zomato Order Intelligence Platform

A capstone project on synthetic food-delivery data: a delivery-time (ETA) model, a cancellation-risk classifier with a neural challenger, customer segmentation, anomaly detection, a restaurant recommender, a support assistant with retrieval and guardrails, and a served, monitored, fairness-checked API. All data is synthetic and produced by `data/generate_data.py` (seed 2026).

## Free-path choices I made
- Python 3.12 on Windows, CPU only. Versions are pinned in `requirements.txt`.
- Language model (triage, answers, judge): a deterministic stub, as the brief allows (keyword rules for triage, the top retrieved policy text as the answer, a word-overlap judge). Stub results, such as triage accuracy 1.0000, are not evidence of real-world quality.
- Embeddings: all-MiniLM-L6-v2 (384 dimensions). Re-ranker: cross-encoder/ms-marco-MiniLM-L-6-v2. Vector store: ChromaDB with cosine distance.
- Docker: not installed on my machine. The Dockerfile is committed but the image was not built; the API was run locally with Uvicorn (see `docs/verification_log.md`).

## Repository layout
- `data/` generator and generated files, train/test splits
- `src/` cleaning.py, features.py
- `scripts/` one script per Part (partA to partE)
- `reports/` one report per Part
- `models/` saved pipelines, threshold, neural checkpoint
- `prompts/`, `guardrails/`, `app/`, `mlops/`, `tests/`, `docs/`, `experiments/`
- `chroma_store/` and `logs/` are git-ignored and rebuilt by the scripts

## How to reproduce (run from the repository root)
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
$env:PYTHONPATH="."            # PowerShell; in Command Prompt use: set PYTHONPATH=.
python data/generate_data.py                      # prints row counts: 12400 orders, 400 duplicates
python scripts/partA_clean_and_audit.py           # prints cleaned rows: 11960
python scripts/partB_eta.py                       # ETA model; FINAL test RMSE 4.914 (66.7% below baseline)
python scripts/partB_cancel.py                    # cancellation model; threshold 0.57
python scripts/partB_neural.py                    # neural challenger; parameters 4609 = 4609
python scripts/partC_segments.py                  # K=3 segments, anomalies, recommender
python scripts/partD_build_index.py               # rebuilds chroma_store, count = 18
python scripts/partD_retrieval.py                 # re-ranked Hit Rate at 3 = 0.8750, MRR = 0.8620
python scripts/partD_threshold.py                 # chosen similarity threshold 0.25
python scripts/partD_triage.py                    # stub triage accuracy 1.0000 (both prompts)
python scripts/partD_guardrails.py                # level 2 injection check precision and recall 1.0000
python scripts/partD_assistant_eval.py            # needs docs/human_grades.json; mean difference 0.000
python scripts/partD_assemble_report.py           # assembles reports/partD_support_assistant.md
python mlops/drift.py                             # distance_km PSI 4.89 on the shifted set
python scripts/partE_fairness.py                  # selection ratio 0.7812 (flagged below 0.80)
python scripts/partE_load_test.py                 # 200 requests, P50/P95/P99
python mlops/pipeline_gates.py                    # three gates PASS, exit 0
python tests/api_checks.py                        # ALL API CHECKS PASSED
python scripts/partE_assemble_report.py           # assembles the Part E report
```

## Run the API
```
uvicorn app.main:app --port 8000
```
Then open /docs on port 8000 in a browser to try /health, /info, /predict/eta, /predict/cancel-risk and /support/ask.

## Reports and documents
Reports are in `reports/`; model cards, decision records and the verification log are in `docs/`.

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

Note: `scripts/partE_load_test.py` appends its section to `docs/verification_log.md` every time it runs. Run it once; if you rerun it, delete the old "Structured logging and latency" section from the log first.

