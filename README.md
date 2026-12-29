# Credit Default Prediction (Home Credit)

A loan-default model on ~300k public loan applications (LightGBM, test AUC 0.77) with calibrated probabilities and an **approve / manual review / reject** rule using two adjustable thresholds. The model is served through a Dockerized FastAPI app, with experiments tracked in MLflow, a data drift check, a Streamlit demo, tests and CI (GitHub Actions).

**Live demo:** https://gabriella-credit-default.streamlit.app

**Data:** Home Credit Default Risk (Kaggle), `application_train.csv`: 307,511 applications, 8.07% defaulted. Not committed; download it into `data/raw/`.

## The model: `credit_default.ipynb`

Load data, build features, train one LightGBM model, check calibration, choose the two thresholds, save the model. Results on the held-out test set (61,503 applicants):

| Step | Result |
|---|---|
| Model | one LightGBM, test **AUC 0.7675** (789 trees, early stopping on a validation set). A logistic regression on the same features gets 0.7472, LightGBM with default settings 0.7605 |
| Probabilities | ECE 0.002, Brier 0.067: predicted default rate matches the actual rate in every score group |
| Rule (t1 = 0.075, t2 = 0.145, review capped at 20%) | approve 65.2% (3.6% default), review 19.8% (10.6%), reject 14.9% (24.4%) |
| Cost vs a single threshold | 0.444 vs 0.522 per applicant, 15% lower. The costs (L=10, M=1, R=0.5) are **assumptions** |

## End-to-end analysis: `analysis/credit_default_end_to_end.ipynb`

A second, longer study of the same problem: data understanding, data quality, EDA, preprocessing choices tested by score, feature engineering added group by group (including five credit history tables) and a model comparison. It was run on Kaggle, where the full competition data is attached. All scores below are 3-fold cross-validation AUC on the 80% development part, unless marked as test.

| Step (LightGBM) | AUC |
|---|---|
| Cleaned application columns | 0.754 |
| + affordability ratios | 0.762 |
| + external score summaries | 0.762 (no gain) |
| + credit bureau history | 0.767 |
| + previous applications | 0.770 |
| + repayment behaviour | 0.773 |
| + card and POS balances | 0.777 |

- On the test set the final LightGBM reaches **AUC 0.782** (PR AUC 0.279, random 0.081). The safest tenth of applicants defaults 1.0%, the riskiest 30.0%.
- Missing values carry information: with no credit bureau enquiry data the default rate is 10.3% against 7.7%.
- Features mattered more than the library: XGBoost scores 0.776, level with LightGBM.
- The served model, API and demo do **not** use the history features. They still run the application-only model (test AUC 0.7675), because a new applicant's history cannot be typed into a form.
- The test split is the same one the first notebook used, so it is not completely untouched.

## Experiments: `experiments.py`

15 runs, each with the same 3-fold cross-validation on the 80% development data, logged to MLflow. The test set is not used. Full table: `reports/experiments.csv`.

| Run | AUC | Brier |
|---|---|---|
| **Served model** | **0.7622** | 0.0677 |
| Best of 8 random hyperparameter settings | 0.7622 | 0.0677 |
| Served, without age | 0.7603 | 0.0678 |
| Served, with class weights | 0.7607 | 0.1771 |
| LightGBM, default settings | 0.7553 | 0.0681 |
| Served, without the ratio features | 0.7543 | 0.0681 |
| Logistic regression | 0.7446 | 0.0687 |
| Served, without the external credit scores | 0.7105 | 0.0704 |

- The search found nothing better than the settings already used, so the served model did not change.
- Class weights do not improve the ranking and ruin the probabilities, which the two thresholds depend on.
- The external credit scores matter most. The hand-made ratios add 0.008 AUC.

## Data drift: `monitor.py`

Compares a batch of new applications with the development data, field by field, using the Population Stability Index (PSI). Above 0.25 is an alert. Missing values and unseen categories count as drift too. Tested on three made-up problems (`reports/drift.csv`):

| Scenario | Field in alert | Highest field PSI | PSI of the model score |
|---|---|---|---|
| No change | none | 0.006 | 0.001 |
| Incomes 30% lower | `AMT_INCOME_TOTAL` | 0.813 | 0.003 |
| One external score stops arriving | `EXT_SOURCE_3` | 6.650 | 0.019 |
| Applicants 20 years younger | `DAYS_BIRTH` | 3.300 | 0.006 |

The model score barely moves in any of them, so watching only the score would miss all three.

## Files

- `credit_default.ipynb`: training, calibration, thresholds and fairness checks, saved with outputs
- `analysis/`: the end-to-end notebook with outputs, and the score of every step (`steps.csv`)
- `experiments.py`, `monitor.py`, `src/drift.py`: experiments and drift check
- `demo/`: Streamlit demo, with its own requirements
- `src/credit.py`: feature function and decision rule, shared by the notebook and the API
- `src/api.py`: FastAPI app (`/score`, `/health`)
- `tests/`: 14 pytest tests, including "API score equals the notebook score" on 5 made-up applicants
- `artifacts/`: the trained model (3 MB), committed so the API and tests run without the raw data
- `Dockerfile`, `.github/workflows/ci.yml`: container and CI (ruff + pytest)

## Run it

```bash
pip install -r requirements.txt
uvicorn src.api:app --port 8000          # http://localhost:8000/docs
pytest && ruff check .                   # tests and lint
python experiments.py                    # about 20 minutes, then: mlflow ui
python monitor.py check new.csv          # exit code 1 if anything is in alert

pip install -r demo/requirements.txt     # in a separate environment
streamlit run demo/streamlit_app.py

docker build -t credit-default .
docker run -p 8000:8000 credit-default
```

```bash
curl -s localhost:8000/score -H "content-type: application/json" \
  -d '{"features": {"EXT_SOURCE_2": 0.31, "AMT_CREDIT": 450000, "AMT_INCOME_TOTAL": 90000}}'
```

Returns `decision`, `score` (probability of default) and `model_version`. Any subset of the application columns is accepted; unknown fields return 422.

**Adjusting the thresholds.** Approve if score < T1, reject if score >= T2, otherwise manual review. The defaults come from the notebook; set the environment variables to change them without retraining: `T1=0.06 T2=0.12 uvicorn src.api:app` or `docker run -e T1=0.06 -e T2=0.12 -p 8000:8000 credit-default`.

## Limits

- The drift check runs by hand on a file. Nothing is scheduled, and the model is not retrained automatically.
- One table and one period of data, no application date, so no out-of-time validation.
- The costs are placeholders, not a lender's real costs. Re-run section 6 of the notebook with real ones.
- Fairness: gender is not a model input, but results still differ by group on the test set (notebook section 7). Approval: women 69% vs men 58%, and 38% (under 25) to 90% (65+). Part of that reflects real differences in default rates (women 7.0% vs men 10.2%), but error rates differ too: of applicants who would have repaid, 16.2% of men are rejected vs 10.3% of women, and 27.5% of under-25s vs 1.3% of 65+. Age is still a model input, which regulation may restrict. Removing it costs only 0.0014 AUC but does not help: good under-25 applicants rejected rise from 27.5% to 40% because other columns take over (notebook section 9). No mitigation was done, so the model should not be called fair.
- The data only contains loans that were approved in the past (selection bias), costs ignore loan size, and manual review is assumed to always be right.
- Test AUC 0.7675 has a 95% bootstrap range of about 0.761 to 0.773 (notebook section 9).
- The review band only saves cost when a review is cheaper than wrongly rejecting a good applicant: 12-26% lower cost when R = 0.25 or 0.5, but 0% when R = 1 (notebook section 8).
