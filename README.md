# CreditGuard 2.0 | Bank Credit Risk Intelligence

**Educational research portfolio · Synthetic demonstration · Python / SQL / JavaScript**

[Live website (after GitHub Pages setup)](https://x275wang1.github.io/CreditGuard-2.0/) | [Research report](reports/Credit_Risk_Report.pdf) | [Notebooks](notebooks)

## Executive findings

| Held-out metric | Result |
|---|---:|
| ROC-AUC | 0.8089 |
| Average precision | 0.4041 |
| KS | 0.4907 |
| Brier | 0.1003 |
| Simulated approval | 69.89% |

Logistic regression wins on validation Brier score against random forest and XGBoost.
The selected policy cutoff is 18%. These are synthetic results, not real bank performance.

## Visual evidence

| Model discrimination | Probability calibration |
|---|---|
| ![ROC](docs/charts/roc.png) | ![Calibration](docs/charts/calibration.png) |
| **Policy economics** | **Stress sensitivity** |
| ![Profit](docs/charts/policy_profit.png) | ![Stress](docs/charts/stress.png) |

[Browse all 27 charts](docs/charts) · [Model results](docs/results.json)

## Explore the static site
Open `docs/index.html` directly or serve with `python -m http.server 8000 --directory docs`.
The strategy lab computes outcomes from the actual synthetic validation scores in JavaScript.
For GitHub Pages, choose Settings > Pages > Deploy from a branch > main > /docs.
No backend is required for the static site.

## Reproduce
After installing dependencies:
```bash
python -m src.train
python -m src.visualize
python -m streamlit run dashboard/app.py
```
The PDF and embedded notebook chart outputs are snapshots of the bundled synthetic run;
regenerating charts does not automatically refresh these snapshots.
Run notebooks after training. Public gallery generation is restricted to synthetic data because the static simulator exports validation loan amounts and PDs.

## Notebook sequence
- [Data quality and scope](notebooks/01_Data_Quality.ipynb): Inspect missingness and chronological sample coverage. Synthetic data is not applicant population evidence.
- [Exploratory analysis](notebooks/02_Exploratory_Analysis.ipynb): Inspect distributions and associations; correlation is not causation.
- [Credit risk segmentation](notebooks/03_Credit_Risk.ipynb): Compare observed charge-off rates by feature quantile; small groups may be unstable.
- [Feature engineering and leakage](notebooks/04_Feature_Engineering.ipynb): Only origination features enter the model. Imputation is fitted on training data; payments and recoveries are excluded.
- [Model selection and validation](notebooks/05_Model_Comparison.ipynb): Compare independent validation metrics; lowest Brier selects the champion. Test is reserved for final evaluation.
- [Local model explanation](notebooks/06_Explainability.ipynb): Permutation SHAP explains predicted probability, not causal effects or compliant adverse action reasons.
- [Portfolio and policy](notebooks/07_Portfolio_Analytics.ipynb): Expected loss uses assumed LGD and original principal; policy is selected on validation only.
- [Stress testing](notebooks/08_Stress_Testing.ipynb): Apply hypothetical PD multipliers and LGD changes to a fixed approved cohort; no macroeconomic forecast is implied.

# CreditGuard
End-to-end educational credit risk modeling and loan portfolio decision support.

## Quick start (Python 3.11 recommended)
```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train
python -m streamlit run dashboard/app.py
```
Open http://localhost:8501. The default mode generates reproducible synthetic loans.
For a lighter run use `python -m src.train --logistic-only`.

## Historical data
Download accepted_2007_to_2018Q4.csv.gz from
https://www.kaggle.com/datasets/wordsforthewise/lending-club
and place it in data/raw. Do not commit raw data.
```bash
python -m src.train --data data/raw/accepted_2007_to_2018Q4.csv.gz
```
The loader restricts analysis to resolved 36-month loans issued before 2015.
Verify snapshot metadata and field definitions before interpreting results.

## Architecture
CSV / synthetic generator -> chronological partitions -> imputation -> logistic / XGBoost
-> independent sigmoid calibration -> validation model selection and policy optimization
-> held-out evaluation -> SQLite / Streamlit / FastAPI.
Selection uses validation Brier score. The policy maximizes simplified expected profit
on validation data, then evaluates the locked threshold on the test cohort.

## API and tests
```bash
python -m uvicorn api.main:app --reload
python -m pytest -q
```
API documentation: http://localhost:8000/docs.
Run SQL in sql/portfolio.sql against artifacts/creditguard.db.
Only load locally generated trusted joblib files. Restart services after retraining.

## Assumptions and limitations
- Target is charge-off among resolved accepted loans, not a regulatory 12-month PD.
- Accepted-only selection bias prevents estimating true population approval rates.
- Older cohorts reduce but do not eliminate censoring and selection bias.
- Chronological splits do not recreate historical label availability; a production backtest needs as-of outcome dates and maturity gaps.
- LGD is assumed 45%; EAD is approximated by original principal.
- Margin is a hypothetical cumulative pre-credit-loss margin of 8%, not annual interest or realized profit.
- No cash-flow discounting, capital constraints, affordability checks or validated fair-lending controls.
- SHAP is an associational explanation, not an adverse-action compliance solution.
- Synthetic performance is not evidence of real lending performance.
- This is an educational prototype, not a production or automated lending system.
- The API is local and unauthenticated; do not expose it publicly or submit personal data.

## Results
Training writes artifacts/metrics.json. Report actual held-out metrics with dataset mode
and assumptions. No historical performance is claimed before training.

## Interview discussion
See reports/interview.md.
