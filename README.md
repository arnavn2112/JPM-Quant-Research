# JPMorgan Chase Quantitative Research — Job Simulation

Solutions to the four tasks in JPMorgan Chase's Quantitative Research
job simulation (Forage), covering natural gas price forecasting,
storage contract valuation, credit risk (probability of default)
modelling, and FICO score quantization.

## Task 1 — Natural Gas Price Estimation
`notebooks/task1_natural_gas_price_estimation.ipynb`

Fits a model to historical monthly natural gas price snapshots
(linear trend + annual seasonality via sine/cosine terms, fitted with
least squares) and extrapolates a year into the future. Produces a
`price_estimate(date)` function that returns an estimated price for
any date, past or future.

## Task 2 — Storage Contract Pricing
`notebooks/task2_storage_contract_pricing.ipynb`

Builds on the Task 1 price model to value a natural gas storage
contract: given injection/withdrawal dates and rates, storage
capacity, and cost assumptions (storage fee, injection/withdrawal
cost, transport cost), computes the net contract value. Processes
injection/withdrawal events in chronological order so volume and
capacity constraints are enforced correctly, and includes several
test cases (simple contract, capacity-constrained, extrapolated
dates, and a deliberately unprofitable buy-high/sell-low case).

## Task 3 — Credit Risk: Probability of Default & Expected Loss
`notebooks/task3_credit_risk_pd_model.ipynb`

Given borrower loan data (income, debt, credit lines, FICO score
etc.), trains and compares a logistic regression and a random forest
to estimate probability of default, evaluated via AUC-ROC on a
held-out test set. Produces a `predict_expected_loss()` function
combining the predicted PD with a fixed recovery rate assumption.

Both models achieve ~0.9999 AUC — logistic regression is used for the
final function since it performs equally well and is more
interpretable (useful in a credit risk context where explainability
matters). Worth noting the near-perfect separation reflects that this
is a synthetic dataset with a clean underlying rule; real-world credit
data is considerably noisier.

## Task 4 — FICO Score Quantization
`notebooks/task4_fico_quantization.ipynb`

Maps continuous FICO scores into discrete rating buckets (0 = best
credit, 9 = worst), choosing bucket boundaries via dynamic programming
to maximise the total log-likelihood of observed default rates within
each bucket, rather than a naive equal-width split. `dp[i][b]` stores
the best achievable log-likelihood splitting the first `i` unique
FICO scores into `b` buckets, built from smaller subproblems —
avoiding a brute-force search over all possible boundary combinations.

## Data

`data/Task 3 and 4_Loan_Data.csv` (10,000 borrower records) and
`data/Nat_Gas.csv` are provided by Forage for simulation use only and
are **not included in this repo** — download them from the
simulation itself and place them in `data/` to run the notebooks.

## Notes / possible extensions

- Task 3: the raw dollar-amount columns and the engineered ratios
  (debt-to-income, loan-to-income) are currently both included as
  features, which introduces some multicollinearity — worth trying a
  version with just the ratios to see if AUC holds up with a cleaner,
  more interpretable coefficient set.
- Task 4: bucket 1 (FICO 409, n=8) has a visibly noisy default rate
  due to the very small sample size in that bucket — a good
  illustration of the bias/variance trade-off in choosing the number
  of buckets.
- Cross-validation rather than a single train/test split would give a
  more robust AUC estimate for Task 3.
