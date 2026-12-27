# Bayesian NFL Team Ratings & Score-Margin Forecasting

An applied Bayesian sports-analytics project that estimates team strength and the average home-designation advantage, then evaluates game forecasts using only information available before each evaluation week.

Python · NumPy · pandas · SciPy · scikit-learn · Matplotlib · Bayesian regression · temporal validation

## Problem

How well can past football results predict the winner and score margin of later games? Can the model express the uncertainty of its forecasts and team-strength estimates?

The original University of Pittsburgh Bayesian course exercise used a PyMC normal-likelihood rating model. This AI-assisted portfolio extension develops a conjugate Gaussian Bayesian rating model with an identifiable zero-sum team-strength constraint, an analytical Student-t predictive distribution, and a reproducible out-of-time evaluation. It does not use market prices, wagering strategies or individual player statistics.

## Data quality

The supplied 2024 schedule file contains 284 records and 32 teams. The source file is not redistributed; obtain an authorized copy as described in [data/README.md](data/README.md).

- Excluded 12 postseason rows (weeks 19–21); the file is not a complete postseason archive.
- Forward-filled blank date labels within the ordered regular-season records and parsed the 2024–2025 season dates.
- Corrected three records dated January 5 that were labeled week 17; moved them to week 18. The original counts were 19/13 for weeks 17/18; the corrected counts are 16/16. The correction is based on the supplied date and schedule consistency, not an independently matched external feed.
- Verified 272 regular-season games, 17 appearances for every team, at most one game per team in each corrected week, no exact duplicates, and no ties.

The separately supplied preseason win-total file was intentionally excluded: its external provenance was not verified, and a score-only benchmark is easier to interpret.

## Model

The response is the home-designated team's score minus the away team's score:

```text
margin_i = h + rating_home(i) - rating_away(i) + error_i
error_i ~ Normal(0, sigma^2)
sum(team ratings) = 0
```

An orthonormal basis represents the sum-zero constraint. Under an independent Normal-inverse-gamma prior in these coordinates, regression coefficients have a Gaussian conditional prior and the observation variance has an inverse-gamma prior. Specifically:

```text
sigma^2 ~ InverseGamma(alpha_0=3, beta_0=2 * 14.5^2)
beta | sigma^2 ~ Normal(m_0, sigma^2 * V_0)
m_0 = [2, 0, ..., 0]
V_0 = diagonal((3 / 14.5)^2, ..., (3 / 14.5)^2)
```

This uses a regularizing 2-point prior mean for the home-designation effect, a 3-point marginal prior SD for each orthonormal rating coordinate and home-intercept coefficient, and a prior mean observation variance of 14.5². The team rating marginal prior SD is slightly smaller because of the zero-sum constraint.

The posterior is computed analytically, not by MCMC. Marginal posterior coefficient distributions and the posterior predictive score-margin distribution are Student-t. A model-based home-win probability is the probability that a continuous future margin exceeds zero; ties are absent from the provided evaluation data and are not modeled separately.

## Evaluation: expanding temporal origin

| Stage | Data |
|---|---|
| Initial fit | Weeks 1–12 · 179 games |
| Forward-test windows | Weeks 13–18 · 93 games |
| Update | Refit before each week with only earlier weeks' outcomes |
| Descriptive season ratings | Refit on all 272 games **after** the evaluation |

All games in a test week are predicted before observing any of that week's results. The historical evaluation is a simulation of forward forecasting, not a claim that predictions were issued in real time. No test-week outcomes enter that week's fit or threshold.

Baselines: (1) historical average home margin/win fraction; (2) home-adjusted, opponent-unadjusted mean point differential per team, with a fixed 14.5-point noise scale to translate margins into probabilities.

## Results

| Model | Margin MAE ↓ | Margin RMSE ↓ | Winner accuracy ↑ | Brier ↓ | ROC-AUC ↑ |
|---|---:|---:|---:|---:|---:|
| Home-only baseline | 11.17 | 14.31 | 57.0% | 0.249 | 0.400 |
| Average differential | **9.82** | **12.32** | 73.1% | **0.183** | **0.809** |
| Bayesian ratings | 9.99 | 12.86 | **76.3%** | 0.209 | 0.800 |

![Forward-test model comparison](outputs/model_comparison.png)

**Finding:** the Bayesian model correctly classified 71 of 93 winners (three more than the average-differential baseline and 18 more than the home-only baseline). It did not have the lowest margin error, Brier score or ROC-AUC. The specified shrinkage prior and predictive distribution may make forecasts more conservative; no prior sensitivity analysis was conducted. This single-season result does not establish a robust improvement. The key added capability is model-based uncertainty quantification, not universal accuracy gains.

### Forecast uncertainty

The nominal 80% predictive interval contained 76/93 observed margins (81.7%), and the nominal 95% interval contained 88/93 (94.6%). Their respective average widths were about 34.5 and 52.9 points. The broad intervals reflect substantial game-to-game noise; near-nominal coverage on one small holdout does not establish calibration across other seasons.

![Temporal evaluation and predictive coverage](outputs/temporal_validation.png)

![Week 18 observed vs predicted margins](outputs/week18_predictions.png)

### End-of-season interpretation

The final retrospective rating model is fit on all 272 regular-season games. Its estimated home-designation effect is **+1.85 points** (95% credible interval: +0.34 to +3.36). This is an association under the model; recorded home designation is not a causal estimate of stadium advantage, particularly for neutral-site matches.

The Detroit Lions had the highest estimated rating (+5.55 points), followed by Baltimore (+4.03) and Buffalo (+3.73). Credible intervals overlap substantially, so the ordering is uncertain. These final ratings are **not** used for predicting the preceding evaluation games.

![End-of-season team ratings](outputs/posterior_team_ratings.png)

[Evaluation metrics](outputs/evaluation_metrics.csv) · [Historical forward predictions](outputs/rolling_predictions.csv) · [Team rating table](outputs/posterior_team_ratings.csv) · [Run metadata](outputs/metrics.json)

## Reproduce

Use Python 3.12 and supply the original schedule CSV at `data/schedule_2024_scores.csv`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
python -m unittest discover -s tests -v
```

The [notebook walkthrough](nfl_bayesian_analysis.ipynb) contains outputs from a real run on the provided data. Optional: install JupyterLab (`python -m pip install jupyterlab`) before opening it. Package versions, file checksum, priors, data checks, and full precision metrics are recorded in `outputs/metrics.json`. Seven tests passed with the source data available (see [test results](outputs/test_results.txt)); the data-integration test is skipped when the source CSV is absent.

## Limitations

- One season and 93 follow-forward evaluation games are not enough to establish generalization across seasons.
- The static linear rating ignores roster changes, injuries, player matchups, evolving strength, unusual weather, and neutral-field status. Home designation is not necessarily physical home field.
- Gaussian margin errors and continuous win probabilities are simplified assumptions. No separate model for ties, extreme outcomes or correlated games.
- Priors were fixed using a transparent modeling assumption inspired by the course. No independent validation of their scale, sensitivity study, or hyperparameter tuning was performed.
- The data originated in course materials; exact upstream provenance and completeness were not independently verified. The raw CSV is not redistributed.
- Educational sports analytics only, not wagering advice.

## Attribution

Based on the University of Pittsburgh Applied Bayesian Data Analysis course's NFL rating example and the supplied 2024 schedule data. This implementation, data-validation workflow, evaluation and documentation were developed with AI assistance. The analytical conjugate model and rolling evaluation are a new portfolio extension, not an assertion that the course's PyMC notebook was run or that this is an independently published research result.
