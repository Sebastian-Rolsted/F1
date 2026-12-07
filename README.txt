# Predicting the Formula 1 Race Winner Before the Weekend

Can you predict who wins a Formula 1 race using only information that is available **before the race weekend starts**?

This project builds a race-by-race dataset from 2018 to 2025, engineers features about driver form, team form and track history, and compares a machine learning model against simple rule-based baselines.

**Short answer:** the model reaches the same level as the simple rule "the championship leader wins", but not beyond it. Analysis shows that the model effectively learns that rule.

---

## The question

The goal is to predict the winner **before the weekend**, which means qualifying results (grid position) and practice times are deliberately **not** used. Grid position is the strongest single predictor of a race win, but it is only known on Saturday.

Every feature is therefore built only from races that happened **before** the race being predicted.

---

## Data

- **Source:** [FastF1](https://docs.fastf1.dev/) and the Jolpica-F1 API (successor to Ergast)
- **Seasons:** 2018–2025
- **Structure:** one row per driver per race (3,455 rows)
- **Note:** since October 2026, F1 requires an F1 TV subscription to download timing and telemetry data. This project therefore uses **race results only**, which remain freely available.

### Data cleaning notes
| Issue | Handling |
|---|---|
| 2025 R9 Barcelona: Stroll withdrew before the race (injury) | Only 19 drivers in that race, kept as is |
| 2021 R22 Abu Dhabi: Mazepin withdrawn before the start | Removed (no grid or finishing position) |
| 2020 R16 Sakhir: Hamilton (championship leader) did not race | Counted as a wrong prediction for the championship-leader baseline |
| 43 rows with grid position 0 (pit lane starts) | Set to 20 (back of the grid) |
| Same circuit under different names (e.g. Yas Island / Yas Marina, Monte Carlo / Monaco) | Merged to one name per circuit |
| Same driver under different names (Andrea Kimi Antonelli / Kimi Antonelli) | Merged |
| Team name changes (e.g. Force India → Racing Point → Aston Martin) | Mapped to the newest name in `team_newest_name` |

---

## Baselines

Two simple rules that a model has to beat:

- **Last winner:** the winner of the previous race wins again
- **Championship leader:** the driver leading the championship before the race wins

Average accuracy per season, 2018–2025:

| Baseline | Average accuracy |
|---|---|
| Last winner | 36.8 % |
| Championship leader | 48.0 % |

The accuracy varies a lot between seasons. Dominated seasons (e.g. 2023) are easy to predict, open seasons (e.g. 2024 and 2025) are hard.

---

## Features

All features use `shift(1)` so that only earlier races are used.

| Feature | Description |
|---|---|
| `wc_leader` | Driver leads the championship before the race (0/1) |
| `form_driver_3_races` | Driver's average finishing position over the last 3 races |
| `form_team_3_races` | Team's average rank (1–10) over the last 3 races |
| `track_result_filled` | Driver's finishing position at this circuit last time |
| `track_avg3_result_filled` | Driver's average position over the last 3 visits to this circuit |
| `team_track_result_filled` | Team's rank at this circuit last time |
| `driver_vs_team` | Driver's position minus the team average in the last race (driver vs. teammate) |
| `team_form_vs_previerions_form` | Team form over the last 3 races minus the 3 races before (trend) |
| `last3_start_vs_end` | Average positions gained from grid to finish over the last 3 races |

Missing track history is filled with the driver's or team's current form. Remaining missing values are filled with the training median inside the model pipeline.

These 9 features were chosen with forward floating feature selection (mlxtend) on the 2024 validation season, using log loss.

---

## Model

- **Pipeline:** median imputation → standard scaling → logistic regression
- **Target:** did the driver win (1/0)
- **Prediction:** for each race, the driver with the highest predicted win probability
- **Model choice:** a grid search over logistic regression, random forest, SVC and XGBoost found that logistic regression performed best

### Data split
| Part | Seasons | Use |
|---|---|---|
| Training | 2018–2023 | Fit the model |
| Validation | 2022, 2023, 2024 (walk-forward) | Compare features, models and settings |
| Test | 2025 | Evaluated **once**, at the very end |

The final model is trained on 2018–2024 and tested on 2025.

---

## Results

### Validation (walk-forward)
| Season | Model | Last winner | Championship leader |
|---|---|---|---|
| 2022 | 50.0 % | 42.9 % | **57.1 %** |
| 2023 | **86.4 %** | 71.4 % | 85.7 % |
| 2024 | **37.5 %** | 13.0 % | 34.8 % |

### Test (2025)
| Method | Accuracy |
|---|---|
| Model | 20.8 % (5/24) |
| Championship leader | 21.7 % (5/23) |
| Last winner | **30.4 %** (7/23) |

In 2025 the model's picks follow the championship leader in every race from round 2 onwards, and it is correct in exactly the same five races as the championship-leader baseline.

---

## Conclusion

- The model clearly beats the "last winner" rule in validation and matches the "championship leader" rule, but it does not beat it.
- Adding more features, feature selection, class weights, scaling and other model types (random forest, SVC, XGBoost) did not change this.
- In practice, the model has learned the championship-leader rule from the features available before the weekend.
- This suggests that pre-weekend information has a ceiling for how well the race winner can be predicted. Much of the remaining variation depends on qualifying, incidents, weather and strategy.
- The model's probabilities are overconfident (e.g. 70–74 % for drivers who did not win), so calibration would be a natural next step.

## Limitations

- Each validation and test season has only 22–24 races, so a difference of one race changes accuracy by about 4 percentage points.
- The baselines skip round 1 (no previous winner or championship leader), while the model also predicts round 1.
- The data starts in 2018, so track history is missing for early seasons.
- Retirements (e.g. mechanical failures) are counted as poor results and add noise to the form features.

---

## Project structure

```
F1/
├── codes/
│   ├── make_df_per_season.py   # Download results per season (FastF1 / Jolpica)
│   ├── baseline_model.py       # "Last winner" baseline
│   ├── wc_leader_predict.py    # "Championship leader" baseline
│   ├── feature_generator.py    # Build all features from all_seasons.csv
│   ├── model.py                # Pipeline, walk-forward validation
│   ├── feature_selcation.py    # Forward floating feature selection
│   └── final_model.py          # Train final model, save it, test on 2025
├── data/                       # CSV files (not in git, recreated by the scripts)
└── README.md
```

## How to run

1. Install the packages: `pandas`, `numpy`, `scikit-learn`, `fastf1`, `mlxtend`, `joblib`
2. Download the seasons with `make_df_per_season.py` (one season at a time, to respect the API rate limit)
3. Combine the seasons and build the features with `feature_generator.py`
4. Run the walk-forward validation with `model.py`
5. Train and test the final model with `final_model.py`

