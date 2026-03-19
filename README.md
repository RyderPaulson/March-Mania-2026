# March Madness 2026 Bracket Prediction

A bracket prediction pipeline for the [Kaggle March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) competition. Combines three probability sources — Kalshi prediction markets, an XGBoost ML model, and Brier-calibrated Massey ordinals — into a weighted ensemble, then optimizes picks for expected ESPN scoring via dynamic programming.

## How It Works

The pipeline runs in a single file (`main.py`) through these steps:

1. **Load data** — Kaggle CSVs from `data/`
2. **Massey ordinals** — Filter 197 ranking systems, calibrate each via Brier score across historical tournament seasons, convert ranks to win probabilities using log5
3. **XGBoost model** — Train on historical tournament data (seeds, box scores, Elo, GLM quality coefficients); predict point differential; convert to win probability via spline fit
4. **Kalshi markets** — Fetch round-level advancement odds from Kalshi's public API; derive head-to-head probabilities: `P(A beats B | both reach R) ≈ P(A past R) / [P(A past R) + P(B past R)]`
5. **Ensemble** — Combine all three sources using configurable weights (`SOURCE_WEIGHTS` in `main.py`)
6. **Monte Carlo simulation** — Simulate the full bracket 10,000 times to estimate each team's advancement probability at every round
7. **Optimize picks** — Dynamic programming over the bracket tree to maximize total expected ESPN points (10/20/40/80/160/320 scoring)

### Source Weights

| Source | Default Weight | Role |
|---|---|---|
| Kalshi markets | 70% | Round-level odds; contributed directly to simulation results |
| XGBoost model | 25% | ML pairwise probabilities; fed into Monte Carlo |
| Massey ordinals | 5% | Composite of 78 ranking systems; fed into Monte Carlo |

Weights are set in `SOURCE_WEIGHTS` at the top of `main.py`.

## Project Structure

```
main.py                  # End-to-end pipeline
xgboost_model.py         # XGBoost training and pairwise matrix
kalshi.py                # Kalshi API fetch and probability derivation
visualize.py             # HTML bracket visualization
generate_submission.py   # Format outputs/ensemble_matrix.csv → Kaggle submission CSV
compare_brackets.py      # Compare picks across different weight configurations
data/                    # Kaggle dataset CSVs
outputs/
  brier_scores.csv           # Per-system Brier scores and weights
  ensemble_matrix.csv        # Pairwise win probabilities for all 68 teams
  simulation_results.csv     # Per-team advancement probabilities by round
  bracket_picks_*.csv        # Optimized bracket picks
  submission.csv             # Kaggle submission file
  bracket.html               # Visual bracket
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install pandas numpy scipy xgboost statsmodels requests
```

Download the competition data from Kaggle and place CSVs in the `data/` directory.

## Usage

```bash
# Run the full pipeline and generate bracket picks
python main.py

# Generate a Kaggle submission CSV from the ensemble matrix
python generate_submission.py

# Visualize the bracket
# Open outputs/bracket.html in a browser after running main.py
```

To try different source weightings, edit `SOURCE_WEIGHTS` in `main.py`:

```python
SOURCE_WEIGHTS = {
    "massey":  0.05,
    "xgboost": 0.25,
    "kalshi":  0.70,
}
```

Output filenames automatically reflect the active weights (e.g. `bracket_picks_0.05massey_0.25xgboost_0.7kalshi.csv`).

## Data Sources

- **Kaggle dataset** — `march-machine-learning-mania-2026`: historical results, seeds, Massey ordinals (197 systems, 1985–2026)
- **Kalshi** — Public prediction market API for tournament advancement odds
