# KSE-100 Direction Forecasting (in progress)

Since graduating, I have been forecasting the direction of the Pakistan Stock Exchange's KSE-100 index to learn to code machine learning models in Python myself. Under walk-forward validation, my best AUC was 0.551, barely above a coin flip, which suggested that the public data I used didn't contain enough information to forecast market direction. I am now redirecting the project to predict volatility instead.

## What it does
Predicts whether Pakistan's KSE-100 index will close **higher 7 calendar days later** (binary classification), using price-based features and Pakistani macro data.

## Results so far
Validated with **walk-forward validation** (5 expanding folds), so every test period comes after the data the model was trained on.

| Model | Test AUC | Note |
|---|---|---|
| Logistic regression | **0.551** | Best |
| Random forest | 0.54 | Overfit (train AUC 0.85) |
| XGBoost | 0.52 | Overfit (train AUC 0.96) |
| RSI-only baseline | 0.531 | |

Takeaway: the public data used carries little information about market direction. **Next step:** forecasting volatility, where an exploratory test found past volatility explains about a quarter of the variation in next month's volatility.

## Notebooks
| # | Notebook | What it does |
|---|---|---|
| 01 | `01_data_collection` | Cleans KSE-100 prices; merges macro series (policy rate, KIBOR, Brent oil, PKR/USD, CPI, SPI, IMF programme status, energy and fertiliser prices, a news sentiment index) onto one daily calendar. CPI and SPI are dated by their verified publication dates so no value is used before it was public. |
| 02 | `02_features_and_target` | Builds 38 features (returns, moving averages, volatility, RSI, MACD, volume ratio, calendar, lagged macro) and the 7-day direction target |
| 03 | `03_walk_forward_validation` | Sets up the 5 expanding walk-forward folds |
| 04–06 | `04_logistic_regression`, `05_random_forest`, `06_boosting` | Model comparison |
| 07 | `07_horizon_experiment` | Tests different prediction horizons |
| 08 | `08_feature_importance` | Which features matter |
| 09 | `09_stock_data` | Individual stock data (work in progress) |
| | `psx_helpers.py` | Shared cleaning, feature and target functions used by the notebooks |

## Data
Raw data is not included in this repository. Sources: KSE-100 daily prices (manual export), State Bank of Pakistan, Pakistan Bureau of Statistics, Investing.com (Brent), IMF programme dates, AskAnalyst Data Bank.

## How to run
Run the notebooks in order from the `notebooks/` folder. Paths are relative to the repository: place the raw files in `data/raw_macro/` (and stock files in `data/raw_stocks/`), and notebook 01 builds the cleaned files in `data/` that the later notebooks read.

## Tools
Python, pandas, NumPy, scikit-learn, XGBoost, CatBoost, matplotlib

Each notebook opens with a "What this notebook does" section explaining its role in the project.

## Note on AI assistance
I wrote the code myself, using AI tools for scaffolds and to help with unfamiliar steps.
