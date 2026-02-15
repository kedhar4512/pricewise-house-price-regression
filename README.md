# PriceWise — House Price Regression (Python + ML)

A resume-ready regression project showcasing:
- Data cleaning + feature preprocessing
- ColumnTransformer + Pipeline
- Model training (RandomForestRegressor baseline)
- Metrics (MAE, RMSE, R²)
- Save/load model for inference

## Tech
Python, scikit-learn, pandas

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Train on sample data
python src/train.py --data data/sample_housing.csv --model-out models/price_model.joblib

# Evaluate (on the same file for demo)
python src/evaluate.py --data data/sample_housing.csv --model models/price_model.joblib

# Predict (example)
python src/predict.py --model models/price_model.joblib --json '{"sqft":1800,"beds":3,"baths":2,"zip":"08108","year_built":1998}'
```

## Data format
CSV with columns:
- `price` (numeric target)
- `sqft`, `beds`, `baths`, `year_built` (numeric)
- `zip` (categorical)

Replace the sample with a real dataset (Kaggle/Ames/etc.) and keep columns consistent or update `src/features.py`.
