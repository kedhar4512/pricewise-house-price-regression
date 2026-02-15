from __future__ import annotations
import argparse
import pandas as pd
from joblib import load
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from src.features import TARGET

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    model = load(args.model)
    preds = model.predict(X)

    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    r2 = r2_score(y, preds)

    print(f"MAE:  {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R2:   {r2:,.3f}")

if __name__ == "__main__":
    main()
