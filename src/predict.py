from __future__ import annotations
import argparse, json
from joblib import load
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", required=True, help="JSON object with feature keys")
    args = ap.parse_args()

    model = load(args.model)
    payload = json.loads(args.json)
    df = pd.DataFrame([payload])
    pred = model.predict(df)[0]
    print(f"Predicted price: {pred:,.2f}")

if __name__ == "__main__":
    main()
