"""Score customers with the trained model: python predict.py new_customer.csv"""
import sys
from pathlib import Path
import joblib
import pandas as pd
MODEL = Path(__file__).resolve().parent / "model" / "model.joblib"
def score(csv_path):
  model = joblib.load(MODEL)
  def = pd.read_csv(csv_path)
  scores = model.predict_proba(df[model.feature_names_in_])[:, 1]
  out = df[["customer_id"]].copy()
  out["churn_probability"] = scores.round(3)
  return out

if __name__ == "__main__":
  print(score(sys.argv[1]).to_string(index_False))
        
