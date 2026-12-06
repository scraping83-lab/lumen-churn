""" Train the churn model and write model/model.joblib plus model/metrics.json."""
import argparse
import json 
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parent
FEATURES = ["tenure_months", "monthly_spend", "support_tickets", "late_payments", "promo_used"]
def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--random-state", type=int, default=42)
  parser.add_argument("--drop-feature", action="append", default=[])
  args = parser.parse_args()
  features = [f for f in FEATURES if f not in args.drop_feature]
  df = pd.read_csv(ROOT / "data" /"customers.csv")
  X, y = df[features], df["churn"]
  X_train, X_test, y_train, y_test =train_test_split(X, y, test_size=0.25, stratify=y, random_state=args.random_state)
  model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
  model.fit(X_train,y_train)
  y_pred = model.predict(X_test)
  metrics = {
      "accuracy": round(accuracy_score(y_test, y_pred), 3),
      "precision": round(precision_score(y_test, y_pred), 3),
      "recall": round(recall_score(y_test, y_pred), 3),
      "f1": round(f1_score(y_test, y_pred), 3), 
      "test_rows": int(len(y_test)),
      "churners_in_test": int(y_test.sum()), 
      "features": features, 
      "random_state": args.random_state, }
  out = ROOT/"model"
  out.mkdir(exist_ok = True)
  joblib.dump(model, out / "model.joblib")
  (out / "metrics.json").write_text(json.dumps(metrics, indent = 2) + "\n")
  print(f"accuracy {metrics['accuracy']} recall {metrics['recall']} f1 {metrics['f1']}")
if __name__== "__main__":
  main()
