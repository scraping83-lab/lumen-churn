import pandas as pd
from predict import score
def test_scoring_new_customers(tmp_path):
  smaple = pd.DataFrame(
    {  "customer_id": ["N1", "N2", "N3"],
       "tenure_months": [2, 30, 12],
       "monthly_spend": [21.0, 45.5, 33.0],
       "support_tickets": [3, 0, 1],
       "late_payments": [2, 0, 1], 
       "promo_used": [1,0,0],
    })
  path = temp_path/"new.csv"
  sample.to_csv(path, index=False)
  out = score(path)
  assert list(out["customer_id"]) == ["N1", "N2", "N3"]
  assert out["churn_probability"].between(0,1).all()
  assert out["churn_probability"].iloc[0] > out["churn_probability"].iloc[1]
  
