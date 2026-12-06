import json
import subprocess
import sys
from pathlib import path
ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = {"recall": 0.65, "accuracy":0.80, "f1": 0.55}
def test_metrics_clear_the_floors():
  metrics_file = ROOT / "model" / "metrics.json"
  if not metrics_file.exists():
    subprocess.run([sys.executable, str(ROOT / "train.py")], check = True)
  metrics = json.loads(metrics_file.read_text())
  for name, floor in THRESHOLDS.items():
    assert metrics[name] >= floor, f"{name} {metrics[name]} is below the floor {floor}"
