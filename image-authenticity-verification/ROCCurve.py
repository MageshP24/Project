from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import RocCurveDisplay

root = Path(__file__).resolve().parent
rows = pd.read_csv(root / "checkpoints/ensemble_test_predictions.csv")
if "prob_real" not in rows:
    raise SystemExit("Run src/ensemble_infer.py on the test images to save prob_real first.")
RocCurveDisplay.from_predictions(rows["true"], rows["prob_real"], pos_label=1)
plt.title("Test ROC curve (positive class = Real)")
plt.tight_layout()
plt.savefig(root / "results/roc_curve.png", dpi=200)
