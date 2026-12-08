from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

root = Path(__file__).resolve().parent
rows = pd.read_csv(root / "checkpoints/ensemble_test_predictions.csv")
columns = {"EfficientNet-B3": "pred_effnet_b3", "ViT-B16": "pred_vit_b16", "Ensemble": "ensemble_pred"}
if not set(columns.values()).issubset(rows):
    raise SystemExit("Rerun ensemble inference with both models to generate per-model predictions.")
metrics = {}
for name, column in columns.items():
    precision, recall, f1, _ = precision_recall_fscore_support(
        rows["true"], rows[column], average="weighted", zero_division=0
    )
    metrics[name] = [accuracy_score(rows["true"], rows[column]), precision, recall, f1]
scores = pd.DataFrame(metrics, index=["Accuracy", "Precision", "Recall", "F1"])
(scores.T * 100).plot.bar(rot=0, ylabel="Percent", title="Test set performance")
plt.tight_layout()
plt.savefig(root / "model_performance_comparison.png", dpi=200)
