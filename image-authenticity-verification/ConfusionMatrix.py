from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

root = Path(__file__).resolve().parent
rows = pd.read_csv(root / "checkpoints/ensemble_test_predictions.csv")
ConfusionMatrixDisplay.from_predictions(
    rows["true"], rows["ensemble_pred"], labels=[0, 1],
    display_labels=["AI-generated", "Real"], cmap="Blues", values_format="d",
)
plt.title("Ensemble predictions on the test set")
plt.tight_layout()
plt.savefig(root / "confusion_matrix.png", dpi=200)
