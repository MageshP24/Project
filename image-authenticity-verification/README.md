# AI image detector

From this directory, use Python 3.11 or 3.12 to set up the environment (macOS/Linux).

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000 to upload an image. To run predictions, place effnet_b3_best.pt and vit_b16_best.pt in the checkpoints folder. This demo runs without the dataset. It uses CPU on macOS.

For the React interface, keep the API running and open a second terminal in the project folder. Use Node 22.12+ or Node 24.

    cd frontend
    npm ci
    npm run dev -- --port 5173 --strictPort

Open http://localhost:5173. Run npm run build in frontend to create a production bundle. Install dependencies locally for your operating system.

## Evaluation

Restore data/images/{train,val,test}, each with ai and real subfolders, before running:

    python src/ensemble_infer.py --models effnet_b3 vit_b16 --weights checkpoints/effnet_b3_best.pt checkpoints/vit_b16_best.pt --split test
    python ConfusionMatrix.py
    python ROCCurve.py
    python ModelPerformanceComparisonChart.py

The included historical CSVs keep the image path, true label and ensemble prediction. The original per-model columns had a batch-indexing error and were omitted. Running inference regenerates them and adds prob_real for ROC. The measured confusion matrix is available immediately. Historical charts and SVM results in old results predate these corrections. Simulated training plots are illustrations.

For the separate semantic-inertia experiment run python -m src.semantic_inertia.evaluate. It uses data/images/train, requires the CLIP model on first use, and splits sampled images into 70% training, 15% validation and 15% test. Its metrics are separate from the ensemble results.



## Related patent application

**Title of invention:** An image authenticity verification system for determining whether a digital image is authentic or synthetically generated

- **Indian patent application number:** 202641058581
- **Applicant:** Vellore Institute of Technology
- **Filing date:** 8 May 2026
- **Publication date:** 22 May 2026