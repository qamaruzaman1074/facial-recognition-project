# Facial Recognition Project

Facial Recognition Project is a PyTorch face-embedding application trained with triplet loss on Labeled Faces in the Wild (LFW). It includes identity-wise training and validation, independent DevTest verification, a FastAPI image/video/webcam backend, and a browser UI for recognition and enrollment.

## Project layout

```text
data/lfw/
├── lfw-deepfunneled/<identity>/<identity>_<number>.jpg
└── splits/                   # Official LFW CSVs plus generated train/validation CSVs
notebooks/
src/
├── model.py
├── loss.py
├── dataset.py
├── mining.py
├── preprocessing.py
├── train.py
├── test.py
├── evaluation.py
├── app.py
└── backend/
models/
results/
├── plots/
└── videos/
gallery/                       # Local enrolled gallery; excluded from Git
frontend/
tests/
```

The LFW image directory, model weights, YuNet detector, and enrolled gallery are local runtime data and are intentionally excluded from Git. The gallery is stored as a metadata JSON and an NPZ embedding array; keep both files together.
The previously requested `docs/self_evaluation_form.pdf` was not present in the repository; no replacement was fabricated.

## Environment

Python 3.13 and the versions in `requirements.txt` are used by this project.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Prepare LFW

Place the official `lfw-deepfunneled` identity folders at `data/lfw/lfw-deepfunneled/` and LFW metadata/verification CSVs in `data/lfw/splits/`. Required source metadata includes `lfw_allnames.csv`, `peopleDevTrain.csv`, `peopleDevTest.csv`, `matchpairsDevTest.csv`, and `mismatchpairsDevTest.csv`.

```powershell
python -m src.align data/lfw/lfw-deepfunneled data/lfw/aligned
python -m src.preprocessing
```

Alignment writes five-point aligned faces under `data/lfw/aligned/`. Split preparation validates the identity metadata and aligned image files, makes deterministic identity-disjoint `peopleTrain.csv` and `peopleValidation.csv` from `peopleDevTrain.csv`, leaves `peopleDevTest.csv` independent, and generates image-count and pixel-dimension plots from the actual local data.

## Train and evaluate

```powershell
python -m src.train_arcface --data data/lfw/aligned `
  --val-data data/lfw/aligned --epochs 40 --batch-size 128
python -m src.threshold_analysis
python -m src.evaluation
```

The `resnet18_arcface_scratch_v1` embedding network is initialized with `weights=None`; training does not load pretrained face weights or use `peopleDevTest.csv`. ArcFace classifies only identities in `peopleTrain.csv`, while checkpoint selection and threshold selection use identity-disjoint `peopleValidation.csv` data. Training and inference use five-point YuNet alignment, RGB conversion, 112x112 inputs, and the same model-side mapping from `[0, 1]` pixels to `[-1, 1]`.

The trainer uses SGD with momentum and a one-cycle learning-rate schedule. It saves the best model according to validation ROC-AUC and selects the distance threshold from validation pairs only. `models/best_model.pth` contains the state dict and metadata; `models/config.json` keeps the frontend-compatible top-level configuration and a copy of that metadata. Both files include the architecture, embedding size, input size, preprocessing pipeline ID, completed epoch count, best epoch, validation ROC-AUC, threshold, and SHA-256 tensor fingerprint. Evaluation, threshold analysis, and app startup reject legacy or mismatched checkpoints. Training is explicit and does not delete existing model or backup files; gallery entries from an older fingerprint remain hidden until re-enrolled.

Retraining changes the embedding space. Gallery vectors are checked against the exact model fingerprint; old vectors remain stored but are ignored until that identity is re-enrolled from an image. Re-enrollment replaces that identity's stale vectors.

- `models/best_model.pth` and `models/config.json`
- `results/plots/training_loss.png`

Run `python -m src.evaluation` once after training. It first verifies identity-disjoint train/validation/DevTest identities, then evaluates the untouched official DevTest verification pairs using the validation-selected threshold. It reports accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, false-accept/false-reject rates, equal-error rate, unknown count, and confusion matrix. Results go to `results/part_c_metrics.json`; ROC, confusion-matrix, distance-histogram, and PCA embedding plots are regenerated under `results/plots/`.

Threshold analysis evaluates the identity-disjoint `peopleValidation.csv` pairs only, writes accuracy, FAR, FRR, precision, recall, and F1 comparisons to `results/validation_threshold_comparison.csv`, and applies the same validation balanced-accuracy/lower-FAR threshold rule. It never reads DevTest files.

The ArcFace trainer accepts `--lr`, `--margin`, `--min-images`, and `--workers`; `--seed` controls data ordering, initialization, and validation pair sampling. It filters the aligned image folders through `peopleTrain.csv` and reads only `peopleValidation.csv` for model selection and threshold selection.

## Run the application

The API requires the trained checkpoint/configuration and starts with:

```powershell
uvicorn src.app:app --reload
```

Open `http://127.0.0.1:8000` after starting the API; it redirects to the frontend served at `/frontend/`. The API documentation is available at `http://127.0.0.1:8000/docs`. The UI supports image recognition, video processing (FFmpeg with `libx264` required for MP4 output), webcam streaming, enrollment from uploaded images or camera captures, and gallery management. The enrollment guidance shows the actual configured Euclidean-distance threshold; matches at or below it are recognized, and other faces are labeled `Unknown`.

CORS defaults to `http://localhost:8000` and `http://127.0.0.1:8000`. Configure additional exact origins with the comma-separated `IDENTIX_CORS_ORIGINS` environment variable; wildcards are rejected. `DELETE /gallery/stale` removes gallery entries whose model fingerprint is not the active model; stale entries are otherwise hidden from recognition.

Displayed match/unknown scores are distance-derived indicators, not calibrated probabilities.

## Tests

```powershell
python -m unittest discover -s tests -v
```
