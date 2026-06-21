# GeoVision AI

**GeoVision AI: Explainable Deep Learning Framework for Pan-India Land Use and Land Cover Classification**

This project is a React + FastAPI research dashboard for a custom Pan-India LULC dataset generated from Sentinel-2 RGB image chips and ESA WorldCover labels.

## Dataset

The dashboard uses an ImageFolder dataset:

```text
Indian_LULC_Dataset/
├── Builtup/
├── Cropland/
├── Forest/
├── Water/
├── Bareland/
└── Wetland_Grassland/
```

Current verified dataset:

- 6000 total images
- 1000 images per class
- 224 x 224 RGB PNG chips
- 80/20 train-test split in training modules

The project includes `data/Indian_LULC_Dataset` as a symlink to the existing dataset in the repository root, so the images are not duplicated.

## Classes

| Label | Class |
|---:|---|
| 0 | Builtup |
| 1 | Cropland |
| 2 | Forest |
| 3 | Water |
| 4 | Bareland |
| 5 | Wetland_Grassland |

## Backend

```bash
cd GeoVision_AI/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Endpoints:

- `GET /dataset/summary`
- `GET /dataset/validate`
- `POST /train/random-forest`
- `POST /train/resnet18`
- `POST /train/resnet50`
- `POST /train/efficientnet`
- `GET /metrics`
- `POST /predict`
- `POST /gradcam`
- `POST /explain`
- `POST /scenario-simulation`

Training does not run automatically. Use the dashboard buttons or call the training endpoints manually.

## Frontend

```bash
cd GeoVision_AI/frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

The Vite dev server proxies `/api` requests to `http://localhost:8000`.

## Primary Model Workflow

The dashboard is now prepared around the supplied **EfficientNet-B0** checkpoint as the primary classifier.

The dashboard can be opened before the model file is available:

- Dataset Explorer works from the existing ImageFolder dataset.
- Grad-CAM returns fallback saliency until a CNN checkpoint is supplied.
- Prediction returns a fallback visual heuristic until the checkpoint is supplied.
- Ollama explanations work from prediction payloads and fall back to rule-based text if Ollama is unavailable.
- Segmentation is shown as a future U-Net extension because masks are not available.
- Scenario simulation works without a trained model.

The supplied model file `/Users/rohitharsha/Downloads/best_model.pth` has been copied here:

```text
GeoVision_AI/backend/models/efficientnet.pt
```

Validated held-out metrics:

- Accuracy: 94.92%
- Weighted F1-score: 94.92%
- Evaluation split: stratified 20% test split
- Note: the checkpoint was trained with alphabetical ImageFolder output order, so the backend remaps outputs to the project class order.

Supported checkpoint formats:

- `{"state_dict": ...}`
- `{"model_state_dict": ...}`
- raw PyTorch state dict

Expected architecture:

- EfficientNet-B0
- ImageNet-pretrained backbone is fine
- final classifier changed to 6 classes
- class order: `Builtup`, `Cropland`, `Forest`, `Water`, `Bareland`, `Wetland_Grassland`

Local training is still available through:

- `POST /train/resnet18`

Metrics are written to:

- `results/metrics.json`
- `results/model_comparison.csv`

The U-Net segmentation page remains an extension placeholder because the current dataset has class labels but no pixel-level segmentation masks.

## Prediction and Explainability

Prediction accepts an uploaded satellite image chip and returns:

- predicted class
- confidence score
- top-3 predictions

Grad-CAM currently provides a safe saliency fallback before trained CNN checkpoints exist. Once checkpoints are available, this module can be extended to compute true model-layer Grad-CAM overlays.

The AI explanation endpoint tries local Ollama at `http://localhost:11434`. If Ollama is unavailable, it returns a rule-based explanation.

## Scenario Simulation

The simulation page provides a scenario-based land-cover transition visualization using:

- urban growth percentage
- vegetation reduction percentage

This is a scenario-based simulation, not an actual future prediction.

## Metrics

- Accuracy = Correct Predictions / Total Predictions
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1-score = 2 x Precision x Recall / (Precision + Recall)
- IoU = Intersection / Union
- Dice Score = 2 x Intersection / Total Pixels

## Limitations and Future Work

- Do not treat untrained fallback predictions as research results.
- Training metrics are generated only after the training endpoints are executed.
- True segmentation requires pixel-level image-mask pairs.
- Scenario simulation is illustrative and not a physical land-change forecast.
- Grad-CAM should be upgraded to true CNN layer activation maps after training final checkpoints.

## Research Contribution

1. Creation of a Pan-India LULC dataset using Sentinel-2 and ESA WorldCover labels.
2. Comparison of traditional ML and deep CNN models.
3. Explainable AI using Grad-CAM-style visual interpretation.
4. User-friendly AI explanations using local Ollama with fallback text.
5. Dashboard-based visualization of dataset and validation metrics.
6. Scenario-based land-cover transition simulation.
