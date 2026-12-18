# Quick, Draw! Sketch Classifier

<p align="center">
  <img src="https://skillicons.dev/icons?i=py,sklearn,flask,html,css,js,git,github,vscode&theme=dark" alt="Tech Stack" />
</p>

Real-time hand-drawn sketch recognition across **345 Quick, Draw! categories**, powered by **HOG (Histogram of Oriented Gradients)** feature extraction, a **Stochastic Gradient Descent (`SGDClassifier`)** model trained on **345,000 sketches**, and an interactive **Flask + HTML5 Canvas** web application.

**Created by:** **AHMED MAGD**

---

## Key Features

- **345-Class Sketch Recognition:** Predicts real-time probabilities across 345 categories from the Google Quick, Draw! dataset.
- **Large-Scale Training Data:** Trained on **1,000 samples per class (345,000 images)** with a stratified 80/20 split (276,000 train / 69,000 test).
- **Shape-Aware Feature Engineering:** Extracts edge and gradient orientations via **HOG** (784 raw pixels → 324 features) instead of relying purely on raw pixel positions.
- **Live Canvas-to-28×28 Preprocessing:** Automatically inverts colors, crops the drawing bounding box, centers it on a padded square canvas, resizes to `28×28`, and renders a live preview of what the model sees.
- **Version-Independent Weight Export (`model_weights.npz`):** Exports `coef_` and `intercept_` into pure NumPy arrays so inference runs across Python and `scikit-learn` versions without pickle compatibility errors.
- **Interactive Web UI:** Dark glassmorphism interface supporting mouse and touch drawing, adjustable brush size, **Undo**, **Clear**, and **Top-5** probability bars.

---

## System Architecture & Pipeline

```text
[HTML5 Canvas Sketch]
        │
        ▼ (Base64 PNG via POST /predict)
[Image Preprocessing: Grayscale → Invert → Crop BBox → Center → 28×28]
        │
        ▼
[HOG Feature Extraction: 9 orientations, (7,7) cells, (2,2) block → 324 features]
        │
        ▼
[Linear Inference: scores = features @ COEF.T + INTERCEPT → Top-5 Probabilities]
        │
        ▼
[Flask JSON Response → Live Top-5 Bars + 28×28 Preview]
```

---

## Model Benchmarks

Evaluated on a held-out test set of **69,000 sketches**.

| Model | Features | Top-1 Accuracy | Top-5 Accuracy |
| :--- | :---: | :---: | :---: |
| Baseline (Raw Pixels + SGD) | 784 | 16.55% | 34.83% |
| **HOG + SGD (Log Loss)** | **324** | **34.04%** | **59.45%** |
| HOG + Linear SVM (Hinge) | 324 | 27.28% | 45.09% |

> **Note:** HOG features double the Top-1 accuracy of the raw-pixel baseline while using fewer than half the features. Easiest classes include `triangle`, `envelope`, `crown`, and `headphones` (80%+ accuracy), while visually ambiguous classes such as `dragon`, `garden hose`, and `pool` remain the hardest for a linear model.

---

## Project Structure

```text
quickdraw-ml-classifier/
├── app.py                        # Flask backend & NumPy inference engine
├── ML_PROJECT_FINAL_v2.ipynb     # Data download, EDA, HOG extraction, training & evaluation notebook
├── model_weights.npz             # Exported linear weights (coef & intercept)
├── quickdraw_1000.npz            # Compressed dataset (1,000 samples/class) & category names
├── quickdraw_best_model.pkl      # Serialized Scikit-Learn SGDClassifier model
├── templates/
│   └── index.html                # Interactive HTML5 Canvas frontend
└── README.md                     # Project documentation
```

---

## Local Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/I7xiiq/quickdraw-ml-classifier.git
   cd quickdraw-ml-classifier
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install flask numpy pillow scikit-image scikit-learn
   ```

4. **Run the Flask application:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser and start drawing.
