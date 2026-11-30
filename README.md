# 🎨 Quick, Draw! Sketch Classifier

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-SGDClassifier-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-I7xiiq%2Fquickdraw--ml--classifier-6366F1?style=for-the-badge&logo=github&logoColor=white)](https://github.com/I7xiiq/quickdraw-ml-classifier)

**Real-time hand-drawn sketch recognition across 345 Quick, Draw! categories**, powered by **HOG (Histogram of Oriented Gradients)** feature extraction, a **Stochastic Gradient Descent (`SGDClassifier`)** model, and an interactive **Flask + HTML5 Canvas** web application.

**Created by:** **AHMED MAGD**

---

## ✨ Key Features

- **345-Class Sketch Recognition:** Predicts real-time probabilities across 345 categories from the Quick, Draw! dataset (`quickdraw_230.npz`).
- **Shape-Aware Feature Engineering:** Extracts edge and gradient orientations via **HOG** instead of relying purely on raw pixel positions.
- **Live Canvas-to-28×28 Preprocessing:** Automatically inverts colors, crops the drawing bounding box, centers it on a square canvas, resizes to `28×28`, and displays a live preview of what the model sees.
- **Version-Independent Weight Export (`model_weights.npz`):** Exports `coef_` and `intercept_` into pure NumPy arrays so inference runs cleanly across Python / `scikit-learn` versions without pickle compatibility errors.
- **Modern Interactive Web UI:** Dark glassmorphism interface supporting mouse and touch drawing, adjustable brush size, **Undo**, **Clear**, and **Top-5** probability bars.

---

## 🧠 System Architecture & Pipeline

```text
[HTML5 Canvas Sketch]
        │
        ▼ (Base64 PNG via POST /predict)
[Image Preprocessing: Grayscale → Invert → Crop BBox → Center → 28×28]
        │
        ▼
[HOG Feature Extraction: 9 orientations, (7,7) cells, (2,2) block]
        │
        ▼
[Linear Inference: scores = features @ COEF.T + INTERCEPT → Top-5 Probabilities]
        │
        ▼
[Flask JSON Response → Live Top-5 Bars + 28×28 Preview]
