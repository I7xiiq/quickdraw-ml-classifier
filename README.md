<div align="center">

# 🎨 Quick, Draw! — 345-Class Doodle Classifier

**Can a classical Machine Learning model recognize 345 hand-drawn doodles from 28×28 pixels?**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=black)
![Status](https://img.shields.io/badge/Status-In%20Progress-00C853?style=for-the-badge)

</div>

---

## 💡 Project Overview
This project builds an end-to-end **Machine Learning & Computer Vision** pipeline to classify **345 doodle categories** from Google's [Quick, Draw! Dataset](https://quickdraw.withgoogle.com/data).

Instead of jumping straight into heavy Deep Learning, this repository follows a disciplined, step-by-step approach: **establishing a fast classical ML baseline first**, then systematically measuring how **Feature Engineering (HOG, PCA)** and **Neural Networks (CNN)** improve accuracy.

---

## 📊 Dataset at a Glance

| Property | Value |
| :--- | :--- |
| **Total Images** | `79,350` grayscale doodles |
| **Categories** | `345` classes (`230` samples/class — 100% balanced) |
| **Resolution** | `28 × 28` pixels (`784` flattened features) |
| **Train / Test Split** | `63,480` Train (80%) / `15,870` Test (20%) — *Stratified* |
| **Pixel Range** | Normalized `[0.0, 1.0]` (`float32`) |

---

## ⚙️ Pipeline Architecture

```text
[Raw .npy Data (345 classes)]
            │
            ▼
[1. Data Acquisition]  ──► Compressed balanced subset (quickdraw_230.npz)
            │
            ▼
[2. Exploratory EDA]   ──► Sparsity check, class balance, average doodle images
            │
            ▼
[3. Preprocessing]     ──► float32 normalization [0, 1] + Stratified 80/20 split
            │
            ▼
[4. Baseline Model]    ──► SGDClassifier on raw pixels (Benchmark)
            │
            ▼
[5. Feature & Model Lab] ─► HOG (Edges) + PCA (Compression) ──► CNN (GPU)
