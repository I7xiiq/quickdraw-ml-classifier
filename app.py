import base64
import io

from flask import Flask, jsonify, render_template, request
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

app = Flask(__name__)

# Load version-independent linear model weights exported from training
weights = np.load("model_weights.npz")
COEF = weights["coef"]
INTERCEPT = weights["intercept"]

# Load class labels from the 1000-samples-per-class dataset archive
data = np.load("quickdraw_1000.npz", allow_pickle=True)
for key in ["categories", "classes", "class_names", "label_names"]:
  if key in data:
    categories = data[key]
    break
else:
  raise KeyError(f"Keys found in npz: {list(data.keys())}")


def predict_proba_linear(features):
  # Compute linear scores and OvR logistic probabilities across all classes
  scores = features @ COEF.T + INTERCEPT
  probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -50, 50)))
  probs = probs / probs.sum(axis=1, keepdims=True)
  return probs[0]


def preprocess_canvas_image(data_url):
  # Decode base64 PNG data URL sent from the HTML5 canvas
  _, encoded = data_url.split(",", 1)
  img = Image.open(io.BytesIO(base64.b64decode(encoded)))

  # Convert to grayscale and invert colors to match Quick, Draw! bitmaps
  if img.mode == "RGBA":
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bg.paste(img, mask=img.split()[3])
    img = bg.convert("L")
  else:
    img = img.convert("L")
  img = ImageOps.invert(img)

  # Crop to drawing bounding box and center inside a padded square
  bbox = img.getbbox()
  if bbox:
    img = img.crop(bbox)
    max_side = max(img.size) + 40
    square = Image.new("L", (max_side, max_side), 0)
    offset = ((max_side - img.size[0]) // 2, (max_side - img.size[1]) // 2)
    square.paste(img, offset)
    img = square

  # Resize to 28x28 and normalize pixel intensities to [0.0, 1.0]
  img_28 = img.resize((28, 28), Image.Resampling.LANCZOS)
  img_arr = np.array(img_28, dtype=np.float32) / 255.0

  # Build an enlarged 112x112 nearest-neighbor preview for the frontend
  buf = io.BytesIO()
  img_28.resize((112, 112), Image.Resampling.NEAREST).save(buf, format="PNG")
  preview_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

  return img_arr, preview_b64


@app.route("/")
def index():
  # Render the main sketch recognition interface
  return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
  # Extract HOG features from the sketch and return Top-5 predictions
  req = request.get_json()
  img_arr, preview_b64 = preprocess_canvas_image(req["image"])

  features = hog(
      img_arr, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2)
  ).reshape(1, -1)

  probs = predict_proba_linear(features)
  top5_idx = np.argsort(probs)[::-1][:5]

  predictions = [
      {"label": str(categories[i]), "prob": round(float(probs[i]) * 100, 1)}
      for i in top5_idx
  ]
  return jsonify({"predictions": predictions, "preview": preview_b64})


if __name__ == "__main__":
  # Start local Flask development server
  app.run(debug=True)