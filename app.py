import base64, io
import numpy as np
from flask import Flask, request, jsonify, render_template
from PIL import Image, ImageOps
from skimage.feature import hog

app = Flask(__name__)

# تحميل أوزان الموديل (شغّال على أي إصدار)
weights = np.load("model_weights.npz")
COEF = weights["coef"]
INTERCEPT = weights["intercept"]

# قراءة أسماء الفئات من quickdraw_230.npz
data = np.load("quickdraw_230.npz", allow_pickle=True)
for key in ["categories", "classes", "class_names", "label_names"]:
    if key in data:
        categories = data[key]
        break
else:
    raise KeyError(f"Keys found in npz: {list(data.keys())}")

def predict_proba_linear(features):
    scores = features @ COEF.T + INTERCEPT
    # OvR Logistic Regression probabilities
    probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -50, 50)))
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs[0]

def preprocess_canvas_image(data_url):
    header, encoded = data_url.split(",", 1)
    img = Image.open(io.BytesIO(base64.b64decode(encoded)))

    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert("L")
    else:
        img = img.convert("L")
    img = ImageOps.invert(img)

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
        max_side = max(img.size) + 40
        square = Image.new("L", (max_side, max_side), 0)
        offset = ((max_side - img.size[0]) // 2, (max_side - img.size[1]) // 2)
        square.paste(img, offset)
        img = square

    img_28 = img.resize((28, 28), Image.Resampling.LANCZOS)
    img_arr = np.array(img_28, dtype=np.float32) / 255.0

    buf = io.BytesIO()
    img_28.resize((112, 112), Image.Resampling.NEAREST).save(buf, format="PNG")
    preview_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    return img_arr, preview_b64

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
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
    app.run(debug=True)