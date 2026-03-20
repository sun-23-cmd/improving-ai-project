"""
AI Image Detector - Flask Backend
Uses HuggingFace pretrained AI image detector (EfficientNet-B4)
Falls back to heuristics if model unavailable.

Usage:
    python app.py
    Open http://localhost:5000
"""

import os
import io
import base64
import json
import numpy as np
from flask import Flask, request, jsonify, render_template
from PIL import Image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp'}
os.makedirs("data", exist_ok=True)

DATA_FILE = os.path.join("data", "training_data.json")
RESAMPLE  = Image.Resampling.LANCZOS

# ── Load pretrained HuggingFace model ─────────────────────────────────────────
hf_pipeline = None

def load_hf_model():
    global hf_pipeline
    try:
        from transformers import pipeline
        print("Loading pretrained AI image detector from HuggingFace...")
        hf_pipeline = pipeline(
            "image-classification",
            model="Organika/sdxl-detector",
            device=-1  # CPU
        )
        print("Pretrained model loaded successfully!")
    except Exception as e:
        print(f"Could not load HuggingFace model: {e}")
        print("Falling back to heuristics.")

load_hf_model()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ── HuggingFace Classifier ────────────────────────────────────────────────────

def hf_classify(img):
    try:
        results = hf_pipeline(img.convert("RGB"))  # type: ignore
        # results is a list like [{'label': 'artificial', 'score': 0.97}, ...]
        ai_score = 0.0
        for r in results:
            lbl = r['label'].lower()
            if any(x in lbl for x in ['artificial', 'fake', 'ai', 'generated', 'sdxl']):
                ai_score = float(r['score'])
                break
            elif any(x in lbl for x in ['real', 'human', 'authentic', 'natural']):
                ai_score = 1.0 - float(r['score'])
                break

        conf  = max(10, min(99, int(abs(ai_score - 0.5) * 2 * 100)))
        label = "AI Generated" if ai_score >= 0.5 else "Real / Authentic"
        return {
            "label":          label,
            "confidence":     conf,
            "ai_probability": round(ai_score * 100, 1),
            "signals":        [("AI" if ai_score >= 0.5 else "REAL",
                                f"Pretrained detector — {conf}% confident")],
            "method":         "pretrained"
        }
    except Exception as e:
        print(f"HF classify error: {e}")
        return heuristic_classify(extract_features(img))


# ── Feature Extraction ────────────────────────────────────────────────────────

def extract_features(img):
    img_rgb = img.convert("RGB")
    arr     = np.array(img_rgb, dtype=np.float32)
    features = {}

    for i, ch in enumerate(['r', 'g', 'b']):
        channel = arr[:, :, i]
        features[f'{ch}_mean']  = float(channel.mean())
        features[f'{ch}_std']   = float(channel.std())
        features[f'{ch}_range'] = float(channel.max() - channel.min())

    gray = np.array(img_rgb.convert("L"), dtype=np.float32)
    lap  = _laplacian(gray)
    features['laplacian_var']      = float(np.var(lap))
    features['laplacian_mean_abs'] = float(np.mean(np.abs(lap)))
    features['entropy']            = float(_image_entropy(gray))
    features['color_smoothness']   = float(_color_smoothness(arr))

    edges = _sobel(gray)
    features['edge_density'] = float(np.mean(edges > 30))
    features['edge_mean']    = float(np.mean(edges))

    try:
        hsv = np.array(img_rgb.convert("HSV"), dtype=np.float32)
        features['sat_mean'] = float(hsv[:, :, 1].mean())
        features['sat_std']  = float(hsv[:, :, 1].std())
    except Exception:
        features['sat_mean'] = 128.0
        features['sat_std']  = 50.0

    features['block_artifact']    = float(_block_artifact_score(gray))
    features['chroma_aberration'] = float(_chroma_aberration(arr))

    w, h = img.size
    features['width']      = float(w)
    features['height']     = float(h)
    features['aspect']     = float(w / max(h, 1))
    features['megapixels'] = float(w * h / 1e6)

    return features


def features_to_vector(features):
    return np.array([features[k] for k in sorted(features.keys())], dtype=np.float32)


def _laplacian(gray):
    kernel = np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=np.float32)
    out    = np.zeros_like(gray)
    padded = np.pad(gray, 1, mode='reflect')
    for di in range(3):
        for dj in range(3):
            if kernel[di, dj] != 0:
                out += kernel[di, dj] * padded[di:di+gray.shape[0], dj:dj+gray.shape[1]]
    return out

def _sobel(gray):
    p = np.pad(gray, 1, mode='reflect')
    gx = (-p[:-2,:-2]-2*p[1:-1,:-2]-p[2:,:-2]+p[:-2,2:]+2*p[1:-1,2:]+p[2:,2:])
    gy = (-p[:-2,:-2]-2*p[:-2,1:-1]-p[:-2,2:]+p[2:,:-2]+2*p[2:,1:-1]+p[2:,2:])
    return np.sqrt(gx**2 + gy**2)

def _image_entropy(gray):
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0,256))
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))

def _color_smoothness(arr):
    dy = np.abs(arr[1:,:,:] - arr[:-1,:,:]).mean()
    dx = np.abs(arr[:,1:,:] - arr[:,:-1,:]).mean()
    return float((dx + dy) / 2)

def _block_artifact_score(gray):
    h, w = gray.shape
    score, count = 0.0, 0
    for i in range(8, h, 8):
        score += float(np.abs(gray[i,:w//8*8] - gray[i-1,:w//8*8]).mean()); count += 1
    for j in range(8, w, 8):
        score += float(np.abs(gray[:h//8*8,j] - gray[:h//8*8,j-1]).mean()); count += 1
    return score / max(count, 1)

def _chroma_aberration(arr):
    return float(np.abs(arr[:,:,0] - arr[:,:,2]).std())


# ── Heuristic Classifier ──────────────────────────────────────────────────────

def heuristic_classify(features):
    ai_score = 0.0
    signals  = []

    lap = features['laplacian_var']
    if lap < 80:     ai_score += 0.20; signals.append(("AI",   f"Very low noise ({lap:.1f})"))
    elif lap < 300:  ai_score += 0.08; signals.append(("AI",   f"Below-average noise ({lap:.1f})"))
    elif lap > 2000: ai_score -= 0.10; signals.append(("REAL", f"High noise ({lap:.1f})"))

    sm = features['color_smoothness']
    if sm < 4.0:   ai_score += 0.18; signals.append(("AI",   f"Very smooth colors ({sm:.2f})"))
    elif sm < 7.0: ai_score += 0.08; signals.append(("AI",   f"Smooth gradients ({sm:.2f})"))
    elif sm > 15:  ai_score -= 0.08; signals.append(("REAL", f"High color variance ({sm:.2f})"))

    sat, ss = features['sat_mean'], features['sat_std']
    if sat > 180 and ss < 40: ai_score += 0.12; signals.append(("AI",   f"Uniform high saturation ({sat:.1f})"))
    elif sat < 60:             ai_score -= 0.05; signals.append(("REAL", f"Low saturation ({sat:.1f})"))

    ent = features['entropy']
    if ent > 7.6:   ai_score -= 0.10; signals.append(("REAL", f"High entropy ({ent:.2f})"))
    elif ent < 6.5: ai_score += 0.12; signals.append(("AI",   f"Low entropy ({ent:.2f})"))

    ed = features['edge_density']
    if ed < 0.03:   ai_score += 0.10; signals.append(("AI",   f"Very few edges ({ed*100:.1f}%)"))
    elif ed > 0.20: ai_score -= 0.08; signals.append(("REAL", f"Dense edges ({ed*100:.1f}%)"))

    bl = features['block_artifact']
    if bl > 5.0:  ai_score -= 0.08; signals.append(("REAL", f"JPEG artefacts ({bl:.2f})"))
    elif bl < 1.0:ai_score += 0.06; signals.append(("AI",   f"No compression artefacts ({bl:.2f})"))

    ch = features['chroma_aberration']
    if ch > 30:  ai_score -= 0.07; signals.append(("REAL", f"Chromatic aberration ({ch:.1f})"))
    elif ch < 8: ai_score += 0.07; signals.append(("AI",   f"No chromatic aberration ({ch:.1f})"))

    w, h = features['width'], features['height']
    if int(w) in {512,768,1024,1152,1216,1344,1536} and int(h) in {512,768,1024,1152,1216,1344,1536}:
        ai_score += 0.08; signals.append(("AI", f"Resolution {int(w)}x{int(h)} matches AI sizes"))

    ai_score   = max(0.0, min(1.0, 0.5 + ai_score))
    confidence = max(10, min(99, int(round(abs(ai_score - 0.5) * 2 * 100))))
    label      = "AI Generated" if ai_score >= 0.5 else "Real / Authentic"

    return {"label": label, "confidence": confidence,
            "ai_probability": round(ai_score * 100, 1),
            "signals": signals, "method": "heuristic"}


# ── Feedback helpers ──────────────────────────────────────────────────────────

def _load_data():
    if not os.path.exists(DATA_FILE):
        return []
    with open(DATA_FILE) as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("feedback_samples", [])

def _training_count():
    return len(_load_data())

def save_training_sample(features, label):
    data = _load_data()
    data.append({"features": features, "label": label})
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if not file.filename or not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    try:
        img = Image.open(io.BytesIO(file.read()))
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024), RESAMPLE)

        features = extract_features(img)
        result   = hf_classify(img) if hf_pipeline is not None else heuristic_classify(features)

        result["features"]       = {k: round(v, 4) if isinstance(v, float) else v
                                    for k, v in features.items()}
        result["training_count"] = _training_count()
        result["model_active"]   = hf_pipeline is not None

        preview = img.copy()
        preview.thumbnail((400, 400), RESAMPLE)
        buf = io.BytesIO()
        preview.save(buf, format="JPEG", quality=85)
        result["preview"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


@app.route("/feedback", methods=["POST"])
def feedback():
    body = request.get_json()
    if not body or "features" not in body or "correct_label" not in body:
        return jsonify({"error": "Missing fields"}), 400
    label = body["correct_label"]
    if label not in ("AI Generated", "Real / Authentic"):
        return jsonify({"error": "Invalid label"}), 400
    save_training_sample(body["features"], label)
    return jsonify({"saved": True, "total": _training_count()})


@app.route("/retrain", methods=["POST"])
def retrain_route():
    return jsonify({"success": False,
                    "message": "Using pretrained HuggingFace model. No retraining needed.",
                    "training_count": _training_count()})


@app.route("/stats")
def stats():
    model_name = "Pretrained (HuggingFace)" if hf_pipeline else "Heuristic"
    return jsonify({"training_count": _training_count(),
                    "model_active":   hf_pipeline is not None,
                    "model_name":     model_name})


if __name__ == "__main__":
    print(f"\n🔍 AI Image Detector running at http://localhost:5000")
    print(f"   Model: {'Pretrained HuggingFace detector' if hf_pipeline else 'Heuristic'}\n")
    app.run(debug=True, host="0.0.0.0", port=5000)