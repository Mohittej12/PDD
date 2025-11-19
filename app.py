from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import random
import cv2
import numpy as np
import os
import bcrypt
import mysql.connector
import uuid
import traceback
import hashlib
from werkzeug.utils import secure_filename

# Application constants
IMG_SIZE = (64, 64)
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Canonical class order used across server-side code (frontend should match)
wbc_classes = ["Basophil", "Monocyte", "Eosinophil", "Lymphocyte", "Neutrophil"]

SIZE_THRESHOLDS = {
    "Lymphocyte": (350, 3500),
    "Neutrophil": (500, 5500),
    "Eosinophil": (2800, 4000),
    "Basophil": (2500, 3500),
    "Monocyte": (5000, 10000)
}


def generate_testing_id():
    """Generate an integer testing id suitable for INT DB columns."""
    return random.randint(10000000, 99999999)


def parse_testing_id(value):
    try:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            digits = ''.join(filter(str.isdigit, value))
            if digits:
                return int(digits)
            return generate_testing_id()
        return int(value)
    except Exception:
        return generate_testing_id()


def safe_save_filename(testing_id, filename):
    name = secure_filename(filename)
    return f"{testing_id}_{name}"

# --- Lightweight model endpoints (previously in model_sync.py) ---
from flask import Blueprint
model_bp = Blueprint("model_sync", __name__)


@model_bp.route("/model_info", methods=["GET"])
def model_info():
    # Inform clients that models are now provided by frontend
    return jsonify({
        "message": "No server-side model is hosted. Models are provided by the frontend.",
        "filename": None,
        "hash": None,
        "size_bytes": 0
    })


@model_bp.route("/model.tflite", methods=["GET"])
def download_model():
    return jsonify({"error": "Model endpoints deprecated. Obtain model from frontend."}), 410

# (blueprint will be registered after app creation)

# ---------------------------
app = Flask(__name__)
CORS(app)

# register merged blueprint (app exists now)
app.register_blueprint(model_bp)

# ---------------------------
# Database connection
try:
    db = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="wbc_app"
    )
    cursor = db.cursor(buffered=True)
except Exception as e:
    print("❌ Database connection failed:", e)
    db, cursor = None, None

# ---------------------------
# Note: server no longer loads server-side model files. Frontend holds the
# trained model and must perform classification. The lightweight model
# endpoints above report this state to clients.

# ---------------------------
# parse_testing_id and generate_testing_id moved to wbc_common

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    union = boxA[2]*boxA[3] + boxB[2]*boxB[3] - interArea
    return interArea / union if union != 0 else 0

def non_max_suppression(boxes, scores, iou_thresh=0.10):
    idxs = np.argsort(scores)[::-1]
    keep = []
    while len(idxs) > 0:
        current = idxs[0]
        keep.append(current)
        remaining = []
        for i in idxs[1:]:
            if iou(boxes[current], boxes[i]) <= iou_thresh:
                remaining.append(i)
        idxs = np.array(remaining)
    return keep

def detect_wbc_regions(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_violet = np.array([120, 50, 50])
    upper_violet = np.array([160, 255, 255])
    mask = cv2.inRange(hsv, lower_violet, upper_violet)

    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w*h
        if w < 20 or h < 20 or area < 500:
            continue
        roi = img[y:y+h, x:x+w]
        boxes.append({"bbox": (x, y, w, h), "roi": roi, "area": area})
    raw_boxes = [b["bbox"] for b in boxes]
    scores = [b["area"] for b in boxes]
    keep_idxs = non_max_suppression(raw_boxes, scores)
    kept = [boxes[i] for i in keep_idxs]
    return kept

def classify_wbcs(img):
    """Detect candidate WBC regions and return ROI JPEG bytes and area.

    Classification is performed by the frontend. This function only
    detects ROIs, resizes them to IMG_SIZE and returns JPEG bytes.
    """
    boxes = detect_wbc_regions(img)
    if len(boxes) == 0:
        return [], 0

    rois = []
    for b in boxes:
        roi_resized = cv2.resize(b["roi"], IMG_SIZE)
        # encode each ROI as JPEG bytes to send to frontend for classification
        _, jpeg = cv2.imencode('.jpg', roi_resized)
        rois.append({
            "bbox": b["bbox"],
            "area": b["area"],
            "jpeg_bytes": jpeg.tobytes()
        })
    return rois, len(rois)

# ---------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        raw_id = request.form.get("testing_id")
        testing_id = parse_testing_id(raw_id) if raw_id else generate_testing_id()

        if "images" not in request.files:
            return jsonify({"success": False, "message": "No images provided"}), 400

        files = request.files.getlist("images")
        overall_counts = {cls: 0 for cls in wbc_classes}
        total_wbc = 0

        for file in files:
            # Read image file directly into memory
            file_data = file.read()
            filename = secure_filename(file.filename)
            
            # Convert file data to numpy array for processing
            nparr = np.frombuffer(file_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                continue
                
            rois, total = classify_wbcs(img)

            # Save original image into DB if cursor exists
            if cursor:
                image_id = str(uuid.uuid4())
                cursor.execute("""
                    INSERT INTO image_data (id, testing_id, image_data, filename)
                    VALUES (%s, %s, %s, %s)
                """, (image_id, testing_id, file_data, filename))
                db.commit()

            # Save ROIs as files for frontend classification / debugging
            for i, r in enumerate(rois):
                try:
                    base_name = os.path.splitext(filename)[0]
                    safe_name = safe_save_filename(testing_id, f"{base_name}_roi{i}.jpg")
                    out_path = os.path.join(UPLOAD_DIR, safe_name)
                    with open(out_path, "wb") as outf:
                        outf.write(r["jpeg_bytes"])
                except Exception:
                    pass

            total_wbc += total
            
            # Save image data to database if cursor exists
            if cursor:
                image_id = str(uuid.uuid4())
                cursor.execute("""
                    INSERT INTO image_data (id, testing_id, image_data, filename)
                    VALUES (%s, %s, %s, %s)
                """, (image_id, testing_id, file_data, filename))
                db.commit()

        # Note: server no longer computes class-level counts. Frontend should
        # classify the ROI images and POST final counts to /save_analysis.

        return jsonify({
            "success": True,
            "testing_id": f"TID-{testing_id}",
            "overall_total_wbc": total_wbc,
            "overall_counts": overall_counts
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/save_analysis", methods=["POST"])
def save_analysis():
    try:
        data = request.get_json(silent=True) or request.form.to_dict()
        if not data:
            return jsonify({"message": "No data provided"}), 400

        raw_id = data.get("testing_id")
        testing_id = parse_testing_id(raw_id)

        email = data.get("email", "unknown")

        def to_int(v): 
            try: return int(v)
            except: return 0

        n = to_int(data.get("neutrophils"))
        m = to_int(data.get("monocytes"))
        e = to_int(data.get("eosinophils"))
        b = to_int(data.get("basophils"))
        l = to_int(data.get("lymphocytes"))

        cursor.execute("SELECT testing_id FROM analysis WHERE testing_id=%s", (testing_id,))
        if cursor.fetchone():
            cursor.execute("""
                UPDATE analysis SET neutrophils=%s, monocytes=%s, eosinophils=%s,
                basophils=%s, lymphocytes=%s, timestamp=NOW() WHERE testing_id=%s
            """, (n, m, e, b, l, testing_id))
            msg = "Analysis updated successfully!"
        else:
            cursor.execute("""
                INSERT INTO analysis (testing_id, email, neutrophils, monocytes, eosinophils, basophils, lymphocytes)
                VALUES (%s,%s,%s,%s,%s,%s,%s)
            """, (testing_id, email, n, m, e, b, l))
            msg = "Analysis saved successfully!"

        db.commit()
        return jsonify({"message": msg, "testing_id": f"TID-{testing_id}"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"message": f"Failed to save analysis: {e}"}), 400

# ---------------------------
@app.route("/register", methods=["POST"])
def register():
    try:
        data = request.json
        email = data["email"]
        password = data["password"].encode("utf-8")
    except Exception as e:
        return jsonify({"message":"Invalid request body", "error": str(e)}), 400

    hashed = bcrypt.hashpw(password, bcrypt.gensalt()).decode("utf-8")
    try:
        if not cursor:
            return jsonify({"message":"DB not connected"}), 500
        cursor.execute("INSERT INTO users (email, password) VALUES (%s,%s)", (email, hashed))
        db.commit()
        return jsonify({"message":"User registered successfully!"})
    except Exception as err:
        return jsonify({"message":f"Registration failed: {err}"}), 400

@app.route("/login", methods=["POST"])
def login():
    try:
        data = request.json
        email = data["email"]
        password = data["password"].encode("utf-8")
    except Exception as e:
        return jsonify({"message":"Invalid request body", "error": str(e)}), 400

    try:
        if not cursor:
            return jsonify({"message":"DB not connected"}), 500
        cursor.execute("SELECT password FROM users WHERE email=%s", (email,))
        row = cursor.fetchone()
        if not row:
            return jsonify({"message":"Invalid credentials"}), 401
        stored = row[0]
        stored_bytes = stored if isinstance(stored, bytes) else stored.encode("utf-8")
        if bcrypt.checkpw(password, stored_bytes):
            return jsonify({"message":"Login successful!"})
        else:
            return jsonify({"message":"Invalid credentials"}), 401
    except Exception as e:
        return jsonify({"message":"Login failed", "error": str(e)}), 500

# (model endpoints are provided by the restored model_sync.py blueprint)

# ---------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
