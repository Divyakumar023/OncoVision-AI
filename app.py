from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import base64
from io import BytesIO
from PIL import Image
import os
import matplotlib.cm as cm

app = Flask(__name__, static_folder="templates")
CORS(app)

def dice_coefficient(y_true, y_pred, smooth=1):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) +
        tf.keras.backend.sum(y_pred_f) + smooth
    )

def dice_loss(y_true, y_pred):
    return 1 - dice_coefficient(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = tf.reduce_mean(bce)
    return bce + dice_loss(y_true, y_pred)

def iou_coef(y_true, y_pred, smooth=1):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    union = tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

# Focal loss registered with the exact name keras saved it as
def focal_loss(y_true, y_pred):
    gamma = 2.0
    y_true  = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
    y_pred  = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    num_cls = tf.shape(y_pred)[-1]
    y_oh    = tf.one_hot(y_true, num_cls)
    p_t     = tf.reduce_sum(y_oh * y_pred, axis=-1)
    ce      = -tf.reduce_sum(y_oh * tf.math.log(y_pred), axis=-1)
    return tf.reduce_mean(tf.pow(1.0 - p_t, gamma) * ce)

CLASSIFIER_CUSTOM_OBJ = {'focal_loss': focal_loss}

segmentation_model = None
for seg_model_path in ['best_segmentation_model.h5', 'breast_cancer_seg_model.h5']:
    try:
        segmentation_model = keras.models.load_model(
            seg_model_path,
            custom_objects={'dice_loss': dice_loss,
                            'dice_coefficient': dice_coefficient,
                            'bce_dice_loss': bce_dice_loss,
                            'iou_coef': iou_coef}
        )
        print(f"✓ Segmentation model loaded: {seg_model_path}")
        break
    except Exception as e:
        print(f"Could not load {seg_model_path}: {e}")
        continue

classifier_model = None
for clf_path in ['best_classifier_model.h5']:
    try:
        # Try loading with custom focal loss first (new model)
        classifier_model = keras.models.load_model(
            clf_path, custom_objects=CLASSIFIER_CUSTOM_OBJ
        )
        print(f"✓ Classifier model loaded: {clf_path}")
        break
    except Exception as e1:
        try:
            # Fallback: load without custom objects (old MobileNetV2 model)
            classifier_model = keras.models.load_model(clf_path)
            print(f"✓ Classifier model loaded (no custom objects): {clf_path}")
            break
        except Exception as e2:
            print(f"Could not load classifier {clf_path}: {e2}")

@app.route("/")
def home():
    return send_from_directory("templates", "index.html")

@app.route("/api/health")
def health():
    return jsonify({
        "status": "healthy",
        "segmentation_model": segmentation_model is not None,
        "classification_model": classifier_model is not None
    })

def preprocess_image(image_data, target_size=(256, 256)):
    image_bytes = base64.b64decode(image_data.split(',')[1])
    image = Image.open(BytesIO(image_bytes))
    image = image.convert("L")
    image = image.resize(target_size)
    image_array = np.array(image) / 255.0
    return image_array




RECOMMENDATIONS_DB = {
    "Benign": {
        "type": "Benign",
        "severity": "Low",
        "description": "The detected mass appears benign (non-cancerous). It is likely a cyst, fibroadenoma, or other benign condition.",
        "treatments": [
            {
                "name": "Observation",
                "description": "Regular monitoring to ensure the mass does not change in size or shape.",
                "frequency": "Every 6-12 months",
                "duration": "Ongoing"
            },
            {
                "name": "Biopsy (Optional)",
                "description": "If recommended by a physician for definitive confirmation.",
                "frequency": "Once",
                "duration": "Short procedure"
            }
        ],
        "medications": [
            {
                "name": "Over-the-counter pain relievers",
                "examples": ["Ibuprofen", "Acetaminophen"],
                "purpose": "To manage any discomfort or pain associated with the mass."
            }
        ],
        "lifestyle": [
            "Wear a well-fitting, supportive bra",
            "Avoid excessive caffeine intake, which may worsen breast tenderness",
            "Perform regular breast self-exams"
        ],
        "diet": [
            "Maintain a balanced diet rich in fruits and vegetables",
            "Limit intake of processed foods and high-fat items"
        ],
        "follow_up": "Schedule a routine follow-up ultrasound in 6 months to monitor the mass. Consult your doctor if you notice any changes in size or feel."
    },
    "Malignant": {
        "type": "Malignant",
        "severity": "High",
        "description": "The detected mass shows characteristics of malignancy (cancerous). Immediate medical evaluation is strongly advised.",
        "treatments": [
            {
                "name": "Biopsy",
                "description": "A procedure to remove a small sample of tissue for laboratory testing.",
                "frequency": "Immediate",
                "duration": "Requires scheduled appointment"
            },
            {
                "name": "Oncology Consultation",
                "description": "Discuss treatment options such as surgery, radiation, or chemotherapy.",
                "frequency": "As soon as possible",
                "duration": "Ongoing"
            }
        ],
        "medications": [
            {
                "name": "Condition-specific treatments",
                "examples": ["Chemotherapy", "Hormone therapy", "Targeted therapy"],
                "purpose": "Aimed at treating and managing the specific type of cancer under doctor supervision."
            }
        ],
        "lifestyle": [
            "Seek support from friends, family, or support groups",
            "Focus on stress-reduction techniques (e.g., meditation, yoga)",
            "Ensure adequate rest and sleep"
        ],
        "diet": [
            "Adopt a nutrient-dense diet to support immune health",
            "Stay hydrated",
            "Consult with an oncology dietitian"
        ],
        "follow_up": "Urgent consultation with an oncologist or breast specialist is required to formulate a comprehensive care plan."
    },
    "Normal": {
        "type": "Normal",
        "severity": "None",
        "description": "The ultrasound scan appears normal. No suspicious masses or abnormalities were detected.",
        "treatments": [
            {
                "name": "Routine Screening",
                "description": "Continue with standard preventative screening based on age and family history.",
                "frequency": "Annually or as suggested by doctor",
                "duration": "Ongoing"
            }
        ],
        "medications": [],
        "lifestyle": [
            "Maintain a healthy and active lifestyle",
            "Continue performing monthly breast self-exams",
            "Engage in regular physical exercise"
        ],
        "diet": [
            "Eat a well-rounded diet with antioxidants",
            "Limit alcohol consumption"
        ],
        "follow_up": "No immediate follow-up required. Continue with your regular health check-ups and mammograms as recommended by your healthcare provider."
    }
}

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        image_data = data.get("image")

        if not image_data:
            return jsonify({"error": "No image provided"}), 400

        image = preprocess_image(image_data)
        image_input = image[np.newaxis, ..., np.newaxis]
        image_uint8 = (image * 255).astype(np.uint8)
        image_rgb = cv2.cvtColor(image_uint8, cv2.COLOR_GRAY2BGR)

        results = {}
        predicted_class = None
        confidence = None

        if classifier_model:
            # EfficientNetB3 applies internal normalization — pass raw [0,255] uint8
            # DO NOT apply manual / 127.5 - 1.0 (that's MobileNetV2, not EfficientNet)
            class_img   = cv2.resize(image_rgb, (224, 224))
            class_input = class_img.astype(np.float32)   # [0, 255] range
            class_input = class_input[np.newaxis, ...]
            
            class_pred     = classifier_model.predict(class_input, verbose=0)
            class_names    = ["Benign", "Malignant", "Normal"]
            idx            = np.argmax(class_pred[0])
            predicted_class = class_names[idx]
            confidence      = float(class_pred[0][idx])

            results["classification"] = {
                "predicted_class": predicted_class,
                "confidence": confidence,
                "probabilities": {
                    class_names[i]: float(class_pred[0][i])
                    for i in range(3)
                }
            }
            results["recommendations"] = RECOMMENDATIONS_DB.get(predicted_class, {})



        
        if segmentation_model is not None:
            seg_pred = segmentation_model.predict(image_input, verbose=0)
            seg_mask = seg_pred[0, :, :, 0]
            max_val  = float(seg_mask.max())
            mean_val = float(seg_mask.mean())
            print(f"[SEG] mask min={seg_mask.min():.4f} max={max_val:.4f} mean={mean_val:.4f}")

            # Stricter threshold: use max(0.5, 80th-percentile) so only
            # the high-confidence tumor pixels are highlighted — prevents
            # the entire image from being marked as tumor
            pct80 = float(np.percentile(seg_mask, 80))
            optimal_thresh = float(np.clip(max(pct80, 0.5), 0.5, 0.85))
            raw_thresh = (seg_mask > optimal_thresh).astype(np.uint8) * 255
            print(f"[SEG] pct80={pct80:.4f}  threshold={optimal_thresh:.4f}  positive_px={raw_thresh.sum()//255}")
        else:
            # Fallback: adaptive threshold on ultrasound (darker regions = tissue)
            blurred = cv2.GaussianBlur(image_uint8, (5, 5), 0)
            _, raw_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # ── Post-processing ──────────────────────────────────────────────
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        # 1. Close small holes inside the tumor region
        thresh = cv2.morphologyEx(raw_thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
        # 2. Remove tiny noise specks
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        # 3. Fill internal holes using flood fill
        flood_fill = thresh.copy()
        h, w = thresh.shape
        mask_ff = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(flood_fill, mask_ff, (0, 0), 255)
        flood_fill_inv = cv2.bitwise_not(flood_fill)
        thresh = thresh | flood_fill_inv

        # ── Contour filtering ────────────────────────────────────────────
        all_contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        tumor_area = 0
        tumor_percentage = 0
        overlay_image = image_rgb.copy()
        contours = []

        if len(all_contours) > 0:
            # Sort by area descending
            all_contours = sorted(all_contours, key=cv2.contourArea, reverse=True)
            largest_area = cv2.contourArea(all_contours[0])
            total_area = image_uint8.shape[0] * image_uint8.shape[1]

            # Keep only contours that are at least 25% of the largest one
            # This aggressively removes disconnected spurious blobs and focuses on the main mass
            min_area_threshold = max(largest_area * 0.25, total_area * 0.002)
            contours = [c for c in all_contours if cv2.contourArea(c) >= min_area_threshold]

            # Rebuild a clean binary mask from filtered contours only
            clean_mask = np.zeros_like(thresh)
            cv2.drawContours(clean_mask, contours, -1, 255, thickness=cv2.FILLED)
            thresh = clean_mask

            tumor_area = cv2.contourArea(contours[0])  # largest
            total_tumor_area = sum(cv2.contourArea(c) for c in contours)
            tumor_percentage = (total_tumor_area / total_area) * 100

            # Draw vibrant cyan/magenta semi-transparent fill
            colored_mask = np.zeros_like(image_rgb)
            colored_mask[thresh == 255] = [255, 50, 200]  # Magenta-pink
            overlay_image = cv2.addWeighted(overlay_image, 0.6, colored_mask, 0.4, 0)

            # Draw bright yellow contour outline (2px + 1px glow)
            cv2.drawContours(overlay_image, contours, -1, (0, 255, 255), 3)  # Cyan outline

        # ── Suppress segmentation based on classification result ─────────
        # Normal: definitely no tumor — always clear
        # Benign with low confidence: uncertain, clear to avoid false alarms
        suppress_seg = False
        if predicted_class == "Normal":
            suppress_seg = True
        elif predicted_class == "Benign" and confidence is not None and confidence < 0.65:
            # Low-confidence benign: could be a misclassified normal, don't show tumor
            suppress_seg = True

        if suppress_seg:
            thresh = np.zeros_like(image_uint8)
            overlay_image = image_rgb.copy()
            tumor_area = 0
            tumor_percentage = 0

        _, mask_buffer = cv2.imencode(".png", thresh)
        _, overlay_buffer = cv2.imencode(".png", overlay_image)

        results["segmentation"] = {
            "mask": "data:image/png;base64," +
                    base64.b64encode(mask_buffer).decode(),
            "overlay": "data:image/png;base64," +
                       base64.b64encode(overlay_buffer).decode(),
            "tumor_area_pixels": int(tumor_area),
            "tumor_percentage": float(tumor_percentage)
        }

        return jsonify(results)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5055, debug=True)