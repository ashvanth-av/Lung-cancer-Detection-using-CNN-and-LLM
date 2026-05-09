"""
Flask API Routes v2
Passes PreprocessedSample (nodule_candidates, hu_stats) through prediction + SHAP pipeline.
"""

import os, io, base64, numpy as np, cv2
from flask import Blueprint, request, jsonify
from PIL import Image
import torch

api = Blueprint("api", __name__, url_prefix="/api")

predictor        = None
explainer        = None
report_generator = None
preprocessor     = None


def init_services(pred, exp, rep, prep):
    global predictor, explainer, report_generator, preprocessor
    predictor        = pred
    explainer        = exp
    report_generator = rep
    preprocessor     = prep


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_raw_image(file_storage):
    """
    Returns (pixel_array, is_dicom, slope, intercept, dicom_metadata).
    Handles DICOM, PNG, JPG, NumPy.
    """
    fname = file_storage.filename.lower()
    if fname.endswith(".dcm"):
        from preprocessing.ct_preprocessor import DICOMLoader
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".dcm", delete=False) as tmp:
            file_storage.save(tmp.name)
            pixels, slope, intercept, _, meta = DICOMLoader.load(tmp.name)
        os.unlink(tmp.name)
        return pixels, True, slope, intercept, meta
    elif fname.endswith(".npy"):
        data = np.load(io.BytesIO(file_storage.read()))
        return data.astype(np.float32), False, 1.0, 0.0, {}
    else:
        bts = file_storage.read()
        arr = np.frombuffer(bts, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.array(Image.open(io.BytesIO(bts)).convert("L"))
        return img.astype(np.float32), False, 1.0, 0.0, {}


def sample_to_vis_b64(vis_img: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode("utf-8")


# ── Health ─────────────────────────────────────────────────────────────────────
@api.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": "EfficientNet-B4 + SE-Attention + TTA",
        "device": predictor.device if predictor else "not_loaded",
        "shap": "GradCAM++ + SHAP GradientExplainer",
        "llm": "Claude (Anthropic)",
        "services": {
            "predictor":        predictor is not None,
            "explainer":        explainer is not None,
            "report_generator": report_generator is not None,
        },
    })


# ── Predict ────────────────────────────────────────────────────────────────────
@api.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        raw, is_dicom, slope, intercept, dicom_meta = load_raw_image(request.files["file"])
        sample = preprocessor.preprocess(raw, is_dicom, slope, intercept)
        result = predictor.predict(sample.tensor, sample.nodule_candidates, sample.hu_stats)
        result["dicom_metadata"] = dicom_meta
        return jsonify({
            "success": True,
            "prediction": result,
            "nodule_candidates": sample.nodule_candidates,
            "hu_stats": sample.hu_stats,
            "preprocessed_image_b64": sample_to_vis_b64(sample.vis_image),
            "patient_context": {
                "age":             request.form.get("patient_age", "N/A"),
                "sex":             request.form.get("patient_sex", "N/A"),
                "smoking_history": request.form.get("smoking_history", "Not specified"),
                "symptoms":        request.form.get("symptoms", "Not reported"),
            },
        })
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


# ── SHAP ───────────────────────────────────────────────────────────────────────
@api.route("/shap", methods=["POST"])
def shap_explain():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        raw, is_dicom, slope, intercept, _ = load_raw_image(request.files["file"])
        sample = preprocessor.preprocess(raw, is_dicom, slope, intercept)
        pred_result = predictor.predict(sample.tensor, sample.nodule_candidates, sample.hu_stats)
        shap_result = explainer.generate_full_explanation(
            sample.tensor, sample.vis_image, pred_result, sample.nodule_candidates
        )
        return jsonify({
            "success": True,
            "prediction": pred_result,
            "shap": shap_result,
            "nodule_candidates": sample.nodule_candidates,
        })
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


# ── Report ─────────────────────────────────────────────────────────────────────
@api.route("/report", methods=["POST"])
def generate_report():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400
    report = report_generator.generate_report(
        data.get("prediction", {}),
        data.get("shap_info", {}),
        data.get("patient_context", {}),
    )
    return jsonify({"success": True, "report": report})


# ── Chat ───────────────────────────────────────────────────────────────────────
@api.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400
    response = report_generator.generate_chat_response(
        data.get("message", ""),
        data.get("prediction", {}),
        data.get("shap_info", {}),
        data.get("history", []),
        data.get("patient_context", {}),
        data.get("report", ""),
    )
    return jsonify({"success": True, "response": response})


# ── Full analysis (single call) ────────────────────────────────────────────────
@api.route("/analyze", methods=["POST"])
def full_analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        raw, is_dicom, slope, intercept, dicom_meta = load_raw_image(request.files["file"])
        patient_context = {
            "age":             request.form.get("patient_age", "N/A"),
            "sex":             request.form.get("patient_sex", "N/A"),
            "smoking_history": request.form.get("smoking_history", "Not specified"),
            "symptoms":        request.form.get("symptoms", "Not reported"),
            "prior_imaging":   request.form.get("prior_imaging", "None provided"),
        }

        # Preprocessing
        sample = preprocessor.preprocess(
            raw, is_dicom, slope, intercept, metadata=dicom_meta
        )

        # Prediction (with nodule features from preprocessing)
        pred_result = predictor.predict(
            sample.tensor, sample.nodule_candidates, sample.hu_stats
        )
        pred_result["dicom_metadata"] = dicom_meta

        # SHAP + GradCAM++
        shap_result = explainer.generate_full_explanation(
            sample.tensor, sample.vis_image, pred_result, sample.nodule_candidates
        )

        # LLM clinical report
        report = report_generator.generate_report(pred_result, shap_result, patient_context)

        return jsonify({
            "success": True,
            "prediction":            pred_result,
            "shap":                  shap_result,
            "report":                report,
            "nodule_candidates":     sample.nodule_candidates,
            "hu_stats":              sample.hu_stats,
            "preprocessed_image_b64": sample_to_vis_b64(sample.vis_image),
            "patient_context":       patient_context,
        })

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500
