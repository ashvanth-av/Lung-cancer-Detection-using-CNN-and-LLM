"""
Lung Cancer Detection – Clinical Decision Support
Flask Backend Entry Point v2
"""

import os, sys, torch
from flask import Flask, send_from_directory
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(__file__))

from config import config
from models.efficientnet_model import LungCancerPredictor
from preprocessing.ct_preprocessor import CTPreprocessorV2
from explainability.shap_explainer import SHAPExplainer
from clinical.llm_report_generator import ClinicalReportGenerator
from routes.api_routes import api, init_services


def create_app() -> Flask:
    app = Flask(__name__, static_folder="../frontend/build", static_url_path="/")
    app.config.from_object(config)

    CORS(app, origins=[config.FRONTEND_URL, "http://localhost:3000",
                       "http://localhost:5173", "http://127.0.0.1:3000"])

    os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[App] Device: {device}")

    # ── Services ───────────────────────────────────────────────────────────────
    preprocessor = CTPreprocessorV2(image_size=config.IMAGE_SIZE)

    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    predictor = LungCancerPredictor(model_path=config.MODEL_PATH, device=device, use_tta=True)

    explainer = SHAPExplainer(model=predictor.model, device=device)
    try:
        bg = torch.randn(10, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
        explainer.build_explainer(bg)
    except Exception as e:
        print(f"[App] SHAP background init: {e}")

    report_generator = ClinicalReportGenerator(api_key=config.ANTHROPIC_API_KEY)

    init_services(predictor, explainer, report_generator, preprocessor)

    app.register_blueprint(api)

    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def serve_react(path):
        build_dir = os.path.join(os.path.dirname(__file__), "../frontend/build")
        if path and os.path.exists(os.path.join(build_dir, path)):
            return send_from_directory(build_dir, path)
        if os.path.exists(os.path.join(build_dir, "index.html")):
            return send_from_directory(build_dir, "index.html")
        return {"message": "LungAI Detect API v2", "status": "running"}, 200

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
