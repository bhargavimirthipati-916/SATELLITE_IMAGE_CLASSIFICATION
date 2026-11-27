"""Flask web application entry point for Satellite Image Classification."""

from __future__ import annotations

from pathlib import Path
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

import config
from predict import InvalidImageError, ModelNotReadyError, load_trained_model, predict_image


def allowed_file(filename: str) -> bool:
    """Return True if the filename has an allowed image extension."""
    if "." not in filename:
        return False
    extension = filename.rsplit(".", 1)[1].lower()
    return extension in config.ALLOWED_EXTENSIONS


def create_app(model_path: Path = config.MODEL_PATH) -> Flask:
    """Application factory that loads the PyTorch model safely and configures routes."""
    config.ensure_directories()

    app = Flask(
        __name__,
        template_folder=str(config.BASE_DIR / "templates"),
        static_folder=str(config.BASE_DIR / "static"),
    )
    app.config["UPLOAD_FOLDER"] = str(config.UPLOAD_DIR)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.config["MODEL_PATH"] = str(model_path)

    # Load the trained PyTorch MobileNetV2 checkpoint safely at startup.
    startup_error: str | None = None
    model_metadata: dict | None = None
    try:
        classifier = load_trained_model(model_path)
        model_metadata = classifier.metadata
    except ModelNotReadyError as exc:
        startup_error = str(exc)

    app.extensions["model_state"] = {
        "ready": startup_error is None,
        "error": startup_error,
        "metadata": model_metadata,
    }

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge):
        """Return a JSON error when an uploaded file exceeds MAX_CONTENT_LENGTH."""
        max_mb = config.MAX_CONTENT_LENGTH // (1024 * 1024)
        return jsonify({"error": f"Uploaded file exceeds the {max_mb} MB size limit."}), 413

    @app.route("/", methods=["GET"])
    def index():
        """Render the main classification web interface."""
        return render_template("index.html")

    @app.route("/health", methods=["GET"])
    def health():
        """Report application and PyTorch model readiness status."""
        configured_path = Path(app.config["MODEL_PATH"])
        model_state = app.extensions["model_state"]

        if not model_state["ready"] and configured_path.exists():
            try:
                classifier = load_trained_model(configured_path)
                model_state["ready"] = True
                model_state["error"] = None
                model_state["metadata"] = classifier.metadata
            except ModelNotReadyError as exc:
                model_state["error"] = str(exc)

        payload = {
            "status": "ok" if model_state["ready"] else "degraded",
            "model_ready": bool(model_state["ready"]),
            "architecture": (
                model_state["metadata"]["architecture"]
                if model_state["metadata"]
                else config.MODEL_ARCHITECTURE
            ),
            "classes": list(config.CLASS_NAMES),
        }
        if model_state["metadata"]:
            payload["model_info"] = {
                "epoch": model_state["metadata"].get("epoch"),
                "stage": model_state["metadata"].get("stage"),
                "val_acc": model_state["metadata"].get("val_acc"),
                "num_classes": model_state["metadata"].get("num_classes"),
            }
        if model_state["error"]:
            payload["error"] = model_state["error"]

        return jsonify(payload), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        """Validate an uploaded satellite image and return model predictions as JSON."""
        if "file" not in request.files:
            return jsonify({"error": "No file part in the request."}), 400

        file = request.files["file"]
        if not file or not file.filename:
            return jsonify({"error": "No file selected."}), 400

        safe_name = secure_filename(file.filename)
        if not safe_name or not allowed_file(safe_name):
            return (
                jsonify(
                    {
                        "error": (
                            "Unsupported file type. Allowed extensions: "
                            + ", ".join(sorted(config.ALLOWED_EXTENSIONS))
                        )
                    }
                ),
                400,
            )

        try:
            result = predict_image(file, model_path=Path(app.config["MODEL_PATH"]))
            result["filename"] = safe_name
            return jsonify(result), 200
        except InvalidImageError as exc:
            return jsonify({"error": str(exc)}), 400
        except ModelNotReadyError as exc:
            return jsonify({"error": str(exc)}), 503

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )
