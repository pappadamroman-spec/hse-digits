"""Serve the drawing interface and the prediction history."""

import os

import psycopg
from flask import Flask, abort, jsonify, redirect, render_template, request, url_for
from waitress import serve

import storage
from model import canvas_features, read_model


def create_app(database_url):
    model, model_version, accuracy = read_model()
    storage.initialize(database_url)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 20_000

    @app.get("/")
    def draw():
        return render_template("draw.html", accuracy=accuracy)

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        try:
            pixels = canvas_features(payload.get("pixels") if isinstance(payload, dict) else None)
        except ValueError as error:
            return jsonify(error=str(error)), 400

        digit = int(model.predict([pixels])[0])
        prediction_id = storage.save_prediction(database_url, pixels, digit, model_version)
        return jsonify(
            digit=digit,
            pixels=pixels,
            history_url=url_for("history", _anchor=f"attempt-{prediction_id}"),
        ), 201

    @app.get("/history")
    def history():
        page = max(1, request.args.get("page", 1, type=int))
        return render_template("history.html", **storage.read_history(database_url, page))

    @app.post("/history/<int:prediction_id>/feedback")
    def feedback(prediction_id):
        actual_digit = request.form.get("actual_digit", type=int)
        if actual_digit is None or not 0 <= actual_digit <= 9:
            abort(400, description="Выберите цифру от 0 до 9.")
        if prediction_id >= 2 ** 63 or not storage.save_feedback(database_url, prediction_id, actual_digit):
            abort(404)
        page = max(1, request.form.get("page", 1, type=int))
        return redirect(url_for("history", page=page, _anchor=f"attempt-{prediction_id}"), code=303)

    @app.get("/health")
    def health():
        with storage.connect(database_url) as connection:
            connection.execute("SELECT 1")
        return {"status": "ok"}

    @app.errorhandler(psycopg.OperationalError)
    def database_unavailable(error):
        app.logger.warning("PostgreSQL unavailable: %s", error)
        message = "База данных недоступна. Попробуйте ещё раз."
        if request.endpoint in {"predict", "health"}:
            return jsonify(error=message), 503
        return render_template("unavailable.html", message=message), 503

    return app


if __name__ == "__main__":
    serve(
        create_app(os.environ["DATABASE_URL"]),
        host=os.environ.get("APP_HOST", "127.0.0.1"),
        port=int(os.environ.get("APP_PORT", "8000")),
    )
