"""Flask front end. Start with: flask --app sorter.web run"""
from flask import Flask, render_template, request

from sorter.inference import (MAX_TITLE_CHARS, MODEL_PATH, TRAIN_COMMAND, InputError, ModelUnavailable,
                              analyze, load_model)


def create_app(model_path=MODEL_PATH):
    app = Flask(__name__)
    # Requests above ~200 KB are refused before they reach the model.
    app.config["MAX_CONTENT_LENGTH"] = 200_000
    # The model is loaded once at start-up. Import and training never run here.
    try:
        app.config["BUNDLE"], app.config["MODEL_ERROR"] = load_model(model_path), None
    except ModelUnavailable as error:
        app.config["BUNDLE"], app.config["MODEL_ERROR"] = None, str(error)

    def page(status=200, **context):
        bundle = app.config["BUNDLE"]
        return render_template("index.html", source=bundle["source"] if bundle else None,
                               model_error=app.config["MODEL_ERROR"], train_command=TRAIN_COMMAND,
                               max_title=MAX_TITLE_CHARS, **context), status

    @app.get("/")
    def index():
        return page()

    @app.post("/")
    def analyze_issue():
        title, body = request.form.get("title", ""), request.form.get("body", "")
        if app.config["BUNDLE"] is None:
            return page(503, title=title, body=body)
        try:
            result = analyze(app.config["BUNDLE"], title, body)
        except InputError as error:
            return page(400, title=title, body=body, error=str(error))
        return page(title=title, body=body, result=result)

    @app.errorhandler(413)
    def too_large(_error):
        return page(413, error="The request is too large. Please shorten the description.")

    return app


app = create_app()
