"""Flask UI package."""
from pathlib import Path
import joblib
from flask import Flask, render_template, request
from stress_project.data import BASE
from stress_project.inference import predict_text


def create_app(model_path=None):
    app = Flask(__name__)
    app.config['MODEL_PATH'] = Path(model_path) if model_path else BASE / 'model/stress_model.joblib'
    try:
        app.config['STRESS_MODEL'] = joblib.load(app.config['MODEL_PATH'])
    except (OSError, ValueError):
        app.logger.exception('Model could not be loaded')
        app.config['STRESS_MODEL'] = None

    @app.route('/', methods=['GET', 'POST'])
    def index():
        text, result, error = '', None, None
        if request.method == 'POST':
            text = request.form.get('text', '').strip()
            model = app.config['STRESS_MODEL']
            if not text:
                error = 'Please enter some text.'
            elif len(text) > 5000:
                error = 'Text must contain at most 5000 characters.'
            elif model is None:
                error = 'The model is temporarily unavailable. Please try again later.'
            elif not any(character.isalpha() for character in text):
                error = 'Please include some words so the model can analyze your text.'
            else:
                result = predict_text(model, text)
        return render_template('index.html', result=result, text=text, error=error)

    return app
