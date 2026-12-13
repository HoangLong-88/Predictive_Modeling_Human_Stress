"""Prediction formatting, independent of Flask and training."""
LABEL_NAMES = {0: 'Fewer stress-related signals', 1: 'Stress-related signals detected'}


def predict_text(model, text):
    prediction = int(model.predict([text])[0])
    probability = None
    if hasattr(model, 'predict_proba'):
        index = list(model.classes_).index(1)
        probability = round(float(model.predict_proba([text])[0][index]) * 100, 2)
    return {'label': LABEL_NAMES[prediction], 'stress_probability': probability}
