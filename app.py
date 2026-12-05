"""Local Flask annotation demo for inspecting stress-related language signals.

Keeps the locked TF-IDF + Logistic Regression model unchanged per T08 and
delegates passage validation, linear word-contribution attribution (w_j * x_j),
and OOV empty-vector detection to the shared stress_explainer module.
"""

import argparse
import os

from flask import Flask, render_template, request
import joblib

from stress_explainer import (
    BASE_DIR,
    DECISION_THRESHOLD,
    LABEL_NAMES,
    MAX_CHARS,
    MODEL_PATH,
    PRESET_PAIRS,
    TOP_TERMS,
    analyze_passage,
    build_comparison,
    file_sha256,
    validate_text,
)

app = Flask(__name__)

UI_TEMPLATES = {
    "classic": "index.html",
    "redesign": "index_redesign.html",
}

MODEL_SHA256 = file_sha256(MODEL_PATH)


def active_template() -> str:
    """Resolve the active frontend template from STILL_UI (defaults to classic)."""
    choice = os.environ.get("STILL_UI", "classic").strip().lower()
    return UI_TEMPLATES.get(choice, "index.html")

try:
    model = joblib.load(MODEL_PATH)
except (OSError, ValueError):
    app.logger.exception("Model could not be loaded")
    model = None


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    result_b = None
    comparison = None
    text = ""
    text_b = ""
    error = None
    error_b = None

    if request.method == "POST":
        text, error = validate_text(request.form.get("text", ""), required=True)
        text_b, error_b = validate_text(request.form.get("text_b", ""), required=False)

        if not error and model is None:
            error = "The model is temporarily unavailable. Please try again later."
        elif not error:
            result = analyze_passage(model, text)
            if text_b and not error_b:
                result_b = analyze_passage(model, text_b)
                comparison = build_comparison(result, result_b)

    return render_template(
        active_template(),
        result=result,
        result_b=result_b,
        comparison=comparison,
        text=text,
        text_b=text_b,
        error=error,
        error_b=error_b,
        presets=PRESET_PAIRS,
        model_sha256_short=MODEL_SHA256[:12] if MODEL_SHA256 else "unavailable",
        decision_threshold=DECISION_THRESHOLD,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the local Still stress-signal annotation Flask demo."
    )
    parser.add_argument(
        "--ui",
        choices=tuple(UI_TEMPLATES),
        default=None,
        help="Select frontend template: 'classic' (default) or 'redesign'.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.ui is not None:
        os.environ["STILL_UI"] = cli_args.ui
    app.run()


