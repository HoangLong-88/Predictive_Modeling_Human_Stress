"""Shared locked-model inference and linear word-contribution explainer.

Used by both the Flask annotation demo (app.py) and notebooks/dreaddit_stress.ipynb
so notebook verification and web UI execute the exact same decision, OOV empty-vector
safeguard, and linear attribution logic without requiring Flask in notebook kernels.
"""

import hashlib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "stress_model.joblib"
MAX_CHARS = 5000
DECISION_THRESHOLD = 0.50
TOP_TERMS = 8

# Passage-level signal labels (not clinical diagnoses)
LABEL_NAMES = {
    0: "Fewer stress-related signals",
    1: "Stress-related signals detected",
}

# Curated same-topic comparison pairs (from experiments/challenge_pairs.json + OOV demo)
PRESET_PAIRS = [
    {
        "id": "time-1",
        "title": "Rent: due vs. resolved (known model error)",
        "note": (
            "Same topic (rent). Passage B states the bill is paid and the author feels "
            "at ease, yet unigram TF-IDF + LR still weights words like 'worried' and 'due' "
            "positively and scores Passage B higher."
        ),
        "text_a": (
            "The rent is due on Friday. I have no way to cover it and the thought "
            "is keeping me awake."
        ),
        "text_b": (
            "The rent was due last Friday. I was worried then, but it is paid and "
            "I feel at ease now."
        ),
    },
    {
        "id": "speaker-1",
        "title": "Bills: flatmate vs. author (experiencer shift)",
        "note": (
            "Passage A describes a flatmate's stress while the author feels calm; "
            "Passage B describes the author's own stress."
        ),
        "text_a": (
            "My flatmate says she is overwhelmed by the bills. I feel calm and "
            "offered to organize the receipts."
        ),
        "text_b": (
            "I am overwhelmed by the bills. My flatmate offered to organize the "
            "receipts, but my hands are still shaking."
        ),
    },
    {
        "id": "implicit-1",
        "title": "Envelope: routine vs. implicit tension",
        "note": (
            "Same object (an unopened envelope) with contrasting physical and "
            "situational framing."
        ),
        "text_a": (
            "I put the unopened envelope on the desk. It's a routine receipt and "
            "I'll file it after dinner."
        ),
        "text_b": (
            "The envelope is still unopened. Every time I reach for it my stomach "
            "knots and I pull my hand back."
        ),
    },
    {
        "id": "oov-demo",
        "title": "Out-of-vocabulary safeguard check",
        "note": (
            "Passage B contains only tokens absent from the 5,000-term Dreaddit "
            "vocabulary, triggering the empty-vector safeguard."
        ),
        "text_a": (
            "The deadline hasn't changed. I'm worried about missing it; I can hardly "
            "think about anything else."
        ),
        "text_b": "quuxblarg zyxwvut plmokn",
    },
]


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_text(raw_text: str, *, required: bool = True) -> tuple[str, str | None]:
    """Validate raw form input and return normalized text plus an optional error."""
    text = raw_text.strip()
    if not text:
        if required:
            return "", "Please enter some English text."
        return "", None
    if len(text) > MAX_CHARS:
        return text, f"Text must contain at most {MAX_CHARS} characters."
    if not any(character.isalpha() for character in text):
        return text, "Please include some words so the model can analyze your text."
    return text, None


def _extract_linear_pipeline(active_model):
    """Return (vectorizer, classifier) if active_model is a linear text pipeline."""
    steps = getattr(active_model, "steps", None)
    if not steps or len(steps) < 2:
        return None, None
    vectorizer = steps[0][1]
    classifier = steps[-1][1]
    if (
        hasattr(vectorizer, "transform")
        and hasattr(vectorizer, "get_feature_names_out")
        and hasattr(classifier, "coef_")
        and hasattr(classifier, "intercept_")
        and hasattr(classifier, "classes_")
    ):
        return vectorizer, classifier
    return None, None


def analyze_passage(active_model, text: str) -> dict:
    """Run locked model prediction and exact linear term-contribution attribution."""
    total_words = len(text.split())
    short_warning = total_words < 10
    vectorizer, classifier = _extract_linear_pipeline(active_model)

    if vectorizer is not None and classifier is not None:
        matrix = vectorizer.transform([text]).tocsr()
        matched_terms = int(matrix.nnz)
        if matched_terms == 0:
            return {
                "status": "insufficient_evidence",
                "label": "Insufficient vocabulary evidence",
                "predicted_class": None,
                "stress_probability": None,
                "probability_unit": None,
                "raw_score": None,
                "intercept": None,
                "threshold": DECISION_THRESHOLD,
                "matched_terms": 0,
                "total_words": total_words,
                "short_passage_warning": short_warning,
                "explanation_available": False,
                "stress_terms": [],
                "non_stress_terms": [],
                "calibration_note": (
                    "Zero tokens matched the model's training vocabulary (all-zero TF-IDF "
                    "vector). The tool declines to issue a label or probability estimate."
                ),
            }

        classes = list(classifier.classes_)
        stress_index = classes.index(1)
        coef = classifier.coef_
        intercept_arr = classifier.intercept_
        if coef.shape[0] == 1:
            sign = 1.0 if stress_index == 1 else -1.0
            coef_vec = sign * coef[0]
            intercept = float(sign * intercept_arr[0])
        else:
            other_index = 1 - stress_index
            coef_vec = coef[stress_index] - coef[other_index]
            intercept = float(intercept_arr[stress_index] - intercept_arr[other_index])

        feature_names = vectorizer.get_feature_names_out()
        terms = []
        contrib_sum = 0.0
        for col_idx, tfidf_val in zip(matrix.indices, matrix.data):
            weight = float(coef_vec[col_idx])
            contrib = float(weight * float(tfidf_val))
            contrib_sum += contrib
            terms.append(
                {
                    "term": str(feature_names[col_idx]),
                    "tfidf": round(float(tfidf_val), 4),
                    "weight": round(weight, 4),
                    "contribution": round(contrib, 4),
                    "_raw": contrib,
                }
            )

        raw_score = intercept + contrib_sum
        stress_terms = [
            {k: v for k, v in item.items() if k != "_raw"}
            for item in sorted(
                (t for t in terms if t["_raw"] > 0),
                key=lambda t: t["_raw"],
                reverse=True,
            )[:TOP_TERMS]
        ]
        non_stress_terms = [
            {k: v for k, v in item.items() if k != "_raw"}
            for item in sorted(
                (t for t in terms if t["_raw"] < 0),
                key=lambda t: t["_raw"],
            )[:TOP_TERMS]
        ]

        prediction = int(active_model.predict([text])[0])
        stress_prob = None
        prob_unit = None
        if hasattr(active_model, "predict_proba"):
            probabilities = active_model.predict_proba([text])[0]
            model_stress_idx = list(active_model.classes_).index(1)
            prob_unit = float(probabilities[model_stress_idx])
            stress_prob = round(prob_unit * 100, 2)

        return {
            "status": "ok",
            "label": LABEL_NAMES[prediction],
            "predicted_class": prediction,
            "stress_probability": stress_prob,
            "probability_unit": round(prob_unit, 4) if prob_unit is not None else None,
            "raw_score": round(raw_score, 4),
            "intercept": round(intercept, 4),
            "threshold": DECISION_THRESHOLD,
            "matched_terms": matched_terms,
            "total_words": total_words,
            "short_passage_warning": short_warning,
            "explanation_available": True,
            "stress_terms": stress_terms,
            "non_stress_terms": non_stress_terms,
            "calibration_note": (
                "Uncalibrated probability from locked TF-IDF + Logistic Regression "
                "(Dreaddit train, 2,838 Reddit segments; decision threshold 0.50). "
                "Not calibrated for external platforms and not a stress severity score."
            ),
        }

    # Generic fallback for non-pipeline or test-double models
    prediction = int(active_model.predict([text])[0])
    stress_prob = None
    prob_unit = None
    if hasattr(active_model, "predict_proba"):
        probabilities = active_model.predict_proba([text])[0]
        stress_index = list(active_model.classes_).index(1)
        prob_unit = float(probabilities[stress_index])
        stress_prob = round(prob_unit * 100, 2)

    return {
        "status": "ok",
        "label": LABEL_NAMES[prediction],
        "predicted_class": prediction,
        "stress_probability": stress_prob,
        "probability_unit": round(prob_unit, 4) if prob_unit is not None else None,
        "raw_score": None,
        "intercept": None,
        "threshold": DECISION_THRESHOLD,
        "matched_terms": None,
        "total_words": total_words,
        "short_passage_warning": short_warning,
        "explanation_available": False,
        "stress_terms": [],
        "non_stress_terms": [],
        "calibration_note": (
            "Uncalibrated model estimate (not calibrated on an external benchmark "
            "and not a clinical probability)."
        ),
    }


def build_comparison(result_a: dict | None, result_b: dict | None) -> dict | None:
    """Summarize differences between two analyzed passages when both are present."""
    if not result_a or not result_b:
        return None
    if result_a["status"] != "ok" or result_b["status"] != "ok":
        return {
            "comparable": False,
            "summary": (
                "One of the passages lacked in-vocabulary tokens, so numeric score "
                "differences are not computed."
            ),
        }
    delta_prob = None
    if (
        result_a["stress_probability"] is not None
        and result_b["stress_probability"] is not None
    ):
        delta_prob = round(
            result_b["stress_probability"] - result_a["stress_probability"], 2
        )
    delta_score = None
    if result_a["raw_score"] is not None and result_b["raw_score"] is not None:
        delta_score = round(result_b["raw_score"] - result_a["raw_score"], 4)

    same_label = result_a["predicted_class"] == result_b["predicted_class"]
    terms_a = {t["term"] for t in result_a["stress_terms"] + result_a["non_stress_terms"]}
    terms_b = {t["term"] for t in result_b["stress_terms"] + result_b["non_stress_terms"]}
    return {
        "comparable": True,
        "same_label": same_label,
        "delta_prob": delta_prob,
        "delta_score": delta_score,
        "shared_terms": sorted(terms_a & terms_b)[:6],
    }
