import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

import app as web

LOCKED_MODEL_SHA256 = (
    "222e0a0a620c9d773afad1179dfb99e198838a99810951543f3a7eadeb5b87ed"
)


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()

    def test_initial_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Inspect word evidence before assigning a passage label.", response.data)
        self.assertIn(b"Language evidence will appear here", response.data)
        self.assertIn(LOCKED_MODEL_SHA256[:12].encode(), response.data)
        self.assertNotIn(b'role="meter"', response.data)

    def test_invalid_inputs(self):
        for text, message in [
            ("", b"Please enter"),
            ("a" * 5001, b"at most 5000"),
            ("123 !!!", b"include some words"),
        ]:
            response = self.client.post("/", data={"text": text})
            self.assertEqual(response.status_code, 200)
            self.assertIn(message, response.data)
            self.assertNotIn(b'role="meter"', response.data)

    def test_out_of_vocabulary_empty_vector(self):
        response = self.client.post("/", data={"text": "quuxblarg zyxwvut plmokn"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Insufficient vocabulary evidence", response.data)
        self.assertIn(b"Zero tokens matched", response.data)
        self.assertNotIn(b'role="meter"', response.data)

    def test_prediction_explanation_and_escaping(self):
        sample = "<script>alert(1)</script> I feel overwhelmed by work and cannot sleep."
        response = self.client.post("/", data={"text": sample})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'role="meter"', response.data)
        self.assertIn(b"Word-level evidence", response.data)
        self.assertIn(b"Uncalibrated", response.data)
        self.assertIn(b"&lt;script&gt;", response.data)
        self.assertNotIn(b"<script>alert(1)</script>", response.data)

        # Verify exact numerical parity with locked stress_model.joblib
        self.assertEqual(web.MODEL_SHA256, LOCKED_MODEL_SHA256)
        analysis = web.analyze_passage(web.model, sample)
        expected_score = float(web.model.decision_function([sample])[0])
        expected_prob = round(
            float(
                web.model.predict_proba([sample])[0][
                    list(web.model.classes_).index(1)
                ]
            )
            * 100,
            2,
        )
        self.assertEqual(analysis["status"], "ok")
        self.assertAlmostEqual(analysis["raw_score"], expected_score, places=4)
        self.assertEqual(analysis["stress_probability"], expected_prob)
        self.assertGreater(analysis["matched_terms"], 0)
        self.assertTrue(analysis["stress_terms"] or analysis["non_stress_terms"])

    def test_side_by_side_comparison_and_oov_second_passage(self):
        pair = web.PRESET_PAIRS[0]  # time-1 contrasting rent pair
        response = self.client.post(
            "/",
            data={"text": pair["text_a"], "text_b": f"<b>{pair['text_b']}</b>"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Side-by-side comparison summary", response.data)
        self.assertIn(b"Passage A analysis", response.data)
        self.assertIn(b"Passage B analysis", response.data)
        self.assertIn(b"&lt;b&gt;", response.data)
        self.assertNotIn(b"<b>The rent", response.data)

        # Passage A valid + Passage B out-of-vocabulary
        response_oov = self.client.post(
            "/",
            data={"text": pair["text_a"], "text_b": "quuxblarg zyxwvut"},
        )
        self.assertEqual(response_oov.status_code, 200)
        self.assertIn(b"Insufficient vocabulary evidence", response_oov.data)
        self.assertIn(b"lacked in-vocabulary tokens", response_oov.data)

        # Invalid Passage B surfaces field error without crashing Passage A
        response_err_b = self.client.post(
            "/",
            data={"text": pair["text_a"], "text_b": "999 !!!"},
        )
        self.assertEqual(response_err_b.status_code, 200)
        self.assertIn(b"include some words", response_err_b.data)
        self.assertIn(b"Passage A analysis", response_err_b.data)

    def test_unavailable_model(self):
        with patch.object(web, "model", None):
            response = self.client.post("/", data={"text": "A difficult day"})
        self.assertIn(b"temporarily unavailable", response.data)

    def test_probability_maps_to_stress_class(self):
        class ReversedClasses:
            classes_ = [1, 0]

            def predict(self, texts):
                return [1]

            def predict_proba(self, texts):
                return [[0.8, 0.2]]

        with patch.object(web, "model", ReversedClasses()):
            response = self.client.post("/", data={"text": "A difficult day"})
        self.assertIn(b'aria-valuenow="80.0"', response.data)

    def test_linear_sign_alignment_with_reversed_classes(self):
        class DummyVectorizer:
            def transform(self, texts):
                return csr_matrix(np.array([[0.5, 0.5]]))

            def get_feature_names_out(self):
                return np.array(["panic", "calm"])

        class ReversedLinearClassifier:
            # In sklearn binary models, coef_[0] favors classes_[1] (here class 0),
            # so a negative coef_[0] weight actually pushes toward class 1.
            classes_ = np.array([1, 0])
            coef_ = np.array([[-2.0, 1.5]])
            intercept_ = np.array([-0.4])

        class ReversedPipeline:
            classes_ = np.array([1, 0])
            steps = [("tfidf", DummyVectorizer()), ("classifier", ReversedLinearClassifier())]

            def predict(self, texts):
                return [1]

            def predict_proba(self, texts):
                return np.array([[0.75, 0.25]])

        result = web.analyze_passage(ReversedPipeline(), "panic calm")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["stress_terms"][0]["term"], "panic")
        self.assertGreater(result["stress_terms"][0]["contribution"], 0)
        self.assertEqual(result["non_stress_terms"][0]["term"], "calm")
        self.assertLess(result["non_stress_terms"][0]["contribution"], 0)
        # sign = -1 -> intercept = +0.4, panic = +1.0, calm = -0.75 => raw_score = +0.65
        self.assertAlmostEqual(result["raw_score"], 0.65, places=4)

    def test_ui_switch_option(self):
        env_no_ui = {k: v for k, v in os.environ.items() if k != "STILL_UI"}
        with patch.dict(os.environ, env_no_ui, clear=True):
            self.assertEqual(web.active_template(), "index.html")
            classic_resp = self.client.get("/")
        self.assertEqual(classic_resp.status_code, 200)
        self.assertNotIn(b"redesign/styles.css", classic_resp.data)

        with patch.dict(os.environ, {"STILL_UI": "redesign"}):
            self.assertEqual(web.active_template(), "index_redesign.html")
            redesign_resp = self.client.get("/")
        self.assertEqual(redesign_resp.status_code, 200)
        self.assertIn(b"Passage Stress-Signal Inspector | Still Annotation Workbench", redesign_resp.data)
        self.assertIn(b"redesign/styles.css", redesign_resp.data)
        self.assertIn(b"redesign/app.js", redesign_resp.data)

        for asset in (
            "/static/redesign/styles.css",
            "/static/redesign/app.js",
            "/static/redesign/favicon.svg",
        ):
            asset_resp = self.client.get(asset)
            self.assertEqual(asset_resp.status_code, 200)
            asset_resp.close()

        with patch.dict(os.environ, {"STILL_UI": "unknown"}):
            self.assertEqual(web.active_template(), "index.html")
            fallback_resp = self.client.get("/")
        self.assertEqual(fallback_resp.status_code, 200)
        self.assertNotIn(b"redesign/styles.css", fallback_resp.data)

        self.assertIsNone(web.parse_args([]).ui)
        self.assertEqual(web.parse_args(["--ui", "classic"]).ui, "classic")
        self.assertEqual(web.parse_args(["--ui", "redesign"]).ui, "redesign")


if __name__ == "__main__":
    unittest.main()

