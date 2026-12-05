"""Unit and guardrail tests for the multi-track Dreaddit improvement pipeline."""

import hashlib
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from docs.experiments.run_improvements import (
    BiNormalSeparationTransformer,
    CommonComponentRemover,
    LogCountRatioNorm,
    SentenceMILFeaturizer,
    TextDiscourseExtractor,
    select_cov_threshold,
)

ROOT = Path(__file__).resolve().parents[2]
LOCKED_MODEL_SHA256 = "222e0a0a620c9d773afad1179dfb99e198838a99810951543f3a7eadeb5b87ed"


class TransformerUnitTests(unittest.TestCase):
    def test_log_count_ratio_norm_fit_transform_l2(self):
        X_train = csr_matrix([
            [1.0, 0.0, 0.2],
            [2.0, 0.1, 0.0],
            [0.0, 1.5, 0.3],
            [0.0, 2.0, 0.1],
        ])
        y_train = np.array([1, 1, 0, 0])
        tr = LogCountRatioNorm(alpha=1.0).fit(X_train, y_train)
        self.assertGreater(tr.ratio_[0], 0.0)
        self.assertLess(tr.ratio_[1], 0.0)

        X_test = csr_matrix([[1.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
        out = tr.transform(X_test)
        self.assertTrue(np.isfinite(out.toarray()).all())
        self.assertAlmostEqual(float(np.linalg.norm(out[0].toarray())), 1.0, places=6)
        self.assertEqual(float(np.linalg.norm(out[1].toarray())), 0.0)

    def test_bns_selects_discriminative_features_and_normalizes(self):
        X_train = csr_matrix([
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
        ])
        y_train = np.array([1, 1, 1, 0, 0, 0])
        bns = BiNormalSeparationTransformer(top_k=2, weight_mode="select_and_scale").fit(X_train, y_train)
        self.assertEqual(bns.keep_idx_.tolist(), [0, 1])

        out = bns.transform(X_train)
        self.assertEqual(out.shape, (6, 2))
        norms = np.linalg.norm(out.toarray(), axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-6))

    def test_common_component_remover_reduces_top_pc_and_unit_norms(self):
        rng = np.random.default_rng(42)
        shared = np.array([1.0, 0.0, 0.0, 0.0])
        X_train = 5.0 * shared + 0.1 * rng.normal(size=(40, 4))
        ccr = CommonComponentRemover(n_remove=1).fit(X_train)
        out = ccr.transform(X_train)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6))
        # Projection onto dominant component should be near zero
        mean_abs_proj = float(np.abs(out @ ccr.components_[0]).mean())
        self.assertLess(mean_abs_proj, 1e-6)

    def test_text_discourse_extractor_distinguishes_time_and_speaker(self):
        ext = TextDiscourseExtractor()
        samples = [
            "The rent is due on Friday. I have no way to cover it and the thought is keeping me awake.",
            "The rent was due last Friday. I was worried then, but it is paid and I feel at ease now.",
            "My flatmate says she is overwhelmed by the bills. I feel calm and offered to organize the receipts.",
            "I am overwhelmed by the bills. My flatmate offered to organize the receipts, but my hands are still shaking.",
        ]
        feats = ext.transform(samples)
        self.assertEqual(feats.shape, (4, 16))
        self.assertTrue(np.isfinite(feats).all())
        names = {n: i for i, n in enumerate(TextDiscourseExtractor.FEATURE_NAMES)}
        # time-1: resolved passage has higher last_sent_calm and higher past_marker_rate
        self.assertGreater(feats[1, names["last_sent_calm"]], feats[0, names["last_sent_calm"]])
        self.assertGreater(feats[1, names["past_marker_rate"]], feats[0, names["past_marker_rate"]])
        # speaker-1: self-stress passage has higher fp_distress_clause than other-stress passage
        self.assertGreater(feats[3, names["fp_distress_clause"]], feats[2, names["fp_distress_clause"]])

    def test_sentence_mil_featurizer_outputs_six_finite_features(self):
        rng = np.random.default_rng(7)
        whole = np.vstack([
            rng.normal(loc=1.5, scale=0.3, size=(12, 8)),
            rng.normal(loc=-1.5, scale=0.3, size=(12, 8)),
        ])
        y = np.array([1] * 12 + [0] * 12)
        sent_mats = [np.vstack([whole[i], -whole[i]]) if i % 2 == 0 else whole[i : i + 1] for i in range(24)]
        X = np.empty((24, 2), dtype=object)
        X[:, 0] = list(whole)
        X[:, 1] = sent_mats

        mil = SentenceMILFeaturizer(C=1.0).fit(X, y)
        out = mil.transform(X)
        self.assertEqual(out.shape, (24, 6))
        self.assertTrue(np.isfinite(out).all())
        # max >= mean >= min across sentence scores
        self.assertTrue(np.all(out[:, 0] >= out[:, 1] - 1e-12))
        self.assertTrue(np.all(out[:, 1] >= out[:, 2] - 1e-12))

    def test_select_cov_threshold(self):
        y = np.array([1, 1, 1, 1, 0, 0])
        scores = np.array([0.9, 0.7, 0.4, 0.2, 0.5, 0.1])
        t = select_cov_threshold(y, scores, 0.75)
        self.assertAlmostEqual(t, 0.4)
        self.assertGreaterEqual((scores[y == 1] >= t).mean(), 0.75)

    def test_guardrails_no_test_split_and_locked_model_intact(self):
        script_text = (ROOT / "docs" / "experiments" / "run_improvements.py").read_text(encoding="utf-8")
        forbidden = "dreaddit-test" + ".csv"
        self.assertNotIn(forbidden, script_text)

        model_path = ROOT / "model" / "stress_model.joblib"
        if model_path.is_file():
            with model_path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            self.assertEqual(digest, LOCKED_MODEL_SHA256)


if __name__ == "__main__":
    unittest.main()
