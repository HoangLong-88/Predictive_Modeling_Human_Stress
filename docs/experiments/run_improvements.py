"""Multi-track, leak-free ML improvement experiments on Dreaddit development splits.

Strictly opens dreaddit-train.csv only (official_test_scored=False), verifies exact
row-by-row identity and baseline parity with data/runs/embedding.json, keeps
model/stress_model.joblib untouched, and uses text-only features at inference time.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import scipy
import scipy.sparse as sp
from scipy.special import expit, logit
from scipy.stats import norm
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, normalize
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import tokenizers

from docs.experiments import run_challenge as pilot
from docs.experiments import run_r2 as minilm

ROOT = Path(__file__).resolve().parents[2]
SEED = pilot.SEED
PRIMARY_THRESHOLD = minilm.PRIMARY
TARGET_A_RECALL_COUNT = 971  # mean_lr A-OOF TP count (971 / 1050 = 92.476%)
A_LOSO_MIN_POS = 30

BGE_REPO = "BAAI/bge-small-en-v1.5"
GOEMO_REPO = "SamLowe/roberta-base-go_emotions-onnx"

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
CLAUSE_SPLIT_RE = re.compile(r"[.!?;:\n]+|\b(?:but|however|yet|although|though|while)\b", re.I)
TOKEN_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")

FP_SINGULAR = frozenset({"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"})
TP_PERSON = frozenset({
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "they", "them", "their", "theirs", "themselves",
    "friend", "flatmate", "roommate", "brother", "sister", "coworker", "partner", "bf", "gf",
})
SP_PERSON = frozenset({"you", "your", "yours", "yourself", "yourselves", "you're", "you've", "you'll"})
NEG_WORDS = frozenset({"no", "not", "never", "neither", "nor", "cannot", "none", "nothing", "hardly"})
DISTRESS_WORDS = frozenset({
    "stress", "stressed", "stressful", "anxious", "anxiety", "panic", "panicking", "panicked",
    "overwhelmed", "overwhelm", "overwhelming", "worried", "worry", "worrying", "scared",
    "afraid", "terrified", "crying", "cried", "cry", "depressed", "depression", "hopeless",
    "helpless", "exhausted", "insomnia", "awake", "shaking", "dread", "dreaded", "dreading",
    "breakdown", "struggle", "struggling", "desperate", "trap", "trapped", "meltdown",
    "miserable", "freaking", "suffocating", "breaking", "unbearable", "nightmare",
})
CALM_RESOLVE_WORDS = frozenset({
    "calm", "relieved", "relief", "ease", "fine", "okay", "ok", "paid", "resolved", "sorted",
    "over", "better", "happy", "grateful", "thankful", "peaceful", "relax", "relaxed",
    "smoothly", "safe", "ready", "settled", "managed", "routine", "usual", "glad",
})
PRESENT_MARKERS = frozenset({
    "now", "today", "tonight", "still", "anymore", "currently", "right", "due", "ahead",
    "tomorrow", "constantly", "everyday", "cant", "can't", "cannot", "won't", "don't",
})
PAST_MARKERS = frozenset({
    "was", "were", "had", "did", "ago", "yesterday", "last", "previously", "before",
    "used", "then", "earlier", "past", "finished", "completed", "went",
})


def _to_dense_2d(X) -> np.ndarray:
    arr = np.asarray(X)
    if arr.ndim == 1 and arr.dtype == object:
        return np.stack(arr).astype(np.float64)
    if arr.ndim == 2 and arr.dtype == object and arr.shape[1] == 1:
        return np.stack(arr[:, 0]).astype(np.float64)
    return arr.astype(np.float64)


def _to_text_list(X) -> list[str]:
    arr = np.asarray(X, dtype=object)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return [str(item) for item in arr]


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in SENT_SPLIT_RE.split(text.strip()) if s.strip()]
    return parts if parts else [text.strip() or "."]


class StackDenseTransformer(BaseEstimator, TransformerMixin):
    """Stack a 1D object column of equal-length 1D float vectors into a 2D float64 matrix."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return _to_dense_2d(X)


class LogCountRatioNorm(BaseEstimator, TransformerMixin):
    """Wang & Manning (2012) log-count ratio weighting with row-wise L2 normalization."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y):
        y_arr = np.asarray(y)
        if set(np.unique(y_arr)) != {0, 1}:
            raise ValueError("LogCountRatioNorm requires binary labels {0, 1}.")
        pos = self.alpha + np.asarray(X[y_arr == 1].sum(axis=0)).ravel().astype(np.float64)
        neg = self.alpha + np.asarray(X[y_arr == 0].sum(axis=0)).ravel().astype(np.float64)
        self.ratio_ = np.log((pos / pos.sum()) / (neg / neg.sum()))
        return self

    def transform(self, X):
        if sp.issparse(X):
            weighted = X.multiply(self.ratio_).tocsr()
        else:
            weighted = np.asarray(X, dtype=np.float64) * self.ratio_
        return normalize(weighted, norm="l2", copy=True)


class BiNormalSeparationTransformer(BaseEstimator, TransformerMixin):
    """Forman (JMLR 2003) Bi-Normal Separation feature selector & scaler with L2 norm."""

    def __init__(self, top_k: int = 6000, eps: float = 5e-4, weight_mode: str = "select_and_scale"):
        self.top_k = top_k
        self.eps = eps
        self.weight_mode = weight_mode

    def fit(self, X, y):
        y_arr = np.asarray(y)
        pos_mask = y_arr == 1
        neg_mask = y_arr == 0
        if not pos_mask.any() or not neg_mask.any():
            raise ValueError("BiNormalSeparationTransformer requires both classes in fit.")
        tpr = np.asarray((X[pos_mask] > 0).mean(axis=0)).ravel().astype(np.float64)
        fpr = np.asarray((X[neg_mask] > 0).mean(axis=0)).ravel().astype(np.float64)
        tpr = np.clip(tpr, self.eps, 1.0 - self.eps)
        fpr = np.clip(fpr, self.eps, 1.0 - self.eps)
        bns = np.abs(norm.ppf(tpr) - norm.ppf(fpr))
        k = min(int(self.top_k), X.shape[1])
        order = np.argsort(-bns, kind="stable")[:k]
        self.keep_idx_ = np.sort(order)
        kept_scores = bns[self.keep_idx_]
        mean_score = float(kept_scores.mean()) if kept_scores.size else 1.0
        self.weights_ = kept_scores / (mean_score if mean_score > 1e-12 else 1.0)
        return self

    def transform(self, X):
        sliced = X[:, self.keep_idx_]
        if self.weight_mode == "select_and_scale":
            if sp.issparse(sliced):
                sliced = sliced.multiply(self.weights_).tocsr()
            else:
                sliced = np.asarray(sliced, dtype=np.float64) * self.weights_
        elif self.weight_mode != "select_only":
            raise ValueError(f"Unsupported weight_mode: {self.weight_mode}")
        return normalize(sliced, norm="l2", copy=True)


class CommonComponentRemover(BaseEstimator, TransformerMixin):
    """Arora et al. (ICLR 2017) common component removal + L2 normalization."""

    def __init__(self, n_remove: int = 1):
        self.n_remove = n_remove

    def fit(self, X, y=None):
        mat = _to_dense_2d(X)
        self.mean_ = mat.mean(axis=0)
        centered = mat - self.mean_
        if self.n_remove > 0:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            self.components_ = vt[: min(self.n_remove, vt.shape[0])]
        else:
            self.components_ = np.empty((0, mat.shape[1]), dtype=np.float64)
        return self

    def transform(self, X):
        mat = _to_dense_2d(X) - self.mean_
        if self.components_.shape[0] > 0:
            mat = mat - (mat @ self.components_.T) @ self.components_
        return normalize(mat, norm="l2", copy=True)


class TextDiscourseExtractor(BaseEstimator, TransformerMixin):
    """Stateless, deterministic text-only psycholinguistic & discourse cue extractor (16 features)."""

    FEATURE_NAMES = (
        "fp_rate", "tp_rate", "sp_rate", "fp_minus_tp", "neg_rate",
        "distress_rate", "calm_resolve_rate", "present_marker_rate", "past_marker_rate",
        "last_sent_distress", "last_sent_calm", "last_sent_delta",
        "fp_distress_clause", "neg_distress_clause", "punct_affect", "log_words",
    )

    def fit(self, X, y=None):
        return self

    @staticmethod
    def _is_neg(tok: str) -> bool:
        return tok in NEG_WORDS or tok.endswith("n't")

    def _extract_one(self, text: str) -> np.ndarray:
        normalized = text.replace("\u2019", "'").replace("\u2018", "'")
        raw_tokens = TOKEN_RE.findall(normalized)
        tokens = [t.lower() for t in raw_tokens]
        n_words = max(1, len(tokens))

        fp = sum(1 for t in tokens if t in FP_SINGULAR) / n_words
        tp = sum(1 for t in tokens if t in TP_PERSON) / n_words
        sp_cnt = sum(1 for t in tokens if t in SP_PERSON) / n_words
        neg = sum(1 for t in tokens if self._is_neg(t)) / n_words
        distress = sum(1 for t in tokens if t in DISTRESS_WORDS) / n_words
        calm = sum(1 for t in tokens if t in CALM_RESOLVE_WORDS) / n_words
        present = sum(1 for t in tokens if t in PRESENT_MARKERS) / n_words
        past = sum(1 for t in tokens if t in PAST_MARKERS) / n_words

        sents = split_sentences(normalized)
        last_tokens = [t.lower() for t in TOKEN_RE.findall(sents[-1])]
        last_distress = float(min(5, sum(1 for t in last_tokens if t in DISTRESS_WORDS)))
        last_calm = float(min(5, sum(1 for t in last_tokens if t in CALM_RESOLVE_WORDS)))
        last_delta = last_distress - last_calm

        clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(normalized) if c.strip()]
        if not clauses:
            clauses = [normalized]
        fp_distress_hits = 0
        neg_distress_hits = 0
        for clause in clauses:
            ctoks = [t.lower() for t in TOKEN_RE.findall(clause)]
            if not ctoks:
                continue
            has_fp = any(t in FP_SINGULAR for t in ctoks)
            neg_near_distress = False
            unnegated_distress = False
            for idx, tok in enumerate(ctoks):
                if tok in DISTRESS_WORDS:
                    window = ctoks[max(0, idx - 3) : idx]
                    if any(self._is_neg(w) for w in window):
                        neg_near_distress = True
                    else:
                        unnegated_distress = True
            if neg_near_distress:
                neg_distress_hits += 1
            if has_fp and unnegated_distress:
                fp_distress_hits += 1
        n_clauses = max(1, len(clauses))
        fp_distress_clause = fp_distress_hits / n_clauses
        neg_distress_clause = neg_distress_hits / n_clauses

        excl = normalized.count("!")
        quest = normalized.count("?")
        allcaps = sum(1 for t in raw_tokens if len(t) >= 2 and t.isupper())
        punct_affect = (excl + quest + allcaps) / n_words
        log_words = float(np.log1p(len(tokens)))

        return np.array([
            fp, tp, sp_cnt, fp - tp, neg, distress, calm, present, past,
            last_distress, last_calm, last_delta,
            fp_distress_clause, neg_distress_clause, punct_affect, log_words,
        ], dtype=np.float64)

    def transform(self, X):
        texts = _to_text_list(X)
        return np.vstack([self._extract_one(t) for t in texts])


class SentenceMILFeaturizer(BaseEstimator, TransformerMixin):
    """Fold-internal Multiple-Instance sentence logit summarizer (6 features)."""

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X, y):
        whole = np.stack(X[:, 0]).astype(np.float64)
        self.clf_ = LogisticRegression(C=self.C, max_iter=2000, random_state=SEED)
        self.clf_.fit(whole, np.asarray(y))
        return self

    def transform(self, X):
        out = np.empty((len(X), 6), dtype=np.float64)
        for i in range(len(X)):
            sent_mat = np.asarray(X[i, 1], dtype=np.float64)
            if sent_mat.ndim == 1:
                sent_mat = sent_mat[None, :]
            scores = self.clf_.decision_function(sent_mat)
            out[i] = (
                float(scores.max()),
                float(scores.mean()),
                float(scores.min()),
                float(scores[-1]),
                float((scores > 0.0).mean()),
                float(scores[-1] - scores[0]),
            )
        return out


def _l2_normalize_rows(z):
    return normalize(z, norm="l2")


# ---------------------------------------------------------------------------
# Data loading, parity checks, and metric computation
# ---------------------------------------------------------------------------

def load_development_dataset(archive: Path, reference_path: Path):
    rows = pilot.load_train(archive)
    groups = pilot.linked_groups(rows)
    held = np.array([r["subreddit"] in pilot.HELD_OUT for r in rows])
    keep = held | ~np.isin(groups, groups[held])
    rows = [r for r, k in zip(rows, keep, strict=True) if k]
    groups, held = groups[keep], held[keep]
    a_idx = np.flatnonzero(~held)
    b_idx = np.flatnonzero(held)
    assert not set(groups[a_idx]).intersection(groups[b_idx])

    labels = np.array([int(r["label"]) for r in rows])
    domains = np.array([r["subreddit"] for r in rows])
    folds = [
        (a_idx[fit], a_idx[valid])
        for fit, valid in pilot.checked_folds(labels[a_idx], groups[a_idx], 5)
    ]
    fold_ids = np.full(len(rows), -1)
    for fold, (_, valid) in enumerate(folds):
        fold_ids[valid] = fold
    assert (fold_ids[a_idx] >= 0).all() and (fold_ids[b_idx] == -1).all()

    identity = [
        (r["id"], str(g), r["subreddit"], int(lbl), int(f) if f >= 0 else None)
        for r, g, lbl, f in zip(rows, groups, labels, fold_ids, strict=True)
    ]
    ref = json.loads(reference_path.read_text(encoding="utf-8"))
    keys = ("id", "group", "subreddit", "label", "fold")
    saved = ref["predictions"]
    if (ref["threshold"], ref["seed"], ref["archive_sha256"]) != (
        PRIMARY_THRESHOLD, SEED, pilot.ZIP_SHA256
    ) or [tuple(rec[k] for k in keys) for rec in saved] != identity:
        raise ValueError("Reference embedding.json does not match exact dataset split/identity.")

    pairs = json.loads(pilot.PAIR_FILE.read_text(encoding="utf-8"))
    probe_texts = [text for pair in pairs for _, text in pair["cases"]]
    all_texts = [r["text"] for r in rows] + probe_texts
    probe_idx = np.arange(len(rows), len(all_texts))

    ref_scores = {}
    ref_probes = {}
    for m in ("R1", "R2", "mean_lr", "fusion_lr", "sentence_fusion_lr"):
        ref_scores[m] = np.array([rec["p1"][m] for rec in saved], dtype=np.float64)
        ref_probes[m] = np.array(
            [p for pair in pairs for p in ref["probes"][m][pair["id"]]["p1"]],
            dtype=np.float64,
        )

    prior = np.full(len(rows), labels[a_idx].mean(), dtype=np.float64)
    for fit, valid in folds:
        prior[valid] = labels[fit].mean()

    regions = {
        "A": a_idx,
        **{sub: np.flatnonzero(domains == sub) for sub in pilot.HELD_OUT},
    }
    prior_metrics = {
        reg: pilot.metrics(labels[idx], prior[idx], PRIMARY_THRESHOLD)
        for reg, idx in regions.items()
    }
    return {
        "rows": rows,
        "groups": groups,
        "labels": labels,
        "domains": domains,
        "a_idx": a_idx,
        "b_idx": b_idx,
        "folds": folds,
        "fold_ids": fold_ids,
        "identity": identity,
        "quarantined": int((~keep).sum()),
        "pairs": pairs,
        "all_texts": all_texts,
        "probe_idx": probe_idx,
        "regions": regions,
        "prior_metrics": prior_metrics,
        "ref_scores": ref_scores,
        "ref_probes": ref_probes,
        "ref_sha256": pilot.digest(reference_path),
    }


def metrics_from_preds(labels: np.ndarray, scores: np.ndarray, predicted: np.ndarray) -> dict:
    negative, positive = labels == 0, labels == 1
    tn = int((negative & ~predicted).sum())
    fp = int((negative & predicted).sum())
    fn = int((positive & ~predicted).sum())
    tp = int((positive & predicted).sum())
    f1_0 = 2 * tn / max(1, 2 * tn + fp + fn)
    f1_1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return {
        "n": int(len(labels)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / len(labels),
        "macro_f1": (f1_0 + f1_1) / 2,
        "precision_0": tn / max(1, tn + fn),
        "recall_0": tn / max(1, tn + fp),
        "f1_0": f1_0,
        "precision_1": tp / max(1, tp + fp),
        "recall_1": tp / max(1, tp + fn),
        "f1_1": f1_1,
        "brier": float(np.mean((scores - labels) ** 2)),
        "ece5": pilot.reliability(labels, scores)[1],
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
    }


def paired_f1_ci_preds(y: np.ndarray, groups: np.ndarray, pred_cand: np.ndarray, pred_ref: np.ndarray) -> list[float]:
    unique, group = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(SEED).integers(len(unique), size=(1000, len(unique)))
    vals = []
    for pred in (pred_cand, pred_ref):
        codes = 2 * y + pred.astype(int)
        counts = np.stack(
            [np.bincount(group, weights=codes == i, minlength=len(unique)) for i in range(4)],
            axis=1,
        )
        tn, fp, fn, tp = counts[draws].sum(axis=1).T
        vals.append(tn / np.maximum(1, 2 * tn + fp + fn) + tp / np.maximum(1, 2 * tp + fp + fn))
    return np.quantile(vals[0] - vals[1], [0.025, 0.975]).tolist()


def select_cov_threshold(y: np.ndarray, scores: np.ndarray, target_recall: float) -> float:
    """Highest threshold achieving recall >= target_recall strictly on provided A scores."""
    pos_scores = np.sort(scores[y == 1])
    n_pos = len(pos_scores)
    needed = int(np.ceil(target_recall * n_pos - 1e-12))
    needed = max(1, min(n_pos, needed))
    return float(pos_scores[n_pos - needed])


def select_loso_threshold(y: np.ndarray, scores: np.ndarray, domains: np.ndarray) -> float:
    """Select threshold strictly on A-OOF across A's >=30-pos subreddits."""
    grid = np.linspace(0.20, 0.55, 71)
    eligible_subs = [
        sub for sub in sorted(set(domains))
        if int(y[domains == sub].sum()) >= A_LOSO_MIN_POS
    ]
    best_78 = None
    best_75 = None
    best_fallback = None
    for t in grid:
        recalls = []
        f1s = []
        for sub in eligible_subs:
            m = domains == sub
            met = pilot.metrics(y[m], scores[m], float(t))
            recalls.append(met["recall_1"])
            f1s.append(met["macro_f1"])
        min_rec = min(recalls)
        min_f1 = min(f1s)
        if min_rec >= 0.78:
            best_78 = (float(t), min_f1, min_rec)
        if min_rec >= 0.75:
            cand = (min_f1, float(t), min_rec)
            if best_75 is None or cand > best_75:
                best_75 = cand
        fb = (min_rec, min_f1, float(t))
        if best_fallback is None or fb > best_fallback:
            best_fallback = fb
    if best_78 is not None:
        return best_78[0]
    if best_75 is not None:
        return best_75[1]
    return best_fallback[2]


def evaluate_model(
    name: str,
    scores_rows: np.ndarray,
    scores_probes: np.ndarray,
    data: dict,
) -> dict:
    labels = data["labels"]
    groups = data["groups"]
    domains = data["domains"]
    a_idx = data["a_idx"]
    fold_ids = data["fold_ids"]
    regions = data["regions"]
    prior_metrics = data["prior_metrics"]
    pairs = data["pairs"]
    ref_scores = data["ref_scores"]
    target_recall = TARGET_A_RECALL_COUNT / int(labels[a_idx].sum())

    fold_cov_t = {}
    fold_loso_t = {}
    pred_a_cov = np.zeros(len(a_idx), dtype=bool)
    pred_a_loso = np.zeros(len(a_idx), dtype=bool)
    a_folds = fold_ids[a_idx]
    for f in range(5):
        in_mask = a_folds != f
        out_mask = a_folds == f
        t_cov_f = select_cov_threshold(labels[a_idx][in_mask], scores_rows[a_idx][in_mask], target_recall)
        t_loso_f = select_loso_threshold(
            labels[a_idx][in_mask], scores_rows[a_idx][in_mask], domains[a_idx][in_mask]
        )
        fold_cov_t[str(f)] = t_cov_f
        fold_loso_t[str(f)] = t_loso_f
        pred_a_cov[out_mask] = scores_rows[a_idx][out_mask] >= t_cov_f
        pred_a_loso[out_mask] = scores_rows[a_idx][out_mask] >= t_loso_f

    t_cov_full = select_cov_threshold(labels[a_idx], scores_rows[a_idx], target_recall)
    t_loso_full = select_loso_threshold(labels[a_idx], scores_rows[a_idx], domains[a_idx])

    operating_points = {
        "t035": {"mode": "fixed", "threshold_B": PRIMARY_THRESHOLD, "pred_A": scores_rows[a_idx] >= PRIMARY_THRESHOLD},
        "t050": {"mode": "fixed", "threshold_B": 0.50, "pred_A": scores_rows[a_idx] >= 0.50},
        "t_A_cov": {
            "mode": "nested_A_coverage_92.48pct",
            "threshold_B": t_cov_full,
            "fold_thresholds": fold_cov_t,
            "pred_A": pred_a_cov,
        },
        "t_A_loso": {
            "mode": "nested_A_loso_subreddit_analysis",
            "threshold_B": t_loso_full,
            "fold_thresholds": fold_loso_t,
            "pred_A": pred_a_loso,
        },
    }

    mean_lr_ref_f1 = {
        reg: pilot.metrics(labels[idx], ref_scores["mean_lr"][idx], PRIMARY_THRESHOLD)["macro_f1"]
        for reg, idx in regions.items()
    }

    eval_out = {}
    for op_name, op in operating_points.items():
        t_b = op["threshold_B"]
        reg_out = {}
        for reg, idx in regions.items():
            y_r = labels[idx]
            s_r = scores_rows[idx]
            pred_r = op["pred_A"] if reg == "A" else (s_r >= t_b)
            met = metrics_from_preds(y_r, s_r, pred_r)
            met["quality_pass"] = pilot.passes(met, prior_metrics[reg])

            compared = {}
            for ref_name in ("R1", "mean_lr"):
                ref_pred = ref_scores[ref_name][idx] >= PRIMARY_THRESHOLD
                ref_met = pilot.metrics(y_r, ref_scores[ref_name][idx], PRIMARY_THRESHOLD)
                err_cand = pred_r != y_r
                err_ref = ref_pred != y_r
                fixed = err_ref & ~err_cand
                intro = ~err_ref & err_cand
                pos = y_r == 1
                compared[ref_name] = {
                    "delta_macro_f1": met["macro_f1"] - ref_met["macro_f1"],
                    "delta_macro_f1_ci95": paired_f1_ci_preds(y_r, groups[idx], pred_r, ref_pred),
                    "fixed_fn": int((fixed & pos).sum()),
                    "new_fn": int((intro & pos).sum()),
                    "fixed_fp": int((fixed & ~pos).sum()),
                    "new_fp": int((intro & ~pos).sum()),
                }
            met["compared"] = compared
            reg_out[reg] = met

        a_subs = {}
        for sub in sorted(set(domains[a_idx])):
            sub_mask = domains[a_idx] == sub
            a_subs[sub] = metrics_from_preds(
                labels[a_idx][sub_mask], scores_rows[a_idx][sub_mask], op["pred_A"][sub_mask]
            )
        elig = [v for v in a_subs.values() if (v["tp"] + v["fn"]) >= A_LOSO_MIN_POS]
        a_worst = {
            "worst_subreddit_macro_f1": min(v["macro_f1"] for v in elig),
            "worst_subreddit_recall_1": min(v["recall_1"] for v in elig),
        }

        probe_res = pilot.check_pairs(pairs, scores_probes, t_b)
        probe_pass_count = sum(1 for v in probe_res.values() if v["pass"])
        strict_win = (
            all(reg_out[r]["macro_f1"] > mean_lr_ref_f1[r] for r in ("A", "anxiety", "assistance"))
            and reg_out["assistance"]["tp"] >= 84
            and all(reg_out[r]["quality_pass"] for r in ("A", "anxiety", "assistance"))
        )
        strict_win_fp_lt40 = strict_win and (reg_out["assistance"]["fp"] < 40)

        eval_out[op_name] = {
            "mode": op["mode"],
            "threshold_B": t_b,
            **({"fold_thresholds": op["fold_thresholds"]} if "fold_thresholds" in op else {}),
            "regions": reg_out,
            "a_subreddits_worst": a_worst,
            "probes_pass": probe_pass_count,
            "probes_total": len(pairs),
            "probes": probe_res,
            "strict_win_vs_mean_lr": strict_win,
            "strict_win_and_fp_lt40": strict_win_fp_lt40,
        }

    return eval_out


def fit_calibrated_cv(
    base_estimator,
    X_all,
    data: dict,
    *,
    ensemble: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    labels = data["labels"]
    groups = data["groups"]
    a_idx = data["a_idx"]
    b_idx = data["b_idx"]
    probe_idx = data["probe_idx"]
    n_rows = len(labels)

    scores_rows = np.full(n_rows, np.nan, dtype=np.float64)
    for fit, valid in data["folds"]:
        inner = pilot.checked_folds(labels[fit], groups[fit], 3)
        cal = CalibratedClassifierCV(
            clone(base_estimator), method="sigmoid", cv=inner, ensemble=ensemble, n_jobs=1
        )
        cal.fit(X_all[fit], labels[fit])
        scores_rows[valid] = pilot.probability(cal, X_all[valid])

    inner_full = pilot.checked_folds(labels[a_idx], groups[a_idx], 3)
    cal_full = CalibratedClassifierCV(
        clone(base_estimator), method="sigmoid", cv=inner_full, ensemble=ensemble, n_jobs=1
    )
    cal_full.fit(X_all[a_idx], labels[a_idx])
    target = np.concatenate([b_idx, probe_idx])
    pred_target = pilot.probability(cal_full, X_all[target])
    scores_rows[b_idx] = pred_target[: len(b_idx)]
    scores_probes = pred_target[len(b_idx) :]
    assert np.isfinite(scores_rows).all() and np.isfinite(scores_probes).all()
    return scores_rows, scores_probes, time.perf_counter() - t0


def prob_mean(score_dict: dict[str, tuple[np.ndarray, np.ndarray]], names: tuple[str, ...]):
    rows = np.mean([score_dict[n][0] for n in names], axis=0)
    probes = np.mean([score_dict[n][1] for n in names], axis=0)
    return rows, probes


def logit_mean(score_dict: dict[str, tuple[np.ndarray, np.ndarray]], names: tuple[str, ...]):
    eps = 1e-6
    rows = expit(np.mean([logit(np.clip(score_dict[n][0], eps, 1.0 - eps)) for n in names], axis=0))
    probes = expit(np.mean([logit(np.clip(score_dict[n][1], eps, 1.0 - eps)) for n in names], axis=0))
    return rows, probes


# ---------------------------------------------------------------------------
# Encoder caching helpers (MiniLM, BGE-small, GoEmotions)
# ---------------------------------------------------------------------------

def get_minilm_features(all_texts: list[str], data_dir: Path, *, cache_dir: Path | None = None) -> dict:
    folder = data_dir / f"minilm-{minilm.REVISION[:8]}"
    cache_path = (cache_dir if cache_dir is not None else data_dir / "runs") / "cache_minilm_1110a243.npz"
    if cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        if (
            str(cached["archive_sha256"]) == pilot.ZIP_SHA256
            and str(cached["revision"]) == minilm.REVISION
            and int(cached["n_texts"]) == len(all_texts)
        ):
            offsets = cached["sent_offsets"]
            sent_vecs = cached["sent_vectors"]
            sent_mats = [sent_vecs[offsets[i] : offsets[i + 1]] for i in range(len(all_texts))]
            return {
                "whole": cached["whole"].astype(np.float64),
                "sent_mean": cached["sent_mean"].astype(np.float64),
                "sent_max": cached["sent_max"].astype(np.float64),
                "sent_last": cached["sent_last"].astype(np.float64),
                "sent_mats": sent_mats,
                "truncated": cached["truncated"].astype(bool),
                "encode_seconds": float(cached["encode_seconds"]),
                "from_cache": True,
                "sha256": minilm.MODEL_HASHES,
            }

    t0 = time.perf_counter()
    sentences = [split_sentences(t) for t in all_texts]
    unique = dict.fromkeys(all_texts)
    for parts in sentences:
        unique.update(dict.fromkeys(parts))
    lookup = {text: i for i, text in enumerate(unique)}
    encoded, truncated = minilm.encode(list(unique), folder)
    elapsed = time.perf_counter() - t0

    whole = encoded[[lookup[t] for t in all_texts]]
    sent_mats = [encoded[[lookup[s] for s in parts]] for parts in sentences]
    sent_mean = normalize(np.stack([m.mean(axis=0) for m in sent_mats]))
    sent_max = normalize(np.stack([m.max(axis=0) for m in sent_mats]))
    sent_last = normalize(np.stack([m[-1] for m in sent_mats]))
    trunc_whole = truncated[[lookup[t] for t in all_texts]]

    offsets = np.zeros(len(sent_mats) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(m) for m in sent_mats])
    flat_sents = np.vstack(sent_mats).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        whole=whole.astype(np.float32),
        sent_mean=sent_mean.astype(np.float32),
        sent_max=sent_max.astype(np.float32),
        sent_last=sent_last.astype(np.float32),
        sent_offsets=offsets,
        sent_vectors=flat_sents,
        truncated=trunc_whole,
        encode_seconds=np.array(elapsed),
        archive_sha256=np.array(pilot.ZIP_SHA256),
        revision=np.array(minilm.REVISION),
        n_texts=np.array(len(all_texts)),
    )
    return {
        "whole": whole,
        "sent_mean": sent_mean,
        "sent_max": sent_max,
        "sent_last": sent_last,
        "sent_mats": sent_mats,
        "truncated": trunc_whole,
        "encode_seconds": elapsed,
        "from_cache": False,
        "sha256": minilm.MODEL_HASHES,
    }


def _download_hf_files(repo_id: str, files: list[str], data_dir: Path, prefix: str, offline: bool):
    import huggingface_hub

    existing = sorted(data_dir.glob(f"{prefix}-*"))
    if offline:
        if not existing:
            raise FileNotFoundError(f"Offline mode: missing local {prefix}-* folder in {data_dir}")
        folder = existing[-1]
        meta_file = folder / "pin_manifest.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        for fname, expected in meta["file_sha256"].items():
            if pilot.digest(folder / fname) != expected:
                raise ValueError(f"Checksum mismatch for {folder / fname}")
        return folder, meta

    if existing and (existing[-1] / "pin_manifest.json").is_file():
        folder = existing[-1]
        meta = json.loads((folder / "pin_manifest.json").read_text(encoding="utf-8"))
        if all((folder / f).is_file() and pilot.digest(folder / f) == h for f, h in meta["file_sha256"].items()):
            return folder, meta

    api = huggingface_hub.HfApi()
    info = api.model_info(repo_id, files_metadata=False)
    rev = info.sha
    folder = data_dir / f"{prefix}-{rev[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    file_hashes = {}
    for fname in files:
        print(f"Downloading {repo_id}@{rev[:8]}:{fname} ...", flush=True)
        huggingface_hub.hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            revision=rev,
            local_dir=str(folder),
        )
        file_hashes[fname] = pilot.digest(folder / fname)
    meta = {"repo_id": repo_id, "revision": rev, "file_sha256": file_hashes}
    (folder / "pin_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return folder, meta


def _run_onnx_batched(
    texts: list[str],
    onnx_path: Path,
    tokenizer_path: Path,
    *,
    max_length: int = 512,
    batch_size: int = 16,
    threads: int = 8,
    pooling: str = "cls",
) -> tuple[np.ndarray, np.ndarray]:
    tok = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    tok.no_padding()
    tok.no_truncation()
    lengths = np.array([len(item.ids) for item in tok.encode_batch(texts)], dtype=np.int64)
    tok.enable_truncation(max_length=max_length)
    ids = [item.ids for item in tok.encode_batch(texts)]

    pad_id = tok.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = tok.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    in_names = {inp.name for inp in session.get_inputs()}
    out_names = [out.name for out in session.get_outputs()]

    order = np.argsort(lengths, kind="stable")
    out_mat = None
    for start in range(0, len(ids), batch_size):
        indices = order[start : start + batch_size]
        width = max(len(ids[i]) for i in indices)
        tokens = np.full((len(indices), width), pad_id, dtype=np.int64)
        mask = np.zeros_like(tokens)
        for pos, idx in enumerate(indices):
            sz = len(ids[idx])
            tokens[pos, :sz] = ids[idx]
            mask[pos, :sz] = 1
        feed = {"input_ids": tokens, "attention_mask": mask}
        if "token_type_ids" in in_names:
            feed["token_type_ids"] = np.zeros_like(tokens)
        outputs = session.run(out_names, feed)
        raw = outputs[0]
        if pooling == "cls":
            vec = raw[:, 0, :].astype(np.float32)
            vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        elif pooling == "logits":
            vec = raw.astype(np.float32)
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")
        if out_mat is None:
            out_mat = np.empty((len(ids), vec.shape[1]), dtype=np.float32)
        out_mat[indices] = vec

    assert out_mat is not None
    if pooling == "cls":
        if not np.allclose(np.linalg.norm(out_mat, axis=1), 1.0, atol=1e-5):
            raise ValueError("Invalid CLS-pooled embeddings norm.")
    return out_mat.astype(np.float64), lengths > max_length


def get_bge_features(all_texts: list[str], data_dir: Path, offline: bool, *, cache_dir: Path | None = None) -> dict:
    folder, meta = _download_hf_files(
        BGE_REPO, ["onnx/model.onnx", "tokenizer.json", "config.json"], data_dir, "bge-small", offline
    )
    cache_path = (cache_dir if cache_dir is not None else data_dir / "runs") / "cache_bge_small.npz"
    model_sha = meta["file_sha256"]["onnx/model.onnx"]
    if cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        if (
            str(cached["archive_sha256"]) == pilot.ZIP_SHA256
            and str(cached["model_sha256"]) == model_sha
            and int(cached["n_texts"]) == len(all_texts)
        ):
            offsets = cached["sent_offsets"]
            sent_vecs = cached["sent_vectors"]
            sent_mats = [sent_vecs[offsets[i] : offsets[i + 1]] for i in range(len(all_texts))]
            return {
                "whole": cached["whole"].astype(np.float64),
                "sent_mean": cached["sent_mean"].astype(np.float64),
                "sent_max": cached["sent_max"].astype(np.float64),
                "sent_last": cached["sent_last"].astype(np.float64),
                "sent_mats": sent_mats,
                "truncated": cached["truncated"].astype(bool),
                "encode_seconds": float(cached["encode_seconds"]),
                "from_cache": True,
                "manifest": meta,
            }

    t0 = time.perf_counter()
    sentences = [split_sentences(t) for t in all_texts]
    unique = dict.fromkeys(all_texts)
    for parts in sentences:
        unique.update(dict.fromkeys(parts))
    lookup = {text: i for i, text in enumerate(unique)}
    print(f"Encoding {len(unique)} unique passages/sentences with BGE-small (512 tok, CLS) ...", flush=True)
    encoded, truncated = _run_onnx_batched(
        list(unique),
        folder / "onnx/model.onnx",
        folder / "tokenizer.json",
        max_length=512,
        batch_size=16,
        threads=8,
        pooling="cls",
    )
    elapsed = time.perf_counter() - t0

    whole = encoded[[lookup[t] for t in all_texts]]
    sent_mats = [encoded[[lookup[s] for s in parts]] for parts in sentences]
    sent_mean = normalize(np.stack([m.mean(axis=0) for m in sent_mats]))
    sent_max = normalize(np.stack([m.max(axis=0) for m in sent_mats]))
    sent_last = normalize(np.stack([m[-1] for m in sent_mats]))
    trunc_whole = truncated[[lookup[t] for t in all_texts]]

    offsets = np.zeros(len(sent_mats) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(m) for m in sent_mats])
    flat_sents = np.vstack(sent_mats).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        whole=whole.astype(np.float32),
        sent_mean=sent_mean.astype(np.float32),
        sent_max=sent_max.astype(np.float32),
        sent_last=sent_last.astype(np.float32),
        sent_offsets=offsets,
        sent_vectors=flat_sents,
        truncated=trunc_whole,
        encode_seconds=np.array(elapsed),
        archive_sha256=np.array(pilot.ZIP_SHA256),
        model_sha256=np.array(model_sha),
        n_texts=np.array(len(all_texts)),
    )
    return {
        "whole": whole,
        "sent_mean": sent_mean,
        "sent_max": sent_max,
        "sent_last": sent_last,
        "sent_mats": sent_mats,
        "truncated": trunc_whole,
        "encode_seconds": elapsed,
        "from_cache": False,
        "manifest": meta,
    }


def get_goemotions_features(all_texts: list[str], data_dir: Path, offline: bool, *, cache_dir: Path | None = None) -> dict:
    folder, meta = _download_hf_files(
        GOEMO_REPO,
        ["onnx/model_quantized.onnx", "tokenizer.json", "config.json"],
        data_dir,
        "goemotions",
        offline,
    )
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in cfg["id2label"].items()}
    label_names = [id2label[i] for i in range(len(id2label))]

    sanity_texts = [
        "The rent is due on Friday. I have no way to cover it and the thought is keeping me awake.",
        "The rent was due last Friday. I was worried then, but it is paid and I feel at ease now.",
    ]
    sanity_logits, _ = _run_onnx_batched(
        sanity_texts,
        folder / "onnx/model_quantized.onnx",
        folder / "tokenizer.json",
        max_length=512,
        batch_size=2,
        threads=4,
        pooling="logits",
    )
    sanity_probs = expit(sanity_logits)
    sanity_report = []
    for idx, txt in enumerate(sanity_texts):
        top5 = np.argsort(-sanity_probs[idx])[:5]
        pairs_top5 = [(label_names[j], round(float(sanity_probs[idx, j]), 4)) for j in top5]
        sanity_report.append({"text": txt, "top5": pairs_top5})
        print(f"GoEmotions sanity [{idx}]: {pairs_top5}", flush=True)

    stress_emos = {"nervousness", "fear", "sadness", "disappointment", "grief", "annoyance", "confusion"}
    calm_emos = {"relief", "neutral", "optimism", "joy", "gratitude", "approval"}
    top5_p1 = {lbl for lbl, _ in sanity_report[0]["top5"]}
    top5_p2 = {lbl for lbl, _ in sanity_report[1]["top5"]}
    if not (top5_p1 & stress_emos) or not (top5_p2 & calm_emos):
        raise ValueError(f"GoEmotions sanity check failed: {sanity_report}")

    cache_path = (cache_dir if cache_dir is not None else data_dir / "runs") / "cache_goemotions.npz"
    model_sha = meta["file_sha256"]["onnx/model_quantized.onnx"]
    if cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        if (
            str(cached["archive_sha256"]) == pilot.ZIP_SHA256
            and str(cached["model_sha256"]) == model_sha
            and int(cached["n_texts"]) == len(all_texts)
        ):
            return {
                "whole_probs": cached["whole_probs"].astype(np.float64),
                "whole_logits": cached["whole_logits"].astype(np.float64),
                "sent_max_probs": cached["sent_max_probs"].astype(np.float64),
                "sent_mean_probs": cached["sent_mean_probs"].astype(np.float64),
                "sent_last_probs": cached["sent_last_probs"].astype(np.float64),
                "truncated": cached["truncated"].astype(bool),
                "encode_seconds": float(cached["encode_seconds"]),
                "from_cache": True,
                "label_names": label_names,
                "sanity": sanity_report,
                "manifest": meta,
            }

    t0 = time.perf_counter()
    sentences = [split_sentences(t) for t in all_texts]
    unique = dict.fromkeys(all_texts)
    for parts in sentences:
        unique.update(dict.fromkeys(parts))
    lookup = {text: i for i, text in enumerate(unique)}
    print(f"Encoding {len(unique)} unique passages/sentences with GoEmotions (512 tok, 28 emotions) ...", flush=True)
    raw_logits, truncated = _run_onnx_batched(
        list(unique),
        folder / "onnx/model_quantized.onnx",
        folder / "tokenizer.json",
        max_length=512,
        batch_size=16,
        threads=8,
        pooling="logits",
    )
    raw_probs = expit(raw_logits)
    elapsed = time.perf_counter() - t0

    whole_logits = raw_logits[[lookup[t] for t in all_texts]]
    whole_probs = raw_probs[[lookup[t] for t in all_texts]]
    sent_prob_mats = [raw_probs[[lookup[s] for s in parts]] for parts in sentences]
    sent_max_probs = np.stack([m.max(axis=0) for m in sent_prob_mats])
    sent_mean_probs = np.stack([m.mean(axis=0) for m in sent_prob_mats])
    sent_last_probs = np.stack([m[-1] for m in sent_prob_mats])
    trunc_whole = truncated[[lookup[t] for t in all_texts]]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        whole_probs=whole_probs.astype(np.float32),
        whole_logits=whole_logits.astype(np.float32),
        sent_max_probs=sent_max_probs.astype(np.float32),
        sent_mean_probs=sent_mean_probs.astype(np.float32),
        sent_last_probs=sent_last_probs.astype(np.float32),
        truncated=trunc_whole,
        encode_seconds=np.array(elapsed),
        archive_sha256=np.array(pilot.ZIP_SHA256),
        model_sha256=np.array(model_sha),
        n_texts=np.array(len(all_texts)),
    )
    return {
        "whole_probs": whole_probs,
        "whole_logits": whole_logits,
        "sent_max_probs": sent_max_probs,
        "sent_mean_probs": sent_mean_probs,
        "sent_last_probs": sent_last_probs,
        "truncated": trunc_whole,
        "encode_seconds": elapsed,
        "from_cache": False,
        "label_names": label_names,
        "sanity": sanity_report,
        "manifest": meta,
    }


# ---------------------------------------------------------------------------
# Track runners
# ---------------------------------------------------------------------------

def _make_nblr_base():
    return Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=20000)),
        ("nblcr", LogCountRatioNorm(alpha=1.0)),
        ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
    ])


def _verify_r1_parity(data: dict) -> tuple[np.ndarray, np.ndarray]:
    texts_arr = np.array(data["all_texts"], dtype=object)
    r1_rows, r1_probes, _ = fit_calibrated_cv(pilot.estimator("lr", 1), texts_arr, data, ensemble=False)
    if not np.allclose(r1_rows, data["ref_scores"]["R1"], rtol=0, atol=1e-12):
        max_diff = float(np.max(np.abs(r1_rows - data["ref_scores"]["R1"])))
        raise ValueError(f"R1 row parity mismatch vs embedding.json: max_diff={max_diff}")
    if not np.allclose(r1_probes, data["ref_probes"]["R1"], rtol=0, atol=1e-12):
        max_diff = float(np.max(np.abs(r1_probes - data["ref_probes"]["R1"])))
        raise ValueError(f"R1 probe parity mismatch vs embedding.json: max_diff={max_diff}")
    return r1_rows, r1_probes


def _verify_r2_parity(data: dict, minilm_feat: dict) -> tuple[np.ndarray, np.ndarray]:
    whole = minilm_feat["whole"]
    lr = LogisticRegression(C=1, max_iter=2000, random_state=SEED)
    r2_rows, r2_probes, _ = fit_calibrated_cv(lr, whole, data, ensemble=False)
    if not np.allclose(r2_rows, data["ref_scores"]["R2"], rtol=0, atol=1e-12):
        max_diff = float(np.max(np.abs(r2_rows - data["ref_scores"]["R2"])))
        raise ValueError(f"R2 row parity mismatch vs embedding.json: max_diff={max_diff}")
    if not np.allclose(r2_probes, data["ref_probes"]["R2"], rtol=0, atol=1e-12):
        max_diff = float(np.max(np.abs(r2_probes - data["ref_probes"]["R2"])))
        raise ValueError(f"R2 probe parity mismatch vs embedding.json: max_diff={max_diff}")
    return r2_rows, r2_probes


def classical_estimators(texts):
    texts_arr = np.array(texts, dtype=object)
    texts_2d = texts_arr.reshape(-1, 1)

    word_char_lcr = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    ("word", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000), 0),
                    (
                        "char",
                        TfidfVectorizer(
                            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=15000
                        ),
                        0,
                    ),
                ],
                transformer_weights={"word": 1.0, "char": 0.5},
            ),
        ),
        ("nblcr", LogCountRatioNorm(alpha=1.0)),
    ])

    return {
        "C1_nblr_norm": (texts_arr, _make_nblr_base()),
        "C2_bns_lr": (
            texts_arr,
            Pipeline([
                ("tfidf", TfidfVectorizer(binary=True, ngram_range=(1, 2), min_df=2, max_features=20000)),
                ("bns", BiNormalSeparationTransformer(top_k=6000, eps=5e-4, weight_mode="select_and_scale")),
                ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
            ]),
        ),
        "C3_rich_lexical_lr": (
            texts_2d,
            Pipeline([
                (
                    "feats",
                    ColumnTransformer(
                        [
                            ("word", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000), 0),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=15000
                                ),
                                0,
                            ),
                            ("discourse", make_pipeline(TextDiscourseExtractor(), StandardScaler()), 0),
                        ],
                        transformer_weights={"word": 1.0, "char": 0.5, "discourse": 0.15 / np.sqrt(16)},
                    ),
                ),
                ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=SEED)),
            ]),
        ),
        "C4_subspace_nblr": (
            texts_2d,
            Pipeline([
                ("vec", word_char_lcr),
                (
                    "clf",
                    BaggingClassifier(
                        estimator=LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
                        n_estimators=25,
                        max_features=0.6,
                        max_samples=0.85,
                        bootstrap=True,
                        random_state=SEED,
                        n_jobs=1,
                    ),
                ),
            ]),
        ),
        "C5_cnb_cal": (
            texts_arr,
            Pipeline([
                ("tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000)),
                ("clf", ComplementNB(alpha=0.5, norm=True)),
            ]),
        ),
    }


def add_classical_blends(raw_preds):
    blend_inputs = ("C1_nblr_norm", "C3_rich_lexical_lr", "C4_subspace_nblr", "C5_cnb_cal")
    raw_preds["C6_classical_blend"] = prob_mean(raw_preds, blend_inputs)
    raw_preds["C6_classical_logit_blend"] = logit_mean(raw_preds, blend_inputs)


def run_track_classical(data: dict) -> dict:
    print("\n=== TRACK 1: Purely Classical ML (Zero DL, Text-Only) ===", flush=True)
    r1_rows, r1_probes = _verify_r1_parity(data)
    models_spec = classical_estimators(data["all_texts"])

    raw_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {"R1": (r1_rows, r1_probes)}
    timings: dict[str, float] = {}
    for name, (X_in, est) in models_spec.items():
        print(f"  Fitting {name} ...", flush=True)
        rows_p, probes_p, sec = fit_calibrated_cv(est, X_in, data, ensemble=True)
        raw_preds[name] = (rows_p, probes_p)
        timings[name] = sec

    add_classical_blends(raw_preds)

    evaluated = {
        name: evaluate_model(name, rp[0], rp[1], data)
        for name, rp in raw_preds.items()
        if name != "R1"
    }
    return {
        "track": "classical",
        "official_test_scored": False,
        "seed": SEED,
        "primary_threshold": PRIMARY_THRESHOLD,
        "archive_sha256": pilot.ZIP_SHA256,
        "reference_sha256": data["ref_sha256"],
        "quarantined": data["quarantined"],
        "parity_verified": {"R1": True},
        "fit_seconds": timings,
        "models": evaluated,
        "predictions": {
            name: {"rows": rp[0].tolist(), "probes": rp[1].tolist()}
            for name, rp in raw_preds.items()
            if name != "R1"
        },
    }


def minilm_blocks(texts, mlm):
    n = len(texts)
    blocks = np.empty((n, 6), dtype=object)
    blocks[:, 0] = texts
    blocks[:, 1] = list(mlm["whole"])
    blocks[:, 2] = list(mlm["sent_mean"])
    blocks[:, 3] = list(mlm["sent_max"])
    blocks[:, 4] = list(mlm["sent_last"])
    blocks[:, 5] = mlm["sent_mats"]
    return blocks


def minilm_estimators():
    m1_pipe = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    ("word_tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000), 0),
                    (
                        "word_nblr",
                        make_pipeline(
                            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000),
                            LogCountRatioNorm(alpha=1.0),
                        ),
                        0,
                    ),
                    ("para_minilm", CommonComponentRemover(n_remove=1), 1),
                    ("sent_mean", StackDenseTransformer(), 2),
                    ("sent_max", StackDenseTransformer(), 3),
                    ("sent_last", StackDenseTransformer(), 4),
                    ("discourse", make_pipeline(TextDiscourseExtractor(), StandardScaler()), 0),
                ],
                transformer_weights={
                    "word_tfidf": 1.0,
                    "word_nblr": 0.7,
                    "para_minilm": 1.0,
                    "sent_mean": 1.0,
                    "sent_max": 1.0,
                    "sent_last": 0.5,
                    "discourse": 0.15 / np.sqrt(16),
                },
            ),
        ),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=SEED)),
    ])

    m2_pipe = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    ("para_minilm", CommonComponentRemover(n_remove=1), 1),
                    ("sent_mean", StackDenseTransformer(), 2),
                    ("sent_max", StackDenseTransformer(), 3),
                    ("sent_last", StackDenseTransformer(), 4),
                    ("mil", make_pipeline(SentenceMILFeaturizer(C=1.0), StandardScaler()), [1, 5]),
                    ("discourse", make_pipeline(TextDiscourseExtractor(), StandardScaler()), 0),
                ],
                transformer_weights={
                    "para_minilm": 1.0,
                    "sent_mean": 1.0,
                    "sent_max": 1.0,
                    "sent_last": 0.5,
                    "mil": 0.5 / np.sqrt(6),
                    "discourse": 0.15 / np.sqrt(16),
                },
                sparse_threshold=0.0,
            ),
        ),
        ("clf", SVC(C=1.5, kernel="rbf", gamma="scale")),
    ])

    m3_pipe = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    (
                        "lex_svd",
                        make_pipeline(
                            ColumnTransformer(
                                [
                                    ("w", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000), 0),
                                    (
                                        "c",
                                        TfidfVectorizer(
                                            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=15000
                                        ),
                                        0,
                                    ),
                                ],
                                transformer_weights={"w": 1.0, "c": 0.5},
                            ),
                            TruncatedSVD(n_components=150, random_state=SEED),
                            FunctionTransformer(_l2_normalize_rows),
                        ),
                        [0],
                    ),
                    ("para_minilm", CommonComponentRemover(n_remove=1), 1),
                    ("sent_mean", StackDenseTransformer(), 2),
                    ("sent_max", StackDenseTransformer(), 3),
                    ("sent_last", StackDenseTransformer(), 4),
                    ("mil", make_pipeline(SentenceMILFeaturizer(C=1.0), StandardScaler()), [1, 5]),
                    ("discourse", make_pipeline(TextDiscourseExtractor(), StandardScaler()), 0),
                ],
                transformer_weights={
                    "lex_svd": 1.0,
                    "para_minilm": 1.0,
                    "sent_mean": 1.0,
                    "sent_max": 1.0,
                    "sent_last": 0.5,
                    "mil": 0.5 / np.sqrt(6),
                    "discourse": 0.15 / np.sqrt(16),
                },
                sparse_threshold=0.0,
            ),
        ),
        (
            "clf",
            MLPClassifier(
                hidden_layer_sizes=(256,),
                activation="relu",
                alpha=1.0,
                max_iter=200,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=SEED,
            ),
        ),
    ])

    m4_pipe = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    (
                        "word_svd",
                        make_pipeline(
                            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000),
                            TruncatedSVD(n_components=64, random_state=SEED),
                        ),
                        0,
                    ),
                    ("para_pca", make_pipeline(StackDenseTransformer(), PCA(n_components=64, random_state=SEED)), 1),
                    ("sent_pca", make_pipeline(StackDenseTransformer(), PCA(n_components=32, random_state=SEED)), 3),
                    ("mil", SentenceMILFeaturizer(C=1.0), [1, 5]),
                    ("discourse", TextDiscourseExtractor(), 0),
                ],
                sparse_threshold=0.0,
            ),
        ),
        (
            "clf",
            HistGradientBoostingClassifier(
                max_iter=150,
                max_leaf_nodes=15,
                learning_rate=0.05,
                min_samples_leaf=25,
                l2_regularization=2.0,
                random_state=SEED,
            ),
        ),
    ])
    return [
        ("M1_swem_fusion_lr", m1_pipe, True),
        ("M1_cal_ablation_ensFalse", m1_pipe, False),
        ("M2_mil_dense_svm", m2_pipe, True),
        ("M3_widemlp_hybrid", m3_pipe, True),
        ("M4_gbdt_dense", m4_pipe, True),
    ]


def add_minilm_blends(raw_preds):
    diverse_inputs = ("C1_nblr_norm", "R2", "M1_swem_fusion_lr", "M2_mil_dense_svm", "M4_gbdt_dense")
    raw_preds["M5_minilm_diverse_mean"] = prob_mean(raw_preds, diverse_inputs)
    raw_preds["M6_minilm_diverse_logit"] = logit_mean(raw_preds, diverse_inputs)
    raw_preds["M7_minilm_recall_blend"] = prob_mean(
        raw_preds, ("R1", "R2", "M1_swem_fusion_lr", "M2_mil_dense_svm")
    )


def run_track_minilm(data: dict, data_dir: Path) -> dict:
    print("\n=== TRACK 2: Same Frozen MiniLM (1110a243) + Upgraded Classical Heads ===", flush=True)
    r1_rows, r1_probes = _verify_r1_parity(data)
    mlm = get_minilm_features(data["all_texts"], data_dir)
    r2_rows, r2_probes = _verify_r2_parity(data, mlm)

    blocks = minilm_blocks(data["all_texts"], mlm)
    texts_arr = np.array(data["all_texts"], dtype=object)
    c1_rows, c1_probes, c1_sec = fit_calibrated_cv(_make_nblr_base(), texts_arr, data, ensemble=True)

    raw_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "R1": (r1_rows, r1_probes),
        "R2": (r2_rows, r2_probes),
        "C1_nblr_norm": (c1_rows, c1_probes),
    }
    timings: dict[str, float] = {"C1_nblr_norm": c1_sec}

    for name, pipe, ens in minilm_estimators():
        print(f"  Fitting {name} (ensemble={ens}) ...", flush=True)
        rows_p, probes_p, sec = fit_calibrated_cv(pipe, blocks, data, ensemble=ens)
        raw_preds[name] = (rows_p, probes_p)
        timings[name] = sec

    add_minilm_blends(raw_preds)

    keep_names = [
        "M1_swem_fusion_lr", "M1_cal_ablation_ensFalse", "M2_mil_dense_svm",
        "M3_widemlp_hybrid", "M4_gbdt_dense",
        "M5_minilm_diverse_mean", "M6_minilm_diverse_logit", "M7_minilm_recall_blend",
    ]
    evaluated = {name: evaluate_model(name, raw_preds[name][0], raw_preds[name][1], data) for name in keep_names}

    n_rows = len(data["labels"])
    trunc_counts = {reg: int(mlm["truncated"][idx].sum()) for reg, idx in data["regions"].items()}
    trunc_counts["probes"] = int(mlm["truncated"][n_rows:].sum())

    return {
        "track": "minilm",
        "official_test_scored": False,
        "seed": SEED,
        "primary_threshold": PRIMARY_THRESHOLD,
        "archive_sha256": pilot.ZIP_SHA256,
        "reference_sha256": data["ref_sha256"],
        "encoder": {"name": "all-MiniLM-L6-v2", "revision": minilm.REVISION, "sha256": minilm.MODEL_HASHES},
        "encode_seconds": mlm["encode_seconds"],
        "encode_from_cache": mlm["from_cache"],
        "truncated_whole": trunc_counts,
        "quarantined": data["quarantined"],
        "parity_verified": {"R1": True, "R2": True},
        "fit_seconds": timings,
        "models": evaluated,
        "predictions": {
            name: {"rows": raw_preds[name][0].tolist(), "probes": raw_preds[name][1].tolist()}
            for name in keep_names
        },
    }


def encoders_blocks(texts, bge, goemo):
    goemo_lin = np.hstack([goemo["whole_logits"], goemo["sent_max_probs"], goemo["sent_last_probs"]])
    goemo_tree = np.hstack([goemo["whole_probs"], goemo["sent_max_probs"], goemo["sent_last_probs"]])

    n = len(texts)
    blocks = np.empty((n, 8), dtype=object)
    blocks[:, 0] = texts
    blocks[:, 1] = list(bge["whole"])
    blocks[:, 2] = list(bge["sent_mean"])
    blocks[:, 3] = list(bge["sent_max"])
    blocks[:, 4] = list(bge["sent_last"])
    blocks[:, 5] = bge["sent_mats"]
    blocks[:, 6] = list(goemo_lin)
    blocks[:, 7] = list(goemo_tree)
    return blocks


def encoders_estimators():
    e1_pipe = Pipeline([
        ("bge", ColumnTransformer([("whole", StackDenseTransformer(), 1)], sparse_threshold=0.0)),
        ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
    ])
    e2_pipe = Pipeline([
        ("goemo", ColumnTransformer([("g", make_pipeline(StackDenseTransformer(), StandardScaler()), 6)], sparse_threshold=0.0)),
        ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
    ])
    e3_pipe = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    ("word_tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000), 0),
                    (
                        "word_nblr",
                        make_pipeline(
                            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000),
                            LogCountRatioNorm(alpha=1.0),
                        ),
                        0,
                    ),
                    ("goemo", make_pipeline(StackDenseTransformer(), StandardScaler()), 6),
                ],
                transformer_weights={"word_tfidf": 1.0, "word_nblr": 0.7, "goemo": 0.5 / np.sqrt(84)},
            ),
        ),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=SEED)),
    ])
    e4_pipe = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    ("word_tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000), 0),
                    (
                        "word_nblr",
                        make_pipeline(
                            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000),
                            LogCountRatioNorm(alpha=1.0),
                        ),
                        0,
                    ),
                    ("bge_whole", CommonComponentRemover(n_remove=1), 1),
                    ("bge_sent_mean", StackDenseTransformer(), 2),
                    ("bge_sent_max", StackDenseTransformer(), 3),
                    ("bge_sent_last", StackDenseTransformer(), 4),
                    ("goemo", make_pipeline(StackDenseTransformer(), StandardScaler()), 6),
                    ("discourse", make_pipeline(TextDiscourseExtractor(), StandardScaler()), 0),
                ],
                transformer_weights={
                    "word_tfidf": 1.0,
                    "word_nblr": 0.7,
                    "bge_whole": 1.0,
                    "bge_sent_mean": 1.0,
                    "bge_sent_max": 1.0,
                    "bge_sent_last": 0.5,
                    "goemo": 0.7 / np.sqrt(84),
                    "discourse": 0.15 / np.sqrt(16),
                },
            ),
        ),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=SEED)),
    ])
    e5_pipe = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    ("bge_whole", CommonComponentRemover(n_remove=1), 1),
                    ("bge_sent_mean", StackDenseTransformer(), 2),
                    ("bge_sent_max", StackDenseTransformer(), 3),
                    ("bge_sent_last", StackDenseTransformer(), 4),
                    ("goemo", make_pipeline(StackDenseTransformer(), StandardScaler()), 6),
                    ("mil", make_pipeline(SentenceMILFeaturizer(C=1.0), StandardScaler()), [1, 5]),
                    ("discourse", make_pipeline(TextDiscourseExtractor(), StandardScaler()), 0),
                ],
                transformer_weights={
                    "bge_whole": 1.0,
                    "bge_sent_mean": 1.0,
                    "bge_sent_max": 1.0,
                    "bge_sent_last": 0.5,
                    "goemo": 0.7 / np.sqrt(84),
                    "mil": 0.5 / np.sqrt(6),
                    "discourse": 0.15 / np.sqrt(16),
                },
                sparse_threshold=0.0,
            ),
        ),
        ("clf", SVC(C=1.5, kernel="rbf", gamma="scale")),
    ])
    e6_pipe = Pipeline([
        (
            "feats",
            ColumnTransformer(
                [
                    (
                        "word_svd",
                        make_pipeline(
                            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=15000),
                            TruncatedSVD(n_components=64, random_state=SEED),
                        ),
                        0,
                    ),
                    ("bge_pca", make_pipeline(StackDenseTransformer(), PCA(n_components=64, random_state=SEED)), 1),
                    ("goemo_probs", StackDenseTransformer(), 7),
                    ("mil", SentenceMILFeaturizer(C=1.0), [1, 5]),
                    ("discourse", TextDiscourseExtractor(), 0),
                ],
                sparse_threshold=0.0,
            ),
        ),
        (
            "clf",
            HistGradientBoostingClassifier(
                max_iter=150,
                max_leaf_nodes=15,
                learning_rate=0.05,
                min_samples_leaf=25,
                l2_regularization=2.0,
                random_state=SEED,
            ),
        ),
    ])
    return [
        ("E1_bge_lr", e1_pipe),
        ("E2_goemo_lr", e2_pipe),
        ("E3_lexical_goemo_lr", e3_pipe),
        ("E4_bge_goemo_fusion_lr", e4_pipe),
        ("E5_bge_goemo_svm", e5_pipe),
        ("E6_bge_goemo_gbdt", e6_pipe),
    ]


def add_encoders_blends(raw_preds):
    raw_preds["E7_bge_r1_mean"] = prob_mean(raw_preds, ("R1", "E1_bge_lr"))
    raw_preds["E8_lexgoemo_bge_mean"] = prob_mean(raw_preds, ("E3_lexical_goemo_lr", "E1_bge_lr"))
    tri_inputs = (
        "C1_nblr_norm", "E1_bge_lr", "E2_goemo_lr",
        "E4_bge_goemo_fusion_lr", "E5_bge_goemo_svm", "E6_bge_goemo_gbdt",
    )
    raw_preds["E9_tri_view_mean"] = prob_mean(raw_preds, tri_inputs)
    raw_preds["E10_tri_view_logit"] = logit_mean(raw_preds, tri_inputs)
    raw_preds["E11_all_encoders_blend"] = prob_mean(
        raw_preds,
        ("R1", "R2", "E1_bge_lr", "E4_bge_goemo_fusion_lr", "E5_bge_goemo_svm", "E6_bge_goemo_gbdt"),
    )


def run_track_encoders(data: dict, data_dir: Path, offline: bool) -> dict:
    print("\n=== TRACK 3: Upgraded Frozen Encoders (BGE-small + GoEmotions) + Classical ML ===", flush=True)
    r1_rows, r1_probes = _verify_r1_parity(data)
    mlm = get_minilm_features(data["all_texts"], data_dir)
    r2_rows, r2_probes = _verify_r2_parity(data, mlm)

    bge = get_bge_features(data["all_texts"], data_dir, offline)
    goemo = get_goemotions_features(data["all_texts"], data_dir, offline)

    blocks = encoders_blocks(data["all_texts"], bge, goemo)
    texts_arr = np.array(data["all_texts"], dtype=object)
    c1_rows, c1_probes, c1_sec = fit_calibrated_cv(_make_nblr_base(), texts_arr, data, ensemble=True)

    raw_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "R1": (r1_rows, r1_probes),
        "R2": (r2_rows, r2_probes),
        "C1_nblr_norm": (c1_rows, c1_probes),
    }
    timings: dict[str, float] = {"C1_nblr_norm": c1_sec}

    for name, pipe in encoders_estimators():
        print(f"  Fitting {name} ...", flush=True)
        rows_p, probes_p, sec = fit_calibrated_cv(pipe, blocks, data, ensemble=True)
        raw_preds[name] = (rows_p, probes_p)
        timings[name] = sec

    add_encoders_blends(raw_preds)

    keep_names = [
        "E1_bge_lr", "E2_goemo_lr", "E3_lexical_goemo_lr",
        "E4_bge_goemo_fusion_lr", "E5_bge_goemo_svm", "E6_bge_goemo_gbdt",
        "E7_bge_r1_mean", "E8_lexgoemo_bge_mean",
        "E9_tri_view_mean", "E10_tri_view_logit", "E11_all_encoders_blend",
    ]
    evaluated = {name: evaluate_model(name, raw_preds[name][0], raw_preds[name][1], data) for name in keep_names}

    n_rows = len(data["labels"])
    bge_trunc = {reg: int(bge["truncated"][idx].sum()) for reg, idx in data["regions"].items()}
    bge_trunc["probes"] = int(bge["truncated"][n_rows:].sum())
    go_trunc = {reg: int(goemo["truncated"][idx].sum()) for reg, idx in data["regions"].items()}
    go_trunc["probes"] = int(goemo["truncated"][n_rows:].sum())

    return {
        "track": "encoders",
        "official_test_scored": False,
        "seed": SEED,
        "primary_threshold": PRIMARY_THRESHOLD,
        "archive_sha256": pilot.ZIP_SHA256,
        "reference_sha256": data["ref_sha256"],
        "encoders": {
            "bge_small": {
                "manifest": bge["manifest"],
                "encode_seconds": bge["encode_seconds"],
                "from_cache": bge["from_cache"],
                "truncated_whole": bge_trunc,
            },
            "goemotions": {
                "manifest": goemo["manifest"],
                "encode_seconds": goemo["encode_seconds"],
                "from_cache": goemo["from_cache"],
                "truncated_whole": go_trunc,
                "label_names": goemo["label_names"],
                "sanity": goemo["sanity"],
            },
        },
        "quarantined": data["quarantined"],
        "parity_verified": {"R1": True, "R2": True},
        "fit_seconds": timings,
        "models": evaluated,
        "predictions": {
            name: {"rows": raw_preds[name][0].tolist(), "probes": raw_preds[name][1].tolist()}
            for name in keep_names
        },
    }


def _write_json_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def print_track_table(track_result: dict, op: str = "t035"):
    print(
        f"\n--- Track: {track_result['track']} [{op}] ---\n"
        f"{'Model':26s} {'t_B':>5s} {'F1 A':>7s} {'F1 anx':>7s} {'F1 ast':>7s} "
        f"{'astTP':>5s} {'astFP':>5s} {'AUC_A':>6s} {'AUC_ast':>7s} {'Bri_ast':>7s} {'ECE_ast':>7s} "
        f"{'Prb':>4s} {'Pass':>5s} {'WIN':>5s}"
    )
    for name, res in track_result["models"].items():
        d = res[op]
        a, anx, ast = d["regions"]["A"], d["regions"]["anxiety"], d["regions"]["assistance"]
        qpass = all(d["regions"][r]["quality_pass"] for r in ("A", "anxiety", "assistance"))
        win_tag = "WIN*" if d["strict_win_and_fp_lt40"] else ("WIN" if d["strict_win_vs_mean_lr"] else "-")
        print(
            f"{name:26s} {d['threshold_B']:5.3f} {a['macro_f1']:7.4f} {anx['macro_f1']:7.4f} {ast['macro_f1']:7.4f} "
            f"{ast['tp']:5d} {ast['fp']:5d} {a['roc_auc']:6.4f} {ast['roc_auc']:7.4f} "
            f"{ast['brier']:7.4f} {ast['ece5']:7.4f} {d['probes_pass']:2d}/10 "
            f"{str(qpass):>5s} {win_tag:>5s}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("all", "classical", "minilm", "encoders"), default="all")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/runs/embedding.json")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    archive = args.data_dir / "dreaddit.zip"
    data = load_development_dataset(archive, args.reference)
    tracks = ("classical", "minilm", "encoders") if args.track == "all" else (args.track,)

    summary = {
        "official_test_scored": False,
        "seed": SEED,
        "primary_threshold": PRIMARY_THRESHOLD,
        "archive_sha256": pilot.ZIP_SHA256,
        "reference_sha256": data["ref_sha256"],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "onnxruntime": ort.__version__,
            "tokenizers": tokenizers.__version__,
        },
        "source_sha256": {
            Path(p).name: pilot.digest(Path(p))
            for p in (__file__, pilot.__file__, minilm.__file__, pilot.PAIR_FILE)
        },
        "tracks": {},
    }

    with threadpool_limits(limits=1):
        for tr in tracks:
            if tr == "classical":
                res = run_track_classical(data)
            elif tr == "minilm":
                res = run_track_minilm(data, args.data_dir)
            else:
                res = run_track_encoders(data, args.data_dir, args.offline)

            out_path = args.output if (args.output and len(tracks) == 1) else (args.data_dir / "runs" / f"improvements_{tr}.json")
            _write_json_atomic(out_path, res)
            print(f"Saved {out_path}", flush=True)
            print_track_table(res, "t035")
            print_track_table(res, "t_A_cov")

            summary["tracks"][tr] = {k: v for k, v in res.items() if k != "predictions"}

    if args.output is None or args.track == "all":
        summary_path = args.output if (args.output and args.track == "all") else (args.data_dir / "runs" / "improvements_summary.json")
        if summary_path.is_file() and args.track != "all":
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["tracks"] = {**prev.get("tracks", {}), **summary["tracks"]}
        _write_json_atomic(summary_path, summary)
        print(f"\nSaved combined summary: {summary_path}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
