"""Compare the two historical artifacts and the three development tracks on official Dreaddit test."""

import argparse
import inspect
import json
import tempfile
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from docs.experiments import run_improvements as imp
from train_model import read_split


ROOT = imp.ROOT
THRESHOLDS = (0.50, 0.35)
FOCUS = ("C3_rich_lexical_lr", "M4_gbdt_dense", "E4_bge_goemo_fusion_lr", "E10_tri_view_logit")
ARTIFACTS = {
    "NB_original": ("stress_model.original.joblib", "previous"),
    "LR_Flask": ("stress_model.joblib", "optimized"),
}
ENCODER_PINS = {
    "bge": ("5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            "onnx/model.onnx", "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
            "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    "goemotions": ("90ee0c1c4796d370e68968687b8ba51fc11224f4",
                   "onnx/model_quantized.onnx", "0c1981c5b479674747911c8e2228f0c4ec90bf47bf66e830f7d4fc62be082958",
                   "90e2336a1cdacffe5d4328ab323aa9e5c33889026e4e4881323bebdeeb0e179d"),
}


def frozen_features(encoder, texts, data_dir, cache_dir):
    if encoder == "minilm":
        features = imp.get_minilm_features(texts, data_dir, cache_dir=cache_dir)
    else:
        extractor = {"bge": imp.get_bge_features, "goemotions": imp.get_goemotions_features}[encoder]
        features = extractor(texts, data_dir, offline=True, cache_dir=cache_dir)
        revision, filename, model_hash, tokenizer_hash = ENCODER_PINS[encoder]
        manifest = features["manifest"]
        if (manifest["revision"], manifest["file_sha256"][filename], manifest["file_sha256"]["tokenizer.json"]) != (
            revision, model_hash, tokenizer_hash
        ):
            raise ValueError(f"Unexpected {encoder} revision, model or tokenizer")
    # Use the archive precision for both a fresh extraction and a cache read.
    for name, values in features.items():
        if isinstance(values, np.ndarray) and values.dtype.kind == "f":
            features[name] = values.astype(np.float32).astype(np.float64)
    return features


def fit_all(train, test_texts, data_dir, scratch):
    train_texts = [row["text"] for row in train]
    labels = np.array([int(row["label"]) for row in train])
    groups = imp.pilot.linked_groups(train)
    folds = imp.pilot.checked_folds(labels, groups, 3)
    # The development blend helpers accept two prediction vectors (rows and probes).
    # Only the first is populated on official test, which has no authored probes.
    scores = {}

    def fit(name, estimator, x_train, x_test, ensemble=True):
        print(f"Fitting {name}", flush=True)
        cal = CalibratedClassifierCV(estimator, method="sigmoid", cv=folds, ensemble=ensemble, n_jobs=1)
        cal.fit(x_train, labels)
        scores[name] = (imp.pilot.probability(cal, x_test), np.empty(0))

    x_train = np.asarray(train_texts, dtype=object)
    x_test = np.asarray(test_texts, dtype=object)
    fit("R1", imp.pilot.estimator("lr", 1), x_train, x_test, ensemble=False)
    test_specs = imp.classical_estimators(test_texts)
    for name, (train_input, estimator) in imp.classical_estimators(train_texts).items():
        fit(name, estimator, train_input, test_specs[name][0])
    imp.add_classical_blends(scores)

    def make_blocks(split, texts, track):
        cache = scratch / split / "runs"
        if track == "minilm":
            features = frozen_features("minilm", texts, data_dir, cache)
            return imp.minilm_blocks(texts, features)
        bge = frozen_features("bge", texts, data_dir, cache)
        emotions = frozen_features("goemotions", texts, data_dir, cache)
        return imp.encoders_blocks(texts, bge, emotions)

    for track in ("minilm", "encoders"):
        train_input = make_blocks("train", train_texts, track)
        test_input = make_blocks("test", test_texts, track)
        if track == "minilm":
            r2 = LogisticRegression(C=1, max_iter=2000, random_state=imp.SEED)
            fit("R2", r2, np.stack(train_input[:, 1]), np.stack(test_input[:, 1]), ensemble=False)
            for name, estimator, ensemble in imp.minilm_estimators():
                fit(name, estimator, train_input, test_input, ensemble)
            imp.add_minilm_blends(scores)
        else:
            for name, estimator in imp.encoders_estimators():
                fit(name, estimator, train_input, test_input)
            imp.add_encoders_blends(scores)
        del train_input, test_input

    return {name: pair[0] for name, pair in scores.items() if name not in {"R1", "R2"}}


def run(data_dir, scratch, output):
    archive = data_dir / "dreaddit.zip"
    train = imp.pilot.load_train(archive)  # verifies the pinned archive digest
    with zipfile.ZipFile(archive) as z:
        test = read_split(z, "dreaddit-test.csv")
    if len(test) != 715 or len({r["id"] for r in test}) != len(test):
        raise ValueError("Unexpected official test IDs")
    if {r["post_id"] for r in train} & {r["post_id"] for r in test}:
        raise ValueError("Train and test share a post")
    test_texts = [row["text"] for row in test]
    norm = lambda text: " ".join(text.lower().split())
    train_texts = {norm(row["text"]) for row in train}
    clean = np.array([norm(text) not in train_texts for text in test_texts])
    if clean.sum() != 712:
        raise ValueError("Unexpected duplicate count")
    scores = fit_all(train, test_texts, data_dir, scratch)
    names_by_track = {prefix: [n for n in scores if n.startswith(prefix)] for prefix in "CME"}
    if [len(names_by_track[k]) for k in "CME"] != [7, 8, 11] or not set(FOCUS) <= scores.keys():
        raise ValueError("Incomplete candidate set")

    history = json.loads((ROOT / "model/metrics.json").read_text())
    y = np.array([int(r["label"]) for r in test])
    test_groups = imp.pilot.linked_groups(test)
    model_hashes = {}
    for name, (filename, historical_key) in ARTIFACTS.items():
        path = ROOT / "model" / filename
        model_hashes[name] = imp.pilot.digest(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            model = joblib.load(path)
        scores[name] = imp.pilot.probability(model, test_texts)
        native = model.predict(test_texts)
        if not np.array_equal(native, scores[name] >= 0.50):
            raise ValueError(f"{name} native predictions differ from its 0.50 cutoff")
        for mask, suffix in ((np.ones(len(y), dtype=bool), "_test"), (clean, "_deduplicated_test")):
            saved = history[historical_key + suffix]
            actual = imp.metrics_from_preds(y[mask], scores[name][mask], native[mask].astype(bool))
            if [[actual["tn"], actual["fp"]], [actual["fn"], actual["tp"]]] != saved["confusion_matrix"]:
                raise ValueError(f"{name} does not reproduce historical {suffix} confusion matrix")

    result = {}
    for name, probs in scores.items():
        if probs.shape != (len(y),) or not np.all(np.isfinite(probs) & (probs >= 0) & (probs <= 1)):
            raise ValueError(f"Invalid probabilities for {name}")
        result[name] = {}
        for t in THRESHOLDS:
            predicted = probs >= t
            by_set = {}
            for key, mask in (("all715", np.ones(len(y), dtype=bool)), ("clean712", clean)):
                met = imp.metrics_from_preds(y[mask], probs[mask], predicted[mask])
                if name in FOCUS:
                    met["paired_delta_macro_f1_ci95"] = {
                        ref: imp.paired_f1_ci_preds(y[mask], test_groups[mask], predicted[mask], scores[ref][mask] >= t)
                        for ref in ARTIFACTS
                    }
                by_set[key] = met
            result[name][f"{t:.2f}"] = by_set
    payload = {
        "official_test_scored": True, "external_set_c_scored": False,
        "train_rows": len(train), "test_rows": len(test), "train_test_post_overlap": 0,
        "train_test_duplicate_test_ids": [r["id"] for r, keep in zip(test, clean, strict=True) if not keep],
        "primary_thresholds": list(THRESHOLDS), "focus_chosen_on_development": list(FOCUS),
        "calibration": "sigmoid, 3 grouped folds within all official training rows",
        "inference": "frozen encoders batched separately within train and within test",
        "seed": imp.SEED, "archive_sha256": imp.pilot.digest(archive),
        "model_sha256": model_hashes, "encoder_pins": {"minilm": imp.minilm.REVISION, **ENCODER_PINS},
        "source_sha256": {Path(f).name: imp.pilot.digest(Path(f)) for f in (
            __file__, imp.__file__, imp.pilot.__file__, imp.minilm.__file__, inspect.getfile(read_split))},
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "onnxruntime": imp.ort.__version__,
                     "scipy": imp.scipy.__version__, "tokenizers": imp.tokenizers.__version__},
        "tracks": names_by_track, "metrics": result,
        "test_ids": [r["id"] for r in test], "p_stress_by_model": {n: p.tolist() for n, p in scores.items()},
    }
    imp._write_json_atomic(output, payload)
    print(f"Saved {len(scores)} models on {len(test)} test rows to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/official_test_715.json")
    args = parser.parse_args()
    # Fresh, split-specific caches avoid reusing any development text embeddings.
    with tempfile.TemporaryDirectory(prefix="dreaddit-official-") as scratch, threadpool_limits(1):
        run(args.data_dir, Path(scratch), args.output)


if __name__ == "__main__":
    main()
