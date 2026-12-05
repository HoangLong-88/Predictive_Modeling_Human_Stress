"""Reproduce the Dreaddit comparison of frozen embeddings and classical classifiers."""

import argparse
import json
import os
import platform
import re
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime
import scipy
import sklearn
import tokenizers
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, normalize
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from docs.experiments import run_challenge as pilot
from docs.experiments import run_r2 as minilm

ROOT = Path(__file__).resolve().parent
ARCHIVE_URL = 'https://www.cs.columbia.edu/~eturcan/data/dreaddit.zip'
ENCODER_URL = f'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{minilm.REVISION}'
THRESHOLD = minilm.PRIMARY
MODELS = ('R1', 'R2', 'fusion_lr', 'sentence_fusion_lr', 'embedding_svm', 'mean_lr')
STACK_INPUTS = ('sentence_fusion_lr', 'mean_lr')
STACK_BASES = ('R1', 'R2', *STACK_INPUTS)
STACK_MODELS = ('original_unigram', *STACK_BASES, 'stacking_lr')


def fetch(path, url, expected, offline):
    """Download missing public assets, verifying the digest before making them visible."""
    if path.is_file():
        if pilot.digest(path) != expected:
            raise ValueError(f'Checksum mismatch at {path}. Expected SHA-256 {expected}.')
        return
    if offline:
        raise FileNotFoundError(f'Missing {path}. Run once without --offline to download it.')
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {path.name} ...', flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with urlopen(url, timeout=90) as source, tmp.open('wb') as destination:
            shutil.copyfileobj(source, destination)
        if pilot.digest(tmp) != expected:
            raise ValueError(f'Checksum mismatch downloading {url}')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def get_inputs(data_dir, offline):
    archive = data_dir / 'dreaddit.zip'
    folder = data_dir / f'minilm-{minilm.REVISION[:8]}'
    fetch(archive, ARCHIVE_URL, pilot.ZIP_SHA256, offline)
    for name, digest in minilm.MODEL_HASHES.items():
        fetch(folder / name, f'{ENCODER_URL}/{name}', digest, offline)
    return archive, folder


def features(texts, folder):
    # Each embedding depends only on the text and the fixed encoder.
    sentences = [[s for s in re.split(r'(?<=[.!?])\s+|[\r\n]+', text.strip()) if s]
                 for text in texts]
    unique = dict.fromkeys(texts)
    for parts in sentences:
        unique.update(dict.fromkeys(parts))
    lookup = {text: i for i, text in enumerate(unique)}
    encoded, truncated = minilm.encode(list(unique), folder)
    whole = encoded[[lookup[t] for t in texts]]
    pooled = normalize(np.stack([encoded[[lookup[s] for s in parts]].max(axis=0)
                                 for parts in sentences]))
    # Three columns of records let sklearn slice rows before fitting each fold's vocabulary.
    blocks = np.empty((len(texts), 3), dtype=object)
    blocks[:, 0] = texts
    blocks[:, 1] = list(whole)
    blocks[:, 2] = list(pooled)
    return blocks, truncated[[lookup[t] for t in texts]]


def classifiers():
    tfidf, lr = [step for _, step in pilot.estimator('lr', 1).steps]
    unigram = pilot.estimator('lr_unigram', 1).steps[0][1]
    word = ('word', tfidf, 0)
    paragraph = ('paragraph', FunctionTransformer(np.stack), 1)
    sentence = ('sentence', FunctionTransformer(np.stack), 2)
    svm = SVC(C=1, kernel='rbf', gamma='scale')
    return {
        'original_unigram': make_pipeline(ColumnTransformer([('word', unigram, 0)]), lr),
        'R1': make_pipeline(ColumnTransformer([word]), lr),
        'R2': make_pipeline(ColumnTransformer([paragraph]), lr),
        'fusion_lr': make_pipeline(ColumnTransformer([word, paragraph]), lr),
        'sentence_fusion_lr': make_pipeline(ColumnTransformer([word, paragraph, sentence]), lr),
        'embedding_svm': make_pipeline(ColumnTransformer([paragraph]), svm),
    }


def score_fold(x, labels, groups, train, target, scores):
    inner = pilot.checked_folds(labels[train], groups[train], 3)
    for name, base in classifiers().items():
        if name not in scores:
            continue
        model = CalibratedClassifierCV(base, method='sigmoid', cv=inner, ensemble=False, n_jobs=1)
        model.fit(x[train], labels[train])
        scores[name][target] = pilot.probability(model, x[target])
    scores['mean_lr'][target] = (scores['R1'][target] + scores['R2'][target]) / 2


def stack_columns(scores, indices):
    return np.column_stack([scores[name][indices] for name in STACK_INPUTS])


def crossfit_stack_inputs(x, labels, groups):
    """Build each training row of the meta model with its entire post group held out."""
    scores = {name: np.full(len(labels), np.nan) for name in STACK_BASES}
    for fit, valid in pilot.checked_folds(labels, groups, 5):
        score_fold(x, labels, groups, fit, valid, scores)
    return stack_columns(scores, slice(None))


def score_stack(meta_x, meta_y, scores, target):
    model = LogisticRegression(C=1, max_iter=2000, random_state=pilot.SEED)
    model.fit(meta_x, meta_y)
    scores['stacking_lr'][target] = pilot.probability(model, stack_columns(scores, target))
    return {'n': len(meta_y), 'coef': model.coef_[0].tolist(), 'intercept': model.intercept_.item()}


def paired_f1_intervals(y, groups, scores, reference='R1'):
    # Draw the same linked posts for all models and retain all passages of each drawn post.
    unique, group = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(pilot.SEED).integers(len(unique), size=(1000, len(unique)))
    bootstrap = {}
    for name, p in scores.items():
        codes = 2 * y + (p >= THRESHOLD)
        counts = np.stack([np.bincount(group, weights=codes == i, minlength=len(unique))
                           for i in range(4)], axis=1)
        tn, fp, fn, tp = counts[draws].sum(axis=1).T
        bootstrap[name] = (tn / np.maximum(1, 2*tn + fp + fn)
                           + tp / np.maximum(1, 2*tp + fp + fn))
    return {name: np.quantile(values - bootstrap[reference], [.025, .975]).tolist()
            for name, values in bootstrap.items()}


def run(archive, folder, *, stacking=False):
    rows = pilot.load_train(archive)
    groups = pilot.linked_groups(rows)
    held = np.array([r['subreddit'] in pilot.HELD_OUT for r in rows])
    keep = held | ~np.isin(groups, groups[held])
    rows = [r for r, kept in zip(rows, keep, strict=True) if kept]
    groups, held = groups[keep], held[keep]
    a, b = np.flatnonzero(~held), np.flatnonzero(held)
    assert not set(groups[a]).intersection(groups[b])
    y = np.array([int(r['label']) for r in rows])
    domains = np.array([r['subreddit'] for r in rows])
    regions = {'A': a, **{name: b[domains[b] == name] for name in pilot.HELD_OUT}}
    pairs = json.loads(pilot.PAIR_FILE.read_text(encoding='utf-8'))
    texts = [r['text'] for r in rows] + [text for pair in pairs for _, text in pair['cases']]
    probes = np.arange(len(rows), len(texts))
    print(f'Encoding {len(rows)} passages and {len(probes)} probe texts on CPU ...', flush=True)
    x, truncated = features(texts, folder)

    models = STACK_MODELS if stacking else MODELS
    reference = 'original_unigram' if stacking else 'R1'
    scores = {name: np.full(len(texts), np.nan) for name in models}
    meta_fits = {}
    fold_ids = np.full(len(rows), -1)
    prior = np.full(len(rows), y[a].mean())
    for fold, (fit, valid) in enumerate(pilot.checked_folds(y[a], groups[a], 5)):
        print(f'Grouped fold {fold + 1}/5', flush=True)
        score_fold(x, y, groups, a[fit], a[valid], scores)
        if stacking:
            train = a[fit]
            meta_x = crossfit_stack_inputs(x[train], y[train], groups[train])
            meta_fits[str(fold)] = score_stack(meta_x, y[train], scores, a[valid])
        fold_ids[a[valid]] = fold
        prior[a[valid]] = y[a[fit]].mean()
    print('Refitting on A and evaluating both held communities ...', flush=True)
    target = np.concatenate([b, probes])
    score_fold(x, y, groups, a, target, scores)
    if stacking:
        # The five outer fits already supplied group-held-out base predictions for every A row.
        meta_fits['full_A'] = score_stack(stack_columns(scores, a), y[a], scores, target)
    assert (fold_ids[a] >= 0).all() and all(np.isfinite(p).all() for p in scores.values())

    sets = {}
    for region, idx in regions.items():
        local = {name: p[idx] for name, p in scores.items()}
        ci = paired_f1_intervals(y[idx], groups[idx], local, reference)
        metrics = {name: pilot.metrics(y[idx], p, THRESHOLD) for name, p in local.items()}
        prior_metrics = pilot.metrics(y[idx], prior[idx], THRESHOLD)
        for name, values in metrics.items():
            values.update(delta_f1=values['macro_f1'] - metrics[reference]['macro_f1'],
                          delta_f1_ci95=ci[name], quality_pass=pilot.passes(values, prior_metrics))
        sets[region] = {'n': len(idx), 'groups': len(set(groups[idx])), 'positive': int(y[idx].sum()),
                        'truncated_passages': int(truncated[idx].sum()), 'prior_brier': prior_metrics['brier'],
                        'models': metrics}

    goal = {name: all(s['models'][name]['delta_f1'] > 0 for s in sets.values())
            and sets['assistance']['models'][name]['recall_1'] >= .80 for name in models}
    checks = {name: pilot.check_pairs(pairs, p[probes], THRESHOLD) for name, p in scores.items()}
    predictions = [dict(id=r['id'], group=g, subreddit=r['subreddit'], label=int(label),
                        fold=int(fold) if fold >= 0 else None,
                        p1={name: float(p[i]) for name, p in scores.items()})
                   for i, (r, g, label, fold) in enumerate(zip(rows, groups, y, fold_ids, strict=True))]
    settings = {'primary': 'stacking_lr', 'meta_inputs': STACK_INPUTS,
                'meta_fits': meta_fits} if stacking else {'primary': 'fusion_lr'}
    return {**settings, 'threshold': THRESHOLD, 'seed': pilot.SEED, 'reference': reference, 'goal': goal,
            'archive_sha256': pilot.ZIP_SHA256, 'encoder_revision': minilm.REVISION,
            'encoder_sha256': minilm.MODEL_HASHES, 'quarantined': int((~keep).sum()),
            'official_test_scored': False, 'external_evaluation': None,
            'source_sha256': {Path(p).name: pilot.digest(Path(p)) for p in
                              (__file__, pilot.__file__, minilm.__file__, pilot.PAIR_FILE)},
            'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                         'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
                         'onnxruntime': onnxruntime.__version__, 'tokenizers': tokenizers.__version__},
            'sets': sets, 'probes': checks, 'predictions': predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--offline', action='store_true', help='require all verified inputs locally')
    parser.add_argument('--stacking', action='store_true', help='compare nested LR stacking with the original unigram LR')
    parser.add_argument('--output', type=Path, help='JSON results (default: DATA-DIR/runs/{embedding,stacking}.json)')
    args = parser.parse_args()
    archive, folder = get_inputs(args.data_dir, args.offline)
    with threadpool_limits(limits=1):
        result = run(archive, folder, stacking=args.stacking)
    filename = 'stacking.json' if args.stacking else 'embedding.json'
    out = args.output or args.data_dir / 'runs' / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False, mode='w', encoding='utf-8') as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps(result, allow_nan=False) + '\n', encoding='utf-8')
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{'Model':20s} {'F1 A':>8s} {'anxiety':>8s} {'assist.':>8s} {'recall*':>8s} {'TP*':>5s} {'FP*':>5s}  Goal")
    for name in result['goal']:
        a, anxiety, assist = [result['sets'][k]['models'][name] for k in ('A', *pilot.HELD_OUT)]
        print(f"{name:20s} {a['macro_f1']:8.4f} {anxiety['macro_f1']:8.4f} {assist['macro_f1']:8.4f} "
              f"{assist['recall_1']:8.1%} {assist['tp']:5d} {assist['fp']:5d}  {result['goal'][name]}")
    print(f"* assistance. Goal compares macro-F1 with {result['reference']}. Full results: {out}")


if __name__ == '__main__':
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    main()
