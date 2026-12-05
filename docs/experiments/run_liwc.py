"""Evaluate R1 plus three LIWC features, alone and blended with MiniLM."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiment import ROOT, THRESHOLD, paired_f1_intervals, pilot


FEATURES = ('lex_liwc_Clout', 'lex_liwc_Tone', 'lex_liwc_i')
MODEL = 'R1_liwc'
LIWC_MEAN = 'mean_liwc_lr'
LIWC_FRACTIONS = {'mean_liwc_lr_25_75': .25, LIWC_MEAN: .50, 'mean_liwc_lr_75_25': .75}
REFERENCES = ('R1', 'mean_lr')
COMPARISONS = {
    'R1': (MODEL, 'R1'),
    'mean_lr': (MODEL, 'mean_lr'),
    **{f'{name}_vs_mean_lr': (name, 'mean_lr') for name in LIWC_FRACTIONS},
}
LIWC_WEIGHT = 1 / np.sqrt(len(FEATURES))


def predict(inputs, labels, groups, train, target):
    word_tfidf, lr = (step for _, step in pilot.estimator('lr', 1).steps)
    liwc_columns = list(range(1, 1 + len(FEATURES)))
    features = ColumnTransformer(
        [('word', word_tfidf, 0), ('liwc', StandardScaler(), liwc_columns)],
        transformer_weights={'liwc': LIWC_WEIGHT},
        sparse_threshold=1.0,
    )
    calibrated = CalibratedClassifierCV(
        make_pipeline(features, lr), method='sigmoid', ensemble=False,
        cv=pilot.checked_folds(labels[train], groups[train], 3), n_jobs=1,
    )
    calibrated.fit(inputs[train], labels[train])
    return pilot.probability(calibrated, inputs[target])


def run(archive, reference_path):
    rows = pilot.load_train(archive)
    groups = pilot.linked_groups(rows)
    held = np.array([row['subreddit'] in pilot.HELD_OUT for row in rows])
    keep = held | ~np.isin(groups, groups[held])
    rows = [row for row, include in zip(rows, keep, strict=True) if include]
    groups, held = groups[keep], held[keep]
    fit_rows, held_rows = np.flatnonzero(~held), np.flatnonzero(held)
    domains = np.array([row['subreddit'] for row in rows])
    labels = np.array([int(row['label']) for row in rows])
    folds = [
        (fit_rows[fit], fit_rows[valid])
        for fit, valid in pilot.checked_folds(labels[fit_rows], groups[fit_rows], 5)
    ]
    fold_ids = np.full(len(rows), -1)
    for fold, (_, valid) in enumerate(folds):
        fold_ids[valid] = fold

    identity = [
        (row['id'], str(group), row['subreddit'], int(label), int(fold) if fold >= 0 else None)
        for row, group, label, fold in zip(rows, groups, labels, fold_ids, strict=True)
    ]
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    saved = reference['predictions']
    keys = ('id', 'group', 'subreddit', 'label', 'fold')
    if (reference['threshold'], reference['seed'], reference['archive_sha256']) != (
        THRESHOLD, pilot.SEED, pilot.ZIP_SHA256
    ) or [tuple(record[key] for key in keys) for record in saved] != identity:
        raise ValueError('Embedding reference has a different threshold, seed, archive or split.')
    scores = {name: np.array([record['p1'][name] for record in saved]) for name in REFERENCES}
    r2_scores = np.array([record['p1']['R2'] for record in saved])
    if not np.allclose(scores['mean_lr'], (scores['R1'] + r2_scores) / 2, rtol=0, atol=1e-15):
        raise ValueError('Embedding reference does not contain the 50/50 mean of R1 and R2.')

    inputs = np.empty((len(rows), 1 + len(FEATURES)), dtype=object)
    inputs[:, 0] = [row['text'] for row in rows]
    liwc = np.array([[float(row[field]) for field in FEATURES] for row in rows])
    if not np.all(np.isfinite(liwc)):
        raise ValueError('Expected finite LIWC features for all passages.')
    inputs[:, 1:] = liwc

    scores[MODEL] = np.full(len(rows), np.nan)
    for fit, valid in [*folds, (fit_rows, held_rows)]:
        scores[MODEL][valid] = predict(inputs, labels, groups, fit, valid)
    ensembles = {}
    for name, liwc_fraction in LIWC_FRACTIONS.items():
        minilm_fraction = 1 - liwc_fraction
        scores[name] = liwc_fraction * scores[MODEL] + minilm_fraction * r2_scores
        ensembles[name] = {'model': name, 'inputs': [MODEL, 'R2'],
                           'weights': [liwc_fraction, minilm_fraction]}
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError('Expected finite probabilities for all evaluated passages.')

    regions = {'A': fit_rows, **{name: np.flatnonzero(domains == name) for name in pilot.HELD_OUT}}
    sets = {}
    for region, idx in regions.items():
        local = {name: probability[idx] for name, probability in scores.items()}
        truth = labels[idx]
        positive = truth == 1
        metrics = {name: pilot.metrics(truth, prob, THRESHOLD) for name, prob in local.items()}
        errors = {name: (prob >= THRESHOLD) != truth for name, prob in local.items()}
        intervals = {name: paired_f1_intervals(truth, groups[idx], local, name) for name in REFERENCES}
        compared = {}
        for name, (candidate, baseline) in COMPARISONS.items():
            fixed = errors[baseline] & ~errors[candidate]
            introduced = ~errors[baseline] & errors[candidate]
            compared[name] = {
                'delta_macro_f1': metrics[candidate]['macro_f1'] - metrics[baseline]['macro_f1'],
                'delta_macro_f1_ci95': intervals[baseline][candidate],
                'fixed_fn': int((fixed & positive).sum()),
                'new_fn': int((introduced & positive).sum()),
                'fixed_fp': int((fixed & ~positive).sum()),
                'new_fp': int((introduced & ~positive).sum()),
            }
        sets[region] = {'n': len(idx), 'metrics': metrics, 'compared': compared}

    return {
        'threshold': THRESHOLD, 'seed': pilot.SEED, 'features': FEATURES,
        'liwc_weight_after_standardization': LIWC_WEIGHT,
        'ensemble': ensembles[LIWC_MEAN], 'ensembles': ensembles,
        'reference_sha256': pilot.digest(reference_path), 'archive_sha256': pilot.ZIP_SHA256,
        'quarantined': int((~keep).sum()), 'official_test_scored': False,
        'sets': sets,
        'predictions': [
            dict(zip(keys, item, strict=True), p1={name: float(p[i]) for name, p in scores.items()})
            for i, item in enumerate(identity)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'data/dreaddit.zip')
    parser.add_argument('--reference', type=Path, default=ROOT / 'data/runs/embedding.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/runs/liwc.json')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = run(args.archive, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False) + '\n', encoding='utf-8')
    for domain, summary in result['sets'].items():
        for name, metric in summary['metrics'].items():
            print(f"{domain:10s} {name:18s} macro-F1={metric['macro_f1']:.4f} "
                  f"TP={metric['tp']:3d} FN={metric['fn']:3d} FP={metric['fp']:3d}")
    print(f'Full results: {args.output}')


if __name__ == '__main__':
    main()
