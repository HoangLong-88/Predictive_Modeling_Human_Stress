"""Development-only Dreaddit pilot; never opens a test split or a deployment model."""

import argparse
import csv
import hashlib
import io
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits


SEED = 42
ZIP_SHA256 = '6c7d8859764231cca47410d6995d8941ac45b08a446a561923fd73b34f3f61cb'
HELD_OUT = ('anxiety', 'assistance')
GRID = {'prior': [0], 'nb': [0.5, 1], 'lr': [1, 4], 'lr_unigram': [1],
        'linear_svm': [1, 4], 'binary_svm': [1], 'nb_svm': [1, 4],
        'lsa_linear': [1, 4], 'lsa_rbf': [1, 4]}
CANDIDATES = ('nb', 'lr', 'linear_svm', 'nb_svm', 'lsa_rbf')
THRESHOLDS = (0.35, 0.40, 0.45, 0.50, 0.55)
LIMITS = {'min_per_class': 30, 'recall_1': 0.80, 'precision_1': 0.55, 'max_ece5': 0.10}
PAIR_FILE = Path(__file__).with_name('challenge_pairs.json')


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def load_train(archive_path):
    if digest(archive_path) != ZIP_SHA256:
        raise ValueError('Unexpected Dreaddit archive hash; no split was opened')
    with zipfile.ZipFile(archive_path) as archive, archive.open('dreaddit-train.csv') as source:
        rows = list(csv.DictReader(io.TextIOWrapper(source, encoding='utf-8-sig')))
    if len(rows) != 2838 or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Unexpected train IDs')
    return rows


def linked_groups(rows):
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for row in rows:
        text_key = 'text:' + ' '.join(row['text'].lower().split())
        parents[root(text_key)] = root('post:' + row['post_id'])
    return np.array([root('post:' + row['post_id']) for row in rows])


def checked_folds(labels, groups, count):
    splitter = StratifiedGroupKFold(count, shuffle=True, random_state=SEED)
    splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
    assert np.array_equal(np.sort(np.concatenate([valid for _, valid in splits])), np.arange(len(labels)))
    for fit, valid in splits:
        assert not set(groups[fit]).intersection(groups[valid])
        assert len(np.unique(labels[fit])) == len(np.unique(labels[valid])) == 2
    return splits


class LogCountRatio(TransformerMixin, BaseEstimator):
    def fit(self, features, labels):
        positive = 1.0 + np.asarray(features[labels == 1].sum(axis=0)).ravel()
        negative = 1.0 + np.asarray(features[labels == 0].sum(axis=0)).ravel()
        self.ratio_ = np.log((positive / positive.sum()) / (negative / negative.sum()))
        return self

    def transform(self, features):
        return features.multiply(self.ratio_).tocsr()


def estimator(family, strength):
    options = dict(ngram_range=(1, 1) if family == 'lr_unigram' else (1, 2),
                   min_df=2, max_features=5000)
    if family == 'prior':
        return DummyClassifier(strategy='prior')
    linear = LinearSVC(C=strength, random_state=SEED, max_iter=5000)
    if family in ('binary_svm', 'nb_svm'):
        weights = [LogCountRatio()] if family == 'nb_svm' else []
        return make_pipeline(CountVectorizer(binary=True, **options), *weights, linear)
    vectorizer = TfidfVectorizer(sublinear_tf=True, **options)
    if family.startswith('lsa_'):
        return make_pipeline(vectorizer, TruncatedSVD(n_components=100, random_state=SEED),
                             Normalizer(), SVC(C=strength, kernel=family.split('_')[1], gamma='scale'))
    if family == 'nb':
        return make_pipeline(vectorizer, MultinomialNB(alpha=strength))
    if family in ('lr', 'lr_unigram'):
        return make_pipeline(vectorizer, LogisticRegression(C=strength, max_iter=2000, random_state=SEED))
    return make_pipeline(vectorizer, linear)


def probability(model, texts):
    return model.predict_proba(texts)[:, list(model.classes_).index(1)]


def fit_predict(family, strength, texts, labels, groups, target):
    base = estimator(family, strength)
    if family == 'prior':
        return probability(base.fit(texts, labels), target), None
    model = CalibratedClassifierCV(base, method='sigmoid', ensemble=False,
                                   cv=checked_folds(labels, groups, 3), n_jobs=1)
    model.fit(texts, labels)
    fitted_base = model.calibrated_classifiers_[0].estimator
    native = probability(fitted_base, target) if hasattr(fitted_base, 'predict_proba') else None
    return probability(model, target), native


def reliability(labels, scores):
    assert len(labels) == len(scores) and np.all((scores >= 0) & (scores <= 1))
    indices = np.minimum((scores * 5).astype(int), 4)
    bins, error = [], 0.0
    for index in range(5):
        selected = indices == index
        count = int(selected.sum())
        mean, observed = (float(scores[selected].mean()), float(labels[selected].mean())) if count else (None, None)
        bins.append({'n': count, 'mean_p': mean, 'observed_1': observed})
        if count:
            error += count * abs(mean - observed)
    return bins, error / len(labels)


def metrics(labels, scores, threshold=0.50):
    predicted = scores >= threshold
    negative, positive = labels == 0, labels == 1
    tn, fp = int((negative & ~predicted).sum()), int((negative & predicted).sum())
    fn, tp = int((positive & ~predicted).sum()), int((positive & predicted).sum())
    f1_0, f1_1 = 2*tn/max(1, 2*tn+fp+fn), 2*tp/max(1, 2*tp+fp+fn)
    return {'n': len(labels), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'accuracy': (tn+tp)/len(labels), 'macro_f1': (f1_0+f1_1)/2,
            'precision_0': tn/max(1, tn+fn), 'recall_0': tn/max(1, tn+fp), 'f1_0': f1_0,
            'precision_1': tp/max(1, tp+fp), 'recall_1': tp/max(1, tp+fn), 'f1_1': f1_1,
            'brier': float(np.mean((scores-labels)**2)), 'ece5': reliability(labels, scores)[1]}


def passes(values, prior):
    return (min(values['tn']+values['fp'], values['tp']+values['fn']) >= LIMITS['min_per_class']
            and values['recall_1'] >= LIMITS['recall_1'] and values['precision_1'] >= LIMITS['precision_1']
            and values['ece5'] <= LIMITS['max_ece5'] and values['brier'] < prior['brier'])


def group_intervals(labels, scores, groups, threshold):
    unique, inverse = np.unique(groups, return_inverse=True)
    columns = (np.ones(len(labels)), labels, labels * (scores >= threshold), (scores-labels)**2)
    totals = np.column_stack([np.bincount(inverse, weights=column) for column in columns])
    draws = np.random.default_rng(SEED).integers(len(unique), size=(1000, len(unique)))
    count, positive, true_positive, squared_loss = totals[draws].sum(axis=1).T
    return {'recall_1': np.quantile(true_positive[positive > 0]/positive[positive > 0], [.025,.975]).tolist(),
            'brier': np.quantile(squared_loss/count, [.025,.975]).tolist()}


def check_pairs(pairs, scores, threshold):
    result = {}
    for pair, values in zip(pairs, scores.reshape(-1, 2), strict=True):
        labels = np.array([label for label, _ in pair['cases']])
        correct = np.array_equal(values >= threshold, labels)
        if pair['type'] == 'contrast':
            expected = values[labels == 1].item() > values[labels == 0].item()
        else:
            expected = abs(values[0]-values[1]) <= 0.10
        result[pair['id']] = {'pass': bool(correct and expected), 'p1': values.tolist()}
    return result


def run(archive_path, output):
    rows = load_train(archive_path)
    texts = np.array([row['text'] for row in rows], dtype=object)
    labels = np.array([int(row['label']) for row in rows])
    groups = linked_groups(rows)
    communities = np.array([row['subreddit'] for row in rows])
    challenge = np.flatnonzero(np.isin(communities, HELD_OUT))
    development = np.flatnonzero(~np.isin(groups, groups[challenge]))
    assert not set(groups[development]).intersection(groups[challenge])
    splits = checked_folds(labels[development], groups[development], 5)
    fold_ids = np.full(len(development), -1)
    for fold, (_, valid) in enumerate(splits):
        fold_ids[valid] = fold
    pairs = json.loads(PAIR_FILE.read_text(encoding='utf-8'))
    probes = [text for pair in pairs for _, text in pair['cases']]
    normalize = lambda text: ' '.join(text.lower().split())
    assert not set(map(normalize, probes)).intersection(map(normalize, texts))
    target = np.concatenate([texts[challenge], probes])
    assert len(set(map(normalize, probes))) == 2 * len(pairs)
    output.mkdir(parents=True, exist_ok=False)
    role_rows = {'A': development, 'B_real': challenge,
                 **{source: challenge[communities[challenge] == source] for source in HELD_OUT}}
    manifest = {'zip_sha256': ZIP_SHA256, 'code_sha256': digest(Path(__file__)),
                'pairs_sha256': digest(PAIR_FILE), 'python': platform.python_version(),
                'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
                'seed': SEED, 'challenge_subreddits': HELD_OUT, 'grid': GRID, 'thresholds': THRESHOLDS,
                'limits': LIMITS, 'quarantined': len(rows)-len(development)-len(challenge),
                'partitions': {role: {'n': len(indices), 'n1': int(labels[indices].sum()),
                                      'groups': len(set(groups[indices]))} for role, indices in role_rows.items()},
                'fold_counts': np.bincount(fold_ids).tolist(), 'official_test_scored': False}
    grid_results, best, real_probs, r0 = {}, {}, {}, {}
    with (output / 'development.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('id', 'group', 'subreddit', 'set', 'fold', 'model', 'label', 'p1', 'native_p1'))

        def save_scores(indices, role, folds, name, probabilities, native):
            for local, original in enumerate(indices):
                writer.writerow((rows[original]['id'], groups[original], communities[original], role,
                                 folds[local] if folds is not None else '', name, labels[original],
                                 probabilities[local], '' if native is None else native[local]))

        for family, strengths in GRID.items():
            trials = []
            for strength in strengths:
                name = f'{family}:{strength:g}'
                oof, raw = np.full(len(development), np.nan), np.full(len(development), np.nan)
                fold_f1 = []
                for fit, valid in splits:
                    trained, held = development[fit], development[valid]
                    calibrated, native = fit_predict(family, strength, texts[trained], labels[trained],
                                                     groups[trained], texts[held])
                    oof[valid] = calibrated
                    if native is not None:
                        raw[valid] = native
                    fold_f1.append(metrics(labels[held], calibrated)['macro_f1'])
                counts = metrics(labels[development], oof)
                raw = raw if np.all(np.isfinite(raw)) else None
                grid_results[name] = {'fold_macro_f1': fold_f1, 'mean_fold_f1': float(np.mean(fold_f1)),
                                      'sd_fold_f1': float(np.std(fold_f1, ddof=1)), 'oof': counts}
                save_scores(development, 'A', fold_ids, name, oof, raw)
                rank = (-float(np.mean(fold_f1)), -counts['recall_1'], counts['brier'], strength, family)
                trials.append((rank, name, strength, oof, raw))
            best[family] = min(trials, key=lambda item: item[0])
        shortlist = sorted(CANDIDATES, key=lambda family: best[family][0])[:2]

        for family, (_, name, strength, oof, raw) in best.items():
            all_scores, native = fit_predict(family, strength, texts[development], labels[development],
                                             groups[development], target)
            real = all_scores[:len(challenge)]
            save_scores(challenge, 'B_real', None, name, real, native)
            by_role = {'A': oof, 'B_real': real, **{source: real[communities[challenge] == source]
                                                   for source in HELD_OUT}}
            real_probs[family] = by_role
            raw_real = {} if native is None else {'A': raw, 'B_real': native[:len(challenge)],
                       **{source: native[:len(challenge)][communities[challenge] == source] for source in HELD_OUT}}
            r0[family] = {'config': name, 'sets': {}, 'pairs': check_pairs(pairs, all_scores[len(challenge):], .5)}
            for role, indices in role_rows.items():
                values = metrics(labels[indices], by_role[role])
                values['bins'] = reliability(labels[indices], by_role[role])[0]
                if role in raw_real:
                    before = metrics(labels[indices], raw_real[role])
                    values['native'] = {key: before[key] for key in ('brier', 'ece5')}
                if family in shortlist:
                    values['group_ci95'] = group_intervals(labels[indices], by_role[role], groups[indices], .50)
                r0[family]['sets'][role] = values

    r1, eligible = [], []
    for family in shortlist:
        for threshold in THRESHOLDS:
            slices = {role: metrics(labels[role_rows[role]], real_probs[family][role], threshold)
                      for role in ('A', *HELD_OUT)}
            failed = [role for role, values in slices.items() if not passes(values, r0['prior']['sets'][role])]
            r1.append({'model': family, 'threshold': threshold, 'sets': slices, 'failed_on': failed})
            if not failed:
                order = (-min(item['macro_f1'] for item in slices.values()),
                         -min(item['recall_1'] for item in slices.values()), max(item['brier'] for item in slices.values()),
                         abs(threshold-0.50), family, threshold)
                eligible.append((order, family, threshold))
    selected = None
    if eligible:
        _, family, threshold = min(eligible)
        selected = {'model': family, 'threshold': threshold, 'config': r0[family]['config']}
    report = {'manifest': manifest, 'validation_grid': grid_results, 'shortlist_before_B': shortlist,
              'r0': r0, 'r1': r1, 'eligible_count': len(eligible), 'development_choice': selected,
              'final_external_evaluation': None}
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'partitions': manifest['partitions'], 'shortlist': shortlist, 'choice': selected}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='Official Dreaddit zip')
    parser.add_argument('--out', required=True, type=Path, help='New local directory; never overwrites a run')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.out)
