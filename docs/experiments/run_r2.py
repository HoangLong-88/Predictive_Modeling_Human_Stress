"""Compare frozen MiniLM with saved pilot LR predictions on identical development rows."""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import scipy
import sklearn
import tokenizers
from sklearn.calibration import CalibratedClassifierCV
from threadpoolctl import threadpool_limits

import docs.experiments.run_challenge as pilot


REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MODEL_HASHES = {
    'onnx/model.onnx': '6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452',
    'tokenizer.json': 'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
    'sentence_bert_config.json': 'fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7',
    '1_Pooling/config.json': '4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23',
    'modules.json': '84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf',
}
PRIMARY = 0.35
BATCH = 16
THREADS = 4
PILOT_REPORT = Path(__file__).with_name('pilot-20261127.json')


def encode(texts, folder):
    for name, expected in MODEL_HASHES.items():
        if pilot.digest(folder / name) != expected:
            raise ValueError(f'Unexpected MiniLM artifact: {name}')
    tokenizer = tokenizers.Tokenizer.from_file(str(folder / 'tokenizer.json'))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    lengths = np.array([len(item.ids) for item in tokenizer.encode_batch(texts)])
    tokenizer.enable_truncation(max_length=256)
    ids = [item.ids for item in tokenizer.encode_batch(texts)]
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(folder / 'onnx/model.onnx'), options,
                                   providers=['CPUExecutionProvider'])
    order = np.argsort(lengths, kind='stable')
    vectors = np.empty((len(ids), 384), dtype=np.float32)
    for start in range(0, len(ids), BATCH):
        indices = order[start:start+BATCH]
        width = max(len(ids[i]) for i in indices)
        tokens = np.full((len(indices), width), tokenizer.token_to_id('[PAD]'), dtype=np.int64)
        mask = np.zeros_like(tokens)
        for pos, index in enumerate(indices):
            size = len(ids[index])
            tokens[pos, :size] = ids[index]
            mask[pos, :size] = 1
        (hidden,) = session.run(['last_hidden_state'], {'input_ids': tokens, 'attention_mask': mask,
                                                       'token_type_ids': np.zeros_like(tokens)})
        weights = mask.astype(np.float32)
        pooled = (hidden * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1, keepdims=True)
        vectors[indices] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError('Invalid pooled MiniLM embeddings')
    return vectors.astype(np.float64), lengths > 256


def score(fit, target, features, labels, groups):
    head = pilot.estimator('lr', 1).steps[-1][1]
    model = CalibratedClassifierCV(head, method='sigmoid', ensemble=False,
                                   cv=pilot.checked_folds(labels[fit], groups[fit], 3), n_jobs=1)
    model.fit(features[fit], labels[fit])
    base = model.calibrated_classifiers_[0].estimator
    return pilot.probability(model, features[target]), pilot.probability(base, features[target])


def run(archive, folder, predictions, output):
    if output.exists():
        raise FileExistsError(output)
    reference = json.loads(PILOT_REPORT.read_text())
    manifest = reference['manifest']
    if pilot.digest(Path(pilot.__file__)) != manifest['code_sha256'] or pilot.digest(pilot.PAIR_FILE) != manifest['pairs_sha256']:
        raise ValueError('Pilot code or probes differ from the recorded baseline')
    rows = pilot.load_train(archive)
    all_groups = pilot.linked_groups(rows)
    held = np.array([row['subreddit'] in pilot.HELD_OUT for row in rows])
    kept = np.flatnonzero(held | ~np.isin(all_groups, all_groups[held]))
    groups = all_groups[kept]
    rows = [rows[i] for i in kept]
    a = np.flatnonzero(~held[kept])
    b = np.flatnonzero(held[kept])
    labels = np.array([int(row['label']) for row in rows])
    domains = np.array([row['subreddit'] for row in rows])
    roles = {'A': a, **{name: b[domains[b] == name] for name in pilot.HELD_OUT}}
    folds = pilot.checked_folds(labels[a], groups[a], 5)
    fold_ids = np.full(len(rows), -1)
    for fold, (_, valid) in enumerate(folds):
        fold_ids[a[valid]] = fold
    with predictions.open() as stream:
        saved = [r for r in csv.DictReader(stream) if r['model'] == 'lr:1']
    by_id = {r['id']: r for r in saved}
    if len(by_id) != len(saved) or set(by_id) != {r['id'] for r in rows}:
        raise ValueError('Pilot and R2 IDs differ')
    baseline = np.empty(len(rows))
    for i, row in enumerate(rows):
        old = by_id[row['id']]
        expected = (groups[i], domains[i], row['label'], 'B_real' if fold_ids[i] < 0 else 'A',
                    '' if fold_ids[i] < 0 else str(fold_ids[i]))
        if tuple(old[key] for key in ('group', 'subreddit', 'label', 'set', 'fold')) != expected:
            raise ValueError('Pilot and R2 membership differs')
        baseline[i] = float(old['p1'])
    for role, idx in roles.items():
        for metric, value in pilot.metrics(labels[idx], baseline[idx]).items():
            if not np.isclose(value, reference['r0']['lr']['sets'][role][metric], rtol=0, atol=1e-12):
                raise ValueError(f'Pilot baseline mismatch: {role} {metric}')

    pairs = json.loads(pilot.PAIR_FILE.read_text())
    texts = [r['text'] for r in rows] + [t for pair in pairs for _, t in pair['cases']]
    start = time.perf_counter()
    features, truncated = encode(texts, folder)
    encoded = time.perf_counter()
    probs = np.empty(len(texts))
    raw = np.empty(len(texts))
    for fit, valid in folds:
        probs[a[valid]], raw[a[valid]] = score(a[fit], a[valid], features, labels, groups)
    probes = np.arange(len(rows), len(texts))
    target = np.concatenate([b, probes])
    probs[target], raw[target] = score(a, target, features, labels, groups)
    fitted = time.perf_counter()
    report = {'model': 'sentence-transformers/all-MiniLM-L6-v2', 'revision': REVISION,
              'model_sha256': MODEL_HASHES, 'archive_sha256': pilot.ZIP_SHA256,
              'pilot_report_sha256': pilot.digest(PILOT_REPORT), 'pilot_csv_sha256': pilot.digest(predictions),
              'code_sha256': pilot.digest(Path(__file__)), 'pilot_code_sha256': manifest['code_sha256'],
              'pair_sha256': manifest['pairs_sha256'], 'seed': pilot.SEED,
              'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                           'numpy': np.__version__, 'scipy': scipy.__version__,
                           'onnxruntime': ort.__version__, 'tokenizers': tokenizers.__version__},
              'seconds': {'encode_including_load': encoded-start, 'all_lr_fits_and_predictions': fitted-encoded},
              'encoder_threads': THREADS, 'batch_size': BATCH, 'primary_threshold': PRIMARY,
              'quarantined': len(held)-len(rows), 'fold_counts': np.bincount(fold_ids[a]).tolist(),
              'truncated': {name: int(truncated[idx].sum()) for name, idx in {**roles, 'probes': probes}.items()},
              'thresholds': {}, 'sets': {}, 'pairs': {}, 'official_test_scored': False,
              'final_external_evaluation': None}
    for role, idx in roles.items():
        report['sets'][role] = {
            'n': len(idx), 'n1': int(labels[idx].sum()), 'groups': len(set(groups[idx])),
            'bins': pilot.reliability(labels[idx], probs[idx])[0],
            'native': {k: v for k, v in pilot.metrics(labels[idx], raw[idx]).items() if k in ('brier', 'ece5')},
            'minilm_ci95': pilot.group_intervals(labels[idx], probs[idx], groups[idx], PRIMARY)}
    for threshold in pilot.THRESHOLDS:
        slices = {}
        for role, idx in roles.items():
            values = pilot.metrics(labels[idx], probs[idx], threshold)
            prior = reference['r0']['prior']['sets'][role]
            slices[role] = {'minilm': values, 'lr': pilot.metrics(labels[idx], baseline[idx], threshold),
                            'prior_brier': prior['brier'], 'minilm_pass': pilot.passes(values, prior)}
        report['thresholds'][str(threshold)] = slices
        report['pairs'][str(threshold)] = pilot.check_pairs(pairs, probs[probes], threshold)
    report['keep_as_development_candidate'] = all(x['minilm_pass'] for x in report['thresholds'][str(PRIMARY)].values())
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'predictions.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('id', 'group', 'subreddit', 'fold', 'label', 'lr_p1', 'minilm_p1', 'minilm_native_p1'))
        for i, row in enumerate(rows):
            writer.writerow((row['id'], groups[i], domains[i], '' if fold_ids[i] < 0 else fold_ids[i],
                             labels[i], baseline[i], probs[i], raw[i]))
    report['predictions_sha256'] = pilot.digest(output / 'predictions.csv')
    (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"Summary: {output / 'summary.json'}; candidate: {report['keep_as_development_candidate']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--pilot-csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    with threadpool_limits(limits=1):
        run(args.data, args.encoder, args.pilot_csv, args.out)
