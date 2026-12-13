"""Training and evaluation shared by CLI and notebook."""
import json
from pathlib import Path
import shutil
import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from .data import read_dataset, prepare_splits

def metrics(model, texts, labels):
    pred = model.predict(texts)
    return {'accuracy': accuracy_score(labels, pred),
            'report': classification_report(labels, pred, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(labels, pred, labels=[0, 1]).tolist()}


def build_search(jobs=1):
    pipeline = Pipeline([('tfidf', TfidfVectorizer(sublinear_tf=True)),
                         ('classifier', LogisticRegression(max_iter=2000, random_state=42))])
    grid = [
        {'tfidf__max_features': [5000, 20000], 'tfidf__ngram_range': [(1, 1), (1, 2)],
         'classifier__C': [1, 4], 'tfidf__min_df': [2]},
        {'classifier': [MultinomialNB()], 'classifier__alpha': [0.5, 1.0],
         'tfidf__max_features': [5000, 20000], 'tfidf__ngram_range': [(1, 2)]},
    ]
    search = GridSearchCV(pipeline, grid, scoring={'macro_f1': 'f1_macro', 'stress_f1': 'f1'},
                          refit='macro_f1', cv=StratifiedGroupKFold(5, shuffle=True, random_state=42),
                          n_jobs=jobs, error_score='raise')
    return search

def evaluate_search(search, train, test, clean_test):
    test_x = [r['text'] for r in test]
    test_y = [int(r['label']) for r in test]
    clean_x = [r['text'] for r in clean_test]
    clean_y = [int(r['label']) for r in clean_test]
    report = {'sklearn_version': sklearn.__version__, 'selection_metric': 'macro_f1',
              'train_rows': len(train), 'test_rows': len(test),
              'best_cv_macro_f1': search.best_score_,
              'best_params': {k: str(v) for k, v in search.best_params_.items()},
              'duplicate_test_rows': len(test) - len(clean_test),
              'optimized_test': metrics(search.best_estimator_, test_x, test_y),
              'optimized_deduplicated_test': metrics(search.best_estimator_, clean_x, clean_y)}
    return report

def save_artifacts(model, report, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'stress_model.joblib'
    if model_path.exists():
        backup = output_dir / 'stress_model.original.joblib'
        if not backup.exists():
            shutil.copy2(model_path, backup)
    joblib.dump(model, model_path)
    (output_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return model_path


def train_model(data_path, output_dir, jobs=1):
    train, test = read_dataset(data_path)
    clean_test, groups = prepare_splits(train, test)
    search = build_search(jobs)
    search.fit(np.array([r['text'] for r in train]),
               np.array([int(r['label']) for r in train]), groups=groups)
    report = evaluate_search(search, train, test, clean_test)
    # Compare the retained baseline for compatibility with existing audit reports.
    output_dir = Path(output_dir)
    baseline_path = output_dir / 'stress_model.original.joblib'
    if not baseline_path.exists():
        baseline_path = output_dir / 'stress_model.joblib'
    if baseline_path.exists():
        baseline = joblib.load(baseline_path)
        for key, rows in [('previous_test', test), ('previous_deduplicated_test', clean_test)]:
            report[key] = metrics(baseline, [r['text'] for r in rows], [int(r['label']) for r in rows])
    save_artifacts(search.best_estimator_, report, output_dir)
    return search, report
