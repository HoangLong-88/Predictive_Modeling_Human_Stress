"""Dataset profiling, without modifying source data or fitting a model."""
import pandas as pd
from .data import normalize


def to_frame(rows):
    frame = pd.DataFrame(rows).replace(r'^\s*$', pd.NA, regex=True)
    for column in frame.columns:
        if column not in {'text', 'post_id', 'subreddit'}:
            converted = pd.to_numeric(frame[column], errors='coerce')
            if converted.notna().sum() == frame[column].notna().sum():
                frame[column] = converted
    frame['normalized_text'] = frame['text'].fillna('').map(normalize)
    frame['word_count'] = frame['text'].fillna('').str.split().str.len()
    frame['char_count'] = frame['text'].fillna('').str.len()
    return frame


def profile(frame):
    missing = frame.isna().sum()
    return {
        'rows': len(frame), 'columns': len(frame.columns),
        'missing_cells': int(missing.sum()),
        'empty_texts': int(frame['normalized_text'].eq('').sum()),
        'invalid_labels': int((~frame['label'].isin([0, 1])).sum()),
        'duplicate_text_rows': int(frame['normalized_text'].duplicated().sum()),
        'duplicate_post_rows': int(frame['post_id'].duplicated().sum()),
        'label_counts': {str(k): int(v) for k, v in frame['label'].value_counts(dropna=False).items()},
        'missing_by_column': {k: int(v) for k, v in missing.items()},
    }


def audit_overlap(train, test):
    train_text = set(train['normalized_text']) - {''}
    return {
        'shared_post_ids': len(set(train['post_id'].dropna()) & set(test['post_id'].dropna())),
        'test_rows_with_train_text': int(test['normalized_text'].isin(train_text).sum()),
    }


def top_terms(frame, label, n=15):
    from sklearn.feature_extraction.text import CountVectorizer
    texts = frame.loc[frame['label'].eq(label), 'text'].dropna()
    vectorizer = CountVectorizer(stop_words='english', min_df=2)
    matrix = vectorizer.fit_transform(texts)
    counts = matrix.sum(axis=0).A1
    return pd.Series(counts, index=vectorizer.get_feature_names_out()).nlargest(n)
