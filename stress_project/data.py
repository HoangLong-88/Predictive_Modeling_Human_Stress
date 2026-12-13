"""Read Dreaddit from an extracted directory or ZIP, without network access."""
import csv
import io
from pathlib import Path
import zipfile

BASE = Path(__file__).resolve().parents[1]
DEFAULT_DATA = BASE / 'data' / 'dreaddit'


def normalize(text):
    return ' '.join(text.lower().split())


def read_dataset(path=DEFAULT_DATA, *, validate=True):
    path = Path(path)
    if path.is_dir():
        splits = []
        for name in ('train', 'test'):
            with (path / f'dreaddit-{name}.csv').open(encoding='utf-8-sig', newline='') as stream:
                splits.append(list(csv.DictReader(stream)))
    else:
        with zipfile.ZipFile(path) as archive:
            splits = []
            for name in ('train', 'test'):
                matches = [p for p in archive.namelist() if p.endswith(f'dreaddit-{name}.csv')]
                if len(matches) != 1:
                    raise ValueError(f'Expected one CSV for {name}, found {len(matches)}')
                with archive.open(matches[0]) as stream:
                    splits.append(list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig'))))
    if validate:
        for name, rows in zip(('train', 'test'), splits):
            if not rows or any(not (r.get('text') or '').strip()
                               or r.get('label') not in ('0', '1')
                               or not (r.get('post_id') or '').strip() for r in rows):
                raise ValueError(f'{name}: missing text/post_id or invalid label')
    return tuple(splits)


def prepare_splits(train, test):
    if {r['post_id'] for r in train} & {r['post_id'] for r in test}:
        raise ValueError('Train/test post overlap')
    texts = {normalize(r['text']) for r in train}
    clean_test = [r for r in test if normalize(r['text']) not in texts]
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        if parents[key] != key:
            parents[key] = root(parents[key])
        return parents[key]

    for row in train:
        parents[root('text:' + normalize(row['text']))] = root('post:' + row['post_id'])
    groups = [root('post:' + row['post_id']) for row in train]
    return clean_test, groups
