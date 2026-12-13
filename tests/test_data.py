import csv
import tempfile
from pathlib import Path
import unittest
import zipfile
from stress_project.data import read_dataset, prepare_splits


class DataTests(unittest.TestCase):
    def test_csv_and_zip_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for split, post in [('train', 'a'), ('test', 'b')]:
                with (directory / f'dreaddit-{split}.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=['text', 'label', 'post_id'])
                    writer.writeheader()
                    writer.writerow({'text': 'hello world', 'label': '1', 'post_id': post})
            archive = directory / 'data.zip'
            with zipfile.ZipFile(archive, 'w') as target:
                for path in directory.glob('*.csv'):
                    target.write(path, 'nested/' + path.name)
            self.assertEqual(read_dataset(directory), read_dataset(archive))

    def test_transitive_groups_and_test_deduplication(self):
        train = [{'text': 'A', 'post_id': '1'}, {'text': 'B', 'post_id': '1'},
                 {'text': ' b ', 'post_id': '2'}, {'text': 'C', 'post_id': '2'}]
        clean, groups = prepare_splits(train, [{'text': ' a ', 'post_id': '3'},
                                             {'text': 'new', 'post_id': '4'}])
        self.assertEqual(len(set(groups)), 1)
        self.assertEqual([r['text'] for r in clean], ['new'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            prepare_splits(train, [{'text': 'different', 'post_id': '1'}])
