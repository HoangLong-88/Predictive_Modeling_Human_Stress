"""CLI: tune on training posts and evaluate on the official test split."""
import argparse
import json
from pathlib import Path
from stress_project.data import BASE, DEFAULT_DATA
from stress_project.training import train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=BASE / 'model')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    _, report = train_model(args.data, args.output, args.jobs)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
