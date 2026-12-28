"""Recheck the raw fallback on the training split using the original refit test."""
import argparse
from pathlib import Path

import demo

from . import refit, training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for seed in training.SEEDS:
        train, _, _ = demo.split(demo.d0(), seed)
        data[seed] = refit.check(train, ())
    training.save(args.out, data)


if __name__ == "__main__":
    main()
