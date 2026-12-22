from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipelines.prospect_model_pipeline import rebuild_prospect_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-current", action="store_true")
    parser.add_argument("--last-training-class", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rebuild_prospect_model(refresh_current=args.refresh_current, last_training_class=args.last_training_class)


if __name__ == "__main__":
    main()
