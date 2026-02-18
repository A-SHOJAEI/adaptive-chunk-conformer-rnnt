#!/usr/bin/env python3
from __future__ import annotations

import argparse

from adaptive_chunk_conformer_rnnt.evaluate import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoints")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    run_evaluation(args.config)


if __name__ == "__main__":
    main()
