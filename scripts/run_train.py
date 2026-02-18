#!/usr/bin/env python3
from __future__ import annotations

import argparse

from adaptive_chunk_conformer_rnnt.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train configured variants")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    run_training(args.config)


if __name__ == "__main__":
    main()
