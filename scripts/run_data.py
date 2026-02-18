#!/usr/bin/env python3
from __future__ import annotations

import argparse

from adaptive_chunk_conformer_rnnt.config import load_config
from adaptive_chunk_conformer_rnnt.data.pipeline import prepare_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset/manifests")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    prepare_data(cfg)


if __name__ == "__main__":
    main()
