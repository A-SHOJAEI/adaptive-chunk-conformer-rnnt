#!/usr/bin/env python3
from __future__ import annotations

import argparse

from adaptive_chunk_conformer_rnnt.report import write_markdown_report
from adaptive_chunk_conformer_rnnt.utils.io import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown report from JSON results")
    parser.add_argument("--results", default="artifacts/results.json")
    parser.add_argument("--output", default="artifacts/report.md")
    args = parser.parse_args()

    write_markdown_report(read_json(args.results), args.output)


if __name__ == "__main__":
    main()
