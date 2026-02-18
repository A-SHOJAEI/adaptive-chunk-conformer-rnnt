from __future__ import annotations

import argparse

from adaptive_chunk_conformer_rnnt.config import load_config
from adaptive_chunk_conformer_rnnt.data.pipeline import prepare_data
from adaptive_chunk_conformer_rnnt.evaluate import run_evaluation
from adaptive_chunk_conformer_rnnt.report import write_markdown_report
from adaptive_chunk_conformer_rnnt.train import run_training
from adaptive_chunk_conformer_rnnt.utils.io import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive-chunk Conformer-RNNT pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser("data", help="Prepare dataset and manifests")
    data_parser.add_argument("--config", required=True)

    train_parser = subparsers.add_parser("train", help="Train configured variants")
    train_parser.add_argument("--config", required=True)

    eval_parser = subparsers.add_parser("eval", help="Evaluate trained checkpoints")
    eval_parser.add_argument("--config", required=True)

    report_parser = subparsers.add_parser("report", help="Generate markdown report from results")
    report_parser.add_argument("--results", default="artifacts/results.json")
    report_parser.add_argument("--output", default="artifacts/report.md")

    args = parser.parse_args()

    if args.command == "data":
        cfg = load_config(args.config)
        prepare_data(cfg)
    elif args.command == "train":
        run_training(args.config)
    elif args.command == "eval":
        run_evaluation(args.config)
    elif args.command == "report":
        results = read_json(args.results)
        write_markdown_report(results, args.output)


if __name__ == "__main__":
    main()
