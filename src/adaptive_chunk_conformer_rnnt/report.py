from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from adaptive_chunk_conformer_rnnt.utils.io import read_json


def _fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def write_markdown_report(results: dict[str, Any], output_path: str | Path) -> None:
    lines: list[str] = []
    lines.append("# Adaptive-Chunk Conformer-RNNT Report")
    lines.append("")
    lines.append(f"- Generated at (UTC): `{results['generated_at_utc']}`")
    lines.append(f"- Config: `{results['config_path']}`")
    lines.append(f"- Data source: `{results['data_source']}`")
    lines.append("")

    lines.append("## Planned Experimental Definitions")
    lines.append("")
    lines.append(f"- Baseline: {results['baseline']['description']}")
    lines.append(f"- Adaptive model: {results['adaptive_model']['description']}")
    lines.append(f"- Ablation: {results['ablation']['description']}")
    lines.append("")

    lines.append("## Metrics by Variant and Split")
    lines.append("")
    for variant, split_metrics in results["metrics"].items():
        lines.append(f"### `{variant}`")
        lines.append("")
        if not split_metrics:
            lines.append("No evaluation splits were available.")
            lines.append("")
            continue

        lines.append("| Split | WER | P50 Latency (ms) | P90 Latency (ms) | RTF | Samples |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for split, m in split_metrics.items():
            lines.append(
                "| "
                f"{split} | "
                f"{_fmt(m['wer'])} | "
                f"{_fmt(m['latency_p50_ms'], 2)} | "
                f"{_fmt(m['latency_p90_ms'], 2)} | "
                f"{_fmt(m['rtf'])} | "
                f"{m['num_samples']} |"
            )
        lines.append("")

    lines.append("## Pareto Summary")
    lines.append("")
    lines.append(f"- WER-latency Pareto AUC (lower is better): `{_fmt(results['pareto']['auc'], 6)}`")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown report from artifacts/results.json")
    parser.add_argument("--results", default="artifacts/results.json", help="Path to results.json")
    parser.add_argument("--output", default="artifacts/report.md", help="Path to output markdown")
    args = parser.parse_args()

    results = read_json(args.results)
    write_markdown_report(results, args.output)


if __name__ == "__main__":
    main()
