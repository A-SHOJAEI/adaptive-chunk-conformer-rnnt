from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jiwer import wer as jiwer_wer


@dataclass
class MetricSummary:
    wer: float
    latency_p50_ms: float
    latency_p90_ms: float
    rtf: float


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    if not references:
        return 0.0
    return float(jiwer_wer(references, hypotheses))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def compute_pareto_auc(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    pts = sorted(points, key=lambda x: x[0])
    auc = 0.0
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        auc += (x1 - x0) * (y0 + y1) * 0.5
    return float(auc)


def summarize(
    references: list[str],
    hypotheses: list[str],
    latencies_ms: list[float],
    wall_time_sec: float,
    total_audio_sec: float,
) -> MetricSummary:
    return MetricSummary(
        wer=compute_wer(references, hypotheses),
        latency_p50_ms=percentile(latencies_ms, 50),
        latency_p90_ms=percentile(latencies_ms, 90),
        rtf=float(wall_time_sec / max(total_audio_sec, 1e-9)),
    )
