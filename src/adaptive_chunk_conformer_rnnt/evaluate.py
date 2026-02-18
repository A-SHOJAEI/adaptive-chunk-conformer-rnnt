from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from adaptive_chunk_conformer_rnnt.config import load_config
from adaptive_chunk_conformer_rnnt.data.dataset import build_dataloader
from adaptive_chunk_conformer_rnnt.data.tokenizer import Tokenizer
from adaptive_chunk_conformer_rnnt.models.conformer_rnnt import AdaptiveChunkConformerRNNT
from adaptive_chunk_conformer_rnnt.report import write_markdown_report
from adaptive_chunk_conformer_rnnt.utils.io import read_json, write_json
from adaptive_chunk_conformer_rnnt.utils.metrics import compute_pareto_auc, summarize
from adaptive_chunk_conformer_rnnt.utils.reproducibility import set_reproducibility


def _load_model(
    checkpoint_path: Path,
    cfg: dict[str, Any],
    tokenizer: Tokenizer,
    device: torch.device,
) -> AdaptiveChunkConformerRNNT:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    variant = ckpt["variant"]
    model = AdaptiveChunkConformerRNNT(
        cfg=cfg,
        vocab_size=tokenizer.vocab_size,
        bos_id=tokenizer.bos_id,
        variant=variant,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


def _evaluate_one_split(
    model: AdaptiveChunkConformerRNNT,
    dataloader,
    tokenizer: Tokenizer,
    frame_shift_ms: float,
    device: torch.device,
) -> dict[str, Any]:
    references: list[str] = []
    hypotheses: list[str] = []
    latencies_ms: list[float] = []

    total_audio_sec = 0.0
    wall_start = time.perf_counter()

    with torch.no_grad():
        for batch in dataloader:
            feats = batch["features"].to(device)
            feat_lens = batch["feature_lengths"].to(device)

            encoded, decision = model.encode(feats, feat_lens)
            ctc_logits = model.ctc_head(encoded)
            pred_ids = ctc_logits.argmax(dim=-1).cpu()

            for i in range(pred_ids.size(0)):
                seq = pred_ids[i, : int(feat_lens[i].cpu().item())].tolist()
                hyp = tokenizer.decode(seq, ctc_collapse=True)
                hypotheses.append(hyp)
                references.append(batch["texts"][i].lower())

                chunk_size = float(decision.chunk_per_sample[i].detach().cpu().item())
                lookahead = float(decision.lookahead_per_sample[i].detach().cpu().item())
                latencies_ms.append((chunk_size + lookahead) * frame_shift_ms)

            total_audio_sec += float(batch["durations_sec"].sum().item())

    wall_time_sec = time.perf_counter() - wall_start

    summary = summarize(
        references=references,
        hypotheses=hypotheses,
        latencies_ms=latencies_ms,
        wall_time_sec=wall_time_sec,
        total_audio_sec=total_audio_sec,
    )

    return {
        "wer": summary.wer,
        "latency_p50_ms": summary.latency_p50_ms,
        "latency_p90_ms": summary.latency_p90_ms,
        "rtf": summary.rtf,
        "num_samples": len(references),
        "decode_wall_time_sec": wall_time_sec,
        "audio_duration_sec": total_audio_sec,
    }


def run_evaluation(config_path: str) -> dict[str, Any]:
    cfg = load_config(config_path)
    set_reproducibility(cfg["reproducibility"])

    artifacts_dir = Path(cfg["project"]["artifacts_dir"])
    results_path = artifacts_dir / "results.json"
    report_path = artifacts_dir / "report.md"

    eval_cfg = cfg["evaluation"]
    frame_shift_ms = float(cfg["data"]["frame_shift_ms"])

    manifest_index = read_json(Path(cfg["data"]["manifest_dir"]) / "index.json")
    manifests: dict[str, str] = manifest_index["manifests"]

    tokenizer = Tokenizer(cfg["tokenizer"]["charset"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metrics: dict[str, dict[str, Any]] = {}
    pareto_points: list[dict[str, Any]] = []

    for variant in eval_cfg["eval_variants"]:
        ckpt_path = artifacts_dir / "checkpoints" / f"{variant}.pt"
        if not ckpt_path.exists():
            raise RuntimeError(f"Missing checkpoint for variant: {variant} ({ckpt_path})")

        model = _load_model(ckpt_path, cfg, tokenizer, device)

        variant_metrics: dict[str, Any] = {}
        for split in eval_cfg["splits"]:
            manifest_path = manifests.get(split)
            if not manifest_path:
                continue
            loader = build_dataloader(
                manifest_path=manifest_path,
                tokenizer=tokenizer,
                cfg=cfg,
                batch_size=int(eval_cfg["batch_size"]),
                num_workers=int(eval_cfg["num_workers"]),
                shuffle=False,
                generator=torch.Generator().manual_seed(int(cfg["reproducibility"]["seed"])),
            )
            variant_metrics[split] = _evaluate_one_split(
                model=model,
                dataloader=loader,
                tokenizer=tokenizer,
                frame_shift_ms=frame_shift_ms,
                device=device,
            )

        metrics[variant] = variant_metrics

        target_split = "test-other" if "test-other" in variant_metrics else next(iter(variant_metrics), None)
        if target_split is not None:
            point = {
                "variant": variant,
                "split": target_split,
                "latency_p90_ms": float(variant_metrics[target_split]["latency_p90_ms"]),
                "wer": float(variant_metrics[target_split]["wer"]),
            }
            pareto_points.append(point)

    pareto_auc = compute_pareto_auc([(p["latency_p90_ms"], p["wer"]) for p in pareto_points])

    payload = {
        "project": cfg["project"]["name"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": config_path,
        "data_source": cfg["data"]["source"],
        "baseline": {
            "variant": "fixed_chunk_streaming_conformer_rnnt",
            "description": cfg["experiment_descriptions"]["baseline"],
        },
        "ablation": {
            "variant": "adaptive_policy_without_latency_regularizer",
            "description": cfg["experiment_descriptions"]["ablation"],
        },
        "adaptive_model": {
            "variant": "adaptive_chunk_conformer_rnnt",
            "description": cfg["experiment_descriptions"]["adaptive"],
        },
        "metrics": metrics,
        "pareto": {
            "points": pareto_points,
            "auc": pareto_auc,
        },
    }

    write_json(results_path, payload)
    write_markdown_report(payload, report_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate adaptive-chunk Conformer-RNNT experiments.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    run_evaluation(args.config)


if __name__ == "__main__":
    main()
