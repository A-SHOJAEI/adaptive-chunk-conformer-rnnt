from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import GradScaler, autocast

from adaptive_chunk_conformer_rnnt.config import load_config
from adaptive_chunk_conformer_rnnt.data.dataset import build_dataloader
from adaptive_chunk_conformer_rnnt.data.tokenizer import Tokenizer
from adaptive_chunk_conformer_rnnt.models.conformer_rnnt import AdaptiveChunkConformerRNNT
from adaptive_chunk_conformer_rnnt.utils.io import read_json, write_json
from adaptive_chunk_conformer_rnnt.utils.reproducibility import set_reproducibility


@dataclass
class VariantTrainSummary:
    variant: str
    epochs: int
    best_loss: float
    final_loss: float
    checkpoint_path: str
    wall_time_sec: float


def _combine_manifests(paths: list[str], output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_f:
        for path in paths:
            with Path(path).open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    out_f.write(line)
    return str(output_path)


def _get_split_paths(index: dict[str, Any], split_prefixes: tuple[str, ...]) -> list[str]:
    manifests = index["manifests"]
    out = []
    for split, path in manifests.items():
        if split.startswith(split_prefixes):
            out.append(path)
    return sorted(out)


def _surrogate_rnnt_loss(
    rnnt_logits: torch.Tensor,
    tokens: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    pooled_logits = rnnt_logits.mean(dim=1)
    return F.cross_entropy(
        pooled_logits.reshape(-1, pooled_logits.size(-1)),
        tokens.reshape(-1),
        ignore_index=pad_id,
    )


def _ctc_loss(
    ctc_logits: torch.Tensor,
    feature_lengths: torch.Tensor,
    tokens: torch.Tensor,
    token_lengths: torch.Tensor,
    blank_id: int,
    pad_id: int,
) -> torch.Tensor:
    loss_fn = nn.CTCLoss(blank=blank_id, zero_infinity=True)
    log_probs = ctc_logits.log_softmax(dim=-1).transpose(0, 1)

    targets: list[torch.Tensor] = []
    target_lengths: list[int] = []
    for i in range(tokens.size(0)):
        t = tokens[i, : token_lengths[i]]
        t = t[t != pad_id]
        targets.append(t)
        target_lengths.append(int(t.size(0)))

    if not targets:
        return torch.tensor(0.0, dtype=ctc_logits.dtype, device=ctc_logits.device)

    flat_targets = torch.cat(targets)
    target_lengths_t = torch.tensor(target_lengths, dtype=torch.long, device=ctc_logits.device)
    return loss_fn(log_probs, flat_targets, feature_lengths, target_lengths_t)


def run_training(config_path: str) -> dict[str, Any]:
    cfg = load_config(config_path)
    set_reproducibility(cfg["reproducibility"])

    artifacts_dir = Path(cfg["project"]["artifacts_dir"])
    ckpt_dir = artifacts_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest_index = read_json(Path(cfg["data"]["manifest_dir"]) / "index.json")
    train_paths = _get_split_paths(manifest_index, ("train",))
    if not train_paths:
        raise RuntimeError("No training manifests found. Run data preparation first.")

    combined_train_manifest = _combine_manifests(train_paths, artifacts_dir / "tmp" / "train_combined.jsonl")

    tokenizer = Tokenizer(cfg["tokenizer"]["charset"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_cfg = cfg["training"]
    train_variants = list(train_cfg["train_variants"])

    summaries: list[VariantTrainSummary] = []
    for idx, variant in enumerate(train_variants):
        repro = dict(cfg["reproducibility"])
        repro["seed"] = int(repro["seed"]) + idx
        set_reproducibility(repro)

        generator = torch.Generator().manual_seed(int(repro["seed"]))
        train_loader = build_dataloader(
            manifest_path=combined_train_manifest,
            tokenizer=tokenizer,
            cfg=cfg,
            batch_size=int(train_cfg["batch_size"]),
            num_workers=int(train_cfg["num_workers"]),
            shuffle=True,
            generator=generator,
        )

        model = AdaptiveChunkConformerRNNT(
            cfg=cfg,
            vocab_size=tokenizer.vocab_size,
            bos_id=tokenizer.bos_id,
            variant=variant,
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )

        scaler = GradScaler(enabled=bool(train_cfg["amp"]) and device.type == "cuda")
        best_loss = float("inf")
        final_loss = float("inf")

        start_time = time.perf_counter()
        for _epoch in range(int(train_cfg["epochs"])):
            model.train()
            losses: list[float] = []

            for batch in train_loader:
                feats = batch["features"].to(device)
                feat_lens = batch["feature_lengths"].to(device)
                toks = batch["tokens"].to(device)
                tok_lens = batch["token_lengths"].to(device)

                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=bool(train_cfg["amp"]) and device.type == "cuda"):
                    out = model(feats, feat_lens, toks)
                    if variant == "ctc_encoder_ablation":
                        loss = _ctc_loss(
                            ctc_logits=out["ctc_logits"],
                            feature_lengths=feat_lens,
                            tokens=toks,
                            token_lengths=tok_lens,
                            blank_id=tokenizer.blank_id,
                            pad_id=tokenizer.pad_id,
                        )
                    else:
                        loss = _surrogate_rnnt_loss(
                            rnnt_logits=out["rnnt_logits"],
                            tokens=toks,
                            pad_id=tokenizer.pad_id,
                        )

                        if variant == "adaptive_chunk_conformer_rnnt":
                            decision = out["chunk_decision"]
                            lat_reg = decision.chunk_per_sample.mean() / float(cfg["model"]["chunk"]["adaptive_max"])
                            loss = loss + float(train_cfg["latency_regularizer_weight"]) * lat_reg

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
                scaler.step(optimizer)
                scaler.update()

                losses.append(float(loss.detach().cpu().item()))

            if losses:
                epoch_loss = sum(losses) / len(losses)
                best_loss = min(best_loss, epoch_loss)
                final_loss = epoch_loss

        wall_time = time.perf_counter() - start_time

        checkpoint_path = ckpt_dir / f"{variant}.pt"
        torch.save(
            {
                "variant": variant,
                "model_state": model.state_dict(),
                "config": cfg,
                "tokenizer_charset": cfg["tokenizer"]["charset"],
            },
            checkpoint_path,
        )

        summaries.append(
            VariantTrainSummary(
                variant=variant,
                epochs=int(train_cfg["epochs"]),
                best_loss=float(best_loss),
                final_loss=float(final_loss),
                checkpoint_path=str(checkpoint_path),
                wall_time_sec=float(wall_time),
            )
        )

    payload = {
        "config": config_path,
        "summaries": [asdict(s) for s in summaries],
    }
    write_json(artifacts_dir / "train_summary.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train adaptive-chunk Conformer-RNNT experiments.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    run_training(args.config)


if __name__ == "__main__":
    main()
