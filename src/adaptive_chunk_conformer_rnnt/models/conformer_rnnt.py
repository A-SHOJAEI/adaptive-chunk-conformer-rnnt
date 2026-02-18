from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class ChunkDecision:
    chunk_per_sample: torch.Tensor
    lookahead_per_sample: torch.Tensor
    chunk_for_mask: int
    lookahead_for_mask: int


def _length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return idx >= lengths.unsqueeze(1)


def _chunk_attention_mask(seq_len: int, chunk_size: int, lookahead: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
    for q in range(seq_len):
        chunk_end = ((q // chunk_size) + 1) * chunk_size - 1
        max_k = min(seq_len - 1, chunk_end + lookahead)
        mask[q, : max_k + 1] = False
    return mask


class AdaptiveChunkConformerRNNT(nn.Module):
    def __init__(self, cfg: dict[str, Any], vocab_size: int, bos_id: int, variant: str) -> None:
        super().__init__()
        self.cfg = cfg
        self.variant = variant
        self.vocab_size = vocab_size
        self.bos_id = bos_id

        model_cfg = cfg["model"]
        self.chunk_cfg = model_cfg["chunk"]

        input_dim = int(cfg["data"]["num_mels"])
        enc_dim = int(model_cfg["encoder_dim"])
        heads = int(model_cfg["num_attention_heads"])
        ffn_dim = int(model_cfg["ffn_dim"])
        dropout = float(model_cfg["dropout"])
        enc_layers = int(model_cfg["num_encoder_layers"])
        pred_dim = int(model_cfg["predictor_dim"])
        pred_layers = int(model_cfg["predictor_layers"])
        joint_dim = int(model_cfg["joint_dim"])

        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, enc_dim),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=enc_dim,
            nhead=heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=enc_layers)

        self.predictor_embed = nn.Embedding(vocab_size, pred_dim)
        self.predictor = nn.GRU(
            input_size=pred_dim,
            hidden_size=pred_dim,
            num_layers=pred_layers,
            dropout=dropout if pred_layers > 1 else 0.0,
            batch_first=True,
        )

        self.encoder_proj = nn.Linear(enc_dim, joint_dim)
        self.predictor_proj = nn.Linear(pred_dim, joint_dim)
        self.joint_act = nn.Tanh()
        self.joint_out = nn.Linear(joint_dim, vocab_size)

        self.ctc_head = nn.Linear(enc_dim, vocab_size)

        self.policy_head = nn.Sequential(
            nn.Linear(enc_dim, enc_dim),
            nn.ReLU(),
            nn.Linear(enc_dim, 2),
        )

    def _chunk_decision(self, encoded_inputs: torch.Tensor, input_lengths: torch.Tensor) -> ChunkDecision:
        fixed_chunk = int(self.chunk_cfg["fixed_size"])
        fixed_lookahead = int(self.chunk_cfg["lookahead"])

        if self.variant == "fixed_chunk_streaming_conformer_rnnt" or self.variant == "ctc_encoder_ablation":
            chunk_per_sample = torch.full(
                (encoded_inputs.size(0),), float(fixed_chunk), device=encoded_inputs.device
            )
            lookahead_per_sample = torch.full(
                (encoded_inputs.size(0),), float(fixed_lookahead), device=encoded_inputs.device
            )
            return ChunkDecision(
                chunk_per_sample=chunk_per_sample,
                lookahead_per_sample=lookahead_per_sample,
                chunk_for_mask=fixed_chunk,
                lookahead_for_mask=fixed_lookahead,
            )

        mask = (~_length_mask(input_lengths, encoded_inputs.size(1))).unsqueeze(-1)
        pooled = (encoded_inputs * mask).sum(dim=1) / input_lengths.clamp_min(1).unsqueeze(-1)
        raw = self.policy_head(pooled)

        chunk_min = float(self.chunk_cfg["adaptive_min"])
        chunk_max = float(self.chunk_cfg["adaptive_max"])
        look_min = 0.0
        look_max = float(max(1, fixed_lookahead * 2))

        chunk_per_sample = chunk_min + torch.sigmoid(raw[:, 0]) * (chunk_max - chunk_min)
        lookahead_per_sample = look_min + torch.sigmoid(raw[:, 1]) * (look_max - look_min)

        chunk_for_mask = int(torch.round(chunk_per_sample.mean()).item())
        lookahead_for_mask = int(torch.round(lookahead_per_sample.mean()).item())

        chunk_for_mask = max(1, chunk_for_mask)
        lookahead_for_mask = max(0, lookahead_for_mask)

        return ChunkDecision(
            chunk_per_sample=chunk_per_sample,
            lookahead_per_sample=lookahead_per_sample,
            chunk_for_mask=chunk_for_mask,
            lookahead_for_mask=lookahead_for_mask,
        )

    def encode(self, features: torch.Tensor, feature_lengths: torch.Tensor) -> tuple[torch.Tensor, ChunkDecision]:
        x = self.input_proj(features)
        decision = self._chunk_decision(x, feature_lengths)

        seq_len = x.size(1)
        attn_mask = _chunk_attention_mask(
            seq_len=seq_len,
            chunk_size=decision.chunk_for_mask,
            lookahead=decision.lookahead_for_mask,
            device=x.device,
        )
        padding_mask = _length_mask(feature_lengths, seq_len)
        encoded = self.encoder(x, mask=attn_mask, src_key_padding_mask=padding_mask)
        return encoded, decision

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor | ChunkDecision]:
        encoded, decision = self.encode(features, feature_lengths)

        batch_size = tokens.size(0)
        bos = torch.full((batch_size, 1), self.bos_id, dtype=tokens.dtype, device=tokens.device)
        predictor_in = torch.cat([bos, tokens[:, :-1]], dim=1)

        pred_embed = self.predictor_embed(predictor_in)
        pred_out, _ = self.predictor(pred_embed)

        enc_proj = self.encoder_proj(encoded).unsqueeze(2)
        pred_proj = self.predictor_proj(pred_out).unsqueeze(1)
        joint = self.joint_act(enc_proj + pred_proj)
        logits = self.joint_out(joint)

        ctc_logits = self.ctc_head(encoded)

        return {
            "rnnt_logits": logits,
            "ctc_logits": ctc_logits,
            "chunk_decision": decision,
            "feature_lengths": feature_lengths,
        }
