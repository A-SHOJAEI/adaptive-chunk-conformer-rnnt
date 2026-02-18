from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "project": {
        "name": "adaptive-chunk-conformer-rnnt",
        "artifacts_dir": "artifacts",
    },
    "data": {
        "source": "synthetic",
        "root_dir": "data",
        "sample_rate": 16000,
        "num_mels": 80,
        "frame_length_ms": 25,
        "frame_shift_ms": 10,
        "manifest_dir": "data/manifests",
        "librispeech": {
            "subsets": [
                "train-clean-100",
                "train-clean-360",
                "dev-clean",
                "dev-other",
                "test-clean",
                "test-other",
            ],
            "urls": [
                "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
                "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
                "https://www.openslr.org/resources/12/dev-clean.tar.gz",
                "https://www.openslr.org/resources/12/dev-other.tar.gz",
                "https://www.openslr.org/resources/12/test-clean.tar.gz",
                "https://www.openslr.org/resources/12/test-other.tar.gz",
            ],
            "md5_url": "https://www.openslr.org/resources/12/md5sum.txt",
            "extract_dir": "data/raw",
            "download_dir": "data/downloads",
        },
        "synthetic": {
            "train_samples": 64,
            "dev_samples": 16,
            "test_samples": 16,
            "min_duration_sec": 1.0,
            "max_duration_sec": 2.0,
            "vocab_words": [
                "hello",
                "world",
                "speech",
                "recognition",
                "streaming",
                "adaptive",
                "chunk",
                "baseline",
                "latency",
                "policy",
            ],
        },
    },
    "tokenizer": {
        "charset": "abcdefghijklmnopqrstuvwxyz' ",
    },
    "model": {
        "encoder_dim": 128,
        "num_encoder_layers": 4,
        "num_attention_heads": 4,
        "ffn_dim": 256,
        "dropout": 0.1,
        "predictor_dim": 128,
        "predictor_layers": 1,
        "joint_dim": 128,
        "chunk": {
            "fixed_size": 16,
            "lookahead": 4,
            "adaptive_min": 8,
            "adaptive_max": 32,
        },
    },
    "training": {
        "train_variants": [
            "fixed_chunk_streaming_conformer_rnnt",
            "adaptive_chunk_conformer_rnnt",
            "adaptive_policy_without_latency_regularizer",
        ],
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "grad_clip_norm": 5.0,
        "num_workers": 0,
        "amp": True,
        "speed_perturb": True,
        "speed_perturb_factors": [0.9, 1.0, 1.1],
        "specaugment": True,
        "freq_mask_param": 8,
        "time_mask_param": 20,
        "latency_regularizer_weight": 0.02,
        "log_every": 10,
    },
    "evaluation": {
        "eval_variants": [
            "fixed_chunk_streaming_conformer_rnnt",
            "adaptive_chunk_conformer_rnnt",
            "adaptive_policy_without_latency_regularizer",
        ],
        "splits": ["test-clean", "test-other"],
        "batch_size": 4,
        "num_workers": 0,
    },
    "reproducibility": {
        "seed": 1337,
        "deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
    },
    "experiment_descriptions": {
        "baseline": "Fixed-chunk streaming Conformer-RNNT (same backbone/training recipe, constant chunk and lookahead).",
        "adaptive": "PyTorch streaming Conformer-RNNT with joint network, SpecAugment, speed perturbation, AMP, and a lightweight policy head that predicts chunk/lookahead budget per utterance; optimize RNNT loss + latency regularizer.",
        "ablation": "Adaptive policy without latency regularizer.",
    },
}


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = _deep_merge(DEFAULT_CONFIG, user_cfg)
    cfg["_config_path"] = str(config_path)
    return cfg
