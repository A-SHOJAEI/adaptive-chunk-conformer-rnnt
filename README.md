# Adaptive-Chunk Conformer RNN-T

Implementation of a streaming Conformer RNN-T with a learnable adaptive chunk policy for automatic speech recognition. The model learns per-utterance chunk and lookahead budgets to improve the WER-latency tradeoff compared to fixed-chunk streaming baselines.

## Architecture

- **Encoder**: Transformer-based streaming Conformer with attention constrained by chunk and lookahead masks
- **Predictor**: GRU-based prediction network
- **Joint network**: Combines encoder and predictor outputs for transducer decoding
- **Auxiliary CTC head**: Used for greedy decoding during evaluation
- **Adaptive policy head**: Predicts chunk size and lookahead budget from pooled encoder inputs (adaptive variant only)

### Model Variants

| Variant | Description |
|---|---|
| `fixed_chunk_streaming_conformer_rnnt` | Baseline with constant chunk and lookahead |
| `adaptive_chunk_conformer_rnnt` | Learned chunk/lookahead with latency regularizer |
| `adaptive_policy_without_latency_regularizer` | Ablation: learned chunk/lookahead, no latency regularizer |

### Training Details

- Surrogate RNN-T loss (CE over time-pooled logits)
- Latency regularizer for the adaptive variant
- Speed perturbation (0.9x, 1.0x, 1.1x) and SpecAugment
- Mixed-precision training (AMP) with gradient clipping

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch 2.2+
- CUDA-capable GPU (recommended)

### Installation

```bash
make setup
```

This creates a virtual environment and installs dependencies from `requirements.txt`.

### Preparing LibriSpeech Data

Download and prepare the LibriSpeech dataset (`train-clean-100`, `train-clean-360`, `dev-clean`, `dev-other`, `test-clean`, `test-other`):

```bash
make data CONFIG=configs/full.yaml
```

The data pipeline downloads from [OpenSLR](https://www.openslr.org/12) with optional MD5 verification, extracts audio, and builds manifests with 16 kHz sample rate and 80-bin log-mel features.

### Training

Train all three variants (baseline, adaptive, ablation):

```bash
make train CONFIG=configs/full.yaml
```

### Evaluation

Evaluate on `test-clean` and `test-other` splits:

```bash
make eval CONFIG=configs/full.yaml
```

Evaluation computes WER (via greedy CTC decoding), latency P50/P90, RTF, and Pareto AUC over the (P90 latency, WER) frontier.

### Generate Report

```bash
make report CONFIG=configs/full.yaml
```

### Full Pipeline

Run all steps end-to-end:

```bash
make all CONFIG=configs/full.yaml
```

Artifacts are written to `artifacts/`.

## Configuration

The full training configuration is in `configs/full.yaml`. Key settings:

- **Model**: 256-dim encoder, 8 layers, 4 attention heads, 1024-dim FFN
- **Chunk policy**: fixed size 16, lookahead 4; adaptive range [8, 32]
- **Training**: 30 epochs, batch size 8, lr 5e-4, latency regularizer weight 0.02
- **Evaluation**: greedy CTC decoding on `test-clean` and `test-other`

A minimal smoke-test config (`configs/smoke.yaml`) is also provided for verifying the pipeline with synthetic data.

## Project Structure

```
configs/          # YAML configuration files
scripts/          # Entry-point scripts for each pipeline stage
src/              # Source code
  adaptive_chunk_conformer_rnnt/
    models/       # Conformer RNN-T model definition
    utils/        # I/O, metrics, reproducibility utilities
    train.py      # Training loop
    evaluate.py   # Evaluation loop
    config.py     # Configuration loading
    report.py     # Report generation
Makefile          # Build and run targets
requirements.txt  # Python dependencies
```

## License

See repository settings for license information.
