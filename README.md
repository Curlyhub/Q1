# Solana Basis Arbitrage ML Stack (v2 Scaffold)

This repository now contains a full project skeleton implementing the requested architecture plan:

- `project/data`: data ingestion, derived quantities, feature engineering, labels, temporal splits, normalization, sequence datasets.
- `project/models`: common encoder, latent VAE, residual diffusion, HMM gate wrapper, classical gate, conformal/OOD detector, MoE experts.
- `project/train`: baseline classifier trainer and architecture-specific train entrypoints.
- `project/eval`: macro-F1/PR/ECE/Brier/PIT utilities and a trading backtest simulator.
- `project/inference`: Rust feature parity scaffold + runtime placeholder.

## Quick start baseline

```bash
python -m project.train.train_baseline_cls --csv your_data.csv --epochs 5
```
