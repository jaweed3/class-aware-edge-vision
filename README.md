# Class-Aware Edge Vision

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24849000.svg)](https://doi.org/10.5281/zenodo.24849000)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

**Structured Pruning and Percentile INT8 Calibration for Imbalanced Agricultural Edge Vision**

## Overview
Standard model compression pipelines (structured channel pruning + static INT8 post-training quantization) optimize average accuracy and can suffer severe activation-outlier collapse or minority-recall degradation on imbalanced agricultural datasets.

This repository provides a reproducible evaluation pipeline:
1. **Phase 1 — Diagnostic Benchmark:** Evaluate static INT8 PTQ calibration (`MinMax`, `Entropy`, `Percentile 99.9%`) and DepGraph structured pruning (`L1`, `L2`, `Taylor`) on CNNs (`MobileNetV2`, `EfficientNet-B0`) and a hybrid ViT (`MobileViT-S`).
2. **Phase 2 — Class-Aware Pruning & Calibration Variants:**
   - **Minimax-Taylor Saliency Pruning:** $I_{\mathrm{minimax}}(w) = \max_k |w \cdot \nabla_w \mathcal{L}_k|$
   - **Class-Weighted Percentile Calibration (`cw_pct`):** Inverse-frequency weighted 99.9th-percentile range blending with minority-tail protection (with five-variant component ablation isolating percentile clipping, balanced sampling, weighting, and tail guard).
3. **Phase 3 — Multi-Dataset & Multi-Seed Evaluation:** Deduplicated ("sterile") splits across `Poultry-Sterile` ($K=4$), `AppleLeaf9` ($K=9$), and `PlantVillage` ($K=38$).
4. **Phase 4 — Raspberry Pi 5 Profiling:** End-to-end `aarch64` ONNX Runtime 1.29.0 latency and `QLinearConv` fusion verification.

## Experiment Tracking
- **MLflow:** `sqlite:///mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlflow.db`)
- **Reports:** Timestamped Markdown reports in `reports/` (`reports/EXPERIMENT_LOG.md`)
- **Logs:** Timestamped execution logs in `logs/`
