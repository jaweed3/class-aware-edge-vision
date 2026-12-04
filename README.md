# Class-Aware Edge Vision

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24849000.svg)](https://doi.org/10.5281/zenodo.24849000)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

**Class-Aware Compression Pipeline (Pruning + Calibration) for Imbalanced Agricultural Edge Vision**

## Overview
Standard model compression pipelines (structured channel pruning + post-training INT8 quantization) optimize average accuracy and disproportionally degrade **minority-class recall** (e.g., rare/fatal crop and poultry diseases such as Newcastle Disease).

This repository implements a clean, end-to-end class-aware compression framework:
1. **Fase 1 — Diagnostic Benchmark:** Evaluate modern PTQ calibration (`MinMax`, `Entropy/KL`, `Percentile 99.9%`) and DepGraph structured pruning (`L1`, `L2`, `Taylor`) on CNNs (`MobileNetV2`, `EfficientNet-B0`) and Hybrid ViT (`MobileViT-S`).
2. **Fase 2 — Class-Aware Methods:**
   - **Minimax / Worst-Class Taylor Saliency Pruning:** $I_c = \max_k |W_c \cdot \nabla_{W_c} \mathcal{L}_k|$
   - **Class-Weighted Calibration:** Inverse-frequency weighted MSE / AdaRound optimization.
3. **Fase 3 — Multi-Dataset & Multi-Seed Ablation**
4. **Fase 4 — Raspberry Pi 5 ONNX Runtime Profiling**

## Experiment Tracking
- **MLflow:** `sqlite:///mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlflow.db`)
- **Reports:** Timestamped Markdown reports in `reports/` (`reports/EXPERIMENT_LOG.md`)
- **Logs:** Timestamped execution logs in `logs/`
