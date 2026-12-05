# Class-Aware Edge Vision

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24849000.svg)](https://doi.org/10.5281/zenodo.24849000)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

**Class-Aware Compression Pipeline (Pruning + Calibration) for Imbalanced Agricultural Edge Vision**

## Overview
Standard model compression pipelines (structured channel pruning + post-training INT8 quantization) optimize average accuracy and disproportionally degrade **minority-class recall** (e.g., rare/fatal crop and poultry diseases such as Newcastle Disease).

This repository implements a clean, end-to-end class-aware compression framework:
1. **Phase 1 — Diagnostic Benchmark:** Evaluate modern PTQ calibration (`MinMax`, `Entropy/KL`, `Percentile 99.9%`) and DepGraph structured pruning (`L1`, `L2`, `Taylor`) on CNNs (`MobileNetV2`, `EfficientNet-B0`) and Hybrid ViT (`MobileViT-S`).
2. **Phase 2 — Class-Aware Methods:**
   - **Minimax / Worst-Class Taylor Saliency Pruning:** $I_{\mathrm{minimax}}(w) = \max_k |w \cdot \nabla_w \mathcal{L}_k|$
   - **Class-Weighted Percentile Calibration (`cw_pct`):** Inverse-frequency weighted 99.9th-percentile range blending with minority-tail protection (logged as `cw_mse` in early raw artifacts).
3. **Phase 3 — Multi-Dataset & Multi-Seed Ablation** (`poultry_sterile`, `appleleaf9`, `plantvillage`)
4. **Phase 4 — Raspberry Pi 5 ONNX Runtime Profiling**

## Experiment Tracking
- **MLflow:** `sqlite:///mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlflow.db`)
- **Reports:** Timestamped Markdown reports in `reports/` (`reports/EXPERIMENT_LOG.md`)
- **Logs:** Timestamped execution logs in `logs/`
