# Fase 3 Generalization Ablation: poultry_sterile

- **Timestamp:** `2026-12-05_07-31-56`
- **Experiment:** `fase3_poultry_sterile_ablation`

| Arch | Seed | Sparsity | Pruning | Calib | Active Params | Size | Acc | Bal-Acc | Macro-F1 | G-Mean | MCC | ncd Rec | Worst Rec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| efficientnet_b0 | 42 | 0.3 | taylor | minmax | 62.1% | 3.08 MB | 0.8929 | 0.8623 | 0.8756 | 0.8577 | 0.8523 | 0.7305 | 0.7305 |
| efficientnet_b0 | 42 | 0.3 | taylor | cw_mse | 62.1% | 3.08 MB | 0.9664 | 0.9648 | 0.9607 | 0.9648 | 0.9530 | 0.9574 | 0.9574 |
| efficientnet_b0 | 42 | 0.3 | minimax_taylor | minmax | 61.0% | 3.04 MB | 0.6979 | 0.6840 | 0.6664 | 0.6470 | 0.6174 | 0.6454 | 0.3770 |
| efficientnet_b0 | 42 | 0.3 | minimax_taylor | cw_mse | 61.0% | 3.04 MB | 0.9508 | 0.9298 | 0.9361 | 0.9281 | 0.9310 | 0.8369 | 0.8369 |

## Notes
- gamma=1.0, epochs=15
