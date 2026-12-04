# Fase 3 Generalization Ablation: poultry_sterile

- **Timestamp:** `2026-12-05_00-43-50`
- **Experiment:** `fase3_poultry_sterile_ablation`

| Arch | Seed | Sparsity | Pruning | Calib | Active Params | Size | Acc | Bal-Acc | Macro-F1 | G-Mean | MCC | ncd Rec | Worst Rec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| efficientnet_b0 | 123 | 0.3 | taylor | minmax | 61.4% | 3.06 MB | 0.8727 | 0.8328 | 0.8508 | 0.8218 | 0.8289 | 0.6454 | 0.6454 |
| efficientnet_b0 | 123 | 0.3 | taylor | cw_mse | 61.4% | 3.06 MB | 0.9682 | 0.9555 | 0.9581 | 0.9549 | 0.9553 | 0.9007 | 0.9007 |
| efficientnet_b0 | 123 | 0.3 | minimax_taylor | minmax | 60.7% | 3.02 MB | 0.8125 | 0.7933 | 0.7788 | 0.7892 | 0.7444 | 0.7163 | 0.7123 |
| efficientnet_b0 | 123 | 0.3 | minimax_taylor | cw_mse | 60.7% | 3.02 MB | 0.9554 | 0.9312 | 0.9383 | 0.9289 | 0.9374 | 0.8227 | 0.8227 |
| efficientnet_b0 | 2026 | 0.3 | taylor | minmax | 62.4% | 3.10 MB | 0.8912 | 0.8171 | 0.8437 | 0.7895 | 0.8490 | 0.4894 | 0.4894 |
| efficientnet_b0 | 2026 | 0.3 | taylor | cw_mse | 62.4% | 3.10 MB | 0.9705 | 0.9627 | 0.9648 | 0.9625 | 0.9586 | 0.9291 | 0.9291 |
| efficientnet_b0 | 2026 | 0.3 | minimax_taylor | minmax | 61.3% | 3.04 MB | 0.8235 | 0.7846 | 0.7949 | 0.7723 | 0.7634 | 0.6241 | 0.6241 |
| efficientnet_b0 | 2026 | 0.3 | minimax_taylor | cw_mse | 61.3% | 3.04 MB | 0.9583 | 0.9529 | 0.9525 | 0.9528 | 0.9416 | 0.9291 | 0.9291 |

## Notes
- gamma=1.0, epochs=15
