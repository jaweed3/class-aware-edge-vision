# Fase 3 Generalization Ablation: plantvillage

- **Timestamp:** `2026-12-04_23-47-30`
- **Experiment:** `fase3_plantvillage_ablation`

| Arch | Seed | Sparsity | Pruning | Calib | Active Params | Size | Acc | Bal-Acc | Macro-F1 | G-Mean | MCC | potato___healthy Rec | Worst Rec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mobilenetv2 | 42 | 0.5 | taylor | minmax | 31.5% | 0.92 MB | 0.9854 | 0.9755 | 0.9775 | 0.9741 | 0.9847 | 0.7222 | 0.7222 |
| mobilenetv2 | 42 | 0.5 | taylor | cw_mse | 31.5% | 0.92 MB | 0.9773 | 0.9651 | 0.9675 | 0.9639 | 0.9762 | 0.7778 | 0.7778 |
| mobilenetv2 | 42 | 0.5 | minimax_taylor | minmax | 31.9% | 0.93 MB | 0.9811 | 0.9704 | 0.9721 | 0.9690 | 0.9802 | 0.7222 | 0.7222 |
| mobilenetv2 | 42 | 0.5 | minimax_taylor | cw_mse | 31.9% | 0.93 MB | 0.9771 | 0.9636 | 0.9663 | 0.9615 | 0.9760 | 0.6667 | 0.6667 |

## Notes
- gamma=1.0, epochs=8
