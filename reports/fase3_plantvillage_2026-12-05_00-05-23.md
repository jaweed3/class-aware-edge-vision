# Fase 3 Generalization Ablation: plantvillage

- **Timestamp:** `2026-12-05_00-05-23`
- **Experiment:** `fase3_plantvillage_ablation`

| Arch | Seed | Sparsity | Pruning | Calib | Active Params | Size | Acc | Bal-Acc | Macro-F1 | G-Mean | MCC | potato___healthy Rec | Worst Rec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| efficientnet_b0 | 42 | 0.3 | taylor | minmax | 63.1% | 3.14 MB | 0.3172 | 0.2985 | 0.2933 | 0.0000 | 0.3350 | 0.4444 | 0.0000 |
| efficientnet_b0 | 42 | 0.3 | taylor | cw_mse | 63.1% | 3.14 MB | 0.9897 | 0.9869 | 0.9850 | 0.9866 | 0.9892 | 1.0000 | 0.8729 |
| efficientnet_b0 | 42 | 0.3 | minimax_taylor | minmax | 62.4% | 3.11 MB | 0.5142 | 0.4249 | 0.4286 | 0.0000 | 0.5066 | 0.0000 | 0.0000 |
| efficientnet_b0 | 42 | 0.3 | minimax_taylor | cw_mse | 62.4% | 3.11 MB | 0.9865 | 0.9824 | 0.9799 | 0.9819 | 0.9859 | 1.0000 | 0.8462 |

## Notes
- gamma=1.0, epochs=8
