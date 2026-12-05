# Fase 3 Generalization Ablation: poultry_sterile

- **Timestamp:** `2026-12-05_07-40-58`
- **Experiment:** `fase3_poultry_sterile_ablation`

| Arch | Seed | Sparsity | Pruning | Calib | Active Params | Size | Acc | Bal-Acc | Macro-F1 | G-Mean | MCC | ncd Rec | Worst Rec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mobilenetv2 | 42 | 0.5 | taylor | minmax | 31.4% | 0.91 MB | 0.9525 | 0.9354 | 0.9428 | 0.9343 | 0.9332 | 0.8582 | 0.8582 |
| mobilenetv2 | 42 | 0.5 | taylor | cw_mse | 31.4% | 0.91 MB | 0.9560 | 0.9382 | 0.9450 | 0.9370 | 0.9381 | 0.8582 | 0.8582 |
| mobilenetv2 | 42 | 0.5 | minimax_taylor | minmax | 32.0% | 0.92 MB | 0.9468 | 0.9230 | 0.9272 | 0.9207 | 0.9252 | 0.8156 | 0.8156 |
| mobilenetv2 | 42 | 0.5 | minimax_taylor | cw_mse | 32.0% | 0.92 MB | 0.9462 | 0.9262 | 0.9269 | 0.9246 | 0.9244 | 0.8369 | 0.8369 |

## Notes
- gamma=1.0, epochs=15
