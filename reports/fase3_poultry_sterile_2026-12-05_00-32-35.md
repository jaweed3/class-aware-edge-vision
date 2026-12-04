# Fase 3 Generalization Ablation: poultry_sterile

- **Timestamp:** `2026-12-05_00-32-35`
- **Experiment:** `fase3_poultry_sterile_ablation`

| Arch | Seed | Sparsity | Pruning | Calib | Active Params | Size | Acc | Bal-Acc | Macro-F1 | G-Mean | MCC | ncd Rec | Worst Rec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mobilenetv2 | 123 | 0.5 | taylor | minmax | 31.6% | 0.91 MB | 0.9641 | 0.9510 | 0.9536 | 0.9504 | 0.9496 | 0.8936 | 0.8936 |
| mobilenetv2 | 123 | 0.5 | taylor | cw_mse | 31.6% | 0.91 MB | 0.9606 | 0.9508 | 0.9505 | 0.9504 | 0.9448 | 0.9078 | 0.9078 |
| mobilenetv2 | 123 | 0.5 | minimax_taylor | minmax | 31.4% | 0.90 MB | 0.9334 | 0.8994 | 0.9149 | 0.8943 | 0.9073 | 0.7447 | 0.7447 |
| mobilenetv2 | 123 | 0.5 | minimax_taylor | cw_mse | 31.4% | 0.90 MB | 0.9282 | 0.9149 | 0.9140 | 0.9137 | 0.9002 | 0.8511 | 0.8511 |
| mobilenetv2 | 2026 | 0.5 | taylor | minmax | 31.8% | 0.91 MB | 0.9329 | 0.8915 | 0.9102 | 0.8845 | 0.9060 | 0.7092 | 0.7092 |
| mobilenetv2 | 2026 | 0.5 | taylor | cw_mse | 31.8% | 0.91 MB | 0.9404 | 0.9185 | 0.9243 | 0.9166 | 0.9164 | 0.8227 | 0.8227 |
| mobilenetv2 | 2026 | 0.5 | minimax_taylor | minmax | 30.1% | 0.88 MB | 0.9456 | 0.9234 | 0.9321 | 0.9214 | 0.9237 | 0.8227 | 0.8227 |
| mobilenetv2 | 2026 | 0.5 | minimax_taylor | cw_mse | 30.1% | 0.88 MB | 0.9439 | 0.9283 | 0.9300 | 0.9273 | 0.9211 | 0.8582 | 0.8582 |

## Notes
- gamma=1.0, epochs=15
