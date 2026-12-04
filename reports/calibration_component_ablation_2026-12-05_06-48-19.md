# Calibration Component Ablation (Taylor-Pruned Models, 3 Seeds)

- **Timestamp:** `2026-12-05_06-48-19`
- **Experiment:** `calibration_component_ablation`

| Dataset | Arch | Sparsity | Variant | Seeds | Acc | Bal-Acc | Macro-F1 | Minority Rec | Worst Rec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| appleleaf9 | efficientnet_b0 | 0.3 | cw_no_guard | 3 | 0.9398 ± 0.0075 | 0.9182 ± 0.0079 | 0.9138 ± 0.0066 | 0.8667 ± 0.0416 | 0.7611 ± 0.0369 |
| appleleaf9 | efficientnet_b0 | 0.3 | percentile_plain | 3 | 0.9297 ± 0.0098 | 0.9124 ± 0.0034 | 0.8991 ± 0.0062 | 0.8600 ± 0.0400 | 0.7374 ± 0.0257 |
| appleleaf9 | efficientnet_b0 | 0.3 | tail_guard_only | 3 | 0.9317 ± 0.0070 | 0.9092 ± 0.0032 | 0.9026 ± 0.0059 | 0.8867 ± 0.0115 | 0.7043 ± 0.0406 |
| appleleaf9 | mobilenetv2 | 0.5 | cw_no_guard | 3 | 0.9384 ± 0.0055 | 0.9127 ± 0.0067 | 0.9065 ± 0.0042 | 0.8800 ± 0.0529 | 0.6882 ± 0.0093 |
| appleleaf9 | mobilenetv2 | 0.5 | percentile_plain | 3 | 0.9283 ± 0.0078 | 0.9048 ± 0.0090 | 0.8965 ± 0.0074 | 0.8800 ± 0.0400 | 0.6828 ± 0.0093 |
| appleleaf9 | mobilenetv2 | 0.5 | tail_guard_only | 3 | 0.9351 ± 0.0067 | 0.9082 ± 0.0078 | 0.9028 ± 0.0058 | 0.8733 ± 0.0643 | 0.6828 ± 0.0186 |
