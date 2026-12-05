# Calibration Component Ablation (Taylor-Pruned Models, All Datasets)

- **Timestamp:** `2026-12-05_08-34-06`
- **Experiment:** `calibration_component_ablation`

| Dataset | Arch | Sparsity | Variant | Seeds | Acc | Bal-Acc | Macro-F1 | Minority Rec | Worst Rec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| appleleaf9 | efficientnet_b0 | 0.3 | cw_no_guard | 3 | 0.9398 ± 0.0075 | 0.9182 ± 0.0079 | 0.9138 ± 0.0066 | 0.8667 ± 0.0416 | 0.7611 ± 0.0369 |
| appleleaf9 | efficientnet_b0 | 0.3 | cw_pct | 3 | 0.9460 ± 0.0091 | 0.9237 ± 0.0134 | 0.9191 ± 0.0110 | 0.8600 ± 0.0529 | 0.7742 ± 0.0279 |
| appleleaf9 | efficientnet_b0 | 0.3 | percentile_balanced | 3 | 0.9341 ± 0.0181 | 0.9145 ± 0.0137 | 0.9122 ± 0.0085 | 0.8533 ± 0.0306 | 0.7744 ± 0.0385 |
| appleleaf9 | efficientnet_b0 | 0.3 | percentile_plain | 3 | 0.9297 ± 0.0098 | 0.9124 ± 0.0034 | 0.8991 ± 0.0062 | 0.8600 ± 0.0400 | 0.7374 ± 0.0257 |
| appleleaf9 | efficientnet_b0 | 0.3 | tail_guard_only | 3 | 0.9317 ± 0.0070 | 0.9092 ± 0.0032 | 0.9026 ± 0.0059 | 0.8867 ± 0.0115 | 0.7043 ± 0.0406 |
| appleleaf9 | mobilenetv2 | 0.5 | cw_no_guard | 3 | 0.9384 ± 0.0055 | 0.9127 ± 0.0067 | 0.9065 ± 0.0042 | 0.8800 ± 0.0529 | 0.6882 ± 0.0093 |
| appleleaf9 | mobilenetv2 | 0.5 | cw_pct | 3 | 0.9389 ± 0.0052 | 0.9121 ± 0.0023 | 0.9060 ± 0.0015 | 0.8867 ± 0.0757 | 0.6882 ± 0.0093 |
| appleleaf9 | mobilenetv2 | 0.5 | percentile_balanced | 3 | 0.9371 ± 0.0041 | 0.9104 ± 0.0055 | 0.9040 ± 0.0025 | 0.8733 ± 0.0462 | 0.6828 ± 0.0093 |
| appleleaf9 | mobilenetv2 | 0.5 | percentile_plain | 3 | 0.9283 ± 0.0078 | 0.9048 ± 0.0090 | 0.8965 ± 0.0074 | 0.8800 ± 0.0400 | 0.6828 ± 0.0093 |
| appleleaf9 | mobilenetv2 | 0.5 | tail_guard_only | 3 | 0.9351 ± 0.0067 | 0.9082 ± 0.0078 | 0.9028 ± 0.0058 | 0.8733 ± 0.0643 | 0.6828 ± 0.0186 |
| plantvillage | efficientnet_b0 | 0.3 | cw_no_guard | 1 | 0.9843 | 0.9805 | 0.9790 | 1.0000 | 0.8983 |
| plantvillage | efficientnet_b0 | 0.3 | cw_pct | 1 | 0.9897 | 0.9869 | 0.9850 | 1.0000 | 0.8729 |
| plantvillage | efficientnet_b0 | 0.3 | percentile_balanced | 1 | 0.9896 | 0.9867 | 0.9853 | 1.0000 | 0.9112 |
| plantvillage | efficientnet_b0 | 0.3 | percentile_plain | 1 | 0.9891 | 0.9860 | 0.9836 | 1.0000 | 0.9068 |
| plantvillage | efficientnet_b0 | 0.3 | tail_guard_only | 1 | 0.9897 | 0.9866 | 0.9843 | 1.0000 | 0.8876 |
| plantvillage | mobilenetv2 | 0.5 | cw_no_guard | 1 | 0.9797 | 0.9685 | 0.9707 | 0.7778 | 0.7778 |
| plantvillage | mobilenetv2 | 0.5 | cw_pct | 1 | 0.9773 | 0.9651 | 0.9675 | 0.7778 | 0.7778 |
| plantvillage | mobilenetv2 | 0.5 | percentile_balanced | 1 | 0.9814 | 0.9685 | 0.9718 | 0.7222 | 0.7222 |
| plantvillage | mobilenetv2 | 0.5 | percentile_plain | 1 | 0.9820 | 0.9687 | 0.9720 | 0.6667 | 0.6667 |
| plantvillage | mobilenetv2 | 0.5 | tail_guard_only | 1 | 0.9807 | 0.9681 | 0.9713 | 0.7222 | 0.7222 |
| poultry_sterile | efficientnet_b0 | 0.3 | cw_no_guard | 3 | 0.9689 ± 0.0030 | 0.9628 ± 0.0042 | 0.9634 ± 0.0037 | 0.9362 ± 0.0188 | 0.9362 ± 0.0188 |
| poultry_sterile | efficientnet_b0 | 0.3 | cw_pct | 3 | 0.9684 ± 0.0020 | 0.9610 ± 0.0049 | 0.9612 ± 0.0034 | 0.9291 ± 0.0284 | 0.9291 ± 0.0284 |
| poultry_sterile | efficientnet_b0 | 0.3 | percentile_balanced | 3 | 0.9716 ± 0.0010 | 0.9685 ± 0.0019 | 0.9657 ± 0.0010 | 0.9551 ± 0.0082 | 0.9550 ± 0.0080 |
| poultry_sterile | efficientnet_b0 | 0.3 | percentile_plain | 3 | 0.9705 ± 0.0046 | 0.9662 ± 0.0050 | 0.9642 ± 0.0044 | 0.9480 ± 0.0148 | 0.9479 ± 0.0146 |
| poultry_sterile | efficientnet_b0 | 0.3 | tail_guard_only | 3 | 0.9684 ± 0.0022 | 0.9640 ± 0.0043 | 0.9619 ± 0.0020 | 0.9456 ± 0.0164 | 0.9449 ± 0.0151 |
| poultry_sterile | mobilenetv2 | 0.5 | cw_no_guard | 3 | 0.9524 ± 0.0123 | 0.9354 ± 0.0205 | 0.9395 ± 0.0168 | 0.8605 ± 0.0573 | 0.8605 ± 0.0573 |
| poultry_sterile | mobilenetv2 | 0.5 | cw_pct | 3 | 0.9524 ± 0.0106 | 0.9358 ± 0.0163 | 0.9400 ± 0.0138 | 0.8629 ± 0.0427 | 0.8629 ± 0.0427 |
| poultry_sterile | mobilenetv2 | 0.5 | percentile_balanced | 3 | 0.9529 ± 0.0096 | 0.9351 ± 0.0170 | 0.9401 ± 0.0137 | 0.8558 ± 0.0498 | 0.8558 ± 0.0498 |
| poultry_sterile | mobilenetv2 | 0.5 | percentile_plain | 3 | 0.9533 ± 0.0126 | 0.9354 ± 0.0213 | 0.9405 ± 0.0181 | 0.8558 ± 0.0611 | 0.8558 ± 0.0611 |
| poultry_sterile | mobilenetv2 | 0.5 | tail_guard_only | 3 | 0.9531 ± 0.0107 | 0.9361 ± 0.0199 | 0.9407 ± 0.0155 | 0.8605 ± 0.0603 | 0.8605 ± 0.0603 |
