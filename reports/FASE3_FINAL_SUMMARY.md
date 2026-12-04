# Fase 3 Multi-Dataset & Multi-Seed Summary Report

- **Generated:** `2026-12-05_02-02-29`
- **Datasets:** `poultry_sterile` (4 cls, IR=3.79x), `appleleaf9` (9 cls, IR=16.11x), `plantvillage` (38 cls, IR=36.28x)

| Dataset | Arch | Sparsity | Pruning | Calib | Seeds (n) | Acc | Bal-Acc | Macro-F1 | G-Mean | Minority Rec | Worst-Class Rec |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| appleleaf9 | efficientnet_b0 | 0.3 | minimax_taylor | cw_mse | 3 | 0.9173 ± 0.0113 | 0.8951 ± 0.0024 | 0.8836 ± 0.0110 | 0.8882 ± 0.0049 | 0.8467 ± 0.0945 | 0.6847 ± 0.0481 |
| appleleaf9 | efficientnet_b0 | 0.3 | minimax_taylor | minmax | 3 | 0.7911 ± 0.0821 | 0.7101 ± 0.0701 | 0.7106 ± 0.0930 | 0.6505 ± 0.1043 | 0.5667 ± 0.0231 | 0.2151 ± 0.1464 |
| appleleaf9 | efficientnet_b0 | 0.3 | taylor | cw_mse | 3 | 0.9460 ± 0.0091 | 0.9237 ± 0.0134 | 0.9191 ± 0.0110 | 0.9203 ± 0.0138 | 0.8600 ± 0.0529 | 0.7742 ± 0.0279 |
| appleleaf9 | efficientnet_b0 | 0.3 | taylor | minmax | 3 | 0.8721 ± 0.0323 | 0.7821 ± 0.0794 | 0.8081 ± 0.0594 | 0.7492 ± 0.0974 | 0.6800 ± 0.2117 | 0.3387 ± 0.1163 |
| appleleaf9 | mobilenetv2 | 0.5 | minimax_taylor | cw_mse | 3 | 0.9229 ± 0.0074 | 0.8974 ± 0.0130 | 0.8877 ± 0.0081 | 0.8911 ± 0.0143 | 0.8733 ± 0.0503 | 0.6613 ± 0.0323 |
| appleleaf9 | mobilenetv2 | 0.5 | minimax_taylor | minmax | 3 | 0.9511 ± 0.0036 | 0.9142 ± 0.0052 | 0.9154 ± 0.0012 | 0.9101 ± 0.0040 | 0.8333 ± 0.0833 | 0.7305 ± 0.0333 |
| appleleaf9 | mobilenetv2 | 0.5 | taylor | cw_mse | 3 | 0.9389 ± 0.0052 | 0.9121 ± 0.0023 | 0.9060 ± 0.0015 | 0.9071 ± 0.0017 | 0.8867 ± 0.0757 | 0.6882 ± 0.0093 |
| appleleaf9 | mobilenetv2 | 0.5 | taylor | minmax | 3 | 0.9567 ± 0.0059 | 0.9236 ± 0.0125 | 0.9271 ± 0.0118 | 0.9205 ± 0.0125 | 0.8133 ± 0.0503 | 0.7641 ± 0.0088 |
| plantvillage | efficientnet_b0 | 0.3 | minimax_taylor | cw_mse | 1 | 0.9865 | 0.9824 | 0.9799 | 0.9819 | 1.0000 | 0.8462 |
| plantvillage | efficientnet_b0 | 0.3 | minimax_taylor | minmax | 1 | 0.5142 | 0.4249 | 0.4286 | 0.0000 | 0.0000 | 0.0000 |
| plantvillage | efficientnet_b0 | 0.3 | taylor | cw_mse | 1 | 0.9897 | 0.9869 | 0.9850 | 0.9866 | 1.0000 | 0.8729 |
| plantvillage | efficientnet_b0 | 0.3 | taylor | minmax | 1 | 0.3172 | 0.2985 | 0.2933 | 0.0000 | 0.4444 | 0.0000 |
| plantvillage | mobilenetv2 | 0.5 | minimax_taylor | cw_mse | 1 | 0.9771 | 0.9636 | 0.9663 | 0.9615 | 0.6667 | 0.6667 |
| plantvillage | mobilenetv2 | 0.5 | minimax_taylor | minmax | 1 | 0.9811 | 0.9704 | 0.9721 | 0.9690 | 0.7222 | 0.7222 |
| plantvillage | mobilenetv2 | 0.5 | taylor | cw_mse | 1 | 0.9773 | 0.9651 | 0.9675 | 0.9639 | 0.7778 | 0.7778 |
| plantvillage | mobilenetv2 | 0.5 | taylor | minmax | 1 | 0.9854 | 0.9755 | 0.9775 | 0.9741 | 0.7222 | 0.7222 |
| poultry_sterile | efficientnet_b0 | 0.3 | minimax_taylor | cw_mse | 3 | 0.9587 ± 0.0035 | 0.9472 ± 0.0141 | 0.9493 ± 0.0098 | 0.9464 ± 0.0153 | 0.8960 ± 0.0636 | 0.8960 ± 0.0636 |
| poultry_sterile | efficientnet_b0 | 0.3 | minimax_taylor | minmax | 3 | 0.8212 ± 0.0078 | 0.8009 ± 0.0212 | 0.7932 ± 0.0135 | 0.7935 ± 0.0237 | 0.7234 ± 0.1030 | 0.6736 ± 0.0451 |
| poultry_sterile | efficientnet_b0 | 0.3 | taylor | cw_mse | 3 | 0.9695 ± 0.0012 | 0.9614 ± 0.0054 | 0.9625 ± 0.0038 | 0.9611 ± 0.0056 | 0.9267 ± 0.0249 | 0.9267 ± 0.0249 |
| poultry_sterile | efficientnet_b0 | 0.3 | taylor | minmax | 3 | 0.8762 ± 0.0136 | 0.8276 ± 0.0091 | 0.8496 ± 0.0054 | 0.8130 ± 0.0206 | 0.6099 ± 0.1073 | 0.6099 ± 0.1073 |
| poultry_sterile | mobilenetv2 | 0.5 | minimax_taylor | cw_mse | 3 | 0.9396 ± 0.0100 | 0.9240 ± 0.0080 | 0.9246 ± 0.0092 | 0.9229 ± 0.0080 | 0.8534 ± 0.0041 | 0.8534 ± 0.0041 |
| poultry_sterile | mobilenetv2 | 0.5 | minimax_taylor | minmax | 3 | 0.9443 ± 0.0102 | 0.9187 ± 0.0175 | 0.9288 ± 0.0125 | 0.9159 ± 0.0194 | 0.8038 ± 0.0523 | 0.8038 ± 0.0523 |
| poultry_sterile | mobilenetv2 | 0.5 | taylor | cw_mse | 3 | 0.9471 ± 0.0117 | 0.9252 ± 0.0230 | 0.9316 ± 0.0165 | 0.9228 ± 0.0251 | 0.8274 ± 0.0781 | 0.8274 ± 0.0781 |
| poultry_sterile | mobilenetv2 | 0.5 | taylor | minmax | 3 | 0.9441 ± 0.0174 | 0.9096 ± 0.0360 | 0.9234 ± 0.0262 | 0.9036 ± 0.0407 | 0.7565 ± 0.1206 | 0.7565 ± 0.1206 |
