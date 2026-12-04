# Class-Aware Structured Pruning and Post-Training Quantization for Imbalanced Agricultural Edge Vision

> **Format Note:** Compact Q4 journal manuscript draft. Per request, **Methodology** and **Results** are presented first with full experimental precision; **Raspberry Pi 5** edge profiling uses `[PLACEHOLDER: ...]` pending ongoing hardware runs. Concise **Abstract**, **Introduction**, **Related Work**, and **Conclusion** follow to complete the manuscript structure.

---

## 1. Methodology

### 1.1 Problem Formulation
Let $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$ be an imbalanced multi-class vision dataset with $K$ classes and class counts $N_1, \dots, N_K$, where the imbalance ratio is $\text{IR} = \max_k N_k / \min_k N_k \gg 1$. Deploying a pre-trained FP32 neural network $f_\theta$ onto an edge CPU (e.g., Raspberry Pi 5 via ONNX Runtime) requires structured channel pruning to a target sparsity $s \in (0,1)$ followed by static INT8 post-training quantization (PTQ). Standard pipelines optimize global empirical loss $\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^N \ell(f_\theta(x_i), y_i)$ and global activation ranges, causing disproportionate degradation on minority and worst-performing classes \cite{hooker2020compressed,tran2022pruning}. We address both stages with a **class-aware compression pipeline** consisting of: (1) **Minimax-Taylor DepGraph Pruning**, and (2) **Class-Weighted Percentile Calibration (`cw_mse`)**.

### 1.2 Stage 1: DepGraph Minimax-Taylor Structured Pruning
We adopt **DepGraph** (`torch_pruning`) \cite{fang2023depgraph} to automatically resolve inter-layer structural couplings (residual connections, depthwise separable convolutions, and Squeeze-and-Excitation blocks) into prunable parameter groups $g \in \mathcal{G}$, while protecting the final classification head (`classifier` / `head` / `fc`).

Standard first-order Taylor pruning \cite{molchanov2019importance} scores each parameter $w$ by $|w \cdot \nabla_w \mathcal{L}|$ computed over mixed mini-batches, which biases importance toward majority classes. To protect minority-class representations, we compute **per-class Taylor saliency** over up to 16 calibration batches and assign each parameter its **worst-case (minimax) class importance**:
$$I_{\text{minimax}}(w) = \max_{k \in \{1,\dots,K\}} \left| w \cdot \frac{\partial \mathcal{L}_k}{\partial w} \right|$$
where $\mathcal{L}_k$ is the cross-entropy loss evaluated exclusively on samples of class $k$. Within DepGraph's `GroupTaylorImportance` (with `group_reduction="mean"` and `normalizer="mean"`), we inject the minimax gradient proxy $\tilde{g}_w = I_{\text{minimax}}(w) / (\text{sign}(w)\cdot\max(|w|, 10^{-12}))$ so that $|w \cdot \tilde{g}_w| = I_{\text{minimax}}(w)$. Global structural pruning is applied in a single step (`iterative_steps=1`) at target sparsity $s \in \{0.3, 0.5\}$, followed by brief fine-tuning with AdamW ($\text{lr}=5\times 10^{-5}$, weight decay $10^{-4}$, cosine annealing, selecting the checkpoint with highest validation Macro-F1).

### 1.3 Stage 2: Class-Weighted Percentile INT8 Calibration (`cw_mse`)
After exporting the pruned FP32 model to ONNX (opset 17) and running `quant_pre_process`, we perform static QDQ INT8 quantization (per-channel `QInt8` weights, `QUInt8` activations). Standard `MinMax` and `Entropy` calibration collapse on networks with asymmetric/heavy-tailed activations such as SiLU/Swish in `EfficientNet-B0` \cite{wu2020integer,nagel2021white}.

To stabilize activation ranges without Quantization-Aware Training (QAT), we compute per-class `Percentile` (99.9%, 2048 histogram bins) dynamic ranges $[l_k^{(t)}, u_k^{(t)}]$ for every intermediate activation tensor $t$ using $S=16$ randomly sampled training images per class ($K \times S$ total calibration samples, batch size 8). Each class $k$ is assigned a normalized inverse-frequency weight:
$$w_k = \frac{\tilde{w}_k}{\sum_{j=1}^K \tilde{w}_j}, \qquad \tilde{w}_k = \left(\frac{N}{K \cdot \max(1, N_k)}\right)^\gamma$$
with $\gamma = 1.0$. The calibrated tensor bounds are blended across classes and guarded against minority-tail clipping:
$$l^{(t)} = \min\left(\sum_{k=1}^K w_k l_k^{(t)},\; l_{k_{\min}}^{(t)}\right), \qquad u^{(t)} = \max\left(\sum_{k=1}^K w_k u_k^{(t)},\; u_{k_{\min}}^{(t)}\right)$$
where $k_{\min} = \arg\min_k N_k$ is the minority class. These bounds are passed directly to ONNX Runtime's `quantize_static` via `TensorQuantOverrides`.

### 1.4 Experimental Setup
- **Datasets (Deduplicated / Sterilized):** All datasets were deduplicated via exact hash and perceptual dHash prior to stratified train/val/test splitting, using $224\times 224$ RGB inputs with ImageNet normalization:
  1. **Poultry Sterile** (`poultry_sterile`) \cite{machuve2022poultry}: 4 classes (`cocci`, `healthy`, `ncd`, `salmo`), minority class `ncd`, $\text{IR} = 3.79\times$, test $n=1{,}728$.
  2. **AppleLeaf9** (`appleleaf9`) \cite{yang2022appleleaf9}: 9 classes, 13,999 sterile images (34 exact + 549 dHash duplicates removed), minority class `grey_spot` (234 train) vs. majority `scab` (3,769 train), $\text{IR} = 16.11\times$, test $n=2{,}100$.
  3. **PlantVillage** (`plantvillage`) \cite{mohanty2016using}: 38 classes, 43,441 sterile images (13 exact + 2 dHash duplicates removed), minority class `potato___healthy` (85 train) vs. majority `orange___haunglongbing__citrus_greening` (3,084 train), $\text{IR} = 36.28\times$, test $n=6{,}517$.
- **Architectures & Baselines:** `MobileNetV2` \cite{sandler2018mobilenetv2} ($s=0.5$, 12–15 fine-tune epochs), `EfficientNet-B0` \cite{tan2019efficientnet} ($s=0.3$, 10–15 fine-tune epochs), and `MobileViT-S` \cite{mehta2022mobilevit} (Fase 1 calibration diagnostic). Baselines include $L_1$, $L_2$, and standard `Taylor` pruning, paired with `MinMax`, `Entropy`, and `Percentile (99.9%)` PTQ.
- **Metrics:** Overall Accuracy, Balanced Accuracy \cite{brodersen2010balanced}, Macro-F1, Geometric Mean of class recalls (G-Mean), Matthews Correlation Coefficient (MCC) \cite{chicco2020advantages}, Minority-Class Recall, and Worst-Class Recall. Multi-seed runs use $n=3$ seeds (`poultry_sterile`, `appleleaf9`) and $n=1$ seed (`plantvillage`).
- **Edge Profiling (Ongoing):** INT8 QDQ ONNX models are profiled on **Raspberry Pi 5** (ARMv8 CPU, ONNX Runtime `CPUExecutionProvider`, 1 and 4 threads, 15 warmup + 100 timed runs) for mean/p95 latency (ms), throughput (FPS), peak RSS memory (MB), and `QLinearConv` operator fusion counts.

---

## 2. Results

### 2.1 Fase 1: Diagnostic Benchmark (Calibration & Pruning Baselines on Poultry Sterile)
Table 1 summarizes the Fase 1 PTQ calibration diagnostic (64 calibration samples, batch size 8) on unpruned `poultry_sterile` models. While `MobileNetV2` remains stable across calibrators (97.57%–97.92% accuracy), `EfficientNet-B0` and `MobileViT-S` suffer severe degradation under `MinMax` and `Entropy`: `EfficientNet-B0` drops from 98.55% (FP32) to 91.09% (`MinMax`/`Entropy` random), and `MobileViT-S` drops from 98.03% to 82.35%–87.96% with `ncd` recall collapsing by $-18.44\%$ (to 78.01%). `Percentile (99.9%)` largely restores both architectures (98.15% on `EfficientNet-B0`, 97.69% on `MobileViT-S`).

**Table 1.** Fase 1 PTQ calibration diagnostic on unpruned `poultry_sterile` ($n=1{,}728$).

| Architecture | Precision / Calibrator | Sampling | Size (MB) | Acc | Macro-F1 | NCD Recall | $\Delta$ NCD Rec |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` | FP32 | — | — | 0.9792 | 0.9757 | 0.9433 | — |
| `MobileNetV2` | INT8 `MinMax` / `Entropy` | Random | 2.48 | 0.9792 | 0.9771 | 0.9574 | +0.0142 |
| `MobileNetV2` | INT8 `Percentile (99.9%)` | Balanced | 2.48 | 0.9769 | 0.9722 | 0.9645 | +0.0213 |
| `EfficientNet-B0` | FP32 | — | — | 0.9855 | 0.9822 | 0.9574 | — |
| `EfficientNet-B0` | INT8 `MinMax` / `Entropy` | Random | 4.67 | 0.9109 | 0.8896 | 0.9645 | +0.0071 |
| `EfficientNet-B0` | INT8 `Percentile (99.9%)` | Random | 4.67 | 0.9815 | 0.9783 | 0.9504 | -0.0071 |
| `MobileViT-S` | FP32 | — | — | 0.9803 | 0.9795 | 0.9645 | — |
| `MobileViT-S` | INT8 `MinMax` / `Entropy` | Random | 5.55 | 0.8796 | 0.8637 | 0.7801 | -0.1844 |
| `MobileViT-S` | INT8 `Percentile (99.9%)` | Balanced | 5.55 | 0.9751 | 0.9733 | 0.9574 | -0.0071 |

When DepGraph pruning is combined with default `MinMax` INT8 PTQ (Table 2), magnitude pruning ($L_1$, $L_2$) severely degrades `ncd` recall at 50% sparsity (`MobileNetV2` $L_2$: 53.19% INT8 `ncd` recall; `EfficientNet-B0` $L_2$: 4.96% INT8 `ncd` recall). Even `Taylor` pruning on `EfficientNet-B0` ($s=0.3$) drops from 97.97% FP32 accuracy (95.74% `ncd` recall) to 89.70% INT8 accuracy (72.34% `ncd` recall) under `MinMax` quantization.

**Table 2.** Fase 1 DepGraph pruning + default `MinMax` INT8 baseline on `poultry_sterile` (15 fine-tune epochs).

| Architecture | Sparsity | Method | Active Params | INT8 Size (MB) | FP32 Acc | FP32 NCD Rec | INT8 Acc | INT8 NCD Rec |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` | 0.3 | $L_1$ / $L_2$ / `Taylor` | 67.5% / 68.0% / 59.0% | 1.72 / 1.73 / 1.54 | 0.9589 / 0.9676 / 0.9734 | 0.8723 / 0.9291 / 0.9220 | 0.9554 / 0.9578 / 0.9693 | 0.8085 / 0.8865 / 0.8723 |
| `MobileNetV2` | 0.5 | $L_1$ / $L_2$ / `Taylor` | 27.8% / 32.0% / 32.2% | 0.82 / 0.91 / 0.92 | 0.9109 / 0.9288 / 0.9450 | 0.6667 / 0.7660 / 0.8298 | 0.9022 / 0.9080 / 0.9392 | 0.6454 / 0.5319 / 0.7589 |
| `EfficientNet-B0` | 0.3 | $L_1$ / $L_2$ / `Taylor` | 54.5% / 66.5% / 61.3% | 2.79 / 3.24 / 3.06 | 0.9346 / 0.9057 / 0.9797 | 0.8085 / 0.6525 / 0.9574 | 0.6204 / 0.5341 / 0.8970 | 0.3617 / 0.8440 / 0.7234 |
| `EfficientNet-B0` | 0.5 | $L_1$ / $L_2$ / `Taylor` | 21.3% / 31.5% / 29.7% | 1.43 / 1.81 / 1.75 | 0.9184 / 0.8814 / 0.9450 | 0.8156 / 0.4326 / 0.8652 | 0.6858 / 0.4682 / 0.8889 | 0.6879 / 0.0496 / 0.6170 |

### 2.2 Fase 2 & 3: Multi-Dataset & Multi-Seed Evaluation of Class-Aware Compression
Table 3 presents the complete INT8 evaluation across all three agricultural benchmarks (`poultry_sterile`, `appleleaf9`, `plantvillage`). Two clear findings emerge:

1. **`cw_mse` Eliminates Catastrophic PTQ Collapse on Pruned `EfficientNet-B0`:** Across all three datasets, standard `MinMax` calibration causes severe degradation on pruned `EfficientNet-B0` ($s=0.3$), worsening as dataset imbalance and class count grow. On `plantvillage` (38 classes, $\text{IR}=36.28\times$), `taylor + minmax` collapses to **31.72% accuracy** and **0.00% worst-class recall** (G-Mean = 0.0000), whereas `taylor + cw_mse` achieves **98.97% accuracy**, **98.50% Macro-F1**, **100.00% minority recall**, and **87.29% worst-class recall**. On `appleleaf9` ($n=3$ seeds), `taylor + cw_mse` improves accuracy from 87.21% to **94.60%**, minority recall (`grey_spot`) from 68.00% to **86.00%**, and worst-class recall from 33.87% to **77.42%** (+43.55 pp). On `poultry_sterile` ($n=3$ seeds), `taylor + cw_mse` raises accuracy from 87.62% to **96.95%** and `ncd` recall from 60.99% to **92.67%** (+31.68 pp).
2. **`minimax_taylor` Improves Minority Recall on High-Sparsity `MobileNetV2`:** At 50% sparsity on `MobileNetV2`, `minimax_taylor + cw_mse` achieves the highest minority recall on `poultry_sterile` (**85.34% $\pm$ 0.41%**, vs. 82.74% for `taylor + cw_mse` and 75.65% for `taylor + minmax`) with near-identical overall accuracy (93.96% vs. 94.71%). On `appleleaf9`, `cw_mse` boosts `MobileNetV2` minority recall from 81.33% (`taylor + minmax`) to **88.67%** (`taylor + cw_mse`) and **87.33%** (`minimax_taylor + cw_mse`), though `minimax_taylor` exhibits a slight accuracy/worst-class trade-off against `taylor` on 9-class and 38-class plant datasets.

**Table 3.** Fase 3 multi-dataset, multi-seed INT8 QDQ evaluation (`EfficientNet-B0` at $s=0.3$, `MobileNetV2` at $s=0.5$, $\gamma=1.0$).

| Dataset (IR) | Arch ($s$) | Pruning | Calib | Seeds | Acc | Bal-Acc | Macro-F1 | G-Mean | Minority Rec | Worst-Class Rec |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `poultry_sterile` (3.79×) | `effnet_b0` (0.3) | `taylor` | `minmax` | 3 | 0.8762 ± 0.0136 | 0.8276 ± 0.0091 | 0.8496 ± 0.0054 | 0.8130 ± 0.0206 | 0.6099 ± 0.1073 | 0.6099 ± 0.1073 |
| `poultry_sterile` (3.79×) | `effnet_b0` (0.3) | `taylor` | `cw_mse` | 3 | **0.9695 ± 0.0012** | **0.9614 ± 0.0054** | **0.9625 ± 0.0038** | **0.9611 ± 0.0056** | **0.9267 ± 0.0249** | **0.9267 ± 0.0249** |
| `poultry_sterile` (3.79×) | `effnet_b0` (0.3) | `minimax` | `minmax` | 3 | 0.8212 ± 0.0078 | 0.8009 ± 0.0212 | 0.7932 ± 0.0135 | 0.7935 ± 0.0237 | 0.7234 ± 0.1030 | 0.6736 ± 0.0451 |
| `poultry_sterile` (3.79×) | `effnet_b0` (0.3) | `minimax` | `cw_mse` | 3 | 0.9587 ± 0.0035 | 0.9472 ± 0.0141 | 0.9493 ± 0.0098 | 0.9464 ± 0.0153 | 0.8960 ± 0.0636 | 0.8960 ± 0.0636 |
| `poultry_sterile` (3.79×) | `mnv2` (0.5) | `taylor` | `minmax` | 3 | 0.9441 ± 0.0174 | 0.9096 ± 0.0360 | 0.9234 ± 0.0262 | 0.9036 ± 0.0407 | 0.7565 ± 0.1206 | 0.7565 ± 0.1206 |
| `poultry_sterile` (3.79×) | `mnv2` (0.5) | `taylor` | `cw_mse` | 3 | **0.9471 ± 0.0117** | **0.9252 ± 0.0230** | **0.9316 ± 0.0165** | 0.9228 ± 0.0251 | 0.8274 ± 0.0781 | 0.8274 ± 0.0781 |
| `poultry_sterile` (3.79×) | `mnv2` (0.5) | `minimax` | `minmax` | 3 | 0.9443 ± 0.0102 | 0.9187 ± 0.0175 | 0.9288 ± 0.0125 | 0.9159 ± 0.0194 | 0.8038 ± 0.0523 | 0.8038 ± 0.0523 |
| `poultry_sterile` (3.79×) | `mnv2` (0.5) | `minimax` | `cw_mse` | 3 | 0.9396 ± 0.0100 | 0.9240 ± 0.0080 | 0.9246 ± 0.0092 | **0.9229 ± 0.0080** | **0.8534 ± 0.0041** | **0.8534 ± 0.0041** |
| `appleleaf9` (16.11×) | `effnet_b0` (0.3) | `taylor` | `minmax` | 3 | 0.8721 ± 0.0323 | 0.7821 ± 0.0794 | 0.8081 ± 0.0594 | 0.7492 ± 0.0974 | 0.6800 ± 0.2117 | 0.3387 ± 0.1163 |
| `appleleaf9` (16.11×) | `effnet_b0` (0.3) | `taylor` | `cw_mse` | 3 | **0.9460 ± 0.0091** | **0.9237 ± 0.0134** | **0.9191 ± 0.0110** | **0.9203 ± 0.0138** | **0.8600 ± 0.0529** | **0.7742 ± 0.0279** |
| `appleleaf9` (16.11×) | `effnet_b0` (0.3) | `minimax` | `minmax` | 3 | 0.7911 ± 0.0821 | 0.7101 ± 0.0701 | 0.7106 ± 0.0930 | 0.6505 ± 0.1043 | 0.5667 ± 0.0231 | 0.2151 ± 0.1464 |
| `appleleaf9` (16.11×) | `effnet_b0` (0.3) | `minimax` | `cw_mse` | 3 | 0.9173 ± 0.0113 | 0.8951 ± 0.0024 | 0.8836 ± 0.0110 | 0.8882 ± 0.0049 | 0.8467 ± 0.0945 | 0.6847 ± 0.0481 |
| `appleleaf9` (16.11×) | `mnv2` (0.5) | `taylor` | `minmax` | 3 | **0.9567 ± 0.0059** | **0.9236 ± 0.0125** | **0.9271 ± 0.0118** | **0.9205 ± 0.0125** | 0.8133 ± 0.0503 | **0.7641 ± 0.0088** |
| `appleleaf9` (16.11×) | `mnv2` (0.5) | `taylor` | `cw_mse` | 3 | 0.9389 ± 0.0052 | 0.9121 ± 0.0023 | 0.9060 ± 0.0015 | 0.9071 ± 0.0017 | **0.8867 ± 0.0757** | 0.6882 ± 0.0093 |
| `appleleaf9` (16.11×) | `mnv2` (0.5) | `minimax` | `minmax` | 3 | 0.9511 ± 0.0036 | 0.9142 ± 0.0052 | 0.9154 ± 0.0012 | 0.9101 ± 0.0040 | 0.8333 ± 0.0833 | 0.7305 ± 0.0333 |
| `appleleaf9` (16.11×) | `mnv2` (0.5) | `minimax` | `cw_mse` | 3 | 0.9229 ± 0.0074 | 0.8974 ± 0.0130 | 0.8877 ± 0.0081 | 0.8911 ± 0.0143 | 0.8733 ± 0.0503 | 0.6613 ± 0.0323 |
| `plantvillage` (36.28×) | `effnet_b0` (0.3) | `taylor` | `minmax` | 1 | 0.3172 | 0.2985 | 0.2933 | 0.0000 | 0.4444 | 0.0000 |
| `plantvillage` (36.28×) | `effnet_b0` (0.3) | `taylor` | `cw_mse` | 1 | **0.9897** | **0.9869** | **0.9850** | **0.9866** | **1.0000** | **0.8729** |
| `plantvillage` (36.28×) | `effnet_b0` (0.3) | `minimax` | `minmax` | 1 | 0.5142 | 0.4249 | 0.4286 | 0.0000 | 0.0000 | 0.0000 |
| `plantvillage` (36.28×) | `effnet_b0` (0.3) | `minimax` | `cw_mse` | 1 | 0.9865 | 0.9824 | 0.9799 | 0.9819 | **1.0000** | 0.8462 |
| `plantvillage` (36.28×) | `mnv2` (0.5) | `taylor` | `minmax` | 1 | **0.9854** | **0.9755** | **0.9775** | **0.9741** | 0.7222 | 0.7222 |
| `plantvillage` (36.28×) | `mnv2` (0.5) | `taylor` | `cw_mse` | 1 | 0.9773 | 0.9651 | 0.9675 | 0.9639 | **0.7778** | **0.7778** |
| `plantvillage` (36.28×) | `mnv2` (0.5) | `minimax` | `minmax` | 1 | 0.9811 | 0.9704 | 0.9721 | 0.9690 | 0.7222 | 0.7222 |
| `plantvillage` (36.28×) | `mnv2` (0.5) | `minimax` | `cw_mse` | 1 | 0.9771 | 0.9636 | 0.9663 | 0.9615 | 0.6667 | 0.6667 |

### 2.3 Fase 4: Raspberry Pi 5 Edge Profiling `[PLACEHOLDER]`
> `[PLACEHOLDER: Raspberry Pi 5 ONNX Runtime benchmark currently executing via scripts/benchmark_rpi5.py. Insert final metrics from results/fase4_rpi5_benchmark.json once complete.]`

**Table 4.** Raspberry Pi 5 ONNX Runtime profiling (`CPUExecutionProvider`, 1T vs. 4T, 100 runs, 15 warmup).

| Model Variant | Size (MB) | `QLinearConv` Nodes | `Conv` Nodes | Latency 1T (ms) | Latency 4T (ms) | Throughput 4T (FPS) | Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mobilenetv2` FP32 (baseline) | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` |
| `mobilenetv2` $s=0.5$ INT8 (`taylor + cw_mse`) | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` |
| `mobilenetv2` $s=0.5$ INT8 (`minimax + cw_mse`) | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` |
| `efficientnet_b0` FP32 (baseline) | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` |
| `efficientnet_b0` $s=0.3$ INT8 (`taylor + cw_mse`) | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` |
| `efficientnet_b0` $s=0.3$ INT8 (`minimax + cw_mse`) | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` | `[PLACEHOLDER]` |

*Expected Pareto Analysis:* `[PLACEHOLDER: Summarize FPS/latency speedup of pruned INT8 QDQ models over FP32 baselines and QLinearConv operator fusion behavior on ARMv8 NEON.]`

---

## 3. Abstract (Compact Draft)
Deploying deep vision models on edge devices for agricultural and livestock disease diagnostics requires structured pruning and post-training INT8 quantization (PTQ). However, standard compression pipelines optimize global accuracy and disproportionately degrade minority-class recall on imbalanced field datasets. We propose a class-aware compression framework combining **DepGraph Minimax-Taylor structured pruning** ($I_c = \max_k |W_c \cdot \nabla_{W_c}\mathcal{L}_k|$) with **Class-Weighted Percentile INT8 Calibration (`cw_mse`)**, which blends per-class 99.9th-percentile activation ranges using inverse-frequency weights and minority-tail protection. Evaluated across three deduplicated agricultural benchmarks (`poultry_sterile`, `appleleaf9`, and `plantvillage`, with imbalance ratios from $3.79\times$ to $36.28\times$), `cw_mse` completely prevents catastrophic PTQ collapse in pruned `EfficientNet-B0`—recovering `plantvillage` accuracy from 31.72% (0.00% worst-class recall) to **98.97%** (**87.29%** worst-class recall) and boosting `appleleaf9` minority recall by **+18.00 pp**—while `minimax_taylor` achieves the highest `MobileNetV2` minority recall (**85.34%**) on `poultry_sterile` at 50% sparsity. `[PLACEHOLDER: Add 1-sentence Raspberry Pi 5 latency/FPS speedup result.]`

---

## 4. Introduction & Related Work (Compact Draft)
Automated disease screening in crops \cite{mohanty2016using,yang2022appleleaf9} and poultry \cite{machuve2022poultry} increasingly targets offline edge hardware such as Raspberry Pi single-board computers. To meet strict memory and latency budgets, compact backbones (`MobileNetV2` \cite{sandler2018mobilenetv2}, `EfficientNet-B0` \cite{tan2019efficientnet}, `MobileViT-S` \cite{mehta2022mobilevit}) are compressed via DepGraph structured channel pruning \cite{fang2023depgraph} and static INT8 PTQ \cite{nagel2021white,wu2020integer}. However, compression is not class-neutral: Hooker et al. \cite{hooker2020compressed} and Tran et al. \cite{tran2022pruning} showed that pruning and quantization disproportionately erase rare, long-tail representations. Concurrently, depthwise separable convolutions and asymmetric SiLU/Swish activations induce activation outliers that cause severe INT8 collapse under naive `MinMax` calibration \cite{sheng2018quantization,wu2020integer}. While class-balanced losses \cite{cui2019class} address imbalance during training, post-training compression pipelines remain class-agnostic. Our work bridges this gap by introducing class-aware saliency and calibration directly into the pruning–PTQ pipeline and evaluating with imbalance-robust metrics \cite{brodersen2010balanced,chicco2020advantages}.

---

## 5. Conclusion (Compact Draft)
We demonstrated that standard `MinMax` INT8 PTQ following structured pruning causes severe minority- and worst-class recall collapse on imbalanced agricultural datasets, particularly for SiLU-based `EfficientNet-B0`. Integrating **Class-Weighted Percentile Calibration (`cw_mse`)** with **DepGraph Taylor / Minimax-Taylor pruning** restores near-FP32 balanced accuracy and minority recall across `poultry_sterile`, `appleleaf9`, and `plantvillage` without QAT retraining. `[PLACEHOLDER: Finalize with Raspberry Pi 5 deployment takeaway.]`
