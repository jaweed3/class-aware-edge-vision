# Comprehensive Literature Review: Class-Aware Model Compression for Imbalanced Agricultural Edge Vision

## 1. Introduction to the Domain
Deep learning-based computer vision has become a cornerstone of smart agriculture, enabling automated, non-invasive diagnostics for both crop pathology and livestock health. However, deploying Convolutional Neural Networks (CNNs) and hybrid Vision Transformers (ViTs) directly onto resource-constrained edge hardware (such as Raspberry Pi single-board computers and mobile IoT nodes) requires aggressive model compression—typically **structured channel pruning** followed by **Post-Training INT8 Quantization (PTQ)**. While standard compression pipelines preserve aggregate top-1 accuracy on balanced benchmarks, real-world agricultural datasets exhibit severe **class imbalance** (long-tailed distributions where rare or fatal diseases constitute a small minority of samples). Existing compression methods optimize global error and systematically neglect minority-class preservation, creating a critical reliability gap for field deployment.

---

## 2. Thematic Literature Synthesis

### 2.1 Edge Vision in Agricultural & Livestock Disease Diagnostics
Early foundational work by **Mohanty et al. (2016)** demonstrated the feasibility of image-based plant disease diagnosis using deep CNNs on the **PlantVillage** dataset (54,306 images across 14 crop species and 38 crop-disease classes), achieving 99.35% accuracy under controlled conditions while noting sharp generalization drops in uncontrolled environments. To bridge the gap toward field-ready crop pathology, **Yang et al. (2022)** introduced **AppleLeaf9**, fusing 14,582 images (94% captured in-the-wild) across 9 apple leaf disease categories, where natural disease prevalence creates a pronounced imbalance (e.g., *grey_spot* vs. *scab*).

In livestock diagnostics, **Machuve et al. (2022)** compiled an open-access poultry fecal image dataset covering *Healthy*, *Coccidiosis*, *Salmonella*, and *Newcastle Disease (NCD)*, evaluating lightweight backbones such as MobileNetV2 alongside heavier CNNs for offline smartphone and extension-worker deployment. Because NCD is both highly contagious and underrepresented in natural field collections, false negatives on the minority class carry severe economic and biosecurity consequences. Across agricultural Edge AI, researchers increasingly export lightweight backbones—such as **MobileNetV2 (Sandler et al., 2018)**, **EfficientNet (Tan & Le, 2019)**, and **MobileViT (Mehta & Rastegari, 2022)**—to **ONNX** and **TensorFlow Lite** for sub-second inference on Raspberry Pi hardware. Yet, most agricultural edge studies treat pruning and INT8 quantization as accuracy-neutral engineering steps and report only overall accuracy.

### 2.2 Structured Channel Pruning and Dependency-Aware Saliency
Unlike unstructured weight pruning, which yields sparse matrices that require specialized accelerators to realize wall-clock speedups, **structured channel pruning** removes entire filters, channels, or coupled parameter groups, directly reducing FLOPs, RAM footprint, and ONNX Runtime latency on standard ARM CPUs. A major engineering barrier in modern architectures with skip connections, depthwise separable convolutions, and Squeeze-and-Excitation (SE) blocks is **structural coupling**. **Fang et al. (2023)** addressed this with **DepGraph**, a general-purpose dependency graph framework (`Torch-Pruning`) that automatically traces inter-layer tensor couplings and groups dependent parameters across arbitrary CNNs and ViTs.

Within grouped structural pruning, channel importance is commonly scored by weight magnitude ($L_1$/$L_2$) or gradient-based **Taylor expansion**. **Molchanov et al. (2019)** formulated first- and second-order Taylor importance estimation to approximate the change in global loss $\Delta \mathcal{L}$ upon filter removal, demonstrating >93% correlation with oracle pruning on ImageNet. However, standard Taylor saliency computes gradients over the *empirical average cross-entropy loss*, which is dominated by majority classes in imbalanced datasets.

### 2.3 Post-Training Quantization (PTQ) & Calibration Bottlenecks
**Nagel et al. (2021)** and **Wu et al. (2020)** provide comprehensive foundations for neural network quantization, contrasting **Quantization-Aware Training (QAT)** with push-button **Post-Training Quantization (PTQ)**. In static INT8 PTQ (such as ONNX Runtime's QDQ format with per-channel `QInt8` weights and `QUInt8` activations), activation dynamic ranges are estimated using a small unlabeled calibration set via `MinMax`, `Entropy` (KL-divergence), or `Percentile` clipping.

While ResNets quantize reliably, lightweight mobile architectures exhibit acute PTQ fragility:
- **Sheng et al. (2018)** showed that depthwise separable convolutions in MobileNets suffer catastrophic INT8 collapse due to wide activation ranges and Batch Normalization folding interactions.
- **Wu et al. (2020)** and **Nagel et al. (2021)** further noted that smooth, asymmetric, non-monotonic activations such as **SiLU/Swish** (used extensively in **EfficientNet-B0**) and **self-attention/LayerNorm** blocks (in **MobileViT-S**) produce skewed distributions and extreme outliers. Under naive `MinMax` or `Entropy` calibration, a few extreme outliers stretch the uniform 256-bin integer grid, crushing small-magnitude activations into coarse bins and causing severe accuracy collapse.

### 2.4 Compression-Induced Forgetting & Algorithmic Fairness
A growing body of ML theory proves that model compression is **not class-neutral**:
- **Hooker et al. (2020)** (*"What Do Compressed Deep Neural Networks Forget?"*) demonstrated that top-line accuracy masks severe behavioral shifts: pruning and quantization disproportionately degrade performance on **Pruning Identified Exemplars (PIEs)**—rare, atypical, and long-tail samples that require fine-grained representational capacity.
- **Tran et al. (2022)** (*"Pruning Has a Disparate Impact on Model Accuracy"*) proved mathematically and empirically that standard pruning exacerbates accuracy disparities across subgroups, driven by differences in group-wise gradient norms and distances to the decision boundary.
- Recent studies (2023–2025) on imbalanced calibration in PTQ further show that random or class-imbalanced calibration subsets fail to capture the activation statistics of rare classes, leading to skewed clipping thresholds and silent minority-class degradation.

In standard imbalanced training, **Cui et al. (2019)** introduced **Class-Balanced Loss** based on the effective number of samples to counteract head-class dominance during optimization. However, analogous class-aware mechanisms are largely absent from **post-training** compression pipelines (pruning + PTQ calibration) where retraining from scratch is undesirable or infeasible.

### 2.5 Imbalance-Aware Evaluation Metrics
**Brodersen et al. (2010)** and **Chicco & Jurman (2020)** established that overall accuracy—and even macro-averaged F1 in certain asymmetric regimes—can be dangerously misleading under class skew. To faithfully measure minority-class preservation under compression, evaluation must incorporate **Balanced Accuracy** (arithmetic mean of per-class recalls), **Macro-F1**, **Geometric Mean (G-Mean)** of class recalls (which drops to zero if any single class collapses), **Matthews Correlation Coefficient (MCC)**, **Minority-Class Recall**, and **Worst-Class Recall**.

---

## 3. Comparative Literature Matrix

| Study / Work | Focus Area | Compression / Method | Class-Imbalance Aware? | Architectures Tested | Edge Hardware Profiling | Key Limitation / Research Gap |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **Mohanty et al. (2016)** | Plant disease CNN | Transfer learning (FP32) | No | AlexNet, GoogLeNet | No | No compression; controlled lab data only |
| **Yang et al. (2022)** | Wild apple leaf (AppleLeaf9) | CNN classification (FP32) | Partial (dataset) | CNNs | No | No pruning or INT8 PTQ evaluation |
| **Machuve et al. (2022)** | Poultry fecal diagnostics | Transfer learning (FP32) | No | MobileNetV2, Xception, ResNet50 | Mobile concept | No structured pruning or PTQ; NCD recall vulnerable |
| **Molchanov et al. (2019)** | Taylor pruning | 1st/2nd-order Taylor saliency | No | ResNet, DenseNet | No | Global loss gradient favors majority classes |
| **Fang et al. (2023)** | Structural pruning | DepGraph automatic grouping | No | CNNs, ViTs, GNNs | Latency/MACs | Agnostic to class imbalance and INT8 calibration |
| **Sheng et al. (2018)** | MobileNet quantization | Quant-friendly separable conv | No | MobileNetV1 | Mobile CPU | Requires architectural redesign; no pruning |
| **Wu et al. (2020); Nagel et al. (2021)** | PTQ & calibration | MinMax, KL/Entropy, Percentile | No | ResNet, MobileNet, BERT | Hardware-motivated | Calibration assumes class-neutral activation ranges |
| **Hooker et al. (2020)** | Compression & long-tail | Magnitude pruning, INT8 PTQ | Diagnostic only | ResNet-50, MobileNet | No | Diagnoses PIE forgetting; no agricultural PTQ fix |
| **Tran et al. (2022)** | Pruning fairness | Group-fair pruning | Yes (demographic) | ResNet, tabular/vision | No | Focuses on QAT/retraining fairness, not PTQ calibration |
| **This Work (2026)** | **Imbalanced Agricultural Edge Vision** | **DepGraph Minimax-Taylor Pruning + Class-Weighted Percentile PTQ (`cw_mse`)** | **Yes (Pruning + PTQ)** | **MobileNetV2, EfficientNet-B0, MobileViT-S** | **Yes (ONNX Runtime / RPi 5)** | **Addresses both pruning & PTQ minority-class collapse end-to-end** |

---

## 4. Research Gap and Positioning for Q4 Submission
Synthesizing the literature reveals three concrete gaps addressed by this work:
1. **Joint Pruning + PTQ Blind Spot on Imbalanced Data:** While Hooker et al. (2020) and Tran et al. (2022) showed that compression harms minority/long-tail samples, existing agricultural Edge AI pipelines still apply standard global Taylor/magnitude pruning followed by class-agnostic `MinMax` or `Entropy` PTQ.
2. **Catastrophic PTQ Collapse in Pruned SiLU/Depthwise Networks:** Pruned `EfficientNet-B0` models undergo severe activation range distortion under `MinMax` PTQ, collapsing worst-class recall to 0% on highly imbalanced datasets like PlantVillage (IR = 36.28×).
3. **Lack of Push-Button Class-Aware Calibration:** Replacing `MinMax` with per-class `Percentile (99.9%)` calibration blended via inverse-frequency class weights and minority-tail protection (`cw_mse`)—paired with **Minimax Taylor saliency pruning**—provides a practical, QAT-free solution deployable via standard ONNX Runtime on Raspberry Pi 5.
