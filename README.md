# Residual Attention Guided AOC-IDS
## Enhanced Autonomous Online Contrastive Intrusion Detection System

This repository contains an enhanced implementation of the paper:

> ["AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection"](https://ieeexplore.ieee.org/document/10621346/)  
> Xinchen Zhang, Running Zhao, Zhihan Jiang, Zhicong Sun, Yulong Ding, Edith C.H. Ngai, Shuang-hua Yang.  
> IEEE INFOCOM 2024

The original AOC-IDS framework proposes an adaptive online intrusion detection system using:
- contrastive representation learning,
- autoencoder-based feature extraction,
- Gaussian anomaly modeling,
- online pseudo-label adaptation.

This enhanced implementation introduces:
- Residual Attention-Guided Autoencoder
- Hybrid Contrastive-Reconstruction Optimization
- Ratio-Based Gaussian Voting
- Confidence-Aware Online Adaptation
- Improved Latent Representation Learning

while preserving the original online adaptive learning framework.

---

# Motivation

Traditional intrusion detection systems are usually:
- static,
- trained offline,
- weak against evolving attack patterns,
- ineffective for zero-day attacks.

Although the original AOC-IDS improves adaptability through online learning, it still suffers from:
- equal treatment of all traffic features,
- unstable latent representations,
- noisy pseudo-label adaptation,
- weak anomaly confidence estimation.

This work improves the original framework using residual attention-guided representation learning and adaptive anomaly confidence modeling.

---

# Proposed Novelty

## 1. Residual Attention-Guided Autoencoder

The standard autoencoder used in AOC-IDS was replaced with an Attention Autoencoder (AttentionAE).

### Residual Attention Mechanism

```python
x_attended = x + 0.3 * (x * attention_weights)
```

### Benefits

- Preserves original feature information
- Dynamically emphasizes important traffic features
- Improves anomaly representation quality
- Reduces information suppression
- Improves robustness

---

## 2. Larger Latent Representation Space

The latent embedding dimension was increased to preserve richer anomaly characteristics.

```python
latent_dim = 128
```

### Benefits

- Reduces excessive compression
- Improves anomaly clustering
- Improves Gaussian separation
- Preserves complex traffic patterns

---

## 3. Hybrid Contrastive-Reconstruction Optimization

The enhanced framework combines:
- Contrastive Representation Learning
- Reconstruction Regularization

### Hybrid Loss

```python
loss = (
    contrastive_loss_encoder
    + 0.1 * contrastive_loss_decoder
    + 0.005 * reconstruction_loss
)
```

### Benefits

- Improves embedding discrimination
- Stabilizes latent representation learning
- Preserves traffic structure
- Improves anomaly separability

---

## 4. Ratio-Based Gaussian Voting

Instead of direct Gaussian probability comparison:

```python
attack_pdf > normal_pdf
```

the enhanced framework introduces ratio-based anomaly confidence scoring:

```python
attack_ratio = abnormal_pdf / normal_pdf
```

### Benefits

- Stronger anomaly confidence estimation
- Improved anomaly boundary separation
- Reduced false positives
- Better precision-recall balance

---

## 5. Confidence-Aware Online Adaptation

The online pseudo-label adaptation process was stabilized using:
- confidence-aware prediction scoring,
- reduced pseudo-label perturbation,
- adaptive online learning stabilization.

### Benefits

- Reduces confirmation bias
- Improves pseudo-label reliability
- Stabilizes online learning
- Improves long-term adaptation

---

# System Architecture

```text
Input Traffic
      ↓
Residual Attention Layer
      ↓
Attention Autoencoder
      ↓
Latent Representation
      ↓
CRC Contrastive Learning
+
Reconstruction Regularization
      ↓
Dual Gaussian Voting
      ↓
Confidence-Aware Online Adaptation
      ↓
Attack / Normal Prediction
```

---

# Dependencies

The project is implemented using PyTorch and has been tested on the following configuration:

- Ubuntu 20.04 Desktop
- NVIDIA GeForce RTX 3090 GPUs
- CUDA 11.7
- PyTorch 1.13.1
- Anaconda3

---

# Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

Or manually install core libraries:

```bash
pip install torch torchvision torchaudio
pip install numpy pandas scipy scikit-learn
```

---

# Datasets

The framework supports:

## 1. NSL-KDD
- Improved version of KDD99
- Reduced redundancy
- Widely used IDS benchmark dataset

## 2. UNSW-NB15
- Modern network intrusion dataset
- More realistic attack scenarios
- Complex traffic distributions

Preprocessed datasets are already included:
- continuous features normalized,
- categorical features one-hot encoded.

---

# Running the Project

## Example Training Command

### NSL-KDD

```bash
python online_training.py \
--dataset nsl \
--epochs 4 \
--epoch_1 1 \
--percent 0.8 \
--flip_percent 0.03 \
--sample_interval 2000 \
--cuda 0
```

### UNSW-NB15

```bash
python online_training.py \
--dataset unsw \
--epochs 800 \
--epoch_1 1 \
--flip_percent 0.05 \
--sample_interval 2784
```

---

# Parameters

| Parameter | Description |
|---|---|
| dataset | Dataset type (`nsl` or `unsw`) |
| epochs | Initial offline training epochs |
| epoch_1 | Online retraining epochs |
| percent | Online split ratio |
| flip_percent | Pseudo-label perturbation ratio |
| sample_interval | Streaming batch size |
| cuda | GPU device ID |

---

# Key Concepts

## Intrusion Detection System (IDS)

An IDS monitors network traffic and detects malicious activities or abnormal behavior.

---

## Anomaly-Based IDS

Learns normal network behavior and detects deviations as attacks.

Advantages:
- better zero-day detection,
- adaptive behavior learning.

---

## Contrastive Learning

Contrastive learning improves latent representation quality by:
- pulling similar samples closer,
- pushing dissimilar samples farther apart.

This improves anomaly separation.

---

## Online Learning

The framework continuously adapts using streaming traffic data and pseudo-label updates.

Benefits:
- evolving traffic adaptation,
- continuous learning,
- improved zero-day attack detection.

---

# Evaluation Metrics

The framework is evaluated using:

## Accuracy

Overall prediction correctness.

```text
(TP + TN) / Total
```

---

## Precision

Among predicted attacks, how many are actual attacks.

```text
TP / (TP + FP)
```

High precision:
- fewer false alarms.

---

## Recall

Among actual attacks, how many are correctly detected.

```text
TP / (TP + FN)
```

High recall:
- fewer missed attacks.

---

## F1-Score

Balanced evaluation metric between precision and recall.

```text
2 × (Precision × Recall)
/ (Precision + Recall)
```

---

# Why F1-Score is Important

IDS datasets are highly imbalanced.

Accuracy alone can be misleading.

F1-score provides:
- balanced IDS evaluation,
- attack sensitivity analysis,
- false positive control.

---

# Experimental Improvements

The proposed enhancement improves:
- Adaptive feature importance learning
- Latent representation robustness
- Anomaly confidence estimation
- Online adaptation stability
- Precision-recall balance
- Zero-day attack sensitivity

while preserving:
- the original online adaptive framework,
- dual Gaussian voting,
- contrastive anomaly learning.

---

# Research Contribution

This work proposes:

> Residual Attention Guided AOC-IDS

which enhances:
- adaptive feature learning,
- anomaly confidence estimation,
- representation robustness,
- online intrusion detection stability,

while preserving the original autonomous online contrastive intrusion detection framework.

---

# Future Work

Possible future improvements include:
- Transformer-based representation learning
- Graph Neural Network based IDS
- Federated online intrusion detection
- Explainable AI for anomaly interpretation
- Adaptive threshold optimization

---

# Citation

If you find this code useful in your research, please cite the original AOC-IDS paper:

```bibtex
@INPROCEEDINGS{zhang2024aoc,
  author={Zhang, Xinchen and Zhao, Running and Jiang, Zhihan and Sun, Zhicong and Ding, Yulong and Ngai, Edith C.H. and Yang, Shuang-Hua},
  booktitle={IEEE INFOCOM 2024 - IEEE Conference on Computer Communications},
  title={AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection},
  year={2024},
  pages={581-590},
  doi={10.1109/INFOCOM52122.2024.10621346}
}
```

---

# Author

Enhanced implementation and research extension of AOC-IDS using residual attention-guided representation learning for adaptive online intrusion detection.