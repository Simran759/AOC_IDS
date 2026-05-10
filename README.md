# Residual Attention Guided AOC-IDS
## Enhanced Autonomous Online Contrastive Intrusion Detection System for Adaptive Intrusion Detection

This repository contains an enhanced implementation of the paper:

> ["AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection"](https://ieeexplore.ieee.org/document/10621346/)  
> Xinchen Zhang, Running Zhao, Zhihan Jiang, Zhicong Sun, Yulong Ding, Edith C.H. Ngai, Shuang-hua Yang  
> IEEE INFOCOM 2024

The original AOC-IDS framework proposes an adaptive online intrusion detection system using:
- contrastive representation learning,
- autoencoder-based feature extraction,
- Gaussian anomaly modeling,
- online pseudo-label adaptation.

This enhanced implementation introduces:
- Residual Attention-Guided Autoencoder
- Batch Normalization Layers
- Dropout Regularization
- Deep Encoder-Decoder Architecture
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

# Key Enhancements

Compared to the original AOC-IDS framework, the proposed enhancement introduces:

| Original AOC-IDS | Proposed Enhanced Framework |
|---|---|
| Standard Autoencoder | Residual Attention Autoencoder |
| Basic Encoder-Decoder | Deep Encoder-Decoder Architecture |
| No Feature Weighting | Attention-Guided Feature Learning |
| Fixed Representation Learning | Hybrid Contrastive-Reconstruction Optimization |
| Basic Gaussian Comparison | Ratio-Based Gaussian Voting |
| Static Online Adaptation | Confidence-Aware Online Adaptation |
| Limited Latent Representation | Expanded Latent Representation Space |
| Minimal Regularization | BatchNorm + Dropout Regularization |

These enhancements improve:
- representation robustness,
- anomaly discrimination,
- online learning stability,
- precision-recall balance,
- adaptive intrusion detection capability.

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

# Why Residual Attention?

Traditional attention mechanisms directly rescale features:

```python
x * attention_weights
```

However, this may suppress weak but important anomaly signals.

The proposed residual attention mechanism preserves original traffic information while softly emphasizing important features:

```python
x + 0.3 * (x * attention_weights)
```

Benefits:
- preserves original feature distributions,
- avoids information suppression,
- improves anomaly robustness,
- stabilizes latent embeddings,
- improves Gaussian anomaly separation.

---

## 2. Additional Deep Learning Layers

The enhanced architecture introduces:
- Batch Normalization Layers
- Dropout Regularization Layers
- Deeper Encoder-Decoder Structure

### Batch Normalization

```python
nn.BatchNorm1d(hidden_dim)
```

### Benefits

- Stabilizes training
- Reduces internal covariate shift
- Improves convergence speed
- Improves representation consistency

---

### Dropout Regularization

```python
nn.Dropout(0.2)
```

### Benefits

- Reduces overfitting
- Improves generalization
- Improves robustness against noisy traffic patterns

---

### Deeper Encoder Architecture

```python
nn.Linear(input_dim, hidden_dim)
nn.ReLU()
nn.Linear(hidden_dim, latent_dim)
```

### Benefits

- Learns richer traffic representations
- Captures complex network behavior
- Improves anomaly feature extraction

---

## 3. Larger Latent Representation Space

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

## 4. Hybrid Contrastive-Reconstruction Optimization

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

## 5. Ratio-Based Gaussian Voting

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

## 6. Confidence-Aware Online Adaptation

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

# Enhanced System Architecture

```text
Input Traffic Features
        ↓
Residual Attention Layer
        ↓
Attention Weighted Features
        ↓
Linear Layer (Input → Hidden)
        ↓
Batch Normalization
        ↓
ReLU Activation
        ↓
Dropout Regularization
        ↓
Linear Layer (Hidden → Latent)
        ↓
Batch Normalization
        ↓
ReLU Activation
        ↓
Latent Representation
        ↓
CRC Contrastive Learning
+
Reconstruction Regularization
        ↓
Linear Layer (Latent → Hidden)
        ↓
Batch Normalization
        ↓
ReLU Activation
        ↓
Dropout Regularization
        ↓
Linear Layer (Hidden → Output)
        ↓
Reconstructed Traffic Features
        ↓
Dual Gaussian Voting
        ↓
Confidence-Aware Online Adaptation
        ↓
Attack / Normal Prediction
```

---

# Implemented Attention Autoencoder Architecture

```python
class AttentionAE(nn.Module):

    def __init__(self, input_dim):

        super(AttentionAE, self).__init__()

        hidden_dim = 256
        latent_dim = 128

        self.attention = nn.Sequential(

            nn.Linear(input_dim, input_dim),

            nn.Tanh(),

            nn.Linear(input_dim, input_dim),

            nn.Softmax(dim=1)
        )

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),

            nn.BatchNorm1d(hidden_dim),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(hidden_dim, latent_dim),

            nn.BatchNorm1d(latent_dim),

            nn.ReLU()
        )

        self.decoder = nn.Sequential(

            nn.Linear(latent_dim, hidden_dim),

            nn.BatchNorm1d(hidden_dim),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(hidden_dim, input_dim)
        )
```

---

# Training Stability Improvements

The enhanced framework introduces:
- Batch Normalization,
- Dropout Regularization,
- Residual Attention Learning,
- Hybrid Reconstruction Regularization,

to improve:
- convergence stability,
- representation consistency,
- generalization capability,
- robustness against noisy pseudo-labels.

---

# Online Learning Improvements

The original AOC-IDS framework performs autonomous online adaptation using pseudo-label updates.

The enhanced implementation further improves online learning stability using:
- confidence-aware anomaly scoring,
- reduced pseudo-label perturbation,
- stabilized latent representations,
- improved anomaly confidence estimation.

This reduces:
- confirmation bias,
- pseudo-label noise accumulation,
- unstable online adaptation.

---

# Why Attention Improves Intrusion Detection

Network intrusion datasets contain many traffic features, but not all features contribute equally to attack detection.

Examples of highly informative features include:
- protocol type,
- source bytes,
- destination port,
- packet count,
- service type.

The attention mechanism dynamically learns feature importance weights and emphasizes informative traffic attributes during representation learning.

This improves:
- anomaly discrimination,
- latent feature quality,
- attack clustering,
- zero-day attack detection capability.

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

# Performance Interpretation

In intrusion detection systems, evaluation metrics must be interpreted carefully because IDS datasets are highly imbalanced.

The enhanced framework primarily focuses on:
- improving attack sensitivity,
- improving anomaly representation quality,
- stabilizing online adaptation,
- balancing precision and recall.

High recall is especially important in IDS systems because missed attacks (false negatives) can severely compromise network security.

---

# Experimental Improvements

The proposed enhancement improves:
- Adaptive feature importance learning
- Latent representation robustness
- Anomaly confidence estimation
- Online adaptation stability
- Precision-recall balance
- Zero-day attack sensitivity
- Feature representation consistency
- Generalization capability
- Training stability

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
- deep feature extraction capability,

while preserving the original autonomous online contrastive intrusion detection framework.

---

# Final Contribution Summary

The proposed Residual Attention Guided AOC-IDS framework enhances the original AOC-IDS system using:
- residual attention-guided feature learning,
- deep encoder-decoder representation learning,
- hybrid contrastive-reconstruction optimization,
- ratio-based Gaussian confidence voting,
- confidence-aware online adaptation.

The framework improves:
- adaptive feature importance learning,
- anomaly representation robustness,
- precision-recall balance,
- online learning stability,
- zero-day intrusion detection capability,

while preserving the original autonomous online contrastive learning framework.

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

# Authors

- Simran Bajaj (2023UCP1610)
- Kriti Bhatnagar (2023UCP1612)

Department of Computer Engineering
